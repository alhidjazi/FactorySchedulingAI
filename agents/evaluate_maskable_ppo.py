import argparse
import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from sb3_contrib import MaskablePPO

from experiments.benchmark import BenchmarkResult, run_benchmark
from experiments.results import save_results
from experiments.scenarios import ScenarioConfig
from experiments.seed_splits import SCENARIO_SEEDS
from factory_sim.simulation import SimulationEngine
from rl_env.factory_env import FactorySchedulingEnv


@dataclass(frozen=True)
class EvaluationResult:
    """Results of a completed reinforcement learning episode."""

    benchmark: BenchmarkResult
    episode_reward: float
    episode_length: int
    terminated: bool
    truncated: bool


def evaluate_episode(
    model: MaskablePPO,
    config: ScenarioConfig,
    *,
    on_complete: Callable[[BenchmarkResult, SimulationEngine], None] | None = None,
) -> EvaluationResult:
    """Evaluate a trained model on one factory scenario."""

    env = FactorySchedulingEnv(config=config)

    try:
        if model.observation_space != env.observation_space:
            raise ValueError(
                "Model and environment observation spaces do not match."
            )

        if model.action_space != env.action_space:
            raise ValueError(
                "Model and environment action spaces do not match."
            )

        observation, _ = env.reset(seed=config.seed)

        episode_reward = 0.0
        episode_length = 0

        terminated = False
        truncated = False

        max_steps = (
            config.job_count * config.max_operations
        )

        while not terminated and not truncated:
            if episode_length >= max_steps:
                raise RuntimeError(
                    "Evaluation exceeded the maximum operation count."
                )

            action_mask = env.action_masks()

            if not action_mask.any():
                raise RuntimeError(
                    "No valid scheduling action is available."
                )

            action, _ = model.predict(
                observation,
                action_masks=action_mask,
                deterministic=True,
            )

            action = int(action.item())

            if (
                not env.action_space.contains(action)
                or not action_mask[action]
            ):
                raise RuntimeError(
                    f"Model selected an invalid action: {action}"
                )

            (
                observation,
                reward,
                terminated,
                truncated,
                info,
            ) = env.step(action)

            if info.get("invalid_action", False):
                raise RuntimeError(
                    "Environment reported an invalid action."
                )

            episode_reward += float(reward)
            episode_length += 1

        if truncated:
            reason = info.get(
                "termination_reason",
                "unknown",
            )

            raise RuntimeError(
                f"Evaluation episode was truncated: {reason}"
            )

        if not terminated:
            raise RuntimeError(
                "Evaluation episode did not complete successfully."
            )

        metrics = info.get("metrics")

        if metrics is None:
            raise RuntimeError(
                "Completed episode did not return simulation metrics."
            )

        benchmark = BenchmarkResult(
            scenario_id=config.scenario_id,
            seed=config.seed,
            scheduler="PPO",
            makespan=metrics["makespan"],
            mean_flow_time=metrics["mean_flow_time"],
            total_tardiness=metrics["total_tardiness"],
            mean_tardiness=metrics["mean_tardiness"],
            overall_machine_utilization=(
                metrics["overall_machine_utilization"]
            ),
            machine_utilization=dict(
                metrics["machine_utilization"]
            ),
        )

        if on_complete is not None:
            on_complete(benchmark, env.engine)

        return EvaluationResult(
            benchmark=benchmark,
            episode_reward=episode_reward,
            episode_length=episode_length,
            terminated=terminated,
            truncated=truncated,
        )

    finally:
        env.close()


def evaluate_model(
    model: MaskablePPO,
    seeds: Sequence[int],
) -> list[EvaluationResult]:
    """Evaluate a trained model across multiple random seeds."""

    if not seeds:
        raise ValueError(
            "At least one evaluation seed is required."
        )

    if len(seeds) != len(set(seeds)):
        raise ValueError(
            "Evaluation seeds must be unique."
        )

    results = []

    for seed in seeds:
        config = ScenarioConfig(
            scenario_id="baseline_10x3",
            job_count=10,
            machine_count=3,
            seed=seed,
        )

        result = evaluate_episode(
            model=model,
            config=config,
        )

        results.append(result)

    return results


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained MaskablePPO scheduling agent."
    )

    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path(
            "models/maskable_ppo/maskable_ppo_seed_42.zip"
        ),
        help="Path to the trained model.",
    )

    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="Random seeds used for evaluation.",
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda", "auto"],
        default="cpu",
        help="Device used for model inference.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        help="Output CSV file.",
    )

    parser.add_argument(
        "--test-output-dir",
        type=Path,
        help="Evaluate a protocol-selected best model on the held-out test set.",
    )

    args = parser.parse_args()
    if args.test_output_dir is not None:
        if args.seeds is not None or args.output is not None:
            parser.error("--test-output-dir uses fixed seeds and output filenames")
    else:
        args.seeds = args.seeds or [123, 456, 789, 2026, 1001]
        args.output = args.output or Path("results/ppo_evaluation/ppo_10x3.csv")
    return args


def evaluate_protocol_test(model_path: Path, device: str, output_dir: Path):
    """Write paired held-out results for a completed validation-selected run."""

    manifest_path = model_path.with_name("protocol.json")
    if model_path.name != "best_model.zip" or not manifest_path.is_file():
        raise ValueError("Protocol testing requires the run's best_model.zip and protocol.json.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    seeds = SCENARIO_SEEDS["test"]
    if (
        manifest["best_model"] != model_path.name
        or not manifest["best_timestep"]
        or manifest["scenario_seeds"]["test"] != {"start": seeds.start, "stop": seeds.stop}
    ):
        raise ValueError("The model manifest does not match the current test protocol.")

    if output_dir.exists():
        raise FileExistsError(f"Test output directory already exists: {output_dir}")

    config = ScenarioConfig(seed=seeds[0])
    model = MaskablePPO.load(str(model_path), device=device)
    results = evaluate_model(model, seeds)
    baselines = [
        result
        for seed in seeds
        for result in run_benchmark(replace(config, seed=seed))
    ]

    output_dir.mkdir(parents=True)
    save_results(config, [result.benchmark for result in results], output_dir / "ppo.csv")
    save_results(config, baselines, output_dir / "baselines.csv")
    (output_dir / "test_episodes.json").write_text(
        json.dumps({
            "model_path": str(model_path.resolve()),
            "best_timestep": manifest["best_timestep"],
            "episodes": [asdict(result) for result in results],
        }, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Held-out test results saved: {output_dir}")


def main():
    args = parse_args()

    if not args.model_path.is_file():
        raise FileNotFoundError(
            f"Model not found: {args.model_path}"
        )

    if args.test_output_dir is not None:
        evaluate_protocol_test(args.model_path, args.device, args.test_output_dir)
        return

    print("=" * 60)
    print("MASKABLE PPO EVALUATION")
    print("=" * 60)

    print(f"Model: {args.model_path}")
    print(f"Device: {args.device}")
    print(f"Evaluation seeds: {args.seeds}")
    print(f"Episodes: {len(args.seeds)}")
    print("=" * 60)

    model = MaskablePPO.load(
        str(args.model_path),
        device=args.device,
    )

    results = evaluate_model(
        model=model,
        seeds=args.seeds,
    )

    for result in results:
        metrics = result.benchmark

        print(
            f"\nSeed: {metrics.seed}"
            f"\nMakespan: {metrics.makespan:.2f}"
            f"\nMean Flow Time: {metrics.mean_flow_time:.2f}"
            f"\nTotal Tardiness: {metrics.total_tardiness:.2f}"
            f"\nMean Tardiness: {metrics.mean_tardiness:.2f}"
            f"\nMachine Utilization: "
            f"{metrics.overall_machine_utilization:.2f}%"
            f"\nEpisode Reward: {result.episode_reward:.4f}"
            f"\nEpisode Length: {result.episode_length}"
            f"\nTerminated: {result.terminated}"
            f"\nTruncated: {result.truncated}"
        )

    config = ScenarioConfig(
        scenario_id="baseline_10x3",
        job_count=10,
        machine_count=3,
        seed=args.seeds[0],
    )

    save_results(
        config=config,
        results=[
            result.benchmark
            for result in results
        ],
        output_path=args.output,
    )

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETED")
    print("=" * 60)

    print(f"Completed episodes: {len(results)}")
    print(f"Results saved: {args.output}")


if __name__ == "__main__":
    main()
