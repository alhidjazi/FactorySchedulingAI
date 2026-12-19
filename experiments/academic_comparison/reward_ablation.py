"""RQ2 controlled reward ablation on dynamic 10x3 scheduling scenarios.

The original production environment is unchanged. Only the training reward
is replaced by the full or one-component-removed objective.
"""

import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from math import isclose, isfinite
from pathlib import Path
from time import perf_counter

import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback

from agents.train_maskable_ppo import set_random_seeds
from agents.validation_callback import ValidationCallback
from experiments.academic_comparison.protocol import (
    PROJECT_ROOT,
    collect_environment,
    collect_git_metadata,
    sha256_file,
)
from experiments.academic_comparison.robustness import (
    SMOKE_SEEDS as RQ1_SMOKE_SEEDS,
)
from experiments.academic_comparison.robustness import (
    TEST_SEEDS as RQ1_TEST_SEEDS,
)
from experiments.scenarios import ScenarioConfig
from experiments.seed_splits import SCENARIO_SEEDS
from rl_env.factory_env import FactorySchedulingEnv
from scripts.phase_11_4_pilot import PILOT_SEEDS, make_config
from scripts.phase_11_5_train import JOB_COUNTS, scenario_splits

MODEL_SEEDS = (42, 43, 44)
VARIANTS = {
    "full": (1.0, 1.0, 1.0),
    "no_tardiness": (0.0, 1.0, 1.0),
    "no_setup": (1.0, 0.0, 1.0),
    "no_utilization": (1.0, 1.0, 0.0),
}
COMPONENTS = ("tardiness", "setup", "utilization")
TRAIN_SEEDS = range(90_000, 92_000)
VALIDATION_SEEDS = range(92_000, 92_012)
TEST_SEEDS = range(93_000, 93_030)
SMOKE_TRAIN_SEEDS = range(94_000, 94_030)
SMOKE_VALIDATION_SEEDS = range(94_100, 94_103)
TRAINING_STEPS = 50_000
VALIDATION_INTERVAL = 4_096
SMOKE_STEPS = 1_024
SMOKE_INTERVAL = 512
HYPERPARAMETERS = {
    "learning_rate": 3e-4,
    "n_steps": 512,
    "batch_size": 64,
    "n_epochs": 10,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "ent_coef": 0.01,
}
REWARD_DEFINITION = {
    "elapsed": "elapsed_time / environment_time_scale (all variants)",
    "tardiness": "newly_completed_job_tardiness / (job_count * nominal_job_horizon)",
    "setup": "terminal_total_setup_time / (machine_count * nominal_job_horizon)",
    "utilization": "terminal (1 - overall_machine_utilization / 100)",
    "nominal_job_horizon": "max_operations * max_processing_time",
    "timing": "elapsed and tardiness at every valid step; setup and utilization at terminal",
    "combination": "negative sum, with binary weights for the three ablated components",
}


def validate_seed_protocol():
    """Enforce disjointness from all declared RQ1 and known previous seed pools."""
    pools = {
        "train": TRAIN_SEEDS,
        "validation": VALIDATION_SEEDS,
        "test": TEST_SEEDS,
        "smoke_train": SMOKE_TRAIN_SEEDS,
        "smoke_validation": SMOKE_VALIDATION_SEEDS,
    }
    seen = set()
    previous = [
        *SCENARIO_SEEDS.values(),
        PILOT_SEEDS,
        RQ1_TEST_SEEDS,
        RQ1_SMOKE_SEEDS,
        *(split for jobs in JOB_COUNTS for split in scenario_splits(jobs).values()),
    ]
    for name, seeds in pools.items():
        if not seeds or seen.intersection(seeds):
            raise ValueError(f"Overlapping RQ2 seed split: {name}")
        if any(set(seeds).intersection(split) for split in previous):
            raise ValueError(f"RQ2 split overlaps previous experiment: {name}")
        seen.update(seeds)
    return pools


def reward_costs(
    *,
    elapsed_time: float,
    tardiness: float,
    setup_time: float,
    utilization: float | None,
    time_scale: float,
    nominal_job_horizon: float,
    job_count: int,
    machine_count: int,
) -> dict:
    """Calculate positive, normalized costs before ablation weights are applied."""
    scales = (time_scale, nominal_job_horizon, job_count, machine_count)
    if any(not isfinite(value) or value <= 0 for value in scales):
        raise ValueError("Reward normalization requires positive finite scales.")
    times = (elapsed_time, tardiness, setup_time)
    if any(not isfinite(value) or value < 0 for value in times):
        raise ValueError("Reward time components must be finite and nonnegative.")
    if utilization is not None and (
        not isfinite(utilization) or not 0 <= utilization <= 100 + 1e-8
    ):
        raise ValueError("Utilization is outside its valid percentage range.")
    return {
        "elapsed": elapsed_time / time_scale,
        "tardiness": tardiness / (job_count * nominal_job_horizon),
        "setup": setup_time / (machine_count * nominal_job_horizon),
        "utilization": 0.0 if utilization is None else max(0.0, 1.0 - utilization / 100.0),
    }


def apply_weights(costs: dict, variant: str) -> dict:
    """Keep every cost unchanged except the explicitly removed component."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown reward variant: {variant}")
    return {
        "elapsed": costs["elapsed"],
        **{
            name: costs[name] * weight
            for name, weight in zip(COMPONENTS, VARIANTS[variant], strict=True)
        },
    }


class RewardAblationEnv(FactorySchedulingEnv):
    """Same dynamics, observations and masks; different reward only."""

    def __init__(
        self,
        config: ScenarioConfig,
        *,
        variant: str,
        scenario_seed_pool: range | None = None,
    ):
        if variant not in VARIANTS:
            raise ValueError(f"Unknown reward variant: {variant}")
        super().__init__(config=config, scenario_seed_pool=scenario_seed_pool)
        self.reward_variant = variant
        self.nominal_job_horizon = config.max_operations * config.max_processing_time

    def step(self, action):
        observation, original_reward, terminated, truncated, info = super().step(action)
        if info.get("invalid_action"):
            # Keep the original invalid-action fallback. Masked training must not use it.
            return observation, original_reward, terminated, truncated, info

        setup_time = 0.0
        utilization = None
        if terminated:
            if self.engine is None:
                raise RuntimeError("Completed episode has no simulation engine.")
            setup_time = sum(
                machine.total_setup_time for machine in self.engine.factory.machines.values()
            )
            utilization = info["metrics"]["overall_machine_utilization"]

        costs = reward_costs(
            elapsed_time=info["elapsed_time"],
            tardiness=info["tardiness"],
            setup_time=setup_time,
            utilization=utilization,
            time_scale=self.time_scale,
            nominal_job_horizon=self.nominal_job_horizon,
            job_count=self.job_count,
            machine_count=self.machine_count,
        )
        applied = apply_weights(costs, self.reward_variant)
        info["rq2_unweighted_costs"] = costs
        info["rq2_weighted_costs"] = applied
        if terminated:
            info["rq2_total_setup_time"] = setup_time

        return observation, -sum(applied.values()), terminated, truncated, info


class TrainingCurve(BaseCallback):
    """Write episode-level returns and objective components for training curves."""

    def __init__(self, path: Path):
        super().__init__()
        self.path = path
        self.episode = 0
        self.episode_return = 0.0
        self.episode_steps = 0
        self.costs = dict.fromkeys(("elapsed", *COMPONENTS), 0.0)
        self.unweighted = dict.fromkeys(("elapsed", *COMPONENTS), 0.0)
        self.seed = None

    def _on_training_start(self):
        self.seed = self.training_env.reset_infos[0]["scenario_seed"]

    def _on_step(self) -> bool:
        info = self.locals["infos"][0]
        if info.get("invalid_action"):
            raise RuntimeError("MaskablePPO selected an invalid training action.")
        self.episode_return += float(self.locals["rewards"][0])
        self.episode_steps += 1
        for name in self.costs:
            self.costs[name] += info["rq2_weighted_costs"][name]
            self.unweighted[name] += info["rq2_unweighted_costs"][name]

        if not self.locals["dones"][0]:
            return True
        if "metrics" not in info or info.get("TimeLimit.truncated"):
            raise RuntimeError("RQ2 training episode did not complete successfully.")

        if not isclose(
            self.episode_return, -sum(self.costs.values()), rel_tol=1e-6, abs_tol=1e-6
        ):
            raise RuntimeError("Recorded return differs from applied reward components.")

        self.episode += 1
        metrics = info["metrics"]
        row = {
            "episode": self.episode,
            "timestep": self.num_timesteps,
            "scenario_seed": self.seed,
            "episode_length": self.episode_steps,
            "episode_return": self.episode_return,
            **{f"cost_{name}": value for name, value in self.costs.items()},
            **{f"unweighted_{name}": value for name, value in self.unweighted.items()},
            "makespan": metrics["makespan"],
            "total_tardiness": metrics["total_tardiness"],
            "mean_flow_time": metrics["mean_flow_time"],
            "overall_machine_utilization": metrics["overall_machine_utilization"],
            "machine_setup_time": info["rq2_total_setup_time"],
        }
        new_file = not self.path.exists()
        with self.path.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            if new_file:
                writer.writeheader()
            writer.writerow(row)

        self.episode_return = 0.0
        self.episode_steps = 0
        self.costs = dict.fromkeys(self.costs, 0.0)
        self.unweighted = dict.fromkeys(self.unweighted, 0.0)
        self.seed = self.training_env.reset_infos[0]["scenario_seed"]
        return True


def evaluation_configs(seeds):
    """Balanced explicit outage-machine allocation, identical for all variants."""
    return [
        make_config(seed, f"M{index % 3 + 1}", "combined")
        for index, seed in enumerate(seeds)
    ]


def write_json(path: Path, data: dict):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_jsonl(path: Path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def train(variant: str, model_seed: int, output_dir: Path, *, smoke: bool) -> dict:
    """Train from random initialization; select using the same external KPIs."""
    pools = validate_seed_protocol()
    if variant not in VARIANTS or model_seed not in MODEL_SEEDS:
        raise ValueError("Unknown reward variant or model seed.")

    git = collect_git_metadata(PROJECT_ROOT)
    if not smoke and not git["working_tree_clean"]:
        raise RuntimeError("Official training requires a clean Git working tree.")
    train_seeds = pools["smoke_train" if smoke else "train"]
    val_seeds = pools["smoke_validation" if smoke else "validation"]
    steps = SMOKE_STEPS if smoke else TRAINING_STEPS
    interval = SMOKE_INTERVAL if smoke else VALIDATION_INTERVAL
    config = make_config(train_seeds.start, None, "combined")
    validation_configs = evaluation_configs(val_seeds)
    start = perf_counter()

    output_dir.mkdir(parents=True, exist_ok=False)
    plan = {
        "mode": "smoke" if smoke else "official",
        "variant": variant,
        "reward_weights": dict(zip(COMPONENTS, VARIANTS[variant], strict=True)),
        "reward_definition": REWARD_DEFINITION,
        "model_seed": model_seed,
        "device": "cpu",
        "policy": "MlpPolicy",
        "initialization": "random initialization",
        "train_config": asdict(config),
        "validation_configs": [asdict(item) for item in validation_configs],
        "scenario_seeds": {
            "train": {"start": train_seeds.start, "stop": train_seeds.stop},
            "validation": {"start": val_seeds.start, "stop": val_seeds.stop},
            "test": {"start": TEST_SEEDS.start, "stop": TEST_SEEDS.stop},
        },
        "test_policy": "reserved, not used in training or checkpoint selection",
        "requested_timesteps": steps,
        "validation_interval": interval,
        "hyperparameters": HYPERPARAMETERS,
        "selection_order": ["total_tardiness", "makespan", "timestep"],
        "validation_reward_note": "ValidationCallback uses original evaluator reward; selection uses KPIs only.",
        "git": git,
        "environment": collect_environment(),
        "created_at": datetime.now(UTC).isoformat(),
    }
    write_json(output_dir / "training_plan.json", plan)

    torch.set_num_threads(1)
    set_random_seeds(model_seed)
    env = RewardAblationEnv(config, variant=variant, scenario_seed_pool=train_seeds)
    validation = ValidationCallback(output_dir, interval, validation_configs)
    curve = TrainingCurve(output_dir / "training_rewards.csv")

    try:
        model = MaskablePPO(
            "MlpPolicy",
            env,
            seed=model_seed,
            device="cpu",
            verbose=1,
            **HYPERPARAMETERS,
        )
        model.learn(total_timesteps=steps, callback=[validation, curve])
        expected_steps = (
            (steps + HYPERPARAMETERS["n_steps"] - 1) // HYPERPARAMETERS["n_steps"]
        ) * HYPERPARAMETERS["n_steps"]
        if model.num_timesteps != expected_steps:
            raise RuntimeError("Training budget did not match the frozen protocol.")

        history = read_jsonl(output_dir / "validation.jsonl")
        best = min(
            history,
            key=lambda item: (
                item["mean_total_tardiness"],
                item["mean_makespan"],
                item["timestep"],
            ),
        )
        if not validation.best_timestep or best["timestep"] != validation.best_timestep:
            raise RuntimeError("Validation-selected checkpoint is inconsistent.")
        if not history or history[-1]["timestep"] != model.num_timesteps:
            raise RuntimeError("Final validation record is missing.")
        for entry in history:
            episodes = entry["episodes"]
            if len(episodes) != len(val_seeds):
                raise RuntimeError("Incomplete validation episode coverage.")
            actual = Counter(ep["benchmark"]["seed"] for ep in episodes)
            if actual != Counter(val_seeds):
                raise RuntimeError("Unexpected validation seed coverage.")
            if any(not ep["terminated"] or ep["truncated"] for ep in episodes):
                raise RuntimeError("Validation episode failed.")

        training_records = read_jsonl(output_dir / "training_episodes.jsonl")
        if not training_records or any(
            item["scenario_seed"] not in train_seeds for item in training_records
        ):
            raise RuntimeError("Training scenario seed integrity failed.")
        best_path = output_dir / "best_model.zip"
        if not best_path.is_file() or curve.episode == 0:
            raise RuntimeError("Training output is incomplete.")

        artifacts = (
            "training_plan.json",
            "best_model.zip",
            "validation.jsonl",
            "training_episodes.jsonl",
            "training_rewards.csv",
        )
        result = {
            **plan,
            "status": "completed",
            "trained_timesteps": model.num_timesteps,
            "best_timestep": validation.best_timestep,
            "validation_total_tardiness": best["mean_total_tardiness"],
            "validation_makespan": best["mean_makespan"],
            "validation_evaluations": len(history),
            "completed_training_episodes": curve.episode,
            "observation_shape": list(env.observation_space.shape),
            "action_count": int(env.action_space.n),
            "checkpoint": best_path.name,
            "checkpoint_sha256": sha256_file(best_path),
            "files": {name: sha256_file(output_dir / name) for name in artifacts},
            "wall_seconds": perf_counter() - start,
        }
        write_json(output_dir / "protocol.json", result)
        return result
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--official", action="store_true")
    parser.add_argument("--variant", choices=tuple(VARIANTS), required=True)
    parser.add_argument("--seed", choices=MODEL_SEEDS, type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = train(args.variant, args.seed, args.output_dir, smoke=args.smoke)
    print(json.dumps({
        key: result[key]
        for key in (
            "status", "mode", "variant", "model_seed", "trained_timesteps",
            "best_timestep", "validation_evaluations", "completed_training_episodes",
            "validation_total_tardiness", "validation_makespan",
            "checkpoint_sha256", "wall_seconds",
        )
    }, indent=2))


if __name__ == "__main__":
    main()
