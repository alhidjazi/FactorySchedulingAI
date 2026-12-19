"""R06: size-specific PPO training and frozen 5-machine experimental design."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from math import isclose
from pathlib import Path
from statistics import fmean
from time import perf_counter

import torch
from sb3_contrib import MaskablePPO

from agents.train_maskable_ppo import set_random_seeds
from agents.validation_callback import ValidationCallback
from experiments.academic_comparison import reward_ablation as ra
from experiments.academic_comparison.ablation_evaluation import (
    SMOKE_SEEDS as RQ2_EVAL_SMOKE,
)
from experiments.academic_comparison.protocol import (
    PROJECT_ROOT,
    collect_environment,
    collect_git_metadata,
    sha256_file,
)
from experiments.scenarios import (
    MachineBreakdown,
    ScenarioConfig,
    SequenceDependentSetup,
)

JOB_COUNTS = (50, 100)
MACHINE_COUNT = 5
MODEL_SEEDS = (42, 43, 44)
WORKLOAD_LEVELS = {"low": 2.0, "medium": 1.0, "high": 0.5}
DUE_DATE_LEVELS = {"tight": 1.2, "nominal": 1.5, "relaxed": 2.0}
TRAINING_STEPS = 50_000
VALIDATION_INTERVAL = 4_096
SMOKE_STEPS = 1_024
SMOKE_INTERVAL = 512
HYPERPARAMETERS = dict(ra.HYPERPARAMETERS)


def scenario_splits(jobs):
    if jobs not in JOB_COUNTS:
        raise ValueError("Research size must be 50 or 100 jobs.")
    start = 100_000 if jobs == 50 else 110_000
    return {
        "train": range(start, start + 2_000),
        "validation": range(start + 2_000, start + 2_015),
        "test": range(start + 3_000, start + 3_030),
        "smoke_train": range(start + 4_000, start + 4_030),
        "smoke_validation": range(start + 4_100, start + 4_105),
        "smoke_test": range(start + 4_200, start + 4_205),
    }


def validate_seed_protocol():
    """Keep both sizes and all training, validation and test pools disjoint."""
    old_pools = [
        *ra.validate_seed_protocol().values(),
        *ra.SCENARIO_SEEDS.values(),
        ra.PILOT_SEEDS,
        ra.RQ1_TEST_SEEDS,
        ra.RQ1_SMOKE_SEEDS,
        RQ2_EVAL_SMOKE,
        *(pool for jobs in ra.JOB_COUNTS for pool in ra.scenario_splits(jobs).values()),
    ]
    seen = set().union(*old_pools)
    for jobs in JOB_COUNTS:
        for name, pool in scenario_splits(jobs).items():
            if not pool or seen.intersection(pool):
                raise ValueError(f"Scaled seed overlap: {jobs}, {name}")
            seen.update(pool)


def release_window(jobs, workload):
    """Release pressure changes through the arrival window, not operation count."""
    if jobs not in JOB_COUNTS or workload not in WORKLOAD_LEVELS:
        raise ValueError("Unknown size or workload level.")
    medium_window = 20.0 * (jobs / 10) * (3 / MACHINE_COUNT)
    return medium_window * WORKLOAD_LEVELS[workload]


def make_scenario(
    jobs, seed, workload="medium", due_level="nominal", *, machine_id=None,
):
    """Use the same generator and disturbances as RQ2, at five machines."""
    if due_level not in DUE_DATE_LEVELS:
        raise ValueError("Unknown due-date tightness level.")
    return ScenarioConfig(
        scenario_id=f"research_{jobs}x5_{workload}_{due_level}",
        job_count=jobs,
        machine_count=MACHINE_COUNT,
        min_operations=2,
        max_operations=4,
        min_processing_time=3,
        max_processing_time=12,
        max_release_time=release_window(jobs, workload),
        due_date_factor=DUE_DATE_LEVELS[due_level],
        seed=seed,
        breakdown=MachineBreakdown(machine_id, 25.0, 5.0),
        processing_time_uncertainty=0.2,
        setup=SequenceDependentSetup(family_count=3, time_scale=1.0),
    )


def expected_spaces(jobs):
    if jobs not in JOB_COUNTS:
        raise ValueError("Unknown research size.")
    return (jobs * (6 + MACHINE_COUNT) + 6 * MACHINE_COUNT + 1,), jobs * MACHINE_COUNT


def validation_configs(jobs, seeds):
    return [
        make_scenario(jobs, seed, machine_id=f"M{index % MACHINE_COUNT + 1}")
        for index, seed in enumerate(seeds)
    ]


def test_configs(jobs, seeds):
    """Fully cross the three arrival-pressure and three due-date levels.

    Reuse each scenario seed across the nine conditions and all methods.
    The outage machine is balanced across seeds and constant within a block.
    """
    if not seeds or len(seeds) % MACHINE_COUNT or len(set(seeds)) != len(seeds):
        raise ValueError("Test seed count must support balanced outage assignments.")
    return [
        (
            workload,
            due_level,
            make_scenario(
                jobs, seed, workload, due_level,
                machine_id=f"M{index % MACHINE_COUNT + 1}",
            ),
        )
        for index, seed in enumerate(seeds)
        for workload in WORKLOAD_LEVELS
        for due_level in DUE_DATE_LEVELS
    ]


def train(jobs, model_seed, output_dir: Path, *, smoke: bool):
    """Train only on the medium/nominal condition; reserve all nine for testing."""
    validate_seed_protocol()
    if model_seed not in MODEL_SEEDS:
        raise ValueError("Unexpected model seed.")
    splits = scenario_splits(jobs)
    git = collect_git_metadata(PROJECT_ROOT)
    if not smoke and not git["working_tree_clean"]:
        raise RuntimeError("Official scaled training requires a clean Git working tree.")
    train_seeds = splits["smoke_train" if smoke else "train"]
    val_seeds = splits["smoke_validation" if smoke else "validation"]
    steps = SMOKE_STEPS if smoke else TRAINING_STEPS
    interval = SMOKE_INTERVAL if smoke else VALIDATION_INTERVAL
    config = make_scenario(jobs, train_seeds.start)
    val_configs = validation_configs(jobs, val_seeds)
    start = perf_counter()

    output_dir.mkdir(parents=True, exist_ok=False)
    plan = {
        "mode": "smoke" if smoke else "official",
        "job_count": jobs,
        "machine_count": MACHINE_COUNT,
        "variant": "full",
        "reward_weights": dict(zip(ra.COMPONENTS, ra.VARIANTS["full"], strict=True)),
        "reward_definition": ra.REWARD_DEFINITION,
        "model_seed": model_seed,
        "device": "cpu",
        "policy": "MlpPolicy",
        "initialization": "random initialization",
        "train_config": asdict(config),
        "validation_configs": [asdict(item) for item in val_configs],
        "scenario_seeds": {
            "train": {"start": train_seeds.start, "stop": train_seeds.stop},
            "validation": {"start": val_seeds.start, "stop": val_seeds.stop},
            "test": {"start": splits["test"].start, "stop": splits["test"].stop},
        },
        "test_workload_levels": WORKLOAD_LEVELS,
        "test_due_date_levels": DUE_DATE_LEVELS,
        "test_policy": "reserved full factorial; not used in training or selection",
        "requested_timesteps": steps,
        "validation_interval": interval,
        "hyperparameters": HYPERPARAMETERS,
        "selection_order": ["total_tardiness", "makespan", "timestep"],
        "validation_reward_note": "Validation uses original evaluator reward; selection uses KPIs only.",
        "git": git,
        "environment": collect_environment(),
        "created_at": datetime.now(UTC).isoformat(),
    }
    ra.write_json(output_dir / "training_plan.json", plan)

    torch.set_num_threads(1)
    set_random_seeds(model_seed)
    env = ra.RewardAblationEnv(
        config, variant="full", scenario_seed_pool=train_seeds,
    )
    validation = ValidationCallback(output_dir, interval, val_configs)
    curve = ra.TrainingCurve(output_dir / "training_rewards.csv")
    try:
        obs, actions = expected_spaces(jobs)
        if env.observation_space.shape != obs or env.action_space.n != actions:
            raise RuntimeError("Unexpected scaled environment spaces.")

        model = MaskablePPO(
            "MlpPolicy", env, seed=model_seed, device="cpu", verbose=1,
            **HYPERPARAMETERS,
        )
        model.learn(total_timesteps=steps, callback=[validation, curve])
        rollout = HYPERPARAMETERS["n_steps"]
        expected_steps = ((steps + rollout - 1) // rollout) * rollout
        if model.num_timesteps != expected_steps:
            raise RuntimeError("Unexpected training timestep budget.")

        history = ra.read_jsonl(output_dir / "validation.jsonl")
        expected_timeline = list(range(interval, expected_steps, interval)) + [expected_steps]
        if [entry["timestep"] for entry in history] != expected_timeline:
            raise RuntimeError("Unexpected validation timeline.")
        for entry in history:
            episodes = entry["episodes"]
            if Counter(ep["benchmark"]["seed"] for ep in episodes) != Counter(val_seeds):
                raise RuntimeError("Incomplete validation seed coverage.")
            if any(not ep["terminated"] or ep["truncated"] for ep in episodes):
                raise RuntimeError("Validation trajectory did not complete.")
            for metric in ("total_tardiness", "makespan"):
                recomputed = fmean(ep["benchmark"][metric] for ep in episodes)
                if not isclose(
                    recomputed, entry[f"mean_{metric}"], rel_tol=1e-9, abs_tol=1e-9,
                ):
                    raise RuntimeError("Validation score mismatch.")
        best = min(
            history,
            key=lambda row: (
                row["mean_total_tardiness"], row["mean_makespan"], row["timestep"],
            ),
        )
        if validation.best_timestep != best["timestep"]:
            raise RuntimeError("Checkpoint selection mismatch.")

        training_records = ra.read_jsonl(output_dir / "training_episodes.jsonl")
        if not training_records or any(
            row["scenario_seed"] not in train_seeds for row in training_records
        ):
            raise RuntimeError("Training seed leakage.")
        if curve.episode == 0:
            raise RuntimeError("No completed training episodes.")
        checkpoint = output_dir / "best_model.zip"
        if not checkpoint.is_file():
            raise RuntimeError("Missing trained checkpoint.")
        artifacts = (
            "training_plan.json", "best_model.zip", "validation.jsonl",
            "training_episodes.jsonl", "training_rewards.csv",
        )
        result = {
            **plan,
            "status": "completed",
            "trained_timesteps": model.num_timesteps,
            "best_timestep": best["timestep"],
            "validation_total_tardiness": best["mean_total_tardiness"],
            "validation_makespan": best["mean_makespan"],
            "validation_evaluations": len(history),
            "completed_training_episodes": curve.episode,
            "observation_shape": list(obs),
            "action_count": actions,
            "checkpoint": checkpoint.name,
            "checkpoint_sha256": sha256_file(checkpoint),
            "files": {name: sha256_file(output_dir / name) for name in artifacts},
            "wall_seconds": perf_counter() - start,
        }
        ra.write_json(output_dir / "protocol.json", result)
        return result
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--official", action="store_true")
    parser.add_argument("--jobs", type=int, choices=JOB_COUNTS, required=True)
    parser.add_argument("--seed", type=int, choices=MODEL_SEEDS, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = train(args.jobs, args.seed, args.output_dir, smoke=args.smoke)
    print(json.dumps({
        field: result[field]
        for field in (
            "status", "mode", "job_count", "machine_count", "model_seed",
            "trained_timesteps", "best_timestep", "validation_evaluations",
            "completed_training_episodes", "observation_shape", "action_count",
            "validation_total_tardiness", "validation_makespan",
            "checkpoint_sha256", "wall_seconds",
        )
    }, indent=2))


if __name__ == "__main__":
    main()
