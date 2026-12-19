"""R06: held-out factorial evaluation of frozen 50x5 and 100x5 policies."""

import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from functools import partial
from itertools import product
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean, stdev
from time import perf_counter

import numpy as np
from scipy.stats import wilcoxon

from experiments.academic_comparison.robustness import (
    BASELINES,
    METRICS,
    MODEL_SEEDS,
    SCHEDULERS,
    record_result,
    write_csv,
    write_json,
)
from experiments.academic_comparison.statistical_analysis import (
    bootstrap_mean_ci,
    holm_correction,
    paired_effect_size,
)

JOB_COUNTS = (50, 100)
MACHINE_COUNT = 5
WORKLOAD_LEVELS = {"low": 2.0, "medium": 1.0, "high": 0.5}
DUE_DATE_LEVELS = {"tight": 1.2, "nominal": 1.5, "relaxed": 2.0}
CONDITIONS = tuple(product(WORKLOAD_LEVELS, DUE_DATE_LEVELS))
INFERENCE_METRICS = ("total_tardiness", "makespan")
BOOTSTRAP_SEED = 20261222
BOOTSTRAP_RESAMPLES = 20_000
TOLERANCE = 1e-8
REQUIRED_ARTIFACTS = (
    "training_plan.json",
    "best_model.zip",
    "validation.jsonl",
    "training_episodes.jsonl",
    "training_rewards.csv",
)
METHODS = (
    *((scheduler, "") for scheduler in BASELINES),
    *(("PPO", seed) for seed in MODEL_SEEDS),
)


def seed_map(*, official):
    """Keep evaluation smoke seeds separate from the 30 official seeds per size."""
    return {
        jobs: tuple(range(start, start + (30 if official else 5)))
        for jobs, start in zip(
            JOB_COUNTS, (103_000, 113_000) if official else (104_200, 114_200),
            strict=True,
        )
    }


def _check_seeds(seeds_by_size):
    if set(seeds_by_size) != set(JOB_COUNTS):
        raise ValueError("Both factory sizes are required.")
    seen = set()
    for seeds in seeds_by_size.values():
        if (
            not seeds or len(seeds) % MACHINE_COUNT
            or len(set(seeds)) != len(seeds)
            or seen.intersection(seeds)
        ):
            raise ValueError("Invalid or overlapping scenario seed blocks.")
        seen.update(seeds)


def design_fields(jobs, workload, due_level, seed, seeds):
    return {
        "condition": f"{workload}_{due_level}",
        "scenario_id": f"research_{jobs}x5_{workload}_{due_level}",
        "job_count": jobs,
        "machine_count": MACHINE_COUNT,
        "workload": workload,
        "due_level": due_level,
        "seed": seed,
        "release_window": 20.0 * (jobs / 10) * (3 / MACHINE_COUNT)
        * WORKLOAD_LEVELS[workload],
        "due_date_factor": DUE_DATE_LEVELS[due_level],
        "outage_machine": f"M{seeds.index(seed) % MACHINE_COUNT + 1}",
    }


def validate_rows(rows, seeds_by_size):
    """Check exact block coverage, workload pairing and resource accounting."""
    _check_seeds(seeds_by_size)
    expected = {
        (jobs, workload, due_level, seed, scheduler, model_seed)
        for jobs in JOB_COUNTS
        for workload, due_level in CONDITIONS
        for seed in seeds_by_size[jobs]
        for scheduler, model_seed in METHODS
    }
    indexed = {}
    workloads = {}
    for row in rows:
        key = tuple(row[name] for name in (
            "job_count", "workload", "due_level", "seed", "scheduler", "model_seed",
        ))
        if key not in expected or key in indexed:
            raise ValueError(f"Unexpected or duplicate evaluation: {key}")
        jobs, workload, due_level, seed, scheduler, model_seed = key
        design = design_fields(jobs, workload, due_level, seed, seeds_by_size[jobs])
        if any(row.get(name) != value for name, value in design.items()):
            raise ValueError(f"Scenario design mismatch: {key}")
        expected_method = scheduler if scheduler != "PPO" else f"policy_{model_seed}"
        if row["method"] != expected_method:
            raise ValueError(f"Incorrect scheduler or model identity: {key}")
        if row["completed_jobs"] != jobs:
            raise ValueError(f"Incomplete schedule: {key}")
        if any(
            not isfinite(row[metric]) or row[metric] < 0
            for metric in (*METRICS, "machine_busy_time")
        ):
            raise ValueError(f"Invalid metric: {key}")
        if row["makespan"] <= 0 or row["overall_machine_utilization"] > 100 + TOLERANCE:
            raise ValueError(f"Invalid horizon or utilization: {key}")
        capacity = row["makespan"] * MACHINE_COUNT
        accounted = sum(row[name] for name in (
            "machine_busy_time", "machine_setup_time",
            "machine_down_time", "machine_idle_time",
        ))
        if not isclose(capacity, accounted, rel_tol=1e-9, abs_tol=TOLERANCE):
            raise ValueError(f"Machine capacity accounting mismatch: {key}")
        if not isclose(
            row["overall_machine_utilization"],
            100.0 * row["machine_busy_time"] / capacity,
            rel_tol=1e-9, abs_tol=TOLERANCE,
        ):
            raise ValueError(f"Utilization accounting mismatch: {key}")
        expected_down = max(0.0, min(row["makespan"], 30.0) - 25.0)
        if not isclose(
            row["machine_down_time"], expected_down, rel_tol=0, abs_tol=TOLERANCE,
        ):
            raise ValueError(f"Outage duration mismatch: {key}")
        operation_count = row["operation_count"]
        if (
            not isinstance(operation_count, int)
            or not 2 * jobs <= operation_count <= 4 * jobs
        ):
            raise ValueError(f"Invalid operation count: {key}")
        paired_count = workloads.setdefault((jobs, seed), operation_count)
        if paired_count != operation_count:
            raise ValueError(f"Paired workloads differ: {key}")
        indexed[key] = row

    if indexed.keys() != expected:
        raise ValueError("Incomplete evaluation coverage.")
    return indexed


def scenario_means(rows, seeds_by_size):
    """One observation per size, condition, scenario seed and scheduler."""
    indexed = validate_rows(rows, seeds_by_size)
    records = []
    for jobs in JOB_COUNTS:
        for workload, due_level in CONDITIONS:
            for seed in seeds_by_size[jobs]:
                for scheduler in SCHEDULERS:
                    model_seeds = MODEL_SEEDS if scheduler == "PPO" else ("",)
                    block = [
                        indexed[jobs, workload, due_level, seed, scheduler, model_seed]
                        for model_seed in model_seeds
                    ]
                    records.append({
                        **design_fields(jobs, workload, due_level, seed, seeds_by_size[jobs]),
                        "scheduler": scheduler,
                        "model_count": len(model_seeds) if scheduler == "PPO" else 0,
                        "operation_count": block[0]["operation_count"],
                        **{metric: fmean(row[metric] for row in block) for metric in METRICS},
                    })
    return records


def _describe(data, resamples):
    low, high = bootstrap_mean_ci(data, resamples)
    return {
        "n": len(data),
        "mean": float(data.mean()),
        "std": stdev(data),
        "median": float(np.median(data)),
        "minimum": float(data.min()),
        "maximum": float(data.max()),
        "ci95_mean_low": low,
        "ci95_mean_high": high,
    }


def _compare(ppo, baseline, resamples):
    delta = ppo - baseline
    rounded = np.round(delta, 10)
    low, high = bootstrap_mean_ci(delta, resamples)
    p_value = (
        float(wilcoxon(rounded, method="auto").pvalue) if np.any(rounded) else 1.0
    )
    return {
        "paired_seeds": len(delta),
        "ppo_mean": float(ppo.mean()),
        "baseline_mean": float(baseline.mean()),
        "ppo_minus_baseline": float(delta.mean()),
        "relative_difference_pct": (
            float(100 * delta.mean() / baseline.mean()) if baseline.mean() != 0 else None
        ),
        "ci95_low": low,
        "ci95_high": high,
        "p_value": p_value,
        "rank_biserial": paired_effect_size(delta),
        "ppo_wins": int(np.sum(rounded < 0)),
        "ties": int(np.sum(rounded == 0)),
        "ppo_losses": int(np.sum(rounded > 0)),
    }


def _scenario_values(index, jobs, seeds, workload, due_level, scheduler, metric):
    return np.array([
        index[jobs, workload, due_level, seed, scheduler][metric]
        for seed in seeds
    ], dtype=float)


def analyze(rows, seeds_by_size):
    """Condition-specific inference with one global Holm family of 108 tests."""
    scenario = scenario_means(rows, seeds_by_size)
    index = {
        (row["job_count"], row["workload"], row["due_level"], row["seed"], row["scheduler"]): row
        for row in scenario
    }
    raw_index = {
        (
            row["job_count"], row["workload"], row["due_level"], row["seed"],
            row["scheduler"], row["model_seed"],
        ): row
        for row in rows
    }
    descriptive, comparisons, model_summary, contrasts, worst_cases = [], [], [], [], []
    for jobs in JOB_COUNTS:
        seeds = seeds_by_size[jobs]
        resamples = np.random.default_rng(BOOTSTRAP_SEED + jobs).integers(
            len(seeds), size=(BOOTSTRAP_RESAMPLES, len(seeds))
        )

        values = partial(_scenario_values, index, jobs, seeds)

        for workload, due_level in CONDITIONS:
            group = {"job_count": jobs, "workload": workload, "due_level": due_level}
            for scheduler in SCHEDULERS:
                for metric in METRICS:
                    data = values(workload, due_level, scheduler, metric)
                    descriptive.append({
                        **group, "scheduler": scheduler, "metric": metric,
                        **_describe(data, resamples),
                    })
                    if (workload, due_level) != ("medium", "nominal"):
                        delta = data - values("medium", "nominal", scheduler, metric)
                        low, high = bootstrap_mean_ci(delta, resamples)
                        contrasts.append({
                            **group, "scheduler": scheduler, "metric": metric,
                            "reference_workload": "medium",
                            "reference_due_level": "nominal",
                            "paired_seeds": len(seeds),
                            "mean_difference": float(delta.mean()),
                            "ci95_low": low, "ci95_high": high,
                        })
            for model_seed in MODEL_SEEDS:
                for metric in METRICS:
                    data = np.array([
                        raw_index[jobs, workload, due_level, seed, "PPO", model_seed][metric]
                        for seed in seeds
                    ], dtype=float)
                    model_summary.append({
                        **group, "model_seed": model_seed, "metric": metric,
                        **_describe(data, resamples),
                    })
            for baseline in BASELINES:
                for metric in INFERENCE_METRICS:
                    ppo = values(workload, due_level, "PPO", metric)
                    other = values(workload, due_level, baseline, metric)
                    comparisons.append({
                        **group, "baseline": baseline, "metric": metric,
                        **_compare(ppo, other, resamples),
                    })
                ppo = values(workload, due_level, "PPO", "total_tardiness")
                other = values(workload, due_level, baseline, "total_tardiness")
                delta = ppo - other
                position = int(np.argmax(delta))
                worst_cases.append({
                    **group, "baseline": baseline, "seed": seeds[position],
                    "ppo_total_tardiness": float(ppo[position]),
                    "baseline_total_tardiness": float(other[position]),
                    "ppo_minus_baseline": float(delta[position]),
                    "is_ppo_worse": bool(delta[position] > TOLERANCE),
                })

    adjusted = holm_correction([row["p_value"] for row in comparisons])
    for row, p_adjusted in zip(comparisons, adjusted, strict=True):
        row["p_adjusted_holm"] = p_adjusted
        row["significant"] = p_adjusted < 0.05
    return {
        "raw_results.csv": rows,
        "scenario_results.csv": scenario,
        "descriptive_statistics.csv": descriptive,
        "paired_comparisons.csv": comparisons,
        "model_seed_statistics.csv": model_summary,
        "condition_contrasts.csv": contrasts,
        "worst_cases.csv": worst_cases,
    }


def _verify_curve(directory, protocol, train_seeds):
    """Check finite episode returns and applied reward components."""
    with (directory / "training_rewards.csv").open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    if not records or len(records) != protocol["completed_training_episodes"]:
        raise ValueError("Incorrect training episode count.")
    for index, row in enumerate(records, 1):
        if int(row["episode"]) != index or int(row["scenario_seed"]) not in train_seeds:
            raise ValueError("Incorrect training episode identity or seed.")
        costs = sum(float(row[f"cost_{name}"]) for name in (
            "elapsed", "tardiness", "setup", "utilization",
        ))
        value = float(row["episode_return"])
        if not isfinite(value) or not isclose(value, -costs, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError("Training reward accounting mismatch.")


def load_inventory(training_dir):
    """Validate all six official protocols, artifacts and selection histories."""
    from experiments.academic_comparison import reward_ablation as ra
    from experiments.academic_comparison import scaled_research as sr
    from experiments.academic_comparison.protocol import sha256_file

    sr.validate_seed_protocol()
    if (
        sr.JOB_COUNTS != JOB_COUNTS or sr.MODEL_SEEDS != MODEL_SEEDS
        or sr.MACHINE_COUNT != MACHINE_COUNT
        or sr.WORKLOAD_LEVELS != WORKLOAD_LEVELS or sr.DUE_DATE_LEVELS != DUE_DATE_LEVELS
    ):
        raise ValueError("Training and evaluation experimental designs differ.")

    inventory, commits = [], set()
    for jobs in JOB_COUNTS:
        pools = sr.scenario_splits(jobs)
        if (
            tuple(pools["test"]) != seed_map(official=True)[jobs]
            or tuple(pools["smoke_test"]) != seed_map(official=False)[jobs]
        ):
            raise ValueError("Evaluation seed pools differ from the training protocol.")
        expected_splits = {
            name: {"start": pools[name].start, "stop": pools[name].stop}
            for name in ("train", "validation", "test")
        }
        train_config = asdict(sr.make_scenario(jobs, pools["train"].start))
        validation_configs = [
            asdict(config) for config in sr.validation_configs(jobs, pools["validation"])
        ]
        observation, actions = sr.expected_spaces(jobs)
        expected_steps = (
            (sr.TRAINING_STEPS + sr.HYPERPARAMETERS["n_steps"] - 1)
            // sr.HYPERPARAMETERS["n_steps"] * sr.HYPERPARAMETERS["n_steps"]
        )
        timeline = list(range(sr.VALIDATION_INTERVAL, expected_steps, sr.VALIDATION_INTERVAL))
        timeline.append(expected_steps)
        for model_seed in MODEL_SEEDS:
            directory = training_dir / f"{jobs}x5_seed{model_seed}"
            protocol_path = directory / "protocol.json"
            plan_path = directory / "training_plan.json"
            protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
            expected = {
                "status": "completed", "mode": "official", "variant": "full",
                "job_count": jobs, "machine_count": MACHINE_COUNT, "model_seed": model_seed,
                "device": "cpu", "policy": "MlpPolicy",
                "initialization": "random initialization",
                "requested_timesteps": sr.TRAINING_STEPS,
                "trained_timesteps": expected_steps,
                "validation_interval": sr.VALIDATION_INTERVAL,
                "validation_evaluations": len(timeline),
                "checkpoint": "best_model.zip",
                "observation_shape": list(observation), "action_count": actions,
                "scenario_seeds": expected_splits,
                "train_config": train_config,
                "validation_configs": validation_configs,
                "test_workload_levels": WORKLOAD_LEVELS,
                "test_due_date_levels": DUE_DATE_LEVELS,
                "selection_order": ["total_tardiness", "makespan", "timestep"],
                "hyperparameters": sr.HYPERPARAMETERS,
                "reward_definition": ra.REWARD_DEFINITION,
                "reward_weights": dict(zip(ra.COMPONENTS, ra.VARIANTS["full"], strict=True)),
            }
            if any(protocol.get(key) != value for key, value in expected.items()):
                raise ValueError(f"Training protocol mismatch: {directory}")
            if not protocol["git"]["working_tree_clean"]:
                raise ValueError("Unofficial training working tree.")
            commits.add(protocol["git"]["commit"])
            if set(protocol["files"]) != set(REQUIRED_ARTIFACTS):
                raise ValueError("Incomplete training artifact inventory.")
            for name in REQUIRED_ARTIFACTS:
                if sha256_file(directory / name) != protocol["files"][name]:
                    raise ValueError(f"Training artifact checksum mismatch: {directory / name}")
            if protocol["checkpoint_sha256"] != protocol["files"]["best_model.zip"]:
                raise ValueError("Checkpoint checksum metadata mismatch.")
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            if any(protocol.get(key) != value for key, value in plan.items()):
                raise ValueError("Training plan and final protocol differ.")

            history = ra.read_jsonl(directory / "validation.jsonl")
            if [item["timestep"] for item in history] != timeline:
                raise ValueError("Incorrect validation timeline.")
            for entry in history:
                episodes = entry["episodes"]
                if Counter(ep["benchmark"]["seed"] for ep in episodes) != Counter(pools["validation"]):
                    raise ValueError("Incorrect validation seed coverage.")
                if any(not ep["terminated"] or ep["truncated"] for ep in episodes):
                    raise ValueError("Incomplete validation trajectory.")
                for metric in INFERENCE_METRICS:
                    recomputed = fmean(ep["benchmark"][metric] for ep in episodes)
                    if not isclose(recomputed, entry[f"mean_{metric}"], rel_tol=1e-9, abs_tol=1e-9):
                        raise ValueError("Validation score mismatch.")
            best = min(history, key=lambda row: (
                row["mean_total_tardiness"], row["mean_makespan"], row["timestep"],
            ))
            if best["timestep"] != protocol["best_timestep"]:
                raise ValueError("Incorrect validation-selected checkpoint.")
            for metric in INFERENCE_METRICS:
                if not isclose(
                    best[f"mean_{metric}"], protocol[f"validation_{metric}"],
                    rel_tol=1e-9, abs_tol=1e-9,
                ):
                    raise ValueError("Best validation score mismatch.")
            training_records = ra.read_jsonl(directory / "training_episodes.jsonl")
            if not training_records or any(
                row["scenario_seed"] not in pools["train"] for row in training_records
            ):
                raise ValueError("Training seed contamination.")
            _verify_curve(directory, protocol, pools["train"])
            inventory.append({
                "job_count": jobs, "machine_count": MACHINE_COUNT, "model_seed": model_seed,
                "checkpoint_path": str(directory / "best_model.zip"),
                "checkpoint_sha256": protocol["checkpoint_sha256"],
                "protocol_sha256": sha256_file(protocol_path),
                "best_timestep": protocol["best_timestep"],
                "trained_timesteps": protocol["trained_timesteps"],
                "training_commit": protocol["git"]["commit"],
                "validation_total_tardiness": best["mean_total_tardiness"],
                "validation_makespan": best["mean_makespan"],
            })
    if len(commits) != 1:
        raise ValueError("Training models have different source commits.")
    return inventory


def record_evaluation(rows, workload, due_level, config, result, engine, *, model_seed=None):
    """Use the shared event-level audit and record the exact factorial condition."""
    record_result(
        rows, f"{workload}_{due_level}", config, result, engine, model_seed=model_seed,
    )
    rows[-1].update(
        scenario_id=config.scenario_id,
        workload=workload,
        due_level=due_level,
        release_window=config.max_release_time,
        due_date_factor=config.due_date_factor,
    )


def run_experiment(training_dir: Path, output_dir: Path, *, official: bool):
    """Evaluate the same frozen size-specific policies on every held-out block."""
    import torch
    from sb3_contrib import MaskablePPO

    from agents.evaluate_maskable_ppo import evaluate_episode
    from experiments.academic_comparison import scaled_research as sr
    from experiments.academic_comparison.protocol import (
        PROJECT_ROOT,
        collect_environment,
        collect_git_metadata,
        sha256_file,
    )
    from experiments.benchmark import run_benchmark

    start = perf_counter()
    git = collect_git_metadata(PROJECT_ROOT)
    if official and not git["working_tree_clean"]:
        raise RuntimeError("Official evaluation requires a clean working tree.")
    training_dir = training_dir.resolve()
    inventory = load_inventory(training_dir)
    seeds = seed_map(official=official)
    scenarios = [
        (jobs, workload, due_level, config)
        for jobs in JOB_COUNTS
        for workload, due_level, config in sr.test_configs(jobs, seeds[jobs])
    ]
    output_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "mode": "official" if official else "smoke",
        "created_at": datetime.now(UTC).isoformat(),
        "git": git,
        "environment": collect_environment(),
        "training_directory": str(training_dir),
        "models": inventory,
        "scenario_seeds_by_size": {str(jobs): list(pool) for jobs, pool in seeds.items()},
        "job_counts": JOB_COUNTS,
        "machine_count": MACHINE_COUNT,
        "workload_levels": WORKLOAD_LEVELS,
        "due_date_levels": DUE_DATE_LEVELS,
        "scenarios": [
            {"job_count": jobs, "workload": workload, "due_level": due_level, "config": asdict(config)}
            for jobs, workload, due_level, config in scenarios
        ],
        "device": "cpu",
        "deterministic": True,
        "inference_unit": "scenario seed within size and condition, conditional on three fixed model seeds",
        "ppo_aggregation": "equal-weight three frozen policies per size, not a deployed ensemble",
        "statistical_direction": "PPO minus baseline; negative favors PPO for both inference metrics",
        "inference_metrics": INFERENCE_METRICS,
        "alpha": 0.05,
        "holm_family": "108 tests across both sizes, nine conditions, three baselines and two metrics",
        "bootstrap_seed_by_size": {str(jobs): BOOTSTRAP_SEED + jobs for jobs in JOB_COUNTS},
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "confidence_interval": "unadjusted percentile 95% CI over paired scenario blocks",
        "idle_definition": "capacity minus productive processing, setup and downtime",
        "training_condition": "medium workload, nominal due-date factor only; no test adaptation",
    }
    write_json(output_dir / "manifest.json", manifest)

    torch.set_num_threads(1)
    models = {}
    for item in inventory:
        checkpoint = Path(item["checkpoint_path"])
        if sha256_file(checkpoint) != item["checkpoint_sha256"]:
            raise ValueError("Checkpoint changed after inventory validation.")
        model = MaskablePPO.load(checkpoint, device="cpu")
        jobs, model_seed = item["job_count"], item["model_seed"]
        observation, actions = sr.expected_spaces(jobs)
        if (
            model.num_timesteps != item["best_timestep"]
            or model.observation_space.shape != observation
            or model.action_space.n != actions
        ):
            raise ValueError("Loaded checkpoint does not match its training protocol.")
        models[jobs, model_seed] = model

    rows = []
    for position, (jobs, workload, due_level, config) in enumerate(scenarios, 1):
        record = partial(record_evaluation, rows, workload, due_level, config)
        run_benchmark(config, on_complete=record)
        for model_seed in MODEL_SEEDS:
            episode = evaluate_episode(
                models[jobs, model_seed], config,
                on_complete=partial(record, model_seed=model_seed),
            )
            if not episode.terminated or episode.truncated:
                raise RuntimeError(f"PPO trajectory incomplete: {jobs}, {config.seed}, {model_seed}")
        print(
            f"[{position:03d}/{len(scenarios):03d}] "
            f"{jobs}x5 {workload}/{due_level} seed={config.seed}: 6 runs",
            flush=True,
        )

    artifacts = analyze(rows, seeds)
    for name, records in artifacts.items():
        write_csv(output_dir / name, records)
    files = {
        name: {
            "sha256": sha256_file(output_dir / name),
            "size_bytes": (output_dir / name).stat().st_size,
        }
        for name in ("manifest.json", *artifacts)
    }
    summary = {
        "status": "completed",
        "mode": manifest["mode"],
        "source_commit": git["commit"],
        "training_commit": inventory[0]["training_commit"],
        "counts": {
            "models": len(models),
            "sizes": len(JOB_COUNTS),
            "conditions_per_size": len(CONDITIONS),
            "seeds_per_condition": len(seeds[JOB_COUNTS[0]]),
            "paired_scenario_blocks": len(scenarios),
            "baseline": len(scenarios) * len(BASELINES),
            "ppo": len(scenarios) * len(MODEL_SEEDS),
            "total": len(rows),
            **{name.removesuffix(".csv"): len(records) for name, records in artifacts.items()},
        },
        "files": files,
        "pipeline_wall_seconds": perf_counter() - start,
    }
    temporary = output_dir / ".summary.tmp"
    write_json(temporary, summary)
    temporary.replace(output_dir / "summary.json")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--official", action="store_true")
    parser.add_argument("--training-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(
        run_experiment(args.training_dir, args.output_dir, official=args.official),
        indent=2,
    ))


if __name__ == "__main__":
    main()
