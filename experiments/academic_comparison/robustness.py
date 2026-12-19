"""RQ1 paired dynamic robustness evaluation using three frozen PPO policies."""

import argparse
import csv
import json
import random
from dataclasses import asdict, replace
from datetime import UTC, datetime
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean, stdev
from time import perf_counter

import numpy as np
from scipy.stats import wilcoxon

from experiments.academic_comparison.statistical_analysis import (
    bootstrap_mean_ci,
    holm_correction,
    paired_effect_size,
)

BASELINES = ("FIFO", "SPT", "EDD")
MODEL_SEEDS = (42, 43, 44)
POLICIES = tuple(f"policy_{seed}" for seed in MODEL_SEEDS)
METHODS = (*BASELINES, *POLICIES)
SCHEDULERS = (*BASELINES, "PPO")
CONDITIONS = {
    "control": (0, 0, 0),
    "outage": (1, 0, 0),
    "uncertainty": (0, 1, 0),
    "setup": (0, 0, 1),
    "outage_uncertainty": (1, 1, 0),
    "outage_setup": (1, 0, 1),
    "uncertainty_setup": (0, 1, 1),
    "combined": (1, 1, 1),
    "unseen_job_mix": (1, 1, 1),
}
TEST_SEEDS = tuple(range(80_000, 80_030))
SMOKE_SEEDS = (80_030, 80_031, 80_032)
ASSIGNMENT_SEED = 20261219
BOOTSTRAP_SEED = 20261220
BOOTSTRAP_RESAMPLES = 20_000
METRICS = (
    "total_tardiness",
    "makespan",
    "mean_flow_time",
    "overall_machine_utilization",
    "machine_setup_time",
    "machine_idle_time",
    "machine_down_time",
    "setup_count",
    "job_tardiness_p90",
)
INFERENCE_METRICS = ("total_tardiness", "makespan")
TOLERANCE = 1e-8


def outage_assignments(seeds):
    """Balance outage machines independently of the scheduler."""
    if not seeds or len(seeds) % 3 or len(set(seeds)) != len(seeds):
        raise ValueError("Unique scenario seeds must be divisible into three groups.")
    machines = ["M1", "M2", "M3"] * (len(seeds) // 3)
    random.Random(ASSIGNMENT_SEED).shuffle(machines)
    return dict(zip(seeds, machines, strict=True))


def make_scenario(seed, machine_id, condition):
    """Keep observation/action sizes unchanged in the unseen job mix."""
    from scripts.phase_11_4_pilot import make_config

    source_condition = "combined" if condition == "unseen_job_mix" else condition
    config = make_config(seed, machine_id, source_condition)
    if condition == "unseen_job_mix":
        # Standard: 2-4 operations; novel mix: 3-4 operations.
        # Keeping max_operations fixed also preserves the observation time scale.
        config = replace(config, min_operations=3)
    return config


def machine_accounting(machines, makespan, breakdown):
    """Account for disjoint busy/setup/down/idle capacity within [0, makespan]."""
    if not isfinite(makespan) or makespan <= 0 or not machines:
        raise ValueError("Invalid scheduling horizon or machine collection.")
    busy = setup = down = idle = 0.0
    for machine_id, machine in machines.items():
        busy_time = float(machine.total_busy_time)
        setup_time = float(machine.total_setup_time)
        down_time = 0.0
        if breakdown is not None and machine_id == breakdown.machine_id:
            down_time = max(
                0.0,
                min(makespan, breakdown.breakdown_time + breakdown.repair_time)
                - breakdown.breakdown_time,
            )
        values = (busy_time, setup_time, down_time)
        if any(not isfinite(value) or value < 0 for value in values):
            raise ValueError("Invalid machine time counter.")
        idle_time = makespan - sum(values)
        if idle_time < -TOLERANCE:
            raise ValueError(f"Machine capacity exceeded: {machine_id}")
        busy += busy_time
        setup += setup_time
        down += down_time
        idle += max(0.0, idle_time)
    return {
        "machine_busy_time": busy,
        "machine_setup_time": setup,
        "machine_down_time": down,
        "machine_idle_time": idle,
        "overall_machine_utilization": 100.0 * busy / (len(machines) * makespan),
    }


def record_result(rows, condition, config, result, engine, *, model_seed=None):
    """Reuse the existing event-level audit, then add capacity and provenance."""
    from scripts.phase_11_4_pilot import record_run

    record_run(rows, condition, config, result, engine, model_seed=model_seed)
    row = rows[-1]
    if row["seed"] != config.seed:
        raise ValueError("Unexpected scenario seed.")
    accounting = machine_accounting(
        engine.factory.machines, result.makespan, config.breakdown
    )
    if not isclose(
        accounting["machine_setup_time"],
        row["machine_setup_time"],
        rel_tol=0,
        abs_tol=TOLERANCE,
    ):
        raise ValueError("Setup accounting differs from the event audit.")
    if not isclose(
        accounting["overall_machine_utilization"],
        result.overall_machine_utilization,
        rel_tol=0,
        abs_tol=TOLERANCE,
    ):
        raise ValueError("Utilization accounting differs from benchmark metrics.")
    row.update(accounting)
    row.update(
        scheduler=result.scheduler,
        model_seed="" if model_seed is None else model_seed,
        operation_count=sum(len(job.operations) for job in engine.factory.jobs.values()),
        job_count=config.job_count,
        machine_count=config.machine_count,
        min_operations=config.min_operations,
        max_operations=config.max_operations,
    )


def validate_rows(rows, seeds):
    """Reject missing, duplicate, invalid, or unpaired results."""
    expected = {
        (condition, seed, method)
        for condition in CONDITIONS
        for seed in seeds
        for method in METHODS
    }
    indexed = {}
    for row in rows:
        key = (row["condition"], row["seed"], row["method"])
        if key in indexed or key not in expected:
            raise ValueError(f"Unexpected or duplicate run: {key}")
        if row["completed_jobs"] != 10:
            raise ValueError(f"Incomplete job set: {key}")
        if any(not isfinite(row[metric]) or row[metric] < 0 for metric in METRICS):
            raise ValueError(f"Invalid metric: {key}")
        if row["makespan"] <= 0 or row["overall_machine_utilization"] > 100 + TOLERANCE:
            raise ValueError(f"Invalid horizon or utilization: {key}")
        indexed[key] = row
    if indexed.keys() != expected:
        raise ValueError("Result coverage is incomplete.")
    for condition in CONDITIONS:
        for seed in seeds:
            block = [indexed[condition, seed, method] for method in METHODS]
            counts = {row["operation_count"] for row in block}
            minimum = 30 if condition == "unseen_job_mix" else 20
            if len(counts) != 1 or not minimum <= next(iter(counts)) <= 40:
                raise ValueError("Paired workloads do not match.")
    return indexed


def scenario_means(rows, seeds):
    """Use one observation per seed and scheduler, averaging three PPO policies."""
    indexed = validate_rows(rows, seeds)
    results = []
    for condition in CONDITIONS:
        for seed in seeds:
            for scheduler in SCHEDULERS:
                methods = POLICIES if scheduler == "PPO" else (scheduler,)
                results.append(
                    {
                        "condition": condition,
                        "seed": seed,
                        "scheduler": scheduler,
                        "model_count": len(methods) if scheduler == "PPO" else 0,
                        **{
                            metric: fmean(
                                indexed[condition, seed, method][metric]
                                for method in methods
                            )
                            for metric in METRICS
                        },
                    }
                )
    return results


def analyze(rows, seeds):
    """Produce scenario-level estimates, paired tests, stress and failure cases."""
    scenario = scenario_means(rows, seeds)
    index = {
        (row["condition"], row["seed"], row["scheduler"]): row for row in scenario
    }
    resamples = np.random.default_rng(BOOTSTRAP_SEED).integers(
        len(seeds), size=(BOOTSTRAP_RESAMPLES, len(seeds))
    )

    def values(condition, scheduler, metric):
        return np.array(
            [index[condition, seed, scheduler][metric] for seed in seeds], dtype=float
        )

    descriptive = []
    comparisons = []
    degradation = []
    failures = []
    for condition in CONDITIONS:
        for scheduler in SCHEDULERS:
            for metric in METRICS:
                data = values(condition, scheduler, metric)
                descriptive.append(
                    {
                        "condition": condition,
                        "scheduler": scheduler,
                        "metric": metric,
                        "n": len(seeds),
                        "mean": float(data.mean()),
                        "std": stdev(data),
                        "median": float(np.median(data)),
                        "minimum": float(data.min()),
                        "maximum": float(data.max()),
                    }
                )
                if condition != "control":
                    reference = "combined" if condition == "unseen_job_mix" else "control"
                    delta = data - values(reference, scheduler, metric)
                    low, high = bootstrap_mean_ci(delta, resamples)
                    degradation.append(
                        {
                            "condition": condition,
                            "reference": reference,
                            "scheduler": scheduler,
                            "metric": metric,
                            "n": len(seeds),
                            "mean_difference": float(delta.mean()),
                            "ci95_low": low,
                            "ci95_high": high,
                        }
                    )
        for metric in INFERENCE_METRICS:
            ppo = values(condition, "PPO", metric)
            for baseline in BASELINES:
                other = values(condition, baseline, metric)
                delta = ppo - other
                rounded = np.round(delta, 10)
                p_value = (
                    float(wilcoxon(rounded, method="auto").pvalue)
                    if np.any(rounded)
                    else 1.0
                )
                low, high = bootstrap_mean_ci(delta, resamples)
                comparisons.append(
                    {
                        "condition": condition,
                        "metric": metric,
                        "baseline": baseline,
                        "paired_seeds": len(seeds),
                        "ppo_mean": float(ppo.mean()),
                        "baseline_mean": float(other.mean()),
                        "ppo_minus_baseline": float(delta.mean()),
                        "ci95_low": low,
                        "ci95_high": high,
                        "p_value": p_value,
                        "rank_biserial": paired_effect_size(delta),
                        "ppo_wins": int(np.sum(rounded < 0)),
                        "ties": int(np.sum(rounded == 0)),
                        "ppo_losses": int(np.sum(rounded > 0)),
                    }
                )
        # Preserve the worst positive tardiness gap for each baseline and condition.
        for baseline in BASELINES:
            delta = (
                values(condition, "PPO", "total_tardiness")
                - values(condition, baseline, "total_tardiness")
            )
            position = int(np.argmax(delta))
            failures.append(
                {
                    "condition": condition,
                    "baseline": baseline,
                    "seed": seeds[position],
                    "ppo_total_tardiness": index[
                        condition, seeds[position], "PPO"
                    ]["total_tardiness"],
                    "baseline_total_tardiness": index[
                        condition, seeds[position], baseline
                    ]["total_tardiness"],
                    "ppo_minus_baseline": float(delta[position]),
                    "is_ppo_worse": bool(delta[position] > TOLERANCE),
                }
            )
    adjusted = holm_correction([row["p_value"] for row in comparisons])
    for row, p_adjusted in zip(comparisons, adjusted, strict=True):
        row["p_adjusted_holm"] = p_adjusted
        row["significant"] = p_adjusted < 0.05
    return {
        "scenario_results.csv": scenario,
        "descriptive_statistics.csv": descriptive,
        "paired_comparisons.csv": comparisons,
        "stress_degradation.csv": degradation,
        "worst_cases.csv": failures,
    }


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_experiment(output_dir: Path, *, official: bool):
    """Evaluate all scheduled blocks; publish completed status only after validation."""
    from functools import partial

    import torch
    from sb3_contrib import MaskablePPO

    from agents.evaluate_maskable_ppo import evaluate_episode
    from experiments.academic_comparison.protocol import (
        PROJECT_ROOT,
        build_manifest,
        sha256_file,
    )
    from experiments.benchmark import run_benchmark
    from experiments.seed_splits import SCENARIO_SEEDS
    from scripts.phase_11_4_pilot import PILOT_SEEDS, summarize_interactions
    from scripts.phase_11_5_train import JOB_COUNTS, scenario_splits

    seeds = TEST_SEEDS if official else SMOKE_SEEDS
    excluded = [
        *SCENARIO_SEEDS.values(),
        PILOT_SEEDS,
        *(split for jobs in JOB_COUNTS for split in scenario_splits(jobs).values()),
    ]
    if any(set(seeds).intersection(split) for split in excluded):
        raise ValueError("Evaluation seeds overlap a previous experimental split.")

    start = perf_counter()
    source = build_manifest(PROJECT_ROOT)
    if official and not source["git"]["working_tree_clean"]:
        raise RuntimeError("Official evaluation requires a clean working tree.")
    metadata = {model["model_seed"]: model for model in source["models"]}
    if set(metadata) != set(MODEL_SEEDS):
        raise ValueError("Incorrect frozen checkpoint inventory.")
    assignments = outage_assignments(seeds)
    scenarios = [
        (condition, seed, make_scenario(seed, assignments[seed], condition))
        for seed in seeds
        for condition in CONDITIONS
    ]

    output_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "mode": "official" if official else "smoke",
        "created_at": datetime.now(UTC).isoformat(),
        "git": source["git"],
        "environment": source["environment"],
        "models": source["models"],
        "seeds": list(seeds),
        "conditions": CONDITIONS,
        "outage_assignment_seed": ASSIGNMENT_SEED,
        "outage_assignments": assignments,
        "scenarios": [
            {"condition": condition, "config": asdict(config)}
            for condition, _, config in scenarios
        ],
        "device": "cpu",
        "deterministic": True,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "inference_metrics": INFERENCE_METRICS,
        "holm_family": "54 PPO-baseline tests across nine conditions and two metrics",
        "ppo_aggregation": "equal-weight three frozen policies per scenario seed",
        "idle_definition": "machine capacity minus processing, setup, and downtime",
        "unseen_job_mix": "combined disturbances with operations per job changed to 3-4",
    }
    write_json(output_dir / "manifest.json", manifest)
    torch.set_num_threads(1)
    models = {}
    for seed, model_metadata in metadata.items():
        checkpoint = Path(model_metadata["checkpoint_path"])
        if not checkpoint.is_absolute():
            checkpoint = PROJECT_ROOT / checkpoint
        if sha256_file(checkpoint) != model_metadata["sha256"]:
            raise ValueError("Frozen checkpoint checksum mismatch.")
        model = MaskablePPO.load(checkpoint, device="cpu")
        if model.num_timesteps != model_metadata["best_timestep"]:
            raise ValueError("Unexpected checkpoint timestep.")
        models[seed] = model

    rows = []
    for position, (condition, seed, config) in enumerate(scenarios, 1):
        record = partial(record_result, rows, condition, config)
        run_benchmark(config, on_complete=record)
        for model_seed, model in models.items():
            episode = evaluate_episode(
                model, config, on_complete=partial(record, model_seed=model_seed)
            )
            if not episode.terminated or episode.truncated:
                raise RuntimeError(f"PPO did not complete: {condition}, {seed}, {model_seed}")
        print(
            f"[{position:03d}/{len(scenarios):03d}] {condition} seed={seed}",
            flush=True,
        )

    artifacts = analyze(rows, seeds)
    artifacts["raw_results.csv"] = rows
    artifacts["factorial_effects.csv"] = summarize_interactions(
        rows, seeds=seeds, bootstrap_seed=BOOTSTRAP_SEED
    )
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
        "source_commit": source["git"]["commit"],
        "counts": {
            "conditions": len(CONDITIONS),
            "seeds_per_condition": len(seeds),
            "baseline": len(scenarios) * len(BASELINES),
            "ppo": len(scenarios) * len(MODEL_SEEDS),
            "total": len(rows),
            "scenario_results": len(artifacts["scenario_results.csv"]),
            "paired_comparisons": len(artifacts["paired_comparisons.csv"]),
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
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run_experiment(args.output_dir, official=args.official), indent=2))


if __name__ == "__main__":
    main()
