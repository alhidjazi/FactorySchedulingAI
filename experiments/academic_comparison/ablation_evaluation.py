"""RQ2 held-out evaluation of the 12 validation-selected reward ablations."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from functools import partial
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean, stdev
from time import perf_counter

import numpy as np
from scipy.stats import wilcoxon

from experiments.academic_comparison.robustness import (
    BASELINES,
    METRICS,
    record_result,
    write_csv,
    write_json,
)
from experiments.academic_comparison.statistical_analysis import (
    bootstrap_mean_ci,
    holm_correction,
    paired_effect_size,
)

VARIANTS = ("full", "no_tardiness", "no_setup", "no_utilization")
MODEL_SEEDS = (42, 43, 44)
GROUPS = (*BASELINES, *VARIANTS)
TEST_SEEDS = tuple(range(93_000, 93_030))
SMOKE_SEEDS = (94_200, 94_201, 94_202)
INFERENCE_METRICS = (
    "total_tardiness",
    "machine_setup_time",
    "overall_machine_utilization",
    "makespan",
)
BOOTSTRAP_SEED = 20261221
BOOTSTRAP_RESAMPLES = 20_000
REQUIRED_ARTIFACTS = (
    "training_plan.json",
    "best_model.zip",
    "validation.jsonl",
    "training_episodes.jsonl",
    "training_rewards.csv",
)


def validate_rows(rows, seeds):
    """Enforce a complete paired 15-run block for every scenario."""
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Expected at least two unique scenario seeds.")
    expected = {
        (seed, baseline, "") for seed in seeds for baseline in BASELINES
    } | {
        (seed, variant, model_seed)
        for seed in seeds
        for variant in VARIANTS
        for model_seed in MODEL_SEEDS
    }
    indexed = {}
    for row in rows:
        key = (row["seed"], row["group"], row["model_seed"])
        if key not in expected or key in indexed:
            raise ValueError(f"Unexpected or duplicate evaluation: {key}")
        if row["completed_jobs"] != 10:
            raise ValueError("Incomplete schedule.")
        if row["job_count"] != 10 or row["machine_count"] != 3:
            raise ValueError("Unexpected scenario dimensions.")
        if any(not isfinite(row[metric]) or row[metric] < 0 for metric in METRICS):
            raise ValueError("Invalid metric value.")
        if row["makespan"] <= 0 or row["overall_machine_utilization"] > 100 + 1e-8:
            raise ValueError("Invalid horizon or utilization.")
        capacity = row["makespan"] * row["machine_count"]
        accounted = sum(
            row[key] for key in (
                "machine_busy_time", "machine_setup_time",
                "machine_down_time", "machine_idle_time",
            )
        )
        if not isclose(capacity, accounted, rel_tol=1e-9, abs_tol=1e-8):
            raise ValueError("Machine capacity accounting mismatch.")
        indexed[key] = row

    if indexed.keys() != expected:
        raise ValueError("Incomplete evaluation coverage.")
    for seed in seeds:
        block = [row for key, row in indexed.items() if key[0] == seed]
        workloads = {row["operation_count"] for row in block}
        if len(workloads) != 1 or not 20 <= next(iter(workloads)) <= 40:
            raise ValueError("Paired workloads differ.")
    return indexed


def scenario_means(rows, seeds):
    """Average the three fixed training seeds within each scenario, not across seeds."""
    indexed = validate_rows(rows, seeds)
    return [
        {
            "seed": seed,
            "group": group,
            "model_count": 3 if group in VARIANTS else 0,
            **{
                metric: fmean(
                    indexed[seed, group, model_seed][metric]
                    for model_seed in (MODEL_SEEDS if group in VARIANTS else ("",))
                )
                for metric in METRICS
            },
        }
        for seed in seeds
        for group in GROUPS
    ]


def analyze(rows, seeds):
    """Paired scenario-block inference plus model-seed sensitivity summaries."""
    scenario = scenario_means(rows, seeds)
    index = {(row["seed"], row["group"]): row for row in scenario}
    raw_index = {(row["seed"], row["group"], row["model_seed"]): row for row in rows}
    resamples = np.random.default_rng(BOOTSTRAP_SEED).integers(
        len(seeds), size=(BOOTSTRAP_RESAMPLES, len(seeds))
    )

    def values(group, metric):
        return np.array([index[seed, group][metric] for seed in seeds], dtype=float)

    descriptive = []
    for group in GROUPS:
        for metric in METRICS:
            data = values(group, metric)
            descriptive.append({
                "group": group,
                "metric": metric,
                "n": len(seeds),
                "mean": float(data.mean()),
                "std": stdev(data),
                "median": float(np.median(data)),
                "minimum": float(data.min()),
                "maximum": float(data.max()),
            })

    comparisons = []
    for variant in VARIANTS[1:]:
        for metric in INFERENCE_METRICS:
            full = values("full", metric)
            removed = values(variant, metric)
            delta = removed - full
            rounded = np.round(delta, 10)
            higher_is_better = metric == "overall_machine_utilization"
            wins = rounded > 0 if higher_is_better else rounded < 0
            losses = rounded < 0 if higher_is_better else rounded > 0
            p_value = (
                float(wilcoxon(rounded, method="auto").pvalue)
                if np.any(rounded)
                else 1.0
            )
            low, high = bootstrap_mean_ci(delta, resamples)
            comparisons.append({
                "variant": variant,
                "metric": metric,
                "direction": "higher" if higher_is_better else "lower",
                "paired_seeds": len(seeds),
                "full_mean": float(full.mean()),
                "removed_mean": float(removed.mean()),
                "removed_minus_full": float(delta.mean()),
                "ci95_low": low,
                "ci95_high": high,
                "p_value": p_value,
                "rank_biserial": paired_effect_size(delta),
                "removed_wins": int(np.sum(wins)),
                "ties": int(np.sum(rounded == 0)),
                "removed_losses": int(np.sum(losses)),
            })

    adjusted = holm_correction([row["p_value"] for row in comparisons])
    for row, p_adjusted in zip(comparisons, adjusted, strict=True):
        row["p_adjusted_holm"] = p_adjusted
        row["significant"] = p_adjusted < 0.05

    model_summary = [
        {
            "variant": variant,
            "model_seed": model_seed,
            "metric": metric,
            "n": len(seeds),
            "mean": fmean(raw_index[seed, variant, model_seed][metric] for seed in seeds),
        }
        for variant in VARIANTS
        for model_seed in MODEL_SEEDS
        for metric in METRICS
    ]
    seed_contrasts = [
        {
            "variant": variant,
            "model_seed": model_seed,
            "metric": metric,
            "removed_minus_full": fmean(
                raw_index[seed, variant, model_seed][metric]
                - raw_index[seed, "full", model_seed][metric]
                for seed in seeds
            ),
        }
        for variant in VARIANTS[1:]
        for model_seed in MODEL_SEEDS
        for metric in INFERENCE_METRICS
    ]

    return {
        "scenario_results.csv": scenario,
        "descriptive_statistics.csv": descriptive,
        "paired_comparisons.csv": comparisons,
        "model_seed_statistics.csv": model_summary,
        "model_seed_contrasts.csv": seed_contrasts,
        "raw_results.csv": rows,
    }


def load_inventory(training_dir):
    """Verify the original training artifacts and validation selection before inference."""
    from experiments.academic_comparison import reward_ablation as ra
    from experiments.academic_comparison.protocol import sha256_file

    if tuple(ra.VARIANTS) != VARIANTS or tuple(ra.TEST_SEEDS) != TEST_SEEDS:
        raise ValueError("Training and evaluation protocols do not match.")
    pools = ra.validate_seed_protocol()
    if any(set(SMOKE_SEEDS).intersection(pool) for pool in pools.values()):
        raise ValueError("Evaluation smoke seeds overlap training protocol.")

    inventory = []
    commits = set()
    expected_splits = {
        name: {"start": pools[name].start, "stop": pools[name].stop}
        for name in ("train", "validation", "test")
    }
    expected_validation = [asdict(config) for config in ra.evaluation_configs(ra.VALIDATION_SEEDS)]
    expected_train_config = asdict(ra.make_config(ra.TRAIN_SEEDS.start, None, "combined"))
    expected_timesteps = list(range(4_096, 50_176, 4_096)) + [50_176]
    for variant in VARIANTS:
        for model_seed in MODEL_SEEDS:
            directory = training_dir / f"{variant}_seed{model_seed}"
            protocol_path = directory / "protocol.json"
            protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
            expected = {
                "status": "completed",
                "mode": "official",
                "variant": variant,
                "model_seed": model_seed,
                "requested_timesteps": 50_000,
                "trained_timesteps": 50_176,
                "validation_evaluations": 13,
                "checkpoint": "best_model.zip",
                "observation_shape": [109],
                "action_count": 30,
                "scenario_seeds": expected_splits,
                "train_config": expected_train_config,
                "device": "cpu",
                "policy": "MlpPolicy",
                "initialization": "random initialization",
                "validation_interval": 4096,
                "selection_order": ["total_tardiness", "makespan", "timestep"],
                "validation_configs": expected_validation,
                "hyperparameters": ra.HYPERPARAMETERS,
                "reward_definition": ra.REWARD_DEFINITION,
                "reward_weights": dict(zip(ra.COMPONENTS, ra.VARIANTS[variant], strict=True)),
            }
            if any(protocol.get(key) != value for key, value in expected.items()):
                raise ValueError(f"Training protocol mismatch: {directory}")
            if not protocol["git"]["working_tree_clean"]:
                raise ValueError("Unofficial training working tree.")
            commits.add(protocol["git"]["commit"])
            if set(protocol["files"]) != set(REQUIRED_ARTIFACTS):
                raise ValueError("Training artifact inventory is incomplete.")
            for name in REQUIRED_ARTIFACTS:
                if sha256_file(directory / name) != protocol["files"][name]:
                    raise ValueError(f"Training artifact checksum mismatch: {directory / name}")
            if protocol["checkpoint_sha256"] != protocol["files"]["best_model.zip"]:
                raise ValueError("Checkpoint checksum metadata mismatch.")
            plan = json.loads((directory / "training_plan.json").read_text(encoding="utf-8"))
            if any(protocol.get(key) != value for key, value in plan.items()):
                raise ValueError("Final protocol does not match the original plan.")

            history = ra.read_jsonl(directory / "validation.jsonl")
            if [item["timestep"] for item in history] != expected_timesteps:
                raise ValueError("Invalid validation timeline.")
            for entry in history:
                episodes = entry["episodes"]
                if Counter(ep["benchmark"]["seed"] for ep in episodes) != Counter(ra.VALIDATION_SEEDS):
                    raise ValueError("Validation seed mismatch.")
                if any(not ep["terminated"] or ep["truncated"] for ep in episodes):
                    raise ValueError("Invalid validation trajectory.")
                for metric in ("total_tardiness", "makespan"):
                    recomputed = fmean(ep["benchmark"][metric] for ep in episodes)
                    if not isclose(
                        recomputed, entry[f"mean_{metric}"], rel_tol=1e-9, abs_tol=1e-9
                    ):
                        raise ValueError("Validation score mismatch.")
            best = min(
                history,
                key=lambda row: (
                    row["mean_total_tardiness"], row["mean_makespan"], row["timestep"],
                ),
            )
            if best["timestep"] != protocol["best_timestep"]:
                raise ValueError("Incorrect validation-selected checkpoint.")
            if any(
                item["scenario_seed"] not in ra.TRAIN_SEEDS
                for item in ra.read_jsonl(directory / "training_episodes.jsonl")
            ):
                raise ValueError("Training seed contamination.")
            inventory.append({
                "variant": variant,
                "model_seed": model_seed,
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
        raise ValueError("Models were trained at different source commits.")
    return inventory


def record_evaluation(rows, config, result, engine, *, variant=None, model_seed=None):
    record_result(rows, "combined", config, result, engine, model_seed=model_seed)
    rows[-1]["group"] = result.scheduler if variant is None else variant


def run_experiment(training_dir: Path, output_dir: Path, *, official: bool):
    """Load frozen models once and evaluate the same scenario for every method."""
    import torch
    from sb3_contrib import MaskablePPO

    from agents.evaluate_maskable_ppo import evaluate_episode
    from experiments.academic_comparison.protocol import (
        PROJECT_ROOT,
        collect_environment,
        collect_git_metadata,
        sha256_file,
    )
    from experiments.academic_comparison.reward_ablation import evaluation_configs
    from experiments.benchmark import run_benchmark

    start = perf_counter()
    git = collect_git_metadata(PROJECT_ROOT)
    if official and not git["working_tree_clean"]:
        raise RuntimeError("Official evaluation requires a clean working tree.")

    training_dir = training_dir.resolve()
    inventory = load_inventory(training_dir)
    seeds = TEST_SEEDS if official else SMOKE_SEEDS
    configs = evaluation_configs(seeds)
    output_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "mode": "official" if official else "smoke",
        "created_at": datetime.now(UTC).isoformat(),
        "git": git,
        "environment": collect_environment(),
        "training_directory": str(training_dir),
        "models": inventory,
        "scenarios": [asdict(config) for config in configs],
        "seeds": list(seeds),
        "condition": "combined",
        "device": "cpu",
        "deterministic": True,
        "inference_unit": "scenario seed, conditional on three fixed model seeds",
        "statistical_direction": "removed minus full; positive utilization favors removed",
        "inference_metrics": INFERENCE_METRICS,
        "alpha": 0.05,
        "holm_family": "all 12 ablation contrasts",
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "confidence_interval": "unadjusted paired percentile 95% CI",
        "baseline_role": "descriptive same-test-cohort context only",
    }
    write_json(output_dir / "manifest.json", manifest)

    torch.set_num_threads(1)
    models = {}
    for item in inventory:
        checkpoint = Path(item["checkpoint_path"])
        if sha256_file(checkpoint) != item["checkpoint_sha256"]:
            raise ValueError("Checkpoint changed after inventory validation.")
        model = MaskablePPO.load(checkpoint, device="cpu")
        if model.num_timesteps != item["best_timestep"]:
            raise ValueError("Unexpected loaded checkpoint timestep.")
        key = (item["variant"], item["model_seed"])
        models[key] = model

    rows = []
    for position, config in enumerate(configs, 1):
        record = partial(record_evaluation, rows, config)
        run_benchmark(config, on_complete=record)
        for (variant, model_seed), model in models.items():
            episode = evaluate_episode(
                model, config,
                on_complete=partial(record, variant=variant, model_seed=model_seed),
            )
            if not episode.terminated or episode.truncated:
                raise RuntimeError("Evaluation episode did not complete.")
        print(f"[{position:02d}/{len(configs):02d}] seed={config.seed}: 15 runs", flush=True)

    artifacts = analyze(rows, seeds)
    for name, table in artifacts.items():
        write_csv(output_dir / name, table)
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
            "paired_seeds": len(seeds),
            "baseline": len(seeds) * len(BASELINES),
            "ppo": len(seeds) * len(models),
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
    parser.add_argument("--training-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(
        run_experiment(args.training_dir, args.output_dir, official=args.official),
        indent=2,
    ))


if __name__ == "__main__":
    main()
