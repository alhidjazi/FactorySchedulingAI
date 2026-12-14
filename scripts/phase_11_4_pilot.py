"""Run a paired 2×2×2 robustness pilot on frozen 10×3 scheduling policies."""

import argparse
import json
import random
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np

from agents.evaluate_maskable_ppo import evaluate_episode
from experiments.benchmark import run_benchmark
from experiments.scenarios import (
    MachineBreakdown,
    ScenarioConfig,
    SequenceDependentSetup,
)
from factory_sim.metrics import SimulationMetrics
from scripts.paired_pilot import (
    BASELINES,
    MODEL_SEEDS,
    load_frozen_models,
    summarize,
    write_csv,
)
from scripts.pilot_audit import audit_schedule

PILOT_SEEDS = range(43_000, 43_030)
CONDITIONS = {
    "control": (0, 0, 0),
    "outage": (1, 0, 0),
    "uncertainty": (0, 1, 0),
    "setup": (0, 0, 1),
    "outage_uncertainty": (1, 1, 0),
    "outage_setup": (1, 0, 1),
    "uncertainty_setup": (0, 1, 1),
    "combined": (1, 1, 1),
}
FACTORS = ("outage", "uncertainty", "setup")
METRICS = (
    "total_tardiness",
    "makespan",
    "mean_flow_time",
    "job_tardiness_p90",
    "machine_setup_time",
    "setup_count",
)
OUTAGE_TIME = 25.0
REPAIR_TIME = 5.0
UNCERTAINTY = 0.2
SETUP_SCALE = 1.0
BOOTSTRAP_SEED = 114


def make_config(
    seed: int, machine_id: str | None, condition: str, *, job_count: int = 10
) -> ScenarioConfig:
    outage, uncertain, setup = CONDITIONS[condition]
    return ScenarioConfig(
        seed=seed,
        scenario_id="baseline_10x3" if job_count == 10 else f"baseline_{job_count}x3",
        job_count=job_count,
        breakdown=MachineBreakdown(machine_id, OUTAGE_TIME, REPAIR_TIME)
        if outage
        else None,
        processing_time_uncertainty=UNCERTAINTY if uncertain else 0.0,
        setup=SequenceDependentSetup(time_scale=SETUP_SCALE if setup else 0.0),
    )


def record_run(rows, condition, config, result, engine, *, model_seed=None):
    metrics = SimulationMetrics.calculate(engine)
    audit = audit_schedule(engine, config.breakdown)
    tardiness = [
        max(0.0, completion - engine.factory.get_job(job_id).due_date)
        for job_id, completion in metrics.completion_times.items()
    ]
    rows.append(
        {
            "condition": condition,
            "seed": result.seed,
            "method": result.scheduler
            if model_seed is None
            else f"policy_{model_seed}",
            "outage_machine": config.breakdown.machine_id if config.breakdown else "",
            "outage_activity": audit.outage_activity,
            "total_tardiness": result.total_tardiness,
            "makespan": result.makespan,
            "mean_flow_time": result.mean_flow_time,
            "job_tardiness_p90": float(np.quantile(tardiness, 0.9)),
            "machine_setup_time": audit.setup_time,
            "setup_count": audit.setup_count,
            "completed_jobs": len(tardiness),
        }
    )


def summarize_interactions(rows, *, seeds=PILOT_SEEDS, bootstrap_seed=BOOTSTRAP_SEED):
    """Estimate the departure from additive single stresses and the three-way interaction."""
    policies = [f"policy_{seed}" for seed in MODEL_SEEDS]
    methods = (*BASELINES, *policies)
    indexed = {
        (row["condition"], row["seed"], row["method"]): row["total_tardiness"]
        for row in rows
    }
    resamples = np.random.default_rng(bootstrap_seed).integers(
        len(seeds), size=(20_000, len(seeds))
    )
    samples = {
        method: {
            condition: np.array(
                [indexed[condition, seed, method] for seed in seeds]
            )
            for condition in CONDITIONS
        }
        for method in methods
    }
    samples["policy_mean"] = {
        condition: np.mean([samples[policy][condition] for policy in policies], axis=0)
        for condition in CONDITIONS
    }
    effects = []
    for method, values in samples.items():
        single_sum = sum(values[condition] for condition in FACTORS)
        paired_sum = sum(
            values[condition]
            for condition in CONDITIONS
            if sum(CONDITIONS[condition]) == 2
        )
        contrasts = {
            "combined_minus_additive": values["combined"]
            - single_sum
            + 2 * values["control"],
            "three_way_interaction": values["combined"]
            - paired_sum
            + single_sum
            - values["control"],
        }
        for contrast, deltas in contrasts.items():
            low, high = np.quantile(deltas[resamples].mean(axis=1), [0.025, 0.975])
            effects.append(
                {
                    "method": method,
                    "metric": "total_tardiness",
                    "contrast": contrast,
                    "mean_difference": deltas.mean(),
                    "ci95_low": low,
                    "ci95_high": high,
                }
            )
    return effects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    entries, models = load_frozen_models(args.frozen_dir, PILOT_SEEDS)

    machines = ["M1", "M2", "M3"] * (len(PILOT_SEEDS) // 3)
    random.Random(BOOTSTRAP_SEED).shuffle(machines)
    scenarios = []
    rows = []
    for seed, machine in zip(PILOT_SEEDS, machines, strict=True):
        for condition in CONDITIONS:
            config = make_config(seed, machine, condition)
            scenarios.append({"condition": condition, "config": asdict(config)})
            record = partial(record_run, rows, condition, config)
            run_benchmark(config, on_complete=record)
            for model_seed, model in models.items():
                evaluate_episode(
                    model, config, on_complete=partial(record, model_seed=model_seed)
                )

    expected = len(PILOT_SEEDS) * len(CONDITIONS) * (len(BASELINES) + len(MODEL_SEEDS))
    if len(rows) != expected or any(row["completed_jobs"] != 10 for row in rows):
        raise RuntimeError("One or more runs did not complete all ten jobs.")
    summary, comparisons = summarize(
        rows,
        seeds=PILOT_SEEDS,
        conditions=CONDITIONS,
        metrics=METRICS,
        bootstrap_seed=BOOTSTRAP_SEED,
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(args.output_dir / "scenario_results.csv", rows)
    write_csv(args.output_dir / "summary.csv", summary)
    write_csv(args.output_dir / "paired_comparisons.csv", comparisons)
    write_csv(args.output_dir / "factorial_effects.csv", summarize_interactions(rows))
    (args.output_dir / "pilot_plan.json").write_text(
        json.dumps(
            {
                "models": list(entries.values()),
                "scenarios": scenarios,
                "factor_order": FACTORS,
                "conditions": CONDITIONS,
                "outage_machine_assignment": {
                    "seed": BOOTSTRAP_SEED,
                    "count_per_machine": 10,
                },
                "processing_time_draw": "per operation, seed processing-time-uncertainty:{scenario_seed}",
                "setup_family_draw": "per job, seed setup-families:{scenario_seed}",
                "setup_transition_draw": "per machine and directed family pair, seed setup-transitions:{scenario_seed}",
                "bootstrap": {
                    "unit": "scenario_seed",
                    "samples": 20_000,
                    "seed": BOOTSTRAP_SEED,
                },
                "completed_runs": len(rows),
                "expected_runs": expected,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"{len(rows)} audited runs completed.")


if __name__ == "__main__":
    main()
