"""Compare fixed scheduling policies under paired sequence-dependent setups."""

import argparse
import json
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np

from agents.evaluate_maskable_ppo import evaluate_episode
from experiments.benchmark import run_benchmark
from experiments.scenarios import ScenarioConfig, SequenceDependentSetup
from factory_sim.metrics import SimulationMetrics
from scripts.paired_pilot import (
    BASELINES,
    MODEL_SEEDS,
    load_frozen_models,
    summarize,
    write_csv,
)
from scripts.pilot_audit import audit_schedule

PILOT_SEEDS = range(42_000, 42_030)
CONDITIONS = {"control": 0, "moderate": 1, "high": 2}
METRICS = (
    "total_tardiness",
    "makespan",
    "mean_flow_time",
    "job_tardiness_p90",
    "machine_setup_time",
    "setup_count",
)


def record_run(rows, condition, scale, result, engine, *, model_seed=None):
    audit = audit_schedule(engine)
    metrics = SimulationMetrics.calculate(engine)
    tardiness = [
        max(0.0, completion - engine.factory.get_job(job_id).due_date)
        for job_id, completion in metrics.completion_times.items()
    ]
    rows.append(
        {
            "condition": condition,
            "setup_scale": scale,
            "seed": result.seed,
            "method": result.scheduler
            if model_seed is None
            else f"policy_{model_seed}",
            "total_tardiness": result.total_tardiness,
            "makespan": result.makespan,
            "mean_flow_time": result.mean_flow_time,
            "job_tardiness_p90": float(np.quantile(tardiness, 0.9)),
            "machine_setup_time": audit.setup_time,
            "setup_count": audit.setup_count,
            "completed_jobs": len(tardiness),
        }
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    entries, models = load_frozen_models(args.frozen_dir, PILOT_SEEDS)

    rows = []
    for seed in PILOT_SEEDS:
        for condition, scale in CONDITIONS.items():
            config = ScenarioConfig(
                seed=seed, setup=SequenceDependentSetup(time_scale=scale)
            )
            record = partial(record_run, rows, condition, scale)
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
        bootstrap_seed=113,
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(args.output_dir / "scenario_results.csv", rows)
    write_csv(args.output_dir / "summary.csv", summary)
    write_csv(args.output_dir / "paired_comparisons.csv", comparisons)
    (args.output_dir / "pilot_plan.json").write_text(
        json.dumps(
            {
                "models": list(entries.values()),
                "scenario_config": asdict(
                    ScenarioConfig(setup=SequenceDependentSetup())
                ),
                "scenario_seeds": list(PILOT_SEEDS),
                "setup_scales": CONDITIONS,
                "family_assignment": "one family per job, seed setup-families:{scenario_seed}",
                "transition_draw": "integer 1 through 3 per machine and ordered distinct family pair, "
                "seed setup-transitions:{scenario_seed}",
                "initial_and_same_family_setup_time": 0,
                "bootstrap": {"unit": "scenario_seed", "samples": 20_000, "seed": 113},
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
