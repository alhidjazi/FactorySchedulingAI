"""Compare fixed scheduling policies under paired processing-time uncertainty."""

import argparse
import json
from dataclasses import asdict
from functools import partial
from math import isclose
from pathlib import Path

import numpy as np

from agents.evaluate_maskable_ppo import evaluate_episode
from experiments.benchmark import run_benchmark
from experiments.scenarios import ScenarioConfig
from factory_sim.metrics import SimulationMetrics
from scripts.paired_pilot import (
    BASELINES,
    MODEL_SEEDS,
    load_frozen_models,
    summarize,
    write_csv,
)

PILOT_SEEDS = range(41_000, 41_030)
CONDITIONS = {"control": 0.0, "moderate": 0.2, "high": 0.4}
METRICS = ("total_tardiness", "makespan", "mean_flow_time", "job_tardiness_p90")


def record_run(rows, condition, amplitude, result, engine, *, model_seed=None):
    """Check realized operation durations against the simulation event log."""
    metrics = SimulationMetrics.calculate(engine)
    operations = {
        operation.operation_id: operation
        for job in engine.factory.jobs.values()
        for operation in job.operations
    }
    starts = {
        event["operation_id"]: event
        for event in engine.event_log
        if event["event"] == "operation_started"
    }
    finishes = {
        event["operation_id"]: event
        for event in engine.event_log
        if event["event"] == "operation_completed"
    }
    if starts.keys() != operations.keys() or finishes.keys() != operations.keys():
        raise RuntimeError("An operation is missing a start or completion event.")
    for operation_id, operation in operations.items():
        start = starts[operation_id]
        finish = finishes[operation_id]
        machine = start["machine_id"]
        duration = engine.get_realized_processing_time(operation, machine)
        if machine != finish["machine_id"] or not isclose(
            finish["time"] - start["time"], duration, abs_tol=1e-9, rel_tol=0
        ):
            raise RuntimeError(
                f"Realized operation duration did not match: {operation_id}"
            )

    tardiness = [
        max(0.0, completion - engine.factory.get_job(job_id).due_date)
        for job_id, completion in metrics.completion_times.items()
    ]
    rows.append(
        {
            "condition": condition,
            "uncertainty": amplitude,
            "seed": result.seed,
            "method": result.scheduler
            if model_seed is None
            else f"policy_{model_seed}",
            "total_tardiness": result.total_tardiness,
            "makespan": result.makespan,
            "mean_flow_time": result.mean_flow_time,
            "job_tardiness_p90": float(np.quantile(tardiness, 0.9)),
            "completed_jobs": len(tardiness),
            "completed_operations": len(finishes),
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
        for condition, amplitude in CONDITIONS.items():
            config = ScenarioConfig(seed=seed, processing_time_uncertainty=amplitude)
            record = partial(record_run, rows, condition, amplitude)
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
        bootstrap_seed=112,
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(args.output_dir / "scenario_results.csv", rows)
    write_csv(args.output_dir / "summary.csv", summary)
    write_csv(args.output_dir / "paired_comparisons.csv", comparisons)
    (args.output_dir / "pilot_plan.json").write_text(
        json.dumps(
            {
                "models": list(entries.values()),
                "scenario_config": asdict(ScenarioConfig()),
                "scenario_seeds": list(PILOT_SEEDS),
                "uncertainty_levels": CONDITIONS,
                "duration_model": "nominal * (1 + uncertainty * U[-1, 1])",
                "draw_unit": "operation, common across machines, schedulers and uncertainty levels",
                "draw_seed": "processing-time-uncertainty:{scenario_seed}",
                "bootstrap": {"unit": "scenario_seed", "samples": 20_000, "seed": 112},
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
