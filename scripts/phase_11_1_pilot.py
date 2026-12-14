"""Run the paired 10x3 outage pilot with the frozen Phase 10.7 checkpoints."""

import argparse
import csv
import hashlib
import json
import random
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from agents.evaluate_maskable_ppo import evaluate_episode
from experiments.benchmark import BenchmarkResult, run_benchmark
from experiments.scenarios import MachineBreakdown, ScenarioConfig
from experiments.seed_splits import SCENARIO_SEEDS
from factory_sim.metrics import SimulationMetrics
from factory_sim.simulation import SimulationEngine

PILOT_SEEDS = range(40_000, 40_030)
OUTAGE_TIME = 25
CONDITIONS = {"control": 0, "short": 5, "long": 15}
MODEL_SEEDS = (42, 43, 44)
BASELINES = ("FIFO", "SPT", "EDD")


def audit_episode(
    result: BenchmarkResult, engine: SimulationEngine, config: ScenarioConfig
) -> dict:
    """Validate the realized outage and ensure no operations start during it."""
    metrics = SimulationMetrics.calculate(engine)
    outage = config.breakdown
    breakdowns = [
        event for event in engine.event_log if event["event"] == "machine_breakdown"
    ]
    repairs = [
        event for event in engine.event_log if event["event"] == "repair_completed"
    ]
    if outage is None:
        if breakdowns or repairs:
            raise RuntimeError("Control episode contained an outage.")
    else:
        if [(e["machine_id"], e["time"]) for e in breakdowns] != [
            (outage.machine_id, outage.breakdown_time)
        ]:
            raise RuntimeError("The configured outage did not occur as planned.")
        end = outage.breakdown_time + outage.repair_time
        if not repairs and metrics.makespan < end:
            # Observe the repair after production has finished, without changing its metrics.
            engine.run()
            repairs = [e for e in engine.event_log if e["event"] == "repair_completed"]
        if [(e["machine_id"], e["time"]) for e in repairs] != [
            (outage.machine_id, end)
        ]:
            raise RuntimeError("The repair did not finish at the planned time.")
        for event in engine.event_log:
            if (
                event["event"] == "operation_started"
                and event["machine_id"] == outage.machine_id
                and outage.breakdown_time <= event["time"] < end
            ):
                raise RuntimeError("Operation started on a machine during its outage.")

    tardiness = [
        max(0.0, completion - engine.factory.get_job(job_id).due_date)
        for job_id, completion in metrics.completion_times.items()
    ]
    return {
        "makespan": result.makespan,
        "total_tardiness": result.total_tardiness,
        "job_tardiness_p90": float(np.quantile(tardiness, 0.9)),
        "completed_jobs": len(tardiness),
        "invalid_assignments": 0,
        "interrupted_operation": breakdowns[0]["operation_id"] if breakdowns else "",
    }


def write_csv(path: Path, rows: list[dict]):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict]) -> list[dict]:
    by_run = {(r["condition"], r["seed"], r["method"]): r for r in rows}
    tardiness = "total_tardiness"
    rng = np.random.default_rng(111)
    bootstrap = rng.integers(len(PILOT_SEEDS), size=(20_000, len(PILOT_SEEDS)))
    methods = [*BASELINES, *(f"policy_{seed}" for seed in MODEL_SEEDS)]
    results = []
    for condition in CONDITIONS:
        samples = {
            method: {
                metric: np.array(
                    [by_run[condition, seed, method][metric] for seed in PILOT_SEEDS]
                )
                for metric in (tardiness, "makespan", "job_tardiness_p90")
            }
            for method in methods
        }
        excess = {
            method: values[tardiness]
            - [by_run["control", seed, method][tardiness] for seed in PILOT_SEEDS]
            for method, values in samples.items()
        }
        samples["policy_mean"] = {
            metric: np.mean(
                [samples[f"policy_{seed}"][metric] for seed in MODEL_SEEDS], axis=0
            )
            for metric in (tardiness, "makespan", "job_tardiness_p90")
        }
        excess["policy_mean"] = np.mean(
            [excess[f"policy_{seed}"] for seed in MODEL_SEEDS], axis=0
        )

        for method, values in samples.items():
            comparison = excess[method] - excess["SPT"]
            low, high = np.quantile(comparison[bootstrap].mean(axis=1), [0.025, 0.975])
            results.append(
                {
                    "condition": condition,
                    "method": method,
                    "scenario_count": len(PILOT_SEEDS),
                    "mean_total_tardiness": values[tardiness].mean(),
                    "mean_extra_total_tardiness": excess[method].mean(),
                    "extra_vs_spt": comparison.mean(),
                    "extra_vs_spt_ci_low": low,
                    "extra_vs_spt_ci_high": high,
                    "mean_makespan": values["makespan"].mean(),
                    "mean_job_tardiness_p90": values["job_tardiness_p90"].mean(),
                }
            )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    plan = json.loads(
        (args.frozen_dir / "frozen_test_plan.json").read_text(encoding="utf-8")
    )
    entries = {entry["model_seed"]: entry for entry in plan["models"]}
    if set(entries) != set(MODEL_SEEDS) or any(
        set(PILOT_SEEDS).intersection(split) for split in SCENARIO_SEEDS.values()
    ):
        raise ValueError("Pilot model or scenario seeds do not match the protocol.")

    torch.set_num_threads(1)
    models = {}
    for seed in MODEL_SEEDS:
        entry = entries[seed]
        checkpoint = args.frozen_dir / entry["checkpoint"]
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if digest != entry["checkpoint_sha256"] or entry["ppo_updates_at_step"] != 0:
            raise ValueError(f"Checkpoint failed validation for model seed {seed}.")
        models[seed] = MaskablePPO.load(checkpoint, device="cpu")

    scenarios = []
    rows = []
    for seed in PILOT_SEEDS:
        # Draw the affected machine independently of the job generator.
        machine = random.Random(f"phase-11.1:{seed}").choice(("M1", "M2", "M3"))
        for condition, repair_time in CONDITIONS.items():
            outage = (
                MachineBreakdown(machine, OUTAGE_TIME, repair_time)
                if repair_time
                else None
            )
            config = replace(ScenarioConfig(seed=seed), breakdown=outage)
            scenarios.append({"condition": condition, "config": asdict(config)})
            run = {
                "seed": seed,
                "condition": condition,
                "outage_machine": machine if outage else "",
                "outage_start": OUTAGE_TIME if outage else "",
                "repair_time": repair_time,
            }

            def record(result, engine, *, model_seed=None, run=run, config=config):
                method = (
                    result.scheduler if model_seed is None else f"policy_{model_seed}"
                )
                rows.append(
                    {"method": method, **run, **audit_episode(result, engine, config)}
                )

            run_benchmark(config, on_complete=record)
            for model_seed, model in models.items():
                evaluate_episode(
                    model, config, on_complete=partial(record, model_seed=model_seed)
                )

    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(args.output_dir / "scenario_results.csv", rows)
    write_csv(args.output_dir / "summary.csv", summarize(rows))
    (args.output_dir / "pilot_plan.json").write_text(
        json.dumps(
            {
                "models": list(entries.values()),
                "scenarios": scenarios,
                "bootstrap": {"unit": "scenario_seed", "samples": 20_000, "seed": 111},
                "completed_runs": len(rows),
                "expected_runs": len(PILOT_SEEDS)
                * len(CONDITIONS)
                * (len(BASELINES) + len(MODEL_SEEDS)),
                "invalid_assignments": sum(row["invalid_assignments"] for row in rows),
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
