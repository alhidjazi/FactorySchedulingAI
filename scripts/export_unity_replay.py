"""Export a verified Phase 11.4 combined-stress run to the Unity replay schema."""

import argparse
import csv
import json
from dataclasses import asdict
from math import isclose
from pathlib import Path

from experiments.benchmark import run_benchmark
from experiments.scenarios import (
    MachineBreakdown,
    ScenarioConfig,
    SequenceDependentSetup,
)
from scripts.pilot_audit import audit_schedule


def export(pilot, seed, scheduler, output):
    plan = json.loads((pilot / "pilot_plan.json").read_text(encoding="utf-8"))
    settings = next(
        item["config"]
        for item in plan["scenarios"]
        if item["condition"] == "combined" and item["config"]["seed"] == seed
    )
    config = ScenarioConfig(
        **{
            key: value
            for key, value in settings.items()
            if key not in {"breakdown", "setup"}
        },
        breakdown=MachineBreakdown(**settings["breakdown"]),
        setup=SequenceDependentSetup(**settings["setup"]),
    )
    with (pilot / "scenario_results.csv").open(encoding="utf-8", newline="") as stream:
        expected = next(
            row
            for row in csv.DictReader(stream)
            if row["condition"] == "combined"
            and int(row["seed"]) == seed
            and row["method"] == scheduler
        )

    def capture(result, engine):
        if result.scheduler != scheduler:
            return
        audit = audit_schedule(engine, config.breakdown)
        scalars = {
            "makespan": result.makespan,
            "total_tardiness": result.total_tardiness,
            "machine_setup_time": audit.setup_time,
            "setup_count": audit.setup_count,
        }
        if audit.outage_activity != expected["outage_activity"] or any(
            not isclose(value, float(expected[key]), abs_tol=1e-9, rel_tol=0)
            for key, value in scalars.items()
        ):
            raise RuntimeError(
                "Replayed simulation does not match the recorded pilot run."
            )

        payload = {
            "schema_version": 1,
            "scenario_id": config.scenario_id,
            "condition": "combined",
            "seed": seed,
            "scheduler": scheduler,
            "duration": max(result.makespan, engine.event_log[-1]["time"]),
            "breakdown": asdict(config.breakdown),
            "outage_activity": audit.outage_activity,
            "processing_time_uncertainty": config.processing_time_uncertainty,
            "machines": list(engine.factory.machines),
            "jobs": [
                {
                    "job_id": job.job_id,
                    "family": job.operations[0].setup_family,
                    "release_time": job.release_time,
                    "due_date": job.due_date,
                    "operation_count": len(job.operations),
                }
                for job in engine.factory.jobs.values()
            ],
            "events": engine.event_log,
            **scalars,
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        print(
            f"{scheduler} seed {seed}: {len(payload['events'])} verified events → {output}"
        )

    run_benchmark(config, on_complete=capture)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=43004)
    parser.add_argument("--scheduler", choices=("FIFO", "SPT", "EDD"), default="SPT")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.pilot_dir, args.seed, args.scheduler, args.output)


if __name__ == "__main__":
    main()
