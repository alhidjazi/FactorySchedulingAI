"""Repeated baseline simulations for server resource regression."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import platform
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from experiments.resource_benchmarks.resource_monitor import (
    ProcessResourceMonitor,
    export_samples,
    summarize_samples,
)
from experiments.resource_benchmarks.websocket_runner import (
    WebSocketBenchmarkRunner,
)

EXPECTED_MAKESPANS = {
    "FIFO": 87.98,
    "SPT": 76.25,
    "EDD": 82.98,
}

EXPECTED_STEPS = 43
EXPECTED_DECISIONS = 32
EXPECTED_EVENTS = 64

OUTPUT_ROOT = Path("results/resource_benchmarks")


def require(condition: bool, message: str) -> None:
    """Validate an experiment invariant."""
    if not condition:
        raise RuntimeError(message)


def write_json(
    path: Path,
    data: Any,
) -> None:
    """Write experiment metadata or results."""
    path.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def append_csv(
    path: Path,
    row: dict[str, Any],
) -> None:
    """Persist a completed measurement immediately."""
    exists = path.exists()

    with path.open(
        "a",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(row),
        )

        if not exists:
            writer.writeheader()

        writer.writerow(row)


def calculate_slope(
    values: list[float],
) -> float | None:
    """Calculate linear growth per completed run."""
    if len(values) < 2:
        return None

    regression = statistics.linear_regression(
        range(len(values)),
        values,
    )

    return regression.slope


async def run_benchmark(
    pid: int,
    repeats: int,
    settle_seconds: float,
    output_root: Path,
) -> Path:
    """Execute repeated baseline resource measurements."""
    require(repeats > 0, "Repeats must be positive.")

    require(
        math.isfinite(settle_seconds)
        and settle_seconds >= 0,
        "Invalid settling interval.",
    )

    runner = WebSocketBenchmarkRunner()
    resources = ProcessResourceMonitor(pid=pid)

    health = await runner.get_json("/health")
    initial = await runner.get_monitor()

    require(
        health["status"] == "healthy",
        "Server is not healthy.",
    )

    require(
        initial["sessions"] == [],
        "Benchmark requires zero active sessions.",
    )

    require(
        initial["runs"] == [],
        "Benchmark requires an empty run archive.",
    )

    history_limit = initial["history_limit"]

    require(
        history_limit > 0,
        "Invalid monitor history limit.",
    )

    timestamp = datetime.now(UTC).strftime(
        "%Y%m%dT%H%M%SZ"
    )

    experiment_id = (
        f"baseline_{repeats}x3_"
        f"{timestamp}_{uuid4().hex[:8]}"
    )

    output_dir = output_root / experiment_id

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    metadata = {
        "experiment_id": experiment_id,
        "status": "running",
        "started_at": datetime.now(UTC).isoformat(),
        "server_pid": pid,
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "protocol_version": health["protocol_version"],
        "schedulers": list(EXPECTED_MAKESPANS),
        "repeats_per_scheduler": repeats,
        "total_runs": repeats * 3,
        "seed": 42,
        "job_count": 10,
        "machine_count": 3,
        "simulation_speed": 20.0,
        "settle_seconds": settle_seconds,
        "history_limit": history_limit,
        "trace_limit": initial["trace_limit"],
        "storage": initial["storage"],
        "breakdown": None,
        "setup": None,
        "processing_time_uncertainty": 0.0,
    }

    metadata_path = output_dir / "metadata.json"

    write_json(metadata_path, metadata)

    results = []
    samples = []
    rows = []
    run_ids = []

    started_at = time.monotonic()

    try:
        print("\n========== BENCHMARK CONFIGURATION ==========")

        print(json.dumps(metadata, indent=2))

        print("\nCollecting initial idle samples...")

        idle_samples = await asyncio.to_thread(
            resources.collect,
            sample_count=10,
            interval_seconds=1.0,
        )

        export_samples(
            idle_samples,
            output_dir / "idle_resources.csv",
        )

        idle_summary = summarize_samples(idle_samples)

        write_json(
            output_dir / "idle_summary.json",
            idle_summary,
        )

        baseline = idle_samples[-1]
        samples.append(baseline)

        print(
            f"Initial RSS: {baseline.rss_mib:.2f} MiB"
        )

        print(
            f"Initial USS: {baseline.uss_mib:.2f} MiB"
        )

        total_runs = repeats * len(EXPECTED_MAKESPANS)

        for cycle in range(1, repeats + 1):
            for scheduler, makespan in (
                EXPECTED_MAKESPANS.items()
            ):
                run_number = len(results) + 1

                before = resources.sample()

                result = await runner.run(
                    scheduler=scheduler,
                    seed=42,
                    job_count=10,
                    machine_count=3,
                    simulation_speed=20.0,
                    expected_makespan=makespan,
                    expected_steps=EXPECTED_STEPS,
                    expected_decisions=EXPECTED_DECISIONS,
                    expected_events=EXPECTED_EVENTS,
                )

                await asyncio.sleep(settle_seconds)

                state = await runner.get_monitor()

                require(
                    state["sessions"] == [],
                    "Active session remained after disconnect.",
                )

                require(
                    result.run_id not in run_ids,
                    "Duplicate run ID detected.",
                )

                run_ids.append(result.run_id)

                expected_archive_count = min(
                    run_number,
                    history_limit,
                )

                require(
                    len(state["runs"])
                    == expected_archive_count,
                    "Unexpected archive size.",
                )

                actual_ids = [
                    run["run_id"]
                    for run in state["runs"]
                ]

                expected_ids = list(
                    reversed(run_ids[-history_limit:])
                )

                require(
                    actual_ids == expected_ids,
                    "Archive pruning order mismatch.",
                )

                require(
                    all(
                        run["status"] == "completed"
                        and run["connected"] is False
                        and run["end_reason"] == "completed"
                        for run in state["runs"]
                    ),
                    "Invalid archived run state.",
                )

                after = resources.sample()
                samples.append(after)

                metrics = result.metrics

                row = {
                    "run_number": run_number,
                    "cycle": cycle,
                    "run_id": result.run_id,
                    "scheduler": scheduler,
                    "seed": result.seed,
                    "job_count": result.job_count,
                    "machine_count": result.machine_count,
                    "simulation_speed": (
                        result.simulation_speed
                    ),
                    "wall_time_seconds": (
                        result.wall_time_seconds
                    ),
                    "makespan": metrics["makespan"],
                    "mean_flow_time": (
                        metrics["mean_flow_time"]
                    ),
                    "total_tardiness": (
                        metrics["total_tardiness"]
                    ),
                    "mean_tardiness": (
                        metrics["mean_tardiness"]
                    ),
                    "overall_machine_utilization": (
                        metrics["overall_machine_utilization"]
                    ),
                    "step_count": result.step_count,
                    "decision_count": result.decision_count,
                    "event_count": result.event_count,
                    "kpi_count": result.kpi_count,
                    "archived_runs": len(state["runs"]),
                    "pruned_runs": max(
                        0,
                        run_number - history_limit,
                    ),
                    "rss_before_mib": before.rss_mib,
                    "pss_before_mib": before.pss_mib,
                    "uss_before_mib": before.uss_mib,
                    **after.to_dict(),
                    "rss_run_delta_mib": (
                        after.rss_mib - before.rss_mib
                    ),
                    "uss_run_delta_mib": (
                        after.uss_mib - before.uss_mib
                    ),
                    "rss_total_delta_mib": (
                        after.rss_mib - baseline.rss_mib
                    ),
                    "uss_total_delta_mib": (
                        after.uss_mib - baseline.uss_mib
                    ),
                }

                append_csv(
                    output_dir / "baseline_resources.csv",
                    row,
                )

                results.append(result.to_dict())
                rows.append(row)

                write_json(
                    output_dir / "simulation_results.json",
                    results,
                )

                print(
                    f"[{run_number:03d}/{total_runs:03d}] "
                    f"{scheduler:4s} "
                    f"makespan={metrics['makespan']:.2f} "
                    f"RSS={after.rss_mib:.2f} MiB "
                    f"USS={after.uss_mib:.2f} MiB "
                    f"FDs={after.fds} "
                    f"threads={after.threads} "
                    f"archive={len(state['runs'])} "
                    "PASSED",
                    flush=True,
                )

        final = await runner.get_monitor()

        require(
            len(results) == total_runs,
            "Incomplete benchmark.",
        )

        require(
            final["sessions"] == [],
            "Benchmark left active sessions.",
        )

        require(
            len(final["runs"])
            == min(total_runs, history_limit),
            "Final archive size mismatch.",
        )

        final_sample = samples[-1]

        plateau_rows = [
            row
            for row in rows
            if row["run_number"] >= history_limit
        ]

        plateau_analysis = {
            "sample_count": len(plateau_rows),
            "rss_slope_mib_per_run": calculate_slope([
                row["rss_mib"]
                for row in plateau_rows
            ]),
            "pss_slope_mib_per_run": calculate_slope([
                row["pss_mib"]
                for row in plateau_rows
            ]),
            "uss_slope_mib_per_run": calculate_slope([
                row["uss_mib"]
                for row in plateau_rows
            ]),
        }

        summary = {
            "completed_runs": len(results),
            "active_sessions": len(final["sessions"]),
            "archived_runs": len(final["runs"]),
            "pruned_runs": max(
                0,
                total_runs - history_limit,
            ),
            "total_steps": sum(
                result["step_count"]
                for result in results
            ),
            "total_decisions": sum(
                result["decision_count"]
                for result in results
            ),
            "total_events": sum(
                result["event_count"]
                for result in results
            ),
            "total_kpi_updates": sum(
                result["kpi_count"]
                for result in results
            ),
            "wall_time_seconds": (
                time.monotonic() - started_at
            ),
            "resource_summary": summarize_samples(
                samples
            ),
            "plateau_analysis": plateau_analysis,
            "thread_delta": (
                final_sample.threads - baseline.threads
            ),
            "fd_delta": (
                final_sample.fds - baseline.fds
            ),
        }

        export_samples(
            samples,
            output_dir / "resource_samples.csv",
        )

        write_json(
            output_dir / "summary.json",
            summary,
        )

        write_json(
            output_dir / "final_monitor.json",
            final,
        )

        metadata["status"] = "completed"

        print("\n========== BENCHMARK SUMMARY ==========")

        print(json.dumps(summary, indent=2))

        print("\nOutput directory:", output_dir)

        print("\nBASELINE RESOURCE BENCHMARK: PASSED")

        return output_dir

    except BaseException as error:
        metadata["status"] = "failed"
        metadata["error"] = str(error)
        metadata["completed_runs"] = len(results)

        raise

    finally:
        metadata["finished_at"] = (
            datetime.now(UTC).isoformat()
        )

        write_json(metadata_path, metadata)


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description=(
            "Repeated baseline server resource benchmark"
        )
    )

    parser.add_argument(
        "--pid",
        type=int,
        required=True,
        help="Uvicorn server process ID.",
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Number of repetitions per scheduler.",
    )

    parser.add_argument(
        "--settle-seconds",
        type=float,
        default=0.2,
        help="Settling interval after each disconnect.",
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        default=OUTPUT_ROOT,
    )

    args = parser.parse_args()

    asyncio.run(
        run_benchmark(
            pid=args.pid,
            repeats=args.repeats,
            settle_seconds=args.settle_seconds,
            output_root=args.output_root,
        )
    )


if __name__ == "__main__":
    main()