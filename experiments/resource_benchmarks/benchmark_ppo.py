"""Benchmark repeated PPO simulations and server resource usage."""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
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

MODEL_ID = "protocol_seed42_50k"
EXPECTED_MAKESPAN = 97.25
EXPECTED_STEPS = 32
EXPECTED_DECISIONS = 32
EXPECTED_EVENTS = 64

OUTPUT_ROOT = Path("results/resource_benchmarks")

MEMORY_METRICS = (
    "rss_mib",
    "pss_mib",
    "uss_mib",
)


def require(condition: bool, message: str) -> None:
    """Validate a benchmark invariant."""
    if not condition:
        raise RuntimeError(message)


def write_json(path: Path, data: Any) -> None:
    """Export JSON data."""
    path.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def append_csv(path: Path, row: dict) -> None:
    """Append a benchmark observation."""
    write_header = not path.exists()

    with path.open(
        "a",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(row),
        )

        if write_header:
            writer.writeheader()

        writer.writerow(row)


def calculate_slope(
    rows: list[dict],
    metric: str,
) -> float | None:
    """Calculate descriptive memory growth per run."""
    if len(rows) < 2:
        return None

    return statistics.linear_regression(
        [row["run_number"] for row in rows],
        [row[metric] for row in rows],
    ).slope


def model_checksum() -> str:
    """Identify the exact model used by the experiment."""
    path = (
        Path("models")
        / MODEL_ID
        / "best_model.zip"
    )

    with path.open("rb") as file:
        return hashlib.file_digest(
            file,
            "sha256",
        ).hexdigest()


async def run_benchmark(
    pid: int,
    repeats: int,
    settle_seconds: float,
    output_root: Path,
) -> Path:
    """Execute a cold-start and repeated PPO benchmark."""
    require(
        repeats >= 2,
        "At least two runs are required.",
    )

    require(
        math.isfinite(settle_seconds)
        and settle_seconds >= 0,
        "Invalid settling duration.",
    )

    monitor = ProcessResourceMonitor(pid)
    runner = WebSocketBenchmarkRunner()

    health = await runner.get_json("/health")

    require(
        health["status"] == "healthy",
        "Server is not healthy.",
    )

    initial_state = await runner.get_monitor()

    require(
        not initial_state["sessions"],
        "Active sessions detected.",
    )

    require(
        not initial_state["runs"],
        "A fresh server process is required.",
    )

    history_limit = initial_state["history_limit"]

    require(
        history_limit > 0,
        "Invalid archive capacity.",
    )

    experiment_id = (
        f"ppo_{repeats}_"
        f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}_"
        f"{uuid4().hex[:8]}"
    )

    root = output_root / experiment_id

    root.mkdir(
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
        "scheduler": "PPO",
        "algorithm": "MaskablePPO",
        "model_id": MODEL_ID,
        "model_sha256": model_checksum(),
        "configured_inference_device": "cpu",
        "deterministic": True,
        "total_runs": repeats,
        "seed": 42,
        "job_count": 10,
        "machine_count": 3,
        "simulation_speed": 20.0,
        "settle_seconds": settle_seconds,
        "history_limit": history_limit,
        "trace_limit": initial_state["trace_limit"],
        "storage": initial_state["storage"],
        "breakdown": None,
        "setup": None,
        "processing_time_uncertainty": 0.0,
    }

    write_json(root / "metadata.json", metadata)

    rows = []
    results = []
    run_ids = []
    reference_metrics = None

    started_at = time.monotonic()

    try:
        print("========== PRE-BENCHMARK IDLE ==========")

        idle = await asyncio.to_thread(
            monitor.collect,
            10,
            1.0,
        )

        export_samples(
            idle,
            root / "idle_resources.csv",
        )

        write_json(
            root / "idle_summary.json",
            summarize_samples(idle),
        )

        baseline = idle[-1]
        samples = [baseline]

        print(
            json.dumps(
                baseline.to_dict(),
                indent=2,
            )
        )

        for run_number in range(1, repeats + 1):
            phase = (
                "cold_start"
                if run_number == 1
                else "warm_cache"
            )

            before = monitor.sample()

            result = await runner.run(
                scheduler="PPO",
                seed=42,
                job_count=10,
                machine_count=3,
                simulation_speed=20.0,
                model_id=MODEL_ID,
                expected_makespan=EXPECTED_MAKESPAN,
                expected_steps=EXPECTED_STEPS,
                expected_decisions=EXPECTED_DECISIONS,
                expected_events=EXPECTED_EVENTS,
            )

            await asyncio.sleep(settle_seconds)

            state = await runner.get_monitor()

            require(
                not state["sessions"],
                "Session remained active after completion.",
            )

            require(
                result.run_id not in run_ids,
                "Duplicate run ID detected.",
            )

            run_ids.append(result.run_id)

            expected_archives = min(
                run_number,
                history_limit,
            )

            require(
                len(state["runs"]) == expected_archives,
                "Archive count mismatch.",
            )

            require(
                [
                    run["run_id"]
                    for run in state["runs"]
                ]
                == list(
                    reversed(run_ids[-history_limit:])
                ),
                "Archive pruning order mismatch.",
            )

            require(
                all(
                    run["status"] == "completed"
                    and run["connected"] is False
                    and run["end_reason"] == "completed"
                    for run in state["runs"]
                ),
                "Invalid terminal archive state.",
            )

            if reference_metrics is None:
                reference_metrics = result.metrics

            require(
                result.metrics == reference_metrics,
                "Deterministic KPI mismatch.",
            )

            require(
                result.kpi_count == 1,
                "Unexpected KPI update count.",
            )

            after = monitor.sample()
            samples.append(after)

            row = {
                "run_number": run_number,
                "phase": phase,
                "run_id": result.run_id,
                "scheduler": result.scheduler,
                "model_id": MODEL_ID,
                "seed": result.seed,
                "job_count": result.job_count,
                "machine_count": result.machine_count,
                "simulation_speed": result.simulation_speed,
                "wall_time_seconds": result.wall_time_seconds,
                "makespan": result.metrics["makespan"],
                "mean_flow_time": result.metrics[
                    "mean_flow_time"
                ],
                "total_tardiness": result.metrics[
                    "total_tardiness"
                ],
                "mean_tardiness": result.metrics[
                    "mean_tardiness"
                ],
                "overall_machine_utilization": result.metrics[
                    "overall_machine_utilization"
                ],
                "step_count": result.step_count,
                "decision_count": result.decision_count,
                "event_count": result.event_count,
                "kpi_count": result.kpi_count,
                "archived_runs": expected_archives,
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
                "pss_run_delta_mib": (
                    after.pss_mib - before.pss_mib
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

            rows.append(row)

            results.append({
                "run_number": run_number,
                "phase": phase,
                "model_id": MODEL_ID,
                **result.to_dict(),
            })

            append_csv(
                root / "ppo_resources.csv",
                row,
            )

            write_json(
                root / "simulation_results.json",
                results,
            )

            print(
                f"[{run_number:03d}/{repeats:03d}] "
                f"{phase:11} | "
                f"makespan={row['makespan']:.2f} | "
                f"RSS={after.rss_mib:.3f} MiB | "
                f"USS={after.uss_mib:.3f} MiB | "
                f"threads={after.threads} | "
                f"fds={after.fds} | "
                f"archived={expected_archives} | "
                f"pruned={row['pruned_runs']}"
            )

        benchmark_elapsed = (
            time.monotonic() - started_at
        )

        require(
            len(rows) == repeats,
            "Incomplete benchmark.",
        )

        warm_rows = rows[1:]

        plateau_rows = [
            row
            for row in rows
            if row["run_number"] >= history_limit
        ]

        print(
            "\n========== POST-BENCHMARK IDLE =========="
        )

        post_idle = await asyncio.to_thread(
            monitor.collect,
            30,
            1.0,
        )

        final_state = await runner.get_monitor()

        require(
            not final_state["sessions"],
            "Unexpected active session.",
        )

        require(
            len(final_state["runs"])
            == min(repeats, history_limit),
            "Final archive count mismatch.",
        )

        require(
            [
                run["run_id"]
                for run in final_state["runs"]
            ]
            == list(
                reversed(run_ids[-history_limit:])
            ),
            "Final archive order mismatch.",
        )

        require(
            model_checksum() == metadata["model_sha256"],
            "Model file changed during the experiment.",
        )

        summary = {
            "completed_runs": len(rows),
            "active_sessions": len(
                final_state["sessions"]
            ),
            "archived_runs": len(
                final_state["runs"]
            ),
            "pruned_runs": max(
                0,
                repeats - history_limit,
            ),
            "total_steps": sum(
                row["step_count"]
                for row in rows
            ),
            "total_decisions": sum(
                row["decision_count"]
                for row in rows
            ),
            "total_events": sum(
                row["event_count"]
                for row in rows
            ),
            "total_kpi_updates": sum(
                row["kpi_count"]
                for row in rows
            ),
            "wall_time_seconds": benchmark_elapsed,
            "total_elapsed_seconds": (
                time.monotonic() - started_at
            ),
            "cold_start": {
                "rss_delta_mib": (
                    samples[1].rss_mib
                    - baseline.rss_mib
                ),
                "pss_delta_mib": (
                    samples[1].pss_mib
                    - baseline.pss_mib
                ),
                "uss_delta_mib": (
                    samples[1].uss_mib
                    - baseline.uss_mib
                ),
                "thread_delta": (
                    samples[1].threads
                    - baseline.threads
                ),
                "wall_time_seconds": rows[0][
                    "wall_time_seconds"
                ],
            },
            "warm_cache": {
                "completed_runs": len(warm_rows),
                "rss_delta_mib": (
                    samples[-1].rss_mib
                    - samples[1].rss_mib
                ),
                "uss_delta_mib": (
                    samples[-1].uss_mib
                    - samples[1].uss_mib
                ),
                "thread_delta": (
                    samples[-1].threads
                    - samples[1].threads
                ),
                "mean_wall_time_seconds": (
                    statistics.mean(
                        row["wall_time_seconds"]
                        for row in warm_rows
                    )
                ),
                "resource_summary": summarize_samples(
                    samples[1:]
                ),
            },
            "resource_summary": summarize_samples(
                samples
            ),
            "plateau_analysis": {
                "sample_count": len(plateau_rows),
                **{
                    f"{metric.removesuffix('_mib')}"
                    "_slope_mib_per_run": calculate_slope(
                        plateau_rows,
                        metric,
                    )
                    for metric in MEMORY_METRICS
                },
            },
            "post_benchmark_idle": summarize_samples(
                post_idle
            ),
            "thread_delta": (
                samples[-1].threads
                - baseline.threads
            ),
            "fd_delta": (
                samples[-1].fds
                - baseline.fds
            ),
        }

        export_samples(
            samples,
            root / "resource_samples.csv",
        )

        export_samples(
            post_idle,
            root / "post_benchmark_idle.csv",
        )

        write_json(
            root / "post_benchmark_idle_summary.json",
            summarize_samples(post_idle),
        )

        write_json(
            root / "summary.json",
            summary,
        )

        write_json(
            root / "final_monitor.json",
            final_state,
        )

        metadata["status"] = "completed"
        metadata["completed_runs"] = len(rows)

        print("\n========== PPO BENCHMARK SUMMARY ==========")

        print(json.dumps(summary, indent=2))

        print("\nOutput directory:", root)

        print("\nPPO RESOURCE BENCHMARK: PASSED")

    except BaseException as error:
        metadata["status"] = "failed"
        metadata["error"] = str(error)
        metadata["completed_runs"] = len(rows)
        raise

    finally:
        metadata["finished_at"] = (
            datetime.now(UTC).isoformat()
        )

        write_json(
            root / "metadata.json",
            metadata,
        )

    return root


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="Repeated PPO resource benchmark"
    )

    parser.add_argument(
        "--pid",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--settle-seconds",
        type=float,
        default=0.2,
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