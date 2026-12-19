"""Isolated CPU scalability benchmark for classical factory schedulers.

Each measured run uses a fresh Python process. The measured intervals cover
scenario construction, scheduler execution and KPI calculation, not process
startup, resource sampling, validation, serialization or WebSocket transport.
Memory samples describe the process, not individual Python allocations.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import shutil
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter_ns

from baselines.edd import EDDScheduler
from baselines.fifo import FIFOScheduler
from baselines.runner import SchedulingRunner
from baselines.spt import SPTScheduler
from experiments.resource_benchmarks.resource_monitor import (
    ProcessResourceMonitor,
)
from experiments.scenarios import ScenarioConfig, build_simulation
from factory_sim.metrics import SimulationMetrics

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODULE_NAME = "experiments.academic_comparison.scalability"
JOB_COUNTS = (10, 25, 50)
MACHINE_COUNT = 3
SCHEDULERS = ("FIFO", "SPT", "EDD")
SCHEDULER_CLASSES = {
    "FIFO": FIFOScheduler,
    "SPT": SPTScheduler,
    "EDD": EDDScheduler,
}
# Match run_benchmarks.py exactly; these are historical baseline seeds,
# deliberately NOT the official multi-model PPO test pool.
FULL_SEEDS = (42, 123, 456, 789, 2026, *range(1001, 1026))
SMOKE_SEEDS = (42, 123)
ORDER_SEED = 10606
WORKER_TIMEOUT_SECONDS = 120
MEMORY_METRICS = ("rss", "pss", "uss", "peak_rss")
TIMING_FIELDS = (
    "build_wall_ns",
    "simulation_wall_ns",
    "metrics_wall_ns",
    "total_wall_ns",
)
KPI_FIELDS = (
    "makespan",
    "mean_flow_time",
    "total_tardiness",
    "mean_tardiness",
    "overall_machine_utilization",
)


@dataclass(frozen=True)
class ScalabilityCase:
    """One scheduler on a deterministic, nominal factory scenario."""

    job_count: int
    seed: int
    scheduler: str

    def __post_init__(self) -> None:
        if type(self.job_count) is not int or self.job_count not in JOB_COUNTS:
            raise ValueError("Unsupported job count.")
        if type(self.seed) is not int or self.seed not in FULL_SEEDS:
            raise ValueError("Unsupported scalability seed.")
        if self.scheduler not in SCHEDULERS:
            raise ValueError("Unsupported scheduler.")

    def config(self) -> ScenarioConfig:
        """Match the original classical baseline experiment."""
        return ScenarioConfig(
            scenario_id=f"baseline_{self.job_count}x{MACHINE_COUNT}",
            job_count=self.job_count,
            machine_count=MACHINE_COUNT,
            min_operations=2,
            max_operations=4,
            min_processing_time=3,
            max_processing_time=12,
            max_release_time=20.0,
            due_date_factor=1.5,
            seed=self.seed,
            breakdown=None,
            processing_time_uncertainty=0.0,
            setup=None,
        )


def build_cases(mode: str) -> tuple[ScalabilityCase, ...]:
    """Freeze and deterministically shuffle the paired factorial design."""
    if mode not in ("smoke", "full"):
        raise ValueError("Unknown scalability mode.")
    seeds = SMOKE_SEEDS if mode == "smoke" else FULL_SEEDS
    cases = [
        ScalabilityCase(jobs, seed, scheduler)
        for jobs in JOB_COUNTS
        for seed in seeds
        for scheduler in SCHEDULERS
    ]
    random.Random(ORDER_SEED).shuffle(cases)
    return tuple(cases)


def measure_case(case: ScalabilityCase) -> dict:
    """Run one case in the current process; the CLI starts a fresh worker."""
    config = case.config()
    monitor = ProcessResourceMonitor(pid=os.getpid())
    before = monitor.sample()

    start = perf_counter_ns()
    engine = build_simulation(config)
    runner = SchedulingRunner(engine, SCHEDULER_CLASSES[case.scheduler]())
    built = perf_counter_ns()
    runner.run()
    simulated = perf_counter_ns()
    metrics = SimulationMetrics.calculate(engine)
    finished = perf_counter_ns()

    # Retain the engine and runner while sampling the finished workload.
    after = monitor.sample()

    jobs = engine.factory.jobs
    if len(jobs) != case.job_count or not all(
        job.is_completed for job in jobs.values()
    ):
        raise RuntimeError("Scalability simulation did not complete all jobs.")

    row = {
        "scenario_id": config.scenario_id,
        **asdict(case),
        "machine_count": config.machine_count,
        "worker_pid": os.getpid(),
        "operation_count": sum(len(job.operations) for job in jobs.values()),
        "decision_count": len(runner.decision_history),
        "event_count": len(engine.event_log),
        "build_wall_ns": built - start,
        "simulation_wall_ns": simulated - built,
        "metrics_wall_ns": finished - simulated,
        "total_wall_ns": finished - start,
        **{name: getattr(metrics, name) for name in KPI_FIELDS},
        **{
            f"utilization_M{index}": metrics.machine_utilization[f"M{index}"]
            for index in range(1, MACHINE_COUNT + 1)
        },
    }
    for name in MEMORY_METRICS:
        initial = getattr(before, f"{name}_mib")
        final = getattr(after, f"{name}_mib")
        row[f"{name}_before_mib"] = initial
        row[f"{name}_after_mib"] = final
        row[f"{name}_delta_mib"] = final - initial

    validate_measurement(case, row)
    return row


def _number(row: dict, name: str) -> float:
    value = row[name]
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"Invalid numeric measurement: {name}")
    return value


def _positive_int(row: dict, name: str) -> int:
    value = row[name]
    if type(value) is not int or value <= 0:
        raise ValueError(f"Invalid positive integer: {name}")
    return value


def validate_measurement(case: ScalabilityCase, row: dict) -> None:
    """Reject inconsistent worker output before recording or aggregation."""
    expected = {
        **asdict(case),
        "scenario_id": case.config().scenario_id,
        "machine_count": MACHINE_COUNT,
    }
    for name, value in expected.items():
        if type(row[name]) is not type(value) or row[name] != value:
            raise ValueError(f"Worker case mismatch: {name}")

    for name in (
        "worker_pid", "operation_count", "decision_count", "event_count",
        *TIMING_FIELDS,
    ):
        _positive_int(row, name)

    operations = row["operation_count"]
    if not 2 * case.job_count <= operations <= 4 * case.job_count:
        raise ValueError("Operation count is outside the scenario bounds.")
    if row["decision_count"] != operations:
        raise ValueError("Expected one dispatch decision per operation.")
    if row["total_wall_ns"] != sum(row[name] for name in TIMING_FIELDS[:3]):
        raise ValueError("Inconsistent elapsed-time intervals.")

    for name in KPI_FIELDS:
        if _number(row, name) < 0:
            raise ValueError(f"Negative scheduling metric: {name}")
    if row["makespan"] <= 0 or row["mean_flow_time"] <= 0:
        raise ValueError("Invalid duration metric.")
    if not math.isclose(
        row["mean_tardiness"], row["total_tardiness"] / case.job_count,
        rel_tol=1e-9, abs_tol=1e-9,
    ):
        raise ValueError("Inconsistent mean tardiness.")
    utilization = [
        _number(row, f"utilization_M{index}")
        for index in range(1, MACHINE_COUNT + 1)
    ]
    if not all(0 <= value <= 100 for value in utilization):
        raise ValueError("Machine utilization is outside [0, 100].")
    if not 0 <= row["overall_machine_utilization"] <= 100:
        raise ValueError("Overall utilization is outside [0, 100].")
    if not math.isclose(
        row["overall_machine_utilization"], statistics.fmean(utilization),
        rel_tol=1e-9, abs_tol=1e-9,
    ):
        raise ValueError("Inconsistent overall machine utilization.")

    for name in MEMORY_METRICS:
        initial = _number(row, f"{name}_before_mib")
        final = _number(row, f"{name}_after_mib")
        delta = _number(row, f"{name}_delta_mib")
        if min(initial, final) < 0 or not math.isclose(
            delta, final - initial, rel_tol=1e-9, abs_tol=1e-9,
        ):
            raise ValueError(f"Inconsistent memory measurement: {name}")


def run_worker(case: ScalabilityCase) -> dict:
    """Launch one independent worker; startup time is not a KPI."""
    command = [
        sys.executable, "-m", MODULE_NAME, "--worker",
        "--jobs", str(case.job_count),
        "--seed", str(case.seed),
        "--scheduler", case.scheduler,
    ]
    try:
        result = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=WORKER_TIMEOUT_SECONDS,
        )
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            f"Worker failed for {case}: {error.stderr}"
        ) from error
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"Worker timed out for {case}.") from error
    row = json.loads(result.stdout)
    if not isinstance(row, dict):
        raise TypeError("Worker must return a JSON object.")
    validate_measurement(case, row)
    return row


def validate_coverage(cases: tuple[ScalabilityCase, ...], rows: list[dict]) -> None:
    """Require every scenario/scheduler pair exactly once and equal work."""
    expected = Counter(cases)
    if not cases or any(count != 1 for count in expected.values()):
        raise ValueError("Invalid scalability case plan.")
    actual = Counter()
    operations = defaultdict(set)
    for row in rows:
        case = ScalabilityCase(row["job_count"], row["seed"], row["scheduler"])
        validate_measurement(case, row)
        actual[case] += 1
        operations[(case.job_count, case.seed)].add(row["operation_count"])
    if actual != expected:
        raise ValueError("Missing, duplicate or unexpected scalability records.")
    if any(len(counts) != 1 for counts in operations.values()):
        raise ValueError("Paired schedulers received different operation counts.")


def summarize_results(cases: tuple[ScalabilityCase, ...], rows: list[dict]) -> list[dict]:
    """Describe runtime and memory across distinct scenario seeds."""
    validate_coverage(cases, rows)
    groups = defaultdict(list)
    for row in rows:
        groups[(row["job_count"], row["scheduler"])].append(row)

    metrics = (
        *TIMING_FIELDS, "operation_count", "decision_count", "event_count",
        *KPI_FIELDS,
        *(
            f"{name}_{phase}_mib"
            for name in MEMORY_METRICS
            for phase in ("before", "after", "delta")
        ),
    )
    summaries = []
    for jobs in JOB_COUNTS:
        for scheduler in SCHEDULERS:
            group = groups.get((jobs, scheduler))
            if not group:
                continue
            summary = {
                "job_count": jobs,
                "machine_count": MACHINE_COUNT,
                "scheduler": scheduler,
                "scenario_count": len(group),
            }
            for metric in metrics:
                values = [row[metric] for row in group]
                summary[f"{metric}_mean"] = statistics.fmean(values)
                summary[f"{metric}_median"] = statistics.median(values)
                summary[f"{metric}_std"] = (
                    statistics.stdev(values) if len(values) > 1 else None
                )
                summary[f"{metric}_min"] = min(values)
                summary[f"{metric}_max"] = max(values)
            per_decision = [
                row["simulation_wall_ns"] / row["decision_count"]
                for row in group
            ]
            summary["simulation_ns_per_decision_mean"] = statistics.fmean(per_decision)
            summary["simulation_wall_ms_mean"] = summary["simulation_wall_ns_mean"] / 1e6
            summary["total_wall_ms_mean"] = summary["total_wall_ns_mean"] / 1e6
            summaries.append(summary)
    return summaries


def _git_metadata() -> dict:
    """Capture source provenance without loading any PPO artifacts."""
    git = shutil.which("git")
    if git is None:
        raise RuntimeError("Git is required to record experiment provenance.")

    def git_output(*args: str) -> str:
        return subprocess.run(
            [git, "-C", str(PROJECT_ROOT), *args],
            check=True, capture_output=True, text=True, timeout=30,
        ).stdout.strip()

    status = git_output("status", "--porcelain", "--untracked-files=all")
    return {
        "commit": git_output("rev-parse", "HEAD"),
        "working_tree_clean": not status,
        "status": status,
    }


def _sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _publish_summary(path: Path, summary: dict) -> None:
    temporary = path.with_name(".summary.tmp")
    try:
        _write_json(temporary, summary)
        path.hardlink_to(temporary)
    finally:
        temporary.unlink(missing_ok=True)


def execute_experiment(output_dir: Path, *, mode: str) -> dict:
    """Run isolated workers and publish validated, hashed experiment files."""
    cases = build_cases(mode)
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    git = _git_metadata()
    if mode == "full" and not git["working_tree_clean"]:
        raise RuntimeError("Full execution requires a clean Git working tree.")

    source_path = PROJECT_ROOT / "experiments/academic_comparison/scalability.py"
    source_digest = _sha256_file(source_path)
    scenario_template = asdict(cases[0].config())
    for name in ("scenario_id", "job_count", "seed"):
        del scenario_template[name]
    manifest = {
        "experiment": "C10.6_baseline_computational_scalability",
        "schema_version": 1,
        "mode": mode,
        "created_at": datetime.now(UTC).isoformat(),
        "device": "cpu",
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "cpu_count": os.cpu_count(),
        "git": git,
        "source_sha256": source_digest,
        "job_counts": list(JOB_COUNTS),
        "machine_count": MACHINE_COUNT,
        "schedulers": list(SCHEDULERS),
        "seed_pool": "historical_baseline",
        "seeds": list(SMOKE_SEEDS if mode == "smoke" else FULL_SEEDS),
        "scenario_template": scenario_template,
        "order_seed": ORDER_SEED,
        "expected_runs": len(cases),
        "run_order": [asdict(case) for case in cases],
        "worker_timeout_seconds": WORKER_TIMEOUT_SECONDS,
        "measurement_protocol": {
            "worker": "fresh sequential Python subprocess per case",
            "timing": "perf_counter_ns; build + simulation + metrics",
            "excluded": "startup, resource sampling, validation, IPC, serialization",
            "memory": "before and after snapshots; engine retained at final sample",
            "peak_rss": "process lifetime high-water mark, includes imports",
            "memory_units": "MiB",
            "timing_units": "ns",
            "scope": "nominal baseline-only; no PPO or WebSocket",
        },
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    start = perf_counter_ns()
    try:
        manifest_path = output_dir / "manifest.json"
        _write_json(manifest_path, manifest)
        manifest_digest = _sha256_file(manifest_path)

        for index, case in enumerate(cases, start=1):
            row = run_worker(case)
            rows.append({"run_index": index, **row})
            print(
                f"[{index:03d}/{len(cases):03d}] "
                f"{case.job_count}x{MACHINE_COUNT} {case.scheduler} "
                f"seed={case.seed} "
                f"simulation={row['simulation_wall_ns'] / 1e6:.3f} ms",
                file=sys.stderr,
            )

        summaries = summarize_results(cases, rows)
        if len(summaries) != len(JOB_COUNTS) * len(SCHEDULERS):
            raise RuntimeError("Incomplete scalability summary.")
        if _git_metadata() != git or _sha256_file(source_path) != source_digest:
            raise RuntimeError("Source provenance changed during scalability experiment.")
        if _sha256_file(manifest_path) != manifest_digest:
            raise RuntimeError("Scalability manifest was modified.")

        _write_csv(output_dir / "scalability_runs.csv", rows)
        _write_csv(output_dir / "scalability_summary.csv", summaries)
        files = {
            name: {
                "sha256": _sha256_file(output_dir / name),
                "size_bytes": (output_dir / name).stat().st_size,
            }
            for name in ("manifest.json", "scalability_runs.csv", "scalability_summary.csv")
        }
        summary = {
            "status": "completed",
            "mode": mode,
            "completed_at": datetime.now(UTC).isoformat(),
            "source_commit": git["commit"],
            "counts": {
                "runs": len(rows),
                "groups": len(summaries),
                "scenario_seeds_per_size": len(manifest["seeds"]),
            },
            "pipeline_wall_seconds": (perf_counter_ns() - start) / 1e9,
            "files": files,
        }
        _publish_summary(output_dir / "summary.json", summary)

    except Exception as error:
        # Retain failure provenance; never publish a successful summary on error.
        try:
            _write_json(
                output_dir / "failure.json",
                {
                    "status": "failed",
                    "mode": mode,
                    "completed_runs": len(rows),
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                    "failed_at": datetime.now(UTC).isoformat(),
                },
            )
        except (OSError, ValueError, TypeError) as reporting_error:
            error.add_note(f"Could not write failure record: {reporting_error}")
        raise

    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Select the public smoke/full modes or the internal isolated worker."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", dest="mode", action="store_const", const="smoke",
                      help="18 measurements: two historical seeds per size.")
    mode.add_argument("--full", dest="mode", action="store_const", const="full",
                      help="270 measurements: all 30 historical seeds per size.")
    mode.add_argument("--worker", dest="mode", action="store_const", const="worker",
                      help=argparse.SUPPRESS)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--jobs", type=int, choices=JOB_COUNTS, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, choices=FULL_SEEDS, help=argparse.SUPPRESS)
    parser.add_argument("--scheduler", choices=SCHEDULERS, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    worker_args = (args.jobs, args.seed, args.scheduler)
    if args.mode == "worker":
        if args.output_dir is not None or any(value is None for value in worker_args):
            parser.error("A worker requires jobs, seed and scheduler only.")
    elif args.output_dir is None or any(value is not None for value in worker_args):
        parser.error("Smoke/full require a new --output-dir and no worker arguments.")
    return args


def main(argv: list[str] | None = None) -> None:
    """Execute the scalability benchmark."""
    args = parse_args(argv)
    if args.mode == "worker":
        # Keep worker stdout exclusively for the machine-readable result.
        with redirect_stdout(sys.stderr):
            result = measure_case(ScalabilityCase(args.jobs, args.seed, args.scheduler))
    else:
        result = execute_experiment(args.output_dir, mode=args.mode)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
