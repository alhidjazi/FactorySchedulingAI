"""Analyze deterministic PPO server resource benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.resource_benchmarks.analyze_resources import (
    MEMORY_METRICS,
    RESOURCE_METRICS,
    calculate_slope,
    calculate_statistics,
    plot_archive_pruning,
    plot_memory_growth,
    plot_memory_plateau,
    plot_post_benchmark_idle,
    plot_resource_stability,
    read_json,
    require,
    save_figure,
    validate_numeric_columns,
)

EXPECTED_MAKESPAN = 97.25


def load_ppo_data(
    root: Path,
) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load and validate completed PPO benchmark data."""
    metadata = read_json(root / "metadata.json")

    require(
        metadata["status"] == "completed",
        "Experiment is not completed.",
    )

    require(
        metadata["scheduler"] == "PPO",
        "Expected a PPO benchmark.",
    )

    require(
        metadata["deterministic"] is True,
        "Expected deterministic inference.",
    )

    require(
        metadata["configured_inference_device"] == "cpu",
        "Expected CPU inference.",
    )

    require(
        metadata["seed"] == 42
        and metadata["job_count"] == 10
        and metadata["machine_count"] == 3
        and metadata["model_id"] == "protocol_seed42_50k"
        and metadata["breakdown"] is None
        and metadata["setup"] is None
        and metadata["processing_time_uncertainty"] == 0,
        "Unexpected reference scenario or model.",
    )

    runs = pd.read_csv(root / "ppo_resources.csv")

    samples = pd.read_csv(root / "resource_samples.csv")

    idle = pd.read_csv(root / "post_benchmark_idle.csv")

    total_runs = metadata["total_runs"]
    history_limit = metadata["history_limit"]

    require(
        total_runs >= 2,
        "At least two runs are required.",
    )

    require(
        len(runs) == total_runs
        and metadata["completed_runs"] == total_runs,
        "Unexpected PPO run count.",
    )

    require(
        len(samples) == total_runs + 1,
        "Unexpected resource sample count.",
    )

    require(
        not idle.empty,
        "Post-benchmark idle samples are empty.",
    )

    require(
        runs["run_id"].is_unique,
        "Duplicate run IDs detected.",
    )

    require(
        set(runs["scheduler"]) == {"PPO"},
        "Unexpected scheduler.",
    )

    require(
        set(runs["model_id"]) == {metadata["model_id"]},
        "Unexpected model ID.",
    )

    require(
        runs["phase"].tolist()
        == ["cold_start"] + ["warm_cache"] * (total_runs - 1),
        "Invalid benchmark phases.",
    )

    validate_numeric_columns(
        runs,
        [
            "run_number",
            "makespan",
            "wall_time_seconds",
            "archived_runs",
            "pruned_runs",
            "step_count",
            "decision_count",
            "event_count",
            "kpi_count",
            "timestamp",
            *RESOURCE_METRICS,
        ],
    )

    for frame in (samples, idle):
        validate_numeric_columns(
            frame,
            ["timestamp", *RESOURCE_METRICS],
        )

    expected_numbers = np.arange(1, total_runs + 1)

    require(
        np.array_equal(
            runs["run_number"].to_numpy(),
            expected_numbers,
        ),
        "Invalid run ordering.",
    )

    require(
        np.array_equal(
            runs["archived_runs"].to_numpy(),
            np.minimum(expected_numbers, history_limit),
        ),
        "Invalid archive growth.",
    )

    require(
        np.array_equal(
            runs["pruned_runs"].to_numpy(),
            np.maximum(expected_numbers - history_limit, 0),
        ),
        "Invalid archive pruning.",
    )

    require(
        np.allclose(
            runs["makespan"],
            EXPECTED_MAKESPAN,
            rtol=0,
            atol=1e-8,
        ),
        "Unexpected deterministic makespan.",
    )

    expected_counters = {
        "step_count": 32,
        "decision_count": 32,
        "event_count": 64,
        "kpi_count": 1,
    }

    for metric, expected in expected_counters.items():
        require(
            (runs[metric] == expected).all(),
            f"Unexpected counter: {metric}",
        )

    require(
        np.array_equal(
            runs[list(RESOURCE_METRICS)].to_numpy(),
            samples.iloc[1:][
                list(RESOURCE_METRICS)
            ].to_numpy(),
        ),
        "Resource sample mismatch.",
    )

    for frame in (runs, samples, idle):
        require(
            (
                frame[list(RESOURCE_METRICS)] >= 0
            ).all().all(),
            "Negative resource values detected.",
        )

        require(
            frame["timestamp"].is_monotonic_increasing,
            "Invalid sample timestamp ordering.",
        )

    require(
        (runs["wall_time_seconds"] > 0).all(),
        "Invalid execution duration.",
    )

    samples.insert(
        0,
        "run_number",
        np.arange(len(samples)),
    )

    return metadata, runs, samples, idle


def analyze_ppo_memory(
    samples: pd.DataFrame,
    history_limit: int,
) -> pd.DataFrame:
    """Separate initialization from repeated-run growth."""
    phases = {
        "full_benchmark": samples,
        "cold_start": samples.iloc[:2],
        "warm_cache": samples.iloc[1:],
        "warm_archive_growth": samples[
            (samples["run_number"] >= 1)
            & (samples["run_number"] <= history_limit)
        ],
        "archive_plateau": samples[
            samples["run_number"] >= history_limit
        ],
    }

    records = []

    for phase, frame in phases.items():
        if frame.empty:
            continue

        for metric in MEMORY_METRICS:
            stats = calculate_statistics(frame[metric])

            slope = calculate_slope(
                frame["run_number"],
                frame[metric],
            )

            first_run = int(frame["run_number"].iloc[0])
            last_run = int(frame["run_number"].iloc[-1])
            intervals = last_run - first_run

            records.append({
                "phase": phase,
                "metric": metric,
                "first_run": first_run,
                "last_run": last_run,
                "run_intervals": intervals,
                **stats,
                "slope_mib_per_run": slope,
                "slope_kib_per_run": (
                    slope * 1024
                    if slope is not None
                    else None
                ),
                "average_delta_kib_per_run": (
                    stats["delta"] * 1024 / intervals
                    if intervals > 0
                    else None
                ),
            })

    return pd.DataFrame(records)


def analyze_execution_time(
    runs: pd.DataFrame,
) -> pd.DataFrame:
    """Describe cold-start and warm-cache durations."""
    groups = {
        "full_benchmark": runs,
        "cold_start": runs.iloc[:1],
        "warm_cache": runs.iloc[1:],
    }

    records = []

    for phase, frame in groups.items():
        duration = frame["wall_time_seconds"]

        records.append({
            "phase": phase,
            "run_count": len(frame),
            "makespan_mean": float(
                frame["makespan"].mean()
            ),
            "makespan_std": float(
                frame["makespan"].std(ddof=0)
            ),
            **calculate_statistics(duration),
            "total_seconds": float(duration.sum()),
        })

    return pd.DataFrame(records)


def plot_cold_start(
    samples: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Compare initial memory with first-run memory."""
    fig, ax = plt.subplots(figsize=(9, 5.5))

    x = np.arange(len(MEMORY_METRICS))

    initial = [
        samples[metric].iloc[0]
        for metric in MEMORY_METRICS
    ]

    first_run = [
        samples[metric].iloc[1]
        for metric in MEMORY_METRICS
    ]

    ax.bar(
        x - 0.18,
        initial,
        width=0.36,
        label="Before first run",
    )

    ax.bar(
        x + 0.18,
        first_run,
        width=0.36,
        label="After first run",
    )

    ax.set_xticks(
        x,
        list(MEMORY_METRICS.values()),
    )

    ax.set_title("PPO Cold-Start Memory Consumption")
    ax.set_ylabel("Memory (MiB)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    save_figure(fig, output_dir, "cold_start_memory")


def plot_warm_cache(
    samples: pd.DataFrame,
    history_limit: int,
    output_dir: Path,
) -> None:
    """Plot repeated-run growth excluding cold-start cost."""
    warm = samples.iloc[1:]

    fig, ax = plt.subplots(figsize=(11, 5.5))

    for metric, label in MEMORY_METRICS.items():
        delta = warm[metric] - warm[metric].iloc[0]

        ax.plot(
            warm["run_number"],
            delta,
            label=label,
            linewidth=1.8,
        )

    ax.axvline(
        history_limit,
        linestyle="--",
        color="black",
        alpha=0.6,
        label="Archive capacity reached",
    )

    ax.set_title("PPO Warm-Cache Memory Growth")
    ax.set_xlabel("Completed simulations")
    ax.set_ylabel("Memory change since run 1 (MiB)")
    ax.grid(alpha=0.25)
    ax.legend()

    save_figure(fig, output_dir, "warm_cache_growth")


def plot_ppo_execution_time(
    runs: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Show first-run cost and subsequent durations."""
    fig, ax = plt.subplots(figsize=(11, 5.5))

    warm = runs.iloc[1:]
    cold = runs.iloc[0]

    ax.plot(
        warm["run_number"],
        warm["wall_time_seconds"],
        marker=".",
        label="Warm-cache runs",
    )

    ax.scatter(
        cold["run_number"],
        cold["wall_time_seconds"],
        marker="D",
        s=60,
        label="Cold-start run",
        zorder=5,
    )

    ax.axhline(
        warm["wall_time_seconds"].mean(),
        linestyle="--",
        label="Warm-cache mean",
    )

    ax.set_title("PPO Simulation Wall-Clock Duration")
    ax.set_xlabel("Completed simulations")
    ax.set_ylabel("Duration (seconds)")
    ax.grid(alpha=0.25)
    ax.legend()

    save_figure(fig, output_dir, "execution_time")


def plot_ppo_makespan(
    runs: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Visualize deterministic scheduling consistency."""
    fig, ax = plt.subplots(figsize=(11, 5.5))

    ax.plot(
        runs["run_number"],
        runs["makespan"],
        marker=".",
        label="MaskablePPO",
    )

    ax.set_ylim(
        EXPECTED_MAKESPAN - 1,
        EXPECTED_MAKESPAN + 1,
    )

    ax.set_title("PPO Deterministic Makespan Stability")
    ax.set_xlabel("Completed simulations")
    ax.set_ylabel("Makespan")
    ax.grid(alpha=0.25)
    ax.legend()

    save_figure(fig, output_dir, "makespan_stability")


def analyze(root: Path) -> Path:
    """Generate PPO resource reports and figures."""
    metadata, runs, samples, idle = load_ppo_data(root)

    history_limit = metadata["history_limit"]

    output_dir = root / "analysis"
    figures_dir = output_dir / "figures"

    figures_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    memory = analyze_ppo_memory(
        samples,
        history_limit,
    )

    execution = analyze_execution_time(runs)

    memory.to_csv(
        output_dir / "memory_phase_statistics.csv",
        index=False,
    )

    execution.to_csv(
        output_dir / "execution_statistics.csv",
        index=False,
    )

    cold_rss = float(
        samples["rss_mib"].iloc[1]
        - samples["rss_mib"].iloc[0]
    )

    warm_rss = float(
        samples["rss_mib"].iloc[-1]
        - samples["rss_mib"].iloc[1]
    )

    total_rss = cold_rss + warm_rss

    cold_duration = float(
        runs["wall_time_seconds"].iloc[0]
    )

    warm_duration = float(
        runs["wall_time_seconds"].iloc[1:].mean()
    )

    report = {
        "experiment_id": metadata["experiment_id"],
        "model_id": metadata["model_id"],
        "model_sha256": metadata["model_sha256"],
        "configured_inference_device": (
            metadata["configured_inference_device"]
        ),
        "deterministic": metadata["deterministic"],
        "total_runs": len(runs),
        "resource_samples": len(samples),
        "post_benchmark_idle_samples": len(idle),
        "history_limit": history_limit,
        "final_archived_runs": int(
            runs["archived_runs"].iloc[-1]
        ),
        "pruned_runs": int(
            runs["pruned_runs"].iloc[-1]
        ),
        "cold_start": {
            "rss_delta_mib": cold_rss,
            "wall_time_seconds": cold_duration,
            "rss_growth_share_percent": (
                cold_rss / total_rss * 100
                if total_rss != 0
                else None
            ),
        },
        "warm_cache": {
            "completed_runs": len(runs) - 1,
            "rss_delta_mib": warm_rss,
            "mean_wall_time_seconds": warm_duration,
        },
        "resource_statistics": {
            metric: calculate_statistics(samples[metric])
            for metric in RESOURCE_METRICS
        },
        "post_benchmark_idle": {
            metric: calculate_statistics(idle[metric])
            for metric in RESOURCE_METRICS
        },
        "methodology": {
            "standard_deviation": "population",
            "growth_slope": "ordinary least squares",
            "independent_trials": False,
            "inferential_tests": False,
            "cold_start_scope": (
                "First-run process growth, including model "
                "loading, runtime initialization and archiving."
            ),
            "wall_time_scope": (
                "End-to-end simulation duration, "
                "not isolated inference latency."
            ),
        },
    }

    (output_dir / "analysis_summary.json").write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    plot_memory_growth(
        samples,
        history_limit,
        figures_dir,
    )

    plot_cold_start(samples, figures_dir)

    plot_warm_cache(
        samples,
        history_limit,
        figures_dir,
    )

    plot_memory_plateau(
        samples,
        history_limit,
        figures_dir,
    )

    plot_archive_pruning(
        runs,
        history_limit,
        figures_dir,
    )

    plot_resource_stability(samples, figures_dir)

    plot_ppo_execution_time(runs, figures_dir)

    plot_ppo_makespan(runs, figures_dir)

    plot_post_benchmark_idle(idle, figures_dir)

    print("\n========== PPO MEMORY PHASE STATISTICS ==========")

    print(
        memory[
            [
                "phase",
                "metric",
                "sample_count",
                "delta",
                "slope_kib_per_run",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    print("\n========== PPO EXECUTION STATISTICS ==========")

    print(
        execution.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    print("\n========== PPO ANALYSIS SUMMARY ==========")

    print(json.dumps(report, indent=2))

    print("\nOutput directory:", output_dir)

    print("\nPPO RESOURCE ANALYSIS: PASSED")

    return output_dir


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="Analyze PPO resource benchmarks",
    )

    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        required=True,
        help="Completed PPO benchmark directory.",
    )

    args = parser.parse_args()

    analyze(args.benchmark_dir)


if __name__ == "__main__":
    main()