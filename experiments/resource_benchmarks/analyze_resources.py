"""Analyze and visualize baseline server resource benchmarks."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt

MEMORY_METRICS = {
    "rss_mib": "RSS",
    "pss_mib": "PSS",
    "uss_mib": "USS",
}

RESOURCE_METRICS = {
    **MEMORY_METRICS,
    "peak_rss_mib": "Peak RSS",
    "swap_mib": "Swap",
    "threads": "Threads",
    "fds": "File descriptors",
}

SCHEDULERS = ["FIFO", "SPT", "EDD"]

EXPECTED_MAKESPANS = {
    "FIFO": 87.98,
    "SPT": 76.25,
    "EDD": 82.98,
}

FIGURE_DPI = 300


def read_json(path: Path) -> dict:
    """Read a JSON experiment file."""
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def require(condition: bool, message: str) -> None:
    """Validate an analysis invariant."""
    if not condition:
        raise ValueError(message)


def validate_numeric_columns(
    df: pd.DataFrame,
    columns: list[str],
) -> None:
    """Reject missing or non-finite numeric values."""
    missing = set(columns) - set(df.columns)

    require(
        not missing,
        f"Missing columns: {sorted(missing)}",
    )

    for column in columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="raise",
        )

    require(
        np.isfinite(
            df[columns].to_numpy(dtype=float)
        ).all(),
        "Non-finite numeric values detected.",
    )


def load_data(
    root: Path,
) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load and validate resource benchmark data."""
    metadata = read_json(root / "metadata.json")

    require(
        metadata["status"] == "completed",
        "Experiment is not completed.",
    )

    runs = pd.read_csv(
    root / "baseline_resources.csv",
    )

    samples = pd.read_csv(
        root / "resource_samples.csv",
    )

    idle = pd.read_csv(
        root / "post_benchmark_idle.csv",
    )

    total_runs = metadata["total_runs"]
    repeats = metadata["repeats_per_scheduler"]
    history_limit = metadata["history_limit"]

    require(
        len(runs) == total_runs,
        "Unexpected benchmark row count.",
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
        set(runs["scheduler"]) == set(SCHEDULERS),
        "Unexpected scheduler distribution.",
    )

    validate_numeric_columns(
        runs,
        [
            "run_number",
            "cycle",
            "makespan",
            "wall_time_seconds",
            "archived_runs",
            "pruned_runs",
            "timestamp",
            *RESOURCE_METRICS,
        ],
    )

    for frame in (samples, idle):
        validate_numeric_columns(
            frame,
            ["timestamp", *RESOURCE_METRICS],
        )

    expected_numbers = np.arange(
        1,
        total_runs + 1,
    )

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
            np.maximum(
                expected_numbers - history_limit,
                0,
            ),
        ),
        "Invalid archive pruning.",
    )

    for scheduler in SCHEDULERS:
        group = runs[runs["scheduler"] == scheduler]

        require(
            len(group) == repeats,
            f"Unexpected repetition count: {scheduler}",
        )

        require(
            np.allclose(
                group["makespan"],
                EXPECTED_MAKESPANS[scheduler],
                rtol=0,
                atol=1e-8,
            ),
            f"Non-deterministic makespan: {scheduler}",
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


def calculate_statistics(
    values: pd.Series,
) -> dict:
    """Calculate descriptive population statistics."""
    data = values.to_numpy(dtype=float)

    return {
        "sample_count": len(data),
        "initial": float(data[0]),
        "final": float(data[-1]),
        "minimum": float(data.min()),
        "maximum": float(data.max()),
        "mean": float(data.mean()),
        "median": float(np.median(data)),
        "std": float(data.std(ddof=0)),
        "delta": float(data[-1] - data[0]),
    }


def calculate_slope(
    x: pd.Series,
    y: pd.Series,
) -> float | None:
    """Estimate a descriptive linear growth slope."""
    if len(x) < 2 or x.nunique() < 2:
        return None

    regression = statistics.linear_regression(
        x.to_numpy(dtype=float),
        y.to_numpy(dtype=float),
    )

    return float(regression.slope)


def analyze_memory(
    samples: pd.DataFrame,
    history_limit: int,
) -> pd.DataFrame:
    """Analyze memory before and after archive saturation."""
    phases = {
        "full_benchmark": samples,
        "archive_growth": samples[
            samples["run_number"] <= history_limit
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

            intervals = (
                int(frame["run_number"].iloc[-1])
                - int(frame["run_number"].iloc[0])
            )

            records.append({
                "phase": phase,
                "metric": metric,
                "first_run": int(
                    frame["run_number"].iloc[0]
                ),
                "last_run": int(
                    frame["run_number"].iloc[-1]
                ),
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


def analyze_schedulers(
    runs: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize deterministic runs and execution durations."""
    records = []

    for scheduler in SCHEDULERS:
        group = runs[
            runs["scheduler"] == scheduler
        ]

        makespan = group["makespan"]
        duration = group["wall_time_seconds"]

        records.append({
            "scheduler": scheduler,
            "run_count": len(group),
            "makespan_mean": float(makespan.mean()),
            "makespan_std": float(
                makespan.std(ddof=0)
            ),
            "makespan_min": float(makespan.min()),
            "makespan_max": float(makespan.max()),
            "wall_time_mean": float(duration.mean()),
            "wall_time_std": float(
                duration.std(ddof=0)
            ),
            "wall_time_median": float(
                duration.median()
            ),
            "wall_time_min": float(duration.min()),
            "wall_time_max": float(duration.max()),
            "wall_time_total": float(duration.sum()),
        })

    return pd.DataFrame(records)


def save_figure(
    fig,
    output_dir: Path,
    name: str,
) -> None:
    """Export a figure in raster and vector formats."""
    try:
        fig.tight_layout()

        fig.savefig(
            output_dir / f"{name}.png",
            dpi=FIGURE_DPI,
            bbox_inches="tight",
        )

        fig.savefig(
            output_dir / f"{name}.svg",
            bbox_inches="tight",
        )

        print(f"Figure generated: {name}")

    finally:
        plt.close(fig)


def plot_memory_growth(
    samples: pd.DataFrame,
    history_limit: int,
    output_dir: Path,
) -> None:
    """Plot memory consumption over all completed runs."""
    fig, ax = plt.subplots(figsize=(11, 5.5))

    for metric, label in MEMORY_METRICS.items():
        ax.plot(
            samples["run_number"],
            samples[metric],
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

    ax.set_title("Server Memory Consumption")
    ax.set_xlabel("Completed simulations")
    ax.set_ylabel("Memory (MiB)")
    ax.grid(alpha=0.25)
    ax.legend()

    save_figure(fig, output_dir, "memory_growth")


def plot_memory_plateau(
    samples: pd.DataFrame,
    history_limit: int,
    output_dir: Path,
) -> None:
    """Plot memory deltas after archive saturation."""
    plateau = samples[
        samples["run_number"] >= history_limit
    ]

    if len(plateau) < 2:
        print("Skipping memory plateau: insufficient samples.")
        return

    fig, ax = plt.subplots(figsize=(11, 5.5))

    for metric, label in MEMORY_METRICS.items():
        delta = (
            plateau[metric]
            - plateau[metric].iloc[0]
        ) * 1024

        ax.plot(
            plateau["run_number"],
            delta,
            marker=".",
            label=label,
        )

    ax.set_title("Memory Growth After Archive Saturation")
    ax.set_xlabel("Completed simulations")
    ax.set_ylabel("Memory change (KiB)")
    ax.grid(alpha=0.25)
    ax.legend()

    save_figure(fig, output_dir, "memory_plateau")


def plot_archive_pruning(
    runs: pd.DataFrame,
    history_limit: int,
    output_dir: Path,
) -> None:
    """Visualize bounded archive retention."""
    fig, ax = plt.subplots(figsize=(11, 5.5))

    x = np.r_[0, runs["run_number"].to_numpy()]

    ax.plot(
        x,
        np.r_[0, runs["archived_runs"].to_numpy()],
        label="Archived runs",
        linewidth=2,
    )

    ax.plot(
        x,
        np.r_[0, runs["pruned_runs"].to_numpy()],
        label="Pruned runs",
        linewidth=2,
    )

    ax.axhline(
        history_limit,
        linestyle="--",
        color="black",
        alpha=0.5,
        label="Archive capacity",
    )

    ax.set_title("LiveMonitor Archive Retention")
    ax.set_xlabel("Completed simulations")
    ax.set_ylabel("Run count")
    ax.grid(alpha=0.25)
    ax.legend()

    save_figure(fig, output_dir, "archive_pruning")


def plot_resource_stability(
    samples: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Plot threads, descriptors and swap separately."""
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(11, 8),
        sharex=True,
    )

    metrics = {
        "threads": "Threads",
        "fds": "File descriptors",
        "swap_mib": "Swap (MiB)",
    }

    for ax, (metric, label) in zip(
        axes,
        metrics.items(),
        strict=True,
    ):
        ax.plot(
            samples["run_number"],
            samples[metric],
            linewidth=1.8,
        )

        ax.set_ylabel(label)
        ax.grid(alpha=0.25)

        minimum = float(samples[metric].min())
        maximum = float(samples[metric].max())

        if minimum == maximum:
            ax.set_ylim(
                max(0, minimum - 1),
                maximum + 1,
            )

    axes[0].set_title("Server Resource Stability")
    axes[-1].set_xlabel("Completed simulations")

    save_figure(fig, output_dir, "resource_stability")


def plot_makespan_stability(
    runs: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Plot repeated deterministic scheduling outcomes."""
    fig, ax = plt.subplots(figsize=(11, 5.5))

    for scheduler in SCHEDULERS:
        group = runs[
            runs["scheduler"] == scheduler
        ]

        ax.plot(
            group["cycle"],
            group["makespan"],
            marker=".",
            label=scheduler,
        )

    ax.set_title("Deterministic Makespan Stability")
    ax.set_xlabel("Repetition")
    ax.set_ylabel("Makespan")
    ax.grid(alpha=0.25)
    ax.legend()

    save_figure(fig, output_dir, "makespan_stability")


def plot_execution_time(
    runs: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Plot descriptive wall-clock duration distributions."""
    fig, ax = plt.subplots(figsize=(8, 5.5))

    durations = [
        runs.loc[
            runs["scheduler"] == scheduler,
            "wall_time_seconds",
        ].to_numpy()
        for scheduler in SCHEDULERS
    ]

    ax.boxplot(
        durations,
        tick_labels=SCHEDULERS,
        showmeans=True,
    )

    ax.set_title("Simulation Wall-Clock Duration")
    ax.set_xlabel("Scheduling algorithm")
    ax.set_ylabel("Duration (seconds)")
    ax.grid(axis="y", alpha=0.25)

    save_figure(fig, output_dir, "execution_time")


def plot_post_benchmark_idle(
    idle: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Plot memory changes during post-benchmark idle."""
    fig, ax = plt.subplots(figsize=(11, 5.5))

    elapsed = (
        idle["timestamp"]
        - idle["timestamp"].iloc[0]
    )

    for metric, label in MEMORY_METRICS.items():
        delta = (
            idle[metric] - idle[metric].iloc[0]
        ) * 1024

        ax.plot(
            elapsed,
            delta,
            label=label,
            linewidth=1.8,
        )

    ax.set_title("Post-Benchmark Idle Memory Stability")
    ax.set_xlabel("Elapsed time (seconds)")
    ax.set_ylabel("Memory change (KiB)")
    ax.grid(alpha=0.25)
    ax.legend()

    save_figure(
        fig,
        output_dir,
        "post_benchmark_idle",
    )


def analyze(root: Path) -> Path:
    """Generate statistical reports and scientific figures."""
    metadata, runs, samples, idle = load_data(root)

    history_limit = metadata["history_limit"]

    output_dir = root / "analysis"
    figures_dir = output_dir / "figures"

    figures_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    memory = analyze_memory(
        samples,
        history_limit,
    )

    schedulers = analyze_schedulers(runs)

    idle_summary = {
        metric: calculate_statistics(idle[metric])
        for metric in RESOURCE_METRICS
    }

    memory.to_csv(
        output_dir / "memory_phase_statistics.csv",
        index=False,
    )

    schedulers.to_csv(
        output_dir / "scheduler_statistics.csv",
        index=False,
    )

    report = {
        "experiment_id": metadata["experiment_id"],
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
        "total_rss_growth_percent": float(
            (
                samples["rss_mib"].iloc[-1]
                / samples["rss_mib"].iloc[0]
                - 1
            ) * 100
        ),
        "resource_statistics": {
            metric: calculate_statistics(
                samples[metric]
            )
            for metric in RESOURCE_METRICS
        },
        "post_benchmark_idle": idle_summary,
        "methodology": {
            "standard_deviation": "population",
            "growth_slope": "ordinary least squares",
            "independent_trials": False,
            "inferential_tests": False,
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

    plot_makespan_stability(runs, figures_dir)

    plot_execution_time(runs, figures_dir)

    plot_post_benchmark_idle(idle, figures_dir)

    print("\n========== MEMORY PHASE STATISTICS ==========")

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

    print("\n========== SCHEDULER STATISTICS ==========")

    print(
        schedulers.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    print("\n========== ANALYSIS SUMMARY ==========")

    print(json.dumps(report, indent=2))

    print("\nOutput directory:", output_dir)

    print("\nRESOURCE ANALYSIS: PASSED")

    return output_dir


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="Analyze baseline resource benchmarks"
    )

    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        required=True,
        help="Completed benchmark experiment directory.",
    )

    args = parser.parse_args()

    analyze(args.benchmark_dir)


if __name__ == "__main__":
    main()