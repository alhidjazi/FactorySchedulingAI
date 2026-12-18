"""Compare baseline and PPO server resource benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.resource_benchmarks.analyze_ppo_resources import (
    load_ppo_data,
)
from experiments.resource_benchmarks.analyze_resources import (
    MEMORY_METRICS,
    RESOURCE_METRICS,
    calculate_slope,
    calculate_statistics,
    load_data,
    read_json,
    require,
    save_figure,
)

COMPARABLE_SETTINGS = (
    "platform",
    "python_version",
    "protocol_version",
    "seed",
    "job_count",
    "machine_count",
    "simulation_speed",
    "settle_seconds",
    "history_limit",
    "trace_limit",
    "storage",
    "breakdown",
    "setup",
    "processing_time_uncertainty",
)


def validate_comparability(
    baseline: dict,
    ppo: dict,
) -> None:
    """Reject incompatible benchmark configurations."""
    for setting in COMPARABLE_SETTINGS:
        require(
            setting in baseline and setting in ppo,
            f"Missing comparison setting: {setting}",
        )

        require(
            baseline[setting] == ppo[setting],
            f"Incompatible benchmark setting: {setting}",
        )

    require(
        baseline["total_runs"] == ppo["total_runs"],
        "Different benchmark run counts.",
    )

    require(
        baseline["total_runs"] > baseline["history_limit"],
        "Insufficient runs for plateau comparison.",
    )

    require(
        ppo["deterministic"] is True,
        "PPO inference must be deterministic.",
    )

    require(
        ppo["configured_inference_device"] == "cpu",
        "Expected CPU inference.",
    )


def compare_memory(
    datasets: dict[str, pd.DataFrame],
    history_limit: int,
) -> pd.DataFrame:
    """Compare memory consumption across equivalent phases."""
    records = []

    for benchmark, samples in datasets.items():
        phases = {
            "full_benchmark": samples,
            "first_run": samples.iloc[:2],
            "repeated_runs": samples.iloc[1:],
            "archive_growth": samples[
                (samples["run_number"] >= 1)
                & (samples["run_number"] <= history_limit)
            ],
            "archive_plateau": samples[
                samples["run_number"] >= history_limit
            ],
        }

        for phase, frame in phases.items():
            for metric in MEMORY_METRICS:
                stats = calculate_statistics(frame[metric])

                slope = calculate_slope(
                    frame["run_number"],
                    frame[metric],
                )

                records.append({
                    "benchmark": benchmark,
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
                })

    return pd.DataFrame(records)


def compare_execution(
    baseline: pd.DataFrame,
    ppo: pd.DataFrame,
) -> pd.DataFrame:
    """Compare descriptive end-to-end run durations."""
    groups = {
        scheduler: baseline[
            baseline["scheduler"] == scheduler
        ]
        for scheduler in ("FIFO", "SPT", "EDD")
    }

    groups.update({
        "PPO_all": ppo,
        "PPO_cold_start": ppo.iloc[:1],
        "PPO_warm_cache": ppo.iloc[1:],
    })

    records = []

    for name, frame in groups.items():
        duration = frame["wall_time_seconds"]

        records.append({
            "group": name,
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


def compare_resources(
    datasets: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Compare process resource stability."""
    records = []

    for benchmark, samples in datasets.items():
        for metric in RESOURCE_METRICS:
            records.append({
                "benchmark": benchmark,
                "metric": metric,
                **calculate_statistics(samples[metric]),
            })

    return pd.DataFrame(records)


def plot_absolute_memory(
    datasets: dict[str, pd.DataFrame],
    history_limit: int,
    output_dir: Path,
) -> None:
    """Compare absolute process memory consumption."""
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(11, 10),
        sharex=True,
    )

    for ax, (metric, label) in zip(
        axes,
        MEMORY_METRICS.items(),
        strict=True,
    ):
        for benchmark, samples in datasets.items():
            ax.plot(
                samples["run_number"],
                samples[metric],
                label=benchmark,
                linewidth=1.8,
            )

        ax.axvline(
            history_limit,
            linestyle="--",
            color="black",
            alpha=0.5,
        )

        ax.set_ylabel(f"{label} (MiB)")
        ax.grid(alpha=0.25)
        ax.legend()

    axes[0].set_title(
        "Baseline vs PPO: Absolute Memory Consumption"
    )

    axes[-1].set_xlabel("Completed simulations")

    save_figure(
        fig,
        output_dir,
        "absolute_memory_comparison",
    )


def plot_repeated_growth(
    datasets: dict[str, pd.DataFrame],
    history_limit: int,
    output_dir: Path,
) -> None:
    """Compare growth relative to the first completed run."""
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(11, 10),
        sharex=True,
    )

    for ax, (metric, label) in zip(
        axes,
        MEMORY_METRICS.items(),
        strict=True,
    ):
        for benchmark, samples in datasets.items():
            repeated = samples.iloc[1:]

            delta = (
                repeated[metric]
                - repeated[metric].iloc[0]
            )

            ax.plot(
                repeated["run_number"],
                delta,
                label=benchmark,
                linewidth=1.8,
            )

        ax.axvline(
            history_limit,
            linestyle="--",
            color="black",
            alpha=0.5,
        )

        ax.set_ylabel(f"{label} change (MiB)")
        ax.grid(alpha=0.25)
        ax.legend()

    axes[0].set_title(
        "Repeated-Run Growth Excluding First-Run Cost"
    )

    axes[-1].set_xlabel("Completed simulations")

    save_figure(
        fig,
        output_dir,
        "repeated_memory_growth",
    )


def plot_plateau_comparison(
    datasets: dict[str, pd.DataFrame],
    history_limit: int,
    output_dir: Path,
) -> None:
    """Compare memory growth after archive saturation."""
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(11, 10),
        sharex=True,
    )

    for ax, (metric, label) in zip(
        axes,
        MEMORY_METRICS.items(),
        strict=True,
    ):
        for benchmark, samples in datasets.items():
            plateau = samples[
                samples["run_number"] >= history_limit
            ]

            delta = (
                plateau[metric]
                - plateau[metric].iloc[0]
            ) * 1024

            ax.plot(
                plateau["run_number"],
                delta,
                marker=".",
                label=benchmark,
            )

        ax.set_ylabel(f"{label} change (KiB)")
        ax.grid(alpha=0.25)
        ax.legend()

    axes[0].set_title(
        "Baseline vs PPO: Archive Plateau"
    )

    axes[-1].set_xlabel("Completed simulations")

    save_figure(
        fig,
        output_dir,
        "archive_plateau_comparison",
    )


def plot_slope_comparison(
    memory: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Compare archive plateau regression slopes."""
    plateau = memory[
        memory["phase"] == "archive_plateau"
    ]

    fig, ax = plt.subplots(figsize=(9, 5.5))

    x = np.arange(len(MEMORY_METRICS))

    for index, benchmark in enumerate(
        ("Baseline", "PPO")
    ):
        group = (
            plateau[
                plateau["benchmark"] == benchmark
            ]
            .set_index("metric")
            .loc[list(MEMORY_METRICS)]
        )

        offset = (index - 0.5) * 0.36

        ax.bar(
            x + offset,
            group["slope_kib_per_run"],
            width=0.36,
            label=benchmark,
        )

    ax.set_xticks(
        x,
        list(MEMORY_METRICS.values()),
    )

    ax.set_title(
        "Archive Plateau Memory Growth Slopes"
    )

    ax.set_ylabel("OLS slope (KiB/run)")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    save_figure(
        fig,
        output_dir,
        "plateau_slope_comparison",
    )


def plot_execution_comparison(
    baseline: pd.DataFrame,
    ppo: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Compare descriptive wall-clock distributions."""
    labels = [
        "FIFO",
        "SPT",
        "EDD",
        "PPO warm",
    ]

    durations = [
        baseline.loc[
            baseline["scheduler"] == scheduler,
            "wall_time_seconds",
        ].to_numpy()
        for scheduler in ("FIFO", "SPT", "EDD")
    ]

    durations.append(
        ppo.iloc[1:]["wall_time_seconds"].to_numpy()
    )

    fig, ax = plt.subplots(figsize=(9, 5.5))

    ax.boxplot(
        durations,
        tick_labels=labels,
        showmeans=True,
    )

    ax.scatter(
        4,
        ppo["wall_time_seconds"].iloc[0],
        marker="D",
        s=60,
        label="PPO first run",
        zorder=5,
    )

    ax.set_title(
        "End-to-End Simulation Duration Comparison"
    )

    ax.set_ylabel("Wall-clock duration (seconds)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    save_figure(
        fig,
        output_dir,
        "execution_time_comparison",
    )


def plot_resource_comparison(
    datasets: dict[str, pd.DataFrame],
    output_dir: Path,
) -> None:
    """Compare threads, descriptors and swap."""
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
        for benchmark, samples in datasets.items():
            ax.plot(
                samples["run_number"],
                samples[metric],
                label=benchmark,
                linewidth=1.8,
            )

        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
        ax.legend()

    axes[0].set_title(
        "Baseline vs PPO: Process Resource Stability"
    )

    axes[-1].set_xlabel("Completed simulations")

    save_figure(
        fig,
        output_dir,
        "resource_stability_comparison",
    )


def plot_idle_comparison(
    datasets: dict[str, pd.DataFrame],
    output_dir: Path,
) -> None:
    """Compare post-benchmark idle memory changes."""
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(11, 9),
        sharex=True,
    )

    for ax, (metric, label) in zip(
        axes,
        MEMORY_METRICS.items(),
        strict=True,
    ):
        for benchmark, idle in datasets.items():
            elapsed = (
                idle["timestamp"]
                - idle["timestamp"].iloc[0]
            )

            delta = (
                idle[metric]
                - idle[metric].iloc[0]
            ) * 1024

            ax.plot(
                elapsed,
                delta,
                label=benchmark,
                linewidth=1.8,
                linestyle=(
                    "--" if benchmark == "PPO" else "-"
                ),
            )

        ax.set_ylabel(f"{label} change (KiB)")
        ax.grid(alpha=0.25)
        ax.legend()

    axes[0].set_title(
        "Post-Benchmark Idle Memory Stability"
    )

    axes[-1].set_xlabel("Elapsed time (seconds)")

    save_figure(
        fig,
        output_dir,
        "idle_stability_comparison",
    )


def build_summary(
    baseline_metadata: dict,
    ppo_metadata: dict,
    memory: pd.DataFrame,
    resources: pd.DataFrame,
    idle_datasets: dict[str, pd.DataFrame],
) -> dict:
    """Build a reproducible descriptive comparison report."""
    comparisons = {}

    for metric in MEMORY_METRICS:
        group = memory[
            memory["metric"] == metric
        ]

        full = group[
            group["phase"] == "full_benchmark"
        ].set_index("benchmark")

        plateau = group[
            group["phase"] == "archive_plateau"
        ].set_index("benchmark")

        baseline_slope = float(
            plateau.loc[
                "Baseline",
                "slope_kib_per_run",
            ]
        )

        ppo_slope = float(
            plateau.loc[
                "PPO",
                "slope_kib_per_run",
            ]
        )

        baseline_final = float(
            full.loc["Baseline", "final"]
        )

        ppo_final = float(
            full.loc["PPO", "final"]
        )

        comparisons[metric] = {
            "baseline_initial_mib": float(
                full.loc["Baseline", "initial"]
            ),
            "ppo_initial_mib": float(
                full.loc["PPO", "initial"]
            ),
            "baseline_final_mib": baseline_final,
            "ppo_final_mib": ppo_final,
            "final_difference_mib": (
                ppo_final - baseline_final
            ),
            "baseline_total_delta_mib": float(
                full.loc["Baseline", "delta"]
            ),
            "ppo_total_delta_mib": float(
                full.loc["PPO", "delta"]
            ),
            "baseline_plateau_delta_kib": float(
                plateau.loc["Baseline", "delta"]
                * 1024
            ),
            "ppo_plateau_delta_kib": float(
                plateau.loc["PPO", "delta"]
                * 1024
            ),
            "baseline_plateau_slope_kib_per_run": (
                baseline_slope
            ),
            "ppo_plateau_slope_kib_per_run": (
                ppo_slope
            ),
            "ppo_plateau_slope_reduction_percent": (
                (1 - ppo_slope / baseline_slope) * 100
                if baseline_slope > 0
                else None
            ),
        }

    return {
        "baseline_experiment_id": (
            baseline_metadata["experiment_id"]
        ),
        "ppo_experiment_id": (
            ppo_metadata["experiment_id"]
        ),
        "model_id": ppo_metadata["model_id"],
        "model_sha256": ppo_metadata["model_sha256"],
        "comparable_settings": {
            setting: baseline_metadata[setting]
            for setting in COMPARABLE_SETTINGS
        },
        "runs_per_benchmark": (
            baseline_metadata["total_runs"]
        ),
        "total_runs": (
            baseline_metadata["total_runs"]
            + ppo_metadata["total_runs"]
        ),
        "memory_comparison": comparisons,
        "resource_statistics": resources.to_dict(
            orient="records"
        ),
        "post_benchmark_idle": {
            benchmark: {
                metric: calculate_statistics(
                    idle[metric]
                )
                for metric in RESOURCE_METRICS
            }
            for benchmark, idle in idle_datasets.items()
        },
        "methodology": {
            "standard_deviation": "population",
            "growth_slope": "ordinary least squares",
            "independent_trials": False,
            "inferential_tests": False,
            "process_scope": (
                "Whole server process, including runtime, "
                "model cache and archived simulation traces."
            ),
            "wall_time_scope": (
                "End-to-end duration; baseline and PPO "
                "use different adapter step counts."
            ),
            "limitations": (
                "Single reference scenario and seed; "
                "separate server processes; no isolated "
                "inference latency or long-term leak proof."
            ),
        },
    }


def analyze(
    baseline_dir: Path,
    ppo_dir: Path,
    output_dir: Path,
) -> Path:
    """Generate comparative reports and scientific figures."""
    baseline_metadata = read_json(
        baseline_dir / "metadata.json"
    )

    ppo_metadata = read_json(
        ppo_dir / "metadata.json"
    )

    validate_comparability(
        baseline_metadata,
        ppo_metadata,
    )

    _, baseline_runs, baseline_samples, baseline_idle = (
        load_data(baseline_dir)
    )

    _, ppo_runs, ppo_samples, ppo_idle = (
        load_ppo_data(ppo_dir)
    )

    history_limit = baseline_metadata["history_limit"]

    datasets = {
        "Baseline": baseline_samples,
        "PPO": ppo_samples,
    }

    idle_datasets = {
        "Baseline": baseline_idle,
        "PPO": ppo_idle,
    }

    figures_dir = output_dir / "figures"

    figures_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    memory = compare_memory(
        datasets,
        history_limit,
    )

    execution = compare_execution(
        baseline_runs,
        ppo_runs,
    )

    resources = compare_resources(datasets)

    memory.to_csv(
        output_dir / "memory_comparison.csv",
        index=False,
    )

    execution.to_csv(
        output_dir / "execution_comparison.csv",
        index=False,
    )

    resources.to_csv(
        output_dir / "resource_comparison.csv",
        index=False,
    )

    summary = build_summary(
        baseline_metadata,
        ppo_metadata,
        memory,
        resources,
        idle_datasets,
    )

    (output_dir / "comparison_summary.json").write_text(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    plot_absolute_memory(
        datasets,
        history_limit,
        figures_dir,
    )

    plot_repeated_growth(
        datasets,
        history_limit,
        figures_dir,
    )

    plot_plateau_comparison(
        datasets,
        history_limit,
        figures_dir,
    )

    plot_slope_comparison(
        memory,
        figures_dir,
    )

    plot_execution_comparison(
        baseline_runs,
        ppo_runs,
        figures_dir,
    )

    plot_resource_comparison(
        datasets,
        figures_dir,
    )

    plot_idle_comparison(
        idle_datasets,
        figures_dir,
    )

    print("\n========== MEMORY COMPARISON ==========")

    print(
        memory[
            [
                "benchmark",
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

    print("\n========== EXECUTION COMPARISON ==========")

    print(
        execution.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    print("\n========== COMPARISON SUMMARY ==========")

    print(json.dumps(summary, indent=2))

    print("\nOutput directory:", output_dir)

    print("\nRESOURCE COMPARISON: PASSED")

    return output_dir


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="Compare baseline and PPO resources",
    )

    parser.add_argument(
        "--baseline-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--ppo-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    analyze(
        args.baseline_dir,
        args.ppo_dir,
        args.output_dir,
    )


if __name__ == "__main__":
    main()