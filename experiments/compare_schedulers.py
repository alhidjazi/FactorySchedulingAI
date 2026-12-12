import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SCHEDULERS = ["FIFO", "SPT", "EDD", "PPO"]
BASELINE_SCHEDULERS = ["FIFO", "SPT", "EDD"]

MINIMIZATION_METRICS = [
    "makespan",
    "mean_flow_time",
    "total_tardiness",
    "mean_tardiness",
]

METRICS = [
    *MINIMIZATION_METRICS,
    "overall_machine_utilization",
    "utilization_M1",
    "utilization_M2",
    "utilization_M3",
]

KEY_COLUMNS = [
    "scenario_id",
    "seed",
    "scheduler",
]

REQUIRED_COLUMNS = [
    "scenario_id",
    "seed",
    "job_count",
    "machine_count",
    "scheduler",
    *METRICS,
]


def load_results(
    baseline_path: Path,
    ppo_path: Path,
) -> pd.DataFrame:
    """Load and validate paired scheduler results."""

    baseline = pd.read_csv(baseline_path)
    ppo = pd.read_csv(ppo_path)

    if set(baseline.columns) != set(ppo.columns):
        raise ValueError(
            "Baseline and PPO CSV schemas do not match."
        )

    if set(baseline["scheduler"]) != set(
        BASELINE_SCHEDULERS
    ):
        raise ValueError(
            "Unexpected baseline schedulers."
        )

    if set(ppo["scheduler"]) != {"PPO"}:
        raise ValueError(
            "PPO results must contain only PPO."
        )

    combined = pd.concat(
        [baseline, ppo],
        ignore_index=True,
    )

    validate_results(combined)

    return combined


def validate_results(
    results: pd.DataFrame,
) -> None:
    """Validate the experimental dataset."""

    if results.empty:
        raise ValueError(
            "Experimental results cannot be empty."
        )

    missing_columns = (
        set(REQUIRED_COLUMNS) - set(results.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing columns: {sorted(missing_columns)}"
        )

    if results.isna().any().any():
        raise ValueError(
            "Results contain missing values."
        )

    if results.duplicated(KEY_COLUMNS).any():
        raise ValueError(
            "Duplicate experimental results detected."
        )

    if set(results["scheduler"]) != set(SCHEDULERS):
        raise ValueError(
            "Unexpected scheduler configuration."
        )

    if results["scenario_id"].nunique() != 1:
        raise ValueError(
            "Results must belong to one scenario."
        )

    if set(results["job_count"]) != {10}:
        raise ValueError(
            "Expected a 10-job scenario."
        )

    if set(results["machine_count"]) != {3}:
        raise ValueError(
            "Expected a 3-machine scenario."
        )

    if not (
        results.groupby("seed")["scheduler"]
        .nunique()
        .eq(len(SCHEDULERS))
        .all()
    ):
        raise ValueError(
            "Incomplete paired experiments detected."
        )

    numeric_columns = [
        "seed",
        "job_count",
        "machine_count",
        *METRICS,
    ]

    numeric = results[numeric_columns].to_numpy(
        dtype=float
    )

    if not np.isfinite(numeric).all():
        raise ValueError(
            "Results contain non-finite numeric values."
        )

    if not (results["makespan"] > 0).all():
        raise ValueError(
            "Makespan must be positive."
        )

    if not (results["mean_flow_time"] > 0).all():
        raise ValueError(
            "Mean flow time must be positive."
        )

    if not (results["total_tardiness"] >= 0).all():
        raise ValueError(
            "Total tardiness cannot be negative."
        )

    if not np.allclose(
        results["mean_tardiness"],
        results["total_tardiness"]
        / results["job_count"],
    ):
        raise ValueError(
            "Inconsistent mean tardiness values."
        )

    utilization_columns = [
        "overall_machine_utilization",
        "utilization_M1",
        "utilization_M2",
        "utilization_M3",
    ]

    for column in utilization_columns:
        if not results[column].between(
            0, 100
        ).all():
            raise ValueError(
                f"Invalid utilization values: {column}"
            )

    machine_mean = results[
        [
            "utilization_M1",
            "utilization_M2",
            "utilization_M3",
        ]
    ].mean(axis=1)

    if not np.allclose(
        results["overall_machine_utilization"],
        machine_mean,
    ):
        raise ValueError(
            "Inconsistent overall machine utilization."
        )


def calculate_summary(
    results: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate descriptive performance statistics."""

    rows = []

    for scheduler in SCHEDULERS:
        subset = results[
            results["scheduler"] == scheduler
        ]

        for metric in METRICS:
            values = subset[metric]

            rows.append(
                {
                    "scheduler": scheduler,
                    "metric": metric,
                    "count": len(values),
                    "mean": values.mean(),
                    "std": values.std(ddof=1),
                    "median": values.median(),
                    "min": values.min(),
                    "max": values.max(),
                }
            )

    return pd.DataFrame(rows)


def calculate_relative_performance(
    results: pd.DataFrame,
) -> pd.DataFrame:
    """Compare PPO mean performance against baselines."""

    means = results.groupby("scheduler")[
        MINIMIZATION_METRICS
    ].mean()

    rows = []

    for baseline in BASELINE_SCHEDULERS:
        for metric in MINIMIZATION_METRICS:
            baseline_mean = float(
                means.loc[baseline, metric]
            )

            ppo_mean = float(
                means.loc["PPO", metric]
            )

            improvement = (
                (
                    (baseline_mean - ppo_mean)
                    / baseline_mean
                )
                * 100.0
                if baseline_mean != 0
                else np.nan
            )

            rows.append(
                {
                    "scheduler": "PPO",
                    "baseline": baseline,
                    "metric": metric,
                    "ppo_mean": ppo_mean,
                    "baseline_mean": baseline_mean,
                    "absolute_difference": (
                        ppo_mean - baseline_mean
                    ),
                    "relative_improvement_pct": (
                        improvement
                    ),
                }
            )

    return pd.DataFrame(rows)


def calculate_paired_comparison(
    results: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate paired PPO win, tie and loss counts."""

    rows = []

    for metric in MINIMIZATION_METRICS:
        pivot = results.pivot(
            index="seed",
            columns="scheduler",
            values=metric,
        )

        for baseline in BASELINE_SCHEDULERS:
            differences = (
                pivot["PPO"] - pivot[baseline]
            ).to_numpy()

            ties = np.isclose(
                differences,
                0.0,
                atol=1e-8,
                rtol=0.0,
            )

            wins = int(
                ((differences < 0) & ~ties).sum()
            )

            losses = int(
                ((differences > 0) & ~ties).sum()
            )

            tie_count = int(ties.sum())
            count = len(differences)

            rows.append(
                {
                    "scheduler": "PPO",
                    "baseline": baseline,
                    "metric": metric,
                    "count": count,
                    "wins": wins,
                    "ties": tie_count,
                    "losses": losses,
                    "win_rate_pct": (
                        wins / count * 100.0
                    ),
                    "tie_rate_pct": (
                        tie_count / count * 100.0
                    ),
                    "loss_rate_pct": (
                        losses / count * 100.0
                    ),
                    "mean_paired_difference": (
                        differences.mean()
                    ),
                    "median_paired_difference": (
                        np.median(differences)
                    ),
                }
            )

    return pd.DataFrame(rows)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compare PPO with classical "
            "scheduling algorithms."
        )
    )

    parser.add_argument(
        "--baseline",
        type=Path,
        default=(
            PROJECT_ROOT
            / "results"
            / "baseline_10x3.csv"
        ),
    )

    parser.add_argument(
        "--ppo",
        type=Path,
        default=(
            PROJECT_ROOT
            / "results"
            / "ppo_evaluation"
            / "ppo_10x3.csv"
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            PROJECT_ROOT
            / "results"
            / "ppo_evaluation"
            / "comparison"
        ),
    )

    return parser.parse_args()


def main():
    args = parse_args()

    results = load_results(
        baseline_path=args.baseline,
        ppo_path=args.ppo,
    )

    summary = calculate_summary(results)

    relative = calculate_relative_performance(
        results
    )

    paired = calculate_paired_comparison(
        results
    )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    outputs = {
        "combined_results.csv": results,
        "performance_summary.csv": summary,
        "relative_performance.csv": relative,
        "paired_comparison.csv": paired,
    }

    for filename, dataframe in outputs.items():
        dataframe.to_csv(
            args.output_dir / filename,
            index=False,
        )

    print("=" * 80)
    print("SCHEDULER PERFORMANCE COMPARISON")
    print("=" * 80)

    print("\nData validation: PASSED")
    print(f"Total experiments: {len(results)}")
    print(
        f"Unique seeds: {results['seed'].nunique()}"
    )

    print("\nExperiments per scheduler:")

    print(
        results.groupby("scheduler")
        .size()
        .reindex(SCHEDULERS)
        .to_string()
    )

    print("\n========== MEAN PERFORMANCE ==========")

    mean_table = summary.pivot(
        index="scheduler",
        columns="metric",
        values="mean",
    )

    print(
        mean_table.reindex(
            index=SCHEDULERS,
            columns=METRICS,
        )
        .round(4)
        .to_string()
    )

    print("\n========== RELATIVE PERFORMANCE ==========")

    print(
        relative.round(4).to_string(index=False)
    )

    print("\n========== PAIRED COMPARISON ==========")

    print(
        paired.round(4).to_string(index=False)
    )

    print("\n========== SAVED OUTPUTS ==========")

    for filename in outputs:
        print(args.output_dir / filename)

    print("\nCOMPARISON COMPLETED")


if __name__ == "__main__":
    main()
