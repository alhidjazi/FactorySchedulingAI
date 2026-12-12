import numpy as np
import pandas as pd
import pytest

from experiments.compare_schedulers import (
    METRICS,
    MINIMIZATION_METRICS,
    SCHEDULERS,
    calculate_paired_comparison,
    calculate_relative_performance,
    calculate_summary,
    load_results,
    validate_results,
)


@pytest.fixture
def sample_results():
    """Create a reproducible paired experimental dataset."""

    rows = []

    makespan_values = {
        "FIFO": [100.0, 110.0, 120.0],
        "SPT": [80.0, 90.0, 100.0],
        "EDD": [90.0, 100.0, 110.0],
        "PPO": [90.0, 110.0, 130.0],
    }

    seeds = [101, 102, 103]

    for scheduler in SCHEDULERS:
        for seed, makespan in zip(
            seeds,
            makespan_values[scheduler],
            strict=True,
        ):
            total_tardiness = makespan * 2

            rows.append(
                {
                    "scenario_id": "baseline_10x3",
                    "seed": seed,
                    "job_count": 10,
                    "machine_count": 3,
                    "scheduler": scheduler,
                    "makespan": makespan,
                    "mean_flow_time": makespan / 2,
                    "total_tardiness": total_tardiness,
                    "mean_tardiness": total_tardiness / 10,
                    "overall_machine_utilization": 80.0,
                    "utilization_M1": 75.0,
                    "utilization_M2": 80.0,
                    "utilization_M3": 85.0,
                }
            )

    return pd.DataFrame(rows)


def test_validate_results_accepts_valid_dataset(
    sample_results,
):
    validate_results(sample_results)


def test_validate_results_rejects_empty_dataset():
    with pytest.raises(
        ValueError,
        match="cannot be empty",
    ):
        validate_results(pd.DataFrame())


def test_validate_results_rejects_missing_columns(
    sample_results,
):
    invalid = sample_results.drop(
        columns=["makespan"]
    )

    with pytest.raises(
        ValueError,
        match="Missing columns",
    ):
        validate_results(invalid)


def test_validate_results_rejects_missing_values(
    sample_results,
):
    sample_results.loc[0, "makespan"] = np.nan

    with pytest.raises(
        ValueError,
        match="missing values",
    ):
        validate_results(sample_results)


def test_validate_results_rejects_duplicate_results(
    sample_results,
):
    invalid = pd.concat(
        [sample_results, sample_results.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate experimental results",
    ):
        validate_results(invalid)


def test_validate_results_rejects_incomplete_pairs(
    sample_results,
):
    invalid = sample_results.drop(index=0)

    with pytest.raises(
        ValueError,
        match="Incomplete paired experiments",
    ):
        validate_results(invalid)


def test_validate_results_rejects_unexpected_scheduler(
    sample_results,
):
    sample_results.loc[
        sample_results["scheduler"] == "PPO",
        "scheduler",
    ] = "UNKNOWN"

    with pytest.raises(
        ValueError,
        match="Unexpected scheduler configuration",
    ):
        validate_results(sample_results)


def test_validate_results_rejects_multiple_scenarios(
    sample_results,
):
    sample_results.loc[0, "scenario_id"] = "other"

    with pytest.raises(
        ValueError,
        match="one scenario",
    ):
        validate_results(sample_results)


def test_validate_results_rejects_non_finite_values(
    sample_results,
):
    sample_results.loc[0, "makespan"] = np.inf

    with pytest.raises(
        ValueError,
        match="non-finite numeric values",
    ):
        validate_results(sample_results)


def test_validate_results_rejects_negative_makespan(
    sample_results,
):
    sample_results.loc[0, "makespan"] = -1.0

    with pytest.raises(
        ValueError,
        match="Makespan must be positive",
    ):
        validate_results(sample_results)


def test_validate_results_rejects_inconsistent_tardiness(
    sample_results,
):
    sample_results.loc[0, "mean_tardiness"] = 999.0

    with pytest.raises(
        ValueError,
        match="Inconsistent mean tardiness",
    ):
        validate_results(sample_results)


def test_validate_results_rejects_invalid_utilization(
    sample_results,
):
    sample_results.loc[0, "utilization_M1"] = 110.0

    with pytest.raises(
        ValueError,
        match="Invalid utilization values",
    ):
        validate_results(sample_results)


def test_validate_results_rejects_inconsistent_utilization(
    sample_results,
):
    sample_results.loc[
        0, "overall_machine_utilization"
    ] = 50.0

    with pytest.raises(
        ValueError,
        match="Inconsistent overall machine utilization",
    ):
        validate_results(sample_results)


def test_calculate_summary_returns_expected_rows(
    sample_results,
):
    summary = calculate_summary(sample_results)

    assert len(summary) == len(SCHEDULERS) * len(METRICS)
    assert set(summary["scheduler"]) == set(SCHEDULERS)
    assert set(summary["metric"]) == set(METRICS)
    assert (summary["count"] == 3).all()


def test_calculate_summary_returns_correct_statistics(
    sample_results,
):
    summary = calculate_summary(sample_results)

    row = summary.loc[
        (summary["scheduler"] == "FIFO")
        & (summary["metric"] == "makespan")
    ].iloc[0]

    assert row["count"] == 3
    assert row["mean"] == pytest.approx(110.0)
    assert row["std"] == pytest.approx(10.0)
    assert row["median"] == pytest.approx(110.0)
    assert row["min"] == pytest.approx(100.0)
    assert row["max"] == pytest.approx(120.0)


def test_calculate_relative_performance_returns_expected_rows(
    sample_results,
):
    relative = calculate_relative_performance(
        sample_results
    )

    assert len(relative) == 3 * len(MINIMIZATION_METRICS)


def test_calculate_relative_performance_is_correct(
    sample_results,
):
    relative = calculate_relative_performance(
        sample_results
    )

    row = relative.loc[
        (relative["baseline"] == "SPT")
        & (relative["metric"] == "makespan")
    ].iloc[0]

    assert row["ppo_mean"] == pytest.approx(110.0)
    assert row["baseline_mean"] == pytest.approx(90.0)
    assert row["absolute_difference"] == pytest.approx(20.0)

    assert row["relative_improvement_pct"] == pytest.approx(
        -20.0 / 90.0 * 100.0
    )


def test_calculate_relative_performance_handles_zero_baseline(
    sample_results,
):
    mask = sample_results["scheduler"] == "FIFO"

    sample_results.loc[mask, "total_tardiness"] = 0.0
    sample_results.loc[mask, "mean_tardiness"] = 0.0

    relative = calculate_relative_performance(
        sample_results
    )

    row = relative.loc[
        (relative["baseline"] == "FIFO")
        & (relative["metric"] == "total_tardiness")
    ].iloc[0]

    assert np.isnan(row["relative_improvement_pct"])


def test_calculate_paired_comparison_returns_expected_rows(
    sample_results,
):
    paired = calculate_paired_comparison(sample_results)

    assert len(paired) == 3 * len(MINIMIZATION_METRICS)
    assert (paired["count"] == 3).all()


def test_calculate_paired_comparison_counts_wins_ties_losses(
    sample_results,
):
    paired = calculate_paired_comparison(sample_results)

    row = paired.loc[
        (paired["baseline"] == "FIFO")
        & (paired["metric"] == "makespan")
    ].iloc[0]

    assert row["wins"] == 1
    assert row["ties"] == 1
    assert row["losses"] == 1

    assert row["win_rate_pct"] == pytest.approx(
        100.0 / 3
    )

    assert row["mean_paired_difference"] == pytest.approx(
        0.0
    )

    assert row["median_paired_difference"] == pytest.approx(
        0.0
    )


def test_calculate_paired_comparison_rates_sum_to_100(
    sample_results,
):
    paired = calculate_paired_comparison(sample_results)

    rates = (
        paired["win_rate_pct"]
        + paired["tie_rate_pct"]
        + paired["loss_rate_pct"]
    )

    assert np.allclose(rates, 100.0)

    counts = (
        paired["wins"]
        + paired["ties"]
        + paired["losses"]
    )

    assert (counts == paired["count"]).all()


def test_load_results_combines_csv_files(
    sample_results,
    tmp_path,
):
    baseline_path = tmp_path / "baseline.csv"
    ppo_path = tmp_path / "ppo.csv"

    sample_results.loc[
        sample_results["scheduler"] != "PPO"
    ].to_csv(
        baseline_path,
        index=False,
    )

    sample_results.loc[
        sample_results["scheduler"] == "PPO"
    ].to_csv(
        ppo_path,
        index=False,
    )

    combined = load_results(
        baseline_path,
        ppo_path,
    )

    assert len(combined) == 12
    assert combined["seed"].nunique() == 3
    assert set(combined["scheduler"]) == set(SCHEDULERS)


def test_load_results_rejects_incompatible_csv_schemas(
    sample_results,
    tmp_path,
):
    baseline_path = tmp_path / "baseline.csv"
    ppo_path = tmp_path / "ppo.csv"

    sample_results.loc[
        sample_results["scheduler"] != "PPO"
    ].to_csv(
        baseline_path,
        index=False,
    )

    sample_results.loc[
        sample_results["scheduler"] == "PPO"
    ].drop(
        columns=["makespan"]
    ).to_csv(
        ppo_path,
        index=False,
    )

    with pytest.raises(
        ValueError,
        match="CSV schemas do not match",
    ):
        load_results(
            baseline_path,
            ppo_path,
        )
