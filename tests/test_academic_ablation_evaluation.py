"""Tests of held-out RQ2 block coverage and inference direction."""

import pytest

from experiments.academic_comparison import ablation_evaluation as ae


def make_rows():
    rows = []
    for seed in ae.SMOKE_SEEDS:
        for group in ae.GROUPS:
            model_seeds = ae.MODEL_SEEDS if group in ae.VARIANTS else ("",)
            for model_seed in model_seeds:
                shift = 0 if model_seed == "" else model_seed - 43
                worse = group == "no_tardiness"
                busy = 230.0 if worse else 240.0
                rows.append({
                    "seed": seed,
                    "group": group,
                    "model_seed": model_seed,
                    "completed_jobs": 10,
                    "operation_count": 30,
                    "job_count": 10,
                    "machine_count": 3,
                    "total_tardiness": 200.0 + shift + 20 * worse,
                    "makespan": 100.0,
                    "mean_flow_time": 40.0,
                    "machine_busy_time": busy,
                    "machine_setup_time": 20.0,
                    "machine_down_time": 5.0,
                    "machine_idle_time": 275.0 - busy,
                    "overall_machine_utilization": busy / 3,
                    "setup_count": 8,
                    "job_tardiness_p90": 30.0,
                })
    return rows


def test_seeds_are_disjoint():
    assert len(ae.TEST_SEEDS) == 30
    assert len(ae.SMOKE_SEEDS) == 3
    assert set(ae.TEST_SEEDS).isdisjoint(ae.SMOKE_SEEDS)


def test_complete_block():
    assert len(ae.validate_rows(make_rows(), ae.SMOKE_SEEDS)) == 45


def test_missing_run_rejected():
    with pytest.raises(ValueError, match="coverage"):
        ae.validate_rows(make_rows()[:-1], ae.SMOKE_SEEDS)


def test_duplicate_run_rejected():
    rows = make_rows()
    with pytest.raises(ValueError, match="duplicate"):
        ae.validate_rows([*rows, rows[0]], ae.SMOKE_SEEDS)


@pytest.mark.parametrize(
    ("field", "value", "pattern"),
    [
        ("completed_jobs", 9, "Incomplete"),
        ("machine_count", 5, "dimensions"),
        ("total_tardiness", float("nan"), "metric"),
        ("machine_idle_time", 0.0, "capacity"),
        ("operation_count", 31, "workloads"),
    ],
)
def test_invalid_run_rejected(field, value, pattern):
    rows = make_rows()
    rows[0][field] = value
    with pytest.raises(ValueError, match=pattern):
        ae.validate_rows(rows, ae.SMOKE_SEEDS)


def test_scenario_aggregation():
    rows = ae.scenario_means(make_rows(), ae.SMOKE_SEEDS)
    assert len(rows) == 21
    full = next(row for row in rows if row["group"] == "full")
    assert full["model_count"] == 3
    assert full["total_tardiness"] == 200.0


def test_analysis_counts_pairing_and_direction():
    tables = ae.analyze(make_rows(), ae.SMOKE_SEEDS)
    expected = {
        "raw_results.csv": 45,
        "scenario_results.csv": 21,
        "descriptive_statistics.csv": 63,
        "paired_comparisons.csv": 12,
        "model_seed_statistics.csv": 108,
        "model_seed_contrasts.csv": 36,
    }
    assert {name: len(rows) for name, rows in tables.items()} == expected

    pairs = tables["paired_comparisons.csv"]
    for row in pairs:
        assert row["paired_seeds"] == 3
        assert row["p_value"] <= row["p_adjusted_holm"] <= 1
    tardiness = next(
        row for row in pairs
        if row["variant"] == "no_tardiness" and row["metric"] == "total_tardiness"
    )
    assert tardiness["removed_minus_full"] == 20
    assert tardiness["removed_losses"] == 3
    assert tardiness["rank_biserial"] == 1
    assert tardiness["ci95_low"] == tardiness["ci95_high"] == 20

    utilization = next(
        row for row in pairs
        if row["variant"] == "no_tardiness"
        and row["metric"] == "overall_machine_utilization"
    )
    assert utilization["direction"] == "higher"
    assert utilization["removed_minus_full"] < 0
    assert utilization["removed_losses"] == 3
    assert utilization["rank_biserial"] == -1


def test_tied_metrics_are_valid():
    pairs = ae.analyze(make_rows(), ae.SMOKE_SEEDS)["paired_comparisons.csv"]
    tied = [row for row in pairs if row["removed_minus_full"] == 0]
    assert tied
    assert all(row["ties"] == 3 for row in tied)
    assert all(row["p_adjusted_holm"] == 1 for row in tied)
    assert all(row["rank_biserial"] == 0 for row in tied)
