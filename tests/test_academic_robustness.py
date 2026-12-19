"""Protocol, capacity accounting and paired RQ1 aggregation tests."""

from collections import Counter
from types import SimpleNamespace

import pytest

from experiments.academic_comparison import robustness as rb


def synthetic_rows():
    rows = []
    for condition in rb.CONDITIONS:
        for seed in rb.SMOKE_SEEDS:
            for method in rb.METHODS:
                value = 100.0 + (seed - rb.SMOKE_SEEDS[0])
                if method in rb.POLICIES:
                    value += int(method.removeprefix("policy_")) - 40
                rows.append(
                    {
                        "condition": condition,
                        "seed": seed,
                        "method": method,
                        "completed_jobs": 10,
                        "operation_count": 35 if condition == "unseen_job_mix" else 30,
                        **dict.fromkeys(rb.METRICS, value),
                        "overall_machine_utilization": 80.0,
                    }
                )
    return rows


def test_seed_protocol():
    assert len(rb.TEST_SEEDS) == 30
    assert not set(rb.TEST_SEEDS).intersection(rb.SMOKE_SEEDS)
    assignments = rb.outage_assignments(rb.TEST_SEEDS)
    assert set(assignments) == set(rb.TEST_SEEDS)
    assert Counter(assignments.values()) == {"M1": 10, "M2": 10, "M3": 10}
    assert assignments == rb.outage_assignments(rb.TEST_SEEDS)


def test_invalid_assignment():
    with pytest.raises(ValueError, match="Unique"):
        rb.outage_assignments((1, 2))


def test_dynamic_conditions_and_unseen_job_mix():
    for condition, flags in rb.CONDITIONS.items():
        config = rb.make_scenario(rb.SMOKE_SEEDS[0], "M2", condition)
        assert config.seed == rb.SMOKE_SEEDS[0]
        assert config.job_count == 10
        assert config.machine_count == 3
        assert (config.breakdown is not None) == bool(flags[0])
        assert (config.processing_time_uncertainty > 0) == bool(flags[1])
        assert (config.setup.time_scale > 0) == bool(flags[2])
        assert config.max_operations == 4
        assert config.min_operations == (3 if condition == "unseen_job_mix" else 2)
        if config.breakdown:
            assert config.breakdown.machine_id == "M2"


def test_machine_accounting_excludes_down_and_setup_from_idle():
    machines = {
        "M1": SimpleNamespace(total_busy_time=40, total_setup_time=5),
        "M2": SimpleNamespace(total_busy_time=50, total_setup_time=10),
    }
    breakdown = SimpleNamespace(machine_id="M1", breakdown_time=25, repair_time=5)
    result = rb.machine_accounting(machines, 60, breakdown)
    assert result["machine_busy_time"] == 90
    assert result["machine_setup_time"] == 15
    assert result["machine_down_time"] == 5
    assert result["machine_idle_time"] == 10
    assert result["overall_machine_utilization"] == 75


def test_downtime_is_clipped_at_completion():
    machines = {"M1": SimpleNamespace(total_busy_time=5, total_setup_time=0)}
    breakdown = SimpleNamespace(machine_id="M1", breakdown_time=8, repair_time=5)
    result = rb.machine_accounting(machines, 10, breakdown)
    assert result["machine_down_time"] == 2
    assert result["machine_idle_time"] == 3


def test_machine_accounting_rejects_overlap():
    machines = {"M1": SimpleNamespace(total_busy_time=8, total_setup_time=3)}
    with pytest.raises(ValueError, match="capacity"):
        rb.machine_accounting(machines, 10, None)


def test_paired_aggregation():
    rows = rb.scenario_means(synthetic_rows(), rb.SMOKE_SEEDS)
    assert len(rows) == 108
    row = next(
        row for row in rows if row["scheduler"] == "PPO" and row["condition"] == "control"
    )
    assert row["model_count"] == 3
    assert row["total_tardiness"] == 103


def test_validation_rejects_missing_result():
    with pytest.raises(ValueError, match="coverage"):
        rb.validate_rows(synthetic_rows()[:-1], rb.SMOKE_SEEDS)


def test_validation_rejects_duplicate_result():
    rows = synthetic_rows()
    with pytest.raises(ValueError, match="duplicate"):
        rb.validate_rows([*rows, rows[0]], rb.SMOKE_SEEDS)


def test_validation_rejects_incomplete_job():
    rows = synthetic_rows()
    rows[0]["completed_jobs"] = 9
    with pytest.raises(ValueError, match="Incomplete"):
        rb.validate_rows(rows, rb.SMOKE_SEEDS)


def test_validation_rejects_invalid_metric():
    rows = synthetic_rows()
    rows[0]["makespan"] = float("nan")
    with pytest.raises(ValueError, match="Invalid"):
        rb.validate_rows(rows, rb.SMOKE_SEEDS)


def test_validation_rejects_unpaired_workload():
    rows = synthetic_rows()
    rows[0]["operation_count"] += 1
    with pytest.raises(ValueError, match="workloads"):
        rb.validate_rows(rows, rb.SMOKE_SEEDS)


def test_analysis_counts_and_pairwise_direction():
    tables = rb.analyze(synthetic_rows(), rb.SMOKE_SEEDS)
    assert len(tables["scenario_results.csv"]) == 108
    assert len(tables["descriptive_statistics.csv"]) == 324
    assert len(tables["paired_comparisons.csv"]) == 54
    assert len(tables["stress_degradation.csv"]) == 288
    assert len(tables["worst_cases.csv"]) == 27
    for row in tables["paired_comparisons.csv"]:
        assert row["paired_seeds"] == 3
        assert row["ppo_minus_baseline"] == 3
        assert row["ppo_losses"] == 3
        assert row["p_value"] <= row["p_adjusted_holm"] <= 1
        assert row["rank_biserial"] == 1
    for row in tables["stress_degradation.csv"]:
        assert row["mean_difference"] == 0
        assert row["ci95_low"] == row["ci95_high"] == 0
        assert row["reference"] == (
            "combined" if row["condition"] == "unseen_job_mix" else "control"
        )


def test_all_ties_have_defined_statistics():
    rows = synthetic_rows()
    for row in rows:
        row.update(dict.fromkeys(rb.INFERENCE_METRICS, 100.0))
    pairs = rb.analyze(rows, rb.SMOKE_SEEDS)["paired_comparisons.csv"]
    assert all(row["p_value"] == row["p_adjusted_holm"] == 1 for row in pairs)
    assert all(row["rank_biserial"] == 0 and row["ties"] == 3 for row in pairs)
