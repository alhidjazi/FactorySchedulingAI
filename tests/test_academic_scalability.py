"""Regression tests for the isolated baseline scalability benchmark."""

import csv
import hashlib
import json
import os
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import pytest

from experiments.academic_comparison import scalability as sc
from experiments.benchmark import run_benchmark


def make_row(case: sc.ScalabilityCase) -> dict:
    """A consistent synthetic worker result for pure pipeline tests."""
    duration = 1000 if case.seed == 42 else 2000
    row = {
        "scenario_id": case.config().scenario_id,
        **asdict(case),
        "machine_count": 3,
        "worker_pid": 1001,
        "operation_count": case.job_count * 3,
        "decision_count": case.job_count * 3,
        "event_count": case.job_count * 6,
        "build_wall_ns": 100,
        "simulation_wall_ns": duration,
        "metrics_wall_ns": 50,
        "total_wall_ns": duration + 150,
        "makespan": 50.0,
        "mean_flow_time": 20.0,
        "total_tardiness": 2.0 * case.job_count,
        "mean_tardiness": 2.0,
        "overall_machine_utilization": 80.0,
        "utilization_M1": 70.0,
        "utilization_M2": 80.0,
        "utilization_M3": 90.0,
    }
    for name in sc.MEMORY_METRICS:
        row.update({
            f"{name}_before_mib": 40.0,
            f"{name}_after_mib": 41.0,
            f"{name}_delta_mib": 1.0,
        })
    return row


@pytest.fixture
def case():
    return sc.ScalabilityCase(10, 42, "FIFO")


@pytest.fixture
def smoke_rows():
    cases = sc.build_cases("smoke")
    return cases, [make_row(case) for case in cases]


@pytest.fixture
def fake_pipeline(monkeypatch):
    """Keep export tests independent of the machine's Git status and speed."""
    git = {
        "commit": "a" * 40,
        "working_tree_clean": True,
        "status": "",
    }
    monkeypatch.setattr(sc, "_git_metadata", lambda: dict(git))
    monkeypatch.setattr(sc, "run_worker", make_row)
    return git


def test_historical_seed_pool():
    assert sc.FULL_SEEDS == (
        42, 123, 456, 789, 2026, *range(1001, 1026)
    )
    assert len(set(sc.FULL_SEEDS)) == 30
    assert set(sc.FULL_SEEDS).isdisjoint(range(10_000, 30_030))


@pytest.mark.parametrize(("mode", "count", "per_group"), [
    ("smoke", 18, 2),
    ("full", 270, 30),
])
def test_case_plan(mode, count, per_group):
    cases = sc.build_cases(mode)

    assert len(cases) == count
    assert len(set(cases)) == count
    assert cases == sc.build_cases(mode)
    assert Counter(
        (case.job_count, case.scheduler) for case in cases
    ) == {
        (jobs, scheduler): per_group
        for jobs in (10, 25, 50)
        for scheduler in ("FIFO", "SPT", "EDD")
    }
    for jobs in sc.JOB_COUNTS:
        for scheduler in sc.SCHEDULERS:
            seeds = [
                case.seed for case in cases
                if case.job_count == jobs and case.scheduler == scheduler
            ]
            assert set(seeds) == set(
                sc.SMOKE_SEEDS if mode == "smoke" else sc.FULL_SEEDS
            )


def test_plan_is_not_grouped_by_size():
    cases = sc.build_cases("full")
    assert tuple(case.job_count for case in cases) != tuple(
        sorted(case.job_count for case in cases)
    )


def test_invalid_mode():
    with pytest.raises(ValueError, match="Unknown"):
        sc.build_cases("official")


@pytest.mark.parametrize(("jobs", "seed", "scheduler"), [
    (0, 42, "FIFO"),
    (20, 42, "FIFO"),
    (10.0, 42, "FIFO"),
    (True, 42, "FIFO"),
    (10, 30_000, "FIFO"),
    (10, 42.0, "FIFO"),
    (10, 42, "PPO"),
    (10, 42, "unknown"),
])
def test_invalid_case(jobs, seed, scheduler):
    with pytest.raises(ValueError, match="Unsupported"):
        sc.ScalabilityCase(jobs, seed, scheduler)


@pytest.mark.parametrize("jobs", [10, 25, 50])
def test_scenario_matches_historical_design(jobs):
    config = sc.ScalabilityCase(jobs, 123, "SPT").config()
    assert config.scenario_id == f"baseline_{jobs}x3"
    assert config.job_count == jobs
    assert config.machine_count == 3
    assert config.seed == 123
    assert config.min_operations == 2
    assert config.max_operations == 4
    assert config.min_processing_time == 3
    assert config.max_processing_time == 12
    assert config.max_release_time == 20.0
    assert config.due_date_factor == 1.5
    assert config.breakdown is None
    assert config.setup is None
    assert config.processing_time_uncertainty == 0.0


def test_valid_measurement(case):
    sc.validate_measurement(case, make_row(case))


@pytest.mark.parametrize(("field", "value", "message"), [
    ("seed", 123, "case mismatch"),
    ("seed", 42.0, "case mismatch"),
    ("scheduler", "SPT", "case mismatch"),
    ("machine_count", 5, "case mismatch"),
    ("scenario_id", "wrong", "case mismatch"),
    ("worker_pid", 0, "positive integer"),
    ("operation_count", True, "positive integer"),
    ("operation_count", 41, "bounds"),
    ("decision_count", 29, "dispatch decision"),
    ("event_count", 0, "positive integer"),
    ("build_wall_ns", 0, "positive integer"),
    ("simulation_wall_ns", 1000.0, "positive integer"),
    ("total_wall_ns", 1151, "elapsed-time"),
    ("makespan", float("nan"), "numeric measurement"),
    ("mean_flow_time", 0, "duration"),
    ("total_tardiness", -1, "Negative"),
    ("mean_tardiness", 100, "mean tardiness"),
    ("overall_machine_utilization", 101, "Overall utilization"),
    ("overall_machine_utilization", 75, "overall machine utilization"),
    ("utilization_M1", 110, "outside"),
    ("rss_after_mib", float("inf"), "numeric measurement"),
    ("pss_after_mib", -1, "memory measurement"),
    ("uss_delta_mib", 100, "memory measurement"),
    ("peak_rss_delta_mib", 0, "memory measurement"),
])
def test_invalid_measurement(case, field, value, message):
    row = make_row(case)
    row[field] = value

    with pytest.raises(ValueError, match=message):
        sc.validate_measurement(case, row)


def test_negative_memory_delta_is_allowed(case):
    row = make_row(case)
    row["pss_after_mib"] = 39.5
    row["pss_delta_mib"] = -0.5
    sc.validate_measurement(case, row)


@pytest.mark.parametrize("jobs", [10, 25, 50])
def test_real_measurements_match_existing_benchmark(jobs):
    # The reference benchmark runs all three schedulers on the same scenario.
    cases = [sc.ScalabilityCase(jobs, 42, name) for name in sc.SCHEDULERS]
    expected = {
        result.scheduler: result
        for result in run_benchmark(cases[0].config())
    }
    rows = [sc.measure_case(case) for case in cases]

    sc.validate_coverage(tuple(cases), rows)
    for row in rows:
        result = expected[row["scheduler"]]
        for metric in sc.KPI_FIELDS:
            assert row[metric] == pytest.approx(getattr(result, metric))
        for machine_id, utilization in result.machine_utilization.items():
            assert row[f"utilization_{machine_id}"] == pytest.approx(utilization)


def test_real_worker_uses_separate_process(case):
    row = sc.run_worker(case)

    assert row["worker_pid"] != os.getpid()
    sc.validate_measurement(case, row)


def test_complete_smoke_coverage(smoke_rows):
    cases, rows = smoke_rows
    sc.validate_coverage(cases, rows)


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "unexpected"])
def test_bad_coverage(smoke_rows, mutation):
    cases, rows = smoke_rows
    if mutation == "missing":
        rows.pop()
    elif mutation == "duplicate":
        rows[-1] = rows[0].copy()
    else:
        rows[-1] = make_row(sc.ScalabilityCase(10, 456, "FIFO"))
    with pytest.raises(ValueError, match="Missing, duplicate or unexpected"):
        sc.validate_coverage(cases, rows)


def test_duplicate_case_plan(case):
    with pytest.raises(ValueError, match="case plan"):
        sc.validate_coverage((case, case), [make_row(case)])


def test_mismatched_workload(smoke_rows):
    cases, rows = smoke_rows
    rows[0]["operation_count"] += 1
    rows[0]["decision_count"] += 1
    with pytest.raises(ValueError, match="different operation counts"):
        sc.validate_coverage(cases, rows)


def test_summary_statistics(smoke_rows):
    cases, rows = smoke_rows
    summaries = sc.summarize_results(cases, rows)
    assert len(summaries) == 9
    assert {(row["job_count"], row["scheduler"]) for row in summaries} == {
        (jobs, scheduler) for jobs in sc.JOB_COUNTS for scheduler in sc.SCHEDULERS
    }

    for row in summaries:
        assert row["scenario_count"] == 2
        assert row["simulation_wall_ns_mean"] == 1500
        assert row["simulation_wall_ns_median"] == 1500
        assert row["simulation_wall_ns_std"] == pytest.approx(707.1067811865)
        assert row["simulation_wall_ns_min"] == 1000
        assert row["simulation_wall_ns_max"] == 2000
        assert row["simulation_wall_ms_mean"] == pytest.approx(0.0015)
        assert row["total_wall_ms_mean"] == pytest.approx(0.00165)
        assert row["rss_delta_mib_mean"] == 1.0
        assert row["rss_delta_mib_std"] == 0.0
        assert row["simulation_ns_per_decision_mean"] == pytest.approx(
            1500 / (row["job_count"] * 3)
        )


def test_single_sample_standard_deviation_is_unavailable(case):
    summary = sc.summarize_results((case,), [make_row(case)])[0]
    assert summary["scenario_count"] == 1
    assert summary["simulation_wall_ns_std"] is None


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@pytest.mark.parametrize(("mode", "count", "seed_count"), [
    ("smoke", 18, 2),
    ("full", 270, 30),
])
def test_pipeline_exports_and_hashes(tmp_path, fake_pipeline, mode, count, seed_count):
    output = tmp_path / mode
    summary = sc.execute_experiment(output, mode=mode)

    assert summary["status"] == "completed"
    assert summary["mode"] == mode
    assert summary["source_commit"] == fake_pipeline["commit"]
    assert summary["counts"] == {
        "runs": count,
        "groups": 9,
        "scenario_seeds_per_size": seed_count,
    }
    assert json.loads((output / "summary.json").read_text()) == summary
    assert not (output / "failure.json").exists()
    assert not (output / ".summary.tmp").exists()
    assert set(summary["files"]) == {
        "manifest.json", "scalability_runs.csv", "scalability_summary.csv",
    }
    for name, metadata in summary["files"].items():
        path = output / name
        assert metadata["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert metadata["size_bytes"] == path.stat().st_size

    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["git"] == fake_pipeline
    assert manifest["expected_runs"] == count
    assert manifest["seed_pool"] == "historical_baseline"
    assert manifest["run_order"] == [asdict(case) for case in sc.build_cases(mode)]
    assert manifest["scenario_template"]["breakdown"] is None
    assert manifest["scenario_template"]["machine_count"] == 3

    runs = read_csv(output / "scalability_runs.csv")
    groups = read_csv(output / "scalability_summary.csv")
    assert len(runs) == count
    assert len(groups) == 9
    assert [int(row["run_index"]) for row in runs] == list(range(1, count + 1))
    assert len({(row["job_count"], row["seed"], row["scheduler"]) for row in runs}) == count
    assert all(int(row["scenario_count"]) == seed_count for row in groups)


def test_full_requires_clean_git(tmp_path, fake_pipeline):
    fake_pipeline["working_tree_clean"] = False
    fake_pipeline["status"] = " M experiments/benchmark.py"
    output = tmp_path / "full"

    with pytest.raises(RuntimeError, match="clean Git"):
        sc.execute_experiment(output, mode="full")
    assert not output.exists()


def test_smoke_allows_dirty_git(tmp_path, fake_pipeline):
    fake_pipeline["working_tree_clean"] = False
    fake_pipeline["status"] = "?? experiments/academic_comparison/scalability.py"
    output = tmp_path / "smoke"
    sc.execute_experiment(output, mode="smoke")
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["git"]["working_tree_clean"] is False


def test_existing_output_is_never_overwritten(tmp_path):
    output = tmp_path / "smoke"
    output.mkdir()
    existing = output / "summary.json"
    existing.write_text("existing evidence", encoding="utf-8")

    with pytest.raises(FileExistsError):
        sc.execute_experiment(output, mode="smoke")
    assert existing.read_text(encoding="utf-8") == "existing evidence"


def test_worker_failure_never_publishes_success(tmp_path, monkeypatch, fake_pipeline):
    calls = []

    def fail_second(case):
        calls.append(case)
        if len(calls) == 2:
            raise RuntimeError("worker failed")
        return make_row(case)

    monkeypatch.setattr(sc, "run_worker", fail_second)
    output = tmp_path / "smoke"

    with pytest.raises(RuntimeError, match="worker failed"):
        sc.execute_experiment(output, mode="smoke")
    failure = json.loads((output / "failure.json").read_text())
    assert failure["status"] == "failed"
    assert failure["completed_runs"] == 1
    assert failure["error_type"] == "RuntimeError"
    assert not (output / "summary.json").exists()
    assert not (output / ".summary.tmp").exists()


def test_changed_git_provenance_rejected(tmp_path, monkeypatch, fake_pipeline):
    def change_provenance(case):
        fake_pipeline["commit"] = "b" * 40
        return make_row(case)

    monkeypatch.setattr(sc, "run_worker", change_provenance)
    output = tmp_path / "smoke"
    with pytest.raises(RuntimeError, match="provenance changed"):
        sc.execute_experiment(output, mode="smoke")
    assert not (output / "summary.json").exists()
    assert (output / "failure.json").is_file()


def test_modified_manifest_rejected(tmp_path, monkeypatch, fake_pipeline):
    output = tmp_path / "smoke"

    def modify_manifest(case):
        (output / "manifest.json").write_text("{}", encoding="utf-8")
        return make_row(case)

    monkeypatch.setattr(sc, "run_worker", modify_manifest)
    with pytest.raises(RuntimeError, match="manifest was modified"):
        sc.execute_experiment(output, mode="smoke")
    assert not (output / "summary.json").exists()


@pytest.mark.parametrize("mode", ["smoke", "full"])
def test_public_cli_parse(mode, tmp_path):
    args = sc.parse_args([f"--{mode}", "--output-dir", str(tmp_path)])
    assert args.mode == mode
    assert args.output_dir == tmp_path


def test_worker_cli_parse():
    args = sc.parse_args([
        "--worker", "--jobs", "50", "--seed", "42", "--scheduler", "EDD",
    ])
    assert args.mode == "worker"
    assert (args.jobs, args.seed, args.scheduler) == (50, 42, "EDD")


@pytest.mark.parametrize("argv", [
    [],
    ["--smoke"],
    ["--full"],
    ["--smoke", "--full", "--output-dir", "test"],
    ["--smoke", "--output-dir", "test", "--jobs", "10"],
    ["--worker"],
    ["--worker", "--jobs", "25", "--seed", "42"],
    ["--worker", "--jobs", "50", "--seed", "42", "--scheduler", "PPO"],
    [
        "--worker", "--jobs", "10", "--seed", "42", "--scheduler", "FIFO",
        "--output-dir", "test",
    ],
])
def test_bad_cli(argv):
    with pytest.raises(SystemExit) as exc:
        sc.parse_args(argv)
    assert exc.value.code == 2
