"""Regression tests for the frozen C10 execution pipeline."""

import csv
import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock

import pytest

from experiments.academic_comparison import execution
from experiments.academic_comparison.benchmark_runner import (
    AcademicRunResult,
)
from experiments.academic_comparison.protocol import (
    BASELINE_SCHEDULERS,
    EXPECTED_SEED_SPLITS,
    MODEL_SPECS,
    sha256_file,
)
from experiments.benchmark import BenchmarkResult


def synthetic_results(seeds):
    """Construct complete valid records without loading real models."""

    results = []

    for seed in seeds:
        for scheduler, spec in [
            *((name, None) for name in BASELINE_SCHEDULERS),
            *(("PPO", model) for model in MODEL_SPECS),
        ]:
            benchmark = BenchmarkResult(
                scenario_id="baseline_10x3",
                seed=seed,
                scheduler=scheduler,
                makespan=80.0,
                mean_flow_time=40.0,
                total_tardiness=100.0,
                mean_tardiness=10.0,
                overall_machine_utilization=80.0,
                machine_utilization={
                    "M1": 70.0,
                    "M2": 80.0,
                    "M3": 90.0,
                },
            )
            results.append(
                AcademicRunResult(
                    benchmark=benchmark,
                    model_id=spec.model_id if spec else None,
                    model_seed=spec.model_seed if spec else None,
                    checkpoint_sha256=spec.sha256 if spec else None,
                    best_timestep=spec.best_timestep if spec else None,
                    episode_reward=-0.5 if spec else None,
                    episode_length=30 if spec else None,
                    terminated=True,
                    truncated=False,
                    evaluation_wall_seconds=0.1 if spec else None,
                )
            )

    return results


@pytest.fixture
def mocked_pipeline(monkeypatch):
    """Replace only source discovery and experiment execution."""

    manifest = {
        "created_at": "2026-12-19T00:00:00+00:00",
        "test_seeds": list(EXPECTED_SEED_SPLITS["test"]),
        "baseline_schedulers": list(BASELINE_SCHEDULERS),
        "expected_runs": {
            "baseline": 90,
            "ppo": 90,
            "total": 180,
            "paired_scenario_blocks": 30,
        },
        "models": [asdict(spec) for spec in MODEL_SPECS],
        "git": {
            "commit": "test-commit",
            "working_tree_clean": True,
            "working_tree_status": "",
        },
    }

    build = Mock(side_effect=lambda root: deepcopy(manifest))
    run = Mock(
        side_effect=lambda seeds, **kwargs: synthetic_results(seeds)
    )

    monkeypatch.setattr(execution, "build_manifest", build)
    monkeypatch.setattr(execution, "run_academic_benchmark", run)

    return manifest, build, run


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@pytest.mark.parametrize(
    "mode,seed_count,seed_start",
    [("smoke", 2, 20_000), ("official", 30, 30_000)],
)
def test_execution_design(
    mocked_pipeline, tmp_path, mode, seed_count, seed_start,
):
    frozen = execution.build_execution_manifest(tmp_path, mode)

    details = frozen["execution"]
    counts = details["expected_counts"]

    assert details["scenario_seeds"] == list(
        range(seed_start, seed_start + seed_count)
    )
    assert counts["total"] == 6 * seed_count
    assert counts["scenario_results"] == 4 * seed_count
    assert counts["ppo_variability"] == seed_count
    assert counts["ppo_model_results"] == 3 * seed_count
    assert details["official"] is (mode == "official")


@pytest.mark.parametrize(
    "mode,n",
    [("smoke", 2), ("official", 30)],
)
def test_complete_pipeline(mocked_pipeline, tmp_path, mode, n):
    _, _, run = mocked_pipeline
    output = tmp_path / "experiment"

    summary = execution.execute_experiment(
        output, mode=mode, project_root=tmp_path,
    )

    counts = summary["counts"]

    assert summary["status"] == "completed"
    assert summary["official"] is (mode == "official")
    assert counts["total"] == n * 6
    assert counts["scenario_results"] == n * 4
    assert read_json(output / "summary.json") == summary

    assert len(read_json(output / "raw_results.json")["results"]) == n * 6
    assert len(read_csv(output / "raw_results.csv")) == n * 6
    assert len(read_csv(output / "scenario_results.csv")) == n * 4
    assert len(read_csv(output / "ppo_variability.csv")) == n
    assert len(
        read_json(output / "ppo_model_results.json")["results"]
    ) == n * 3

    assert len(summary["files"]) == 6
    for name, metadata in summary["files"].items():
        assert metadata["sha256"] == sha256_file(output / name)
        assert metadata["size_bytes"] == (output / name).stat().st_size

    assert not (output / "failure.json").exists()
    assert not (output / ".summary.tmp").exists()

    run.assert_called_once_with(
        tuple(read_json(output / "manifest.json")["execution"]["scenario_seeds"]),
        models_dir=tmp_path.resolve() / "models",
        specs=MODEL_SPECS,
    )


def test_manifest_is_written_before_any_run(mocked_pipeline, tmp_path):
    _, _, run = mocked_pipeline
    output = tmp_path / "experiment"

    def evaluate(seeds, **kwargs):
        manifest = read_json(output / "manifest.json")
        assert manifest["execution"]["scenario_seeds"] == list(seeds)
        assert not (output / "summary.json").exists()
        return synthetic_results(seeds)

    run.side_effect = evaluate

    execution.execute_experiment(
        output, mode="smoke", project_root=tmp_path,
    )


def test_official_requires_clean_git(mocked_pipeline, tmp_path):
    manifest, _, run = mocked_pipeline
    manifest["git"]["working_tree_clean"] = False
    output = tmp_path / "experiment"

    with pytest.raises(RuntimeError, match="clean Git"):
        execution.execute_experiment(
            output, mode="official", project_root=tmp_path,
        )

    run.assert_not_called()
    assert not output.exists()


def test_smoke_permits_dirty_git(mocked_pipeline, tmp_path):
    manifest, _, _ = mocked_pipeline
    manifest["git"]["working_tree_clean"] = False

    result = execution.execute_experiment(
        tmp_path / "smoke", mode="smoke", project_root=tmp_path,
    )

    assert result["official"] is False


def test_existing_output_is_not_overwritten(mocked_pipeline, tmp_path):
    _, build, run = mocked_pipeline
    output = tmp_path / "experiment"
    output.mkdir()
    existing = output / "manifest.json"
    existing.write_text("original", encoding="utf-8")

    with pytest.raises(FileExistsError):
        execution.execute_experiment(
            output, mode="smoke", project_root=tmp_path,
        )

    assert existing.read_text(encoding="utf-8") == "original"
    build.assert_not_called()
    run.assert_not_called()


def test_invalid_mode_rejected(mocked_pipeline, tmp_path):
    _, build, run = mocked_pipeline
    with pytest.raises(ValueError, match="mode"):
        execution.execute_experiment(
            tmp_path / "invalid", mode="other", project_root=tmp_path,
        )
    build.assert_not_called()
    run.assert_not_called()


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("test_seeds", [30_000], "test seed"),
        ("baseline_schedulers", ["FIFO"], "baseline scheduler"),
        ("expected_runs", {"total": 1}, "experiment counts"),
        ("models", [], "model configuration"),
    ],
)
def test_manifest_design_mismatch(
    mocked_pipeline, tmp_path, field, value, message,
):
    manifest, _, run = mocked_pipeline
    manifest[field] = value
    output = tmp_path / "experiment"

    with pytest.raises(ValueError, match=message):
        execution.execute_experiment(
            output, mode="smoke", project_root=tmp_path,
        )

    run.assert_not_called()
    assert not output.exists()


def test_preflight_failure_creates_no_output(mocked_pipeline, tmp_path):
    _, build, run = mocked_pipeline
    build.side_effect = ValueError("bad checkpoint")
    output = tmp_path / "experiment"

    with pytest.raises(ValueError, match="bad checkpoint"):
        execution.execute_experiment(
            output, mode="smoke", project_root=tmp_path,
        )

    run.assert_not_called()
    assert not output.exists()


def test_runner_failure_is_recorded(mocked_pipeline, tmp_path):
    _, _, run = mocked_pipeline
    run.side_effect = RuntimeError("evaluation failed")
    output = tmp_path / "experiment"

    with pytest.raises(RuntimeError, match="evaluation failed"):
        execution.execute_experiment(
            output, mode="smoke", project_root=tmp_path,
        )

    assert (output / "manifest.json").is_file()
    assert not (output / "summary.json").exists()
    failure = read_json(output / "failure.json")
    assert failure["status"] == "failed"
    assert failure["error_type"] == "RuntimeError"


def test_incomplete_results_fail_validation(mocked_pipeline, tmp_path):
    _, _, run = mocked_pipeline
    run.side_effect = lambda seeds, **kwargs: synthetic_results(seeds)[:-1]
    output = tmp_path / "experiment"

    with pytest.raises(ValueError, match="missing="):
        execution.execute_experiment(
            output, mode="smoke", project_root=tmp_path,
        )

    assert (output / "failure.json").is_file()
    assert not (output / "summary.json").exists()
    assert not (output / "scenario_results.csv").exists()


def test_changed_git_commit_is_rejected(mocked_pipeline, tmp_path):
    manifest, _, run = mocked_pipeline
    output = tmp_path / "experiment"

    def evaluate(seeds, **kwargs):
        manifest["git"]["commit"] = "different-commit"
        return synthetic_results(seeds)

    run.side_effect = evaluate

    with pytest.raises(RuntimeError, match="provenance changed"):
        execution.execute_experiment(
            output, mode="smoke", project_root=tmp_path,
        )

    assert not (output / "summary.json").exists()


def test_changed_checkpoint_metadata_is_rejected(mocked_pipeline, tmp_path):
    manifest, _, run = mocked_pipeline
    output = tmp_path / "experiment"

    def evaluate(seeds, **kwargs):
        manifest["models"][0]["sha256"] = "changed"
        return synthetic_results(seeds)

    run.side_effect = evaluate

    with pytest.raises(ValueError, match="model configuration"):
        execution.execute_experiment(
            output, mode="smoke", project_root=tmp_path,
        )

    assert not (output / "summary.json").exists()


def test_manifest_tampering_is_rejected(mocked_pipeline, tmp_path):
    _, _, run = mocked_pipeline
    output = tmp_path / "experiment"

    def evaluate(seeds, **kwargs):
        (output / "manifest.json").write_text(
            "modified", encoding="utf-8",
        )
        return synthetic_results(seeds)

    run.side_effect = evaluate

    with pytest.raises(RuntimeError, match="manifest was modified"):
        execution.execute_experiment(
            output, mode="smoke", project_root=tmp_path,
        )

    assert not (output / "summary.json").exists()


def test_export_failure_has_no_success_marker(
    mocked_pipeline, tmp_path, monkeypatch,
):
    output = tmp_path / "experiment"
    monkeypatch.setattr(
        execution, "_write_csv", Mock(side_effect=OSError("write failed")),
    )

    with pytest.raises(OSError, match="write failed"):
        execution.execute_experiment(
            output, mode="smoke", project_root=tmp_path,
        )

    assert (output / "raw_results.json").is_file()
    assert (output / "failure.json").is_file()
    assert not (output / "summary.json").exists()


def test_provenance_ignores_creation_time_only(mocked_pipeline, tmp_path):
    manifest, _, _ = mocked_pipeline
    frozen = execution.build_execution_manifest(tmp_path, "smoke")

    manifest["created_at"] = "2026-12-19T01:00:00+00:00"
    execution.verify_frozen_provenance(frozen, tmp_path)

    manifest["git"]["working_tree_status"] = " M code.py"
    with pytest.raises(RuntimeError, match="provenance changed"):
        execution.verify_frozen_provenance(frozen, tmp_path)


@pytest.mark.parametrize("flag,mode", [("--smoke", "smoke"), ("--official", "official")])
def test_cli_parsing(flag, mode):
    args = execution.parse_args([flag, "--output-dir", "results/example"])

    assert args.mode == mode
    assert args.output_dir == Path("results/example")


@pytest.mark.parametrize(
    "args",
    [
        ["--output-dir", "results/example"],
        ["--smoke", "--official", "--output-dir", "results/example"],
        ["--smoke"],
    ],
)
def test_cli_requires_explicit_mode_and_output(args):
    with pytest.raises(SystemExit):
        execution.parse_args(args)


def test_cli_calls_execution(monkeypatch, capsys):
    execute = Mock(return_value={"status": "completed"})
    monkeypatch.setattr(execution, "execute_experiment", execute)

    execution.main(["--smoke", "--output-dir", "results/example"])

    execute.assert_called_once_with(Path("results/example"), mode="smoke")
    assert json.loads(capsys.readouterr().out) == {"status": "completed"}
