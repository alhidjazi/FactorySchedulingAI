"""R06 tests for full-factorial coverage, frozen models and paired statistics."""

import csv
import hashlib
import json
from dataclasses import asdict

import pytest

from experiments.academic_comparison import scaled_evaluation as se


def make_rows():
    rows = []
    seeds = se.seed_map(official=False)
    for jobs in se.JOB_COUNTS:
        for workload, due_level in se.CONDITIONS:
            for seed in seeds[jobs]:
                for scheduler, model_seed in se.METHODS:
                    shift = model_seed - 43 if scheduler == "PPO" else 0
                    busy = 4 * jobs
                    horizon = float(jobs)
                    setup = jobs / 2
                    down = 5.0
                    stress = {"low": -5, "medium": 0, "high": 5}[workload]
                    rows.append({
                        **se.design_fields(jobs, workload, due_level, seed, seeds[jobs]),
                        "scheduler": scheduler,
                        "method": scheduler if scheduler != "PPO" else f"policy_{model_seed}",
                        "model_seed": model_seed,
                        "completed_jobs": jobs,
                        "operation_count": 3 * jobs,
                        "total_tardiness": jobs * 2 + stress + shift + 20 * (scheduler == "PPO"),
                        "makespan": horizon,
                        "mean_flow_time": jobs / 2,
                        "machine_busy_time": busy,
                        "machine_setup_time": setup,
                        "machine_down_time": down,
                        "machine_idle_time": 5 * horizon - busy - setup - down,
                        "overall_machine_utilization": 80.0,
                        "setup_count": jobs // 2,
                        "job_tardiness_p90": 10.0,
                    })
    return rows


def test_seed_protocol():
    from experiments.academic_comparison import scaled_research as sr

    official, smoke = se.seed_map(official=True), se.seed_map(official=False)
    sr.validate_seed_protocol()
    for jobs in se.JOB_COUNTS:
        assert len(official[jobs]) == 30
        assert len(smoke[jobs]) == 5
        assert official[jobs] == tuple(sr.scenario_splits(jobs)["test"])
        assert smoke[jobs] == tuple(sr.scenario_splits(jobs)["smoke_test"])
    assert len(set().union(*official.values(), *smoke.values())) == 70


def test_full_factorial_coverage():
    rows = make_rows()
    assert len(se.validate_rows(rows, se.seed_map(official=False))) == 540


def test_missing_rejected():
    with pytest.raises(ValueError, match="coverage"):
        se.validate_rows(make_rows()[:-1], se.seed_map(official=False))


def test_duplicate_rejected():
    rows = make_rows()
    with pytest.raises(ValueError, match="duplicate"):
        se.validate_rows([*rows, rows[0]], se.seed_map(official=False))


@pytest.mark.parametrize(
    ("field", "value", "pattern"),
    [
        ("completed_jobs", 49, "Incomplete"),
        ("machine_count", 3, "design"),
        ("release_window", 60, "design"),
        ("due_date_factor", 2.0, "design"),
        ("outage_machine", "M5", "design"),
        ("method", "PPO", "identity"),
        ("total_tardiness", float("nan"), "metric"),
        ("machine_idle_time", 0.0, "capacity"),
        ("overall_machine_utilization", 50.0, "Utilization"),
        ("operation_count", 151, "Paired workloads"),
        ("operation_count", 50, "operation count"),
    ],
)
def test_invalid_record_rejected(field, value, pattern):
    rows = make_rows()
    rows[0][field] = value
    with pytest.raises(ValueError, match=pattern):
        se.validate_rows(rows, se.seed_map(official=False))


def test_seeds_cannot_overlap():
    seeds = se.seed_map(official=False)
    seeds[100] = seeds[50]
    with pytest.raises(ValueError, match="overlapping"):
        se.validate_rows(make_rows(), seeds)


def test_scenario_aggregation():
    rows = se.scenario_means(make_rows(), se.seed_map(official=False))
    assert len(rows) == 360
    row = next(
        entry for entry in rows
        if entry["job_count"] == 50 and entry["scheduler"] == "PPO"
        and entry["workload"] == "medium" and entry["due_level"] == "nominal"
    )
    assert row["model_count"] == 3
    assert row["total_tardiness"] == 120.0


def test_analysis_counts_pairing_and_direction(monkeypatch):
    monkeypatch.setattr(se, "BOOTSTRAP_RESAMPLES", 500)
    tables = se.analyze(make_rows(), se.seed_map(official=False))
    assert {name: len(rows) for name, rows in tables.items()} == {
        "raw_results.csv": 540,
        "scenario_results.csv": 360,
        "descriptive_statistics.csv": 648,
        "paired_comparisons.csv": 108,
        "model_seed_statistics.csv": 486,
        "condition_contrasts.csv": 576,
        "worst_cases.csv": 54,
    }
    for row in tables["paired_comparisons.csv"]:
        assert row["paired_seeds"] == 5
        assert row["p_value"] <= row["p_adjusted_holm"] <= 1
        if row["metric"] == "makespan":
            assert row["ties"] == 5
            assert row["p_adjusted_holm"] == 1
            assert row["rank_biserial"] == 0
        else:
            assert row["ppo_minus_baseline"] == 20
            assert row["ppo_losses"] == 5
            assert row["rank_biserial"] == 1
            assert row["ci95_low"] == row["ci95_high"] == 20
    assert all(row["is_ppo_worse"] for row in tables["worst_cases.csv"])


def test_condition_contrasts_hold_seed_constant(monkeypatch):
    monkeypatch.setattr(se, "BOOTSTRAP_RESAMPLES", 500)
    tables = se.analyze(make_rows(), se.seed_map(official=False))
    row = next(
        item for item in tables["condition_contrasts.csv"]
        if item["job_count"] == 100 and item["workload"] == "high"
        and item["due_level"] == "nominal" and item["scheduler"] == "PPO"
        and item["metric"] == "total_tardiness"
    )
    assert row["mean_difference"] == 5
    assert row["ci95_low"] == row["ci95_high"] == 5


@pytest.fixture
def training_tree(tmp_path):
    """Minimal complete inventory; checkpoint bytes are deliberately test doubles."""
    from experiments.academic_comparison import reward_ablation as ra
    from experiments.academic_comparison import scaled_research as sr

    for jobs in se.JOB_COUNTS:
        pools = sr.scenario_splits(jobs)
        shape, actions = sr.expected_spaces(jobs)
        for seed in se.MODEL_SEEDS:
            directory = tmp_path / f"{jobs}x5_seed{seed}"
            directory.mkdir()
            plan = {
                "mode": "official", "variant": "full", "job_count": jobs,
                "machine_count": 5, "model_seed": seed, "device": "cpu",
                "policy": "MlpPolicy", "initialization": "random initialization",
                "requested_timesteps": 50_000, "validation_interval": 4096,
                "scenario_seeds": {
                    name: {"start": pools[name].start, "stop": pools[name].stop}
                    for name in ("train", "validation", "test")
                },
                "train_config": asdict(sr.make_scenario(jobs, pools["train"].start)),
                "validation_configs": [
                    asdict(config)
                    for config in sr.validation_configs(jobs, pools["validation"])
                ],
                "test_workload_levels": se.WORKLOAD_LEVELS,
                "test_due_date_levels": se.DUE_DATE_LEVELS,
                "selection_order": ["total_tardiness", "makespan", "timestep"],
                "hyperparameters": sr.HYPERPARAMETERS,
                "reward_definition": ra.REWARD_DEFINITION,
                "reward_weights": dict(zip(ra.COMPONENTS, ra.VARIANTS["full"], strict=True)),
                "git": {"working_tree_clean": True, "commit": "a" * 40},
            }
            se.write_json(directory / "training_plan.json", plan)
            (directory / "best_model.zip").write_bytes(b"checkpoint fixture")
            timeline = [*range(4096, 50176, 4096), 50176]
            records = [
                {
                    "timestep": timestep,
                    "mean_total_tardiness": 100.0 + index,
                    "mean_makespan": 80.0,
                    "episodes": [
                        {
                            "benchmark": {
                                "seed": scenario_seed,
                                "total_tardiness": 100.0 + index,
                                "makespan": 80.0,
                            },
                            "terminated": True, "truncated": False,
                        }
                        for scenario_seed in pools["validation"]
                    ],
                }
                for index, timestep in enumerate(timeline)
            ]
            (directory / "validation.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in records), encoding="utf-8",
            )
            (directory / "training_episodes.jsonl").write_text(
                json.dumps({"scenario_seed": pools["train"].start}) + "\n", encoding="utf-8",
            )
            curve = {
                "episode": 1, "scenario_seed": pools["train"].start,
                "episode_return": -4.0, "cost_elapsed": 1.0, "cost_tardiness": 1.0,
                "cost_setup": 1.0, "cost_utilization": 1.0,
            }
            with (directory / "training_rewards.csv").open(
                "w", encoding="utf-8", newline="",
            ) as stream:
                writer = csv.DictWriter(stream, fieldnames=list(curve))
                writer.writeheader()
                writer.writerow(curve)
            hashes = {
                name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                for name in se.REQUIRED_ARTIFACTS
            }
            se.write_json(directory / "protocol.json", {
                **plan, "status": "completed", "trained_timesteps": 50176,
                "validation_evaluations": 13, "checkpoint": "best_model.zip",
                "observation_shape": list(shape), "action_count": actions,
                "best_timestep": 4096, "validation_total_tardiness": 100.0,
                "validation_makespan": 80.0, "completed_training_episodes": 1,
                "files": hashes, "checkpoint_sha256": hashes["best_model.zip"],
            })
    return tmp_path


def test_frozen_training_inventory(training_tree):
    inventory = se.load_inventory(training_tree)
    assert len(inventory) == 6
    assert {item["job_count"] for item in inventory} == {50, 100}


def test_modified_checkpoint_rejected(training_tree):
    (training_tree / "100x5_seed44/best_model.zip").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        se.load_inventory(training_tree)


def test_wrong_selected_checkpoint_rejected(training_tree):
    path = training_tree / "50x5_seed42/protocol.json"
    protocol = json.loads(path.read_text(encoding="utf-8"))
    protocol["best_timestep"] = 8192
    se.write_json(path, protocol)
    with pytest.raises(ValueError, match="validation-selected"):
        se.load_inventory(training_tree)
