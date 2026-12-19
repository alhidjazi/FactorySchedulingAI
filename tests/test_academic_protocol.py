
"""Tests for the frozen academic comparison protocol."""

import hashlib
import json
from dataclasses import asdict, replace

import pytest

from experiments.academic_comparison import protocol
from experiments.academic_comparison.protocol import (
    EXPECTED_HYPERPARAMETERS,
    EXPECTED_SEED_SPLITS,
    EXPECTED_SELECTION_ORDER,
    EXPECTED_VALIDATION_INTERVAL,
    HISTORICAL_SCENARIO_ID,
    MODEL_SPECS,
    ROBUSTNESS_DEFAULTS,
    build_manifest,
    build_scenario_config,
    serialize_seed_splits,
    sha256_file,
    validate_model,
    validate_scenario_metadata,
    validate_seed_splits,
    validate_training_metadata,
    write_manifest,
)


@pytest.fixture
def model_artifacts(tmp_path):
    """Create isolated model metadata and checkpoint fixtures."""

    models_dir = tmp_path / "models"
    specs = []

    for original in MODEL_SPECS:
        directory = models_dir / original.model_id
        directory.mkdir(parents=True)

        checkpoint = directory / "best_model.zip"

        content = (
            f"mock-checkpoint-{original.model_seed}"
        ).encode()

        checkpoint.write_bytes(content)

        spec = replace(
            original,
            sha256=hashlib.sha256(content).hexdigest(),
        )

        metadata = {
            "model_seed": spec.model_seed,
            "requested_timesteps": spec.requested_timesteps,
            "trained_timesteps": spec.trained_timesteps,
            "best_timestep": spec.best_timestep,
            "best_model": "best_model.zip",
            "scenario": asdict(
                build_scenario_config(spec.model_seed)
            ),
            "scenario_seeds": serialize_seed_splits(),
            "device": "cpu",
            "validation_interval": EXPECTED_VALIDATION_INTERVAL,
            "hyperparameters": dict(EXPECTED_HYPERPARAMETERS),
            "selection_order": list(EXPECTED_SELECTION_ORDER),
        }

        (directory / "protocol.json").write_text(
            json.dumps(metadata),
            encoding="utf-8",
        )

        specs.append(spec)

    return models_dir, tuple(specs)


def update_protocol(models_dir, spec, field, value):
    path = models_dir / spec.model_id / "protocol.json"

    metadata = json.loads(
        path.read_text(encoding="utf-8")
    )

    metadata[field] = value

    path.write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )


def test_fixed_scenario_configuration():
    config = build_scenario_config(30_000)

    assert config.scenario_id == "baseline_10x3"
    assert config.job_count == 10
    assert config.machine_count == 3
    assert config.min_operations == 2
    assert config.max_operations == 4
    assert config.min_processing_time == 3
    assert config.max_processing_time == 12
    assert config.max_release_time == 20.0
    assert config.due_date_factor == 1.5
    assert config.seed == 30_000
    assert config.breakdown is None
    assert config.processing_time_uncertainty == 0.0
    assert config.setup is None


def test_valid_seed_splits():
    validate_seed_splits()

    assert len(EXPECTED_SEED_SPLITS["train"]) == 10_000
    assert len(EXPECTED_SEED_SPLITS["validation"]) == 30
    assert len(EXPECTED_SEED_SPLITS["test"]) == 30


@pytest.mark.parametrize(
    "pool,seeds",
    [
        ("train", range(30_000, 30_030)),
        ("validation", range(30_000, 30_030)),
        ("validation", range(10_000, 10_030)),
    ],
)
def test_overlapping_seed_pools_are_rejected(pool, seeds):
    splits = dict(EXPECTED_SEED_SPLITS)
    splits[pool] = seeds

    with pytest.raises(ValueError, match="Overlapping"):
        validate_seed_splits(splits)


def test_modified_test_seed_pool_is_rejected():
    splits = dict(EXPECTED_SEED_SPLITS)
    splits["test"] = range(40_000, 40_030)

    with pytest.raises(ValueError, match="Unexpected seed pool"):
        validate_seed_splits(splits)


def test_duplicate_seeds_are_rejected():
    splits = dict(EXPECTED_SEED_SPLITS)
    splits["test"] = [30_000, 30_000]

    with pytest.raises(ValueError, match="Duplicate seeds"):
        validate_seed_splits(splits)


def test_empty_seed_pool_is_rejected():
    splits = dict(EXPECTED_SEED_SPLITS)
    splits["test"] = []

    with pytest.raises(ValueError, match="Empty seed pool"):
        validate_seed_splits(splits)


def test_invalid_seed_type_is_rejected():
    splits = dict(EXPECTED_SEED_SPLITS)
    splits["test"] = [30_000.0]

    with pytest.raises(ValueError, match="Invalid seed type"):
        validate_seed_splits(splits)


def test_sha256_file(tmp_path):
    path = tmp_path / "checkpoint.zip"
    content = b"academic-checkpoint"

    path.write_bytes(content)

    assert sha256_file(path) == hashlib.sha256(
        content
    ).hexdigest()


def test_valid_scenario_metadata():
    scenario = asdict(build_scenario_config(42))

    validate_scenario_metadata(scenario)


def test_scenario_seed_can_vary():
    scenario = asdict(build_scenario_config(44))

    validate_scenario_metadata(scenario)


@pytest.mark.parametrize(
    "field,value",
    [
        ("scenario_id", "baseline_25x3"),
        ("job_count", 25),
        ("machine_count", 5),
        ("min_operations", 1),
        ("max_operations", 6),
        ("min_processing_time", 2),
        ("max_processing_time", 20),
        ("max_release_time", 50.0),
        ("due_date_factor", 2.0),
        ("processing_time_uncertainty", 0.2),
        ("breakdown", {"machine_id": "M1"}),
        ("setup", {"family_count": 3}),
    ],
)
def test_scenario_mismatch_is_rejected(field, value):
    scenario = asdict(build_scenario_config(42))
    scenario[field] = value

    with pytest.raises(ValueError, match=field):
        validate_scenario_metadata(scenario)


def test_missing_scenario_field_is_rejected():
    scenario = asdict(build_scenario_config(42))
    scenario.pop("job_count")

    with pytest.raises(ValueError, match="metadata fields"):
        validate_scenario_metadata(scenario)


def test_valid_models_are_accepted(model_artifacts):
    models_dir, specs = model_artifacts

    results = [
        validate_model(models_dir, spec)
        for spec in specs
    ]

    assert len(results) == 3

    assert [
        result["model_seed"]
        for result in results
    ] == [42, 43, 44]

    assert all(
        len(result["protocol_sha256"]) == 64
        for result in results
    )


def test_missing_checkpoint_is_rejected(model_artifacts):
    models_dir, specs = model_artifacts
    spec = specs[0]

    checkpoint = models_dir / spec.model_id / "best_model.zip"
    checkpoint.unlink()

    with pytest.raises(FileNotFoundError, match="Checkpoint"):
        validate_model(models_dir, spec)


def test_missing_protocol_is_rejected(model_artifacts):
    models_dir, specs = model_artifacts
    spec = specs[0]

    path = models_dir / spec.model_id / "protocol.json"
    path.unlink()

    with pytest.raises(FileNotFoundError, match="Protocol"):
        validate_model(models_dir, spec)


def test_checkpoint_hash_mismatch_is_rejected(model_artifacts):
    models_dir, specs = model_artifacts
    spec = specs[0]

    checkpoint = models_dir / spec.model_id / "best_model.zip"
    checkpoint.write_bytes(b"modified-checkpoint")

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_model(models_dir, spec)


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_seed", 99),
        ("requested_timesteps", 10_000),
        ("trained_timesteps", 100),
        ("best_timestep", 0),
        ("best_model", "final_model.zip"),
        ("model_seed", True),
    ],
)
def test_invalid_model_metadata_is_rejected(
    model_artifacts,
    field,
    value,
):
    models_dir, specs = model_artifacts
    spec = specs[0]

    update_protocol(models_dir, spec, field, value)

    with pytest.raises(ValueError, match=field):
        validate_model(models_dir, spec)


def test_model_seed_protocol_mismatch(model_artifacts):
    models_dir, specs = model_artifacts
    spec = specs[0]

    splits = serialize_seed_splits()
    splits["test"]["start"] = 40_000

    update_protocol(
        models_dir,
        spec,
        "scenario_seeds",
        splits,
    )

    with pytest.raises(ValueError, match="seed protocol mismatch"):
        validate_model(models_dir, spec)


def test_manifest_contains_expected_experiment_design(
    model_artifacts,
    monkeypatch,
):
    models_dir, specs = model_artifacts

    monkeypatch.setattr(protocol, "MODEL_SPECS", specs)

    monkeypatch.setattr(
        protocol,
        "collect_environment",
        lambda: {
            "python": "3.11.9",
            "dependencies": {"torch": "test-version"},
        },
    )

    monkeypatch.setattr(
        protocol,
        "collect_git_metadata",
        lambda root: {
            "commit": "test-commit",
            "branch": "main",
            "working_tree_clean": True,
            "working_tree_status": "",
        },
    )

    manifest = build_manifest(models_dir.parent)

    assert manifest["expected_runs"] == {
        "baseline": 90,
        "ppo": 90,
        "total": 180,
        "paired_scenario_blocks": 30,
    }

    assert manifest["test_seeds"] == list(
        range(30_000, 30_030)
    )

    assert len(manifest["models"]) == 3
    assert manifest["inference"]["device"] == "cpu"
    assert manifest["inference"]["deterministic"] is True
    assert manifest["inference"]["action_masking"] is True

    assert manifest["analysis_protocol"]["statistical_unit"] == (
        "scenario_seed"
    )

    assert manifest["environment"]["python"] == "3.11.9"
    assert manifest["git"]["commit"] == "test-commit"

    assert "seed" not in manifest["scenario"]


def test_manifest_serialization(tmp_path):
    output = tmp_path / "protocol" / "manifest.json"

    manifest = {
        "experiment_id": "c10-test",
        "expected_runs": {"total": 180},
    }

    result = write_manifest(manifest, output)

    assert result == output

    assert json.loads(
        output.read_text(encoding="utf-8")
    ) == manifest


def test_manifest_overwrite_is_rejected(tmp_path):
    output = tmp_path / "manifest.json"

    write_manifest({"version": 1}, output)

    with pytest.raises(FileExistsError):
        write_manifest({"version": 2}, output)

    assert json.loads(
        output.read_text(encoding="utf-8")
    ) == {"version": 1}


def test_non_finite_manifest_values_are_rejected(tmp_path):
    output = tmp_path / "manifest.json"

    with pytest.raises(ValueError):
        write_manifest({"metric": float("nan")}, output)

    assert not output.exists()



def build_historical_scenario(seed=42):
    scenario = asdict(build_scenario_config(seed))
    scenario["scenario_id"] = HISTORICAL_SCENARIO_ID

    for field in ROBUSTNESS_DEFAULTS:
        scenario.pop(field)

    return scenario


def test_historical_scenario_metadata_is_accepted():
    scenario = build_historical_scenario()

    normalized = validate_scenario_metadata(scenario)

    assert normalized == asdict(build_scenario_config(42))


def test_historical_normalization_preserves_original():
    scenario = build_historical_scenario()
    original = dict(scenario)

    validate_scenario_metadata(scenario)

    assert scenario == original


def test_complete_historical_scenario_is_accepted():
    scenario = asdict(build_scenario_config(42))
    scenario["scenario_id"] = HISTORICAL_SCENARIO_ID

    normalized = validate_scenario_metadata(scenario)

    assert normalized["scenario_id"] == "baseline_10x3"


@pytest.mark.parametrize("field", ROBUSTNESS_DEFAULTS)
def test_partial_historical_robustness_is_rejected(field):
    scenario = build_historical_scenario()
    scenario[field] = ROBUSTNESS_DEFAULTS[field]

    with pytest.raises(ValueError, match="historical"):
        validate_scenario_metadata(scenario)


def test_historical_missing_required_field_is_rejected():
    scenario = build_historical_scenario()
    scenario.pop("job_count")

    with pytest.raises(ValueError, match="historical"):
        validate_scenario_metadata(scenario)


def test_historical_unknown_field_is_rejected():
    scenario = build_historical_scenario()
    scenario["unknown_parameter"] = True

    with pytest.raises(ValueError, match="historical"):
        validate_scenario_metadata(scenario)


@pytest.mark.parametrize(
    "field,value",
    [
        ("breakdown", {"machine_id": "M1"}),
        ("processing_time_uncertainty", 0.2),
        ("setup", {"family_count": 3}),
    ],
)
def test_historical_active_robustness_is_rejected(field, value):
    scenario = asdict(build_scenario_config(42))
    scenario["scenario_id"] = HISTORICAL_SCENARIO_ID
    scenario[field] = value

    with pytest.raises(ValueError, match=field):
        validate_scenario_metadata(scenario)


@pytest.mark.parametrize("value", [None, [], "scenario"])
def test_invalid_scenario_metadata_type(value):
    with pytest.raises(TypeError, match="scenario metadata"):
        validate_scenario_metadata(value)


def test_valid_training_metadata(model_artifacts):
    models_dir, specs = model_artifacts

    path = models_dir / specs[0].model_id / "protocol.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))

    validate_training_metadata(metadata)


@pytest.mark.parametrize(
    "field,value",
    [
        ("device", "cuda"),
        ("validation_interval", 1024),
        ("selection_order", ["makespan", "total_tardiness"]),
    ],
)
def test_training_metadata_mismatch(
    model_artifacts,
    field,
    value,
):
    models_dir, specs = model_artifacts
    spec = specs[0]

    update_protocol(models_dir, spec, field, value)

    with pytest.raises(ValueError, match=field):
        validate_model(models_dir, spec)


@pytest.mark.parametrize(
    "field,value",
    [
        ("learning_rate", 0.001),
        ("n_steps", 1024),
        ("batch_size", 128),
        ("n_epochs", 5),
        ("gamma", 0.95),
        ("gae_lambda", 0.9),
        ("ent_coef", 0.02),
    ],
)
def test_training_hyperparameter_mismatch(
    model_artifacts,
    field,
    value,
):
    models_dir, specs = model_artifacts
    spec = specs[0]

    hyperparameters = dict(EXPECTED_HYPERPARAMETERS)
    hyperparameters[field] = value

    update_protocol(
        models_dir,
        spec,
        "hyperparameters",
        hyperparameters,
    )

    with pytest.raises(ValueError, match=field):
        validate_model(models_dir, spec)


def test_missing_training_hyperparameter(model_artifacts):
    models_dir, specs = model_artifacts
    spec = specs[0]

    hyperparameters = dict(EXPECTED_HYPERPARAMETERS)
    hyperparameters.pop("gamma")

    update_protocol(
        models_dir,
        spec,
        "hyperparameters",
        hyperparameters,
    )

    with pytest.raises(ValueError, match="hyperparameter fields"):
        validate_model(models_dir, spec)


def test_unknown_training_hyperparameter(model_artifacts):
    models_dir, specs = model_artifacts
    spec = specs[0]

    hyperparameters = dict(EXPECTED_HYPERPARAMETERS)
    hyperparameters["unknown"] = 1

    update_protocol(
        models_dir,
        spec,
        "hyperparameters",
        hyperparameters,
    )

    with pytest.raises(ValueError, match="hyperparameter fields"):
        validate_model(models_dir, spec)


def test_invalid_training_hyperparameter_type(model_artifacts):
    models_dir, specs = model_artifacts
    spec = specs[0]

    update_protocol(
        models_dir,
        spec,
        "hyperparameters",
        [],
    )

    with pytest.raises(TypeError, match="hyperparameters"):
        validate_model(models_dir, spec)


def test_invalid_model_protocol_type(model_artifacts):
    models_dir, specs = model_artifacts
    spec = specs[0]

    path = models_dir / spec.model_id / "protocol.json"
    path.write_text("[]", encoding="utf-8")

    with pytest.raises(TypeError, match="model protocol"):
        validate_model(models_dir, spec)


def test_scenario_model_seed_mismatch(model_artifacts):
    models_dir, specs = model_artifacts
    spec = specs[0]

    scenario = asdict(build_scenario_config(99))

    update_protocol(models_dir, spec, "scenario", scenario)

    with pytest.raises(ValueError, match="Scenario model seed"):
        validate_model(models_dir, spec)


def test_historical_model_manifest_is_accepted(model_artifacts):
    models_dir, specs = model_artifacts

    for spec in specs:
        scenario = build_historical_scenario(spec.model_seed)

        update_protocol(
            models_dir,
            spec,
            "scenario",
            scenario,
        )

        result = validate_model(models_dir, spec)

        assert result["scenario_metadata_schema"] == "historical"

        assert result["training_protocol"]["scenario"] == scenario

        assert result["normalized_scenario"] == asdict(
            build_scenario_config(spec.model_seed)
        )
