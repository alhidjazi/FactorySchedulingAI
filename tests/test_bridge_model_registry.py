import json
from unittest.mock import Mock

import pytest

from bridge.model_registry import ModelRegistry
from experiments.scenarios import ScenarioConfig
from rl_env.factory_env import FactorySchedulingEnv


def create_test_model(
    root,
    model_id="protocol_test",
    **overrides,
):
    directory = root / model_id
    directory.mkdir(parents=True)

    protocol = {
        "model_seed": 42,
        "requested_timesteps": 10000,
        "trained_timesteps": 10240,
        "best_timestep": 4096,
        "best_model": "best_model.zip",
        "scenario": {
            "job_count": 10,
            "machine_count": 3,
        },
    }

    protocol.update(overrides)

    (directory / "protocol.json").write_text(
        json.dumps(protocol),
        encoding="utf-8",
    )

    (directory / "best_model.zip").touch()

    return directory


@pytest.fixture
def registry(tmp_path):
    create_test_model(tmp_path)

    return ModelRegistry(tmp_path)


def test_empty_registry(tmp_path):
    registry = ModelRegistry(tmp_path)

    assert registry.list_models() == []


def test_missing_models_directory(tmp_path):
    registry = ModelRegistry(tmp_path / "missing")

    assert registry.list_models() == []


def test_discover_model(registry):
    models = registry.list_models()

    assert len(models) == 1
    assert models[0].model_id == "protocol_test"


def test_discover_multiple_models(tmp_path):
    create_test_model(tmp_path, "model_b")
    create_test_model(tmp_path, "model_a")

    registry = ModelRegistry(tmp_path)

    assert [
        model.model_id
        for model in registry.list_models()
    ] == ["model_a", "model_b"]


def test_model_metadata(registry):
    info = registry.get_model_info("protocol_test")

    assert info.model_seed == 42
    assert info.requested_timesteps == 10000
    assert info.trained_timesteps == 10240
    assert info.best_timestep == 4096
    assert info.job_count == 10
    assert info.machine_count == 3


def test_model_metadata_serialization(registry):
    info = registry.get_model_info("protocol_test")

    data = info.to_dict()

    assert data["algorithm"] == "MaskablePPO"
    assert data["model_id"] == "protocol_test"
    assert "model_path" not in data
    assert "protocol_path" not in data

    json.dumps(data)


def test_unknown_model(registry):
    with pytest.raises(KeyError):
        registry.get_model_info("unknown")


@pytest.mark.parametrize(
    "model_id",
    [
        "../outside",
        "/tmp/model",
        "models/model",
        "",
        "model.zip",
    ],
)
def test_invalid_model_ids(registry, model_id):
    with pytest.raises(ValueError):
        registry.get_model_info(model_id)


def test_missing_model_file(tmp_path):
    directory = create_test_model(tmp_path)

    (directory / "best_model.zip").unlink()

    registry = ModelRegistry(tmp_path)

    assert registry.list_models() == []


def test_missing_protocol_file(tmp_path):
    directory = create_test_model(tmp_path)

    (directory / "protocol.json").unlink()

    registry = ModelRegistry(tmp_path)

    assert registry.list_models() == []


def test_invalid_checkpoint(tmp_path):
    create_test_model(
        tmp_path,
        best_timestep=20000,
    )

    with pytest.raises(ValueError):
        ModelRegistry(tmp_path)


def test_invalid_model_filename(tmp_path):
    create_test_model(
        tmp_path,
        best_model="../outside.zip",
    )

    with pytest.raises(ValueError):
        ModelRegistry(tmp_path)


def test_compatible_scenario(registry):
    registry.validate_scenario(
        "protocol_test",
        ScenarioConfig(),
    )


@pytest.mark.parametrize(
    ("jobs", "machines"),
    [
        (20, 3),
        (10, 5),
        (20, 5),
    ],
)
def test_incompatible_scenario(
    registry,
    jobs,
    machines,
):
    config = ScenarioConfig(
        job_count=jobs,
        machine_count=machines,
    )

    with pytest.raises(ValueError):
        registry.validate_scenario(
            "protocol_test",
            config,
        )


def test_refresh_discovers_new_models(
    registry,
    tmp_path,
):
    create_test_model(tmp_path, "new_model")

    registry.refresh()

    assert len(registry.list_models()) == 2


def test_load_and_cache_model(registry, monkeypatch):
    config = ScenarioConfig()
    env = FactorySchedulingEnv(config=config)

    model = Mock()
    model.observation_space = env.observation_space
    model.action_space = env.action_space

    loader = Mock(return_value=model)

    monkeypatch.setattr(
        "bridge.model_registry.MaskablePPO.load",
        loader,
    )

    try:
        first = registry.load_model(
            "protocol_test",
            config,
        )

        second = registry.load_model(
            "protocol_test",
            config,
        )

        assert first is second
        assert loader.call_count == 1
        assert registry.cached_model_count == 1

    finally:
        env.close()


def test_clear_model_cache(registry, monkeypatch):
    config = ScenarioConfig()
    env = FactorySchedulingEnv(config=config)

    model = Mock()
    model.observation_space = env.observation_space
    model.action_space = env.action_space

    monkeypatch.setattr(
        "bridge.model_registry.MaskablePPO.load",
        Mock(return_value=model),
    )

    try:
        registry.load_model("protocol_test", config)

        registry.clear_cache()

        assert registry.cached_model_count == 0

    finally:
        env.close()


@pytest.mark.parametrize(
    "space_name",
    ["observation_space", "action_space"],
)
def test_reject_incompatible_model_space(
    registry,
    monkeypatch,
    space_name,
):
    config = ScenarioConfig()
    env = FactorySchedulingEnv(config=config)

    model = Mock()
    model.observation_space = env.observation_space
    model.action_space = env.action_space

    setattr(model, space_name, None)

    monkeypatch.setattr(
        "bridge.model_registry.MaskablePPO.load",
        Mock(return_value=model),
    )

    try:
        with pytest.raises(ValueError):
            registry.load_model(
                "protocol_test",
                config,
            )

        assert registry.cached_model_count == 0

    finally:
        env.close()
