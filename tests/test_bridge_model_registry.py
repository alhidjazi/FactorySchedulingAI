import json
from unittest.mock import Mock

import numpy as np
import pytest
from gymnasium import spaces

from bridge.model_registry import ModelRegistry
from bridge.scale_compatibility import ScaleCompatibility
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


# ============================================================
# MODEL REGISTRY FAILURE CLEANUP
# ============================================================


def test_validation_failure_closes_environment(
    registry,
    monkeypatch,
):
    config = ScenarioConfig()

    environment = Mock()

    environment.observation_space = object()
    environment.action_space = object()

    model = Mock()

    model.observation_space = None
    model.action_space = environment.action_space

    monkeypatch.setattr(
        "bridge.model_registry.FactorySchedulingEnv",
        Mock(return_value=environment),
    )

    monkeypatch.setattr(
        "bridge.model_registry.MaskablePPO.load",
        Mock(return_value=model),
    )

    with pytest.raises(
        ValueError,
        match="Model observation space",
    ):
        registry.load_model(
            "protocol_test",
            config,
        )

    environment.close.assert_called_once_with()

    assert registry.cached_model_count == 0


def test_action_validation_failure_cleanup_and_recovery(
    registry,
    monkeypatch,
):
    config = ScenarioConfig()

    first_env = Mock()
    second_env = Mock()

    observation_space = object()
    action_space = object()

    first_env.observation_space = observation_space
    first_env.action_space = action_space

    second_env.observation_space = observation_space
    second_env.action_space = action_space

    invalid_model = Mock()
    invalid_model.observation_space = observation_space
    invalid_model.action_space = None

    valid_model = Mock()
    valid_model.observation_space = observation_space
    valid_model.action_space = action_space

    loader = Mock(
        side_effect=[
            invalid_model,
            valid_model,
        ]
    )

    monkeypatch.setattr(
        "bridge.model_registry.FactorySchedulingEnv",
        Mock(
            side_effect=[
                first_env,
                second_env,
            ]
        ),
    )

    monkeypatch.setattr(
        "bridge.model_registry.MaskablePPO.load",
        loader,
    )

    with pytest.raises(
        ValueError,
        match="Model action space",
    ):
        registry.load_model(
            "protocol_test",
            config,
        )

    first_env.close.assert_called_once_with()

    assert registry.cached_model_count == 0

    recovered_model = registry.load_model(
        "protocol_test",
        config,
    )

    assert recovered_model is valid_model
    assert registry.cached_model_count == 1

    second_env.close.assert_called_once_with()

    assert loader.call_count == 2


def test_validation_and_cleanup_failure_preserves_error(
    registry,
    monkeypatch,
):
    config = ScenarioConfig()

    environment = Mock()

    environment.observation_space = object()
    environment.action_space = object()

    environment.close.side_effect = RuntimeError(
        "Secondary registry cleanup failure."
    )

    model = Mock()

    model.observation_space = None
    model.action_space = environment.action_space

    monkeypatch.setattr(
        "bridge.model_registry.FactorySchedulingEnv",
        Mock(return_value=environment),
    )

    monkeypatch.setattr(
        "bridge.model_registry.MaskablePPO.load",
        Mock(return_value=model),
    )

    with pytest.raises(
        (ValueError, RuntimeError)
    ) as exception:
        registry.load_model(
            "protocol_test",
            config,
        )

    environment.close.assert_called_once_with()

    assert registry.cached_model_count == 0

    error_message = str(exception.value)

    assert "Model observation space" in error_message

    assert (
        "Secondary registry cleanup failure"
        in error_message
    )


# ============================================================
# R07.2.6.6 - Large-scale model registry compatibility
# ============================================================


REGISTRY_SCALES = [
    (10, 3),
    (25, 3),
    (50, 5),
    (100, 5),
]

REGISTRY_SCALE_IDS = [
    "10x3",
    "25x3",
    "50x5",
    "100x5",
]


def create_scaled_registry(
    root,
    jobs,
    machines,
):
    """Create an isolated registry with scaled metadata."""

    model_id = f"protocol_test_{jobs}x{machines}"

    directory = create_test_model(
        root,
        model_id=model_id,
        scenario={
            "job_count": jobs,
            "machine_count": machines,
        },
    )

    registry = ModelRegistry(root)

    return registry, model_id, directory


def create_scaled_registry_config(
    jobs,
    machines,
):
    """Create a scenario configuration for registry tests."""

    return ScenarioConfig(
        job_count=jobs,
        machine_count=machines,
    )


def create_compatible_mock_model(
    jobs,
    machines,
):
    """Create a mock model with valid Gymnasium spaces."""

    contract = ScaleCompatibility(
        jobs,
        machines,
    )

    model = Mock()

    model.observation_space = spaces.Box(
        low=0.0,
        high=1.0,
        shape=contract.observation_shape,
        dtype=np.float32,
    )

    model.action_space = spaces.Discrete(
        contract.action_count
    )

    return model


@pytest.mark.parametrize(
    "model_scale",
    REGISTRY_SCALES,
    ids=REGISTRY_SCALE_IDS,
)
@pytest.mark.parametrize(
    "environment_scale",
    REGISTRY_SCALES,
    ids=REGISTRY_SCALE_IDS,
)
def test_scaled_registry_metadata_compatibility_matrix(
    tmp_path,
    monkeypatch,
    model_scale,
    environment_scale,
):
    """Validate metadata before loading any model."""

    model_jobs, model_machines = model_scale

    env_jobs, env_machines = environment_scale

    registry, model_id, directory = (
        create_scaled_registry(
            tmp_path,
            model_jobs,
            model_machines,
        )
    )

    config = create_scaled_registry_config(
        env_jobs,
        env_machines,
    )

    info = registry.get_model_info(model_id)

    assert info.model_id == model_id
    assert info.job_count == model_jobs
    assert info.machine_count == model_machines

    assert info.model_seed == 42
    assert info.requested_timesteps == 10000
    assert info.trained_timesteps == 10240
    assert info.best_timestep == 4096

    assert (
        info.model_path
        == directory / "best_model.zip"
    )

    assert info.model_path.is_file()

    loader = Mock(
        side_effect=AssertionError(
            "Metadata validation must not load a model."
        )
    )

    environment_factory = Mock(
        side_effect=AssertionError(
            "Metadata rejection must not create an environment."
        )
    )

    monkeypatch.setattr(
        "bridge.model_registry.MaskablePPO.load",
        loader,
    )

    monkeypatch.setattr(
        "bridge.model_registry.FactorySchedulingEnv",
        environment_factory,
    )

    if model_scale == environment_scale:
        registry.validate_scenario(
            model_id,
            config,
        )

    else:
        expected_error = (
            f"requires {model_jobs}x{model_machines}"
        )

        with pytest.raises(
            ValueError,
            match=expected_error,
        ):
            registry.validate_scenario(
                model_id,
                config,
            )

        with pytest.raises(
            ValueError,
            match=expected_error,
        ):
            registry.load_model(
                model_id,
                config,
            )

    loader.assert_not_called()

    environment_factory.assert_not_called()

    assert registry.cached_model_count == 0



@pytest.mark.parametrize(
    "jobs,machines",
    REGISTRY_SCALES,
    ids=REGISTRY_SCALE_IDS,
)
def test_scaled_registry_compatible_loading_and_cache(
    tmp_path,
    monkeypatch,
    jobs,
    machines,
):
    """Load, cache and reuse compatible scaled models."""

    registry, model_id, directory = (
        create_scaled_registry(
            tmp_path,
            jobs,
            machines,
        )
    )

    config = create_scaled_registry_config(
        jobs,
        machines,
    )

    model = create_compatible_mock_model(
        jobs,
        machines,
    )

    contract = ScaleCompatibility(
        jobs,
        machines,
    )

    loader = Mock(return_value=model)

    monkeypatch.setattr(
        "bridge.model_registry.MaskablePPO.load",
        loader,
    )

    created_environments = []

    def tracked_environment_factory(*args, **kwargs):
        environment = FactorySchedulingEnv(
            *args,
            **kwargs,
        )

        environment.close = Mock(
            wraps=environment.close
        )

        created_environments.append(environment)

        return environment

    monkeypatch.setattr(
        "bridge.model_registry.FactorySchedulingEnv",
        tracked_environment_factory,
    )

    assert registry.cached_model_count == 0

    first = registry.load_model(
        model_id,
        config,
    )

    assert first is model

    assert registry.cached_model_count == 1

    loader.assert_called_once_with(
        str(directory / "best_model.zip"),
        device=registry.device,
    )

    assert len(created_environments) == 1

    created_environments[0].close.assert_called_once_with()

    contract.validate_model_dimensions(
        observation_shape=first.observation_space.shape,
        action_count=first.action_space.n,
    )

    second = registry.load_model(
        model_id,
        config,
    )

    assert second is first

    assert loader.call_count == 1

    assert registry.cached_model_count == 1

    assert len(created_environments) == 2

    created_environments[1].close.assert_called_once_with()

    # A cached model must not bypass metadata validation.
    for other_jobs, other_machines in REGISTRY_SCALES:
        if (other_jobs, other_machines) == (
            jobs,
            machines,
        ):
            continue

        incompatible_config = (
            create_scaled_registry_config(
                other_jobs,
                other_machines,
            )
        )

        with pytest.raises(
            ValueError,
            match=f"requires {jobs}x{machines}",
        ):
            registry.load_model(
                model_id,
                incompatible_config,
            )

        assert loader.call_count == 1

        assert len(created_environments) == 2

        assert registry.cached_model_count == 1

    registry.clear_cache()

    assert registry.cached_model_count == 0

    third = registry.load_model(
        model_id,
        config,
    )

    assert third is model

    assert loader.call_count == 2

    assert registry.cached_model_count == 1

    assert len(created_environments) == 3

    created_environments[2].close.assert_called_once_with()

    registry.clear_cache()

    assert registry.cached_model_count == 0


@pytest.mark.parametrize(
    "jobs,machines",
    REGISTRY_SCALES,
    ids=REGISTRY_SCALE_IDS,
)
@pytest.mark.parametrize(
    "mismatch_type",
    [
        "observation",
        "action",
    ],
)
def test_scaled_registry_space_mismatch_and_recovery(
    tmp_path,
    monkeypatch,
    jobs,
    machines,
    mismatch_type,
):
    """Reject invalid model spaces and recover safely."""

    registry, model_id, directory = (
        create_scaled_registry(
            tmp_path,
            jobs,
            machines,
        )
    )

    config = create_scaled_registry_config(
        jobs,
        machines,
    )

    contract = ScaleCompatibility(
        jobs,
        machines,
    )

    invalid_model = create_compatible_mock_model(
        jobs,
        machines,
    )

    valid_model = create_compatible_mock_model(
        jobs,
        machines,
    )

    if mismatch_type == "observation":
        invalid_model.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(
                contract.observation_size + 1,
            ),
            dtype=np.float32,
        )

        expected_error = "Model observation space"

        assert (
            invalid_model.action_space
            == valid_model.action_space
        )

        assert (
            invalid_model.observation_space
            != valid_model.observation_space
        )

    else:
        invalid_model.action_space = spaces.Discrete(
            contract.action_count + 1
        )

        expected_error = "Model action space"

        assert (
            invalid_model.observation_space
            == valid_model.observation_space
        )

        assert (
            invalid_model.action_space
            != valid_model.action_space
        )

    loader = Mock(
        side_effect=[
            invalid_model,
            valid_model,
        ]
    )

    monkeypatch.setattr(
        "bridge.model_registry.MaskablePPO.load",
        loader,
    )

    created_environments = []

    def tracked_environment_factory(*args, **kwargs):
        environment = FactorySchedulingEnv(
            *args,
            **kwargs,
        )

        environment.close = Mock(
            wraps=environment.close
        )

        created_environments.append(environment)

        return environment

    monkeypatch.setattr(
        "bridge.model_registry.FactorySchedulingEnv",
        tracked_environment_factory,
    )

    # Metadata is valid even though model spaces are invalid.
    registry.validate_scenario(
        model_id,
        config,
    )

    assert registry.cached_model_count == 0

    with pytest.raises(
        ValueError,
        match=expected_error,
    ):
        registry.load_model(
            model_id,
            config,
        )

    assert loader.call_count == 1

    assert registry.cached_model_count == 0

    assert len(created_environments) == 1

    created_environments[0].close.assert_called_once_with()

    # A valid model must load after the previous failure.
    recovered = registry.load_model(
        model_id,
        config,
    )

    assert recovered is valid_model

    assert recovered is not invalid_model

    assert loader.call_count == 2

    assert registry.cached_model_count == 1

    assert len(created_environments) == 2

    created_environments[1].close.assert_called_once_with()

    contract.validate_model_dimensions(
        observation_shape=(
            recovered.observation_space.shape
        ),
        action_count=recovered.action_space.n,
    )

    for loader_call in loader.call_args_list:
        assert loader_call.args == (
            str(directory / "best_model.zip"),
        )

        assert loader_call.kwargs == {
            "device": registry.device,
        }

    cached = registry.load_model(
        model_id,
        config,
    )

    assert cached is recovered

    assert loader.call_count == 2

    assert registry.cached_model_count == 1

    assert len(created_environments) == 3

    created_environments[2].close.assert_called_once_with()

    registry.clear_cache()

    assert registry.cached_model_count == 0