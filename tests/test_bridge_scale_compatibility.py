
"""Tests for the shared factory scale compatibility contract."""

import pytest

from bridge.scale_compatibility import ScaleCompatibility
from bridge.scenario_factory import create_scenario_config
from bridge.schemas import ScenarioSettings
from rl_env.factory_env import FactorySchedulingEnv

SCALES = [
    (10, 3, 109, 30),
    (25, 3, 244, 75),
    (50, 5, 581, 250),
    (100, 5, 1131, 500),
]


@pytest.mark.parametrize(
    "jobs,machines,observations,actions",
    SCALES,
)
def test_expected_dimensions(
    jobs,
    machines,
    observations,
    actions,
):
    contract = ScaleCompatibility(jobs, machines)

    assert contract.observation_size == observations
    assert contract.observation_shape == (observations,)
    assert contract.action_count == actions
    assert contract.action_mask_shape == (actions,)
    assert contract.scale_id == f"{jobs}x{machines}"


@pytest.mark.parametrize(
    "jobs,machines",
    [
        (0, 3),
        (-1, 3),
        (10, 0),
        (10, -1),
        (True, 3),
        (10, False),
        (10.5, 3),
        (10, 3.5),
        ("10", 3),
        (10, None),
    ],
)
def test_invalid_dimensions(jobs, machines):
    with pytest.raises(ValueError, match="positive integer"):
        ScaleCompatibility(jobs, machines)


@pytest.mark.parametrize(
    "jobs,machines,observations,actions",
    SCALES,
)
def test_accepts_compatible_model(
    jobs,
    machines,
    observations,
    actions,
):
    contract = ScaleCompatibility(jobs, machines)

    contract.validate_model_dimensions(
        observation_shape=(observations,),
        action_count=actions,
    )


@pytest.mark.parametrize(
    "jobs,machines,observations,actions",
    SCALES,
)
def test_rejects_observation_mismatch(
    jobs,
    machines,
    observations,
    actions,
):
    contract = ScaleCompatibility(jobs, machines)

    with pytest.raises(
        ValueError,
        match="Observation shape mismatch",
    ):
        contract.validate_model_dimensions(
            observation_shape=(observations + 1,),
            action_count=actions,
        )


@pytest.mark.parametrize(
    "jobs,machines,observations,actions",
    SCALES,
)
def test_rejects_action_mismatch(
    jobs,
    machines,
    observations,
    actions,
):
    contract = ScaleCompatibility(jobs, machines)

    with pytest.raises(
        ValueError,
        match="Action count mismatch",
    ):
        contract.validate_model_dimensions(
            observation_shape=(observations,),
            action_count=actions + 1,
        )


@pytest.mark.parametrize(
    "jobs,machines,observations,actions",
    SCALES,
)
def test_contract_matches_real_environment(
    jobs,
    machines,
    observations,
    actions,
):
    contract = ScaleCompatibility(jobs, machines)

    settings = ScenarioSettings(
        scenario_id=f"compatibility_{jobs}x{machines}",
        seed=42,
        job_count=jobs,
        machine_count=machines,
    )

    env = FactorySchedulingEnv(
        config=create_scenario_config(settings)
    )

    try:
        observation, _ = env.reset(seed=42)
        mask = env.action_masks()

        assert observation.shape == (observations,)
        assert env.action_space.n == actions

        assert observation.shape == contract.observation_shape
        assert mask.shape == contract.action_mask_shape
        assert env.observation_space.contains(observation)
        assert mask.any()

        contract.validate_model_dimensions(
            observation_shape=env.observation_space.shape,
            action_count=env.action_space.n,
        )

    finally:
        env.close()


def test_rejects_cross_scale_model():
    contract = ScaleCompatibility(100, 5)

    with pytest.raises(
        ValueError,
        match="Observation shape mismatch",
    ):
        contract.validate_model_dimensions(
            observation_shape=(581,),
            action_count=250,
        )


def test_contract_is_immutable():
    contract = ScaleCompatibility(50, 5)

    with pytest.raises(AttributeError):
        contract.job_count = 100

# ============================================================
# R07.2.6.6 - Cross-scale model compatibility
# ============================================================


@pytest.mark.parametrize(
    "model_scale",
    SCALES,
    ids=["10x3", "25x3", "50x5", "100x5"],
)
@pytest.mark.parametrize(
    "environment_scale",
    SCALES,
    ids=["10x3", "25x3", "50x5", "100x5"],
)
def test_full_cross_scale_compatibility_matrix(
    model_scale,
    environment_scale,
):
    """Validate every supported model/environment pair."""

    model_jobs, model_machines, observations, actions = (
        model_scale
    )

    env_jobs, env_machines, _, _ = environment_scale

    contract = ScaleCompatibility(
        env_jobs,
        env_machines,
    )

    compatible = (
        model_jobs == env_jobs
        and model_machines == env_machines
    )

    if compatible:
        contract.validate_model_dimensions(
            observation_shape=(observations,),
            action_count=actions,
        )
    else:
        with pytest.raises(
            ValueError,
            match="Observation shape mismatch",
        ):
            contract.validate_model_dimensions(
                observation_shape=(observations,),
                action_count=actions,
            )


@pytest.mark.parametrize(
    "model_scale,environment_scale",
    [
        ((10, 5), (25, 2)),
        ((25, 2), (10, 5)),
        ((10, 3), (15, 2)),
        ((15, 2), (10, 3)),
        ((50, 5), (25, 10)),
        ((25, 10), (50, 5)),
    ],
)
def test_rejects_same_action_count_collision(
    model_scale,
    environment_scale,
):
    """Reject different scales with equal action counts."""

    model = ScaleCompatibility(*model_scale)

    environment = ScaleCompatibility(
        *environment_scale
    )

    assert model_scale != environment_scale

    assert (
        model.action_count
        == environment.action_count
    )

    assert (
        model.observation_shape
        != environment.observation_shape
    )

    with pytest.raises(
        ValueError,
        match="Observation shape mismatch",
    ):
        environment.validate_model_dimensions(
            observation_shape=model.observation_shape,
            action_count=model.action_count,
        )


@pytest.mark.parametrize(
    "model_scale,environment_scale",
    [
        ((10, 3), (12, 2)),
        ((12, 2), (10, 3)),
        ((10, 4), (14, 2)),
        ((14, 2), (10, 4)),
    ],
)
def test_rejects_same_observation_shape_collision(
    model_scale,
    environment_scale,
):
    """Reject equal observation shapes with different actions."""

    model = ScaleCompatibility(*model_scale)

    environment = ScaleCompatibility(
        *environment_scale
    )

    assert model_scale != environment_scale

    assert (
        model.observation_shape
        == environment.observation_shape
    )

    assert (
        model.action_count
        != environment.action_count
    )

    with pytest.raises(
        ValueError,
        match="Action count mismatch",
    ):
        environment.validate_model_dimensions(
            observation_shape=model.observation_shape,
            action_count=model.action_count,
        )


@pytest.mark.parametrize(
    "jobs,machines,observations,actions",
    SCALES,
)
@pytest.mark.parametrize(
    "invalid_rank",
    ["scalar", "row", "column"],
)
def test_rejects_invalid_observation_rank(
    jobs,
    machines,
    observations,
    actions,
    invalid_rank,
):
    """Reject incompatible observation tensor ranks."""

    contract = ScaleCompatibility(
        jobs,
        machines,
    )

    invalid_shapes = {
        "scalar": (),
        "row": (1, observations),
        "column": (observations, 1),
    }

    invalid_shape = invalid_shapes[invalid_rank]

    assert invalid_shape != contract.observation_shape

    with pytest.raises(
        ValueError,
        match="Observation shape mismatch",
    ):
        contract.validate_model_dimensions(
            observation_shape=invalid_shape,
            action_count=actions,
        )