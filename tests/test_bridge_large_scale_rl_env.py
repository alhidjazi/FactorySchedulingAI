"""Large-scale RL environment compatibility tests."""

import numpy as np
import pytest
from gymnasium import spaces

from bridge.scale_compatibility import ScaleCompatibility
from bridge.scenario_factory import create_scenario_config
from bridge.schemas import (
    BreakdownConfig,
    ScenarioSettings,
    SetupConfig,
)
from factory_sim.enums import MachineStatus
from rl_env.factory_env import FactorySchedulingEnv

# ============================================================
# Test configuration
# ============================================================

SCALES = [
    (10, 3),
    (25, 3),
    (50, 5),
    (100, 5),
]

CONDITIONS = [
    "control",
    "breakdown",
    "uncertainty",
    "setup",
    "combined",
]

RELEASE_WINDOWS = {
    (10, 3): 20.0,
    (25, 3): 30.0,
    (50, 5): 60.0,
    (100, 5): 120.0,
}

EXPECTED_OBSERVATION_SIZES = {
    (10, 3): 109,
    (25, 3): 244,
    (50, 5): 581,
    (100, 5): 1131,
}

TEST_SEED = 42

MAX_STEPS = 10_000

OBSERVATION_RTOL = 1e-6
OBSERVATION_ATOL = 1e-7

STATUS_FEATURE_INDEX = {
    MachineStatus.IDLE: 0,
    MachineStatus.BUSY: 1,
    MachineStatus.DOWN: 2,
    MachineStatus.SETUP: 3,
}


# ============================================================
# Environment helpers
# ============================================================


def make_settings(
    jobs: int,
    machines: int,
    condition: str,
    seed: int = TEST_SEED,
) -> ScenarioSettings:
    """Create a deterministic large-scale test scenario."""

    if condition not in CONDITIONS:
        raise ValueError(
            f"Unsupported condition: {condition}"
        )

    breakdown = None
    setup = None
    uncertainty = 0.0

    if condition in ("breakdown", "combined"):
        breakdown = BreakdownConfig(
            machine_id="M1",
            breakdown_time=25.0,
            repair_time=5.0,
        )

    if condition in ("uncertainty", "combined"):
        uncertainty = 0.2

    if condition in ("setup", "combined"):
        setup = SetupConfig(
            family_count=3,
            time_scale=1.0,
        )

    return ScenarioSettings(
        scenario_id=(
            f"rl_integration_{jobs}x{machines}_{condition}"
        ),
        seed=seed,
        job_count=jobs,
        machine_count=machines,
        min_operations=2,
        max_operations=4,
        min_processing_time=3,
        max_processing_time=12,
        max_release_time=RELEASE_WINDOWS[
            (jobs, machines)
        ],
        due_date_factor=1.5,
        processing_time_uncertainty=uncertainty,
        breakdown=breakdown,
        setup=setup,
    )


def make_environment(
    jobs: int,
    machines: int,
    condition: str,
    seed: int = TEST_SEED,
) -> FactorySchedulingEnv:
    """Create an RL environment from bridge settings."""

    settings = make_settings(
        jobs,
        machines,
        condition,
        seed,
    )

    return FactorySchedulingEnv(
        config=create_scenario_config(settings)
    )


def split_observation(
    observation: np.ndarray,
    jobs: int,
    machines: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Split the flattened observation into semantic blocks."""

    job_feature_count = 6 + machines

    job_end = jobs * job_feature_count

    machine_end = job_end + machines * 6

    assert observation.shape == (
        machine_end + 1,
    )

    job_features = observation[
        :job_end
    ].reshape(
        jobs,
        job_feature_count,
    )

    machine_features = observation[
        job_end:machine_end
    ].reshape(
        machines,
        6,
    )

    global_time = float(
        observation[machine_end]
    )

    return (
        job_features,
        machine_features,
        global_time,
    )


def calculate_expected_time_scale(
    env: FactorySchedulingEnv,
) -> float:
    """Calculate the normalization horizon from scenario settings."""

    config = env.config

    serial_horizon = (
        config.max_release_time
        + config.job_count
        * config.max_operations
        * config.max_processing_time
    )

    due_date_horizon = (
        config.max_release_time
        + config.max_operations
        * config.max_processing_time
        * config.due_date_factor
    )

    return max(
        1.0,
        serial_horizon,
        due_date_horizon,
    )


def assert_observation_contract(
    env: FactorySchedulingEnv,
    observation: np.ndarray,
) -> None:
    """Verify the common observation-space contract."""

    contract = ScaleCompatibility(
        env.job_count,
        env.machine_count,
    )

    assert isinstance(
        observation,
        np.ndarray,
    )

    assert observation.dtype == np.float32

    assert (
        observation.shape
        == contract.observation_shape
    )

    assert observation.ndim == 1

    assert np.isfinite(observation).all()

    assert np.all(observation >= 0.0)
    assert np.all(observation <= 1.0)

    assert env.observation_space.contains(
        observation
    )


# ============================================================
# Observation structure and normalization
# ============================================================


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_scaled_observation_layout(
    jobs,
    machines,
    condition,
):
    """Verify observation shape, dtype, bounds and layout."""

    env = make_environment(
        jobs,
        machines,
        condition,
    )

    try:
        observation, info = env.reset(
            seed=TEST_SEED
        )

        assert isinstance(
            env.observation_space,
            spaces.Box,
        )

        expected_size = EXPECTED_OBSERVATION_SIZES[
            (jobs, machines)
        ]

        assert env.observation_space.shape == (
            expected_size,
        )

        assert env.observation_space.dtype == (
            np.float32
        )

        assert np.all(
            env.observation_space.low == 0.0
        )

        assert np.all(
            env.observation_space.high == 1.0
        )

        assert_observation_contract(
            env,
            observation,
        )

        job_features, machine_features, global_time = (
            split_observation(
                observation,
                jobs,
                machines,
            )
        )

        assert job_features.shape == (
            jobs,
            6 + machines,
        )

        assert machine_features.shape == (
            machines,
            6,
        )

        assert (
            job_features.size
            + machine_features.size
            + 1
            == expected_size
        )

        assert 0.0 <= global_time <= 1.0

        assert env.job_ids == [
            f"J{i + 1}"
            for i in range(jobs)
        ]

        assert env.machine_ids == [
            f"M{i + 1}"
            for i in range(machines)
        ]

        assert info["scenario_seed"] == TEST_SEED

        assert info["current_time"] == (
            env.engine.current_time
        )

    finally:
        env.close()


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_scaled_job_feature_semantics(
    jobs,
    machines,
    condition,
):
    """Verify the meaning and ordering of job features."""

    env = make_environment(
        jobs,
        machines,
        condition,
    )

    try:
        observation, _ = env.reset(
            seed=TEST_SEED
        )

        assert_observation_contract(
            env,
            observation,
        )

        job_features, _, _ = split_observation(
            observation,
            jobs,
            machines,
        )

        current_time = env.engine.current_time

        time_scale = calculate_expected_time_scale(
            env
        )

        for index, job_id in enumerate(
            env.job_ids
        ):
            job = env.engine.factory.get_job(
                job_id
            )

            features = job_features[index]

            assert features[0] == float(
                current_time >= job.release_time
            )

            assert features[1] == float(
                job.is_completed
            )

            assert features[2] == float(
                job_id in env._active_jobs
            )

            assert features[3] == pytest.approx(
                job.current_operation_index
                / len(job.operations),
                rel=OBSERVATION_RTOL,
                abs=OBSERVATION_ATOL,
            )

            expected_remaining_release = max(
                0.0,
                job.release_time - current_time,
            )

            assert features[4] == pytest.approx(
                expected_remaining_release
                / time_scale,
                rel=OBSERVATION_RTOL,
                abs=OBSERVATION_ATOL,
            )

            assert features[5] == pytest.approx(
                job.due_date / time_scale,
                rel=OBSERVATION_RTOL,
                abs=OBSERVATION_ATOL,
            )

            operation = job.current_operation

            for machine_index, machine_id in enumerate(
                env.machine_ids
            ):
                expected_processing_time = 0.0

                if (
                    operation is not None
                    and machine_id
                    in operation.eligible_machines
                ):
                    expected_processing_time = (
                        operation.get_processing_time(
                            machine_id
                        )
                        / env.config.max_processing_time
                    )

                assert features[
                    6 + machine_index
                ] == pytest.approx(
                    expected_processing_time,
                    rel=OBSERVATION_RTOL,
                    abs=OBSERVATION_ATOL,
                )

            # No operation has been assigned at reset.
            assert features[1] == 0.0
            assert features[2] == 0.0
            assert features[3] == 0.0

        assert np.any(
            job_features[:, 0] == 1.0
        )

    finally:
        env.close()


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_scaled_machine_feature_semantics(
    jobs,
    machines,
    condition,
):
    """Verify machine status and normalized resource features."""

    env = make_environment(
        jobs,
        machines,
        condition,
    )

    try:
        observation, _ = env.reset(
            seed=TEST_SEED
        )

        assert_observation_contract(
            env,
            observation,
        )

        _, machine_features, _ = split_observation(
            observation,
            jobs,
            machines,
        )

        time_scale = calculate_expected_time_scale(
            env
        )

        for index, machine_id in enumerate(
            env.machine_ids
        ):
            machine = env.engine.factory.get_machine(
                machine_id
            )

            features = machine_features[index]

            expected_status = np.zeros(
                4,
                dtype=np.float32,
            )

            expected_status[
                STATUS_FEATURE_INDEX[machine.status]
            ] = 1.0

            np.testing.assert_array_equal(
                features[:4],
                expected_status,
            )

            assert np.all(
                np.isin(
                    features[:4],
                    [0.0, 1.0],
                )
            )

            assert features[:4].sum() == 1.0

            expected_busy_time = min(
                1.0,
                machine.total_busy_time
                / time_scale,
            )

            assert features[4] == pytest.approx(
                expected_busy_time,
                rel=OBSERVATION_RTOL,
                abs=OBSERVATION_ATOL,
            )

            expected_job_index = 0.0

            if machine.current_job_id in env.job_ids:
                expected_job_index = (
                    env.job_ids.index(
                        machine.current_job_id
                    )
                    / max(1, jobs - 1)
                )

            assert features[5] == pytest.approx(
                expected_job_index,
                rel=OBSERVATION_RTOL,
                abs=OBSERVATION_ATOL,
            )

            assert features[4] == 0.0
            assert features[5] == 0.0

    finally:
        env.close()


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_scaled_time_normalization(
    jobs,
    machines,
    condition,
):
    """Verify the normalization horizon and global time feature."""

    env = make_environment(
        jobs,
        machines,
        condition,
    )

    try:
        observation, info = env.reset(
            seed=TEST_SEED
        )

        expected_time_scale = (
            calculate_expected_time_scale(env)
        )

        assert env.time_scale == pytest.approx(
            expected_time_scale
        )

        assert env.time_scale >= 1.0

        assert env.max_processing_time == (
            env.config.max_processing_time
        )

        job_features, _, global_time = (
            split_observation(
                observation,
                jobs,
                machines,
            )
        )

        expected_global_time = min(
            1.0,
            info["current_time"]
            / expected_time_scale,
        )

        assert global_time == pytest.approx(
            expected_global_time,
            rel=OBSERVATION_RTOL,
            abs=OBSERVATION_ATOL,
        )

        assert np.all(
            job_features[:, 4] >= 0.0
        )

        assert np.all(
            job_features[:, 4] <= 1.0
        )

        assert np.all(
            job_features[:, 5] > 0.0
        )

        assert np.all(
            job_features[:, 5] <= 1.0
        )

        # Released jobs must have no remaining release delay.
        released = job_features[:, 0] == 1.0

        assert np.all(
            job_features[released, 4] == 0.0
        )

        assert_observation_contract(
            env,
            observation,
        )

    finally:
        env.close()


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_scaled_deterministic_observation_reset(
    jobs,
    machines,
    condition,
):
    """Verify deterministic and independent reset observations."""

    first = make_environment(
        jobs,
        machines,
        condition,
    )

    second = make_environment(
        jobs,
        machines,
        condition,
    )

    try:
        first_observation, first_info = first.reset(
            seed=TEST_SEED
        )

        second_observation, second_info = second.reset(
            seed=TEST_SEED
        )

        first_snapshot = first_observation.copy()

        np.testing.assert_array_equal(
            first_observation,
            second_observation,
        )

        np.testing.assert_array_equal(
            first_info["action_mask"],
            second_info["action_mask"],
        )

        assert (
            first_info["current_time"]
            == second_info["current_time"]
        )

        assert first.engine is not second.engine

        assert (
            first.engine.factory
            is not second.engine.factory
        )

        assert not np.shares_memory(
            first_observation,
            second_observation,
        )

        # Advance the first environment before resetting it.
        valid_actions = np.flatnonzero(
            first.action_masks()
        )

        assert valid_actions.size > 0

        observation, _, terminated, truncated, _ = (
            first.step(
                int(valid_actions[0])
            )
        )

        assert not terminated
        assert not truncated

        assert_observation_contract(
            first,
            observation,
        )

        # Previously returned observations must remain unchanged.
        np.testing.assert_array_equal(
            first_observation,
            first_snapshot,
        )

        reset_observation, reset_info = first.reset(
            seed=TEST_SEED
        )

        np.testing.assert_array_equal(
            reset_observation,
            first_snapshot,
        )

        np.testing.assert_array_equal(
            reset_info["action_mask"],
            first_info["action_mask"],
        )

        assert reset_info["current_time"] == (
            first_info["current_time"]
        )

        assert reset_info["scenario_seed"] == (
            TEST_SEED
        )

        assert not np.shares_memory(
            reset_observation,
            first_observation,
        )

        assert not first._active_jobs
        assert not first._active_machines
        assert not first._active_processes
        assert not first._job_machine

        assert not first._episode_done
        assert not first._deadlocked

        assert_observation_contract(
            first,
            reset_observation,
        )

    finally:
        first.close()
        second.close()


@pytest.mark.parametrize("jobs,machines", SCALES)
def test_scaled_nominal_processing_time_preservation(
    jobs,
    machines,
):
    """Verify that uncertainty preserves nominal observations."""

    control = make_environment(
        jobs,
        machines,
        "control",
    )

    uncertain = make_environment(
        jobs,
        machines,
        "uncertainty",
    )

    try:
        control_observation, control_info = (
            control.reset(seed=TEST_SEED)
        )

        uncertain_observation, uncertain_info = (
            uncertain.reset(seed=TEST_SEED)
        )

        assert_observation_contract(
            control,
            control_observation,
        )

        assert_observation_contract(
            uncertain,
            uncertain_observation,
        )

        assert (
            control_info["current_time"]
            == uncertain_info["current_time"]
        )

        np.testing.assert_array_equal(
            control_observation,
            uncertain_observation,
        )

        np.testing.assert_array_equal(
            control_info["action_mask"],
            uncertain_info["action_mask"],
        )

        realized_difference_found = False

        for job_id in control.job_ids:
            control_job = control.engine.factory.get_job(
                job_id
            )

            uncertain_job = (
                uncertain.engine.factory.get_job(
                    job_id
                )
            )

            assert (
                control_job.release_time
                == uncertain_job.release_time
            )

            assert (
                control_job.due_date
                == uncertain_job.due_date
            )

            for control_operation, uncertain_operation in zip(
                control_job.operations,
                uncertain_job.operations,
                strict=True,
            ):
                assert (
                    control_operation.operation_id
                    == uncertain_operation.operation_id
                )

                assert set(
                    control_operation.eligible_machines
                ) == set(
                    uncertain_operation.eligible_machines
                )

                for machine_id in (
                    control_operation.eligible_machines
                ):
                    nominal_time = (
                        control_operation.get_processing_time(
                            machine_id
                        )
                    )

                    assert nominal_time == (
                        uncertain_operation.get_processing_time(
                            machine_id
                        )
                    )

                    control_realized = (
                        control.engine.get_realized_processing_time(
                            control_operation,
                            machine_id,
                        )
                    )

                    uncertain_realized = (
                        uncertain.engine.get_realized_processing_time(
                            uncertain_operation,
                            machine_id,
                        )
                    )

                    assert control_realized == (
                        nominal_time
                    )

                    assert uncertain_realized > 0.0

                    assert (
                        nominal_time * 0.8 - OBSERVATION_ATOL
                        <= uncertain_realized
                        <= nominal_time * 1.2 + OBSERVATION_ATOL
                    )

                    if not np.isclose(
                        control_realized,
                        uncertain_realized,
                    ):
                        realized_difference_found = True

        assert realized_difference_found

    finally:
        control.close()
        uncertain.close()

# ============================================================
# Action encoding and decoding
# ============================================================


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_scaled_discrete_action_space(
    jobs,
    machines,
    condition,
):
    """Verify the discrete action-space contract."""

    env = make_environment(
        jobs,
        machines,
        condition,
    )

    try:
        contract = ScaleCompatibility(
            jobs,
            machines,
        )

        assert isinstance(
            env.action_space,
            spaces.Discrete,
        )

        assert env.action_space.n == jobs * machines
        assert env.action_space.n == contract.action_count

        assert env.action_space.start == 0
        assert env.action_space.shape == ()

        assert np.issubdtype(
            env.action_space.dtype,
            np.integer,
        )

        observation, info = env.reset(
            seed=TEST_SEED
        )

        assert_observation_contract(
            env,
            observation,
        )

        assert env.action_space.n == jobs * machines

        mask = env.action_masks()

        assert mask.shape == (
            contract.action_count,
        )

        assert mask.dtype == np.bool_

        np.testing.assert_array_equal(
            mask,
            info["action_mask"],
        )

        assert mask.any()

        assert env.action_space.contains(0)

        assert env.action_space.contains(
            jobs * machines - 1
        )

        assert not env.action_space.contains(-1)

        assert not env.action_space.contains(
            jobs * machines
        )

    finally:
        env.close()


@pytest.mark.parametrize("jobs,machines", SCALES)
def test_scaled_exhaustive_action_encoding_decoding(
    jobs,
    machines,
):
    """Verify the complete job-machine index mapping."""

    env = make_environment(
        jobs,
        machines,
        "control",
    )

    try:
        env.reset(seed=TEST_SEED)

        encoded_actions = set()
        decoded_assignments = set()

        for job_index, job_id in enumerate(
            env.job_ids
        ):
            for machine_index, machine_id in enumerate(
                env.machine_ids
            ):
                action = (
                    job_index * machines
                    + machine_index
                )

                assert env.action_space.contains(
                    action
                )

                assert action not in encoded_actions

                encoded_actions.add(action)

                decoded_job, decoded_machine = divmod(
                    action,
                    machines,
                )

                assert decoded_job == job_index
                assert decoded_machine == machine_index

                assert env.job_ids[
                    decoded_job
                ] == job_id

                assert env.machine_ids[
                    decoded_machine
                ] == machine_id

                assignment = (
                    job_id,
                    machine_id,
                )

                assert assignment not in (
                    decoded_assignments
                )

                decoded_assignments.add(
                    assignment
                )

        assert len(encoded_actions) == (
            jobs * machines
        )

        assert encoded_actions == set(
            range(jobs * machines)
        )

        expected_assignments = {
            (job_id, machine_id)
            for job_id in env.job_ids
            for machine_id in env.machine_ids
        }

        assert decoded_assignments == (
            expected_assignments
        )

        # Verify the reverse mapping for every action.
        for action in range(
            env.action_space.n
        ):
            job_index, machine_index = divmod(
                action,
                machines,
            )

            assert 0 <= job_index < jobs
            assert 0 <= machine_index < machines

            reconstructed_action = (
                job_index * machines
                + machine_index
            )

            assert reconstructed_action == action

    finally:
        env.close()


@pytest.mark.parametrize("jobs,machines", SCALES)
def test_scaled_action_boundary_validation(
    jobs,
    machines,
):
    """Verify first, last and job-transition boundaries."""

    env = make_environment(
        jobs,
        machines,
        "control",
    )

    try:
        observation, _ = env.reset(
            seed=TEST_SEED
        )

        action_count = jobs * machines

        assert divmod(0, machines) == (0, 0)

        assert divmod(
            machines - 1,
            machines,
        ) == (0, machines - 1)

        assert divmod(
            machines,
            machines,
        ) == (1, 0)

        assert divmod(
            action_count - 1,
            machines,
        ) == (jobs - 1, machines - 1)

        # Verify every boundary between consecutive jobs.
        for job_index in range(1, jobs):
            first_action = job_index * machines
            previous_action = first_action - 1

            assert divmod(
                previous_action,
                machines,
            ) == (
                job_index - 1,
                machines - 1,
            )

            assert divmod(
                first_action,
                machines,
            ) == (
                job_index,
                0,
            )

        original_time = env.engine.current_time
        original_events = list(env.engine.event_log)
        original_mask = env.action_masks().copy()

        for invalid_action in (
            -1,
            action_count,
            action_count + 1,
        ):
            assert not env.action_space.contains(
                invalid_action
            )

            with pytest.raises(
                ValueError,
                match="outside the action space",
            ):
                env.step(invalid_action)

            assert env.engine.current_time == (
                original_time
            )

            assert env.engine.event_log == (
                original_events
            )

            np.testing.assert_array_equal(
                env.action_masks(),
                original_mask,
            )

            np.testing.assert_array_equal(
                env._get_observation(),
                observation,
            )

    finally:
        env.close()


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_scaled_action_mapping_mask_alignment(
    jobs,
    machines,
    condition,
):
    """Verify that mask positions match job-machine pairs."""

    env = make_environment(
        jobs,
        machines,
        condition,
    )

    try:
        _, info = env.reset(
            seed=TEST_SEED
        )

        mask = env.action_masks()

        matrix = mask.reshape(
            jobs,
            machines,
        )

        assert matrix.shape == (
            jobs,
            machines,
        )

        current_time = env.engine.current_time

        expected_assignments = set()

        for job_id in env.job_ids:
            job = env.engine.factory.get_job(
                job_id
            )

            if job.is_completed:
                continue

            if current_time < job.release_time:
                continue

            if job_id in env._active_jobs:
                continue

            operation = job.current_operation

            if operation is None:
                continue

            for machine_id in env.machine_ids:
                machine = (
                    env.engine.factory.get_machine(
                        machine_id
                    )
                )

                if not machine.is_available:
                    continue

                if machine_id in env._active_machines:
                    continue

                if machine_id not in (
                    operation.eligible_machines
                ):
                    continue

                expected_assignments.add(
                    (job_id, machine_id)
                )

        actual_assignments = set()

        for action in np.flatnonzero(mask):
            job_index, machine_index = divmod(
                int(action),
                machines,
            )

            assert matrix[
                job_index,
                machine_index,
            ]

            actual_assignments.add(
                (
                    env.job_ids[job_index],
                    env.machine_ids[machine_index],
                )
            )

        assert actual_assignments == (
            expected_assignments
        )

        assert int(mask.sum()) == len(
            expected_assignments
        )

        assert actual_assignments

        np.testing.assert_array_equal(
            mask,
            info["action_mask"],
        )

    finally:
        env.close()


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_scaled_real_action_dispatch(
    jobs,
    machines,
    condition,
    monkeypatch,
):
    """Verify that real actions dispatch the expected assignment."""

    env = make_environment(
        jobs,
        machines,
        condition,
    )

    try:
        observation, _ = env.reset(
            seed=TEST_SEED
        )

        expected_operation_count = sum(
            len(job.operations)
            for job in env.engine.factory.jobs.values()
        )

        dispatches = []

        original_schedule_operation = (
            env.engine.schedule_operation
        )

        def record_schedule_operation(
            job_id,
            machine_id,
        ):
            job = env.engine.factory.get_job(
                job_id
            )

            operation = job.current_operation

            assert operation is not None

            dispatches.append(
                (
                    job_id,
                    operation.operation_id,
                    machine_id,
                )
            )

            return original_schedule_operation(
                job_id,
                machine_id,
            )

        monkeypatch.setattr(
            env.engine,
            "schedule_operation",
            record_schedule_operation,
        )

        terminated = False
        truncated = False

        previous_time = env.engine.current_time

        for step_index in range(
            expected_operation_count
        ):
            mask = env.action_masks()

            valid_actions = np.flatnonzero(mask)

            assert valid_actions.size > 0

            # Alternate between the first and last valid
            # action to exercise different index positions.
            if step_index % 2 == 0:
                action = valid_actions[0]
            else:
                action = valid_actions[-1]

            assert isinstance(
                action,
                np.integer,
            )

            assert env.action_space.contains(action)

            assert mask[action]

            job_index, machine_index = divmod(
                int(action),
                machines,
            )

            expected_job_id = (
                env.job_ids[job_index]
            )

            expected_machine_id = (
                env.machine_ids[machine_index]
            )

            job = env.engine.factory.get_job(
                expected_job_id
            )

            operation = job.current_operation

            assert operation is not None

            expected_dispatch = (
                expected_job_id,
                operation.operation_id,
                expected_machine_id,
            )

            dispatch_count_before = len(
                dispatches
            )

            (
                observation,
                reward,
                terminated,
                truncated,
                info,
            ) = env.step(action)

            assert len(dispatches) == (
                dispatch_count_before + 1
            )

            assert dispatches[-1] == (
                expected_dispatch
            )

            assert not truncated

            assert not info.get(
                "invalid_action",
                False,
            )

            assert np.isfinite(reward)

            assert info["current_time"] >= (
                previous_time
            )

            previous_time = info["current_time"]

            assert_observation_contract(
                env,
                observation,
            )

            np.testing.assert_array_equal(
                info["action_mask"],
                env.action_masks(),
            )

            if terminated:
                break

        assert terminated
        assert not truncated

        assert len(dispatches) == (
            expected_operation_count
        )

        dispatched_operations = {
            (job_id, operation_id)
            for job_id, operation_id, _ in dispatches
        }

        expected_operations = {
            (job.job_id, operation.operation_id)
            for job in env.engine.factory.jobs.values()
            for operation in job.operations
        }

        assert dispatched_operations == (
            expected_operations
        )

        assert len(dispatched_operations) == (
            expected_operation_count
        )

        completed_assignments = [
            (
                event["job_id"],
                event["operation_id"],
                event["machine_id"],
            )
            for event in env.engine.event_log
            if event["event"] == "operation_completed"
        ]

        assert len(completed_assignments) == (
            expected_operation_count
        )

        assert set(completed_assignments) == set(
            dispatches
        )

        assert all(
            job.is_completed
            for job in env.engine.factory.jobs.values()
        )

        assert not env.action_masks().any()

        assert "metrics" in info

    finally:
        env.close()

# ============================================================
# Action mask validity
# ============================================================


def reconstruct_expected_action_mask(
    env: FactorySchedulingEnv,
) -> np.ndarray:
    """Reconstruct the expected mask from scheduling constraints."""

    expected = np.zeros(
        env.job_count * env.machine_count,
        dtype=np.bool_,
    )

    current_time = env.engine.current_time

    for job_index, job_id in enumerate(env.job_ids):
        job = env.engine.factory.get_job(job_id)

        operation = job.current_operation

        for machine_index, machine_id in enumerate(
            env.machine_ids
        ):
            machine = env.engine.factory.get_machine(
                machine_id
            )

            action = (
                job_index * env.machine_count
                + machine_index
            )

            expected[action] = (
                not job.is_completed
                and current_time >= job.release_time
                and job_id not in env._active_jobs
                and operation is not None
                and machine.is_available
                and machine_id not in env._active_machines
                and machine_id in operation.eligible_machines
            )

    return expected


def assert_action_mask_contract(
    env: FactorySchedulingEnv,
    mask: np.ndarray,
) -> None:
    """Validate mask structure and scheduling semantics."""

    contract = ScaleCompatibility(
        env.job_count,
        env.machine_count,
    )

    assert isinstance(mask, np.ndarray)
    assert mask.dtype == np.bool_
    assert mask.ndim == 1

    assert mask.shape == contract.action_mask_shape

    expected = reconstruct_expected_action_mask(env)

    np.testing.assert_array_equal(
        mask,
        expected,
    )

    assert int(mask.sum()) == len(
        np.flatnonzero(mask)
    )

    assert int(mask.sum()) <= contract.action_count


def select_mask_test_action(
    mask: np.ndarray,
    step_index: int,
) -> int:
    """Select a deterministic valid action."""

    valid_actions = np.flatnonzero(mask)

    assert valid_actions.size > 0

    position = (
        step_index * 7
        + 3
    ) % valid_actions.size

    return int(valid_actions[position])


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_scaled_independent_mask_reconstruction(
    jobs,
    machines,
    condition,
):
    """Verify every action against scheduling constraints."""

    env = make_environment(
        jobs,
        machines,
        condition,
    )

    try:
        observation, info = env.reset(
            seed=TEST_SEED
        )

        mask = env.action_masks()

        assert_action_mask_contract(
            env,
            mask,
        )

        assert_observation_contract(
            env,
            observation,
        )

        np.testing.assert_array_equal(
            mask,
            info["action_mask"],
        )

        assert mask.any()

        matrix = mask.reshape(
            jobs,
            machines,
        )

        current_time = env.engine.current_time

        released_jobs = 0
        unreleased_jobs = 0

        for job_index, job_id in enumerate(
            env.job_ids
        ):
            job = env.engine.factory.get_job(job_id)

            if job.release_time > current_time:
                unreleased_jobs += 1

                assert not matrix[job_index].any()

            else:
                released_jobs += 1

        assert released_jobs > 0

        assert (
            released_jobs + unreleased_jobs
            == jobs
        )

        for machine_index, machine_id in enumerate(
            env.machine_ids
        ):
            machine = env.engine.factory.get_machine(
                machine_id
            )

            if not machine.is_available:
                assert not matrix[
                    :, machine_index
                ].any()

    finally:
        env.close()


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_scaled_full_episode_mask_consistency(
    jobs,
    machines,
    condition,
):
    """Validate action masks throughout a complete episode."""

    env = make_environment(
        jobs,
        machines,
        condition,
    )

    try:
        observation, info = env.reset(
            seed=TEST_SEED
        )

        expected_operations = sum(
            len(job.operations)
            for job in env.engine.factory.jobs.values()
        )

        terminated = False
        truncated = False

        previous_time = env.engine.current_time

        step_count = 0
        mask_changes = 0

        completed_job_seen = False

        for step_index in range(expected_operations):
            mask = env.action_masks()

            assert_action_mask_contract(
                env,
                mask,
            )

            np.testing.assert_array_equal(
                mask,
                info["action_mask"],
            )

            assert mask.any()

            matrix = mask.reshape(
                jobs,
                machines,
            )

            for job_index, job_id in enumerate(
                env.job_ids
            ):
                job = env.engine.factory.get_job(
                    job_id
                )

                if job.is_completed:
                    completed_job_seen = True

                    assert not matrix[
                        job_index
                    ].any()

                if job_id in env._active_jobs:
                    assert not matrix[
                        job_index
                    ].any()

                if (
                    job.release_time
                    > env.engine.current_time
                ):
                    assert not matrix[
                        job_index
                    ].any()

            for machine_index, machine_id in enumerate(
                env.machine_ids
            ):
                machine = (
                    env.engine.factory.get_machine(
                        machine_id
                    )
                )

                if (
                    not machine.is_available
                    or machine_id in env._active_machines
                ):
                    assert not matrix[
                        :, machine_index
                    ].any()

            action = select_mask_test_action(
                mask,
                step_index,
            )

            assert mask[action]

            previous_mask = mask.copy()

            (
                observation,
                reward,
                terminated,
                truncated,
                info,
            ) = env.step(action)

            step_count += 1

            assert not truncated

            assert not info.get(
                "invalid_action",
                False,
            )

            assert np.isfinite(reward)

            assert info["current_time"] >= previous_time

            previous_time = info["current_time"]

            assert_observation_contract(
                env,
                observation,
            )

            next_mask = env.action_masks()

            assert_action_mask_contract(
                env,
                next_mask,
            )

            np.testing.assert_array_equal(
                next_mask,
                info["action_mask"],
            )

            if not np.array_equal(
                previous_mask,
                next_mask,
            ):
                mask_changes += 1

            if terminated:
                assert not next_mask.any()
                break

            assert next_mask.any()

        assert terminated
        assert not truncated

        assert step_count == expected_operations

        assert mask_changes > 0
        assert completed_job_seen

        assert all(
            job.is_completed
            for job in env.engine.factory.jobs.values()
        )

        final_mask = env.action_masks()

        assert_action_mask_contract(
            env,
            final_mask,
        )

        assert not final_mask.any()

        assert not info["action_mask"].any()

        assert "metrics" in info

    finally:
        env.close()


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_scaled_mask_snapshot_independence(
    jobs,
    machines,
    condition,
):
    """Verify that returned masks are independent snapshots."""

    env = make_environment(
        jobs,
        machines,
        condition,
    )

    try:
        _, reset_info = env.reset(
            seed=TEST_SEED
        )

        first_mask = env.action_masks()
        second_mask = env.action_masks()

        original_mask = first_mask.copy()

        original_info_mask = (
            reset_info["action_mask"].copy()
        )

        np.testing.assert_array_equal(
            first_mask,
            second_mask,
        )

        assert not np.shares_memory(
            first_mask,
            second_mask,
        )

        assert not np.shares_memory(
            first_mask,
            reset_info["action_mask"],
        )

        # Mutating a returned mask must not modify
        # the environment's internal scheduling state.
        first_mask[:] = ~first_mask

        np.testing.assert_array_equal(
            env.action_masks(),
            original_mask,
        )

        np.testing.assert_array_equal(
            second_mask,
            original_mask,
        )

        np.testing.assert_array_equal(
            reset_info["action_mask"],
            original_info_mask,
        )

        action = select_mask_test_action(
            second_mask,
            0,
        )

        (
            observation,
            _,
            terminated,
            truncated,
            step_info,
        ) = env.step(action)

        assert not terminated
        assert not truncated

        assert_observation_contract(
            env,
            observation,
        )

        current_mask = env.action_masks()

        assert_action_mask_contract(
            env,
            current_mask,
        )

        np.testing.assert_array_equal(
            second_mask,
            original_mask,
        )

        np.testing.assert_array_equal(
            reset_info["action_mask"],
            original_info_mask,
        )

        assert not np.shares_memory(
            current_mask,
            second_mask,
        )

        assert not np.shares_memory(
            step_info["action_mask"],
            reset_info["action_mask"],
        )

        current_snapshot = current_mask.copy()

        step_info["action_mask"][:] = False

        np.testing.assert_array_equal(
            env.action_masks(),
            current_snapshot,
        )

        # Reset must restore the original mask.
        _, new_info = env.reset(
            seed=TEST_SEED
        )

        np.testing.assert_array_equal(
            env.action_masks(),
            original_mask,
        )

        np.testing.assert_array_equal(
            new_info["action_mask"],
            original_mask,
        )

        assert not np.shares_memory(
            new_info["action_mask"],
            reset_info["action_mask"],
        )

    finally:
        env.close()


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_scaled_deterministic_mask_trajectory(
    jobs,
    machines,
    condition,
):
    """Compare complete mask trajectories across environments."""

    first = make_environment(
        jobs,
        machines,
        condition,
    )

    second = make_environment(
        jobs,
        machines,
        condition,
    )

    try:
        first_obs, first_info = first.reset(
            seed=TEST_SEED
        )

        second_obs, second_info = second.reset(
            seed=TEST_SEED
        )

        assert first.engine is not second.engine

        np.testing.assert_array_equal(
            first_obs,
            second_obs,
        )

        expected_operations = sum(
            len(job.operations)
            for job in first.engine.factory.jobs.values()
        )

        first_terminated = False
        second_terminated = False

        step_count = 0

        for step_index in range(expected_operations):
            first_mask = first.action_masks()
            second_mask = second.action_masks()

            assert_action_mask_contract(
                first,
                first_mask,
            )

            assert_action_mask_contract(
                second,
                second_mask,
            )

            np.testing.assert_array_equal(
                first_mask,
                second_mask,
            )

            assert not np.shares_memory(
                first_mask,
                second_mask,
            )

            assert first_mask.any()

            action = select_mask_test_action(
                first_mask,
                step_index,
            )

            assert first_mask[action]
            assert second_mask[action]

            second_time_before = (
                second.engine.current_time
            )

            (
                first_obs,
                first_reward,
                first_terminated,
                first_truncated,
                first_info,
            ) = first.step(action)

            # Advancing the first environment must not
            # modify the second environment.
            assert second.engine.current_time == (
                second_time_before
            )

            np.testing.assert_array_equal(
                second.action_masks(),
                second_mask,
            )

            (
                second_obs,
                second_reward,
                second_terminated,
                second_truncated,
                second_info,
            ) = second.step(action)

            step_count += 1

            assert not first_truncated
            assert not second_truncated

            assert (
                first_terminated
                == second_terminated
            )

            assert first_reward == second_reward

            assert first_info["current_time"] == (
                second_info["current_time"]
            )

            np.testing.assert_array_equal(
                first_obs,
                second_obs,
            )

            np.testing.assert_array_equal(
                first_info["action_mask"],
                second_info["action_mask"],
            )

            np.testing.assert_array_equal(
                first.action_masks(),
                second.action_masks(),
            )

            if first_terminated:
                break

        assert first_terminated
        assert second_terminated

        assert step_count == expected_operations

        assert not first.action_masks().any()
        assert not second.action_masks().any()

        assert first_info["metrics"] == (
            second_info["metrics"]
        )

        assert first.engine.event_log == (
            second.engine.event_log
        )

    finally:
        first.close()
        second.close()


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_scaled_masked_action_rejection(
    jobs,
    machines,
    condition,
    monkeypatch,
):
    """Verify that masked actions cannot dispatch operations."""

    env = make_environment(
        jobs,
        machines,
        condition,
    )

    try:
        observation, _ = env.reset(
            seed=TEST_SEED
        )

        original_mask = env.action_masks().copy()

        invalid_actions = np.flatnonzero(
            ~original_mask
        )

        assert invalid_actions.size > 0

        original_time = env.engine.current_time

        original_events = [
            dict(event)
            for event in env.engine.event_log
        ]

        original_active_jobs = set(
            env._active_jobs
        )

        original_active_machines = set(
            env._active_machines
        )

        original_active_processes = dict(
            env._active_processes
        )

        original_job_machine = dict(
            env._job_machine
        )

        original_schedule_operation = (
            env.engine.schedule_operation
        )

        dispatches = []

        def record_schedule_operation(
            job_id,
            machine_id,
        ):
            dispatches.append(
                (job_id, machine_id)
            )

            return original_schedule_operation(
                job_id,
                machine_id,
            )

        monkeypatch.setattr(
            env.engine,
            "schedule_operation",
            record_schedule_operation,
        )

        # Test every action masked at the initial state.
        for invalid_action in invalid_actions:
            action = int(invalid_action)

            assert env.action_space.contains(
                action
            )

            assert not original_mask[action]

            (
                next_observation,
                reward,
                terminated,
                truncated,
                info,
            ) = env.step(action)

            assert info.get(
                "invalid_action",
                False,
            )

            assert np.isfinite(reward)
            assert reward < 0.0

            assert not terminated
            assert not truncated

            assert not dispatches

            assert env.engine.current_time == (
                original_time
            )

            assert env.engine.event_log == (
                original_events
            )

            assert env._active_jobs == (
                original_active_jobs
            )

            assert env._active_machines == (
                original_active_machines
            )

            assert env._active_processes == (
                original_active_processes
            )

            assert env._job_machine == (
                original_job_machine
            )

            np.testing.assert_array_equal(
                next_observation,
                observation,
            )

            np.testing.assert_array_equal(
                env.action_masks(),
                original_mask,
            )

            np.testing.assert_array_equal(
                info["action_mask"],
                original_mask,
            )

        # A valid action must still work after all
        # rejected actions.
        valid_action = select_mask_test_action(
            original_mask,
            0,
        )

        (
            next_observation,
            reward,
            terminated,
            truncated,
            info,
        ) = env.step(valid_action)

        assert len(dispatches) == 1

        assert not info.get(
            "invalid_action",
            False,
        )

        assert not terminated
        assert not truncated

        assert np.isfinite(reward)

        assert_observation_contract(
            env,
            next_observation,
        )

        assert_action_mask_contract(
            env,
            env.action_masks(),
        )

    finally:
        env.close()

# ============================================================
# Dynamic state transition validation
# ============================================================


def assert_dynamic_resource_consistency(
    env: FactorySchedulingEnv,
) -> None:
    """Validate resource reservations at decision boundaries."""

    engine = env.engine

    assert env._active_jobs == set(
        env._active_processes
    )

    assert env._active_jobs == set(
        env._job_machine
    )

    assert env._active_machines == set(
        env._job_machine.values()
    )

    assert len(env._active_jobs) == len(
        env._active_machines
    )

    assert env._active_jobs == engine._reserved_jobs

    assert (
        env._active_machines
        == engine._reserved_machines
    )

    for job_id, process in env._active_processes.items():
        assert not process.processed

        job = engine.factory.get_job(job_id)

        assert not job.is_completed

        assert job.current_operation is not None

        machine_id = env._job_machine[job_id]

        machine = engine.factory.get_machine(
            machine_id
        )

        if machine.status in (
            MachineStatus.BUSY,
            MachineStatus.SETUP,
        ):
            assert machine.current_job_id == job_id

            assert (
                machine.current_operation_id
                == job.current_operation.operation_id
            )


def capture_dynamic_event_states(
    env: FactorySchedulingEnv,
    monkeypatch,
) -> list[dict]:
    """Capture physical machine states when events are recorded."""

    engine = env.engine

    original_record_event = engine._record_event

    snapshots = []

    def record_event(
        event_type,
        machine_id,
        job_id,
        operation_id,
    ):
        original_record_event(
            event_type,
            machine_id,
            job_id,
            operation_id,
        )

        machine = engine.factory.get_machine(
            machine_id
        )

        mask = env.action_masks().reshape(
            env.job_count,
            env.machine_count,
        )

        machine_index = env.machine_ids.index(
            machine_id
        )

        observation = env._get_observation()

        _, machine_features, _ = split_observation(
            observation,
            env.job_count,
            env.machine_count,
        )

        snapshots.append(
            {
                "event": event_type,
                "time": engine.current_time,
                "machine_id": machine_id,
                "job_id": job_id,
                "operation_id": operation_id,
                "status": machine.status,
                "status_before_down": (
                    machine.status_before_down
                ),
                "available": machine.is_available,
                "current_job_id": (
                    machine.current_job_id
                ),
                "current_operation_id": (
                    machine.current_operation_id
                ),
                "busy_time": machine.total_busy_time,
                "setup_time": machine.total_setup_time,
                "down_time": machine.total_down_time,
                "machine_mask": (
                    mask[:, machine_index].copy()
                ),
                "status_features": (
                    machine_features[
                        machine_index, :4
                    ].copy()
                ),
            }
        )

    monkeypatch.setattr(
        engine,
        "_record_event",
        record_event,
    )

    return snapshots


def assert_dynamic_event_status(
    snapshot: dict,
    expected_status: MachineStatus,
) -> None:
    """Verify event-time physical state and observation."""

    assert snapshot["status"] == expected_status

    assert snapshot["available"] == (
        expected_status == MachineStatus.IDLE
    )

    expected_features = np.zeros(
        4,
        dtype=np.float32,
    )

    expected_features[
        STATUS_FEATURE_INDEX[expected_status]
    ] = 1.0

    np.testing.assert_array_equal(
        snapshot["status_features"],
        expected_features,
    )

    if expected_status != MachineStatus.IDLE:
        assert not snapshot["machine_mask"].any()


def iterate_dynamic_episode(
    env: FactorySchedulingEnv,
):
    """Execute an episode using deterministic valid actions."""

    expected_operations = sum(
        len(job.operations)
        for job in env.engine.factory.jobs.values()
    )

    previous_time = env.engine.current_time

    for step_index in range(expected_operations):
        mask = env.action_masks()

        assert mask.any()

        action = select_mask_test_action(
            mask,
            step_index,
        )

        assert mask[action]

        (
            observation,
            reward,
            terminated,
            truncated,
            info,
        ) = env.step(action)

        assert not truncated

        assert not info.get(
            "invalid_action",
            False,
        )

        assert np.isfinite(reward)

        assert info["current_time"] >= previous_time

        assert info["elapsed_time"] == pytest.approx(
            info["current_time"] - previous_time
        )

        previous_time = info["current_time"]

        assert_observation_contract(
            env,
            observation,
        )

        assert_dynamic_resource_consistency(env)

        yield observation, info, terminated

        if terminated:
            assert step_index + 1 == expected_operations

            assert all(
                job.is_completed
                for job in env.engine.factory.jobs.values()
            )

            assert not env.action_masks().any()

            assert not env._active_jobs
            assert not env._active_machines
            assert not env._active_processes
            assert not env._job_machine

            assert not env.engine._reserved_jobs
            assert not env.engine._reserved_machines

            return

    pytest.fail(
        "Dynamic episode did not terminate "
        "after all expected operation assignments."
    )

@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_scaled_job_release_transition(
    jobs,
    machines,
    condition,
):
    """Validate job release transitions during execution."""

    env = make_environment(
        jobs,
        machines,
        condition,
    )

    try:
        observation, _ = env.reset(
            seed=TEST_SEED
        )

        previous_released = set()
        release_transitions = set()
        ready_jobs = set()
        initially_unreleased = set()

        def validate_release_state(
            current_observation,
        ):
            job_features, _, _ = split_observation(
                current_observation,
                jobs,
                machines,
            )

            mask = env.action_masks().reshape(
                jobs,
                machines,
            )

            current_time = env.engine.current_time

            released_now = set()

            for job_index, job_id in enumerate(
                env.job_ids
            ):
                job = env.engine.factory.get_job(
                    job_id
                )

                released = (
                    current_time >= job.release_time
                )

                assert job_features[
                    job_index, 0
                ] == float(released)

                expected_remaining = max(
                    0.0,
                    job.release_time - current_time,
                ) / env.time_scale

                assert job_features[
                    job_index, 4
                ] == pytest.approx(
                    expected_remaining,
                    rel=OBSERVATION_RTOL,
                    abs=OBSERVATION_ATOL,
                )

                if released:
                    released_now.add(job_id)
                else:
                    assert not mask[
                        job_index
                    ].any()

                    assert job_id not in env._active_jobs

                    assert job.current_operation_index == 0

                if mask[job_index].any():
                    assert released
                    assert not job.is_completed

                    ready_jobs.add(job_id)

            assert previous_released <= released_now

            release_transitions.update(
                released_now - previous_released
            )

            previous_released.update(
                released_now
            )

        validate_release_state(observation)

        initially_unreleased.update(
            set(env.job_ids) - previous_released
        )

        assert initially_unreleased

        terminated = False

        for observation, _, terminated in (
            iterate_dynamic_episode(env)
        ):
            validate_release_state(observation)

        assert terminated

        assert previous_released == set(
            env.job_ids
        )

        assert initially_unreleased <= (
            release_transitions
        )

        assert ready_jobs == set(env.job_ids)

        for event in env.engine.event_log:
            if event["event"] not in (
                "setup_started",
                "operation_started",
            ):
                continue

            job = env.engine.factory.get_job(
                event["job_id"]
            )

            assert event["time"] >= job.release_time

    finally:
        env.close()

@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_scaled_operation_progression(
    jobs,
    machines,
    condition,
):
    """Validate ordered operation completion and progress."""

    env = make_environment(
        jobs,
        machines,
        condition,
    )

    try:
        env.reset(seed=TEST_SEED)

        expected_operations = {
            job_id: [
                operation.operation_id
                for operation in job.operations
            ]
            for job_id, job in (
                env.engine.factory.jobs.items()
            )
        }

        previous_indices = {
            job_id: 0
            for job_id in env.job_ids
        }

        completed_jobs = set()

        terminated = False

        for observation, info, terminated in (
            iterate_dynamic_episode(env)
        ):
            job_features, _, _ = split_observation(
                observation,
                jobs,
                machines,
            )

            completed_now = set()

            for job_index, job_id in enumerate(
                env.job_ids
            ):
                job = env.engine.factory.get_job(
                    job_id
                )

                index = job.current_operation_index

                expected_ids = expected_operations[
                    job_id
                ]

                assert (
                    previous_indices[job_id]
                    <= index
                    <= len(expected_ids)
                )

                # Each job can have only one active
                # operation between decisions.
                assert (
                    index - previous_indices[job_id]
                    <= 1
                )

                assert job.completed_operation_ids == (
                    expected_ids[:index]
                )

                assert job.remaining_operations == (
                    len(expected_ids) - index
                )

                assert job_features[
                    job_index, 3
                ] == pytest.approx(
                    index / len(expected_ids),
                    rel=OBSERVATION_RTOL,
                    abs=OBSERVATION_ATOL,
                )

                if job.is_completed:
                    completed_now.add(job_id)

                    assert job.current_operation is None

                    assert job_id not in env._active_jobs

                    assert index == len(expected_ids)

                else:
                    assert (
                        job.current_operation.operation_id
                        == expected_ids[index]
                    )

                previous_indices[job_id] = index

            assert completed_jobs <= completed_now

            assert set(
                info["newly_completed_jobs"]
            ) == completed_now - completed_jobs

            completed_jobs = completed_now

        assert terminated

        assert completed_jobs == set(env.job_ids)

        for job_id, expected_ids in (
            expected_operations.items()
        ):
            starts = [
                event["operation_id"]
                for event in env.engine.event_log
                if (
                    event["event"] == "operation_started"
                    and event["job_id"] == job_id
                )
            ]

            completions = [
                event["operation_id"]
                for event in env.engine.event_log
                if (
                    event["event"] == "operation_completed"
                    and event["job_id"] == job_id
                )
            ]

            assert starts == expected_ids

            assert completions == expected_ids

    finally:
        env.close()


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_scaled_machine_busy_transition(
    jobs,
    machines,
    condition,
    monkeypatch,
):
    """Verify physical BUSY states during real operations."""

    env = make_environment(
        jobs,
        machines,
        condition,
    )

    try:
        env.reset(seed=TEST_SEED)

        snapshots = capture_dynamic_event_states(
            env,
            monkeypatch,
        )

        terminated = False

        for _, _, terminated in (
            iterate_dynamic_episode(env)
        ):
            pass

        assert terminated

        starts = {}
        completions = {}

        for snapshot in snapshots:
            event_type = snapshot["event"]

            key = (
                snapshot["job_id"],
                snapshot["operation_id"],
            )

            if event_type == "operation_started":
                assert key not in starts

                assert_dynamic_event_status(
                    snapshot,
                    MachineStatus.BUSY,
                )

                assert snapshot["current_job_id"] == (
                    snapshot["job_id"]
                )

                assert snapshot[
                    "current_operation_id"
                ] == snapshot["operation_id"]

                starts[key] = snapshot

            elif event_type == "operation_completed":
                assert key in starts
                assert key not in completions

                assert_dynamic_event_status(
                    snapshot,
                    MachineStatus.IDLE,
                )

                assert snapshot["current_job_id"] is None

                assert (
                    snapshot["current_operation_id"]
                    is None
                )

                started = starts[key]

                assert snapshot["machine_id"] == (
                    started["machine_id"]
                )

                assert snapshot["time"] > started["time"]

                assert snapshot["busy_time"] > (
                    started["busy_time"]
                )

                completions[key] = snapshot

        expected_count = sum(
            len(job.operations)
            for job in env.engine.factory.jobs.values()
        )

        assert len(starts) == expected_count

        assert len(completions) == expected_count

        assert starts.keys() == completions.keys()

    finally:
        env.close()


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize(
    "condition",
    ["breakdown", "combined"],
)
def test_scaled_breakdown_repair_transition(
    jobs,
    machines,
    condition,
    monkeypatch,
):
    """Validate outage states and repair restoration."""

    env = make_environment(
        jobs,
        machines,
        condition,
    )

    try:
        env.reset(seed=TEST_SEED)

        snapshots = capture_dynamic_event_states(
            env,
            monkeypatch,
        )

        terminated = False

        for _, _, terminated in (
            iterate_dynamic_episode(env)
        ):
            pass

        assert terminated

        breakdowns = [
            item
            for item in snapshots
            if item["event"] == "machine_breakdown"
        ]

        repair_starts = [
            item
            for item in snapshots
            if item["event"] == "repair_started"
        ]

        repair_completions = [
            item
            for item in snapshots
            if item["event"] == "repair_completed"
        ]

        assert len(breakdowns) == 1

        assert len(repair_starts) == 1

        assert len(repair_completions) == 1

        breakdown = breakdowns[0]
        repair_start = repair_starts[0]
        repair_end = repair_completions[0]

        assert breakdown["machine_id"] == "M1"

        assert repair_start["machine_id"] == "M1"

        assert repair_end["machine_id"] == "M1"

        assert breakdown["time"] == pytest.approx(
            25.0
        )

        assert repair_start["time"] == (
            breakdown["time"]
        )

        assert repair_end["time"] == pytest.approx(
            breakdown["time"] + 5.0
        )

        assert_dynamic_event_status(
            breakdown,
            MachineStatus.DOWN,
        )

        assert_dynamic_event_status(
            repair_start,
            MachineStatus.DOWN,
        )

        previous_status = breakdown[
            "status_before_down"
        ]

        assert previous_status in (
            MachineStatus.IDLE,
            MachineStatus.BUSY,
            MachineStatus.SETUP,
        )

        assert repair_start["status_before_down"] == (
            previous_status
        )

        assert_dynamic_event_status(
            repair_end,
            previous_status,
        )

        assert repair_end["status_before_down"] is None

        assert repair_end["down_time"] == pytest.approx(
            breakdown["down_time"] + 5.0
        )

        assert repair_end["current_job_id"] == (
            breakdown["current_job_id"]
        )

        assert repair_end["current_operation_id"] == (
            breakdown["current_operation_id"]
        )

        # No new processing or setup can begin
        # on the failed machine during the outage.
        for snapshot in snapshots:
            if snapshot["machine_id"] != "M1":
                continue

            if snapshot["event"] not in (
                "operation_started",
                "setup_started",
            ):
                continue

            assert not (
                breakdown["time"]
                < snapshot["time"]
                < repair_end["time"]
            )

        machine = env.engine.factory.get_machine(
            "M1"
        )

        assert machine.total_down_time == pytest.approx(
            5.0
        )

        assert not env.engine.pending_outage_restorations

    finally:
        env.close()


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize(
    "condition",
    ["setup", "combined"],
)
def test_scaled_setup_state_transition(
    jobs,
    machines,
    condition,
    monkeypatch,
):
    """Validate setup states and processing precedence."""

    env = make_environment(
        jobs,
        machines,
        condition,
    )

    try:
        env.reset(seed=TEST_SEED)

        snapshots = capture_dynamic_event_states(
            env,
            monkeypatch,
        )

        terminated = False

        for _, _, terminated in (
            iterate_dynamic_episode(env)
        ):
            pass

        assert terminated

        setup_starts = {}
        setup_completions = {}
        operation_starts = {}

        for event_index, snapshot in enumerate(
            snapshots
        ):
            key = (
                snapshot["machine_id"],
                snapshot["job_id"],
                snapshot["operation_id"],
            )

            event_type = snapshot["event"]

            if event_type == "setup_started":
                assert key not in setup_starts

                assert_dynamic_event_status(
                    snapshot,
                    MachineStatus.SETUP,
                )

                assert snapshot["current_job_id"] == (
                    snapshot["job_id"]
                )

                assert snapshot[
                    "current_operation_id"
                ] == snapshot["operation_id"]

                setup_starts[key] = (
                    event_index,
                    snapshot,
                )

            elif event_type == "setup_completed":
                assert key in setup_starts

                assert key not in setup_completions

                assert_dynamic_event_status(
                    snapshot,
                    MachineStatus.IDLE,
                )

                start_index, started = (
                    setup_starts[key]
                )

                assert event_index > start_index

                assert snapshot["time"] > (
                    started["time"]
                )

                assert snapshot["setup_time"] > (
                    started["setup_time"]
                )

                setup_completions[key] = (
                    event_index,
                    snapshot,
                )

            elif event_type == "operation_started":
                assert key not in operation_starts

                if key in setup_starts:
                    assert key in setup_completions

                    completion_index, completed = (
                        setup_completions[key]
                    )

                    assert event_index > completion_index

                    assert snapshot["time"] >= (
                        completed["time"]
                    )

                operation_starts[key] = (
                    event_index,
                    snapshot,
                )

        # Require actual setup execution.
        assert setup_starts

        assert (
            setup_starts.keys()
            == setup_completions.keys()
        )

        assert (
            setup_starts.keys()
            <= operation_starts.keys()
        )

        assert sum(
            machine.total_setup_time
            for machine in (
                env.engine.factory.machines.values()
            )
        ) > 0.0

    finally:
        env.close()


def assert_dynamic_observation_semantics(
    env: FactorySchedulingEnv,
    observation: np.ndarray,
) -> None:
    """Validate all observation features against live state."""

    assert_observation_contract(
        env,
        observation,
    )

    jobs = env.job_count
    machines = env.machine_count

    job_features, machine_features, global_time = (
        split_observation(
            observation,
            jobs,
            machines,
        )
    )

    current_time = env.engine.current_time

    time_scale = calculate_expected_time_scale(
        env
    )

    for job_index, job_id in enumerate(
        env.job_ids
    ):
        job = env.engine.factory.get_job(job_id)

        expected_features = [
            float(current_time >= job.release_time),
            float(job.is_completed),
            float(job_id in env._active_jobs),
            job.current_operation_index / len(
                job.operations
            ),
            max(
                0.0,
                job.release_time - current_time,
            ) / time_scale,
            job.due_date / time_scale,
        ]

        operation = job.current_operation

        for machine_id in env.machine_ids:
            if (
                operation is not None
                and machine_id in operation.eligible_machines
            ):
                expected_features.append(
                    operation.get_processing_time(
                        machine_id
                    ) / env.max_processing_time
                )
            else:
                expected_features.append(0.0)

        np.testing.assert_allclose(
            job_features[job_index],
            expected_features,
            rtol=OBSERVATION_RTOL,
            atol=OBSERVATION_ATOL,
        )

    for machine_index, machine_id in enumerate(
        env.machine_ids
    ):
        machine = env.engine.factory.get_machine(
            machine_id
        )

        expected_features = np.zeros(
            6,
            dtype=np.float32,
        )

        expected_features[
            STATUS_FEATURE_INDEX[machine.status]
        ] = 1.0

        expected_features[4] = min(
            1.0,
            machine.total_busy_time / time_scale,
        )

        if machine.current_job_id in env.job_ids:
            expected_features[5] = (
                env.job_ids.index(
                    machine.current_job_id
                ) / max(1, jobs - 1)
            )

        np.testing.assert_allclose(
            machine_features[machine_index],
            expected_features,
            rtol=OBSERVATION_RTOL,
            atol=OBSERVATION_ATOL,
        )

        assert machine_features[
            machine_index, :4
        ].sum() == 1.0

    assert global_time == pytest.approx(
        min(
            1.0,
            current_time / time_scale,
        ),
        rel=OBSERVATION_RTOL,
        abs=OBSERVATION_ATOL,
    )


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_scaled_dynamic_observation_synchronization(
    jobs,
    machines,
    condition,
):
    """Validate observation semantics at every decision."""

    env = make_environment(
        jobs,
        machines,
        condition,
    )

    try:
        observation, _ = env.reset(
            seed=TEST_SEED
        )

        assert_dynamic_observation_semantics(
            env,
            observation,
        )

        initial_observation = observation

        initial_snapshot = observation.copy()

        previous_global_time = float(
            observation[-1]
        )

        observation_changes = 0

        previous_observation = observation.copy()

        terminated = False

        for observation, info, terminated in (
            iterate_dynamic_episode(env)
        ):
            assert_dynamic_observation_semantics(
                env,
                observation,
            )

            np.testing.assert_array_equal(
                info["action_mask"],
                env.action_masks(),
            )

            assert float(
                observation[-1]
            ) >= previous_global_time

            previous_global_time = float(
                observation[-1]
            )

            if not np.array_equal(
                observation,
                previous_observation,
            ):
                observation_changes += 1

            previous_observation = observation.copy()

            np.testing.assert_array_equal(
                initial_observation,
                initial_snapshot,
            )

        assert terminated

        assert observation_changes > 0

        job_features, _, _ = split_observation(
            observation,
            jobs,
            machines,
        )

        # Terminal job state:
        # released = 1, completed = 1,
        # active = 0, progress = 1.
        assert np.all(job_features[:, 0] == 1.0)
        assert np.all(job_features[:, 1] == 1.0)
        assert np.all(job_features[:, 2] == 0.0)
        assert np.all(job_features[:, 3] == 1.0)
        assert np.all(job_features[:, 4] == 0.0)

        # Completed jobs have no current operation.
        assert np.all(job_features[:, 6:] == 0.0)

    finally:
        env.close()


# ============================================================
# Cross-scale model compatibility
# ============================================================


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_scaled_robustness_independent_compatibility(
    jobs,
    machines,
    condition,
):
    """Ensure robustness settings preserve model dimensions."""

    control = make_environment(
        jobs,
        machines,
        "control",
    )

    candidate = make_environment(
        jobs,
        machines,
        condition,
    )

    contract = ScaleCompatibility(
        jobs,
        machines,
    )

    try:
        control_observation, control_info = (
            control.reset(seed=TEST_SEED)
        )

        observation, info = candidate.reset(
            seed=TEST_SEED
        )

        assert (
            control.observation_space
            == candidate.observation_space
        )

        assert (
            control.action_space
            == candidate.action_space
        )

        contract.validate_model_dimensions(
            observation_shape=(
                candidate.observation_space.shape
            ),
            action_count=candidate.action_space.n,
        )

        assert_observation_contract(
            control,
            control_observation,
        )

        assert_observation_contract(
            candidate,
            observation,
        )

        assert (
            control_observation.shape
            == observation.shape
            == contract.observation_shape
        )

        assert (
            control_info["action_mask"].shape
            == info["action_mask"].shape
            == contract.action_mask_shape
        )

        assert control.job_ids == candidate.job_ids

        assert (
            control.machine_ids
            == candidate.machine_ids
        )

        assert (
            control.observation_space.dtype
            == candidate.observation_space.dtype
        )

        terminated = False

        for observation, info, terminated in (
            iterate_dynamic_episode(candidate)
        ):
            assert (
                candidate.observation_space
                == control.observation_space
            )

            assert (
                candidate.action_space
                == control.action_space
            )

            contract.validate_model_dimensions(
                observation_shape=observation.shape,
                action_count=candidate.action_space.n,
            )

            assert (
                info["action_mask"].shape
                == contract.action_mask_shape
            )

        assert terminated

        assert not candidate.action_masks().any()

    finally:
        control.close()
        candidate.close()