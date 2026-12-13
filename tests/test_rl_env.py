import numpy as np
import pytest

from experiments.seed_splits import SCENARIO_SEEDS
from rl_env.factory_env import FactorySchedulingEnv


@pytest.fixture
def env():
    environment = FactorySchedulingEnv()
    yield environment
    environment.close()


def test_environment_reset(env):
    obs, info = env.reset(seed=42)

    assert obs.shape == env.observation_space.shape
    assert obs.dtype == np.float32
    assert env.observation_space.contains(obs)

    assert "current_time" in info
    assert "action_mask" in info


def test_action_mask_shape_and_dtype(env):
    env.reset(seed=42)

    mask = env.action_masks()

    assert mask.shape == (env.action_space.n,)
    assert mask.dtype == np.bool_
    assert mask.any()


def test_action_mask_contains_only_valid_assignments(env):
    env.reset(seed=42)

    mask = env.action_masks()

    for action in np.flatnonzero(mask):
        job_index, machine_index = divmod(
            int(action),
            env.machine_count,
        )

        job_id = env.job_ids[job_index]
        machine_id = env.machine_ids[machine_index]

        job = env.engine.factory.get_job(job_id)
        machine = env.engine.factory.get_machine(machine_id)

        assert not job.is_completed
        assert job_id not in env._active_jobs
        assert env.engine.current_time >= job.release_time
        assert job.current_operation is not None
        assert machine.is_available
        assert machine_id not in env._active_machines
        assert machine_id in job.current_operation.eligible_machines


def test_invalid_action_does_not_change_simulation(env):
    env.reset(seed=42)

    mask = env.action_masks()
    invalid_actions = np.flatnonzero(~mask)

    assert len(invalid_actions) > 0

    invalid_action = int(invalid_actions[0])

    previous_time = env.engine.current_time
    previous_events = list(env.engine.event_log)
    previous_obs = env._get_observation().copy()

    obs, reward, terminated, truncated, info = env.step(
        invalid_action
    )

    assert info["invalid_action"] is True
    assert reward == -1.0
    assert not terminated
    assert not truncated

    assert env.engine.current_time == previous_time
    assert env.engine.event_log == previous_events

    np.testing.assert_array_equal(obs, previous_obs)


def test_valid_action_advances_environment(env):
    env.reset(seed=42)

    valid_actions = np.flatnonzero(env.action_masks())

    assert len(valid_actions) > 0

    action = int(valid_actions[0])
    previous_time = env.engine.current_time
    previous_event_count = len(env.engine.event_log)

    obs, reward, _terminated, truncated, info = env.step(action)

    assert "invalid_action" not in info
    assert env.engine.current_time >= previous_time
    assert len(env.engine.event_log) > previous_event_count

    assert env.observation_space.contains(obs)
    assert np.isfinite(reward)
    assert not truncated


def test_reset_is_deterministic(env):
    obs1, info1 = env.reset(seed=123)

    obs1 = obs1.copy()
    mask1 = info1["action_mask"].copy()
    time1 = info1["current_time"]

    obs2, info2 = env.reset(seed=123)

    np.testing.assert_array_equal(obs1, obs2)
    np.testing.assert_array_equal(
        mask1,
        info2["action_mask"],
    )

    assert time1 == info2["current_time"]


def test_training_resets_sample_only_the_training_pool(env):
    train_seeds = SCENARIO_SEEDS["train"]
    model_seed = SCENARIO_SEEDS["test"].start

    training_env = FactorySchedulingEnv(scenario_seed_pool=train_seeds)
    try:
        first_obs, first_info = training_env.reset(seed=model_seed)
        _, second_info = training_env.reset()
        repeated_obs, repeated_info = training_env.reset(seed=model_seed)
    finally:
        training_env.close()

    assert first_info["scenario_seed"] in train_seeds
    assert second_info["scenario_seed"] in train_seeds
    assert repeated_info["scenario_seed"] == first_info["scenario_seed"]
    np.testing.assert_array_equal(repeated_obs, first_obs)

    exact_obs, exact_info = env.reset(seed=first_info["scenario_seed"])
    assert exact_info["scenario_seed"] == first_info["scenario_seed"]
    np.testing.assert_array_equal(first_obs, exact_obs)


def test_different_seeds_produce_different_scenarios(env):
    obs1, _ = env.reset(seed=123)
    obs2, _ = env.reset(seed=456)

    assert not np.array_equal(obs1, obs2)


def test_episode_completes_without_deadlock(env):
    env.reset(seed=42)

    terminated = False
    truncated = False
    step_count = 0

    while not (terminated or truncated):
        mask = env.action_masks()
        valid_actions = np.flatnonzero(mask)

        assert len(valid_actions) > 0

        action = int(valid_actions[0])

        obs, reward, terminated, truncated, info = env.step(
            action
        )

        assert env.observation_space.contains(obs)
        assert np.isfinite(reward)

        step_count += 1

        assert step_count <= 1000

    assert terminated
    assert not truncated

    assert "metrics" in info
    assert info["metrics"]["makespan"] > 0


def test_step_before_reset_raises_error():
    environment = FactorySchedulingEnv()

    with pytest.raises(RuntimeError):
        environment.step(0)

    environment.close()


def test_step_after_episode_completion_raises_error(env):
    env.reset(seed=42)

    terminated = False
    truncated = False

    while not (terminated or truncated):
        action = int(np.flatnonzero(env.action_masks())[0])
        _, _, terminated, truncated, _ = env.step(action)

    assert terminated

    with pytest.raises(RuntimeError):
        env.step(0)

def test_unseeded_resets_generate_different_scenarios(env):
    obs1, _ = env.reset(seed=42)
    obs2, _ = env.reset()

    assert not np.array_equal(obs1, obs2)