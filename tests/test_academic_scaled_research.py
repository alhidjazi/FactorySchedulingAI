"""Large-scale protocol, physical workload and PPO environment tests."""

from collections import Counter

import numpy as np
import pytest

from experiments.academic_comparison import scaled_research as sr
from experiments.academic_comparison.reward_ablation import RewardAblationEnv
from experiments.scenarios import build_factory


def test_seed_protocol():
    sr.validate_seed_protocol()
    seen = set()
    for jobs in sr.JOB_COUNTS:
        splits = sr.scenario_splits(jobs)
        assert len(splits["train"]) == 2000
        assert len(splits["validation"]) == 15
        assert len(splits["test"]) == 30
        for pool in splits.values():
            assert not seen.intersection(pool)
            seen.update(pool)


@pytest.mark.parametrize(
    ("jobs", "observation", "actions"),
    [(50, (581,), 250), (100, (1131,), 500)],
)
def test_expected_spaces(jobs, observation, actions):
    assert sr.expected_spaces(jobs) == (observation, actions)
    config = sr.make_scenario(jobs, sr.scenario_splits(jobs)["smoke_train"].start)
    env = RewardAblationEnv(config, variant="full")
    try:
        assert env.observation_space.shape == observation
        assert env.action_space.n == actions
    finally:
        env.close()


@pytest.mark.parametrize(
    ("jobs", "windows"),
    [(50, (120, 60, 30)), (100, (240, 120, 60))],
)
def test_release_pressure_levels(jobs, windows):
    assert tuple(
        sr.release_window(jobs, workload)
        for workload in sr.WORKLOAD_LEVELS
    ) == windows


@pytest.mark.parametrize("jobs", sr.JOB_COUNTS)
def test_full_factorial_coverage_and_outage_balance(jobs):
    seeds = sr.scenario_splits(jobs)["test"]
    configs = sr.test_configs(jobs, seeds)
    assert len(configs) == 270
    assert Counter((workload, due) for workload, due, _ in configs) == {
        (workload, due): 30
        for workload in sr.WORKLOAD_LEVELS
        for due in sr.DUE_DATE_LEVELS
    }
    for workload in sr.WORKLOAD_LEVELS:
        for due in sr.DUE_DATE_LEVELS:
            machines = Counter(
                config.breakdown.machine_id
                for actual_workload, actual_due, config in configs
                if (actual_workload, actual_due) == (workload, due)
            )
            assert machines == {f"M{i}": 6 for i in range(1, 6)}


@pytest.mark.parametrize("jobs", sr.JOB_COUNTS)
def test_paired_workload_and_independent_due_level(jobs):
    seed = sr.scenario_splits(jobs)["smoke_test"].start
    factories = {
        (workload, due): build_factory(
            sr.make_scenario(jobs, seed, workload, due, machine_id="M5")
        )
        for workload in sr.WORKLOAD_LEVELS
        for due in sr.DUE_DATE_LEVELS
    }
    reference = factories["medium", "nominal"]
    for (workload, due), factory in factories.items():
        assert len(factory.jobs) == jobs
        assert len(factory.machines) == 5
        for job_id, job in factory.jobs.items():
            original = reference.jobs[job_id]
            assert len(job.operations) == len(original.operations)
            assert [op.processing_times for op in job.operations] == [
                op.processing_times for op in original.operations
            ]
            assert [op.setup_family for op in job.operations] == [
                op.setup_family for op in original.operations
            ]
            assert abs(
                job.release_time
                - original.release_time * sr.WORKLOAD_LEVELS[workload]
            ) <= 0.016
            loose = factories[workload, "relaxed"].jobs[job_id]
            tight = factories[workload, "tight"].jobs[job_id]
            assert tight.due_date <= job.due_date <= loose.due_date


@pytest.mark.parametrize("jobs", sr.JOB_COUNTS)
def test_real_scaled_masked_episode_completes(jobs):
    seed = sr.scenario_splits(jobs)["smoke_test"].start
    config = sr.make_scenario(
        jobs, seed, "high", "tight", machine_id="M5",
    )
    env = RewardAblationEnv(config, variant="full")
    try:
        observation, _ = env.reset(seed=seed)
        assert env.observation_space.contains(observation)
        total_steps = 0
        for _ in range(jobs * 4):
            valid = np.flatnonzero(env.action_masks())
            assert len(valid)
            action = int(valid[0])
            observation, reward, terminated, truncated, info = env.step(action)
            total_steps += 1
            assert env.observation_space.contains(observation)
            assert np.isfinite(reward)
            assert not truncated
            if terminated:
                break
        assert terminated
        assert jobs * 2 <= total_steps <= jobs * 4
        assert len(info["metrics"]["completion_times"]) == jobs
    finally:
        env.close()


def test_invalid_design_rejected():
    with pytest.raises(ValueError, match="Unknown"):
        sr.make_scenario(50, 1, "medium", "invalid")
    with pytest.raises(ValueError, match="balanced"):
        sr.test_configs(50, (1, 2, 3))
