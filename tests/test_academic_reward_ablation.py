"""Verify that RQ2 changes reward only and preserves the scheduling trajectory."""

from math import isclose

import numpy as np
import pytest

from experiments.academic_comparison import reward_ablation as ra
from rl_env.factory_env import FactorySchedulingEnv

EXPECTED_COSTS = {
    "elapsed": 0.1,
    "tardiness": 0.25,
    "setup": 0.125,
    "utilization": 0.2,
}


def test_seed_protocol():
    pools = ra.validate_seed_protocol()
    assert len(pools["train"]) == 2_000
    assert len(pools["validation"]) == 12
    assert len(pools["test"]) == 30
    assert len(ra.VARIANTS) * len(ra.MODEL_SEEDS) == 12


def test_reward_normalization():
    costs = ra.reward_costs(
        elapsed_time=50,
        tardiness=120,
        setup_time=18,
        utilization=80,
        time_scale=500,
        nominal_job_horizon=48,
        job_count=10,
        machine_count=3,
    )
    assert costs == pytest.approx(EXPECTED_COSTS)


def test_nonterminal_utilization_is_not_penalized():
    costs = ra.reward_costs(
        elapsed_time=5,
        tardiness=0,
        setup_time=0,
        utilization=None,
        time_scale=500,
        nominal_job_horizon=48,
        job_count=10,
        machine_count=3,
    )
    assert costs == {
        "elapsed": 0.01,
        "tardiness": 0.0,
        "setup": 0.0,
        "utilization": 0.0,
    }


@pytest.mark.parametrize(
    ("variant", "removed"),
    [
        ("full", None),
        ("no_tardiness", "tardiness"),
        ("no_setup", "setup"),
        ("no_utilization", "utilization"),
    ],
)
def test_only_selected_component_is_removed(variant, removed):
    applied = ra.apply_weights(EXPECTED_COSTS, variant)
    for name, value in EXPECTED_COSTS.items():
        assert applied[name] == (0.0 if name == removed else value)


@pytest.mark.parametrize("utilization", [-1.0, 101.0, float("nan")])
def test_invalid_utilization_rejected(utilization):
    with pytest.raises(ValueError, match="Utilization"):
        ra.reward_costs(
            elapsed_time=5,
            tardiness=0,
            setup_time=0,
            utilization=utilization,
            time_scale=500,
            nominal_job_horizon=48,
            job_count=10,
            machine_count=3,
        )


def test_unknown_variant_rejected():
    with pytest.raises(ValueError, match="Unknown"):
        ra.apply_weights(EXPECTED_COSTS, "invalid")


def test_evaluation_config_balance():
    configs = ra.evaluation_configs(ra.VALIDATION_SEEDS)
    assert [config.seed for config in configs] == list(ra.VALIDATION_SEEDS)
    machines = [config.breakdown.machine_id for config in configs]
    assert all(machines.count(machine) == 4 for machine in ("M1", "M2", "M3"))
    assert all(config.setup.time_scale == 1 for config in configs)
    assert all(config.processing_time_uncertainty == 0.2 for config in configs)


@pytest.mark.parametrize("seed", [94_100, 94_101, 94_102])
def test_all_variants_preserve_trajectory_and_exact_episode_costs(seed):
    config = ra.evaluation_configs((seed,))[0]
    original = FactorySchedulingEnv(config)
    variants = {
        name: ra.RewardAblationEnv(config, variant=name)
        for name in ra.VARIANTS
    }
    totals = {
        name: dict.fromkeys(("elapsed", *ra.COMPONENTS), 0.0)
        for name in ra.VARIANTS
    }
    try:
        observation, _ = original.reset(seed=seed)
        initial_time = original.engine.current_time
        for env in variants.values():
            actual, _ = env.reset(seed=seed)
            np.testing.assert_array_equal(actual, observation)
            assert env.action_space == original.action_space
            assert env.observation_space == original.observation_space

        terminated = False
        for _ in range(100):
            mask = original.action_masks()
            action = int(np.flatnonzero(mask)[0])

            for env in variants.values():
                np.testing.assert_array_equal(env.action_masks(), mask)

            observation, _, terminated, truncated, info = original.step(action)
            assert not truncated

            for name, env in variants.items():
                actual, reward, done, cut, record = env.step(action)
                np.testing.assert_array_equal(actual, observation)
                assert (done, cut) == (terminated, truncated)
                assert record["current_time"] == info["current_time"]
                applied = record["rq2_weighted_costs"]
                assert isclose(reward, -sum(applied.values()), abs_tol=1e-12)
                for component in applied:
                    totals[name][component] += applied[component]
                if not terminated:
                    assert applied["setup"] == applied["utilization"] == 0

            if terminated:
                break

        assert terminated
        metrics = info["metrics"]
        expected = ra.reward_costs(
            elapsed_time=original.engine.current_time - initial_time,
            tardiness=metrics["total_tardiness"],
            setup_time=sum(
                machine.total_setup_time
                for machine in original.engine.factory.machines.values()
            ),
            utilization=metrics["overall_machine_utilization"],
            time_scale=original.time_scale,
            nominal_job_horizon=config.max_operations * config.max_processing_time,
            job_count=config.job_count,
            machine_count=config.machine_count,
        )

        for name, actual in totals.items():
            assert actual == pytest.approx(ra.apply_weights(expected, name))

    finally:
        original.close()
        for env in variants.values():
            env.close()
