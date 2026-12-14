from dataclasses import replace

import numpy as np
import pytest

from experiments.benchmark import run_benchmark
from experiments.scenarios import ScenarioConfig, build_simulation
from rl_env.factory_env import FactorySchedulingEnv


@pytest.mark.parametrize("uncertainty", [-0.1, 1.0, float("inf"), float("nan")])
def test_uncertainty_requires_bounded_amplitude(uncertainty):
    with pytest.raises(ValueError, match="processing_time_uncertainty"):
        ScenarioConfig(processing_time_uncertainty=uncertainty)


def test_uncertainty_reuses_operation_shocks_and_preserves_nominal_workload():
    config = ScenarioConfig(seed=41_000)
    moderate = replace(config, processing_time_uncertainty=0.2)
    light = build_simulation(moderate)
    repeated = build_simulation(moderate)
    strong = build_simulation(replace(moderate, processing_time_uncertainty=0.4))
    other = build_simulation(replace(moderate, seed=41_001))
    assert (
        light.factory
        == repeated.factory
        == strong.factory
        == build_simulation(config).factory
    )

    factors = []
    for job in light.factory.jobs.values():
        for operation in job.operations:
            deviations = []
            for machine in operation.eligible_machines:
                nominal = operation.get_processing_time(machine)
                actual = light.get_realized_processing_time(operation, machine)
                assert actual == repeated.get_realized_processing_time(
                    operation, machine
                )
                assert 0.8 * nominal <= actual <= 1.2 * nominal
                assert strong.get_realized_processing_time(
                    operation, machine
                ) == pytest.approx(nominal + 2 * (actual - nominal))
                deviations.append(actual / nominal)
            assert deviations == pytest.approx([deviations[0]] * len(deviations))
            factors.append(deviations[0])

    first = light.factory.get_job("J1").operations[0]
    assert light.get_realized_processing_time(
        first, "M1"
    ) != other.get_realized_processing_time(first, "M1")
    assert len(set(factors)) > 1


def test_realized_time_drives_benchmark_and_rl_without_changing_reset_observation():
    config = ScenarioConfig(
        job_count=1,
        machine_count=1,
        min_operations=1,
        max_operations=1,
        min_processing_time=10,
        max_processing_time=10,
        max_release_time=0,
    )
    stressed = replace(config, processing_time_uncertainty=0.4)
    control = FactorySchedulingEnv(config)
    uncertain = FactorySchedulingEnv(stressed)
    control_observation, _ = control.reset(seed=config.seed)
    observation, _ = uncertain.reset(seed=config.seed)
    np.testing.assert_array_equal(observation, control_observation)

    operation = uncertain.engine.factory.get_job("J1").current_operation
    duration = uncertain.engine.get_realized_processing_time(operation, "M1")
    assert duration != operation.get_processing_time("M1")

    results = run_benchmark(stressed)
    assert [result.scheduler for result in results] == ["FIFO", "SPT", "EDD"]
    assert [result.makespan for result in results] == [duration] * 3
    assert uncertain.action_masks().tolist() == [True]
    _, _, terminated, truncated, info = uncertain.step(0)
    assert terminated and not truncated
    assert info["metrics"]["makespan"] == duration
    assert uncertain.engine.factory.get_machine("M1").total_busy_time == duration
