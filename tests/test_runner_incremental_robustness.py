from typing import Any

import pytest

from baselines.edd import EDDScheduler
from baselines.fifo import FIFOScheduler
from baselines.runner import SchedulingRunner
from baselines.spt import SPTScheduler
from bridge.scenario_factory import create_simulation
from bridge.schemas import (
    BreakdownConfig,
    ScenarioSettings,
    SetupConfig,
)
from factory_sim.metrics import SimulationMetrics

SCHEDULERS = [
    FIFOScheduler,
    SPTScheduler,
    EDDScheduler,
]

SEEDS = [42, 123, 2026]

MAX_STEPS = 10000

ROBUSTNESS_CASES: dict[str, dict[str, Any]] = {
    "machine_breakdown": {
        "breakdown": BreakdownConfig(
            machine_id="M1",
            breakdown_time=25.0,
            repair_time=5.0,
        ),
    },
    "processing_time_uncertainty": {
        "processing_time_uncertainty": 0.20,
    },
    "sequence_dependent_setup": {
        "setup": SetupConfig(
            family_count=3,
            time_scale=1.0,
        ),
    },
    "combined_robustness": {
        "processing_time_uncertainty": 0.20,
        "breakdown": BreakdownConfig(
            machine_id="M1",
            breakdown_time=25.0,
            repair_time=5.0,
        ),
        "setup": SetupConfig(
            family_count=3,
            time_scale=1.0,
        ),
    },
    "scaled_scenario": {
        "job_count": 20,
        "machine_count": 5,
    },
    "scaled_combined_robustness": {
        "job_count": 20,
        "machine_count": 5,
        "processing_time_uncertainty": 0.20,
        "breakdown": BreakdownConfig(
            machine_id="M1",
            breakdown_time=25.0,
            repair_time=5.0,
        ),
        "setup": SetupConfig(
            family_count=3,
            time_scale=1.0,
        ),
    },
}


def create_runner(
    scheduler_class,
    seed: int,
    scenario_name: str,
) -> SchedulingRunner:
    """Create a deterministic robustness scenario."""

    settings = ScenarioSettings(
        scenario_id=scenario_name,
        seed=seed,
        **ROBUSTNESS_CASES[scenario_name],
    )

    engine = create_simulation(settings)

    return SchedulingRunner(
        engine=engine,
        scheduler=scheduler_class(),
    )


def execute_incrementally(
    runner: SchedulingRunner,
) -> int:
    """Execute incrementally with a bounded step count."""

    runner.start()

    previous_time = runner.engine.current_time

    for step_count in range(1, MAX_STEPS + 1):
        runner.step()

        current_time = runner.engine.current_time

        assert current_time >= previous_time

        previous_time = current_time

        if runner.is_done:
            return step_count

    pytest.fail(
        "Incremental robustness execution "
        "exceeded the maximum step count."
    )


@pytest.mark.parametrize(
    "scenario_name",
    list(ROBUSTNESS_CASES),
)
@pytest.mark.parametrize(
    "scheduler_class",
    SCHEDULERS,
)
@pytest.mark.parametrize(
    "seed",
    SEEDS,
)
def test_robustness_batch_incremental_equivalence(
    scenario_name,
    scheduler_class,
    seed,
):
    """Verify identical results across execution modes."""

    batch_runner = create_runner(
        scheduler_class,
        seed,
        scenario_name,
    )

    incremental_runner = create_runner(
        scheduler_class,
        seed,
        scenario_name,
    )

    batch_runner.run()

    step_count = execute_incrementally(
        incremental_runner
    )

    assert batch_runner.is_done
    assert incremental_runner.is_done

    assert step_count > 0

    assert all(
        job.is_completed
        for job in batch_runner.engine.factory.jobs.values()
    )

    assert all(
        job.is_completed
        for job in incremental_runner.engine.factory.jobs.values()
    )

    assert (
        batch_runner.engine.current_time
        == incremental_runner.engine.current_time
    )

    assert (
        batch_runner.engine.event_log
        == incremental_runner.engine.event_log
    )

    batch_metrics = SimulationMetrics.calculate(
        batch_runner.engine
    )

    incremental_metrics = SimulationMetrics.calculate(
        incremental_runner.engine
    )

    assert batch_metrics == incremental_metrics


@pytest.mark.parametrize(
    "scenario_name",
    list(ROBUSTNESS_CASES),
)
@pytest.mark.parametrize(
    "scheduler_class",
    SCHEDULERS,
)
def test_robustness_incremental_determinism(
    scenario_name,
    scheduler_class,
):
    """Verify reproducibility of incremental execution."""

    first_runner = create_runner(
        scheduler_class,
        seed=42,
        scenario_name=scenario_name,
    )

    second_runner = create_runner(
        scheduler_class,
        seed=42,
        scenario_name=scenario_name,
    )

    first_steps = execute_incrementally(first_runner)

    second_steps = execute_incrementally(second_runner)

    assert first_steps == second_steps

    assert (
        first_runner.engine.current_time
        == second_runner.engine.current_time
    )

    assert (
        first_runner.engine.event_log
        == second_runner.engine.event_log
    )

    assert (
        SimulationMetrics.calculate(first_runner.engine)
        == SimulationMetrics.calculate(second_runner.engine)
    )


@pytest.mark.parametrize(
    "scheduler_class",
    SCHEDULERS,
)
def test_incremental_breakdown_events(scheduler_class):
    """Verify that breakdown and repair events are emitted."""

    runner = create_runner(
        scheduler_class,
        seed=42,
        scenario_name="machine_breakdown",
    )

    execute_incrementally(runner)

    event_types = {
        event["event"]
        for event in runner.engine.event_log
    }

    assert "machine_breakdown" in event_types
    assert "repair_started" in event_types
    assert "repair_completed" in event_types


@pytest.mark.parametrize(
    "scheduler_class",
    SCHEDULERS,
)
def test_incremental_setup_events(scheduler_class):
    """Verify that setup events are emitted."""

    runner = create_runner(
        scheduler_class,
        seed=42,
        scenario_name="sequence_dependent_setup",
    )

    execute_incrementally(runner)

    event_types = {
        event["event"]
        for event in runner.engine.event_log
    }

    assert "setup_started" in event_types
    assert "setup_completed" in event_types


@pytest.mark.parametrize(
    "scheduler_class",
    SCHEDULERS,
)
def test_incremental_scaled_completion(scheduler_class):
    """Verify completion of a larger factory scenario."""

    runner = create_runner(
        scheduler_class,
        seed=42,
        scenario_name="scaled_combined_robustness",
    )

    execute_incrementally(runner)

    factory = runner.engine.factory

    assert len(factory.jobs) == 20
    assert len(factory.machines) == 5

    assert all(
        job.is_completed
        for job in factory.jobs.values()
    )

    assert runner.is_done