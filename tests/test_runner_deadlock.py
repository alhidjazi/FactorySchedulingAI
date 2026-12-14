import pytest

from baselines.fifo import FIFOScheduler
from baselines.runner import SchedulingRunner
from factory_sim.factory import Factory
from factory_sim.job import Job
from factory_sim.machine import Machine
from factory_sim.operation import Operation
from factory_sim.simulation import SimulationEngine


def create_deadlock_factory(
    release_time: float = 0.0,
) -> Factory:
    """Create a factory with an infeasible operation."""

    factory = Factory("F1")

    factory.add_machine(Machine("M1"))

    factory.add_job(
        Job(
            "J1",
            release_time,
            30.0,
            [Operation("O1", {"M2": 10.0})],
        )
    )

    return factory


def test_incremental_runner_detects_deadlock():
    factory = create_deadlock_factory()

    engine = SimulationEngine(factory)

    runner = SchedulingRunner(
        engine,
        FIFOScheduler(),
    )

    runner.start()

    with pytest.raises(
        RuntimeError,
        match="deadlock",
    ):
        runner.step()

    assert runner.is_started
    assert not runner.is_done

    assert not factory.get_job("J1").is_completed


def test_incremental_deadlock_after_job_release():
    factory = create_deadlock_factory(
        release_time=10.0
    )

    engine = SimulationEngine(factory)

    runner = SchedulingRunner(
        engine,
        FIFOScheduler(),
    )

    runner.start()

    runner.step()

    assert engine.current_time == 0.0
    assert not runner.is_done

    with pytest.raises(
        RuntimeError,
        match="deadlock",
    ):
        runner.step()

    assert engine.current_time == 10.0
    assert not runner.is_done


def test_batch_deadlock_does_not_mark_completion():
    factory = create_deadlock_factory()

    engine = SimulationEngine(factory)

    runner = SchedulingRunner(
        engine,
        FIFOScheduler(),
    )

    with pytest.raises(
        RuntimeError,
        match="deadlock",
    ):
        runner.run()

    assert runner.is_started
    assert not runner.is_done


def test_incremental_deadlock_records_no_operations():
    factory = create_deadlock_factory()

    engine = SimulationEngine(factory)

    runner = SchedulingRunner(
        engine,
        FIFOScheduler(),
    )

    runner.start()

    with pytest.raises(
        RuntimeError,
        match="deadlock",
    ):
        runner.step()

    assert engine.event_log == []
