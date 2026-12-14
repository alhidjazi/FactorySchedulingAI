import pytest

from baselines.edd import EDDScheduler
from baselines.fifo import FIFOScheduler
from baselines.runner import SchedulingRunner
from baselines.spt import SPTScheduler
from bridge.scenario_factory import create_simulation
from bridge.schemas import ScenarioSettings
from factory_sim.metrics import SimulationMetrics

SCHEDULERS = [
    FIFOScheduler,
    SPTScheduler,
    EDDScheduler,
]

SEEDS = [42, 123, 2026]

MAX_STEPS = 10000


def create_runner(
    scheduler_class=FIFOScheduler,
    seed: int = 42,
) -> SchedulingRunner:
    """Create a runner with a deterministic scenario."""

    settings = ScenarioSettings(seed=seed)

    engine = create_simulation(settings)

    return SchedulingRunner(
        engine=engine,
        scheduler=scheduler_class(),
    )


def run_incrementally(
    runner: SchedulingRunner,
) -> int:
    """Execute a runner incrementally with a safety limit."""

    runner.start()

    step_count = 0

    while not runner.is_done:
        if step_count >= MAX_STEPS:
            pytest.fail(
                "Incremental execution exceeded "
                "the maximum step count."
            )

        runner.step()

        step_count += 1

    return step_count


def test_initial_state():
    runner = create_runner()

    assert runner.is_started is False
    assert runner.is_done is False
    assert runner.engine.current_time == 0


def test_start():
    runner = create_runner()

    runner.start()

    assert runner.is_started is True
    assert runner.is_done is False


def test_start_does_not_advance_time():
    runner = create_runner()

    initial_time = runner.engine.current_time

    runner.start()

    assert runner.engine.current_time == initial_time


def test_start_does_not_execute_operations():
    runner = create_runner()

    runner.start()

    assert runner.engine.event_log == []


def test_start_twice():
    runner = create_runner()

    runner.start()

    with pytest.raises(
        RuntimeError,
        match="only be started once",
    ):
        runner.start()


def test_step_before_start():
    runner = create_runner()

    with pytest.raises(
        RuntimeError,
        match="has not been started",
    ):
        runner.step()


def test_step_returns_engine():
    runner = create_runner()

    runner.start()

    result = runner.step()

    assert result is runner.engine


def test_step_processes_current_timestamp():
    runner = create_runner()

    runner.start()

    next_time = runner.engine.env.peek()

    runner.step()

    assert runner.engine.current_time == next_time

    if not runner.is_done:
        assert runner.engine.env.peek() > next_time


def test_simulation_time_is_monotonic():
    runner = create_runner()

    runner.start()

    previous_time = runner.engine.current_time

    for _ in range(MAX_STEPS):
        if runner.is_done:
            break

        runner.step()

        current_time = runner.engine.current_time

        assert current_time >= previous_time

        previous_time = current_time

    assert runner.is_done


@pytest.mark.parametrize(
    "scheduler_class",
    SCHEDULERS,
)
def test_incremental_completion(scheduler_class):
    runner = create_runner(
        scheduler_class=scheduler_class
    )

    step_count = run_incrementally(runner)

    assert runner.is_started
    assert runner.is_done
    assert step_count > 0

    assert all(
        job.is_completed
        for job in runner.engine.factory.jobs.values()
    )


def test_step_after_completion():
    runner = create_runner()

    run_incrementally(runner)

    with pytest.raises(
        RuntimeError,
        match="already completed",
    ):
        runner.step()


def test_run_after_start():
    runner = create_runner()

    runner.start()

    with pytest.raises(
        RuntimeError,
        match="only be run once",
    ):
        runner.run()


def test_start_after_run():
    runner = create_runner()

    runner.run()

    with pytest.raises(
        RuntimeError,
        match="only be started once",
    ):
        runner.start()


def test_batch_execution_updates_runner_state():
    runner = create_runner()

    runner.run()

    assert runner.is_started
    assert runner.is_done


@pytest.mark.parametrize(
    "scheduler_class",
    SCHEDULERS,
)
@pytest.mark.parametrize(
    "seed",
    SEEDS,
)
def test_batch_incremental_time_equivalence(
    scheduler_class,
    seed,
):
    batch_runner = create_runner(
        scheduler_class,
        seed,
    )

    incremental_runner = create_runner(
        scheduler_class,
        seed,
    )

    batch_runner.run()

    run_incrementally(incremental_runner)

    assert (
        incremental_runner.engine.current_time
        == batch_runner.engine.current_time
    )


@pytest.mark.parametrize(
    "scheduler_class",
    SCHEDULERS,
)
@pytest.mark.parametrize(
    "seed",
    SEEDS,
)
def test_batch_incremental_event_log_equivalence(
    scheduler_class,
    seed,
):
    batch_runner = create_runner(
        scheduler_class,
        seed,
    )

    incremental_runner = create_runner(
        scheduler_class,
        seed,
    )

    batch_runner.run()

    run_incrementally(incremental_runner)

    assert (
        incremental_runner.engine.event_log
        == batch_runner.engine.event_log
    )


@pytest.mark.parametrize(
    "scheduler_class",
    SCHEDULERS,
)
@pytest.mark.parametrize(
    "seed",
    SEEDS,
)
def test_batch_incremental_metrics_equivalence(
    scheduler_class,
    seed,
):
    batch_runner = create_runner(
        scheduler_class,
        seed,
    )

    incremental_runner = create_runner(
        scheduler_class,
        seed,
    )

    batch_runner.run()

    run_incrementally(incremental_runner)

    batch_metrics = SimulationMetrics.calculate(
        batch_runner.engine
    )

    incremental_metrics = SimulationMetrics.calculate(
        incremental_runner.engine
    )

    assert incremental_metrics == batch_metrics


@pytest.mark.parametrize(
    "scheduler_class",
    SCHEDULERS,
)
def test_incremental_determinism(scheduler_class):
    first_runner = create_runner(
        scheduler_class,
        seed=42,
    )

    second_runner = create_runner(
        scheduler_class,
        seed=42,
    )

    first_steps = run_incrementally(first_runner)

    second_steps = run_incrementally(second_runner)

    assert first_steps == second_steps

    assert (
        first_runner.engine.event_log
        == second_runner.engine.event_log
    )

    assert (
        SimulationMetrics.calculate(first_runner.engine)
        == SimulationMetrics.calculate(second_runner.engine)
    )