from dataclasses import FrozenInstanceError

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
from factory_sim.factory import Factory
from factory_sim.job import Job
from factory_sim.machine import Machine
from factory_sim.operation import Operation
from factory_sim.simulation import SimulationEngine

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
    combined: bool = False,
) -> SchedulingRunner:
    """Create a deterministic scheduling runner."""

    settings = ScenarioSettings(
        seed=seed,
        processing_time_uncertainty=(
            0.20 if combined else 0.0
        ),
        breakdown=(
            BreakdownConfig(
                machine_id="M1",
                breakdown_time=25.0,
                repair_time=5.0,
            )
            if combined
            else None
        ),
        setup=(
            SetupConfig(
                family_count=3,
                time_scale=1.0,
            )
            if combined
            else None
        ),
    )

    return SchedulingRunner(
        engine=create_simulation(settings),
        scheduler=scheduler_class(),
    )


def execute_incrementally(
    runner: SchedulingRunner,
) -> None:
    """Execute incremental scheduling safely."""

    runner.start()

    for _ in range(MAX_STEPS):
        if runner.is_done:
            return

        runner.step()

    if not runner.is_done:
        pytest.fail(
            "Maximum incremental step count exceeded."
        )


def test_initial_decision_history():
    runner = create_runner()

    assert runner.decision_history == ()
    assert runner.decision_count == 0


def test_start_does_not_record_decisions():
    runner = create_runner()

    runner.start()

    assert runner.decision_history == ()
    assert runner.decision_count == 0


def test_single_operation_decision():
    factory = Factory("F1")

    factory.add_machine(Machine("M1"))

    factory.add_job(
        Job(
            "J1",
            0.0,
            30.0,
            [Operation("O1", {"M1": 10.0})],
        )
    )

    runner = SchedulingRunner(
        SimulationEngine(factory),
        FIFOScheduler(),
    )

    runner.run()

    assert runner.decision_count == 1

    record = runner.decision_history[0]

    assert record.simulation_time == 0.0

    assert record.decision.job_id == "J1"
    assert record.decision.operation_id == "O1"
    assert record.decision.machine_id == "M1"


def test_decision_history_is_tuple():
    runner = create_runner()

    runner.run()

    assert isinstance(
        runner.decision_history,
        tuple,
    )


def test_decision_record_is_immutable():
    runner = create_runner()

    runner.run()

    record = runner.decision_history[0]

    with pytest.raises(FrozenInstanceError):
        record.simulation_time = 100.0

def test_decision_snapshot_is_independent():
    runner = create_runner()

    snapshot = runner.decision_history

    runner.run()

    assert snapshot == ()
    assert runner.decision_count > 0


def test_decision_history_is_monotonic():
    runner = create_runner()

    execute_incrementally(runner)

    timestamps = [
        record.simulation_time
        for record in runner.decision_history
    ]

    assert timestamps
    assert timestamps == sorted(timestamps)


@pytest.mark.parametrize(
    "scheduler_class",
    SCHEDULERS,
)
def test_decision_count_matches_operations(
    scheduler_class,
):
    runner = create_runner(scheduler_class)

    runner.run()

    expected_count = sum(
        len(job.operations)
        for job in runner.engine.factory.jobs.values()
    )

    assert runner.decision_count == expected_count


@pytest.mark.parametrize(
    "scheduler_class",
    SCHEDULERS,
)
def test_decisions_match_operation_events(
    scheduler_class,
):
    runner = create_runner(scheduler_class)

    runner.run()

    decisions = [
        (
            record.decision.job_id,
            record.decision.operation_id,
            record.decision.machine_id,
        )
        for record in runner.decision_history
    ]

    events = [
        (
            event["job_id"],
            event["operation_id"],
            event["machine_id"],
        )
        for event in runner.engine.event_log
        if event["event"] == "operation_started"
    ]

    assert sorted(decisions) == sorted(events)


@pytest.mark.parametrize(
    "scheduler_class",
    SCHEDULERS,
)
@pytest.mark.parametrize(
    "seed",
    SEEDS,
)
@pytest.mark.parametrize(
    "combined",
    [False, True],
)
def test_batch_incremental_decision_equivalence(
    scheduler_class,
    seed,
    combined,
):
    batch_runner = create_runner(
        scheduler_class,
        seed,
        combined,
    )

    incremental_runner = create_runner(
        scheduler_class,
        seed,
        combined,
    )

    batch_runner.run()

    execute_incrementally(
        incremental_runner
    )

    assert (
        batch_runner.decision_history
        == incremental_runner.decision_history
    )

    assert (
        batch_runner.decision_count
        == incremental_runner.decision_count
    )


def test_deadlock_records_no_decisions():
    factory = Factory("F1")

    factory.add_machine(Machine("M1"))

    factory.add_job(
        Job(
            "J1",
            0.0,
            30.0,
            [Operation("O1", {"M2": 10.0})],
        )
    )

    runner = SchedulingRunner(
        SimulationEngine(factory),
        FIFOScheduler(),
    )

    runner.start()

    with pytest.raises(
        RuntimeError,
        match="deadlock",
    ):
        runner.step()

    assert runner.decision_count == 0
    assert runner.decision_history == ()