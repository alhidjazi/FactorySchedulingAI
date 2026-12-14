from dataclasses import replace

import numpy as np
import pytest

from experiments.scenarios import (
    ScenarioConfig,
    SequenceDependentSetup,
    build_simulation,
)
from factory_sim.factory import Factory
from factory_sim.job import Job
from factory_sim.machine import Machine
from factory_sim.operation import Operation
from factory_sim.simulation import SimulationEngine
from rl_env.factory_env import FactorySchedulingEnv


def test_setup_is_seeded_and_preserves_nominal_workload_and_spaces():
    base = ScenarioConfig(seed=42_000)
    setup = replace(base, setup=SequenceDependentSetup())
    light = build_simulation(setup)
    repeat = build_simulation(setup)
    strong = build_simulation(
        replace(setup, setup=SequenceDependentSetup(time_scale=2))
    )
    nominal = build_simulation(base)
    assert light.factory == repeat.factory == strong.factory
    assert {
        op.setup_family for job in light.factory.jobs.values() for op in job.operations
    } == {"F1", "F2", "F3"}
    assert {
        job_id: (
            job.release_time,
            job.due_date,
            [op.processing_times for op in job.operations],
        )
        for job_id, job in light.factory.jobs.items()
    } == {
        job_id: (
            job.release_time,
            job.due_date,
            [op.processing_times for op in job.operations],
        )
        for job_id, job in nominal.factory.jobs.items()
    }
    for machine_id in light.factory.machines:
        for previous in setup.setup.families:
            for following in setup.setup.families:
                duration = light.get_setup_time(machine_id, previous, following)
                assert duration == repeat.get_setup_time(
                    machine_id, previous, following
                )
                assert 2 * duration == strong.get_setup_time(
                    machine_id, previous, following
                )
                assert duration == 0 if previous == following else 1 <= duration <= 3

    control_env = FactorySchedulingEnv(base)
    stressed_env = FactorySchedulingEnv(setup)
    control_obs, _ = control_env.reset(seed=base.seed)
    stressed_obs, _ = stressed_env.reset(seed=base.seed)
    np.testing.assert_array_equal(control_obs, stressed_obs)
    assert control_env.action_space == stressed_env.action_space


@pytest.mark.parametrize("outage_start", [None, 3, 6])
def test_directional_setup_occupies_machine_and_resumes_after_an_outage(outage_start):
    factory = Factory("test")
    machine = Machine("M1")
    factory.add_machine(machine)
    operations = [
        Operation(f"O{index}", {"M1": 2}, setup_family=family)
        for index, family in enumerate(("A", "B", "B", "A"))
    ]
    factory.add_job(
        Job(job_id="J1", release_time=0, due_date=20, operations=operations)
    )
    engine = SimulationEngine(
        factory, setup_times={("M1", "A", "B"): 4, ("M1", "B", "A"): 1}
    )
    if outage_start is not None:
        engine.schedule_breakdown("M1", outage_start, 5, fixed_outage=True)

    engine.schedule_job(
        "J1", {operation.operation_id: "M1" for operation in operations}
    )
    engine.run(until=2.5)
    assert machine.status.value == "setup"
    assert not machine.is_available
    engine.run()

    delay = 5 if outage_start is not None else 0
    first_setup_end = 6 if outage_start == 6 else 6 + delay
    assert [
        (event["event"], event["operation_id"], event["time"])
        for event in engine.event_log
        if event["event"].startswith("setup_")
    ] == [
        ("setup_started", "O1", 2),
        ("setup_completed", "O1", first_setup_end),
        ("setup_started", "O3", 10 + delay),
        ("setup_completed", "O3", 11 + delay),
    ]
    assert factory.get_job("J1").is_completed
    assert machine.total_setup_time == 5
    assert machine.total_busy_time == 8
    assert machine.total_down_time == delay
    assert machine.current_setup_family == "A"
    assert engine.current_time == 13 + delay
