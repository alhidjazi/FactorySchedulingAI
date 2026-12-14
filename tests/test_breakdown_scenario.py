from dataclasses import replace

import pytest

from baselines.fifo import FIFOScheduler
from baselines.runner import SchedulingRunner
from experiments.benchmark import run_benchmark
from experiments.scenarios import (
    MachineBreakdown,
    ScenarioConfig,
    build_factory,
    build_simulation,
)
from rl_env.factory_env import FactorySchedulingEnv


def test_breakdown_preserves_generated_jobs():
    config = ScenarioConfig(seed=40_000)
    stressed = replace(config, breakdown=MachineBreakdown("M2", 25, 5))
    assert build_factory(stressed) == build_factory(config)


@pytest.mark.parametrize(
    ("start", "first_completion", "second_start"),
    [(0, 15, 15), (4, 15, 15), (10, 10, 15), (12, 10, 17)],
)
def test_baselines_wait_for_outage_and_preserve_processing(
    start, first_completion, second_start
):
    # J2 is released at 11. The last case needs a later release to keep M1 idle at 12.
    config = ScenarioConfig(
        job_count=2,
        machine_count=1,
        min_operations=1,
        max_operations=1,
        min_processing_time=10,
        max_processing_time=10,
        max_release_time=0,
        breakdown=MachineBreakdown("M1", start, 5),
    )
    engine = build_simulation(config)
    engine.factory.get_job("J2").release_time = 13 if start == 12 else 11

    SchedulingRunner(engine, FIFOScheduler()).run()

    assert [
        (event["event"], event["time"])
        for event in engine.event_log
        if event["event"] in {"machine_breakdown", "repair_completed"}
    ] == [("machine_breakdown", start), ("repair_completed", start + 5)]
    assert [
        event["time"]
        for event in engine.event_log
        if event["event"] == "operation_completed"
    ] == [first_completion, second_start + 10]
    machine = engine.factory.get_machine("M1")
    assert machine.total_busy_time == 20
    assert machine.total_down_time == 5


def test_benchmark_uses_outage_for_every_scheduler():
    config = ScenarioConfig(
        job_count=1,
        machine_count=1,
        min_operations=1,
        max_operations=1,
        min_processing_time=10,
        max_processing_time=10,
        max_release_time=0,
        breakdown=MachineBreakdown("M1", 4, 5),
    )
    results = run_benchmark(config)
    assert len(results) == 3
    assert all(result.makespan == 15 for result in results)


def test_rl_masks_idle_down_machine_and_resumes_running_operation():
    config = ScenarioConfig(
        job_count=2,
        machine_count=2,
        min_operations=1,
        max_operations=1,
        min_processing_time=10,
        max_processing_time=10,
        max_release_time=0,
        breakdown=MachineBreakdown("M1", 0, 5),
    )
    with_outage = FactorySchedulingEnv(config)
    with_outage.reset(seed=config.seed)
    assert with_outage.action_masks().tolist() == [False, True, False, True]
    _, _, _, _, info = with_outage.step(0)
    assert info["invalid_action"]
    _, _, terminated, truncated, _ = with_outage.step(1)
    assert not terminated and not truncated
    assert with_outage.engine.current_time == 5
    assert with_outage.action_masks().tolist() == [False, False, True, False]
    _, _, terminated, truncated, info = with_outage.step(2)
    assert terminated and not truncated
    assert info["metrics"]["makespan"] == 15

    one_machine = replace(config, job_count=1, machine_count=1)
    interrupted = FactorySchedulingEnv(
        replace(one_machine, breakdown=MachineBreakdown("M1", 4, 5))
    )
    interrupted.reset(seed=config.seed)
    _, _, terminated, truncated, info = interrupted.step(0)
    assert terminated and not truncated
    assert info["metrics"]["makespan"] == 15
    assert interrupted.engine.factory.get_machine("M1").total_busy_time == 10
