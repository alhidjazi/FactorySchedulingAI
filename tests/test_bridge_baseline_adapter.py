import json
from dataclasses import asdict

import pytest

from baselines.edd import EDDScheduler
from baselines.fifo import FIFOScheduler
from baselines.runner import SchedulingRunner
from baselines.spt import SPTScheduler
from bridge.adapters.base import (
    AdapterStepResult,
    SchedulerAdapter,
)
from bridge.adapters.baseline import BaselineAdapter
from bridge.scenario_factory import create_simulation
from bridge.schemas import (
    BreakdownConfig,
    ConfigurePayload,
    ScenarioSettings,
    SchedulerType,
    SetupConfig,
)
from factory_sim.metrics import SimulationMetrics
from factory_sim.simulation import SimulationEngine

SCHEDULERS = [
    SchedulerType.FIFO,
    SchedulerType.SPT,
    SchedulerType.EDD,
]

SCHEDULER_CLASSES = {
    SchedulerType.FIFO: FIFOScheduler,
    SchedulerType.SPT: SPTScheduler,
    SchedulerType.EDD: EDDScheduler,
}

SEEDS = [42, 123, 2026]

MAX_STEPS = 10000


def create_configuration(
    scheduler: SchedulerType = SchedulerType.FIFO,
    seed: int = 42,
    combined: bool = False,
) -> ConfigurePayload:
    """Create a deterministic adapter configuration."""

    return ConfigurePayload(
        scheduler=scheduler,
        scenario=ScenarioSettings(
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
        ),
    )


@pytest.fixture
def adapter():
    instance = BaselineAdapter(
        create_configuration()
    )

    try:
        yield instance
    finally:
        instance.close()


def execute_adapter(
    adapter: BaselineAdapter,
) -> list[AdapterStepResult]:
    """Execute an initialized adapter until completion."""

    results = []

    for _ in range(MAX_STEPS):
        if adapter.is_done:
            break

        results.append(adapter.step())

    assert adapter.is_done, (
        "Maximum adapter step count exceeded."
    )

    return results


def test_adapter_implements_interface(adapter):
    assert isinstance(adapter, SchedulerAdapter)


@pytest.mark.parametrize(
    "scheduler",
    SCHEDULERS,
)
def test_supported_schedulers(scheduler):
    adapter = BaselineAdapter(
        create_configuration(scheduler)
    )

    try:
        assert adapter.scheduler == scheduler
    finally:
        adapter.close()


def test_rejects_ppo():
    with pytest.raises(
        ValueError,
        match="supports only",
    ):
        BaselineAdapter(
            ConfigurePayload(
                scheduler=SchedulerType.PPO
            )
        )


def test_initial_state(adapter):
    assert not adapter.is_done


def test_engine_before_initialization(adapter):
    with pytest.raises(
        RuntimeError,
        match="not initialized",
    ):
        _ = adapter.engine


def test_step_before_initialization(adapter):
    with pytest.raises(
        RuntimeError,
        match="not initialized",
    ):
        adapter.step()


def test_configuration_is_copied():
    configuration = create_configuration()

    adapter = BaselineAdapter(configuration)

    try:
        configuration.scheduler = SchedulerType.EDD
        configuration.scenario.seed = 123

        assert adapter.scheduler == SchedulerType.FIFO

        adapter.initialize()

        expected_engine = create_simulation(
            ScenarioSettings(seed=42)
        )

        assert [
            job.release_time
            for job in adapter.engine.factory.jobs.values()
        ] == [
            job.release_time
            for job in expected_engine.factory.jobs.values()
        ]

    finally:
        adapter.close()


def test_initialize(adapter):
    adapter.initialize()

    assert isinstance(
        adapter.engine,
        SimulationEngine,
    )

    assert adapter.engine.current_time == 0

    assert not adapter.is_done


def test_initialize_does_not_execute_operations(adapter):
    adapter.initialize()

    assert adapter.engine.event_log == []


def test_initialize_twice(adapter):
    adapter.initialize()

    with pytest.raises(
        RuntimeError,
        match="already initialized",
    ):
        adapter.initialize()


def test_step_returns_adapter_result(adapter):
    adapter.initialize()

    result = adapter.step()

    assert isinstance(
        result,
        AdapterStepResult,
    )


def test_step_time_consistency(adapter):
    adapter.initialize()

    results = execute_adapter(adapter)

    previous_time = 0.0

    for result in results:
        assert result.previous_time == previous_time

        assert (
            result.current_time
            >= result.previous_time
        )

        assert result.elapsed_time >= 0

        previous_time = result.current_time


@pytest.mark.parametrize(
    "scheduler",
    SCHEDULERS,
)
def test_adapter_completion(scheduler):
    adapter = BaselineAdapter(
        create_configuration(scheduler)
    )

    try:
        adapter.initialize()

        results = execute_adapter(adapter)

        assert results

        assert results[-1].terminated
        assert not results[-1].truncated
        assert results[-1].done

        assert all(
            job.is_completed
            for job in adapter.engine.factory.jobs.values()
        )

    finally:
        adapter.close()


def test_step_after_completion(adapter):
    adapter.initialize()

    execute_adapter(adapter)

    with pytest.raises(
        RuntimeError,
        match="already completed",
    ):
        adapter.step()


def test_metrics_only_on_completion(adapter):
    adapter.initialize()

    results = execute_adapter(adapter)

    for result in results[:-1]:
        assert result.metrics is None
        assert not result.done

    assert results[-1].metrics is not None


def test_final_metrics(adapter):
    adapter.initialize()

    results = execute_adapter(adapter)

    expected = asdict(
        SimulationMetrics.calculate(
            adapter.engine
        )
    )

    assert results[-1].metrics == expected


@pytest.mark.parametrize(
    "scheduler",
    SCHEDULERS,
)
def test_decision_stream(scheduler):
    adapter = BaselineAdapter(
        create_configuration(scheduler)
    )

    try:
        adapter.initialize()

        results = execute_adapter(adapter)

        decisions = [
            decision
            for result in results
            for decision in result.decisions
        ]

        expected_count = sum(
            len(job.operations)
            for job in adapter.engine.factory.jobs.values()
        )

        assert len(decisions) == expected_count

        operation_keys = [
            (
                decision.job_id,
                decision.operation_id,
            )
            for decision in decisions
        ]

        assert len(operation_keys) == len(
            set(operation_keys)
        )

        for decision in decisions:
            assert decision.scheduler == scheduler

            assert decision.action_index is None
            assert decision.action_mask is None
            assert decision.valid_action_count is None
            assert decision.reward is None
            assert decision.cumulative_reward is None
            assert decision.observation is None

    finally:
        adapter.close()


@pytest.mark.parametrize(
    "scheduler",
    SCHEDULERS,
)
def test_event_stream(scheduler):
    adapter = BaselineAdapter(
        create_configuration(scheduler)
    )

    try:
        adapter.initialize()

        results = execute_adapter(adapter)

        events = [
            event
            for result in results
            for event in result.events
        ]

        assert events == adapter.engine.event_log

    finally:
        adapter.close()


def test_event_payload_is_independent(adapter):
    adapter.initialize()

    results = execute_adapter(adapter)

    event = next(
        event
        for result in results
        for event in result.events
    )

    original_event = dict(
        adapter.engine.event_log[0]
    )

    event["event"] = "modified"

    assert (
        adapter.engine.event_log[0]
        == original_event
    )


def test_step_info_counters(adapter):
    adapter.initialize()

    results = execute_adapter(adapter)

    decision_count = 0
    event_count = 0

    for result in results:
        decision_count += len(result.decisions)
        event_count += len(result.events)

        assert (
            result.info["scheduler"]
            == SchedulerType.FIFO.value
        )

        assert (
            result.info["decision_count"]
            == decision_count
        )

        assert (
            result.info["event_count"]
            == event_count
        )


def test_json_serialization(adapter):
    adapter.initialize()

    results = execute_adapter(adapter)

    for result in results:
        payload = result.to_dict()

        encoded = json.dumps(
            payload,
            allow_nan=False,
        )

        decoded = json.loads(encoded)

        assert decoded["done"] == result.done

        assert (
            decoded["current_time"]
            == result.current_time
        )


def test_close_before_initialization(adapter):
    adapter.close()

    assert not adapter.is_done

    with pytest.raises(
        RuntimeError,
        match="closed",
    ):
        adapter.initialize()


def test_close_releases_engine(adapter):
    adapter.initialize()

    adapter.close()

    with pytest.raises(
        RuntimeError,
        match="not initialized",
    ):
        _ = adapter.engine


def test_close_is_idempotent(adapter):
    adapter.initialize()

    adapter.close()
    adapter.close()


def test_step_after_close(adapter):
    adapter.initialize()

    adapter.close()

    with pytest.raises(
        RuntimeError,
        match="closed",
    ):
        adapter.step()


def test_initialize_after_close(adapter):
    adapter.initialize()

    adapter.close()

    with pytest.raises(
        RuntimeError,
        match="closed",
    ):
        adapter.initialize()


@pytest.mark.parametrize(
    "scheduler",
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
def test_batch_adapter_equivalence(
    scheduler,
    seed,
    combined,
):
    """Verify identical batch and adapter results."""

    configuration = create_configuration(
        scheduler=scheduler,
        seed=seed,
        combined=combined,
    )

    batch_engine = create_simulation(
        configuration.scenario
    )

    batch_runner = SchedulingRunner(
        engine=batch_engine,
        scheduler=SCHEDULER_CLASSES[scheduler](),
    )

    batch_runner.run()

    adapter = BaselineAdapter(configuration)

    try:
        adapter.initialize()

        results = execute_adapter(adapter)

        assert (
            adapter.engine.current_time
            == batch_engine.current_time
        )

        assert (
            adapter.engine.event_log
            == batch_engine.event_log
        )

        assert results[-1].metrics == asdict(
            SimulationMetrics.calculate(
                batch_engine
            )
        )

        streamed_decisions = [
            (
                decision.simulation_time,
                decision.job_id,
                decision.operation_id,
                decision.machine_id,
            )
            for result in results
            for decision in result.decisions
        ]

        expected_decisions = [
            (
                record.simulation_time,
                record.decision.job_id,
                record.decision.operation_id,
                record.decision.machine_id,
            )
            for record in batch_runner.decision_history
        ]

        assert (
            streamed_decisions
            == expected_decisions
        )

        streamed_events = [
            event
            for result in results
            for event in result.events
        ]

        assert (
            streamed_events
            == batch_engine.event_log
        )

    finally:
        adapter.close()