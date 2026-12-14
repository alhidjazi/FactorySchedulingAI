import json

import pytest

from bridge.adapters.factory import SchedulerAdapterFactory
from bridge.model_registry import ModelRegistry
from bridge.schemas import (
    BreakdownConfig,
    ConfigurePayload,
    ScenarioSettings,
    SchedulerType,
    SetupConfig,
    SimulationStatus,
)
from bridge.simulation_controller import (
    InvalidStateTransition,
    SimulationController,
    SimulationControllerError,
)

SCHEDULERS = list(SchedulerType)

BASELINE_SCHEDULERS = [
    SchedulerType.FIFO,
    SchedulerType.SPT,
    SchedulerType.EDD,
]

MODEL_ID = "protocol_seed42_50k"

MAX_STEPS = 10000


@pytest.fixture(scope="module")
def registry():
    instance = ModelRegistry(device="cpu")

    try:
        yield instance
    finally:
        instance.clear_cache()


@pytest.fixture
def factory(registry):
    return SchedulerAdapterFactory(registry)


@pytest.fixture
def controller(factory):
    instance = SimulationController(
        adapter_factory=factory
    )

    try:
        yield instance
    finally:
        instance.close()


def create_configuration(
    scheduler: SchedulerType = SchedulerType.FIFO,
    seed: int = 42,
    combined: bool = False,
) -> ConfigurePayload:
    """Create a valid integration test configuration."""

    return ConfigurePayload(
        scheduler=scheduler,
        model_id=MODEL_ID,
        deterministic=True,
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


def require_model(registry, scheduler):
    """Skip real PPO tests if the checkpoint is unavailable."""

    if scheduler != SchedulerType.PPO:
        return

    available = {
        info.model_id
        for info in registry.list_models()
    }

    if MODEL_ID not in available:
        pytest.skip(
            f"Trained checkpoint unavailable: {MODEL_ID}"
        )


def execute_controller(controller, manual=False):
    """Execute a real simulation with a bounded step count."""

    results = []

    for _ in range(MAX_STEPS):
        if controller.is_finished:
            break

        result = (
            controller.step()
            if manual
            else controller.tick()
        )

        results.append(result)

    assert controller.status == SimulationStatus.COMPLETED
    assert results
    assert results[-1].terminated
    assert not results[-1].truncated

    return results


def execute_adapter(adapter):
    """Execute the reference adapter directly."""

    results = []

    for _ in range(MAX_STEPS):
        if adapter.is_done:
            break

        results.append(adapter.step())

    assert adapter.is_done
    assert results
    assert results[-1].terminated
    assert not results[-1].truncated

    return results


@pytest.mark.parametrize("scheduler", SCHEDULERS)
def test_real_controller_start(
    controller,
    registry,
    scheduler,
):
    require_model(registry, scheduler)

    controller.configure(
        create_configuration(scheduler)
    )

    assert controller.status == SimulationStatus.CONFIGURED
    assert controller.adapter is None

    controller.start()

    assert controller.status == SimulationStatus.RUNNING
    assert controller.adapter is not None
    assert controller.adapter.scheduler == scheduler
    assert controller.run_id is not None
    assert controller.step_count == 0
    assert controller.decision_count == 0
    assert controller.is_active

    state = controller.get_state()

    assert state["simulation_ready"]
    assert state["current_time"] >= 0


@pytest.mark.parametrize("scheduler", SCHEDULERS)
def test_real_controller_completion(
    controller,
    registry,
    scheduler,
):
    require_model(registry, scheduler)

    controller.configure(
        create_configuration(scheduler)
    )

    controller.start()

    results = execute_controller(controller)

    assert controller.is_finished
    assert not controller.is_active

    assert controller.step_count == len(results)

    assert controller.decision_count == sum(
        len(result.decisions)
        for result in results
    )

    assert controller.last_result is results[-1]

    assert results[-1].metrics is not None

    assert all(
        job.is_completed
        for job in controller.adapter.engine.factory.jobs.values()
    )


@pytest.mark.parametrize("scheduler", SCHEDULERS)
def test_real_pause_resume(
    controller,
    registry,
    scheduler,
):
    require_model(registry, scheduler)

    controller.configure(
        create_configuration(scheduler)
    )

    controller.start()
    controller.tick()
    controller.pause()

    previous_time = controller.current_time
    previous_steps = controller.step_count
    previous_decisions = controller.decision_count

    assert controller.status == SimulationStatus.PAUSED

    with pytest.raises(InvalidStateTransition):
        controller.tick()

    assert controller.current_time == previous_time
    assert controller.step_count == previous_steps
    assert controller.decision_count == previous_decisions

    controller.resume()

    assert controller.status == SimulationStatus.RUNNING

    execute_controller(controller)


@pytest.mark.parametrize("scheduler", SCHEDULERS)
def test_real_manual_step(
    controller,
    registry,
    scheduler,
):
    require_model(registry, scheduler)

    controller.configure(
        create_configuration(scheduler)
    )

    controller.start()
    controller.pause()

    result = controller.step()

    assert controller.step_count == 1

    assert result.current_time >= result.previous_time

    assert controller.status == SimulationStatus.PAUSED

    execute_controller(
        controller,
        manual=True,
    )


@pytest.mark.parametrize("scheduler", SCHEDULERS)
@pytest.mark.parametrize("paused", [False, True])
def test_real_stop(
    controller,
    registry,
    scheduler,
    paused,
):
    require_model(registry, scheduler)

    controller.configure(
        create_configuration(scheduler)
    )

    controller.start()
    controller.tick()

    if paused:
        controller.pause()

    previous_time = controller.current_time
    previous_steps = controller.step_count

    controller.stop()

    assert controller.status == SimulationStatus.STOPPED
    assert controller.is_finished
    assert not controller.is_active

    with pytest.raises(InvalidStateTransition):
        controller.tick()

    with pytest.raises(InvalidStateTransition):
        controller.step()

    assert controller.current_time == previous_time
    assert controller.step_count == previous_steps


@pytest.mark.parametrize("scheduler", SCHEDULERS)
def test_real_reset(
    controller,
    registry,
    scheduler,
):
    require_model(registry, scheduler)

    controller.configure(
        create_configuration(scheduler)
    )

    controller.start()
    controller.tick()

    adapter = controller.adapter

    controller.reset()

    assert controller.status == SimulationStatus.IDLE
    assert controller.adapter is None
    assert controller.configuration is None
    assert controller.run_id is None
    assert controller.last_result is None
    assert controller.step_count == 0
    assert controller.decision_count == 0
    assert controller.current_time == 0.0

    with pytest.raises(
        RuntimeError,
        match="closed",
    ):
        adapter.step()


@pytest.mark.parametrize("scheduler", SCHEDULERS)
def test_real_speed_configuration(
    controller,
    registry,
    scheduler,
):
    require_model(registry, scheduler)

    controller.configure(
        create_configuration(scheduler)
    )

    controller.set_speed(4.0)
    controller.start()

    assert controller.simulation_speed == 4.0

    controller.set_speed(8.0)

    assert controller.simulation_speed == 8.0

    controller.pause()
    controller.set_speed(2.0)

    assert controller.simulation_speed == 2.0

    state = controller.get_state()

    assert state["simulation_speed"] == 2.0

    controller.resume()

    execute_controller(controller)


@pytest.mark.parametrize("scheduler", SCHEDULERS)
def test_real_state_serialization(
    controller,
    registry,
    scheduler,
):
    require_model(registry, scheduler)

    controller.configure(
        create_configuration(scheduler)
    )

    controller.start()

    json.dumps(
        controller.get_state(),
        allow_nan=False,
    )

    results = execute_controller(controller)

    for result in results:
        json.dumps(
            result.to_dict(),
            allow_nan=False,
        )

    state = controller.get_state()

    encoded = json.dumps(
        state,
        allow_nan=False,
    )

    decoded = json.loads(encoded)

    assert decoded["status"] == "completed"

    assert decoded["metrics"] == results[-1].metrics

    assert (
        decoded["decision_count"]
        == controller.decision_count
    )


@pytest.mark.parametrize("scheduler", SCHEDULERS)
@pytest.mark.parametrize("combined", [False, True])
def test_controller_adapter_equivalence(
    controller,
    factory,
    registry,
    scheduler,
    combined,
):
    """Verify that the controller preserves adapter results."""

    require_model(registry, scheduler)

    configuration = create_configuration(
        scheduler=scheduler,
        combined=combined,
    )

    reference_adapter = factory(configuration)

    try:
        reference_adapter.initialize()

        reference_results = execute_adapter(
            reference_adapter
        )

        controller.configure(configuration)
        controller.start()

        controller_results = execute_controller(
            controller
        )

        assert len(controller_results) == len(
            reference_results
        )

        assert (
            controller.current_time
            == reference_adapter.engine.current_time
        )

        assert (
            controller_results[-1].metrics
            == reference_results[-1].metrics
        )

        assert [
            result.to_dict()
            for result in controller_results
        ] == [
            result.to_dict()
            for result in reference_results
        ]

        assert (
            controller.adapter.engine.event_log
            == reference_adapter.engine.event_log
        )

    finally:
        reference_adapter.close()


@pytest.mark.parametrize("scheduler", SCHEDULERS)
def test_controller_event_and_decision_stream(
    controller,
    registry,
    scheduler,
):
    require_model(registry, scheduler)

    controller.configure(
        create_configuration(scheduler)
    )

    controller.start()

    results = execute_controller(controller)

    decisions = [
        decision
        for result in results
        for decision in result.decisions
    ]

    events = [
        event
        for result in results
        for event in result.events
    ]

    expected_count = sum(
        len(job.operations)
        for job in controller.adapter.engine.factory.jobs.values()
    )

    assert len(decisions) == expected_count
    assert controller.decision_count == expected_count

    assert events == controller.adapter.engine.event_log

    assert all(
        decision.scheduler == scheduler
        for decision in decisions
    )


def test_reconfigure_with_different_scheduler(controller):
    controller.configure(
        create_configuration(SchedulerType.FIFO)
    )

    controller.start()
    controller.tick()

    previous_adapter = controller.adapter
    previous_run_id = controller.run_id

    controller.stop()

    controller.configure(
        create_configuration(SchedulerType.SPT)
    )

    assert controller.status == SimulationStatus.CONFIGURED

    with pytest.raises(
        RuntimeError,
        match="closed",
    ):
        previous_adapter.step()

    controller.start()

    assert controller.run_id != previous_run_id

    assert (
        controller.adapter.scheduler
        == SchedulerType.SPT
    )

    execute_controller(controller)


def test_controller_session_isolation(factory):
    first = SimulationController(factory)
    second = SimulationController(factory)

    try:
        first.configure(
            create_configuration(SchedulerType.FIFO)
        )

        second.configure(
            create_configuration(SchedulerType.EDD)
        )

        first.start()
        second.start()

        assert first.run_id != second.run_id

        assert first.adapter is not second.adapter

        assert (
            first.adapter.engine
            is not second.adapter.engine
        )

        first.tick()

        assert first.step_count == 1
        assert second.step_count == 0

        first.reset()

        assert second.status == SimulationStatus.RUNNING

        execute_controller(second)

    finally:
        first.close()
        second.close()


def test_unknown_ppo_model(controller):
    configuration = ConfigurePayload(
        scheduler=SchedulerType.PPO,
        model_id="unknown_integration_test_model",
    )

    controller.configure(configuration)

    with pytest.raises(
        SimulationControllerError,
        match="Failed to initialize simulation",
    ):
        controller.start()

    assert controller.status == SimulationStatus.ERROR
    assert controller.adapter is None
    assert controller.error_message is not None

    assert "Unknown model ID" in controller.error_message


def test_recover_after_model_loading_failure(controller):
    controller.configure(
        ConfigurePayload(
            scheduler=SchedulerType.PPO,
            model_id="unknown_integration_test_model",
        )
    )

    with pytest.raises(SimulationControllerError):
        controller.start()

    assert controller.status == SimulationStatus.ERROR

    controller.configure(
        create_configuration(SchedulerType.FIFO)
    )

    assert controller.error_message is None

    controller.start()

    execute_controller(controller)


def test_ppo_model_cache_reuse(
    controller,
    registry,
):
    require_model(
        registry,
        SchedulerType.PPO,
    )

    config = create_configuration(
        SchedulerType.PPO
    )

    controller.configure(config)
    controller.start()

    cached_count = registry.cached_model_count

    assert cached_count >= 1

    first_run_id = controller.run_id

    execute_controller(controller)

    controller.reset()

    controller.configure(config)
    controller.start()

    assert controller.run_id != first_run_id

    assert registry.cached_model_count == cached_count

    execute_controller(controller)


@pytest.mark.parametrize("scheduler", BASELINE_SCHEDULERS)
def test_scaled_controller_simulation(
    controller,
    scheduler,
):
    configuration = ConfigurePayload(
        scheduler=scheduler,
        scenario=ScenarioSettings(
            job_count=20,
            machine_count=5,
            seed=42,
            processing_time_uncertainty=0.20,
            breakdown=BreakdownConfig(
                machine_id="M1",
                breakdown_time=25.0,
                repair_time=5.0,
            ),
            setup=SetupConfig(
                family_count=3,
                time_scale=1.0,
            ),
        ),
    )

    controller.configure(configuration)
    controller.start()

    execute_controller(controller)

    factory = controller.adapter.engine.factory

    assert len(factory.jobs) == 20
    assert len(factory.machines) == 5

    assert all(
        job.is_completed
        for job in factory.jobs.values()
    )