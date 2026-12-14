import json

import pytest
from pydantic import ValidationError

from bridge.adapters.base import (
    AdapterStepResult,
    AgentDecision,
    SchedulerAdapter,
)
from bridge.schemas import (
    ConfigurePayload,
    SchedulerType,
    SimulationStatus,
)
from bridge.simulation_controller import (
    InvalidStateTransition,
    SimulationController,
    SimulationControllerError,
)
from experiments.scenarios import ScenarioConfig, build_simulation


class FakeAdapter(SchedulerAdapter):
    """Deterministic adapter for controller unit tests."""

    def __init__(
        self,
        configuration,
        max_steps=3,
        fail_initialize=False,
        fail_step=False,
        truncate=False,
    ):
        self._scheduler = configuration.scheduler
        self._engine = build_simulation(ScenarioConfig())

        self._done = False
        self._steps = 0
        self._max_steps = max_steps

        self.initialized = False
        self.closed = False

        self.fail_initialize = fail_initialize
        self.fail_step = fail_step
        self.truncate = truncate

    @property
    def scheduler(self):
        return self._scheduler

    @property
    def engine(self):
        return self._engine

    @property
    def is_done(self):
        return self._done

    def initialize(self):
        if self.fail_initialize:
            raise RuntimeError("Initialization failed.")

        self.initialized = True

    def step(self):
        if self.fail_step:
            raise RuntimeError("Step failed.")

        if not self.initialized or self.closed:
            raise RuntimeError("Adapter is unavailable.")

        if self._done:
            raise RuntimeError("Adapter already completed.")

        previous_time = self._engine.current_time

        self._engine.env.run(
            until=previous_time + 1.0
        )

        self._steps += 1

        self._done = (
            self._steps >= self._max_steps
            or self.truncate
        )

        terminated = self._done and not self.truncate

        decision = AgentDecision(
            scheduler=self._scheduler,
            simulation_time=previous_time,
            job_id="J1",
            operation_id="J1_O1",
            machine_id="M1",
        )

        return AdapterStepResult(
            previous_time=previous_time,
            current_time=self._engine.current_time,
            terminated=terminated,
            truncated=self.truncate,
            decisions=(decision,),
            metrics=(
                {"makespan": self._engine.current_time}
                if terminated
                else None
            ),
            info=(
                {"termination_reason": "deadlock"}
                if self.truncate
                else {}
            ),
        )

    def close(self):
        self.closed = True


@pytest.fixture
def controller():
    instance = SimulationController(
        adapter_factory=FakeAdapter
    )

    yield instance

    instance.close()


@pytest.fixture
def configured_controller(controller):
    controller.configure(
        ConfigurePayload(scheduler="FIFO")
    )

    return controller


@pytest.fixture
def running_controller(configured_controller):
    configured_controller.start()

    return configured_controller


def test_initial_state(controller):
    assert controller.status == SimulationStatus.IDLE
    assert controller.configuration is None
    assert controller.adapter is None
    assert controller.run_id is None
    assert controller.step_count == 0
    assert controller.current_time == 0.0


@pytest.mark.parametrize(
    "scheduler",
    ["PPO", "FIFO", "SPT", "EDD"],
)
def test_configure_scheduler(controller, scheduler):
    controller.configure(
        ConfigurePayload(scheduler=scheduler)
    )

    assert controller.status == SimulationStatus.CONFIGURED
    assert controller.configuration.scheduler.value == scheduler
    assert controller.adapter is None


def test_configuration_is_copied(controller):
    config = ConfigurePayload(scheduler="FIFO")

    controller.configure(config)

    config.scenario.seed = 999

    assert controller.configuration.scenario.seed == 42


def test_start(configured_controller):
    configured_controller.start()

    assert configured_controller.status == SimulationStatus.RUNNING
    assert configured_controller.adapter.initialized
    assert configured_controller.run_id is not None
    assert configured_controller.is_active


def test_start_without_configuration(controller):
    with pytest.raises(InvalidStateTransition):
        controller.start()


def test_start_twice(running_controller):
    with pytest.raises(InvalidStateTransition):
        running_controller.start()


def test_pause(running_controller):
    running_controller.pause()

    assert running_controller.status == SimulationStatus.PAUSED


def test_resume(running_controller):
    running_controller.pause()
    running_controller.resume()

    assert running_controller.status == SimulationStatus.RUNNING


def test_pause_when_idle(controller):
    with pytest.raises(InvalidStateTransition):
        controller.pause()


def test_resume_when_running(running_controller):
    with pytest.raises(InvalidStateTransition):
        running_controller.resume()


def test_tick(running_controller):
    result = running_controller.tick()

    assert result.current_time == 1.0
    assert running_controller.current_time == 1.0
    assert running_controller.step_count == 1
    assert running_controller.decision_count == 1
    assert running_controller.last_result is result


def test_tick_when_paused(running_controller):
    running_controller.pause()

    with pytest.raises(InvalidStateTransition):
        running_controller.tick()


def test_manual_step(running_controller):
    running_controller.pause()

    result = running_controller.step()

    assert result.current_time == 1.0
    assert running_controller.step_count == 1
    assert running_controller.status == SimulationStatus.PAUSED


def test_manual_step_when_running(running_controller):
    with pytest.raises(InvalidStateTransition):
        running_controller.step()


def test_complete_simulation(running_controller):
    for _ in range(3):
        result = running_controller.tick()

    assert result.terminated
    assert not result.truncated

    assert (
        running_controller.status
        == SimulationStatus.COMPLETED
    )

    assert running_controller.step_count == 3
    assert running_controller.decision_count == 3
    assert running_controller.is_finished
    assert not running_controller.is_active
    assert result.metrics["makespan"] == 3.0


def test_complete_simulation_by_manual_step(
    running_controller,
):
    running_controller.pause()

    for _ in range(3):
        running_controller.step()

    assert (
        running_controller.status
        == SimulationStatus.COMPLETED
    )


def test_tick_after_completion(running_controller):
    for _ in range(3):
        running_controller.tick()

    with pytest.raises(InvalidStateTransition):
        running_controller.tick()


@pytest.mark.parametrize(
    "paused",
    [False, True],
)
def test_stop(running_controller, paused):
    if paused:
        running_controller.pause()

    running_controller.stop()

    assert running_controller.status == SimulationStatus.STOPPED
    assert running_controller.is_finished
    assert not running_controller.is_active


def test_reset(running_controller):
    adapter = running_controller.adapter

    running_controller.tick()
    running_controller.reset()

    assert adapter.closed
    assert running_controller.status == SimulationStatus.IDLE
    assert running_controller.adapter is None
    assert running_controller.configuration is None
    assert running_controller.run_id is None
    assert running_controller.step_count == 0
    assert running_controller.decision_count == 0
    assert running_controller.current_time == 0.0


def test_reset_idle(controller):
    controller.reset()

    assert controller.status == SimulationStatus.IDLE


def test_reconfigure_after_stop(running_controller):
    previous_adapter = running_controller.adapter

    running_controller.stop()

    running_controller.configure(
        ConfigurePayload(scheduler="EDD")
    )

    assert previous_adapter.closed
    assert running_controller.status == SimulationStatus.CONFIGURED
    assert running_controller.configuration.scheduler == SchedulerType.EDD


def test_reconfigure_while_running(running_controller):
    with pytest.raises(InvalidStateTransition):
        running_controller.configure(
            ConfigurePayload(scheduler="SPT")
        )


def test_unique_run_ids(running_controller):
    first_id = running_controller.run_id

    running_controller.reset()

    running_controller.configure(
        ConfigurePayload(scheduler="FIFO")
    )

    running_controller.start()

    assert running_controller.run_id != first_id


def test_set_speed(configured_controller):
    configured_controller.set_speed(4.0)

    assert configured_controller.simulation_speed == 4.0


@pytest.mark.parametrize(
    "speed",
    [0.0, -1.0, 21.0, float("inf")],
)
def test_invalid_speed(configured_controller, speed):
    with pytest.raises(ValidationError):
        configured_controller.set_speed(speed)

    assert configured_controller.simulation_speed == 1.0


def test_speed_without_configuration(controller):
    with pytest.raises(SimulationControllerError):
        controller.set_speed(2.0)


def test_state_serialization(running_controller):
    running_controller.tick()

    state = running_controller.get_state()

    assert state["status"] == "running"
    assert state["current_time"] == 1.0
    assert state["step_count"] == 1
    assert state["decision_count"] == 1
    assert state["simulation_ready"] is True

    json.dumps(state, allow_nan=False)


def test_initialization_failure():
    controller = SimulationController(
        adapter_factory=lambda config: FakeAdapter(
            config,
            fail_initialize=True,
        )
    )

    controller.configure(ConfigurePayload())

    with pytest.raises(SimulationControllerError):
        controller.start()

    assert controller.status == SimulationStatus.ERROR
    assert controller.error_message is not None
    assert controller.adapter is None


def test_step_failure():
    controller = SimulationController(
        adapter_factory=lambda config: FakeAdapter(
            config,
            fail_step=True,
        )
    )

    controller.configure(ConfigurePayload())
    controller.start()

    adapter = controller.adapter

    with pytest.raises(SimulationControllerError):
        controller.tick()

    assert controller.status == SimulationStatus.ERROR
    assert controller.adapter is None
    assert adapter.closed


def test_truncated_simulation():
    controller = SimulationController(
        adapter_factory=lambda config: FakeAdapter(
            config,
            truncate=True,
        )
    )

    try:
        controller.configure(ConfigurePayload())
        controller.start()

        result = controller.tick()

        assert result.truncated
        assert controller.status == SimulationStatus.ERROR
        assert controller.error_message == "deadlock"
        assert controller.is_finished

    finally:
        controller.close()


def test_close_releases_resources(running_controller):
    adapter = running_controller.adapter

    running_controller.close()

    assert adapter.closed
    assert running_controller.adapter is None
    assert running_controller.status == SimulationStatus.IDLE


def test_close_is_idempotent(running_controller):
    running_controller.close()
    running_controller.close()

    assert running_controller.status == SimulationStatus.IDLE
