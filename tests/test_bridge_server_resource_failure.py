"""WebSocket integration tests for real resource failures."""

import gc
import weakref
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sb3_contrib import MaskablePPO

from baselines.runner import SchedulingRunner
from bridge.server import app
from bridge.simulation_controller import SimulationController
from rl_env.factory_env import FactorySchedulingEnv

BASELINE_SCHEDULERS = ("FIFO", "SPT", "EDD")

MODEL_ID = "protocol_seed42_50k"

START_FAILURE = "Injected runner initialization failure."
STEP_FAILURE = "Injected runner step failure."
PPO_RESET_FAILURE = "Injected PPO environment reset failure."
PPO_INFERENCE_FAILURE = "Injected PPO model inference failure."
PPO_STEP_FAILURE = "Injected PPO environment step failure."
PPO_CLEANUP_FAILURE = "Injected PPO environment cleanup failure."


# ============================================================
# FIXTURES
# ============================================================


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def controller_refs(monkeypatch):
    """Track controllers without retaining strong references."""

    references = []
    original_init = SimulationController.__init__

    def tracked_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        references.append(weakref.ref(self))

    monkeypatch.setattr(
        SimulationController,
        "__init__",
        tracked_init,
    )

    return references


# ============================================================
# WEBSOCKET HELPERS
# ============================================================


def send_command(
    websocket,
    command,
    payload=None,
    *,
    expect_error=False,
):
    """Send a command and return its correlated response."""

    request_id = uuid4().hex

    websocket.send_json({
        "type": command,
        "request_id": request_id,
        "payload": payload or {},
    })

    for _ in range(1000):
        message = websocket.receive_json()

        if message.get("request_id") != request_id:
            continue

        if expect_error:
            assert message["type"] == "error", message
        else:
            assert message["type"] != "error", message

        return message["payload"]

    pytest.fail(f"No response for command: {command}")


def configure_simulation(websocket, scheduler):
    """Configure a deterministic simulation."""

    configured = send_command(
        websocket,
        "configure",
        {
            "scheduler": scheduler,
            "model_id": MODEL_ID,
            "deterministic": True,
            "simulation_speed": 0.1,
            "scenario": {
                "seed": 42,
            },
        },
    )

    assert configured["status"] == "configured"

    return configured


def start_paused_simulation(websocket, scheduler):
    """Start a real simulation and disable automatic ticks."""

    configure_simulation(websocket, scheduler)

    started = send_command(websocket, "start")

    assert started["status"] == "running"
    assert started["simulation_ready"] is True

    paused = send_command(websocket, "pause")

    assert paused["status"] == "paused"

    return paused


# ============================================================
# ASSERTION HELPERS
# ============================================================


def assert_released(*references):
    """Verify that resources are garbage collectible."""

    assert references

    gc.collect()

    for reference in references:
        assert reference() is None


def assert_error_state(state, expected_error):
    """Validate the terminal error state."""

    assert state["status"] == "error"
    assert state["is_finished"] is True
    assert state["is_active"] is False
    assert state["simulation_ready"] is False

    assert expected_error in state["error_message"]


def assert_simulation_failed(payload):
    """Validate the WebSocket error classification."""

    assert payload["code"] == "SIMULATION_FAILED"


def assert_failed_run(
    client,
    run_id,
    expected_error,
    *,
    connected=True,
):
    """Validate the failed run exposed by the monitor API."""

    assert run_id is not None

    response = client.get(
        f"/api/v1/monitor/runs/{run_id}"
    )

    assert response.status_code == 200

    archived = response.json()

    assert_error_state(archived, expected_error)

    assert archived["run_id"] == run_id
    assert archived["end_reason"] == "error"
    assert archived["ended_at"] is not None
    assert archived["connected"] is connected

    return archived


# ============================================================
# GROUP A: BASELINE RUNNER INITIALIZATION FAILURE
# ============================================================


@pytest.mark.parametrize("scheduler", BASELINE_SCHEDULERS)
def test_runner_initialization_failure(
    client,
    controller_refs,
    monkeypatch,
    scheduler,
):
    """A real runner initialization failure releases resources."""

    resource_refs = []
    original_start = SchedulingRunner.start

    def failing_start(self):
        original_start(self)

        resource_refs.extend([
            weakref.ref(self),
            weakref.ref(self.engine),
        ])

        raise RuntimeError(START_FAILURE)

    with client.websocket_connect("/ws") as websocket:
        connected = websocket.receive_json()

        assert connected["type"] == "connected"

        configure_simulation(websocket, scheduler)

        with monkeypatch.context() as patch:
            patch.setattr(
                SchedulingRunner,
                "start",
                failing_start,
            )

            error = send_command(
                websocket,
                "start",
                expect_error=True,
            )

        assert_simulation_failed(error)

        state = send_command(websocket, "get_state")

        assert_error_state(state, START_FAILURE)

        controller = controller_refs[-1]()

        assert controller is not None
        assert controller.adapter is None

        del controller

        assert len(resource_refs) == 2

        assert_released(*resource_refs)

        if state["run_id"] is not None:
            assert_failed_run(
                client,
                state["run_id"],
                START_FAILURE,
            )

        pong = send_command(websocket, "ping")

        assert isinstance(pong, dict)

    assert_released(
        controller_refs[-1],
        *resource_refs,
    )

    monitor = client.get("/api/v1/monitor").json()

    assert monitor["sessions"] == []


# ============================================================
# GROUP A: BASELINE RUNNER STEP FAILURE
# ============================================================


@pytest.mark.parametrize("scheduler", BASELINE_SCHEDULERS)
def test_runner_step_failure(
    client,
    controller_refs,
    monkeypatch,
    scheduler,
):
    """A real runner step failure releases simulation resources."""

    with client.websocket_connect("/ws") as websocket:
        connected = websocket.receive_json()

        assert connected["type"] == "connected"

        started = start_paused_simulation(
            websocket,
            scheduler,
        )

        run_id = started["run_id"]

        controller = controller_refs[-1]()

        assert controller is not None
        assert controller.adapter is not None

        adapter_ref = weakref.ref(controller.adapter)

        engine_ref = weakref.ref(
            controller.adapter.engine
        )

        runner_ref = weakref.ref(
            controller.adapter._runner
        )

        del controller

        def failing_step(self):
            raise RuntimeError(STEP_FAILURE)

        with monkeypatch.context() as patch:
            patch.setattr(
                SchedulingRunner,
                "step",
                failing_step,
            )

            error = send_command(
                websocket,
                "step",
                expect_error=True,
            )

        assert_simulation_failed(error)

        state = send_command(websocket, "get_state")

        assert_error_state(state, STEP_FAILURE)

        assert state["run_id"] == run_id

        assert (
            state["step_count"]
            == started["step_count"]
        )

        assert (
            state["decision_count"]
            == started["decision_count"]
        )

        controller = controller_refs[-1]()

        assert controller is not None
        assert controller.adapter is None

        del controller

        assert_released(
            adapter_ref,
            engine_ref,
            runner_ref,
        )

        archived = assert_failed_run(
            client,
            run_id,
            STEP_FAILURE,
        )

        ended_at = archived["ended_at"]

    assert_released(
        controller_refs[-1],
        adapter_ref,
        engine_ref,
        runner_ref,
    )

    archived = assert_failed_run(
        client,
        run_id,
        STEP_FAILURE,
        connected=False,
    )

    assert archived["ended_at"] == ended_at

    monitor = client.get("/api/v1/monitor").json()

    assert monitor["sessions"] == []


# ============================================================
# GROUP B: PPO RESOURCE HELPERS
# ============================================================


def capture_ppo_resources(controller_refs):
    """Capture PPO resources without retaining strong references."""

    controller = controller_refs[-1]()

    assert controller is not None

    adapter = controller.adapter

    assert adapter is not None
    assert adapter._env is not None
    assert adapter._model is not None
    assert adapter._observation is not None

    return {
        "adapter": weakref.ref(adapter),
        "engine": weakref.ref(adapter.engine),
        "environment": weakref.ref(adapter._env),
        "observation": weakref.ref(adapter._observation),
        "model": weakref.ref(adapter._model),
    }


def assert_ppo_resources_released(resources):
    """Verify adapter-owned resources are released."""

    assert_released(
        resources["adapter"],
        resources["engine"],
        resources["environment"],
        resources["observation"],
    )


def assert_ppo_model_preserved(resources, registry):
    """Verify the shared PPO model remains cached."""

    assert registry.cached_model_count == 1

    assert resources["model"]() is not None

    assert (
        registry._cache[MODEL_ID]
        is resources["model"]()
    )


def assert_controller_has_no_adapter(controller_refs):
    """Verify the failed controller no longer owns an adapter."""

    controller = controller_refs[-1]()

    assert controller is not None
    assert controller.adapter is None

# ============================================================
# B1: PPO ENVIRONMENT RESET FAILURE
# ============================================================


def test_ppo_environment_reset_failure(
    client,
    controller_refs,
    monkeypatch,
):
    """A real PPO reset failure releases initialized resources."""

    resource_refs = []
    original_reset = FactorySchedulingEnv.reset

    def failing_reset(self, *args, **kwargs):
        observation, _ = original_reset(
            self,
            *args,
            **kwargs,
        )

        resource_refs.extend([
            weakref.ref(self),
            weakref.ref(observation),
        ])

        raise RuntimeError(PPO_RESET_FAILURE)

    with client.websocket_connect("/ws") as websocket:
        connected = websocket.receive_json()

        assert connected["type"] == "connected"

        configure_simulation(websocket, "PPO")

        with monkeypatch.context() as patch:
            patch.setattr(
                FactorySchedulingEnv,
                "reset",
                failing_reset,
            )

            error = send_command(
                websocket,
                "start",
                expect_error=True,
            )

        assert_simulation_failed(error)

        state = send_command(websocket, "get_state")

        assert_error_state(
            state,
            PPO_RESET_FAILURE,
        )

        assert_controller_has_no_adapter(
            controller_refs
        )

        assert len(resource_refs) == 2

        assert_released(*resource_refs)

        if state["run_id"] is not None:
            assert_failed_run(
                client,
                state["run_id"],
                PPO_RESET_FAILURE,
            )

    assert_released(
        controller_refs[-1],
        *resource_refs,
    )

    monitor = client.get("/api/v1/monitor").json()

    assert monitor["sessions"] == []

# ============================================================
# B2: PPO MODEL INFERENCE FAILURE
# ============================================================


def test_ppo_model_inference_failure(
    client,
    controller_refs,
    monkeypatch,
):
    """A PPO inference failure preserves the shared model."""

    registry = app.state.model_registry

    with client.websocket_connect("/ws") as websocket:
        websocket.receive_json()

        started = start_paused_simulation(
            websocket,
            "PPO",
        )

        run_id = started["run_id"]

        resources = capture_ppo_resources(
            controller_refs
        )

        assert_ppo_model_preserved(
            resources,
            registry,
        )

        def failing_predict(self, *args, **kwargs):
            raise RuntimeError(
                PPO_INFERENCE_FAILURE
            )

        with monkeypatch.context() as patch:
            patch.setattr(
                MaskablePPO,
                "predict",
                failing_predict,
            )

            error = send_command(
                websocket,
                "step",
                expect_error=True,
            )

        assert_simulation_failed(error)

        state = send_command(websocket, "get_state")

        assert_error_state(
            state,
            PPO_INFERENCE_FAILURE,
        )

        assert state["run_id"] == run_id

        assert (
            state["step_count"]
            == started["step_count"]
        )

        assert_controller_has_no_adapter(
            controller_refs
        )

        assert_ppo_resources_released(resources)

        assert_ppo_model_preserved(
            resources,
            registry,
        )

        assert_failed_run(
            client,
            run_id,
            PPO_INFERENCE_FAILURE,
        )

    assert_released(controller_refs[-1])

    assert_ppo_resources_released(resources)

    assert_ppo_model_preserved(
        resources,
        registry,
    )

    assert_failed_run(
        client,
        run_id,
        PPO_INFERENCE_FAILURE,
        connected=False,
    )

# ============================================================
# B3: PPO ENVIRONMENT STEP FAILURE
# ============================================================


def test_ppo_environment_step_failure(
    client,
    controller_refs,
    monkeypatch,
):
    """A real environment step failure releases PPO resources."""

    registry = app.state.model_registry

    step_calls = []

    with client.websocket_connect("/ws") as websocket:
        websocket.receive_json()

        started = start_paused_simulation(
            websocket,
            "PPO",
        )

        run_id = started["run_id"]

        resources = capture_ppo_resources(
            controller_refs
        )

        def failing_step(self, action):
            step_calls.append(action)

            raise RuntimeError(PPO_STEP_FAILURE)

        with monkeypatch.context() as patch:
            patch.setattr(
                FactorySchedulingEnv,
                "step",
                failing_step,
            )

            error = send_command(
                websocket,
                "step",
                expect_error=True,
            )

        assert_simulation_failed(error)

        assert len(step_calls) == 1

        state = send_command(websocket, "get_state")

        assert_error_state(
            state,
            PPO_STEP_FAILURE,
        )

        assert state["run_id"] == run_id

        assert (
            state["step_count"]
            == started["step_count"]
        )

        assert (
            state["decision_count"]
            == started["decision_count"]
        )

        assert_controller_has_no_adapter(
            controller_refs
        )

        assert_ppo_resources_released(resources)

        assert_ppo_model_preserved(
            resources,
            registry,
        )

        assert_failed_run(
            client,
            run_id,
            PPO_STEP_FAILURE,
        )

    assert_released(controller_refs[-1])

    assert_ppo_resources_released(resources)

    assert_ppo_model_preserved(
        resources,
        registry,
    )

    assert_failed_run(
        client,
        run_id,
        PPO_STEP_FAILURE,
        connected=False,
    )

# ============================================================
# B4: PPO ENVIRONMENT CLEANUP FAILURE
# ============================================================


def test_ppo_environment_cleanup_failure(
    client,
    controller_refs,
    monkeypatch,
):
    """A cleanup failure must preserve the original error."""

    registry = app.state.model_registry

    close_calls = []

    with client.websocket_connect("/ws") as websocket:
        websocket.receive_json()

        started = start_paused_simulation(
            websocket,
            "PPO",
        )

        run_id = started["run_id"]

        resources = capture_ppo_resources(
            controller_refs
        )

        original_close = FactorySchedulingEnv.close

        def failing_step(self, action):
            raise RuntimeError(PPO_STEP_FAILURE)

        def failing_close(self):
            close_calls.append(
                weakref.ref(self)
            )

            original_close(self)

            raise RuntimeError(
                PPO_CLEANUP_FAILURE
            )

        with monkeypatch.context() as patch:
            patch.setattr(
                FactorySchedulingEnv,
                "step",
                failing_step,
            )

            patch.setattr(
                FactorySchedulingEnv,
                "close",
                failing_close,
            )

            error = send_command(
                websocket,
                "step",
                expect_error=True,
            )

            assert_simulation_failed(error)

            state = send_command(
                websocket,
                "get_state",
            )

            assert_error_state(
                state,
                PPO_STEP_FAILURE,
            )

            assert (
                PPO_CLEANUP_FAILURE
                in state["error_message"]
            )

            assert state["run_id"] == run_id

            assert_controller_has_no_adapter(
                controller_refs
            )

            assert len(close_calls) == 1

            assert_ppo_resources_released(
                resources
            )

            assert_ppo_model_preserved(
                resources,
                registry,
            )

            archived = assert_failed_run(
                client,
                run_id,
                PPO_STEP_FAILURE,
            )

            assert (
                PPO_CLEANUP_FAILURE
                in archived["error_message"]
            )

            ended_at = archived["ended_at"]

            reset = send_command(
                websocket,
                "reset",
            )

            assert reset["status"] == "idle"

            assert len(close_calls) == 1

    assert len(close_calls) == 1

    assert_released(
        controller_refs[-1],
        *close_calls,
    )

    assert_ppo_resources_released(resources)

    assert_ppo_model_preserved(
        resources,
        registry,
    )

    archived = assert_failed_run(
        client,
        run_id,
        PPO_STEP_FAILURE,
        connected=False,
    )

    assert archived["ended_at"] == ended_at

    assert (
        PPO_CLEANUP_FAILURE
        in archived["error_message"]
    )

# ============================================================
# GROUP C: RECOVERY AND ISOLATION HELPERS
# ============================================================


def capture_baseline_resources(controller_ref):
    """Capture baseline resources using weak references."""

    controller = controller_ref()

    assert controller is not None

    adapter = controller.adapter

    assert adapter is not None
    assert adapter.engine is not None
    assert adapter._runner is not None

    return (
        weakref.ref(adapter),
        weakref.ref(adapter.engine),
        weakref.ref(adapter._runner),
    )


def inject_runner_step_failure(websocket, monkeypatch):
    """Inject a failure into the real scheduling runner."""

    def failing_step(self):
        raise RuntimeError(STEP_FAILURE)

    with monkeypatch.context() as patch:
        patch.setattr(
            SchedulingRunner,
            "step",
            failing_step,
        )

        error = send_command(
            websocket,
            "step",
            expect_error=True,
        )

    assert_simulation_failed(error)

    state = send_command(websocket, "get_state")

    assert_error_state(state, STEP_FAILURE)

    return state


def inject_ppo_step_failure(websocket, monkeypatch):
    """Inject a failure into the real PPO environment."""

    def failing_step(self, action):
        raise RuntimeError(PPO_STEP_FAILURE)

    with monkeypatch.context() as patch:
        patch.setattr(
            FactorySchedulingEnv,
            "step",
            failing_step,
        )

        error = send_command(
            websocket,
            "step",
            expect_error=True,
        )

    assert_simulation_failed(error)

    state = send_command(websocket, "get_state")

    assert_error_state(state, PPO_STEP_FAILURE)

    return state


def assert_successful_step(websocket, previous_state):
    """Verify that a healthy simulation can advance."""

    state = send_command(websocket, "step")

    assert state["status"] == "paused"
    assert state["simulation_ready"] is True
    assert state["error_message"] is None

    assert state["run_id"] == previous_state["run_id"]

    assert (
        state["step_count"]
        == previous_state["step_count"] + 1
    )

    assert (
        state["current_time"]
        >= previous_state["current_time"]
    )

    return state

# ============================================================
# C1: BASELINE RECOVERY AFTER FAILURE
# ============================================================


def test_baseline_recovery_after_failure(
    client,
    controller_refs,
    monkeypatch,
):
    """Recover from a baseline failure on the same connection."""

    with client.websocket_connect("/ws") as websocket:
        websocket.receive_json()

        started = start_paused_simulation(
            websocket,
            "FIFO",
        )

        old_run_id = started["run_id"]

        controller_ref = controller_refs[-1]

        old_resources = capture_baseline_resources(
            controller_ref
        )

        failed = inject_runner_step_failure(
            websocket,
            monkeypatch,
        )

        assert failed["run_id"] == old_run_id

        assert_controller_has_no_adapter(
            controller_refs
        )

        assert_released(*old_resources)

        archived = assert_failed_run(
            client,
            old_run_id,
            STEP_FAILURE,
        )

        recovered = start_paused_simulation(
            websocket,
            "FIFO",
        )

        assert recovered["run_id"] != old_run_id
        assert recovered["error_message"] is None
        assert recovered["step_count"] == 0
        assert recovered["decision_count"] == 0

        assert len(controller_refs) == 1
        assert controller_refs[-1] is controller_ref

        new_resources = capture_baseline_resources(
            controller_ref
        )

        assert_successful_step(
            websocket,
            recovered,
        )

        assert_released(*old_resources)

        previous_run = assert_failed_run(
            client,
            old_run_id,
            STEP_FAILURE,
        )

        assert (
            previous_run["ended_at"]
            == archived["ended_at"]
        )

    assert_released(
        controller_ref,
        *old_resources,
        *new_resources,
    )

    assert_failed_run(
        client,
        old_run_id,
        STEP_FAILURE,
        connected=False,
    )

# ============================================================
# C2: PPO RECOVERY AFTER FAILURE
# ============================================================


def test_ppo_recovery_after_failure(
    client,
    controller_refs,
    monkeypatch,
):
    """Recover PPO without reloading the shared model."""

    registry = app.state.model_registry

    with client.websocket_connect("/ws") as websocket:
        websocket.receive_json()

        started = start_paused_simulation(
            websocket,
            "PPO",
        )

        old_run_id = started["run_id"]

        old_resources = capture_ppo_resources(
            controller_refs
        )

        failed = inject_ppo_step_failure(
            websocket,
            monkeypatch,
        )

        assert failed["run_id"] == old_run_id

        assert_controller_has_no_adapter(
            controller_refs
        )

        assert_ppo_resources_released(
            old_resources
        )

        assert_ppo_model_preserved(
            old_resources,
            registry,
        )

        recovered = start_paused_simulation(
            websocket,
            "PPO",
        )

        assert recovered["run_id"] != old_run_id
        assert recovered["error_message"] is None
        assert recovered["step_count"] == 0

        assert len(controller_refs) == 1

        new_resources = capture_ppo_resources(
            controller_refs
        )

        assert (
            new_resources["model"]()
            is old_resources["model"]()
        )

        assert_successful_step(
            websocket,
            recovered,
        )

        assert_ppo_resources_released(
            old_resources
        )

        assert_ppo_model_preserved(
            new_resources,
            registry,
        )

        assert_failed_run(
            client,
            old_run_id,
            PPO_STEP_FAILURE,
        )

    assert_released(controller_refs[-1])

    assert_ppo_resources_released(old_resources)
    assert_ppo_resources_released(new_resources)

    assert_ppo_model_preserved(
        new_resources,
        registry,
    )

    assert_failed_run(
        client,
        old_run_id,
        PPO_STEP_FAILURE,
        connected=False,
    )

# ============================================================
# C3: AUTOMATIC TICK FAILURE
# ============================================================


def test_automatic_tick_failure(
    client,
    controller_refs,
    monkeypatch,
):
    """An automatic tick failure stops the simulation safely."""

    tick_calls = []

    def failing_step(self):
        tick_calls.append(True)

        raise RuntimeError(STEP_FAILURE)

    with client.websocket_connect("/ws") as websocket:
        websocket.receive_json()

        started = start_paused_simulation(
            websocket,
            "FIFO",
        )

        run_id = started["run_id"]

        resources = capture_baseline_resources(
            controller_refs[-1]
        )

        send_command(
            websocket,
            "set_speed",
            {"simulation_speed": 4.0},
        )

        with monkeypatch.context() as patch:
            patch.setattr(
                SchedulingRunner,
                "step",
                failing_step,
            )

            resumed = send_command(
                websocket,
                "resume",
            )

            assert resumed["status"] == "running"

            for _ in range(1000):
                message = websocket.receive_json()

                if message["type"] == "error":
                    assert_simulation_failed(
                        message["payload"]
                    )
                    break
            else:
                pytest.fail(
                    "No automatic tick error received."
                )

            state = send_command(
                websocket,
                "get_state",
            )

            assert_error_state(
                state,
                STEP_FAILURE,
            )

            assert state["run_id"] == run_id

            assert (
                state["step_count"]
                == started["step_count"]
            )

            assert len(tick_calls) == 1

            assert_controller_has_no_adapter(
                controller_refs
            )

            assert_released(*resources)

            assert_failed_run(
                client,
                run_id,
                STEP_FAILURE,
            )

            send_command(websocket, "ping")

            current = send_command(
                websocket,
                "get_state",
            )

            assert_error_state(
                current,
                STEP_FAILURE,
            )

            assert len(tick_calls) == 1

    assert_released(
        controller_refs[-1],
        *resources,
    )

    assert_failed_run(
        client,
        run_id,
        STEP_FAILURE,
        connected=False,
    )

# ============================================================
# C4: MONITOR TERMINAL ERROR CONSISTENCY
# ============================================================


def test_monitor_terminal_error_consistency(
    client,
    controller_refs,
    monkeypatch,
):
    """Preserve failed run history across reset and disconnect."""

    with client.websocket_connect("/ws") as websocket:
        websocket.receive_json()

        started = start_paused_simulation(
            websocket,
            "SPT",
        )

        run_id = started["run_id"]

        assert_successful_step(
            websocket,
            started,
        )

        failed = inject_runner_step_failure(
            websocket,
            monkeypatch,
        )

        assert failed["step_count"] == 1

        before = assert_failed_run(
            client,
            run_id,
            STEP_FAILURE,
        )

        assert before["step_count"] == 1
        assert len(before["samples"]) == 1

        reset = send_command(
            websocket,
            "reset",
        )

        assert reset["status"] == "idle"
        assert reset["run_id"] is None
        assert reset["error_message"] is None
        assert reset["step_count"] == 0

        after = assert_failed_run(
            client,
            run_id,
            STEP_FAILURE,
        )

        preserved_fields = (
            "run_id",
            "status",
            "end_reason",
            "ended_at",
            "error_message",
            "current_time",
            "step_count",
            "decision_count",
            "event_count",
            "decisions",
            "events",
            "samples",
        )

        for field in preserved_fields:
            assert after[field] == before[field]

        assert after["revision"] >= before["revision"]

    assert_released(controller_refs[-1])

    disconnected = assert_failed_run(
        client,
        run_id,
        STEP_FAILURE,
        connected=False,
    )

    for field in preserved_fields:
        assert disconnected[field] == before[field]

    assert (
        disconnected["revision"]
        > after["revision"]
    )

    monitor = client.get("/api/v1/monitor").json()

    assert monitor["sessions"] == []

# ============================================================
# C5: REPEATED FAILURE CYCLES
# ============================================================


def test_repeated_failure_cycles(
    client,
    controller_refs,
    monkeypatch,
):
    """Repeated failures must not retain simulation resources."""

    registry = app.state.model_registry

    run_ids = set()
    all_resource_refs = []

    schedulers = (
        "FIFO",
        "SPT",
        "EDD",
        "PPO",
    )

    with client.websocket_connect("/ws") as websocket:
        websocket.receive_json()

        for _ in range(3):
            for scheduler in schedulers:
                started = start_paused_simulation(
                    websocket,
                    scheduler,
                )

                run_id = started["run_id"]

                assert run_id not in run_ids

                run_ids.add(run_id)

                if scheduler == "PPO":
                    resources = capture_ppo_resources(
                        controller_refs
                    )

                    all_resource_refs.extend([
                        resources["adapter"],
                        resources["engine"],
                        resources["environment"],
                        resources["observation"],
                    ])

                    failed = inject_ppo_step_failure(
                        websocket,
                        monkeypatch,
                    )

                    expected_error = PPO_STEP_FAILURE

                    assert_ppo_model_preserved(
                        resources,
                        registry,
                    )

                else:
                    resources = capture_baseline_resources(
                        controller_refs[-1]
                    )

                    all_resource_refs.extend(resources)

                    failed = inject_runner_step_failure(
                        websocket,
                        monkeypatch,
                    )

                    expected_error = STEP_FAILURE

                assert failed["run_id"] == run_id

                assert_controller_has_no_adapter(
                    controller_refs
                )

                assert_released(*all_resource_refs)

                assert_failed_run(
                    client,
                    run_id,
                    expected_error,
                )

                reset = send_command(
                    websocket,
                    "reset",
                )

                assert reset["status"] == "idle"

                assert_released(*all_resource_refs)

        assert len(controller_refs) == 1
        assert len(run_ids) == 12
        assert registry.cached_model_count == 1

    assert_released(
        controller_refs[-1],
        *all_resource_refs,
    )

    monitor = client.get("/api/v1/monitor").json()

    assert monitor["sessions"] == []

    failed_runs = [
        run
        for run in monitor["runs"]
        if run["run_id"] in run_ids
    ]

    assert len(failed_runs) == 12

    for run in failed_runs:
        assert run["status"] == "error"
        assert run["end_reason"] == "error"
        assert run["connected"] is False
        assert run["is_finished"] is True
        assert run["is_active"] is False

# ============================================================
# C6: CONCURRENT SESSION ISOLATION
# ============================================================


def test_concurrent_session_failure_isolation(
    client,
    controller_refs,
    monkeypatch,
):
    """A failed baseline session must not affect another session."""

    with client.websocket_connect("/ws") as healthy:
        healthy.receive_json()

        healthy_started = start_paused_simulation(
            healthy,
            "SPT",
        )

        healthy_ref = controller_refs[-1]

        healthy_resources = capture_baseline_resources(
            healthy_ref
        )

        with client.websocket_connect("/ws") as failing:
            failing.receive_json()

            failing_started = start_paused_simulation(
                failing,
                "FIFO",
            )

            failing_ref = controller_refs[-1]

            failing_resources = capture_baseline_resources(
                failing_ref
            )

            assert (
                failing_started["run_id"]
                != healthy_started["run_id"]
            )

            failed = inject_runner_step_failure(
                failing,
                monkeypatch,
            )

            assert (
                failed["run_id"]
                == failing_started["run_id"]
            )

            assert_released(*failing_resources)

            assert healthy_ref() is not None

            assert all(
                reference() is not None
                for reference in healthy_resources
            )

            healthy_state = send_command(
                healthy,
                "get_state",
            )

            assert (
                healthy_state["run_id"]
                == healthy_started["run_id"]
            )

            assert healthy_state["status"] == "paused"
            assert healthy_state["error_message"] is None

            assert_successful_step(
                healthy,
                healthy_state,
            )

            assert_failed_run(
                client,
                failing_started["run_id"],
                STEP_FAILURE,
            )

        assert_released(
            failing_ref,
            *failing_resources,
        )

        healthy_state = send_command(
            healthy,
            "get_state",
        )

        assert healthy_state["step_count"] == 1

        assert_successful_step(
            healthy,
            healthy_state,
        )

        monitor = client.get("/api/v1/monitor").json()

        assert len(monitor["sessions"]) == 1

    assert_released(
        healthy_ref,
        *healthy_resources,
    )

    monitor = client.get("/api/v1/monitor").json()

    assert monitor["sessions"] == []

# ============================================================
# C7: SHARED PPO MODEL CACHE PROTECTION
# ============================================================


def test_shared_ppo_cache_failure_isolation(
    client,
    controller_refs,
    monkeypatch,
):
    """A failed PPO session must preserve another PPO session."""

    registry = app.state.model_registry

    with client.websocket_connect("/ws") as healthy:
        healthy.receive_json()

        healthy_started = start_paused_simulation(
            healthy,
            "PPO",
        )

        healthy_ref = controller_refs[-1]

        healthy_resources = capture_ppo_resources(
            controller_refs
        )

        with client.websocket_connect("/ws") as failing:
            failing.receive_json()

            failing_started = start_paused_simulation(
                failing,
                "PPO",
            )

            failing_ref = controller_refs[-1]

            failing_resources = capture_ppo_resources(
                controller_refs
            )

            assert (
                healthy_resources["model"]()
                is failing_resources["model"]()
            )

            assert (
                healthy_resources["environment"]()
                is not failing_resources["environment"]()
            )

            assert (
                healthy_resources["engine"]()
                is not failing_resources["engine"]()
            )

            assert (
                healthy_resources["observation"]()
                is not failing_resources["observation"]()
            )

            assert registry.cached_model_count == 1

            original_step = FactorySchedulingEnv.step

            def selective_failure(self, action):
                if self is failing_resources["environment"]():
                    raise RuntimeError(PPO_STEP_FAILURE)

                return original_step(self, action)

            with monkeypatch.context() as patch:
                patch.setattr(
                    FactorySchedulingEnv,
                    "step",
                    selective_failure,
                )

                error = send_command(
                    failing,
                    "step",
                    expect_error=True,
                )

                assert_simulation_failed(error)

                failed = send_command(
                    failing,
                    "get_state",
                )

                assert_error_state(
                    failed,
                    PPO_STEP_FAILURE,
                )

                assert (
                    failed["run_id"]
                    == failing_started["run_id"]
                )

                assert_ppo_resources_released(
                    failing_resources
                )

                assert_ppo_model_preserved(
                    healthy_resources,
                    registry,
                )

                healthy_state = send_command(
                    healthy,
                    "get_state",
                )

                assert (
                    healthy_state["run_id"]
                    == healthy_started["run_id"]
                )

                assert healthy_state["status"] == "paused"
                assert healthy_state["error_message"] is None

                assert_successful_step(
                    healthy,
                    healthy_state,
                )

        assert_released(failing_ref)

        assert_ppo_resources_released(
            failing_resources
        )

        assert_ppo_model_preserved(
            healthy_resources,
            registry,
        )

        healthy_state = send_command(
            healthy,
            "get_state",
        )

        assert healthy_state["step_count"] == 1

        assert_successful_step(
            healthy,
            healthy_state,
        )

        assert_failed_run(
            client,
            failing_started["run_id"],
            PPO_STEP_FAILURE,
            connected=False,
        )

    assert_released(healthy_ref)

    assert_ppo_resources_released(
        healthy_resources
    )

    assert_ppo_model_preserved(
        healthy_resources,
        registry,
    )

    monitor = client.get("/api/v1/monitor").json()

    assert monitor["sessions"] == []