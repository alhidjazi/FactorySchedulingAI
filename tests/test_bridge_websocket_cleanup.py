import gc
import weakref

import pytest
from fastapi.testclient import TestClient

from bridge.server import app
from bridge.simulation_controller import SimulationController

SCHEDULERS = ["FIFO", "SPT", "EDD", "PPO"]
MODEL_ID = "protocol_seed42_50k"


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def controller_refs(monkeypatch):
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


def send_command(websocket, command, payload=None):
    websocket.send_json(
        {
            "type": command,
            "request_id": command,
            "payload": payload or {},
        }
    )

    for _ in range(1000):
        message = websocket.receive_json()

        if message.get("request_id") == command:
            assert message["type"] != "error", message
            return message["payload"]

    pytest.fail(f"No response for command: {command}")


def start_simulation(websocket, scheduler):
    configured = send_command(
        websocket,
        "configure",
        {
            "scheduler": scheduler,
            "model_id": MODEL_ID,
            "deterministic": True,
            "simulation_speed": 0.1,
            "scenario": {"seed": 42},
        },
    )

    assert configured["status"] == "configured"

    started = send_command(websocket, "start")

    assert started["status"] == "running"
    assert started["simulation_ready"] is True

    return started


def assert_released(*references):
    gc.collect()

    for reference in references:
        assert reference() is None


def test_idle_disconnect_releases_controller(
    client,
    controller_refs,
):
    with client.websocket_connect("/ws") as websocket:
        connected = websocket.receive_json()

        assert connected["type"] == "connected"
        assert connected["payload"]["status"] == "idle"
        assert len(controller_refs) == 1
        assert controller_refs[0]() is not None

    assert_released(controller_refs[0])

    monitor = client.get("/api/v1/monitor").json()

    assert monitor["sessions"] == []


@pytest.mark.parametrize("scheduler", SCHEDULERS)
@pytest.mark.parametrize("paused", [False, True])
def test_disconnect_releases_simulation_resources(
    client,
    controller_refs,
    scheduler,
    paused,
):
    with client.websocket_connect("/ws") as websocket:
        websocket.receive_json()

        started = start_simulation(
            websocket,
            scheduler,
        )

        run_id = started["run_id"]

        if paused:
            state = send_command(websocket, "pause")
            assert state["status"] == "paused"

        controller = controller_refs[-1]()

        assert controller is not None
        assert controller.adapter is not None

        adapter_ref = weakref.ref(controller.adapter)
        engine_ref = weakref.ref(controller.adapter.engine)
        controller_ref = controller_refs[-1]

        del controller

    assert_released(
        controller_ref,
        adapter_ref,
        engine_ref,
    )

    monitor = client.get("/api/v1/monitor").json()

    assert monitor["sessions"] == []

    response = client.get(
        f"/api/v1/monitor/runs/{run_id}"
    )

    assert response.status_code == 200

    archived = response.json()

    assert archived["status"] == "stopped"
    assert archived["end_reason"] == "disconnected"
    assert archived["is_finished"] is True
    assert archived["is_active"] is False
    assert archived["connected"] is False


@pytest.mark.parametrize("scheduler", SCHEDULERS)
def test_repeated_connections_release_resources(
    client,
    controller_refs,
    scheduler,
):
    run_ids = set()
    resource_refs = []

    for _ in range(10):
        with client.websocket_connect("/ws") as websocket:
            websocket.receive_json()

            started = start_simulation(
                websocket,
                scheduler,
            )

            run_id = started["run_id"]

            assert run_id not in run_ids

            run_ids.add(run_id)

            send_command(websocket, "pause")

            controller = controller_refs[-1]()

            assert controller is not None

            resource_refs.extend(
                [
                    controller_refs[-1],
                    weakref.ref(controller.adapter),
                    weakref.ref(controller.adapter.engine),
                ]
            )

            del controller

        assert_released(*resource_refs)

        monitor = client.get("/api/v1/monitor").json()

        assert monitor["sessions"] == []

    assert len(run_ids) == 10
    assert len(controller_refs) == 10

    assert_released(*resource_refs)


@pytest.mark.parametrize("scheduler", SCHEDULERS)
def test_disconnect_preserves_other_session(
    client,
    controller_refs,
    scheduler,
):
    with client.websocket_connect("/ws") as second:
        second.receive_json()

        second_started = start_simulation(
            second,
            scheduler,
        )

        send_command(second, "pause")

        second_ref = controller_refs[-1]

        with client.websocket_connect("/ws") as first:
            first.receive_json()

            first_started = start_simulation(
                first,
                scheduler,
            )

            send_command(first, "pause")

            first_ref = controller_refs[-1]
            first_controller = first_ref()

            assert first_controller is not None

            first_engine_ref = weakref.ref(
                first_controller.adapter.engine
            )

            del first_controller

            assert (
                first_started["run_id"]
                != second_started["run_id"]
            )

        assert_released(
            first_ref,
            first_engine_ref,
        )

        assert second_ref() is not None

        state = send_command(second, "get_state")

        assert state["status"] == "paused"
        assert state["run_id"] == second_started["run_id"]

        stepped = send_command(second, "step")

        assert stepped["step_count"] == 1

    assert_released(second_ref)


def test_disconnect_preserves_shared_ppo_cache(
    client,
    controller_refs,
):
    registry = app.state.model_registry

    assert registry.cached_model_count == 0

    with client.websocket_connect("/ws") as websocket:
        websocket.receive_json()

        start_simulation(websocket, "PPO")

        send_command(websocket, "pause")

        controller = controller_refs[-1]()

        assert controller is not None

        model_ref = weakref.ref(controller.adapter._model)

        assert model_ref() is not None
        assert registry.cached_model_count == 1

        del controller

    assert_released(controller_refs[-1])

    assert registry.cached_model_count == 1
    assert model_ref() is not None

    with client.websocket_connect("/ws") as websocket:
        websocket.receive_json()

        start_simulation(websocket, "PPO")

        send_command(websocket, "pause")

        controller = controller_refs[-1]()

        assert controller is not None
        assert controller.adapter._model is model_ref()

        del controller

    assert_released(controller_refs[-1])

    assert registry.cached_model_count == 1
    assert model_ref() is not None