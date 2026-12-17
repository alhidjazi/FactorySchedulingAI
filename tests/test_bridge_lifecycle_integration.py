"""End-to-end lifecycle tests for WebSocket and monitor APIs."""

import pytest
from fastapi.testclient import TestClient

from bridge.server import app


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def command(ws, kind, payload=None):
    ws.send_json({
        "type": kind,
        "request_id": kind,
        "payload": payload or {},
    })

    for _ in range(1000):
        message = ws.receive_json()

        if message["request_id"] == kind:
            assert message["type"] != "error", message
            return message["payload"]

    pytest.fail(f"No response for command: {kind}")


def until(ws, kind):
    for _ in range(1000):
        message = ws.receive_json()

        assert message["type"] != "error", message

        if message["type"] == kind:
            return message["payload"]

    pytest.fail(f"No event received: {kind}")


def configure(ws, speed=0.1):
    return command(
        ws,
        "configure",
        {
            "scheduler": "SPT",
            "simulation_speed": speed,
            "deterministic": True,
            "scenario": {
                "seed": 42,
            },
        },
    )


def get_run(client, run_id):
    response = client.get(
        f"/api/v1/monitor/runs/{run_id}"
    )

    assert response.status_code == 200

    return response.json()


def get_index(client):
    response = client.get("/api/v1/monitor")

    assert response.status_code == 200

    return response.json()


def assert_terminal_run(run, reason):
    assert run["status"] == "stopped"
    assert run["end_reason"] == reason
    assert run["is_finished"] is True
    assert run["is_active"] is False
    assert run["ended_at"] is not None


@pytest.mark.parametrize("paused", [False, True])
def test_disconnect_archives_terminal_run(
    client,
    paused,
):
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()

        configure(ws)

        run_id = command(ws, "start")["run_id"]

        if paused:
            command(ws, "pause")

    run = get_run(client, run_id)

    assert_terminal_run(run, "disconnected")
    assert run["connected"] is False
    assert get_index(client)["sessions"] == []


@pytest.mark.parametrize("paused", [False, True])
def test_reset_archives_terminal_run(
    client,
    paused,
):
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()

        configure(ws)

        run_id = command(ws, "start")["run_id"]

        if paused:
            command(ws, "pause")

        command(ws, "reset")

        run = get_run(client, run_id)
        state = command(ws, "get_state")

        assert_terminal_run(run, "reset")

        assert state["status"] == "idle"
        assert state["run_id"] is None
        assert state["is_active"] is False
        assert state["step_count"] == 0


@pytest.mark.parametrize("paused", [False, True])
def test_stop_preserves_terminal_run(
    client,
    paused,
):
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()

        configure(ws)

        run_id = command(ws, "start")["run_id"]

        if paused:
            command(ws, "pause")

        command(ws, "stop")

        state = command(ws, "get_state")
        run = get_run(client, run_id)

        assert_terminal_run(run, "stopped")

        assert state["status"] == "stopped"
        assert state["run_id"] == run_id
        assert state["is_finished"] is True

    archived = get_run(client, run_id)

    assert_terminal_run(archived, "stopped")
    assert archived["connected"] is False


def test_completed_run_survives_disconnect(client):
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()

        configure(ws, speed=20)

        run_id = command(ws, "start")["run_id"]

        completed = until(ws, "run_completed")

        before = get_run(client, run_id)

        assert before["metrics"] == completed["metrics"]

    after = get_run(client, run_id)

    assert after["status"] == "completed"
    assert after["end_reason"] == "completed"
    assert after["is_finished"] is True
    assert after["connected"] is False
    assert after["metrics"] == before["metrics"]
    assert after["current_time"] == before["current_time"]
    assert after["step_count"] == before["step_count"]


def test_reset_creates_independent_new_run(client):
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()

        configure(ws)

        first_id = command(ws, "start")["run_id"]

        command(ws, "pause")
        command(ws, "reset")

        configure(ws)

        second_id = command(ws, "start")["run_id"]

        command(ws, "pause")

        assert first_id != second_id

        first = get_run(client, first_id)
        second = get_run(client, second_id)

        assert_terminal_run(first, "reset")

        assert second["status"] == "paused"
        assert second["is_finished"] is False
        assert second["step_count"] == 0


def test_reconnect_creates_independent_session(client):
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()

        configure(ws)

        first_id = command(ws, "start")["run_id"]

        command(ws, "pause")

        first_session = get_run(
            client,
            first_id,
        )["session_id"]

    with client.websocket_connect("/ws") as ws:
        ws.receive_json()

        state = command(ws, "get_state")

        assert state["status"] == "idle"
        assert state["run_id"] is None

        configure(ws)

        second_id = command(ws, "start")["run_id"]

        command(ws, "pause")

        second = get_run(client, second_id)

        assert first_id != second_id
        assert first_session != second["session_id"]

        first = get_run(client, first_id)

        assert_terminal_run(first, "disconnected")
        assert first["connected"] is False


@pytest.mark.parametrize(
    "termination_action",
    ["reset", "disconnect"],
)
def test_interrupted_run_preserves_progress(
    client,
    termination_action,
):
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()

        configure(ws)

        run_id = command(ws, "start")["run_id"]

        command(ws, "pause")

        for _ in range(3):
            command(ws, "step")
            until(ws, "state_update")

        before = get_run(client, run_id)

        assert before["step_count"] == 3

        if termination_action == "reset":
            command(ws, "reset")

    after = get_run(client, run_id)

    reason = (
        "reset"
        if termination_action == "reset"
        else "disconnected"
    )

    assert_terminal_run(after, reason)

    for field in (
        "current_time",
        "step_count",
        "decision_count",
        "event_count",
        "decisions",
        "events",
        "samples",
        "metrics",
    ):
        assert after[field] == before[field], field