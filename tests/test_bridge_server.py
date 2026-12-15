import pytest
from fastapi.testclient import TestClient

from bridge.server import app


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_root_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_capabilities_endpoint(client):
    response = client.get("/api/v1/capabilities")

    assert response.status_code == 200

    data = response.json()

    assert data["schedulers"] == [
        "PPO", "FIFO", "SPT", "EDD"
    ]
    assert data["simulation_ready"] is False


def test_websocket_connection(client):
    with client.websocket_connect("/ws") as websocket:
        response = websocket.receive_json()

        assert response["type"] == "connected"
        assert response["payload"]["status"] == "idle"


def test_websocket_ping(client):
    with client.websocket_connect("/ws") as websocket:
        websocket.receive_json()

        websocket.send_json({
            "type": "ping",
            "request_id": "ping-001",
        })

        response = websocket.receive_json()

        assert response["type"] == "pong"
        assert response["request_id"] == "ping-001"


@pytest.mark.parametrize(
    "scheduler",
    ["PPO", "FIFO", "SPT", "EDD"],
)
def test_websocket_configuration(client, scheduler):
    with client.websocket_connect("/ws") as websocket:
        websocket.receive_json()

        websocket.send_json({
            "type": "configure",
            "request_id": "cfg-001",
            "payload": {
                "scheduler": scheduler,
                "scenario": {"seed": 123},
            },
        })

        response = websocket.receive_json()

        assert response["type"] == "configured"
        assert response["request_id"] == "cfg-001"

        configuration = response["payload"]["configuration"]

        assert configuration["scheduler"] == scheduler
        assert configuration["scenario"]["seed"] == 123


def test_websocket_invalid_json(client):
    with client.websocket_connect("/ws") as websocket:
        websocket.receive_json()

        websocket.send_text("invalid json")

        response = websocket.receive_json()

        assert response["type"] == "error"
        assert response["payload"]["code"] == "INVALID_JSON"

        # The connection must remain usable.
        websocket.send_json({"type": "ping"})

        assert websocket.receive_json()["type"] == "pong"


def test_websocket_invalid_configuration(client):
    with client.websocket_connect("/ws") as websocket:
        websocket.receive_json()

        websocket.send_json({
            "type": "configure",
            "payload": {"scheduler": "INVALID"},
        })

        response = websocket.receive_json()

        assert response["type"] == "error"
        assert response["payload"]["code"] == "INVALID_PAYLOAD"


def test_websocket_get_state(client):
    with client.websocket_connect("/ws") as websocket:
        websocket.receive_json()

        websocket.send_json({"type": "get_state"})

        response = websocket.receive_json()

        assert response["type"] == "state_update"
        assert response["payload"]["status"] == "idle"
        assert response["payload"]["configuration"] is None


def test_websocket_speed_without_configuration(client):
    with client.websocket_connect("/ws") as websocket:
        websocket.receive_json()

        websocket.send_json({
            "type": "set_speed",
            "payload": {"simulation_speed": 2.0},
        })

        response = websocket.receive_json()

        assert response["payload"]["code"] == "NOT_CONFIGURED"


def test_websocket_set_speed(client):
    with client.websocket_connect("/ws") as websocket:
        websocket.receive_json()

        websocket.send_json({"type": "configure"})
        websocket.receive_json()

        websocket.send_json({
            "type": "set_speed",
            "payload": {"simulation_speed": 4.0},
        })

        response = websocket.receive_json()

        assert response["type"] == "ack"
        assert response["payload"]["simulation_speed"] == 4.0

        websocket.send_json({"type": "get_state"})

        state = websocket.receive_json()["payload"]

        assert state["configuration"]["simulation_speed"] == 4.0


def test_websocket_reset(client):
    with client.websocket_connect("/ws") as websocket:
        websocket.receive_json()

        websocket.send_json({"type": "configure"})
        websocket.receive_json()

        websocket.send_json({"type": "reset"})

        response = websocket.receive_json()

        assert response["type"] == "ack"
        assert response["payload"]["status"] == "idle"

        websocket.send_json({"type": "get_state"})

        state = websocket.receive_json()["payload"]

        assert state["configuration"] is None


def test_websocket_start_without_configuration(client):
    with client.websocket_connect("/ws") as websocket:
        websocket.receive_json()

        websocket.send_json({"type": "start"})

        response = websocket.receive_json()

        assert response["type"] == "error"
        assert response["payload"]["code"] == "INVALID_STATE_TRANSITION"


def test_websocket_session_isolation(client):
    with (
        client.websocket_connect("/ws") as first,
        client.websocket_connect("/ws") as second,
    ):
        first.receive_json()
        second.receive_json()

        first.send_json({"type": "configure"})
        first.receive_json()

        second.send_json({"type": "get_state"})

        response = second.receive_json()

        assert response["payload"]["status"] == "idle"
        assert response["payload"]["configuration"] is None


def send_command(websocket, command, payload=None):
    """Return the command response, ignoring unsolicited stream messages."""

    websocket.send_json(
        {
            "type": command,
            "request_id": command,
            "payload": payload or {},
        }
    )

    for _ in range(1000):
        message = websocket.receive_json()
        if message["request_id"] == command:
            return message

    pytest.fail(f"No correlated response for {command}")


def receive_until(websocket, event_type):
    """Read an ordered batch up to a known event."""

    messages = []

    for _ in range(1000):
        message = websocket.receive_json()
        messages.append(message)
        if message["type"] == event_type:
            return messages
        if message["type"] == "error":
            pytest.fail(str(message))

    pytest.fail(f"Did not receive {event_type}")


def test_live_capabilities(client):
    data = client.get("/api/v1/capabilities").json()

    assert data["live_simulation_supported"] is True
    assert set(data["implemented_commands"]) == {
        "ping",
        "configure",
        "start",
        "pause",
        "resume",
        "step",
        "stop",
        "reset",
        "get_state",
        "set_speed",
    }
    assert isinstance(data["models"], list)
    assert data["base_tick_interval_seconds"] > 0


def test_websocket_binary_message(client):
    with client.websocket_connect("/ws") as websocket:
        websocket.receive_json()
        websocket.send_bytes(b"invalid")
        response = websocket.receive_json()

        assert response["type"] == "error"
        assert response["payload"]["code"] == "INVALID_MESSAGE"
        assert send_command(websocket, "ping")["type"] == "pong"


def test_live_manual_lifecycle(client):
    with client.websocket_connect("/ws") as websocket:
        websocket.receive_json()
        assert send_command(
            websocket,
            "configure",
            {"scheduler": "FIFO", "simulation_speed": 0.1},
        )["type"] == "configured"

        started = send_command(websocket, "start")
        assert started["type"] == "ack"
        assert started["payload"]["status"] == "running"
        assert started["payload"]["simulation_ready"]
        run_id = started["payload"]["run_id"]

        paused = send_command(websocket, "pause")
        assert paused["payload"]["status"] == "paused"
        assert paused["payload"]["step_count"] == 0

        stepped = send_command(websocket, "step")
        assert stepped["payload"]["step_count"] == 1
        assert stepped["payload"]["status"] == "paused"

        stream = receive_until(websocket, "state_update")
        assert stream[-1]["payload"]["run_id"] == run_id
        assert stream[-1]["payload"]["step_count"] == 1

        # No automatic step can run while paused.
        state = send_command(websocket, "get_state")["payload"]
        assert state["step_count"] == 1

        speed = send_command(
            websocket, "set_speed", {"simulation_speed": 0.2}
        )
        assert speed["payload"]["simulation_speed"] == 0.2

        resumed = send_command(websocket, "resume")
        assert resumed["payload"]["status"] == "running"

        stopped = send_command(websocket, "stop")
        assert stopped["payload"]["status"] == "stopped"

        reset = send_command(websocket, "reset")
        assert reset["payload"]["status"] == "idle"
        assert reset["payload"]["run_id"] is None
        assert reset["payload"]["step_count"] == 0


@pytest.mark.parametrize("command", ["pause", "resume", "step", "stop"])
def test_invalid_live_transition(client, command):
    with client.websocket_connect("/ws") as websocket:
        websocket.receive_json()
        response = send_command(websocket, command)

        assert response["type"] == "error"
        assert response["payload"]["code"] == "INVALID_STATE_TRANSITION"
        assert send_command(websocket, "ping")["type"] == "pong"


@pytest.mark.parametrize(
    ("scheduler", "makespan"),
    [("FIFO", 87.98), ("SPT", 76.25), ("EDD", 82.98), ("PPO", 97.25)],
)
def test_live_automatic_completion(client, scheduler, makespan):
    model_id = "protocol_seed42_50k"
    if scheduler == "PPO":
        models = client.get("/api/v1/capabilities").json()["models"]
        if model_id not in {model["model_id"] for model in models}:
            pytest.skip("Local trained PPO checkpoint unavailable.")

    with client.websocket_connect("/ws") as websocket:
        websocket.receive_json()

        configured = send_command(
            websocket,
            "configure",
            {
                "scheduler": scheduler,
                "model_id": model_id,
                "deterministic": True,
                "simulation_speed": 20,
            },
        )
        assert configured["type"] == "configured"

        started = send_command(websocket, "start")
        assert started["payload"]["status"] == "running"
        run_id = started["payload"]["run_id"]

        stream = receive_until(websocket, "run_completed")

        decisions = [
            item["payload"]
            for item in stream
            if item["type"] == "agent_decision"
        ]
        events = [
            item["payload"]
            for item in stream
            if item["type"] == "machine_event"
        ]
        kpis = [
            item["payload"]
            for item in stream
            if item["type"] == "kpi_update"
        ]

        assert len(decisions) == 32
        assert len(events) == 64
        assert len(kpis) == 1
        assert all(
            decision["scheduler"] == scheduler
            and decision["run_id"] == run_id
            for decision in decisions
        )
        assert all(event["run_id"] == run_id for event in events)

        completed = stream[-1]["payload"]
        assert completed["status"] == "completed"
        assert completed["terminated"] is True
        assert not completed["truncated"]
        assert completed["decision_count"] == 32
        assert completed["metrics"] == kpis[0]["metrics"]
        assert completed["metrics"]["makespan"] == pytest.approx(makespan)

        websocket.send_json({"type": "ping"})
        assert websocket.receive_json()["type"] == "pong"


def test_live_sessions_are_independent(client):
    with (
        client.websocket_connect("/ws") as first,
        client.websocket_connect("/ws") as second,
    ):
        first.receive_json()
        second.receive_json()

        for websocket, scheduler in [(first, "FIFO"), (second, "EDD")]:
            send_command(
                websocket,
                "configure",
                {"scheduler": scheduler, "simulation_speed": 0.1},
            )
            send_command(websocket, "start")
            send_command(websocket, "pause")

        first_state = send_command(first, "get_state")["payload"]
        second_state = send_command(second, "get_state")["payload"]

        assert first_state["run_id"] != second_state["run_id"]
        assert first_state["configuration"]["scheduler"] == "FIFO"
        assert second_state["configuration"]["scheduler"] == "EDD"

        send_command(first, "reset")
        unaffected = send_command(second, "get_state")["payload"]
        assert unaffected["status"] == "paused"
        assert unaffected["run_id"] == second_state["run_id"]


def test_live_model_failure_recovery(client):
    with client.websocket_connect("/ws") as websocket:
        websocket.receive_json()
        configured = send_command(
            websocket,
            "configure",
            {
                "scheduler": "PPO",
                "model_id": "missing_live_test_model",
            },
        )
        assert configured["type"] == "configured"

        failure = send_command(websocket, "start")
        assert failure["type"] == "error"
        assert failure["payload"]["code"] == "SIMULATION_FAILED"

        stream = receive_until(websocket, "state_update")
        assert stream[-1]["payload"]["status"] == "error"

        reset = send_command(websocket, "reset")
        assert reset["payload"]["status"] == "idle"

        configured = send_command(
            websocket, "configure", {"scheduler": "FIFO"}
        )
        assert configured["type"] == "configured"


def test_live_robustness_events(client):
    with client.websocket_connect("/ws") as websocket:
        websocket.receive_json()
        configured = send_command(
            websocket,
            "configure",
            {
                "scheduler": "SPT",
                "simulation_speed": 20,
                "scenario": {
                    "processing_time_uncertainty": 0.2,
                    "breakdown": {
                        "machine_id": "M1",
                        "breakdown_time": 25,
                        "repair_time": 5,
                    },
                    "setup": {"family_count": 3, "time_scale": 1.0},
                },
            },
        )
        assert configured["type"] == "configured"
        assert send_command(websocket, "start")["type"] == "ack"

        stream = receive_until(websocket, "run_completed")

        event_types = {
            message["payload"]["event"]
            for message in stream
            if message["type"] == "machine_event"
        }
        assert {
            "machine_breakdown",
            "repair_started",
            "repair_completed",
            "setup_started",
            "setup_completed",
        } <= event_types
