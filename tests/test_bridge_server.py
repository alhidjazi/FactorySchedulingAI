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


def test_websocket_unimplemented_command(client):
    with client.websocket_connect("/ws") as websocket:
        websocket.receive_json()

        websocket.send_json({"type": "start"})

        response = websocket.receive_json()

        assert response["type"] == "error"
        assert response["payload"]["code"] == "NOT_IMPLEMENTED"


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
