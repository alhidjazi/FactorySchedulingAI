"""Verify the dashboard mirrors existing sessions, without stepping them."""

import pytest
from fastapi.testclient import TestClient

from bridge import monitor as monitor_module
from bridge.adapters.base import AdapterStepResult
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
            return message["payload"]
    pytest.fail(f"No response: {kind}")


def until(ws, kind):
    messages = []
    for _ in range(1000):
        message = ws.receive_json()
        assert message["type"] != "error", message
        messages.append(message)
        if message["type"] == kind:
            return messages
    pytest.fail(f"No event: {kind}")


def snapshot(client):
    response = client.get("/api/v1/monitor")
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    return response.json()


def detail(client, run_id):
    response = client.get(f"/api/v1/monitor/runs/{run_id}")
    assert response.status_code == 200
    return response.json()


def configure(ws, scheduler="SPT", speed=0.1, scenario=None):
    return command(ws, "configure", {
        "scheduler": scheduler,
        "model_id": "protocol_seed42_50k",
        "simulation_speed": speed,
        "scenario": scenario or {},
        "deterministic": True,
    })


def test_dashboard_serves_local_assets(client):
    response = client.get("/dashboard")
    assert response.status_code == 200
    assert "Live production monitor" in response.text
    for asset in ("dashboard.css", "dashboard.js"):
        assert client.get(f"/dashboard/assets/{asset}").status_code == 200
    assert client.get("/").json()["dashboard"] == "/dashboard"


def test_monitor_is_initially_empty(client):
    result = snapshot(client)
    assert result["sessions"] == []
    assert result["runs"] == []
    assert client.get("/api/v1/monitor/runs/missing").status_code == 404


def test_observer_does_not_advance_paused_run(client):
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        assert len(snapshot(client)["sessions"]) == 1
        configure(ws)
        assert snapshot(client)["sessions"][0]["status"] == "configured"
        run_id = command(ws, "start")["run_id"]
        command(ws, "pause")
        before = detail(client, run_id)
        assert before["status"] == "paused"
        assert before["step_count"] == 0
        for _ in range(3):
            assert detail(client, run_id) == before
        command(ws, "step")
        until(ws, "state_update")
        after = detail(client, run_id)
        assert after["step_count"] == 1
        assert after["revision"] > before["revision"]
        assert after["samples"][-1]["step"] == 1
        assert after["decision_count"] == len(after["decisions"])
        assert after["event_count"] == len(after["events"])
        assert after["status"] == "paused"
        command(ws, "stop")
        assert detail(client, run_id)["end_reason"] == "stopped"


@pytest.mark.parametrize("scheduler", ["FIFO", "SPT", "EDD", "PPO"])
def test_monitor_matches_simulation_stream(client, scheduler):
    if scheduler == "PPO":
        models = client.get("/api/v1/capabilities").json()["models"]
        if "protocol_seed42_50k" not in {m["model_id"] for m in models}:
            pytest.skip("Local trained model unavailable")
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        configure(ws, scheduler, speed=20)
        run_id = command(ws, "start")["run_id"]
        messages = until(ws, "run_completed")
        terminal = messages[-1]["payload"]
        run = detail(client, run_id)
        decisions = [
            m["payload"] for m in messages if m["type"] == "agent_decision"
        ]
        events = [
            m["payload"] for m in messages if m["type"] == "machine_event"
        ]
        assert run["status"] == "completed"
        assert run["end_reason"] == "completed"
        assert run["metrics"] == terminal["metrics"]
        assert run["current_time"] == terminal["current_time"]
        assert run["step_count"] == terminal["step_count"]
        assert run["decision_count"] == len(decisions) == 32
        assert run["event_count"] == len(events) == 64
        assert run["samples"][-1]["decisions"] == 32
        assert run["samples"][-1]["events"] == 64
        for recorded, streamed in zip(run["decisions"], decisions, strict=True):
            # Full observations are summarized; all decision fields stay intact.
            assert recorded["job_id"] == streamed["job_id"]
            assert recorded["action_index"] == streamed["action_index"]
            assert recorded["action_mask"] == streamed["action_mask"]
            observation = streamed["observation"]
            assert recorded["observation_size"] == (
                len(observation) if observation else None
            )
        for recorded, streamed in zip(run["events"], events, strict=True):
            assert all(streamed[key] == value for key, value in recorded.items())
        command(ws, "reset")
        assert detail(client, run_id)["metrics"] == terminal["metrics"]
    assert not detail(client, run_id)["connected"]
    assert len(snapshot(client)["sessions"]) == 0


def test_monitor_sessions_are_independent(client):
    with (
        client.websocket_connect("/ws") as first,
        client.websocket_connect("/ws") as second,
    ):
        first.receive_json()
        second.receive_json()
        configure(first, "FIFO")
        configure(second, "EDD")
        ids = []
        for ws in (first, second):
            ids.append(command(ws, "start")["run_id"])
            command(ws, "pause")
        first_id, second_id = ids
        assert first_id != second_id
        assert len(snapshot(client)["sessions"]) == 2
        command(first, "step")
        until(first, "state_update")
        assert detail(client, first_id)["step_count"] == 1
        assert detail(client, second_id)["step_count"] == 0
        command(first, "reset")
        assert detail(client, first_id)["end_reason"] == "reset"
        assert detail(client, second_id)["status"] == "paused"
    assert detail(client, second_id)["end_reason"] == "disconnected"


def test_monitor_combined_scenario(client):
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        configure(ws, speed=20, scenario={
            "breakdown": {
                "machine_id": "M1", "breakdown_time": 25, "repair_time": 5,
            },
            "processing_time_uncertainty": 0.2,
            "setup": {"family_count": 3, "time_scale": 1},
        })
        run_id = command(ws, "start")["run_id"]
        messages = until(ws, "run_completed")
        run = detail(client, run_id)
        assert run["metrics"] == messages[-1]["payload"]["metrics"]
        events = {event["event"] for event in run["events"]}
        assert {
            "machine_breakdown", "repair_completed", "setup_started",
            "setup_completed",
        } <= events
        assert any(
            "time" in event or "simulation_time" in event
            for event in run["events"]
        )


def test_monitor_retains_current_run_when_archive_is_pruned(monkeypatch):
    monkeypatch.setattr(monitor_module, "MAX_ARCHIVED_RUNS", 2)
    monitor = monitor_module.LiveMonitor()
    idle = {
        "run_id": None, "status": "idle", "is_finished": False,
    }
    session_id = monitor.connect(idle)
    for index in range(4):
        monitor.update(session_id, {
            "run_id": f"run-{index}",
            "status": "completed",
            "is_finished": True,
            "decision_count": 0,
            "step_count": 0,
        })
        monitor.update(session_id, idle)
    assert [
        run["run_id"] for run in monitor.index()["runs"]
    ] == ["run-3", "run-2"]
    monitor.update(session_id, {
        "run_id": "active", "status": "running", "is_finished": False,
        "decision_count": 0, "step_count": 0,
    })
    assert monitor.get_run("active") is not None
    assert len(monitor.index()["runs"]) == 3


def test_monitor_trace_limit_retains_totals(monkeypatch):
    monkeypatch.setattr(monitor_module, "MAX_TRACE_ROWS", 2)
    monitor = monitor_module.LiveMonitor()
    state = {
        "run_id": "run", "status": "running", "is_finished": False,
        "decision_count": 0, "step_count": 0, "current_time": 0.0,
    }
    session = monitor.connect({"run_id": None, "status": "idle"})
    monitor.update(session, state)
    for i in range(1, 4):
        monitor.step(session, {
            **state, "step_count": i, "current_time": float(i),
        }, AdapterStepResult(
            previous_time=float(i - 1),
            current_time=float(i),
            events=({"event": "operation_started", "time": i},),
        ))
    run = monitor.get_run("run")
    assert run is not None
    assert run["event_count"] == 3
    assert len(run["events"]) == 2
    assert len(run["samples"]) == 2
    assert run["trace_truncated"]
