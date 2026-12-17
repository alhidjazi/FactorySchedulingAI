"""Regression tests for archived simulation run lifecycle."""

import pytest

from bridge.monitor import LiveMonitor


@pytest.fixture
def monitor():
    return LiveMonitor()


@pytest.fixture
def idle_state():
    return {
        "run_id": None,
        "status": "idle",
        "is_finished": False,
        "is_active": False,
        "step_count": 0,
        "decision_count": 0,
        "current_time": 0.0,
    }


def make_run_state(
    run_id="lifecycle-run",
    status="running",
):
    return {
        "run_id": run_id,
        "status": status,
        "is_finished": status in {
            "completed",
            "stopped",
            "error",
        },
        "is_active": status in {
            "running",
            "paused",
        },
        "step_count": 5,
        "decision_count": 3,
        "current_time": 12.5,
    }


@pytest.mark.parametrize(
    "status",
    ["running", "paused"],
)
def test_disconnected_run_has_terminal_state(
    monitor,
    idle_state,
    status,
):
    session_id = monitor.connect(idle_state)

    state = make_run_state(status=status)

    monitor.update(session_id, state)
    monitor.disconnect(session_id)

    run = monitor.get_run(state["run_id"])

    assert run is not None
    assert run["connected"] is False
    assert run["end_reason"] == "disconnected"
    assert run["status"] == "stopped"
    assert run["is_finished"] is True
    assert run["is_active"] is False


@pytest.mark.parametrize(
    "status",
    ["running", "paused"],
)
def test_reset_run_has_terminal_state(
    monitor,
    idle_state,
    status,
):
    session_id = monitor.connect(idle_state)

    state = make_run_state(status=status)

    monitor.update(session_id, state)
    monitor.update(session_id, idle_state)

    run = monitor.get_run(state["run_id"])

    assert run is not None
    assert run["end_reason"] == "reset"
    assert run["status"] == "stopped"
    assert run["is_finished"] is True
    assert run["is_active"] is False


def test_stopped_run_preserves_terminal_state(
    monitor,
    idle_state,
):
    session_id = monitor.connect(idle_state)

    state = make_run_state()

    monitor.update(session_id, state)

    monitor.update(
        session_id,
        {
            **state,
            "status": "stopped",
            "is_finished": True,
            "is_active": False,
        },
    )

    monitor.disconnect(session_id)

    run = monitor.get_run(state["run_id"])

    assert run is not None
    assert run["status"] == "stopped"
    assert run["end_reason"] == "stopped"
    assert run["is_finished"] is True
    assert run["is_active"] is False
    assert run["connected"] is False


@pytest.mark.parametrize(
    "termination_action",
    ["reset", "disconnect"],
)
def test_completed_run_preserves_metrics(
    monitor,
    idle_state,
    termination_action,
):
    session_id = monitor.connect(idle_state)

    state = make_run_state()

    monitor.update(session_id, state)

    metrics = {
        "makespan": 76.25,
        "total_tardiness": 121.63,
        "mean_flow_time": 30.0,
        "mean_tardiness": 12.163,
        "overall_machine_utilization": 80.0,
    }

    monitor.update(
        session_id,
        {
            **state,
            "status": "completed",
            "is_finished": True,
            "is_active": False,
            "current_time": 76.25,
            "metrics": metrics,
        },
    )

    if termination_action == "reset":
        monitor.update(session_id, idle_state)
    else:
        monitor.disconnect(session_id)

    run = monitor.get_run(state["run_id"])

    assert run is not None
    assert run["status"] == "completed"
    assert run["end_reason"] == "completed"
    assert run["is_finished"] is True
    assert run["is_active"] is False
    assert run["metrics"] == metrics
    assert run["current_time"] == 76.25


def test_disconnected_run_preserves_progress(
    monitor,
    idle_state,
):
    session_id = monitor.connect(idle_state)

    state = make_run_state()

    monitor.update(session_id, state)
    monitor.disconnect(session_id)

    run = monitor.get_run(state["run_id"])

    assert run is not None
    assert run["current_time"] == 12.5
    assert run["step_count"] == 5
    assert run["decision_count"] == 3


def test_reset_run_preserves_progress(
    monitor,
    idle_state,
):
    session_id = monitor.connect(idle_state)

    state = make_run_state()

    monitor.update(session_id, state)
    monitor.update(session_id, idle_state)

    run = monitor.get_run(state["run_id"])

    assert run is not None
    assert run["current_time"] == 12.5
    assert run["step_count"] == 5
    assert run["decision_count"] == 3