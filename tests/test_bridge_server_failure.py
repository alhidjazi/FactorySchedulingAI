import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI, WebSocketDisconnect

from bridge import server
from bridge.simulation_controller import (
    SimulationControllerError,
)

TIMEOUT = 3.0


# ============================================================
# TEST HELPERS
# ============================================================


def create_endpoint_dependencies(monkeypatch):
    """Create controlled dependencies for endpoint testing."""

    application = FastAPI()

    adapter_factory = Mock()
    monitor = Mock()
    controller = Mock()

    controller.get_state.return_value = {
        "status": "idle",
        "run_id": None,
        "is_active": False,
        "is_finished": False,
    }

    monitor.connect.return_value = "test-session"

    application.state.adapter_factory = adapter_factory
    application.state.monitor = monitor

    websocket = Mock()
    websocket.app = application
    websocket.accept = AsyncMock()

    controller_factory = Mock(
        return_value=controller
    )

    session = Mock()
    session.run = AsyncMock()

    session_factory = Mock(
        return_value=session
    )

    monkeypatch.setattr(
        server,
        "SimulationController",
        controller_factory,
    )

    monkeypatch.setattr(
        server,
        "LiveSession",
        session_factory,
    )

    return (
        websocket,
        controller,
        monitor,
        session,
        session_factory,
    )


def run_endpoint(websocket):
    """Execute the actual endpoint inside an event loop."""

    async def scenario():
        await asyncio.wait_for(
            server.websocket_endpoint(websocket),
            timeout=TIMEOUT,
        )

    asyncio.run(scenario())


def create_lifespan_dependencies(monkeypatch):
    """Create controlled application-level resources."""

    application = FastAPI()

    registry = Mock()
    adapter_factory = Mock()
    monitor = Mock()

    registry_constructor = Mock(
        return_value=registry
    )

    factory_constructor = Mock(
        return_value=adapter_factory
    )

    monitor_constructor = Mock(
        return_value=monitor
    )

    monkeypatch.setattr(
        server,
        "ModelRegistry",
        registry_constructor,
    )

    monkeypatch.setattr(
        server,
        "SchedulerAdapterFactory",
        factory_constructor,
    )

    monkeypatch.setattr(
        server,
        "LiveMonitor",
        monitor_constructor,
    )

    return (
        application,
        registry,
        registry_constructor,
        factory_constructor,
        monitor_constructor,
    )


def run_lifespan(application):
    """Execute the actual FastAPI lifespan."""

    async def scenario():
        async with server.lifespan(application):
            pass

    asyncio.run(scenario())


# ============================================================
# NORMAL ENDPOINT CLEANUP
# ============================================================


def test_normal_endpoint_cleanup(monkeypatch):
    (
        websocket,
        controller,
        monitor,
        session,
        session_factory,
    ) = create_endpoint_dependencies(monkeypatch)

    run_endpoint(websocket)

    websocket.accept.assert_awaited_once()

    session.run.assert_awaited_once()

    session_factory.assert_called_once_with(
        websocket,
        controller,
        monitor,
        "test-session",
    )

    monitor.disconnect.assert_called_once_with(
        "test-session"
    )

    controller.close.assert_called_once()


def test_websocket_disconnect_cleanup(monkeypatch):
    (
        websocket,
        controller,
        monitor,
        session,
        _,
    ) = create_endpoint_dependencies(monkeypatch)

    session.run.side_effect = WebSocketDisconnect(
        code=1000
    )

    run_endpoint(websocket)

    monitor.disconnect.assert_called_once_with(
        "test-session"
    )

    controller.close.assert_called_once()


# ============================================================
# UNEXPECTED SESSION FAILURE
# ============================================================


def test_unexpected_session_failure_cleanup(
    monkeypatch,
):
    (
        websocket,
        controller,
        monitor,
        session,
        _,
    ) = create_endpoint_dependencies(monkeypatch)

    session.run.side_effect = RuntimeError(
        "Injected session failure."
    )

    with pytest.raises(
        RuntimeError,
        match="Injected session failure",
    ):
        run_endpoint(websocket)

    monitor.disconnect.assert_called_once_with(
        "test-session"
    )

    controller.close.assert_called_once()


def test_session_cancellation_endpoint_cleanup(
    monkeypatch,
):
    (
        websocket,
        controller,
        monitor,
        session,
        _,
    ) = create_endpoint_dependencies(monkeypatch)

    session.run.side_effect = asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        run_endpoint(websocket)

    monitor.disconnect.assert_called_once_with(
        "test-session"
    )

    controller.close.assert_called_once()


# ============================================================
# MONITOR CONNECTION FAILURE
# ============================================================


def test_monitor_connect_failure_closes_controller(
    monkeypatch,
):
    (
        websocket,
        controller,
        monitor,
        session,
        session_factory,
    ) = create_endpoint_dependencies(monkeypatch)

    monitor.connect.side_effect = RuntimeError(
        "Injected monitor connection failure."
    )

    with pytest.raises(
        RuntimeError,
        match="Injected monitor connection failure",
    ):
        run_endpoint(websocket)

    session_factory.assert_not_called()
    session.run.assert_not_awaited()

    monitor.disconnect.assert_not_called()

    controller.close.assert_called_once()


# ============================================================
# MONITOR DISCONNECT FAILURE
# ============================================================


def test_monitor_disconnect_failure_closes_controller(
    monkeypatch,
):
    (
        websocket,
        controller,
        monitor,
        _,
        _,
    ) = create_endpoint_dependencies(monkeypatch)

    monitor.disconnect.side_effect = RuntimeError(
        "Injected monitor disconnect failure."
    )

    with pytest.raises(
        RuntimeError,
        match="Injected monitor disconnect failure",
    ):
        run_endpoint(websocket)

    monitor.disconnect.assert_called_once_with(
        "test-session"
    )

    controller.close.assert_called_once()


# ============================================================
# CONTROLLER CLEANUP FAILURE
# ============================================================


def test_controller_cleanup_failure_is_logged(
    monkeypatch,
    caplog,
):
    (
        websocket,
        controller,
        monitor,
        _,
        _,
    ) = create_endpoint_dependencies(monkeypatch)

    controller.close.side_effect = (
        SimulationControllerError(
            "Injected controller cleanup failure."
        )
    )

    run_endpoint(websocket)

    monitor.disconnect.assert_called_once_with(
        "test-session"
    )

    controller.close.assert_called_once()

    assert (
        "Failed to clean up WebSocket simulation."
        in caplog.text
    )


def test_session_failure_preserved_after_cleanup_failure(
    monkeypatch,
    caplog,
):
    (
        websocket,
        controller,
        monitor,
        session,
        _,
    ) = create_endpoint_dependencies(monkeypatch)

    session.run.side_effect = RuntimeError(
        "Primary session failure."
    )

    controller.close.side_effect = (
        SimulationControllerError(
            "Secondary controller cleanup failure."
        )
    )

    with pytest.raises(
        RuntimeError,
        match="Primary session failure",
    ):
        run_endpoint(websocket)

    monitor.disconnect.assert_called_once_with(
        "test-session"
    )

    controller.close.assert_called_once()

    assert (
        "Secondary controller cleanup failure"
        in caplog.text
    )


def test_multiple_cleanup_failures(
    monkeypatch,
    caplog,
):
    (
        websocket,
        controller,
        monitor,
        _,
        _,
    ) = create_endpoint_dependencies(monkeypatch)

    monitor.disconnect.side_effect = RuntimeError(
        "Monitor cleanup failure."
    )

    controller.close.side_effect = (
        SimulationControllerError(
            "Controller cleanup failure."
        )
    )

    with pytest.raises(
        RuntimeError,
        match="Monitor cleanup failure",
    ):
        run_endpoint(websocket)

    monitor.disconnect.assert_called_once_with(
        "test-session"
    )

    controller.close.assert_called_once()

    assert (
        "Controller cleanup failure"
        in caplog.text
    )


# ============================================================
# ENDPOINT RECOVERY
# ============================================================


def test_endpoint_recovers_after_failed_session(
    monkeypatch,
):
    (
        websocket,
        controller,
        monitor,
        session,
        _,
    ) = create_endpoint_dependencies(monkeypatch)

    session.run.side_effect = RuntimeError(
        "Injected session failure."
    )

    with pytest.raises(
        RuntimeError,
        match="Injected session failure",
    ):
        run_endpoint(websocket)

    controller.close.assert_called_once()

    (
        new_websocket,
        new_controller,
        new_monitor,
        new_session,
        _,
    ) = create_endpoint_dependencies(monkeypatch)

    run_endpoint(new_websocket)

    assert new_controller is not controller
    assert new_monitor is not monitor

    new_session.run.assert_awaited_once()
    new_controller.close.assert_called_once()


# ============================================================
# APPLICATION STARTUP FAILURE
# ============================================================


def test_registry_startup_failure(monkeypatch):
    (
        application,
        _,
        registry_constructor,
        factory_constructor,
        monitor_constructor,
    ) = create_lifespan_dependencies(monkeypatch)

    registry_constructor.side_effect = RuntimeError(
        "Injected registry startup failure."
    )

    with pytest.raises(
        RuntimeError,
        match="Injected registry startup failure",
    ):
        run_lifespan(application)

    factory_constructor.assert_not_called()
    monitor_constructor.assert_not_called()


def test_factory_startup_failure_clears_registry(
    monkeypatch,
):
    (
        application,
        registry,
        _,
        factory_constructor,
        monitor_constructor,
    ) = create_lifespan_dependencies(monkeypatch)

    factory_constructor.side_effect = RuntimeError(
        "Injected factory startup failure."
    )

    with pytest.raises(
        RuntimeError,
        match="Injected factory startup failure",
    ):
        run_lifespan(application)

    monitor_constructor.assert_not_called()

    registry.clear_cache.assert_called_once()


def test_monitor_startup_failure_clears_registry(
    monkeypatch,
):
    (
        application,
        registry,
        _,
        _,
        monitor_constructor,
    ) = create_lifespan_dependencies(monkeypatch)

    monitor_constructor.side_effect = RuntimeError(
        "Injected monitor startup failure."
    )

    with pytest.raises(
        RuntimeError,
        match="Injected monitor startup failure",
    ):
        run_lifespan(application)

    registry.clear_cache.assert_called_once()


# ============================================================
# APPLICATION RECOVERY
# ============================================================


def test_lifespan_recovers_after_failed_startup(
    monkeypatch,
):
    (
        application,
        registry,
        registry_constructor,
        factory_constructor,
        _,
    ) = create_lifespan_dependencies(monkeypatch)

    factory_constructor.side_effect = RuntimeError(
        "Injected startup failure."
    )

    with pytest.raises(
        RuntimeError,
        match="Injected startup failure",
    ):
        run_lifespan(application)

    registry.clear_cache.assert_called_once()

    new_registry = Mock()

    registry_constructor.return_value = new_registry
    factory_constructor.side_effect = None

    run_lifespan(application)

    assert (
        application.state.model_registry
        is new_registry
    )

    assert new_registry is not registry

    registry.clear_cache.assert_called_once()
    new_registry.clear_cache.assert_called_once()