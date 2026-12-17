import asyncio
import gc
import weakref

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from bridge.adapters.factory import SchedulerAdapterFactory
from bridge.model_registry import ModelRegistry
from bridge.monitor import LiveMonitor
from bridge.server import app, lifespan
from experiments.scenarios import ScenarioConfig

MODEL_ID = "protocol_seed42_50k"

MODEL_IDS = (
    "protocol_seed42_50k",
    "protocol_seed43_50k",
    "protocol_seed44_50k",
)


def load_model(registry, model_id=MODEL_ID):
    info = registry.get_model_info(model_id)

    config = ScenarioConfig(
        job_count=info.job_count,
        machine_count=info.machine_count,
        seed=42,
    )

    return registry.load_model(
        model_id,
        config,
    )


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


def start_simulation(
    websocket,
    scheduler="PPO",
    model_id=MODEL_ID,
):
    configured = send_command(
        websocket,
        "configure",
        {
            "scheduler": scheduler,
            "model_id": model_id,
            "deterministic": True,
            "simulation_speed": 0.1,
            "scenario": {
                "seed": 42,
            },
        },
    )

    assert configured["status"] == "configured"

    started = send_command(
        websocket,
        "start",
    )

    assert started["status"] == "running"
    assert started["simulation_ready"] is True

    return started


def test_startup_initializes_shared_resources():
    with TestClient(app) as client:
        registry = app.state.model_registry
        factory = app.state.adapter_factory
        monitor = app.state.monitor

        assert isinstance(
            registry,
            ModelRegistry,
        )

        assert isinstance(
            factory,
            SchedulerAdapterFactory,
        )

        assert isinstance(
            monitor,
            LiveMonitor,
        )

        assert factory._model_registry is registry

        assert registry.device == "cpu"

        assert client.get("/health").status_code == 200


def test_startup_model_cache_is_empty():
    with TestClient(app) as client:
        registry = app.state.model_registry

        assert registry.cached_model_count == 0

        capabilities = client.get(
            "/api/v1/capabilities"
        ).json()

        discovered_ids = {
            model["model_id"]
            for model in capabilities["models"]
        }

        assert set(MODEL_IDS).issubset(
            discovered_ids
        )

        assert registry.cached_model_count == 0


def test_shutdown_clears_model_cache():
    with TestClient(app):
        registry = app.state.model_registry

        load_model(registry)

        assert registry.cached_model_count == 1

    assert registry.cached_model_count == 0


def test_shutdown_clears_multiple_cached_models():
    with TestClient(app):
        registry = app.state.model_registry

        for model_id in MODEL_IDS:
            load_model(
                registry,
                model_id,
            )

        assert (
            registry.cached_model_count
            == len(MODEL_IDS)
        )

    assert registry.cached_model_count == 0


@pytest.mark.parametrize(
    "model_id",
    MODEL_IDS,
)
def test_shutdown_releases_model_reference(
    model_id,
):
    with TestClient(app):
        registry = app.state.model_registry

        model = load_model(
            registry,
            model_id,
        )

        model_ref = weakref.ref(model)

        assert model_ref() is not None

        del model

        gc.collect()

        assert model_ref() is not None
        assert registry.cached_model_count == 1

    gc.collect()

    assert registry.cached_model_count == 0
    assert model_ref() is None


def test_repeated_lifespans_clear_cache():
    registries = []

    for _ in range(5):
        with TestClient(app):
            registry = app.state.model_registry

            assert all(
                registry is not previous
                for previous in registries
            )

            assert registry.cached_model_count == 0

            registries.append(registry)

            model = load_model(registry)

            model_ref = weakref.ref(model)

            del model

            assert registry.cached_model_count == 1

        gc.collect()

        assert registry.cached_model_count == 0
        assert model_ref() is None

    assert len(registries) == 5

    assert all(
        registry.cached_model_count == 0
        for registry in registries
    )


def test_restart_creates_independent_resources():
    with TestClient(app):
        first_registry = app.state.model_registry
        first_factory = app.state.adapter_factory
        first_monitor = app.state.monitor

        load_model(first_registry)

        assert first_registry.cached_model_count == 1

    assert first_registry.cached_model_count == 0

    with TestClient(app):
        second_registry = app.state.model_registry
        second_factory = app.state.adapter_factory
        second_monitor = app.state.monitor

        assert second_registry is not first_registry
        assert second_factory is not first_factory
        assert second_monitor is not first_monitor

        assert (
            second_factory._model_registry
            is second_registry
        )

        assert second_registry.cached_model_count == 0

        load_model(second_registry)

        assert second_registry.cached_model_count == 1
        assert first_registry.cached_model_count == 0

    assert second_registry.cached_model_count == 0


def test_restart_does_not_retain_monitor_history():
    with TestClient(app) as client:
        first_monitor = app.state.monitor

        with client.websocket_connect("/ws") as websocket:
            websocket.receive_json()

            started = start_simulation(
                websocket,
                scheduler="SPT",
            )

            run_id = started["run_id"]

            send_command(
                websocket,
                "pause",
            )

        index = client.get(
            "/api/v1/monitor"
        ).json()

        assert index["sessions"] == []

        assert any(
            run["run_id"] == run_id
            for run in index["runs"]
        )

        response = client.get(
            f"/api/v1/monitor/runs/{run_id}"
        )

        assert response.status_code == 200

    with TestClient(app) as client:
        assert app.state.monitor is not first_monitor

        index = client.get(
            "/api/v1/monitor"
        ).json()

        assert index["sessions"] == []
        assert index["runs"] == []

        response = client.get(
            f"/api/v1/monitor/runs/{run_id}"
        )

        assert response.status_code == 404


def test_lifespan_exception_clears_model_cache():
    async def scenario():
        application = FastAPI()

        with pytest.raises(
            RuntimeError,
            match="Injected lifespan failure",
        ):
            async with lifespan(application):
                registry = (
                    application.state.model_registry
                )

                model = load_model(registry)

                model_ref = weakref.ref(model)

                del model

                assert registry.cached_model_count == 1

                raise RuntimeError(
                    "Injected lifespan failure."
                )

        gc.collect()

        assert registry.cached_model_count == 0
        assert model_ref() is None

    asyncio.run(scenario())


def test_websocket_sessions_reuse_model_until_shutdown():
    with TestClient(app) as client:
        registry = app.state.model_registry

        assert registry.cached_model_count == 0

        with client.websocket_connect("/ws") as websocket:
            websocket.receive_json()

            start_simulation(websocket)

            send_command(
                websocket,
                "pause",
            )

            assert registry.cached_model_count == 1

            model = load_model(registry)

            model_ref = weakref.ref(model)

            del model

        assert registry.cached_model_count == 1
        assert model_ref() is not None

        with client.websocket_connect("/ws") as websocket:
            websocket.receive_json()

            start_simulation(websocket)

            send_command(
                websocket,
                "pause",
            )

            reused_model = load_model(registry)

            assert reused_model is model_ref()

            del reused_model

        assert registry.cached_model_count == 1
        assert model_ref() is not None

    gc.collect()

    assert registry.cached_model_count == 0
    assert model_ref() is None