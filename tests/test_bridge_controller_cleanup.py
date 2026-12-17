"""Simulation controller resource cleanup regression tests."""

import gc
import weakref

import pytest

from bridge.adapters.factory import SchedulerAdapterFactory
from bridge.model_registry import ModelRegistry
from bridge.schemas import ConfigurePayload, SchedulerType
from bridge.simulation_controller import SimulationController

SCHEDULERS = (
    SchedulerType.FIFO,
    SchedulerType.SPT,
    SchedulerType.EDD,
    SchedulerType.PPO,
)


@pytest.fixture(scope="module")
def registry():
    model_registry = ModelRegistry(device="cpu")

    yield model_registry

    model_registry.clear_cache()


@pytest.fixture
def adapter_factory(registry):
    return SchedulerAdapterFactory(
        model_registry=registry
    )


@pytest.fixture
def controller(adapter_factory):
    instance = SimulationController(adapter_factory)

    yield instance

    instance.close()


def make_configuration(scheduler):
    return ConfigurePayload(
        scheduler=scheduler,
        model_id="protocol_seed42_50k",
        deterministic=True,
    )


def start_controller(controller, scheduler):
    controller.configure(
        make_configuration(scheduler)
    )

    controller.start()


def capture_resource_refs(controller):
    adapter = controller._adapter

    assert adapter is not None

    return (
        weakref.ref(adapter),
        weakref.ref(adapter.engine),
    )


def assert_resources_released(references):
    gc.collect()

    assert all(
        reference() is None
        for reference in references
    )


@pytest.mark.parametrize("scheduler", SCHEDULERS)
@pytest.mark.parametrize("paused", [False, True])
def test_reset_releases_controller_resources(
    controller,
    scheduler,
    paused,
):
    start_controller(controller, scheduler)

    controller.tick()

    if paused:
        controller.pause()

    references = capture_resource_refs(controller)

    controller.reset()

    assert controller._adapter is None

    assert_resources_released(references)


@pytest.mark.parametrize("scheduler", SCHEDULERS)
def test_close_releases_controller_resources(
    controller,
    scheduler,
):
    start_controller(controller, scheduler)

    controller.tick()

    references = capture_resource_refs(controller)

    controller.close()

    assert controller._adapter is None

    assert_resources_released(references)


@pytest.mark.parametrize("scheduler", SCHEDULERS)
def test_reconfigure_after_stop_releases_resources(
    controller,
    scheduler,
):
    start_controller(controller, scheduler)

    controller.tick()

    references = capture_resource_refs(controller)

    controller.stop()

    controller.configure(
        make_configuration(scheduler)
    )

    assert controller._adapter is None

    assert_resources_released(references)


@pytest.mark.parametrize("scheduler", SCHEDULERS)
def test_reconfigure_after_completion_releases_resources(
    controller,
    scheduler,
):
    start_controller(controller, scheduler)

    references = capture_resource_refs(controller)

    for _ in range(1000):
        if controller.is_finished:
            break

        controller.tick()

    state = controller.get_state()

    assert state["status"] == "completed"
    assert state["metrics"] is not None

    controller.configure(
        make_configuration(scheduler)
    )

    assert controller._adapter is None

    assert_resources_released(references)


@pytest.mark.parametrize("scheduler", SCHEDULERS)
def test_repeated_controller_reset_releases_resources(
    controller,
    scheduler,
):
    references = []

    for _ in range(10):
        start_controller(controller, scheduler)

        controller.tick()

        references.extend(
            capture_resource_refs(controller)
        )

        controller.reset()

        assert controller._adapter is None

    assert len(references) == 20

    assert_resources_released(references)


@pytest.mark.parametrize("scheduler", SCHEDULERS)
def test_controller_resource_isolation(
    adapter_factory,
    scheduler,
):
    first = SimulationController(adapter_factory)
    second = SimulationController(adapter_factory)

    try:
        start_controller(first, scheduler)
        start_controller(second, scheduler)

        first_refs = capture_resource_refs(first)
        second_refs = capture_resource_refs(second)

        assert first._adapter is not second._adapter

        assert (
            first._adapter.engine
            is not second._adapter.engine
        )

        first.close()

        assert_resources_released(first_refs)

        assert all(
            reference() is not None
            for reference in second_refs
        )

        second.tick()

        assert second.get_state()["step_count"] == 1

    finally:
        first.close()
        second.close()

    assert_resources_released(second_refs)


def test_controller_close_preserves_ppo_model_cache(
    controller,
    registry,
):
    start_controller(
        controller,
        SchedulerType.PPO,
    )

    model = controller._adapter._model

    assert model is not None

    cache_count = registry.cached_model_count

    assert cache_count >= 1

    references = capture_resource_refs(controller)

    controller.close()

    assert_resources_released(references)

    assert registry.cached_model_count == cache_count

    start_controller(
        controller,
        SchedulerType.PPO,
    )

    assert controller._adapter._model is model