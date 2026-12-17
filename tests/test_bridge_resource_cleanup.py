"""Resource ownership and cleanup regression tests."""

import gc
import weakref

import pytest

from bridge.adapters.factory import SchedulerAdapterFactory
from bridge.model_registry import ModelRegistry
from bridge.schemas import ConfigurePayload, SchedulerType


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


def make_configuration(scheduler):
    return ConfigurePayload(
        scheduler=scheduler,
        model_id="protocol_seed42_50k",
        deterministic=True,
    )


@pytest.mark.parametrize(
    "scheduler",
    [
        SchedulerType.FIFO,
        SchedulerType.SPT,
        SchedulerType.EDD,
        SchedulerType.PPO,
    ],
)
def test_adapter_close_releases_engine_reference(
    adapter_factory,
    scheduler,
):
    adapter = adapter_factory.create(
        make_configuration(scheduler)
    )

    try:
        adapter.initialize()

        engine_ref = weakref.ref(adapter.engine)

        assert engine_ref() is not None

    finally:
        adapter.close()

    gc.collect()

    assert engine_ref() is None


def test_ppo_close_releases_environment(
    adapter_factory,
):
    adapter = adapter_factory.create(
        make_configuration(SchedulerType.PPO)
    )

    try:
        adapter.initialize()

        env_ref = weakref.ref(adapter._env)

        assert env_ref() is not None

    finally:
        adapter.close()

    gc.collect()

    assert env_ref() is None


def test_ppo_close_releases_observation(
    adapter_factory,
):
    adapter = adapter_factory.create(
        make_configuration(SchedulerType.PPO)
    )

    try:
        adapter.initialize()

        observation_ref = weakref.ref(
            adapter._observation
        )

        assert observation_ref() is not None

    finally:
        adapter.close()

    gc.collect()

    assert observation_ref() is None


def test_ppo_close_preserves_shared_model_cache(
    adapter_factory,
    registry,
):
    configuration = make_configuration(
        SchedulerType.PPO
    )

    first = adapter_factory.create(configuration)
    second = adapter_factory.create(configuration)

    try:
        first.initialize()

        model = first._model

        assert model is not None

        cache_count = registry.cached_model_count

        assert cache_count >= 1

        first.close()

        assert first._model is None

        assert registry.cached_model_count == cache_count

        second.initialize()

        assert second._model is model

    finally:
        first.close()
        second.close()


@pytest.mark.parametrize(
    "scheduler",
    [
        SchedulerType.FIFO,
        SchedulerType.SPT,
        SchedulerType.EDD,
        SchedulerType.PPO,
    ],
)
def test_repeated_adapter_runs_release_resources(
    adapter_factory,
    scheduler,
):
    configuration = make_configuration(scheduler)

    engine_refs = []

    for _ in range(10):
        adapter = adapter_factory.create(
            configuration
        )

        try:
            adapter.initialize()

            adapter.step()

            engine_refs.append(
                weakref.ref(adapter.engine)
            )

        finally:
            adapter.close()

    gc.collect()

    assert len(engine_refs) == 10

    assert all(
        reference() is None
        for reference in engine_refs
    )


@pytest.mark.parametrize(
    "scheduler",
    [
        SchedulerType.FIFO,
        SchedulerType.SPT,
        SchedulerType.EDD,
        SchedulerType.PPO,
    ],
)
def test_closing_adapter_does_not_release_other_engine(
    adapter_factory,
    scheduler,
):
    configuration = make_configuration(scheduler)

    first = adapter_factory.create(configuration)
    second = adapter_factory.create(configuration)

    try:
        first.initialize()
        second.initialize()

        first_ref = weakref.ref(first.engine)
        second_ref = weakref.ref(second.engine)

        assert first.engine is not second.engine

        first.close()

        gc.collect()

        assert first_ref() is None
        assert second_ref() is not None

        result = second.step()

        assert result.current_time >= result.previous_time

    finally:
        first.close()
        second.close()

    gc.collect()

    assert second_ref() is None


def test_registry_clear_cache_releases_model(
    adapter_factory,
    registry,
):
    adapter = adapter_factory.create(
        make_configuration(SchedulerType.PPO)
    )

    try:
        adapter.initialize()

        model_ref = weakref.ref(adapter._model)

        assert model_ref() is not None

    finally:
        adapter.close()

    gc.collect()

    assert model_ref() is not None

    registry.clear_cache()

    gc.collect()

    assert registry.cached_model_count == 0
    assert model_ref() is None