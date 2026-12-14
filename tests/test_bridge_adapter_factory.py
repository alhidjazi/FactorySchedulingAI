from unittest.mock import Mock

import pytest

from bridge.adapters.base import SchedulerAdapter
from bridge.adapters.baseline import BaselineAdapter
from bridge.adapters.factory import SchedulerAdapterFactory
from bridge.adapters.ppo import PPOAdapter
from bridge.model_registry import ModelRegistry
from bridge.schemas import ConfigurePayload, SchedulerType

BASELINE_SCHEDULERS = [
    SchedulerType.FIFO,
    SchedulerType.SPT,
    SchedulerType.EDD,
]

ALL_SCHEDULERS = [
    *BASELINE_SCHEDULERS,
    SchedulerType.PPO,
]


def create_configuration(
    scheduler: SchedulerType,
) -> ConfigurePayload:
    """Create a valid scheduler configuration."""

    if scheduler == SchedulerType.PPO:
        return ConfigurePayload(
            scheduler=scheduler,
            model_id="test_model",
            deterministic=True,
        )

    return ConfigurePayload(
        scheduler=scheduler,
    )


@pytest.fixture
def registry():
    return Mock(spec=ModelRegistry)


@pytest.fixture
def factory(registry):
    return SchedulerAdapterFactory(
        model_registry=registry,
    )


@pytest.mark.parametrize(
    "scheduler",
    BASELINE_SCHEDULERS,
)
def test_creates_baseline_adapter(factory, scheduler):
    adapter = factory.create(
        create_configuration(scheduler)
    )

    try:
        assert isinstance(adapter, BaselineAdapter)
        assert adapter.scheduler == scheduler

    finally:
        adapter.close()


def test_creates_ppo_adapter(factory):
    adapter = factory.create(
        create_configuration(SchedulerType.PPO)
    )

    try:
        assert isinstance(adapter, PPOAdapter)
        assert adapter.scheduler == SchedulerType.PPO

    finally:
        adapter.close()


@pytest.mark.parametrize(
    "scheduler",
    ALL_SCHEDULERS,
)
def test_returns_scheduler_adapter(factory, scheduler):
    adapter = factory.create(
        create_configuration(scheduler)
    )

    try:
        assert isinstance(adapter, SchedulerAdapter)

    finally:
        adapter.close()


@pytest.mark.parametrize(
    "scheduler",
    ALL_SCHEDULERS,
)
def test_factory_is_callable(factory, scheduler):
    adapter = factory(
        create_configuration(scheduler)
    )

    try:
        assert adapter.scheduler == scheduler

    finally:
        adapter.close()


@pytest.mark.parametrize(
    "scheduler",
    ALL_SCHEDULERS,
)
def test_factory_creates_independent_instances(
    factory,
    scheduler,
):
    configuration = create_configuration(scheduler)

    first = factory(configuration)
    second = factory(configuration)

    try:
        assert first is not second

    finally:
        first.close()
        second.close()


@pytest.mark.parametrize(
    "scheduler",
    ALL_SCHEDULERS,
)
def test_adapter_is_not_initialized(
    factory,
    scheduler,
):
    adapter = factory(
        create_configuration(scheduler)
    )

    try:
        assert not adapter.is_done

        with pytest.raises(
            RuntimeError,
            match="not initialized",
        ):
            _ = adapter.engine

    finally:
        adapter.close()


def test_ppo_model_loading_is_lazy(
    factory,
    registry,
):
    adapter = factory(
        create_configuration(SchedulerType.PPO)
    )

    try:
        registry.load_model.assert_not_called()

    finally:
        adapter.close()


@pytest.mark.parametrize(
    "scheduler",
    BASELINE_SCHEDULERS,
)
def test_baseline_does_not_load_ppo_model(
    factory,
    registry,
    scheduler,
):
    adapter = factory(
        create_configuration(scheduler)
    )

    try:
        adapter.initialize()

        registry.load_model.assert_not_called()

    finally:
        adapter.close()


def test_ppo_uses_shared_registry(
    factory,
    registry,
):
    registry.load_model.side_effect = RuntimeError(
        "Registry dependency reached."
    )

    adapter = factory(
        create_configuration(SchedulerType.PPO)
    )

    try:
        with pytest.raises(
            RuntimeError,
            match="Registry dependency reached",
        ):
            adapter.initialize()

        registry.load_model.assert_called_once()

        arguments = registry.load_model.call_args.kwargs

        assert arguments["model_id"] == "test_model"

    finally:
        adapter.close()


def test_configuration_is_forwarded(factory):
    configuration = create_configuration(
        SchedulerType.SPT
    )

    configuration.scenario.job_count = 20
    configuration.scenario.machine_count = 5
    configuration.scenario.seed = 123

    adapter = factory(configuration)

    try:
        adapter.initialize()

        assert len(adapter.engine.factory.jobs) == 20
        assert len(adapter.engine.factory.machines) == 5

    finally:
        adapter.close()


def test_configuration_is_isolated(factory):
    configuration = create_configuration(
        SchedulerType.FIFO
    )

    adapter = factory(configuration)

    try:
        configuration.scheduler = SchedulerType.EDD

        assert adapter.scheduler == SchedulerType.FIFO

    finally:
        adapter.close()


def test_closing_one_adapter_does_not_affect_another(
    factory,
):
    configuration = create_configuration(
        SchedulerType.FIFO
    )

    first = factory(configuration)
    second = factory(configuration)

    try:
        first.initialize()
        second.initialize()

        first.close()

        result = second.step()

        assert result.current_time >= 0

    finally:
        first.close()
        second.close()


def test_unsupported_scheduler_is_rejected(factory):
    configuration = create_configuration(
        SchedulerType.FIFO
    )

    invalid_configuration = configuration.model_copy(
        update={"scheduler": "UNKNOWN"}
    )

    with pytest.raises(
        ValueError,
        match="Unsupported scheduler",
    ):
        factory(invalid_configuration)