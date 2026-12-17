"""Failure injection and resource cleanup regression tests."""

import gc
import weakref
from dataclasses import replace
from unittest.mock import Mock, PropertyMock

import numpy as np
import pytest

from bridge.adapters.factory import SchedulerAdapterFactory
from bridge.adapters.ppo import PPOAdapter
from bridge.model_registry import ModelRegistry
from bridge.schemas import ConfigurePayload, SchedulerType
from bridge.simulation_controller import (
    SimulationController,
    SimulationControllerError,
)

SCHEDULERS = (
    SchedulerType.FIFO,
    SchedulerType.SPT,
    SchedulerType.EDD,
    SchedulerType.PPO,
)


@pytest.fixture(scope="module")
def registry():
    instance = ModelRegistry(device="cpu")

    yield instance

    instance.clear_cache()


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


def assert_error_state(controller):
    state = controller.get_state()

    assert state["status"] == "error"
    assert state["is_finished"] is True
    assert state["is_active"] is False
    assert state["simulation_ready"] is False


def assert_released(*references):
    gc.collect()

    assert all(
        reference() is None
        for reference in references
    )


def test_factory_failure_leaves_no_adapter():
    factory = Mock(
        side_effect=RuntimeError("Factory failed.")
    )

    controller = SimulationController(factory)

    try:
        controller.configure(
            make_configuration(SchedulerType.FIFO)
        )

        with pytest.raises(SimulationControllerError):
            controller.start()

        assert_error_state(controller)

        assert controller.adapter is None

        assert (
            "Factory failed"
            in controller.error_message
        )

    finally:
        controller.close()


@pytest.mark.parametrize("scheduler", SCHEDULERS)
def test_initialization_failure_releases_resources(
    adapter_factory,
    scheduler,
):
    references = []

    def failing_factory(configuration):
        adapter = adapter_factory.create(configuration)

        original_initialize = adapter.initialize

        def fail_after_initialization():
            original_initialize()

            references.append(
                weakref.ref(adapter)
            )

            references.append(
                weakref.ref(adapter.engine)
            )

            raise RuntimeError(
                "Injected initialization failure."
            )

        adapter.initialize = fail_after_initialization

        return adapter

    controller = SimulationController(failing_factory)

    try:
        controller.configure(
            make_configuration(scheduler)
        )

        with pytest.raises(SimulationControllerError):
            controller.start()

        assert_error_state(controller)

        assert controller.adapter is None

        assert len(references) == 2

        assert_released(*references)

    finally:
        controller.close()


@pytest.mark.parametrize("scheduler", SCHEDULERS)
def test_step_failure_releases_resources(
    controller,
    scheduler,
):
    start_controller(controller, scheduler)

    controller.tick()

    adapter_ref = weakref.ref(controller.adapter)
    engine_ref = weakref.ref(controller.adapter.engine)

    def fail_step():
        raise RuntimeError("Injected step failure.")

    controller.adapter.step = fail_step

    with pytest.raises(SimulationControllerError):
        controller.tick()

    assert_error_state(controller)

    assert controller.adapter is None

    assert (
        "Injected step failure"
        in controller.error_message
    )

    assert controller.get_state()["step_count"] == 1

    assert_released(adapter_ref, engine_ref)


@pytest.mark.parametrize("scheduler", SCHEDULERS)
def test_recovery_after_step_failure(
    controller,
    scheduler,
):
    start_controller(controller, scheduler)

    old_run_id = controller.run_id

    def fail_step():
        raise RuntimeError("Injected step failure.")

    controller.adapter.step = fail_step

    with pytest.raises(SimulationControllerError):
        controller.tick()

    assert_error_state(controller)

    start_controller(controller, scheduler)

    assert controller.run_id != old_run_id
    assert controller.error_message is None

    controller.tick()

    state = controller.get_state()

    assert state["status"] == "running"
    assert state["step_count"] == 1


def test_cleanup_failure_preserves_original_error(
    controller,
):
    start_controller(
        controller,
        SchedulerType.FIFO,
    )

    original_close = controller.adapter.close

    def fail_step():
        raise RuntimeError("Primary step failure.")

    def fail_close():
        original_close()

        raise RuntimeError("Secondary cleanup failure.")

    controller.adapter.step = fail_step
    controller.adapter.close = fail_close

    with pytest.raises(SimulationControllerError):
        controller.tick()

    assert_error_state(controller)

    assert controller.adapter is None

    assert (
        "Primary step failure"
        in controller.error_message
    )

    assert (
        "Secondary cleanup failure"
        in controller.error_message
    )


def test_failed_cleanup_is_not_repeated(controller):
    start_controller(
        controller,
        SchedulerType.FIFO,
    )

    original_close = controller.adapter.close

    close_calls = []

    def fail_close():
        close_calls.append(True)

        original_close()

        raise RuntimeError("Cleanup failed.")

    controller.adapter.close = fail_close

    with pytest.raises(SimulationControllerError):
        controller.reset()

    assert_error_state(controller)

    assert controller.adapter is None

    controller.close()
    controller.close()

    assert len(close_calls) == 1

    assert controller.get_state()["status"] == "idle"


def test_ppo_environment_reset_failure_closes_env(
    monkeypatch,
):
    model_registry = Mock(spec=ModelRegistry)
    environment = Mock()

    environment.reset.side_effect = RuntimeError(
        "Environment reset failed."
    )

    monkeypatch.setattr(
        "bridge.adapters.ppo.FactorySchedulingEnv",
        Mock(return_value=environment),
    )

    adapter = PPOAdapter(
        make_configuration(SchedulerType.PPO),
        model_registry,
    )

    try:
        with pytest.raises(
            RuntimeError,
            match="Environment reset failed",
        ):
            adapter.initialize()

        environment.close.assert_called_once_with()

        assert adapter._env is None
        assert adapter._model is None
        assert adapter._observation is None

    finally:
        adapter.close()

    environment.close.assert_called_once_with()


def test_ppo_empty_initial_mask_closes_env(
    monkeypatch,
):
    model_registry = Mock(spec=ModelRegistry)
    environment = Mock()

    environment.reset.return_value = (
        np.zeros(109, dtype=np.float32),
        {},
    )

    environment.action_masks.return_value = np.zeros(
        30,
        dtype=bool,
    )

    monkeypatch.setattr(
        "bridge.adapters.ppo.FactorySchedulingEnv",
        Mock(return_value=environment),
    )

    adapter = PPOAdapter(
        make_configuration(SchedulerType.PPO),
        model_registry,
    )

    try:
        with pytest.raises(
            RuntimeError,
            match="No valid scheduling action",
        ):
            adapter.initialize()

        environment.close.assert_called_once_with()

        assert adapter._env is None
        assert adapter._model is None

    finally:
        adapter.close()


def test_ppo_reset_and_cleanup_failure_preserves_error(
    monkeypatch,
):
    model_registry = Mock(spec=ModelRegistry)
    environment = Mock()

    environment.reset.side_effect = RuntimeError(
        "Primary reset failure."
    )

    environment.close.side_effect = RuntimeError(
        "Secondary cleanup failure."
    )

    monkeypatch.setattr(
        "bridge.adapters.ppo.FactorySchedulingEnv",
        Mock(return_value=environment),
    )

    def factory(configuration):
        return PPOAdapter(
            configuration,
            model_registry,
        )

    controller = SimulationController(factory)

    try:
        controller.configure(
            make_configuration(SchedulerType.PPO)
        )

        with pytest.raises(SimulationControllerError):
            controller.start()

        assert_error_state(controller)

        assert controller.adapter is None

        assert (
            "Primary reset failure"
            in controller.error_message
        )

        assert (
            "Secondary cleanup failure"
            in controller.error_message
        )

        environment.close.assert_called_once_with()

    finally:
        controller.close()


def test_ppo_inference_failure_preserves_model_cache(
    controller,
    registry,
    monkeypatch,
):
    start_controller(
        controller,
        SchedulerType.PPO,
    )

    model = controller.adapter._model

    cache_count = registry.cached_model_count

    engine_ref = weakref.ref(controller.adapter.engine)
    env_ref = weakref.ref(controller.adapter._env)

    with monkeypatch.context() as patch:
        patch.setattr(
            model,
            "predict",
            Mock(
                side_effect=RuntimeError(
                    "Inference failed."
                )
            ),
        )

        with pytest.raises(SimulationControllerError):
            controller.tick()

    assert_error_state(controller)

    assert controller.adapter is None

    assert_released(engine_ref, env_ref)

    assert registry.cached_model_count == cache_count

    start_controller(
        controller,
        SchedulerType.PPO,
    )

    assert controller.adapter._model is model

    controller.tick()

    assert controller.get_state()["step_count"] == 1


# ============================================================
# TRUNCATION RESOURCE CLEANUP
# ============================================================


def inject_truncation(controller, monkeypatch):
    """Inject a terminal truncated result into a real adapter."""

    adapter = controller.adapter

    with monkeypatch.context() as patch:
        original_step = adapter.step

        def truncated_step():
            result = original_step()

            patch.setattr(
                type(adapter),
                "is_done",
                PropertyMock(return_value=True),
            )

            return replace(
                result,
                terminated=False,
                truncated=True,
                metrics=None,
                info={
                    **result.info,
                    "termination_reason": "Injected truncation.",
                },
            )

        patch.setattr(
            adapter,
            "step",
            truncated_step,
        )

        result = controller.tick()

    return result


@pytest.mark.parametrize("scheduler", SCHEDULERS)
@pytest.mark.parametrize(
    "cleanup_operation",
    ["reset", "configure", "close"],
)
def test_truncation_resource_cleanup(
    controller,
    scheduler,
    cleanup_operation,
    monkeypatch,
):
    start_controller(controller, scheduler)

    adapter_ref = weakref.ref(controller.adapter)
    engine_ref = weakref.ref(controller.adapter.engine)

    old_run_id = controller.run_id

    result = inject_truncation(
        controller,
        monkeypatch,
    )

    assert result.truncated is True
    assert result.terminated is False

    assert_error_state(controller)

    assert controller.error_message == (
        "Injected truncation."
    )

    assert controller.run_id == old_run_id
    assert controller.step_count == 1

    assert controller.last_result is result

    if cleanup_operation == "reset":
        controller.reset()

        assert controller.get_state()["status"] == "idle"

    elif cleanup_operation == "configure":
        controller.configure(
            make_configuration(scheduler)
        )

        assert (
            controller.get_state()["status"]
            == "configured"
        )

    else:
        controller.close()

        assert controller.get_state()["status"] == "idle"

    assert controller.adapter is None
    assert controller.run_id is None
    assert controller.last_result is None
    assert controller.error_message is None
    assert controller.step_count == 0

    assert_released(
        adapter_ref,
        engine_ref,
    )


def test_ppo_truncation_recovery_preserves_cache(
    controller,
    registry,
    monkeypatch,
):
    start_controller(
        controller,
        SchedulerType.PPO,
    )

    old_run_id = controller.run_id

    model = controller.adapter._model
    cache_count = registry.cached_model_count

    adapter_ref = weakref.ref(controller.adapter)
    engine_ref = weakref.ref(controller.adapter.engine)
    env_ref = weakref.ref(controller.adapter._env)

    inject_truncation(
        controller,
        monkeypatch,
    )

    assert_error_state(controller)

    controller.configure(
        make_configuration(SchedulerType.PPO)
    )

    assert_released(
        adapter_ref,
        engine_ref,
        env_ref,
    )

    assert registry.cached_model_count == cache_count

    controller.start()

    assert controller.run_id != old_run_id
    assert controller.error_message is None
    assert controller.adapter._model is model

    result = controller.tick()

    assert result.truncated is False
    assert controller.step_count == 1
    assert controller.get_state()["status"] == "running"