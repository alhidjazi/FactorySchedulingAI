import json
from dataclasses import asdict
from unittest.mock import Mock

import numpy as np
import pytest

from agents.evaluate_maskable_ppo import evaluate_episode
from bridge.adapters.base import (
    AdapterStepResult,
    SchedulerAdapter,
)
from bridge.adapters.ppo import PPOAdapter
from bridge.model_registry import ModelRegistry
from bridge.scenario_factory import create_scenario_config
from bridge.schemas import (
    BreakdownConfig,
    ConfigurePayload,
    ScenarioSettings,
    SchedulerType,
    SetupConfig,
)
from factory_sim.metrics import SimulationMetrics
from factory_sim.simulation import SimulationEngine
from rl_env.factory_env import FactorySchedulingEnv

MAX_STEPS = 10000
SEEDS = [42, 123, 2026]


def create_configuration(
    seed: int = 42,
    combined: bool = False,
    deterministic: bool = True,
) -> ConfigurePayload:
    """Create a deterministic PPO adapter configuration."""

    return ConfigurePayload(
        scheduler=SchedulerType.PPO,
        model_id="test_model",
        deterministic=deterministic,
        scenario=ScenarioSettings(
            seed=seed,
            processing_time_uncertainty=(
                0.20 if combined else 0.0
            ),
            breakdown=(
                BreakdownConfig(
                    machine_id="M1",
                    breakdown_time=25.0,
                    repair_time=5.0,
                )
                if combined
                else None
            ),
            setup=(
                SetupConfig(
                    family_count=3,
                    time_scale=1.0,
                )
                if combined
                else None
            ),
        ),
    )


def predict_first_valid(
    observation,
    *,
    action_masks,
    deterministic=True,
):
    """Select the first feasible scheduling action."""

    valid_actions = np.flatnonzero(action_masks)

    if not len(valid_actions):
        raise RuntimeError("No valid action.")

    return np.asarray(valid_actions[0]), None


def create_mock_registry(configuration):
    """Create a registry with a deterministic mock policy."""

    config = create_scenario_config(
        configuration.scenario
    )

    env = FactorySchedulingEnv(config=config)

    try:
        model = Mock()
        model.observation_space = env.observation_space
        model.action_space = env.action_space
        model.predict.side_effect = predict_first_valid

    finally:
        env.close()

    registry = Mock(spec=ModelRegistry)
    registry.load_model.return_value = model

    return registry, model


@pytest.fixture
def adapter_bundle():
    configuration = create_configuration()

    registry, model = create_mock_registry(
        configuration
    )

    adapter = PPOAdapter(
        configuration=configuration,
        model_registry=registry,
    )

    try:
        yield adapter, registry, model

    finally:
        adapter.close()


@pytest.fixture
def adapter(adapter_bundle):
    return adapter_bundle[0]


def execute_adapter(adapter):
    """Execute an initialized adapter safely."""

    results = []

    for _ in range(MAX_STEPS):
        if adapter.is_done:
            break

        results.append(adapter.step())

    assert adapter.is_done, (
        "Maximum adapter step count exceeded."
    )

    return results


def test_adapter_implements_interface(adapter):
    assert isinstance(adapter, SchedulerAdapter)


def test_scheduler(adapter):
    assert adapter.scheduler == SchedulerType.PPO


@pytest.mark.parametrize(
    "scheduler",
    [
        SchedulerType.FIFO,
        SchedulerType.SPT,
        SchedulerType.EDD,
    ],
)
def test_rejects_baseline_schedulers(scheduler):
    with pytest.raises(
        ValueError,
        match="supports only PPO",
    ):
        PPOAdapter(
            ConfigurePayload(scheduler=scheduler),
            Mock(spec=ModelRegistry),
        )


def test_initial_state(adapter):
    assert not adapter.is_done
    assert adapter.decision_count == 0
    assert adapter.cumulative_reward == 0.0


def test_engine_before_initialization(adapter):
    with pytest.raises(
        RuntimeError,
        match="not initialized",
    ):
        _ = adapter.engine


def test_step_before_initialization(adapter):
    with pytest.raises(
        RuntimeError,
        match="not initialized",
    ):
        adapter.step()


def test_initialize(adapter):
    adapter.initialize()

    assert isinstance(
        adapter.engine,
        SimulationEngine,
    )

    assert adapter.engine.current_time >= 0
    assert not adapter.is_done
    assert adapter.decision_count == 0


def test_initialize_loads_model(adapter_bundle):
    adapter, registry, _ = adapter_bundle

    adapter.initialize()

    registry.load_model.assert_called_once()

    arguments = registry.load_model.call_args.kwargs

    assert arguments["model_id"] == "test_model"
    assert arguments["config"].seed == 42


def test_initialize_twice(adapter):
    adapter.initialize()

    with pytest.raises(
        RuntimeError,
        match="already initialized",
    ):
        adapter.initialize()


def test_configuration_is_copied():
    configuration = create_configuration()

    registry, _ = create_mock_registry(
        configuration
    )

    adapter = PPOAdapter(configuration, registry)

    try:
        configuration.model_id = "modified_model"
        configuration.scenario.seed = 123

        adapter.initialize()

        arguments = registry.load_model.call_args.kwargs

        assert arguments["model_id"] == "test_model"
        assert arguments["config"].seed == 42

    finally:
        adapter.close()


def test_model_loading_failure(adapter_bundle):
    adapter, registry, _ = adapter_bundle

    registry.load_model.side_effect = RuntimeError(
        "Model loading failed."
    )

    with pytest.raises(
        RuntimeError,
        match="Model loading failed",
    ):
        adapter.initialize()

    assert not adapter.is_done

    with pytest.raises(
        RuntimeError,
        match="not initialized",
    ):
        adapter.step()


def test_step_returns_adapter_result(adapter):
    adapter.initialize()

    result = adapter.step()

    assert isinstance(
        result,
        AdapterStepResult,
    )


def test_one_decision_per_step(adapter):
    adapter.initialize()

    results = execute_adapter(adapter)

    assert all(
        len(result.decisions) == 1
        for result in results
    )


def test_observation_and_action_mask(adapter):
    adapter.initialize()

    result = adapter.step()

    decision = result.decisions[0]

    assert decision.observation is not None
    assert decision.action_mask is not None

    assert len(decision.observation) == 109
    assert len(decision.action_mask) == 30

    assert all(
        0.0 <= value <= 1.0
        for value in decision.observation
    )

    assert decision.valid_action_count == sum(
        decision.action_mask
    )


def test_selected_actions_are_valid(adapter):
    adapter.initialize()

    results = execute_adapter(adapter)

    for result in results:
        decision = result.decisions[0]

        assert decision.action_index is not None
        assert decision.action_mask is not None

        assert decision.action_mask[
            decision.action_index
        ]


def test_action_decoding(adapter):
    adapter.initialize()

    result = adapter.step()

    decision = result.decisions[0]

    job_index, machine_index = divmod(
        decision.action_index,
        3,
    )

    assert decision.job_id == f"J{job_index + 1}"
    assert decision.machine_id == f"M{machine_index + 1}"


def test_decision_timestamp(adapter):
    adapter.initialize()

    previous_time = adapter.engine.current_time

    result = adapter.step()

    assert (
        result.decisions[0].simulation_time
        == previous_time
    )

    assert result.previous_time == previous_time


def test_simulation_time_consistency(adapter):
    adapter.initialize()

    previous_time = adapter.engine.current_time

    results = execute_adapter(adapter)

    for result in results:
        assert result.previous_time == previous_time

        assert (
            result.current_time
            >= result.previous_time
        )

        previous_time = result.current_time


@pytest.mark.parametrize(
    "deterministic",
    [True, False],
)
def test_prediction_configuration(deterministic):
    configuration = create_configuration(
        deterministic=deterministic
    )

    registry, model = create_mock_registry(
        configuration
    )

    adapter = PPOAdapter(configuration, registry)

    try:
        adapter.initialize()
        adapter.step()

        arguments = model.predict.call_args.kwargs

        assert (
            arguments["deterministic"]
            is deterministic
        )

        assert arguments["action_masks"].shape == (30,)

    finally:
        adapter.close()


def test_cumulative_reward(adapter):
    adapter.initialize()

    results = execute_adapter(adapter)

    cumulative_reward = 0.0

    for result in results:
        decision = result.decisions[0]

        cumulative_reward += decision.reward

        assert (
            decision.cumulative_reward
            == cumulative_reward
        )

        assert (
            result.info["cumulative_reward"]
            == cumulative_reward
        )

    assert (
        adapter.cumulative_reward
        == cumulative_reward
    )


def test_decision_count(adapter):
    adapter.initialize()

    results = execute_adapter(adapter)

    expected_count = sum(
        len(job.operations)
        for job in adapter.engine.factory.jobs.values()
    )

    assert adapter.decision_count == expected_count
    assert len(results) == expected_count


def test_event_stream(adapter):
    adapter.initialize()

    results = execute_adapter(adapter)

    streamed_events = [
        event
        for result in results
        for event in result.events
    ]

    assert streamed_events == adapter.engine.event_log


def test_event_payload_is_independent(adapter):
    adapter.initialize()

    results = execute_adapter(adapter)

    event = next(
        event
        for result in results
        for event in result.events
    )

    original = dict(adapter.engine.event_log[0])

    event["event"] = "modified"

    assert adapter.engine.event_log[0] == original


def test_completion(adapter):
    adapter.initialize()

    results = execute_adapter(adapter)

    assert adapter.is_done
    assert results[-1].terminated
    assert not results[-1].truncated

    assert all(
        job.is_completed
        for job in adapter.engine.factory.jobs.values()
    )


def test_metrics_only_on_completion(adapter):
    adapter.initialize()

    results = execute_adapter(adapter)

    assert all(
        result.metrics is None
        for result in results[:-1]
    )

    assert results[-1].metrics is not None


def test_final_metrics(adapter):
    adapter.initialize()

    results = execute_adapter(adapter)

    expected_metrics = asdict(
        SimulationMetrics.calculate(
            adapter.engine
        )
    )

    assert results[-1].metrics == expected_metrics


def test_step_after_completion(adapter):
    adapter.initialize()

    execute_adapter(adapter)

    with pytest.raises(
        RuntimeError,
        match="already completed",
    ):
        adapter.step()


def test_json_serialization(adapter):
    adapter.initialize()

    results = execute_adapter(adapter)

    for result in results:
        payload = json.dumps(
            result.to_dict(),
            allow_nan=False,
        )

        decoded = json.loads(payload)

        assert decoded["done"] == result.done

        assert (
            decoded["current_time"]
            == result.current_time
        )


def test_invalid_model_action(adapter_bundle):
    adapter, _, model = adapter_bundle

    adapter.initialize()

    model.predict.side_effect = None
    model.predict.return_value = (
        np.asarray(999),
        None,
    )

    with pytest.raises(
        RuntimeError,
        match="invalid action",
    ):
        adapter.step()

    assert adapter.decision_count == 0
    assert not adapter.is_done


def test_masked_action_is_rejected(adapter_bundle):
    adapter, _, model = adapter_bundle

    adapter.initialize()

    def predict_invalid(
        observation,
        *,
        action_masks,
        deterministic=True,
    ):
        invalid_actions = np.flatnonzero(
            ~action_masks
        )

        return np.asarray(invalid_actions[0]), None

    model.predict.side_effect = predict_invalid

    with pytest.raises(
        RuntimeError,
        match="invalid action",
    ):
        adapter.step()

    assert adapter.decision_count == 0


def test_failed_adapter_cannot_continue(adapter_bundle):
    adapter, _, model = adapter_bundle

    adapter.initialize()

    model.predict.side_effect = RuntimeError(
        "Inference failed."
    )

    with pytest.raises(
        RuntimeError,
        match="Inference failed",
    ):
        adapter.step()

    with pytest.raises(
        RuntimeError,
        match="adapter has failed",
    ):
        adapter.step()


def test_close_before_initialization(adapter):
    adapter.close()

    with pytest.raises(
        RuntimeError,
        match="closed",
    ):
        adapter.initialize()


def test_close_releases_engine(adapter):
    adapter.initialize()

    adapter.close()

    with pytest.raises(
        RuntimeError,
        match="not initialized",
    ):
        _ = adapter.engine


def test_close_is_idempotent(adapter):
    adapter.initialize()

    adapter.close()
    adapter.close()


def test_step_after_close(adapter):
    adapter.initialize()

    adapter.close()

    with pytest.raises(
        RuntimeError,
        match="closed",
    ):
        adapter.step()


def test_initialize_after_close(adapter):
    adapter.initialize()

    adapter.close()

    with pytest.raises(
        RuntimeError,
        match="closed",
    ):
        adapter.initialize()


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("combined", [False, True])
def test_evaluation_adapter_equivalence(
    seed,
    combined,
):
    """Compare the adapter with the evaluation pipeline."""

    configuration = create_configuration(
        seed=seed,
        combined=combined,
    )

    registry, model = create_mock_registry(
        configuration
    )

    config = create_scenario_config(
        configuration.scenario
    )

    reference = {}

    def capture_reference(benchmark, engine):
        reference["events"] = [
            dict(event)
            for event in engine.event_log
        ]

        reference["metrics"] = asdict(
            SimulationMetrics.calculate(engine)
        )

    evaluation = evaluate_episode(
        model=model,
        config=config,
        on_complete=capture_reference,
    )

    adapter = PPOAdapter(configuration, registry)

    try:
        adapter.initialize()

        results = execute_adapter(adapter)

        assert evaluation.terminated
        assert not evaluation.truncated

        assert (
            evaluation.episode_length
            == adapter.decision_count
        )

        assert (
            evaluation.episode_reward
            == adapter.cumulative_reward
        )

        assert (
            results[-1].metrics
            == reference["metrics"]
        )

        streamed_events = [
            event
            for result in results
            for event in result.events
        ]

        assert (
            streamed_events
            == reference["events"]
        )

    finally:
        adapter.close()