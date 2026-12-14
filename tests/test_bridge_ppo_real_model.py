import json
from dataclasses import asdict
from unittest.mock import patch

import numpy as np
import pytest

from agents.evaluate_maskable_ppo import evaluate_episode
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

MODEL_IDS = [
    "protocol_seed42_50k",
    "protocol_seed43_50k",
    "protocol_seed44_50k",
]

SEEDS = [42, 123, 2026]

MAX_STEPS = 10000


@pytest.fixture(scope="module")
def registry():
    """Share trusted trained models across integration tests."""

    instance = ModelRegistry(device="cpu")

    try:
        yield instance
    finally:
        instance.clear_cache()


def create_configuration(
    model_id: str,
    seed: int,
    combined: bool,
) -> ConfigurePayload:
    """Create a real-model evaluation configuration."""

    return ConfigurePayload(
        scheduler=SchedulerType.PPO,
        model_id=model_id,
        deterministic=True,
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


@pytest.mark.parametrize("model_id", MODEL_IDS)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("combined", [False, True])
def test_real_model_evaluation_adapter_equivalence(
    registry,
    model_id,
    seed,
    combined,
):
    """Verify identical results with a trained PPO policy."""

    available_models = {
        info.model_id
        for info in registry.list_models()
    }

    if model_id not in available_models:
        pytest.skip(
            f"Trained checkpoint is unavailable: {model_id}"
        )

    configuration = create_configuration(
        model_id=model_id,
        seed=seed,
        combined=combined,
    )

    config = create_scenario_config(
        configuration.scenario
    )

    model = registry.load_model(
        model_id=model_id,
        config=config,
    )

    reference = {}

    def capture_reference(_benchmark, engine):
        reference["events"] = [
            dict(event)
            for event in engine.event_log
        ]

        reference["metrics"] = asdict(
            SimulationMetrics.calculate(engine)
        )

        reference["current_time"] = float(
            engine.current_time
        )

    reference_actions = []
    original_predict = model.predict

    def capture_prediction(*args, **kwargs):
        action, state = original_predict(
            *args,
            **kwargs,
        )

        reference_actions.append(
            int(np.asarray(action).item())
        )

        return action, state

    with patch.object(
        model,
        "predict",
        side_effect=capture_prediction,
    ):
        evaluation = evaluate_episode(
            model=model,
            config=config,
            on_complete=capture_reference,
        )

    adapter = PPOAdapter(
        configuration=configuration,
        model_registry=registry,
    )

    results = []

    try:
        adapter.initialize()

        for _ in range(MAX_STEPS):
            if adapter.is_done:
                break

            result = adapter.step()

            json.dumps(
                result.to_dict(),
                allow_nan=False,
            )

            results.append(result)

        assert adapter.is_done, (
            "Maximum adapter step count exceeded."
        )

        assert results

        final_result = results[-1]

        assert evaluation.terminated
        assert not evaluation.truncated

        assert final_result.terminated
        assert not final_result.truncated

        assert (
            evaluation.episode_length
            == adapter.decision_count
        )

        assert (
            evaluation.episode_reward
            == adapter.cumulative_reward
        )

        assert (
            adapter.engine.current_time
            == reference["current_time"]
        )

        assert (
            final_result.metrics
            == reference["metrics"]
        )

        decisions = [
            decision
            for result in results
            for decision in result.decisions
        ]

        streamed_actions = [
            decision.action_index
            for decision in decisions
        ]

        assert streamed_actions == reference_actions

        assert len(decisions) == sum(
            len(job.operations)
            for job in adapter.engine.factory.jobs.values()
        )

        for decision in decisions:
            assert decision.action_index is not None
            assert decision.action_mask is not None
            assert decision.observation is not None

            assert len(decision.observation) == 109
            assert len(decision.action_mask) == 30

            assert decision.action_mask[
                decision.action_index
            ]

            assert decision.valid_action_count == sum(
                decision.action_mask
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

        assert (
            streamed_events
            == adapter.engine.event_log
        )

        assert all(
            job.is_completed
            for job in adapter.engine.factory.jobs.values()
        )

    finally:
        adapter.close()