import numpy as np
import pytest

from agents.evaluate_maskable_ppo import (
    EvaluationResult,
    evaluate_episode,
    evaluate_model,
)
from experiments.results import save_results
from experiments.scenarios import ScenarioConfig
from rl_env.factory_env import FactorySchedulingEnv


class MockMaskedModel:
    """Deterministic model for testing the evaluation pipeline."""

    def __init__(self, config: ScenarioConfig):
        env = FactorySchedulingEnv(config=config)

        self.observation_space = env.observation_space
        self.action_space = env.action_space

        env.close()

    def predict(
        self,
        observation,
        action_masks=None,
        deterministic=True,
    ):
        assert self.observation_space.contains(observation)
        assert action_masks is not None
        assert deterministic

        valid_actions = np.flatnonzero(action_masks)

        if len(valid_actions) == 0:
            raise RuntimeError("No valid actions available.")

        return np.asarray(valid_actions[0]), None


@pytest.fixture
def config():
    return ScenarioConfig(
        scenario_id="baseline_10x3",
        job_count=10,
        machine_count=3,
        seed=123,
    )


@pytest.fixture
def model(config):
    return MockMaskedModel(config)


def test_evaluate_episode_completes_successfully(
    model,
    config,
):
    result = evaluate_episode(model, config)

    assert isinstance(result, EvaluationResult)
    assert result.terminated is True
    assert result.truncated is False


def test_evaluate_episode_returns_valid_metrics(
    model,
    config,
):
    result = evaluate_episode(model, config)
    metrics = result.benchmark

    assert metrics.scenario_id == config.scenario_id
    assert metrics.seed == config.seed
    assert metrics.scheduler == "PPO"

    assert metrics.makespan > 0
    assert metrics.mean_flow_time > 0
    assert metrics.total_tardiness >= 0
    assert metrics.mean_tardiness >= 0

    assert metrics.mean_tardiness == pytest.approx(
        metrics.total_tardiness / config.job_count
    )

    assert 0 <= metrics.overall_machine_utilization <= 100


def test_evaluate_episode_returns_machine_utilization(
    model,
    config,
):
    result = evaluate_episode(model, config)

    utilization = result.benchmark.machine_utilization

    assert set(utilization) == {"M1", "M2", "M3"}

    for value in utilization.values():
        assert 0 <= value <= 100


def test_evaluate_episode_returns_valid_episode_length(
    model,
    config,
):
    result = evaluate_episode(model, config)

    minimum_steps = (
        config.job_count * config.min_operations
    )

    maximum_steps = (
        config.job_count * config.max_operations
    )

    assert minimum_steps <= result.episode_length <= maximum_steps


def test_evaluate_episode_returns_finite_reward(
    model,
    config,
):
    result = evaluate_episode(model, config)

    assert np.isfinite(result.episode_reward)
    assert result.episode_reward <= 0


def test_evaluate_episode_is_reproducible(
    model,
    config,
):
    first = evaluate_episode(model, config)
    second = evaluate_episode(model, config)

    assert first == second


def test_evaluate_model_supports_multiple_seeds(model):
    seeds = [123, 456, 789]

    results = evaluate_model(model, seeds)

    assert len(results) == len(seeds)

    assert [
        result.benchmark.seed
        for result in results
    ] == seeds

    assert all(
        result.terminated and not result.truncated
        for result in results
    )


def test_evaluate_model_rejects_empty_seeds(model):
    with pytest.raises(
        ValueError,
        match="At least one evaluation seed",
    ):
        evaluate_model(model, [])


def test_evaluate_model_rejects_duplicate_seeds(model):
    with pytest.raises(
        ValueError,
        match="Evaluation seeds must be unique",
    ):
        evaluate_model(model, [123, 123])


def test_evaluate_episode_rejects_incompatible_model(model):
    incompatible_config = ScenarioConfig(
        scenario_id="baseline_25x3",
        job_count=25,
        machine_count=3,
        seed=123,
    )

    with pytest.raises(
        ValueError,
        match="observation spaces do not match",
    ):
        evaluate_episode(
            model,
            incompatible_config,
        )


def test_evaluation_results_can_be_exported(
    model,
    config,
    tmp_path,
):
    result = evaluate_episode(model, config)

    output_path = tmp_path / "ppo_results.csv"

    save_results(
        config=config,
        results=[result.benchmark],
        output_path=output_path,
    )

    assert output_path.is_file()

    content = output_path.read_text(
        encoding="utf-8"
    )

    assert "scenario_id,seed" in content
    assert "baseline_10x3,123,10,3,PPO" in content
