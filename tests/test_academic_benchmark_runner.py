
"""Regression tests for the academic benchmark runner."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from experiments.academic_comparison import benchmark_runner as runner
from experiments.academic_comparison.protocol import MODEL_SPECS
from experiments.benchmark import BenchmarkResult


def make_benchmark(seed=20_000, scheduler="FIFO"):
    """Build a valid synthetic benchmark result."""

    return BenchmarkResult(
        scenario_id="baseline_10x3",
        seed=seed,
        scheduler=scheduler,
        makespan=80.0,
        mean_flow_time=40.0,
        total_tardiness=100.0,
        mean_tardiness=10.0,
        overall_machine_utilization=80.0,
        machine_utilization={
            "M1": 80.0,
            "M2": 80.0,
            "M3": 80.0,
        },
    )


def make_run(
    seed=20_000,
    scheduler="FIFO",
    spec=None,
):
    """Build a synthetic academic run record."""

    return runner.AcademicRunResult(
        benchmark=make_benchmark(seed, scheduler),
        model_id=spec.model_id if spec else None,
        model_seed=spec.model_seed if spec else None,
        checkpoint_sha256=spec.sha256 if spec else None,
        best_timestep=spec.best_timestep if spec else None,
        episode_reward=-0.5 if spec else None,
        episode_length=30 if spec else None,
        terminated=True,
        truncated=False,
        evaluation_wall_seconds=0.1 if spec else None,
    )


@pytest.fixture
def mocked_execution(monkeypatch):
    """Isolate benchmark execution from real model artifacts."""

    verify = Mock(
        side_effect=lambda models_dir, spec: {
            "checkpoint_path": str(
                models_dir / spec.model_id / "best_model.zip"
            ),
            "sha256": spec.sha256,
        }
    )

    baseline = Mock(
        side_effect=lambda config: [
            make_benchmark(config.seed, scheduler)
            for scheduler in runner.BASELINE_SCHEDULERS
        ]
    )

    load = Mock(
        side_effect=lambda metadata, spec: SimpleNamespace(
            num_timesteps=spec.best_timestep
        )
    )

    evaluate = Mock(
        side_effect=lambda model, config: SimpleNamespace(
            benchmark=make_benchmark(config.seed, "PPO"),
            episode_reward=-0.5,
            episode_length=30,
            terminated=True,
            truncated=False,
        )
    )

    set_threads = Mock()

    monkeypatch.setattr(runner, "validate_model", verify)
    monkeypatch.setattr(runner, "run_benchmark", baseline)
    monkeypatch.setattr(runner, "load_verified_model", load)
    monkeypatch.setattr(runner, "evaluate_episode", evaluate)
    monkeypatch.setattr(runner.gc, "collect", Mock())

    monkeypatch.setattr(
        runner.torch,
        "get_num_threads",
        lambda: 4,
    )

    monkeypatch.setattr(
        runner.torch,
        "set_num_threads",
        set_threads,
    )

    return SimpleNamespace(
        verify=verify,
        baseline=baseline,
        load=load,
        evaluate=evaluate,
        set_threads=set_threads,
    )


@pytest.mark.parametrize(
    "seeds",
    [
        [20_000, 20_001],
        [30_000, 30_001],
    ],
)
def test_valid_benchmark_seeds(seeds):
    assert runner.validate_benchmark_seeds(seeds) == tuple(seeds)


@pytest.mark.parametrize(
    "seeds,message",
    [
        ([], "empty"),
        ([20_000, 20_000], "Duplicate"),
        ([20_000.0], "integers"),
        ([True], "integers"),
        ([10_000], "Unexpected"),
        ([40_000], "Unexpected"),
        ([20_000, 30_000], "cannot be mixed"),
    ],
)
def test_invalid_benchmark_seeds(seeds, message):
    with pytest.raises(ValueError, match=message):
        runner.validate_benchmark_seeds(seeds)


def test_seed_iterator_is_supported():
    seeds = iter([20_000, 20_001])

    assert runner.validate_benchmark_seeds(seeds) == (
        20_000,
        20_001,
    )


def test_academic_run_identity():
    spec = MODEL_SPECS[0]

    result = make_run(
        scheduler="PPO",
        spec=spec,
    )

    assert result.run_key == (
        20_000,
        "PPO",
        spec.model_id,
    )


def test_academic_run_serialization():
    result = make_run()

    data = result.to_dict()

    assert data["benchmark"]["scheduler"] == "FIFO"
    assert data["model_id"] is None
    assert data["terminated"] is True
    assert data["truncated"] is False


def test_valid_benchmark_identity():
    runner.validate_benchmark_identity(
        make_benchmark(),
        scenario_seed=20_000,
        scheduler="FIFO",
    )


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("scenario_id", "baseline_25x3", "scenario"),
        ("seed", 20_001, "seed"),
        ("scheduler", "EDD", "scheduler"),
    ],
)
def test_invalid_benchmark_identity(field, value, message):
    result = replace(
        make_benchmark(),
        **{field: value},
    )

    with pytest.raises(ValueError, match=message):
        runner.validate_benchmark_identity(
            result,
            scenario_seed=20_000,
            scheduler="FIFO",
        )


def test_baseline_experiment_count(mocked_execution):
    results = runner.run_baseline_experiments(
        [20_000, 20_001]
    )

    assert len(results) == 6
    assert mocked_execution.baseline.call_count == 2

    assert [
        result.benchmark.scheduler
        for result in results
    ] == ["FIFO", "SPT", "EDD"] * 2


def test_baseline_model_fields_are_empty(mocked_execution):
    results = runner.run_baseline_experiments([20_000])

    for result in results:
        assert result.model_id is None
        assert result.model_seed is None
        assert result.checkpoint_sha256 is None
        assert result.best_timestep is None
        assert result.episode_reward is None
        assert result.episode_length is None
        assert result.evaluation_wall_seconds is None


@pytest.mark.parametrize(
    "schedulers",
    [
        ["FIFO", "SPT"],
        ["FIFO", "FIFO", "EDD"],
        ["FIFO", "SPT", "EDD", "PPO"],
    ],
)
def test_invalid_baseline_coverage(
    mocked_execution,
    schedulers,
):
    mocked_execution.baseline.side_effect = (
        lambda config: [
            make_benchmark(config.seed, scheduler)
            for scheduler in schedulers
        ]
    )

    with pytest.raises(
        ValueError,
        match="baseline scheduler coverage",
    ):
        runner.run_baseline_experiments([20_000])


def test_load_verified_model(monkeypatch):
    spec = MODEL_SPECS[0]

    model = SimpleNamespace(
        num_timesteps=spec.best_timestep
    )

    load = Mock(return_value=model)

    monkeypatch.setattr(
        runner.MaskablePPO,
        "load",
        load,
    )

    result = runner.load_verified_model(
        {"checkpoint_path": "best_model.zip"},
        spec,
    )

    assert result is model

    load.assert_called_once_with(
        "best_model.zip",
        device="cpu",
    )


def test_checkpoint_timestep_mismatch(monkeypatch):
    monkeypatch.setattr(
        runner.MaskablePPO,
        "load",
        Mock(
            return_value=SimpleNamespace(
                num_timesteps=0
            )
        ),
    )

    with pytest.raises(
        ValueError,
        match="Checkpoint timestep mismatch",
    ):
        runner.load_verified_model(
            {"checkpoint_path": "best_model.zip"},
            MODEL_SPECS[0],
        )


def test_ppo_model_loaded_once(
    mocked_execution,
    tmp_path,
):
    results = runner.run_ppo_experiments(
        [20_000, 20_001],
        models_dir=tmp_path,
        spec=MODEL_SPECS[0],
    )

    assert len(results) == 2
    assert mocked_execution.load.call_count == 1
    assert mocked_execution.evaluate.call_count == 2


def test_ppo_model_provenance(
    mocked_execution,
    tmp_path,
):
    spec = MODEL_SPECS[0]

    result = runner.run_ppo_experiments(
        [20_000],
        models_dir=tmp_path,
        spec=spec,
    )[0]

    assert result.model_id == spec.model_id
    assert result.model_seed == spec.model_seed
    assert result.checkpoint_sha256 == spec.sha256
    assert result.best_timestep == spec.best_timestep
    assert result.episode_length == 30
    assert result.episode_reward == -0.5
    assert result.evaluation_wall_seconds >= 0


@pytest.mark.parametrize(
    "terminated,truncated",
    [
        (False, False),
        (False, True),
        (True, True),
    ],
)
def test_incomplete_ppo_episode_is_rejected(
    mocked_execution,
    tmp_path,
    terminated,
    truncated,
):
    mocked_execution.evaluate.side_effect = (
        lambda model, config: SimpleNamespace(
            benchmark=make_benchmark(config.seed, "PPO"),
            episode_reward=-0.5,
            episode_length=30,
            terminated=terminated,
            truncated=truncated,
        )
    )

    with pytest.raises(
        RuntimeError,
        match="Incomplete PPO episode",
    ):
        runner.run_ppo_experiments(
            [20_000],
            models_dir=tmp_path,
            spec=MODEL_SPECS[0],
        )


@pytest.mark.parametrize(
    "reward",
    [float("nan"), float("inf"), float("-inf")],
)
def test_non_finite_episode_reward_is_rejected(
    mocked_execution,
    tmp_path,
    reward,
):
    mocked_execution.evaluate.side_effect = (
        lambda model, config: SimpleNamespace(
            benchmark=make_benchmark(config.seed, "PPO"),
            episode_reward=reward,
            episode_length=30,
            terminated=True,
            truncated=False,
        )
    )

    with pytest.raises(ValueError, match="Non-finite"):
        runner.run_ppo_experiments(
            [20_000],
            models_dir=tmp_path,
            spec=MODEL_SPECS[0],
        )


@pytest.mark.parametrize(
    "length",
    [0, 19, 41, 30.0, True],
)
def test_invalid_episode_length_is_rejected(
    mocked_execution,
    tmp_path,
    length,
):
    mocked_execution.evaluate.side_effect = (
        lambda model, config: SimpleNamespace(
            benchmark=make_benchmark(config.seed, "PPO"),
            episode_reward=-0.5,
            episode_length=length,
            terminated=True,
            truncated=False,
        )
    )

    with pytest.raises(ValueError, match="episode length"):
        runner.run_ppo_experiments(
            [20_000],
            models_dir=tmp_path,
            spec=MODEL_SPECS[0],
        )


def test_complete_academic_run_coverage():
    results = [
        make_run(scheduler=scheduler)
        for scheduler in runner.BASELINE_SCHEDULERS
    ]

    results.extend(
        make_run(scheduler="PPO", spec=spec)
        for spec in MODEL_SPECS
    )

    runner.validate_run_coverage(
        results,
        [20_000],
        MODEL_SPECS,
    )


def test_duplicate_academic_runs_are_rejected():
    result = make_run()

    with pytest.raises(ValueError, match="Duplicate"):
        runner.validate_run_coverage(
            [result, result],
            [20_000],
            MODEL_SPECS,
        )


def test_missing_academic_runs_are_rejected():
    with pytest.raises(ValueError, match="missing="):
        runner.validate_run_coverage(
            [make_run()],
            [20_000],
            MODEL_SPECS,
        )


def test_unexpected_academic_runs_are_rejected():
    results = [
        make_run(scheduler=scheduler)
        for scheduler in runner.BASELINE_SCHEDULERS
    ]

    results.extend(
        make_run(scheduler="PPO", spec=spec)
        for spec in MODEL_SPECS
    )

    results.append(make_run(seed=20_001))

    with pytest.raises(ValueError, match="unexpected=1"):
        runner.validate_run_coverage(
            results,
            [20_000],
            MODEL_SPECS,
        )


def test_multi_model_benchmark(
    mocked_execution,
    tmp_path,
):
    results = runner.run_academic_benchmark(
        [20_000, 20_001],
        models_dir=tmp_path,
    )

    assert len(results) == 12
    assert mocked_execution.baseline.call_count == 2
    assert mocked_execution.load.call_count == 3
    assert mocked_execution.evaluate.call_count == 6

    assert len({
        result.run_key
        for result in results
    }) == 12


def test_full_experiment_design_with_mock_models(
    mocked_execution,
    tmp_path,
):
    results = runner.run_academic_benchmark(
        range(30_000, 30_030),
        models_dir=tmp_path,
    )

    baseline = [
        result
        for result in results
        if result.model_id is None
    ]

    ppo = [
        result
        for result in results
        if result.model_id is not None
    ]

    assert len(results) == 180
    assert len(baseline) == 90
    assert len(ppo) == 90

    assert mocked_execution.baseline.call_count == 30
    assert mocked_execution.load.call_count == 3
    assert mocked_execution.evaluate.call_count == 90


def test_empty_model_specs_are_rejected(
    mocked_execution,
    tmp_path,
):
    with pytest.raises(ValueError, match="empty"):
        runner.run_academic_benchmark(
            [20_000],
            models_dir=tmp_path,
            specs=(),
        )


def test_duplicate_model_ids_are_rejected(
    mocked_execution,
    tmp_path,
):
    spec = MODEL_SPECS[0]

    with pytest.raises(ValueError, match="Duplicate model IDs"):
        runner.run_academic_benchmark(
            [20_000],
            models_dir=tmp_path,
            specs=(spec, spec),
        )


def test_duplicate_model_seeds_are_rejected(
    mocked_execution,
    tmp_path,
):
    spec = MODEL_SPECS[0]

    duplicate = replace(
        spec,
        model_id="different-model",
    )

    with pytest.raises(ValueError, match="Duplicate model seeds"):
        runner.run_academic_benchmark(
            [20_000],
            models_dir=tmp_path,
            specs=(spec, duplicate),
        )


def test_checkpoint_failure_prevents_execution(
    mocked_execution,
    tmp_path,
):
    mocked_execution.verify.side_effect = ValueError(
        "Invalid checkpoint"
    )

    with pytest.raises(ValueError, match="Invalid checkpoint"):
        runner.run_academic_benchmark(
            [20_000],
            models_dir=tmp_path,
        )

    mocked_execution.baseline.assert_not_called()
    mocked_execution.load.assert_not_called()
    mocked_execution.evaluate.assert_not_called()


def test_torch_thread_count_is_restored(
    mocked_execution,
    tmp_path,
):
    runner.run_academic_benchmark(
        [20_000],
        models_dir=tmp_path,
    )

    assert [
        call.args
        for call in mocked_execution.set_threads.call_args_list
    ] == [(1,), (4,)]


def test_torch_threads_restored_after_failure(
    mocked_execution,
    tmp_path,
):
    mocked_execution.evaluate.side_effect = RuntimeError(
        "Evaluation failure"
    )

    with pytest.raises(RuntimeError, match="Evaluation failure"):
        runner.run_academic_benchmark(
            [20_000],
            models_dir=tmp_path,
        )

    assert [
        call.args
        for call in mocked_execution.set_threads.call_args_list
    ] == [(1,), (4,)]


def test_model_cleanup_after_evaluation_failure(
    mocked_execution,
    tmp_path,
):
    mocked_execution.evaluate.side_effect = RuntimeError(
        "Evaluation failure"
    )

    with pytest.raises(RuntimeError, match="Evaluation failure"):
        runner.run_ppo_experiments(
            [20_000],
            models_dir=tmp_path,
            spec=MODEL_SPECS[0],
        )

    runner.gc.collect.assert_called_once()
