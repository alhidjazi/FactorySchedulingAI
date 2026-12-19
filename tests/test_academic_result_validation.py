
"""Regression tests for academic result integrity validation."""

from dataclasses import replace

import pytest

from experiments.academic_comparison.benchmark_runner import (
    AcademicRunResult,
)
from experiments.academic_comparison.protocol import (
    BASELINE_SCHEDULERS,
    MODEL_SPECS,
)
from experiments.academic_comparison.result_validation import (
    validate_academic_result,
    validate_academic_results,
    validate_benchmark_metrics,
    validate_numeric_value,
)
from experiments.benchmark import BenchmarkResult


def make_benchmark(
    seed=20_000,
    scheduler="FIFO",
):
    """Create a valid synthetic scheduling result."""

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
            "M1": 70.0,
            "M2": 80.0,
            "M3": 90.0,
        },
    )


def make_result(
    seed=20_000,
    scheduler="FIFO",
    spec=None,
):
    """Create a valid academic experiment record."""

    return AcademicRunResult(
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


def make_dataset(seeds):
    """Build a complete synthetic academic dataset."""

    results = []

    for seed in seeds:
        results.extend(
            make_result(seed, scheduler)
            for scheduler in BASELINE_SCHEDULERS
        )

        results.extend(
            make_result(seed, "PPO", spec)
            for spec in MODEL_SPECS
        )

    return results


@pytest.mark.parametrize("value", [0, 1, -1, 0.5])
def test_valid_numeric_values(value):
    validate_numeric_value(value, "metric")


@pytest.mark.parametrize(
    "value",
    [None, True, False, "10", [], {}],
)
def test_invalid_numeric_types(value):
    with pytest.raises(TypeError, match="numeric type"):
        validate_numeric_value(value, "metric")


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_non_finite_values(value):
    with pytest.raises(ValueError, match="Non-finite"):
        validate_numeric_value(value, "metric")


@pytest.mark.parametrize(
    "value,options,message",
    [
        (-1, {"minimum": 0}, "below minimum"),
        (101, {"maximum": 100}, "above maximum"),
        (0, {"strictly_positive": True}, "positive"),
        (-1, {"strictly_positive": True}, "positive"),
    ],
)
def test_numeric_bounds(value, options, message):
    with pytest.raises(ValueError, match=message):
        validate_numeric_value(
            value,
            "metric",
            **options,
        )


def test_valid_benchmark_metrics():
    validate_benchmark_metrics(make_benchmark())


def test_zero_tardiness_is_valid():
    benchmark = replace(
        make_benchmark(),
        total_tardiness=0.0,
        mean_tardiness=0.0,
    )

    validate_benchmark_metrics(benchmark)


@pytest.mark.parametrize(
    "field",
    [
        "makespan",
        "mean_flow_time",
        "total_tardiness",
        "mean_tardiness",
        "overall_machine_utilization",
    ],
)
@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_non_finite_benchmark_metrics(field, value):
    benchmark = replace(
        make_benchmark(),
        **{field: value},
    )

    with pytest.raises(ValueError, match="Non-finite"):
        validate_benchmark_metrics(benchmark)


@pytest.mark.parametrize(
    "field,value",
    [
        ("makespan", 0.0),
        ("makespan", -1.0),
        ("mean_flow_time", 0.0),
        ("mean_flow_time", -1.0),
        ("total_tardiness", -1.0),
        ("mean_tardiness", -1.0),
        ("overall_machine_utilization", -1.0),
        ("overall_machine_utilization", 101.0),
    ],
)
def test_invalid_benchmark_metric_bounds(field, value):
    benchmark = replace(
        make_benchmark(),
        **{field: value},
    )

    with pytest.raises(ValueError):
        validate_benchmark_metrics(benchmark)


def test_mean_flow_time_cannot_exceed_makespan():
    benchmark = replace(
        make_benchmark(),
        mean_flow_time=81.0,
    )

    with pytest.raises(ValueError, match="exceeds makespan"):
        validate_benchmark_metrics(benchmark)


def test_mean_tardiness_consistency():
    benchmark = replace(
        make_benchmark(),
        mean_tardiness=11.0,
    )

    with pytest.raises(
        ValueError,
        match="Inconsistent metric: mean_tardiness",
    ):
        validate_benchmark_metrics(benchmark)


def test_overall_utilization_consistency():
    benchmark = replace(
        make_benchmark(),
        overall_machine_utilization=81.0,
    )

    with pytest.raises(
        ValueError,
        match="Inconsistent metric: overall_machine_utilization",
    ):
        validate_benchmark_metrics(benchmark)


@pytest.mark.parametrize(
    "utilization",
    [
        {},
        {"M1": 80.0, "M2": 80.0},
        {"M1": 80.0, "M2": 80.0, "M4": 80.0},
        {
            "M1": 80.0,
            "M2": 80.0,
            "M3": 80.0,
            "M4": 80.0,
        },
    ],
)
def test_invalid_machine_ids(utilization):
    benchmark = replace(
        make_benchmark(),
        machine_utilization=utilization,
    )

    with pytest.raises(ValueError, match="utilization IDs"):
        validate_benchmark_metrics(benchmark)


@pytest.mark.parametrize(
    "value",
    [
        -1.0,
        101.0,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_machine_utilization(value):
    benchmark = replace(
        make_benchmark(),
        machine_utilization={
            "M1": value,
            "M2": 80.0,
            "M3": 80.0,
        },
    )

    with pytest.raises(ValueError):
        validate_benchmark_metrics(benchmark)


def test_invalid_utilization_mapping():
    benchmark = replace(
        make_benchmark(),
        machine_utilization=[],
    )

    with pytest.raises(TypeError, match="mapping"):
        validate_benchmark_metrics(benchmark)


def test_unexpected_scenario():
    benchmark = replace(
        make_benchmark(),
        scenario_id="baseline_25x3",
    )

    with pytest.raises(ValueError, match="scenario"):
        validate_benchmark_metrics(benchmark)


def test_unexpected_scheduler():
    benchmark = replace(
        make_benchmark(),
        scheduler="UNKNOWN",
    )

    with pytest.raises(ValueError, match="scheduler"):
        validate_benchmark_metrics(benchmark)


@pytest.mark.parametrize("seed", [10_000, 40_000, True])
def test_unexpected_scenario_seed(seed):
    benchmark = replace(
        make_benchmark(),
        seed=seed,
    )

    with pytest.raises(ValueError):
        validate_benchmark_metrics(benchmark)


@pytest.mark.parametrize(
    "scheduler",
    BASELINE_SCHEDULERS,
)
def test_valid_baseline_result(scheduler):
    validate_academic_result(
        make_result(scheduler=scheduler)
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_id", "unexpected-model"),
        ("model_seed", 42),
        ("checkpoint_sha256", "invalid"),
        ("best_timestep", 4096),
        ("episode_reward", -0.5),
        ("episode_length", 30),
        ("evaluation_wall_seconds", 0.1),
    ],
)
def test_baseline_rejects_ppo_metadata(field, value):
    result = replace(
        make_result(),
        **{field: value},
    )

    with pytest.raises(
        ValueError,
        match="Unexpected baseline metadata",
    ):
        validate_academic_result(result)


@pytest.mark.parametrize("spec", MODEL_SPECS)
def test_valid_ppo_result(spec):
    validate_academic_result(
        make_result(scheduler="PPO", spec=spec)
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_seed", 99),
        ("model_seed", 42.0),
        ("checkpoint_sha256", "invalid"),
        ("best_timestep", 0),
        ("best_timestep", 4096.0),
    ],
)
def test_invalid_ppo_provenance(field, value):
    result = replace(
        make_result(
            scheduler="PPO",
            spec=MODEL_SPECS[0],
        ),
        **{field: value},
    )

    with pytest.raises(
        ValueError,
        match="PPO provenance mismatch",
    ):
        validate_academic_result(result)


@pytest.mark.parametrize(
    "model_id",
    [None, "unknown-model"],
)
def test_unknown_ppo_model(model_id):
    result = replace(
        make_result(
            scheduler="PPO",
            spec=MODEL_SPECS[0],
        ),
        model_id=model_id,
    )

    with pytest.raises(ValueError, match="model ID"):
        validate_academic_result(result)


@pytest.mark.parametrize(
    "reward",
    [float("nan"), float("inf"), float("-inf")],
)
def test_invalid_ppo_reward(reward):
    result = replace(
        make_result(
            scheduler="PPO",
            spec=MODEL_SPECS[0],
        ),
        episode_reward=reward,
    )

    with pytest.raises(ValueError, match="Non-finite"):
        validate_academic_result(result)


@pytest.mark.parametrize(
    "length",
    [0, 19, 41, 30.0, True, None],
)
def test_invalid_ppo_episode_length(length):
    result = replace(
        make_result(
            scheduler="PPO",
            spec=MODEL_SPECS[0],
        ),
        episode_length=length,
    )

    with pytest.raises(ValueError, match="episode length"):
        validate_academic_result(result)


@pytest.mark.parametrize("length", [20, 40])
def test_valid_episode_length_boundaries(length):
    result = replace(
        make_result(
            scheduler="PPO",
            spec=MODEL_SPECS[0],
        ),
        episode_length=length,
    )

    validate_academic_result(result)


@pytest.mark.parametrize(
    "duration",
    [-1.0, float("nan"), float("inf")],
)
def test_invalid_evaluation_duration(duration):
    result = replace(
        make_result(
            scheduler="PPO",
            spec=MODEL_SPECS[0],
        ),
        evaluation_wall_seconds=duration,
    )

    with pytest.raises(ValueError):
        validate_academic_result(result)


@pytest.mark.parametrize(
    "field,value",
    [
        ("terminated", False),
        ("terminated", 1),
        ("truncated", True),
        ("truncated", 0),
    ],
)
def test_invalid_completion_status(field, value):
    result = replace(
        make_result(),
        **{field: value},
    )

    with pytest.raises(ValueError):
        validate_academic_result(result)


def test_complete_dataset():
    seeds = [20_000, 20_001]
    results = make_dataset(seeds)

    validate_academic_results(results, seeds)


def test_full_180_record_dataset():
    seeds = range(30_000, 30_030)
    results = make_dataset(seeds)

    assert len(results) == 180

    validate_academic_results(results, seeds)


def test_empty_dataset():
    with pytest.raises(ValueError, match="empty"):
        validate_academic_results([], [20_000])


def test_missing_dataset_record():
    results = make_dataset([20_000])

    with pytest.raises(ValueError, match="missing="):
        validate_academic_results(
            results[:-1],
            [20_000],
        )


def test_duplicate_dataset_record():
    results = make_dataset([20_000])
    results.append(results[0])

    with pytest.raises(ValueError, match="Duplicate"):
        validate_academic_results(
            results,
            [20_000],
        )


def test_unexpected_dataset_record():
    results = make_dataset([20_000])
    results.append(make_result(seed=20_001))

    with pytest.raises(ValueError, match="unexpected="):
        validate_academic_results(
            results,
            [20_000],
        )


def test_invalid_metric_in_complete_dataset():
    results = make_dataset([20_000])

    invalid_benchmark = replace(
        results[0].benchmark,
        makespan=float("nan"),
    )

    results[0] = replace(
        results[0],
        benchmark=invalid_benchmark,
    )

    with pytest.raises(ValueError, match="Non-finite"):
        validate_academic_results(
            results,
            [20_000],
        )


def test_empty_model_specs():
    with pytest.raises(ValueError, match="empty"):
        validate_academic_results(
            make_dataset([20_000]),
            [20_000],
            specs=(),
        )


def test_duplicate_model_ids():
    spec = MODEL_SPECS[0]

    with pytest.raises(ValueError, match="Duplicate model IDs"):
        validate_academic_results(
            make_dataset([20_000]),
            [20_000],
            specs=(spec, spec),
        )


def test_duplicate_model_seeds():
    spec = MODEL_SPECS[0]

    duplicate = replace(
        spec,
        model_id="different-model",
    )

    with pytest.raises(ValueError, match="Duplicate model seeds"):
        validate_academic_results(
            make_dataset([20_000]),
            [20_000],
            specs=(spec, duplicate),
        )
