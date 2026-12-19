"""Regression tests for academic scenario-level aggregation."""

import json
from dataclasses import asdict, replace
from random import Random
from statistics import fmean, stdev

import pytest

from experiments.academic_comparison.aggregation import (
    METRICS,
    SCHEDULERS,
    aggregate_academic_results,
    extract_metrics,
)
from experiments.academic_comparison.benchmark_runner import (
    AcademicRunResult,
)
from experiments.academic_comparison.protocol import (
    BASELINE_SCHEDULERS,
    MODEL_SPECS,
)
from experiments.benchmark import BenchmarkResult


def make_run(seed, scheduler, spec=None, *, offset=0.0):
    """Create valid synthetic records with controllable metric values."""

    benchmark = BenchmarkResult(
        scenario_id="baseline_10x3",
        seed=seed,
        scheduler=scheduler,
        makespan=80.0 + offset,
        mean_flow_time=40.0 + offset,
        total_tardiness=100.0 + offset,
        mean_tardiness=(100.0 + offset) / 10,
        overall_machine_utilization=80.0 + offset,
        machine_utilization={
            "M1": 70.0 + offset,
            "M2": 80.0 + offset,
            "M3": 90.0 + offset,
        },
    )

    return AcademicRunResult(
        benchmark=benchmark,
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
    """Construct paired blocks with distinct baseline and PPO metrics."""

    results = []

    for seed in seeds:
        scenario_offset = (seed % 10) / 10

        results.extend(
            make_run(
                seed,
                scheduler,
                offset=index + scenario_offset,
            )
            for index, scheduler in enumerate(BASELINE_SCHEDULERS)
        )

        results.extend(
            make_run(
                seed,
                "PPO",
                spec,
                offset=offset + scenario_offset,
            )
            for spec, offset in zip(MODEL_SPECS, (0.0, 2.0, 7.0), strict=True)
        )

    return results


def test_extract_metrics():
    raw = make_run(20_000, "FIFO")

    assert asdict(extract_metrics(raw.benchmark)) == {
        "makespan": 80.0,
        "mean_flow_time": 40.0,
        "total_tardiness": 100.0,
        "mean_tardiness": 10.0,
        "overall_machine_utilization": 80.0,
        "utilization_M1": 70.0,
        "utilization_M2": 80.0,
        "utilization_M3": 90.0,
    }


@pytest.mark.parametrize("seed_count", [1, 2, 30])
def test_scenario_aggregation_counts(seed_count):
    seeds = range(20_000, 20_000 + seed_count)
    results = make_dataset(seeds)

    output = aggregate_academic_results(results, seeds)

    assert len(results) == 6 * seed_count
    assert len(output.scenario_results) == 4 * seed_count
    assert len(output.ppo_variability) == seed_count
    assert len(output.ppo_model_results) == 3 * seed_count


def test_full_held_out_experiment_design():
    seeds = range(30_000, 30_030)
    output = aggregate_academic_results(make_dataset(seeds), seeds)

    assert len(output.scenario_results) == 120
    assert len(output.ppo_variability) == 30
    assert len(output.ppo_model_results) == 90

    for seed in seeds:
        rows = [
            row
            for row in output.scenario_results
            if row.seed == seed
        ]

        assert tuple(row.scheduler for row in rows) == SCHEDULERS

    assert len({
        (row.seed, row.scheduler)
        for row in output.scenario_results
    }) == 120


@pytest.mark.parametrize("metric", METRICS)
def test_ppo_mean_is_correct_for_every_metric(metric):
    raw = make_dataset([20_000])
    output = aggregate_academic_results(raw, [20_000])

    expected_values = [
        getattr(extract_metrics(run.benchmark), metric)
        for run in raw
        if run.benchmark.scheduler == "PPO"
    ]

    ppo = output.scenario_results[-1]

    assert ppo.scheduler == "PPO"
    assert getattr(ppo.metrics, metric) == pytest.approx(
        fmean(expected_values)
    )


@pytest.mark.parametrize("metric", METRICS)
def test_sample_standard_deviation_for_every_metric(metric):
    raw = make_dataset([20_000])
    output = aggregate_academic_results(raw, [20_000])

    values = [
        getattr(extract_metrics(run.benchmark), metric)
        for run in raw
        if run.benchmark.scheduler == "PPO"
    ]

    variability = output.ppo_variability[0]

    assert variability.model_count == 3
    assert variability.model_seeds == (42, 43, 44)
    assert getattr(
        variability.standard_deviation, metric
    ) == pytest.approx(stdev(values))


def test_identical_models_have_zero_variability():
    seed = 20_000

    raw = [
        make_run(seed, scheduler)
        for scheduler in BASELINE_SCHEDULERS
    ]

    raw.extend(
        make_run(seed, "PPO", spec)
        for spec in MODEL_SPECS
    )

    output = aggregate_academic_results(raw, [seed])

    assert all(
        value == 0.0
        for value in asdict(
            output.ppo_variability[0].standard_deviation
        ).values()
    )


def test_baseline_metrics_are_not_modified():
    raw = make_dataset([20_000, 20_001])
    output = aggregate_academic_results(raw, [20_000, 20_001])

    expected = {
        (run.benchmark.seed, run.benchmark.scheduler): (
            extract_metrics(run.benchmark)
        )
        for run in raw
        if run.model_id is None
    }

    actual = {
        (row.seed, row.scheduler): row.metrics
        for row in output.scenario_results
        if row.scheduler != "PPO"
    }

    assert actual == expected


def test_model_level_metadata_is_preserved():
    raw = make_dataset([20_000, 20_001])
    output = aggregate_academic_results(raw, [20_000, 20_001])

    original = {
        run.run_key: run.to_dict()
        for run in raw
        if run.benchmark.scheduler == "PPO"
    }

    actual = {
        run.run_key: run.to_dict()
        for run in output.ppo_model_results
    }

    assert actual == original


def test_scenarios_are_aggregated_independently():
    raw = make_dataset([20_000, 20_001])
    output = aggregate_academic_results(raw, [20_000, 20_001])

    ppo = {
        row.seed: row.metrics.makespan
        for row in output.scenario_results
        if row.scheduler == "PPO"
    }

    assert ppo[20_000] == pytest.approx(83.0)
    assert ppo[20_001] == pytest.approx(83.1)


def test_aggregation_does_not_round_metrics():
    seed = 20_000
    raw = [
        make_run(seed, scheduler)
        for scheduler in BASELINE_SCHEDULERS
    ]

    raw.extend(
        make_run(seed, "PPO", spec, offset=offset)
        for spec, offset in zip(
            MODEL_SPECS, (0.0, 0.0, 1.0), strict=True
        )
    )

    output = aggregate_academic_results(raw, [seed])

    actual = output.scenario_results[-1].metrics.makespan

    assert actual == fmean((80.0, 80.0, 81.0))
    assert actual != round(actual, 2)


def test_deterministic_ordering():
    seeds = [20_002, 20_000, 20_001]
    raw = make_dataset(seeds)

    expected = aggregate_academic_results(
        raw,
        seeds,
    ).to_dict()

    shuffled = list(raw)
    Random(42).shuffle(shuffled)

    actual = aggregate_academic_results(
        shuffled,
        reversed(seeds),
        tuple(reversed(MODEL_SPECS)),
    ).to_dict()

    assert actual == expected


def test_input_is_not_mutated():
    seeds = [20_001, 20_000]
    raw = make_dataset(seeds)
    before = [run.to_dict() for run in raw]

    aggregate_academic_results(raw, seeds)

    assert [run.to_dict() for run in raw] == before


def test_model_results_are_detached_from_inputs():
    raw = make_dataset([20_000])
    before = [run.to_dict() for run in raw]

    output = aggregate_academic_results(raw, [20_000])

    output.ppo_model_results[0].benchmark.machine_utilization["M1"] = 1.0

    assert [run.to_dict() for run in raw] == before


def test_serialized_output_is_detached():
    raw = make_dataset([20_000])
    output = aggregate_academic_results(raw, [20_000])

    expected = output.to_dict()
    serialized = output.to_dict()

    serialized["scenario_results"][0]["makespan"] = -1.0

    serialized["ppo_model_results"][0]["benchmark"][
        "machine_utilization"
    ]["M1"] = -1.0

    assert output.to_dict() == expected


def test_flat_analysis_schema():
    output = aggregate_academic_results(
        make_dataset([20_000]),
        [20_000],
    )

    row = output.scenario_results[0].to_dict()

    assert set(row) == {
        "scenario_id",
        "seed",
        "job_count",
        "machine_count",
        "scheduler",
        *METRICS,
    }

    assert row["job_count"] == 10
    assert row["machine_count"] == 3


def test_variability_serialization():
    output = aggregate_academic_results(
        make_dataset([20_000]),
        [20_000],
    )

    row = output.ppo_variability[0].to_dict()

    assert row["model_count"] == 3
    assert row["model_seeds"] == [42, 43, 44]

    assert set(row) == {
        "scenario_id",
        "seed",
        "model_count",
        "model_seeds",
        *(f"{metric}_std" for metric in METRICS),
    }


def test_output_supports_strict_json_serialization():
    output = aggregate_academic_results(
        make_dataset([20_000]),
        [20_000],
    )

    data = output.to_dict()

    assert json.loads(
        json.dumps(data, allow_nan=False)
    ) == data


def test_seed_iterator_is_supported():
    seeds = [20_000, 20_001]

    output = aggregate_academic_results(
        make_dataset(seeds),
        iter(seeds),
    )

    assert len(output.scenario_results) == 8


def test_missing_model_run_is_rejected():
    raw = make_dataset([20_000])

    with pytest.raises(ValueError, match="missing="):
        aggregate_academic_results(raw[:-1], [20_000])


def test_duplicate_model_run_is_rejected():
    raw = make_dataset([20_000])

    with pytest.raises(ValueError, match="Duplicate"):
        aggregate_academic_results(
            [*raw, raw[-1]], [20_000]
        )


def test_missing_baseline_run_is_rejected():
    raw = make_dataset([20_000])

    with pytest.raises(ValueError, match="missing="):
        aggregate_academic_results(raw[1:], [20_000])


def test_unexpected_scenario_is_rejected():
    raw = make_dataset([20_000, 20_001])

    with pytest.raises(ValueError, match="unexpected="):
        aggregate_academic_results(raw, [20_000])


def test_invalid_ppo_provenance_is_rejected():
    raw = make_dataset([20_000])
    raw[-1] = replace(raw[-1], checkpoint_sha256="invalid")

    with pytest.raises(ValueError, match="provenance"):
        aggregate_academic_results(raw, [20_000])


def test_invalid_numeric_metric_is_rejected():
    raw = make_dataset([20_000])

    raw[-1] = replace(
        raw[-1],
        benchmark=replace(
            raw[-1].benchmark,
            makespan=float("nan"),
        ),
    )

    with pytest.raises(ValueError, match="Non-finite"):
        aggregate_academic_results(raw, [20_000])


def test_incomplete_result_is_rejected():
    raw = make_dataset([20_000])
    raw[-1] = replace(raw[-1], terminated=False)

    with pytest.raises(ValueError, match="terminate"):
        aggregate_academic_results(raw, [20_000])


def test_empty_results_are_rejected():
    with pytest.raises(ValueError, match="empty"):
        aggregate_academic_results([], [20_000])


@pytest.mark.parametrize("bad_seeds", [[], [20_000, 20_000], [20_000, 30_000]])
def test_invalid_seed_pool_is_rejected(bad_seeds):
    with pytest.raises(ValueError):
        aggregate_academic_results(
            make_dataset([20_000]),
            bad_seeds,
        )


@pytest.mark.parametrize("spec_count", [0, 1, 2])
def test_fewer_than_three_model_specs_are_rejected(spec_count):
    with pytest.raises(ValueError, match="three PPO models"):
        aggregate_academic_results(
            make_dataset([20_000]),
            [20_000],
            MODEL_SPECS[:spec_count],
        )


def test_duplicate_model_spec_is_rejected():
    raw = make_dataset([20_000])
    specs = (MODEL_SPECS[0], MODEL_SPECS[0], MODEL_SPECS[2])

    with pytest.raises(ValueError, match="Duplicate model IDs"):
        aggregate_academic_results(raw, [20_000], specs)
