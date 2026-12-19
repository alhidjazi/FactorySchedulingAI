
"""Integrity validation for academic scheduling experiment results."""

from math import isclose, isfinite
from statistics import fmean

from experiments.academic_comparison.benchmark_runner import (
    AcademicRunResult,
    validate_benchmark_identity,
    validate_benchmark_seeds,
    validate_run_coverage,
)
from experiments.academic_comparison.protocol import (
    BASELINE_SCHEDULERS,
    MODEL_SPECS,
    ModelSpec,
    build_scenario_config,
)
from experiments.benchmark import BenchmarkResult

REL_TOL = 1e-9
ABS_TOL = 1e-9


def validate_numeric_value(
    value,
    field: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    strictly_positive: bool = False,
) -> None:
    """Validate numeric type, finiteness and permitted bounds."""

    if type(value) not in (int, float):
        raise TypeError(f"Invalid numeric type: {field}")

    if not isfinite(value):
        raise ValueError(f"Non-finite value: {field}")

    if strictly_positive and value <= 0:
        raise ValueError(f"Expected positive value: {field}")

    if minimum is not None and value < minimum:
        raise ValueError(f"Value below minimum: {field}")

    if maximum is not None and value > maximum:
        raise ValueError(f"Value above maximum: {field}")


def validate_metric_consistency(
    actual: float,
    expected: float,
    field: str,
) -> None:
    """Check derived metrics using floating-point tolerances."""

    if not isclose(
        actual,
        expected,
        rel_tol=REL_TOL,
        abs_tol=ABS_TOL,
    ):
        raise ValueError(f"Inconsistent metric: {field}")


def validate_benchmark_metrics(
    benchmark: BenchmarkResult,
) -> None:
    """Validate scheduling metrics and machine utilization."""

    validate_benchmark_seeds([benchmark.seed])

    config = build_scenario_config(benchmark.seed)

    validate_benchmark_identity(
        benchmark,
        scenario_seed=config.seed,
        scheduler=benchmark.scheduler,
    )

    allowed_schedulers = (*BASELINE_SCHEDULERS, "PPO")

    if benchmark.scheduler not in allowed_schedulers:
        raise ValueError("Unexpected benchmark scheduler.")

    validate_numeric_value(
        benchmark.makespan,
        "makespan",
        strictly_positive=True,
    )

    validate_numeric_value(
        benchmark.mean_flow_time,
        "mean_flow_time",
        strictly_positive=True,
    )

    if (
        benchmark.mean_flow_time > benchmark.makespan
        and not isclose(
            benchmark.mean_flow_time,
            benchmark.makespan,
            rel_tol=REL_TOL,
            abs_tol=ABS_TOL,
        )
    ):
        raise ValueError("Mean flow time exceeds makespan.")

    validate_numeric_value(
        benchmark.total_tardiness,
        "total_tardiness",
        minimum=0.0,
    )

    validate_numeric_value(
        benchmark.mean_tardiness,
        "mean_tardiness",
        minimum=0.0,
    )

    validate_metric_consistency(
        benchmark.mean_tardiness,
        benchmark.total_tardiness / config.job_count,
        "mean_tardiness",
    )

    utilization = benchmark.machine_utilization

    if not isinstance(utilization, dict):
        raise TypeError("Invalid machine utilization mapping.")

    expected_machine_ids = {
        f"M{index}"
        for index in range(1, config.machine_count + 1)
    }

    if set(utilization) != expected_machine_ids:
        raise ValueError("Unexpected machine utilization IDs.")

    for machine_id, value in utilization.items():
        validate_numeric_value(
            value,
            f"utilization_{machine_id}",
            minimum=0.0,
            maximum=100.0,
        )

    validate_numeric_value(
        benchmark.overall_machine_utilization,
        "overall_machine_utilization",
        minimum=0.0,
        maximum=100.0,
    )

    validate_metric_consistency(
        benchmark.overall_machine_utilization,
        fmean(utilization.values()),
        "overall_machine_utilization",
    )


def validate_completion(result: AcademicRunResult) -> None:
    """Reject incomplete or truncated experiment records."""

    if result.terminated is not True:
        raise ValueError("Experiment did not terminate.")

    if result.truncated is not False:
        raise ValueError("Experiment was truncated.")


def validate_baseline_metadata(
    result: AcademicRunResult,
) -> None:
    """Ensure baseline results contain no PPO-only metadata."""

    if result.benchmark.scheduler not in BASELINE_SCHEDULERS:
        raise ValueError("Unexpected baseline scheduler.")

    fields = (
        "model_id",
        "model_seed",
        "checkpoint_sha256",
        "best_timestep",
        "episode_reward",
        "episode_length",
        "evaluation_wall_seconds",
    )

    for field in fields:
        if getattr(result, field) is not None:
            raise ValueError(
                f"Unexpected baseline metadata: {field}"
            )


def validate_ppo_metadata(
    result: AcademicRunResult,
    spec: ModelSpec,
) -> None:
    """Validate PPO checkpoint provenance and episode metadata."""

    if result.benchmark.scheduler != "PPO":
        raise ValueError("Unexpected PPO scheduler.")

    expected_fields = {
        "model_id": spec.model_id,
        "model_seed": spec.model_seed,
        "checkpoint_sha256": spec.sha256,
        "best_timestep": spec.best_timestep,
    }

    for field, expected in expected_fields.items():
        actual = getattr(result, field)

        if (
            type(actual) is not type(expected)
            or actual != expected
        ):
            raise ValueError(
                f"PPO provenance mismatch: {field}"
            )

    validate_numeric_value(
        result.episode_reward,
        "episode_reward",
    )

    config = build_scenario_config(
        result.benchmark.seed
    )

    min_length = (
        config.job_count * config.min_operations
    )

    max_length = (
        config.job_count * config.max_operations
    )

    if (
        type(result.episode_length) is not int
        or not min_length <= result.episode_length <= max_length
    ):
        raise ValueError("Invalid PPO episode length.")

    validate_numeric_value(
        result.evaluation_wall_seconds,
        "evaluation_wall_seconds",
        minimum=0.0,
    )


def validate_academic_result(
    result: AcademicRunResult,
    specs: tuple[ModelSpec, ...] = MODEL_SPECS,
) -> None:
    """Validate one complete academic experiment record."""

    validate_completion(result)

    validate_benchmark_metrics(result.benchmark)

    if result.benchmark.scheduler in BASELINE_SCHEDULERS:
        validate_baseline_metadata(result)
        return

    matching_specs = [
        spec
        for spec in specs
        if spec.model_id == result.model_id
    ]

    if len(matching_specs) != 1:
        raise ValueError("Unknown or ambiguous PPO model ID.")

    validate_ppo_metadata(
        result,
        matching_specs[0],
    )


def validate_academic_results(
    results: list[AcademicRunResult],
    seeds,
    specs: tuple[ModelSpec, ...] = MODEL_SPECS,
) -> None:
    """Validate the complete academic experiment dataset."""

    seeds = validate_benchmark_seeds(seeds)

    if not results:
        raise ValueError("Academic results cannot be empty.")

    if not specs:
        raise ValueError("Model specifications cannot be empty.")

    model_ids = [spec.model_id for spec in specs]
    model_seeds = [spec.model_seed for spec in specs]

    if len(model_ids) != len(set(model_ids)):
        raise ValueError("Duplicate model IDs.")

    if len(model_seeds) != len(set(model_seeds)):
        raise ValueError("Duplicate model seeds.")

    validate_run_coverage(
        results,
        seeds,
        specs,
    )

    for result in results:
        validate_academic_result(
            result,
            specs,
        )
