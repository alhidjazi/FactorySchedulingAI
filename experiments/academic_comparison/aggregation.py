"""Scenario-level aggregation for the C10 academic comparison."""

from collections.abc import Iterable
from copy import deepcopy
from dataclasses import asdict, dataclass, fields
from statistics import fmean, stdev

from experiments.academic_comparison.benchmark_runner import (
    AcademicRunResult,
    validate_benchmark_seeds,
)
from experiments.academic_comparison.protocol import (
    BASELINE_SCHEDULERS,
    MODEL_SPECS,
    ModelSpec,
    build_scenario_config,
)
from experiments.academic_comparison.result_validation import (
    validate_academic_results,
)
from experiments.benchmark import BenchmarkResult

SCHEDULERS = (*BASELINE_SCHEDULERS, "PPO")


@dataclass(frozen=True)
class SchedulingMetrics:
    """The eight scheduling metrics shared by all algorithms."""

    makespan: float
    mean_flow_time: float
    total_tardiness: float
    mean_tardiness: float
    overall_machine_utilization: float
    utilization_M1: float
    utilization_M2: float
    utilization_M3: float


METRICS = tuple(field.name for field in fields(SchedulingMetrics))


@dataclass(frozen=True)
class ScenarioComparisonRow:
    """One algorithm-level observation within a paired scenario block."""

    scenario_id: str
    seed: int
    job_count: int
    machine_count: int
    scheduler: str
    metrics: SchedulingMetrics

    def to_dict(self) -> dict:
        """Flatten the record for CSV or JSON analysis."""

        return {
            "scenario_id": self.scenario_id,
            "seed": self.seed,
            "job_count": self.job_count,
            "machine_count": self.machine_count,
            "scheduler": self.scheduler,
            **asdict(self.metrics),
        }


@dataclass(frozen=True)
class PpoVariabilityRow:
    """Within-scenario sample standard deviations across PPO models."""

    scenario_id: str
    seed: int
    model_seeds: tuple[int, ...]
    standard_deviation: SchedulingMetrics

    @property
    def model_count(self) -> int:
        """Return the number of contributing PPO checkpoints."""

        return len(self.model_seeds)

    def to_dict(self) -> dict:
        """Flatten the variability metrics without rounding."""

        return {
            "scenario_id": self.scenario_id,
            "seed": self.seed,
            "model_count": self.model_count,
            "model_seeds": list(self.model_seeds),
            **{
                f"{name}_std": value
                for name, value in asdict(
                    self.standard_deviation
                ).items()
            },
        }


@dataclass(frozen=True)
class AggregationResult:
    """Validated scenario-level and model-level observations."""

    scenario_results: tuple[ScenarioComparisonRow, ...]
    ppo_variability: tuple[PpoVariabilityRow, ...]
    ppo_model_results: tuple[AcademicRunResult, ...]

    def to_dict(self) -> dict:
        """Return a detached, JSON-serializable representation."""

        return {
            "scenario_results": [
                row.to_dict()
                for row in self.scenario_results
            ],
            "ppo_variability": [
                row.to_dict()
                for row in self.ppo_variability
            ],
            "ppo_model_results": [
                row.to_dict()
                for row in self.ppo_model_results
            ],
        }


def extract_metrics(benchmark: BenchmarkResult) -> SchedulingMetrics:
    """Extract common metrics from a validated benchmark result."""

    return SchedulingMetrics(
        makespan=benchmark.makespan,
        mean_flow_time=benchmark.mean_flow_time,
        total_tardiness=benchmark.total_tardiness,
        mean_tardiness=benchmark.mean_tardiness,
        overall_machine_utilization=(
            benchmark.overall_machine_utilization
        ),
        utilization_M1=benchmark.machine_utilization["M1"],
        utilization_M2=benchmark.machine_utilization["M2"],
        utilization_M3=benchmark.machine_utilization["M3"],
    )


def _group_results_by_scenario(
    results: list[AcademicRunResult],
) -> dict[int, dict[tuple[str, str | None], AcademicRunResult]]:
    """Index an already validated dataset by scenario and method."""

    grouped = {}

    for result in results:
        benchmark = result.benchmark

        by_method = grouped.setdefault(benchmark.seed, {})

        by_method[(benchmark.scheduler, result.model_id)] = result

    return grouped


def _aggregate_ppo_results(
    metrics: tuple[SchedulingMetrics, ...],
) -> SchedulingMetrics:
    """Calculate equally weighted, unrounded PPO metric means."""

    return SchedulingMetrics(
        **{
            name: fmean(
                getattr(item, name)
                for item in metrics
            )
            for name in METRICS
        }
    )


def _calculate_model_variability(
    metrics: tuple[SchedulingMetrics, ...],
) -> SchedulingMetrics:
    """Calculate sample standard deviations across PPO checkpoints."""

    return SchedulingMetrics(
        **{
            name: stdev(
                getattr(item, name)
                for item in metrics
            )
            for name in METRICS
        }
    )


def _build_scenario_comparison(
    seed: int,
    scheduler: str,
    metrics: SchedulingMetrics,
) -> ScenarioComparisonRow:
    """Construct one flat comparison record."""

    config = build_scenario_config(seed)

    return ScenarioComparisonRow(
        scenario_id=config.scenario_id,
        seed=seed,
        job_count=config.job_count,
        machine_count=config.machine_count,
        scheduler=scheduler,
        metrics=metrics,
    )


def aggregate_academic_results(
    results: list[AcademicRunResult],
    seeds: Iterable[int],
    specs: tuple[ModelSpec, ...] = MODEL_SPECS,
) -> AggregationResult:
    """Validate and aggregate complete three-model scenario blocks.

    The scenario, not an individual PPO model run, is the statistical
    unit. Validation subsets are supported for integration smoke tests.
    """

    seeds = validate_benchmark_seeds(seeds)

    # C10 requires exactly three PPO model specifications.
    if len(specs) != len(MODEL_SPECS):
        raise ValueError(
            "Academic aggregation requires three PPO models."
        )

    validate_academic_results(results, seeds, specs)

    # Validation precedes indexing: duplicates must never be overwritten.
    grouped = _group_results_by_scenario(results)

    ordered_specs = sorted(
        specs,
        key=lambda spec: spec.model_seed,
    )

    model_seeds = tuple(
        spec.model_seed
        for spec in ordered_specs
    )

    scenario_results = []
    ppo_variability = []
    ppo_model_results = []

    for seed in sorted(seeds):
        by_method = grouped[seed]

        for scheduler in BASELINE_SCHEDULERS:
            raw = by_method[(scheduler, None)]

            scenario_results.append(
                _build_scenario_comparison(
                    seed,
                    scheduler,
                    extract_metrics(raw.benchmark),
                )
            )

        model_runs = tuple(
            by_method[("PPO", spec.model_id)]
            for spec in ordered_specs
        )

        model_metrics = tuple(
            extract_metrics(raw.benchmark)
            for raw in model_runs
        )

        scenario_results.append(
            _build_scenario_comparison(
                seed,
                "PPO",
                _aggregate_ppo_results(model_metrics),
            )
        )

        ppo_variability.append(
            PpoVariabilityRow(
                scenario_id=model_runs[0].benchmark.scenario_id,
                seed=seed,
                model_seeds=model_seeds,
                standard_deviation=(
                    _calculate_model_variability(model_metrics)
                ),
            )
        )

        # BenchmarkResult is frozen, but its utilization dict is mutable.
        # Preserve a detached snapshot so outputs cannot mutate inputs.
        ppo_model_results.extend(deepcopy(model_runs))

    return AggregationResult(
        scenario_results=tuple(scenario_results),
        ppo_variability=tuple(ppo_variability),
        ppo_model_results=tuple(ppo_model_results),
    )
