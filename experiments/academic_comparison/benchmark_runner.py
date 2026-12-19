
"""Multi-model benchmark execution for academic scheduler comparison."""

import gc
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from time import perf_counter

import torch
from sb3_contrib import MaskablePPO

from agents.evaluate_maskable_ppo import evaluate_episode
from experiments.academic_comparison.protocol import (
    BASELINE_SCHEDULERS,
    EXPECTED_SEED_SPLITS,
    MODEL_SPECS,
    PROJECT_ROOT,
    ModelSpec,
    build_scenario_config,
    validate_model,
)
from experiments.benchmark import BenchmarkResult, run_benchmark


@dataclass(frozen=True)
class AcademicRunResult:
    """One completed scheduling experiment."""

    benchmark: BenchmarkResult
    model_id: str | None
    model_seed: int | None
    checkpoint_sha256: str | None
    best_timestep: int | None
    episode_reward: float | None
    episode_length: int | None
    terminated: bool
    truncated: bool
    evaluation_wall_seconds: float | None

    @property
    def run_key(self) -> tuple[int, str, str | None]:
        """Return the unique experiment identity."""

        return (
            self.benchmark.seed,
            self.benchmark.scheduler,
            self.model_id,
        )

    def to_dict(self) -> dict:
        """Return a serializable experiment record."""

        return asdict(self)


def validate_benchmark_seeds(seeds) -> tuple[int, ...]:
    """Validate scenario seeds before executing experiments."""

    normalized = tuple(seeds)

    if not normalized:
        raise ValueError("Benchmark seeds cannot be empty.")

    if any(type(seed) is not int for seed in normalized):
        raise ValueError("Benchmark seeds must be integers.")

    if len(normalized) != len(set(normalized)):
        raise ValueError("Duplicate benchmark seeds.")

    allowed = (
        set(EXPECTED_SEED_SPLITS["validation"])
        | set(EXPECTED_SEED_SPLITS["test"])
    )

    if not set(normalized).issubset(allowed):
        raise ValueError("Unexpected benchmark seeds.")

    validation_seeds = set(
        EXPECTED_SEED_SPLITS["validation"]
    )

    test_seeds = set(
        EXPECTED_SEED_SPLITS["test"]
    )

    if (
        set(normalized) & validation_seeds
        and set(normalized) & test_seeds
    ):
        raise ValueError(
            "Validation and test seeds cannot be mixed."
        )

    return normalized


def validate_benchmark_identity(
    result: BenchmarkResult,
    *,
    scenario_seed: int,
    scheduler: str,
) -> None:
    """Ensure that a result belongs to the requested experiment."""

    if result.scenario_id != "baseline_10x3":
        raise ValueError("Unexpected result scenario.")

    if result.seed != scenario_seed:
        raise ValueError("Unexpected result seed.")

    if result.scheduler != scheduler:
        raise ValueError("Unexpected result scheduler.")


def run_baseline_experiments(
    seeds,
) -> list[AcademicRunResult]:
    """Execute each baseline once per scenario seed."""

    seeds = validate_benchmark_seeds(seeds)
    results = []

    for seed in seeds:
        config = build_scenario_config(seed)

        benchmark_results = list(
            run_benchmark(config)
        )

        actual_schedulers = [
            result.scheduler
            for result in benchmark_results
        ]

        if (
            len(actual_schedulers)
            != len(BASELINE_SCHEDULERS)
            or set(actual_schedulers)
            != set(BASELINE_SCHEDULERS)
        ):
            raise ValueError(
                f"Invalid baseline scheduler coverage: seed={seed}"
            )

        by_scheduler = {
            result.scheduler: result
            for result in benchmark_results
        }

        for scheduler in BASELINE_SCHEDULERS:
            benchmark = by_scheduler[scheduler]

            validate_benchmark_identity(
                benchmark,
                scenario_seed=seed,
                scheduler=scheduler,
            )

            results.append(
                AcademicRunResult(
                    benchmark=benchmark,
                    model_id=None,
                    model_seed=None,
                    checkpoint_sha256=None,
                    best_timestep=None,
                    episode_reward=None,
                    episode_length=None,
                    terminated=True,
                    truncated=False,
                    evaluation_wall_seconds=None,
                )
            )

    return results


def load_verified_model(
    metadata: dict,
    spec: ModelSpec,
) -> MaskablePPO:
    """Load a previously verified PPO checkpoint on CPU."""

    model = MaskablePPO.load(
        metadata["checkpoint_path"],
        device="cpu",
    )

    if model.num_timesteps != spec.best_timestep:
        raise ValueError(
            f"Checkpoint timestep mismatch: {spec.model_id}"
        )

    return model


def run_ppo_experiments(
    seeds,
    *,
    models_dir: Path,
    spec: ModelSpec,
) -> list[AcademicRunResult]:
    """Evaluate one verified PPO model across scenario seeds."""

    seeds = validate_benchmark_seeds(seeds)

    metadata = validate_model(
        models_dir,
        spec,
    )

    model = None
    results = []

    try:
        model = load_verified_model(
            metadata,
            spec,
        )

        for seed in seeds:
            config = build_scenario_config(seed)

            started_at = perf_counter()

            evaluation = evaluate_episode(
                model,
                config,
            )

            elapsed = perf_counter() - started_at

            if (
                evaluation.terminated is not True
                or evaluation.truncated is not False
            ):
                raise RuntimeError(
                    "Incomplete PPO episode: "
                    f"model={spec.model_id}, seed={seed}"
                )

            validate_benchmark_identity(
                evaluation.benchmark,
                scenario_seed=seed,
                scheduler="PPO",
            )

            if not isfinite(evaluation.episode_reward):
                raise ValueError(
                    "Non-finite PPO episode reward."
                )

            if (
                type(evaluation.episode_length) is not int
                or not 20 <= evaluation.episode_length <= 40
            ):
                raise ValueError(
                    "Invalid PPO episode length."
                )

            results.append(
                AcademicRunResult(
                    benchmark=evaluation.benchmark,
                    model_id=spec.model_id,
                    model_seed=spec.model_seed,
                    checkpoint_sha256=metadata["sha256"],
                    best_timestep=spec.best_timestep,
                    episode_reward=evaluation.episode_reward,
                    episode_length=evaluation.episode_length,
                    terminated=evaluation.terminated,
                    truncated=evaluation.truncated,
                    evaluation_wall_seconds=elapsed,
                )
            )

    finally:
        del model
        gc.collect()

    return results


def validate_run_coverage(
    results: list[AcademicRunResult],
    seeds,
    specs: tuple[ModelSpec, ...],
) -> None:
    """Reject incomplete, duplicate or unexpected experiment runs."""

    seeds = validate_benchmark_seeds(seeds)

    expected_keys = {
        (seed, scheduler, None)
        for seed in seeds
        for scheduler in BASELINE_SCHEDULERS
    }

    expected_keys.update(
        (seed, "PPO", spec.model_id)
        for seed in seeds
        for spec in specs
    )

    actual_keys = [
        result.run_key
        for result in results
    ]

    if len(actual_keys) != len(set(actual_keys)):
        raise ValueError("Duplicate academic run records.")

    actual_key_set = set(actual_keys)

    if actual_key_set != expected_keys:
        missing = expected_keys - actual_key_set
        unexpected = actual_key_set - expected_keys

        raise ValueError(
            "Invalid academic run coverage: "
            f"missing={len(missing)}, "
            f"unexpected={len(unexpected)}"
        )


def run_academic_benchmark(
    seeds,
    *,
    models_dir: Path | None = None,
    specs: tuple[ModelSpec, ...] = MODEL_SPECS,
) -> list[AcademicRunResult]:
    """Execute an in-memory multi-model scheduling benchmark."""

    seeds = validate_benchmark_seeds(seeds)

    if not specs:
        raise ValueError("Model specifications cannot be empty.")

    model_ids = [
        spec.model_id
        for spec in specs
    ]

    model_seeds = [
        spec.model_seed
        for spec in specs
    ]

    if len(model_ids) != len(set(model_ids)):
        raise ValueError("Duplicate model IDs.")

    if len(model_seeds) != len(set(model_seeds)):
        raise ValueError("Duplicate model seeds.")

    if models_dir is None:
        models_dir = PROJECT_ROOT / "models"

    models_dir = Path(models_dir)

    # Verify every checkpoint before starting simulations.
    for spec in specs:
        validate_model(models_dir, spec)

    previous_threads = torch.get_num_threads()

    try:
        torch.set_num_threads(1)

        results = run_baseline_experiments(seeds)

        for spec in specs:
            results.extend(
                run_ppo_experiments(
                    seeds,
                    models_dir=models_dir,
                    spec=spec,
                )
            )

        validate_run_coverage(
            results,
            seeds,
            specs,
        )

        return results

    finally:
        torch.set_num_threads(previous_threads)
