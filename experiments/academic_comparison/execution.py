"""Frozen, reproducible execution of the C10 comparative experiment."""

import argparse
import csv
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from experiments.academic_comparison.aggregation import (
    aggregate_academic_results,
    extract_metrics,
)
from experiments.academic_comparison.benchmark_runner import (
    AcademicRunResult,
    run_academic_benchmark,
)
from experiments.academic_comparison.protocol import (
    BASELINE_SCHEDULERS,
    EXPECTED_SEED_SPLITS,
    MODEL_SPECS,
    PROJECT_ROOT,
    build_manifest,
    build_scenario_config,
    sha256_file,
    write_manifest,
)

SMOKE_SEEDS = (20_000, 20_001)
MODES = ("smoke", "official")


def expected_counts(seeds: tuple[int, ...]) -> dict:
    """Calculate the expected execution and analysis record counts."""

    count = len(seeds)
    baseline = count * len(BASELINE_SCHEDULERS)
    ppo = count * len(MODEL_SPECS)

    return {
        "baseline": baseline,
        "ppo": ppo,
        "total": baseline + ppo,
        "paired_scenario_blocks": count,
        "scenario_results": count * (len(BASELINE_SCHEDULERS) + 1),
        "ppo_variability": count,
        "ppo_model_results": ppo,
    }


def build_execution_manifest(project_root: Path, mode: str) -> dict:
    """Validate the protocol and freeze the selected execution design."""

    if mode not in MODES:
        raise ValueError(f"Unknown execution mode: {mode}")

    manifest = build_manifest(project_root)
    official_seeds = tuple(EXPECTED_SEED_SPLITS["test"])

    if manifest["test_seeds"] != list(official_seeds):
        raise ValueError("Unexpected official test seed pool.")

    if manifest["baseline_schedulers"] != list(BASELINE_SCHEDULERS):
        raise ValueError("Unexpected baseline scheduler configuration.")

    expected_models = [
        (spec.model_id, spec.model_seed, spec.sha256, spec.best_timestep)
        for spec in MODEL_SPECS
    ]
    actual_models = [
        (
            model["model_id"],
            model["model_seed"],
            model["sha256"],
            model["best_timestep"],
        )
        for model in manifest["models"]
    ]

    if actual_models != expected_models:
        raise ValueError("Unexpected frozen model configuration.")

    official_counts = expected_counts(official_seeds)
    expected_protocol_runs = {
        field: official_counts[field]
        for field in ("baseline", "ppo", "total", "paired_scenario_blocks")
    }

    if manifest["expected_runs"] != expected_protocol_runs:
        raise ValueError("Unexpected official experiment counts.")

    if (
        mode == "official"
        and manifest["git"]["working_tree_clean"] is not True
    ):
        raise RuntimeError(
            "Official execution requires a clean Git working tree."
        )

    seeds = official_seeds if mode == "official" else SMOKE_SEEDS

    if mode == "smoke" and not set(seeds).issubset(
        EXPECTED_SEED_SPLITS["validation"]
    ):
        raise ValueError("Smoke seeds must belong to the validation pool.")

    return {
        **manifest,
        "execution": {
            "mode": mode,
            "official": mode == "official",
            "seed_split": "test" if mode == "official" else "validation",
            "scenario_seeds": list(seeds),
            "expected_counts": expected_counts(seeds),
            "torch_threads": 1,
        },
    }


def verify_frozen_provenance(
    frozen: dict,
    project_root: Path,
) -> None:
    """Reject changed source, model artifacts or protocol metadata."""

    current = build_execution_manifest(
        project_root,
        frozen["execution"]["mode"],
    )

    def stable_fields(manifest: dict) -> dict:
        return {
            key: value
            for key, value in manifest.items()
            if key != "created_at"
        }

    if stable_fields(current) != stable_fields(frozen):
        raise RuntimeError("Frozen experiment provenance changed.")


def _raw_row(result: AcademicRunResult) -> dict:
    """Flatten a raw record while retaining full model provenance."""

    benchmark = result.benchmark
    config = build_scenario_config(benchmark.seed)
    metadata = result.to_dict()
    metadata.pop("benchmark")

    return {
        "scenario_id": benchmark.scenario_id,
        "seed": benchmark.seed,
        "job_count": config.job_count,
        "machine_count": config.machine_count,
        "scheduler": benchmark.scheduler,
        **asdict(extract_metrics(benchmark)),
        **metadata,
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    """Write a new CSV without replacing existing evidence."""

    if not rows:
        raise ValueError("Cannot export an empty dataset.")

    def encode(value):
        if isinstance(value, (list, tuple, dict)):
            return json.dumps(value, allow_nan=False)
        return value

    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(
            {
                key: encode(value)
                for key, value in row.items()
            }
            for row in rows
        )


def _publish_summary(summary: dict, directory: Path) -> None:
    """Publish the final completion marker atomically and exclusively."""

    temporary = directory / ".summary.tmp"
    final = directory / "summary.json"

    try:
        write_manifest(summary, temporary)
        # Both paths are inside the same newly created run directory.
        # A hard link publishes the complete file without overwriting.
        final.hardlink_to(temporary)
    finally:
        temporary.unlink(missing_ok=True)


def execute_experiment(
    output_dir: Path,
    *,
    mode: str,
    project_root: Path = PROJECT_ROOT,
) -> dict:
    """Freeze, run, validate and export one isolated experiment."""

    project_root = Path(project_root).resolve()
    output_dir = Path(output_dir).resolve()

    if output_dir.exists():
        raise FileExistsError(
            f"Experiment output already exists: {output_dir}"
        )

    frozen = build_execution_manifest(project_root, mode)
    execution = frozen["execution"]
    seeds = tuple(execution["scenario_seeds"])
    counts = execution["expected_counts"]

    # Reserve a new directory before writing any experiment evidence.
    output_dir.mkdir(parents=True, exist_ok=False)

    manifest_path = output_dir / "manifest.json"
    started_at = perf_counter()

    try:
        write_manifest(frozen, manifest_path)
        manifest_digest = sha256_file(manifest_path)
        verify_frozen_provenance(frozen, project_root)

        # The existing runner revalidates checkpoints before inference.
        raw = run_academic_benchmark(
            seeds,
            models_dir=project_root / "models",
            specs=MODEL_SPECS,
        )

        # Aggregation invokes the complete result integrity validator.
        aggregate = aggregate_academic_results(raw, seeds, MODEL_SPECS)

        actual_counts = {
            "baseline": sum(run.model_id is None for run in raw),
            "ppo": sum(run.model_id is not None for run in raw),
            "total": len(raw),
            "paired_scenario_blocks": len({
                row.seed for row in aggregate.scenario_results
            }),
            "scenario_results": len(aggregate.scenario_results),
            "ppo_variability": len(aggregate.ppo_variability),
            "ppo_model_results": len(aggregate.ppo_model_results),
        }

        if actual_counts != counts:
            raise RuntimeError("Unexpected experiment result counts.")

        verify_frozen_provenance(frozen, project_root)

        if sha256_file(manifest_path) != manifest_digest:
            raise RuntimeError("Frozen manifest was modified.")

        write_manifest(
            {"results": [run.to_dict() for run in raw]},
            output_dir / "raw_results.json",
        )
        _write_csv(
            output_dir / "raw_results.csv",
            [_raw_row(run) for run in raw],
        )
        _write_csv(
            output_dir / "scenario_results.csv",
            [row.to_dict() for row in aggregate.scenario_results],
        )
        _write_csv(
            output_dir / "ppo_variability.csv",
            [row.to_dict() for row in aggregate.ppo_variability],
        )
        write_manifest(
            {
                "results": [
                    run.to_dict()
                    for run in aggregate.ppo_model_results
                ],
            },
            output_dir / "ppo_model_results.json",
        )

        names = (
            "manifest.json",
            "raw_results.json",
            "raw_results.csv",
            "scenario_results.csv",
            "ppo_variability.csv",
            "ppo_model_results.json",
        )

        files = {
            name: {
                "sha256": sha256_file(output_dir / name),
                "size_bytes": (output_dir / name).stat().st_size,
            }
            for name in names
        }

        if files["manifest.json"]["sha256"] != manifest_digest:
            raise RuntimeError("Frozen manifest was modified.")

        summary = {
            "status": "completed",
            "mode": mode,
            "official": execution["official"],
            "completed_at": datetime.now(UTC).isoformat(),
            "source_commit": frozen["git"]["commit"],
            "counts": actual_counts,
            "pipeline_wall_seconds": perf_counter() - started_at,
            "files": files,
        }

        # No success marker is published until every export is complete.
        _publish_summary(summary, output_dir)

    except Exception as exc:
        # Preserve the original exception and any partial evidence.
        # An incomplete directory never counts as a successful run.
        try:
            write_manifest(
                {
                    "status": "failed",
                    "mode": mode,
                    "failed_at": datetime.now(UTC).isoformat(),
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                },
                output_dir / "failure.json",
            )
        except (OSError, ValueError, TypeError) as reporting_error:
            exc.add_note(
                f"Could not write failure record: {reporting_error}"
            )
        raise

    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Require an explicit smoke or official execution choice."""

    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--smoke",
        dest="mode",
        action="store_const",
        const="smoke",
        help="Run two validation scenarios (12 experiments).",
    )
    group.add_argument(
        "--official",
        dest="mode",
        action="store_const",
        const="official",
        help="Run the 30-scenario official test protocol (180 experiments).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="New, unused experiment output directory.",
    )

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Execute the requested academic experiment."""

    args = parse_args(argv)
    summary = execute_experiment(args.output_dir, mode=args.mode)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
