"""C10 paired statistical analysis of the frozen official 10x3 experiment.

No simulations or model training are performed. PPO is the equal-weight
scenario-level mean of three validation-selected checkpoints, not a sample
of 90 independent policies or a deployed ensemble.
"""

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCHEDULERS = ("FIFO", "SPT", "EDD", "PPO")
SCENARIO_ID = "baseline_10x3"
TEST_SEEDS = tuple(range(30_000, 30_030))
MODEL_SPECS = {
    42: (
        "protocol_seed42_50k", 4096,
        "7e858fb68d1f5a4b12b00c6785d33c3638606c532c934ef1a6927ead150dd239",
    ),
    43: (
        "protocol_seed43_50k", 22528,
        "06c5941e0bb726a77371ece74feb344c51c8fb2468133faf578f1a263d7fe334",
    ),
    44: (
        "protocol_seed44_50k", 16384,
        "111ff32528ab63bbef3e339536f3a1a63bc166127ebff75afddb268cd043a288",
    ),
}
METRICS = (
    "makespan", "mean_flow_time", "total_tardiness", "mean_tardiness",
    "overall_machine_utilization", "utilization_M1", "utilization_M2",
    "utilization_M3",
)
INFERENCE_METRICS = ("total_tardiness", "makespan", "mean_flow_time")
METRIC_ROLES = dict(zip(
    INFERENCE_METRICS, ("primary", "secondary", "supporting"), strict=True
))
PAIRS = (
    ("PPO", "FIFO"), ("PPO", "SPT"), ("PPO", "EDD"),
    ("FIFO", "SPT"), ("FIFO", "EDD"), ("SPT", "EDD"),
)
ALPHA = 0.05
CI_LEVEL = 0.95
BOOTSTRAP_RESAMPLES = 20_000
BOOTSTRAP_SEED = 20261219
TIE_DECIMALS = 10
TOLERANCE = 1e-9
SOURCE_ARTIFACTS = (
    "manifest.json", "raw_results.json", "raw_results.csv",
    "scenario_results.csv", "ppo_variability.csv", "ppo_model_results.json",
)
SOURCE_COUNTS = {
    "baseline": 90, "ppo": 90, "total": 180,
    "paired_scenario_blocks": 30, "scenario_results": 120,
    "ppo_variability": 30, "ppo_model_results": 90,
}
RESULT_COUNTS = {
    "descriptive_statistics.csv": 32,
    "friedman_tests.csv": 3,
    "mean_ranks.csv": 12,
    "pairwise_tests.csv": 18,
    "ppo_model_statistics.csv": 24,
    "ppo_variability_summary.csv": 8,
}


@dataclass(frozen=True)
class OfficialDataset:
    """Validated inputs and their source provenance."""

    source_dir: Path
    manifest: dict
    summary: dict
    source_files: dict
    scenario_results: pd.DataFrame
    raw_results: pd.DataFrame
    ppo_variability: pd.DataFrame


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_metadata(path: Path) -> dict:
    return {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _json_object(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object: {path.name}")
    return value


def _require_columns(frame: pd.DataFrame, columns) -> None:
    missing = set(columns) - set(frame.columns)
    _require(not missing, f"Missing columns: {sorted(missing)}")


def _numeric(frame: pd.DataFrame, columns) -> np.ndarray:
    for column in columns:
        _require(
            pd.api.types.is_numeric_dtype(frame[column])
            and not pd.api.types.is_bool_dtype(frame[column]),
            f"Non-numeric column: {column}",
        )
    values = frame[list(columns)].to_numpy(dtype=float)
    _require(bool(np.isfinite(values).all()), "Non-finite metric values.")
    return values


def _close(actual, expected, message: str) -> None:
    _require(bool(np.allclose(
        actual, expected, rtol=TOLERANCE, atol=TOLERANCE
    )), message)


def _validate_metrics(frame: pd.DataFrame) -> None:
    _require_columns(frame, METRICS)
    values = _numeric(frame, METRICS)
    _require(bool((values >= 0).all()), "Negative scheduling metric.")
    _require(
        bool((frame[["makespan", "mean_flow_time"]] > 0).all().all()),
        "Non-positive duration metric.",
    )
    _require(
        bool((frame[list(METRICS[4:])] <= 100 + TOLERANCE).all().all()),
        "Machine utilization outside [0, 100].",
    )
    _close(frame["mean_tardiness"], frame["total_tardiness"] / 10,
           "Mean tardiness inconsistent with ten jobs.")
    _close(frame["overall_machine_utilization"],
           frame[list(METRICS[5:])].mean(axis=1),
           "Overall machine utilization is inconsistent.")


def _validate_scenarios(frame: pd.DataFrame) -> None:
    _require_columns(frame, ("scenario_id", "seed", "job_count", "machine_count"))
    for name, expected in (
        ("scenario_id", SCENARIO_ID), ("job_count", 10), ("machine_count", 3),
    ):
        _require(not frame[name].isna().any() and bool(frame[name].eq(expected).all()),
                 f"Unexpected scenario field: {name}")
    for name in ("seed", "job_count", "machine_count"):
        _require(pd.api.types.is_integer_dtype(frame[name]), f"Non-integer {name}.")
    _require(set(frame["seed"]) == set(TEST_SEEDS), "Unexpected official seed pool.")


def validate_scenario_results(frame: pd.DataFrame) -> pd.DataFrame:
    """Require the complete 30-by-4 paired scenario table."""
    _validate_scenarios(frame)
    _require_columns(frame, ("scheduler",))
    _validate_metrics(frame)
    keys = ["seed", "scheduler"]
    expected = {(seed, scheduler) for seed in TEST_SEEDS for scheduler in SCHEDULERS}
    actual = set(frame[keys].itertuples(index=False, name=None))
    _require(len(frame) == 120 and not frame.duplicated(keys).any()
             and actual == expected, "Incomplete or duplicate scenario blocks.")
    return frame.sort_values(keys).reset_index(drop=True)


def _validate_manifest(manifest: dict, summary: dict) -> None:
    _require(
        summary.get("status") == "completed" and summary.get("mode") == "official"
        and summary.get("official") is True,
        "Only completed official experiments are eligible.",
    )
    _require(summary.get("counts") == SOURCE_COUNTS, "Unexpected source execution counts.")
    git = manifest["git"]
    _require(git.get("working_tree_clean") is True and
             bool(git.get("commit")) and git["commit"] == summary.get("source_commit"),
             "Invalid source Git provenance.")
    execution = manifest["execution"]
    _require(execution.get("mode") == "official" and execution.get("official") is True
             and execution.get("seed_split") == "test"
             and execution.get("scenario_seeds") == list(TEST_SEEDS),
             "Unexpected execution seed protocol.")
    models = manifest["models"]
    _require(len(models) == len(MODEL_SPECS), "Unexpected model count.")
    actual = {
        model["model_seed"]: (model["model_id"], model["best_timestep"], model["sha256"])
        for model in models
    }
    _require(actual == MODEL_SPECS, "Unexpected frozen PPO checkpoints.")


def _verify_source_files(directory: Path, summary: dict) -> dict:
    _require(not (directory / "failure.json").exists()
             and not (directory / ".summary.tmp").exists(),
             "Source experiment did not complete cleanly.")
    declared = summary["files"]
    _require(set(declared) == set(SOURCE_ARTIFACTS), "Unexpected source artifact list.")
    actual = {name: file_metadata(directory / name) for name in SOURCE_ARTIFACTS}
    _require(actual == declared, "Source artifact hash or size mismatch.")
    return actual


def validate_raw_results(raw: pd.DataFrame, scenario: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct each official scenario mean from the 180 raw runs."""
    _validate_scenarios(raw)
    _validate_metrics(raw)
    _require_columns(raw, (
        "scheduler", "model_id", "model_seed", "checkpoint_sha256",
        "best_timestep", "terminated", "truncated",
    ))
    _require(len(raw) == 180 and set(raw["scheduler"]) == set(SCHEDULERS),
             "Unexpected raw run coverage.")
    for name, expected in (("terminated", True), ("truncated", False)):
        _require(pd.api.types.is_bool_dtype(raw[name]) and not raw[name].isna().any()
                 and bool(raw[name].eq(expected).all()), "Unsuccessful raw episode.")

    baseline = raw.loc[raw["scheduler"] != "PPO"]
    ppo = raw.loc[raw["scheduler"] == "PPO"].copy()
    keys = ["seed", "scheduler"]
    _require(len(baseline) == 90 and not baseline.duplicated(keys).any(),
             "Unexpected baseline coverage.")
    _require(baseline[["model_id", "model_seed", "checkpoint_sha256", "best_timestep"]]
             .isna().all().all(), "Baseline run contains PPO provenance.")
    baseline_expected = {(seed, name) for seed in TEST_SEEDS for name in SCHEDULERS[:3]}
    _require(set(baseline[keys].itertuples(index=False, name=None)) == baseline_expected,
             "Missing baseline runs.")

    _numeric(ppo, ("model_seed", "best_timestep"))
    _require(not ppo[["model_id", "checkpoint_sha256"]].isna().any().any(),
             "Missing PPO checkpoint provenance.")
    expected_ppo = {(seed, model_seed) for seed in TEST_SEEDS for model_seed in MODEL_SPECS}
    _require(len(ppo) == 90 and not ppo.duplicated(["seed", "model_seed"]).any()
             and set(ppo[["seed", "model_seed"]].itertuples(index=False, name=None))
             == expected_ppo, "Missing or duplicate PPO model runs.")
    for model_seed, (model_id, timestep, digest) in MODEL_SPECS.items():
        rows = ppo.loc[ppo["model_seed"] == model_seed]
        _require(bool(rows["model_id"].eq(model_id).all())
                 and bool(rows["best_timestep"].eq(timestep).all())
                 and bool(rows["checkpoint_sha256"].eq(digest).all()),
                 "PPO checkpoint provenance mismatch.")

    rebuilt = pd.concat([
        baseline[keys + list(METRICS)],
        ppo.groupby(keys, as_index=False)[list(METRICS)].mean(),
    ], ignore_index=True).sort_values(keys).reset_index(drop=True)
    _require(rebuilt[keys].equals(scenario[keys]), "Scenario aggregation keys mismatch.")
    _close(rebuilt[list(METRICS)], scenario[list(METRICS)],
           "Scenario aggregation differs from raw runs.")
    return raw.sort_values(["seed", "scheduler", "model_seed"]).reset_index(drop=True)


def validate_variability(variability: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Check the within-scenario standard deviation across the three models."""
    columns = [f"{metric}_std" for metric in METRICS]
    _require_columns(variability, ("scenario_id", "seed", "model_count", "model_seeds",
                                  *columns))
    _require(len(variability) == 30
             and pd.api.types.is_integer_dtype(variability["seed"])
             and set(variability["seed"]) == set(TEST_SEEDS)
             and not variability["seed"].duplicated().any(),
             "Invalid PPO variability coverage.")
    _require(not variability[["scenario_id", "model_count", "model_seeds"]].isna().any().any()
             and bool(variability["scenario_id"].eq(SCENARIO_ID).all())
             and pd.api.types.is_integer_dtype(variability["model_count"])
             and bool(variability["model_count"].eq(3).all()),
             "Invalid PPO variability metadata.")
    _require(all(json.loads(value) == list(MODEL_SPECS)
                 for value in variability["model_seeds"]), "Invalid PPO model seed list.")
    _require(bool((_numeric(variability, columns) >= 0).all()),
             "Negative PPO variability.")
    ordered = variability.sort_values("seed").reset_index(drop=True)
    expected = raw.loc[raw["scheduler"] == "PPO"].groupby("seed")[list(METRICS)].std(ddof=1)
    _close(ordered[columns].to_numpy(), expected.to_numpy(),
           "PPO variability differs from raw model runs.")
    return ordered


def load_official_dataset(directory: Path) -> OfficialDataset:
    """Verify source hashes, complete pairing and the frozen model aggregation."""
    directory = Path(directory).resolve()
    summary_path = directory / "summary.json"
    summary_metadata = file_metadata(summary_path)
    summary = _json_object(summary_path)
    source_files = _verify_source_files(directory, summary)
    manifest = _json_object(directory / "manifest.json")
    _validate_manifest(manifest, summary)

    scenario = validate_scenario_results(pd.read_csv(directory / "scenario_results.csv"))
    raw = validate_raw_results(pd.read_csv(directory / "raw_results.csv"), scenario)
    variability = validate_variability(pd.read_csv(directory / "ppo_variability.csv"), raw)
    source_files["summary.json"] = summary_metadata
    _require(all(file_metadata(directory / name) == metadata
                 for name, metadata in source_files.items()),
             "Source files changed during loading.")
    return OfficialDataset(directory, manifest, summary, source_files, scenario, raw, variability)


def holm_correction(p_values) -> list[float]:
    """Holm-Bonferroni adjustment with monotonicity and original ordering."""
    values = np.asarray(p_values, dtype=float)
    _require(values.ndim == 1 and np.isfinite(values).all()
             and ((values >= 0) & (values <= 1)).all(), "Invalid p-values.")
    order = np.argsort(values, kind="stable")
    adjusted = np.empty(len(values))
    adjusted[order] = np.minimum(
        np.maximum.accumulate((len(values) - np.arange(len(values))) * values[order]), 1.0
    )
    return adjusted.tolist()


def _describe(values) -> dict:
    data = np.asarray(values, dtype=float)
    q1, median, q3 = np.quantile(data, [0.25, 0.5, 0.75])
    return {
        "sample_size": len(data), "mean": float(data.mean()),
        "std": float(data.std(ddof=1)), "median": float(median),
        "q1": float(q1), "q3": float(q3), "iqr": float(q3 - q1),
        "minimum": float(data.min()), "maximum": float(data.max()),
    }


def _role(metric: str) -> str:
    return METRIC_ROLES.get(metric, "descriptive_only")


def descriptive_statistics(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([
        {"scheduler": scheduler, "metric": metric, "metric_role": _role(metric),
         **_describe(frame.loc[frame["scheduler"] == scheduler, metric])}
        for scheduler in SCHEDULERS for metric in METRICS
    ])


def _paired_matrix(frame: pd.DataFrame, metric: str) -> np.ndarray:
    pivot = frame.pivot(index="seed", columns="scheduler", values=metric)
    return pivot.loc[list(TEST_SEEDS), list(SCHEDULERS)].to_numpy(dtype=float)


def friedman_analysis(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tie-corrected Friedman omnibus tests and average ranks (lower is better)."""
    tests, ranks = [], []
    for metric in INFERENCE_METRICS:
        values = np.round(_paired_matrix(frame, metric), TIE_DECIMALS)
        rank_matrix = rankdata(values, axis=1, method="average")
        degenerate = bool((values == values[:, :1]).all())
        if degenerate:
            # No within-block rank variation: convention Q=0, p=1, W=0.
            statistic, p_value = 0.0, 1.0
        else:
            result = friedmanchisquare(*values.T)
            statistic, p_value = max(0.0, float(result.statistic)), float(result.pvalue)
        kendall_w = statistic / (len(TEST_SEEDS) * (len(SCHEDULERS) - 1))
        _require(-TOLERANCE <= kendall_w <= 1 + TOLERANCE, "Invalid Kendall W.")
        tests.append({
            "metric": metric, "metric_role": _role(metric), "sample_size": len(TEST_SEEDS),
            "scheduler_count": len(SCHEDULERS), "degrees_of_freedom": len(SCHEDULERS) - 1,
            "friedman_statistic": statistic, "p_value": p_value,
            "kendall_w": float(np.clip(kendall_w, 0, 1)), "all_blocks_tied": degenerate,
        })
        ranks.extend(
            {"metric": metric, "scheduler": scheduler,
             "mean_rank": float(rank_matrix[:, index].mean())}
            for index, scheduler in enumerate(SCHEDULERS)
        )
    for row, adjusted in zip(tests, holm_correction([row["p_value"] for row in tests]),
                             strict=True):
        row["p_adjusted_holm"] = adjusted
        row["significant"] = adjusted < ALPHA
    return pd.DataFrame(tests), pd.DataFrame(ranks)


def paired_effect_size(differences) -> float:
    """Rank-biserial correlation for A-B with zero differences excluded."""
    delta = np.round(np.asarray(differences, dtype=float), TIE_DECIMALS)
    delta = delta[delta != 0]
    if not len(delta):
        return 0.0
    ranks = rankdata(np.abs(delta), method="average")
    return float((ranks[delta > 0].sum() - ranks[delta < 0].sum()) / ranks.sum())


def bootstrap_mean_ci(differences, indices: np.ndarray) -> tuple[float, float]:
    """Unadjusted percentile CI of the paired mean difference over scenario blocks."""
    means = np.asarray(differences, dtype=float)[indices].mean(axis=1)
    bounds = np.quantile(means, [(1 - CI_LEVEL) / 2, (1 + CI_LEVEL) / 2])
    return float(bounds[0]), float(bounds[1])


def _compare_pair(a: np.ndarray, b: np.ndarray, indices: np.ndarray) -> dict:
    raw_difference = a - b
    delta = np.round(raw_difference, TIE_DECIMALS)
    wins, ties, losses = (int((delta < 0).sum()), int((delta == 0).sum()),
                          int((delta > 0).sum()))
    if ties == len(delta):
        statistic, p_value = 0.0, 1.0
    else:
        result = wilcoxon(delta, alternative="two-sided", zero_method="wilcox",
                          correction=False, method="auto")
        statistic, p_value = float(result.statistic), float(result.pvalue)
    lower, upper = bootstrap_mean_ci(raw_difference, indices)
    mean_a, mean_b = float(a.mean()), float(b.mean())
    return {
        "paired_seeds": len(delta), "nonzero_pairs": len(delta) - ties,
        "mean_a": mean_a, "mean_b": mean_b,
        "mean_difference_a_minus_b": float(raw_difference.mean()),
        "median_difference_a_minus_b": float(np.median(raw_difference)),
        "relative_difference_pct": (
            float(raw_difference.mean() / mean_b * 100) if mean_b != 0 else None
        ),
        "relative_defined": mean_b != 0,
        "ci_95_lower": lower, "ci_95_upper": upper,
        "wilcoxon_statistic": statistic, "p_value": p_value,
        "effect_size_rank_biserial": paired_effect_size(delta),
        "a_wins": wins, "ties": ties, "a_losses": losses,
    }


def pairwise_analysis(frame: pd.DataFrame, omnibus: pd.DataFrame) -> pd.DataFrame:
    """All 18 paired contrasts, one global Holm family, gated on omnibus."""
    lookup = omnibus.set_index("metric")
    indices = np.random.default_rng(BOOTSTRAP_SEED).integers(
        len(TEST_SEEDS), size=(BOOTSTRAP_RESAMPLES, len(TEST_SEEDS))
    )
    rows = []
    for metric in INFERENCE_METRICS:
        matrix = _paired_matrix(frame, metric)
        for scheduler_a, scheduler_b in PAIRS:
            comparison = _compare_pair(matrix[:, SCHEDULERS.index(scheduler_a)],
                                       matrix[:, SCHEDULERS.index(scheduler_b)], indices)
            rows.append({
                "metric": metric, "metric_role": _role(metric),
                "scheduler_a": scheduler_a, "scheduler_b": scheduler_b,
                **comparison,
                "friedman_p_adjusted_holm": float(lookup.loc[metric, "p_adjusted_holm"]),
                "friedman_significant": bool(lookup.loc[metric, "significant"]),
            })
    adjusted = holm_correction([row["p_value"] for row in rows])
    for row, p_value in zip(rows, adjusted, strict=True):
        row["p_adjusted_holm"] = p_value
        row["pairwise_significant"] = p_value < ALPHA
        row["significant"] = row["pairwise_significant"] and row["friedman_significant"]
    return pd.DataFrame(rows)


def ppo_model_statistics(raw: pd.DataFrame) -> pd.DataFrame:
    """Separate descriptive statistics for the three fixed checkpoints."""
    return pd.DataFrame([
        {"model_seed": seed, "model_id": MODEL_SPECS[seed][0],
         "metric": metric, **_describe(raw.loc[raw["model_seed"] == seed, metric])}
        for seed in MODEL_SPECS for metric in METRICS
    ])


def ppo_variability_summary(variability: pd.DataFrame) -> pd.DataFrame:
    """Describe the distribution of within-scenario model SDs, not standard errors."""
    return pd.DataFrame([
        {"metric": metric, "model_count": len(MODEL_SPECS),
         "quantity": "within_scenario_model_sample_std",
         **_describe(variability[f"{metric}_std"])}
        for metric in METRICS
    ])


def analyze(dataset: OfficialDataset) -> dict[str, pd.DataFrame]:
    frame = dataset.scenario_results
    omnibus, ranks = friedman_analysis(frame)
    results = {
        "descriptive_statistics.csv": descriptive_statistics(frame),
        "friedman_tests.csv": omnibus,
        "mean_ranks.csv": ranks,
        "pairwise_tests.csv": pairwise_analysis(frame, omnibus),
        "ppo_model_statistics.csv": ppo_model_statistics(dataset.raw_results),
        "ppo_variability_summary.csv": ppo_variability_summary(dataset.ppo_variability),
    }
    _require({name: len(rows) for name, rows in results.items()} == RESULT_COUNTS,
             "Unexpected statistical result counts.")
    for name, result in results.items():
        # A zero reference mean makes a relative percentage undefined, not zero.
        numeric = result.select_dtypes(include="number").drop(
            columns=["relative_difference_pct"], errors="ignore"
        )
        _require(bool(np.isfinite(numeric.to_numpy(dtype=float)).all()),
                 f"Non-finite statistical result: {name}")
    return results


def collect_git_metadata() -> dict:
    git = shutil.which("git")
    if git is None:
        raise RuntimeError("Git is required for analysis provenance.")

    def git_output(*args: str) -> str:
        return subprocess.run(
            [git, "-C", str(PROJECT_ROOT), *args],
            check=True, capture_output=True, text=True, timeout=30,
        ).stdout.strip()

    status = git_output("status", "--porcelain", "--untracked-files=all")
    return {"commit": git_output("rev-parse", "HEAD"), "working_tree_clean": not status}


def _write_json(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _publish_summary(path: Path, summary: dict) -> None:
    temporary = path.with_name(".summary.tmp")
    try:
        _write_json(temporary, summary)
        path.hardlink_to(temporary)
    finally:
        temporary.unlink(missing_ok=True)


def execute_analysis(input_dir: Path, output_dir: Path) -> dict:
    """Analyze verified inputs without overwriting the original experiment."""
    input_dir, output_dir = Path(input_dir).resolve(), Path(output_dir).resolve()
    if output_dir == input_dir or input_dir in output_dir.parents:
        raise ValueError("Output must be separate from the immutable source experiment.")
    if output_dir.exists():
        raise FileExistsError(f"Analysis output already exists: {output_dir}")
    git = collect_git_metadata()
    if not git["working_tree_clean"]:
        raise RuntimeError("Statistical analysis requires a clean Git working tree.")
    dataset = load_official_dataset(input_dir)
    script_path = Path(__file__).resolve()
    script_digest = sha256_file(script_path)
    output_dir.mkdir(parents=True, exist_ok=False)
    try:
        manifest = {
            "experiment": "C10.7_official_paired_statistical_analysis",
            "schema_version": 1,
            "created_at": datetime.now(UTC).isoformat(),
            "analysis_git": git,
            "analysis_script_sha256": script_digest,
            "source_directory": str(input_dir),
            "source_commit": dataset.summary["source_commit"],
            "source_files": dataset.source_files,
            "source_counts": SOURCE_COUNTS,
            "scenario_seeds": list(TEST_SEEDS),
            "schedulers": list(SCHEDULERS),
            "model_seeds": list(MODEL_SPECS),
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "pandas": pd.__version__, "scipy": scipy.__version__},
            "protocol": {
                "unit": "scenario seed (30 paired blocks)",
                "ppo": "equal-weight mean of three fixed checkpoints per seed",
                "inference_metrics": METRIC_ROLES,
                "descriptive_metrics": list(METRICS),
                "lower_is_better": list(INFERENCE_METRICS),
                "alpha": ALPHA,
                "friedman": "tie-corrected chi-square approximation; Holm across 3 tests",
                "pairwise": "two-sided Wilcoxon; zero_method=wilcox; method=auto; no continuity correction",
                "pairwise_holm": "global family of 18 pairwise comparisons",
                "gating": "adjusted pairwise p<alpha AND adjusted omnibus p<alpha",
                "pairs": [list(pair) for pair in PAIRS],
                "tie_decimals": TIE_DECIMALS,
                "effect_direction": "A-minus-B; positive means A is worse for tested metrics",
                "all_ties": "statistic=0, p=1, effect=0 convention",
                "relative_difference": "100 * (mean_A - mean_B) / mean_B; undefined if B=0",
                "bootstrap": {"unit": "paired scenario seed", "resamples": BOOTSTRAP_RESAMPLES,
                              "rng_seed": BOOTSTRAP_SEED, "method": "percentile",
                              "confidence_level": CI_LEVEL, "multiplicity_adjusted": False},
                "scope": "conditional on the three selected checkpoints; descriptive CIs",
                "analysis_status": "retrospective analysis of already inspected official data",
            },
        }
        manifest_path = output_dir / "manifest.json"
        _write_json(manifest_path, manifest)
        manifest_metadata = file_metadata(manifest_path)
        results = analyze(dataset)
        for name, table in results.items():
            table.to_csv(output_dir / name, index=False, mode="x", float_format="%.17g")

        _require(all(file_metadata(input_dir / name) == metadata
                     for name, metadata in dataset.source_files.items()),
                 "Source experiment changed during analysis.")
        if collect_git_metadata() != git or sha256_file(script_path) != script_digest:
            raise RuntimeError("Analysis source provenance changed.")
        _require(file_metadata(manifest_path) == manifest_metadata,
                 "Analysis manifest changed.")
        summary = {
            "status": "completed",
            "completed_at": datetime.now(UTC).isoformat(),
            "source_commit": dataset.summary["source_commit"],
            "analysis_commit": git["commit"],
            "paired_scenario_blocks": len(TEST_SEEDS),
            "counts": RESULT_COUNTS,
            "significant_friedman": int(results["friedman_tests.csv"]["significant"].sum()),
            "significant_pairwise": int(results["pairwise_tests.csv"]["significant"].sum()),
            "files": {name: file_metadata(output_dir / name)
                      for name in ("manifest.json", *RESULT_COUNTS)},
        }
        _publish_summary(output_dir / "summary.json", summary)
    except Exception as error:
        try:
            _write_json(output_dir / "failure.json", {
                "status": "failed", "error_type": type(error).__name__,
                "error_message": str(error), "failed_at": datetime.now(UTC).isoformat(),
            })
        except (OSError, ValueError, TypeError) as reporting_error:
            error.add_note(f"Could not write failure record: {reporting_error}")
        raise
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--validate-only", action="store_true",
                       help="Validate official input without creating outputs.")
    group.add_argument("--output-dir", type=Path, help="New, separate analysis directory.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.validate_only:
        dataset = load_official_dataset(args.input_dir)
        result = {"status": "validated", "source_commit": dataset.summary["source_commit"],
                  "counts": SOURCE_COUNTS, "source_files": dataset.source_files,
                  "aggregation_verified": True, "ppo_variability_verified": True}
    else:
        result = execute_analysis(args.input_dir, args.output_dir)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
