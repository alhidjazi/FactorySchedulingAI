"""Publication-ready figures from the verified C10 experiment artifacts.

No new simulations, training, model selection or statistical tests are run.
PNG (300 dpi) and vector PDF outputs are written into a new directory.
"""

import argparse
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from experiments.academic_comparison import statistical_analysis as sa

DPI = 300
JOBS = (10, 25, 50)
BASELINES = ("FIFO", "SPT", "EDD")
SCHEDULERS = sa.SCHEDULERS
METRICS = sa.INFERENCE_METRICS
LABELS = {
    "total_tardiness": "Total tardiness",
    "makespan": "Makespan",
    "mean_flow_time": "Mean flow time",
}
COLORS = {
    "FIFO": "#4477AA",
    "SPT": "#228833",
    "EDD": "#CCBB44",
    "PPO": "#AA3377",
}
MODEL_COLORS = ("#4477AA", "#AA3377", "#66CCEE", COLORS["SPT"])
OUTCOME_COLORS = ("#228833", "#BBBBBB", "#CC6677")
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "pdf.compression": 6,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.grid": False,
}
FIGURES = (
    "performance_distributions",
    "mean_ranks",
    "pairwise_bootstrap_ci",
    "pairwise_rank_biserial",
    "ppo_win_tie_loss",
    "ppo_model_distributions",
    "ppo_within_scenario_variability",
    "baseline_runtime_scalability",
    "baseline_memory_scalability",
    "utilization_distributions",
)
SCALE_ARTIFACTS = ("manifest.json", "scalability_runs.csv", "scalability_summary.csv")
SCALE_SEEDS = (42, 123, 456, 789, 2026, *range(1001, 1026))


@dataclass(frozen=True)
class VisualizationData:
    official: sa.OfficialDataset
    statistical: dict[str, pd.DataFrame]
    scale: pd.DataFrame
    inputs: dict


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def _verified_artifacts(directory: Path, names) -> tuple[dict, dict, dict]:
    summary_path = directory / "summary.json"
    source_files = {"summary.json": sa.file_metadata(summary_path)}
    summary = _read_json(summary_path)
    _require(summary.get("status") == "completed", "Input experiment is incomplete.")
    _require(not (directory / "failure.json").exists()
             and not (directory / ".summary.tmp").exists(), "Input contains a failure marker.")
    declared = summary["files"]
    _require(set(declared) == set(names), "Unexpected input artifact list.")
    for name in names:
        actual = sa.file_metadata(directory / name)
        _require(actual == declared[name], f"Input hash or size mismatch: {name}")
        source_files[name] = actual
    manifest = _read_json(directory / "manifest.json")
    return summary, manifest, source_files


def _validate_input_snapshots(inputs: dict) -> None:
    for source in inputs.values():
        directory = Path(source["directory"])
        for name, metadata in source["files"].items():
            _require(sa.file_metadata(directory / name) == metadata,
                     f"Input changed during visualization: {name}")


def _check_keys(frame: pd.DataFrame, columns, expected) -> None:
    _require(set(columns).issubset(frame.columns), "Missing visualization key columns.")
    keys = list(frame[list(columns)].itertuples(index=False, name=None))
    _require(len(keys) == len(expected) and set(keys) == expected,
             f"Incomplete or duplicate visualization keys: {columns}")


def _finite(frame: pd.DataFrame, columns) -> None:
    _require(set(columns).issubset(frame.columns), "Missing visualization metric columns.")
    _require(bool(np.isfinite(frame[list(columns)].to_numpy(dtype=float)).all()),
             "Non-finite visualization metric.")


def _load_statistical(directory: Path, official: sa.OfficialDataset) -> tuple[dict, dict]:
    summary, manifest, files = _verified_artifacts(
        directory, ("manifest.json", *sa.RESULT_COUNTS)
    )
    _require(summary["counts"] == sa.RESULT_COUNTS
             and summary["paired_scenario_blocks"] == 30, "Invalid statistical counts.")
    _require(manifest["source_files"] == official.source_files
             and manifest["source_commit"] == official.summary["source_commit"]
             and summary["source_commit"] == official.summary["source_commit"],
             "Statistical experiment does not match the official input.")
    _require(manifest["analysis_git"]["working_tree_clean"] is True
             and manifest["analysis_git"]["commit"] == summary["analysis_commit"],
             "Invalid statistical Git provenance.")

    tables = {name: pd.read_csv(directory / name) for name in sa.RESULT_COUNTS}
    _require(all(len(tables[name]) == count for name, count in sa.RESULT_COUNTS.items()),
             "Unexpected statistical CSV row counts.")
    ranks = tables["mean_ranks.csv"]
    _check_keys(ranks, ("metric", "scheduler"),
                {(metric, name) for metric in METRICS for name in SCHEDULERS})
    _finite(ranks, ("mean_rank",))
    _require(bool(ranks["mean_rank"].between(1, 4).all()), "Invalid mean rank.")
    _require(bool(np.allclose(ranks.groupby("metric")["mean_rank"].sum(), 10)),
             "Mean ranks do not sum to 10 per metric.")

    pairs = tables["pairwise_tests.csv"]
    _check_keys(pairs, ("metric", "scheduler_a", "scheduler_b"),
                {(metric, a, b) for metric in METRICS for a, b in sa.PAIRS})
    _finite(pairs, ("mean_difference_a_minus_b", "ci_95_lower", "ci_95_upper",
                    "effect_size_rank_biserial", "p_adjusted_holm",
                    "a_wins", "ties", "a_losses", "paired_seeds"))
    _require(bool(pairs["effect_size_rank_biserial"].between(-1, 1).all())
             and bool(pairs["p_adjusted_holm"].between(0, 1).all())
             and bool((pairs["ci_95_lower"] <= pairs["ci_95_upper"]).all()),
             "Invalid effect, p-value or confidence interval.")
    outcomes = pairs[["a_wins", "ties", "a_losses"]].to_numpy(dtype=float)
    _require(bool(((outcomes >= 0) & (outcomes == np.floor(outcomes))).all())
             and bool((outcomes.sum(axis=1) == 30).all())
             and bool(pairs["paired_seeds"].eq(30).all()), "Invalid outcome counts.")
    _require(pd.api.types.is_bool_dtype(pairs["significant"])
             and not pairs["significant"].isna().any(), "Invalid significance flags.")
    return tables, {"directory": str(directory), "files": files,
                    "commit": summary["analysis_commit"]}


def _load_scale(directory: Path) -> tuple[pd.DataFrame, dict]:
    summary, manifest, files = _verified_artifacts(directory, SCALE_ARTIFACTS)
    _require(summary["mode"] == "full" and summary["counts"] == {
        "runs": 270, "groups": 9, "scenario_seeds_per_size": 30,
    }, "Expected complete baseline scalability experiment.")
    _require(manifest["git"]["working_tree_clean"] is True
             and manifest["git"]["commit"] == summary["source_commit"]
             and manifest["seeds"] == list(SCALE_SEEDS), "Invalid scalability provenance.")

    raw = pd.read_csv(directory / "scalability_runs.csv")
    scale = pd.read_csv(directory / "scalability_summary.csv")
    _check_keys(raw, ("job_count", "scheduler", "seed"),
                {(jobs, name, seed) for jobs in JOBS for name in BASELINES for seed in SCALE_SEEDS})
    _check_keys(scale, ("job_count", "scheduler"),
                {(jobs, name) for jobs in JOBS for name in BASELINES})
    _require(bool(scale["scenario_count"].eq(30).all()), "Invalid scalability sample size.")
    raw_columns = (
        "simulation_wall_ns", "decision_count", "rss_delta_mib", "rss_after_mib",
    )
    _finite(raw, raw_columns)
    _require(bool((raw[["simulation_wall_ns", "decision_count"]] > 0).all().all())
             and bool(raw["rss_after_mib"].ge(0).all()), "Invalid scalability measurements.")
    scale_columns = (
        "simulation_wall_ms_mean", "simulation_wall_ns_std", "simulation_ns_per_decision_mean",
        "rss_delta_mib_mean", "rss_delta_mib_std", "rss_after_mib_mean", "rss_after_mib_std",
    )
    _finite(scale, scale_columns)

    # Independently check the plotted group aggregates against the 270 raw runs.
    raw = raw.assign(ns_per_decision=raw["simulation_wall_ns"] / raw["decision_count"])
    for row in scale.itertuples(index=False):
        group = raw.loc[(raw["job_count"] == row.job_count)
                        & (raw["scheduler"] == row.scheduler)]
        expected = [
            group["simulation_wall_ns"].mean() / 1e6,
            group["simulation_wall_ns"].std(ddof=1),
            group["ns_per_decision"].mean(),
            group["rss_delta_mib"].mean(),
            group["rss_delta_mib"].std(ddof=1),
            group["rss_after_mib"].mean(),
            group["rss_after_mib"].std(ddof=1),
        ]
        actual = [getattr(row, field) for field in scale_columns]
        _require(bool(np.allclose(actual, expected, rtol=1e-9, atol=1e-9)),
                 "Scalability figure aggregate differs from raw runs.")
    return scale, {"directory": str(directory), "files": files,
                   "commit": summary["source_commit"]}


def load_inputs(official_dir: Path, statistical_dir: Path, scalability_dir: Path) -> VisualizationData:
    official = sa.load_official_dataset(Path(official_dir).resolve())
    statistical, stat_source = _load_statistical(Path(statistical_dir).resolve(), official)
    scale, scale_source = _load_scale(Path(scalability_dir).resolve())
    inputs = {
        "official": {"directory": str(official.source_dir), "files": official.source_files,
                     "commit": official.summary["source_commit"]},
        "statistical": stat_source, "scalability": scale_source,
    }
    _validate_input_snapshots(inputs)
    return VisualizationData(official, statistical, scale, inputs)


def _figure(size: tuple[float, float]) -> Figure:
    figure = Figure(figsize=size, layout="constrained")
    FigureCanvasAgg(figure)
    return figure


def _grid(axis, direction: str = "y") -> None:
    axis.set_axisbelow(True)
    axis.grid(axis=direction, color="#DDDDDD", linewidth=0.65)


def _boxplot(axis, values, labels, colors) -> None:
    artists = axis.boxplot(values, tick_labels=labels, patch_artist=True,
                           medianprops={"color": "#222222", "linewidth": 1.3},
                           flierprops={"markersize": 3, "markeredgecolor": "#555555",
                                       "markerfacecolor": "none"})
    for patch, color in zip(artists["boxes"], colors, strict=True):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
    _grid(axis)


def performance_distributions(data: VisualizationData) -> Figure:
    figure = _figure((10.5, 3.6))
    figure.suptitle("Scheduling performance on 30 paired nominal 10×3 scenarios")
    rows = data.official.scenario_results
    for axis, metric in zip(figure.subplots(1, 3), METRICS, strict=True):
        _boxplot(axis, [rows.loc[rows["scheduler"] == name, metric] for name in SCHEDULERS],
                 SCHEDULERS, [COLORS[name] for name in SCHEDULERS])
        axis.set_title(LABELS[metric])
        axis.set_ylabel("Simulation time units")
    return figure


def mean_ranks(data: VisualizationData) -> Figure:
    figure = _figure((10.5, 3.4))
    figure.suptitle("Friedman mean ranks (lower is better)")
    frame = data.statistical["mean_ranks.csv"]
    for axis, metric in zip(figure.subplots(1, 3), METRICS, strict=True):
        values = frame.loc[frame["metric"] == metric].set_index("scheduler").loc[list(SCHEDULERS)]
        bars = axis.barh(SCHEDULERS, values["mean_rank"],
                         color=[COLORS[name] for name in SCHEDULERS])
        axis.invert_yaxis()
        axis.set_xlim(0, 4.6)
        axis.set_xticks([1, 2, 3, 4])
        axis.set_xlabel("Mean rank")
        axis.set_title(LABELS[metric])
        axis.bar_label(bars, fmt="%.2f", padding=3)
        _grid(axis, "x")
    return figure


def _pair_rows(data: VisualizationData, metric: str) -> pd.DataFrame:
    pairs = data.statistical["pairwise_tests.csv"]
    frame = pairs.loc[pairs["metric"] == metric].set_index(["scheduler_a", "scheduler_b"])
    return frame.loc[list(sa.PAIRS)].reset_index()


def _pair_labels() -> list[str]:
    return [f"{a} − {b}" for a, b in sa.PAIRS]


def pairwise_bootstrap_ci(data: VisualizationData) -> Figure:
    figure = _figure((12, 4.3))
    figure.suptitle("Paired mean differences: unadjusted 95% bootstrap intervals")
    axes = figure.subplots(1, 3, sharey=True)
    for axis, metric in zip(axes, METRICS, strict=True):
        frame = _pair_rows(data, metric)
        y = np.arange(len(frame))
        colors = ["#333333" if significant else "#999999" for significant in frame["significant"]]
        axis.hlines(y, frame["ci_95_lower"], frame["ci_95_upper"],
                    color=colors, linewidth=1.7)
        axis.scatter(frame["mean_difference_a_minus_b"], y, color=colors, s=28, zorder=3)
        axis.axvline(0, color="#777777", linestyle="--", linewidth=0.9)
        axis.set_yticks(y, labels=_pair_labels())
        axis.set_title(LABELS[metric])
        axis.set_xlabel("A − B (simulation time units)")
        _grid(axis, "x")
    axes[0].invert_yaxis()
    figure.legend(handles=[
        Line2D([], [], color="#333333", marker="o", label="Holm + omnibus significant"),
        Line2D([], [], color="#999999", marker="o", label="Not significant"),
    ], loc="outside lower center", ncol=2, frameon=False)
    return figure


def pairwise_rank_biserial(data: VisualizationData) -> Figure:
    figure = _figure((7.6, 4.7))
    axis = figure.subplots()
    values = np.column_stack([
        _pair_rows(data, metric)["effect_size_rank_biserial"].to_numpy() for metric in METRICS
    ])
    image = axis.imshow(values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    axis.set_xticks(np.arange(len(METRICS)), labels=[LABELS[m] for m in METRICS])
    axis.set_yticks(np.arange(len(sa.PAIRS)), labels=_pair_labels())
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            value = values[row, column]
            axis.text(column, row, f"{value:+.2f}", ha="center", va="center",
                      color="white" if abs(value) >= 0.65 else "#222222")
    figure.colorbar(image, ax=axis, label="Rank-biserial correlation")
    axis.set_title("Paired effect size (positive: A tends to be worse)")
    return figure


def ppo_win_tie_loss(data: VisualizationData) -> Figure:
    figure = _figure((10.5, 3.8))
    figure.suptitle("PPO scenario outcomes against classical schedulers (n = 30)")
    for axis, metric in zip(figure.subplots(1, 3, sharey=True), METRICS, strict=True):
        rows = _pair_rows(data, metric).iloc[:3]
        left = np.zeros(len(rows))
        y = np.arange(len(rows))
        for field, color in zip(("a_wins", "ties", "a_losses"), OUTCOME_COLORS, strict=True):
            values = rows[field].to_numpy(dtype=float)
            axis.barh(y, values, left=left, color=color, height=0.64)
            for index, value in enumerate(values):
                if value > 0:
                    axis.text(left[index] + value / 2, y[index], str(int(value)),
                              ha="center", va="center", color="#111111", fontsize=8 if value == 1 else 9)
            left += values
        axis.set_yticks(y, labels=list(BASELINES))
        axis.set_xlim(0, 30)
        axis.set_xticks([0, 10, 20, 30])
        axis.set_title(LABELS[metric])
        axis.set_xlabel("Scenario count")
    figure.axes[0].invert_yaxis()
    figure.legend(handles=[Patch(color=color, label=label) for color, label in zip(
        OUTCOME_COLORS, ("PPO wins", "Ties", "PPO losses"), strict=True
    )], loc="outside lower center", ncol=3, frameon=False)
    return figure


def ppo_model_distributions(data: VisualizationData) -> Figure:
    figure = _figure((10.5, 3.7))
    figure.suptitle("Three fixed PPO checkpoints and SPT reference")
    raw = data.official.raw_results
    for axis, metric in zip(figure.subplots(1, 3), METRICS, strict=True):
        values = [raw.loc[raw["model_seed"] == seed, metric] for seed in sa.MODEL_SPECS]
        values.append(raw.loc[raw["scheduler"] == "SPT", metric])
        _boxplot(axis, values, ["Seed 42", "Seed 43", "Seed 44", "SPT"], MODEL_COLORS)
        axis.set_title(LABELS[metric])
        axis.set_ylabel("Simulation time units")
        axis.tick_params(axis="x", labelsize=9)
    return figure


def ppo_within_scenario_variability(data: VisualizationData) -> Figure:
    figure = _figure((9.6, 3.5))
    figure.suptitle("Within-scenario sample SD across three fixed PPO checkpoints")
    frame = data.official.ppo_variability
    for axis, metric in zip(figure.subplots(1, 3), METRICS, strict=True):
        values = frame[f"{metric}_std"].to_numpy()
        _boxplot(axis, [values], ["30 scenarios"], [COLORS["PPO"]])
        axis.scatter(1 + np.linspace(-0.12, 0.12, len(values)), values,
                     color=COLORS["PPO"], alpha=0.45, s=13, zorder=3)
        axis.set_title(LABELS[metric])
        axis.set_ylabel("Standard deviation (time units)")
        axis.set_ylim(bottom=0)
    return figure


def _scale_line(axis, data: VisualizationData, mean: str, std: str | None,
                *, factor: float = 1.0, label: str) -> None:
    for name, marker in zip(BASELINES, ("o", "s", "^"), strict=True):
        rows = data.scale.loc[data.scale["scheduler"] == name].sort_values("job_count")
        y = rows[mean].to_numpy() * factor
        error = rows[std].to_numpy() * factor if std is not None else None
        axis.errorbar(rows["job_count"], y, yerr=error, color=COLORS[name],
                      marker=marker, markersize=5, capsize=3, linewidth=1.5, label=name)
    axis.set_xticks(JOBS)
    axis.set_xticklabels(["10×3", "25×3", "50×3"])
    axis.set_xlabel("Problem size (jobs × machines)")
    axis.set_ylabel(label)
    _grid(axis)


def baseline_runtime_scalability(data: VisualizationData) -> Figure:
    figure = _figure((8.8, 3.9))
    figure.suptitle("Isolated CPU baseline scalability (30 historical seeds per size)")
    left, right = figure.subplots(1, 2)
    # Both the mean and SD below use nanoseconds, converted to ms together.
    scale = data.scale.assign(
        simulation_wall_ns_mean=data.scale["simulation_wall_ms_mean"] * 1e6
    )
    adjusted = VisualizationData(data.official, data.statistical, scale, data.inputs)
    _scale_line(left, adjusted, "simulation_wall_ns_mean", "simulation_wall_ns_std",
                factor=1e-6, label="Simulation wall time (ms)")
    _scale_line(right, data, "simulation_ns_per_decision_mean", None,
                factor=1e-3, label="Simulation time / decision (µs)")
    left.set_title("Mean ± sample SD")
    right.set_title("Mean normalized workload time")
    left.set_ylim(bottom=0)
    figure.legend(handles=left.get_legend_handles_labels()[0], labels=list(BASELINES),
                  loc="outside lower center", ncol=3, frameon=False)
    return figure


def baseline_memory_scalability(data: VisualizationData) -> Figure:
    figure = _figure((8.8, 3.9))
    figure.suptitle("Isolated process memory scalability (mean ± sample SD)")
    left, right = figure.subplots(1, 2)
    _scale_line(left, data, "rss_delta_mib_mean", "rss_delta_mib_std",
                label="RSS after − before (MiB)")
    _scale_line(right, data, "rss_after_mib_mean", "rss_after_mib_std",
                label="Final process RSS (MiB)")
    left.set_title("Increment during measured workload")
    right.set_title("Process footprint snapshot")
    figure.legend(handles=left.get_legend_handles_labels()[0], labels=list(BASELINES),
                  loc="outside lower center", ncol=3, frameon=False)
    return figure


def utilization_distributions(data: VisualizationData) -> Figure:
    figure = _figure((5.8, 3.8))
    axis = figure.subplots()
    rows = data.official.scenario_results
    _boxplot(axis, [
        rows.loc[rows["scheduler"] == name, "overall_machine_utilization"]
        for name in SCHEDULERS
    ], SCHEDULERS, [COLORS[name] for name in SCHEDULERS])
    axis.set_title("Overall machine utilization (descriptive, n = 30)")
    axis.set_ylabel("Utilization (%)")
    axis.set_ylim(0, 105)
    return figure


PLOTTERS = {
    name: plotter for name, plotter in zip(FIGURES, (
        performance_distributions, mean_ranks, pairwise_bootstrap_ci,
        pairwise_rank_biserial, ppo_win_tie_loss, ppo_model_distributions,
        ppo_within_scenario_variability, baseline_runtime_scalability,
        baseline_memory_scalability, utilization_distributions,
    ), strict=True)
}


def _write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _publish_summary(directory: Path, summary: dict) -> None:
    temporary = directory / ".summary.tmp"
    try:
        _write_json(temporary, summary)
        (directory / "summary.json").hardlink_to(temporary)
    finally:
        temporary.unlink(missing_ok=True)


def generate_figures(data: VisualizationData, output_dir: Path) -> dict:
    """Render only the frozen data into a new directory; protect source artifacts."""
    output_dir = Path(output_dir).resolve()
    for source in data.inputs.values():
        source_dir = Path(source["directory"])
        _require(output_dir != source_dir and source_dir not in output_dir.parents,
                 "Output must be separate from source experiment directories.")
    if output_dir.exists():
        raise FileExistsError(f"Visualization directory already exists: {output_dir}")
    git = sa.collect_git_metadata()
    if not git["working_tree_clean"]:
        raise RuntimeError("Figure generation requires a clean Git working tree.")
    _validate_input_snapshots(data.inputs)
    script_path = Path(__file__).resolve()
    script_digest = sa.sha256_file(script_path)
    output_dir.mkdir(parents=True, exist_ok=False)
    try:
        manifest = {
            "experiment": "C10.8_academic_visualization",
            "schema_version": 1,
            "created_at": datetime.now(UTC).isoformat(),
            "git": git,
            "script_sha256": script_digest,
            "inputs": data.inputs,
            "versions": {"matplotlib": matplotlib.__version__, "numpy": np.__version__,
                         "pandas": pd.__version__},
            "figures": list(FIGURES),
            "formats": ["png", "pdf"],
            "png_dpi": DPI,
            "scope": "30 nominal paired scenarios and 270 independent baseline scaling runs",
            "interpretation": [
                "PPO is a scenario mean of three fixed checkpoints, not an ensemble.",
                "Bootstrap intervals are unadjusted; significance flags use Holm and omnibus gating.",
                "Computational scaling concerns baseline schedulers only.",
                "Memory values describe process snapshots, not algorithm peak allocations.",
            ],
        }
        _write_json(output_dir / "manifest.json", manifest)
        manifest_metadata = sa.file_metadata(output_dir / "manifest.json")
        files = {}
        with matplotlib.rc_context(STYLE):
            for name, plotter in PLOTTERS.items():
                figure = plotter(data)
                try:
                    for extension in ("png", "pdf"):
                        filename = f"{name}.{extension}"
                        path = output_dir / filename
                        figure.savefig(path, dpi=DPI, format=extension)
                        files[filename] = sa.file_metadata(path)
                finally:
                    figure.clear()
                print(f"{name}: PNG + PDF")
        _validate_input_snapshots(data.inputs)
        if sa.collect_git_metadata() != git or sa.sha256_file(script_path) != script_digest:
            raise RuntimeError("Visualization source provenance changed.")
        _require(sa.file_metadata(output_dir / "manifest.json") == manifest_metadata,
                 "Visualization manifest changed.")
        summary = {
            "status": "completed",
            "completed_at": datetime.now(UTC).isoformat(),
            "source_commit": data.inputs["official"]["commit"],
            "visualization_commit": git["commit"],
            "figure_count": len(FIGURES),
            "png_count": len(FIGURES),
            "pdf_count": len(FIGURES),
            "files": {"manifest.json": manifest_metadata, **files},
        }
        _publish_summary(output_dir, summary)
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
    parser.add_argument("--official-dir", type=Path, required=True)
    parser.add_argument("--statistical-dir", type=Path, required=True)
    parser.add_argument("--scalability-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    data = load_inputs(args.official_dir, args.statistical_dir, args.scalability_dir)
    summary = generate_figures(data, args.output_dir)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
