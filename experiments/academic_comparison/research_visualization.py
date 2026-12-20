"""R06.9: publication figures from official RQ1, RQ2 and R06 artifacts.

The renderer never trains models, runs simulations or reselects checkpoints.
All inferential plots use the saved paired estimates and confidence intervals.
"""

import argparse
import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import product
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter

DPI = 300
SCHEDULERS = ("FIFO", "SPT", "EDD", "PPO")
BASELINES = SCHEDULERS[:-1]
VARIANTS = ("full", "no_tardiness", "no_setup", "no_utilization")
SEEDS = (42, 43, 44)
JOBS = (50, 100)
WORKLOADS = ("low", "medium", "high")
DUE_LEVELS = ("tight", "nominal", "relaxed")
CONDITIONS = (
    "control", "outage", "uncertainty", "setup", "outage_uncertainty",
    "outage_setup", "uncertainty_setup", "combined", "unseen_job_mix",
)
METRICS = (
    "total_tardiness", "makespan", "mean_flow_time", "overall_machine_utilization",
    "machine_setup_time", "machine_idle_time", "machine_down_time", "setup_count",
    "job_tardiness_p90",
)
PRIMARY = ("total_tardiness", "makespan")
ABLATION_METRICS = (*PRIMARY, "machine_setup_time", "overall_machine_utilization")
COLORS = dict(zip(SCHEDULERS, ("#4477AA", "#228833", "#C29B22", "#AA3377"), strict=True))
COLORS.update(zip(VARIANTS, ("#AA3377", "#6699CC", "#CC6677", "#44AA99"), strict=True))
SEED_COLORS = dict(zip(SEEDS, ("#4477AA", "#CC6677", "#228833"), strict=True))
LABELS = {
    "total_tardiness": "Total tardiness",
    "makespan": "Makespan",
    "mean_flow_time": "Mean flow time",
    "machine_setup_time": "Total setup time",
    "machine_idle_time": "Total idle time",
    "overall_machine_utilization": "Productive utilization (%)",
    "full": "Full",
    "no_tardiness": "No tardiness",
    "no_setup": "No setup",
    "no_utilization": "No utilization",
    "control": "Control",
    "outage": "Outage",
    "uncertainty": "Uncertainty",
    "setup": "Setup",
    "outage_uncertainty": "Outage + unc.",
    "outage_setup": "Outage + setup",
    "uncertainty_setup": "Unc. + setup",
    "combined": "Combined",
    "unseen_job_mix": "Shifted job mix",
}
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
    "axes.axisbelow": True,
}
TABLE_COUNTS = {
    "rq1": {
        "raw_results": 1620, "scenario_results": 1080, "descriptive_statistics": 324,
        "paired_comparisons": 54, "stress_degradation": 288,
        "worst_cases": 27, "factorial_effects": 14,
    },
    "rq2": {
        "raw_results": 450, "scenario_results": 210, "descriptive_statistics": 63,
        "paired_comparisons": 12, "model_seed_statistics": 108, "model_seed_contrasts": 36,
    },
    "r06": {
        "raw_results": 3240, "scenario_results": 2160, "descriptive_statistics": 648,
        "paired_comparisons": 108, "model_seed_statistics": 486,
        "condition_contrasts": 576, "worst_cases": 54,
    },
}


@dataclass(frozen=True)
class Experiment:
    tables: dict
    manifest: dict
    summary: dict
    provenance: dict


@dataclass(frozen=True)
class TrainingRun:
    group: str
    model_seed: int
    curve: pd.DataFrame
    validation: pd.DataFrame
    best_timestep: int


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_official(directory: Path, table_counts):
    """Validate the complete source artifact inventory before reading any plots."""
    summary = read_json(directory / "summary.json")
    require(
        summary.get("status") == "completed" and summary.get("mode") == "official",
        f"Not a completed official experiment: {directory}",
    )
    for name in ("total", "scenario_results", "paired_comparisons"):
        table_name = "raw_results" if name == "total" else name
        require(summary["counts"][name] == table_counts[table_name], f"Incorrect count: {name}")
    expected = {"manifest.json", *(f"{name}.csv" for name in table_counts)}
    require(set(summary["files"]) == expected, "Source artifact inventory differs.")
    for name in expected:
        path = directory / name
        metadata = summary["files"][name]
        require(path.is_file(), f"Missing source artifact: {path}")
        require(path.stat().st_size == metadata["size_bytes"], f"Size mismatch: {path}")
        require(digest(path) == metadata["sha256"], f"Checksum mismatch: {path}")
    manifest = read_json(directory / "manifest.json")
    require(manifest["mode"] == "official", "Source manifest is not official.")
    require(manifest["git"]["working_tree_clean"], "Source working tree was not clean.")
    require(manifest["git"]["commit"] == summary["source_commit"], "Source commit mismatch.")
    require(manifest["deterministic"] is True, "Source inference was not deterministic.")
    tables = {}
    for name, count in table_counts.items():
        table = pd.read_csv(directory / f"{name}.csv", keep_default_na=False)
        require(len(table) == count, f"Unexpected record count: {name}")
        tables[name] = table
    return Experiment(tables, manifest, summary, {
        "directory": str(directory.resolve()),
        "source_commit": summary["source_commit"],
        "summary_sha256": digest(directory / "summary.json"),
        "files": summary["files"],
    })


def check_keys(frame, columns, expected):
    actual = list(frame[list(columns)].itertuples(index=False, name=None))
    require(
        len(actual) == len(set(actual)) and set(actual) == set(expected),
        f"Unexpected or duplicated keys: {columns}",
    )


def check_numeric(frame, columns):
    data = frame[list(columns)].to_numpy(dtype=float)
    require(np.isfinite(data).all(), f"Nonfinite numeric data: {columns}")


def check_intervals(frame, low, high):
    check_numeric(frame, (low, high))
    require((frame[low] <= frame[high]).all(), "Reversed confidence interval.")


def validate_tables(experiment, kind):
    """Verify plotted keys, official sample sizes, numeric values and CI bounds."""
    tables = experiment.tables
    descriptive = tables["descriptive_statistics"]
    pairs = tables["paired_comparisons"]
    scenario = tables["scenario_results"]
    if kind == "rq1":
        groups = ("condition", "scheduler")
        group_values = tuple(product(CONDITIONS, SCHEDULERS))
        check_keys(scenario, (*groups, "seed"), (
            (*group, seed) for group in group_values for seed in range(80_000, 80_030)
        ))
        pair_columns = ("condition", "baseline", "metric")
        pair_values = product(CONDITIONS, BASELINES, PRIMARY)
        check_keys(tables["worst_cases"], ("condition", "baseline"), product(CONDITIONS, BASELINES))
        check_numeric(tables["worst_cases"], ("ppo_minus_baseline",))
    elif kind == "rq2":
        groups = ("group",)
        group_values = tuple((group,) for group in (*BASELINES, *VARIANTS))
        check_keys(scenario, (*groups, "seed"), (
            (*group, seed) for group in group_values for seed in range(93_000, 93_030)
        ))
        pair_columns = ("variant", "metric")
        pair_values = product(VARIANTS[1:], ABLATION_METRICS)
        model_stats = tables["model_seed_statistics"]
        check_keys(model_stats, ("variant", "model_seed", "metric"), product(VARIANTS, SEEDS, METRICS))
        check_numeric(model_stats, ("mean",))
        require((model_stats["n"] == 30).all(), "Incorrect model-statistic N.")
    else:
        groups = ("job_count", "workload", "due_level", "scheduler")
        group_values = tuple(product(JOBS, WORKLOADS, DUE_LEVELS, SCHEDULERS))
        check_keys(scenario, (*groups, "seed"), (
            (*group, seed) for group in group_values
            for seed in range(103_000 if group[0] == 50 else 113_000, 103_030 if group[0] == 50 else 113_030)
        ))
        pair_columns = ("job_count", "workload", "due_level", "baseline", "metric")
        pair_values = product(JOBS, WORKLOADS, DUE_LEVELS, BASELINES, PRIMARY)
        check_intervals(descriptive, "ci95_mean_low", "ci95_mean_high")
        check_keys(tables["worst_cases"], (*groups[:-1], "baseline"), product(JOBS, WORKLOADS, DUE_LEVELS, BASELINES))
        check_numeric(tables["worst_cases"], ("ppo_minus_baseline",))
    check_keys(descriptive, (*groups, "metric"), (
        (*group, metric) for group in group_values for metric in METRICS
    ))
    check_keys(pairs, pair_columns, pair_values)
    check_numeric(scenario, METRICS)
    check_numeric(descriptive, ("mean", "std"))
    require((descriptive["std"] >= 0).all(), "Invalid descriptive standard deviation.")
    require((descriptive["n"] == 30).all(), "Descriptive N must be 30.")
    check_intervals(pairs, "ci95_low", "ci95_high")
    effect = "removed_minus_full" if kind == "rq2" else "ppo_minus_baseline"
    check_numeric(pairs, (effect, "p_value", "p_adjusted_holm"))
    require((pairs["paired_seeds"] == 30).all(), "Paired N must be 30.")
    require(
        (pairs["p_value"] >= 0).all()
        and (pairs["p_adjusted_holm"] >= pairs["p_value"]).all()
        and (pairs["p_adjusted_holm"] <= 1).all(),
        "Invalid adjusted p-values.",
    )


def load_training(directory, experiment, kind):
    """Tie curves to the exact validation-selected checkpoints in the evaluation."""
    groups = VARIANTS if kind == "rq2" else JOBS
    group_key = "variant" if kind == "rq2" else "job_count"
    inventory = {
        (item[group_key], item["model_seed"]): item
        for item in experiment.manifest["models"]
    }
    require(
        len(experiment.manifest["models"]) == len(inventory) == len(groups) * len(SEEDS)
        and set(inventory) == set(product(groups, SEEDS)),
        "Incorrect frozen model inventory.",
    )
    runs, provenance = [], []
    for group, seed in product(groups, SEEDS):
        label = str(group) if kind == "rq2" else f"{group}x5"
        model_dir = directory / f"{label}_seed{seed}"
        item = inventory[group, seed]
        protocol_path = model_dir / "protocol.json"
        require(digest(protocol_path) == item["protocol_sha256"], "Training protocol checksum mismatch.")
        protocol = read_json(protocol_path)
        require(
            protocol["status"] == "completed" and protocol["mode"] == "official"
            and protocol["model_seed"] == seed and protocol[group_key] == group
            and protocol["git"]["working_tree_clean"]
            and protocol["git"]["commit"] == experiment.summary["training_commit"]
            and protocol["trained_timesteps"] == 50176
            and protocol["best_timestep"] == item["best_timestep"]
            and protocol["checkpoint_sha256"] == item["checkpoint_sha256"],
            "Frozen training protocol differs from evaluation.",
        )
        expected_files = {
            "training_plan.json", "best_model.zip", "validation.jsonl",
            "training_episodes.jsonl", "training_rewards.csv",
        }
        require(set(protocol["files"]) == expected_files, "Training artifact inventory differs.")
        for name, sha in protocol["files"].items():
            require(digest(model_dir / name) == sha, f"Training artifact checksum mismatch: {name}")
        require(
            protocol["files"]["best_model.zip"] == item["checkpoint_sha256"],
            "Frozen checkpoint hash mismatch.",
        )
        curve = pd.read_csv(model_dir / "training_rewards.csv")
        check_numeric(curve, ("episode", "timestep", "episode_return"))
        require(
            len(curve) == protocol["completed_training_episodes"]
            and curve["episode"].tolist() == list(range(1, len(curve) + 1))
            and curve["timestep"].is_monotonic_increasing
            and not curve["timestep"].duplicated().any()
            and curve["timestep"].between(1, 50176).all(),
            "Invalid training episode curve.",
        )
        history = [
            json.loads(line) for line in (model_dir / "validation.jsonl").read_text(
                encoding="utf-8",
            ).splitlines() if line.strip()
        ]
        validation = pd.DataFrame(history)
        check_numeric(validation, ("timestep", "mean_total_tardiness", "mean_makespan"))
        require(
            validation["timestep"].tolist() == [*range(4096, 50176, 4096), 50176],
            "Incorrect validation evaluation timeline.",
        )
        selected = validation.sort_values(
            ["mean_total_tardiness", "mean_makespan", "timestep"],
        ).iloc[0]
        require(int(selected["timestep"]) == protocol["best_timestep"], "Wrong selected checkpoint.")
        runs.append(TrainingRun(label, seed, curve, validation, protocol["best_timestep"]))
        provenance.append({
            "directory": str(model_dir.resolve()), "group": label, "model_seed": seed,
            "protocol_sha256": item["protocol_sha256"], "files": protocol["files"],
            "best_timestep": protocol["best_timestep"],
        })
    return runs, provenance


def new_figure(rows, cols, width, height):
    fig = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(rows, cols, squeeze=False)
    return fig, axes


def legend(fig, groups, colors, labels=None):
    handles = [
        Line2D([0], [0], color=colors[group], marker="o", lw=2,
               label=str(group) if labels is None else labels.get(group, str(group)))
        for group in groups
    ]
    fig.legend(handles=handles, loc="outside upper center", ncols=len(groups), frameon=False)


def get_rows(frame, **filters):
    mask = np.ones(len(frame), dtype=bool)
    for name, value in filters.items():
        mask &= frame[name].eq(value).to_numpy()
    return frame.loc[mask]


def ordered(frame, key, order):
    return frame.set_index(key).loc[list(order)]


def format_axis(ax, *, x=False):
    axis = ax.xaxis if x else ax.yaxis
    limits = ax.get_xlim() if x else ax.get_ylim()
    template = "{x:,.2f}" if abs(limits[1] - limits[0]) < 10 else "{x:,.0f}"
    axis.set_major_formatter(StrMethodFormatter(template))
    ax.grid(axis="x" if x else "y", alpha=0.18)


def rq1_performance(exp):
    fig, axes = new_figure(1, 2, 13.8, 6)
    desc = exp.tables["descriptive_statistics"]
    y = np.arange(len(CONDITIONS))
    for ax, metric in zip(axes.flat, PRIMARY, strict=True):
        for i, method in enumerate(SCHEDULERS):
            data = ordered(get_rows(desc, metric=metric, scheduler=method), "condition", CONDITIONS)
            ax.errorbar(
                data["mean"], y + (i - 1.5) * 0.18, xerr=data["std"],
                fmt="o", color=COLORS[method], ms=4, capsize=2, lw=1,
            )
        ax.set_yticks(y, [LABELS[c] for c in CONDITIONS])
        ax.invert_yaxis()
        ax.set_xlabel(LABELS[metric] + " (time units)")
        ax.set_xlim(left=0)
        format_axis(ax, x=True)
    legend(fig, SCHEDULERS, COLORS)
    return fig


def forest(ax, data, order, key, groups, group_key, effect, labels):
    y = np.arange(len(order))
    for i, group in enumerate(groups):
        subset = ordered(get_rows(data, **{group_key: group}), key, order)
        pos = y + (i - (len(groups) - 1) / 2) * 0.20
        ax.hlines(pos, subset["ci95_low"], subset["ci95_high"], color=COLORS[group], lw=1.2)
        ax.scatter(subset[effect], pos, color=COLORS[group], s=18, zorder=3)
    ax.axvline(0, color="#666666", lw=1, ls="--")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    format_axis(ax, x=True)


def rq1_effects(exp):
    fig, axes = new_figure(1, 2, 13.8, 6.2)
    pairs = exp.tables["paired_comparisons"]
    for ax, metric in zip(axes.flat, PRIMARY, strict=True):
        forest(
            ax, get_rows(pairs, metric=metric), CONDITIONS, "condition", BASELINES,
            "baseline", "ppo_minus_baseline", [LABELS[c] for c in CONDITIONS],
        )
        ax.set_xlabel(f"PPO minus baseline: {LABELS[metric]}")
    legend(fig, BASELINES, COLORS)
    return fig


def annotate_heatmap(ax, matrix, *, cmap="viridis", vmin=None, vmax=None, decimals=0):
    values = np.asarray(matrix, dtype=float)
    image = ax.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    for (row, col), value in np.ndenumerate(values):
        rgba = image.cmap(image.norm(value))
        luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
        ax.text(col, row, f"{value:,.{decimals}f}", ha="center", va="center",
                color="#17202A" if luminance > 0.54 else "white", fontsize=8.5)
    ax.tick_params(length=0)
    return image


def rq1_worst(exp):
    fig, axes = new_figure(1, 1, 6.2, 5.6)
    ax = axes[0, 0]
    data = exp.tables["worst_cases"].pivot(
        index="condition", columns="baseline", values="ppo_minus_baseline",
    ).loc[list(CONDITIONS), list(BASELINES)]
    bound = max(float(np.abs(data.to_numpy()).max()), 1.0)
    image = annotate_heatmap(ax, data, cmap="RdBu_r", vmin=-bound, vmax=bound, decimals=1)
    ax.set_xticks(range(3), BASELINES)
    ax.set_yticks(range(9), [LABELS[c] for c in CONDITIONS])
    fig.colorbar(image, ax=ax, label="Largest paired tardiness gap (PPO − baseline)")
    return fig


def rq2_performance(exp):
    fig, axes = new_figure(2, 2, 11.5, 7.2)
    desc = exp.tables["descriptive_statistics"]
    groups = (*BASELINES, *VARIANTS)
    for ax, metric in zip(axes.flat, ABLATION_METRICS, strict=True):
        data = ordered(get_rows(desc, metric=metric), "group", groups)
        ax.bar(range(len(groups)), data["mean"], yerr=data["std"],
               color=[COLORS[g] for g in groups], capsize=2, error_kw={"lw": 0.8})
        ax.set_xticks(range(len(groups)), [LABELS.get(g, g) for g in groups], rotation=28, ha="right")
        ax.set_title(LABELS[metric])
        ax.set_ylim(bottom=0)
        format_axis(ax)
    return fig


def rq2_effects(exp):
    fig, axes = new_figure(2, 2, 10.6, 6.3)
    pairs = exp.tables["paired_comparisons"]
    for ax, metric in zip(axes.flat, ABLATION_METRICS, strict=True):
        data = ordered(get_rows(pairs, metric=metric), "variant", VARIANTS[1:])
        for i, group in enumerate(VARIANTS[1:]):
            row = data.loc[group]
            ax.hlines(i, row["ci95_low"], row["ci95_high"], color=COLORS[group], lw=1.5)
            ax.scatter(row["removed_minus_full"], i, color=COLORS[group], s=25, zorder=3)
        ax.axvline(0, color="#666666", lw=1, ls="--")
        ax.set_yticks(range(3), [
            f"{LABELS[g]} (p={data.loc[g, 'p_adjusted_holm']:.3g})" for g in VARIANTS[1:]
        ])
        ax.invert_yaxis()
        ax.set_title(LABELS[metric])
        ax.set_xlabel("Removed − full" + (" (percentage points)" if metric.endswith("utilization") else ""))
        ax.grid(axis="x", alpha=0.18)
    return fig


def rq2_seed_means(exp):
    fig, axes = new_figure(2, 2, 10.3, 6.8)
    data = exp.tables["model_seed_statistics"]
    x = np.arange(len(VARIANTS))
    for ax, metric in zip(axes.flat, ABLATION_METRICS, strict=True):
        for i, seed in enumerate(SEEDS):
            values = ordered(get_rows(data, model_seed=seed, metric=metric), "variant", VARIANTS)
            ax.scatter(x + (i - 1) * 0.14, values["mean"], color=SEED_COLORS[seed], s=28)
        ax.set_xticks(x, [LABELS[g] for g in VARIANTS], rotation=22, ha="right")
        ax.set_title(LABELS[metric])
        format_axis(ax)
    legend(fig, SEEDS, SEED_COLORS)
    return fig


def training_returns(runs, kind):
    groups = VARIANTS if kind == "rq2" else ("50x5", "100x5")
    rows = 2 if kind == "rq2" else 1
    fig, axes = new_figure(rows, 2, 11.2, 6.8 if rows == 2 else 3.9)
    for ax, group in zip(axes.flat, groups, strict=True):
        for run in runs:
            if run.group == group:
                rolling = run.curve["episode_return"].rolling(25, min_periods=1).mean()
                ax.plot(run.curve["timestep"], rolling, color=SEED_COLORS[run.model_seed], lw=1.05)
        ax.set_title(LABELS.get(group, group))
        ax.set_xlabel("Training timestep")
        ax.set_ylabel("Episode return (25-episode mean)")
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.grid(alpha=0.18)
    legend(fig, SEEDS, SEED_COLORS)
    return fig


def validation_curves(runs, kind):
    groups = VARIANTS if kind == "rq2" else ("50x5", "100x5")
    # For RQ2, show total tardiness selection in four panels. R06 shows both objectives.
    fig, axes = new_figure(2, 2, 11.2, 6.8)
    panels = [(group, "total_tardiness") for group in groups] if kind == "rq2" else list(product(groups, PRIMARY))
    for ax, (group, metric) in zip(axes.flat, panels, strict=True):
        for run in runs:
            if run.group != group:
                continue
            data = run.validation
            color = SEED_COLORS[run.model_seed]
            ax.plot(data["timestep"], data[f"mean_{metric}"], marker=".", color=color, lw=1.2)
            selected = data.loc[data["timestep"] == run.best_timestep].iloc[0]
            ax.scatter(selected["timestep"], selected[f"mean_{metric}"], facecolor="white",
                       edgecolor=color, s=55, linewidth=1.5, zorder=4)
        ax.set_title(f"{LABELS.get(group, group)} — {LABELS[metric]}")
        ax.set_xlabel("Training timestep")
        ax.set_ylabel("Validation mean")
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        format_axis(ax)
    legend(fig, SEEDS, SEED_COLORS)
    return fig


def scaled_heatmap(exp, metric):
    fig, axes = new_figure(2, 4, 13.5, 6.3)
    desc = get_rows(exp.tables["descriptive_statistics"], metric=metric)
    for i, jobs in enumerate(JOBS):
        data = get_rows(desc, job_count=jobs)
        vmin, vmax = float(data["mean"].min()), float(data["mean"].max())
        if vmin == vmax:
            vmax += 1
        for j, scheduler in enumerate(SCHEDULERS):
            ax = axes[i, j]
            matrix = get_rows(data, scheduler=scheduler).pivot(
                index="workload", columns="due_level", values="mean",
            ).loc[list(WORKLOADS), list(DUE_LEVELS)]
            image = annotate_heatmap(ax, matrix, vmin=vmin, vmax=vmax)
            ax.set_title(f"{jobs}×5 · {scheduler}")
            ax.set_xticks(range(3), ["Tight", "Nominal", "Relaxed"], rotation=18)
            ax.set_yticks(range(3), ["Low", "Medium", "High"] if j == 0 else [""] * 3)
            if j == 0:
                ax.set_ylabel("Arrival pressure")
        fig.colorbar(image, ax=list(axes[i]), label=LABELS[metric], shrink=0.93)
    return fig


def scaled_effects(exp):
    fig, axes = new_figure(2, 2, 13.8, 10)
    pairs = exp.tables["paired_comparisons"].copy()
    pairs["condition"] = pairs["workload"] + "/" + pairs["due_level"]
    order = [f"{workload}/{due}" for workload, due in product(WORKLOADS, DUE_LEVELS)]
    for ax, (jobs, metric) in zip(axes.flat, product(JOBS, PRIMARY), strict=True):
        forest(
            ax, get_rows(pairs, job_count=jobs, metric=metric), order,
            "condition", BASELINES, "baseline", "ppo_minus_baseline", order,
        )
        ax.set_title(f"{jobs}×5 — {LABELS[metric]}")
        ax.set_xlabel("PPO − baseline")
    legend(fig, BASELINES, COLORS)
    return fig


def scaled_kpis(exp):
    fig, axes = new_figure(2, 3, 12.3, 6.8)
    desc = exp.tables["descriptive_statistics"]
    metrics = ("machine_setup_time", "machine_idle_time", "overall_machine_utilization")
    for ax, (jobs, metric) in zip(axes.flat, product(JOBS, metrics), strict=True):
        data = ordered(get_rows(
            desc, job_count=jobs, workload="medium", due_level="nominal", metric=metric,
        ), "scheduler", SCHEDULERS)
        x = np.arange(4)
        ax.bar(x, data["mean"], color=[COLORS[g] for g in SCHEDULERS], alpha=0.86)
        ax.vlines(x, data["ci95_mean_low"], data["ci95_mean_high"], color="#222222", lw=1.4)
        ax.set_xticks(x, SCHEDULERS)
        ax.set_title(f"{jobs}×5 — {LABELS[metric]}")
        ax.set_ylim(bottom=0)
        if metric.endswith("utilization"):
            ax.set_ylim(top=100)
        format_axis(ax)
    return fig


def scaled_worst(exp):
    fig, axes = new_figure(1, 2, 11.5, 5.5)
    data = exp.tables["worst_cases"].copy()
    data["condition"] = data["workload"] + "/" + data["due_level"]
    order = [f"{workload}/{due}" for workload, due in product(WORKLOADS, DUE_LEVELS)]
    for ax, jobs in zip(axes.flat, JOBS, strict=True):
        matrix = get_rows(data, job_count=jobs).pivot(
            index="condition", columns="baseline", values="ppo_minus_baseline",
        ).loc[order, list(BASELINES)]
        bound = max(float(np.abs(matrix.to_numpy()).max()), 1.0)
        image = annotate_heatmap(ax, matrix, cmap="RdBu_r", vmin=-bound, vmax=bound)
        ax.set_title(f"{jobs}×5")
        ax.set_xticks(range(3), BASELINES)
        ax.set_yticks(range(9), order)
        fig.colorbar(image, ax=ax, label="Max tardiness gap (PPO − baseline)")
    return fig


def figure_plan(rq1, rq2, r06, rq2_runs, r06_runs):
    """Yield figures lazily to keep rendering memory bounded."""
    yield "rq1_performance", "RQ1 dynamic condition performance. Points: means; bars: ±1 sample SD over 30 paired scenarios.", rq1_performance(rq1)
    yield "rq1_paired_effects", "RQ1 PPO minus each baseline; paired mean difference and unadjusted percentile 95% CI. Negative favors PPO.", rq1_effects(rq1)
    yield "rq1_worst_cases", "RQ1 largest observed paired tardiness gap per condition and baseline (not a failure probability).", rq1_worst(rq1)
    yield "rq2_performance", "RQ2 baseline context and four PPO reward variants. Mean ±1 sample SD over 30 paired scenarios.", rq2_performance(rq2)
    yield "rq2_ablation_effects", "RQ2 removed-component minus full reward; paired mean and unadjusted 95% CI; labels show Holm-adjusted p. Positive utilization favors removed.", rq2_effects(rq2)
    yield "rq2_model_seed_means", "RQ2 individual trained models: each point averages 30 held-out scenarios; three training seeds, not 90 independent models.", rq2_seed_means(rq2)
    yield "rq2_training_returns", "RQ2 25-episode rolling mean training returns; separate panels because reward definitions differ. Do not compare return magnitudes between variants.", training_returns(rq2_runs, "rq2")
    yield "rq2_validation_curves", "RQ2 validation mean total tardiness over training; open circles mark the validation-selected checkpoint, not test selection.", validation_curves(rq2_runs, "rq2")
    yield "r06_tardiness_factorial", "R06 total tardiness means for the full 3×3 design. One common color scale within each factory size; 30 scenarios per cell.", scaled_heatmap(r06, "total_tardiness")
    yield "r06_makespan_factorial", "R06 makespan means for the full 3×3 design. One common color scale within each factory size; 30 scenarios per cell.", scaled_heatmap(r06, "makespan")
    yield "r06_paired_effects", "R06 PPO minus baseline paired mean difference and unadjusted percentile 95% CI. Holm inference is in the source table.", scaled_effects(r06)
    yield "r06_supporting_kpis", "R06 medium/nominal condition: mean setup, idle and productive utilization with unadjusted bootstrap 95% CIs.", scaled_kpis(r06)
    yield "r06_worst_cases", "R06 maximum observed paired tardiness gap by size, workload, due factor and comparison. Separate color limits per size.", scaled_worst(r06)
    yield "r06_training_returns", "R06 25-episode rolling mean returns for independently trained size-specific PPO policies; objectives are size-normalized.", training_returns(r06_runs, "r06")
    yield "r06_validation_curves", "R06 validation mean tardiness and makespan; open circles mark the checkpoint selected by tardiness, then makespan, then timestep.", validation_curves(r06_runs, "r06")


def generate(rq1_dir, rq2_dir, r06_dir, rq2_training_dir, r06_training_dir, output_dir):
    """Validate all inputs, then save 15 figures as PNG and PDF plus a hash index."""
    from experiments.academic_comparison.protocol import (
        PROJECT_ROOT,
        collect_git_metadata,
    )

    experiments = {}
    for kind, directory in (("rq1", rq1_dir), ("rq2", rq2_dir), ("r06", r06_dir)):
        experiment = read_official(directory, TABLE_COUNTS[kind])
        validate_tables(experiment, kind)
        experiments[kind] = experiment
    rq2_runs, rq2_source = load_training(rq2_training_dir, experiments["rq2"], "rq2")
    r06_runs, r06_source = load_training(r06_training_dir, experiments["r06"], "r06")
    git = collect_git_metadata(PROJECT_ROOT)
    output_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "created_at": datetime.now(UTC).isoformat(), "source_commit": git["commit"],
        "working_tree_clean": git["working_tree_clean"], "matplotlib": matplotlib.__version__,
        "dpi": DPI, "sources": {name: exp.provenance for name, exp in experiments.items()},
        "training_sources": {"rq2": rq2_source, "r06": r06_source},
        "inference": "Existing paired estimates; unadjusted intervals; no new hypothesis tests.",
    }
    write_json(output_dir / "manifest.json", manifest)
    index = []
    with matplotlib.rc_context(STYLE):
        for name, caption, fig in figure_plan(
            experiments["rq1"], experiments["rq2"], experiments["r06"], rq2_runs, r06_runs,
        ):
            try:
                for extension in ("png", "pdf"):
                    fig.savefig(output_dir / f"{name}.{extension}", dpi=DPI)
                index.append({
                    "figure": name, "caption": caption,
                    "png": f"{name}.png", "pdf": f"{name}.pdf",
                })
                print(f"[{len(index):02d}/15] {name}: PNG + PDF", flush=True)
            finally:
                fig.clear()
    pd.DataFrame(index).to_csv(output_dir / "figure_index.csv", index=False)
    names = ["manifest.json", "figure_index.csv", *(
        record[extension] for record in index for extension in ("png", "pdf")
    )]
    require(len(index) == 15, "Unexpected figure count.")
    summary = {
        "status": "completed", "figures": len(index), "png": len(index), "pdf": len(index),
        "source_commit": git["commit"],
        "files": {
            name: {"sha256": digest(output_dir / name), "size_bytes": (output_dir / name).stat().st_size}
            for name in names
        },
    }
    temporary = output_dir / ".summary.tmp"
    write_json(temporary, summary)
    temporary.replace(output_dir / "summary.json")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rq1-dir", "rq2-dir", "r06-dir", "rq2-training-dir", "r06-training-dir", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    summary = generate(
        args.rq1_dir, args.rq2_dir, args.r06_dir, args.rq2_training_dir,
        args.r06_training_dir, args.output_dir,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
