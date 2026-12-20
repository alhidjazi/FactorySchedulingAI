"""Source-integrity, paired design and publication figure regression tests."""

import json
from itertools import product
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

from experiments.academic_comparison import research_visualization as rv


def make_experiment(kind):
    if kind == "rq1":
        keys = ("condition", "scheduler")
        groups = list(product(rv.CONDITIONS, rv.SCHEDULERS))
    elif kind == "rq2":
        keys = ("group",)
        groups = [(group,) for group in (*rv.BASELINES, *rv.VARIANTS)]
    else:
        keys = ("job_count", "workload", "due_level", "scheduler")
        groups = list(product(rv.JOBS, rv.WORKLOADS, rv.DUE_LEVELS, rv.SCHEDULERS))
    scenario, descriptive = [], []
    for index, group in enumerate(groups):
        fields = dict(zip(keys, group, strict=True))
        start = {"rq1": 80000, "rq2": 93000, "r06": 103000}[kind]
        if kind == "r06" and group[0] == 100:
            start = 113000
        for seed in range(start, start + 30):
            scenario.append({
                **fields, "seed": seed,
                **{metric: float(40 + index + (seed - start) / 100)
                   for metric in rv.METRICS},
            })
        for metric in rv.METRICS:
            mean = float(40 + index + 0.145)
            if metric == "overall_machine_utilization":
                mean = 65.0 + index / 10
            descriptive.append({
                **fields, "metric": metric, "n": 30, "mean": mean, "std": 1.0,
                "ci95_mean_low": mean - 0.4, "ci95_mean_high": mean + 0.4,
            })
    if kind == "rq1":
        pair_fields = ("condition", "baseline", "metric")
        pair_keys = product(rv.CONDITIONS, rv.BASELINES, rv.PRIMARY)
    elif kind == "rq2":
        pair_fields = ("variant", "metric")
        pair_keys = product(rv.VARIANTS[1:], rv.ABLATION_METRICS)
    else:
        pair_fields = ("job_count", "workload", "due_level", "baseline", "metric")
        pair_keys = product(rv.JOBS, rv.WORKLOADS, rv.DUE_LEVELS, rv.BASELINES, rv.PRIMARY)
    pairs = [{
        **dict(zip(pair_fields, key, strict=True)), "paired_seeds": 30,
        "ppo_minus_baseline": 20.0, "removed_minus_full": -0.5,
        "ci95_low": -2.0, "ci95_high": 25.0, "p_value": 0.01, "p_adjusted_holm": 0.05,
    } for key in pair_keys]
    tables = {
        "scenario_results": pd.DataFrame(scenario),
        "descriptive_statistics": pd.DataFrame(descriptive),
        "paired_comparisons": pd.DataFrame(pairs),
    }
    if kind == "rq2":
        tables["model_seed_statistics"] = pd.DataFrame([
            {"variant": variant, "model_seed": seed, "metric": metric, "mean": 30.0 + seed / 10, "n": 30}
            for variant, seed, metric in product(rv.VARIANTS, rv.SEEDS, rv.METRICS)
        ])
    else:
        tables["worst_cases"] = tables["paired_comparisons"].loc[
            tables["paired_comparisons"]["metric"] == "total_tardiness",
            [*pair_fields[:-1], "ppo_minus_baseline"],
        ].copy()
    return rv.Experiment(tables, {}, {}, {})


def make_runs(kind):
    groups = rv.VARIANTS if kind == "rq2" else ("50x5", "100x5")
    timeline = [*range(4096, 50176, 4096), 50176]
    return [
        rv.TrainingRun(
            group, seed,
            pd.DataFrame({"timestep": range(300, 50100, 300), "episode_return": np.linspace(-3, -2, 166)}),
            pd.DataFrame({
                "timestep": timeline, "mean_total_tardiness": np.linspace(50, 40, 13),
                "mean_makespan": np.linspace(30, 25, 13),
            }),
            50176,
        )
        for group, seed in product(groups, rv.SEEDS)
    ]


@pytest.mark.parametrize("kind", ("rq1", "rq2", "r06"))
def test_official_table_design(kind):
    rv.validate_tables(make_experiment(kind), kind)


def test_duplicate_scenario_rejected():
    exp = make_experiment("r06")
    frame = exp.tables["scenario_results"]
    frame.iloc[0] = frame.iloc[1]
    with pytest.raises(ValueError, match="duplicated keys"):
        rv.validate_tables(exp, "r06")


def test_nonfinite_metric_rejected():
    exp = make_experiment("rq1")
    exp.tables["scenario_results"].loc[0, "makespan"] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        rv.validate_tables(exp, "rq1")


def test_reversed_ci_rejected():
    exp = make_experiment("rq2")
    exp.tables["paired_comparisons"].loc[0, "ci95_low"] = 900
    with pytest.raises(ValueError, match="Reversed"):
        rv.validate_tables(exp, "rq2")


def test_invalid_adjustment_rejected():
    exp = make_experiment("r06")
    exp.tables["paired_comparisons"].loc[0, "p_adjusted_holm"] = 0.0
    with pytest.raises(ValueError, match="adjusted p-values"):
        rv.validate_tables(exp, "r06")


def test_model_seed_count_rejected():
    exp = make_experiment("rq2")
    exp.tables["model_seed_statistics"].loc[0, "n"] = 90
    with pytest.raises(ValueError, match="model-statistic"):
        rv.validate_tables(exp, "rq2")


def write_source(directory: Path, kind="rq1"):
    directory.mkdir()
    exp = make_experiment(kind)
    counts = rv.TABLE_COUNTS[kind]
    for name, count in counts.items():
        table = exp.tables.get(name, pd.DataFrame({"fixture": range(count)}))
        assert len(table) == count
        table.to_csv(directory / f"{name}.csv", index=False)
    rv.write_json(directory / "manifest.json", {
        "mode": "official", "git": {"commit": "a" * 40, "working_tree_clean": True},
        "deterministic": True,
    })
    files = {
        path.name: {"sha256": rv.digest(path), "size_bytes": path.stat().st_size}
        for path in directory.iterdir()
    }
    rv.write_json(directory / "summary.json", {
        "status": "completed", "mode": "official",
        "source_commit": "a" * 40,
        "counts": {
            "total": counts["raw_results"], "scenario_results": counts["scenario_results"],
            "paired_comparisons": counts["paired_comparisons"],
        },
        "files": files,
    })
    return directory


@pytest.mark.parametrize("kind", ("rq1", "rq2", "r06"))
def test_verified_source(tmp_path, kind):
    directory = write_source(tmp_path / kind, kind)
    exp = rv.read_official(directory, rv.TABLE_COUNTS[kind])
    rv.validate_tables(exp, kind)


def test_changed_artifact_rejected(tmp_path):
    directory = write_source(tmp_path / "rq1")
    path = directory / "raw_results.csv"
    data = path.read_bytes()
    path.write_bytes(data.replace(b"fixture", b"changed", 1))
    with pytest.raises(ValueError, match="Checksum mismatch"):
        rv.read_official(directory, rv.TABLE_COUNTS["rq1"])


def test_smoke_source_rejected(tmp_path):
    directory = write_source(tmp_path / "rq1")
    path = directory / "summary.json"
    summary = rv.read_json(path)
    summary["mode"] = "smoke"
    rv.write_json(path, summary)
    with pytest.raises(ValueError, match="official experiment"):
        rv.read_official(directory, rv.TABLE_COUNTS["rq1"])


def write_training(directory, kind):
    directory.mkdir()
    exp = make_experiment(kind)
    inventory = []
    for run in make_runs(kind):
        model_dir = directory / f"{run.group}_seed{run.model_seed}"
        model_dir.mkdir()
        group = run.group if kind == "rq2" else int(run.group.split("x")[0])
        group_key = "variant" if kind == "rq2" else "job_count"
        model_key = {group_key: group, "model_seed": run.model_seed}
        run.curve.assign(episode=range(1, len(run.curve) + 1)).to_csv(
            model_dir / "training_rewards.csv", index=False,
        )
        (model_dir / "validation.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in run.validation.to_dict("records")), encoding="utf-8",
        )
        (model_dir / "training_plan.json").write_text("{}\n", encoding="utf-8")
        (model_dir / "training_episodes.jsonl").write_text("{}\n", encoding="utf-8")
        (model_dir / "best_model.zip").write_bytes(b"synthetic checkpoint")
        files = {path.name: rv.digest(path) for path in model_dir.iterdir()}
        rv.write_json(model_dir / "protocol.json", {
            **model_key, "status": "completed", "mode": "official",
            "git": {"commit": "b" * 40, "working_tree_clean": True},
            "trained_timesteps": 50176, "best_timestep": run.best_timestep,
            "checkpoint_sha256": files["best_model.zip"], "files": files,
            "completed_training_episodes": len(run.curve),
        })
        inventory.append({
            **model_key, "protocol_sha256": rv.digest(model_dir / "protocol.json"),
            "best_timestep": run.best_timestep,
            "checkpoint_sha256": files["best_model.zip"],
        })
    exp.manifest["models"] = inventory
    exp.summary["training_commit"] = "b" * 40
    return exp


@pytest.mark.parametrize(("kind", "count"), (("rq2", 12), ("r06", 6)))
def test_frozen_training_curves(tmp_path, kind, count):
    directory = tmp_path / kind
    exp = write_training(directory, kind)
    runs, provenance = rv.load_training(directory, exp, kind)
    assert len(runs) == len(provenance) == count


def test_modified_training_curve_rejected(tmp_path):
    directory = tmp_path / "r06"
    exp = write_training(directory, "r06")
    path = directory / "50x5_seed42" / "training_rewards.csv"
    path.write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Training artifact checksum"):
        rv.load_training(directory, exp, "r06")


def test_all_figures_render_png_and_pdf(tmp_path):
    names = set()
    with matplotlib.rc_context(rv.STYLE):
        for name, caption, fig in rv.figure_plan(
            make_experiment("rq1"), make_experiment("rq2"), make_experiment("r06"),
            make_runs("rq2"), make_runs("r06"),
        ):
            assert name not in names
            assert caption
            names.add(name)
            try:
                png = tmp_path / f"{name}.png"
                pdf = tmp_path / f"{name}.pdf"
                fig.savefig(png, dpi=80)
                fig.savefig(pdf, dpi=80)
                assert png.read_bytes().startswith(b"\x89PNG")
                assert pdf.read_bytes().startswith(b"%PDF")
            finally:
                fig.clear()
    assert len(names) == 15
