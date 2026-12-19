"""C10.8 regression tests using synthetic artifacts, not research results."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from test_academic_statistical_analysis import make_source, refresh_hash, write_json

from experiments.academic_comparison import statistical_analysis as sa
from experiments.academic_comparison import visualization as vis

GIT = {"commit": "b" * 40, "working_tree_clean": True}


def make_scalability(directory: Path) -> None:
    directory.mkdir()
    raw = pd.DataFrame([
        {
            "job_count": jobs,
            "scheduler": scheduler,
            "seed": seed,
            "decision_count": jobs * 3,
            "simulation_wall_ns": jobs * jobs * 800 + (seed % 31) * 1000 + index * 10000,
            "rss_delta_mib": jobs * 0.004 + (seed % 5) * 0.001,
            "rss_after_mib": 24 + jobs * 0.004 + (seed % 5) * 0.001,
        }
        for jobs in vis.JOBS
        for index, scheduler in enumerate(vis.BASELINES)
        for seed in vis.SCALE_SEEDS
    ])
    rows = []
    for (jobs, scheduler), group in raw.groupby(["job_count", "scheduler"]):
        rows.append({
            "job_count": jobs,
            "scheduler": scheduler,
            "scenario_count": len(group),
            "simulation_wall_ms_mean": group["simulation_wall_ns"].mean() / 1e6,
            "simulation_wall_ns_std": group["simulation_wall_ns"].std(ddof=1),
            "simulation_ns_per_decision_mean": (
                group["simulation_wall_ns"] / group["decision_count"]
            ).mean(),
            "rss_delta_mib_mean": group["rss_delta_mib"].mean(),
            "rss_delta_mib_std": group["rss_delta_mib"].std(ddof=1),
            "rss_after_mib_mean": group["rss_after_mib"].mean(),
            "rss_after_mib_std": group["rss_after_mib"].std(ddof=1),
        })
    raw.to_csv(directory / "scalability_runs.csv", index=False)
    pd.DataFrame(rows).to_csv(directory / "scalability_summary.csv", index=False)
    write_json(directory / "manifest.json", {
        "git": {"commit": "c" * 40, "working_tree_clean": True},
        "seeds": list(vis.SCALE_SEEDS),
    })
    write_json(directory / "summary.json", {
        "status": "completed",
        "mode": "full",
        "source_commit": "c" * 40,
        "counts": {"runs": 270, "groups": 9, "scenario_seeds_per_size": 30},
        "files": {
            name: sa.file_metadata(directory / name) for name in vis.SCALE_ARTIFACTS
        },
    })


class TestAcademicVisualization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        cls.official = cls.root / "official"
        cls.statistical = cls.root / "statistical"
        cls.scalability = cls.root / "scalability"
        make_source(cls.official)
        with patch.object(sa, "collect_git_metadata", return_value=GIT):
            sa.execute_analysis(cls.official, cls.statistical)
        make_scalability(cls.scalability)
        cls.data = vis.load_inputs(cls.official, cls.statistical, cls.scalability)

    def copied(self, source: Path) -> Path:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return Path(shutil.copytree(source, Path(directory.name) / "copied"))

    def output(self) -> Path:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return Path(directory.name) / "figures"

    def test_load_complete_inputs(self):
        self.assertEqual(len(self.data.official.scenario_results), 120)
        self.assertEqual(len(self.data.official.raw_results), 180)
        self.assertEqual(len(self.data.official.ppo_variability), 30)
        self.assertEqual(len(self.data.scale), 9)
        self.assertEqual(set(self.data.statistical), set(sa.RESULT_COUNTS))
        self.assertEqual(set(self.data.inputs), {"official", "statistical", "scalability"})

    def test_hash_mismatch_rejected(self):
        copied = self.copied(self.statistical)
        with (copied / "mean_ranks.csv").open("a", encoding="utf-8") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ValueError, "hash or size mismatch"):
            vis.load_inputs(self.official, copied, self.scalability)

    def test_wrong_statistical_source_rejected(self):
        copied = self.copied(self.statistical)
        path = copied / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["source_commit"] = "d" * 40
        write_json(path, manifest)
        refresh_hash(copied, path.name)
        with self.assertRaisesRegex(ValueError, "does not match"):
            vis.load_inputs(self.official, copied, self.scalability)

    def test_duplicate_pairs_rejected(self):
        copied = self.copied(self.statistical)
        path = copied / "pairwise_tests.csv"
        frame = pd.read_csv(path)
        frame.iloc[1] = frame.iloc[0]
        frame.to_csv(path, index=False)
        refresh_hash(copied, path.name)
        with self.assertRaisesRegex(ValueError, "duplicate visualization keys"):
            vis.load_inputs(self.official, copied, self.scalability)

    def test_scale_aggregate_mismatch_rejected(self):
        copied = self.copied(self.scalability)
        path = copied / "scalability_summary.csv"
        frame = pd.read_csv(path)
        frame.loc[0, "simulation_wall_ms_mean"] += 1
        frame.to_csv(path, index=False)
        refresh_hash(copied, path.name)
        with self.assertRaisesRegex(ValueError, "differs from raw runs"):
            vis.load_inputs(self.official, self.statistical, copied)

    def test_scale_missing_run_rejected(self):
        copied = self.copied(self.scalability)
        path = copied / "scalability_runs.csv"
        pd.read_csv(path).iloc[1:].to_csv(path, index=False)
        refresh_hash(copied, path.name)
        with self.assertRaisesRegex(ValueError, "duplicate visualization keys"):
            vis.load_inputs(self.official, self.statistical, copied)

    def test_incomplete_experiment_rejected(self):
        copied = self.copied(self.scalability)
        write_json(copied / "failure.json", {"status": "failed"})
        with self.assertRaisesRegex(ValueError, "failure marker"):
            vis.load_inputs(self.official, self.statistical, copied)

    def test_dirty_git_rejected(self):
        output = self.output()
        dirty = {**GIT, "working_tree_clean": False}
        with (
            patch.object(sa, "collect_git_metadata", return_value=dirty),
            self.assertRaisesRegex(RuntimeError, "clean Git"),
        ):
            vis.generate_figures(self.data, output)
        self.assertFalse(output.exists())

    def test_existing_output_rejected(self):
        output = self.output()
        output.mkdir()
        with self.assertRaises(FileExistsError):
            vis.generate_figures(self.data, output)

    def test_nested_output_rejected(self):
        output = self.official / "figures"
        with self.assertRaisesRegex(ValueError, "separate"):
            vis.generate_figures(self.data, output)
        self.assertFalse(output.exists())

    def test_input_changed_after_loading_rejected(self):
        copied = self.copied(self.scalability)
        data = vis.load_inputs(self.official, self.statistical, copied)
        with (copied / "scalability_runs.csv").open("a", encoding="utf-8") as stream:
            stream.write("\n")
        output = self.output()
        with (
            patch.object(sa, "collect_git_metadata", return_value=GIT),
            self.assertRaisesRegex(ValueError, "Input changed"),
        ):
            vis.generate_figures(data, output)
        self.assertFalse(output.exists())

    def test_plot_failure_not_reported_as_success(self):
        output = self.output()
        with (
            patch.object(sa, "collect_git_metadata", return_value=GIT),
            patch.dict(vis.PLOTTERS, {
                vis.FIGURES[0]: lambda _: (_ for _ in ()).throw(RuntimeError("plot failed"))
            }),
            self.assertRaisesRegex(RuntimeError, "plot failed"),
        ):
            vis.generate_figures(self.data, output)
        self.assertTrue((output / "failure.json").is_file())
        self.assertFalse((output / "summary.json").exists())

    def test_complete_publication_pipeline(self):
        output = self.output()
        with patch.object(sa, "collect_git_metadata", return_value=GIT):
            summary = vis.generate_figures(self.data, output)
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(summary["figure_count"], 10)
        self.assertEqual(summary["png_count"], 10)
        self.assertEqual(summary["pdf_count"], 10)
        self.assertEqual(len(summary["files"]), 21)
        self.assertEqual(summary, json.loads((output / "summary.json").read_text()))
        for name in vis.FIGURES:
            with self.subTest(figure=name):
                self.assertTrue((output / f"{name}.png").read_bytes().startswith(b"\x89PNG"))
                self.assertTrue((output / f"{name}.pdf").read_bytes().startswith(b"%PDF"))
        for name, metadata in summary["files"].items():
            self.assertEqual(sa.file_metadata(output / name), metadata)
        manifest = json.loads((output / "manifest.json").read_text())
        self.assertEqual(manifest["inputs"], self.data.inputs)
        self.assertEqual(manifest["png_dpi"], 300)
        self.assertFalse((output / "failure.json").exists())
        self.assertFalse((output / ".summary.tmp").exists())
        vis._validate_input_snapshots(self.data.inputs)

    def test_cli_arguments(self):
        args = vis.parse_args([
            "--official-dir", str(self.official),
            "--statistical-dir", str(self.statistical),
            "--scalability-dir", str(self.scalability),
            "--output-dir", "visualization",
        ])
        self.assertEqual(args.official_dir, self.official)
        self.assertEqual(args.statistical_dir, self.statistical)
        self.assertEqual(args.scalability_dir, self.scalability)
        self.assertEqual(args.output_dir, Path("visualization"))


if __name__ == "__main__":
    unittest.main()
