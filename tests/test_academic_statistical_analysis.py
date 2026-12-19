"""Regression tests for C10.7 using a synthetic, complete official fixture."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from experiments.academic_comparison import statistical_analysis as sa


def make_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create 180 synthetic runs with known ordering; never real evidence."""
    rows = []
    offsets = {"FIFO": 20, "SPT": 10, "EDD": 30, "PPO": 40}
    for index, seed in enumerate(sa.TEST_SEEDS):
        for scheduler in sa.SCHEDULERS:
            model_seeds = list(sa.MODEL_SPECS) if scheduler == "PPO" else [None]
            for model_seed in model_seeds:
                shift = model_seed - 43 if model_seed is not None else 0
                value = offsets[scheduler] + shift
                total_tardiness = 10 + value + index / 10
                utilization = 70 + value / 10
                model_id, timestep, digest = sa.MODEL_SPECS.get(model_seed, (None, None, None))
                rows.append({
                    "scenario_id": sa.SCENARIO_ID, "seed": seed,
                    "job_count": 10, "machine_count": 3, "scheduler": scheduler,
                    "makespan": 60 + value / 5 + index / 10,
                    "mean_flow_time": 25 + value / 10 + index / 100,
                    "total_tardiness": total_tardiness, "mean_tardiness": total_tardiness / 10,
                    "overall_machine_utilization": utilization,
                    "utilization_M1": utilization - 1,
                    "utilization_M2": utilization,
                    "utilization_M3": utilization + 1,
                    "model_id": model_id, "model_seed": model_seed,
                    "checkpoint_sha256": digest, "best_timestep": timestep,
                    "terminated": True, "truncated": False,
                })
    raw = pd.DataFrame(rows)
    keys = ["scenario_id", "seed", "job_count", "machine_count", "scheduler"]
    scenario = raw.groupby(keys, as_index=False)[list(sa.METRICS)].mean()
    ppo = raw.loc[raw["scheduler"] == "PPO"]
    variability = ppo.groupby(["scenario_id", "seed"], as_index=False)[list(sa.METRICS)].std(ddof=1)
    variability = variability.rename(columns={metric: f"{metric}_std" for metric in sa.METRICS})
    variability["model_count"] = 3
    variability["model_seeds"] = "[42, 43, 44]"
    return raw, scenario, variability


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def make_source(directory: Path) -> None:
    directory.mkdir()
    raw, scenario, variability = make_frames()
    raw.to_csv(directory / "raw_results.csv", index=False)
    scenario.to_csv(directory / "scenario_results.csv", index=False)
    variability.to_csv(directory / "ppo_variability.csv", index=False)
    # JSON copies are hash-checked; the CSV tables supply numeric analysis data.
    write_json(directory / "raw_results.json", {"fixture": "synthetic"})
    write_json(directory / "ppo_model_results.json", {"fixture": "synthetic"})
    write_json(directory / "manifest.json", {
        "git": {"commit": "a" * 40, "working_tree_clean": True},
        "execution": {
            "mode": "official", "official": True, "seed_split": "test",
            "scenario_seeds": list(sa.TEST_SEEDS),
        },
        "models": [
            {"model_seed": seed, "model_id": model_id, "best_timestep": timestep, "sha256": digest}
            for seed, (model_id, timestep, digest) in sa.MODEL_SPECS.items()
        ],
    })
    write_json(directory / "summary.json", {
        "status": "completed", "mode": "official", "official": True,
        "source_commit": "a" * 40, "counts": sa.SOURCE_COUNTS,
        "files": {name: sa.file_metadata(directory / name) for name in sa.SOURCE_ARTIFACTS},
    })


def refresh_hash(directory: Path, name: str) -> None:
    path = directory / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["files"][name] = sa.file_metadata(directory / name)
    write_json(path, summary)


class TestDatasetValidation(unittest.TestCase):
    def setUp(self):
        self.raw, self.scenario, self.variability = make_frames()

    def test_complete_scenario_table(self):
        result = sa.validate_scenario_results(self.scenario)
        self.assertEqual(result.shape, (120, 13))
        self.assertEqual(set(result["seed"]), set(sa.TEST_SEEDS))

    def test_shuffled_rows_are_aligned(self):
        shuffled = self.scenario.sample(frac=1, random_state=12)
        actual = sa.validate_scenario_results(shuffled)
        expected = sa.validate_scenario_results(self.scenario)
        pd.testing.assert_frame_equal(actual, expected)

    def test_wrong_seed_pool(self):
        self.scenario.loc[self.scenario["seed"] == 30000, "seed"] = 20000
        with self.assertRaisesRegex(ValueError, "seed pool"):
            sa.validate_scenario_results(self.scenario)

    def test_wrong_dimensions(self):
        self.scenario.loc[0, "job_count"] = 25
        with self.assertRaisesRegex(ValueError, "job_count"):
            sa.validate_scenario_results(self.scenario)

    def test_float_seeds_rejected(self):
        self.scenario["seed"] = self.scenario["seed"].astype(float)
        with self.assertRaisesRegex(ValueError, "Non-integer seed"):
            sa.validate_scenario_results(self.scenario)

    def test_missing_row(self):
        with self.assertRaisesRegex(ValueError, "scenario blocks"):
            sa.validate_scenario_results(self.scenario.iloc[:-1])

    def test_duplicate_row(self):
        duplicate = pd.concat([self.scenario.iloc[:-1], self.scenario.iloc[:1]])
        with self.assertRaisesRegex(ValueError, "scenario blocks"):
            sa.validate_scenario_results(duplicate)

    def test_unknown_scheduler(self):
        self.scenario.loc[0, "scheduler"] = "UNKNOWN"
        with self.assertRaisesRegex(ValueError, "scenario blocks"):
            sa.validate_scenario_results(self.scenario)

    def test_missing_metric_column(self):
        with self.assertRaisesRegex(ValueError, "Missing columns"):
            sa.validate_scenario_results(self.scenario.drop(columns=["makespan"]))

    def test_invalid_metrics(self):
        for field, value, message in (
            ("makespan", np.inf, "Non-finite"),
            ("mean_flow_time", 0.0, "Non-positive"),
            ("total_tardiness", -1.0, "Negative"),
            ("mean_tardiness", 999.0, "Mean tardiness"),
            ("utilization_M1", 101.0, "utilization outside"),
            ("overall_machine_utilization", 10.0, "utilization is inconsistent"),
        ):
            with self.subTest(field=field):
                invalid = self.scenario.copy()
                invalid.loc[0, field] = value
                with self.assertRaisesRegex(ValueError, message):
                    sa.validate_scenario_results(invalid)

    def test_complete_raw_model_aggregation(self):
        scenario = sa.validate_scenario_results(self.scenario)
        raw = sa.validate_raw_results(self.raw, scenario)
        self.assertEqual(len(raw), 180)
        self.assertEqual(len(raw.loc[raw["scheduler"] == "PPO"]), 90)
        self.assertEqual(len(sa.validate_variability(self.variability, raw)), 30)

    def test_raw_duplicate_model_rejected(self):
        scenario = sa.validate_scenario_results(self.scenario)
        ppo = self.raw[self.raw["scheduler"] == "PPO"].index[:2]
        self.raw.loc[ppo[1], "model_seed"] = self.raw.loc[ppo[0], "model_seed"]
        with self.assertRaisesRegex(ValueError, "duplicate PPO"):
            sa.validate_raw_results(self.raw, scenario)

    def test_checkpoint_mismatch(self):
        scenario = sa.validate_scenario_results(self.scenario)
        index = self.raw[self.raw["scheduler"] == "PPO"].index[0]
        self.raw.loc[index, "checkpoint_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "provenance mismatch"):
            sa.validate_raw_results(self.raw, scenario)

    def test_baseline_with_checkpoint_metadata(self):
        scenario = sa.validate_scenario_results(self.scenario)
        self.raw.loc[0, "model_seed"] = 42
        with self.assertRaisesRegex(ValueError, "Baseline run contains PPO"):
            sa.validate_raw_results(self.raw, scenario)

    def test_raw_truncation_rejected(self):
        scenario = sa.validate_scenario_results(self.scenario)
        self.raw.loc[0, "truncated"] = True
        with self.assertRaisesRegex(ValueError, "Unsuccessful raw episode"):
            sa.validate_raw_results(self.raw, scenario)

    def test_inconsistent_ppo_mean(self):
        scenario = sa.validate_scenario_results(self.scenario)
        index = scenario[scenario["scheduler"] == "PPO"].index[0]
        scenario.loc[index, "makespan"] += 1
        with self.assertRaisesRegex(ValueError, "aggregation differs"):
            sa.validate_raw_results(self.raw, scenario)

    def test_wrong_model_variability(self):
        self.variability.loc[0, "makespan_std"] += 1
        with self.assertRaisesRegex(ValueError, "variability differs"):
            sa.validate_variability(self.variability, self.raw)

    def test_wrong_variability_model_seeds(self):
        self.variability.loc[0, "model_seeds"] = "[42, 43, 45]"
        with self.assertRaisesRegex(ValueError, "model seed list"):
            sa.validate_variability(self.variability, self.raw)


class TestStatisticalMethods(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw, cls.scenario, cls.variability = make_frames()
        cls.scenario = sa.validate_scenario_results(cls.scenario)
        cls.omnibus, cls.ranks = sa.friedman_analysis(cls.scenario)
        cls.pairs = sa.pairwise_analysis(cls.scenario, cls.omnibus)

    def test_holm_known_values(self):
        np.testing.assert_allclose(
            sa.holm_correction([0.04, 0.001, 0.03, 0.02]), [0.06, 0.004, 0.06, 0.06]
        )

    def test_holm_ties_and_boundaries(self):
        self.assertEqual(sa.holm_correction([]), [])
        self.assertEqual(sa.holm_correction([0, 0.5, 0.5, 1]), [0, 1, 1, 1])

    def test_invalid_p_values(self):
        for values in ([-0.01], [1.01], [np.nan], [np.inf], [[0.5]]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                sa.holm_correction(values)

    def test_friedman_perfect_order(self):
        self.assertEqual(len(self.omnibus), 3)
        np.testing.assert_allclose(self.omnibus["friedman_statistic"], 90)
        np.testing.assert_allclose(self.omnibus["kendall_w"], 1)
        self.assertTrue(self.omnibus["significant"].all())

    def test_average_ranks(self):
        for metric in sa.INFERENCE_METRICS:
            actual = self.ranks[self.ranks["metric"] == metric].set_index("scheduler")
            self.assertEqual(actual["mean_rank"].to_dict(),
                             {"FIFO": 2.0, "SPT": 1.0, "EDD": 3.0, "PPO": 4.0})

    def test_all_tied_omnibus(self):
        tied = self.scenario.copy()
        for metric in sa.INFERENCE_METRICS:
            tied[metric] = tied.groupby("seed")[metric].transform("mean")
        omnibus, ranks = sa.friedman_analysis(tied)
        self.assertTrue(omnibus["all_blocks_tied"].all())
        self.assertTrue(omnibus["p_value"].eq(1).all())
        self.assertTrue(omnibus["kendall_w"].eq(0).all())
        self.assertTrue(ranks["mean_rank"].eq(2.5).all())
        self.assertFalse(omnibus["significant"].any())

    def test_rank_biserial_known_examples(self):
        self.assertAlmostEqual(sa.paired_effect_size([1, -2, 3]), 1 / 3)
        self.assertEqual(sa.paired_effect_size([0, 0, 1]), 1)
        self.assertEqual(sa.paired_effect_size([0, -1, -2]), -1)
        self.assertEqual(sa.paired_effect_size([0, 0]), 0)
        self.assertEqual(sa.paired_effect_size([1, -1, 1e-12]), 0)

    def test_bootstrap_constant_and_reproducibility(self):
        indices = np.random.default_rng(12).integers(30, size=(2000, 30))
        self.assertEqual(sa.bootstrap_mean_ci(np.full(30, 3.0), indices), (3.0, 3.0))
        first = sa.bootstrap_mean_ci(np.arange(30), indices)
        second = sa.bootstrap_mean_ci(np.arange(30), indices)
        self.assertEqual(first, second)
        self.assertLess(first[0], 14.5)
        self.assertGreater(first[1], 14.5)

    def test_wilcoxon_matches_scipy(self):
        a = np.arange(1, 31, dtype=float)
        b = np.full(30, 9.7)
        indices = np.random.default_rng(1).integers(30, size=(1000, 30))
        result = sa._compare_pair(a, b, indices)
        expected = wilcoxon(np.round(a - b, sa.TIE_DECIMALS), zero_method="wilcox",
                            alternative="two-sided", method="auto", correction=False)
        self.assertAlmostEqual(result["p_value"], expected.pvalue)
        self.assertAlmostEqual(result["wilcoxon_statistic"], expected.statistic)

    def test_pairwise_sign_and_win_counts(self):
        row = self.pairs.query(
            "metric == 'total_tardiness' and scheduler_a == 'PPO' and scheduler_b == 'SPT'"
        ).iloc[0]
        self.assertAlmostEqual(row["mean_difference_a_minus_b"], 30)
        self.assertEqual(row["a_wins"], 0)
        self.assertEqual(row["ties"], 0)
        self.assertEqual(row["a_losses"], 30)
        self.assertEqual(row["effect_size_rank_biserial"], 1)
        self.assertAlmostEqual(row["ci_95_lower"], 30)
        self.assertAlmostEqual(row["ci_95_upper"], 30)
        self.assertTrue(row["significant"])

    def test_pairwise_all_ties_and_zero_denominator(self):
        zeros = np.zeros(30)
        indices = np.random.default_rng(1).integers(30, size=(100, 30))
        row = sa._compare_pair(zeros, zeros, indices)
        self.assertEqual(row["p_value"], 1)
        self.assertEqual(row["ties"], 30)
        self.assertEqual(row["nonzero_pairs"], 0)
        self.assertEqual(row["effect_size_rank_biserial"], 0)
        self.assertFalse(row["relative_defined"])
        self.assertIsNone(row["relative_difference_pct"])

    def test_pairwise_direction_reverses(self):
        a, b = np.arange(30, dtype=float) + 2, np.arange(30, dtype=float) + 3
        indices = np.random.default_rng(1).integers(30, size=(100, 30))
        ab, ba = sa._compare_pair(a, b, indices), sa._compare_pair(b, a, indices)
        self.assertEqual(ab["mean_difference_a_minus_b"], -ba["mean_difference_a_minus_b"])
        self.assertEqual(ab["effect_size_rank_biserial"], -ba["effect_size_rank_biserial"])
        self.assertEqual(ab["p_value"], ba["p_value"])
        self.assertEqual(ab["a_wins"], ba["a_losses"])

    def test_pairwise_global_holm(self):
        self.assertEqual(len(self.pairs), 18)
        self.assertTrue(self.pairs["paired_seeds"].eq(30).all())
        np.testing.assert_allclose(self.pairs["p_adjusted_holm"],
                                   sa.holm_correction(self.pairs["p_value"]))
        self.assertTrue((self.pairs["p_adjusted_holm"] >= self.pairs["p_value"]).all())

    def test_omnibus_gating(self):
        blocked = self.omnibus.copy()
        blocked["significant"] = False
        result = sa.pairwise_analysis(self.scenario, blocked)
        self.assertTrue(result["pairwise_significant"].any())
        self.assertFalse(result["significant"].any())

    def test_pairwise_reproducibility(self):
        shuffled = self.scenario.sample(frac=1, random_state=42)
        rerun = sa.pairwise_analysis(shuffled, self.omnibus)
        pd.testing.assert_frame_equal(self.pairs, rerun)

    def test_descriptive_statistics(self):
        results = sa.descriptive_statistics(self.scenario)
        self.assertEqual(len(results), 32)
        self.assertTrue(results["sample_size"].eq(30).all())
        self.assertTrue(results["iqr"].ge(0).all())
        self.assertTrue(results.loc[results["metric"] == "mean_tardiness", "metric_role"]
                        .eq("descriptive_only").all())

    def test_ppo_training_seed_statistics(self):
        results = sa.ppo_model_statistics(self.raw)
        self.assertEqual(len(results), 24)
        self.assertTrue(results["sample_size"].eq(30).all())
        self.assertEqual(set(results["model_seed"]), {42, 43, 44})
        self.assertEqual(len(sa.ppo_variability_summary(self.variability)), 8)


class TestAnalysisPipeline(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "source"
        self.output = self.root / "analysis"
        self.git = {"commit": "b" * 40, "working_tree_clean": True}
        make_source(self.source)

    def test_load_complete_source(self):
        dataset = sa.load_official_dataset(self.source)
        self.assertEqual(len(dataset.source_files), 7)
        self.assertEqual(len(dataset.scenario_results), 120)
        self.assertEqual(len(dataset.raw_results), 180)

    def test_artifact_hash_mismatch(self):
        path = self.source / "scenario_results.csv"
        with path.open("a", encoding="utf-8") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ValueError, "hash or size mismatch"):
            sa.load_official_dataset(self.source)

    def test_source_failure_marker(self):
        write_json(self.source / "failure.json", {"status": "failed"})
        with self.assertRaisesRegex(ValueError, "did not complete"):
            sa.load_official_dataset(self.source)

    def test_smoke_source_rejected(self):
        path = self.source / "summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        summary.update({"mode": "smoke", "official": False})
        write_json(path, summary)
        with self.assertRaisesRegex(ValueError, "completed official"):
            sa.load_official_dataset(self.source)

    def test_bad_source_manifest_even_with_valid_digest(self):
        path = self.source / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["models"][0]["sha256"] = "f" * 64
        write_json(path, manifest)
        refresh_hash(self.source, "manifest.json")
        with self.assertRaisesRegex(ValueError, "frozen PPO checkpoints"):
            sa.load_official_dataset(self.source)

    def test_source_dirty_git_rejected(self):
        path = self.source / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["git"]["working_tree_clean"] = False
        write_json(path, manifest)
        refresh_hash(self.source, "manifest.json")
        with self.assertRaisesRegex(ValueError, "source Git provenance"):
            sa.load_official_dataset(self.source)

    def test_rehashed_inconsistent_aggregation_rejected(self):
        path = self.source / "scenario_results.csv"
        frame = pd.read_csv(path)
        frame.loc[0, "makespan"] += 1
        frame.to_csv(path, index=False)
        refresh_hash(self.source, "scenario_results.csv")
        with self.assertRaisesRegex(ValueError, "aggregation differs"):
            sa.load_official_dataset(self.source)

    def test_pipeline_exports_reproducible_results_and_hashes(self):
        before = {path.name: sa.file_metadata(path) for path in self.source.iterdir()}
        with patch.object(sa, "collect_git_metadata", return_value=self.git):
            summary = sa.execute_analysis(self.source, self.output)
            second = self.root / "analysis_second"
            sa.execute_analysis(self.source, second)

        self.assertEqual(summary["status"], "completed")
        self.assertEqual(summary["counts"], sa.RESULT_COUNTS)
        self.assertEqual(summary["analysis_commit"], self.git["commit"])
        self.assertEqual(summary["source_commit"], "a" * 40)
        self.assertEqual(summary["paired_scenario_blocks"], 30)
        self.assertEqual(summary["files"], {
            name: sa.file_metadata(self.output / name)
            for name in ("manifest.json", *sa.RESULT_COUNTS)
        })
        self.assertEqual(before, {path.name: sa.file_metadata(path)
                                  for path in self.source.iterdir()})
        self.assertFalse((self.output / "failure.json").exists())
        self.assertFalse((self.output / ".summary.tmp").exists())
        for name, count in sa.RESULT_COUNTS.items():
            self.assertEqual(len(pd.read_csv(self.output / name)), count)
            self.assertEqual((self.output / name).read_bytes(), (second / name).read_bytes())

    def test_dirty_analysis_git_rejected(self):
        with (
            patch.object(
                sa,
                "collect_git_metadata",
                return_value={
                    "commit": "b" * 40,
                    "working_tree_clean": False,
                },
            ),
            self.assertRaisesRegex(RuntimeError, "clean Git"),
        ):
            sa.execute_analysis(self.source, self.output)

        self.assertFalse(self.output.exists())

    def test_existing_output_preserved(self):
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            sa.execute_analysis(self.source, self.output)

    def test_nested_source_output_rejected(self):
        with self.assertRaisesRegex(ValueError, "separate"):
            sa.execute_analysis(self.source, self.source / "analysis")
        self.assertFalse((self.source / "analysis").exists())

    def test_failure_records_no_completion(self):
        with (
            patch.object(
                sa,
                "collect_git_metadata",
                return_value=self.git,
            ),
            patch.object(
                sa,
                "analyze",
                side_effect=RuntimeError("synthetic failure"),
            ),
            self.assertRaisesRegex(
                RuntimeError,
                "synthetic failure",
            ),
        ):
            sa.execute_analysis(self.source, self.output)

        self.assertTrue(
            (self.output / "failure.json").exists()
        )

        self.assertFalse(
            (self.output / "summary.json").exists()
        )

    def test_changed_source_after_analysis(self):
        original = sa.analyze

        def mutate(dataset):
            result = original(dataset)

            (self.source / "raw_results.json").write_text(
                "{}",
                encoding="utf-8",
            )

            return result

        with (
            patch.object(
                sa,
                "collect_git_metadata",
                return_value=self.git,
            ),
            patch.object(
                sa,
                "analyze",
                side_effect=mutate,
            ),
            self.assertRaisesRegex(
                ValueError,
                "Source experiment changed",
            ),
        ):
            sa.execute_analysis(self.source, self.output)

        self.assertFalse(
            (self.output / "summary.json").exists()
        )


class TestCli(unittest.TestCase):
    def test_validate_only(self):
        args = sa.parse_args(["--input-dir", "source", "--validate-only"])
        self.assertTrue(args.validate_only)

    def test_output_mode(self):
        args = sa.parse_args(["--input-dir", "source", "--output-dir", "analysis"])
        self.assertEqual(args.output_dir, Path("analysis"))

    def test_mode_required(self):
        with self.assertRaises(SystemExit):
            sa.parse_args(["--input-dir", "source"])

    def test_modes_exclusive(self):
        with self.assertRaises(SystemExit):
            sa.parse_args(["--input-dir", "source", "--validate-only", "--output-dir", "analysis"])


if __name__ == "__main__":
    unittest.main()
