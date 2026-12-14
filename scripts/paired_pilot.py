"""Shared evaluation and paired bootstrap utilities for robustness pilots."""

import csv
import hashlib
import json

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from experiments.seed_splits import SCENARIO_SEEDS

MODEL_SEEDS = (42, 43, 44)
BASELINES = ("FIFO", "SPT", "EDD")


def load_frozen_models(frozen_dir, seeds):
    frozen_plan = json.loads(
        (frozen_dir / "frozen_test_plan.json").read_text(encoding="utf-8")
    )
    entries = {entry["model_seed"]: entry for entry in frozen_plan["models"]}
    if set(entries) != set(MODEL_SEEDS) or any(
        set(seeds).intersection(split) for split in SCENARIO_SEEDS.values()
    ):
        raise ValueError("Pilot model or scenario seeds do not match the protocol.")

    torch.set_num_threads(1)
    models = {}
    for seed in MODEL_SEEDS:
        entry = entries[seed]
        checkpoint = frozen_dir / entry["checkpoint"]
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if digest != entry["checkpoint_sha256"] or entry["ppo_updates_at_step"] != 0:
            raise ValueError(f"Checkpoint failed validation for model seed {seed}.")
        models[seed] = MaskablePPO.load(checkpoint, device="cpu")
    return entries, models


def summarize(rows, *, seeds, conditions, metrics, bootstrap_seed):
    policies = [f"policy_{seed}" for seed in MODEL_SEEDS]
    methods = (*BASELINES, *policies)
    indexed = {(row["condition"], row["seed"], row["method"]): row for row in rows}
    samples = {
        condition: {
            method: np.array(
                [
                    [indexed[condition, seed, method][metric] for metric in metrics]
                    for seed in seeds
                ]
            )
            for method in methods
        }
        for condition in conditions
    }
    for values in samples.values():
        values["policy_mean"] = np.mean([values[method] for method in policies], axis=0)

    resamples = np.random.default_rng(bootstrap_seed).integers(
        len(seeds), size=(20_000, len(seeds))
    )
    summary, comparisons = [], []
    for condition, values in samples.items():
        control = samples["control"]
        for method, outcomes in values.items():
            summary.append(
                {
                    "condition": condition,
                    "method": method,
                    "scenarios": len(seeds),
                    **dict(zip(metrics, outcomes.mean(axis=0), strict=True)),
                    "extra_total_tardiness": (
                        outcomes[:, 0] - control[method][:, 0]
                    ).mean(),
                }
            )
        for policy in (*policies, "policy_mean"):
            for baseline in BASELINES:
                difference = values[policy][:, 0] - values[baseline][:, 0]
                control_difference = control[policy][:, 0] - control[baseline][:, 0]
                for contrast, paired in (
                    ("total_tardiness", difference),
                    ("extra_total_tardiness", difference - control_difference),
                ):
                    low, high = np.quantile(
                        paired[resamples].mean(axis=1), [0.025, 0.975]
                    )
                    comparisons.append(
                        {
                            "condition": condition,
                            "policy": policy,
                            "baseline": baseline,
                            "metric": contrast,
                            "mean_difference": paired.mean(),
                            "ci95_low": low,
                            "ci95_high": high,
                        }
                    )
    return summary, comparisons


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
