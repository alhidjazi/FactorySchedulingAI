"""Evaluate newly trained size-specific policies on held-out factorial scenarios."""

import argparse
import hashlib
import json
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import torch
from sb3_contrib import MaskablePPO

from agents.evaluate_maskable_ppo import evaluate_episode
from experiments.benchmark import run_benchmark
from scripts.paired_pilot import BASELINES, MODEL_SEEDS, summarize, write_csv
from scripts.phase_11_4_pilot import (
    CONDITIONS,
    FACTORS,
    METRICS,
    make_config,
    record_run,
    summarize_interactions,
)
from scripts.phase_11_5_train import JOB_COUNTS, TRAINING_STEPS, scenario_splits

BOOTSTRAP_SEED = 115


def load_trained_models(jobs, model_dir):
    torch.set_num_threads(1)
    manifests = []
    models = {}
    splits = scenario_splits(jobs)
    for seed in MODEL_SEEDS:
        run_dir = model_dir / f"{jobs}x3" / f"seed{seed}"
        manifest = json.loads((run_dir / "protocol.json").read_text(encoding="utf-8"))
        checkpoint = run_dir / manifest["checkpoint"]
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if (
            manifest["model_seed"] != seed
            or manifest["train_config"]["job_count"] != jobs
            or manifest["train_config"]["machine_count"] != 3
            or manifest["trained_timesteps"] != TRAINING_STEPS
            or manifest["best_timestep"] <= 0
            or digest != manifest["checkpoint_sha256"]
            or manifest["scenario_seeds"]
            != {
                key: {"start": values.start, "stop": values.stop}
                for key, values in splits.items()
            }
        ):
            raise ValueError(
                f"Training manifest failed validation for {jobs}×3 seed {seed}."
            )

        reset_seeds = {
            json.loads(line)["scenario_seed"]
            for line in (run_dir / "training_episodes.jsonl").read_text().splitlines()
        }
        if not reset_seeds or not reset_seeds.issubset(splits["train"]):
            raise ValueError(
                f"Training seeds outside the recorded split for {jobs}×3 seed {seed}."
            )
        if [config["seed"] for config in manifest["validation_configs"]] != list(
            splits["validation"]
        ):
            raise ValueError(
                f"Validation seeds do not match the split for {jobs}×3 seed {seed}."
            )

        model = MaskablePPO.load(checkpoint, device="cpu")
        expected_shape = (jobs * 9 + 19,)
        if (
            model.num_timesteps != manifest["best_timestep"]
            or model.observation_space.shape != expected_shape
            or model.action_space.n != jobs * 3
        ):
            raise ValueError(
                f"Checkpoint space or training steps mismatch for {jobs}×3 seed {seed}."
            )
        manifests.append(
            {**manifest, "checkpoint_path": str(checkpoint.relative_to(model_dir))}
        )
        models[seed] = model
    return manifests, models


def evaluate_scenarios(scenarios, models):
    rows = []
    for condition, config in scenarios:
        record = partial(record_run, rows, condition, config)
        run_benchmark(config, on_complete=record)
        for seed, model in models.items():
            evaluate_episode(
                model, config, on_complete=partial(record, model_seed=seed)
            )
    return rows


def evaluate_batch(scenarios, *, jobs, model_dir):
    _, models = load_trained_models(jobs, model_dir)
    rows = evaluate_scenarios(scenarios, models)
    print(f"{jobs}×3: completed a batch of {len(rows)} audited runs.", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", required=True, type=int, choices=JOB_COUNTS)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    manifests, models = load_trained_models(args.jobs, args.model_dir)
    seeds = scenario_splits(args.jobs)["test"]
    machines = ["M1", "M2", "M3"] * (len(seeds) // 3)
    random.Random(BOOTSTRAP_SEED).shuffle(machines)
    scenarios = [
        (condition, make_config(seed, machine, condition, job_count=args.jobs))
        for seed, machine in zip(seeds, machines, strict=True)
        for condition in CONDITIONS
    ]
    expected = len(scenarios) * (len(BASELINES) + len(MODEL_SEEDS))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "test_plan.json").write_text(
        json.dumps(
            {
                "job_count": args.jobs,
                "machine_count": 3,
                "models": manifests,
                "scenarios": [
                    {"condition": condition, "config": asdict(config)}
                    for condition, config in scenarios
                ],
                "factor_order": FACTORS,
                "conditions": CONDITIONS,
                "bootstrap": {
                    "unit": "scenario_seed",
                    "samples": 20_000,
                    "seed": BOOTSTRAP_SEED,
                },
                "expected_runs": expected,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    if args.workers == 1:
        rows = evaluate_scenarios(scenarios, models)
    else:
        del models
        batch_size = (len(scenarios) + args.workers - 1) // args.workers
        batches = [
            scenarios[index : index + batch_size]
            for index in range(0, len(scenarios), batch_size)
        ]
        evaluate = partial(evaluate_batch, jobs=args.jobs, model_dir=args.model_dir)
        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=get_context("spawn")
        ) as executor:
            rows = [row for batch in executor.map(evaluate, batches) for row in batch]
    if len(rows) != expected or any(row["completed_jobs"] != args.jobs for row in rows):
        raise RuntimeError("One or more runs did not complete all jobs.")

    summary, comparisons = summarize(
        rows,
        seeds=seeds,
        conditions=CONDITIONS,
        metrics=METRICS,
        bootstrap_seed=BOOTSTRAP_SEED,
    )
    write_csv(args.output_dir / "scenario_results.csv", rows)
    write_csv(args.output_dir / "summary.csv", summary)
    write_csv(args.output_dir / "paired_comparisons.csv", comparisons)
    write_csv(
        args.output_dir / "factorial_effects.csv",
        summarize_interactions(rows, seeds=seeds, bootstrap_seed=BOOTSTRAP_SEED),
    )
    print(f"{args.jobs}×3: {len(rows)} audited runs completed.", flush=True)


if __name__ == "__main__":
    main()
