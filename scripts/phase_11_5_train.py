"""Train a size-specific MaskablePPO policy for the Phase 11.5 stress pilot."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch
from sb3_contrib import MaskablePPO

from agents.train_maskable_ppo import set_random_seeds
from agents.validation_callback import ValidationCallback
from rl_env.factory_env import FactorySchedulingEnv
from scripts.paired_pilot import MODEL_SEEDS
from scripts.phase_11_4_pilot import make_config

JOB_COUNTS = (25, 50)
TRAINING_STEPS = 16_384
VALIDATION_INTERVAL = 4_096
HYPERPARAMETERS = {
    "learning_rate": 3e-4,
    "n_steps": 512,
    "batch_size": 64,
    "n_epochs": 10,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "ent_coef": 0.01,
}


def scenario_splits(jobs):
    start = {25: 50_000, 50: 55_000}[jobs]
    return {
        "train": range(start, start + 2_000),
        "validation": range(start + 2_000, start + 2_012),
        "test": range(start + 3_000, start + 3_030),
    }


def train(jobs, model_seed, output_dir):
    splits = scenario_splits(jobs)
    config = make_config(splits["train"].start, None, "combined", job_count=jobs)
    validation_configs = [
        make_config(seed, f"M{index % 3 + 1}", "combined", job_count=jobs)
        for index, seed in enumerate(splits["validation"])
    ]
    torch.set_num_threads(1)
    set_random_seeds(model_seed)
    output_dir.mkdir(parents=True, exist_ok=False)
    env = FactorySchedulingEnv(config, scenario_seed_pool=splits["train"])
    validation = ValidationCallback(output_dir, VALIDATION_INTERVAL, validation_configs)
    try:
        model = MaskablePPO(
            "MlpPolicy",
            env,
            seed=model_seed,
            device="cpu",
            verbose=1,
            **HYPERPARAMETERS,
        )
        print(
            f"Training {jobs}×3 seed {model_seed} for {TRAINING_STEPS} steps.",
            flush=True,
        )
        model.learn(total_timesteps=TRAINING_STEPS, callback=validation)
        best_path = output_dir / "best_model.zip"
        validation_history = [
            json.loads(line)
            for line in (output_dir / "validation.jsonl").read_text().splitlines()
        ]
        best = min(
            validation_history,
            key=lambda row: (
                row["mean_total_tardiness"],
                row["mean_makespan"],
                row["timestep"],
            ),
        )
        if not validation.best_timestep or best["timestep"] != validation.best_timestep:
            raise RuntimeError(
                "No trained, validation-selected checkpoint was produced."
            )
        (output_dir / "protocol.json").write_text(
            json.dumps(
                {
                    "model_seed": model_seed,
                    "device": "cpu",
                    "policy": "MlpPolicy",
                    "initialization": "random initialization",
                    "train_config": asdict(config),
                    "validation_configs": [asdict(item) for item in validation_configs],
                    "scenario_seeds": {
                        key: {"start": seeds.start, "stop": seeds.stop}
                        for key, seeds in splits.items()
                    },
                    "requested_timesteps": TRAINING_STEPS,
                    "trained_timesteps": model.num_timesteps,
                    "validation_interval": VALIDATION_INTERVAL,
                    "hyperparameters": HYPERPARAMETERS,
                    "selection_order": ["total_tardiness", "makespan", "timestep"],
                    "checkpoint": best_path.name,
                    "checkpoint_sha256": hashlib.sha256(
                        best_path.read_bytes()
                    ).hexdigest(),
                    "best_timestep": validation.best_timestep,
                    "validation_total_tardiness": best["mean_total_tardiness"],
                    "validation_makespan": best["mean_makespan"],
                    "observation_shape": list(env.observation_space.shape),
                    "action_count": int(env.action_space.n),
                },
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            f"{jobs}×3 seed {model_seed}: selected {validation.best_timestep} steps.",
            flush=True,
        )
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", required=True, type=int, choices=JOB_COUNTS)
    parser.add_argument("--seed", required=True, type=int, choices=MODEL_SEEDS)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    train(args.jobs, args.seed, args.output_dir)


if __name__ == "__main__":
    main()
