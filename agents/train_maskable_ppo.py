import argparse
import random
from pathlib import Path

import numpy as np
import torch

from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import CheckpointCallback

from experiments.scenarios import ScenarioConfig
from rl_env.factory_env import FactorySchedulingEnv


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a MaskablePPO factory scheduling agent."
    )

    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=10_000,
        help="Total number of environment steps.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )

    parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Training device.",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="models/maskable_ppo",
        help="Directory for saved models.",
    )

    parser.add_argument(
        "--checkpoint-freq",
        type=int,
        default=5_000,
        help="Frequency of model checkpoints.",
    )

    return parser.parse_args()


def resolve_device(requested_device: str) -> str:
    if requested_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is not available."
            )

        return "cuda"

    if requested_device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"

    return "cpu"


def set_random_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    args = parse_args()

    if args.total_timesteps <= 0:
        raise ValueError("total_timesteps must be positive.")

    if args.checkpoint_freq <= 0:
        raise ValueError("checkpoint_freq must be positive.")

    device = resolve_device(args.device)

    set_random_seeds(args.seed)

    config = ScenarioConfig(
        scenario_id="maskable_ppo_10x3",
        seed=args.seed,
    )

    env = FactorySchedulingEnv(config=config)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tensorboard_dir = output_dir / "tensorboard"
    checkpoint_dir = output_dir / "checkpoints"

    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    model_path = (
        output_dir / f"maskable_ppo_seed_{args.seed}"
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=args.checkpoint_freq,
        save_path=str(checkpoint_dir),
        name_prefix=f"maskable_ppo_seed_{args.seed}",
        verbose=1,
    )

    try:
        print("=" * 60)
        print("MASKABLE PPO TRAINING")
        print("=" * 60)

        print(f"Device: {device}")

        if device == "cuda":
            print(
                "GPU:",
                torch.cuda.get_device_name(0),
            )

        print(f"Seed: {args.seed}")
        print(f"Timesteps: {args.total_timesteps}")
        print(f"Observation space: {env.observation_space}")
        print(f"Action space: {env.action_space}")
        print("=" * 60)

        model = MaskablePPO(
            policy="MlpPolicy",
            env=env,
            learning_rate=3e-4,
            n_steps=512,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=0.01,
            verbose=1,
            seed=args.seed,
            device=device,
            tensorboard_log=str(tensorboard_dir),
        )

        model.learn(
            total_timesteps=args.total_timesteps,
            callback=checkpoint_callback,
            tb_log_name=f"maskable_ppo_seed_{args.seed}",
            progress_bar=False,
        )

        model.save(str(model_path))

        print()
        print("=" * 60)
        print("TRAINING COMPLETED")
        print("=" * 60)

        print(f"Model saved: {model_path}.zip")
        print(f"Checkpoints: {checkpoint_dir}")
        print(f"TensorBoard: {tensorboard_dir}")
        print(f"Device used: {device}")

    finally:
        env.close()


if __name__ == "__main__":
    main()
