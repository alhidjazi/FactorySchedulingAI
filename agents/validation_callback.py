"""Masked validation and checkpoint selection for protocol training."""

import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from stable_baselines3.common.callbacks import BaseCallback

from agents.evaluate_maskable_ppo import evaluate_model
from experiments.seed_splits import SCENARIO_SEEDS


class ValidationCallback(BaseCallback):
    """Evaluate trained policies between rollouts and after the last update."""

    def __init__(self, output_dir: Path, interval: int):
        super().__init__()
        self.output_dir = output_dir
        self.interval = interval
        self.next_validation = interval
        self.best_score: tuple[float, float] | None = None
        self.best_timestep: int | None = None
        self.last_validation: int | None = None

    def _record_episode_seed(self):
        seed = self.training_env.reset_infos[0]["scenario_seed"]
        with (self.output_dir / "training_episodes.jsonl").open(
            "a", encoding="utf-8"
        ) as stream:
            stream.write(json.dumps({
                "reset_timestep": self.num_timesteps,
                "scenario_seed": seed,
            }) + "\n")

    def _on_training_start(self):
        self._record_episode_seed()

    def _on_step(self) -> bool:
        if self.locals["dones"][0]:
            self._record_episode_seed()
        return True

    def _on_rollout_start(self):
        if self.num_timesteps >= self.next_validation:
            self._validate()
            self.next_validation = (
                self.num_timesteps // self.interval + 1
            ) * self.interval

    def _on_training_end(self):
        if self.last_validation != self.num_timesteps:
            self._validate()

    def _validate(self):
        results = evaluate_model(self.model, SCENARIO_SEEDS["validation"])
        score = (
            mean(result.benchmark.total_tardiness for result in results),
            mean(result.benchmark.makespan for result in results),
        )
        selected = self.best_score is None or score < self.best_score
        if selected:
            self.model.save(self.output_dir / "best_model")
            self.best_score = score
            self.best_timestep = self.num_timesteps

        self.last_validation = self.num_timesteps
        with (self.output_dir / "validation.jsonl").open(
            "a", encoding="utf-8"
        ) as stream:
            stream.write(json.dumps({
                "timestep": self.num_timesteps,
                "mean_total_tardiness": score[0],
                "mean_makespan": score[1],
                "selected": selected,
                "episodes": [asdict(result) for result in results],
            }, allow_nan=False) + "\n")
