import numpy as np
from sb3_contrib import MaskablePPO

from bridge.adapters.base import (
    AdapterStepResult,
    AgentDecision,
    SchedulerAdapter,
)
from bridge.model_registry import ModelRegistry
from bridge.scenario_factory import create_scenario_config
from bridge.schemas import ConfigurePayload, SchedulerType
from factory_sim.simulation import SimulationEngine
from rl_env.factory_env import FactorySchedulingEnv


class PPOAdapter(SchedulerAdapter):
    """Incremental adapter for trained MaskablePPO policies."""

    def __init__(
        self,
        configuration: ConfigurePayload,
        model_registry: ModelRegistry,
    ):
        if configuration.scheduler != SchedulerType.PPO:
            raise ValueError(
                "PPOAdapter supports only PPO."
            )

        self._configuration = configuration.model_copy(
            deep=True
        )

        self._model_registry = model_registry

        self._env: FactorySchedulingEnv | None = None
        self._model: MaskablePPO | None = None

        self._observation: np.ndarray | None = None

        self._initialized = False
        self._closed = False
        self._failed = False

        self._terminated = False
        self._truncated = False

        self._event_cursor = 0
        self._decision_count = 0
        self._cumulative_reward = 0.0

        self._max_steps = (
            self._configuration.scenario.job_count
            * self._configuration.scenario.max_operations
        )

    @property
    def scheduler(self) -> SchedulerType:
        """Return the configured scheduling algorithm."""

        return SchedulerType.PPO

    @property
    def engine(self) -> SimulationEngine:
        """Return the active simulation engine."""

        if self._env is None or self._env.engine is None:
            raise RuntimeError(
                "PPO adapter is not initialized."
            )

        return self._env.engine

    @property
    def is_done(self) -> bool:
        """Return whether the episode has ended."""

        return self._terminated or self._truncated

    @property
    def cumulative_reward(self) -> float:
        """Return the accumulated episode reward."""

        return self._cumulative_reward

    @property
    def decision_count(self) -> int:
        """Return the number of executed decisions."""

        return self._decision_count

    def initialize(self) -> None:
        """Load the policy and initialize the RL environment."""

        if self._closed:
            raise RuntimeError(
                "PPO adapter is closed."
            )

        if self._initialized:
            raise RuntimeError(
                "PPO adapter is already initialized."
            )

        config = create_scenario_config(
            self._configuration.scenario
        )

        model = self._model_registry.load_model(
            model_id=self._configuration.model_id,
            config=config,
        )

        env = FactorySchedulingEnv(config=config)

        try:
            observation, _ = env.reset(
                seed=config.seed
            )

            if not env.action_masks().any():
                raise RuntimeError(
                    "No valid scheduling action is available "
                    "after environment reset."
                )

        except Exception as error:
            try:
                env.close()

            except Exception as cleanup_error:  # noqa: BLE001
                raise RuntimeError(
                    f"{error}; cleanup failed: "
                    f"{cleanup_error}"
                ) from error
            raise

        self._env = env
        self._model = model

        self._observation = observation.copy()

        self._event_cursor = 0
        self._decision_count = 0
        self._cumulative_reward = 0.0

        self._terminated = False
        self._truncated = False
        self._failed = False

        self._initialized = True

    def _require_initialized(self) -> None:
        """Validate the adapter lifecycle state."""

        if self._closed:
            raise RuntimeError(
                "PPO adapter is closed."
            )

        if (
            not self._initialized
            or self._env is None
            or self._model is None
            or self._observation is None
        ):
            raise RuntimeError(
                "PPO adapter is not initialized."
            )

        if self._failed:
            raise RuntimeError(
                "PPO adapter has failed."
            )

    def step(self) -> AdapterStepResult:
        """Execute one masked PPO scheduling decision."""

        self._require_initialized()

        if self.is_done:
            raise RuntimeError(
                "PPO simulation has already completed."
            )

        try:
            return self._execute_step()

        except Exception:
            self._failed = True
            raise

    def _execute_step(self) -> AdapterStepResult:
        """Execute inference and collect the resulting transition."""

        env = self._env
        model = self._model
        observation = self._observation

        assert env is not None
        assert model is not None
        assert observation is not None

        if self._decision_count >= self._max_steps:
            raise RuntimeError(
                "PPO simulation exceeded "
                "the maximum operation count."
            )

        previous_time = float(
            self.engine.current_time
        )

        observation_snapshot = tuple(
            float(value)
            for value in observation
        )

        action_mask = env.action_masks()

        if not action_mask.any():
            raise RuntimeError(
                "No valid scheduling action is available."
            )

        action_mask_snapshot = tuple(
            bool(value)
            for value in action_mask
        )

        valid_action_count = int(
            action_mask.sum()
        )

        predicted_action, _ = model.predict(
            observation,
            action_masks=action_mask,
            deterministic=self._configuration.deterministic,
        )

        action = int(
            np.asarray(predicted_action).item()
        )

        if (
            not env.action_space.contains(action)
            or not action_mask[action]
        ):
            raise RuntimeError(
                f"Model selected an invalid action: {action}"
            )

        job_index, machine_index = divmod(
            action,
            env.machine_count,
        )

        job_id = env.job_ids[job_index]
        machine_id = env.machine_ids[machine_index]

        job = self.engine.factory.get_job(job_id)

        operation = job.current_operation

        if operation is None:
            raise RuntimeError(
                "Selected job has no current operation."
            )

        operation_id = operation.operation_id

        (
            next_observation,
            reward,
            terminated,
            truncated,
            info,
        ) = env.step(action)

        if info.get("invalid_action", False):
            raise RuntimeError(
                "Environment reported an invalid action."
            )

        if terminated and truncated:
            raise RuntimeError(
                "Environment reported conflicting "
                "terminal states."
            )

        reward = float(reward)

        cumulative_reward = (
            self._cumulative_reward + reward
        )

        current_time = float(
            self.engine.current_time
        )

        decision = AgentDecision(
            scheduler=SchedulerType.PPO,
            simulation_time=previous_time,
            job_id=job_id,
            operation_id=operation_id,
            machine_id=machine_id,
            action_index=action,
            action_mask=action_mask_snapshot,
            valid_action_count=valid_action_count,
            reward=reward,
            cumulative_reward=cumulative_reward,
            observation=observation_snapshot,
        )

        events = tuple(
            dict(event)
            for event in self.engine.event_log[
                self._event_cursor:
            ]
        )

        metrics = (
            info.get("metrics")
            if terminated
            else None
        )

        if terminated and metrics is None:
            raise RuntimeError(
                "Completed PPO episode did not "
                "return simulation metrics."
            )

        self._observation = next_observation.copy()

        self._cumulative_reward = cumulative_reward
        self._decision_count += 1

        self._terminated = bool(terminated)
        self._truncated = bool(truncated)

        self._event_cursor = len(
            self.engine.event_log
        )

        result_info = {
            "scheduler": self.scheduler.value,
            "model_id": self._configuration.model_id,
            "deterministic": (
                self._configuration.deterministic
            ),
            "decision_count": self._decision_count,
            "event_count": self._event_cursor,
            "reward": reward,
            "cumulative_reward": (
                self._cumulative_reward
            ),
            "newly_completed_jobs": list(
                info.get("newly_completed_jobs", [])
            ),
            "tardiness": float(
                info.get("tardiness", 0.0)
            ),
            "action_mask": [
                bool(value)
                for value in info["action_mask"]
            ],
        }

        if truncated:
            result_info["termination_reason"] = str(
                info.get(
                    "termination_reason",
                    "unknown",
                )
            )

        return AdapterStepResult(
            previous_time=previous_time,
            current_time=current_time,
            terminated=self._terminated,
            truncated=self._truncated,
            decisions=(decision,),
            events=events,
            metrics=metrics,
            info=result_info,
        )

    def close(self) -> None:
        """Release adapter-owned environment resources."""

        if self._closed:
            return

        env = self._env

        self._env = None
        self._model = None
        self._observation = None

        self._initialized = False
        self._closed = True

        self._terminated = False
        self._truncated = False

        if env is not None:
            env.close()