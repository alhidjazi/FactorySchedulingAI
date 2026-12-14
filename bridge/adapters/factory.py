from bridge.adapters.base import SchedulerAdapter
from bridge.adapters.baseline import BaselineAdapter
from bridge.adapters.ppo import PPOAdapter
from bridge.model_registry import ModelRegistry
from bridge.schemas import ConfigurePayload, SchedulerType


class SchedulerAdapterFactory:
    """Create scheduler adapters with shared dependencies."""

    def __init__(
        self,
        model_registry: ModelRegistry,
    ):
        self._model_registry = model_registry

    def create(
        self,
        configuration: ConfigurePayload,
    ) -> SchedulerAdapter:
        """Create an adapter for the configured scheduler."""

        scheduler = configuration.scheduler

        if scheduler == SchedulerType.PPO:
            return PPOAdapter(
                configuration=configuration,
                model_registry=self._model_registry,
            )

        if scheduler in (
            SchedulerType.FIFO,
            SchedulerType.SPT,
            SchedulerType.EDD,
        ):
            return BaselineAdapter(
                configuration=configuration,
            )

        raise ValueError(
            f"Unsupported scheduler: {scheduler}"
        )

    def __call__(
        self,
        configuration: ConfigurePayload,
    ) -> SchedulerAdapter:
        """Support the SimulationController factory contract."""

        return self.create(configuration)