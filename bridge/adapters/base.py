from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from bridge.schemas import SchedulerType
from factory_sim.simulation import SimulationEngine


@dataclass(frozen=True)
class AgentDecision:
    """A scheduling decision produced by an adapter."""

    scheduler: SchedulerType
    simulation_time: float

    job_id: str
    operation_id: str
    machine_id: str

    action_index: int | None = None
    action_mask: tuple[bool, ...] | None = None
    valid_action_count: int | None = None

    reward: float | None = None
    cumulative_reward: float | None = None

    observation: tuple[float, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "scheduler": self.scheduler.value,
            "simulation_time": self.simulation_time,
            "job_id": self.job_id,
            "operation_id": self.operation_id,
            "machine_id": self.machine_id,
            "action_index": self.action_index,
            "action_mask": (
                list(self.action_mask)
                if self.action_mask is not None
                else None
            ),
            "valid_action_count": self.valid_action_count,
            "reward": self.reward,
            "cumulative_reward": self.cumulative_reward,
            "observation": (
                list(self.observation)
                if self.observation is not None
                else None
            ),
        }


@dataclass(frozen=True)
class AdapterStepResult:
    """Result of one incremental simulation step."""

    previous_time: float
    current_time: float

    terminated: bool = False
    truncated: bool = False

    decisions: tuple[AgentDecision, ...] = ()

    events: tuple[dict[str, Any], ...] = ()

    metrics: dict[str, Any] | None = None

    info: dict[str, Any] = field(default_factory=dict)

    @property
    def elapsed_time(self) -> float:
        return self.current_time - self.previous_time

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated

    def to_dict(self) -> dict[str, Any]:
        return {
            "previous_time": self.previous_time,
            "current_time": self.current_time,
            "elapsed_time": self.elapsed_time,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "done": self.done,
            "decisions": [
                decision.to_dict()
                for decision in self.decisions
            ],
            "events": list(self.events),
            "metrics": self.metrics,
            "info": self.info,
        }


class SchedulerAdapter(ABC):
    """Common interface for incremental scheduling."""

    @property
    @abstractmethod
    def scheduler(self) -> SchedulerType:
        """Return the scheduling algorithm."""
        raise NotImplementedError

    @property
    @abstractmethod
    def engine(self) -> SimulationEngine:
        """Return the active simulation engine."""
        raise NotImplementedError

    @property
    @abstractmethod
    def is_done(self) -> bool:
        """Return whether the simulation has ended."""
        raise NotImplementedError

    @abstractmethod
    def initialize(self) -> None:
        """Initialize the scheduling environment."""
        raise NotImplementedError

    @abstractmethod
    def step(self) -> AdapterStepResult:
        """Advance the simulation incrementally."""
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        """Release adapter resources."""
        raise NotImplementedError
