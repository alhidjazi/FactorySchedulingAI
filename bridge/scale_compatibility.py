
"""Shared scale compatibility contract for scheduling models."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ScaleCompatibility:
    """Expected observation and action dimensions for a factory scale."""

    job_count: int
    machine_count: int

    def __post_init__(self) -> None:
        for name, value in (
            ("job_count", self.job_count),
            ("machine_count", self.machine_count),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(
                    f"{name} must be a positive integer."
                )

    @property
    def observation_size(self) -> int:
        """Return the expected flattened observation size."""

        return (
            self.job_count * (6 + self.machine_count)
            + self.machine_count * 6
            + 1
        )

    @property
    def observation_shape(self) -> tuple[int, ...]:
        """Return the expected observation space shape."""

        return (self.observation_size,)

    @property
    def action_count(self) -> int:
        """Return the expected number of discrete actions."""

        return self.job_count * self.machine_count

    @property
    def action_mask_shape(self) -> tuple[int, ...]:
        """Return the expected action mask shape."""

        return (self.action_count,)

    @property
    def scale_id(self) -> str:
        """Return the human-readable factory scale identifier."""

        return f"{self.job_count}x{self.machine_count}"

    def validate_model_dimensions(
        self,
        observation_shape: tuple[int, ...],
        action_count: int,
    ) -> None:
        """Reject incompatible model observation or action dimensions."""

        if tuple(observation_shape) != self.observation_shape:
            raise ValueError(
                f"Observation shape mismatch for {self.scale_id}: "
                f"expected {self.observation_shape}, "
                f"received {observation_shape}."
            )

        if action_count != self.action_count:
            raise ValueError(
                f"Action count mismatch for {self.scale_id}: "
                f"expected {self.action_count}, "
                f"received {action_count}."
            )
