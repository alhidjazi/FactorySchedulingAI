from collections.abc import Callable
from typing import Any
from uuid import uuid4

from bridge.adapters.base import (
    AdapterStepResult,
    SchedulerAdapter,
)
from bridge.schemas import (
    ConfigurePayload,
    SimulationStatus,
    SpeedPayload,
)

AdapterFactory = Callable[
    [ConfigurePayload],
    SchedulerAdapter,
]


class SimulationControllerError(RuntimeError):
    """Raised when a simulation operation cannot be performed."""


class InvalidStateTransition(SimulationControllerError):
    """Raised when a command is invalid for the current state."""


class SimulationController:
    """Manage the lifecycle of an incremental simulation."""

    def __init__(
        self,
        adapter_factory: AdapterFactory,
    ):
        self._adapter_factory = adapter_factory
        self._adapter: SchedulerAdapter | None = None

        self._configuration: ConfigurePayload | None = None
        self._status = SimulationStatus.IDLE

        self._run_id: str | None = None
        self._step_count = 0
        self._decision_count = 0

        self._last_result: AdapterStepResult | None = None
        self._error_message: str | None = None

    @property
    def status(self) -> SimulationStatus:
        return self._status

    @property
    def configuration(self) -> ConfigurePayload | None:
        if self._configuration is None:
            return None

        return self._configuration.model_copy(deep=True)

    @property
    def adapter(self) -> SchedulerAdapter | None:
        return self._adapter

    @property
    def run_id(self) -> str | None:
        return self._run_id

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def decision_count(self) -> int:
        return self._decision_count

    @property
    def last_result(self) -> AdapterStepResult | None:
        return self._last_result

    @property
    def error_message(self) -> str | None:
        return self._error_message

    @property
    def current_time(self) -> float:
        if self._last_result is not None:
            return float(self._last_result.current_time)

        if self._adapter is not None:
            return float(self._adapter.engine.current_time)

        return 0.0

    @property
    def simulation_speed(self) -> float:
        if self._configuration is None:
            return 1.0

        return self._configuration.simulation_speed

    @property
    def is_active(self) -> bool:
        return self._status in (
            SimulationStatus.RUNNING,
            SimulationStatus.PAUSED,
        )

    @property
    def is_finished(self) -> bool:
        return self._status in (
            SimulationStatus.COMPLETED,
            SimulationStatus.STOPPED,
            SimulationStatus.ERROR,
        )

    def _require_status(
        self,
        command: str,
        *allowed: SimulationStatus,
    ) -> None:
        if self._status not in allowed:
            allowed_names = ", ".join(
                status.value for status in allowed
            )

            raise InvalidStateTransition(
                f"Cannot execute '{command}' while "
                f"simulation is '{self._status.value}'. "
                f"Allowed states: {allowed_names}."
            )

    def _release_adapter(self) -> None:
        adapter = self._adapter
        self._adapter = None

        if adapter is not None:
            adapter.close()

    def _clear_run(self) -> None:
        self._run_id = None
        self._step_count = 0
        self._decision_count = 0
        self._last_result = None
        self._error_message = None

    def _fail(self, error: Exception) -> None:
        self._status = SimulationStatus.ERROR
        self._error_message = str(error)

        try:
            self._release_adapter()
        except Exception as cleanup_error:  # noqa: BLE001
            self._error_message += (
                f"; cleanup failed: {cleanup_error}"
            )

    def configure(
        self,
        configuration: ConfigurePayload,
    ) -> None:
        self._require_status(
            "configure",
            SimulationStatus.IDLE,
            SimulationStatus.CONFIGURED,
            SimulationStatus.COMPLETED,
            SimulationStatus.STOPPED,
            SimulationStatus.ERROR,
        )

        try:
            self._release_adapter()
        except Exception as error:
            self._fail(error)
            raise SimulationControllerError(
                "Failed to release previous adapter."
            ) from error

        self._clear_run()

        self._configuration = configuration.model_copy(
            deep=True
        )

        self._status = SimulationStatus.CONFIGURED

    def start(self) -> None:
        self._require_status(
            "start",
            SimulationStatus.CONFIGURED,
        )

        if self._configuration is None:
            raise SimulationControllerError(
                "Simulation configuration is missing."
            )

        self._run_id = uuid4().hex

        try:
            self._adapter = self._adapter_factory(
                self._configuration.model_copy(deep=True)
            )

            self._adapter.initialize()

            if self._adapter.is_done:
                raise RuntimeError(
                    "Adapter ended during initialization."
                )

        except Exception as error:
            self._fail(error)

            raise SimulationControllerError(
                "Failed to initialize simulation."
            ) from error

        self._status = SimulationStatus.RUNNING

    def pause(self) -> None:
        self._require_status(
            "pause",
            SimulationStatus.RUNNING,
        )

        self._status = SimulationStatus.PAUSED

    def resume(self) -> None:
        self._require_status(
            "resume",
            SimulationStatus.PAUSED,
        )

        self._status = SimulationStatus.RUNNING

    def _advance(self) -> AdapterStepResult:
        if self._adapter is None:
            raise SimulationControllerError(
                "Simulation adapter is not initialized."
            )

        try:
            result = self._adapter.step()

            if result.current_time < result.previous_time:
                raise RuntimeError(
                    "Simulation time moved backwards."
                )

            if result.terminated and result.truncated:
                raise RuntimeError(
                    "Adapter reported conflicting terminal states."
                )

            if result.done != self._adapter.is_done:
                raise RuntimeError(
                    "Adapter completion state is inconsistent."
                )

            self._last_result = result
            self._step_count += 1
            self._decision_count += len(result.decisions)

            if result.truncated:
                self._status = SimulationStatus.ERROR

                self._error_message = str(
                    result.info.get(
                        "termination_reason",
                        "Simulation truncated.",
                    )
                )

            elif result.terminated:
                self._status = SimulationStatus.COMPLETED

            return result

        except Exception as error:
            self._fail(error)

            raise SimulationControllerError(
                "Simulation step failed."
            ) from error

    def tick(self) -> AdapterStepResult:
        """Advance one step during automatic execution."""

        self._require_status(
            "tick",
            SimulationStatus.RUNNING,
        )

        return self._advance()

    def step(self) -> AdapterStepResult:
        """Advance one step while paused."""

        self._require_status(
            "step",
            SimulationStatus.PAUSED,
        )

        return self._advance()

    def stop(self) -> None:
        self._require_status(
            "stop",
            SimulationStatus.RUNNING,
            SimulationStatus.PAUSED,
        )

        self._status = SimulationStatus.STOPPED

    def reset(self) -> None:
        try:
            self._release_adapter()
        except Exception as error:
            self._fail(error)

            raise SimulationControllerError(
                "Failed to reset simulation."
            ) from error

        self._configuration = None

        self._clear_run()

        self._status = SimulationStatus.IDLE

    def set_speed(self, speed: float) -> None:
        if self._configuration is None:
            raise SimulationControllerError(
                "Configure a scenario first."
            )

        validated = SpeedPayload(
            simulation_speed=speed
        )

        self._configuration = (
            self._configuration.model_copy(
                update={
                    "simulation_speed": (
                        validated.simulation_speed
                    ),
                }
            )
        )

    def get_state(self) -> dict[str, Any]:
        """Return the current controller state."""

        return {
            "run_id": self._run_id,
            "status": self._status.value,
            "simulation_ready": (
                self._adapter is not None
                and self._status
                in (
                    SimulationStatus.RUNNING,
                    SimulationStatus.PAUSED,
                    SimulationStatus.COMPLETED,
                    SimulationStatus.STOPPED,
                )
            ),
            "current_time": self.current_time,
            "simulation_speed": self.simulation_speed,
            "step_count": self._step_count,
            "decision_count": self._decision_count,
            "is_active": self.is_active,
            "is_finished": self.is_finished,
            "error_message": self._error_message,
            "configuration": (
                self._configuration.model_dump(mode="json")
                if self._configuration is not None
                else None
            ),
            "metrics": (
                self._last_result.metrics
                if self._last_result is not None
                else None
            ),
        }

    def close(self) -> None:
        """Release all simulation resources."""

        self.reset()
