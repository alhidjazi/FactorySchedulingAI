from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

PROTOCOL_VERSION = "1.0"


class SchedulerType(StrEnum):
    PPO = "PPO"
    FIFO = "FIFO"
    SPT = "SPT"
    EDD = "EDD"


class CommandType(StrEnum):
    PING = "ping"
    CONFIGURE = "configure"
    START = "start"
    PAUSE = "pause"
    RESUME = "resume"
    STEP = "step"
    STOP = "stop"
    RESET = "reset"
    GET_STATE = "get_state"
    SET_SPEED = "set_speed"


class EventType(StrEnum):
    CONNECTED = "connected"
    PONG = "pong"
    CONFIGURED = "configured"
    ACK = "ack"
    STATE_UPDATE = "state_update"
    AGENT_DECISION = "agent_decision"
    MACHINE_EVENT = "machine_event"
    KPI_UPDATE = "kpi_update"
    RUN_COMPLETED = "run_completed"
    ERROR = "error"


class SimulationStatus(StrEnum):
    IDLE = "idle"
    CONFIGURED = "configured"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    STOPPED = "stopped"
    ERROR = "error"


class BridgeModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )


class BreakdownConfig(BridgeModel):
    machine_id: str | None = None
    breakdown_time: float = Field(default=25.0, ge=0)
    repair_time: float = Field(default=5.0, gt=0)


class SetupConfig(BridgeModel):
    family_count: int = Field(default=3, ge=2, le=20)
    time_scale: float = Field(default=1.0, ge=0)


class ScenarioSettings(BridgeModel):
    scenario_id: str = Field(
        default="live_10x3",
        min_length=1,
        max_length=100,
    )

    seed: int = Field(
        default=42,
        ge=0,
        le=2**31 - 1,
    )

    job_count: int = Field(default=10, ge=1, le=100)
    machine_count: int = Field(default=3, ge=1, le=20)

    min_operations: int = Field(default=2, ge=1, le=20)
    max_operations: int = Field(default=4, ge=1, le=20)

    min_processing_time: int = Field(default=3, ge=1)
    max_processing_time: int = Field(default=12, ge=1)

    max_release_time: float = Field(default=20.0, ge=0)
    due_date_factor: float = Field(default=1.5, gt=0)

    processing_time_uncertainty: float = Field(
        default=0.0,
        ge=0,
        lt=1,
    )

    breakdown: BreakdownConfig | None = None
    setup: SetupConfig | None = None

    @model_validator(mode="after")
    def validate_scenario(self):
        if not self.scenario_id.strip():
            raise ValueError(
                "Scenario ID cannot be empty."
            )

        if self.max_operations < self.min_operations:
            raise ValueError(
                "max_operations must be >= min_operations."
            )

        if self.max_processing_time < self.min_processing_time:
            raise ValueError(
                "max_processing_time must be >= "
                "min_processing_time."
            )

        valid_machines = {
            f"M{i + 1}"
            for i in range(self.machine_count)
        }

        if (
            self.breakdown is not None
            and self.breakdown.machine_id is not None
            and self.breakdown.machine_id not in valid_machines
        ):
            raise ValueError(
                "Breakdown machine must belong to the scenario."
            )

        return self


class ConfigurePayload(BridgeModel):
    scheduler: SchedulerType = SchedulerType.PPO

    scenario: ScenarioSettings = Field(
        default_factory=ScenarioSettings
    )

    model_id: str = Field(
        default="protocol_seed42_50k",
        min_length=1,
        max_length=100,
    )

    deterministic: bool = True

    simulation_speed: float = Field(
        default=1.0,
        ge=0.1,
        le=20.0,
    )

    @model_validator(mode="after")
    def validate_model_compatibility(self):
        if self.scheduler == SchedulerType.PPO and (
            self.scenario.job_count != 10
            or self.scenario.machine_count != 3
        ):
            raise ValueError(
                "Current PPO models require a 10x3 scenario."
            )

        return self


class SpeedPayload(BridgeModel):
    simulation_speed: float = Field(
        ge=0.1,
        le=20.0,
    )


class ClientMessage(BridgeModel):
    type: CommandType

    protocol_version: Literal["1.0"] = PROTOCOL_VERSION

    request_id: str | None = Field(
        default=None,
        max_length=100,
    )

    payload: dict[str, Any] = Field(
        default_factory=dict
    )


class ServerMessage(BridgeModel):
    type: EventType

    protocol_version: Literal["1.0"] = PROTOCOL_VERSION

    request_id: str | None = None

    payload: dict[str, Any] = Field(
        default_factory=dict
    )


class ErrorPayload(BridgeModel):
    code: str
    message: str

    details: list[dict[str, Any]] = Field(
        default_factory=list
    )
