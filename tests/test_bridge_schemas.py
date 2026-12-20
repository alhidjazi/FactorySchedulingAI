import pytest
from pydantic import ValidationError

from bridge.schemas import (
    ClientMessage,
    CommandType,
    ConfigurePayload,
    EventType,
    ScenarioSettings,
    SchedulerType,
    ServerMessage,
    SpeedPayload,
)


def test_default_configuration():
    config = ConfigurePayload()

    assert config.scheduler == SchedulerType.PPO
    assert config.scenario.job_count == 10
    assert config.scenario.machine_count == 3
    assert config.scenario.seed == 42


@pytest.mark.parametrize(
    "scheduler",
    ["PPO", "FIFO", "SPT", "EDD"],
)
def test_supported_schedulers(scheduler):
    config = ConfigurePayload(scheduler=scheduler)

    assert config.scheduler.value == scheduler


def test_invalid_scheduler():
    with pytest.raises(ValidationError):
        ConfigurePayload(scheduler="UNKNOWN")


def test_negative_seed():
    with pytest.raises(ValidationError):
        ScenarioSettings(seed=-1)


def test_invalid_job_count():
    with pytest.raises(ValidationError):
        ScenarioSettings(job_count=0)


def test_invalid_machine_count():
    with pytest.raises(ValidationError):
        ScenarioSettings(machine_count=0)


def test_invalid_operation_range():
    with pytest.raises(ValidationError):
        ScenarioSettings(
            min_operations=5,
            max_operations=2,
        )


def test_invalid_processing_time_range():
    with pytest.raises(ValidationError):
        ScenarioSettings(
            min_processing_time=12,
            max_processing_time=3,
        )


def test_invalid_uncertainty():
    with pytest.raises(ValidationError):
        ScenarioSettings(
            processing_time_uncertainty=1.0
        )


def test_invalid_breakdown_machine():
    with pytest.raises(ValidationError):
        ScenarioSettings(
            breakdown={
                "machine_id": "M99",
                "breakdown_time": 25,
                "repair_time": 5,
            }
        )


def test_invalid_repair_time():
    with pytest.raises(ValidationError):
        ScenarioSettings(
            breakdown={
                "machine_id": "M1",
                "repair_time": 0,
            }
        )


def test_valid_combined_scenario():
    scenario = ScenarioSettings(
        processing_time_uncertainty=0.2,
        breakdown={
            "machine_id": "M2",
            "breakdown_time": 25,
            "repair_time": 5,
        },
        setup={
            "family_count": 3,
            "time_scale": 1.0,
        },
    )

    assert scenario.breakdown.machine_id == "M2"
    assert scenario.setup.family_count == 3
    assert scenario.processing_time_uncertainty == 0.2



@pytest.mark.parametrize(
    "jobs,machines",
    [
        (10, 3),
        (25, 3),
        (50, 5),
        (100, 5),
    ],
)
def test_ppo_schema_accepts_valid_scale(jobs, machines):
    configuration = ConfigurePayload(
        scheduler=SchedulerType.PPO,
        scenario=ScenarioSettings(
            scenario_id=f"ppo_{jobs}x{machines}",
            job_count=jobs,
            machine_count=machines,
        ),
        model_id=f"test_model_{jobs}x{machines}",
    )

    assert configuration.scheduler == SchedulerType.PPO
    assert configuration.scenario.job_count == jobs
    assert configuration.scenario.machine_count == machines
    assert configuration.model_id == (
        f"test_model_{jobs}x{machines}"
    )



@pytest.mark.parametrize(
    "scheduler",
    ["FIFO", "SPT", "EDD"],
)
def test_baselines_accept_scaled_scenarios(scheduler):
    config = ConfigurePayload(
        scheduler=scheduler,
        scenario={
            "job_count": 20,
            "machine_count": 5,
        },
    )

    assert config.scenario.job_count == 20
    assert config.scenario.machine_count == 5


def test_valid_client_message():
    message = ClientMessage(
        type="configure",
        request_id="request-001",
        payload={"scheduler": "PPO"},
    )

    assert message.type == CommandType.CONFIGURE
    assert message.protocol_version == "1.0"


def test_invalid_command():
    with pytest.raises(ValidationError):
        ClientMessage(type="invalid_command")


def test_invalid_protocol_version():
    with pytest.raises(ValidationError):
        ClientMessage(
            type="ping",
            protocol_version="2.0",
        )


def test_server_message_serialization():
    message = ServerMessage(
        type=EventType.CONNECTED,
        payload={"simulation_ready": False},
    )

    data = message.model_dump(mode="json")

    assert data["type"] == "connected"
    assert data["protocol_version"] == "1.0"
    assert data["payload"]["simulation_ready"] is False


def test_unknown_fields_are_rejected():
    with pytest.raises(ValidationError):
        ScenarioSettings(unknown_field=True)


@pytest.mark.parametrize("speed", [0, -1, 21])
def test_invalid_speed(speed):
    with pytest.raises(ValidationError):
        SpeedPayload(simulation_speed=speed)


def test_non_finite_speed():
    with pytest.raises(ValidationError):
        SpeedPayload(simulation_speed=float("inf"))


def test_valid_speed():
    payload = SpeedPayload(simulation_speed=2.0)

    assert payload.simulation_speed == 2.0



@pytest.mark.parametrize(
    "jobs,machines",
    [
        (0, 3),
        (101, 5),
        (10, 0),
        (100, 21),
        (-1, 3),
        (50, -1),
    ],
)
def test_ppo_schema_rejects_invalid_scale(jobs, machines):
    with pytest.raises(ValidationError):
        ConfigurePayload(
            scheduler=SchedulerType.PPO,
            scenario={
                "job_count": jobs,
                "machine_count": machines,
            },
        )
