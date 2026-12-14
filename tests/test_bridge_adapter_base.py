import json

import pytest

from bridge.adapters.base import (
    AdapterStepResult,
    AgentDecision,
    SchedulerAdapter,
)
from bridge.schemas import SchedulerType


@pytest.fixture
def decision():
    return AgentDecision(
        scheduler=SchedulerType.PPO,
        simulation_time=1.74,
        job_id="J2",
        operation_id="J2_O1",
        machine_id="M3",
        action_index=5,
        action_mask=(
            False,
            False,
            False,
            True,
            True,
            True,
        ),
        valid_action_count=3,
        reward=-0.00302,
        cumulative_reward=-0.00302,
        observation=(0.0, 0.5, 1.0),
    )


def test_create_agent_decision(decision):
    assert decision.scheduler == SchedulerType.PPO
    assert decision.job_id == "J2"
    assert decision.machine_id == "M3"
    assert decision.action_index == 5


def test_agent_decision_serialization(decision):
    data = decision.to_dict()

    assert data["scheduler"] == "PPO"
    assert data["simulation_time"] == 1.74
    assert data["action_index"] == 5
    assert data["valid_action_count"] == 3
    assert isinstance(data["action_mask"], list)
    assert isinstance(data["observation"], list)

    json.dumps(data, allow_nan=False)


@pytest.mark.parametrize(
    "scheduler",
    [
        SchedulerType.FIFO,
        SchedulerType.SPT,
        SchedulerType.EDD,
    ],
)
def test_baseline_decision(scheduler):
    decision = AgentDecision(
        scheduler=scheduler,
        simulation_time=0.0,
        job_id="J1",
        operation_id="J1_O1",
        machine_id="M1",
    )

    data = decision.to_dict()

    assert data["scheduler"] == scheduler.value
    assert data["action_index"] is None
    assert data["action_mask"] is None
    assert data["reward"] is None
    assert data["observation"] is None


def test_step_result_elapsed_time():
    result = AdapterStepResult(
        previous_time=2.0,
        current_time=5.0,
    )

    assert result.elapsed_time == 3.0
    assert result.done is False


def test_zero_elapsed_time():
    result = AdapterStepResult(
        previous_time=5.0,
        current_time=5.0,
    )

    assert result.elapsed_time == 0.0


@pytest.mark.parametrize(
    ("terminated", "truncated", "expected"),
    [
        (False, False, False),
        (True, False, True),
        (False, True, True),
        (True, True, True),
    ],
)
def test_step_result_done(
    terminated,
    truncated,
    expected,
):
    result = AdapterStepResult(
        previous_time=0.0,
        current_time=10.0,
        terminated=terminated,
        truncated=truncated,
    )

    assert result.done is expected


def test_step_result_serialization(decision):
    result = AdapterStepResult(
        previous_time=1.74,
        current_time=3.25,
        decisions=(decision,),
        events=(
            {
                "time": 1.74,
                "event": "operation_started",
                "job_id": "J2",
                "operation_id": "J2_O1",
                "machine_id": "M3",
            },
        ),
    )

    data = result.to_dict()

    assert data["elapsed_time"] == pytest.approx(1.51)
    assert len(data["decisions"]) == 1
    assert len(data["events"]) == 1
    assert data["decisions"][0]["scheduler"] == "PPO"

    json.dumps(data, allow_nan=False)


def test_multiple_decisions(decision):
    result = AdapterStepResult(
        previous_time=0.0,
        current_time=1.0,
        decisions=(decision, decision),
    )

    assert len(result.to_dict()["decisions"]) == 2


def test_final_metrics():
    result = AdapterStepResult(
        previous_time=79.98,
        current_time=87.98,
        terminated=True,
        metrics={
            "makespan": 87.98,
            "total_tardiness": 276.48,
        },
    )

    assert result.done is True
    assert result.metrics["makespan"] == 87.98


def test_info_is_not_shared():
    first = AdapterStepResult(
        previous_time=0.0,
        current_time=1.0,
    )

    second = AdapterStepResult(
        previous_time=0.0,
        current_time=1.0,
    )

    first.info["test"] = True

    assert "test" not in second.info


def test_adapter_is_abstract():
    with pytest.raises(TypeError):
        SchedulerAdapter()
