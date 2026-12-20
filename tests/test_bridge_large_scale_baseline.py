"""Large-scale baseline adapter integration tests."""

import gc
import json
import weakref
from collections import Counter
from dataclasses import asdict
from math import fsum, isfinite

import pytest

from baselines.edd import EDDScheduler
from baselines.fifo import FIFOScheduler
from baselines.runner import SchedulingRunner
from baselines.spt import SPTScheduler
from bridge.adapters.base import AdapterStepResult
from bridge.adapters.baseline import BaselineAdapter
from bridge.scenario_factory import create_simulation
from bridge.schemas import (
    BreakdownConfig,
    ConfigurePayload,
    ScenarioSettings,
    SchedulerType,
    SetupConfig,
)
from factory_sim.enums import MachineStatus
from factory_sim.metrics import SimulationMetrics

# ============================================================
# Integration test configuration
# ============================================================

SCALES = [
    (10, 3),
    (25, 3),
    (50, 5),
    (100, 5),
]

SCHEDULERS = [
    SchedulerType.FIFO,
    SchedulerType.SPT,
    SchedulerType.EDD,
]

SCHEDULER_CLASSES = {
    SchedulerType.FIFO: FIFOScheduler,
    SchedulerType.SPT: SPTScheduler,
    SchedulerType.EDD: EDDScheduler,
}

CONDITIONS = [
    "control",
    "breakdown",
    "uncertainty",
    "setup",
    "combined",
]

RELEASE_WINDOWS = {
    (10, 3): 20.0,
    (25, 3): 30.0,
    (50, 5): 60.0,
    (100, 5): 120.0,
}

TEST_SEED = 42
MAX_STEPS = 10_000


# ============================================================
# Configuration helpers
# ============================================================


def make_configuration(
    jobs: int,
    machines: int,
    scheduler: SchedulerType,
    condition: str,
    seed: int = TEST_SEED,
) -> ConfigurePayload:
    """Create a deterministic large-scale configuration."""

    if condition not in CONDITIONS:
        raise ValueError(
            f"Unsupported condition: {condition}"
        )

    has_breakdown = condition in (
        "breakdown",
        "combined",
    )

    has_uncertainty = condition in (
        "uncertainty",
        "combined",
    )

    has_setup = condition in (
        "setup",
        "combined",
    )

    scenario = ScenarioSettings(
        scenario_id=(
            f"integration_{jobs}x{machines}_{condition}"
        ),
        seed=seed,
        job_count=jobs,
        machine_count=machines,
        min_operations=2,
        max_operations=4,
        min_processing_time=3,
        max_processing_time=12,
        max_release_time=RELEASE_WINDOWS[
            (jobs, machines)
        ],
        due_date_factor=1.5,
        processing_time_uncertainty=(
            0.20 if has_uncertainty else 0.0
        ),
        breakdown=(
            BreakdownConfig(
                machine_id="M1",
                breakdown_time=25.0,
                repair_time=5.0,
            )
            if has_breakdown
            else None
        ),
        setup=(
            SetupConfig(
                family_count=3,
                time_scale=1.0,
            )
            if has_setup
            else None
        ),
    )

    return ConfigurePayload(
        scheduler=scheduler,
        scenario=scenario,
        deterministic=True,
        simulation_speed=1.0,
    )


# ============================================================
# Execution helpers
# ============================================================


def execute_adapter(
    adapter: BaselineAdapter,
) -> list[AdapterStepResult]:
    """Execute an initialized adapter with a bounded step count."""

    results: list[AdapterStepResult] = []

    for _ in range(MAX_STEPS):
        if adapter.is_done:
            break

        result = adapter.step()
        results.append(result)

        assert not result.truncated, (
            "Baseline execution was unexpectedly truncated."
        )

        assert result.done == adapter.is_done

        if result.done:
            break

    assert adapter.is_done, (
        f"Execution exceeded {MAX_STEPS} steps."
    )

    assert results, (
        "Adapter did not produce any step results."
    )

    return results


# ============================================================
# Multi-scale execution validation
# ============================================================


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("scheduler", SCHEDULERS)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_scaled_baseline_execution(
    jobs,
    machines,
    scheduler,
    condition,
):
    """Verify complete baseline execution at every target scale."""

    configuration = make_configuration(
        jobs,
        machines,
        scheduler,
        condition,
    )

    adapter = BaselineAdapter(configuration)

    try:
        # ----------------------------------------------------
        # 1. Initialization
        # ----------------------------------------------------

        assert adapter.scheduler == scheduler
        assert not adapter.is_done

        adapter.initialize()

        engine = adapter.engine
        factory = engine.factory

        assert not adapter.is_done

        assert engine.current_time == 0.0

        assert len(factory.jobs) == jobs
        assert len(factory.machines) == machines

        assert set(factory.jobs) == {
            f"J{i + 1}" for i in range(jobs)
        }

        assert set(factory.machines) == {
            f"M{i + 1}" for i in range(machines)
        }

        # ----------------------------------------------------
        # 2. Execute the complete simulation
        # ----------------------------------------------------

        results = execute_adapter(adapter)

        final_result = results[-1]

        assert adapter.is_done
        assert final_result.done
        assert final_result.terminated
        assert not final_result.truncated

        # ----------------------------------------------------
        # 3. Validate simulation time progression
        # ----------------------------------------------------

        previous_time = 0.0

        for result in results:
            assert isinstance(
                result,
                AdapterStepResult,
            )

            assert isfinite(result.previous_time)
            assert isfinite(result.current_time)

            assert result.previous_time == pytest.approx(
                previous_time
            )

            assert (
                result.current_time
                >= result.previous_time
            )

            assert result.elapsed_time >= 0.0

            previous_time = result.current_time

        assert final_result.current_time > 0.0

        assert engine.current_time == pytest.approx(
            final_result.current_time
        )

        # ----------------------------------------------------
        # 4. Validate job completion
        # ----------------------------------------------------

        completed_jobs = [
            job
            for job in factory.jobs.values()
            if job.is_completed
        ]

        assert len(completed_jobs) == jobs

        # ----------------------------------------------------
        # 5. Validate terminal result contract
        # ----------------------------------------------------

        for result in results[:-1]:
            assert not result.done
            assert not result.terminated
            assert not result.truncated
            assert result.metrics is None

        assert final_result.metrics is not None

        expected_metric_keys = {
            "makespan",
            "mean_flow_time",
            "total_tardiness",
            "mean_tardiness",
            "machine_utilization",
            "overall_machine_utilization",
            "completion_times",
        }

        assert set(
            final_result.metrics
        ) == expected_metric_keys

        assert final_result.metrics["makespan"] > 0.0

        assert len(
            final_result.metrics["completion_times"]
        ) == jobs

        assert len(
            final_result.metrics["machine_utilization"]
        ) == machines

        # ----------------------------------------------------
        # 6. Validate terminal lifecycle protection
        # ----------------------------------------------------

        with pytest.raises(
            RuntimeError,
            match="already completed",
        ):
            adapter.step()

    finally:
        adapter.close()

    # --------------------------------------------------------
    # 7. Validate adapter cleanup
    # --------------------------------------------------------

    assert not adapter.is_done

    with pytest.raises(
        RuntimeError,
        match="not initialized",
    ):
        _ = adapter.engine

    with pytest.raises(
        RuntimeError,
        match="closed",
    ):
        adapter.step()

    # Repeated cleanup must be safe.
    adapter.close()


# ============================================================
# Job and operation completion validation
# ============================================================


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("scheduler", SCHEDULERS)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_scaled_job_operation_completion(
    jobs,
    machines,
    scheduler,
    condition,
):
    """Validate operation integrity and streamed execution data."""

    configuration = make_configuration(
        jobs,
        machines,
        scheduler,
        condition,
    )

    adapter = BaselineAdapter(configuration)

    try:
        adapter.initialize()

        engine = adapter.engine
        factory = engine.factory

        # ----------------------------------------------------
        # 1. Capture the expected workload before execution
        # ----------------------------------------------------

        expected_operations = {
            (job.job_id, operation.operation_id): operation
            for job in factory.jobs.values()
            for operation in job.operations
        }

        expected_count = len(expected_operations)

        assert expected_count >= jobs * 2
        assert expected_count <= jobs * 4

        # ----------------------------------------------------
        # 2. Execute the simulation
        # ----------------------------------------------------

        results = execute_adapter(adapter)

        assert results[-1].terminated
        assert not results[-1].truncated

        decisions = [
            decision
            for result in results
            for decision in result.decisions
        ]

        events = [
            event
            for result in results
            for event in result.events
        ]

        completion_events = [
            event
            for event in events
            if event["event"] == "operation_completed"
        ]

        # ----------------------------------------------------
        # 3. Validate operation counts
        # ----------------------------------------------------

        assert len(decisions) == expected_count
        assert len(completion_events) == expected_count

        decision_counts = Counter(
            (decision.job_id, decision.operation_id)
            for decision in decisions
        )

        completion_counts = Counter(
            (event["job_id"], event["operation_id"])
            for event in completion_events
        )

        expected_counts = Counter(
            expected_operations.keys()
        )

        assert decision_counts == expected_counts
        assert completion_counts == expected_counts

        # ----------------------------------------------------
        # 4. Index decisions and completion events
        # ----------------------------------------------------

        decision_by_operation = {
            (decision.job_id, decision.operation_id): decision
            for decision in decisions
        }

        completion_by_operation = {
            (event["job_id"], event["operation_id"]): event
            for event in completion_events
        }

        # ----------------------------------------------------
        # 5. Validate decision integrity
        # ----------------------------------------------------

        for key, decision in decision_by_operation.items():
            job = factory.jobs[decision.job_id]
            operation = expected_operations[key]

            assert decision.scheduler == scheduler

            assert decision.machine_id in factory.machines
            assert decision.machine_id in operation.eligible_machines

            assert isfinite(decision.simulation_time)

            assert decision.simulation_time >= (
                job.release_time - 1e-9
            )

            # Baseline decisions must not contain PPO data.

            assert decision.action_index is None
            assert decision.action_mask is None
            assert decision.valid_action_count is None
            assert decision.reward is None
            assert decision.cumulative_reward is None
            assert decision.observation is None

            completion = completion_by_operation[key]

            assert completion["machine_id"] == decision.machine_id

            assert completion["time"] > decision.simulation_time

        # ----------------------------------------------------
        # 6. Validate job operation precedence
        # ----------------------------------------------------

        for job in factory.jobs.values():
            assert job.is_completed

            previous_completion_time = job.release_time

            for operation in job.operations:
                key = (
                    job.job_id,
                    operation.operation_id,
                )

                decision = decision_by_operation[key]
                completion = completion_by_operation[key]

                assert decision.simulation_time >= (
                    previous_completion_time - 1e-9
                )

                assert completion["time"] > (
                    decision.simulation_time
                )

                previous_completion_time = completion["time"]

        # ----------------------------------------------------
        # 7. Validate chronological stream ordering
        # ----------------------------------------------------

        decision_times = [
            decision.simulation_time
            for decision in decisions
        ]

        event_times = [
            event["time"]
            for event in events
        ]

        assert decision_times == sorted(decision_times)
        assert event_times == sorted(event_times)

        assert events == engine.event_log

        # ----------------------------------------------------
        # 8. Validate incremental stream counters
        # ----------------------------------------------------

        streamed_decision_count = 0
        streamed_event_count = 0

        for result in results:
            streamed_decision_count += len(result.decisions)
            streamed_event_count += len(result.events)

            assert result.info["scheduler"] == scheduler.value

            assert result.info["decision_count"] == (
                streamed_decision_count
            )

            assert result.info["event_count"] == (
                streamed_event_count
            )

            for decision in result.decisions:
                assert result.previous_time <= (
                    decision.simulation_time
                ) <= result.current_time

        assert streamed_decision_count == expected_count
        assert streamed_event_count == len(engine.event_log)

        # ----------------------------------------------------
        # 9. Validate final job completion timestamps
        # ----------------------------------------------------

        metrics = results[-1].metrics

        assert metrics is not None

        completion_times = metrics["completion_times"]

        assert set(completion_times) == set(factory.jobs)

        for job in factory.jobs.values():
            final_operation = job.operations[-1]

            key = (
                job.job_id,
                final_operation.operation_id,
            )

            expected_completion_time = (
                completion_by_operation[key]["time"]
            )

            assert completion_times[job.job_id] == pytest.approx(
                expected_completion_time
            )

        # ----------------------------------------------------
        # 10. Validate JSON serialization for live clients
        # ----------------------------------------------------

        for result in results:
            payload = result.to_dict()

            encoded = json.dumps(
                payload,
                allow_nan=False,
            )

            decoded = json.loads(encoded)

            assert decoded["done"] == result.done
            assert decoded["terminated"] == result.terminated
            assert decoded["truncated"] == result.truncated

            assert decoded["current_time"] == result.current_time

            assert len(decoded["decisions"]) == len(result.decisions)
            assert len(decoded["events"]) == len(result.events)

            assert decoded["metrics"] == result.metrics

    finally:
        adapter.close()


# ============================================================
# Independent KPI validation
# ============================================================

KPI_REL_TOLERANCE = 1e-9
KPI_ABS_TOLERANCE = 1e-8


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("scheduler", SCHEDULERS)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_scaled_independent_kpi_validation(
    jobs,
    machines,
    scheduler,
    condition,
):
    """Recalculate terminal KPIs independently from raw events."""

    configuration = make_configuration(
        jobs,
        machines,
        scheduler,
        condition,
    )

    adapter = BaselineAdapter(configuration)

    try:
        adapter.initialize()

        engine = adapter.engine
        factory = engine.factory

        # ----------------------------------------------------
        # 1. Capture workload data before execution
        # ----------------------------------------------------

        release_times = {
            job.job_id: job.release_time
            for job in factory.jobs.values()
        }

        due_dates = {
            job.job_id: job.due_date
            for job in factory.jobs.values()
        }

        operations = {
            (job.job_id, operation.operation_id): operation
            for job in factory.jobs.values()
            for operation in job.operations
        }

        final_operations = {
            job.job_id: job.operations[-1].operation_id
            for job in factory.jobs.values()
        }

        machine_ids = tuple(factory.machines)

        # Capture realized processing durations independently
        # of terminal machine counters.

        realized_durations = {
            (job_id, operation_id, machine_id):
                engine.get_realized_processing_time(
                    operation,
                    machine_id,
                )
            for (job_id, operation_id), operation
            in operations.items()
            for machine_id in operation.eligible_machines
        }

        # ----------------------------------------------------
        # 2. Execute the complete simulation
        # ----------------------------------------------------

        results = execute_adapter(adapter)

        final_result = results[-1]

        assert final_result.terminated
        assert not final_result.truncated
        assert final_result.metrics is not None

        metrics = final_result.metrics

        # ----------------------------------------------------
        # 3. Extract raw completion events
        # ----------------------------------------------------

        completion_events = [
            event
            for result in results
            for event in result.events
            if event["event"] == "operation_completed"
        ]

        assert len(completion_events) == len(operations)

        completion_by_operation = {
            (event["job_id"], event["operation_id"]): event
            for event in completion_events
        }

        assert set(completion_by_operation) == set(operations)

        # ----------------------------------------------------
        # 4. Independent job completion timestamps
        # ----------------------------------------------------

        completion_times = {
            job_id: float(
                completion_by_operation[
                    (job_id, operation_id)
                ]["time"]
            )
            for job_id, operation_id
            in final_operations.items()
        }

        assert len(completion_times) == jobs

        for job_id, completion_time in completion_times.items():
            assert isfinite(completion_time)

            assert completion_time >= release_times[job_id]

        # ----------------------------------------------------
        # 5. Independent makespan
        # ----------------------------------------------------

        expected_makespan = max(
            completion_times.values()
        )

        assert isfinite(expected_makespan)
        assert expected_makespan > 0.0

        # ----------------------------------------------------
        # 6. Independent flow time
        # ----------------------------------------------------

        flow_times = {
            job_id: (
                completion_time - release_times[job_id]
            )
            for job_id, completion_time
            in completion_times.items()
        }

        assert all(
            isfinite(value) and value >= 0.0
            for value in flow_times.values()
        )

        expected_mean_flow_time = (
            fsum(flow_times.values()) / jobs
        )

        # ----------------------------------------------------
        # 7. Independent tardiness
        # ----------------------------------------------------

        tardiness = {
            job_id: max(
                0.0,
                completion_time - due_dates[job_id],
            )
            for job_id, completion_time
            in completion_times.items()
        }

        expected_total_tardiness = fsum(
            tardiness.values()
        )

        expected_mean_tardiness = (
            expected_total_tardiness / jobs
        )

        # ----------------------------------------------------
        # 8. Independent productive machine time
        # ----------------------------------------------------

        machine_processing_times = {
            machine_id: []
            for machine_id in machine_ids
        }

        for event in completion_events:
            machine_id = event["machine_id"]

            key = (
                event["job_id"],
                event["operation_id"],
                machine_id,
            )

            assert machine_id in machine_processing_times
            assert key in realized_durations

            duration = realized_durations[key]

            assert isfinite(duration)
            assert duration > 0.0

            machine_processing_times[machine_id].append(
                duration
            )

        expected_busy_times = {
            machine_id: fsum(durations)
            for machine_id, durations
            in machine_processing_times.items()
        }

        # ----------------------------------------------------
        # 9. Independent machine utilization
        # ----------------------------------------------------

        expected_machine_utilization = {
            machine_id: (
                busy_time / expected_makespan * 100.0
            )
            for machine_id, busy_time
            in expected_busy_times.items()
        }

        expected_overall_utilization = (
            fsum(expected_machine_utilization.values())
            / machines
        )

        # ----------------------------------------------------
        # 10. Validate scalar KPI values
        # ----------------------------------------------------

        expected_scalar_metrics = {
            "makespan": expected_makespan,
            "mean_flow_time": expected_mean_flow_time,
            "total_tardiness": expected_total_tardiness,
            "mean_tardiness": expected_mean_tardiness,
            "overall_machine_utilization":
                expected_overall_utilization,
        }

        for metric_name, expected_value in (
            expected_scalar_metrics.items()
        ):
            actual_value = metrics[metric_name]

            assert isfinite(actual_value), metric_name
            assert actual_value >= 0.0, metric_name

            assert actual_value == pytest.approx(
                expected_value,
                rel=KPI_REL_TOLERANCE,
                abs=KPI_ABS_TOLERANCE,
            ), (
                f"{metric_name}: "
                f"expected={expected_value}, "
                f"actual={actual_value}"
            )

        # ----------------------------------------------------
        # 11. Validate per-job completion timestamps
        # ----------------------------------------------------

        assert set(metrics["completion_times"]) == set(
            completion_times
        )

        for job_id, expected_time in completion_times.items():
            actual_time = metrics["completion_times"][job_id]

            assert actual_time == pytest.approx(
                expected_time,
                rel=KPI_REL_TOLERANCE,
                abs=KPI_ABS_TOLERANCE,
            )

        # ----------------------------------------------------
        # 12. Validate per-machine utilization
        # ----------------------------------------------------

        assert set(metrics["machine_utilization"]) == set(
            machine_ids
        )

        for machine_id in machine_ids:
            actual_utilization = (
                metrics["machine_utilization"][machine_id]
            )

            expected_utilization = (
                expected_machine_utilization[machine_id]
            )

            assert isfinite(actual_utilization)

            assert (
                -KPI_ABS_TOLERANCE
                <= actual_utilization
                <= 100.0 + KPI_ABS_TOLERANCE
            )

            assert actual_utilization == pytest.approx(
                expected_utilization,
                rel=KPI_REL_TOLERANCE,
                abs=KPI_ABS_TOLERANCE,
            )

            # Cross-check the production machine counter
            # against independently accumulated durations.

            machine = factory.machines[machine_id]

            assert machine.total_busy_time == pytest.approx(
                expected_busy_times[machine_id],
                rel=KPI_REL_TOLERANCE,
                abs=KPI_ABS_TOLERANCE,
            )

        # ----------------------------------------------------
        # 13. Validate mathematical KPI invariants
        # ----------------------------------------------------

        assert (
            metrics["mean_flow_time"]
            <= expected_makespan + KPI_ABS_TOLERANCE
        )

        assert (
            metrics["mean_tardiness"]
            <= metrics["mean_flow_time"] + KPI_ABS_TOLERANCE
        )

        assert (
            metrics["mean_tardiness"] * jobs
            == pytest.approx(
                metrics["total_tardiness"],
                rel=KPI_REL_TOLERANCE,
                abs=KPI_ABS_TOLERANCE,
            )
        )

        assert (
            -KPI_ABS_TOLERANCE
            <= metrics["overall_machine_utilization"]
            <= 100.0 + KPI_ABS_TOLERANCE
        )

        total_productive_time = fsum(
            expected_busy_times.values()
        )

        total_capacity = expected_makespan * machines

        assert total_productive_time <= (
            total_capacity + KPI_ABS_TOLERANCE
        )

        assert metrics[
            "overall_machine_utilization"
        ] == pytest.approx(
            total_productive_time / total_capacity * 100.0,
            rel=KPI_REL_TOLERANCE,
            abs=KPI_ABS_TOLERANCE,
        )

    finally:
        adapter.close()


# ============================================================
# Event-based machine resource reconstruction
# ============================================================

RESOURCE_STATES = (
    "idle",
    "busy",
    "setup",
    "down",
)

RESOURCE_EVENTS = {
    "setup_started",
    "setup_completed",
    "operation_started",
    "operation_completed",
    "machine_breakdown",
    "repair_started",
    "repair_completed",
}


def reconstruct_machine_resources(
    events,
    machine_id,
    makespan,
):
    """Reconstruct machine state durations from raw events."""

    durations = dict.fromkeys(RESOURCE_STATES, 0.0)

    state = "idle"
    state_before_down = None

    active_operation = None
    repair_active = False

    previous_time = 0.0

    machine_events = [
        event
        for event in events
        if event["machine_id"] == machine_id
        and event["event"] in RESOURCE_EVENTS
    ]

    for event in machine_events:
        event_time = float(event["time"])
        event_type = event["event"]

        assert isfinite(event_time)

        assert event_time >= previous_time - KPI_ABS_TOLERANCE

        # Resource accounting is restricted to the
        # makespan observation horizon.

        if event_time > makespan:
            break

        elapsed = max(
            0.0,
            event_time - previous_time,
        )

        durations[state] += elapsed

        operation_key = (
            event["job_id"],
            event["operation_id"],
        )

        if event_type == "setup_started":
            assert state == "idle"
            assert active_operation is None

            state = "setup"
            active_operation = operation_key

        elif event_type == "setup_completed":
            assert state == "setup"
            assert active_operation == operation_key

            state = "idle"
            active_operation = None

        elif event_type == "operation_started":
            assert state == "idle"
            assert active_operation is None

            state = "busy"
            active_operation = operation_key

        elif event_type == "operation_completed":
            assert state == "busy"
            assert active_operation == operation_key

            state = "idle"
            active_operation = None

        elif event_type == "machine_breakdown":
            assert state in ("idle", "busy", "setup")
            assert state_before_down is None
            assert not repair_active

            if state in ("busy", "setup"):
                assert active_operation == operation_key

            state_before_down = state
            state = "down"

        elif event_type == "repair_started":
            assert state == "down"
            assert state_before_down is not None
            assert not repair_active

            repair_active = True

        elif event_type == "repair_completed":
            assert state == "down"
            assert state_before_down is not None
            assert repair_active

            state = state_before_down
            state_before_down = None
            repair_active = False

        previous_time = event_time

    remaining_time = makespan - previous_time

    assert remaining_time >= -KPI_ABS_TOLERANCE

    durations[state] += max(
        0.0,
        remaining_time,
    )

    return durations, state


# ============================================================
# Large-scale machine resource accounting
# ============================================================


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("scheduler", SCHEDULERS)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_scaled_machine_resource_accounting(
    jobs,
    machines,
    scheduler,
    condition,
):
    """Validate machine capacity using independent event timelines."""

    configuration = make_configuration(
        jobs,
        machines,
        scheduler,
        condition,
    )

    adapter = BaselineAdapter(configuration)

    try:
        adapter.initialize()

        engine = adapter.engine
        factory = engine.factory

        operations = {
            (job.job_id, operation.operation_id): operation
            for job in factory.jobs.values()
            for operation in job.operations
        }

        # ----------------------------------------------------
        # 1. Execute the complete simulation
        # ----------------------------------------------------

        results = execute_adapter(adapter)

        final_result = results[-1]

        assert final_result.terminated
        assert not final_result.truncated
        assert final_result.metrics is not None

        metrics = final_result.metrics
        makespan = metrics["makespan"]

        assert isfinite(makespan)
        assert makespan > 0.0

        events = [
            event
            for result in results
            for event in result.events
        ]

        assert events == engine.event_log

        # ----------------------------------------------------
        # 2. Reconstruct every machine timeline
        # ----------------------------------------------------

        reconstructed = {}

        for machine_id, machine in factory.machines.items():
            durations, final_state = reconstruct_machine_resources(
                events,
                machine_id,
                makespan,
            )

            reconstructed[machine_id] = durations

            assert set(durations) == set(RESOURCE_STATES)

            for state, duration in durations.items():
                assert isfinite(duration), (
                    machine_id,
                    state,
                )

                assert duration >= 0.0

                assert duration <= (
                    makespan + KPI_ABS_TOLERANCE
                )

            # ------------------------------------------------
            # 3. Validate per-machine capacity
            # ------------------------------------------------

            assert fsum(durations.values()) == pytest.approx(
                makespan,
                rel=KPI_REL_TOLERANCE,
                abs=KPI_ABS_TOLERANCE,
            )

            # ------------------------------------------------
            # 4. Compare independently reconstructed counters
            # ------------------------------------------------

            assert machine.total_busy_time == pytest.approx(
                durations["busy"],
                rel=KPI_REL_TOLERANCE,
                abs=KPI_ABS_TOLERANCE,
            )

            assert machine.total_setup_time == pytest.approx(
                durations["setup"],
                rel=KPI_REL_TOLERANCE,
                abs=KPI_ABS_TOLERANCE,
            )

            # The production downtime counter records
            # completed repairs. A repair extending beyond
            # makespan must be clipped for capacity accounting.

            breakdown = configuration.scenario.breakdown

            expected_down_time = 0.0

            if (
                breakdown is not None
                and breakdown.machine_id == machine_id
            ):
                expected_down_time = max(
                    0.0,
                    min(
                        makespan,
                        breakdown.breakdown_time
                        + breakdown.repair_time,
                    )
                    - breakdown.breakdown_time,
                )

            assert durations["down"] == pytest.approx(
                expected_down_time,
                rel=KPI_REL_TOLERANCE,
                abs=KPI_ABS_TOLERANCE,
            )

            # Independently calculate completed repair time
            # from matched breakdown/repair events.

            breakdown_started = None
            completed_repairs = []

            for event in events:
                if event["machine_id"] != machine_id:
                    continue

                if event["event"] == "machine_breakdown":
                    assert breakdown_started is None
                    breakdown_started = event["time"]

                elif event["event"] == "repair_completed":
                    assert breakdown_started is not None

                    completed_repairs.append(
                        event["time"] - breakdown_started
                    )

                    breakdown_started = None

            assert machine.total_down_time == pytest.approx(
                fsum(completed_repairs),
                rel=KPI_REL_TOLERANCE,
                abs=KPI_ABS_TOLERANCE,
            )

            # ------------------------------------------------
            # 5. Validate independent idle accounting
            # ------------------------------------------------

            expected_idle_time = (
                makespan
                - machine.total_busy_time
                - machine.total_setup_time
                - expected_down_time
            )

            assert expected_idle_time >= -KPI_ABS_TOLERANCE

            assert durations["idle"] == pytest.approx(
                expected_idle_time,
                rel=KPI_REL_TOLERANCE,
                abs=KPI_ABS_TOLERANCE,
            )

            # ------------------------------------------------
            # 6. Validate disabled robustness mechanisms
            # ------------------------------------------------

            if condition not in ("setup", "combined"):
                assert durations["setup"] == 0.0
                assert machine.total_setup_time == 0.0

            if condition not in ("breakdown", "combined"):
                assert durations["down"] == 0.0
                assert machine.total_down_time == 0.0

            # ------------------------------------------------
            # 7. Validate productive utilization
            # ------------------------------------------------

            expected_utilization = (
                durations["busy"] / makespan * 100.0
            )

            assert metrics["machine_utilization"][
                machine_id
            ] == pytest.approx(
                expected_utilization,
                rel=KPI_REL_TOLERANCE,
                abs=KPI_ABS_TOLERANCE,
            )

            # ------------------------------------------------
            # 8. Validate terminal machine state
            # ------------------------------------------------

            assert final_state in ("idle", "down")

            assert machine.current_job_id is None
            assert machine.current_operation_id is None

            if machine.status == MachineStatus.IDLE:
                assert machine.is_available
                assert machine.status_before_down is None

            else:
                # A fixed outage may still be active when
                # the last job completes.

                assert machine.status == MachineStatus.DOWN
                assert not machine.is_available
                assert machine.status_before_down == (
                    MachineStatus.IDLE
                )

        # ----------------------------------------------------
        # 9. Independently validate setup transition durations
        # ----------------------------------------------------

        expected_setup_times = {
            machine_id: []
            for machine_id in factory.machines
        }

        previous_families = dict.fromkeys(
            factory.machines,
            None,
        )

        expected_setup_operations = Counter()

        for event in events:
            if event["event"] != "operation_started":
                continue

            machine_id = event["machine_id"]

            operation = operations[
                (
                    event["job_id"],
                    event["operation_id"],
                )
            ]

            previous_family = previous_families[machine_id]
            next_family = operation.setup_family

            setup_time = engine.get_setup_time(
                machine_id,
                previous_family,
                next_family,
            )

            assert isfinite(setup_time)
            assert setup_time >= 0.0

            expected_setup_times[machine_id].append(
                setup_time
            )

            if setup_time > 0.0:
                expected_setup_operations[
                    (
                        machine_id,
                        event["job_id"],
                        event["operation_id"],
                    )
                ] += 1

            previous_families[machine_id] = next_family

        setup_started = Counter(
            (
                event["machine_id"],
                event["job_id"],
                event["operation_id"],
            )
            for event in events
            if event["event"] == "setup_started"
        )

        setup_completed = Counter(
            (
                event["machine_id"],
                event["job_id"],
                event["operation_id"],
            )
            for event in events
            if event["event"] == "setup_completed"
        )

        assert setup_started == expected_setup_operations
        assert setup_completed == expected_setup_operations

        for machine_id in factory.machines:
            expected_setup_time = fsum(
                expected_setup_times[machine_id]
            )

            assert reconstructed[machine_id][
                "setup"
            ] == pytest.approx(
                expected_setup_time,
                rel=KPI_REL_TOLERANCE,
                abs=KPI_ABS_TOLERANCE,
            )

        # ----------------------------------------------------
        # 10. Validate global factory capacity
        # ----------------------------------------------------

        global_resources = {
            state: fsum(
                durations[state]
                for durations in reconstructed.values()
            )
            for state in RESOURCE_STATES
        }

        expected_capacity = makespan * machines

        assert fsum(
            global_resources.values()
        ) == pytest.approx(
            expected_capacity,
            rel=KPI_REL_TOLERANCE,
            abs=KPI_ABS_TOLERANCE,
        )

        assert metrics[
            "overall_machine_utilization"
        ] == pytest.approx(
            global_resources["busy"]
            / expected_capacity
            * 100.0,
            rel=KPI_REL_TOLERANCE,
            abs=KPI_ABS_TOLERANCE,
        )

        assert all(
            job.is_completed
            for job in factory.jobs.values()
        )

        # Completed jobs must not retain reservations.

        assert not engine._reserved_jobs
        assert not engine._reserved_machines

    finally:
        adapter.close()


# ============================================================
# Batch vs incremental equivalence helpers
# ============================================================


def capture_workload_signature(engine):
    """Capture nominal and realized workload before execution."""

    factory = engine.factory

    return {
        "machines": tuple(factory.machines),
        "jobs": {
            job_id: {
                "release_time": job.release_time,
                "due_date": job.due_date,
                "operations": [
                    {
                        "operation_id": operation.operation_id,
                        "setup_family": operation.setup_family,
                        "processing_times": dict(
                            operation.processing_times
                        ),
                        "realized_processing_times": {
                            machine_id: (
                                engine.get_realized_processing_time(
                                    operation,
                                    machine_id,
                                )
                            )
                            for machine_id in operation.processing_times
                        },
                    }
                    for operation in job.operations
                ],
            }
            for job_id, job in factory.jobs.items()
        },
    }


def capture_setup_signature(engine):
    """Capture machine-specific setup transition durations."""

    families = {
        operation.setup_family
        for job in engine.factory.jobs.values()
        for operation in job.operations
        if operation.setup_family is not None
    }

    return {
        (machine_id, previous_family, next_family): (
            engine.get_setup_time(
                machine_id,
                previous_family,
                next_family,
            )
        )
        for machine_id in engine.factory.machines
        for previous_family in (None, *sorted(families))
        for next_family in sorted(families)
    }


def capture_machine_signature(engine):
    """Capture machine lifecycle state and resource counters."""

    return {
        machine_id: {
            "status": machine.status,
            "is_available": machine.is_available,
            "current_job_id": machine.current_job_id,
            "current_operation_id": machine.current_operation_id,
            "current_setup_family": machine.current_setup_family,
            "status_before_down": machine.status_before_down,
            "total_busy_time": machine.total_busy_time,
            "total_setup_time": machine.total_setup_time,
            "total_down_time": machine.total_down_time,
        }
        for machine_id, machine in engine.factory.machines.items()
    }


def capture_job_signature(engine):
    """Capture terminal job completion state."""

    return {
        job_id: {
            "is_completed": job.is_completed,
            "current_operation": (
                job.current_operation.operation_id
                if job.current_operation is not None
                else None
            ),
        }
        for job_id, job in engine.factory.jobs.items()
    }


# ============================================================
# Large-scale batch vs incremental equivalence
# ============================================================


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("scheduler", SCHEDULERS)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_scaled_batch_incremental_equivalence(
    jobs,
    machines,
    scheduler,
    condition,
):
    """Verify identical batch and live adapter outcomes."""

    configuration = make_configuration(
        jobs,
        machines,
        scheduler,
        condition,
    )

    original_configuration = configuration.model_dump(
        mode="json"
    )

    # --------------------------------------------------------
    # 1. Create independent batch execution
    # --------------------------------------------------------

    batch_engine = create_simulation(
        configuration.scenario
    )

    batch_runner = SchedulingRunner(
        engine=batch_engine,
        scheduler=SCHEDULER_CLASSES[scheduler](),
    )

    # --------------------------------------------------------
    # 2. Create independent incremental execution
    # --------------------------------------------------------

    adapter = BaselineAdapter(configuration)

    try:
        adapter.initialize()

        incremental_engine = adapter.engine

        assert adapter.scheduler == scheduler

        assert not batch_runner.is_done
        assert not adapter.is_done

        # ----------------------------------------------------
        # 3. Validate engine isolation
        # ----------------------------------------------------

        assert batch_engine is not incremental_engine

        assert (
            batch_engine.factory
            is not incremental_engine.factory
        )

        assert (
            batch_engine.env
            is not incremental_engine.env
        )

        assert (
            batch_engine.event_log
            is not incremental_engine.event_log
        )

        assert batch_engine.current_time == 0.0
        assert incremental_engine.current_time == 0.0

        assert len(batch_engine.factory.jobs) == jobs
        assert len(incremental_engine.factory.jobs) == jobs

        assert len(batch_engine.factory.machines) == machines
        assert len(incremental_engine.factory.machines) == machines

        for job_id, batch_job in batch_engine.factory.jobs.items():
            incremental_job = (
                incremental_engine.factory.jobs[job_id]
            )

            assert batch_job is not incremental_job

            assert len(batch_job.operations) == len(
                incremental_job.operations
            )

            for batch_op, incremental_op in zip(
                batch_job.operations,
                incremental_job.operations,
                strict=True,
            ):
                assert batch_op is not incremental_op

        for machine_id, batch_machine in (
            batch_engine.factory.machines.items()
        ):
            assert batch_machine is not (
                incremental_engine.factory.machines[
                    machine_id
                ]
            )

        # ----------------------------------------------------
        # 4. Validate identical initial workload
        # ----------------------------------------------------

        assert capture_workload_signature(
            batch_engine
        ) == capture_workload_signature(
            incremental_engine
        )

        assert capture_setup_signature(
            batch_engine
        ) == capture_setup_signature(
            incremental_engine
        )

        assert capture_machine_signature(
            batch_engine
        ) == capture_machine_signature(
            incremental_engine
        )

        assert capture_job_signature(
            batch_engine
        ) == capture_job_signature(
            incremental_engine
        )

        assert (
            batch_engine.event_log
            == incremental_engine.event_log
        )

        expected_operation_count = sum(
            len(job.operations)
            for job in batch_engine.factory.jobs.values()
        )

        initial_incremental_workload = (
            capture_workload_signature(incremental_engine)
        )

        initial_incremental_machines = (
            capture_machine_signature(incremental_engine)
        )

        initial_incremental_jobs = (
            capture_job_signature(incremental_engine)
        )

        # ----------------------------------------------------
        # 5. Execute batch simulation
        # ----------------------------------------------------

        batch_runner.run()

        assert batch_runner.is_done

        assert all(
            job.is_completed
            for job in batch_engine.factory.jobs.values()
        )

        assert batch_engine.current_time > 0.0

        # Batch execution must not mutate the live engine.

        assert incremental_engine.current_time == 0.0

        assert not adapter.is_done

        assert capture_workload_signature(
            incremental_engine
        ) == initial_incremental_workload

        assert capture_machine_signature(
            incremental_engine
        ) == initial_incremental_machines

        assert capture_job_signature(
            incremental_engine
        ) == initial_incremental_jobs

        batch_metrics = asdict(
            SimulationMetrics.calculate(batch_engine)
        )

        # ----------------------------------------------------
        # 6. Execute incremental simulation
        # ----------------------------------------------------

        results = execute_adapter(adapter)

        final_result = results[-1]

        assert adapter.is_done

        assert final_result.done
        assert final_result.terminated
        assert not final_result.truncated
        assert final_result.metrics is not None

        assert all(
            job.is_completed
            for job in incremental_engine.factory.jobs.values()
        )

        # ----------------------------------------------------
        # 7. Validate simulation time
        # ----------------------------------------------------

        assert (
            incremental_engine.current_time
            == batch_engine.current_time
        )

        assert (
            final_result.current_time
            == batch_engine.current_time
        )

        # ----------------------------------------------------
        # 8. Validate decision stream equivalence
        # ----------------------------------------------------

        batch_decisions = [
            (
                record.simulation_time,
                record.decision.job_id,
                record.decision.operation_id,
                record.decision.machine_id,
            )
            for record in batch_runner.decision_history
        ]

        incremental_decisions = [
            (
                decision.simulation_time,
                decision.job_id,
                decision.operation_id,
                decision.machine_id,
            )
            for result in results
            for decision in result.decisions
        ]

        assert (
            batch_runner.decision_count
            == expected_operation_count
        )

        assert (
            len(batch_decisions)
            == expected_operation_count
        )

        assert (
            len(incremental_decisions)
            == expected_operation_count
        )

        assert incremental_decisions == batch_decisions

        assert all(
            decision.scheduler == scheduler
            for result in results
            for decision in result.decisions
        )

        # ----------------------------------------------------
        # 9. Validate complete event stream
        # ----------------------------------------------------

        streamed_events = [
            event
            for result in results
            for event in result.events
        ]

        assert streamed_events == incremental_engine.event_log

        assert (
            incremental_engine.event_log
            == batch_engine.event_log
        )

        assert len(streamed_events) == len(
            batch_engine.event_log
        )

        assert sum(
            event["event"] == "operation_completed"
            for event in streamed_events
        ) == expected_operation_count

        # ----------------------------------------------------
        # 10. Validate exact KPI equivalence
        # ----------------------------------------------------

        incremental_metrics = asdict(
            SimulationMetrics.calculate(incremental_engine)
        )

        assert final_result.metrics == batch_metrics

        assert incremental_metrics == batch_metrics

        assert set(batch_metrics) == {
            "makespan",
            "mean_flow_time",
            "total_tardiness",
            "mean_tardiness",
            "machine_utilization",
            "overall_machine_utilization",
            "completion_times",
        }

        # ----------------------------------------------------
        # 11. Validate terminal job state
        # ----------------------------------------------------

        assert capture_job_signature(
            incremental_engine
        ) == capture_job_signature(
            batch_engine
        )

        for job in incremental_engine.factory.jobs.values():
            assert job.is_completed
            assert job.current_operation is None

        # ----------------------------------------------------
        # 12. Validate terminal machine state
        # ----------------------------------------------------

        assert capture_machine_signature(
            incremental_engine
        ) == capture_machine_signature(
            batch_engine
        )

        # ----------------------------------------------------
        # 13. Validate resource accounting equivalence
        # ----------------------------------------------------

        makespan = batch_metrics["makespan"]

        for machine_id in batch_engine.factory.machines:
            batch_resources, batch_state = (
                reconstruct_machine_resources(
                    batch_engine.event_log,
                    machine_id,
                    makespan,
                )
            )

            incremental_resources, incremental_state = (
                reconstruct_machine_resources(
                    streamed_events,
                    machine_id,
                    makespan,
                )
            )

            assert incremental_resources == batch_resources

            assert incremental_state == batch_state

            assert fsum(
                incremental_resources.values()
            ) == pytest.approx(
                makespan,
                rel=KPI_REL_TOLERANCE,
                abs=KPI_ABS_TOLERANCE,
            )

        # ----------------------------------------------------
        # 14. Validate resource reservation cleanup
        # ----------------------------------------------------

        assert not batch_engine._reserved_jobs
        assert not batch_engine._reserved_machines

        assert not incremental_engine._reserved_jobs
        assert not incremental_engine._reserved_machines

        # ----------------------------------------------------
        # 15. Validate configuration integrity
        # ----------------------------------------------------

        assert configuration.model_dump(
            mode="json"
        ) == original_configuration

    finally:
        adapter.close()

# ============================================================
# Large-scale adapter lifecycle and resource cleanup
# ============================================================


LIFECYCLE_CONDITIONS = [
    "control",
    "combined",
]

LIFECYCLE_REPEAT_COUNT = 3


def assert_closed_adapter(
    adapter: BaselineAdapter,
    scheduler: SchedulerType,
) -> None:
    """Verify the permanent closed-state contract."""

    assert adapter._engine is None
    assert adapter._runner is None

    assert not adapter._initialized
    assert adapter._closed
    assert not adapter.is_done

    assert adapter.scheduler == scheduler

    with pytest.raises(
        RuntimeError,
        match="not initialized",
    ):
        _ = adapter.engine

    with pytest.raises(
        RuntimeError,
        match="closed",
    ):
        adapter.step()

    with pytest.raises(
        RuntimeError,
        match="closed",
    ):
        adapter.initialize()

    # Repeated close must remain safe.
    adapter.close()
    adapter.close()

    assert adapter._engine is None
    assert adapter._runner is None
    assert not adapter._initialized
    assert adapter._closed


def capture_resource_references(
    adapter: BaselineAdapter,
) -> tuple:
    """Capture weak references without retaining resources."""

    assert adapter._engine is not None
    assert adapter._runner is not None

    return (
        weakref.ref(adapter.engine),
        weakref.ref(adapter._runner),
        weakref.ref(adapter.engine.factory),
        weakref.ref(adapter.engine.env),
    )


def assert_resources_collected(
    references: tuple,
) -> None:
    """Verify that closed simulation resources are collectible."""

    gc.collect()

    resource_names = (
        "SimulationEngine",
        "SchedulingRunner",
        "Factory",
        "SimPy Environment",
    )

    assert len(references) == len(resource_names)

    for resource_name, reference in zip(
        resource_names,
        references,
        strict=True,
    ):
        assert reference() is None, (
            f"{resource_name} is still retained "
            "after adapter cleanup."
        )


def advance_to_active_execution(
    adapter: BaselineAdapter,
) -> AdapterStepResult:
    """Advance until at least one scheduling decision exists."""

    for _ in range(MAX_STEPS):
        result = adapter.step()

        assert not result.truncated

        if result.decisions:
            assert not result.done
            assert not adapter.is_done

            return result

        assert not result.done

    pytest.fail(
        "Adapter did not reach active execution."
    )


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("scheduler", SCHEDULERS)
@pytest.mark.parametrize("condition", LIFECYCLE_CONDITIONS)
def test_scaled_lifecycle_close_before_initialization(
    jobs, machines, scheduler, condition,
):
    """Verify cleanup before simulation initialization."""
    configuration = make_configuration(jobs, machines, scheduler, condition)
    original = configuration.model_dump()
    adapter = BaselineAdapter(configuration)
    try:
        assert adapter._engine is None
        assert adapter._runner is None
        assert not adapter._initialized
        assert not adapter._closed
        assert not adapter.is_done
        with pytest.raises(RuntimeError, match="not initialized"):
            _ = adapter.engine
        with pytest.raises(RuntimeError, match="not initialized"):
            adapter.step()
        adapter.close()
        assert_closed_adapter(adapter, scheduler)
        assert configuration.model_dump() == original
    finally:
        adapter.close()


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("scheduler", SCHEDULERS)
@pytest.mark.parametrize("condition", LIFECYCLE_CONDITIONS)
def test_scaled_lifecycle_close_after_initialization(
    jobs, machines, scheduler, condition,
):
    """Verify resource release immediately after initialization."""
    configuration = make_configuration(jobs, machines, scheduler, condition)
    original = configuration.model_dump()
    adapter = BaselineAdapter(configuration)
    try:
        adapter.initialize()
        assert adapter._initialized
        assert not adapter._closed
        assert not adapter.is_done
        assert adapter.engine.current_time == 0.0
        assert adapter.engine.event_log == []
        assert len(adapter.engine.factory.jobs) == jobs
        assert len(adapter.engine.factory.machines) == machines
        with pytest.raises(RuntimeError, match="already initialized"):
            adapter.initialize()
        references = capture_resource_references(adapter)
        assert all(reference() is not None for reference in references)
        adapter.close()
        assert_closed_adapter(adapter, scheduler)
        assert_resources_collected(references)
        assert configuration.model_dump() == original
    finally:
        adapter.close()


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("scheduler", SCHEDULERS)
@pytest.mark.parametrize("condition", LIFECYCLE_CONDITIONS)
def test_scaled_lifecycle_close_during_execution(
    jobs, machines, scheduler, condition,
):
    """Verify cleanup while simulation processes are active."""
    configuration = make_configuration(jobs, machines, scheduler, condition)
    original = configuration.model_dump()
    adapter = BaselineAdapter(configuration)
    try:
        adapter.initialize()
        result = advance_to_active_execution(adapter)
        assert result.decisions
        assert result.info["decision_count"] > 0
        assert not result.done
        assert not adapter.is_done
        assert any(
            not job.is_completed
            for job in adapter.engine.factory.jobs.values()
        )
        references = capture_resource_references(adapter)
        published_result = result.to_dict()
        adapter.close()
        assert_closed_adapter(adapter, scheduler)
        assert_resources_collected(references)
        assert result.to_dict() == published_result
        assert configuration.model_dump() == original
    finally:
        adapter.close()


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("scheduler", SCHEDULERS)
@pytest.mark.parametrize("condition", LIFECYCLE_CONDITIONS)
def test_scaled_lifecycle_close_after_completion(
    jobs, machines, scheduler, condition,
):
    """Verify cleanup after successful simulation completion."""
    configuration = make_configuration(jobs, machines, scheduler, condition)
    original = configuration.model_dump()
    adapter = BaselineAdapter(configuration)
    try:
        adapter.initialize()
        results = execute_adapter(adapter)
        final_result = results[-1]
        assert adapter.is_done
        assert final_result.terminated
        assert not final_result.truncated
        assert final_result.metrics is not None
        assert all(
            job.is_completed for job in adapter.engine.factory.jobs.values()
        )
        with pytest.raises(RuntimeError, match="already completed"):
            adapter.step()
        serialized_result = json.dumps(
            final_result.to_dict(), allow_nan=False, sort_keys=True
        )
        references = capture_resource_references(adapter)
        adapter.close()
        assert_closed_adapter(adapter, scheduler)
        assert_resources_collected(references)
        assert final_result.terminated
        assert final_result.metrics is not None
        assert json.dumps(
            final_result.to_dict(), allow_nan=False, sort_keys=True
        ) == serialized_result
        assert configuration.model_dump() == original
    finally:
        adapter.close()


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("scheduler", SCHEDULERS)
@pytest.mark.parametrize("condition", LIFECYCLE_CONDITIONS)
def test_scaled_lifecycle_repeated_runs_and_isolation(
    jobs, machines, scheduler, condition,
):
    """Verify repeated resource cleanup and adapter isolation."""
    configuration = make_configuration(jobs, machines, scheduler, condition)
    original = configuration.model_dump()
    survivor = BaselineAdapter(configuration)
    released_resources = []
    try:
        survivor.initialize()
        survivor_references = capture_resource_references(survivor)
        survivor_result = advance_to_active_execution(survivor)
        survivor_time = survivor.engine.current_time
        survivor_events = [dict(event) for event in survivor.engine.event_log]
        survivor_decisions = survivor_result.info["decision_count"]
        for _ in range(LIFECYCLE_REPEAT_COUNT):
            candidate = BaselineAdapter(configuration)
            try:
                candidate.initialize()
                assert candidate.engine is not survivor.engine
                assert candidate._runner is not survivor._runner
                assert candidate.engine.factory is not survivor.engine.factory
                assert candidate.engine.env is not survivor.engine.env
                assert candidate.engine.current_time == 0.0
                assert candidate.engine.event_log == []
                assert candidate._event_cursor == 0
                assert candidate._decision_cursor == 0
                assert not candidate.is_done
                assert all(
                    not job.is_completed
                    for job in candidate.engine.factory.jobs.values()
                )
                assert all(
                    machine.total_busy_time == 0.0
                    and machine.total_setup_time == 0.0
                    and machine.total_down_time == 0.0
                    for machine in candidate.engine.factory.machines.values()
                )
                candidate_result = advance_to_active_execution(candidate)
                assert candidate_result.to_dict() == survivor_result.to_dict()
                references = capture_resource_references(candidate)
                released_resources.append(references)
                candidate.close()
                assert_closed_adapter(candidate, scheduler)
                assert_resources_collected(references)
                assert all(
                    reference() is not None
                    for reference in survivor_references
                )
                assert survivor._initialized
                assert not survivor._closed
                assert not survivor.is_done
                assert survivor.engine.current_time == survivor_time
                assert survivor.engine.event_log == survivor_events
                assert survivor._runner.decision_count == survivor_decisions
            finally:
                candidate.close()

        remaining_results = execute_adapter(survivor)
        final_result = remaining_results[-1]
        assert survivor.is_done
        assert final_result.terminated
        assert not final_result.truncated
        assert final_result.metrics is not None
        assert all(
            job.is_completed
            for job in survivor.engine.factory.jobs.values()
        )
        survivor.close()
        assert_closed_adapter(survivor, scheduler)
        assert_resources_collected(survivor_references)
        assert len(released_resources) == LIFECYCLE_REPEAT_COUNT
        for references in released_resources:
            assert all(reference() is None for reference in references)
        assert configuration.model_dump() == original
    finally:
        survivor.close()