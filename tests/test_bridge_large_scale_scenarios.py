
"""Multi-scale scenario generation and reproducibility tests."""

import pytest

from bridge.scenario_factory import (
    create_scenario_config,
    create_simulation,
)
from bridge.schemas import ScenarioSettings
from factory_sim.enums import MachineStatus

SCALES = [
    (10, 3),
    (25, 3),
    (50, 5),
    (100, 5),
]

CONDITIONS = [
    "control",
    "breakdown",
    "uncertainty",
    "setup",
    "combined",
]

RELEASE_WINDOWS = {
    10: 20.0,
    25: 30.0,
    50: 60.0,
    100: 120.0,
}


def make_settings(
    jobs,
    machines,
    condition,
    seed=42,
    breakdown_time=25.0,
):
    """Build validated settings for a test scenario."""

    breakdown = None
    setup = None
    uncertainty = 0.0

    if condition in {"breakdown", "combined"}:
        breakdown = {
            "machine_id": f"M{machines}",
            "breakdown_time": breakdown_time,
            "repair_time": 5.0,
        }

    if condition in {"uncertainty", "combined"}:
        uncertainty = 0.2

    if condition in {"setup", "combined"}:
        setup = {
            "family_count": 3,
            "time_scale": 1.0,
        }

    return ScenarioSettings(
        scenario_id=f"r07_{jobs}x{machines}_{condition}",
        seed=seed,
        job_count=jobs,
        machine_count=machines,
        min_operations=2,
        max_operations=4,
        min_processing_time=3,
        max_processing_time=12,
        max_release_time=RELEASE_WINDOWS[jobs],
        due_date_factor=1.5,
        breakdown=breakdown,
        processing_time_uncertainty=uncertainty,
        setup=setup,
    )


def nominal_signature(engine):
    """Capture the nominal workload independently of disruptions."""

    return tuple(
        (
            job.job_id,
            job.release_time,
            job.due_date,
            tuple(
                (
                    operation.operation_id,
                    tuple(
                        sorted(
                            operation.processing_times.items()
                        )
                    ),
                )
                for operation in job.operations
            ),
        )
        for job in engine.factory.jobs.values()
    )


def realized_signature(engine):
    """Capture realized processing times."""

    return tuple(
        (
            operation.operation_id,
            machine_id,
            engine.get_realized_processing_time(
                operation,
                machine_id,
            ),
        )
        for job in engine.factory.jobs.values()
        for operation in job.operations
        for machine_id in sorted(operation.eligible_machines)
    )


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_scaled_configuration_mapping(
    jobs,
    machines,
    condition,
):
    settings = make_settings(jobs, machines, condition)
    config = create_scenario_config(settings)

    for field in (
        "scenario_id",
        "seed",
        "job_count",
        "machine_count",
        "min_operations",
        "max_operations",
        "min_processing_time",
        "max_processing_time",
        "max_release_time",
        "due_date_factor",
        "processing_time_uncertainty",
    ):
        assert getattr(config, field) == getattr(
            settings,
            field,
        )

    if condition in {"breakdown", "combined"}:
        assert config.breakdown is not None
        assert config.breakdown.machine_id == f"M{machines}"
        assert config.breakdown.breakdown_time == 25.0
        assert config.breakdown.repair_time == 5.0
    else:
        assert config.breakdown is None

    if condition in {"setup", "combined"}:
        assert config.setup is not None
        assert config.setup.family_count == 3
        assert config.setup.time_scale == 1.0
    else:
        assert config.setup is None


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_scaled_factory_structure(
    jobs,
    machines,
    condition,
):
    settings = make_settings(jobs, machines, condition)
    engine = create_simulation(settings)
    factory = engine.factory

    expected_jobs = {
        f"J{i + 1}" for i in range(jobs)
    }

    expected_machines = {
        f"M{i + 1}" for i in range(machines)
    }

    assert factory.job_count == jobs
    assert factory.machine_count == machines
    assert set(factory.jobs) == expected_jobs
    assert set(factory.machines) == expected_machines
    assert engine.current_time == 0

    operation_ids = set()
    total_operations = 0

    for job_id, job in factory.jobs.items():
        assert job.job_id == job_id

        assert (
            settings.min_operations
            <= len(job.operations)
            <= settings.max_operations
        )

        assert (
            0.0
            <= job.release_time
            <= settings.max_release_time
        )

        minimum_processing_sum = 0.0

        for index, operation in enumerate(
            job.operations,
            start=1,
        ):
            assert operation.operation_id == (
                f"{job_id}_O{index}"
            )

            assert operation.operation_id not in operation_ids

            operation_ids.add(operation.operation_id)
            total_operations += 1

            assert set(operation.eligible_machines) == (
                expected_machines
            )

            assert set(operation.processing_times) == (
                expected_machines
            )

            for duration in operation.processing_times.values():
                assert (
                    settings.min_processing_time
                    <= duration
                    <= settings.max_processing_time
                )

            minimum_processing_sum += min(
                operation.processing_times.values()
            )

        expected_due_date = round(
            job.release_time
            + minimum_processing_sum
            * settings.due_date_factor,
            2,
        )

        assert job.due_date == pytest.approx(
            expected_due_date
        )

    assert (
        jobs * settings.min_operations
        <= total_operations
        <= jobs * settings.max_operations
    )

    assert len(operation_ids) == total_operations


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_scaled_same_seed_reproducibility(
    jobs,
    machines,
    condition,
):
    settings = make_settings(
        jobs,
        machines,
        condition,
        seed=123,
    )

    first = create_simulation(settings)
    second = create_simulation(settings)

    assert first.factory.jobs == second.factory.jobs
    assert first.factory.machines == second.factory.machines

    assert nominal_signature(first) == nominal_signature(second)

    assert realized_signature(first) == realized_signature(second)


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_scaled_different_seed_variation(
    jobs,
    machines,
    condition,
):
    first = create_simulation(
        make_settings(
            jobs,
            machines,
            condition,
            seed=123,
        )
    )

    second = create_simulation(
        make_settings(
            jobs,
            machines,
            condition,
            seed=456,
        )
    )

    assert nominal_signature(first) != nominal_signature(second)


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_scaled_processing_uncertainty(
    jobs,
    machines,
    condition,
):
    settings = make_settings(jobs, machines, condition)
    engine = create_simulation(settings)

    uncertainty = settings.processing_time_uncertainty
    changed = False

    for job in engine.factory.jobs.values():
        for operation in job.operations:
            factors = []

            for machine_id in operation.eligible_machines:
                nominal = operation.get_processing_time(
                    machine_id
                )

                realized = engine.get_realized_processing_time(
                    operation,
                    machine_id,
                )

                factor = realized / nominal

                assert (
                    1.0 - uncertainty - 1e-9
                    <= factor
                    <= 1.0 + uncertainty + 1e-9
                )

                factors.append(factor)

                if abs(realized - nominal) > 1e-9:
                    changed = True

                if uncertainty == 0.0:
                    assert realized == pytest.approx(nominal)

            # Uncertainty is sampled per operation,
            # not independently for each eligible machine.
            assert factors == pytest.approx(
                [factors[0]] * len(factors)
            )

    assert changed == (uncertainty > 0.0)


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_scaled_setup_families(
    jobs,
    machines,
    condition,
):
    engine = create_simulation(
        make_settings(jobs, machines, condition)
    )

    allowed = (
        {"F1", "F2", "F3"}
        if condition in {"setup", "combined"}
        else {"default"}
    )

    for job in engine.factory.jobs.values():
        families = {
            operation.setup_family
            for operation in job.operations
        }

        assert len(families) == 1
        assert families <= allowed


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_scaled_scenario_isolation(
    jobs,
    machines,
    condition,
):
    settings = make_settings(jobs, machines, condition)

    first = create_simulation(settings)
    second = create_simulation(settings)

    assert first is not second
    assert first.env is not second.env
    assert first.factory is not second.factory

    assert first.factory.jobs is not second.factory.jobs
    assert first.factory.machines is not second.factory.machines

    for job_id in first.factory.jobs:
        first_job = first.factory.jobs[job_id]
        second_job = second.factory.jobs[job_id]

        assert first_job is not second_job
        assert first_job.operations is not second_job.operations

        for first_op, second_op in zip(
            first_job.operations,
            second_job.operations,
            strict=True,
        ):
            assert first_op is not second_op

            assert (
                first_op.processing_times
                is not second_op.processing_times
            )

    for machine_id in first.factory.machines:
        assert (
            first.factory.machines[machine_id]
            is not second.factory.machines[machine_id]
        )

    # Mutate one scenario and verify the other is unchanged.
    first_op = first.factory.jobs["J1"].operations[0]
    second_op = second.factory.jobs["J1"].operations[0]

    original = second_op.processing_times["M1"]

    first_op.processing_times["M1"] += 1.0

    assert second_op.processing_times["M1"] == original


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize(
    "condition",
    ["breakdown", "combined"],
)
def test_scaled_breakdown_activation(
    jobs,
    machines,
    condition,
):
    settings = make_settings(
        jobs,
        machines,
        condition,
        breakdown_time=0.0,
    )

    engine = create_simulation(settings)
    target_id = f"M{machines}"

    assert engine.factory.machines[target_id].status == (
        MachineStatus.DOWN
    )

    for machine_id, machine in engine.factory.machines.items():
        if machine_id != target_id:
            assert machine.status != MachineStatus.DOWN

    events = [
        event
        for event in engine.event_log
        if event["event"] == "machine_breakdown"
    ]

    assert len(events) == 1
    assert events[0]["machine_id"] == target_id


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize(
    "condition",
    ["breakdown", "uncertainty", "setup", "combined"],
)
def test_robustness_preserves_nominal_workload(
    jobs,
    machines,
    condition,
):
    control = create_simulation(
        make_settings(
            jobs,
            machines,
            "control",
            seed=42,
        )
    )

    stressed = create_simulation(
        make_settings(
            jobs,
            machines,
            condition,
            seed=42,
        )
    )

    assert nominal_signature(control) == nominal_signature(stressed)


# ============================================================
# Extended setup transition and breakdown lifecycle validation
# ============================================================


def setup_transition_signature(engine):
    """Capture all directed setup transitions."""

    families = ("F1", "F2", "F3")

    return tuple(
        (
            machine_id,
            previous_family,
            next_family,
            engine.get_setup_time(
                machine_id,
                previous_family,
                next_family,
            ),
        )
        for machine_id in sorted(engine.factory.machines)
        for previous_family in families
        for next_family in families
    )


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("condition", ["setup", "combined"])
def test_scaled_setup_transition_validation(
    jobs,
    machines,
    condition,
):
    """Validate setup transitions for every machine."""

    engine = create_simulation(
        make_settings(jobs, machines, condition)
    )

    families = ("F1", "F2", "F3")

    positive_transitions = 0

    for machine_id in engine.factory.machines:
        for previous_family in families:
            for next_family in families:
                duration = engine.get_setup_time(
                    machine_id,
                    previous_family,
                    next_family,
                )

                assert 0.0 <= duration < float("inf")

                if previous_family == next_family:
                    assert duration == 0.0
                else:
                    assert duration > 0.0
                    positive_transitions += 1

        for family in families:
            assert engine.get_setup_time(
                machine_id,
                None,
                family,
            ) == 0.0

    assert positive_transitions == machines * 6


@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("condition", ["setup", "combined"])
def test_scaled_setup_transition_reproducibility(
    jobs,
    machines,
    condition,
):
    """Verify deterministic setup transition generation."""

    settings = make_settings(
        jobs,
        machines,
        condition,
        seed=123,
    )

    first = create_simulation(settings)
    second = create_simulation(settings)

    assert setup_transition_signature(
        first
    ) == setup_transition_signature(second)

    different_seed = create_simulation(
        make_settings(
            jobs,
            machines,
            condition,
            seed=456,
        )
    )

    assert setup_transition_signature(
        first
    ) != setup_transition_signature(different_seed)


@pytest.mark.parametrize("jobs,machines", SCALES)
def test_scaled_disabled_setup_has_zero_transitions(
    jobs,
    machines,
):
    """Disabled setup must not introduce setup durations."""

    engine = create_simulation(
        make_settings(jobs, machines, "control")
    )

    for _, _, _, duration in setup_transition_signature(
        engine
    ):
        assert duration == 0.0



@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("condition", ["breakdown", "combined"])
def test_scaled_seed_selected_breakdown(
    jobs,
    machines,
    condition,
):
    """Verify deterministic runtime breakdown selection."""

    settings = make_settings(
        jobs,
        machines,
        condition,
        seed=123,
        breakdown_time=0.0,
    )

    settings.breakdown.machine_id = None

    # Configuration mapping must preserve automatic selection.
    config = create_scenario_config(settings)

    assert config.breakdown is not None
    assert config.breakdown.machine_id is None
    assert config.breakdown.breakdown_time == 0.0
    assert config.breakdown.repair_time == 5.0

    first = create_simulation(settings)
    second = create_simulation(settings)

    valid_machine_ids = {
        f"M{i + 1}" for i in range(machines)
    }

    selected_targets = []

    for engine in (first, second):
        breakdown_events = [
            event
            for event in engine.event_log
            if event["event"] == "machine_breakdown"
        ]

        assert len(breakdown_events) == 1

        event = breakdown_events[0]
        target_id = event["machine_id"]

        assert target_id in valid_machine_ids
        assert event["time"] == pytest.approx(0.0)

        selected_targets.append(target_id)

        down_machines = [
            machine_id
            for machine_id, machine
            in engine.factory.machines.items()
            if machine.status == MachineStatus.DOWN
        ]

        assert down_machines == [target_id]

        target_machine = engine.factory.get_machine(
            target_id
        )

        assert target_machine.is_available is False
        assert target_machine.status_before_down == (
            MachineStatus.IDLE
        )

        assert len(
            engine.pending_outage_restorations
        ) == 1

        for machine_id, machine in (
            engine.factory.machines.items()
        ):
            if machine_id != target_id:
                assert machine.status == MachineStatus.IDLE
                assert machine.is_available is True

    # The same seed must select the same machine.
    assert selected_targets[0] == selected_targets[1]

    # Automatic selection must preserve nominal workloads.
    assert nominal_signature(first) == nominal_signature(second)

    control = create_simulation(
        make_settings(
            jobs,
            machines,
            "control",
            seed=123,
        )
    )

    assert nominal_signature(first) == nominal_signature(control)

    # Runtime selection must not mutate the input configuration.
    assert settings.breakdown.machine_id is None
    assert config.breakdown.machine_id is None



@pytest.mark.parametrize("jobs,machines", SCALES)
@pytest.mark.parametrize("condition", ["breakdown", "combined"])
def test_scaled_breakdown_repair_lifecycle(
    jobs,
    machines,
    condition,
):
    """Verify complete idle-machine outage and recovery."""

    settings = make_settings(
        jobs,
        machines,
        condition,
        breakdown_time=0.0,
    )

    engine = create_simulation(settings)

    target_id = f"M{machines}"
    machine = engine.factory.get_machine(target_id)

    assert machine.status == MachineStatus.DOWN
    assert machine.status_before_down == MachineStatus.IDLE
    assert machine.is_available is False
    assert machine.total_down_time == 0.0

    assert len(engine.pending_outage_restorations) == 1

    # Advance to a point before repair completion.
    engine.run(until=4.0)

    assert engine.current_time == pytest.approx(4.0)
    assert machine.status == MachineStatus.DOWN
    assert machine.is_available is False

    # Advance beyond the repair event at time 5.
    engine.run(until=6.0)

    assert engine.current_time == pytest.approx(6.0)
    assert machine.status == MachineStatus.IDLE
    assert machine.is_available is True
    assert machine.status_before_down is None

    assert machine.total_down_time == pytest.approx(5.0)
    assert machine.total_busy_time == 0.0
    assert machine.total_setup_time == 0.0

    assert not engine.pending_outage_restorations

    lifecycle_events = [
        (
            event["event"],
            event["time"],
            event["machine_id"],
        )
        for event in engine.event_log
        if event["event"] in {
            "machine_breakdown",
            "repair_completed",
        }
    ]

    assert lifecycle_events == [
        ("machine_breakdown", 0.0, target_id),
        ("repair_completed", 5.0, target_id),
    ]

    for machine_id, other_machine in (
        engine.factory.machines.items()
    ):
        if machine_id != target_id:
            assert other_machine.status == MachineStatus.IDLE
            assert other_machine.total_down_time == 0.0
