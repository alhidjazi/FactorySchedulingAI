import pytest

from bridge.scenario_factory import (
    create_scenario_config,
    create_simulation,
)
from bridge.schemas import ScenarioSettings
from experiments.scenarios import (
    MachineBreakdown,
    ScenarioConfig,
    SequenceDependentSetup,
    build_factory,
)
from factory_sim.enums import MachineStatus
from factory_sim.simulation import SimulationEngine


def test_create_default_scenario():
    settings = ScenarioSettings()

    config = create_scenario_config(settings)

    assert isinstance(config, ScenarioConfig)
    assert config.job_count == 10
    assert config.machine_count == 3
    assert config.seed == 42
    assert config.breakdown is None
    assert config.setup is None
    assert config.processing_time_uncertainty == 0.0


def test_create_custom_scenario():
    settings = ScenarioSettings(
        scenario_id="custom_scenario",
        seed=123,
        job_count=20,
        machine_count=5,
        min_operations=3,
        max_operations=6,
        min_processing_time=2,
        max_processing_time=15,
        max_release_time=30.0,
        due_date_factor=2.0,
    )

    config = create_scenario_config(settings)

    assert config.scenario_id == "custom_scenario"
    assert config.seed == 123
    assert config.job_count == 20
    assert config.machine_count == 5
    assert config.min_operations == 3
    assert config.max_operations == 6
    assert config.min_processing_time == 2
    assert config.max_processing_time == 15
    assert config.max_release_time == 30.0
    assert config.due_date_factor == 2.0


def test_create_breakdown_scenario():
    settings = ScenarioSettings(
        breakdown={
            "machine_id": "M2",
            "breakdown_time": 25.0,
            "repair_time": 5.0,
        },
    )

    config = create_scenario_config(settings)

    assert isinstance(config.breakdown, MachineBreakdown)
    assert config.breakdown.machine_id == "M2"
    assert config.breakdown.breakdown_time == 25.0
    assert config.breakdown.repair_time == 5.0


def test_create_seed_selected_breakdown():
    settings = ScenarioSettings(
        breakdown={
            "machine_id": None,
            "breakdown_time": 25.0,
            "repair_time": 5.0,
        },
    )

    config = create_scenario_config(settings)

    assert config.breakdown is not None
    assert config.breakdown.machine_id is None


def test_create_uncertainty_scenario():
    settings = ScenarioSettings(
        processing_time_uncertainty=0.25,
    )

    config = create_scenario_config(settings)

    assert config.processing_time_uncertainty == 0.25


def test_create_setup_scenario():
    settings = ScenarioSettings(
        setup={
            "family_count": 4,
            "time_scale": 2.0,
        },
    )

    config = create_scenario_config(settings)

    assert isinstance(config.setup, SequenceDependentSetup)
    assert config.setup.family_count == 4
    assert config.setup.time_scale == 2.0


def test_create_combined_scenario():
    settings = ScenarioSettings(
        seed=43004,
        processing_time_uncertainty=0.25,
        breakdown={
            "machine_id": "M3",
            "breakdown_time": 25.0,
            "repair_time": 5.0,
        },
        setup={
            "family_count": 3,
            "time_scale": 1.0,
        },
    )

    config = create_scenario_config(settings)

    assert config.seed == 43004
    assert config.processing_time_uncertainty == 0.25
    assert config.breakdown.machine_id == "M3"
    assert config.setup.family_count == 3


def test_create_simulation_engine():
    engine = create_simulation(ScenarioSettings())

    assert isinstance(engine, SimulationEngine)
    assert engine.current_time == 0
    assert engine.factory.job_count == 10
    assert engine.factory.machine_count == 3


@pytest.mark.parametrize(
    ("job_count", "machine_count"),
    [
        (10, 3),
        (20, 5),
        (30, 6),
    ],
)
def test_create_scaled_simulation(
    job_count,
    machine_count,
):
    settings = ScenarioSettings(
        job_count=job_count,
        machine_count=machine_count,
    )

    engine = create_simulation(settings)

    assert engine.factory.job_count == job_count
    assert engine.factory.machine_count == machine_count


def test_same_seed_is_reproducible():
    settings = ScenarioSettings(seed=123)

    first = create_simulation(settings)
    second = create_simulation(settings)

    assert first.factory.jobs == second.factory.jobs
    assert first.factory.machines == second.factory.machines


def test_different_seeds_generate_different_jobs():
    first = create_simulation(
        ScenarioSettings(seed=123)
    )

    second = create_simulation(
        ScenarioSettings(seed=456)
    )

    assert first.factory.jobs != second.factory.jobs


def test_factory_matches_domain_generator():
    settings = ScenarioSettings(seed=42)

    config = create_scenario_config(settings)

    expected_factory = build_factory(config)

    engine = create_simulation(settings)

    assert engine.factory.jobs == expected_factory.jobs
    assert engine.factory.machines == expected_factory.machines


def test_time_zero_breakdown_is_applied():
    settings = ScenarioSettings(
        breakdown={
            "machine_id": "M1",
            "breakdown_time": 0.0,
            "repair_time": 5.0,
        },
    )

    engine = create_simulation(settings)

    machine = engine.factory.get_machine("M1")

    assert machine.status == MachineStatus.DOWN

    assert any(
        event["event"] == "machine_breakdown"
        and event["machine_id"] == "M1"
        for event in engine.event_log
    )


def test_uncertainty_preserves_nominal_processing_times():
    settings = ScenarioSettings(
        processing_time_uncertainty=0.25,
    )

    engine = create_simulation(settings)

    for job in engine.factory.jobs.values():
        for operation in job.operations:
            for machine_id in operation.eligible_machines:
                nominal = operation.get_processing_time(
                    machine_id
                )

                realized = engine.get_realized_processing_time(
                    operation,
                    machine_id,
                )

                assert nominal * 0.75 <= realized <= nominal * 1.25


def test_setup_families_are_generated():
    settings = ScenarioSettings(
        setup={
            "family_count": 3,
            "time_scale": 1.0,
        },
    )

    engine = create_simulation(settings)

    families = {
        operation.setup_family
        for job in engine.factory.jobs.values()
        for operation in job.operations
    }

    assert families
    assert families <= {"F1", "F2", "F3"}
