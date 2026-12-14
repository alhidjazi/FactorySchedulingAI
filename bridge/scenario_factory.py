from bridge.schemas import ScenarioSettings
from experiments.scenarios import (
    MachineBreakdown,
    ScenarioConfig,
    SequenceDependentSetup,
    build_simulation,
)
from factory_sim.simulation import SimulationEngine


def create_scenario_config(
    settings: ScenarioSettings,
) -> ScenarioConfig:
    """Convert validated bridge settings into a domain configuration."""

    breakdown = None

    if settings.breakdown is not None:
        breakdown = MachineBreakdown(
            machine_id=settings.breakdown.machine_id,
            breakdown_time=settings.breakdown.breakdown_time,
            repair_time=settings.breakdown.repair_time,
        )

    setup = None

    if settings.setup is not None:
        setup = SequenceDependentSetup(
            family_count=settings.setup.family_count,
            time_scale=settings.setup.time_scale,
        )

    return ScenarioConfig(
        scenario_id=settings.scenario_id,
        seed=settings.seed,
        job_count=settings.job_count,
        machine_count=settings.machine_count,
        min_operations=settings.min_operations,
        max_operations=settings.max_operations,
        min_processing_time=settings.min_processing_time,
        max_processing_time=settings.max_processing_time,
        max_release_time=settings.max_release_time,
        due_date_factor=settings.due_date_factor,
        processing_time_uncertainty=(
            settings.processing_time_uncertainty
        ),
        breakdown=breakdown,
        setup=setup,
    )


def create_simulation(
    settings: ScenarioSettings,
) -> SimulationEngine:
    """Create a simulation using validated bridge settings."""

    config = create_scenario_config(settings)

    return build_simulation(config)
