import random
from dataclasses import dataclass
from math import isfinite

from factory_sim.factory import Factory
from factory_sim.job import Job
from factory_sim.machine import Machine
from factory_sim.operation import Operation
from factory_sim.simulation import SimulationEngine


@dataclass(frozen=True)
class MachineBreakdown:
    """A planned outage. A missing machine ID selects one from the scenario seed."""

    machine_id: str | None
    breakdown_time: float
    repair_time: float

    def __post_init__(self):
        if not isfinite(self.breakdown_time) or self.breakdown_time < 0:
            raise ValueError("Breakdown time must be finite and non-negative.")
        if not isfinite(self.repair_time) or self.repair_time <= 0:
            raise ValueError("Repair time must be finite and positive.")


@dataclass(frozen=True)
class SequenceDependentSetup:
    family_count: int = 3
    time_scale: float = 1.0

    def __post_init__(self):
        if type(self.family_count) is not int or self.family_count < 2:
            raise ValueError("Setup family_count must be an integer of at least 2.")
        if not isfinite(self.time_scale) or self.time_scale < 0:
            raise ValueError("Setup time_scale must be finite and non-negative.")

    @property
    def families(self) -> tuple[str, ...]:
        return tuple(f"F{i + 1}" for i in range(self.family_count))


@dataclass(frozen=True)
class ScenarioConfig:
    scenario_id: str = "baseline_10x3"
    job_count: int = 10
    machine_count: int = 3

    min_operations: int = 2
    max_operations: int = 4

    min_processing_time: int = 3
    max_processing_time: int = 12

    max_release_time: float = 20.0
    due_date_factor: float = 1.5

    seed: int = 42
    breakdown: MachineBreakdown | None = None
    processing_time_uncertainty: float = 0.0
    setup: SequenceDependentSetup | None = None

    def __post_init__(self):
        if not self.scenario_id.strip():
            raise ValueError("scenario_id cannot be empty.")

        if self.job_count < 1:
            raise ValueError("job_count must be at least 1.")

        if self.machine_count < 1:
            raise ValueError("machine_count must be at least 1.")

        if (
            self.breakdown is not None
            and self.breakdown.machine_id is not None
            and self.breakdown.machine_id not in {f"M{i + 1}" for i in range(self.machine_count)}
        ):
            raise ValueError("Breakdown machine must belong to the scenario.")

        if self.min_operations < 1:
            raise ValueError("min_operations must be at least 1.")

        if self.max_operations < self.min_operations:
            raise ValueError(
                "max_operations cannot be less than min_operations."
            )

        if self.min_processing_time < 1:
            raise ValueError(
                "min_processing_time must be positive."
            )

        if self.max_processing_time < self.min_processing_time:
            raise ValueError(
                "max_processing_time cannot be less than "
                "min_processing_time."
            )

        if not 0 <= self.processing_time_uncertainty < 1:
            raise ValueError("processing_time_uncertainty must be in [0, 1).")

        if (
            not isfinite(self.max_release_time)
            or self.max_release_time < 0
        ):
            raise ValueError(
                "max_release_time must be finite and non-negative."
            )

        if (
            not isfinite(self.due_date_factor)
            or self.due_date_factor <= 0
        ):
            raise ValueError(
                "due_date_factor must be finite and positive."
            )


def build_factory(config: ScenarioConfig) -> Factory:
    """Build a reproducible factory from a scenario configuration."""

    rng = random.Random(config.seed)
    family_rng = random.Random(f"setup-families:{config.seed}")
    families = config.setup.families if config.setup else ("default",)

    factory = Factory(factory_id=config.scenario_id)

    machine_ids = [
        f"M{i + 1}"
        for i in range(config.machine_count)
    ]

    for machine_id in machine_ids:
        factory.add_machine(Machine(machine_id))

    for job_index in range(config.job_count):
        job_id = f"J{job_index + 1}"
        setup_family = family_rng.choice(families)

        release_time = round(
            rng.uniform(0, config.max_release_time),
            2,
        )

        operation_count = rng.randint(
            config.min_operations,
            config.max_operations,
        )

        operations = []
        minimum_total_processing_time = 0

        for operation_index in range(operation_count):
            operation_id = (
                f"{job_id}_O{operation_index + 1}"
            )

            processing_times = {
                machine_id: float(
                    rng.randint(
                        config.min_processing_time,
                        config.max_processing_time,
                    )
                )
                for machine_id in machine_ids
            }

            minimum_total_processing_time += min(
                processing_times.values()
            )

            operations.append(
                Operation(
                    operation_id=operation_id,
                    processing_times=processing_times,
                    setup_family=setup_family,
                )
            )

        due_date = (
            release_time
            + minimum_total_processing_time
            * config.due_date_factor
        )

        factory.add_job(
            Job(
                job_id=job_id,
                release_time=release_time,
                due_date=round(due_date, 2),
                operations=operations,
            )
        )

    return factory


def build_simulation(config: ScenarioConfig) -> SimulationEngine:
    """Build the factory and sample any disruptions before dispatch begins."""
    factory = build_factory(config)
    processing_time_factors = {}
    if config.processing_time_uncertainty:
        rng = random.Random(f"processing-time-uncertainty:{config.seed}")
        processing_time_factors = {
            operation.operation_id: 1
            + config.processing_time_uncertainty * rng.uniform(-1.0, 1.0)
            for job in factory.jobs.values()
            for operation in job.operations
        }
    setup_times = {}
    if config.setup:
        rng = random.Random(f"setup-transitions:{config.seed}")
        families = config.setup.families
        setup_times = {
            (machine_id, previous, next_family): config.setup.time_scale * rng.randint(1, 3)
            for machine_id in factory.machines
            for previous in families
            for next_family in families
            if previous != next_family
        }
    engine = SimulationEngine(
        factory,
        processing_time_factors=processing_time_factors,
        setup_times=setup_times,
    )
    if config.breakdown is not None:
        breakdown = config.breakdown
        machine_id = breakdown.machine_id
        if machine_id is None:
            rng = random.Random(f"breakdown-machine:{config.seed}")
            machine_id = rng.choice(tuple(factory.machines))
        engine.schedule_breakdown(
            machine_id,
            breakdown.breakdown_time,
            breakdown.repair_time,
            fixed_outage=True,
        )
        # Apply time-zero outages before a scheduler can dispatch work.
        while engine.env.peek() == 0:
            engine.env.step()
    return engine
