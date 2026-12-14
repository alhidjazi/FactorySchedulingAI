from collections.abc import Mapping
from math import isfinite

import simpy

from factory_sim.enums import MachineStatus
from factory_sim.factory import Factory
from factory_sim.machine import Machine
from factory_sim.operation import Operation


class SimulationEngine:
    def __init__(
        self,
        factory: Factory,
        *,
        processing_time_factors: Mapping[str, float] | None = None,
        setup_times: Mapping[tuple[str, str, str], float] | None = None,
    ):
        self.factory = factory
        self.env = simpy.Environment()
        self._processing_time_factors = dict(processing_time_factors or {})
        if any(
            not isfinite(factor) or factor <= 0
            for factor in self._processing_time_factors.values()
        ):
            raise ValueError("Processing time factors must be finite and positive.")

        self._setup_times = dict(setup_times or {})
        if any(not isfinite(duration) or duration < 0 for duration in self._setup_times.values()):
            raise ValueError("Setup times must be finite and non-negative.")

        self.event_log: list[dict[str, str | float]] = []

        self._reserved_machines: set[str] = set()
        self._reserved_jobs: set[str] = set()

        self._breakdown_events: dict[str, simpy.Event] = {}
        self._scheduled_breakdowns: set[str] = set()
        self._outage_restorations: dict[str, simpy.Event] = {}

    @property
    def current_time(self) -> float:
        return self.env.now

    def get_realized_processing_time(
        self, operation: Operation, machine_id: str
    ) -> float:
        """Return the duration used by the simulator for this assignment."""
        nominal = operation.get_processing_time(machine_id)
        return nominal * self._processing_time_factors.get(operation.operation_id, 1)

    def get_setup_time(
        self, machine_id: str, previous_family: str | None, next_family: str
    ) -> float:
        """Return the setup duration for a directed family transition."""
        if previous_family is None or previous_family == next_family:
            return 0.0
        return self._setup_times.get((machine_id, previous_family, next_family), 0.0)

    @property
    def pending_outage_restorations(self) -> tuple[simpy.Event, ...]:
        return tuple(self._outage_restorations.values())

    def _record_event(
        self,
        event_type: str,
        machine_id: str,
        job_id: str,
        operation_id: str,
    ):
        self.event_log.append(
            {
                "time": self.current_time,
                "event": event_type,
                "machine_id": machine_id,
                "job_id": job_id,
                "operation_id": operation_id,
            }
        )

    def schedule_breakdown(
        self,
        machine_id: str,
        breakdown_time: float,
        repair_time: float,
        *,
        fixed_outage: bool = False,
    ):
        """Schedule a breakdown, optionally applying it to idle machines too."""
        machine = self.factory.get_machine(machine_id)

        if not isfinite(breakdown_time):
            raise ValueError("Breakdown time must be finite.")

        if breakdown_time < self.current_time:
            raise ValueError("Breakdown time cannot be in the past.")

        if not isfinite(repair_time) or repair_time <= 0:
            raise ValueError("Repair time must be finite and positive.")

        if machine_id in self._scheduled_breakdowns:
            raise RuntimeError(
                f"A breakdown is already scheduled for {machine_id}."
            )

        if machine.status == MachineStatus.DOWN:
            raise RuntimeError(f"Machine {machine_id} is already down.")

        self._scheduled_breakdowns.add(machine_id)
        breakdown_event = self.env.event()
        self._breakdown_events[machine_id] = breakdown_event
        if fixed_outage:
            self._outage_restorations[machine_id] = self.env.event()

        return self.env.process(
            self._trigger_breakdown(
                machine_id,
                breakdown_time,
                repair_time,
                breakdown_event,
            )
        )

    def _trigger_breakdown(
        self,
        machine_id: str,
        breakdown_time: float,
        repair_time: float,
        breakdown_event: simpy.Event,
    ):
        yield self.env.timeout(breakdown_time - self.current_time)

        # Arıza planı iptal edilmişse zamanlayıcı işlem yapmamalı.
        if self._breakdown_events.get(machine_id) is not breakdown_event:
            return
        
        machine = self.factory.get_machine(machine_id)

        if machine.status not in (MachineStatus.BUSY, MachineStatus.SETUP):
            if machine_id in self._outage_restorations:
                yield self._start_repair(machine_id, repair_time, "", "")
            else:
                self._clear_breakdown(machine_id)
            return

        breakdown_event.succeed(repair_time)

    def _clear_breakdown(self, machine_id: str):
        self._breakdown_events.pop(machine_id, None)
        self._scheduled_breakdowns.discard(machine_id)

    def _start_repair(
        self, machine_id: str, repair_time: float, job_id: str, operation_id: str
    ) -> simpy.Process:
        self.factory.get_machine(machine_id).set_down()
        self._record_event("machine_breakdown", machine_id, job_id, operation_id)
        self._record_event("repair_started", machine_id, job_id, operation_id)
        return self.env.process(
            self._complete_repair(machine_id, repair_time, job_id, operation_id)
        )

    def _complete_repair(
        self, machine_id: str, repair_time: float, job_id: str, operation_id: str
    ):
        yield self.env.timeout(repair_time)
        self.factory.get_machine(machine_id).repair(repair_time)
        self._record_event("repair_completed", machine_id, job_id, operation_id)
        self._clear_breakdown(machine_id)

        restored = self._outage_restorations.pop(machine_id, None)
        if restored is not None:
            restored.succeed()

    def schedule_operation(self, job_id: str, machine_id: str):
        """Schedule only the current operation of a job."""
        job = self.factory.get_job(job_id)
        machine = self.factory.get_machine(machine_id)

        operation = job.current_operation

        if operation is None:
            raise RuntimeError(
                f"Job {job_id} has no remaining operations."
            )

        if job_id in self._reserved_jobs:
            raise RuntimeError(
                f"Job {job_id} is already scheduled."
            )

        if machine_id not in operation.eligible_machines:
            raise ValueError(
                f"Machine {machine_id} cannot process "
                f"operation {operation.operation_id}."
            )

        # Makineyi yalnızca Job üretime başlayabilecekse rezerve et.
        if self.current_time >= job.release_time:
            if (
                not machine.is_available
                or machine_id in self._reserved_machines
            ):
                raise RuntimeError(
                    f"Machine {machine_id} is not available."
                )

            self._reserved_machines.add(machine_id)

        self._reserved_jobs.add(job_id)

        return self.env.process(
            self._run_single_operation(job_id, machine_id)
        )

    def _run_single_operation(self, job_id: str, machine_id: str):
        try:
            job = self.factory.get_job(job_id)
            machine = self.factory.get_machine(machine_id)

            # Job'ın üretime başlayabileceği zamanı bekle.
            if self.current_time < job.release_time:
                yield self.env.timeout(
                    job.release_time - self.current_time
                )

            # Daha önce rezerve edilmemişse şimdi rezerve et.
            if machine_id not in self._reserved_machines:
                if (
                    not machine.is_available
                    or machine_id in self._reserved_machines
                ):
                    raise RuntimeError(
                        f"Machine {machine_id} is not available."
                    )

                self._reserved_machines.add(machine_id)

            yield self.env.process(
                self._execute_operation(job_id, machine_id)
            )

        finally:
            self._reserved_machines.discard(machine_id)
            self._reserved_jobs.discard(job_id)

    def schedule_job(
        self,
        job_id: str,
        machine_assignments: dict[str, str],
    ):
        """Schedule all remaining operations of a job sequentially."""
        job = self.factory.get_job(job_id)

        if job.is_completed:
            raise RuntimeError(
                f"Job {job_id} has no remaining operations."
            )

        if job_id in self._reserved_jobs:
            raise RuntimeError(
                f"Job {job_id} is already scheduled."
            )

        remaining_operations = job.operations[
            job.current_operation_index:
        ]

        required_operation_ids = {
            operation.operation_id
            for operation in remaining_operations
        }

        if set(machine_assignments) != required_operation_ids:
            raise ValueError(
                "Machine assignments must contain exactly "
                "the remaining operation IDs."
            )

        for operation in remaining_operations:
            machine_id = machine_assignments[operation.operation_id]

            if machine_id not in operation.eligible_machines:
                raise ValueError(
                    f"Machine {machine_id} cannot process "
                    f"operation {operation.operation_id}."
                )

            self.factory.get_machine(machine_id)

        self._reserved_jobs.add(job_id)

        return self.env.process(
            self._run_job(job_id, machine_assignments)
        )

    def _run_job(
        self,
        job_id: str,
        machine_assignments: dict[str, str],
    ):
        try:
            job = self.factory.get_job(job_id)

            while not job.is_completed:
                operation = job.current_operation
                machine_id = machine_assignments[
                    operation.operation_id
                ]
                machine = self.factory.get_machine(machine_id)

                # İlk operasyon için release time beklenir.
                if self.current_time < job.release_time:
                    yield self.env.timeout(
                        job.release_time - self.current_time
                    )

                if (
                    not machine.is_available
                    or machine_id in self._reserved_machines
                ):
                    raise RuntimeError(
                        f"Machine {machine_id} is not available."
                    )

                self._reserved_machines.add(machine_id)

                try:
                    yield self.env.process(
                        self._execute_operation(job_id, machine_id)
                    )
                finally:
                    self._reserved_machines.discard(machine_id)

        finally:
            self._reserved_jobs.discard(job_id)
    
    def _execute_operation(self, job_id: str, machine_id: str):
        job = self.factory.get_job(job_id)
        machine = self.factory.get_machine(machine_id)

        operation = job.current_operation

        if operation is None:
            raise RuntimeError(
                f"Job {job_id} has no remaining operations."
            )

        setup_time = self.get_setup_time(
            machine_id, machine.current_setup_family, operation.setup_family
        )
        repair = None
        if setup_time:
            machine.start_setup(job_id, operation.operation_id)
            self._record_event("setup_started", machine_id, job_id, operation.operation_id)
            last_segment, repair = yield from self._run_machine_work(machine, setup_time)
            machine.finish_setup(last_segment)
            self._record_event("setup_completed", machine_id, job_id, operation.operation_id)
        if self._setup_times:
            machine.current_setup_family = operation.setup_family
        if repair is not None:
            yield self._start_repair(machine_id, repair, "", "")

        machine.start_operation(job_id, operation.operation_id)
        self._record_event("operation_started", machine_id, job_id, operation.operation_id)

        processing_time = self.get_realized_processing_time(operation, machine_id)
        last_segment, repair = yield from self._run_machine_work(machine, processing_time)
        machine.finish_operation(last_segment)
        job.complete_current_operation()
        self._record_event("operation_completed", machine_id, job_id, operation.operation_id)

        if repair is not None:
            self._start_repair(machine_id, repair, "", "")

    def _run_machine_work(self, machine: Machine, remaining_time: float):
        machine_id = machine.machine_id
        is_setup = machine.status == MachineStatus.SETUP

        while True:
            breakdown_event = self._breakdown_events.get(machine_id)
            completion = self.env.timeout(remaining_time)
            if breakdown_event is None:
                yield completion
                return remaining_time, None

            segment_start = self.current_time
            result = yield completion | breakdown_event
            if completion in result:
                # Legacy processing-only breakdowns are cancelled on completion.
                # A fixed outage still takes effect at a simultaneous boundary.
                if not is_setup and machine_id not in self._outage_restorations:
                    self._clear_breakdown(machine_id)
                    return remaining_time, None
                repair = breakdown_event.value if breakdown_event.triggered else None
                return remaining_time, repair

            elapsed = self.current_time - segment_start
            remaining_time -= elapsed
            if is_setup:
                machine.total_setup_time += elapsed
            else:
                machine.total_busy_time += elapsed

            yield self._start_repair(
                machine_id,
                result[breakdown_event],
                machine.current_job_id,
                machine.current_operation_id,
            )

    def run(self, until: float | None = None):
        if until is None:
            self.env.run()
        else:
            self.env.run(until=until)
