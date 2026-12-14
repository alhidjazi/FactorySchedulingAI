"""Validate scheduling timelines and resource counters in robustness pilots."""

from dataclasses import dataclass
from math import isclose

from experiments.scenarios import MachineBreakdown
from factory_sim.simulation import SimulationEngine

TOLERANCE = 1e-9


@dataclass(frozen=True)
class ScheduleAudit:
    setup_time: float
    setup_count: int
    outage_activity: str


def _overlap(start: float, end: float, window: tuple[float, float]) -> float:
    return max(0.0, min(end, window[1]) - max(start, window[0]))


def audit_schedule(
    engine: SimulationEngine, outage: MachineBreakdown | None = None
) -> ScheduleAudit:
    """Verify work durations, machine occupancy, and any planned outage."""
    windows = {}
    if outage is not None:
        repair_end = outage.breakdown_time + outage.repair_time
        if engine.pending_outage_restorations:
            # Drain remaining outage events after the final job if necessary.
            engine.run()
        windows[outage.machine_id] = (outage.breakdown_time, repair_end)

    outage_events = {
        label: [
            (event["machine_id"], event["time"])
            for event in engine.event_log
            if event["event"] == label
        ]
        for label in ("machine_breakdown", "repair_started", "repair_completed")
    }
    for label, actual in outage_events.items():
        expected = (
            []
            if outage is None
            else [
                (
                    outage.machine_id,
                    repair_end
                    if label == "repair_completed"
                    else outage.breakdown_time,
                )
            ]
        )
        if actual != expected:
            raise RuntimeError(f"Unexpected {label} events: {actual}")

    operations = {
        operation.operation_id: operation
        for job in engine.factory.jobs.values()
        for operation in job.operations
    }
    events = {}
    for event in engine.event_log:
        key = (event["operation_id"], event["event"])
        if key in events:
            raise RuntimeError(f"Duplicate operation event: {key}")
        events[key] = event

    starts = [
        event for event in engine.event_log if event["event"] == "operation_started"
    ]
    if {event["operation_id"] for event in starts} != operations.keys():
        raise RuntimeError("Missing operation start events.")

    occupied_until = dict.fromkeys(engine.factory.machines, 0.0)
    setup_by_machine = dict.fromkeys(engine.factory.machines, 0.0)
    busy_by_machine = dict.fromkeys(engine.factory.machines, 0.0)
    previous_family = {}
    setup_count = 0
    interruptions = set()
    for start in starts:
        operation_id = start["operation_id"]
        operation = operations[operation_id]
        machine = start["machine_id"]
        window = windows.get(machine, (0.0, 0.0))
        setup_time = engine.get_setup_time(
            machine, previous_family.get(machine), operation.setup_family
        )
        setup_start = events.get((operation_id, "setup_started"))
        setup_end = events.get((operation_id, "setup_completed"))
        first_dispatch = start["time"]
        if setup_time:
            if not setup_start or not setup_end:
                raise RuntimeError(f"Missing setup for {operation_id}.")
            first_dispatch = setup_start["time"]
            setup_downtime = _overlap(first_dispatch, setup_end["time"], window)
            wait = start["time"] - setup_end["time"]
            if (
                setup_start["machine_id"] != machine
                or setup_end["machine_id"] != machine
                or not isclose(
                    setup_end["time"] - first_dispatch - setup_downtime,
                    setup_time,
                    rel_tol=0,
                    abs_tol=TOLERANCE,
                )
                or wait < 0
                or not isclose(
                    wait,
                    _overlap(setup_end["time"], start["time"], window),
                    rel_tol=0,
                    abs_tol=TOLERANCE,
                )
            ):
                raise RuntimeError(f"Invalid setup interval for {operation_id}.")
            if setup_downtime:
                interruptions.add("setup")
            setup_by_machine[machine] += setup_time
            setup_count += 1
        elif setup_start or setup_end:
            raise RuntimeError(f"Unexpected setup for {operation_id}.")

        if (
            first_dispatch < occupied_until[machine]
            or window[0] <= first_dispatch < window[1]
            or window[0] <= start["time"] < window[1]
        ):
            raise RuntimeError(
                f"Operation {operation_id} started on an unavailable machine."
            )

        finish = events[operation_id, "operation_completed"]
        processing_time = engine.get_realized_processing_time(operation, machine)
        processing_downtime = _overlap(start["time"], finish["time"], window)
        if finish["machine_id"] != machine or not isclose(
            finish["time"] - start["time"] - processing_downtime,
            processing_time,
            rel_tol=0,
            abs_tol=TOLERANCE,
        ):
            raise RuntimeError(f"Unexpected processing interval for {operation_id}.")
        if processing_downtime:
            interruptions.add("processing")
        occupied_until[machine] = finish["time"]
        previous_family[machine] = operation.setup_family
        busy_by_machine[machine] += processing_time

    for machine_id, machine in engine.factory.machines.items():
        window = windows.get(machine_id, (0.0, 0.0))
        counters = (
            (machine.total_setup_time, setup_by_machine[machine_id]),
            (machine.total_busy_time, busy_by_machine[machine_id]),
            (machine.total_down_time, window[1] - window[0]),
        )
        if any(
            not isclose(actual, expected, rel_tol=0, abs_tol=TOLERANCE)
            for actual, expected in counters
        ):
            raise RuntimeError(
                f"Timeline does not match machine {machine_id} counters."
            )
    if len(interruptions) > 1:
        raise RuntimeError("A single outage interrupted multiple work phases.")
    activity = next(iter(interruptions), "idle" if outage is not None else "none")
    return ScheduleAudit(sum(setup_by_machine.values()), setup_count, activity)
