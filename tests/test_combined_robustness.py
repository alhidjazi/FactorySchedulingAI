from dataclasses import replace

import pytest

from baselines.runner import SchedulingRunner
from baselines.spt import SPTScheduler
from experiments.scenarios import MachineBreakdown, build_simulation
from scripts.phase_11_4_pilot import make_config
from scripts.pilot_audit import audit_schedule


@pytest.mark.parametrize(
    ("start_event", "activity"),
    [("setup_started", "setup"), ("operation_started", "processing")],
)
def test_combined_scenario_resumes_work_and_preserves_realized_durations(
    start_event, activity
):
    config = make_config(43_000, "M1", "combined")
    reference = build_simulation(replace(config, breakdown=None))
    SchedulingRunner(reference, SPTScheduler()).run()

    event = next(
        event for event in reference.event_log if event["event"] == start_event
    )
    outage = MachineBreakdown(event["machine_id"], event["time"] + 0.5, 5)
    combined = build_simulation(replace(config, breakdown=outage))
    SchedulingRunner(combined, SPTScheduler()).run()
    audit = audit_schedule(combined, outage)

    assert audit.outage_activity == activity
    assert audit.setup_count > 0
    assert audit.setup_time > 0
    assert all(job.is_completed for job in combined.factory.jobs.values())
    first_operation = combined.factory.get_job("J1").operations[0]
    assert combined.get_realized_processing_time(first_operation, "M1") == (
        reference.get_realized_processing_time(first_operation, "M1")
    )
    assert combined.get_realized_processing_time(first_operation, "M1") != (
        first_operation.get_processing_time("M1")
    )
