from dataclasses import replace
from itertools import combinations

from experiments.scenarios import build_simulation
from experiments.seed_splits import SCENARIO_SEEDS
from scripts.phase_11_4_pilot import make_config
from scripts.phase_11_5_train import JOB_COUNTS, scenario_splits


def test_scaled_splits_are_independent_and_seeded_outage_replays():
    scaled_splits = [
        seeds for jobs in JOB_COUNTS for seeds in scenario_splits(jobs).values()
    ]
    for left, right in combinations([*scaled_splits, *SCENARIO_SEEDS.values()], 2):
        assert set(left).isdisjoint(right)

    config = make_config(
        scenario_splits(25)["train"].start, None, "combined", job_count=25
    )
    machines = set()
    for seed in range(config.seed, config.seed + 6):
        seeded = replace(config, seed=seed)
        first = build_simulation(seeded)
        replay = build_simulation(seeded)
        first.run()
        replay.run()
        assert first.event_log == replay.event_log
        breakdowns = [
            event for event in first.event_log if event["event"] == "machine_breakdown"
        ]
        assert len(breakdowns) == 1
        assert breakdowns[0]["time"] == 25
        machines.add(breakdowns[0]["machine_id"])
    assert len(machines) > 1
