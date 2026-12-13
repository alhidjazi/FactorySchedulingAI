"""Fixed 10x3 scenario seed pools for the PPO experiment protocol."""

from itertools import combinations

SCENARIO_SEEDS = {
    "train": range(10_000, 20_000),
    "validation": range(20_000, 20_030),
    "test": range(30_000, 30_030),
}

for first, second in combinations(SCENARIO_SEEDS.values(), 2):
    if not set(first).isdisjoint(second):
        raise ValueError("Protocol scenario seed pools must be disjoint.")
