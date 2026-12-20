"""How much water is there, compared with what people ask for?

Run from the repo root:
    python scripts/water_budget.py

For each of the 100 test episodes (seeds 20,000-20,099) it adds up:
    water at the start (tanks + reservoir) + all the supply of the 72 hours
and compares it with the total demand of the episode.

Supply and demand do not depend on the agent's actions (they only come from
the random generator), so we can measure them by playing "send nothing".

It also gives a lower bound on unmet demand that NO strategy can beat:
even if every drop went through a 5%-loss pipe, with perfect timing and no
overflow, people can receive at most
    water in the tanks at the start + 0.95 x (reservoir at the start + supply).

Writes nothing, only prints. Takes about 1 second.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from aquafair.env import ACTION_PRESERVE, EPISODE_LENGTH, PIPE_LOSS, AquaFairEnv  # noqa: E402

TEST_SEEDS = range(20_000, 20_100)
BEST_PIPE = 1 - PIPE_LOSS.min()  # 0.95: the share that arrives through a good pipe


def main():
    env = AquaFairEnv()
    available_share, unmet_lower_bound, hours_on = [], [], []
    for seed in TEST_SEEDS:
        env.reset(seed=seed)
        tanks_at_start, reservoir_at_start = env.tanks.sum(), env.reservoir
        total_supply = total_demand = 0.0
        on = 0
        for _ in range(EPISODE_LENGTH):
            total_supply += env.supply  # the supply that arrives this hour
            _, _, _, _, info = env.step(ACTION_PRESERVE)
            total_demand += info["demand"].sum()
            on += info["supply_on"]

        available = tanks_at_start + reservoir_at_start + total_supply
        best_case_served = tanks_at_start + BEST_PIPE * (reservoir_at_start + total_supply)
        available_share.append(available / total_demand)
        unmet_lower_bound.append(max(0.0, 1 - best_case_served / total_demand))
        hours_on.append(on)

    print(f"Test episodes: {len(TEST_SEEDS)}")
    print(f"Water available / demand:  mean {np.mean(available_share):.1%}, "
          f"min {np.min(available_share):.1%}, max {np.max(available_share):.1%}")
    print(f"Hours with supply (of 72): mean {np.mean(hours_on):.1f}, "
          f"min {np.min(hours_on)}, max {np.max(hours_on)}")
    print(f"Unmet demand no strategy can avoid: at least {np.mean(unmet_lower_bound):.1%} on average")


if __name__ == "__main__":
    main()
