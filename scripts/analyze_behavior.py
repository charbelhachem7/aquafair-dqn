"""When do the agents choose each action, and when do they beat the best rule?

Run from the repo root, after train_all.py:
    python scripts/analyze_behavior.py

Writes:
    results/actions_by_situation.csv   share of each action, per beta, in four situations
                                       (supply on/off, hospital tank low/not low)
    results/outage_groups.csv          unmet demand of each agent and of the Space-aware rule,
                                       for test episodes with few, medium and many outage hours
Takes about 1 minute.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from stable_baselines3 import DQN  # noqa: E402

from aquafair.baselines import SpaceAware  # noqa: E402
from aquafair.env import AquaFairEnv  # noqa: E402
from aquafair.metrics import compute_episode_metrics  # noqa: E402
from aquafair.rollout import run_episode  # noqa: E402
from train import model_file  # noqa: E402
from train_all import BETAS, SEEDS  # noqa: E402

TEST_SEEDS = range(20_000, 20_100)
ACTIONS = ["N1", "N2", "N3", "N4", "split", "nothing"]
LOW_TANK = 0.25  # the hospital tank is "low" below 25% of its capacity
GROUPS = [("0-20", 0, 20), ("21-40", 21, 40), ("41-72", 41, 72)]  # outage hours


def play_test_episodes(agent, beta):
    env = AquaFairEnv(beta=beta)
    return [run_episode(env, agent, seed) for seed in TEST_SEEDS]


def action_shares(actions, hours):
    return {name: np.mean(actions[hours] == a) for a, name in enumerate(ACTIONS)}


def unmet_by_outage_group(episodes):
    outage_hours = np.array([sum(not i["supply_on"] for i in e["infos"]) for e in episodes])
    unmet = np.array([compute_episode_metrics(e["infos"], e["rewards"])["unmet_share"]
                      for e in episodes])
    return {name: unmet[(outage_hours >= low) & (outage_hours <= high)].mean()
            for name, low, high in GROUPS}


def main():
    situations, groups = [], []
    groups.append({"agent": "space_aware", "beta": "", "train_seed": "",
                   **unmet_by_outage_group(play_test_episodes(SpaceAware(), 0))})
    for beta in BETAS:
        for seed in SEEDS:
            model = DQN.load(model_file(beta, seed), device="cpu")
            episodes = play_test_episodes(model, beta)
            groups.append({"agent": "dqn", "beta": beta, "train_seed": seed,
                           **unmet_by_outage_group(episodes)})

            observations = np.concatenate([e["observations"] for e in episodes])
            actions = np.concatenate([e["actions"] for e in episodes])
            supply_on = np.concatenate([[i["supply_on"] for i in e["infos"]] for e in episodes])
            hospital_low = observations[:, 3] < LOW_TANK
            for name, hours in [("supply on", supply_on), ("outage", ~supply_on),
                                ("hospital tank low", hospital_low),
                                ("hospital tank not low", ~hospital_low)]:
                situations.append({"beta": beta, "train_seed": seed, "situation": name,
                                   "share_of_hours": hours.mean(), **action_shares(actions, hours)})

    situations = pd.DataFrame(situations)
    situations.round(4).to_csv(REPO_ROOT / "results" / "actions_by_situation.csv", index=False)
    pd.DataFrame(groups).round(4).to_csv(REPO_ROOT / "results" / "outage_groups.csv", index=False)

    print("Share of each action, mean of the 5 training seeds:")
    means = situations.drop(columns="train_seed").groupby(["situation", "beta"]).mean()
    print(means.round(2).to_string())
    print("\nUnmet demand by number of outage hours:")
    print(pd.DataFrame(groups).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
