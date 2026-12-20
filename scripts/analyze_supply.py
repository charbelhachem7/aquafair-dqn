"""Are bad episodes the agent's fault, or is there simply no water?

Run from the repo root, after train_all.py:
    python scripts/analyze_supply.py

1. Plays the 100 test episodes with one agent (beta = 5, seed 0, the same agent as
   pick_episodes.py) and compares the hours with supply with the unmet demand.
2. Plays the worst of these episodes again with every rule and all 20 agents.

Writes:
    results/supply_vs_unmet.csv
    results/worst_episode_all_agents.csv
    results/figures/supply_vs_unmet.png
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from stable_baselines3 import DQN  # noqa: E402

from aquafair.baselines import make_baselines  # noqa: E402
from aquafair.env import EPISODE_LENGTH, AquaFairEnv  # noqa: E402
from aquafair.metrics import compute_episode_metrics  # noqa: E402
from aquafair.rollout import run_episode  # noqa: E402
from plot import BETA_COLORS, GREY, MUTED, ORANGE, plt, save, trained_seeds  # noqa: E402
from train import model_file  # noqa: E402
from train_all import BETAS  # noqa: E402

TEST_SEEDS = range(20_000, 20_100)
BETA, TRAIN_SEED = 5, 0


def play(agent, beta, seed):
    """Hours with supply and the metrics of one episode."""
    episode = run_episode(AquaFairEnv(beta=beta), agent, seed)
    hours_on = sum(info["supply_on"] for info in episode["infos"])
    return hours_on, compute_episode_metrics(episode["infos"], episode["rewards"])


def main():
    model = DQN.load(model_file(BETA, TRAIN_SEED), device="cpu")
    rows = []
    for seed in TEST_SEEDS:
        hours_on, metrics = play(model, BETA, seed)
        rows.append({"seed": seed, "hours_with_supply": hours_on,
                     "unmet_share": metrics["unmet_share"], "worst_served": metrics["worst_served"]})
    table = pd.DataFrame(rows)
    table.round(4).to_csv(REPO_ROOT / "results" / "supply_vs_unmet.csv", index=False)
    correlation = np.corrcoef(table["hours_with_supply"], table["unmet_share"])[0, 1]
    best = table.loc[table["unmet_share"].idxmin()]
    worst = table.loc[table["unmet_share"].idxmax()]
    print(f"Correlation between hours with supply and unmet demand: {correlation:.2f}")

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(table["hours_with_supply"], 100 * table["unmet_share"], "o", color=GREY, alpha=0.6,
            markersize=7, markeredgewidth=0, label="Test episode")
    ax.plot(best["hours_with_supply"], 100 * best["unmet_share"], "o", color=BETA_COLORS[5],
            markersize=10, label=f"Best (seed {best['seed']:.0f})")
    ax.plot(worst["hours_with_supply"], 100 * worst["unmet_share"], "o", color=ORANGE,
            markersize=10, label=f"Worst (seed {worst['seed']:.0f})")
    ax.set_xlim(0, EPISODE_LENGTH)
    ax.set_xticks(range(0, EPISODE_LENGTH + 1, 12))
    ax.set_ylim(0, 85)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_xlabel("Hours with supply (out of 72)")
    ax.set_ylabel("Unmet demand")
    ax.legend()
    fig.text(0.01, -0.01, f"DQN, β = {BETA}, training seed {TRAIN_SEED}, 100 test episodes. "
             f"Correlation: {correlation:.2f}.".replace("-", "−"), fontsize=9, color=MUTED, va="top")
    fig.tight_layout()
    save(fig, "supply_vs_unmet.png")

    worst_seed = int(worst["seed"])
    rows = [{"agent": name, "beta": "", "train_seed": "", **play(agent, 0, worst_seed)[1]}
            for name, agent in make_baselines(seed=0).items()]
    for beta in BETAS:
        for seed in trained_seeds(beta):
            agent = DQN.load(model_file(beta, seed), device="cpu")
            rows.append({"agent": "dqn", "beta": beta, "train_seed": seed,
                         **play(agent, beta, worst_seed)[1]})
    everyone = pd.DataFrame(rows).drop(columns="episode_return")
    everyone.round(4).to_csv(REPO_ROOT / "results" / "worst_episode_all_agents.csv", index=False)
    print(f"Episode {worst_seed}: {worst['hours_with_supply']:.0f} of {EPISODE_LENGTH} hours with supply. "
          f"Lowest unmet demand of all rules and agents: {everyone['unmet_share'].min():.1%}")


if __name__ == "__main__":
    main()
