"""Make the training and results figures.

Run from the repo root, after train_all.py (and evaluate.py for the comparison):
    python scripts/plot.py

Writes in results/figures/:
    learning_curves.png      needs logs/beta*_seed*/evaluations.npz  (train_all.py)
    strategy_comparison.png  needs results/results_per_seed.csv      (evaluate.py)
    neighborhood_service.png needs the models                        (train_all.py)
    tank_levels.png          needs the models                        (train_all.py)
Also writes two tables in results/:
    neighborhood_service.csv  share of demand each neighborhood receives, every agent
    beta_effect.csv           each beta compared with beta = 0, with a permutation test
A figure whose input files are missing is skipped with a message.
"""

import sys
from itertools import combinations
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from stable_baselines3 import DQN  # noqa: E402

from aquafair.baselines import RandomAgent, SpaceAware  # noqa: E402
from aquafair.env import AquaFairEnv  # noqa: E402
from aquafair.metrics import compute_episode_metrics  # noqa: E402
from aquafair.rollout import run_episode  # noqa: E402
from train import FIRST_EVAL_SEED, N_EVAL_EPISODES, model_file, run_name  # noqa: E402
from train_all import BETAS, SEEDS  # noqa: E402

FIGURES = REPO_ROOT / "results" / "figures"

# Darker blue = more weight on fairness. Grey = hand-written rules.
BETA_COLORS = {0: "#84b9f3", 1: "#338ced", 5: "#1b64be", 20: "#0e3d7e"}
GREY, ORANGE, INK, MUTED = "#8a8a8a", "#f47230", "#191919", "#666666"

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.grid": True, "grid.color": "#e8e8e8", "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 160,
})


def save(fig, filename):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / filename, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved results/figures/{filename}")


def trained_seeds(beta):
    return [seed for seed in SEEDS if model_file(beta, seed).exists()]


# ---------------------------------------------------------------------------
# 1. Learning curves
# ---------------------------------------------------------------------------
def load_eval_returns(beta):
    """Evaluation steps, and the mean return of each seed: shape (seeds, evaluations)."""
    steps, curves = None, []
    for seed in SEEDS:
        path = REPO_ROOT / "logs" / run_name(beta, seed) / "evaluations.npz"
        if path.exists():
            data = np.load(path)
            steps = data["timesteps"]
            curves.append(data["results"].mean(axis=1))  # mean over the 20 episodes
    return steps, np.array(curves)


def rule_return(agent, beta):
    """Mean return of a hand-written rule on the same 20 evaluation episodes."""
    env, returns = AquaFairEnv(beta=beta), []
    for seed in range(FIRST_EVAL_SEED, FIRST_EVAL_SEED + N_EVAL_EPISODES):
        returns.append(sum(run_episode(env, agent, seed)["rewards"]))
    return np.mean(returns)


def plot_learning_curves():
    if any(load_eval_returns(beta)[0] is None for beta in BETAS):
        return print("Skipped learning_curves.png: run train_all.py first")
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
    for ax, beta in zip(axes.flat, BETAS):
        steps, curves = load_eval_returns(beta)
        mean, std = curves.mean(axis=0), curves.std(axis=0, ddof=1)
        x, color = steps / 1000, BETA_COLORS[beta]
        for curve in curves:
            ax.plot(x, curve, color=color, linewidth=0.8, alpha=0.5)
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.2, linewidth=0)
        ax.plot(x, mean, color=color, linewidth=2.4)
        # The rules score far below the agents: written as text, because a line
        # for them would squash the curves.
        space_aware, random = rule_return(SpaceAware(), beta), rule_return(RandomAgent(0), beta)
        ax.text(0.98, 0.05, f"For comparison:  Space-aware −{abs(space_aware):.0f}   Random −{abs(random):.0f}",
                transform=ax.transAxes, ha="right", fontsize=9, color=MUTED)
        # Zoom on the mean curve and leave room for the text.
        high = curves.max()
        low = max(min(mean.min(), np.percentile(curves, 1)), 1.3 * mean.min())
        ax.set_ylim(low - 0.25 * (high - low), high + 0.08 * (high - low))
        ax.set_title(f"β = {beta}", loc="left")
    for ax in axes[1]:
        ax.set_xlabel("Environment steps (thousands)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Evaluation return")
    fig.suptitle("Evaluation return during training (greedy policy, 20 fixed episodes)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.01, -0.01, f"Thick line: mean of {len(curves)} seeds. Band: ± 1 standard deviation "
             "between seeds. Thin lines: each seed. First point: 10,000 steps.\nEvery β has its own "
             "reward scale and axis: compare the shapes, never the heights. A few of the worst "
             "evaluations of single seeds go below the axis.", fontsize=9, color=MUTED, va="top")
    fig.tight_layout()
    save(fig, "learning_curves.png")


# ---------------------------------------------------------------------------
# 2. DQN against the hand-written rules (test seeds)
# ---------------------------------------------------------------------------
RULES = {"random": "Random", "round_robin": "Round-robin",
         "max_shortage": "Max-shortage", "space_aware": "Space-aware"}


def plot_strategy_comparison():
    path = REPO_ROOT / "results" / "results_per_seed.csv"
    if not path.exists():
        return print("Skipped strategy_comparison.png: run evaluate.py first")
    results = pd.read_csv(path)
    labels = list(RULES.values()) + [f"DQN, β = {beta}" for beta in BETAS]
    panels = [("unmet_share", "Unmet demand (lower is better)"),
              ("worst_served", "Share of its demand the worst-served\nneighborhood receives (higher is better)")]

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), sharey=True)
    for ax, (metric, title) in zip(axes, panels):
        for row, name in enumerate(RULES):
            # The rules act the same for every beta, so any beta gives the same metrics.
            rule = results[(results["agent"] == name) & (results["beta"] == 0)]
            value = 100 * rule[metric].iloc[0]
            ax.plot(value, row, "o", color=GREY, markersize=9)
            ax.annotate(f"{value:.0f}%", (value, row), xytext=(0, 8), ha="center",
                        textcoords="offset points", fontsize=9)
        for row, beta in enumerate(BETAS, start=len(RULES)):
            dqn = results[(results["agent"] == "dqn") & (results["beta"] == beta)]
            values = 100 * dqn[metric].dropna().to_numpy()
            ax.plot(values, np.full(len(values), row), "o", color=BETA_COLORS[beta],
                    markersize=5, alpha=0.45, markeredgewidth=0)
            ax.plot(values.mean(), row, "D", color=BETA_COLORS[beta], markersize=8,
                    markeredgecolor="white")
            ax.annotate(f"{values.mean():.0f}%", (values.mean(), row), xytext=(0, 8),
                        ha="center", textcoords="offset points", fontsize=9)
        ax.axhline(len(RULES) - 0.5, color="#bbbbbb", linewidth=0.8)
        ax.set_title(title, loc="left", fontsize=10)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        ax.grid(axis="y", visible=False)
        ax.margins(x=0.12)
    axes[0].set_yticks(range(len(labels)), labels, color=INK)
    axes[0].set_ylim(len(labels) - 0.5, -0.7)
    fig.text(0.01, -0.01, "100 test episodes (seeds 20,000 to 20,099). Diamond: mean over the "
             "training seeds. Small dots: each training seed.", fontsize=9, color=MUTED, va="top")
    fig.tight_layout()
    save(fig, "strategy_comparison.png")


def permutation_p_value(a, b):
    """Two-sided exact permutation test on the difference of means.

    If beta changed nothing, the seeds could be swapped freely between the two
    groups. We try every possible split and count how often the difference is at
    least as large as the real one. With 5 + 5 seeds there are 252 splits, so
    the smallest possible p-value is 2 / 252 = 0.008.
    """
    pooled = np.concatenate([a, b])
    real = abs(np.mean(a) - np.mean(b))
    count = total = 0
    for group in combinations(range(len(pooled)), len(a)):
        in_a = np.zeros(len(pooled), dtype=bool)
        in_a[list(group)] = True
        count += abs(pooled[in_a].mean() - pooled[~in_a].mean()) >= real - 1e-12
        total += 1
    return count / total


def write_beta_effect():
    path = REPO_ROOT / "results" / "results_per_seed.csv"
    if not path.exists():
        return print("Skipped beta_effect.csv: run evaluate.py first")
    results = pd.read_csv(path)
    dqn = results[(results["agent"] == "dqn") & (results["status"] == "ok")]
    rows = []
    for metric in ["unmet_share", "worst_served", "jain", "total_waste", "hospital_short_hours"]:
        groups = {beta: dqn[dqn["beta"] == beta][metric].to_numpy() for beta in BETAS}
        for beta in BETAS:
            rows.append({"metric": metric, "beta": beta, "mean": groups[beta].mean(),
                         "std_over_seeds": groups[beta].std(ddof=1),
                         "change_from_beta_0": groups[beta].mean() - groups[0].mean(),
                         "p_value": np.nan if beta == 0 else permutation_p_value(groups[beta], groups[0])})
    table = pd.DataFrame(rows).round(4)
    table.to_csv(REPO_ROOT / "results" / "beta_effect.csv", index=False)
    print("Saved results/beta_effect.csv")


# ---------------------------------------------------------------------------
# 3. Who receives the water for each beta (test seeds)
# ---------------------------------------------------------------------------
NEIGHBORHOODS = ["N1", "N2 (leaks)", "N3", "N4 (hospital)"]


def plot_neighborhood_service():
    if not all(trained_seeds(beta) for beta in BETAS):
        return print("Skipped neighborhood_service.png: run train_all.py first")
    rows = []
    for beta in BETAS:
        env = AquaFairEnv(beta=beta)
        for seed in trained_seeds(beta):
            model = DQN.load(model_file(beta, seed), device="cpu")
            ratios = [run_episode(env, model, test_seed)["infos"][-1]["service_ratios"]
                      for test_seed in range(20_000, 20_100)]
            rows.append({"beta": beta, "seed": seed, **dict(zip(NEIGHBORHOODS, np.mean(ratios, axis=0)))})
    table = pd.DataFrame(rows)
    table.round(4).to_csv(REPO_ROOT / "results" / "neighborhood_service.csv", index=False)

    fig, axes = plt.subplots(1, 4, figsize=(10, 3.4), sharey=True)
    for ax, name in zip(axes, NEIGHBORHOODS):
        means = [100 * table[table["beta"] == beta][name].mean() for beta in BETAS]
        ax.plot(range(len(BETAS)), means, color="#bbbbbb", linewidth=1.5, zorder=1)
        for x, beta in enumerate(BETAS):
            values = 100 * table[table["beta"] == beta][name]
            ax.plot(np.full(len(values), x), values, "o", color=BETA_COLORS[beta], markersize=5,
                    alpha=0.45, markeredgewidth=0)
            ax.plot(x, means[x], "D", color=BETA_COLORS[beta], markersize=8, markeredgecolor="white")
            ax.annotate(f"{means[x]:.0f}%", (x, values.max()), xytext=(0, 7), ha="center",
                        textcoords="offset points", fontsize=9)
        ax.set_xticks(range(len(BETAS)), [str(beta) for beta in BETAS])
        ax.set_xlim(-0.5, len(BETAS) - 0.5)
        ax.set_xlabel("β")
        ax.set_title(name, loc="left", fontsize=10)
        ax.grid(axis="x", visible=False)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    axes[0].set_ylabel("Share of demand received")
    axes[0].margins(y=0.15)
    fig.text(0.01, -0.01, "100 test episodes (seeds 20,000 to 20,099). Diamond: mean over the "
             "training seeds. Small dots: each training seed.", fontsize=9, color=MUTED, va="top")
    fig.tight_layout()
    save(fig, "neighborhood_service.png")


# ---------------------------------------------------------------------------
# 4. Tank levels during one typical episode, without and with fairness
# ---------------------------------------------------------------------------
def plot_tank_levels(betas=(0, 5), model_seed=0):
    if not all(model_file(beta, model_seed).exists() for beta in betas):
        return print("Skipped tank_levels.png: run train_all.py first")

    agents = {beta: DQN.load(model_file(beta, model_seed), device="cpu") for beta in betas}

    # "Typical" is not chosen by eye: it is the evaluation episode whose unmet
    # demand is the median one for the first agent.
    eval_seeds = list(range(FIRST_EVAL_SEED, FIRST_EVAL_SEED + N_EVAL_EPISODES))
    unmet = []
    for seed in eval_seeds:
        episode = run_episode(AquaFairEnv(beta=betas[0]), agents[betas[0]], seed)
        unmet.append(compute_episode_metrics(episode["infos"], episode["rewards"])["unmet_share"])
    episode_seed = eval_seeds[int(np.argsort(unmet)[len(unmet) // 2])]

    rows = ["N1", "N2 (leaks)", "N3", "N4 (hospital)", "Reservoir"]
    fig, axes = plt.subplots(5, len(betas), figsize=(10, 7.2), sharex=True, sharey=True)
    for col, beta in enumerate(betas):
        episode = run_episode(AquaFairEnv(beta=beta), agents[beta], episode_seed)
        obs = np.array(episode["observations"])
        actions = np.array(episode["actions"])
        supply_on = np.array([info["supply_on"] for info in episode["infos"]])
        ratios = episode["infos"][-1]["service_ratios"]
        hours = np.arange(len(actions))
        for row, name in enumerate(rows):
            ax = axes[row, col]
            for hour in hours[~supply_on]:
                ax.axvspan(hour, hour + 1, color="#f3e3dc", linewidth=0)
            level = obs[:, 12] if row == 4 else obs[:, row]
            color = MUTED if row == 4 else BETA_COLORS[5]
            ax.fill_between(hours, 100 * level, color=color, alpha=0.15, linewidth=0)
            ax.plot(hours, 100 * level, color=color, linewidth=1.8)
            title = name
            if row < 4:
                alone, split = hours[actions == row], hours[actions == 4]
                ax.plot(alone + 0.5, np.full(len(alone), 112), "v", color=ORANGE, markersize=5,
                        markeredgewidth=0)
                ax.plot(split + 0.5, np.full(len(split), 112), "|", color=ORANGE, markersize=6)
                title += f": receives {100 * ratios[row]:.0f}% of its demand"
            ax.set_title(title, loc="left", fontsize=9, fontweight="normal", pad=3)
            ax.set_ylim(0, 122)
            ax.set_yticks([0, 50, 100], ["0%", "50%", "100%"])
            ax.set_xlim(0, 72)
            ax.set_xticks(range(0, 73, 12))
        axes[0, col].annotate(f"DQN, β = {beta}", (0, 1), xytext=(0, 20), fontweight="bold",
                              fontsize=12, xycoords="axes fraction", textcoords="offset points")
        axes[-1, col].set_xlabel("Hour of the episode")
    fig.text(0.01, -0.01, f"Same episode for both agents (evaluation seed {episode_seed}, training "
             f"seed {model_seed}). Line: tank level at the start of each hour.\nOrange triangle: all "
             "the water goes to this tank. Orange tick: water split between the four. Shaded: outage.\n"
             "When the reservoir is empty, sending water changes nothing.",
             fontsize=9, color=MUTED, va="top")
    fig.tight_layout()
    save(fig, "tank_levels.png")


if __name__ == "__main__":
    plot_learning_curves()
    plot_strategy_comparison()
    write_beta_effect()
    plot_neighborhood_service()
    plot_tank_levels()
