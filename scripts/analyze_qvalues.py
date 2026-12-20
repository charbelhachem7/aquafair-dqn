"""Look inside the trained agents: Q-values, predicted vs obtained return, stability.

Run from the repo root, after train_all.py:
    python scripts/analyze_qvalues.py

Writes:
    results/qvalues_key_states.csv        Q-value of each action in 4 key states, all agents
    results/q_predicted_vs_obtained.csv          predicted vs obtained return, one row per agent
    results/training_stability.csv        one row per agent
    results/water_hoarding.csv            hours spent saving water while every tank is empty
    results/figures/qvalues_key_states.png
    results/figures/q_predicted_vs_obtained.png
    results/figures/training_stability.png
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from stable_baselines3 import DQN  # noqa: E402
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402

from aquafair.env import (ACTION_PRESERVE, EPISODE_LENGTH, RESERVOIR_CAPACITY,  # noqa: E402
                          SUPPLY_WHEN_ON, AquaFairEnv)
from aquafair.rollout import run_episode  # noqa: E402
from plot import (BETA_COLORS, INK, MUTED, ORANGE, load_eval_returns, plt, save,  # noqa: E402
                  trained_seeds)
from train import model_file, run_name  # noqa: E402
from train_all import BETAS  # noqa: E402

RESULTS = REPO_ROOT / "results"
TEST_SEEDS = range(20_000, 20_100)  # the models are frozen here: nothing is tuned on these
ACTION_LABELS = ["N1", "N2", "N3", "N4", "Split", "Save"]


def q_values(model, obs):
    """Q-value of the 6 actions in one state."""
    with torch.no_grad():
        return model.q_net(model.policy.obs_to_tensor(obs)[0]).numpy()[0]


# ---------------------------------------------------------------------------
# 1. Q-values in key states
# ---------------------------------------------------------------------------
def make_state(hour, tanks, ratios, reservoir, supply, demand):
    """Build an observation by hand, in the order of README section 3.5."""
    angle = 2 * np.pi * (hour % 24) / 24
    return np.array([*tanks, *[demand] * 4, *ratios, reservoir, supply,
                     np.sin(angle), np.cos(angle), hour / EPISODE_LENGTH], dtype=np.float32)


# Tanks and reservoir are fractions of capacity. Demand: 1.5 = noon, 1.0 = 6 am or 6 pm.
KEY_STATES = {
    "N2 has been starved, N1 is full": make_state(
        hour=36, tanks=[0.95, 0.0, 0.5, 0.5], ratios=[0.9, 0.3, 0.8, 0.8],
        reservoir=0.4, supply=SUPPLY_WHEN_ON, demand=1.5),
    "Outage, little water left": make_state(
        hour=42, tanks=[0.2, 0.2, 0.2, 0.2], ratios=[0.7, 0.7, 0.7, 0.7],
        reservoir=0.12, supply=0.0, demand=1.0),
    "Reservoir full, supply on": make_state(
        hour=30, tanks=[0.5, 0.5, 0.5, 0.5], ratios=[0.8, 0.8, 0.8, 0.8],
        reservoir=1.0, supply=SUPPLY_WHEN_ON, demand=1.0),
    "Hospital tank empty": make_state(
        hour=36, tanks=[0.4, 0.4, 0.4, 0.0], ratios=[0.7, 0.7, 0.7, 0.7],
        reservoir=0.3, supply=SUPPLY_WHEN_ON, demand=1.5),
}


def analyze_key_states(models):
    rows = []
    for state, obs in KEY_STATES.items():
        for (beta, seed), model in models.items():
            q = q_values(model, obs)
            rows.append({"state": state, "beta": beta, "seed": seed,
                         **dict(zip(ACTION_LABELS, q)), "chosen": ACTION_LABELS[int(q.argmax())]})
    table = pd.DataFrame(rows)
    table.round(3).to_csv(RESULTS / "qvalues_key_states.csv", index=False)

    blues = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#9dc8f7", "#257de0", "#0e3d7e"])
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 5.6))
    for ax, state in zip(axes.flat, KEY_STATES):
        votes = np.zeros((len(BETAS), 6))
        gaps = np.zeros((len(BETAS), 6))
        for i, beta in enumerate(BETAS):
            part = table[(table["state"] == state) & (table["beta"] == beta)]
            q = part[ACTION_LABELS].to_numpy()
            votes[i] = [np.mean(part["chosen"] == label) for label in ACTION_LABELS]
            gaps[i] = (q - q.max(axis=1, keepdims=True)).mean(axis=0)  # 0 = always the best
        ax.imshow(votes, cmap=blues, vmin=0, vmax=1, aspect="auto")
        for i in range(len(BETAS)):
            for a in range(6):
                ax.text(a, i, f"{gaps[i, a]:.1f}".replace("-0.0", "0.0").replace("-", "−"), ha="center",
                        va="center", fontsize=9, color="white" if votes[i, a] > 0.5 else INK)
        ax.set_xticks(range(6), ACTION_LABELS)
        ax.set_yticks(range(len(BETAS)), [f"β = {beta}" for beta in BETAS])
        ax.set_title(state, loc="left", fontsize=10)
        ax.grid(False)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    n_seeds = table["seed"].nunique()
    fig.text(0.01, -0.01, f"Color: share of the {n_seeds} training seeds whose agent picks this action "
             "(darkest = all of them).\nNumber: Q-value minus the Q-value of the best action, mean over "
             "seeds (0 = best action for every seed). Scales differ between β.",
             fontsize=9, color=MUTED, va="top")
    fig.tight_layout()
    save(fig, "qvalues_key_states.png")
    return table


# ---------------------------------------------------------------------------
# 2. Does the agent get the return it expects?
# ---------------------------------------------------------------------------
def analyze_predictions(models):
    """Compare max Q with the discounted return really obtained from the same hour on."""
    rows, gap_by_hour = [], {beta: [] for beta in BETAS}
    for (beta, seed), model in models.items():
        env, predicted, obtained = AquaFairEnv(beta=beta), [], []
        for test_seed in TEST_SEEDS:
            episode = run_episode(env, model, test_seed)
            with torch.no_grad():
                obs = torch.as_tensor(np.array(episode["observations"]))
                predicted.append(model.q_net(obs).max(dim=1).values.numpy())
            # Discounted return from each hour to the end, computed backwards.
            returns, future = np.zeros(EPISODE_LENGTH), 0.0
            for t in reversed(range(EPISODE_LENGTH)):
                future = episode["rewards"][t] + model.gamma * future
                returns[t] = future
            obtained.append(returns)
        predicted, obtained = np.array(predicted), np.array(obtained)  # (episodes, hours)
        gap_by_hour[beta].append((predicted - obtained).mean(axis=0))
        start_predicted, start_obtained = predicted[:, 0], obtained[:, 0]
        rows.append({"beta": beta, "seed": seed,
                     "predicted_at_start": start_predicted.mean(),
                     "obtained_from_start": start_obtained.mean(),
                     "gap_at_start": (start_predicted - start_obtained).mean(),
                     "gap_all_hours": (predicted - obtained).mean(),
                     "correlation_at_start": np.corrcoef(start_predicted, start_obtained)[0, 1]})
    table = pd.DataFrame(rows)
    table.round(3).to_csv(RESULTS / "q_predicted_vs_obtained.csv", index=False)

    fig, (ax, ax_hours) = plt.subplots(1, 2, figsize=(11, 4.4), width_ratios=[1.15, 1])
    y, ticks, labels = 0, [], []
    for beta in BETAS:
        part = table[table["beta"] == beta]
        ticks.append(y + (len(part) - 1) / 2)
        labels.append(f"β = {beta}")
        for _, run in part.iterrows():
            ends = [run["obtained_from_start"], run["predicted_at_start"]]
            ax.plot(ends, [y, y], color="#cccccc", linewidth=2, zorder=1)
            ax.plot(ends[0], y, "o", color=BETA_COLORS[5], markersize=9,
                    label="Really obtained" if y == 0 else None)
            ax.plot(ends[1], y, "o", color=ORANGE, markersize=5.5,
                    label="Predicted (max Q)" if y == 0 else None)
            y += 1
        y += 1
    ax.set_title("At the first hour, one line per training seed", loc="left", pad=26)
    ax.set_yticks(ticks, labels, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Discounted return until the end (γ = 0.99)")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, borderaxespad=0.1)

    for beta in BETAS:
        ax_hours.plot(range(EPISODE_LENGTH), np.mean(gap_by_hour[beta], axis=0),
                      color=BETA_COLORS[beta], linewidth=2, label=f"β = {beta}")
    ax_hours.axhline(0, color=INK, linewidth=1)
    ax_hours.set_title("Predicted minus obtained, hour by hour", loc="left", pad=26)
    ax_hours.set_xlabel("Hour of the episode")
    ax_hours.set_xticks(range(0, 73, 12))
    ax_hours.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=4, borderaxespad=0.1,
                    columnspacing=1.2, handlelength=1.4)
    fig.text(0.01, -0.01, "Means over 100 test episodes; the right panel also averages the training seeds. "
             "Above 0: too optimistic. Below 0: too pessimistic.", fontsize=9, color=MUTED, va="top")
    fig.tight_layout()
    save(fig, "q_predicted_vs_obtained.png")
    return table


# ---------------------------------------------------------------------------
# 3. Training stability: TD loss, exploration, spread between seeds
# ---------------------------------------------------------------------------
def read_tensorboard(beta, seed, tag):
    """Steps and values of one TensorBoard curve (latest run if there are several)."""
    folders = list((REPO_ROOT / "logs" / "tb").glob(f"{run_name(beta, seed)}_*"))
    if not folders:
        return None, None
    latest = max(folders, key=lambda folder: int(folder.name.rsplit("_", 1)[1]))
    events = EventAccumulator(str(latest), size_guidance={"scalars": 0})  # 0 = keep every point
    events.Reload()
    points = events.Scalars(tag)
    return np.array([p.step for p in points]), np.array([p.value for p in points])


def analyze_stability():
    rows = []
    grid = np.arange(5_000, 300_001, 2_500)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for beta in BETAS:
        seeds = trained_seeds(beta)
        steps, returns = load_eval_returns(beta)
        losses = []
        for seed, curve in zip(seeds, returns):
            loss_steps, loss = read_tensorboard(beta, seed, "train/loss")
            row = {"beta": beta, "seed": seed, "final_return": curve[-1], "best_return": curve.max(),
                   "best_at_step": steps[curve.argmax()],
                   # After exploration ends (30%): the lowest point reached by the curve.
                   "worst_return_after_100k": curve[steps >= 100_000].min()}
            if loss is not None:
                smooth = pd.Series(loss).rolling(50, min_periods=1).mean()
                losses.append(np.interp(grid, loss_steps, smooth))
                row["loss_at_100k"] = np.interp(100_000, loss_steps, smooth)
                row["loss_at_end"] = smooth.iloc[-1]
            rows.append(row)
        color = BETA_COLORS[beta]
        if losses:
            axes[0].plot(grid / 1000, np.mean(losses, axis=0), color=color, linewidth=2, label=f"β = {beta}")
        axes[2].plot(steps / 1000, returns.std(axis=0, ddof=1), color=color, linewidth=2, label=f"β = {beta}")
    eps_steps, epsilon = read_tensorboard(BETAS[0], trained_seeds(BETAS[0])[0], "rollout/exploration_rate")
    if epsilon is not None:
        axes[1].plot(eps_steps / 1000, epsilon, color=INK, linewidth=2)

    axes[0].set_yscale("log")
    axes[0].set_title("TD loss (log scale, mean of seeds)", loc="left")
    axes[1].set_title("Exploration rate ε (same for every run)", loc="left")
    axes[1].set_ylim(0, 1.05)
    axes[2].set_yscale("log")
    axes[2].set_title("Spread of evaluation returns between\nseeds (standard deviation, log scale)", loc="left")
    for ax in axes:
        ax.set_xlabel("Environment steps (thousands)")
    axes[0].legend(ncol=2, fontsize=9)
    axes[2].legend(ncol=2, fontsize=9)
    fig.tight_layout()
    save(fig, "training_stability.png")
    table = pd.DataFrame(rows)
    table.round(4).to_csv(RESULTS / "training_stability.csv", index=False)
    return table


# ---------------------------------------------------------------------------
# 4. Failure case: saving water while every tank is empty
# ---------------------------------------------------------------------------
def analyze_hoarding(models):
    """Hours per episode with action "Save", >= 1 unit in the reservoir and 4 empty tanks."""
    rows = []
    for (beta, seed), model in models.items():
        env, hours = AquaFairEnv(beta=beta), 0
        for test_seed in TEST_SEEDS:
            episode = run_episode(env, model, test_seed)
            obs, actions = np.array(episode["observations"]), np.array(episode["actions"])
            all_tanks_empty = (obs[:, :4] < 0.01).all(axis=1)
            has_water = obs[:, 12] * RESERVOIR_CAPACITY >= 1
            hours += np.sum((actions == ACTION_PRESERVE) & has_water & all_tanks_empty)
        rows.append({"beta": beta, "seed": seed, "hoarding_hours_per_episode": hours / len(TEST_SEEDS)})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "water_hoarding.csv", index=False)
    return table


def main():
    models = {(beta, seed): DQN.load(model_file(beta, seed), device="cpu")
              for beta in BETAS for seed in trained_seeds(beta)}
    if not models:
        sys.exit("No trained model found: run train_all.py first")
    print(f"{len(models)} models loaded\n")

    states = analyze_key_states(models)
    print(states.groupby(["state", "beta"])["chosen"].agg(lambda c: ", ".join(c)).to_string(), "\n")

    predictions = analyze_predictions(models)
    print(predictions.drop(columns="seed").groupby("beta").mean().round(2).to_string(), "\n")

    stability = analyze_stability()
    print(stability.round(3).to_string(index=False), "\n")

    hoarding = analyze_hoarding(models)
    print("Hours per episode saving water while every tank is empty:")
    print(hoarding.pivot(index="beta", columns="seed", values="hoarding_hours_per_episode").to_string())


if __name__ == "__main__":
    main()
