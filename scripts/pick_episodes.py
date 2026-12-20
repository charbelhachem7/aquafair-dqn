"""Pick a good, a typical and a failed test episode of one DQN model, and plot them.

Selection rule (fixed in advance, not by eye): run the model on the 100 test
seeds (20,000-20,099), then take
    good    = lowest unmet share,
    failed  = highest unmet share,
    typical = unmet share closest to the median.
All 100 episodes are saved in a CSV so the choice can be checked.

Each episode is plotted hour by hour:
    1. tank levels (4 neighborhoods + reservoir), outages shaded in red
    2. the action taken each hour
    3. unmet demand per neighborhood (N4 is the hospital)

Run from the repo root:
    python scripts/pick_episodes.py --beta 5 --train-seed 0
    python scripts/pick_episodes.py --dummy --models-dir tmp_models   # plumbing test

Outputs:
    results/figures/episode_{good,typical,failed}_beta{b}_seed{s}.png
    results/episode_selection_beta{b}_seed{s}.csv
It also prints the make_gif.py command for each selected episode.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aquafair.metrics import compute_episode_metrics  # noqa: E402
from aquafair.rollout import run_episode  # noqa: E402

TEST_SEEDS = list(range(20_000, 20_100))
METRICS = ["unmet_share", "worst_served", "jain", "total_waste",
           "hospital_short_hours", "episode_return"]
NAMES = ["N1", "N2", "N3", "N4 (hospital)", "Reservoir"]
COLORS = ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#7F7F7F"]
ACTION_ROWS = ["N1", "N2", "N3", "N4", "Split", "Nothing"]
ACTION_COLORS = COLORS[:4] + ["black", "#BBBBBB"]


def make_env(beta, dummy):
    if dummy:
        from aquafair.dummy_env import DummyAquaFairEnv

        return DummyAquaFairEnv(beta=beta)
    from aquafair.env import AquaFairEnv

    return AquaFairEnv(beta=beta)


def find_model(models_dir, beta, seed):
    """Accept both dqn_beta5_seed0.zip and dqn_beta5.0_seed0.zip."""
    for tag in (f"{beta:g}", str(float(beta))):
        path = models_dir / f"dqn_beta{tag}_seed{seed}.zip"
        if path.exists():
            return path
    return None


def plot_episode(ep, kind, seed, metrics, beta, out):
    obs = np.asarray(ep["observations"])
    actions = np.asarray(ep["actions"])
    infos = ep["infos"]
    n = len(actions)
    hours = np.arange(n)
    levels = np.column_stack([obs[:, 0:4], obs[:, 12]])
    supply_on = np.array([bool(i["supply_on"]) for i in infos])
    unmet = np.array([np.asarray(i["unmet"], dtype=float) for i in infos])

    fig, axes = plt.subplots(3, 1, figsize=(10, 8.5), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1.3, 2]})
    ax1, ax2, ax3 = axes

    # 1. Levels, outages shaded.
    for t in hours[~supply_on]:
        for ax in axes:
            ax.axvspan(t - 0.5, t + 0.5, color="red", alpha=0.10, lw=0)
    for i in range(5):
        ax1.plot(hours, levels[:, i], color=COLORS[i], lw=2,
                 ls="--" if i == 4 else "-", label=NAMES[i])
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Level (fraction of capacity)")
    handles, labels = ax1.get_legend_handles_labels()
    handles.append(Patch(color="red", alpha=0.25))
    labels.append("Outage (supply OFF)")
    ax1.legend(handles, labels, ncol=3, fontsize=8, loc="upper center",
               bbox_to_anchor=(0.5, 1.28))

    # 2. Actions.
    ax2.scatter(hours, actions, c=[ACTION_COLORS[a] for a in actions], marker="s", s=30)
    ax2.set_yticks(range(6))
    ax2.set_yticklabels(ACTION_ROWS)
    ax2.set_ylim(-0.7, 5.7)
    ax2.set_ylabel("Action")

    # 3. Unmet demand per neighborhood.
    bottom = np.zeros(n)
    for i in range(4):
        ax3.bar(hours, unmet[:, i], bottom=bottom, color=COLORS[i], width=0.85)
        bottom += unmet[:, i]
    ax3.set_ylabel("Unmet demand (units)")
    ax3.set_xlabel("Hour")
    ax3.set_xlim(-0.5, n - 0.5)

    title = (f"DQN beta={beta:g}, {kind} episode (test seed {seed}): "
             f"unmet {metrics['unmet_share']:.1%}, worst served {metrics['worst_served']:.2f}, "
             f"hospital short {metrics['hospital_short_hours']:.0f} h")
    fig.suptitle(title, fontsize=11, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dummy", action="store_true", help="use the dummy env")
    parser.add_argument("--beta", type=float, default=5.0)
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    from stable_baselines3 import DQN

    path = find_model(args.models_dir, args.beta, args.train_seed)
    if path is None:
        sys.exit(f"No model for beta={args.beta:g}, train seed {args.train_seed} "
                 f"in {args.models_dir}")
    model = DQN.load(path, device="cpu")
    env = make_env(args.beta, args.dummy)

    # Run all test episodes and keep them (100 x 72 steps is small).
    episodes, rows = {}, []
    for seed in TEST_SEEDS:
        ep = run_episode(env, model, seed)
        episodes[seed] = ep
        rows.append({"seed": seed,
                     **compute_episode_metrics(ep["infos"], ep["rewards"])})
    df = pd.DataFrame(rows)[["seed"] + METRICS]

    unmet = df["unmet_share"].to_numpy()
    chosen = {
        "good": int(df.loc[unmet.argmin(), "seed"]),
        "typical": int(df.loc[np.abs(unmet - np.median(unmet)).argmin(), "seed"]),
        "failed": int(df.loc[unmet.argmax(), "seed"]),
    }
    df["selected"] = df["seed"].map({v: k for k, v in chosen.items()}).fillna("")

    tag = f"beta{args.beta:g}_seed{args.train_seed}"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = args.out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_dir / f"episode_selection_{tag}.csv", index=False)

    print(f"Model: {path.name}  |  100 test episodes, unmet share: "
          f"min {unmet.min():.3f}, median {np.median(unmet):.3f}, max {unmet.max():.3f}\n")
    for kind, seed in chosen.items():
        metrics = df.loc[df["seed"] == seed, METRICS].iloc[0].to_dict()
        out = fig_dir / f"episode_{kind}_{tag}.png"
        plot_episode(episodes[seed], kind, seed, metrics, args.beta, out)
        print(f"{kind:8s} seed {seed}: unmet {metrics['unmet_share']:.3f}, "
              f"worst served {metrics['worst_served']:.3f}, "
              f"hospital short {metrics['hospital_short_hours']:.0f} h  -> {out.name}")
        print(f"         GIF: python scripts/make_gif.py --model {path} "
              f"--beta {args.beta:g} --seed {seed} --out results/figures/episode_{kind}_{tag}.gif")


if __name__ == "__main__":
    main()
