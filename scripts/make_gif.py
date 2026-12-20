import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import imageio.v2 as imageio  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aquafair.baselines import make_baselines  # noqa: E402
from aquafair.rollout import run_episode  # noqa: E402

NAMES = ["N1", "N2", "N3", "N4", "Reservoir"]
COLORS = ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#7F7F7F"]
ACTION_TEXT = {
    0: "send to N1", 1: "send to N2", 2: "send to N3", 3: "send to N4",
    4: "split between all 4", 5: "send nothing",
}


def make_env(beta, dummy):
    if dummy:
        from aquafair.dummy_env import DummyAquaFairEnv

        return DummyAquaFairEnv(beta=beta)
    from aquafair.env import AquaFairEnv

    return AquaFairEnv(beta=beta)


def render_frame(hour, n_hours, levels, action, supply_on, label):
    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    bars = ax.bar(NAMES, levels, color=COLORS, edgecolor="black", linewidth=1)

    # Highlight the tank(s) receiving water this hour.
    targets = {0: [0], 1: [1], 2: [2], 3: [3], 4: [0, 1, 2, 3], 5: []}[action]
    for i in targets:
        bars[i].set_edgecolor("red")
        bars[i].set_linewidth(3.5)

    for i, level in enumerate(levels):
        ax.text(i, min(level + 0.02, 0.97), f"{level:.0%}", ha="center", fontsize=9)

    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Level (fraction of capacity)")
    ax.set_title(f"{label}  |  hour {hour + 1}/{n_hours}", fontsize=11, pad=22)

    ax.text(0.02, 1.02, f"Action: {ACTION_TEXT[action]}", transform=ax.transAxes,
            fontsize=10, ha="left", va="bottom")
    ax.text(0.98, 1.02, "Supply ON" if supply_on else "OUTAGE (supply OFF)",
            transform=ax.transAxes, fontsize=10, fontweight="bold", ha="right",
            va="bottom", color="#2E7D32" if supply_on else "#C62828")
    if not supply_on:
        fig.patch.set_facecolor("#FDECEA")

    fig.tight_layout()
    fig.canvas.draw()
    frame = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dummy", action="store_true", help="use the dummy env")
    parser.add_argument("--agent", default="space_aware",
                        help="baseline name (ignored if --model is given)")
    parser.add_argument("--model", type=Path, default=None, help="path to a DQN .zip")
    parser.add_argument("--beta", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=20000, help="episode seed")
    parser.add_argument("--fps", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "figures" / "episode.gif")
    args = parser.parse_args()

    env = make_env(args.beta, args.dummy)

    if args.model is not None:
        from stable_baselines3 import DQN

        agent = DQN.load(args.model, device="cpu")
        label = f"DQN (beta={args.beta:g})"
    else:
        baselines = make_baselines(seed=0)
        if args.agent not in baselines:
            sys.exit(f"Unknown baseline '{args.agent}'. Choose from: {list(baselines)}")
        agent = baselines[args.agent]
        label = args.agent

    ep = run_episode(env, agent, args.seed)
    obs = np.asarray(ep["observations"])
    n_hours = len(ep["actions"])

    frames = []
    for t in range(n_hours):
        levels = np.append(obs[t, 0:4], obs[t, 12])
        supply_on = bool(ep["infos"][t]["supply_on"])
        frames.append(render_frame(t, n_hours, levels, ep["actions"][t], supply_on, label))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(args.out, frames, fps=args.fps, loop=0)
    print(f"Saved {n_hours} frames to {args.out}")


if __name__ == "__main__":
    main()
