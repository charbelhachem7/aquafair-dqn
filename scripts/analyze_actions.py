import argparse
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

ACTION_LABELS = ["N1", "N2", "N3", "N4", "Split\n(all 4)", "Nothing"]
ACTION_COLUMNS = ["N1", "N2", "N3", "N4", "split", "nothing"]
PATTERN = re.compile(r"actions_beta(?P<beta>[0-9.]+)_seed(?P<seed>\d+)\.npy$")


def load_frequencies(results_dir):
    """Return {beta: array (n_seeds, 6)} with the action frequencies per training seed."""
    freqs = {}
    for path in sorted(results_dir.glob("actions_beta*_seed*.npy")):
        match = PATTERN.search(path.name)
        if match is None:
            continue
        beta = float(match["beta"])
        actions = np.load(path)
        counts = np.bincount(actions.ravel(), minlength=6)
        freqs.setdefault(beta, []).append(counts / actions.size)
    return {beta: np.array(v) for beta, v in sorted(freqs.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    freqs = load_frequencies(args.results_dir)
    if not freqs:
        sys.exit(f"No actions_beta*_seed*.npy found in {args.results_dir}. Run evaluate.py first.")

    # Table: mean and std over training seeds, per beta.
    rows = []
    for beta, f in freqs.items():
        rows.append({"beta": beta, "n_seeds": len(f),
                     **{c: f[:, i].mean() for i, c in enumerate(ACTION_COLUMNS)},
                     **{f"{c}_std": f[:, i].std(ddof=1) if len(f) > 1 else 0.0
                        for i, c in enumerate(ACTION_COLUMNS)}})
    table = pd.DataFrame(rows)
    table.to_csv(args.results_dir / "action_frequencies.csv", index=False)
    print((table[["beta", "n_seeds"] + ACTION_COLUMNS] * 1).round(3).to_string(index=False))

    # Figure.
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=120)
    betas = list(freqs)
    width = 0.8 / len(betas)
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(betas)))
    x = np.arange(6)
    for k, beta in enumerate(betas):
        f = freqs[beta]
        std = f.std(axis=0, ddof=1) if len(f) > 1 else np.zeros(6)
        ax.bar(x + (k - (len(betas) - 1) / 2) * width, f.mean(axis=0), width,
               yerr=std, capsize=2, color=colors[k], label=f"β = {beta:g}")
    ax.set_xticks(x)
    ax.set_xticklabels(ACTION_LABELS)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Share of hours")
    ax.set_title("DQN action frequencies by β\n"
                 "(test episodes; mean ± std over training seeds)", fontsize=11)
    ax.legend(title="Fairness weight")
    fig.tight_layout()

    out = args.results_dir / "figures" / "action_frequencies.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()