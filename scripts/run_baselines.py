import argparse
import sys
from pathlib import Path

import pandas as pd

# Make `import aquafair` work when running `python scripts/run_baselines.py`.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aquafair.baselines import make_baselines  # noqa: E402
from aquafair.metrics import compute_episode_metrics  # noqa: E402
from aquafair.rollout import run_episode  # noqa: E402

TEST_SEEDS = range(20_000, 20_100)  # reserved for evaluate.py, never used here
RULES = ["round_robin", "max_shortage", "space_aware"]
METRICS = [
    "unmet_share",
    "worst_served",
    "jain",
    "total_waste",
    "hospital_short_hours",
    "episode_return",
]


def make_env(beta, dummy):
    if dummy:
        from aquafair.dummy_env import DummyAquaFairEnv

        return DummyAquaFairEnv(beta=beta)
    from aquafair.env import AquaFairEnv

    return AquaFairEnv(beta=beta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dummy", action="store_true", help="use the dummy env")
    parser.add_argument("--beta", type=float, default=0.0)
    parser.add_argument("--start-seed", type=int, default=30_000)
    parser.add_argument("--n-episodes", type=int, default=100)
    args = parser.parse_args()

    seeds = list(range(args.start_seed, args.start_seed + args.n_episodes))
    if set(seeds) & set(TEST_SEEDS):
        sys.exit("These seeds overlap the test seeds (20000-20099). Pick others.")

    env = make_env(args.beta, args.dummy)
    rows = []
    for name, agent in make_baselines(seed=0).items():
        episodes = []
        for seed in seeds:
            ep = run_episode(env, agent, seed)
            episodes.append(compute_episode_metrics(ep["infos"], ep["rewards"]))
        mean = pd.DataFrame(episodes)[METRICS].mean()
        rows.append({"agent": name, **mean.to_dict()})
        print(f"done: {name}")

    table = pd.DataFrame(rows).set_index("agent")

    print(f"\nBaselines on seeds {seeds[0]}-{seeds[-1]} "
          f"({'dummy' if args.dummy else 'real'} env, beta={args.beta:g})\n")
    print(table.round(3).to_string())

    out = ROOT / "results" / "baselines_nontest.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out)
    print(f"\nSaved to {out}")

    # Checkpoint M2: Random must be worse than every rule on unmet share.
    random_unmet = table.loc["random", "unmet_share"]
    worse = [r for r in RULES if table.loc[r, "unmet_share"] >= random_unmet]
    print("\nCheckpoint (Random worse than every rule on unmet_share):")
    if args.dummy:
        print("  Not meaningful on the dummy env (random values). Run on the real env.")
    elif worse:
        print(f"  FAIL: not better than Random: {worse}. Tell Charbel with these numbers.")
    else:
        print("  PASS")
    print("  Pilot sanity numbers: Random ~49%, Round-robin ~44%, "
          "Max-shortage ~40%, Space-aware ~33%")


if __name__ == "__main__":
    main()