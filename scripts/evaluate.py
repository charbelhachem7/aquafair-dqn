import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aquafair.baselines import make_baselines  # noqa: E402
from aquafair.metrics import compute_episode_metrics  # noqa: E402
from aquafair.rollout import run_episode  # noqa: E402

TEST_SEEDS = list(range(20_000, 20_100))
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


def find_model(models_dir, beta, seed):
    """Accept both dqn_beta1_seed0.zip and dqn_beta1.0_seed0.zip."""
    for tag in (f"{beta:g}", str(float(beta))):
        path = models_dir / f"dqn_beta{tag}_seed{seed}.zip"
        if path.exists():
            return path
    return None


def run_test(env, agent, seeds):
    """Run agent on every seed. Returns (per-episode metrics DataFrame, actions array)."""
    metrics, actions = [], []
    for seed in seeds:
        ep = run_episode(env, agent, seed)
        metrics.append(compute_episode_metrics(ep["infos"], ep["rewards"]))
        actions.append(ep["actions"])
    return pd.DataFrame(metrics)[METRICS], np.array(actions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dummy", action="store_true", help="use the dummy env")
    parser.add_argument("--betas", type=float, nargs="+", default=[0, 1, 5, 20])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    from stable_baselines3 import DQN

    args.out_dir.mkdir(parents=True, exist_ok=True)
    per_seed_rows = []  # one row per (agent, beta, training seed)
    table_rows = []  # baselines: std over episodes; DQN rows are added afterwards

    for beta in args.betas:
        env = make_env(beta, args.dummy)
        print(f"\n=== beta = {beta:g} ===")

        # Baselines: same 100 test seeds, env with the same beta.
        for name, agent in make_baselines(seed=0).items():
            df, _ = run_test(env, agent, TEST_SEEDS)
            per_seed_rows.append(
                {"agent": name, "beta": beta, "train_seed": np.nan,
                 "status": "ok", **df.mean().to_dict()}
            )
            table_rows.append(
                {"agent": name, "beta": beta, "n": len(df), "std_over": "episodes",
                 **{f"{m}_mean": df[m].mean() for m in METRICS},
                 **{f"{m}_std": df[m].std() for m in METRICS}}
            )
            print(f"baseline {name}: unmet_share = {df['unmet_share'].mean():.3f}")

        # DQN: final model of each training seed.
        for seed in args.seeds:
            path = find_model(args.models_dir, beta, seed)
            if path is None:
                print(f"WARNING: no model for beta={beta:g} seed={seed}")
                per_seed_rows.append(
                    {"agent": "dqn", "beta": beta, "train_seed": seed,
                     "status": "missing", **{m: np.nan for m in METRICS}}
                )
                continue

            model = DQN.load(path, device="cpu")
            df, actions = run_test(env, model, TEST_SEEDS)
            np.save(args.out_dir / f"actions_beta{beta:g}_seed{seed}.npy", actions)
            per_seed_rows.append(
                {"agent": "dqn", "beta": beta, "train_seed": seed,
                 "status": "ok", **df.mean().to_dict()}
            )
            print(f"dqn seed {seed}: unmet_share = {df['unmet_share'].mean():.3f}")

    per_seed = pd.DataFrame(per_seed_rows)
    per_seed.to_csv(args.out_dir / "results_per_seed.csv", index=False)

    # DQN rows of the table: mean/std over training seeds (failed runs included,
    # only missing models are left out).
    dqn_ok = per_seed[(per_seed["agent"] == "dqn") & (per_seed["status"] == "ok")]
    for beta, g in dqn_ok.groupby("beta", sort=False):
        table_rows.append(
            {"agent": "dqn", "beta": beta, "n": len(g), "std_over": "training_seeds",
             **{f"{m}_mean": g[m].mean() for m in METRICS},
             **{f"{m}_std": g[m].std() for m in METRICS}}
        )
    table = pd.DataFrame(table_rows)
    table.to_csv(args.out_dir / "results_table.csv", index=False)

    print("\n" + table[["agent", "beta", "n", "unmet_share_mean", "unmet_share_std",
                        "worst_served_mean", "jain_mean"]].round(3).to_string(index=False))
    print(f"\nSaved results to {args.out_dir}")


if __name__ == "__main__":
    main()