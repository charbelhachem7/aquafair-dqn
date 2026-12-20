"""Train all 20 DQN agents: 4 values of beta x 5 seeds.

Run from the repo root:
    python scripts/train_all.py                  # everything, several runs side by side
    python scripts/train_all.py --workers 2      # limit how many run at the same time
    python scripts/train_all.py --seeds 0 1 2    # fallback plan: 3 seeds instead of 5

Runs whose model file already exists are skipped, so after a crash you can start
the same command again. To redo one run, delete its file in models/ first.

Summary of every run (time, hardware, metrics on the eval seeds):
    results/training_runs.csv
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import pandas as pd  # noqa: E402

from train import model_file, run_name, train  # noqa: E402

BETAS = [0, 1, 5, 20]
SEEDS = [0, 1, 2, 3, 4]


def write_summary():
    """Collect the run_info.json of every real run (no test/tuning runs) in one CSV."""
    rows = []
    for beta in BETAS:
        for seed in SEEDS:
            path = REPO_ROOT / "logs" / run_name(beta, seed) / "run_info.json"
            if path.exists():
                info = json.loads(path.read_text(encoding="utf-8"))
                row = {key: info[key] for key in
                       ("beta", "seed", "timesteps", "minutes", "cpu", "logical_cores")}
                rows.append({**row, **info["metrics_on_eval_seeds"]})
    out = REPO_ROOT / "results" / "training_runs.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    return out


def main():
    parser = argparse.ArgumentParser(description="Train all the DQN agents.")
    parser.add_argument("--betas", type=float, nargs="+", default=BETAS)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--timesteps", type=int, default=300_000)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                        help="runs at the same time (default: all cores but one)")
    args = parser.parse_args()

    # Seed by seed, so that if we stop early every beta has the same seeds.
    jobs = [(beta, seed) for seed in args.seeds for beta in args.betas]
    todo = [job for job in jobs if not model_file(*job).exists()]
    print(f"{len(jobs)} runs, {len(jobs) - len(todo)} already done, "
          f"{len(todo)} to train with {args.workers} worker(s)")

    start = time.time()
    failed = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(train, beta, seed, args.timesteps, verbose=0): (beta, seed)
                   for beta, seed in todo}
        for count, future in enumerate(as_completed(futures), start=1):
            name = run_name(*futures[future])
            try:
                info = future.result()
            except Exception as error:  # one crash must not stop the other runs
                failed.append(name)
                print(f"[{count}/{len(todo)}] {name} FAILED: {error!r}", flush=True)
                continue
            metrics = info["metrics_on_eval_seeds"]
            print(f"[{count}/{len(todo)}] {name}: {info['minutes']:.1f} min, "
                  f"unmet {metrics['unmet_share']:.3f}, worst served {metrics['worst_served']:.3f}",
                  flush=True)

    print(f"\nFinished in {(time.time() - start) / 60:.1f} min. Summary: {write_summary()}")
    if failed:
        sys.exit(f"FAILED runs (start the same command again): {failed}")


if __name__ == "__main__":
    main()
