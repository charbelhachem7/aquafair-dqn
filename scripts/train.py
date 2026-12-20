"""Train ONE DQN agent on AquaFair (one value of beta, one seed).

Run from the repo root:
    python scripts/train.py --beta 0 --seed 0                                # a real run
    python scripts/train.py --beta 0 --seed 0 --timesteps 5000 --tag test    # quick test
    python scripts/train.py --beta 0 --seed 0 --tag tune2 --override learning_rate=1e-4   # tuning

To train all 20 agents, use scripts/train_all.py instead.

What it writes (<name> is beta0_seed0, or test_beta0_seed0 with --tag test):
    models/dqn_<name>.zip          the FINAL model, the one we report
    logs/<name>/evaluations.npz    evaluation returns during training (learning curves)
    logs/<name>/run_info.json      settings, time, hardware, metrics on the eval seeds
    logs/tb/<name>_1/              TensorBoard: TD loss and epsilon over time
"""

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

# Lets `python scripts/x.py` find the aquafair package (same lines in every script).
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import DQN  # noqa: E402
from stable_baselines3.common.callbacks import EvalCallback  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402

from aquafair.env import AquaFairEnv  # noqa: E402
from aquafair.metrics import compute_episode_metrics  # noqa: E402

# ---------------------------------------------------------------------------
# DQN settings. Change them ONLY while tuning (beta = 0, seed 0), write every
# attempt in results/tuning_log.md, then freeze them for all 20 runs.
# ---------------------------------------------------------------------------
HYPERPARAMS = dict(
    learning_rate=5e-4,
    buffer_size=100_000,           # how many past steps the agent can replay
    learning_starts=2_000,         # random steps collected before learning begins
    batch_size=64,
    train_freq=4,                  # one learning round every 4 steps...
    gradient_steps=1,              # ...with one gradient update
    target_update_interval=1_000,  # refresh the target network every 1,000 steps
    exploration_fraction=0.3,      # epsilon decreases during the first 30% of training
    exploration_initial_eps=1.0,
    exploration_final_eps=0.05,
    gamma=0.99,
    policy_kwargs=dict(net_arch=[64, 64]),  # 2 hidden layers of 64 neurons
)

EVAL_FREQ = 10_000        # evaluate every 10,000 training steps
N_EVAL_EPISODES = 20
FIRST_EVAL_SEED = 10_000  # eval seeds are 10,000 to 10,019, never the test seeds


class EvalSeedWrapper(gym.Wrapper):
    """Makes every evaluation round play the same 20 episodes.

    EvalCallback calls reset() without a seed, so each round would get new
    random episodes and the learning curve would move just because some episodes
    are easier. Here every reset() takes the next seed from 10,000 to 10,019 and
    then starts again.

    SB3 resets one extra time per round (21 resets for 20 episodes), so the
    order shifts by one each round. Thanks to the modulo (%), 20 episodes in a
    row still always cover all 20 seeds.
    """

    def __init__(self, env):
        super().__init__(env)
        self.reset_count = 0

    def reset(self, seed=None, options=None):
        eval_seed = FIRST_EVAL_SEED + self.reset_count % N_EVAL_EPISODES
        self.reset_count += 1
        return self.env.reset(seed=eval_seed, options=options)


def metrics_on_eval_seeds(model, beta):
    """Mean of each metric for the final greedy policy on the 20 eval seeds."""
    env = AquaFairEnv(beta=beta)
    episodes = []
    for seed in range(FIRST_EVAL_SEED, FIRST_EVAL_SEED + N_EVAL_EPISODES):
        obs, _ = env.reset(seed=seed)
        infos, rewards, done = [], [], False
        while not done:
            action, _ = model.predict(obs, deterministic=True)  # epsilon = 0
            obs, reward, terminated, truncated, info = env.step(int(action))
            infos.append(info)
            rewards.append(reward)
            done = terminated or truncated
        episodes.append(compute_episode_metrics(infos, rewards))
    return {key: float(np.mean([e[key] for e in episodes])) for key in episodes[0]}


def cpu_name():
    """Readable CPU model for the report (Linux hides it in /proc/cpuinfo)."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def run_name(beta, seed, tag=""):
    """beta0_seed0, or tune1_beta0_seed0 with a tag. The :g writes 0.0 as "0"."""
    name = f"beta{beta:g}_seed{seed}"
    return f"{tag}_{name}" if tag else name


def model_file(beta, seed, tag=""):
    return REPO_ROOT / "models" / f"dqn_{run_name(beta, seed, tag)}.zip"


def train(beta, seed, timesteps=300_000, tag="", overrides=None, verbose=1):
    """Train one agent, save everything, return its run_info dictionary."""
    # Safety: every real run must use exactly the frozen settings above.
    if overrides and not tag:
        raise ValueError("--override is only for tuning: give the run a --tag too.")
    hyperparams = {**HYPERPARAMS, **(overrides or {})}

    # The network is tiny: one thread is enough, and it lets train_all.py
    # run several trainings side by side without slowing each other down.
    torch.set_num_threads(1)

    name = run_name(beta, seed, tag)
    model_path = model_file(beta, seed, tag)
    log_dir = REPO_ROOT / "logs" / name

    train_env = Monitor(AquaFairEnv(beta=beta))
    eval_env = Monitor(EvalSeedWrapper(AquaFairEnv(beta=beta)))

    eval_callback = EvalCallback(
        eval_env,
        eval_freq=EVAL_FREQ,
        n_eval_episodes=N_EVAL_EPISODES,
        deterministic=True,             # greedy policy, epsilon = 0
        log_path=str(log_dir),
        verbose=verbose,
    )

    # seed=... fixes the network's first weights, the exploration and the
    # training episodes, so the same command can be reproduced.
    model = DQN(
        "MlpPolicy",
        train_env,
        seed=seed,
        device="cpu",
        tensorboard_log=str(REPO_ROOT / "logs" / "tb"),
        verbose=0,
        **hyperparams,
    )

    start = time.time()
    model.learn(total_timesteps=timesteps, callback=eval_callback, tb_log_name=name)
    minutes = (time.time() - start) / 60

    metrics = metrics_on_eval_seeds(model, beta)
    run_info = {
        "name": name,
        "beta": beta,
        "seed": seed,
        "timesteps": timesteps,
        "minutes": round(minutes, 2),
        "cpu": cpu_name(),
        "logical_cores": os.cpu_count(),
        "hyperparams": hyperparams,
        "metrics_on_eval_seeds": metrics,
    }
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "run_info.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")

    # Saved last on purpose: train_all.py treats an existing model file as
    # "this run is completely finished".
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)

    return run_info


def parse_override(text):
    """"learning_rate=1e-4" -> ("learning_rate", 0.0001), "net=128,128" -> two layers of 128."""
    key, value = text.split("=", 1)
    if key == "net":
        return "policy_kwargs", dict(net_arch=[int(size) for size in value.split(",")])
    if key not in HYPERPARAMS:
        raise argparse.ArgumentTypeError(f"unknown setting {key!r}, choose from {list(HYPERPARAMS)}")
    return key, type(HYPERPARAMS[key])(float(value))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train one DQN agent on AquaFair.")
    parser.add_argument("--beta", type=float, required=True, help="fairness weight: 0, 1, 5 or 20")
    parser.add_argument("--seed", type=int, required=True, help="training seed: 0 to 4")
    parser.add_argument("--timesteps", type=int, default=300_000)
    parser.add_argument("--tag", default="", help="prefix for test and tuning runs, e.g. tune1")
    parser.add_argument("--override", type=parse_override, action="append", default=[],
                        metavar="SETTING=VALUE", help="change one DQN setting (tuning only)")
    args = parser.parse_args()
    if args.override and not args.tag:
        parser.error("--override is only for tuning: give the run a --tag too.")

    info = train(args.beta, args.seed, args.timesteps, args.tag, dict(args.override))

    saved_to = model_file(args.beta, args.seed, args.tag).relative_to(REPO_ROOT)
    print(f"\nDone: {info['name']} in {info['minutes']:.1f} min, saved to {saved_to}")
    for key, value in info["metrics_on_eval_seeds"].items():
        print(f"  {key:22s} {value:.3f}")
