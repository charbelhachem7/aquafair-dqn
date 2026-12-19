"""Dummy AquaFair env: same interface as the real one, random values inside.

Lets the baselines / training / evaluation code be written and tested before
the real env is ready. It does NOT simulate water: actions have no effect.

Quick self-test (from the repo root):
    python -m aquafair.dummy_env
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from aquafair.env import (
    EPISODE_LENGTH,
    HOSPITAL_INDEX,
    N_ACTIONS,
    N_NEIGHBORHOODS,
    OBS_HIGH,
    OBS_LOW,
    SHARES,
)


def _jain(x):
    """Jain's fairness index: 1 = perfectly equal, 1/n = one gets everything."""
    total_sq = np.sum(x ** 2)
    if total_sq == 0:
        return 1.0
    return float(np.sum(x) ** 2 / (len(x) * total_sq))


class DummyAquaFairEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, beta: float = 0.0, alpha: float = 1.0, lam: float = 0.1):
        super().__init__()
        self.beta = beta
        self.alpha = alpha
        self.lam = lam

        self.action_space = spaces.Discrete(N_ACTIONS)
        self.observation_space = spaces.Box(OBS_LOW, OBS_HIGH, dtype=np.float32)

        self.t = 0
        self.cum_served = np.zeros(N_NEIGHBORHOODS)
        self.cum_demand = np.zeros(N_NEIGHBORHOODS)

    def _random_obs(self):
        # Any point inside the observation box is a valid dummy observation.
        obs = self.np_random.uniform(OBS_LOW, OBS_HIGH).astype(np.float32)
        obs[16] = self.t / EPISODE_LENGTH  # keep the time feature honest
        return obs

    def reset(self, seed=None, options=None):
        # Seeds self.np_random, so the same seed gives the same dummy episode.
        super().reset(seed=seed)
        self.t = 0
        self.cum_served = np.zeros(N_NEIGHBORHOODS)
        self.cum_demand = np.zeros(N_NEIGHBORHOODS)
        return self._random_obs(), {}

    def step(self, action):
        assert self.action_space.contains(action), f"invalid action {action}"

        # Random but internally consistent numbers, so metrics code can be
        # tested on them: served <= demand and unmet = demand - served.
        demand = SHARES * self.np_random.uniform(0.5, 1.5, size=N_NEIGHBORHOODS)
        served = demand * self.np_random.uniform(0.0, 1.0, size=N_NEIGHBORHOODS)
        unmet = demand - served
        waste = float(self.np_random.uniform(0.0, 0.2))

        self.cum_served += served
        self.cum_demand += demand
        service_ratios = self.cum_served / self.cum_demand

        # Same reward formula as the real env.
        weighted_unmet = np.sum(unmet) + unmet[HOSPITAL_INDEX]
        inequality = 1.0 - _jain(service_ratios)
        reward = -self.alpha * weighted_unmet - self.beta * inequality - self.lam * waste

        self.t += 1
        # The episode has a real end at hour 72, so it's terminated, never truncated.
        terminated = self.t >= EPISODE_LENGTH
        truncated = False

        info = {
            "demand": demand,
            "served": served,
            "unmet": unmet,
            "waste": waste,
            "service_ratios": service_ratios,
            "hospital_short": bool(unmet[HOSPITAL_INDEX] > 0),
            "supply_on": bool(self.np_random.random() < 0.6),
        }
        return self._random_obs(), float(reward), terminated, truncated, info


if __name__ == "__main__":
    from stable_baselines3.common.env_checker import check_env

    env = DummyAquaFairEnv(beta=5.0)
    check_env(env)
    print("check_env: OK")

    obs, info = env.reset(seed=0)
    steps = 0
    terminated = truncated = False
    while not (terminated or truncated):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        steps += 1
    print(f"episode length: {steps}, terminated={terminated}, truncated={truncated}")
    print("info keys:", sorted(info.keys()))
