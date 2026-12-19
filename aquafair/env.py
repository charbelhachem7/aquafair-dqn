"""AquaFair environment.

A city with 4 neighborhoods and one reservoir. Every hour the agent picks
which neighborhood gets water. Full spec: README.md section 3.

Units: 1 unit = mean hourly demand of the whole city.
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from aquafair.metrics import jain

# ---------------------------------------------------------------------------
# City layout (shared with baselines.py: do not change without telling the team)
# ---------------------------------------------------------------------------
N_NEIGHBORHOODS = 4

# Mean hourly demand of each neighborhood, in units (they sum to 1).
SHARES = np.array([0.40, 0.30, 0.20, 0.10])

# Fraction of the water sent that never arrives. N2 (index 1) leaks.
PIPE_LOSS = np.array([0.05, 0.40, 0.05, 0.05])

# N4 (index 3) has the hospital: its unmet demand counts x2 in the reward only.
HOSPITAL_INDEX = 3

# Each tank holds 6 hours of that neighborhood's mean demand.
TANK_CAPACITY = 6 * SHARES

RESERVOIR_CAPACITY = 10.0
MAX_FLOW = 1.5          # most water that can leave the reservoir in one hour
EPISODE_LENGTH = 72     # 3 days of hourly steps

N_ACTIONS = 6           # 0-3: serve one neighborhood, 4: split equally, 5: send nothing
ACTION_SPLIT = 4
ACTION_PRESERVE = 5

# ---------------------------------------------------------------------------
# Supply (decision: the 0.8 mean INCLUDES outages, see README section 3)
# ---------------------------------------------------------------------------
P_ON_TO_OFF = 0.10      # each hour, chance that a running supply cuts off
P_OFF_TO_ON = 0.15      # each hour, chance that a cut supply comes back

# Long-run fraction of hours with supply ON = 0.15 / (0.10 + 0.15) = 0.6.
FRACTION_ON = P_OFF_TO_ON / (P_ON_TO_OFF + P_OFF_TO_ON)

MEAN_SUPPLY = 0.8                              # average over all hours
SUPPLY_WHEN_ON = MEAN_SUPPLY / FRACTION_ON     # about 1.33 units/hour when ON
SUPPLY_NOISE = 0.3                             # supply = SUPPLY_WHEN_ON x U(0.7, 1.3)

# ---------------------------------------------------------------------------
# Demand: mean_i x (1 + 0.5 sin(2 pi (h - 6) / 24)) x U(0.7, 1.3)
# The -6 shift puts the daily peak at noon (h = 12) and the low at midnight.
# ---------------------------------------------------------------------------
DEMAND_CYCLE_AMPLITUDE = 0.5
DEMAND_PEAK_SHIFT = 6
DEMAND_NOISE = 0.3

# ---------------------------------------------------------------------------
# Start of an episode: tanks and reservoir filled at random in [10%, 60%].
# ---------------------------------------------------------------------------
INITIAL_FILL_MIN = 0.1
INITIAL_FILL_MAX = 0.6

# ---------------------------------------------------------------------------
# Observation bounds, Box(17,). Index order is the team contract:
#   0-3   tank level / capacity             in [0, 1]
#   4-7   demand / mean demand              max 1.5 x 1.3 = 1.95
#   8-11  cumulative service ratio          in [0, 1]
#   12    reservoir level / capacity        in [0, 1]
#   13    supply this hour (units)          max 1.33 x 1.3 = 1.73
#   14-15 sin, cos of hour of day           in [-1, 1]
#   16    t / 72                            in [0, 1]
# ---------------------------------------------------------------------------
OBS_SIZE = 17
OBS_LOW = np.zeros(OBS_SIZE, dtype=np.float32)
OBS_LOW[14:16] = -1.0
OBS_HIGH = np.ones(OBS_SIZE, dtype=np.float32)
OBS_HIGH[4:8] = 2.0
OBS_HIGH[13] = 2.0


class AquaFairEnv(gym.Env):
    """Water distribution env. Only beta changes between experiments."""

    metadata = {"render_modes": []}

    def __init__(self, beta: float = 0.0, alpha: float = 1.0, lam: float = 0.1):
        super().__init__()
        self.beta = beta      # weight of the fairness penalty (0, 1, 5 or 20)
        self.alpha = alpha    # weight of unmet demand (fixed at 1)
        self.lam = lam        # weight of waste (fixed at 0.1)

        self.action_space = spaces.Discrete(N_ACTIONS)
        self.observation_space = spaces.Box(OBS_LOW, OBS_HIGH, dtype=np.float32)

        # The real values are set in reset(); these are placeholders.
        self.t = 0
        self.tanks = np.zeros(N_NEIGHBORHOODS)
        self.reservoir = 0.0
        self.supply_on = True
        self.supply = 0.0                       # water arriving this hour
        self.demand = np.zeros(N_NEIGHBORHOODS)  # demand of this hour
        self.cum_served = np.zeros(N_NEIGHBORHOODS)
        self.cum_demand = np.zeros(N_NEIGHBORHOODS)

    # ------------------------------------------------------------------
    # Random draws. Everything goes through self.np_random, which
    # reset(seed=...) seeds, so the same seed always gives the same episode.
    # ------------------------------------------------------------------
    def _draw_demand(self):
        hour = self.t % 24
        daily_cycle = 1 + DEMAND_CYCLE_AMPLITUDE * np.sin(
            2 * np.pi * (hour - DEMAND_PEAK_SHIFT) / 24
        )
        noise = self.np_random.uniform(
            1 - DEMAND_NOISE, 1 + DEMAND_NOISE, size=N_NEIGHBORHOODS
        )
        return SHARES * daily_cycle * noise

    def _draw_supply(self):
        if not self.supply_on:
            return 0.0
        noise = self.np_random.uniform(1 - SUPPLY_NOISE, 1 + SUPPLY_NOISE)
        return SUPPLY_WHEN_ON * noise

    def _update_outage(self):
        # Two-state Markov chain, checked once per hour.
        if self.supply_on:
            self.supply_on = self.np_random.random() >= P_ON_TO_OFF
        else:
            self.supply_on = self.np_random.random() < P_OFF_TO_ON

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _service_ratios(self):
        # Decision: before anyone has asked for water (0/0), the ratio is 1.0.
        ratios = np.ones(N_NEIGHBORHOODS)
        asked = self.cum_demand > 0
        ratios[asked] = self.cum_served[asked] / self.cum_demand[asked]
        return ratios

    def _get_obs(self):
        hour = self.t % 24
        obs = np.empty(OBS_SIZE, dtype=np.float32)
        obs[0:4] = self.tanks / TANK_CAPACITY
        obs[4:8] = self.demand / SHARES
        obs[8:12] = self._service_ratios()
        obs[12] = self.reservoir / RESERVOIR_CAPACITY
        obs[13] = self.supply
        obs[14] = np.sin(2 * np.pi * hour / 24)
        obs[15] = np.cos(2 * np.pi * hour / 24)
        obs[16] = self.t / EPISODE_LENGTH
        return obs

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)  # seeds self.np_random

        self.t = 0  # decision: every episode starts at midnight
        fill = self.np_random.uniform(
            INITIAL_FILL_MIN, INITIAL_FILL_MAX, size=N_NEIGHBORHOODS + 1
        )
        self.tanks = TANK_CAPACITY * fill[:N_NEIGHBORHOODS]
        self.reservoir = RESERVOIR_CAPACITY * fill[N_NEIGHBORHOODS]

        # Decision: the first hour is ON with probability 0.6 (the long-run
        # share), so the 0.8 units/hour average also holds inside an episode.
        self.supply_on = self.np_random.random() < FRACTION_ON

        self.cum_served = np.zeros(N_NEIGHBORHOODS)
        self.cum_demand = np.zeros(N_NEIGHBORHOODS)

        # Draw the first hour's demand and supply now, so the first
        # observation shows what the agent will face in its first step.
        self.demand = self._draw_demand()
        self.supply = self._draw_supply()
        return self._get_obs(), {}

    def step(self, action):
        action = int(action)
        assert self.action_space.contains(action), f"invalid action {action}"

        # 1. Take water out of the reservoir.
        flow = min(MAX_FLOW, self.reservoir)
        sent = np.zeros(N_NEIGHBORHOODS)
        if action < N_NEIGHBORHOODS:
            sent[action] = flow
        elif action == ACTION_SPLIT:
            sent[:] = flow / N_NEIGHBORHOODS
        # ACTION_PRESERVE: send nothing, sent stays at 0.
        self.reservoir -= sent.sum()

        # 2. Pipe losses: part of what is sent never arrives (N2 loses 40%).
        arrived = sent * (1 - PIPE_LOSS)

        # 3. Fill the tanks; whatever does not fit overflows and is wasted.
        self.tanks += arrived
        tank_overflow = np.maximum(self.tanks - TANK_CAPACITY, 0.0)
        self.tanks = np.minimum(self.tanks, TANK_CAPACITY)

        # 4. People use water from their tank.
        demand = self.demand
        served = np.minimum(self.tanks, demand)
        unmet = demand - served
        self.tanks -= served

        # 5. This hour's supply arrives; above capacity it overflows.
        self.reservoir += self.supply
        reservoir_overflow = max(self.reservoir - RESERVOIR_CAPACITY, 0.0)
        self.reservoir = min(self.reservoir, RESERVOIR_CAPACITY)
        waste = float(tank_overflow.sum() + reservoir_overflow)

        # 6. Running totals for the fairness term.
        self.cum_served += served
        self.cum_demand += demand
        service_ratios = self._service_ratios()

        # 7. Reward. The hospital's unmet demand counts twice (here only, not
        # in info). Pipe losses are not waste: they already show up as unmet.
        weighted_unmet = unmet.sum() + unmet[HOSPITAL_INDEX]
        inequality = 1.0 - jain(service_ratios)
        reward = -self.alpha * weighted_unmet - self.beta * inequality - self.lam * waste

        info = {
            "demand": demand.copy(),
            "served": served,
            "unmet": unmet,
            "waste": waste,
            "service_ratios": service_ratios,
            "hospital_short": bool(unmet[HOSPITAL_INDEX] > 0),
            "supply_on": bool(self.supply_on),  # was the supply on THIS hour
        }

        # 8. Outage state for the next hour, advance time, draw the next
        # hour's demand and supply (so the next observation matches them).
        self._update_outage()
        self.t += 1
        self.demand = self._draw_demand()
        self.supply = self._draw_supply()

        # The episode really ends at hour 72: terminated, never truncated.
        # (With truncated, SB3 would still count value after hour 72.)
        terminated = self.t >= EPISODE_LENGTH
        truncated = False
        return self._get_obs(), float(reward), terminated, truncated, info
