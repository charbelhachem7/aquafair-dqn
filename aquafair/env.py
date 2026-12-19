"""AquaFair environment.

For now this file only holds the shared constants, so the baselines and
training code can import them. The real AquaFairEnv class comes next.

Units: 1 unit = mean hourly demand of the whole city.
"""

import numpy as np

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
