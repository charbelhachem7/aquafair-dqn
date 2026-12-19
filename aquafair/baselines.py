import numpy as np
from aquafair.env import (MAX_FLOW,
                          PIPE_LOSS,
                          RESERVOIR_CAPACITY,
                          SHARES,
                          TANK_CAPACITY,
                          )
SEND_SPLIT=4
SEND_NOTHING=5

# SpaceAware sends to one tank only if that tank can absorb at least this
# fraction of what would arrive.
SPACE_FRACTION=0.9
EPS=1e-9

class BaselineAgent:
    """Base class: predict(obs) -> int and reset()."""
    name="baseline"
    def reset(self):
        pass
    def predict(self,obs):
        raise NotImplementedError

class RandomAgent(BaselineAgent):
    """Uniform over the 6 actions, with its own RNG."""
    name="random"
    def __init__(self,seed=0):
        self.rng=np.random.default.rng(seed)
    def predict(self,obs):
        return int(self.rng.integers(6))
    
class RoundRobin(BaselineAgent):
    """0, 1, 2, 3, 0, ... restarted at 0 every episode."""

    name = "round_robin"

    def __init__(self):
        self.counter = 0

    def reset(self):
        self.counter = 0

    def predict(self, obs):
        action = self.counter % 4
        self.counter += 1
        return action

class MaxShortage(BaselineAgent):
    """Serve the neighborhood with the largest (demand - tank level), in units."""

    name = "max_shortage"

    def predict(self, obs):
        tank = np.asarray(obs[0:4]) * TANK_CAPACITY
        demand = np.asarray(obs[4:8]) * SHARES
        shortage = demand - tank
        return int(np.argmax(shortage))

class SpaceAware(BaselineAgent):
    """Avoid overflow by sending where there is room.

    1. Find the tank with the most free space (in units).
    2. If it can take >= 90% of what would arrive (flow * (1 - pipe loss)),
       send to it.
    3. Else, if the equal split fits in every tank, use action 4.
    4. Else, send nothing.
    """

    name = "space_aware"

    def predict(self, obs):
        tank = np.asarray(obs[0:4]) * TANK_CAPACITY
        reservoir = float(obs[12]) * RESERVOIR_CAPACITY
        flow = min(MAX_FLOW, reservoir)
        if flow <= EPS:
            return SEND_NOTHING

        free = TANK_CAPACITY - tank
        best = int(np.argmax(free))

        arrives_single = flow * (1.0 - PIPE_LOSS[best])
        if free[best] >= SPACE_FRACTION * arrives_single:
            return best

        arrives_split = (flow / 4.0) * (1.0 - PIPE_LOSS)
        if np.all(free >= arrives_split - EPS):
            return SEND_SPLIT

        return SEND_NOTHING

class AlwaysPreserve(BaselineAgent):
    """Always send nothing (loophole check: must score badly)."""

    name = "always_preserve"

    def predict(self, obs):
        return SEND_NOTHING

class LowestRatio(BaselineAgent):
    """Serve the neighborhood with the lowest cumulative service ratio.

    "Equal misery" rule, used for the loophole analysis: high Jain index
    but high unmet demand.
    """

    name = "lowest_ratio"

    def predict(self, obs):
        return int(np.argmin(np.asarray(obs[8:12])))

def make_baselines(seed=0):
    """All baselines, keyed by name (used by run_baselines.py and evaluate.py)."""
    agents = [
        RandomAgent(seed),
        RoundRobin(),
        MaxShortage(),
        SpaceAware(),
        AlwaysPreserve(),
        LowestRatio(),
    ]
    return {agent.name: agent for agent in agents}