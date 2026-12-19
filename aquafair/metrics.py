"""Fairness index and per-episode metrics.

All agents (DQN and baselines) are compared with these metrics, never with
their own return, because a different beta means a different reward scale.

This file must not import env.py (env.py imports jain from here).
"""

import numpy as np


def jain(x):
    """Jain's fairness index: (sum x)^2 / (n * sum x^2).

    From R. Jain, D. Chiu, W. Hawe, "A Quantitative Measure of Fairness and
    Discrimination for Resource Allocation in Shared Computer Systems",
    DEC Research Report TR-301, 1984.

    1.0 = everyone gets the same share; 1/n = one neighborhood gets everything.
    If every value is 0, everyone is equally (un)served, so we return 1.0
    instead of dividing by zero.
    """
    x = np.asarray(x, dtype=float)
    sum_of_squares = np.sum(x * x)
    if sum_of_squares == 0:
        return 1.0
    return float(np.sum(x) ** 2 / (len(x) * sum_of_squares))


def compute_episode_metrics(infos, rewards):
    """Summarize one episode from the info dicts returned by env.step().

    infos:   list of info dicts, one per step
    rewards: list of rewards, one per step
    """
    demand = np.array([info["demand"] for info in infos])   # shape (steps, 4)
    served = np.array([info["served"] for info in infos])
    unmet = np.array([info["unmet"] for info in infos])

    total_demand_per_hood = demand.sum(axis=0)              # shape (4,)
    total_served_per_hood = served.sum(axis=0)
    share_received = total_served_per_hood / total_demand_per_hood

    return {
        # Share of all water asked for that people did not get.
        "unmet_share": float(unmet.sum() / demand.sum()),
        # The worst-off neighborhood: what share of its demand it received.
        "worst_served": float(share_received.min()),
        # Fairness of the final cumulative service ratios.
        "jain": jain(infos[-1]["service_ratios"]),
        "total_waste": float(sum(info["waste"] for info in infos)),
        "hospital_short_hours": int(sum(info["hospital_short"] for info in infos)),
        # Only comparable between agents trained with the same beta.
        "episode_return": float(sum(rewards)),
    }
