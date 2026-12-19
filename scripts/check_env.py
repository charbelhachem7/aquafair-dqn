"""Checks that the AquaFair env does what the spec says.

Run from the repo root:
    python scripts/check_env.py

"Done" for the environment = every check prints PASS.
"""

import sys
import time
import warnings
from pathlib import Path

# Lets `python scripts/x.py` find the aquafair package (scripts/ is one level
# below the repo root). Copy these two lines into every script in scripts/.
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
from stable_baselines3.common.env_checker import check_env  # noqa: E402

from aquafair.env import (  # noqa: E402
    EPISODE_LENGTH,
    FRACTION_ON,
    MAX_FLOW,
    MEAN_SUPPLY,
    P_OFF_TO_ON,
    P_ON_TO_OFF,
    PIPE_LOSS,
    RESERVOIR_CAPACITY,
    SHARES,
    SUPPLY_WHEN_ON,
    TANK_CAPACITY,
    AquaFairEnv,
)
from aquafair.metrics import compute_episode_metrics, jain  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def env_in_state(tanks, reservoir, demand, supply, beta=0.0):
    """An env forced into a known state, so we can check one step by hand."""
    env = AquaFairEnv(beta=beta)
    env.reset(seed=0)
    env.tanks = np.array(tanks, dtype=float)
    env.reservoir = float(reservoir)
    env.demand = np.array(demand, dtype=float)
    env.supply = float(supply)
    return env


def run_episode(env, seed, action_rng):
    """Random-action episode. Returns observations, rewards, infos, flags."""
    obs, _ = env.reset(seed=seed)
    observations, rewards, infos, flags = [obs], [], [], []
    terminated = False
    while not terminated:
        action = int(action_rng.integers(6))
        obs, reward, terminated, truncated, info = env.step(action)
        observations.append(obs)
        rewards.append(reward)
        infos.append(info)
        flags.append((terminated, truncated))
        if len(rewards) > EPISODE_LENGTH:  # safety net: never loop forever
            break
    return observations, rewards, infos, flags


def close(a, b, tol=1e-9):
    return np.allclose(a, b, atol=tol, rtol=0)


# ---------------------------------------------------------------------------
# Checks. Each one raises AssertionError with a message if something is wrong.
# ---------------------------------------------------------------------------
def check_sb3_env_checker():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        check_env(AquaFairEnv(beta=5.0))
    messages = [str(w.message) for w in caught]
    assert not messages, f"check_env gave warnings: {messages}"


def check_episode_ends_at_72():
    env = AquaFairEnv()
    rng = np.random.default_rng(1)
    for seed in range(20):
        _, rewards, _, flags = run_episode(env, seed, rng)
        assert len(rewards) == EPISODE_LENGTH, f"episode lasted {len(rewards)} steps"
        terminated = [f[0] for f in flags]
        truncated = [f[1] for f in flags]
        assert terminated[-1] is True, "last step is not terminated=True"
        assert not any(terminated[:-1]), "terminated=True before step 72"
        assert not any(truncated), "truncated should always be False"


def check_same_seed_same_episode():
    env = AquaFairEnv(beta=5.0)
    obs_a, rew_a, _, _ = run_episode(env, seed=123, action_rng=np.random.default_rng(7))
    # Same env object, reseeded.
    obs_b, rew_b, _, _ = run_episode(env, seed=123, action_rng=np.random.default_rng(7))
    # A brand-new env object with the same seed.
    obs_n, rew_n, _, _ = run_episode(AquaFairEnv(beta=5.0), seed=123, action_rng=np.random.default_rng(7))
    obs_c, _, _, _ = run_episode(env, seed=124, action_rng=np.random.default_rng(7))
    assert np.array_equal(np.array(obs_a), np.array(obs_b)), "same seed, different observations"
    assert np.array_equal(np.array(obs_a), np.array(obs_n)), "new env, same seed, different observations"
    assert rew_a == rew_b == rew_n, "same seed, different rewards"
    assert not np.array_equal(np.array(obs_a), np.array(obs_c)), "different seeds, same episode"


def check_pipe_losses():
    # Nobody drinks (demand 0) and no supply, so we see exactly what arrives.
    for hood in range(4):
        env = env_in_state(tanks=[0, 0, 0, 0], reservoir=5.0, demand=[0, 0, 0, 0], supply=0.0)
        _, _, _, _, info = env.step(hood)
        expected = min(MAX_FLOW * (1 - PIPE_LOSS[hood]), TANK_CAPACITY[hood])
        assert close(env.tanks[hood], expected), f"N{hood + 1}: tank got {env.tanks[hood]}, expected {expected}"
        assert close(env.reservoir, 5.0 - MAX_FLOW), "reservoir did not lose 1.5"

    # N2 specifically: 1.5 sent, 0.9 arrives (40% lost), and the loss is NOT waste.
    env = env_in_state(tanks=[0, 0, 0, 0], reservoir=5.0, demand=[0, 0, 0, 0], supply=0.0)
    _, _, _, _, info = env.step(1)
    assert close(env.tanks[1], 0.9), f"N2 tank got {env.tanks[1]}, expected 0.9"
    assert info["waste"] == 0.0, "pipe loss was counted as waste"

    # Reservoir below 1.5: we can only send what is there.
    env = env_in_state(tanks=[0, 0, 0, 0], reservoir=1.0, demand=[0, 0, 0, 0], supply=0.0)
    env.step(0)
    assert close(env.tanks[0], 1.0 * 0.95) and close(env.reservoir, 0.0), "partial flow wrong"

    # Action 4: 1.5 split in four, each with its own pipe loss.
    env = env_in_state(tanks=[0, 0, 0, 0], reservoir=5.0, demand=[0, 0, 0, 0], supply=0.0)
    env.step(4)
    assert close(env.tanks, (MAX_FLOW / 4) * (1 - PIPE_LOSS)), f"split gave {env.tanks}"


def check_waste():
    # Tank overflow: N1 already full, all 1.5 x 0.95 that arrives overflows.
    env = env_in_state(tanks=TANK_CAPACITY, reservoir=5.0, demand=[0, 0, 0, 0], supply=0.0)
    _, _, _, _, info = env.step(0)
    assert close(info["waste"], MAX_FLOW * 0.95), f"tank overflow waste {info['waste']}"
    assert close(env.tanks, TANK_CAPACITY), "tank went above capacity"

    # Reservoir overflow: 9.5 + 1.2 supply = 10.7, so 0.7 is wasted.
    env = env_in_state(tanks=[0, 0, 0, 0], reservoir=9.5, demand=[0, 0, 0, 0], supply=1.2)
    _, _, _, _, info = env.step(5)
    assert close(info["waste"], 0.7), f"reservoir overflow waste {info['waste']}"
    assert close(env.reservoir, RESERVOIR_CAPACITY), "reservoir went above capacity"

    # Waste costs lam = 0.1 per unit in the reward (nothing else happens here).
    env = env_in_state(tanks=[0, 0, 0, 0], reservoir=9.5, demand=[0, 0, 0, 0], supply=1.2)
    _, reward, _, _, _ = env.step(5)
    assert close(reward, -0.1 * 0.7), f"waste reward {reward}"


def check_action_5_keeps_water():
    env = env_in_state(tanks=[0.5, 0.5, 0.5, 0.3], reservoir=4.0, demand=[0, 0, 0, 0], supply=1.1)
    tanks_before = env.tanks.copy()
    env.step(5)
    assert close(env.reservoir, 4.0 + 1.1), f"reservoir {env.reservoir}, expected 5.1"
    assert close(env.tanks, tanks_before), "action 5 changed the tanks"


def check_hospital_and_fairness_reward():
    demand = [0.4, 0.3, 0.2, 0.1]

    # Nothing in the tanks: everyone is fully short. Unmet = 1.0, but the
    # hospital's 0.1 counts twice in the reward -> -1.1. In info it's x1.
    env = env_in_state(tanks=[0, 0, 0, 0], reservoir=0.0, demand=demand, supply=0.0, beta=0.0)
    _, reward, _, _, info = env.step(5)
    assert close(reward, -1.1), f"reward {reward}, expected -1.1"
    assert close(info["unmet"], demand), "info unmet should be demand (x1)"
    assert info["hospital_short"] is True

    # Fairness term: only N1 is served -> ratios [1, 0, 0, 0], Jain = 0.25,
    # inequality 0.75. beta = 5: reward = -(0.3 + 0.2 + 0.1 + 0.1) - 5 x 0.75 = -4.45
    env = env_in_state(tanks=[2.4, 0, 0, 0], reservoir=0.0, demand=demand, supply=0.0, beta=5.0)
    _, reward, _, _, info = env.step(5)
    assert close(info["service_ratios"], [1, 0, 0, 0]), f"ratios {info['service_ratios']}"
    assert close(reward, -4.45), f"reward {reward}, expected -4.45"


def check_start_of_episode():
    env = AquaFairEnv()
    for seed in range(200):
        obs, info = env.reset(seed=seed)
        assert isinstance(info, dict), "reset must return (obs, info)"
        assert np.all(obs[8:12] == 1.0), f"service ratios at t=0: {obs[8:12]}"
        assert obs[16] == 0.0 and obs[14] == 0.0 and obs[15] == 1.0, "episode should start at t=0, midnight"
        # Tanks (0-3) and reservoir (12) start between 10% and 60% full.
        fills = np.append(obs[0:4], obs[12])
        assert np.all(fills >= 0.1 - 1e-6) and np.all(fills <= 0.6 + 1e-6), f"start fill {fills}"


def check_info_contract():
    # The exact keys and types the metrics/evaluation code relies on.
    env = AquaFairEnv()
    env.reset(seed=0)
    # SB3 and numpy give actions as np.int64 or 0-d arrays, not plain int.
    for action in [np.int64(2), np.array(4), 5]:
        _, reward, terminated, truncated, info = env.step(action)
        assert isinstance(reward, float), "reward must be a float"
        assert isinstance(terminated, bool) and isinstance(truncated, bool)
        assert set(info) == {"demand", "served", "unmet", "waste", "service_ratios",
                             "hospital_short", "supply_on"}, f"info keys {sorted(info)}"
        for key in ["demand", "served", "unmet", "service_ratios"]:
            assert isinstance(info[key], np.ndarray) and info[key].shape == (4,), f"info['{key}']"
        assert isinstance(info["waste"], float)
        assert isinstance(info["hospital_short"], bool)
        assert isinstance(info["supply_on"], bool)


def check_clock_and_daily_cycle():
    # Hour features follow t, and demand peaks at noon, lowest at midnight.
    env = AquaFairEnv()
    demand_by_hour = np.zeros(24)
    for seed in range(300):
        obs, _ = env.reset(seed=seed)
        for t in range(EPISODE_LENGTH):
            hour = t % 24
            assert np.isclose(obs[14], np.sin(2 * np.pi * hour / 24), atol=1e-6), "sin(hour) wrong"
            assert np.isclose(obs[15], np.cos(2 * np.pi * hour / 24), atol=1e-6), "cos(hour) wrong"
            assert np.isclose(obs[16], t / EPISODE_LENGTH, atol=1e-6), "t/72 wrong"
            demand_by_hour[hour] += obs[4:8].mean()
            obs, _, _, _, _ = env.step(5)
    demand_by_hour /= 300 * (EPISODE_LENGTH // 24)
    print(f"      mean demand / mean: midnight {demand_by_hour[0]:.2f} (target 0.5), "
          f"6h {demand_by_hour[6]:.2f} (1.0), noon {demand_by_hour[12]:.2f} (1.5)")
    assert np.argmax(demand_by_hour) == 12 and np.argmin(demand_by_hour) == 0, "daily cycle phase wrong"
    assert abs(demand_by_hour[12] - 1.5) < 0.03 and abs(demand_by_hour[0] - 0.5) < 0.03, "cycle size wrong"


def check_dummy_matches_real():
    # The dummy env must have the exact same interface, so swapping is one import.
    from aquafair.dummy_env import DummyAquaFairEnv

    real, dummy = AquaFairEnv(beta=1.0), DummyAquaFairEnv(beta=1.0)
    assert real.observation_space == dummy.observation_space, "observation spaces differ"
    assert real.action_space == dummy.action_space, "action spaces differ"
    real.reset(seed=0)
    dummy.reset(seed=0)
    _, _, _, _, real_info = real.step(0)
    _, _, _, _, dummy_info = dummy.step(0)
    assert set(real_info) == set(dummy_info), "info keys differ"


def check_obs_matches_next_step():
    # The demand/supply shown in the observation must be what the next step uses.
    env = AquaFairEnv()
    rng = np.random.default_rng(3)
    for seed in range(20):
        obs, _ = env.reset(seed=seed)
        terminated = False
        while not terminated:
            next_obs, _, terminated, _, info = env.step(int(rng.integers(6)))
            shown_demand = obs[4:8].astype(float) * SHARES
            assert np.allclose(shown_demand, info["demand"], rtol=1e-5), "obs demand != step demand"
            assert (obs[13] > 0) == info["supply_on"], "obs supply disagrees with supply_on"
            obs = next_obs


def check_water_balance_and_obs_bounds():
    # Water is never created or destroyed:
    # before + supply = after + served + pipe loss + waste
    env = AquaFairEnv(beta=20.0)
    rng = np.random.default_rng(4)
    for seed in range(50):
        obs, _ = env.reset(seed=seed)
        terminated = False
        while not terminated:
            assert env.observation_space.contains(obs), f"obs out of bounds: {obs}"
            action = int(rng.integers(6))
            water_before = env.reservoir + env.tanks.sum()
            # Take the supply from the OBSERVATION, which also proves that what
            # the agent sees is what actually arrives.
            supply = float(obs[13])
            flow = min(MAX_FLOW, env.reservoir)
            sent = np.zeros(4)
            if action < 4:
                sent[action] = flow
            elif action == 4:
                sent[:] = flow / 4
            pipe_loss = np.sum(sent * PIPE_LOSS)

            obs, reward, terminated, _, info = env.step(action)

            water_after = env.reservoir + env.tanks.sum()
            out = water_after + info["served"].sum() + pipe_loss + info["waste"]
            # 1e-6 tolerance because the observation is stored as float32.
            assert abs(water_before + supply - out) < 1e-6, "water was created or lost"
            assert np.isfinite(reward), "reward is not finite"
            assert close(info["unmet"], info["demand"] - info["served"]), "unmet != demand - served"


def check_outages():
    # Count ON->OFF and OFF->ON transitions over many episodes.
    env = AquaFairEnv()
    rng = np.random.default_rng(5)
    total_hours = on_hours = 0
    on_to_off = stayed_on = off_to_on = stayed_off = 0
    for seed in range(3000):
        _, _, infos, _ = run_episode(env, seed, rng)
        states = [info["supply_on"] for info in infos]
        total_hours += len(states)
        on_hours += sum(states)
        # Look at each pair of consecutive hours.
        for now, nxt in zip(states[:-1], states[1:]):
            if now and nxt:
                stayed_on += 1
            elif now and not nxt:
                on_to_off += 1
            elif not now and nxt:
                off_to_on += 1
            else:
                stayed_off += 1

    frac_on = on_hours / total_hours
    p_off = on_to_off / (on_to_off + stayed_on)
    p_on = off_to_on / (off_to_on + stayed_off)
    mean_outage = 1 / p_on
    print(f"      supply ON {frac_on:.1%} of hours (target {FRACTION_ON:.0%}), "
          f"P(ON->OFF) {p_off:.3f} (target {P_ON_TO_OFF}), "
          f"P(OFF->ON) {p_on:.3f} (target {P_OFF_TO_ON}), mean outage {mean_outage:.1f} h")
    assert abs(frac_on - FRACTION_ON) < 0.02, "fraction of hours ON is off"
    assert abs(p_off - P_ON_TO_OFF) < 0.01, "ON->OFF probability is off"
    assert abs(p_on - P_OFF_TO_ON) < 0.01, "OFF->ON probability is off"


def check_mean_supply():
    # Average supply over all hours should be about 0.8 (outages included).
    env = AquaFairEnv()
    supplies = []
    for seed in range(2000):
        env.reset(seed=seed)
        for _ in range(EPISODE_LENGTH):
            supplies.append(env.supply)
            env.step(5)
    mean = float(np.mean(supplies))
    print(f"      mean supply {mean:.3f} units/hour (target {MEAN_SUPPLY})")
    assert abs(mean - MEAN_SUPPLY) < 0.03, "mean supply is off"


def check_noise():
    # Supply (when ON) and demand each get a uniform U(0.7, 1.3) random factor.
    # A uniform over a width of 0.6 has standard deviation 0.6 / sqrt(12) = 0.173.
    env = AquaFairEnv()
    supply_factors, demand_factors = [], []
    for seed in range(300):
        obs, _ = env.reset(seed=seed)
        for t in range(EPISODE_LENGTH):
            if obs[13] > 0:
                supply_factors.append(obs[13] / SUPPLY_WHEN_ON)
            cycle = 1 + 0.5 * np.sin(2 * np.pi * (t % 24 - 6) / 24)
            demand_factors.extend(obs[4:8] / cycle)
            obs, _, _, _, _ = env.step(5)
    for name, factors in [("supply", supply_factors), ("demand", demand_factors)]:
        factors = np.array(factors)
        print(f"      {name} noise: min {factors.min():.3f}, max {factors.max():.3f}, "
              f"std {factors.std():.3f} (targets 0.7, 1.3, 0.173)")
        assert factors.min() >= 0.7 - 1e-5 and factors.max() <= 1.3 + 1e-5, f"{name} noise out of range"
        assert abs(factors.min() - 0.7) < 0.01 and abs(factors.max() - 1.3) < 0.01, f"{name} noise too narrow"
        assert abs(factors.std() - 0.6 / np.sqrt(12)) < 0.01, f"{name} noise spread is off"


def check_metrics_by_hand():
    assert jain([1, 1, 1, 1]) == 1.0
    assert close(jain([1, 0, 0, 0]), 0.25)
    assert jain([0, 0, 0, 0]) == 1.0

    # Two fake hours, numbers worked out by hand:
    # total demand 8, total unmet 1.5 -> unmet share 0.1875
    # served per hood [2, 1.5, 2, 1] / demand 2 -> worst served 0.5
    # final ratios [1, 0.75, 1, 0.5] -> Jain = 3.25^2 / (4 x 2.8125) = 0.93889
    infos = [
        {"demand": np.ones(4), "served": np.array([1, 0.5, 1, 0]), "unmet": np.array([0, 0.5, 0, 1]),
         "waste": 0.2, "service_ratios": np.array([1, 0.5, 1, 0]), "hospital_short": True, "supply_on": True},
        {"demand": np.ones(4), "served": np.ones(4), "unmet": np.zeros(4),
         "waste": 0.1, "service_ratios": np.array([1, 0.75, 1, 0.5]), "hospital_short": False, "supply_on": False},
    ]
    m = compute_episode_metrics(infos, rewards=[-1.0, -2.0])
    assert close(m["unmet_share"], 0.1875), m
    assert close(m["worst_served"], 0.5), m
    assert close(m["jain"], 3.25 ** 2 / (4 * 2.8125)), m
    assert close(m["total_waste"], 0.3), m
    assert m["hospital_short_hours"] == 1, m
    assert close(m["episode_return"], -3.0), m


def check_speed():
    env = AquaFairEnv(beta=5.0)
    actions = np.random.default_rng(6).integers(6, size=EPISODE_LENGTH)
    n_episodes = 300
    start = time.perf_counter()
    for seed in range(n_episodes):
        env.reset(seed=seed)
        for action in actions:
            env.step(int(action))
    elapsed = time.perf_counter() - start
    speed = n_episodes * EPISODE_LENGTH / elapsed
    print(f"      {speed:,.0f} steps/second (target > 5,000)")
    assert speed > 5000, "env is too slow"


CHECKS = [
    check_sb3_env_checker,
    check_episode_ends_at_72,
    check_same_seed_same_episode,
    check_pipe_losses,
    check_waste,
    check_action_5_keeps_water,
    check_hospital_and_fairness_reward,
    check_start_of_episode,
    check_info_contract,
    check_clock_and_daily_cycle,
    check_dummy_matches_real,
    check_obs_matches_next_step,
    check_water_balance_and_obs_bounds,
    check_outages,
    check_mean_supply,
    check_noise,
    check_metrics_by_hand,
    check_speed,
]


if __name__ == "__main__":
    failures = 0
    for check in CHECKS:
        name = check.__name__.removeprefix("check_")
        try:
            check()
            print(f"PASS  {name}")
        except AssertionError as error:
            failures += 1
            print(f"FAIL  {name}: {error}")
    print()
    print("All checks passed." if failures == 0 else f"{failures} check(s) failed.")
    sys.exit(1 if failures else 0)
