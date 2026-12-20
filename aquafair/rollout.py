def _is_sb3_model(agent):
    """SB3 algorithms (DQN, ...) have a .policy attribute; baselines do not."""
    return hasattr(agent, "policy")

def _choose_action(agent, obs):
    if _is_sb3_model(agent):
        action, _ = agent.predict(obs, deterministic=True)
    else:
        action = agent.predict(obs)
    return int(action)
def run_episode(env, agent, seed: int) -> dict:
    """Run one full episode and record everything.

    Args:
        env:   an AquaFairEnv (or DummyAquaFairEnv).
        agent: an SB3 model (uses predict(obs, deterministic=True)[0])
               or a baseline (uses predict(obs)). If the agent has a
               reset() method, it is called before the episode.
        seed:  seed passed to env.reset(seed=seed).

    Returns:
        {"observations": [...], "actions": [...], "rewards": [...], "infos": [...]}
        All four lists have one entry per step. observations[t] is the
        observation the agent saw *before* choosing actions[t], so
        observations[0] is the initial observation of the episode.
        rewards[t] and infos[t] are what env.step(actions[t]) returned.
    """
    if hasattr(agent, "reset") and callable(agent.reset) and not _is_sb3_model(agent):
        agent.reset()

    obs, _ = env.reset(seed=seed)

    observations, actions, rewards, infos = [], [], [], []
    done = False
    while not done:
        action = _choose_action(agent, obs)
        observations.append(obs)
        actions.append(action)

        obs, reward, terminated, truncated, info = env.step(action)
        rewards.append(float(reward))
        infos.append(info)
        done = bool(terminated or truncated)

    return {
        "observations": observations,
        "actions": actions,
        "rewards": rewards,
        "infos": infos,
    }