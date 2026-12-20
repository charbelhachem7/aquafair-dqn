# Training, results and Q-values (Kris's sections)

Draft for the report. Every number comes from the files in `results/`, produced by `train_all.py`, `evaluate.py`, `plot.py` and `analyze_qvalues.py`.

**Main result.** Every DQN configuration beats the hand-written rules on average, on both unmet demand and the worst-served neighborhood. Raising β from 0 to 20 gives the worst-served neighborhood 61% of its demand instead of 53%. This has a price: total unmet demand rises from 31.9% to 33.5%, and the hospital neighborhood lacks water for 21 hours per episode instead of 16.

## 1. DQN settings

We use the Stable-Baselines3 implementation of DQN with the same settings for all 20 runs.

| Setting | Value |
|---|---|
| Policy network | MlpPolicy, 2 hidden layers of 64 neurons |
| Learning rate | 5e-4 |
| Buffer size | 100,000 |
| Learning starts | 2,000 steps |
| Batch size | 64 |
| Training frequency / gradient steps | every 4 steps / 1 |
| Target-network update interval | 1,000 steps |
| Exploration | ε from 1.0 to 0.05 over the first 30% of training, then constant |
| γ | 0.99 |
| Steps per run | 300,000 |

**Tuning.** We tuned only on β = 0 with training seed 0, and judged only on the 20 evaluation seeds. We tried a lower learning rate (1e-4), a slower target update (5,000 steps) and a larger network (128 × 128), one change at a time. None beat the starting settings, so we froze them. All attempts are in `results/tuning_log.md`.

## 2. Training protocol

- **Runs:** 4 values of β (0, 1, 5, 20) × 5 training seeds (0 to 4) = 20 runs, 6 million steps in total. No run failed, and all 20 are reported.
- **Evaluation during training:** every 10,000 steps, the greedy policy (ε = 0) plays the same 20 episodes (seeds 10,000 to 10,019).
- **Reported agent:** the final model of each run, not the best checkpoint.
- **Final test:** 100 episodes (seeds 20,000 to 20,099) that were never used for training or tuning.
- **Time and hardware:** 3.3 minutes per run on average on one core of an Intel Xeon 2.30 GHz (cloud machine with 2 logical cores, no GPU). The 20 runs took 33 minutes with two runs side by side.
- **Software:** Python 3.13, Stable-Baselines3 2.9.2, PyTorch 2.16.0, Gymnasium 1.4.0.

## 3. Learning curves

![Learning curves](../results/figures/learning_curves.png)

- **With β = 0, 1 and 5, most of the learning happens before the first evaluation at 10,000 steps.** At that point the agents already score better than the Space-aware rule. After that they improve slowly and with noise.
- **β = 20 is harder to learn.** The first evaluations are very poor (mean return about −165) and differ strongly between seeds. The curve becomes stable after about 100,000 steps.
- Each β has its own reward, so the heights of the curves cannot be compared between panels.

## 4. Results against the baselines

Mean ± standard deviation on the 100 test episodes. For DQN, the standard deviation is between the 5 training seeds. The rules have no training seed, so their standard deviation is between episodes and the two kinds must not be compared.

| Agent | Unmet demand | Worst-served neighborhood receives | Jain's index | Waste (units) | Hospital shortage (hours) |
|---|---|---|---|---|---|
| Random | 50.1 ± 10.2% | 37.0 ± 10.2% | 0.939 ± 0.035 | 16.6 ± 4.9 | 23.6 ± 10.4 |
| Round-robin | 44.4 ± 10.9% | 44.1 ± 9.9% | 0.960 ± 0.022 | 13.4 ± 3.7 | 21.6 ± 9.6 |
| Max-shortage | 40.1 ± 12.1% | 36.8 ± 10.5% | 0.948 ± 0.038 | 8.1 ± 3.0 | 42.4 ± 8.2 |
| Space-aware | 34.4 ± 12.7% | 29.6 ± 10.7% | 0.850 ± 0.073 | 0.6 ± 1.0 | 43.9 ± 12.3 |
| **DQN, β = 0** | **31.9 ± 0.4%** | 53.5 ± 3.7% | 0.968 ± 0.010 | 2.5 ± 0.6 | **15.6 ± 1.9** |
| **DQN, β = 1** | 32.3 ± 1.2% | 54.7 ± 3.4% | 0.972 ± 0.010 | 2.6 ± 1.0 | 16.6 ± 3.6 |
| **DQN, β = 5** | 32.8 ± 1.7% | 58.9 ± 2.7% | 0.986 ± 0.007 | 2.2 ± 0.7 | 19.9 ± 1.9 |
| **DQN, β = 20** | 33.5 ± 0.6% | **61.3 ± 1.6%** | **0.994 ± 0.003** | 2.0 ± 0.4 | 20.9 ± 1.8 |

![Comparison with the rules](../results/figures/strategy_comparison.png)

- **Space-aware is the only rule close to DQN on unmet demand** (34.4% against 31.9% at β = 0), but it leaves its worst-served neighborhood with only 30% of its demand.
- **Not every single run beats it.** Two of the 20 agents leave slightly more demand unmet than Space-aware: β = 5 seed 0 (35.6%) and β = 20 seed 2 (34.5%).

## 5. Effect of β

![Who receives the water](../results/figures/neighborhood_service.png)

Change compared with β = 0. The p-value comes from an exact permutation test on the 5 + 5 seeds, where the smallest possible value is 0.008 (`results/beta_effect.csv`).

| | Worst-served neighborhood | Unmet demand | Hospital shortage |
|---|---|---|---|
| β = 1 | +1.2 points (p = 0.61) | +0.4 points (p = 0.48) | +1.1 h (p = 0.56) |
| β = 5 | **+5.5 points (p = 0.048)** | +0.9 points (p = 0.34) | **+4.3 h (p = 0.008)** |
| β = 20 | **+7.8 points (p = 0.008)** | **+1.6 points (p = 0.008)** | **+5.3 h (p = 0.008)** |

- **β = 1 has no detectable effect.** The inequality term (1 − Jain) is only about 0.02 to 0.03 for the β = 0 agents, so multiplying it by 1 barely changes the reward.
- **From β = 5, the agent changes who receives water.** The leaking neighborhood N2 goes from 54% of its demand (β = 0) to 63% (β = 5) and 64% (β = 20).
- **N1 and the hospital neighborhood pay for it.** N1 goes from 77% to 68% and N4 from 79% to 72% between β = 0 and β = 20. N3 hardly changes.
- **Why total unmet demand rises:** N2 loses 40% of the water sent to it, so each unit moved from another neighborhood to N2 serves less demand.
- **Fairness and hospital priority pull in opposite directions.** Jain's index treats the four neighborhoods equally and does not know about the hospital. A high β therefore weakens the priority that the reward gives to N4.

## 6. Q-values in key states

We built four states by hand and looked at the Q-value of each action for all 20 agents (`results/qvalues_key_states.csv`).

![Q-values in key states](../results/figures/qvalues_key_states.png)

- **N2 starved while N1 is full:** all 20 agents choose N2. Their preference grows with β: sending to N1 instead costs 0.3 at β = 0 and 2.3 at β = 20.
- **Hospital tank empty:** all 20 agents split the water instead of sending it all to N4. N4's tank holds only 0.6 units and the maximum flow is 1.5, so sending everything there would waste more than half of it.
- **Outage with little water left:** the agents disagree. The best actions differ by about 0.1 in Q-value, so the agents see them as almost equivalent.
- **Reservoir full:** the agents disagree here too, and one even saves water although the reservoir is about to overflow. Full reservoirs are very rare when the trained agents play, so they had little experience of this state.

## 7. Predicted and obtained return

The largest Q-value in the first hour is the return the agent expects. We compared it with the discounted return it really obtained on the 100 test episodes (`results/q_predicted_vs_obtained.csv`).

![Predicted and obtained return](../results/figures/q_predicted_vs_obtained.png)

| β | Predicted at the start | Obtained | Difference |
|---|---|---|---|
| 0 | −17.3 | −17.2 | −0.1 |
| 1 | −18.8 | −18.7 | −0.1 |
| 5 | −22.3 | −21.5 | −0.8 |
| 20 | −34.5 | −24.4 | **−10.1** |

- **We do not see the overestimation that DQN is known for.** On average, the prediction at the start is close to the truth for β = 0, 1 and 5.
- **At β = 20, all 5 agents are too pessimistic,** mostly during the first day of the episode. A possible explanation is that early training at β = 20 gave very negative returns and the network had not fully corrected its estimates after 300,000 steps. The TD loss was still decreasing at the end, which fits this explanation, but we did not test it.
- **The agent predicts averages, not episodes.** Over the 100 episodes, the correlation between predicted and obtained return is only 0.16 to 0.29. The result depends mostly on future outages, which the agent cannot see at the start.

## 8. Training stability

![Training stability](../results/figures/training_stability.png)

- **TD loss:** it rises until about 100,000 steps and then decreases slowly. It is not a sign of divergence: rewards are negative and the target values grow in size as the agent learns. The loss is larger at β = 20 because the rewards are larger.
- **Exploration:** ε reaches 0.05 at 90,000 steps and stays there.
- **No run diverged, but the curves stay noisy.** The clearest drop is β = 5 seed 0: its evaluation return was −26.7 at its best (270,000 steps) and −35.3 at the end. Since we report final models, this weaker agent is included in all our results.
- **Spread between seeds:** at β = 20 it is very large at first and becomes comparable to β = 5 after about 100,000 steps.

## 9. Example episode and a failure case

![Tank levels](../results/figures/tank_levels.png)

This is the evaluation episode with the median unmet demand for the β = 0 agent, so it was not chosen by eye. Both agents use training seed 0.

- **Effect of β:** N2 receives 68% of its demand with β = 5 and 54% with β = 0, while N1 and the hospital receive less. For β = 5, seed 0 is the weakest of the five runs.
- **Failure:** from hour 57 to hour 60, the β = 0 agent keeps 1.7 units in the reservoir although all four tanks are empty. This agent does it often, for 6.0 hours per test episode on average. The other 19 agents do it for 0 to 1.3 hours (`results/water_hoarding.csv`). It seems to have learned to save water during outages and to apply this even when saving no longer helps. Its average metrics look normal (32.1% unmet demand), so the habit is only visible when we look at the behavior.

## 10. Limitations

- **Five seeds per β** is enough to see the effect of β = 20, but the result for β = 5 on the worst-served neighborhood (p = 0.048) is borderline. We made several comparisons without correcting for it.
- **Tuning was light:** four attempts, one seed, β = 0 only. β = 20 might benefit from other settings or longer training.
- **Final models are noisy.** Stopping a little earlier or later would change the result of a single run.
- **The key states were built by hand,** so some of them are rarely or never met during an episode.
- The environment is a simplified simulation with parameters chosen by us, so the numbers do not describe a real city.
