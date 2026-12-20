# Introduction, environment, loopholes and conclusion (Charbel's sections)

Draft for the report. Every number comes from the files in `results/`, from `aquafair/env.py`, or from `scripts/water_budget.py` (marked [budget]; run `python scripts/water_budget.py`, 1 s). Where the sections go in the final report:

| Here | Final report |
|---|---|
| A. Introduction | 1 |
| B. Related work | 2 (check who covers it) |
| C. Problem and environment | 3, before Kris's "DQN settings" |
| D. Loopholes | after Matteo's behavior section |
| E. Conclusion | last |

References are at the end. **Check each reference before submitting** (see the note there).

---

## A. Introduction

In many cities, including in Lebanon, tap water does not arrive all day [8]. Supply stops for hours, and the utility must decide which neighborhood receives the little water that is left. This is a sequential decision under uncertainty: water sent now cannot be sent later, and nobody knows when the next outage will start or end.

Two goals pull in opposite directions. **Efficiency** asks to deliver as much water as possible to the people who need it. **Fairness** asks that no neighborhood be left behind. They conflict when one neighborhood is expensive to serve, for example because its pipes leak.

We study this conflict with a deep Q-network (DQN) [1] that learns, hour by hour, which neighborhood should receive water. We add a fairness penalty to its reward and change its weight β.

**Research question.** How does the weight given to fairness in the reward (β) change what DQN learns, compared with simple hand-written strategies, under unpredictable supply interruptions?

**Contributions.**
1. A small Gymnasium [3] environment, AquaFair: 4 neighborhoods, one reservoir, random outages, one leaking neighborhood and one hospital. It is checked by 18 automatic tests.
2. 20 DQN agents (β ∈ {0, 1, 5, 20} × 5 seeds, Stable-Baselines3 [2]), compared with 4 hand-written rules and 2 "loophole" rules on 100 test episodes that were never used for training or tuning.
3. An analysis of what fairness costs, and of how the fairness term can reward the wrong behavior.

**Main findings in one paragraph.** DQN beats every hand-written rule on average, on both unmet demand and on the worst-served neighborhood. Raising β to 5 or 20 makes the agent fairer (the worst-served neighborhood gets 61.3% of its demand at β = 20 instead of 53.5% at β = 0). The price is slightly more unmet demand (33.5% instead of 31.9%) and more hours without water at the hospital (20.9 instead of 15.6 per episode). β = 1 has no measurable effect. Finally, from β ≈ 1.7 the reward itself prefers an "equal misery" rule over the most efficient rule, so a high fairness weight can be gamed.

---

## B. Related work

> To check with the team: who writes this section? If nobody, this draft can be used. Keep it short.

**DQN.** Mnih et al. [1] combined Q-learning with a neural network, a replay buffer and a target network, and learned to play Atari games from pixels. We use the Stable-Baselines3 implementation [2]. The max operator in the Q-learning target is known to overestimate values [5, 6]. Our Q-value analysis (Kris's section) checks whether this happens in our setting.

**Reinforcement learning for water networks.** Deep reinforcement learning has been used to control pumps in water distribution systems in real time [7]. These works mostly minimize energy or keep pressure in a range. They do not study fairness between users, which is our focus.

**Intermittent supply.** Intermittent water supply is common in many countries and has known consequences for health and equity [8]. Our outage model (a two-state Markov chain) is a simple abstraction of it.

**Fairness.** We measure fairness with Jain's index [4], which is widely used for resource sharing in networks. Fairness in reinforcement learning has been studied both as a constraint on learning [9] and as an objective to optimize [10]. We use the simplest option: a penalty in the reward with a fixed weight.

**Time limits.** Pardo et al. [11] show that how an episode's end is handled changes what the agent learns. We follow their advice (see section C.6).

---

## C. Problem and environment

### C.1 The city

The city has 4 neighborhoods (N1 to N4) and one reservoir. **1 unit = the mean hourly demand of the whole city.** Each neighborhood has its own tank, and people take water from it.

| | N1 | N2 | N3 | N4 |
|---|---|---|---|---|
| Mean demand per hour (units) | 0.40 | 0.30 | 0.20 | 0.10 |
| Pipe loss | 5% | **40%** | 5% | 5% |
| Tank capacity (6 h of mean demand) | 2.4 | 1.8 | 1.2 | 0.6 |
| Special | | leaky pipes | | **hospital** |

The reservoir holds 10 units, and at most 1.5 units can leave it in one hour. An episode is 72 hours (3 days).

**Demand** follows a daily cycle with a peak at noon and a low at midnight, plus noise:
`demand_i = mean_i × (1 + 0.5·sin(2π(h − 6)/24)) × U(0.7, 1.3)`, where h is the hour of the day.

**Supply** follows a two-state Markov chain checked every hour: when it is ON, it has a 10% chance to stop; when it is OFF, a 15% chance to come back. Supply is therefore ON 60% of the time, and an outage lasts 1 / 0.15 ≈ 6.7 hours on average. When ON, it brings 1.33 × U(0.7, 1.3) units per hour, so the average over all hours, outages included, is 0.8 units per hour.

**There is never enough water.** The supply covers 80% of the mean demand. On the 100 test episodes, all the water that exists (tanks and reservoir at the start plus 72 hours of supply) is on average 88.9% of the demand, and only 29.5% in the driest episode [budget]. Even a perfect planner that sends everything through a good pipe, with perfect timing and no overflow, would leave **at least 16.9%** of the demand unmet on average [budget]. A good strategy can therefore only decide *who* goes without, and *how much* water is lost on the way.

**The dilemma.** Water sent to N2 loses 40% in the pipes, so serving N2 is inefficient. A pure efficiency strategy would rarely serve it, which is unfair to the people who live there. N4 contains the hospital, so its shortages count double in the reward.

### C.2 Actions

`Discrete(6)`. The agent chooses **who** receives water, not how much.

| Action | Effect |
|---|---|
| 0 to 3 | send `min(1.5, reservoir)` units to N1, N2, N3 or N4 |
| 4 | send the same amount, split equally between the four neighborhoods |
| 5 | send nothing; the water stays in the reservoir |

**Why so few actions.** DQN needs a small, discrete set of actions, and the assignment asked for exactly 6. A side effect matters for the results: at full flow, 1.425 units arrive in N3 or N4 (1.5 minus 5% loss), but their tanks hold only 1.2 and 0.6 units. Sending everything to the hospital therefore always wastes water, even when its tank is empty. The agents learned this: when the hospital's tank is empty, all 20 agents choose to split the water instead (`results/qvalues_key_states.csv`).

### C.3 State (observation)

A vector of 17 numbers, all scaled to lie between −1 and 2, so the neural network gets inputs of similar size:

| Index | Content |
|---|---|
| 0–3 | tank level of N1–N4 / capacity |
| 4–7 | demand this hour / mean demand |
| 8–11 | cumulative service ratio of N1–N4 = water received so far / water asked so far |
| 12 | reservoir level / 10 |
| 13 | supply arriving this hour (0 during an outage) |
| 14–15 | sin and cos of 2π·hour/24 (the hour of the day as a point on a circle, so 23:00 and 00:00 are close) |
| 16 | t / 72 (how far we are in the episode) |

The pipe losses, the populations and the hospital never change, so they are not in the state: the network learns them from experience.

The demand and supply in the state are the ones the agent will really face during the next step. To make this true, the environment draws the next hour's demand and supply at the end of each step (and in `reset()`).

### C.4 One step

1. Take the water out of the reservoir according to the action.
2. Pipe loss: `arrived_i = sent_i × (1 − loss_i)`.
3. Add it to the tanks. What does not fit overflows and is **tank waste**.
4. People consume: `served_i = min(tank_i, demand_i)`, `unmet_i = demand_i − served_i`.
5. This hour's supply enters the reservoir. Above 10 units, it overflows and is **reservoir waste**.
6. Update the cumulative served and demanded water.
7. Compute the reward.
8. Update the outage chain, advance the clock, draw the next hour's demand and supply.

### C.5 Reward

```
R_t = −α · WeightedUnmet_t − β · (1 − Jain(service ratios)) − λ · Waste_t
```

- `WeightedUnmet_t` = the sum of the unmet demand of the four neighborhoods, with the hospital (N4) counted twice.
- `Jain(x) = (Σx)² / (n · Σx²)` [4] is 1 when every neighborhood has received the same share of its demand, and 1/4 when only one neighborhood has received water. It is computed on the **cumulative** service ratios, so the agent is penalized every hour for unfairness that has built up so far, not only at the end.
- `Waste_t` = tank overflow + reservoir overflow.
- α = 1 and λ = 0.1 are fixed. Only β changes: 0, 1, 5 or 20.

**Why pipe loss is not counted as waste.** Water lost in N2's pipes never reaches the tank, so the demand it should have served is already counted as unmet. Counting it a second time as waste would punish serving N2 twice, and would push the agent away from N2 more than the physics justifies. Waste only covers water that was available and was lost by bad timing (a full tank or a full reservoir), which the agent can avoid.

**Why the hospital counts only in the reward.** The `info` dictionary and all our metrics count the hospital's unmet demand once, so that the metrics measure water, not our priorities.

**Why these values of β.** For the β = 0 agents, the inequality term `1 − Jain` is only about 0.03 per hour on the test episodes, against an unmet-demand penalty of about 0.34 per hour (return −24.7 over 72 hours, of which 0.25 is waste; `results/results_table.csv`). β = 1 is therefore a small nudge, β = 5 makes fairness comparable to efficiency, and β = 20 makes it dominant.

### C.6 Episode end: terminated, not truncated

Every episode ends after exactly 72 hours with `terminated=True`, and `truncated` is always `False`.

**Why.** In Gymnasium, `truncated` means "the episode was cut, but the task continues". Stable-Baselines3 then bootstraps: it adds the estimated value of the next state to the last reward, as if the episode continued after hour 72. With γ = 0.99, the value after 72 hours would still count for 0.99⁷² ≈ 0.48 of its size in the first hour. Our task really stops at hour 72, and the state contains t/72, so the agent always knows how much time is left. In this case the end is a true termination [11]. This also makes the Q-value analysis valid: the predicted Q-value can be compared directly with the discounted return of the 72 hours. We checked in the Stable-Baselines3 replay buffer that every episode end is stored as a real termination: after 20,000 training steps, 277 episode ends were stored as terminations and 0 as timeouts.

### C.7 Design decisions we had to make

The project plan left four points open. We decided them before training and wrote them in `README.md`, section 3.1:

| Question | Decision | Why |
|---|---|---|
| Does "0.8 units/hour on average" include outages? | Yes. When ON, supply is 0.8 / 0.6 ≈ 1.33 units/hour. | Otherwise the supply would be 0.48 units/hour on average, less than half the demand, and the agent's choices would matter much less. |
| Exact demand formula | `mean_i × (1 + 0.5·sin(2π(h − 6)/24)) × U(0.7, 1.3)` | Peak at noon, low at midnight; demand stays between 0.35 and 1.95 times the mean, so it is never negative. |
| Service ratio at t = 0 (0/0) | 1.0 | Nobody has been short yet. |
| Hour at t = 0 | Always midnight | Simpler; the demand cycle still makes every hour different. |
| Supply in the first hour (extra) | ON with probability 0.6 | So the 0.8 average also holds inside a 72-hour episode. |

### C.8 Seeds

| Use | Seeds |
|---|---|
| Training | 0 to 4 |
| Evaluation during training | 10,000 to 10,019 |
| Checking the rules before training | 30,000 to 30,099 |
| Final test | 20,000 to 20,099, never used for tuning |

All the randomness of the environment goes through one random generator seeded by `reset(seed=...)`, so the same seed always gives the same episode, for every agent.

### C.9 How we checked the environment

`scripts/check_env.py` runs 18 checks; all pass. Among them:

- the official Stable-Baselines3 `check_env`, with no warning;
- hand-computed steps: N2 really loses 40%, overflow is waste, pipe loss is not, action 5 keeps the water, the hospital counts twice in the reward and once in `info`, the fairness term matches a hand calculation;
- **water balance**: at every step, water before + supply = water after + water served + pipe loss + waste;
- episodes end at exactly 72 steps with `terminated=True`;
- the same seed gives the same episode;
- statistics over thousands of episodes: supply ON 59.7% of the hours, outage probabilities 0.102 and 0.150, mean supply 0.799 units/hour, demand peak 1.50 at noon and low 0.50 at midnight.

To check the checks, we injected bugs into the environment one at a time (no leak in N2, `truncated=True`, hospital not doubled, steps in the wrong order, no noise, …). Every injected bug made at least one check fail.

Before training, we also checked that the problem is not trivial: on seeds 30,000 to 30,099, Random leaves 50.6% of the demand unmet, more than every hand-written rule (Round-robin 45.0%, Max-shortage 40.8%, Space-aware 35.2%; `results/baselines_nontest.csv`).

---

## D. Loopholes: can the reward be satisfied without solving the problem?

A reward is only a proxy for what we want. We tested two rules designed to exploit it, on the same 100 test episodes as everything else.

| Rule | Unmet demand | Worst-served receives | Jain's index | Waste | Hospital short (h) |
|---|---|---|---|---|---|
| Always-A5: never send water | 97.1% | 1.6% | 0.878 | 52.0 | 68.6 |
| Lowest-ratio: always serve the neighborhood with the lowest service ratio | 51.5% | 47.1% | **0.999** | 17.3 | 38.0 |
| *Space-aware (best rule on unmet demand)* | *34.4%* | *29.6%* | *0.850* | *0.6* | *43.9* |
| *DQN, β = 20* | *33.5%* | *61.3%* | *0.994* | *2.0* | *20.9* |

Source: `results/results_table.csv`.

### D.1 Doing nothing does not pay

Always-A5 keeps all the water in the reservoir. Its unmet demand is not 100% only because the tanks start 10 to 60% full. The reservoir then overflows (52 units wasted per episode), and the hospital lacks water 68.6 hours out of 72. Its return is the worst of all strategies for every β (−82.2 at β = 0), so the reward gives no incentive to hoard. This was worth checking: sending water can make a tank overflow, so an agent could have learned that sending nothing is the safe choice.

### D.2 "Equal misery" games the fairness term

Lowest-ratio always helps whoever is worst off. It reaches an almost perfect Jain's index (0.999), and its worst-served neighborhood receives 47.1%, the best of all rules. But it leaves **51.5%** of the demand unmet, more than Random (50.1%). It keeps feeding N2, which loses 40% in its pipes, and the small tanks of N3 and N4, which overflow (17.3 units wasted per episode). Everyone is treated equally, because everyone is equally short.

**Does our reward fall for it?** Returns can only be compared within the same β, so we compare all the rules under the same reward. The rules do not depend on β, so their return falls in a straight line as β grows:

`return(β) = return(β = 0) − β × (sum of the hourly inequality terms over the episode)`

From `results/results_table.csv`, that sum is 0.905 for Lowest-ratio and 8.579 for Space-aware. The two returns are equal when

`−29.286 − 8.579·β = −42.526 − 0.905·β`, so **β ≈ 1.7**.

Above this value, our reward rates the equal-misery rule higher than the rule that leaves the least demand unmet. At β = 5, Lowest-ratio has the best return of all the rules (−47.1), and Space-aware (−72.2) is even rated below Random (−66.5). At β = 20 the gap is huge: −60.6 for Lowest-ratio against −200.9 for Space-aware. **So the fairness term can be gamed for β = 5 and β = 20.**

**Did DQN fall into it?** No. At β = 20, DQN gets a better return than Lowest-ratio (−34.8 against −60.6). It found a policy that is almost as equal (Jain 0.994) while leaving far less demand unmet (33.5% instead of 51.5%). But it moved in that direction: compared with β = 0, it serves the leaking N2 more, total unmet demand rises by 1.6 points and the hospital lacks water 5.3 more hours per episode (p = 0.008, Kris's section).

### D.3 What this means

- **Jain's index must never be read alone.** A high Jain's index can mean "everyone is served" or "everyone is equally short". We always report it next to unmet demand.
- **Jain's index ignores need and priority.** It treats the four neighborhoods equally, so a high β undoes part of the priority that the reward gives to the hospital. A fairness term weighted by need (for example, excluding the hospital or giving it a higher target) would avoid this conflict.
- **Learning beats the loophole here, but not by design.** DQN did not fall into the equal-misery trap because efficient and fair policies exist in this environment. With a larger β, or a harsher environment, the best-rewarded policy could become an equal-misery policy.
- **A behavioral flaw that the averages hide.** One agent (β = 0, seed 0) keeps water in the reservoir while all four tanks are empty, about 6 hours per test episode. Its average metrics look normal. See Kris's section 9.

---

## E. Conclusion

We built AquaFair, a small water-distribution environment with random outages, a leaking neighborhood and a hospital, and trained 20 DQN agents with four values of the fairness weight β.

**Answer to the research question.**

1. **DQN beats the hand-written rules, even without a fairness term.** At β = 0, it leaves 31.9% of the demand unmet, against 34.4% for the best rule (Space-aware), and its worst-served neighborhood receives 53.5% of its demand, more than with any rule (at most 47.1%). It also protects the hospital best (15.6 hours of shortage per episode, against 21.6 or more for the rules).
2. **A small β changes nothing.** At β = 1, the fairness term is too small next to unmet demand to change the policy.
3. **A large β buys fairness at a price.** From β = 0 to β = 20, the worst-served neighborhood goes from 53.5% to 61.3% of its demand, mostly because the leaking N2 receives more water. Total unmet demand rises from 31.9% to 33.5%, and the hospital lacks water 20.9 instead of 15.6 hours per episode. Choosing β is therefore a value judgment, not a technical one: the reward makes the trade-off explicit.
4. **Outages matter more than the policy.** For the β = 5, seed 1 agent (the one used for the example episodes), the number of hours with supply and the unmet demand of an episode have a correlation of −0.97 over the 100 test episodes. Its unmet demand goes from 5.3% in the wettest episode (67 hours of supply) to 74.5% in the driest. In the driest test episode (11 hours of supply out of 72), every rule and all 20 agents leave at least 73.3% of the demand unmet (`results/supply_vs_unmet.csv`, `results/worst_episode_all_agents.csv`).
5. **The fairness term can be gamed.** From β ≈ 1.7, our reward prefers an "equal misery" rule over the most efficient rule. DQN did not fall into it, but fairness metrics must always be read together with unmet demand.

**What we would do next.**

- A fairness term that knows about need and priority, so fairness and the hospital stop pulling in opposite directions.
- Actions that also choose the quantity, so the agent can serve a small tank without wasting water.
- More seeds and more tuning for β = 20, which learns more slowly.
- Supply and demand data from a real network instead of our simple model.

---

## References

> **Check before submitting:** open each reference and check the authors, year and venue. [7] and [8] especially should be checked, since they were written from memory. [8] is a global review: if it doesn't mention Lebanon, either find a source for Lebanon or remove "including in Lebanon" from the first sentence.

[1] V. Mnih et al., "Human-level control through deep reinforcement learning", *Nature*, vol. 518, pp. 529–533, 2015.

[2] A. Raffin, A. Hill, A. Gleave, A. Kanervisto, M. Ernestus, N. Dormann, "Stable-Baselines3: Reliable Reinforcement Learning Implementations", *Journal of Machine Learning Research*, vol. 22, no. 268, pp. 1–8, 2021.

[3] M. Towers et al., "Gymnasium: A Standard Interface for Reinforcement Learning Environments", arXiv:2407.17032, 2024.

[4] R. Jain, D. Chiu, W. Hawe, "A Quantitative Measure of Fairness and Discrimination for Resource Allocation in Shared Computer Systems", DEC Research Report TR-301, 1984.

[5] S. Thrun, A. Schwartz, "Issues in Using Function Approximation for Reinforcement Learning", *Proceedings of the 1993 Connectionist Models Summer School*, 1993.

[6] H. van Hasselt, A. Guez, D. Silver, "Deep Reinforcement Learning with Double Q-learning", *AAAI*, 2016.

[7] G. Hajgató, G. Paál, B. Gyires-Tóth, "Deep Reinforcement Learning for Real-Time Optimization of Pumps in Water Distribution Systems", *Journal of Water Resources Planning and Management*, vol. 146, no. 11, 2020.

[8] S. Galaitsi, R. Russell, A. Bishara, J. Durant, J. Bogle, A. Huber-Lee, "Intermittent Domestic Water Supply: A Critical Review and Analysis of Causal-Consequential Pathways", *Water*, vol. 8, no. 7, 274, 2016.

[9] S. Jabbari, M. Joseph, M. Kearns, J. Morgenstern, A. Roth, "Fairness in Reinforcement Learning", *ICML*, 2017.

[10] U. Siddique, P. Weng, M. Zimmer, "Learning Fair Policies in Multi-Objective (Deep) Reinforcement Learning with Average and Discounted Rewards", *ICML*, 2020.

[11] F. Pardo, A. Tavakoli, V. Levdik, P. Kormushev, "Time Limits in Reinforcement Learning", *ICML*, 2018.
