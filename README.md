# aquafair-dqn

How much does the weight given to **fairness** in the reward (β) change what a DQN agent learns when it distributes scarce, unreliable water between 4 neighborhoods, compared with simple hand-written strategies?

A custom Gymnasium environment simulates a city with 4 neighborhoods and one reservoir. Every hour a Stable-Baselines3 DQN agent picks which neighborhood gets water. N2 has leaky pipes (40% loss), N4 has the hospital. We train DQN with β ∈ {0, 1, 5, 20} and compare it with hand-written baselines.

**Team:** Charbel (environment), Matteo (baselines + evaluation), Kris (training + plots).

👉 **Who does what, the shared interface, git workflow and timeline: [TEAM_TASKS.md](TEAM_TASKS.md).**

## 1. Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 2. How to run

Run everything from the repo root.

```powershell
python scripts/check_env.py       # all environment checks (~30 s), must end with "All checks passed."
python -m aquafair.dummy_env      # self-test of the dummy env (check_env + one episode)
```

(More commands as the scripts land.)

## 3. Environment spec and design decisions

Units: **1 unit = mean hourly demand of the whole city.** All constants live at the top of `aquafair/env.py`.

### 3.1 Decisions on the open questions (decided Dec 19)

| Question | Decision |
|---|---|
| What does "0.8 units/hour on average" mean? | The average **including** outages. Supply is ON 60% of the time (0.15 / (0.10 + 0.15)), so when ON it is 0.8 / 0.6 ≈ **1.33 units/hour**, times uniform noise U(0.7, 1.3). When OFF it is 0. |
| Demand formula | `demand_i = share_i × (1 + 0.5·sin(2π(h − 6)/24)) × U(0.7, 1.3)`. The −6 shift puts the daily peak at noon and the low at midnight. Never negative: it always stays between 0.5 × 0.7 = 0.35 and 1.5 × 1.3 = 1.95 times the mean. |
| Service ratio at t = 0 (0/0) | Defined as **1.0** (nobody has been short yet). |
| Hour of day at t = 0 | Always **0 (midnight)**. |
| Supply state in the first hour | ON with probability **0.6** (the long-run share), so the 0.8 units/hour average also holds inside a 72-hour episode. |

### 3.2 Parameters

| Parameter | Value |
|---|---|
| Neighborhoods | 4; mean hourly demand (population share) `[0.40, 0.30, 0.20, 0.10]` |
| Pipe loss | `[0.05, 0.40, 0.05, 0.05]` (N2 leaks) |
| Hospital | N4: its unmet demand counts ×2 in the reward only |
| Tank capacity | 6 × share (6 hours of mean demand): `[2.4, 1.8, 1.2, 0.6]` |
| Reservoir capacity | 10 units |
| Max flow per hour | 1.5 units |
| Outages | Markov chain each hour: ON→OFF 10%, OFF→ON 15% (ON 60% of the time, mean outage ≈ 6.7 h) |
| Episode | 72 hourly steps, `terminated=True` at step 72, `truncated=False` always |
| Start | Tanks and reservoir at U(10%, 60%) of capacity |

### 3.3 Actions: `Discrete(6)`

0–3: send `min(1.5, reservoir)` to N1–N4. 4: same amount split equally four ways. 5: send nothing.

### 3.4 One step, in order

1. Take `sent` out of the reservoir according to the action.
2. Pipe losses: `arrived_i = sent_i × (1 − loss_i)`.
3. Add to the tanks; above capacity overflows (**tank waste**).
4. `served_i = min(tank_i, demand_i)`, `unmet_i = demand_i − served_i`.
5. Add this hour's supply to the reservoir; above 10 overflows (**reservoir waste**).
6. Update cumulative served and demand.
7. Reward (below).
8. Update the outage chain, advance time, draw the next hour's demand and supply (so the next observation shows exactly what the agent will face).

### 3.5 Observation: `Box(17,)`

| Index | Content |
|---|---|
| 0–3 | Tank level / capacity |
| 4–7 | Demand this hour / mean demand |
| 8–11 | Cumulative service ratio (served / demanded so far; 1.0 at t = 0) |
| 12 | Reservoir / 10 |
| 13 | Supply arriving this hour (units, 0 during an outage) |
| 14–15 | sin, cos of 2π·hour/24 |
| 16 | t / 72 |

### 3.6 Reward

`R = −α·(Σ unmet_i + unmet_N4) − β·(1 − Jain(service ratios)) − λ·waste`, with α = 1, λ = 0.1, β ∈ {0, 1, 5, 20}.
`Jain(x) = (Σx)² / (n·Σx²)` (1.0 if all are 0). Pipe losses are **not** waste: they already show up as unmet demand.

### 3.7 Checks

`scripts/check_env.py` verifies: SB3 `check_env` with no warnings; episodes end at exactly 72 with `terminated=True`; same seed = same episode (same or new env object); N2 really loses 40%; tank and reservoir overflow are waste and pipe loss is not; action 5 keeps the water; hospital ×2 in the reward, ×1 in `info`; the fairness term by hand; start state (t = 0 at midnight, ratios 1.0, fills in 10–60%); the `info` keys and types (also with numpy actions); the hour features and the daily demand cycle (peak at noon); the dummy env has the same interface; the observed demand/supply match the next step; water is never created or lost (mass balance); observations stay in bounds; outage probabilities and mean supply; the ±30% supply and demand noise (range and spread); the metrics on a hand-worked example; speed (~17,000 steps/s).

The checks were themselves tested by injecting bugs one at a time into the env (e.g. no N2 leak, `truncated=True`, hospital not doubled, steps in the wrong order): every injected bug makes at least one check fail.

## 4. Results

To be filled in.
