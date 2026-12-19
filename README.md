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
python -m aquafair.dummy_env      # self-test of the dummy env (check_env + one episode)
```

(More commands as the scripts land.)

## 3. Environment spec and design decisions

Units: **1 unit = mean hourly demand of the whole city.** All constants live at the top of `aquafair/env.py`.

### 3.1 Decisions on the open questions (decided Dec 19)

| Question | Decision |
|---|---|
| What does "0.8 units/hour on average" mean? | The average **including** outages. Supply is ON 60% of the time (0.15 / (0.10 + 0.15)), so when ON it is 0.8 / 0.6 ≈ **1.33 units/hour**, times uniform noise U(0.7, 1.3). When OFF it is 0. |
| Demand formula | `demand_i = share_i × (1 + 0.5·sin(2π(h − 6)/24)) × U(0.7, 1.3)`. The −6 shift puts the daily peak at noon and the low at midnight. Never negative (the factors are always ≥ 0.25 × 0.7). |
| Service ratio at t = 0 (0/0) | Defined as **1.0** (nobody has been short yet). |
| Hour of day at t = 0 | Always **0 (midnight)**. |

(Sections 3.2+ with the full spec come with the real `env.py`.)

## 4. Results

To be filled in.
