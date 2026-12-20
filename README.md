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

Tested with Python 3.11 and 3.13, Gymnasium 1.4.0, Stable-Baselines3 2.9.2, PyTorch 2.16.0 (CPU).

## 2. How to run

Run every command from the repo root, with the virtual environment activated. The 20 trained models, their logs and all results are already in the repo, so any step can be run on its own without training again. In the order of the pipeline:

```powershell
python scripts/check_env.py          # environment checks, must end with "All checks passed."
python scripts/run_baselines.py      # hand-written rules on seeds 30000-30099, M2 checkpoint
python scripts/train_all.py          # 20 models: beta 0, 1, 5, 20 x seeds 0-4 (skips the ones already trained)
python scripts/evaluate.py           # final test on seeds 20000-20099, results tables
python scripts/analyze_actions.py    # action frequencies
python scripts/plot.py               # learning curves and comparison figures
python scripts/analyze_qvalues.py    # Q-values and training stability
python scripts/analyze_supply.py     # supply hours and the worst episode
python scripts/analyze_behavior.py   # actions with and without supply, results by outage hours
python scripts/water_budget.py       # water available and the shortage no strategy can avoid
python scripts/pick_episodes.py --beta 5 --train-seed 1   # good, typical and failed test episodes
python scripts/make_gif.py           # GIF of one test episode
```

| Command | Needs | Writes | Time* |
|---|---|---|---|
| `check_env.py` | — | (prints PASS/FAIL for each check) | 30 s |
| `run_baselines.py` | — | `results/baselines_nontest.csv` | 5 s |
| `train_all.py` | — | `models/dqn_beta{β}_seed{s}.zip`, `logs/beta{β}_seed{s}/` (evaluations, run info), `logs/tb/` (TD loss, ε), `results/training_runs.csv` | ~3.3 min per run on one core; 33 min for all 20 with 2 runs side by side |
| `evaluate.py` | models | `results/results_table.csv`, `results/results_per_seed.csv`, `results/actions_beta{β}_seed{s}.npy` | 1 min |
| `analyze_actions.py` | `evaluate.py` | `results/action_frequencies.csv`, `results/figures/action_frequencies.png` | 2 s |
| `plot.py` | models, logs, `evaluate.py` | `learning_curves.png`, `strategy_comparison.png`, `neighborhood_service.png`, `tank_levels.png`; `results/beta_effect.csv`, `results/neighborhood_service.csv` | 1 min |
| `analyze_qvalues.py` | models, logs | `qvalues_key_states.png`, `q_predicted_vs_obtained.png`, `training_stability.png`; `results/qvalues_key_states.csv`, `results/q_predicted_vs_obtained.csv`, `results/training_stability.csv`, `results/water_hoarding.csv` | 1.5 min |
| `analyze_behavior.py` | models | `results/actions_by_situation.csv`, `results/outage_groups.csv` | 1 min |
| `water_budget.py` | — | (prints the water available and the lower bound on unmet demand) | 1 s |
| `pick_episodes.py` | models | `results/figures/episode_{good,typical,failed}_beta5_seed1.png`, `results/episode_selection_beta5_seed1.csv`; prints the `make_gif.py` command for each episode | 10 s |
| `make_gif.py` | models (with `--model`) | `results/figures/episode.gif` | 10 s |

\* Training times come from the cloud machine used for the 20 runs (Intel Xeon 2.30 GHz, 2 cores). The other times were measured on a laptop. Figures go to `results/figures/`.

Other useful commands:

```powershell
python scripts/train.py --beta 0 --seed 0                       # train one agent (300,000 steps)
python scripts/train.py --beta 0 --seed 0 --timesteps 5000 --tag test   # quick test run (prefix "test", not used in the results)
python scripts/train_all.py --seeds 0 1 2                       # fallback plan: 3 seeds instead of 5
python scripts/make_gif.py --model models/dqn_beta5_seed1.zip --beta 5 --seed 20042   # GIF of a DQN agent instead of a rule
python -m aquafair.dummy_env                                    # self-test of the dummy env
```

- `make_gif.py` without `--model` plays a hand-written rule (default: Space-aware, test seed 20000; choose another with `--agent`). With `--model`, give the matching `--beta`.
- The tuning commands are in `results/tuning_log.md`.
- `train_all.py` only trains runs whose model file is missing. To train one run again, delete its `.zip` in `models/` first.
- The whole pipeline was re-run from a fresh clone on Dec 20: every command worked, and `evaluate.py` gave the same numbers as the committed results (differences below 10⁻¹³).

The final report is `report/AquaFair_final_report.pdf`. The detailed report of each member is in the same folder.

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

Final test: 100 episodes (seeds 20,000–20,099, never used for training or tuning), the **final model** of each of the 20 runs, greedy policy (`deterministic=True`). All numbers come from `results/results_table.csv`; the full analysis is in [report/kris_training_and_results.md](report/kris_training_and_results.md).

| Agent | Unmet demand | Worst-served neighborhood receives | Jain's index | Waste (units) | Hospital short (hours) |
|---|---|---|---|---|---|
| Random | 50.1 ± 10.2% | 37.0 ± 10.2% | 0.939 ± 0.035 | 16.6 ± 4.9 | 23.6 ± 10.4 |
| Round-robin | 44.4 ± 10.9% | 44.1 ± 9.9% | 0.960 ± 0.022 | 13.4 ± 3.7 | 21.6 ± 9.6 |
| Max-shortage | 40.1 ± 12.1% | 36.8 ± 10.5% | 0.948 ± 0.038 | 8.1 ± 3.0 | 42.4 ± 8.2 |
| Space-aware | 34.4 ± 12.7% | 29.6 ± 10.7% | 0.850 ± 0.073 | 0.6 ± 1.0 | 43.9 ± 12.3 |
| Always-A5 (loophole check) | 97.1 ± 0.7% | 1.6 ± 0.7% | 0.878 ± 0.070 | 52.0 ± 13.3 | 68.6 ± 1.3 |
| Lowest-ratio (loophole check) | 51.5 ± 9.8% | 47.1 ± 10.0% | 0.999 ± 0.002 | 17.3 ± 4.8 | 38.0 ± 6.6 |
| **DQN, β = 0** | 31.9 ± 0.4% | 53.5 ± 3.7% | 0.968 ± 0.010 | 2.5 ± 0.6 | 15.6 ± 1.9 |
| **DQN, β = 1** | 32.3 ± 1.2% | 54.7 ± 3.4% | 0.972 ± 0.010 | 2.6 ± 1.0 | 16.6 ± 3.6 |
| **DQN, β = 5** | 32.8 ± 1.7% | 58.9 ± 2.7% | 0.986 ± 0.007 | 2.2 ± 0.7 | 19.9 ± 1.9 |
| **DQN, β = 20** | 33.5 ± 0.6% | 61.3 ± 1.6% | 0.994 ± 0.003 | 2.0 ± 0.4 | 20.9 ± 1.8 |

DQN: mean ± standard deviation over the 5 training seeds (each seed averaged over the 100 episodes). Rules: mean ± standard deviation over the 100 episodes (they have no training seed). The two kinds of ± are not comparable. Returns are not compared, because each β has its own reward scale.

Main findings:

- **DQN beats the hand-written rules.** On average every β leaves less demand unmet than the best rule (Space-aware, 34.4%). Two of the 20 single runs do not (β = 5 seed 0: 35.6%, β = 20 seed 2: 34.5%). On the worst-served neighborhood, all 20 runs (at least 48.9%) do better than every rule (at most 47.1%, the Lowest-ratio loophole rule).
- **β = 1 has no detectable effect.** The inequality term is only about 0.02–0.03, so weighting it by 1 barely changes the reward.
- **From β = 5, fairness has a price.** From β = 0 to β = 20 the worst-served neighborhood goes from 53.5% to 61.3% of its demand, mostly because the leaking N2 gets more water. Total unmet demand rises from 31.9% to 33.5%, and the hospital lacks water 20.9 instead of 15.6 hours per episode, because Jain's index treats all four neighborhoods equally (`results/beta_effect.csv`, exact permutation test on the seeds: p = 0.008 for these three changes at β = 20).
- **Loopholes.** Always-A5 (never send water) leaves 97% of the demand unmet. The lowest-ratio rule reaches a near-perfect Jain's index (0.999) while leaving 51.5% of the demand unmet ("equal misery"), which is why Jain's index is always read next to unmet demand.

Figures in `results/figures/`: `learning_curves.png`, `strategy_comparison.png`, `neighborhood_service.png`, `tank_levels.png`, `action_frequencies.png`, `qvalues_key_states.png`, `q_predicted_vs_obtained.png`, `training_stability.png`, `episode.gif`.

Training: 20 runs of 300,000 steps, 3.3 minutes per run on average on one core of an Intel Xeon 2.30 GHz (cloud machine, 2 cores, no GPU). Hyperparameters and tuning: `results/tuning_log.md`.
