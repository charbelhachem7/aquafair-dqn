# AquaFair DQN: who does what

**Deadline: Monday, December 21, 2026, 10:00 AM (Beirut time).**
Deliverables: code, video (≤ 3 min), report, 7-minute presentation without notes.

| Person | Track | Owns these files | Presents |
|---|---|---|---|
| **Charbel** | 1. Environment (critical path) | `aquafair/env.py`, `aquafair/dummy_env.py`, `aquafair/metrics.py`, `scripts/check_env.py`, `README.md` | Problem + setup (2:00) |
| **Matteo** | 2. Baselines + evaluation | `aquafair/baselines.py`, `aquafair/rollout.py`, `scripts/run_baselines.py`, `scripts/evaluate.py`, `scripts/make_gif.py` | What the agent learned + limitations (2:30) |
| **Kris** | 3. Training + plots | `scripts/train.py`, `scripts/train_all.py`, `scripts/plot.py`, `scripts/analyze_qvalues.py`, `results/tuning_log.md` | DQN + results (2:15) |

Presentation order: **Charbel → Kris → Matteo** (problem → results → what it means). Total 6:45, which leaves 15 s of margin.

---

## 1. Can we work in parallel? Yes.

Only the **environment** blocks anyone. Everything else can start right away against a **dummy env** that has the same spaces and `info` keys but random values.

```
Charbel:  skeleton + dummy env ──► real env.py ──► check_env OK ──► (fix supply/tanks if checkpoint fails)
              │ (~30 min)                │
              ▼                          ▼
Matteo:   baselines + rollout + evaluate.py on dummy ──► random-vs-rules checkpoint on REAL env
Kris:     train.py + plot.py on dummy (short runs) ──► tune β=0 seed 0 on REAL env ──► freeze ──► 20 runs
```

The rule: **code against the interface in section 3, never against someone else's internals.** When the real env lands, swapping it in should be a one-line import change.

Things that truly have to wait:

| Waits for | What |
|---|---|
| Real env passes `check_env` (Charbel) | Random-vs-rules checkpoint (Matteo), tuning (Kris) |
| Random-vs-rules checkpoint passes (Matteo) | Tuning starts for real (Kris) |
| Hyperparameters frozen (Kris) | The 20 training runs |
| 20 models trained (Kris) | Final evaluation (Matteo), learning curves + Q-value analysis (Kris) |
| Results table (Matteo) | Report results section, slides, video |

---

## 2. Git workflow (read this once)

Everyone works on **their own branch** and only edits **their own files** (table above). That way we almost never get merge conflicts.

**First time:**

```powershell
git clone https://github.com/charbelhachem7/aquafair-dqn.git
cd aquafair-dqn
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**Every time you start working:**

```powershell
git checkout main
git pull
git checkout -b <yourname>/<what>      # e.g. matteo/baselines
```

**When something works:**

```powershell
git add <your files>
git commit -m "Short description of what works now"
git push -u origin <yourname>/<what>
```

Then open a Pull Request on GitHub into `main`, post the link in the group chat, and someone else **skims it for 5 minutes** and merges it. Don't wait hours for reviews; we don't have time.

Rules:
- **Shared files** (`README.md`, `requirements.txt`, `TEAM_TASKS.md`, `aquafair/__init__.py`): say so in the group chat before you edit them.
- Small commits that each do one thing. Never commit broken code to `main`.
- Never force-push to `main`.
- Commit trained models (`models/*.zip`) and `logs/*/evaluations.npz`. TensorBoard folders are optional (they're big).
- Run every script **from the repo root**: `python scripts/train.py ...`.
- We're on Windows: use `pathlib.Path` for paths in the code, no `os.system("...")` shell commands.

---

## 3. The shared interface (DO NOT CHANGE without telling everyone)

This is the contract between the three tracks. Charbel implements it; Matteo and Kris code against it.

### 3.1 Constructor

```python
from aquafair.env import AquaFairEnv
env = AquaFairEnv(beta=0.0)          # alpha=1.0 and lam=0.1 are fixed defaults
obs, info = env.reset(seed=123)
obs, reward, terminated, truncated, info = env.step(action)
```

The dummy env has the same signature:

```python
from aquafair.dummy_env import DummyAquaFairEnv
```

### 3.2 Actions: `Discrete(6)`

| Action | Meaning |
|---|---|
| 0, 1, 2, 3 | Send `min(1.5, reservoir)` units to N1, N2, N3, N4 |
| 4 | Send `min(1.5, reservoir)` units split equally between all 4 |
| 5 | Send nothing |

### 3.3 Observation: `Box(shape=(17,), dtype=float32)`

| Index | Content |
|---|---|
| 0–3 | Tank level of N1–N4 as a fraction of tank capacity |
| 4–7 | Current demand of N1–N4 ÷ that neighborhood's mean demand |
| 8–11 | Cumulative service ratio of N1–N4 (cum_served / cum_demand, 1.0 at t=0) |
| 12 | Reservoir level as a fraction of 10 |
| 13 | Supply arriving this hour |
| 14 | sin(2π·hour/24) |
| 15 | cos(2π·hour/24) |
| 16 | t / 72 |

Constants the baselines need to rebuild real units from the observation (Charbel exposes them as module-level constants in `env.py`):

```python
SHARES        = np.array([0.40, 0.30, 0.20, 0.10])   # mean hourly demand of each neighborhood
PIPE_LOSS     = np.array([0.05, 0.40, 0.05, 0.05])
TANK_CAPACITY = 6 * SHARES                            # units
RESERVOIR_CAPACITY = 10.0
MAX_FLOW      = 1.5
EPISODE_LENGTH = 72
```

### 3.4 Episode end

`terminated=True` at step 72, `truncated=False` **always**. (With `truncated`, SB3 would keep counting future value after hour 72 and the Q-value analysis would break.)

### 3.5 `info` dict returned by every `step()`

```python
info = {
    "demand":         np.ndarray (4,),   # this hour's demand
    "served":         np.ndarray (4,),   # water actually consumed
    "unmet":          np.ndarray (4,),   # demand - served
    "waste":          float,             # tank + reservoir overflow this hour
    "service_ratios": np.ndarray (4,),   # cumulative served / cumulative demand
    "hospital_short": bool,              # unmet[3] > 0
    "supply_on":      bool,
}
```

### 3.6 Metrics function (in `aquafair/metrics.py`, Charbel)

```python
def compute_episode_metrics(infos: list[dict], rewards: list[float]) -> dict:
    # returns:
    # {
    #   "unmet_share":          float,  # sum unmet / sum demand, all neighborhoods, all hours
    #   "worst_served":         float,  # min_i (sum served_i / sum demand_i)
    #   "jain":                 float,  # Jain's index on final per-neighborhood service ratios
    #   "total_waste":          float,
    #   "hospital_short_hours": int,
    #   "episode_return":       float,  # only comparable within the same beta
    # }
```

### 3.7 Rollout helper (in `aquafair/rollout.py`, Matteo)

One function used by `evaluate.py`, `make_gif.py` and `analyze_qvalues.py`, so every agent is run the exact same way:

```python
def run_episode(env, agent, seed: int) -> dict:
    # Works for both SB3 models (model.predict(obs, deterministic=True)[0])
    # and baselines (agent.predict(obs)). Calls agent.reset() if it exists.
    # returns {"observations": [...], "actions": [...], "rewards": [...], "infos": [...]}
```

### 3.8 Seeds (three separate sets, never mix them)

| Use | Seeds | Who uses them |
|---|---|---|
| Training | 0, 1, 2, 3, 4 | Kris (`train.py`) |
| Evaluation during training | 10,000–10,019 (the same 20 every eval round) | Kris (`EvalCallback`) |
| Final test | 20,000–20,099 (100 episodes) | Matteo (`evaluate.py`) |

**Test seeds are never used for tuning.** If you catch yourself looking at test results to change a hyperparameter, stop.

---

## 4. Charbel: Track 1, Environment

You're the **critical path**: the faster the real env is correct, the faster everyone else is unblocked. Prefer "correct and simple" over "elegant".

### 4.1 First 30 minutes: unblock the others

- [ ] Create the folder skeleton: `aquafair/`, `scripts/`, `models/`, `logs/`, `results/figures/`, `report/`, `docs/` (put a `.gitkeep` in empty folders).
- [ ] `requirements.txt`: `gymnasium`, `stable-baselines3[extra]`, `numpy`, `pandas`, `matplotlib`, `tensorboard`, `imageio`.
- [ ] `aquafair/__init__.py`.
- [ ] `aquafair/dummy_env.py`: same constructor, same spaces, ends with `terminated=True` at step 72, `info` with all 7 keys filled with random values (use `self.np_random`). Should pass `check_env`.
- [ ] The constants from section 3.3 in a place everyone can import (top of `env.py`, can start as a stub file with just the constants).
- [ ] Push to `main` and tell Matteo and Kris "dummy env is up".

### 4.2 Decide the open questions (write the answers in README.md section 3)

- [ ] **Supply mean**: is 0.8 units/hour the average *including* outages (≈ 1.33 when ON) or *when ON* (≈ 0.48 overall)? Suggested: including outages. Supply noise: suggested uniform ±30% around the ON mean.
- [ ] **Demand formula**: suggested `mean_i × (1 + 0.5·sin(2π(h − 6)/24)) × U(0.7, 1.3)`, clipped at ≥ 0.
- [ ] **Service ratio at t = 0** (0/0): suggested 1.0.
- [ ] **Hour of day at t = 0**: suggested always 0.

### 4.3 The real environment (`aquafair/env.py`)

- [ ] `AquaFairEnv(beta=0.0, alpha=1.0, lam=0.1)`, a `gymnasium.Env`.
- [ ] `reset(seed=None, options=None)`: call `super().reset(seed=seed)` first; tanks and reservoir random between 10% and 60% of capacity; supply ON at start (or decide and document); draw the first hour's demand; return `(obs, info)`.
- [ ] `step(action)` in exactly this order:
  1. Take water out of the reservoir according to the action.
  2. Pipe losses: `arrived_i = sent_i × (1 − loss_i)`.
  3. Add to tanks; overflow above capacity → tank waste.
  4. `served_i = min(tank_i, demand_i)`, `unmet_i = demand_i − served_i`, `tank_i −= served_i`.
  5. Add this hour's supply to the reservoir (0 if OFF); overflow above 10 → reservoir waste.
  6. Update `cum_served`, `cum_demand`.
  7. Reward: `−α·(sum(unmet) + unmet[3]) − β·(1 − Jain(service_ratios)) − λ·waste`.
  8. Update outage Markov chain (ON→OFF 10%, OFF→ON 15%), advance time, **draw next hour's demand** (so the next observation shows the demand the agent will actually face).
- [ ] All randomness through `self.np_random`. No `np.random.*`, no `random`.
- [ ] Pure numpy inside `step()` (no pandas): training runs ~6 million steps total.
- [ ] `terminated = (t == 72)`, `truncated = False`.

### 4.4 Checks (`scripts/check_env.py`) — "done" means all of these pass

- [ ] `stable_baselines3.common.env_checker.check_env(AquaFairEnv())` passes with no warnings.
- [ ] Episode ends at **exactly** step 72 with `terminated=True`, `truncated=False`.
- [ ] Same seed → identical episode (run twice, compare all observations and rewards).
- [ ] N2 really loses 40%: send to N2 with a known reservoir level, check the tank increase.
- [ ] Tank overflow counts as waste; reservoir overflow counts as waste; pipe losses do **not** count as waste.
- [ ] Action 5 leaves the reservoir unchanged (except for supply).
- [ ] Hospital unmet counts ×2 in the reward but ×1 in `info["unmet"]`.
- [ ] Observation demand (indices 4–7) × mean = `info["demand"]` of the next step.
- [ ] Outages: over many steps supply is ON ≈ 60% of the time, mean outage ≈ 7 h.
- [ ] Speed: 72-step episodes with random actions, aim for > 5,000 steps/second.

Tell Matteo and Kris as soon as this passes. Then **you're on call**: if Matteo's random-vs-rules checkpoint fails, you adjust supply or tank sizes (not the hard requirements) and re-run the checks.

### 4.5 Metrics (`aquafair/metrics.py`)

- [ ] `jain(x)` = `(sum x)^2 / (n · sum x^2)`; handle all-zeros safely.
- [ ] `compute_episode_metrics(infos, rewards)` exactly as in section 3.6.
- [ ] A tiny hand-calculated test (e.g. 2 fake steps with known numbers).

### 4.6 README.md

- [ ] Section 3: full environment spec with every decision from 4.2.
- [ ] "How to run" section (install, check env, baselines, train, evaluate, plot). Fill in the commands as the others' scripts land.

### 4.7 Sunday: analysis + report + talk

- [ ] **Loopholes analysis**: always-A5 must score badly; the "equal misery" rule (lowest-ratio) gives a high Jain but high unmet. Use Matteo's baseline numbers; explain *why* β alone can be gamed.
- [ ] **Report sections**: problem, environment, state, actions, reward (with the reasoning for terminated vs truncated and why pipe loss isn't waste), loopholes.
- [ ] **Assemble the report** (suggested: Charbel, since you write the intro/setup): merge everyone's sections, intro, conclusion, consistent figures.
- [ ] **Presentation (2:00)**: the city, the leaky N2, the hospital, the reward, what β does, the research question.

---

## 5. Matteo: Track 2, Baselines + evaluation

Start on the dummy env right away. Everything you write should work unchanged on the real env.

### 5.1 Baselines (`aquafair/baselines.py`)

Each is a class with `predict(obs) -> int` and `reset()`.

- [ ] **Random**: uniform over 6 actions, its own `np.random.default_rng(seed)`.
- [ ] **RoundRobin**: 0, 1, 2, 3, 0, … reset to 0 every episode.
- [ ] **MaxShortage**: serve the neighborhood with the largest `demand − tank level` **in units**. Rebuild units: `tank = obs[0:4] × TANK_CAPACITY`, `demand = obs[4:8] × SHARES`.
- [ ] **SpaceAware**: serve the tank with the most free space **if** it can take ≥ 90% of the flow; else action 4 if the equal split fits in every tank; else action 5. Flow = `min(1.5, reservoir)` where `reservoir = obs[12] × 10`. (Account for pipe loss when checking what fits: what *arrives* is `flow × (1 − loss)`.)
- [ ] **AlwaysPreserve**: always action 5 (loophole check).
- [ ] **LowestRatio** (optional but useful for the loophole slide): serve the neighborhood with the lowest service ratio (`obs[8:12]`).
- [ ] Don't call anything "greedy" (that word is reserved for the DQN policy with ε = 0).

### 5.2 Rollout helper (`aquafair/rollout.py`)

- [ ] `run_episode(env, agent, seed)` as in section 3.7. Must work for SB3 models **and** baselines. Kris uses it too.

### 5.3 `scripts/run_baselines.py` + the checkpoint

- [ ] Run every baseline on some **non-test** seeds (e.g. 30,000–30,099, so we don't peek at the test set), print a table of the metrics.
- [ ] **Checkpoint on the real env**: Random must be worse than every rule on unmet share. Pilot sanity numbers: Random ≈ 49% unmet, Round-robin ≈ 44%, Max-shortage ≈ 40%, Space-aware ≈ 33%.
- [ ] If the checkpoint fails → tell Charbel immediately with the numbers. Tuning should not start until this passes.

### 5.4 `scripts/evaluate.py` (the final test)

- [ ] Test seeds **20,000–20,099**, identical for every agent.
- [ ] Load each `models/dqn_beta{β}_seed{s}.zip` (final model, not best checkpoint), env with the matching β, `deterministic=True`.
- [ ] Run every baseline on the same 100 seeds (baselines don't depend on β for their actions, but compute their return per β if you want; mostly we compare metrics).
- [ ] `results/results_per_seed.csv`: one row per (agent, β, training seed) with metrics averaged over the 100 episodes. **Include failed runs.**
- [ ] `results/results_table.csv`: mean ± std over the 5 training seeds for each DQN β, plus each baseline.
- [ ] Also save the per-episode actions (e.g. `results/actions_beta{β}_seed{s}.npy` or a CSV) so the action-frequency analysis doesn't need to rerun everything.
- [ ] Test it early on dummy models: train a 2,000-step DQN on the dummy env, save it, check the pipeline end to end.

### 5.5 Sunday: behavior analysis + GIF

- [ ] **Action frequencies per β** (bar chart: how often each action is picked). Does higher β serve N2 more?
- [ ] **One good and one failed episode**, hour by hour (actions, tank levels, outages). Pick them from the test results.
- [ ] `scripts/make_gif.py`: one typical episode, bar chart of the 4 tanks + reservoir per hour, outage shown, with matplotlib + imageio → `results/figures/episode.gif`.
- [ ] **Report sections**: baselines, evaluation protocol, what the agent learned (behavior), limitations.
- [ ] **Video (≤ 3 min)** (suggested owner: Matteo, since you have the GIF and episode material). Others send you their clips/figures.
- [ ] **Presentation (2:30)**: what the agent actually does, the good vs failed episode, loopholes in practice, limitations.

---

## 6. Kris: Track 3, Training + plots

Start on the dummy env with tiny runs (e.g. 5,000 steps) to get all the plumbing working, so the real runs Saturday evening "just work".

### 6.1 `scripts/train.py` (one run)

- [ ] Args: `--beta`, `--seed`, `--timesteps` (default 300,000).
- [ ] Training env: `Monitor(AquaFairEnv(beta=beta))`, seeded with the run's seed.
- [ ] **Eval env wrapper**: `EvalCallback` doesn't reseed per episode, so write a small wrapper whose `reset()` calls `reset(seed=next_seed)` with a counter that cycles 10,000 → 10,019, so **every eval round uses the same 20 seeds**.
- [ ] `EvalCallback(eval_env, eval_freq=10_000, n_eval_episodes=20, deterministic=True, log_path=f"logs/beta{beta}_seed{seed}")`.
- [ ] DQN with the hyperparameters in `CLAUDE.md` / section 6.2, `tensorboard_log="logs/tb"`.
- [ ] Save to `models/dqn_beta{beta}_seed{seed}.zip`. This **final model** is the one we report (not the best checkpoint).
- [ ] Record wall-clock time and hardware (CPU model, cores) per run into a small CSV/JSON (for the report).

### 6.2 Tuning (only on β = 0, seed 0, real env)

Start once the real env passes and Matteo's checkpoint passes.

Starting point:

```python
DQN("MlpPolicy", env,
    learning_rate=5e-4, buffer_size=100_000, learning_starts=2_000,
    batch_size=64, train_freq=4, gradient_steps=1,
    target_update_interval=1_000,
    exploration_fraction=0.3, exploration_initial_eps=1.0, exploration_final_eps=0.05,
    gamma=0.99, policy_kwargs=dict(net_arch=[64, 64]),
    seed=seed, tensorboard_log="logs/tb", verbose=0)
```

- [ ] Log **every** attempt in `results/tuning_log.md` (what you changed, why, eval return, unmet share on eval seeds).
- [ ] Judge tuning on the **eval seeds (10,000+)**, never on test seeds.
- [ ] Max ~3–4 attempts; if the defaults beat Space-aware on unmet demand, freeze them.
- [ ] **Freeze** and announce in the group chat. Hyperparameters never change after this.

### 6.3 `scripts/train_all.py`

- [ ] 4 β {0, 1, 5, 20} × 5 seeds {0..4} = 20 runs.
- [ ] Run several in parallel processes (e.g. `multiprocessing` with as many workers as free cores − 1). Pilot: ~3 min per run on one core.
- [ ] Skip runs whose model file already exists (so a crash doesn't mean starting over).
- [ ] Push the models + `evaluations.npz` files when done, tell Matteo.

### 6.4 `scripts/plot.py`

- [ ] **Learning curves**: eval return vs environment steps from `logs/beta{β}_seed{s}/evaluations.npz`, mean over 5 seeds with a ±std band, one line per β. (Different β = different reward scale; consider one subplot per β or normalizing, and say so in the caption.)
- [ ] **Strategy comparison**: bar/dot chart of unmet share and worst-served for every baseline and every β (from Matteo's `results_table.csv`).
- [ ] **Tank levels over time** for one typical episode.
- [ ] Save as PNG in `results/figures/`.

### 6.5 Sunday: Q-values + stability (`scripts/analyze_qvalues.py`)

- [ ] Q-values in 3–4 hand-picked states: N2 starved for 24 h while another tank is full; during an outage; reservoir full. Use `model.q_net(model.policy.obs_to_tensor(obs)[0])`. Compare across β.
- [ ] **Overestimation**: predicted max-Q at episode start vs the **discounted** return actually obtained (γ = 0.99), on test episodes. Pilot at β = 0: ≈ −12 predicted vs ≈ −17 actual.
- [ ] **Stability**: TD loss curve (`train/loss`), ε schedule (`rollout/exploration_rate`), spread between seeds, any collapse. Export from TensorBoard to PNG.
- [ ] **Report sections**: DQN settings, training protocol (seeds, budget, hardware, time), results table, effect of β, Q-values, overestimation, stability.
- [ ] **Slides** (suggested owner: Kris, since most figures are yours). Everyone sends their slides' content to you by Sunday afternoon.
- [ ] **Presentation (2:15)**: why DQN, the setup, learning curves, the results table, how β changes things.

---

## 7. Timeline

Milestones in **bold**: post in the group chat when you hit one.

| When | Charbel (env) | Matteo (baselines/eval) | Kris (training/plots) |
|---|---|---|---|
| **Sat Dec 19, afternoon** | **M0: skeleton + dummy env pushed** (first 30 min). Open questions decided. Real `env.py`. **M1: check_env + all hand checks pass.** `metrics.py`. | Baselines + `rollout.py` on dummy. `run_baselines.py`. Then **M2: random-vs-rules checkpoint passes on real env.** | `train.py` + eval wrapper on dummy (tiny runs). `plot.py` skeleton on dummy logs. Then tuning on real env, β=0 seed 0. |
| **Sat Dec 19, evening** | On call for env fixes. README section 3 + how-to-run. | `evaluate.py` end-to-end on dummy models. | **M3: hyperparameters frozen.** `train_all.py` launched. **M4: 20 models trained + pushed.** |
| **Sun Dec 20, morning** | Start report sections (env, state, actions, reward). | **M5a: final evaluation on test seeds → results tables.** | **M5b: learning curves + comparison figures.** |
| **Sun Dec 20, midday** | Loopholes analysis. | Action frequencies, good/failed episode, GIF. | Q-values, overestimation, stability. |
| **Sun Dec 20, afternoon** | Report assembly. | Video. | Slides. |
| **Sun Dec 20, evening** | **All: clone the repo into a clean folder and follow README from scratch. Rehearse 3× with a timer. Upload to Moodle.** | | |
| **Mon Dec 21, before 10:00** | Last checks only. No new code. | | |

---

## 8. Handoffs (who sends what to whom)

| From | To | What | When |
|---|---|---|---|
| Charbel | Matteo, Kris | Dummy env + constants on `main` | M0 |
| Charbel | Matteo, Kris | Real env on `main`, checks passing | M1 |
| Matteo | Charbel, Kris | Checkpoint result (baseline table on non-test seeds) | M2 |
| Kris | everyone | Frozen hyperparameters | M3 |
| Kris | Matteo | 20 models + eval logs on `main` | M4 |
| Matteo | Kris, Charbel | `results_table.csv`, `results_per_seed.csv`, saved actions | M5a |
| Kris | everyone | Figures in `results/figures/` | M5b |
| Everyone | Charbel | Report sections | Sun afternoon |
| Everyone | Kris | Slide content | Sun afternoon |
| Everyone | Matteo | Video clips / figures | Sun afternoon |

---

## 9. If we fall behind

In this order:
1. Drop to **3 seeds** (0, 1, 2) instead of 5.
2. Shorten the video.

**Never cut:** the baselines, the β study, the failure analysis.

---

## 10. Hard rules (apply to everyone)

- Stable-Baselines3 `DQN` only. No custom DQN, no Double DQN, no tabular Q-learning.
- Exactly 6 discrete actions.
- `terminated=True` at step 72, `truncated=False` always.
- Only β changes between experiments (α = 1, λ = 0.1 fixed).
- Three separate seed sets (train 0–4, eval 10,000+, test 20,000+). Test seeds never used for tuning.
- Compare agents on **metrics**, never on their return (different β = different reward scale).
- Report the **final model** of each run, not the best checkpoint.
- Report **every** seed, including failed runs.
- The pilot numbers in `CLAUDE.md` are a sanity check only. Never put them in the report as results.
- Cite any code you reuse in a comment.

---

## 11. Final checklist before upload (Sunday evening)

- [ ] Fresh clone + `pip install -r requirements.txt` + every README command works.
- [ ] `scripts/check_env.py` passes.
- [ ] 20 (or 12) models in `models/`, `results_table.csv` and `results_per_seed.csv` present.
- [ ] All figures in `results/figures/` and in the report.
- [ ] `results/tuning_log.md` complete.
- [ ] Report: env, reward, DQN settings, protocol, results, β effect, behavior, loopholes, Q-values, stability, limitations, hardware + time.
- [ ] Video ≤ 3:00.
- [ ] Presentation rehearsed 3× under 7:00, no notes.
- [ ] Uploaded to Moodle.
