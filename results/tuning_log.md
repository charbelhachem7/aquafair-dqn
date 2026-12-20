# Tuning log (β = 0, seed 0)

**Result: the starting settings are frozen (attempt 1).** They beat every alternative we tried and the strongest hand-written rule.

## Rules we followed

- Tuning only on β = 0 and training seed 0. The same settings are then used for all 20 runs.
- Judged only on the 20 evaluation seeds (10,000 to 10,019). The test seeds (20,000+) were not used.
- One setting changed at a time, 300,000 steps per attempt, at most 4 attempts.
- Decision rule, fixed before looking at the results: keep the starting settings if they beat the Space-aware rule on unmet demand, unless an alternative lowers unmet demand by more than 1 percentage point.

## Starting settings (attempt 1)

| Setting | Value |
|---|---|
| Learning rate | 5e-4 |
| Buffer size | 100,000 |
| Learning starts | 2,000 steps |
| Batch size | 64 |
| Training frequency / gradient steps | every 4 steps / 1 |
| Target-network update interval | 1,000 steps |
| Exploration | ε from 1.0 to 0.05 over the first 30% of training |
| γ | 0.99 |
| Network | 2 hidden layers of 64 neurons (MlpPolicy) |

## Attempts

Metrics of the final model on the 20 evaluation seeds. "Last 5 evaluations" is the mean evaluation return from 260,000 to 300,000 steps, which is less noisy than the final value alone.

| # | Change | Why we tried it | Unmet demand | Worst-served | Final return | Last 5 evaluations |
|---|---|---|---|---|---|---|
| 1 | none (starting settings) | reference | **29.8%** | 61.5% | **−22.9** | **−22.3** |
| 2 | learning rate 1e-4 | smaller steps could make learning more stable | 30.9% | 51.0% | −23.6 | −24.2 |
| 3 | target update every 5,000 steps | a target that moves less often could reduce instability | 30.6% | 59.6% | −23.5 | −23.7 |
| 4 | network 128 × 128 | a larger network could represent a better strategy | 30.2% | 63.3% | −23.0 | −22.7 |
| – | *Space-aware rule (for comparison)* | strongest hand-written rule | 32.6% | 31.1% | −27.9 | – |

**Limit of this comparison:** each attempt is a single seed, and the differences between attempts (about 1 point of unmet demand) are small. This shows that the starting settings are good enough, not that they are optimal.

## Commands

```
python scripts/train.py --beta 0 --seed 0 --tag tune1
python scripts/train.py --beta 0 --seed 0 --tag tune2 --override learning_rate=1e-4
python scripts/train.py --beta 0 --seed 0 --tag tune3 --override target_update_interval=5000
python scripts/train.py --beta 0 --seed 0 --tag tune4 --override net=128,128
```

Each attempt took about 3.5 minutes on one core of an Intel Xeon 2.30 GHz (cloud machine).
