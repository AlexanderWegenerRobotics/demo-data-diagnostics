# A1 results — quality features vs. Can-MH operator tiers

Date 2026-12-02, code in commit 261b00d on branch a1-quality-features (the JSON says git 2d15ef1: HEAD at run time, during the branch mix-up; the code is identical). Data: RoboMimic Can-MH low-dim v1.5 (`data/can_mh_low_dim_v15.hdf5`), 300 demos, 6 operators, dt = 0.05 s. Full numbers in `results/a1_quality_vs_tiers.json`, plot in `A1_quality_vs_tiers.png` next to this file.

## Headline

| Score | Spearman ρ vs tier (better=0, okay=1, worse=2) | p | AUC better vs worse |
|---|---|---|---|
| 4-feature heuristic (duration, path ratio, pauses, reversals) — used downstream | 0.73 | 1e-50 | 0.98 |
| 7-feature heuristic (as briefed) | 0.64 | 2e-36 | 0.92 |
| Learned (multinomial LR, leave-one-operator-out) | 0.13 | 0.02 | 0.61 |

n = 300 for all.

## Per feature

| Feature | ρ vs tier | p |
|---|---|---|
| duration | +0.72 | 4e-49 |
| path_length | +0.42 | 4e-14 |
| path_ratio | +0.65 | 2e-37 |
| pauses | +0.56 | 6e-26 |
| reversals | +0.54 | 6e-24 |
| mean_jerk | -0.09 | 0.1 |
| gripper_toggles | -0.05 | 0.4 |

## Tier vs. score tercile (4-feature score)

| Tier | best third | middle third | worst third |
|---|---|---|---|
| better | 68 | 29 | 3 |
| okay | 32 | 44 | 24 |
| worse | 0 | 27 | 73 |

## Per operator (means)

| Operator | duration [s] | path ratio | pauses | reversals | jerk | score |
|---|---|---|---|---|---|---|
| better_operator_1 | 6.0 | 1.27 | 1.0 | 3.1 | 2.90 | -0.67 |
| better_operator_2 | 8.2 | 1.27 | 1.2 | 2.7 | 1.70 | -0.47 |
| okay_operator_1 | 10.7 | 1.41 | 1.9 | 4.8 | 2.17 | +0.09 |
| okay_operator_2 | 7.4 | 1.35 | 1.0 | 3.2 | 2.95 | -0.54 |
| worse_operator_1 | 14.1 | 2.32 | 3.2 | 8.9 | 2.98 | +0.88 |
| worse_operator_2 | 16.4 | 1.83 | 3.3 | 6.5 | 1.38 | +0.71 |

## Findings

- Quality can be scored from the trajectory alone and agrees well with operator tiers (ρ = 0.73). The signal is time and hesitation: duration, path-length ratio, pauses, velocity reversals.
- Worse operators are slower and hesitate more, but they are not jerkier (worse_operator_2 has the lowest jerk) and do not toggle the gripper more (about 3 toggles for everyone). Jerk and gripper toggles carry no tier signal.
- Tiers are not cleanly ordered per operator: okay_operator_2 is faster than better_operator_2.
- The learned ranker fails (ρ = 0.13): with 6 operators the held-out tier has one training operator, so it learns operator habits. Exploratory: an ordinal linear regression reached ρ = 0.48, still below the heuristic.
- Caveat: the 4-feature subset was chosen on this same data. A4 (Lift-MH, Square-MH) is the out-of-sample check.

## Corrections made during A1

- Can-MH v1.5 `object` obs: the can's world pose is dims 7:14, not 0:3 as the brief assumed (brief fixed).
- Pauses are detected as dwell (EE moves < 1 cm within 0.5 s); a speed threshold fragmented under jitter.

## Next

- A2: filter by the 4-feature score (all / top 70 % / bottom 70 %, 3 seeds) and the scaling curve on SCC — answers whether filtering improves policy success.
- A3 (optional): CUPID influence for the recovery-demo hypothesis. A4 (optional): rerun on Lift-MH and Square-MH.
