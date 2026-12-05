# C3R results — planted coverage gap in robosuite Can-PH (RQ2)

Date 2026-12-04. Code: branch c3r-planted-gap (scripts d4e9dcf, configs 66f2e58, results 9c46053). Results: `results/c3r_planted_gap.json`, `results/c3r_planted_gap_gap_train.png` (copy next to this file), `results/c3r_planted_gap_full200.png`, `results/c3r_spawns.json`, `configs/can_spec.yaml`, `configs/grids/can_6x6.yaml`, `configs/subsets/c3r_gap_train.txt`, `c3r_pool.txt`.

## Headline

The spawn density of the training set predicts where the policy fails. A BC-RNN trained only on the half of Can-PH with the can at y > median succeeds 0.93 on that half and 0.51 on the other half; per grid cell, density vs. success has Spearman ρ = 0.87 (36 cells, p = 4e-12). The same policy class trained on all 200 demos shows no gap (0.97 / 0.93) and no density–success relation (ρ = 0.18, p = 0.29).

| Policy (2 seeds × 36 cells × 20 rollouts) | gap half (y ≤ −0.260) | covered half | ρ density vs. success |
|---|---|---|---|
| gap_train (100 demos, y > median) | 0.506 [0.469, 0.542] (seeds 0.53, 0.48) | 0.929 [0.908, 0.946] (0.93, 0.93) | +0.87 (p 4e-12) |
| full200 (all 200 demos) | 0.974 [0.959, 0.983] (0.98, 0.96) | 0.933 [0.913, 0.949] (0.95, 0.92) | +0.18 (p 0.29) |

Pooled success with Wilson 95% CI over 720 rollouts per region; per-seed values in parentheses.

## Setup

- Data: robomimic Can-PH low-dim v1.5, 200 demos. Initial can pose per demo from `reset_to(states[0])` and the sim body position. The `object` obs world pose is dims 7:10 (0.0 m error), as for Can-MH.
- Spec from robosuite's placement sampler, centre range shrunk by the can radius: x [−0.02, 0.22], y [−0.42, −0.08] m; all 200 demos inside. Yaw ignored (cylinder).
- Gap: split on y at the median −0.260 m. gap_train = 100 demos with y > median, pool = 100 with y ≤ median (held out for D1R). corr(x, y) = +0.03.
- Training: robomimic BC-RNN (A2 settings), 1000 epochs, GPU; policy under test = last.pth (best-by-rollout would select on the full range, gap included). Training-time rollouts (20 every 100 epochs) for monitoring only.
- Grid: 6×6 cell centres over the spec (`configs/grids/can_6x6.yaml`), 20 rollouts per cell, seeds 1000·cell + repeat shared across policies. Can placed after a seeded reset (x, y overwritten; z and yaw from the reset). Placement error 0.0 mm on every rollout.
- Density: C1 kNN spawn density (k = 5, (x, y) scaled by the spec widths) of the policy's own training spawns. Relative threshold = 10th percentile of the training set's leave-one-out densities.

## Success and density per cell (gap_train policy)

Rows x, columns y (the dashed line in the plot is the median at y = −0.260). Cell: success (density).

| x \ y | −0.392 | −0.335 | −0.278 | −0.222 | −0.165 | −0.108 |
|---|---|---|---|---|---|---|
| 0.000 | 0.07 (2.2) | 0.30 (3.5) | 0.78 (7.2) | 0.82 (13.3) | 0.93 (14.6) | 0.90 (16.4) |
| 0.040 | 0.17 (2.3) | 0.40 (3.6) | 0.75 (8.0) | 0.97 (20.6) | 0.97 (16.1) | 0.90 (11.1) |
| 0.080 | 0.30 (2.3) | 0.60 (3.6) | 0.85 (8.0) | 0.97 (13.4) | 0.97 (15.8) | 0.85 (18.1) |
| 0.120 | 0.42 (2.4) | 0.62 (4.0) | 0.80 (9.3) | 0.95 (13.7) | 0.97 (9.9) | 0.85 (14.1) |
| 0.160 | 0.25 (2.4) | 0.47 (3.9) | 0.78 (8.6) | 1.00 (15.5) | 0.93 (16.3) | 0.90 (14.2) |
| 0.200 | 0.30 (2.3) | 0.55 (3.6) | 0.68 (8.1) | 0.90 (21.9) | 0.95 (14.9) | 0.97 (17.0) |

Column means: 0.25 / 0.49 / 0.77 / 0.94 / 0.95 / 0.90.

## Thresholds

| | gap_train | full200 |
|---|---|---|
| relative threshold (p10 of LOO train densities) | 10.47 | 11.25 |
| cells below it | 19 (all 18 gap cells + one covered cell at density 9.9, success 0.97) | 3 (all ≥ 0.80 success) |
| calibrated threshold (best balanced accuracy for success < 0.5) | 3.95 (BA 0.96, 9 failing cells) | none (no cell below 0.5) |
| calibrated / relative | 0.38 | — |

## Findings

- Density predicts failure, and it predicts it gradedly: success falls with distance into the gap (0.77 → 0.49 → 0.25 per column) as density falls (≈ 8 → 3.7 → 2.3). The gap is not a cliff at the median; the policy generalizes about one cell (≈ 5 cm) past its data.
- The relative 10th-percentile threshold is conservative: it flags the whole gap half, including the first gap column where success is still 0.77, plus one covered cell with 0.97. As a "where to collect" signal that is the right direction of error (it never misses a failing cell). For "where does it fail" the calibrated threshold sits at ≈ 0.4 × the relative one.
- Negative control works: with no gap (full200) density does not predict success, and the relative threshold flags only 3 cells, all with success ≥ 0.80.
- full200 is weaker at the high-y edge (column y = −0.108: 0.72–0.95) without a density dip there; edge effects are a second failure source density does not explain. Same for gap_train's covered side (0.85–0.97 at that column).
- Can-PH covered success (0.93) is the reference level for D1R.

## Compute

- Training: 4 GPU runs, 1000 epochs each incl. 10 × 20 monitoring rollouts: 26 min (A40), 18 min (L40S), 17 and 16 min (H200). ≈ 1000–1550 s per run; queue wait was < 5 min.
- Grid eval on CPU (4 cores): ≈ 255 s per cell in the gap (failed rollouts run the full 400 steps), ≈ 2–2.5 h per policy for 36 × 20 rollouts.

## Open questions / for D1R

- D1R uses its own base (60 covered demos) per the 2026-12-04 decision, so its base row is not this gap_train policy.
- Calibrating the threshold on the same grid it is evaluated on is optimistic; D1R's base policy gives a second gap to check the 0.4× ratio out of sample.
