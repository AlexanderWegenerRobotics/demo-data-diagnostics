# D1R results — density-targeted vs. random selection of extra demos (RQ3)

Date 2026-12-05. Code and results on branch d1r-pool-selection (code 7cb13a1 + 5f9b9d3, results 3e28083): `results/d1r_selection.json`, `results/d1r_pool_selection.json/.png`, `configs/subsets/d1r_{base,targeted,random_s0,random_s1}.txt`. Design per the 2026-12-04 planning decision (replaces the brief's pool).

## Headline

Spending 30 extra demos where the spawn density is lowest recovers the gap: success in the former gap goes from 0.47 to 0.90, overall from 0.65 to 0.89. Stratified random selection with the same budget gets most of the way (0.86 in the gap, 0.85 overall). Targeted is ahead by +0.04 in the gap and +0.03 overall and is far more consistent across seeds (std 0.004 vs. 0.054 overall), but with 2 seeds the difference is not resolved: one random seed (0.89) matches the targeted runs (0.885, 0.890). On Can-PH, 15 random demos in the gap half are already enough to close most of it.

| Policy (2 seeds × 36 cells × 20 rollouts) | train demos | former gap | covered half | overall |
|---|---|---|---|---|
| base (60 covered) | 60 | 0.465 ± 0.120 (0.38, 0.55) | 0.826 ± 0.010 | 0.646 ± 0.055 |
| + random (15 gap + 15 covered per seed) | 90 | 0.864 ± 0.024 (0.85, 0.88) | 0.846 ± 0.084 | 0.855 ± 0.054 (0.82, 0.89) |
| + targeted (greedy lowest density) | 90 | 0.904 ± 0.006 (0.90, 0.91) | 0.871 ± 0.002 | 0.887 ± 0.004 (0.885, 0.890) |

Mean ± std over seeds (per-seed values in parentheses). Pooled Wilson 95% CI, overall: targeted [0.870, 0.903], random [0.836, 0.872], base [0.621, 0.670].

| Difference | former gap | covered | overall |
|---|---|---|---|
| targeted − random | +0.040 | +0.025 | +0.033 |
| targeted − base | +0.439 | +0.044 | +0.242 |
| random − base | +0.399 | +0.019 | +0.209 |

## Selection

- Base: 60 random covered-side demos (of the 100 with y > −0.260). Pool: the other 40 covered + the 100 gap demos (140). Budget 30.
- Targeted (greedy, density recomputed after every pick): 28/30 picks in the gap, mean base density of picks 3.3; it spreads the picks over the whole gap half (figure, second map). Pool 10th-percentile density after selection 7.9.
- Random (stratified, per seed): exactly 15/30 in the gap; mean base density 7.7 / 8.4; pool p10 density after 5.4 / 4.7. Seed 1 clusters its gap picks (figure, fourth map).

Success by y column (left = deepest in the gap, y = −0.392 … −0.108):
- base 0.11 / 0.43 / 0.85 / 0.92 / 0.91 / 0.65
- random 0.85 / 0.86 / 0.88 / 0.90 / 0.92 / 0.72
- targeted 0.84 / 0.93 / 0.94 / 0.93 / 0.93 / 0.75

The high-y edge column (y = −0.108) is weak for all three (0.65–0.75) without a density dip; same edge effect as in C3R (full200 0.72–0.95 there). Density does not explain it.

## Out-of-sample check of the C3R threshold ratio

C3R found the threshold that best separates cells with success < 0.5 at 0.38× the relative 10th-percentile threshold (in-sample, on the gap_train policy). On the D1R base policy (60 demos, a different gap):

| | value | balanced accuracy for success < 0.5 (12 failing cells) |
|---|---|---|
| relative threshold (p10 of LOO train densities) | 8.37 (18 cells below) | 0.875 |
| C3R rule, 0.38 × relative | 3.16 | 0.750 |
| calibrated on this grid | 6.90 = 0.82 × relative | 0.979 |

Density vs. success per cell: ρ = 0.76 (p = 1e-7). The 0.38× ratio does not transfer: here the best threshold is 0.82× the relative one, and applying C3R's ratio is worse than the default. The relative p10 threshold is the more robust choice; it over-flags (18 cells for 12 failures) but misses few. After targeted selection no cell fails, the density–success relation disappears (ρ = 0.13) and no cell falls below the new relative threshold (6.24).

## Findings

- The diagnostic finds the gap without a policy: 28 of 30 targeted picks land there, spread evenly; random puts half its budget on the already-covered side.
- Collecting in the gap pays off for both strategies (+0.40 to +0.44 in the gap). On this task the budget is large enough that random's 15 gap demos close most of it, so the advantage of targeting is small (+0.03 to +0.04) and within the seed spread of random; the clearest difference is consistency (std 0.004 vs. 0.054).
- Expectation for the report: targeting matters most when the budget is small relative to the gap, or when the gap is a small part of the spec (random spends little there). Not tested here; a budget sweep (e.g. 10 / 20 / 30) is the natural follow-up.
- Threshold: keep the relative 10th-percentile threshold as the default; the calibrated/relative ratio is setup-dependent (0.38 in C3R, 0.82 here).

## Compute

6 GPU trainings, 1000 epochs, ≈ 16–26 min each; grid evaluation on CPU ≈ 2 h per policy (failed rollouts run the full 400 steps).
