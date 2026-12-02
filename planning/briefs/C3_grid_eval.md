# C3 — Policy success on the extended grid vs. coverage density (RQ2 figure)

**Track:** C · **Depends on:** B2 (eval harness), C1 (density, spec) · **Priority:** core · **Runs on:** Windows (simulator + checkpoint); analysis anywhere

## Goal
The first RQ2 result: does the coverage diagnostic's density predict where the existing ACT sorting policy fails? Per planning decision 2026-12-02 this is tested as a coverage boundary: in-spec cells (covered, density uniform) vs. the placeable bin-ring cells (16, 18, 20, 24; never spawned in training) vs. a ring of out-of-spec cells just outside the spawn range. Output: success per cell, density per cell, and the overlay figure.

## Inputs
- `planning/results/C1_results.md` and `B1_results.md`, `B2_results.md` (harness usage, seconds per episode, checkpoint path).
- `diagnostics/coverage.py` (density (a) in x, y, yaw), `configs/sorting_spec.yaml`, `scripts/make_grid.py` (B1 + B2's `--fill-parcels`).
- Checkpoint: the one B2 used (record it).

## Steps
1. Extended grid: the 5×5 in-spec grid from B1, minus cells 21–23 (parcel inside a bin), plus an out-of-spec ring: one row at x = 0.45 − 0.066 and columns at y = ±(0.30 + 0.12), yaw 0, only cells the arm can reach and where the parcel physically fits (check in sim; drop the rest and say which). Expect ~22 in-spec + 4 ring + ~8 out-of-spec cells. Save as `config/grids/sorting_extended.yaml` with `--fill-parcels 3 --seed 0`. Tag each cell `region ∈ {in_spec, bin_ring, out_of_spec}`.
2. Density per cell from C1's code on the training split (160 episodes), density (a) only; also report the raw nearest-neighbour distance per cell.
3. Run B2's harness: ≥ 8 repeats per cell (probe colour alternating), one checkpoint. Budget from B2's seconds-per-episode; if > 4 h total, cut repeats to 6 before cutting cells.
4. Analysis: success per cell with Wilson 95% CI; success per region (mean ± CI); Spearman between density and success across cells; a logistic fit success ~ log density. Calibrate the "uncovered" threshold: the density value that best separates cells with success < 50% from the rest (report it and compare to C1's 10th-percentile value).
5. Figures: (i) x–y map of the arena with cells coloured by success and the bin circles drawn, (ii) same map coloured by density, (iii) scatter density vs. success with region colours. One `plot_c3.py`.

## Output
- `config/grids/sorting_extended.yaml`, `results/c3_grid_eval.json` (per_item = per episode; metrics = per cell and per region), `results/c3_grid_eval.png`, `planning/results/C3_results.md`.
- Done when: every cell has ≥ 6 completed episodes, the three figures render, and the write-up states whether density predicts the success drop at the boundary and where the calibrated threshold sits.

## Not in scope
Retraining. Collecting data (D1 uses this grid). Perturbations (B3). VAE (C2).

## Report back
Per-region success, the density–success correlation, the calibrated threshold, which out-of-spec cells were feasible, and the probe-colour effect if any (red vs. blue success).
