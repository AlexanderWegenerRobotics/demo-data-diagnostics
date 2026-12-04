# C3R — Planted coverage gap in robosuite Can-PH (RQ2, replaces the teleop-sim C3)

**Track:** C · **Depends on:** A2's robomimic setup (SCC env, masks, submit script), C1 density code · **Priority:** core · **Runs on:** Mac for scripts; SCC (or 3090/WSL2) for training; eval wherever robosuite runs

## Goal
Show that the coverage diagnostic's spawn density predicts where a policy fails, with a gap we control. Train BC-RNN on the Can-PH demos whose initial can pose lies in part of the spawn range, evaluate on a grid of can poses spanning the whole range, and compare success per cell against the C1 density computed from the training subset. Also produces the held-out pool and the eval grid that D1R uses.

## Inputs
- Data: Can-PH low-dim (`--tasks can --dataset_types ph`), 200 demos. Initial can pose per demo from `obs/object` at t=0 (can world pose is `object[7:14]` per A1's correction; confirm for Can) or from `states[0]`.
- Code: `diagnostics/io.py`, `diagnostics/coverage.py` (density (a) over x, y, yaw with the relative 10th-percentile threshold per 2026-12-02 decision), A2's `a2_make_filter_masks.py` and `a2_submit.sh` as templates. New: `experiments/c3r_make_gap.py`, `experiments/c3r_eval_grid.py`, `experiments/plot_c3r.py`, `envs/robosuite_grid_eval.py`.
- Read: `planning/results/A2_results.md` (trainer settings, MuJoCo pin, epoch counts, CPU/GPU notes), 05_decisions.md entries 2026-12-02/03, C1 and C4 results for the density conventions.

## Steps
1. Spawn spec for Can: read the placement initializer ranges from robosuite's PickPlaceCan (x/y ranges in the source bin, z-rotation range); write `configs/can_spec.yaml` in the C1 format. Plot the 200 initial can poses over the spec (expect roughly uniform).
2. Planted gap: `gap_train` = demos whose initial can pose has y above the median (or x; pick the axis with the cleaner split, state it). Expect ~100 demos. `pool` = the other ~100 (held out, used by D1R). Save both as mask groups `c3r_gap_train`, `c3r_pool` plus id lists in `configs/subsets/`.
3. Train BC-RNN on `c3r_gap_train`, 2 seeds, A2 settings but fewer epochs if Can converges early (check A2's Can/Square curves; cap at the epoch where Square's all-300 run plateaued). Also train `c3r_full200` × 1 seed as the no-gap reference if compute allows.
4. Grid eval: 6×6 grid over the full (x, y) spec at yaw 0 plus the 4 corner cells at yaw ±45° (≈ 40 cells), 20 rollouts per cell. Implement `envs/robosuite_grid_eval.py` on robomimic's `EnvRobosuite`: reset, take the initial sim state, overwrite the can's free-joint qpos (position + quaternion from yaw), `reset_to`, roll out the policy with the trainer's standard rollout loop. Verify by rendering 3 cells once.
5. Density per cell from `c3r_gap_train` (C1 code, relative threshold). Analysis as in the old C3 brief: success per cell with Wilson CI, success per region (in-gap vs. out-of-gap), Spearman density vs. success across cells, calibrated threshold = density that best separates success < 50%.
6. Figures: x–y map coloured by success, same map by density, scatter density vs. success. One `plot_c3r.py`.

## Output
- `configs/can_spec.yaml`, `configs/subsets/c3r_gap_train.txt`, `configs/subsets/c3r_pool.txt`, `configs/grids/can_6x6.yaml`, `results/c3r_planted_gap.json/.png`, `planning/results/C3R_results.md`.
- Done when: both seeds evaluated on all cells, the overlay renders, and the write-up states whether density predicts the success drop and where the calibrated threshold sits relative to the relative-10th-percentile default.

## Not in scope
Teleop sim. Diffusion Policy. Selecting the D1R batch (D1R does, using this grid and pool).

## Report back
Success in-gap vs. out-of-gap for the gap policy (and for full200 if run), the density–success correlation, the calibrated threshold, the axis used for the gap, and seconds per training run so D1R can be budgeted.
