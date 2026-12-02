# C1 — kNN coverage density on existing sorting episodes

**Track:** C · **Depends on:** X1 (teleop HDF5 loader; do it inside this task if not done) · **Priority:** core

## Goal
`diagnostics/coverage.py` (cheap version): kNN density of the existing parcel-sorting episodes (208 episodes, 160 in the ACT v4 train split, 4 parcels each) over (a) initial object spawn pose and (b) gripper-relative object pose along trajectories, queried on a grid sampled from the task spec. Produces the first coverage maps; C3 later overlays policy success on them.

## Inputs
- Data (corrected 2026-12-02): episode folders in `C:/Users/ceti/Documents/05_data/teleop-sorting_v2/avatar` (Windows machine), each with `episode_policy.hdf5` (bimanual `observations/arm_{left,right}/O_T_EE_world`, gripper_width, state, timestamp_ns; no object poses) and `scene.csv` (all 4 parcel poses per row, explicit spawn columns). Split files in `teleop-policy/data/splits_v4/`.
- Task spec: `spawn:` block of `teleop-simulator/config/tasks/sorting.yaml` (x_range, y_range, yaw_range, scale_range). Copy the relevant part into `configs/sorting_spec.yaml` in this repo.
- Code: `diagnostics/io.py` (teleop HDF5 → common episode dict), `diagnostics/coverage.py`, `experiments/c1_knn_coverage.py`, `experiments/plot_c1.py`.
- Read: 01_context.md (coverage vs. sufficiency), 03_conventions.md.

## Steps
1. Loader for the teleop HDF5 into the common episode dict; `meta.spawn` = initial object pose from the episode meta (fallback: object pose at t=0).
2. Spec sampling: `sample_spec(configs/sorting_spec.yaml, n)` → candidate initial conditions; also a fixed 5×5 (x,y) grid at yaw=0 saved as `configs/grids/sorting_5x5.yaml` (same format B1 expects — coordinate with B1's brief).
3. Density (a): kNN distance (k=5) in (x, y, yaw) of initial spawn, normalized by spec ranges; density = 1/mean kNN distance. Evaluate on the grid and on 2000 spec samples.
4. Density (b): for each timestep, state = object pose in the end-effector frame (pos 3 + yaw) plus gripper state; build a pool of all states across episodes; for query states (same grid, with object at spawn and EE at home pose, plus along-trajectory queries), kNN density as above.
5. Plots: heatmap of density (a) over x–y at the spec extent with the training spawn points overlaid; histogram of density (b) along trajectories; a per-grid-cell table.
6. Threshold proposal: cell is "uncovered" if density below the 10th percentile of densities at the training spawns (document; C3 will calibrate against actual success).

## Output
- `results/c1_knn_coverage.json` (per-cell density, threshold, uncovered cells), `results/c1_knn_coverage.png`, `configs/sorting_spec.yaml`, `configs/grids/sorting_5x5.yaml`.
- Done when: script runs from CLI with HDF5 dir + spec yaml as args; heatmap shows the spawn distribution sensibly; JSON lists the uncovered cells.

## Not in scope
VAE (C2). Running any policy (C3). Collecting data.

## Report back
How the existing 120 spawns are distributed over the spec (concentrated or spread?), which cells are uncovered, and whether the meta actually contains the spawn pose or it had to be reconstructed.
