# C1 results — kNN coverage density on the sorting episodes

Date 2026-12-02, code in commit 59b4d43 on branch c1-knn-coverage (plus a small follow-up so the C1 script reads B1's grid format; results unchanged). Data: `C:/Users/ceti/Documents/05_data/teleop-sorting_v2/avatar` on the Windows machine, ACT v4 training split (`teleop-policy/data/splits_v4/train.txt`, success + partial): 160 episodes, 4 parcels each = 640 object spawns (85 bimanual, 22 DAgger). Full numbers in `results/c1_knn_coverage.json`, plot in `C1_knn_coverage.png` next to this file.

## Headline

Inside the feasible spec the existing spawns are indistinguishable from uniform. There is no coverage gap to find, except the bin exclusion ring, which random spawning never visits.

| Measure | Data | Uniform over feasible spec |
|---|---|---|
| median nearest-neighbour distance (x, y) | 16.3 mm | 15.8 mm |
| spread of spawns over the 5×5 cells (CV) | 0.57 | 0.59 |
| spawns inside bin exclusion zones | 0 | 0 by construction |

Grid (5×5 at yaw 0): 7 cells in the bin exclusion zones (16, 18, 20, 21, 22, 23, 24), 1 feasible cell flagged uncovered (17), the rest covered. 8.8% of 2000 feasible spec samples fall below the threshold, which is what a uniform dataset gives with a 10th-percentile threshold.

## Spawns per 5×5 cell (x rows from 0.45 to 0.78, y columns from -0.3 to 0.3)

| | y0 | y1 | y2 | y3 | y4 |
|---|---|---|---|---|---|
| x cell 0 | 35 | 36 | 34 | 37 | 36 |
| x cell 1 | 37 | 41 | 27 | 36 | 23 |
| x cell 2 | 27 | 31 | 38 | 27 | 36 |
| x cell 3 | 49 | 8 | 12 | 2 | 41 |
| x cell 4 | 14 | 0 | 0 | 0 | 13 |

The empty / thin cells at high x, centre y are the bin exclusion zones.

## Per grid cell

dens (a) = spawn density in (x, y, yaw), threshold 8.6; xy = spawn density in (x, y) only, threshold 23.8; dens (b) = gripper-relative state density with the EE at the home pose, max over arms, threshold 4.9.

| cell | x | y | dens (a) | xy | dens (b) | label |
|---|---|---|---|---|---|---|
| 0 | 0.483 | -0.240 | 10.3 | 24.9 | 7.9 | covered |
| 1 | 0.483 | -0.120 | 14.7 | 43.6 | 7.1 | covered |
| 2 | 0.483 | +0.000 | 10.5 | 49.5 | 7.7 | covered |
| 3 | 0.483 | +0.120 | 10.4 | 42.8 | 6.4 | covered |
| 4 | 0.483 | +0.240 | 15.7 | 26.3 | 6.8 | covered |
| 5 | 0.549 | -0.240 | 9.5 | 44.1 | 10.7 | covered |
| 6 | 0.549 | -0.120 | 11.8 | 42.3 | 7.0 | covered |
| 7 | 0.549 | +0.000 | 8.8 | 21.7 | 6.5 | covered |
| 8 | 0.549 | +0.120 | 11.1 | 30.8 | 8.0 | covered |
| 9 | 0.549 | +0.240 | 9.4 | 18.7 | 5.6 | covered |
| 10 | 0.615 | -0.240 | 8.6 | 21.1 | 12.9 | covered |
| 11 | 0.615 | -0.120 | 11.8 | 35.8 | 9.7 | covered |
| 12 | 0.615 | +0.000 | 9.3 | 42.1 | 7.0 | covered |
| 13 | 0.615 | +0.120 | 11.9 | 30.5 | 5.7 | covered |
| 14 | 0.615 | +0.240 | 11.9 | 28.2 | 5.3 | covered |
| 15 | 0.681 | -0.240 | 12.0 | 54.2 | 7.4 | covered |
| 16 | 0.681 | -0.120 | 8.0 | 11.0 | 5.1 | excluded |
| 17 | 0.681 | +0.000 | 8.3 | 16.6 | 5.4 | uncovered |
| 18 | 0.681 | +0.120 | 7.6 | 9.3 | 4.7 | excluded |
| 19 | 0.681 | +0.240 | 15.7 | 31.9 | 6.0 | covered |
| 20 | 0.747 | -0.240 | 6.0 | 12.7 | 3.4 | excluded |
| 21 | 0.747 | -0.120 | 3.6 | 4.3 | 4.8 | excluded |
| 22 | 0.747 | +0.000 | 3.5 | 4.1 | 12.4 | excluded |
| 23 | 0.747 | +0.120 | 3.8 | 4.3 | 4.3 | excluded |
| 24 | 0.747 | +0.240 | 8.4 | 13.7 | 5.7 | excluded |

## Findings

- The spawn pose is in the logs: `scene.csv` first row has obj*_x/y/z, obj*_spawn_yaw and scale for all 4 parcels (seed matches the HDF5). Nothing had to be reconstructed.
- Spawns are uniform over the feasible spec. Yaw is uniform too (folded at 90°: [63, 76, 90, 69, 89, 99, 78, 76] per 8 bins).
- The 10th-percentile threshold labels about 10% of feasible space "uncovered" by construction. Which cell gets the label is noise: cell 17 on the train split, cell 10 on all 208 episodes (k=10 gives the same as k=5). So the threshold needs C3's calibration against success; on this data it does not mark real gaps.
- The bin exclusion zones (circles of r = 0.20 m around the bins at (0.86, ±0.10)) are the only region without data. Cells 16, 18, 20, 24 there are physically placeable (the parcel clears the bin walls); cells 21, 22, 23 would put the parcel inside a bin.
- Density (b) at the home pose does not separate excluded from covered cells (cell 22 scores 12.4). Use (a) for spawn coverage; (b) is only useful along trajectories.

## Corrections made during C1

- The data is not what the brief said: 208 episodes (not ~120), bimanual (arm_left / arm_right `O_T_EE_world`), 4 parcels per scene, object poses only in `scene.csv` (aligned to the HDF5 by wall clock), no proprio/object datasets in the HDF5. Loader rewritten for the real schema (brief fixed).
- Spec additions in `configs/sorting_spec.yaml`: bin exclusion zones (from `sorting.yaml`, `min_bin_dist`) and `diagnostics.yaw_symmetry: 4` (parcel footprint is a 6×6 cm square).
- The C1 grid file is now B1's `config/grids/sorting_5x5.yaml` (same 25 points and order, with `in_spawn_support`).

## Next

- C3 / RQ2 needs a gap to test. Options for the planning chat: (a) evaluate ACT on the placeable exclusion-ring cells 16, 18, 20, 24 as the natural uncovered set, (b) plant a gap by retraining on a subset that drops one region.
- C2 (VAE density) can start; compare it against C1's (a) on the same grid.
