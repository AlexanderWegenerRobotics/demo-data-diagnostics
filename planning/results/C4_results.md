# C4 results — phase-resolved state density vs. ACT error, and planted-bias detection

Date 2026-12-02, branch `c4-phase-density`, code in 2c361ff, results in c42363f (worktree `ddd-c4`). Ran on the Windows machine against `C:/Users/ceti/Documents/05_data/teleop-sorting_v2/avatar`. Full numbers in `results/c4_phase_density.json` and `results/c4_planted_bias.json`. The plots are next to this file (`C4_phase_density.png`, `C4_planted_bias.png`).

## Headline

- **(i)** (rerun 2026-12-03 on relpos_v3, see the section below) The grasp phase is **not** the density minimum, and ACT's open-loop error does not peak there. During the approach, density rises toward the grasp and short-horizon error falls toward it. Across (episode, arm, phase) groups, density and the 0.5 s error are clearly anti-correlated (relpos_v3: ρ = −0.50, n = 243; September checkpoint: −0.60, n = 114). That link disappears once the error is measured relative to how much the arm moves (ρ = 0.02). The hypothesis as stated does not hold on this data.
- **(ii)** The detector finds a planted bias, as long as the threshold is computed on the dataset being diagnosed. For the yaw-half subset it catches 44% of the removed region with 2% false alarms (AUC 0.89; a random subset of the same size gives AUC 0.44). For the low-x subset it catches 23% with 4% false alarms (AUC 0.71 vs 0.53). The x bias is weak by construction: with 4 parcels per episode, the subset still has 38% of its spawns in the "removed" half. C1's fixed threshold flags everywhere once the data is halved.

## Mismatch with the brief: what "phase" means in eval_by_phase

`scripts/eval_by_phase.py` has no reach/grasp/transport/place phases. It keeps only **gripper-open** frames (commanded width > 0.04) and buckets them by the xy distance from the EE to the nearest on-table parcel: `<5 cm`, `5–15 cm`, `>15 cm`. The CSV therefore has no error at all for holding, transport or place. I reused that definition exactly; the thresholds are in a `phases:` block of `configs/sorting_spec.yaml`. Every frame also gets `closed` (gripper closed) or `no parcel` (open, nothing left on the table). My labeller reproduces the CSV's `dist` to 5e-8 m on all 9703 rows. eval_by_phase samples the scene log at the first row at or after each frame, not the nearest row; with nearest-row sampling the distance differed by up to 17.5 cm around grasps.

## Mismatch with the brief: which model the CSV belongs to

`eval_by_phase_val.csv` is dated 2026-09-25. It covers the 16 episodes of `data/splits/val`, the original 63/16 split. So it comes from an older checkpoint, not `act_sorting_relpos_v3` (09-27) and not the v4 split. The main density pool is that model's training set (`data/splits/train`, 63 episodes, success+partial). v4-train (160 episodes) is a second pool and gives the same picture. None of the 16 val episodes is in either pool. Error = open-loop position error of the raw ACT chunk against the logged action, at 0, 10 and 39 steps (now, 0.5 s, 2 s), with no temporal ensembling. "hold" = the error of simply staying at the measured pose.

## (i) Rerun on act_sorting_relpos_v3 (2026-12-03, commit 5a0f537) — current numbers

Alex regenerated `eval_by_phase_val.csv` with `checkpoints/act_sorting_relpos_v3/best.pt`: 35 val episodes, 19948 rows, all matched. relpos_v3 was trained on **splits_v3** (`act_sorting_relpos_v3.yaml` → `dataset_relpos_v3.yaml` → `data/splits_v3`, 138 episodes), not v4. v3 val = v4 val (same 35 episodes), and v3 train ⊂ v4 train. Pool = splits_v3/train; v4 as second pool (it gives the same numbers to two decimals). Code unchanged. The September numbers below are kept for reference and live in git history (c42363f).

| phase (active arm) | density full9 | density rel5 | ACT @0.5 s (mm) | hold @0.5 s (mm) | ACT @2 s (mm) | rows |
|---|---|---|---|---|---|---|
| >15 cm | **1.75** | 3.59 | **40.9** | 83.2 | **77.6** | 4169 |
| 5–15 cm | 1.84 | 4.99 | 31.1 | 49.3 | 57.9 | 2362 |
| <5 cm (grasp) | 2.41 | 10.09 | 21.3 | 37.9 | 76.2 | 2410 |
| closed | 3.62 | 46.7 | – | – | – | 0 |
| no parcel | 1.70 | 4.39 | 40.5 | 68.7 | 50.8 | 301 |

Active arm: 52% of val frames, 9242 of 19948 rows. Spearman, density (full9) vs. error, (episode, arm, phase) medians, n = 243: @0.5 s ρ = −0.50 (p 6e-17), @2 s ρ = +0.08 (p 0.2), excess over hold ρ = +0.02 (p 0.7). rel5: −0.57 / +0.02 / +0.01. Within-phase rows @0.5 s: −0.30 (<5 cm), −0.32 (5–15), −0.18 (>15).

Same conclusions as with the old checkpoint. Among open phases the grasp has the highest density and the lowest 0.5 s error. The reach has the lowest density and the highest 0.5 s error. At 2 s, reach and grasp are about equal (78 vs 76 mm). The raw density–error link is speed: against the hold baseline it is gone. relpos_v3 is better at the grasp than the September checkpoint (21 vs 27 mm @0.5 s), but that is still ~3× the ~7 mm clearance per side. With all rows (idle arm included), 5–15 cm is the lowest-density open phase (1.84 vs >15 cm 2.28, because the parked arm is dense at home), and the grasp still is not the minimum.

## (i) Phase density vs. error (September checkpoint, superseded)

State per arm and timestep: EE position (3), finger yaw (period π), gripper width, and the nearest parcel's position (3) and yaw (period π/2) in the EE frame. Each dimension is scaled by the pool's IQR/1.349; for angles, by period/√12. Density is kNN with k = 10 against a pool of 20k training frames per arm. Val queries run against the pool. The training-pool curve is leave-one-episode-out. C1's 5-D gripper-relative state (`rel5`) is reported alongside.

**Confound found: the idle arm.** In single-arm episodes the other arm sits at home, more than 15 cm from every parcel, gripper open. That arm fills the `>15 cm` bucket with near-zero errors (hold error at 0.5 s: 1.3 mm). So I report active-arm frames: the EE moves at least 1 cm within the next 39 frames. That keeps 51% of val frames and 4551 of the 9703 CSV rows.

| phase (active arm) | density full9 | density rel5 | ACT @0.5 s (mm) | hold @0.5 s (mm) | ACT @2 s (mm) | rows |
|---|---|---|---|---|---|---|
| >15 cm | **1.44** | 2.91 | **47.0** | 77.4 | **92.3** | 1989 |
| 5–15 cm | 1.65 | 4.44 | 35.8 | 45.3 | 75.9 | 1314 |
| <5 cm (grasp) | 2.07 | 8.33 | 27.5 | 38.4 | 83.7 | 1089 |
| closed (hold/transport/place) | 3.22 | 40.0 | – | – | – | 0 |
| no parcel | 1.35 | 3.74 | 42.8 | 70.6 | 53.8 | 159 |

- Density is highest while carrying (closed), as the brief expected. Among open frames it is lowest early in the reach and **highest at the grasp**, in both state representations. The gripper-relative state (rel5) makes grasps look the most alike: the parcel always sits between the fingers. The hypothesis "grasps are spread over all spawn poses, so grasp density is low" only holds for a world-frame state, and even there the reach is sparser.
- With all rows (idle arm included) the conclusion is the same: grasp density 2.07, 5–15 cm 1.66, >15 cm 1.58; the overall minimum is `no parcel`.
- Error at 0.5 s peaks in the reach (>15 cm, active arm). With all rows it peaks at 5–15 cm (35.7 mm). The 2 s error peaks at the grasp only when all rows are used (83.8 mm), because the idle arm pulls the >15 cm median down.
- Spearman, active arm, density (full9) vs. error:

| unit | n | @0.5 s | @2 s | excess over hold @0.5 s |
|---|---|---|---|---|
| (episode, arm, phase) medians | 114 | −0.60 (p 1e-12) | −0.08 (p 0.4) | −0.03 (p 0.8) |
| rows | 4551 | −0.26 | +0.04 | +0.03 |
| within <5 cm / 5–15 / >15 cm, rows | 1089 / 1314 / 1989 | −0.12 / −0.28 / −0.22 | +0.06 / +0.04 / +0.01 | – |

  The v4 pool gives ρ = −0.56 (n = 114) and the rel5 state ρ = −0.58. A Spearman over the 4 phase medians alone (n = 4) is in the JSON but means nothing.
- Interpretation: low-density frames are fast-motion frames (reach and return). There both the ACT error and the do-nothing error are large, so the raw density–error link is mostly speed. Relative to motion, ACT is better than holding in every open phase (median excess −9 to −15 mm). The grasp problem Alex saw is more likely about tolerance than coverage: 27 mm of error at 0.5 s against ~7 mm of clearance per side is a failure at the grasp, while the same error in free space is harmless. This is an argument for weighting density by phase tolerance, not for a density dip.
- The plot over normalized episode time is noisy because 4 parcels and two arms interleave the phases (see the stacked phase-share panel). The per-phase bars carry the result.

## (ii) Planted bias

Full set = 195 episodes (success + partial out of 208), 780 parcel spawns. Density (a) from C1 (x, y, yaw/period, k = 5). Queries: the 2000 spec samples (seed 0) and the 5×5 grid at yaw 0°, 22.5° and 67.5°; the yaw-0 grid alone lies entirely in the kept yaw half, so the yaw test needs the other two. "own" threshold = 10th percentile of the subset's own leave-one-out spawn densities. Random control = 20 size-matched random episode subsets.

| subset | episodes | spawn share in removed region (full → subset) | recall / false alarm, spec samples | random control | AUC (low density = removed) | grid recall / false alarm |
|---|---|---|---|---|---|---|
| `bias_x_low` (episode mean x < 0.576) | 97 | 48% → 38% | 0.23 / 0.04 | 0.11 / 0.08 | 0.71 (random 0.53) | 0.08 / 0.00 (random 0.11 / 0.04) |
| `bias_yaw_half` (≥3 of 4 parcels at folded yaw < 45°) | 60 | 52% → 20% | 0.44 / 0.02 | 0.09 / 0.11 | 0.89 (random 0.44) | 0.56 / 0.00 (random 0.09 / 0.07) |

- x bias: flags concentrate in the top x quartile (43% flagged vs 4–7% in Q1–Q3). The flagged grid cell is 17 (x 0.681, between the bins), at yaw 22.5° and 67.5°. Half-space recall is low because the selection on episode mean x barely removes data from the lower part of the removed half.
- yaw bias: 39% and 49% flagged in the two removed yaw quarters vs 3% and 2% in the kept ones. At yaw 67.5°, 10 of 18 feasible grid cells are flagged; at 22.5°, none.
- With C1's fixed threshold (8.61) or the full-set threshold (9.40), the subsets flag 21–59% of the kept region too (random subsets: 32–83%). A threshold copied from another dataset is useless; it has to come from the data being diagnosed.
- For C2: subsets in `configs/subsets/bias_x_low.txt` / `bias_yaw_half.txt`. Exact grid queries (xy, feasible flags, the three yaws) and the 2000 spec samples are under `queries` in `results/c4_planted_bias.json`. Per-cell densities (full and subset) are in `per_item`.

## Code changes

- `diagnostics/coverage.py`: `trajectory_states`, `finger_yaw`, `robust_scale`, `phase_config`, `phase_labels` (task thresholds come from the spec's `phases:` block).
- `diagnostics/io.py`: the episode dict also carries `t_ns` and the raw scene log (`objects.scene_t_ns/scene_pos/scene_quat`); there is an optional pickle cache (`load_teleop_cached`, `cache_dir=` in `load_teleop_dir`). The cache was needed because the session shell cannot keep background jobs alive past 3 minutes; with it, all 208 episodes load in about 20 s.
- `experiments/c4_phase_density.py`, `c4_planted_bias.py`, `plot_c4.py`. The commands are in each JSON's `config.command`; add `--cache-dir <dir>` to cache.

## Open questions for the planning chat

1. DONE 2026-12-03 (see the rerun section). Was: the CSV belongs to an older checkpoint. To check (i) on the model under evaluation, rerun on the Windows GPU, then rerun C4 with `--pool-split .../splits_v4/train.txt`:
   `python scripts/eval_by_phase.py checkpoints/act_sorting_relpos_v3/best.pt val 2`
   Check first that the config stored in the checkpoint points `splits` at `data/splits_v4`. The script writes `eval_by_phase_val.csv` and overwrites the old one, so copy that first.
2. eval_by_phase gives no error for closed frames (holding/transport/place). If the D track gates DAgger on "low-density phase", this data says the gate should sit on the reach, not the grasp. Or density should be combined with a phase tolerance. That is a planning decision.
3. The idle-arm frames should be excluded by default in any trajectory-density use (C2, D1). I kept them in the main JSON numbers and report the active-arm cut separately.
