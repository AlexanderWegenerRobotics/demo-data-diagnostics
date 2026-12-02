# A1 — Quality features and ranking vs. RoboMimic-MH operator tiers

**Track:** A · **Depends on:** X1 (robomimic loader; do X1 inside this task if not done) · **Priority:** core

## Goal
`diagnostics/quality.py` computes per-episode features from the trajectory alone and a simple ranker; on Can-MH the ranking is compared to the operator skill tiers. First RQ1 number. No policy training.

## Inputs
- Data: RoboMimic Can-MH low-dim HDF5 (`robomimic` download script: `python -m robomimic.scripts.download_datasets --tasks can --dataset_types mh --hdf5_types low_dim`). Operator/tier info is in the HDF5 `mask/` groups (`better`, `okay`, `worse`, and per-operator masks) — verify names on the file.
- Code: `diagnostics/io.py` (loader → common episode dict, see 03_conventions.md), `diagnostics/quality.py`, `experiments/a1_quality_vs_tiers.py`, `experiments/plot_a1.py`.
- Read: 01_context.md (RQ1), 03_conventions.md.

## Steps
1. Loader: robomimic HDF5 → common episode dict; `ee_pos` from `robot0_eef_pos`, `ee_quat` from `robot0_eef_quat`, `gripper` from `robot0_gripper_qpos`, `obj_pos` from `object` obs dims 7:10, `obj_quat` 10:14 (verified on v1.5 Can-MH; dims 0:7 are a relative pose, not the can position — corrected 2026-12-01), `meta.tier` and `meta.operator` from masks.
2. Features per episode: duration (steps×dt), path length of `ee_pos`, path-length ratio = path length / ‖ee_pos[0] − ee_pos at first grasp‖ + ‖grasp → final‖ (or simpler: path length / straight-line start-to-end), number of pauses (speed < threshold for > k steps), number of velocity reversals (sign changes of velocity projected on the dominant motion direction), mean jerk, gripper toggles.
3. Ranker: start with a single score = z-scored mean of features (sign so that higher = worse); then a logistic regression on tier labels with leave-one-operator-out CV as the learned version. Report both.
4. Metrics: Spearman between score and tier (better=0, okay=1, worse=2), with n and p; per-feature Spearman; AUC for better-vs-worse. Confusion-style table of tier vs. score tercile.
5. Plot: feature distributions per tier (strip or box plot, one panel per feature), and score vs. tier.

## Output
- `results/a1_quality_vs_tiers.json`, `results/a1_quality_vs_tiers.png`
- Done when: script runs from CLI with the HDF5 path as argument, JSON has `metrics.spearman_score_vs_tier` with n and p, plot renders, loader round-trips 300 episodes without NaNs.

## Not in scope
Training any policy; CUPID; other tasks (A4 does that). Do not touch the teleop repos.

## Report back
Spearman value, which features carry it, anything surprising about the tiers (e.g. "worse" operators are only slower, not more jerky).
