# A5 results — A1 quality features on the teleop sorting episodes vs. outcome labels

Date 2026-12-03, branch `a5-quality-teleop`, code in 0683bdf, results in d9a2ead (worktree `ddd-a5`, branched from main after the C4 merge). Ran on the Windows machine against `C:/Users/ceti/Documents/05_data/teleop-sorting_v2/avatar`, all 208 episodes. Full numbers in `results/a5_quality_teleop.json`, plot in `A5_quality_teleop.png` next to this file. There was no brief; the spec was the planner's message (A1's quality.py and 4-feature score, Spearman, AUC success-vs-fail, the same plots as A1).

## Headline

The A1 score does not transfer to the teleop outcome labels as they are, because the labels mostly record **how much of the task got done**, not how well it was done. Failures are aborted episodes (0–2 of 4 parcels sorted, median 20 s vs 35 s for successes), so every duration-type feature rates them as *better*: AUC success-vs-failure = 0.16 (n = 185 vs 13), i.e. inverted. On the two comparisons that are not about completion, the score points the right way, but with only 10 partials it is weak:

| Score | ρ vs outcome (s=0, p=1, f=2), n=208 | AUC success vs failure | AUC success vs partial | AUC success vs not-success |
|---|---|---|---|---|
| 4-feature (A1, as specified) | −0.15 (p 0.03) | 0.16 (p 3e-5) | 0.66 (p 0.09) | 0.37 (p 0.05) |
| all 7 features | −0.14 (p 0.04) | 0.13 (p 8e-6) | 0.73 (p 0.02) | 0.39 (p 0.08) |
| 4-feature, per sorted parcel | +0.20 (p 0.004), n=204 | 0.65 (p 0.13), n_f = 9 | 0.75 (p 0.008) | 0.70 (p 0.004) |

AUC > 0.5 means the score rates the non-success group as worse; p = two-sided Mann-Whitney.

## What the outcome labels mean (checked against the scene log)

Parcels correctly in their bin 0.5 s before the episode ends (the scene log's last row is the reset, so the true end has to be read just before it):

| outcome | 0 | 1 | 2 | 3 | 4 sorted |
|---|---|---|---|---|---|
| success (185) | | | | 3 | 182 |
| partial (10) | | | | 3 | 7 |
| failure (13) | 4 | 7 | 2 | | |

Failures stopped early. Partials are mostly complete (7 of 10 sorted all four); the label probably marks a drop, a regrasp or a wrong placement along the way, which the end state does not show. So success vs partial is the only clean quality comparison, and it has n = 10.

## Per feature (raw)

| feature | ρ vs outcome | AUC s-vs-f | AUC s-vs-p |
|---|---|---|---|
| duration | −0.16 | 0.19 | 0.59 |
| path length (both arms) | −0.26 | 0.01 | 0.63 |
| path ratio | −0.08 | 0.24 | 0.71 (p 0.03) |
| pauses | −0.17 | 0.20 | 0.57 |
| reversals | −0.15 | 0.17 | 0.64 |
| mean jerk | +0.15 | 0.69 (p 0.02) | 0.56 |
| gripper toggles | −0.30 | 0.03 | 0.62 |

Medians success / partial / failure: duration 35 / 43 / 20 s, path ratio 3.6 / 4.5 / 2.3, pauses 11 / 12 / 7, reversals 28 / 32 / 9. Partials look like A1's "worse" operators (slower, longer paths, more reversals); failures look "good" only because they are short. Jerk is the one raw feature that points the right way for failures (AUC 0.69), the opposite of Can-MH, where jerk carried no tier signal.

## Per-parcel variant: helpful but biased the other way

Dividing duration, path length, pauses, reversals and toggles by the number of correctly sorted parcels removes the completion bias but adds a new one. An aborted episode also contains the time spent on the parcels it never finished, so it looks slow per parcel almost by construction (duration per parcel alone: AUC 0.94). The per-parcel score's AUC vs failure (0.65, n_f = 9) is therefore not evidence for quality either. Its AUC vs partial (0.75, p 0.008) is the most trustworthy number here, because partials are mostly complete.

## Strata

- Mode (HDF5 attr): success-vs-partial AUC for the 4-feature score is 0.47 in mode 0 (3 partials) and 0.74 in mode 1 (7 partials). Mode is not single- vs bimanual: both arms move in 92 of 101 mode-0 episodes. Active-arm sets over all 208: both arms 189, left only 15, right only 4.
- Without DAgger episodes (n = 179): the score shows the same picture (AUC vs partial 0.65, vs failure 0.16).

## Adaptation to the teleop data (no change to A1 code)

A1's `episode_features` runs unchanged on each arm's engaged frames (state == 4). `multi_arm_features` (new, in quality.py) combines the arms: duration = longest engaged span, path length / pauses / reversals / toggles summed over arms that moved ≥ 0.3 m, path ratio and jerk averaged. The single-arm fields of the episode dict (arm_right only) would have missed the left arm in 15 episodes. Sorted parcels are counted from the scene log using a `task_progress` block in `configs/sorting_spec.yaml` (bins from the exclusions, radius 0.10 m, color→bin mapping from the HDF5 attr). There are no operator labels, so A1's learned leave-one-operator-out ranker does not apply.

## Implications

- For RQ1 (report): the teleop outcome labels are not a quality reference. They mix completion with quality, and the only quality-like contrast (success vs partial) has n = 10. Can-MH tiers stay the main RQ1 evidence; A5 is a transfer check that is *consistent* (partials score worse, AUC 0.66–0.75) but underpowered.
- The diagnostic should normalize by task progress when episodes can end early: either score only completed episodes, or report features per completed sub-task. The per-parcel variant does this crudely.
- If teleop quality labels matter for the report, the cheapest real reference would be Alex rating a sample of episodes, or using the logged drops/regrasps behind the "partial" label, if that is recorded anywhere.

## Open questions for the planning chat

1. What does "partial" mean in the recording tool (drop, regrasp, wrong bin, timeout)? With 7 of 10 partials fully sorted at the end, the label must come from something during the episode.
2. Is A5 enough as a negative/transfer result for RQ1, or is a small hand-rated set worth it?
