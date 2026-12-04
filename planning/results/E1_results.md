# E1 results — report skeleton and first drafted sections

Date 2026-12-03. Files: `report/main.tex`, `report/refs.bib`, `report/figures/` (results PNGs copied as-is + `pipeline.png/.svg`, draw.io style), `report/EC518_report_overleaf.zip` (upload this to Overleaf as a new project). Untracked in the main working tree; to commit: `git switch -c e1-report` then add `report/` (untracked files move with the switch).

## State
- Compiles locally with IEEEtran (V1.8 class, `ieeetr` bst as stand-in): 6 pages with placeholders. Every section present.
- Drafted with numbers: abstract, intro (contributions as findings), related work, method (quality, coverage, sufficiency, coverage-vs-sufficiency), setup (RoboMimic/robosuite, Can-PH planted-gap design from C3R decisions, teleop data), RQ1 complete (A1, A2 table + figures, Square out-of-sample, A5 "labels ≠ quality"), RQ2 offline (C1 uniformity, C4 bias + phase result), RQ4 partial, limitations.
- Placeholders (search `\placeholder`): C3R and D1R text + figures, A2 200-rollout re-eval, A5b, C2 VAE, C4 figure and details, humanoid paragraph, conclusion.

## Gaps found
- C4, A5 and B2 result files/JSONs are not on the Mac (branches c4-phase-density, b2-batch-eval on origin have no results commits; worktrees ddd-b2/ddd-c4 contain only A1/C1 files). The C4 and A5 numbers in the report come from the task board / decisions log and carry `% TODO verify` comments. Push them from the Windows machine.
- C4 (ii) was briefed as recall/false-alarm; the task board reports AUCs (yaw 0.89 vs random 0.44, x 0.71). Report uses the AUCs; subset sizes and recall/false-alarm still needed.
- A2 numbers taken from origin/a2-filtering-square (d34c243, JSON git 59a1fe2); merge it before C3R as planned.
- Proposal .tex was not attached; title, abstract framing and the 11 references were taken from the proposal text in the planning chat (plus robosuite).

## Update 2026-12-04 (branch e1-report)
- All `TODO verify` comments resolved against results/*.json on main (a2_reeval_square, a5_quality_teleop, c4_planted_bias, c4_phase_density); C1 uncovered fraction corrected to 8.85% (JSON 0.0885).
- A2 table and figure switched to the 200-rollout re-evaluation: last checkpoint primary, best checkpoint second column; text explains the max-over-40 selection bias (all: 0.55 training-time best → 0.43 re-evaluated) and gives paired-bootstrap CIs. Note: on the best checkpoint score-worst beats score-best by 0.08 (CI excludes 0); reported and attributed to checkpoint selection since it vanishes on the last checkpoint.
- C4: both figures added (c4_planted_bias, c4_phase_density), subset sizes, recall/false-alarm vs. 20 size-matched random subsets, own- vs. full-set threshold; phase result with the eval_by_phase phase definition, relpos_v3 numbers, n=243 Spearman.
- A5 paragraph rewritten from the JSON (185/10/13 outcomes, AUC 0.16 vs failure, 0.66 / per-parcel 0.75 vs partial).
- Humanoid/loco-manipulation paragraph written in limitations.
- Compiles to 7 pages. Remaining placeholders: C3R, D1R, C2, A5b, conclusion, and the abstract/contribution sentences for C3R/D1R.
