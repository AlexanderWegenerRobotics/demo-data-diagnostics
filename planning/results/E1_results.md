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

## Update 2026-12-04 evening (branch e1-report)
- RQ2 planted-gap subsection written from results/c3r_planted_gap.json (read from origin/c3r-planted-gap 9c46053, not yet on main): table (gap 0.51 vs 0.93, control 0.97 vs 0.93, Wilson CIs), per-column decay 0.77/0.49/0.25 vs density 8.2/3.7/2.3 (computed from per_item), Spearman 0.87 vs 0.18, threshold calibration (default 10.47 flags all 18 gap cells + 1 covered, misses none of 9 failing cells; calibrated 3.95 = 0.38x, BA 0.96, in-sample; D1R base as out-of-sample check, placeholder). Figure c3r_planted_gap_gap_train.png. Setup paragraph filled (2 policies x 2 seeds, 20 rollouts/cell).
- C2 filled in method and RQ4 from results/c2_vae_density*.json (origin/main): VAE AUC 0.65/0.57 vs kNN 0.71/0.89, beats all 20 controls; beta 0.1 no better on bias, reproduces grasp-densest-open-phase.
- Abstract and contributions rewritten with actual findings.
- Compiles to 8 pages. Remaining placeholders: D1R (abstract sentence, contribution bullet, RQ3, threshold-ratio check), sufficiency method detail, A5b, conclusion.
- Merge note: e1-report cites results/c3r_planted_gap.json and C2 JSONs that are not on this branch; they arrive with Alex's merge of c3r-planted-gap and origin/main.

## Update 2026-12-04 night (branch e1-report, after the final-guidelines planning update)
- Tasks (1)-(3) of the planning message were already done in 020e98d (C3R subsection + figure, abstract/contributions, C2 paragraph with lower-sensitivity wording and the input-representation explanation); checked against main, unchanged.
- (4) Rubric alignment: Method rewritten with equations (feature definitions incl. grasp-point path-ratio reference and projected-velocity reversals, z-scored log1p score, kNN density as inverse MEAN distance to k neighbours with wrapped yaw, relative p10 threshold, VAE objective, greedy lowest-density selection + stratified random); one paragraph naming the learning components and stating the project is not a reproduction of an existing repo (code link in a footnote). New setup overview table (table*, one row per experiment: data, split, policy, seeds, evaluation, metric). New Future Work section (yaw-aware latent input, tolerance-weighted density + ensemble sufficiency signal, diffusion policies, hardware, humanoid/loco-manipulation spec); the humanoid paragraph moved there from Limitations.
- Fixes from decisions: best-checkpoint anomaly now carries the alternative reading (decision 115); D1R text and placeholders updated to the new design (base 60, pool 140, budget 30, stratified random).
- Correction: the earlier draft described the density as inverse distance to the k-th neighbour; the code uses the inverse mean distance over k neighbours (coverage.knn_density). Fixed.
- 10 pages now; D1R and conclusion will add ~0.5 page. Remaining placeholders: D1R (abstract sentence, contribution bullet, RQ3, threshold-ratio check), A5b, conclusion.
