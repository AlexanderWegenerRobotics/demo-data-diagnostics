# 04 — Task board

Status values: todo · in-progress (chat name/date) · blocked (why) · done (date, result file) · cut.
Implementation chats edit only their own row's status and the "result" column.

| ID | Track | Task | Depends on | Status | Result |
|---|---|---|---|---|---|
| A1 | A | quality.py features + Spearman vs. Can-MH operator tiers | — | done (2026-12-01, results/a1_quality_vs_tiers.json) | score (4 features: duration, path ratio, pauses, reversals) ρ=0.73 (n=300, p=1e-50), AUC better-vs-worse 0.98; all-7 score ρ=0.64, AUC 0.92; learned LOOO ρ=0.13. Carried by duration (0.72), path ratio (0.65), pauses (0.56), reversals (0.54); jerk and gripper toggles ≈0. Data: data/can_mh_low_dim_v15.hdf5 |
| A2 | A | SCC batch on Square-MH: filtering {all, score-top200, score-bottom200, random200, tier-oracle200} × 3 seeds + scaling curve {10,25,50,100}% × 2 seeds; A1 features on Square-MH | A1 | todo (brief ready: briefs/A2_filtering_square.md) | |
| A3 | A | CUPID influence on Can-MH (optional) | A2 queued | todo | |
| A4 | A | A1 on Lift-MH (Square-MH covered by A2) (optional, RQ4) | A1 | todo | |
| A5 | A | A1 quality features (4-feature score) on the 208 teleop sorting episodes vs. success/partial/failure labels | A1 | done (2026-12-03, branch a5-quality-teleop, d9a2ead; no brief, spec from planner message) | results/A5_results.md; results/a5_quality_teleop.json/.png. Labels mostly encode completion: AUC success-vs-failure 0.16 (inverted, failures are aborted); success-vs-partial 0.66 (4-feature), 0.75 per sorted parcel (n_partial = 10) |
| B1 | B | Grid spawn mode in episode_config_server.py | — | done (2026-12-02): sim check on Mac, 2×2 grid × repeat 2 → 8 episodes in order, grid_index/repeat_index in arm_left_meta.csv, spawn xy error 0.0 mm, parked parcels stable on floor | teleop-simulator branch b1-grid-spawn-mode (ee4aabf): scripts/episode_config_server.py (grid mode), scripts/make_grid.py, scripts/check_grid_episodes.py, config/grids/sorting_5x5.yaml; merged locally into dev-wip on the Windows machine; report: planning/results/B1_results.md |
| B2 | B | Batch eval script: pose list → sim+orchestrator+ACT → results JSON | B1 sim check | done (2026-12-03): harness verified (32 eps, resume, early stops, 54 s/episode at T=51 s). Current sim: ACT v3/v4 sort 0 %. Sept sim + Sept orchestrator (03_experimental clones): policy runs but sorts 1/32 parcels at T=51 s, 2/32 at 90 s → too weak for C3; planning to decide (teleop policy vs robosuite) (B2_results.md, Open for planning) | planning/results/B2_results.md; results/b2_dryrun_sept.json, b2_dryrun.json, b2_check90*.json, b2_time_limit.json (ddd branch b2-batch-eval); envs/teleop_eval.py, envs/parse_episodes.py; teleop-simulator + teleop-orchestrator branch b2-batch-eval |
| B3 | B | Perturbation message (release / wrench at step t) (later) | B2 | todo | |
| C1 | C | kNN density on existing sorting episodes (spawn pose + gripper-relative obj pose) | io.py loader for teleop HDF5 | done (2026-12-02) | planning/results/C1_results.md; results/c1_knn_coverage.json, .png (branch c1-knn-coverage) |
| C2 | C | VAE latent density: along trajectories (phase-resolved) and on the C3 grid; compare to kNN (C4) and to C3 success | C1, C4 | todo | |
| C4 | C | No-teleop RQ2 checks: (i) planted-bias detection by subsetting existing episodes, (ii) trajectory-state density per task phase vs. ACT per-phase error from teleop-policy eval_by_phase | C1 | done (2026-12-02, branch c4-phase-density; (i) rerun on relpos_v3 2026-12-03, 5a0f537) | results/C4_results.md; results/c4_phase_density.json/.png, c4_planted_bias.json/.png; configs/subsets/ |
| C3 | C | ACT checkpoint on extended grid (in-spec + bin ring + out-of-spec); success vs. density (RQ2 figure) | B2, C1 | todo (brief ready: briefs/C3_grid_eval.md) | |
| D1 | D | State-targeted collection: policy drives from grid cell, operator takes over at low-density phase (coverage-gated DAgger), 50 episodes; fallback = 50 demos with probe in ring/out-of-spec cells. Control = 50 random in-spec demos | C3, C4 | todo (pending Alex confirm; brief after C3/C4) | |
| D2 | D | Retrain ACT on both, 2 seeds | D1 | todo | |
| D3 | D | Re-evaluate on grid (RQ3 figure) | D2 | todo | |
| D4 | D | Proxy ensemble / GP surrogate as third strategy (optional) | D3 | todo | |
| E1 | E | Report skeleton in Overleaf | — | todo | |
| E2 | E | Slides skeleton + video storyboard | — | todo | |
| E3 | E | README with plots | first result | todo | |
| X1 | — | io.py: loaders for robomimic HDF5 and teleop HDF5 → common episode dict | — | done (2026-12-02): teleop half rewritten in C1 for the real schema (episode_policy.hdf5 + scene.csv, verified on 208 episodes); robomimic half done in A1 (verified on Can-MH, 300 eps, no NaN) | diagnostics/io.py |

Open items for Alex: confirm deadlines; set up worktrees for A2, B2, C4 (and C3 when B2 is done); confirm the D-track change (state-targeted DAgger collection). ACT checkpoint for B2/C3: `teleop-policy/checkpoints/act_sorting_relpos_v3/best.pt` (Windows machine).

Data paths (resolved 2026-12-02 by C1): sorting episodes `C:/Users/ceti/Documents/05_data/teleop-sorting_v2/avatar` on the Windows machine (213 folders, 208 with episode_policy.hdf5, ~125 GB incl. images); ACT v4 split in `teleop-policy/data/splits_v4/` (train 160, val 35). FMB path still open.
