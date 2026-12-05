# 04 — Task board

Status values: todo · in-progress (chat name/date) · blocked (why) · done (date, result file) · cut.
Implementation chats edit only their own row's status and the "result" column.

| ID | Track | Task | Depends on | Status | Result |
|---|---|---|---|---|---|
| A1 | A | quality.py features + Spearman vs. Can-MH operator tiers | — | done (2026-12-01, results/a1_quality_vs_tiers.json) | score (4 features: duration, path ratio, pauses, reversals) ρ=0.73 (n=300, p=1e-50), AUC better-vs-worse 0.98; all-7 score ρ=0.64, AUC 0.92; learned LOOO ρ=0.13. Carried by duration (0.72), path ratio (0.65), pauses (0.56), reversals (0.54); jerk and gripper toggles ≈0. Data: data/can_mh_low_dim_v15.hdf5 |
| A2 | A | SCC batch on Square-MH: filtering + scaling | A1 | done (2026-12-04 incl. 200-rollout re-eval, results/A2_results.md) | re-eval best: all 0.43, top200 0.41, bottom200 0.49, random 0.44, oracle 0.42 (all within noise); scaling last 0.03/0.11/0.27/0.36 |
| A3 | A | CUPID influence on Can-MH | — | cut (2026-12-03) | |
| A4 | A | A1 on Lift-MH (Square covered by A2) | A1 | optional | |
| B1 | B | Grid spawn mode in episode_config_server.py | — | done (2026-12-02): sim check on Mac, 2×2 grid × repeat 2 → 8 episodes in order, grid_index/repeat_index in arm_left_meta.csv, spawn xy error 0.0 mm, parked parcels stable on floor | teleop-simulator branch b1-grid-spawn-mode (ee4aabf): scripts/episode_config_server.py (grid mode), scripts/make_grid.py, scripts/check_grid_episodes.py, config/grids/sorting_5x5.yaml; merged locally into dev-wip on the Windows machine; report: planning/results/B1_results.md |
| B2 | B | Batch eval harness for the teleop sim | B1 | done (2026-12-03, results/B2_results.md). Current sim: ACT 0/64. September clone (sim da79532, orchestrator 47dcf16): policy runs but sorts 1–2 of 32 parcels, 0/8 probes → cannot show a coverage effect | envs/teleop_eval.py, parse_episodes.py; 54 s/episode (5.2 h on Sept orchestrator without early stops) |
| B3 | B | Perturbation message | B2 | cut (2026-12-03) | |
| C1 | C | kNN density on existing sorting episodes (spawn pose + gripper-relative obj pose) | io.py loader for teleop HDF5 | done (2026-12-02) | planning/results/C1_results.md; results/c1_knn_coverage.json, .png (branch c1-knn-coverage) |
<<<<<<< HEAD
| C2 | C | VAE latent density on C4's subsets/queries; recall/false-alarm vs. kNN; idle frames excluded | C4 | done (2026-12-04, branch c2-vae-density, 3ce57ed; trained by Alex in robotics env, 43 VAEs, 195 s) | results/C2_results.md. AUC x bias VAE 0.65 vs kNN 0.71, yaw bias VAE 0.57 vs kNN 0.89 (VAE beats all 20 random controls on both); phase: VAE flat at β=1, matches kNN's conclusion at β≤0.1 (Spearman 0.9, n=5); β sweep does not improve bias detection |
=======
| C2 | C | VAE latent density vs. kNN on C4's subsets/queries | C4 | done (2026-12-04 incl. β sweep, results/C2_results.md) | detects both biases above all random controls, lower sensitivity than kNN (yaw: input representation); phase conclusion reproduced at β≤0.1 |
>>>>>>> e1-report
| C4 | C | No-teleop RQ2 checks: (i) planted-bias detection by subsetting existing episodes, (ii) trajectory-state density per task phase vs. ACT per-phase error from teleop-policy eval_by_phase | C1 | done (2026-12-02, results/C4_results.md); (i) rerun pending relpos_v3 eval_by_phase | bias detection: yaw AUC 0.89 (random 0.44), x AUC 0.71; grasp is NOT the density minimum and ACT error does NOT peak there (precision, not coverage) |
| C3 | C | Teleop-sim boundary grid (original) | — | cut (2026-12-03): no usable checkpoint exists; replaced by C3R | |
| C3R | C | Planted gap in robosuite Can-PH (RQ2) | A2 setup | done (2026-12-04, results/C3R_results.md) | ρ=0.87 density vs success; gap 0.51 vs covered 0.93; control ρ=0.18; threshold best at 0.4× default |
| D1R | D | Pool-based targeted vs. stratified-random selection in Can-PH, 6 runs | C3R | done (2026-12-05, results/D1R_results.md) | gap success base 0.47 → targeted 0.90 / random 0.86; overall 0.65 → 0.89 / 0.85 (2 seeds; targeted std 0.004 vs random 0.054). Targeted picks 28/30 in gap. C3R 0.38× threshold ratio does not transfer (0.82× here); relative p10 kept as default |
| D2 | D | (merged into D1) | — | cut | |
| D3 | D | (merged into D1) | — | cut | |
| D4 | D | Proxy ensemble as second selection strategy | D1R | cut (2026-12-04) | |
| D5 | D | Grasp-phase DAgger (teleop) | — | cut (2026-12-03, sim drift) | |
| A5 | A | Quality score on 208 teleop sorting episodes vs. outcome labels | A1, C1 | done (2026-12-03, results/A5_results.md) | labels = completion; success-vs-partial AUC 0.66/0.75, n=10 |
| A5b | A | Alex hand-rates ~40 teleop episodes blind (3-point), Spearman vs. 4-feature score (optional, ~40 min) | A5 | todo (Alex) | |
| E1 | E | Report skeleton in Overleaf + RQ1/RQ2-offline sections drafted from results | A2 final | in-progress (E1 chat, 2026-12-04): RQ1 and RQ2-offline complete with numbers from results/*.json (A2 re-eval, A5, C4); compiles (7 pp); Overleaf upload by Alex pending | planning/results/E1_results.md; report/ on branch e1-report; C3R/D1R/C2/A5b/conclusion placeholders remain |
| E2 | E | Slides for 5-min slot (6 slides, overview slide explicit, speaker notes, rehearsed) | C3R, D1R numbers | in-progress (E2 chat): 10-slide draft exists → recut to 6; D1R numbers TBD | deck link in E2_slides.md |
| E3 | E | README as portfolio page: C3R overlay first, one paragraph, how to run | C3R | done (2026-12-04, branch d1r-pool-selection f5ae1a8) | README.md: C3R overlay (figures/c3r_overlay.png) first, results table, setup, one command `experiments/diagnose.py` (quality flags + coverage map, no simulator), expected output from the real Can-PH run (full: 10% cells uncovered; gap_train subset: 48%). Check rendering on GitHub after push |
| X1 | — | io.py: loaders for robomimic HDF5 and teleop HDF5 → common episode dict | — | done (2026-12-02): teleop half rewritten in C1 for the real schema (episode_policy.hdf5 + scene.csv, verified on 208 episodes); robomimic half done in A1 (verified on Can-MH, 300 eps, no NaN) | diagnostics/io.py |

Open items for Alex (2026-12-04): deadlines known (talk Dec 7/9, report Dec 17); merge d1r branch when ready; Overleaf upload; optional A5b; final: code zip + report PDF + one-line work-distribution note by email to the instructor by Dec 17.

Data paths (resolved 2026-12-02 by C1): sorting episodes `C:/Users/ceti/Documents/05_data/teleop-sorting_v2/avatar` on the Windows machine (213 folders, 208 with episode_policy.hdf5, ~125 GB incl. images); ACT v4 split in `teleop-policy/data/splits_v4/` (train 160, val 35). FMB path still open.
