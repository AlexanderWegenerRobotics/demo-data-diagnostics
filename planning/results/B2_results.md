# B2 results — batch evaluation harness (2026-12-03)

Status: harness done and verified. On the current simulator both ACT sorting checkpoints sort 0 %. On a rebuilt copy of the recording-era simulator + orchestrator (Sept 28 commits) the policy works again but is weak: 1/32 parcels sorted at T = 51 s, 2/32 at T = 90 s, probe 0/16. Too weak for C3 to measure a coverage effect; planning decision needed (see "Open for planning").

Code (all on branch `b2-batch-eval`):
- demo-data-diagnostics (worktree ddd-b2): `envs/teleop_eval.py`, `envs/parse_episodes.py`, `envs/time_limit.py`, `envs/make_bad_checkpoint.py`, `tests/test_b2_eval.py` (d268942, f9eb9cf, 138b038, e83791c). Results JSON not yet committed (see below).
- teleop-simulator: `make_grid.py --fill-parcels`, avatar config-path argument, `config/grids/sorting_{5x5,2x2}_fill3.yaml` (823aab3); grid server `--lighting-profile sept2026` (c64d3a0). Branched from dev-wip (contains B1).
- teleop-orchestrator: eval early stops `--end-on-fault`, `--stop-when-binned` (end_reason fault / all_in_bins), `--checkpoint` override; evaluate_policy.py accepts the new end reasons (545bc8f). Alex's uncommitted nudge/participant WIP was left out of the commit and is still in the working tree.

## How the harness works
`python -m envs.teleop_eval --grid G --checkpoint C --repeats n --time-limit T --out results/X.json --orch-python <orchestrator env python> --sim-python <same>` (runs on Windows; the `robotics` env has no torch, the `orchestrator` env does).
- Starts the grid config server (`--no-loop`, `--served-log`), then avatar.exe with a generated config (bimanual robot, sorting task), then `run.py --trials N` in evaluate mode with the checkpoint. Reuses the orchestrator's existing EvalSession (reset_all + labelled episode_restart between trials) instead of a new control channel; confirmation is piped on stdin.
- Avatar boot consumes run-grid entry 0 (a warm-up copy), trial i runs on entry i. Each trial's sim folder is found by its episode_end label, its cell by `grid_index` in arm_left_meta.csv (served.csv by seed as fallback for old binaries).
- Probe = object_1 (red) on even repeats; on odd repeats object_1 and object_3 swap names, so the probe is blue and every position stays identical.
- Filler parcels (`make_grid --fill-parcels 3 --seed 0`): in-spec, bin-clear (≥ 0.20 m), ≥ 0.12 m from each other and the probe, yaw/scale from the spec; rng seeded by (seed, probe x/y in mm), so the same probe pose gets the same layout in every grid file (5×5 and C3's extended grid share layouts).
- Early stops: arm FAULT (= failure) and all parcels resting in some bin for 1 s. Time limit otherwise.
- Robustness: if avatar/orchestrator die or no trial finishes within T + 45 s + 60 s, everything is stopped, finished episodes are scored and written, and a new attempt runs the rest (max 3 attempts without progress). Re-invoking with the same --out skips finished (cell, repeat) pairs. `--parse-only` rescores attempt folders; `--plan-only` prints the plan; `--cells` runs a subset.
- Success = probe parcel resting in its colour's bin at episode end (held 1 s, xy < 8 cm from bin centre, z < 0.80 m) and no fault. Also recorded: per-parcel outcome (correct / wrong_bin / on_table / other), first time each parcel came to rest in a bin, sort order, duration, cycle time, fault count, logged vs grid spawn (dxy).

## Numbers
- Time limit: 51.0 s = 1.5 × 34.0 s, the median engaged duration (first to last state-4 frame, either arm) of the 130 "success" episodes in splits_v3/train (138 eps; success+partial median 34.0 s, p90 41.9 s, max 69.0 s). `results/b2_time_limit.json`.
- Wall clock: 54 s per episode at T = 51 s (≈ 3 s reset + settle), 93 s at T = 90 s; ≈ 20 s startup per attempt. C3 at 25 cells × 8 repeats ≈ 3.0 h at T = 51 s (less with early stops once the policy sorts).
- Harness checks: every run gave one record per episode, all matched by label, grid_index from meta, spawn error 0.0 mm, 0 faults. Second invocation of the dry run ran nothing and left the JSON byte-identical; `--repeats 3` would plan only the 4 new episodes. Unit tests (synthetic sim folders, served-log fallback, fault, merge, colour alternation) pass.

| run | checkpoint | T | episodes | probe success | parcels sorted | left EE z min | right arm left home |
|---|---|---|---|---|---|---|---|
| b2_dryrun (2×2 grid × 2) | v3 best.pt (epoch 1999) | 51 s | 8 | 0/8 (95 % CI 0–32 %) | 0/32 | 0.814–0.853 m | 0/8 |
| b2_check90 (in-spec cells 0, 1 × 2) | v3 | 90 s | 4 | 0/4 | 0/16 | 0.825–0.841 m | 0/4 |
| b2_check90_v4 (same cells) | v4 best.pt | 90 s | 4 | 0/4 | 0/16 | 0.821–1.105 m | 1/4 |
| **b2_dryrun_sept** (2×2 × 2, Sept sim + Sept orchestrator) | v3 | 51 s | 8 | 0/8 | 1/32 (+2 lifted, dropped outside a bin) | 0.839–1.113 m (right arm 0.815–0.828 m) | 6/8 |
| **b2_sept90** (same, no render window) | v3 | 90 s | 8 | 0/8 | 2/32 (in-spec cells 2/16, bin-ring cells 0/16) | – | – |

Current sim, all 16 episodes: the left arm reaches the table and closes the gripper (55 closes in total), pushing parcels 15–45 cm across the table; no parcel is lifted more than 3.1 cm. The right arm stays at home in 15/16 episodes.

## Why the policy fails (measured, not fully isolated)
Training demo 155 (splits_v3/train) for comparison: grasp floor = commanded/measured EE z 0.812/0.813 m (left), 0.812/0.818 m (right); left start pose (0.943, 0.266, 1.085). The eval stops 1–4 cm above that floor (matches the "stops ~34 mm high" note in teleop-orchestrator/scripts/compare_rollout_to_demo.py) and its left home pose is (0.954, 0.381, 1.118), 11 cm off in y. The right home pose matches.
Simulator changes since the sorting_v2 recordings (≈ commit da79532, 2026-09-28) that reach the parcel task:
1. Lighting sampler (ccbf0b5, 2026-10-06): main light intensity 0.6–1.0 → 0.25–0.45, new placement, new headlight. Server-side; `--lighting-profile sept2026` now reproduces the old sampler, but was not tested on the current avatar.
2. Scene spotlight cutoff/exponent in world_scene.xml (same commit).
3. Arm control C++ (arm_control.cpp, posture_optimizer.cpp; Oct–Dec incl. the 2026-12-01 WIP "posture optimizer"): most likely cause of the shifted left home pose.
4. The parcel configs themselves did not change: today's sim_config_bimanual equals the Sept sim_config_franka except the task line; robot_config_bimanual vs robot_config_local differs only in arm-state rate (200 → 500 Hz) and a disabled friction block.
Caveat (from C4): part of the training data is single-arm with the other arm parked, so an idle right arm is not by itself a bug.

## Evaluation on the September simulator (works)
Setup, all in `C:\Users\ceti\Documents\03_experimental` (plain clones, Alex's dev repos untouched):
- `teleop-simulator-sept` = teleop-simulator at da79532 (2026-09-28 13:50), branch sept-eval. Its own config.yaml already points at the recording setup (sim_config_franka with sorting.yaml, robot_config_local, pipeline_config_local).
- `teleop-orchestrator-sept` = teleop-orchestrator at 47dcf16 (2026-09-28 13:49), branch sept-eval. Needed because the Sept avatar sends 117-byte ArmStateMsg; today's orchestrator expects 149 bytes and drops them (arms never move).
- Build of the Sept avatar must use the robotics env's libraries: configure from the robotics env with Python3_*, Boost_DIR, pinocchio_DIR, urdfdom_DIR, yaml-cpp_DIR and tinyxml2_DIR pointing at `miniconda3/envs/robotics/Library/...`. The earlier startup crash (0xc0000409 in tinyxml2 XMLDocument::LoadFile during SceneBuilder::buildSceneXML, found with a RelWithDebInfo build in the VS debugger) was a tinyxml2 header/DLL mismatch: headers from the conda env, lib/DLL from vcpkg.
- Driver command (from ddd-b2, robotics env): `python -m envs.teleop_eval ... --avatar-root <03_experimental>\teleop-simulator-sept --avatar-own-config --server-sim-config <...>\teleop-simulator-sept\config\sim_config_franka.yaml --lighting-profile sept2026 --orch-root <03_experimental>\teleop-orchestrator-sept --orch-legacy --orch-python <orchestrator env python> --sim-python <same>`. `--orch-legacy` passes the checkpoint via a generated system.yaml; the Sept orchestrator has no early stops, so every episode runs the full T. The Sept avatar does not log grid_index; cells are joined via served.csv by seed (worked for all 8).
- The Sept avatar occasionally requests a config without starting an episode (2 of 10 requests here), so with `--no-loop` the server ran out and the last 2 trials got the default scene (seed 0); they were not counted and the resume re-ran them in attempt_02. The server now loops (unused configs cost nothing; missing cells are re-run by the resume).
Result (v3, T = 51 s, sept2026 lighting fixed seed 0): 0/8 probe success, 1/32 parcels sorted, 0 faults, 54 s per episode, spawn error ≤ 2.8 mm. Both arms work (right arm descends to 0.815–0.828 m, at the demo grasp floor 0.812 m); parcels lifted > 5 cm in 3/8 episodes, 2 of them dropped outside the bins. Alex watched it: "it sorts, rather bad".
Time limit checked (b2_sept90, T = 90 s, rendering window off, cameras unaffected): 2/32 parcels, probe 0/8, 0 faults, 93 s per episode. Both sorted parcels came to rest in their bin at 9.9 s and 12.4 s; after the first parcel the policy stalls for the rest of the episode. So the time limit is not the limiter; the policy is. Earlier guess for reference: The teleop-policy README's own protocol was 90 s per episode (50 % parcels sorted for plain ACT on 81 demos, 1/20 full sorts); the policy is far slower than the 34 s human median, so T = 1.5 × human median is too tight to measure anything.
## Corrections to the brief / earlier decisions
- The checkpoint under evaluation (act_sorting_relpos_v3) was trained on splits_v3 (138 train eps), not v4. v4 (best.pt, same date) = splits_v4 (160, adds the 22 DAgger episodes 180–208). C1's densities used v4; any density-vs-success comparison must use the split of the checkpoint it is compared to.
- "2×2 grid" dry run: two of its four cells (x = 0.698, y = ±0.15) lie inside min_bin_dist (in_spawn_support false). Fine for the harness check, not for "plausible successes".
- Bad-checkpoint sanity check (`envs/make_bad_checkpoint.py`, noise on all weights) not run: pointless while the real checkpoint also scores 0.
- The avatar.exe in teleop-simulator/build was rebuilt from b2-batch-eval (dev-wip + B1 + B2); it now logs grid_index/repeat_index.
- Side issue: teleop-simulator\logs (folders 000–072, FMB/cups sessions from Nov) was emptied on 2026-12-02 between 17:20 and 17:29 by something outside this chat (not the avatar, the driver, git or this session). Recycle Bin if deleted in Explorer.

## Files
- results/b2_time_limit.json, results/b2_dryrun.json, results/b2_check90.json, results/b2_check90_v4.json, results/b2_dryrun_sept.json (committed on b2-batch-eval).
- runs/ (attempt folders with logs) and the sim folders in teleop-simulator/logs 000–016 are local only.

## Open for planning
The harness works on both setups; the policy is the problem. ACT v3 in its own recording-era setup sorts 2/32 parcels in 90 s (6 %, both in in-spec cells, both within the first 12 s), far from the README's 50 %. C3 needs clearly non-zero in-spec success to show a drop at the coverage boundary, so it cannot run with this policy as is.
1. Eval setup if the teleop sim stays: the Sept pair in 03_experimental (works, matches the data, no change to Alex's dev code). Today's sim gives 0 %.
2. Metric: per-parcel sorted fraction (all four parcels, cell = their spawn poses) instead of probe-only; the JSON has both. Even so, 2/32 is too few.
3. Getting a usable policy in the teleop sim needs more data or DAgger rounds on the Sept sim (teleop time), or a check whether a DAgger-round checkpoint from the README experiments still exists (Alex).
4. Alternative without teleop: move the closed-loop part of RQ2/RQ3 to robosuite/RoboMimic (Square or Can; object placement per reset; robomimic trainer already set up for A2 on SCC). Planted gap = train on demos whose initial object pose is in a subset, evaluate on a pose grid. Keeps the teleop data for the offline analyses (C1, C4, quality features, RQ4). Matches Alex's wish to rely less on the teleop tool.
5. Cost note if the teleop sim is used: the Sept orchestrator has no early stops, so C3 (25 cells × 8 × ~93 s) ≈ 5.2 h; porting the early stops is ~20 lines.
