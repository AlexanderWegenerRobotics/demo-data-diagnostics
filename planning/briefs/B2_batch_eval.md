# B2 — Batch evaluation: pose grid → sim + orchestrator + ACT → success per episode

**Track:** B · **Depends on:** B1 (grid mode; the 2×2×2 sim check must pass first) · **Priority:** core — gates C3 and all of D · **Runs on:** Windows (simulator, orchestrator, checkpoint, GPU)

## Goal
`envs/teleop_eval.py` in this repo: given a grid file and an ACT checkpoint, runs the simulator and orchestrator in closed loop for every grid entry × repeat, records success per episode, and writes `results/<name>.json` per 03_conventions.md. This is the evaluation harness for RQ2 and RQ3.

## Inputs
- Repos: `teleop-simulator` (avatar binary, `launch.sh`, `scripts/episode_config_server.py` grid mode from B1, episode logging to `logs/NNN/` with `grid_index`/`repeat_index` in `*_meta.csv`), `teleop-orchestrator` (`policy_module.py`, `live/arm_channel.py`, `live/episode_events.py`, `CommandAuthority`, `run.py`), `teleop-policy` checkpoints (ask Alex which sorting checkpoint is the current best; record path in 04_tasks.md).
- Grid file: B1's format (`config/grids/sorting_5x5.yaml`), extended here. Per planning decisions 2026-12-02: every cell is a full 4-parcel layout — probe parcel = slot `object_1` at the grid pose (colour alternating red/blue across repeats), the other three parcels placed per cell: in-spec, collision-free, bin-clear, seeded by cell so repeats are identical and the same layout is reused by every later evaluation of that grid. Extend `make_grid.py` with `--fill-parcels 3 --seed s` to generate this (server already accepts multi-object entries).
- Read: 01_context.md, 03_conventions.md, 05_decisions.md (entries 2026-12-01 and 2026-12-02), `planning/results/B1_results.md` and `C1_results.md`.

## Facts from B1 you need
- Start the config server BEFORE the avatar: the avatar requests a config at boot and consumes grid entry 0.
- In-sim episode restart = `episode_restart` message on the avatar command channel (the orchestrator/VR interface sends it). B2 must send it; B1 relaunched the avatar per episode instead, which also works but is slower.
- Server and avatar must both load `sorting.yaml`; sim configs default to FMB.
- Per-parcel success comes from final object poses in `scene.csv`; `grid_index`/`repeat_index` are in the `episode_config` row of `arm_left_meta.csv`; `--served-log` is the fallback join (fresh file per run).
- Parked parcels sit under the table at (0.40, −0.15/0.0/0.15, 0.022); with `--fill-parcels` nothing should be parked for sorting.
- The data and the ACT training setup live on the Windows dev machine; the Mac build of the sim works. Decide with Alex where B2 runs (wherever the checkpoint runs under the orchestrator).

## Success definition
Per parcel: inside its colour-matched bin at episode end (final pose in `scene.csv`). Cell outcome = the probe parcel (`object_1`). Also record per-parcel success for all four, the order in which parcels were sorted (first time each enters a bin), and episode duration. Time limit T = 1.5 × median full-episode human duration on the sorting training split (compute it from the HDF5s, record the value). Episode ends at T, on all-four-sorted, or on an arm fault (= failure).

## Steps
1. Episode driver: start avatar + pipeline (sim backend, no VR), start the config server in grid mode with `--no-loop`, start the orchestrator in POLICY authority with the checkpoint; loop: wait for episode start, let the policy run until success / T / fault, end episode, continue until the server exits. Reuse the orchestrator's existing episode events and the `episode_events.py` mechanism rather than inventing a new control channel.
2. Robustness: detect a faulted arm (state machine FAULT) and count the episode as failure; restart the avatar if it hangs; make the whole run resumable (skip grid entries already present in the output JSON).
3. Parser: after the run, read `logs/NNN/*_meta.csv` + `scene.csv`, join by `grid_index`/`repeat_index` (fallback: seed via `--served-log`), compute success per episode, and write `results/<name>.json` with `per_item` = one record per episode (grid_index, repeat_index, spawn pose, success, duration, fault flag) and `metrics` = success per cell and overall.
4. Dry run: 2×2 grid × 2 repeats with the current checkpoint; confirm 8 episodes, 8 records, plausible successes, and that a deliberately bad checkpoint (or random actions) gives ~0.
5. Timing: report wall-clock per episode so C3 (25 cells × ≥8 repeats = 200+ episodes) can be scheduled; add `--parallel` only if the sim supports multiple instances cheaply (probably not; don't spend time on it).

## Output
- `envs/teleop_eval.py` (CLI: `--grid`, `--checkpoint`, `--repeats`, `--out`, `--time-limit`), `envs/parse_episodes.py`, `results/b2_dryrun.json`.
- Done when: the dry run produces a valid results JSON reproducibly, and a second invocation resumes instead of re-running finished cells.

## Not in scope
Perturbations (B3). Changing the policy. Training. Deciding the grid resolution (C3 does, using B1's make_grid).

## Report back
Seconds per episode, any orchestrator/avatar changes made, the exact checkpoint used, and the dry-run success numbers.
