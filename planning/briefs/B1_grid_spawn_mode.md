# B1 — Grid spawn mode for episode_config_server.py

**Track:** B · **Depends on:** none · **Priority:** core (gates C3 and all of D)

## Goal
`teleop-simulator/scripts/episode_config_server.py` gets a `grid` mode that serves an explicit, ordered list of object spawn poses, each repeated n times, so a policy can be evaluated on a fixed grid of initial conditions and new demos can be collected at chosen poses.

## Inputs
- Code: `/Users/alex/Workspace/projects/teleop-simulator/scripts/episode_config_server.py` (existing modes: random / fixed / scatter / replay-by-seed; msgpack over UDP, `request_episode_config` → `{seed, mode, color_bin_mapping, objects, lighting}`), `scatter_spawn.py`, task configs in `config/tasks/sorting.yaml` (`spawn:` block).
- Read: 01_context.md (data section), 03_conventions.md.

## Steps
1. Add `--spawn-mode grid --grid-file <yaml|json> [--repeat n] [--no-loop]`. Grid file: list of entries `{object: object_1, position: [x,y,z], yaw: float, scale: 1.0}` (one object for the single-arm sorting case; allow a list per entry for multi-object later).
2. Serve entries in order, each `n` times, then exit if `--no-loop`. Keep lighting fixed (no randomization) unless `--randomize-lighting`.
3. Each served config must carry a `grid_index` and `repeat_index` in the reply and be logged so the episode meta (`arm_*_meta.csv` / `intention_log_meta.csv` episode_config row; `scene_meta.csv` has no episode_config row) can be joined back to the grid cell. Check how `seed` is logged today and add the two fields the same way (may need a small change on the C++ side where the episode config is written to meta; if so, document it and keep it minimal).
4. Add a helper `scripts/make_grid.py` that writes a grid file from the `spawn:` ranges in a task yaml: `--nx 5 --ny 5 --yaw 0` → 25 poses, plus `--random k --seed s` for a random baseline set.
5. Test: run the avatar in sim with no VR, request configs from a small python client, confirm the spawn positions in the sim match the grid file (log object pose after reset).

## Output
- Modified `episode_config_server.py`, new `scripts/make_grid.py`, example `config/grids/sorting_5x5.yaml`.
- Done when: a 2×2 grid with repeat 2 produces 8 episodes in the right order with `grid_index`/`repeat_index` in the meta, and the fixed/random modes still work.

## Not in scope
Perturbations (B3). The eval loop itself (B2). Anything in the orchestrator.

## Report back
Exact meta field names added, how the grid cell is recovered from an episode folder, any C++ change made.
