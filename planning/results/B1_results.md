# B1 results — grid spawn mode (done 2026-12-02)

Code: teleop-simulator, branch `b1-grid-spawn-mode` (ee4aabf, pushed). Merged locally into `dev-wip` on the Windows dev machine; Mac build tested.

## What exists now
- `scripts/episode_config_server.py --spawn-mode grid --grid-file F [--repeat n] [--no-loop] [--randomize-lighting] [--lighting-seed s] [--served-log csv]`
  - Serves grid entries in order, each n times. Reply carries `grid_index`, `repeat_index`.
  - Entry = one object `{object, position, yaw, scale}`, a list of objects, or `{objects: [...]}`. Optional top-level `park: {name: [x,y,z]}`.
  - Every role=object body not in the entry is sent as parked (default: floor under table, x=0.40, y=-0.15+0.15k, z=0.05). Needed because the avatar leaves unsent bodies where the last episode put them.
  - Lighting fixed (= sample_lighting(seed 0)) unless `--randomize-lighting`. Seeds stay random per episode (scene.csv rows are matched by seed).
  - `--no-loop`: exits right after the last config is sent.
- `scripts/make_grid.py TASK.yaml --nx --ny --yaw --out F` (cell centers, grid_index = ix*ny + iy, entries carry `cell` and `in_spawn_support`) and `--random K --seed s` (uniform, bin exclusion as random mode). Single-object entries only.
- `scripts/check_grid_episodes.py LOG_ROOT GRID_FILE [--served-log csv]`: recovers the cell per episode folder and compares logged spawn pose to the grid.
- `config/grids/sorting_5x5.yaml`: 25 cells, 7 of them inside min_bin_dist of a bin (`in_spawn_support: false`; random mode never spawns there).
- `episode_to_hdf5.py`: writes `grid_index`, `repeat_index` into the HDF5 root attrs when present.

## Meta fields and recovery
- C++: `grid_index`, `repeat_index` appended as the last two columns of every `*_meta.csv` (header `...;ann_frame_id;grid_index;repeat_index`), filled on the `episode_config` row, empty for non-grid episodes. Change: EpisodeConfig gets two ints (default -1), parsed only if present; `writeEpisodeConfig` gets two default args (DataLogger, ArmControl, HeadControl, IntentionRecognizer, 4 call sites in avatar.cpp). Old server / old logs keep working.
- Recover the cell from an episode folder: `episode_config` row of `arm_left_meta.csv` (or `intention_log_meta.csv`). `scene_meta.csv` has no episode_config row.
- Fallback for logs from an old binary: `--served-log` CSV joined on `seed`.

## Test result (Mac, 2026-12-02)
2x2 grid, repeat 2, sorting task, avatar relaunched per episode (no VR):
- logs 000–007: order (0,0),(0,1),(1,0),(1,1),(2,0),(2,1),(3,0),(3,1); 8 ok, 0 mismatched; spawn dxy 0.0 mm, dz −0.7 mm (settling).
- Parked parcels at (0.40, −0.15/0.0/0.15, 0.022), stable over the episode.
- 008–009 (launched after server exit) got defaults, as expected.
- Offline: random/fixed/scatter regressions, loop wrap-around, multi-object JSON entry, bad grid file errors, DataLogger compiled with g++ and parsed by csv.DictReader and read_meta (all rows 14 fields).

## Practical notes for B2
- Start the server before the avatar: the avatar requests a config at boot, so the boot episode consumes entry 0.
- In-sim restart = `episode_restart` message on the avatar command channel (sent by VR interface / orchestrator). B2 has to send it; for B1 the avatar was relaunched instead.
- Sim configs point at FMB by default; server and avatar must both load `sorting.yaml`.
- `--served-log` appends; use a fresh file per run.

## Decided 2026-12-02 (Alex): 4 parcels
Grid evaluation uses all 4 parcels, matching how the existing ACT checkpoints were trained. Consequence:
- A cell = full 4-parcel layout: one probe parcel on the grid pose, the other 3 placed per cell (collision-free, bin-clear, seeded so identical across repeats).
- Success must be scored per parcel (final pose in the correct bin from scene.csv); the cell's outcome is the probe parcel.
- Missing: `make_grid.py` option to generate the other 3 parcels per cell (server already supports multi-object entries). ~30 lines; not yet assigned.
- Open: which parcel is the probe (fixed object_1 vs rotating), and whether the policy's picking order matters for probe success.
