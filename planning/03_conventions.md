# 03 — Conventions

## Repo layout (target)

```
demo-data-diagnostics/
  README.md
  pyproject.toml
  diagnostics/
    quality.py        features + ranker
    coverage.py       kNN and VAE density, spec sampling
    sufficiency.py    proxy ensemble / GP surrogate
    report.py         per-region labels, suspicious-demo list
    io.py             loaders: robomimic HDF5, teleop HDF5 → common episode dict
  envs/
    robosuite_eval.py
    teleop_eval.py    pose list → sim + orchestrator → success per episode
  experiments/        one script per experiment; each writes results/<name>.json
  configs/            task specs (spawn ranges, perturbation list) as yaml
  results/            committed: *.json and *.png; raw rollouts ignored
  planning/           git-ignored, this folder
```

## Common episode dict (what `io.py` returns, what diagnostics consume)

```
{
  "episode_id": str,
  "obs":   np.ndarray [T, D_obs]   low-dim state (robot proprio + object poses)
  "act":   np.ndarray [T, D_act]
  "ee_pos": np.ndarray [T, 3], "ee_quat": [T, 4], "gripper": [T, 1]
  "obj_pos": np.ndarray [T, 3] (primary object), "obj_quat": [T, 4]
  "dt": float,
  "meta": {"operator": str|None, "tier": str|None, "spawn": {...}|None, "success": bool|None}
}
```
Field names fixed; anything a dataset lacks is None. Features and density must only use these fields so the same code runs on both sources (RQ4).

## Results JSON schema (every experiment)

```
{
  "experiment": "<name>", "date": "YYYY-MM-DD", "git": "<short sha>",
  "config": {...},                 everything needed to rerun
  "metrics": {...},                scalars (success_rate, spearman, ...)
  "per_item": [...],               per-episode / per-cell records
  "notes": ""
}
```
Plots are generated from JSON by `experiments/plot_<name>.py`, never by hand.

## Experimental hygiene
- Success rates always with n rollouts and seeds stated; report mean ± std over seeds. Minimum 3 seeds for any robomimic comparison, 2 for ACT retrains on the 3090.
- Fixed eval grid for the teleop task: defined once in `configs/sorting_spec.yaml`, used by C3 and D3 unchanged.
- Latency in the teleop sim is a logged constant; record it in `config`.

## Code style
- Python 3.10+, numpy/torch, type hints on public functions.
- No inline code comments. Short docstrings only where a function is non-obvious.
- Scripts take paths as CLI args; no hard-coded absolute paths. Alex's data lives outside the repo.
- Keep diagnostics free of any task-specific logic; task knowledge enters only via `configs/*.yaml`.

## Machines
- Mac: editing, planning, pure-code tasks. Windows dev machine: data (`C:/Users/ceti/Documents/05_data/...`), RTX 3090, simulator + orchestrator + VR. SCC: robomimic seed sweeps.
- A task that executes against data/sim/GPU runs from a session on the Windows machine (or Alex runs the commands there over SSH and pastes output). Code written on the Mac reaches Windows via git.

## Git
- One worktree per task (`git worktree add ../ddd-<task> -b <branch> main`); chats never checkout/merge/rebase/push main.
- Branch per task (`a1-quality-features`), PR into main, squash.
- Commit JSON results and PNGs; never data, checkpoints, or raw rollouts.
- README is a portfolio page: result plot first, one paragraph of what/why, then how to run.
