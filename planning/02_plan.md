# 02 — Plan (tracks, dependencies, priorities)

Updated: 2026-12-04. Deadlines: presentation Dec 7 or 9 (5 min + 2 Q&A), report + code zip Dec 17 23:59.

Guiding rules: one solid result per RQ beats five half results. Low-dim everywhere first. Work runs as parallel tracks; compute-heavy steps are queued and run unattended. Alex is the bottleneck only for VR data collection.

## Tracks

### A — RoboMimic side (RQ1, scaling curve). Independent of everything else.
- A1 `quality.py`: per-episode features from a robomimic HDF5 → Spearman vs. MH operator tiers on Can-MH (no training).
- A2 Batch on SCC, submit once: Can-MH low-dim, {all 300, top-70% by score, bottom-70%} × 3 seeds; scaling curve {10,25,50,100}% × 2 seeds. ~17 runs. Robomimic trainer.
- A3 (optional) CUPID influence scores on Can-MH as second quality reference. Only after A2 is queued.
- A4 (optional) Repeat A1 on Lift-MH and Square-MH for RQ4.

### B — Simulator additions. Independent of A. Gates C3 and all of D.
- B1 Grid spawn mode in `teleop-simulator/scripts/episode_config_server.py`: serve an explicit list of poses in order (plus a `--repeat n` per pose).
- B2 Batch eval script: pose list in → launch sim + orchestrator with an ACT checkpoint → success per episode → `results/*.json`. The single most important piece of infrastructure.
- B3 (later) Perturbation message: release object / apply wrench to arm at step t. Needed only for mid-task coverage check.

### C — Coverage diagnostic (RQ2). C1–C2 independent; C3 needs B2.
- C1 kNN density over (a) initial parcel pose (x, y, yaw) and (b) gripper-relative object pose along trajectories, on the existing ~120 sorting episodes. Plots.
- C2 VAE over observation-action windows; latent density at the same queries. Compare to C1.
- C3 Evaluate existing ACT sorting checkpoint on a 5×5 (or 7×7) spawn grid, ≥8 rollouts per cell. Overlay with density → RQ2 figure.

### D — Targeted collection (RQ3). Needs C3 + B2. Alex-time.
- D1 Collect 50 demos at the lowest-density cells and 50 at random spawns.
- D2 Retrain ACT on 120+50 for both sets, 2 seeds each, on the 3090.
- D3 Re-evaluate both on the grid → RQ3 figure.
- D4 (optional) Proxy ensemble (5 small MLPs) disagreement over the grid as a third selection strategy; GP surrogate only if D3 is already in.

### E — Write-up. Starts now, runs throughout.
- E1 Report skeleton in Overleaf mirroring the proposal; figure placeholders named after the JSON that produces them.
- E2 Slide skeleton and video storyboard.
- E3 README with result plots as they land.

## Dependency graph

```
A1 → A2 → (A3, A4)                       [independent of B/C/D]
B1 → B2 → C3 → D1 → D2 → D3 → (D4)       [critical path]
C1, C2 → C3                               [can start today]
E runs in parallel, fills as results land
```

## Priority tiers

- **Core (must):** A1, A2, B1, B2, C1, C3.
- **Frontier (planned, may be negative):** C2, D1–D3.
- **Stretch (only if ahead):** A3, A4, B3, D4, bimanual, image observations.

## Cut order if time runs out
D4 → A3 → B3 → A4 → C2 → D (whole track, replaced by the A2 scaling curve as the sufficiency evidence).
