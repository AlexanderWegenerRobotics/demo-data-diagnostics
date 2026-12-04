# C2 — VAE latent density as the task-agnostic coverage estimator

**Track:** C · **Depends on:** C4 (subsets, queries, phase labels) · **Priority:** frontier (RQ4 / general-method claim) · **Runs on:** Windows, `robotics` conda env (PyTorch)

## Goal
Replace the hand-picked (x, y, yaw) state of the kNN density with a learned latent, and show it reaches the same conclusions: it flags the planted biases from C4 with comparable recall/false-alarm, and it reproduces the phase-density ordering. If it does, the report can claim the diagnostic does not depend on a task-specific state definition (this is the Hejna et al. anchor).

## Inputs
- `planning/results/C4_results.md`, `configs/subsets/bias_*.txt`, `results/c4_planted_bias.json` (`queries`), `configs/sorting_spec.yaml` (`phases:`), `diagnostics/coverage.py`, `diagnostics/io.py` (pickle cache).

## Steps
1. Windows: train in `robotics` env; data as in C4 (training split of the subset being evaluated, idle-arm frames excluded).
2. Input per sample: a window of W=10 steps of [EE pos, EE rot6d, gripper, nearest-parcel pose in EE frame] per active arm (same fields as C4's trajectory state, so the comparison is fair), flattened. Small MLP VAE, latent 8, β=1, ~20 epochs; report reconstruction loss.
3. Density in latent = kNN (k=10) in z-space (encoder mean), leave-one-episode-out as in C4; relative threshold (10th percentile of the subset's own densities).
4. Spawn-level queries: for each C4 query pose, build the window the way C4 builds its "object at spawn, EE at home" state. Run the same recall/false-alarm/AUC protocol with the same 20 random-subset controls.
5. Phase-level: median latent density per phase on active frames; compare ordering to C4 (reach < 5–15 cm < grasp < closed).
6. Figure: side-by-side kNN vs. VAE: AUC bars for the two biases with random controls, and the per-phase density bars.

## Output
- `diagnostics/latent.py`, `experiments/c2_vae_density.py`, `experiments/plot_c2.py`, `results/c2_vae_density.json/.png`, `planning/results/C2_results.md`.
- Done when: recall/false-alarm/AUC for both biases are reported next to C4's kNN numbers, and the phase ordering is compared.

## Not in scope
Robosuite data. Any policy. Tuning the VAE beyond one sensible config.

## Report back
Whether the VAE agrees with kNN on both biases and on the phase ordering; where it disagrees; training time.
