# C4 — Phase-resolved state density vs. policy error, and planted-bias detection (no teleop)

**Track:** C · **Depends on:** C1 (loader, density code, spec) · **Priority:** core (second RQ2 result; needs no collection, no sim runs) · **Runs on:** Windows for data access (or copy the HDF5s + eval_by_phase CSV to the Mac); pure numpy/torch

## Goal
Two checks of the coverage diagnostic on existing data only.
(i) **Phase density vs. error.** Hypothesis: along a sorting episode, state density is high near the home pose and during transport to the (fixed) bins, and low around grasp configurations, because grasps are spread over all spawn poses and yaws. ACT's per-phase error (teleop-policy `scripts/eval_by_phase.py`, `eval_by_phase_val.csv`) should be largest where density is lowest. If true, the diagnostic predicts a failure mode Alex observed independently.
(ii) **Planted-bias detection.** Subset the existing 208 episodes to a deliberately biased set (e.g. episodes whose mean parcel x is below the median; a second variant by yaw half) and check that kNN density flags the removed region. Tests the detector without any retraining.

## Inputs
- Data: sorting episodes HDF5 (Windows: `C:/Users/ceti/Documents/05_data/teleop-sorting_v2/avatar`), `teleop-policy/data/splits_v4/`, `teleop-policy/eval_by_phase_val.csv` and `scripts/eval_by_phase.py` (read how phases are defined there — reuse the same phase definition, do not invent a new one). Correction 2026-12-02 (C4): eval_by_phase has no reach/grasp/transport/place phases; it buckets gripper-open frames by EE–parcel xy distance (<5, 5–15, >15 cm) and has no error for closed frames. The CSV comes from an older checkpoint on data/splits (63/16), not splits_v4.
- Code: `diagnostics/coverage.py` (extend with trajectory-state density), `diagnostics/io.py`, new `experiments/c4_phase_density.py`, `experiments/c4_planted_bias.py`, `experiments/plot_c4.py`.
- Read: `planning/results/C1_results.md` (density (b) findings, schema corrections), 03_conventions.md.

## Steps
(i)
1. State representation for trajectory density: per timestep and per arm, EE position (3), EE orientation as yaw or rot6d, gripper width, and the nearest parcel's pose relative to the EE (pos 3 + yaw). Normalize by spec ranges. Build the pool from the training split.
2. Phase labels per timestep using eval_by_phase's definition (segment on gripper events and bin entry).
3. Density per timestep = kNN (k=10) density of that state against the pool with the episode's own states excluded (leave-one-episode-out). Aggregate: median density per phase, per normalized phase time (0–1 within phase), and overall along normalized episode time.
4. Pull per-phase ACT error from `eval_by_phase_val.csv` (open-loop error or whatever it reports; state which). Correlate per-phase density with per-phase error (Spearman over phases × episodes, and a per-phase bar comparison).
5. Figure: two aligned panels over normalized episode time: state density (median + IQR) and ACT error; phase boundaries marked.
(ii)
6. Biased subsets: `bias_x_low` = episodes with mean parcel x < median; `bias_yaw_half` = episodes whose parcels' folded yaw mostly falls in [0°, 45°). Report subset sizes.
7. Run C1's spawn density (a) on each subset over the 5×5 grid and the 2000 spec samples; report which cells fall below C1's threshold and the fraction of the removed region that is flagged (recall) vs. flagged cells in the kept region (false alarms). Also plot density difference full − subset.
8. Note for C2: save the exact subsets and grid queries so the VAE run can be compared cell by cell.

## Output
- `results/c4_phase_density.json/.png`, `results/c4_planted_bias.json/.png`, `configs/subsets/bias_x_low.txt`, `configs/subsets/bias_yaw_half.txt`, `planning/results/C4_results.md`.
- Done when: the phase figure renders with both curves, the density–error correlation is reported with n, and the bias test reports recall/false-alarm per subset.

## Not in scope
Training. Sim runs. VAE (C2 reuses this). Collecting data.

## Report back
Whether grasp-phase density is the minimum and whether ACT error peaks there; recall/false-alarm numbers for the two planted biases; any mismatch between eval_by_phase's phase definition and what the HDF5 allows.
