# C2 results — VAE latent density vs. C4's kNN

Date 2026-12-04, branch `c2-vae-density`, code in 3337503, results in 3ce57ed (worktree `ddd-c2`). Data prepared and evaluated from the Claude session on the Windows machine; the VAEs were trained by Alex in the `robotics` env (PyTorch 2.5.1, CUDA, RTX 3090). Full numbers in `results/c2_vae_density.json`, plot `C2_vae_density.png` next to this file.

## Headline

The VAE points the same way as kNN but is clearly weaker, so the report cannot claim it "reaches the same conclusions".
- **Planted biases.** On both biases the VAE beats every one of its 20 random controls, so the detection is real. But it is weaker than kNN, a lot weaker on yaw: AUC 0.65 vs kNN 0.71 for the x bias, **0.57 vs kNN 0.89** for the yaw bias. False alarms are also higher (0.07–0.08 vs 0.02–0.04).
- **Phase ordering.** Only partly reproduced. Both methods agree that the grasp is not the density minimum, that `no parcel` is lowest and `closed` is highest. The VAE flattens everything, though: its phase medians span ±12% around the mean, against −25% / +60% for kNN. Among open phases it ranks 5–15 cm < grasp ≈ >15 cm, where kNN has >15 cm < 5–15 cm < grasp. Spearman of the 5 phase medians is 0.70, but n = 5 is not evidence.
- **Training time.** 195 s for all 43 VAEs (3–6 s each), reconstruction MSE ≈ 0.05 per standardized dimension, KL ≈ 11 nats.

## Planted biases (2000 spec samples, own 10th-percentile threshold, same subsets/controls/queries as C4)

| bias | method | recall | false alarm | AUC | random-control mean (recall / FA / AUC) |
|---|---|---|---|---|---|
| bias_x_low (97 eps) | kNN (C4) | 0.23 | 0.04 | 0.71 | 0.11 / 0.08 / 0.53 |
| | **VAE** | 0.27 | 0.07 | **0.65** | 0.10 / 0.05 / 0.54 (sd 0.03; 0 of 20 controls ≥ subset) |
| bias_yaw_half (60 eps) | kNN (C4) | 0.44 | 0.02 | 0.89 | 0.09 / 0.11 / 0.44 |
| | **VAE** | 0.30 | 0.08 | **0.57** | 0.08 / 0.03 / 0.50 (sd 0.03; 0 of 20 controls ≥ subset) |

- The flags sit where they should. x bias, flag rate by x quartile: 0.06 / 0.07 / 0.17 / **0.40** (kNN: 0.04 / 0.04 / 0.07 / 0.43). Yaw bias, by yaw quarter: 0.11 / 0.05 / **0.25 / 0.35** (kNN: 0.03 / 0.02 / 0.39 / 0.49).
- Grid queries: x bias, VAE recall 0.13 at 0 false alarms (AUC 0.63, random 0.48). For yaw the grid AUC is 1.00, but random controls get 0.98, so it means nothing. The latent separates the 22.5° and 67.5° grids for every subset, which is a yaw effect, not a coverage effect.
- Recall is not comparable across methods on its own, because each threshold is the 10th percentile of that method's own spawn densities. AUC and the gap to the random controls are the fair comparison.

## Phase ordering (35 val episodes, VAE trained on splits_v3/train, active windows)

| phase | VAE median (IQR) | kNN C4 median | windows |
|---|---|---|---|
| no parcel | 1.13 (0.91–1.45) | 1.70 | 454 |
| 5–15 cm | 1.18 (0.96–1.39) | 1.84 | 2418 |
| <5 cm (grasp) | 1.35 (1.11–1.62) | 2.41 | 2467 |
| >15 cm (reach) | 1.37 (1.06–1.94) | 1.75 | 4105 |
| closed | 1.41 (1.13–1.74) | 3.62 | 4017 |

Order low → high, VAE: no parcel < 5–15 < grasp < reach < closed. kNN: no parcel < reach < 5–15 < grasp < closed. The IQRs overlap almost entirely for the VAE.

## Follow-up: β sweep (2026-12-04, asked by Alex)

Same inputs, same evaluation, only β changed (β = 0 is effectively an autoencoder with noise). 43 VAEs each, ~110 s per sweep point. JSONs: `results/c2_vae_density_beta0.1.json`, `results/c2_vae_density_beta0.json`.

| β | recon MSE/dim | AUC x bias (random) | AUC yaw bias (random) | false alarm x / yaw | phase order (low → high) | Spearman vs kNN (n=5) |
|---|---|---|---|---|---|---|
| 1 | 0.05 | 0.65 (0.54) | 0.57 (0.50) | 0.07 / 0.08 | no parcel < 5–15 < grasp < reach < closed | 0.7 |
| 0.1 | 0.023 | 0.61 (0.57) | 0.58 (0.51) | 0.05 / 0.07 | no parcel < 5–15 < reach < grasp < closed | 0.9 |
| 0 | 0.019 | 0.63 (0.59) | 0.59 (0.53) | 0.26 / 0.13 | no parcel < 5–15 < reach < grasp < closed | 0.9 |
| kNN (C4) | – | 0.71 (0.53) | 0.89 (0.44) | 0.04 / 0.02 | no parcel < reach < 5–15 < grasp < closed | – |

- **Bias detection does not improve with lower β.** The gap to the random controls is about the same or smaller (x: +0.11, +0.04, +0.04; yaw: +0.07, +0.07, +0.06), and β = 0 has many more false alarms. In every config the subset still beats all 20 controls. So the KL compression is not why the VAE misses the yaw bias; the input representation is the more likely cause (parcel yaw is 2 of 15 numbers per frame, and the EE pose dominates).
- **The phase profile sharpens with lower β** (β = 0: closed 1.36, grasp 1.12, reach 0.91, 5–15 0.89, no parcel 0.73, relative to the mean) and gets closer to kNN. Both now put the grasp highest among open phases and closed highest overall. The only difference left is reach vs 5–15 cm, which are within 2% of each other in the VAE. So the β = 1 flattening was the KL term.
- **For the report:** with β = 0.1 the learned latent reproduces the phase conclusion (grasp is not the minimum; it is the densest open phase), and it detects both planted biases at well below kNN's sensitivity. β = 1 stays the headline config (it is what the brief specified); the sweep is reported as a robustness check.

## Why the VAE is weaker (updated after the β sweep)

- **The latent is pulled toward the prior (confirmed for the phases only).** With β = 1 the KL term compresses density contrasts. Lowering β restores the phase contrast but does not improve bias detection (see the sweep above).
- **Yaw is a small part of the input.** The parcel yaw enters as 2 of 15 numbers per frame, repeated over the 10-frame window. The spawn windows are only ~10% of the training set (×10 repeat), so the encoder spends little capacity on parcel yaw relative to the EE, and the yaw bias is the one it misses most. kNN on (x, y, yaw) gets yaw as one of three equally weighted dimensions.
- **The input has more task-irrelevant variation.** It includes the full EE pose, so EE noise between episodes dilutes the parcel-pose signal that defines the bias.

## Implementation

- `diagnostics/latent.py`: per-frame features (EE pos, EE rot6d, gripper width, nearest parcel pos in EE frame, cos/sin of 4 × relative yaw; 15 numbers), windows of W = 10, static windows for spawn/query states, MLP VAE (2×256, latent 8, β = 1, 20 epochs, Adam 1e-3, batch 512; torch imported only inside the VAE functions), latent kNN density.
- `experiments/c2_vae_density.py prepare | train | evaluate`. Prepare and evaluate are numpy only and ran in the Claude session; train is the only torch step.
- **Training set per run:** active windows of the run's episodes (idle-arm frames excluded with C4's definition) + one static window per (episode, arm, parcel) at the arm's first training frame, repeated 10×.
- **Spawn density:** per arm, kNN (k = 10) in latent space against the run's spawn windows (leave-one-episode-out), max over arms. Queries: the same static window with the EE at the mean home pose (C1 convention).
- **Controls:** the 20 random subsets per bias reproduce C4's RNG exactly. Re-scoring them with C4's kNN gives C4's numbers to 3 decimals.
- **Phase:** VAE trained on splits_v3/train (138 episodes, success+partial; same pool as the C4 rerun). Queries are the active windows of the 35 val episodes, labelled by phase at the last frame.
- `outputs/c2/` holds the prepared windows and latents (git-ignored, ~60 MB). Rerun `evaluate` from it without retraining.

## Deviations from the brief

- Training could not run in the Claude session (no PyTorch there, and no disk space to install it), so the script was split into prepare/train/evaluate and Alex ran `train`.
- Spawn/query windows are static (one state repeated W times). The brief says "build the window the way C4 builds its state", and a spawn query has no motion; static windows from the training episodes are added to the VAE's training set so that these inputs are not out of distribution.

## Implications for the report

- RQ4 / general-method claim: in its one sensible config the VAE detects both planted biases, consistently beating size-matched random subsets, but with less separation than the hand-picked (x, y, yaw) kNN, much less on yaw. Report it as "a learned latent recovers the direction of the bias, at lower sensitivity", not as equivalence.
- The phase result does not depend on the state choice. Grasp is not the density minimum in either representation, and closed (carrying) is the densest. The finer open-phase ordering does depend on the representation.
- β sweep done (above). Remaining idea, not done: a spawn-only representation (parcel pose relative to the EE, without the EE pose), which would test the representation explanation for the weak yaw detection.

## Open questions for the planning chat

1. Is "VAE detects the biases but weaker than kNN; reproduces the phase conclusion at β ≤ 0.1" enough for the RQ4 claim?
2. Should the report show the VAE phase profile at all, given how flat it is?
