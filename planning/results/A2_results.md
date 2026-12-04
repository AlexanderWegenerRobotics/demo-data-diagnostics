# A2 results — filtering and scaling on Square-MH (SCC)

Status 2026-12-04: **done.** Training 21/21, re-evaluation 21/21 (200 rollouts per checkpoint). Code: branch a2-filtering-square (results commit d34c243). JSON/plots: results/a2_filtering_square.json/.png, results/a2_scaling_square.png, results/a2_quality_square.json/.png, results/a2_masks_square.json.

## Headroom check (done before starting)

Published low-dim BC-RNN numbers for Square-MH leave room above and below:
- all 300 MH demos: 0.86 best checkpoint, 0.59 averaged over the last 10 checkpoints (LSTM-GMM row in Chi et al., Diffusion Policy, Table 1, state-based).
- robomimic study, 90 demos: better-operators only 0.66, worse-operators only 0.39.
So Square-MH stays (not at ceiling, unlike Can-MH ≈ 1.00). No fallback to Transport or a 150-demo base set needed.

## What was built

| File | Runs on | Does |
|---|---|---|
| experiments/a2_scc_setup.sh | SCC login node | conda env in $A2_ROOT/env, robomimic (git) + robosuite 1.5.1, downloads square/mh/low_dim_v15.hdf5, writes results/a2_quality_square.json/.png, writes masks + sidecar, generates configs + runs.txt |
| experiments/a2_make_filter_masks.py | anywhere | 4-feature A1 score, writes `mask/a2_*` into the HDF5 and results/a2_masks_square.json (demo ids, tier composition, score + 7-feature rank per demo) |
| experiments/a2_make_configs.py | SCC | robomimic's own `generate_paper_configs` functions (low-dim defaults + BC-RNN MH), then mask, seed, horizon 500, output dir; 21 configs |
| experiments/a2_submit.sh | SCC (qsub) | SGE array, one run per task id, resumes from last.pth on resubmit |
| experiments/a2_collect.py | SCC | parses rollout success per evaluation from each run's log.txt → results/a2_filtering_square.json |
| experiments/plot_a2.py | anywhere | results/a2_filtering_square.png (bars), results/a2_scaling_square.png (log-x) |
| tests/test_a2.py | — | synthetic end-to-end: masks, log parsing (incl. resume), collect, plots. 13/13 tests pass (A1 + A2). |

Runs (21): all, score_top200, score_bottom200, random200 (subset seed = train seed), tier_oracle200 × seeds 0,1,2; scale_10/25/50 (30/75/150 demos) × seeds 0,1. 100% point = the `all` runs.

Training: BC-RNN, rnn 400, GMM 5 modes, seq 10, lr 1e-4, batch 100, 2000 epochs × 100 steps; 50 rollouts every 50 epochs, horizon 500. JSON reports best (max over evaluations, robomimic protocol), last (epoch 2000), and mean of last 5 evaluations.

## Deviations from the brief

- Runs 1–5 trained on GPU, 6–21 on CPU nodes (GPU queue ran only 1–4 jobs at a time). Same algorithm and settings.
- mujoco pinned to 3.2.6 (robosuite 1.5.1 fails with mujoco 3.17 in get_joint_qpos_addr); GPUs restricted to compute capability ≥ 7.5 (torch 2.14 / cuDNN 9.24).

- Masks are named `a2_<condition>` (e.g. `a2_score_top200`) so they cannot clash with robomimic's own masks (`train`, `valid`, tiers).
- Scaling subsets are nested per seed (30 ⊂ 75 ⊂ 150), so the curve is less noisy.
- Validation is off (`experiment.validate = False`): the filtered sets would overlap robomimic's train/valid split, and validation loss is not used for model selection.
- Periodic checkpoints every 500 epochs instead of 50 (disk); best-success and last checkpoints are kept anyway. Success values come from logs, so results are unaffected.
- Rollout videos off (no EGL setup needed on SCC).
- Run root ($A2_ROOT: env, data, configs, trained models, SGE logs) is on /projectnb, not results/raw/a2 in the repo (home quota).
- The 7-feature score is ranked and saved in the mask sidecar, not trained on.

## Setup on SCC (2026-12-02, done)

robomimic 0.5.0 (commit d309eae), robosuite 1.5.1, torch 2.14.1+cu130. Run root /projectnb/rlvn/students/wegener/ddd_a2, code checkout ~/ddd-a2 on SCC.

Quality score on Square-MH (RQ4 check, n=300): 4-feature heuristic ρ=0.69 vs tier (p=2e-43), AUC better-vs-worse 0.945; all-7 ρ=0.68, AUC 0.948; learned LOOO ρ=-0.28 (fails again, now inverted). Per feature: duration 0.69, path_length 0.65, reversals 0.59, path_ratio 0.59, pauses 0.52, jerk 0.00, gripper toggles 0.00. Same pattern as Can (0.73): time/hesitation carry the signal, jerk and toggles carry none.

Train-set tier mix (better/okay/worse): score_top200 96/70/34, score_bottom200 29/76/95, tier_oracle200 100/100/0, random200 ≈ 61–71 each. So the score keeps 34 worse-tier demos in its top 200; top200 vs oracle is a real comparison, not the same set.

## Results (training-time evaluations: 50 rollouts every 50 epochs, 2000 epochs)

Mean ± std over seeds (ddof=1). best = max over the 40 evaluations (robomimic protocol, optimistic); last5 = mean of the last 5 evaluations (epochs 1800–2000), the steadier number.

| Condition | n demos | seeds | best | last (ep 2000) | last5 |
|---|---|---|---|---|---|
| all | 300 | 3 | 0.553 ± 0.095 | 0.353 ± 0.064 | 0.367 ± 0.008 |
| score_top200 | 200 | 3 | 0.533 ± 0.042 | 0.287 ± 0.050 | 0.348 ± 0.036 |
| score_bottom200 | 200 | 3 | 0.553 ± 0.083 | 0.387 ± 0.050 | 0.353 ± 0.078 |
| random200 | 200 | 3 | 0.493 ± 0.117 | 0.347 ± 0.212 | 0.311 ± 0.112 |
| tier_oracle200 | 200 | 3 | 0.547 ± 0.095 | 0.360 ± 0.131 | 0.353 ± 0.091 |
| scale_10 | 30 | 2 | 0.070 ± 0.042 | 0.020 ± 0.028 | 0.020 ± 0.006 |
| scale_25 | 75 | 2 | 0.280 ± 0.028 | 0.110 ± 0.014 | 0.116 ± 0.028 |
| scale_50 | 150 | 2 | 0.370 ± 0.156 | 0.200 ± 0.057 | 0.206 ± 0.037 |

Findings:
- No subset of 200 beats any other, and none beats all 300. score_top200 vs random200: +0.04 best, +0.04 last5; vs tier_oracle200: −0.01 / −0.01. Even the label oracle (drop the "worse" operators entirely) does not help. All differences are well inside the seed spread (std 0.04–0.12).
- Scaling: success keeps rising up to 300 demos (last5: 0.02 → 0.12 → 0.21 → 0.37 for 30/75/150/300), roughly linear in log(#demos), no plateau. BC-RNN on Square-MH is data-limited; at fixed size, which 200 demos are kept matters less than the noise.
- RQ1 answer (accepted by planning 2026-12-03): the policy-free score ranks operators as well as the labels (ρ 0.73 Can, 0.69 Square), but filtering 300→200 by it does not improve success in this data-limited regime. Use the score for flagging/prioritizing, not discarding.
- Absolute level is below the published 0.86 (all: 0.48–0.66 best). Same setup across all conditions, so comparisons are fair; reported as version skew (robomimic 0.5 / robosuite 1.5.1 / mujoco 3.2.6 with the v1.5 data) plus the GPU/CPU mix.
- Peak epochs: smoothed success peaks around epoch 700–1050 for most runs, later evaluations drop (best − last ≈ 0.2). Used to cap C3R at 1000 epochs.

Compute: GPU (A40/RTX6000) ≈ 2.5–3 h per 2000-epoch run, ~85% of it in rollouts. CPU (4 cores) ≈ 90 epochs/h incl. rollouts, ≈ 20 h per run; 7 CPU runs hit the 12 h limit and were resumed from last.pth.

## Re-evaluation (200 rollouts per checkpoint, shared seeds)

best = the last best-success checkpoint robomimic saved (selected on 50-rollout evals), last = last.pth (epoch 2000). Every checkpoint rolled out on the same 200 seeds (100000–100199). Mean ± std over training seeds. results/a2_reeval_square.json, plots results/a2_*_reeval.png (commit 5a36fe2).

| Condition | n demos | seeds | best ckpt | last ckpt |
|---|---|---|---|---|
| all | 300 | 3 | 0.427 ± 0.057 | 0.355 ± 0.074 |
| score_top200 | 200 | 3 | 0.413 ± 0.040 | 0.333 ± 0.089 |
| score_bottom200 | 200 | 3 | 0.493 ± 0.100 | 0.330 ± 0.085 |
| random200 | 200 | 3 | 0.438 ± 0.110 | 0.328 ± 0.140 |
| tier_oracle200 | 200 | 3 | 0.423 ± 0.080 | 0.327 ± 0.045 |
| scale_10 | 30 | 2 | 0.033 ± 0.039 | 0.025 ± 0.028 |
| scale_25 | 75 | 2 | 0.168 ± 0.004 | 0.108 ± 0.046 |
| scale_50 | 150 | 2 | 0.350 ± 0.212 | 0.265 ± 0.049 |

Paired differences on the last checkpoint (seed-averaged success per initial state, bootstrap 95% CI over the 200 initial states; ignores training-seed variance, so it is the optimistic CI):

| Comparison | diff | 95% CI |
|---|---|---|
| score_top200 − random200 | +0.005 | [−0.045, +0.055] |
| score_top200 − tier_oracle200 | +0.007 | [−0.048, +0.062] |
| score_top200 − all | −0.022 | [−0.075, +0.032] |
| score_top200 − score_bottom200 | +0.003 | [−0.048, +0.055] |
| tier_oracle200 − random200 | −0.002 | [−0.048, +0.043] |
| random200 − score_bottom200 | −0.002 | [−0.050, +0.045] |

Findings:
- Confirms the null result with a tighter test: all 200-demo subsets are within ±0.01 of each other on the last checkpoint, and every CI covers 0 with half-width ≈ 0.05. A filtering effect larger than about 5 points is ruled out for this setup (even before adding training-seed variance).
- The training-time "best" numbers were optimistic by about 0.12 (all: 0.55 during training → 0.43 on fresh seeds); max over 40 noisy 50-rollout evals selects lucky checkpoints. Report the re-evaluated numbers.
- Scaling on fresh seeds (last): 0.03 / 0.11 / 0.27 / 0.36 for 30 / 75 / 150 / 300; still rising, flatter between 150 and 300 than in the training numbers.
- Absolute level 0.36 (last) / 0.43 (best) vs. published 0.86 best: version-skew limitation, same for all conditions.

## Deviations from the brief

- Runs 1–5 trained on GPU, 6–21 on CPU nodes (GPU queue ran only 1–4 jobs at a time). Same algorithm and settings.
- mujoco pinned to 3.2.6 (robosuite 1.5.1 fails with mujoco 3.17 in get_joint_qpos_addr); GPUs restricted to compute capability ≥ 7.5 (torch 2.14 / cuDNN 9.24).

- Masks are named `a2_<condition>` (e.g. `a2_score_top200`) so they cannot clash with robomimic's own masks (`train`, `valid`, tiers).
- Scaling subsets are nested per seed (30 ⊂ 75 ⊂ 150), so the curve is less noisy.
- Validation is off (`experiment.validate = False`): the filtered sets would overlap robomimic's train/valid split, and validation loss is not used for model selection.
- Periodic checkpoints every 500 epochs instead of 50 (disk); best-success and last checkpoints are kept anyway. Success values come from logs, so results are unaffected.
- Rollout videos off (no EGL setup needed on SCC).
- Run root ($A2_ROOT: env, data, configs, trained models, SGE logs) is on /projectnb, not results/raw/a2 in the repo (home quota).
- The 7-feature score is ranked and saved in the mask sidecar, not trained on.

## Setup on SCC (2026-12-02, done)

robomimic 0.5.0 (commit d309eae), robosuite 1.5.1, torch 2.14.1+cu130. Run root /projectnb/rlvn/students/wegener/ddd_a2, code checkout ~/ddd-a2 on SCC.

Quality score on Square-MH (RQ4 check, n=300): 4-feature heuristic ρ=0.69 vs tier (p=2e-43), AUC better-vs-worse 0.945; all-7 ρ=0.68, AUC 0.948; learned LOOO ρ=-0.28 (fails again, now inverted). Per feature: duration 0.69, path_length 0.65, reversals 0.59, path_ratio 0.59, pauses 0.52, jerk 0.00, gripper toggles 0.00. Same pattern as Can (0.73): time/hesitation carry the signal, jerk and toggles carry none.

Train-set tier mix (better/okay/worse): score_top200 96/70/34, score_bottom200 29/76/95, tier_oracle200 100/100/0, random200 ≈ 61–71 each. So the score keeps 34 worse-tier demos in its top 200; top200 vs oracle is a real comparison, not the same set.

## Results (training-time evaluations: 50 rollouts every 50 epochs, 2000 epochs)

Mean ± std over seeds (ddof=1). best = max over the 40 evaluations (robomimic protocol, optimistic); last5 = mean of the last 5 evaluations (epochs 1800–2000), the steadier number.

| Condition | n demos | seeds | best | last (ep 2000) | last5 |
|---|---|---|---|---|---|
| all | 300 | 3 | 0.553 ± 0.095 | 0.353 ± 0.064 | 0.367 ± 0.008 |
| score_top200 | 200 | 3 | 0.533 ± 0.042 | 0.287 ± 0.050 | 0.348 ± 0.036 |
| score_bottom200 | 200 | 3 | 0.553 ± 0.083 | 0.387 ± 0.050 | 0.353 ± 0.078 |
| random200 | 200 | 3 | 0.493 ± 0.117 | 0.347 ± 0.212 | 0.311 ± 0.112 |
| tier_oracle200 | 200 | 3 | 0.547 ± 0.095 | 0.360 ± 0.131 | 0.353 ± 0.091 |
| scale_10 | 30 | 2 | 0.070 ± 0.042 | 0.020 ± 0.028 | 0.020 ± 0.006 |
| scale_25 | 75 | 2 | 0.280 ± 0.028 | 0.110 ± 0.014 | 0.116 ± 0.028 |
| scale_50 | 150 | 2 | 0.370 ± 0.156 | 0.200 ± 0.057 | 0.206 ± 0.037 |

Findings:
- No subset of 200 beats any other, and none beats all 300. score_top200 vs random200: +0.04 best, +0.04 last5; vs tier_oracle200: −0.01 / −0.01. Even the label oracle (drop the "worse" operators entirely) does not help. All differences are well inside the seed spread (std 0.04–0.12).
- Scaling: success keeps rising up to 300 demos (last5: 0.02 → 0.12 → 0.21 → 0.37 for 30/75/150/300), roughly linear in log(#demos), no plateau. BC-RNN on Square-MH is data-limited; at fixed size, which 200 demos are kept matters less than the noise.
- RQ1 answer (accepted by planning 2026-12-03): the policy-free score ranks operators as well as the labels (ρ 0.73 Can, 0.69 Square), but filtering 300→200 by it does not improve success in this data-limited regime. Use the score for flagging/prioritizing, not discarding.
- Absolute level is below the published 0.86 (all: 0.48–0.66 best). Same setup across all conditions, so comparisons are fair; reported as version skew (robomimic 0.5 / robosuite 1.5.1 / mujoco 3.2.6 with the v1.5 data) plus the GPU/CPU mix.
- Peak epochs: smoothed success peaks around epoch 700–1050 for most runs, later evaluations drop (best − last ≈ 0.2). Used to cap C3R at 1000 epochs.

Compute: GPU (A40/RTX6000) ≈ 2.5–3 h per 2000-epoch run, ~85% of it in rollouts. CPU (4 cores) ≈ 90 epochs/h incl. rollouts, ≈ 20 h per run; 7 CPU runs hit the 12 h limit and were resumed from last.pth.

## Re-evaluation (pending)

best checkpoint (last best-success checkpoint robomimic saved) and last.pth of every run, 200 rollouts each on the same 200 seeds (100000–100199) for all runs → results/a2_reeval_square.json, paired bootstrap CIs over initial states. Removes the max-over-40 selection bias. To be filled in.

## Open questions

- Square `object` layout (which dims are the world-frame nut pose) is not verified. Quality features only use EE pose and gripper, so A2 is unaffected; anything using `obj_pos` on Square must check it first.
