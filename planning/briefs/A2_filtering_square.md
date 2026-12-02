# A2 — Filtering experiment and scaling curve on Square-MH (SCC)

**Track:** A · **Depends on:** A1 (done) · **Priority:** core — this is the RQ1 result that matters for the report · **Runs on:** Mac for scripts; SCC for training; data download on either

## Goal
Show whether withholding low-quality demos, selected by the policy-free score from A1, improves policy success, against the right controls. Plus a data scaling curve for RQ3's "sufficiency" framing. All training on the BU SCC with robomimic's own trainer; this chat prepares datasets, configs and the submit script, and later collects results into JSON.

## Why Square-MH, not Can-MH
robomimic's published low-dim BC-RNN results: Can-MH ≈ 100% (ceiling), Square-MH ≈ 86%. Verify against the robomimic docs/paper table before starting; if Square-MH with the chosen policy is also > 95%, fall back to Transport-MH or reduce to a 150-demo base set so there is headroom. Record what you checked in 05_decisions.md.

## Inputs
- Data: Square-MH low-dim (`python -m robomimic.scripts.download_datasets --tasks square --dataset_types mh --hdf5_types low_dim`).
- Code: `diagnostics/quality.py` (A1), `diagnostics/io.py`. New: `experiments/a2_make_filter_masks.py`, `experiments/a2_submit.sh` (SCC batch), `experiments/a2_collect.py`, `experiments/plot_a2.py`.
- Read: 01_context.md, 03_conventions.md, 05_decisions.md (A1 and planning entries dated 2026-12-01).

## Conditions (train sets), each as a robomimic `mask/` group added to the HDF5 (robomimic trains on a filter key, no copying of data)
1. `all` — 300 demos
2. `score_top200` — best 200 by the 4-feature heuristic (duration, path ratio, pauses, reversals; lower = better)
3. `score_bottom200` — worst 200 by the same score
4. `random200_s{0,1,2}` — one random 200-subset per seed (same size control)
5. `tier_oracle200` — all better + okay demos (drops the "worse" operators by label; should be exactly 200)
6. Scaling: `scale_10`, `scale_25`, `scale_50` — random subsets of 30 / 75 / 150 demos (per seed), `all` is the 100% point.
Also compute the 7-feature score and save the ranking in the JSON, but do not train on it unless SCC time is clearly available.

## Policy and training
- robomimic BC-RNN low-dim config for Square (`robomimic/exps/templates/bc.json` with the rnn settings used in the paper for MH, or the paper's provided `square/mh/low_dim/bc_rnn.json` if present in the repo). Fixed epochs as in the paper's config. If the robomimic Diffusion Policy config is present and runs in similar time, prefer BC-RNN anyway for A2 (published reference numbers exist), note DP as optional.
- Seeds: 3 for conditions 1–5, 2 for the scaling subsets. Total ≈ 5×3 + 3×2 = 21 runs.
- Evaluation: robomimic's rollout eval at the end of training, 50 rollouts per checkpoint; report the best-checkpoint success as robomimic does AND the last-checkpoint success (state which in the JSON).

## Steps
1. Run A1's feature extraction on Square-MH: `results/a2_quality_square.json` with the same metrics as A1 (Spearman vs. tiers etc.). This is the RQ4 check for one more task.
2. `a2_make_filter_masks.py`: write all mask groups above into the HDF5, with a JSON sidecar listing the demo ids per mask.
3. `a2_submit.sh`: one SCC job per (condition, seed) via a job array; GPU partition; logs to `results/raw/a2/`. Document the exact `qsub`/`sbatch` line and the module/conda setup in the script header.
4. After runs finish: `a2_collect.py` → `results/a2_filtering_square.json` with `per_item` = one record per run (condition, seed, best success, last success, n_rollouts, epochs) and `metrics` = mean ± std per condition; `plot_a2.py` → bar chart of conditions with error bars, and the scaling curve (success vs. #demos, log-x).

## Output
- `results/a2_quality_square.json/.png`, `results/a2_filtering_square.json/.png`, `results/a2_scaling_square.png`, mask sidecar JSON, submit script.
- Done when: all 21 runs reported, every condition has mean ± std over seeds, and the random200 control is in the plot.

## Not in scope
CUPID (A3). Image observations. LeRobot. Anything in the teleop repos.

## Report back
Mean ± std per condition; whether score_top200 beats random200 and how it compares to tier_oracle200; the scaling curve shape (where it flattens); baseline headroom you verified.
