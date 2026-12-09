# demo-data-diagnostics

**When to stop collecting: quality and coverage diagnostics for teleoperated demonstration data.**

Final project for EC518 Robot Learning, Boston University, Fall 2026. The report is in `report/`.

![Planted coverage gap: policy success per cell (left), spawn density of the training data (middle), density vs. success (right)](figures/c3r_overlay.png)

*A BC-RNN policy trained only on Can demos with the can in the right half of the bin (y > −0.26 m), evaluated on a 6×6 grid of can positions (2 seeds × 20 rollouts per cell). Left: success per cell. Middle: kNN density of the training spawns, computed from the data alone. Right: per-cell density against success, Spearman ρ = 0.87. The same policy trained on all 200 demos succeeds 0.97 / 0.93 on the two halves and its density does not predict success (ρ = 0.18).*

Imitation-learning teams usually find out that a demonstration dataset is not good enough only after training a policy and watching it fail, so the default answer is to collect more. This repo checks the dataset before training. It scores every demonstration from its trajectory alone (slow, hesitant, detouring demos rank last) and maps how densely the demos cover the task's initial conditions, flagging regions with too little data. On robomimic, the policy-free score ranks operators as well as the skill labels do (Spearman ρ 0.73 on Can-MH, 0.69 on Square-MH), and the density map predicts where a trained policy fails (figure above). The finding that matters for collection: in the data-limited regime, throwing out low-scored demos does not help (re-evaluated with 200 rollouts per checkpoint, best-200 vs. random-200 differs by +0.005, 95% CI ±0.05), but knowing *where* the data is thin does.

## Results at a glance

| Question | Setup | Result |
|---|---|---|
| Can demo quality be scored without a policy? | Can-MH, Square-MH, 300 demos, 3 operator tiers | ρ = 0.73 / 0.69 vs. tiers from 4 trajectory features (duration, path ratio, pauses, reversals) |
| Does filtering by that score help? | BC-RNN on Square-MH, 5 subsets × 3 seeds, 200 rollouts per checkpoint | No: all 200-demo subsets within ±0.01; success still rising at 300 demos |
| Does coverage density predict failure? | Can-PH, policy trained on one half of the spawn range | Yes: 0.51 vs. 0.93 success, ρ = 0.87 per cell; no effect without the gap |
| Does collecting where density is low beat random? | Can-PH, base of 60 demos + 10 / 20 / 30 chosen by density vs. at random, 2 seeds | Yes, most at small budgets: success in the gap 0.78 / 0.87 / 0.90 targeted vs. 0.69 / 0.70 / 0.86 random; targeted with 20 demos matches random with 30 |

## Setup

```bash
git clone https://github.com/AlexanderWegenerRobotics/demo-data-diagnostics.git
cd demo-data-diagnostics
pip install -e .
```

The diagnostic itself needs only numpy, scipy, scikit-learn, h5py, pyyaml and matplotlib. Get a robomimic dataset, for example Can-PH low-dim (47 MB), with [robomimic](https://github.com/ARISE-Initiative/robomimic) installed: `python -m robomimic.scripts.download_datasets --tasks can --dataset_types ph --hdf5_types low_dim` (the file lands in `can/ph/low_dim_v15.hdf5`).

## Run

```bash
python experiments/diagnose.py path/to/can/ph/low_dim_v15.hdf5 --spec configs/can_spec.yaml
```

To see the coverage gap from the figure, restrict the dataset to the demos the gap policy was trained on:

```bash
python experiments/diagnose.py path/to/can/ph/low_dim_v15.hdf5 --spec configs/can_spec.yaml --ids-file configs/subsets/c3r_gap_train.txt
```

## Expected output

The script prints the number of demos, the worst 10% by quality score and the share of uncovered grid cells, and writes two files to `results/diagnose/`:

- `diagnose.png`: left, the distribution of quality scores with the flagged demos in red; right, the coverage map over the can's spawn range, demo start positions as dots, uncovered cells outlined in red.
- `diagnose.json`: per-demo features, score and density; per-cell density and uncovered flag; the list of flagged demos.

On all 200 Can-PH demos:

```
200 demos  (0 initial poses outside the spec)
quality: worst 20 by score: demo_95, demo_139, demo_189, demo_23, demo_182, demo_197, demo_125, demo_180, demo_134, demo_154 ...
coverage: threshold 11.25 (p10 of LOO density), 14/144 cells uncovered (10%)
```

The spawns are close to uniform, so about 10% of cells fall below the threshold, which is what a 10th-percentile threshold gives on uniform data. With `--ids-file configs/subsets/c3r_gap_train.txt` (the 100 demos the gap policy was trained on):

```
100 demos  (0 initial poses outside the spec)
quality: worst 10 by score: demo_95, demo_139, demo_182, demo_180, demo_125, demo_197, demo_166, demo_184, demo_178, demo_2
coverage: threshold 10.47 (p10 of LOO density), 69/144 cells uncovered (48%)
```

Nearly the whole left half of the map (y < −0.26 m) is marked uncovered, which is where the policy in the figure fails.

## How it works

- **Quality** (`diagnostics/quality.py`): per-demo duration, end-effector path length relative to the start–grasp–goal distance, dwell pauses and velocity reversals, z-scored on log scale and averaged. Higher = worse.
- **Coverage** (`diagnostics/coverage.py`): kNN density (k = 5) of the initial object pose over the task spec (`configs/*.yaml`), scaled by the spec widths. A cell is uncovered when its density is below the 10th percentile of the dataset's own leave-one-out densities, so the threshold adapts to the dataset size. On the planted gap this default is conservative: it flags every failing cell, and the threshold that best separates cells below 50 % success sits at about 0.4× of it.
- **Loaders** (`diagnostics/io.py`): robomimic HDF5 and VR-teleop HDF5 into one episode format, so the same code runs on both.

## Reproducing the experiments

Each experiment is one script in `experiments/` that writes `results/<name>.json`; plots are generated from the JSON by `experiments/plot_<name>.py`. Policy training and closed-loop evaluation use robomimic's own BC-RNN trainer and robosuite 1.5.1 (mujoco 3.2.6), run as SGE array jobs (`experiments/*_scc_setup.sh`, `*_submit.sh`). Training a 1000-epoch Can policy takes 16–26 min on one GPU; a 36-cell × 20-rollout grid evaluation takes about 2 h on 4 CPU cores.

| Script | What |
|---|---|
| `a1_quality_vs_tiers.py` | quality features vs. operator tiers (Can-MH) |
| `a2_*` | filtering and scaling on Square-MH, 21 training runs + 200-rollout re-evaluation |
| `c1_knn_coverage.py`, `c2_vae_density.py`, `c4_*` | coverage density on the VR-teleop sorting data (kNN and VAE latent), planted biases, per-phase density |
| `c3r_*` | planted coverage gap on Can-PH (figure above) |
| `d1r_*` | density-targeted vs. random selection of extra demos |

On the cluster, each experiment has a setup script that builds the masks, configs and run list, followed by a training array job and a grid evaluation array job. For the planted gap:

```bash
export A2_ROOT=/projectnb/<project>/$USER/ddd_a2
bash experiments/a2_scc_setup.sh
bash experiments/c3r_scc_setup.sh
qsub -P <project> -t 1-4 -o $A2_ROOT/c3r/sge_logs -v A2_ROOT=$A2_ROOT,RUN_ROOT=$A2_ROOT/c3r experiments/a2_submit.sh
qsub -P <project> -t 1-4 -o $A2_ROOT/c3r/sge_logs -v A2_ROOT=$A2_ROOT experiments/c3r_eval_submit.sh
python experiments/c3r_analyze.py --root $A2_ROOT/c3r
python experiments/plot_c3r.py --condition gap_train
```

The selection experiment works the same way with `d1r_scc_setup.sh` (6 runs, `RUN_ROOT=$A2_ROOT/d1r`, `EVAL_ROOT=$A2_ROOT/d1r`).

The VR-teleop data comes from a MuJoCo simulation of a Franka arm with VR teleoperation and is not included.

## Repository layout

```
diagnostics/   quality score, coverage density, dataset loaders
envs/          closed-loop evaluation in robosuite and the VR-teleop simulator
experiments/   one script per experiment, plotting, cluster job scripts
configs/       task specs, evaluation grids, demo subsets
results/       experiment outputs (JSON, plots)
tests/         unit tests on synthetic data (pytest tests/)
report/        final report (LaTeX)
```

## Limitations

Absolute success on Square-MH (0.36–0.43) is below the published 0.86 for the same policy class; all conditions share the same setup (robomimic 0.5, robosuite 1.5.1), so comparisons between them hold. Coverage is measured over initial conditions only; failures caused by precision within covered regions (for example, the grasp) need a policy-side signal.
