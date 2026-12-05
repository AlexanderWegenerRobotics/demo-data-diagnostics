#!/bin/bash -l
# D1R budget sweep on the SCC: budgets 10 and 20, targeted + stratified random, 2 seeds each (8 trainings).
# Same base (d1r_base, 60 covered demos), pool and seeds as D1R; base and budget-30 runs are reused.
#
# Usage (login node, repo checkout on branch d1r-pool-selection):
#   bash experiments/d1r_sweep_setup.sh
# Training (GPU):
#   qsub -P rlvn -t 1-8 -o $A2_ROOT/d1r_sweep/sge_logs -v A2_ROOT=$A2_ROOT,RUN_ROOT=$A2_ROOT/d1r_sweep experiments/a2_submit.sh
# Grid evaluation on the gap half + one covered column (24 cells, CPU):
#   qsub -P rlvn -t 1-8 -o $A2_ROOT/d1r_sweep/sge_logs -v A2_ROOT=$A2_ROOT,EVAL_ROOT=$A2_ROOT/d1r_sweep,GRID=$PWD/configs/grids/can_6x6_gap_plus1.yaml experiments/c3r_eval_submit.sh
# Analysis:
#   python experiments/d1r_sweep_analyze.py --sweep-root $A2_ROOT/d1r_sweep --d1r-root $A2_ROOT/d1r
set -euo pipefail

: "${A2_ROOT:?set A2_ROOT}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SWEEP_ROOT="$A2_ROOT/d1r_sweep"
mkdir -p "$SWEEP_ROOT/sge_logs"

module load miniconda
conda activate "$A2_ROOT/env"

HDF5="$A2_ROOT/data/can/ph/low_dim_v15.hdf5"
for B in 10 20; do
    python "$REPO/experiments/d1r_select.py" "$HDF5" --base-covered 60 --budget "$B" --stratified --tag "_b$B" --overwrite
done
python "$REPO/experiments/d1r_make_configs.py" "$HDF5" --out "$SWEEP_ROOT" --skip-base --selection "$REPO/results/d1r_selection_b10.json" "$REPO/results/d1r_selection_b20.json"
echo "setup done. runs: $(wc -l < "$SWEEP_ROOT/runs.txt")"
