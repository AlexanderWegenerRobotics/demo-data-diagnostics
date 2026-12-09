#!/bin/bash -l
# Budget sweep setup: budgets 10 and 20, targeted and random, 2 seeds each.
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
