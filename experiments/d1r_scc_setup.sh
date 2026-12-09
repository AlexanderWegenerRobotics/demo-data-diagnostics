#!/bin/bash -l
# Selection setup (reuses the A2 env and C3R masks): targeted and random selection masks, configs, run list.
set -euo pipefail

: "${A2_ROOT:?set A2_ROOT}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
D1R_ROOT="$A2_ROOT/d1r"
mkdir -p "$D1R_ROOT/sge_logs"

module load miniconda
conda activate "$A2_ROOT/env"

HDF5="$A2_ROOT/data/can/ph/low_dim_v15.hdf5"
python "$REPO/experiments/d1r_select.py" "$HDF5" --base-covered 60 --budget 30 --stratified --overwrite
python "$REPO/experiments/d1r_make_configs.py" "$HDF5" --out "$D1R_ROOT"
echo "setup done. runs: $(wc -l < "$D1R_ROOT/runs.txt")"
