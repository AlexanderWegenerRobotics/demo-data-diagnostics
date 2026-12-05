#!/bin/bash -l
# D1R setup on the SCC (reuses the A2 env and the C3R Can-PH masks/spawns): selection masks, configs, run list.
# Design per planning 2026-12-04: base = 60 covered-side demos, pool = other 40 covered + 100 gap, budget 30,
# random = stratified (15 covered + 15 gap per seed), targeted = greedy lowest density.
#
# Usage (login node, repo checkout on branch d1r-pool-selection):
#   bash experiments/d1r_scc_setup.sh
# Submit training (6 runs: base x2, targeted x2, random s0/s1):
#   qsub -P rlvn -t 1-6 -o $A2_ROOT/d1r/sge_logs -v A2_ROOT=$A2_ROOT,RUN_ROOT=$A2_ROOT/d1r experiments/a2_submit.sh
# Grid evaluation after training:
#   qsub -P rlvn -t 1-6 -o $A2_ROOT/d1r/sge_logs -v A2_ROOT=$A2_ROOT,EVAL_ROOT=$A2_ROOT/d1r experiments/c3r_eval_submit.sh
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
