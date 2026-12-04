#!/bin/bash -l
# C3R one-time setup on the BU SCC (reuses the A2 env in $A2_ROOT/env): Can-PH low-dim download,
# planted-gap masks + spawn spec + id lists, robomimic configs and the run list for the array job.
#
# Usage (login node, inside this repo's checkout on the SCC, branch c3r-planted-gap):
#   bash experiments/c3r_scc_setup.sh
# Then submit (4 runs: gap_train x2, full200 x2):
#   qsub -P rlvn -t 1-4 -o $A2_ROOT/c3r/sge_logs -v A2_ROOT=$A2_ROOT,RUN_ROOT=$A2_ROOT/c3r experiments/a2_submit.sh
set -euo pipefail

: "${A2_ROOT:?set A2_ROOT (see a2_scc_setup.sh)}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
C3R_ROOT="$A2_ROOT/c3r"
mkdir -p "$C3R_ROOT/sge_logs" "$A2_ROOT/conda_pkgs" "$A2_ROOT/pip_cache"
export CONDA_PKGS_DIRS="$A2_ROOT/conda_pkgs" PIP_CACHE_DIR="$A2_ROOT/pip_cache"

module load miniconda
conda activate "$A2_ROOT/env"
pip install -q -e "$REPO"

HDF5="$A2_ROOT/data/can/ph/low_dim_v15.hdf5"
if [ ! -f "$HDF5" ]; then
    python -m robomimic.scripts.download_datasets --tasks can --dataset_types ph --hdf5_types low_dim --download_dir "$A2_ROOT/data"
fi

python -c "import mujoco, robosuite, robomimic; print('mujoco', mujoco.__version__, '| robosuite', robosuite.__version__, '| robomimic', robomimic.__version__)"
python "$REPO/experiments/c3r_make_gap.py" "$HDF5" --overwrite
python "$REPO/experiments/c3r_make_configs.py" "$HDF5" --out "$C3R_ROOT"
echo "setup done. runs: $(wc -l < "$C3R_ROOT/runs.txt")"
