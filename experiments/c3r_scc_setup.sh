#!/bin/bash -l
# Planted-gap setup on the cluster (reuses the A2 env): Can-PH data, gap masks, spec, configs, run list.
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
