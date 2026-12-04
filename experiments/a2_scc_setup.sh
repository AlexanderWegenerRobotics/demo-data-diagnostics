#!/bin/bash -l
# A2 one-time setup on the BU SCC: conda env, robomimic + robosuite, Square-MH low-dim download,
# A2 quality JSON, filter masks, robomimic configs and the run list for the array job.
#
# Usage (from a login node, inside this repo's checkout on the SCC, branch a2-filtering-square):
#   export A2_PROJECT=<your SCC project>
#   export A2_ROOT=/projectnb/$A2_PROJECT/$USER/ddd_a2
#   bash experiments/a2_scc_setup.sh
#
# Env lands in $A2_ROOT/env, robomimic in $A2_ROOT/robomimic, data in $A2_ROOT/data/square/mh/low_dim_v15.hdf5,
# configs + runs.txt in $A2_ROOT. Conda package cache and pip cache also go to $A2_ROOT (home quota is 10 GB).
# Re-running is safe (masks are overwritten, a complete env is reused, a broken one is recreated).
set -euo pipefail

: "${A2_ROOT:?set A2_ROOT, e.g. /projectnb/<project>/$USER/ddd_a2}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$A2_ROOT/conda_pkgs" "$A2_ROOT/pip_cache"
export CONDA_PKGS_DIRS="$A2_ROOT/conda_pkgs"
export PIP_CACHE_DIR="$A2_ROOT/pip_cache"

module load miniconda
if [ ! -x "$A2_ROOT/env/bin/python" ]; then
    rm -rf "$A2_ROOT/env"
    conda create -y -p "$A2_ROOT/env" python=3.10
fi
conda activate "$A2_ROOT/env"

if [ ! -d "$A2_ROOT/robomimic" ]; then
    git clone https://github.com/ARISE-Initiative/robomimic.git "$A2_ROOT/robomimic"
fi
pip install -q torch torchvision
pip install -q -e "$A2_ROOT/robomimic"
pip install -q "robosuite==1.5.1" "mujoco==3.2.6"
pip install -q -e "$REPO"

HDF5="$A2_ROOT/data/square/mh/low_dim_v15.hdf5"
if [ ! -f "$HDF5" ]; then
    python -m robomimic.scripts.download_datasets --tasks square --dataset_types mh --hdf5_types low_dim --download_dir "$A2_ROOT/data"
fi

python -c "import robomimic, robosuite, torch; print('robomimic', robomimic.__version__, '| robosuite', robosuite.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())"
(cd "$A2_ROOT/robomimic" && echo "robomimic commit $(git rev-parse --short HEAD)")

python "$REPO/experiments/a1_quality_vs_tiers.py" "$HDF5" --experiment a2_quality_square --dataset-name square_mh_low_dim_v15 --out "$REPO/results/a2_quality_square.json"
python "$REPO/experiments/plot_a1.py" --json "$REPO/results/a2_quality_square.json"
python "$REPO/experiments/a2_make_filter_masks.py" "$HDF5" --overwrite --sidecar "$REPO/results/a2_masks_square.json"
python "$REPO/experiments/a2_make_configs.py" "$HDF5" --out "$A2_ROOT"
mkdir -p "$A2_ROOT/sge_logs"
echo "setup done. runs: $(wc -l < "$A2_ROOT/runs.txt")"
