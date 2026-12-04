#!/bin/bash -l
# SCC job array: one robomimic training run per line of $RUN_ROOT/runs.txt (A2: RUN_ROOT=$A2_ROOT, 21 runs; C3R: RUN_ROOT=$A2_ROOT/c3r, 4 runs).
# The conda env is always $A2_ROOT/env.
#
# Prerequisite: bash experiments/a2_scc_setup.sh (creates $A2_ROOT/env, data, masks, configs, runs.txt).
#
# Smoke test first (interactive GPU node, ~2 min, writes to /tmp):
#   qrsh -P $A2_PROJECT -l gpus=1 -l gpu_c=7.5 -pe omp 4 -l h_rt=01:00:00
#   module load miniconda && conda activate $A2_ROOT/env
#   python -m robomimic.scripts.train --config $A2_ROOT/configs/a2_square_all_seed0.json --debug
#
# Submit (from the repo checkout on the SCC):
#   qsub -P $A2_PROJECT -t 1-21 -o $A2_ROOT/sge_logs -v A2_ROOT=$A2_ROOT experiments/a2_submit.sh
# Resubmit selected tasks (resumes from last.pth if the run dir exists):
#   qsub -P $A2_PROJECT -t 7 -o $A2_ROOT/sge_logs -v A2_ROOT=$A2_ROOT experiments/a2_submit.sh   (one range per -t)
# C3R:
#   qsub -P $A2_PROJECT -t 1-4 -o $A2_ROOT/c3r/sge_logs -v A2_ROOT=$A2_ROOT,RUN_ROOT=$A2_ROOT/c3r experiments/a2_submit.sh
# Monitor:
#   qstat -u $USER ; tail -f $A2_ROOT/sge_logs/a2_square.o<jobid>.<taskid>
#
#$ -N a2_square
#$ -l h_rt=12:00:00
#$ -pe omp 4
#$ -l gpus=1
#$ -l gpu_c=7.5
#$ -j y
set -euo pipefail

: "${A2_ROOT:?pass -v A2_ROOT=...}"
: "${SGE_TASK_ID:?run as an array job (qsub -t)}"
RUN_ROOT="${RUN_ROOT:-$A2_ROOT}"

module load miniconda
conda activate "$A2_ROOT/env"
export OMP_NUM_THREADS="${NSLOTS:-4}"

read -r NAME CONFIG < <(sed -n "${SGE_TASK_ID}p" "$RUN_ROOT/runs.txt")
RUN_DIR="$RUN_ROOT/trained_models/$NAME"
echo "task $SGE_TASK_ID run $NAME host $(hostname) gpu $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1) start $(date -Is)"

RESUME=()
if [ -d "$RUN_DIR" ]; then
    LAST="$(ls -d "$RUN_DIR"/*/ 2>/dev/null | sort | tail -1)"
    if [ -n "$LAST" ] && [ -f "$LAST/last.pth" ]; then
        RESUME=(--resume)
        echo "resuming from $LAST"
    else
        mv "$RUN_DIR" "$RUN_DIR.failed.$(date +%s)"
    fi
fi

python -m robomimic.scripts.train --config "$CONFIG" "${RESUME[@]}" < /dev/null
echo "end $(date -Is)"
