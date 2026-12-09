#!/bin/bash -l
# SGE array job: one robomimic training run per line of $RUN_ROOT/runs.txt (defaults to $A2_ROOT).
# qsub -P <project> -t 1-21 -o $A2_ROOT/sge_logs -v A2_ROOT=$A2_ROOT experiments/a2_submit.sh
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
