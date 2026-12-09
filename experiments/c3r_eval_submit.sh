#!/bin/bash -l
# SGE array job: grid evaluation of one run in $EVAL_ROOT/runs.json per task (CPU node).
#$ -N c3r_eval
#$ -l h_rt=12:00:00
#$ -pe omp 4
#$ -j y
set -euo pipefail

: "${A2_ROOT:?pass -v A2_ROOT=...}"
: "${SGE_TASK_ID:?run as an array job (qsub -t)}"

module load miniconda
conda activate "$A2_ROOT/env"
export OMP_NUM_THREADS="${NSLOTS:-4}"
REPO="${SGE_O_WORKDIR:-$PWD}"

echo "task $SGE_TASK_ID host $(hostname) start $(date -Is)"
EVAL_ROOT="${EVAL_ROOT:-$A2_ROOT/c3r}"
python "$REPO/experiments/c3r_eval_grid.py" run --root "$EVAL_ROOT" --task-id "$SGE_TASK_ID" --grid "${GRID:-$REPO/configs/grids/can_6x6.yaml}" < /dev/null
echo "end $(date -Is)"
