#!/bin/bash -l
# SGE array job: 200-rollout re-evaluation of best and last checkpoint, one A2 run per task.
#$ -N a2_reeval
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
python "$REPO/experiments/a2_reeval.py" run --root "$A2_ROOT" --task-id "$SGE_TASK_ID" < /dev/null
echo "end $(date -Is)"
