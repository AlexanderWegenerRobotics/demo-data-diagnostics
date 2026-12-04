#!/bin/bash -l
# A2 re-evaluation on CPU nodes: one array task per A2 run, best + last checkpoint, 200 rollouts each.
#
# Submit (after all 21 A2 trainings are complete):
#   qsub -P rlvn -t 1-21 -o $A2_ROOT/sge_logs -v A2_ROOT=$A2_ROOT experiments/a2_reeval_submit.sh
# Collect:
#   python experiments/a2_reeval.py collect --root $A2_ROOT
#   python experiments/plot_a2.py --json results/a2_reeval_square.json --key last_success --tag reeval
#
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
