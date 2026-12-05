#!/bin/bash -l
# Grid evaluation on CPU nodes: one array task per run in $EVAL_ROOT/runs.json (default $A2_ROOT/c3r; D1R: -v EVAL_ROOT=$A2_ROOT/d1r), last checkpoint, 36 cells x 20 rollouts.
#
# Submit (after the 4 C3R trainings are complete):
#   qsub -P rlvn -t 1-4 -o $A2_ROOT/c3r/sge_logs -v A2_ROOT=$A2_ROOT experiments/c3r_eval_submit.sh
# Analyze:
#   python experiments/c3r_analyze.py --root $A2_ROOT/c3r
#   python experiments/plot_c3r.py --condition gap_train ; python experiments/plot_c3r.py --condition full200
#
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
