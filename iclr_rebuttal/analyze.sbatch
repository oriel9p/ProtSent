#!/bin/bash
#SBATCH --job-name=iclr-analyze
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --requeue
#SBATCH --output=results/iclr_rebuttal/logs/%x-%j.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
PYTHON="${PROTSENT_PYTHON:-.venv/bin/python}"
if [[ -r /storage/software/mlflow/mlflow_env.sh ]]; then source /storage/software/mlflow/mlflow_env.sh; fi
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
srun "$PYTHON" iclr_rebuttal/analyze.py && srun "$PYTHON" iclr_rebuttal/analyze_phmmer.py
