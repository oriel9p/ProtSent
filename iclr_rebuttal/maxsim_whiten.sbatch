#!/bin/bash
#SBATCH --job-name=iclr-maxsim
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --array=0-3
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=results/iclr_rebuttal/logs/%x-%A_%a.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
PYTHON="${PROTSENT_PYTHON:-.venv/bin/python}"
ARMS=(esm2_35m protsent_35m esm2_150m protsent_150m)
export HF_HOME=/storage/models/hf_home HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
if [[ -r /storage/software/mlflow/mlflow_env.sh ]]; then source /storage/software/mlflow/mlflow_env.sh; fi
srun "$PYTHON" iclr_rebuttal/maxsim_whiten.py --arm "${ARMS[$SLURM_ARRAY_TASK_ID]}"
