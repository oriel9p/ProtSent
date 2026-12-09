#!/bin/bash
#SBATCH --job-name=iclr-tucker
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3:30:00
#SBATCH --array=0-4
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=results/iclr_rebuttal/logs/%x-%A_%a.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
PYTHON="${PROTSENT_PYTHON:-.venv/bin/python}"
ARMS=(esm1b esm2_35m esm2_150m protsent_35m protsent_150m)
export HF_HOME=/storage/models/hf_home HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PROTEIN_BENCH_ATTN_IMPLEMENTATION=sdpa
if [[ -r /storage/software/mlflow/mlflow_env.sh ]]; then source /storage/software/mlflow/mlflow_env.sh; fi
echo "start $(date) arm=${ARMS[$SLURM_ARRAY_TASK_ID]} restart=${SLURM_RESTART_COUNT:-0}"
srun "$PYTHON" iclr_rebuttal/tucker_head.py --arm "${ARMS[$SLURM_ARRAY_TASK_ID]}"
echo "end $(date)"
