#!/bin/bash
#SBATCH --job-name=iclr-embed
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3:30:00
#SBATCH --array=0-7
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=results/iclr_rebuttal/logs/%x-%A_%a.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
PYTHON="${PROTSENT_PYTHON:-.venv/bin/python}"
ARMS=(esm2_35m protsent_35m esm2_150m protsent_150m esmc_300m ismc_300m protsent_esmc_300m esm2_650m)
export HF_HOME=/storage/models/hf_home HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PROTSENT_ESMPLUSPLUS_ATTN_BACKEND=sdpa
echo "start $(date) arm=${ARMS[$SLURM_ARRAY_TASK_ID]} restart=${SLURM_RESTART_COUNT:-0} node=$SLURMD_NODENAME"
arm=${ARMS[$SLURM_ARRAY_TASK_ID]}
splits=()
# The published ISM-C comparison used only its SCOPe vectors.
if [[ "$arm" == ismc_300m ]]; then splits=(--splits scope); fi
srun "$PYTHON" iclr_rebuttal/embed_all.py --arm "$arm" "${splits[@]}"
echo "end $(date)"
