#!/bin/bash
#SBATCH --job-name=iclr-maxsim
#SBATCH -p low
#SBATCH -w sblxa123c
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --array=0-3
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/opt/hpc/ddofer/ProtSent-iclr/results/iclr_rebuttal/logs/%x-%A_%a.out
ARMS=(esm2_35m protsent_35m esm2_150m protsent_150m)
export HF_HOME=/storage/models/hf_home HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
source /storage/software/mlflow/mlflow_env.sh
cd /opt/hpc/ddofer/ProtSent-iclr
srun .venv/bin/python iclr_rebuttal/maxsim_whiten.py --arm "${ARMS[$SLURM_ARRAY_TASK_ID]}"
