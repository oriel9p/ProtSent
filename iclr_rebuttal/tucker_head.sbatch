#!/bin/bash
#SBATCH --job-name=iclr-tucker
#SBATCH -p low
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3:30:00
#SBATCH --array=0-4
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/opt/hpc/ddofer/ProtSent-iclr/results/iclr_rebuttal/logs/%x-%A_%a.out
ARMS=(esm1b esm2_35m esm2_150m protsent_35m protsent_150m)
export HF_HOME=/storage/models/hf_home HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PROTEIN_BENCH_ATTN_IMPLEMENTATION=sdpa
source /storage/software/mlflow/mlflow_env.sh
cd /opt/hpc/ddofer/ProtBench
echo "start $(date) arm=${ARMS[$SLURM_ARRAY_TASK_ID]} restart=${SLURM_RESTART_COUNT:-0}"
srun /opt/hpc/ddofer/ProtSent/.venv/bin/python /opt/hpc/ddofer/ProtSent-iclr/iclr_rebuttal/tucker_head.py --arm "${ARMS[$SLURM_ARRAY_TASK_ID]}"
echo "end $(date)"
