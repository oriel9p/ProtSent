#!/bin/bash
#SBATCH --job-name=iclr-embed
#SBATCH -p low
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3:30:00
#SBATCH --array=0-6
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=results/iclr_rebuttal/logs/%x-%A_%a.out
ARMS=(esm2_35m protsent_35m esm2_150m protsent_150m esmc_300m ismc_300m protsent_esmc_300m)
export HF_HOME=/storage/models/hf_home HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PROTSENT_ESMPLUSPLUS_ATTN_BACKEND=sdpa
cd /opt/hpc/ddofer/ProtSent-iclr
echo "start $(date) arm=${ARMS[$SLURM_ARRAY_TASK_ID]} restart=${SLURM_RESTART_COUNT:-0} node=$SLURMD_NODENAME"
srun .venv/bin/python iclr_rebuttal/embed_all.py --arm "${ARMS[$SLURM_ARRAY_TASK_ID]}"
echo "end $(date) rc=$?"
