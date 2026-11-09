#!/bin/bash
#SBATCH --job-name=iclr-analyze
#SBATCH -p low
#SBATCH -w sblxa123c
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --requeue
#SBATCH --output=/opt/hpc/ddofer/ProtSent-iclr/results/iclr_rebuttal/logs/%x-%j.out
source /storage/software/mlflow/mlflow_env.sh
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
cd /opt/hpc/ddofer/ProtSent-iclr
srun .venv/bin/python iclr_rebuttal/analyze.py && srun .venv/bin/python iclr_rebuttal/analyze_phmmer.py
