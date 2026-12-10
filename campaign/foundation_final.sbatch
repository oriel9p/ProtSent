#!/usr/bin/env bash
#SBATCH --partition=low
#SBATCH --gres=gpu:b300:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --job-name=protsent-final
set -euo pipefail

checkout="${PROTSENT_ROOT:-${SLURM_SUBMIT_DIR:?submit from the ProtSent checkout}}"
runtime="${FOUNDATION_PYTHON:-$checkout/.cache/foundation-300m/runtime/.venv/bin/python}"
run="${1:?pass the shared foundation run root}"
shift
export HF_HOME="${HF_HOME:-/storage/models/hf_home}" HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}" OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS" POLARS_MAX_THREADS="$OMP_NUM_THREADS"
cd "$checkout"
exec "$runtime" -m campaign.foundation_final "$run" "$@"
