#!/usr/bin/env bash
#SBATCH --partition=low
#SBATCH --gres=gpu:b300:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --job-name=protsent-dev
set -euo pipefail
root="${PROTSENT_ROOT:-${SLURM_SUBMIT_DIR:?submit from the ProtSent checkout}}"
runtime="${FOUNDATION_PYTHON:-$root/.cache/foundation-300m/runtime/.venv/bin/python}"
export HF_HOME="${HF_HOME:-/storage/models/hf_home}"
export HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
exec "$runtime" "$root/campaign/foundation_dev.py" "$@"
