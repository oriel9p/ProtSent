#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --requeue
#SBATCH --signal=B:USR1@240
#SBATCH --open-mode=append
set -euo pipefail
cd "${PROTSENT_CHECKOUT:-${SLURM_SUBMIT_DIR:?}}"
export HF_HOME="${HF_HOME:-/storage/models/hf_home}"
export POLARS_MAX_THREADS="${SLURM_CPUS_PER_TASK:-4}"
if [[ ${1:-} == more ]]; then
    shift
    exec "${FOUNDATION_PYTHON:-$PWD/.cache/foundation-300m/runtime/.venv/bin/python}" \
        -m campaign.foundation_more_stage "$@"
fi
exec "${FOUNDATION_PYTHON:-$PWD/.cache/foundation-300m/runtime/.venv/bin/python}" \
    -m campaign.foundation_stage "$@"
