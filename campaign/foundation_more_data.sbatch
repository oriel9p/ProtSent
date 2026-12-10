#!/usr/bin/env bash
#SBATCH --partition=cpu,cpu2
#SBATCH --cpus-per-task=8
#SBATCH --mem=56G
#SBATCH --time=04:00:00
set -euo pipefail
cd "${PROTSENT_CHECKOUT:-${SLURM_SUBMIT_DIR:?}}"
export HF_HOME="${HF_HOME:-/storage/models/hf_home}" HF_HUB_OFFLINE=1
export POLARS_MAX_THREADS="${SLURM_CPUS_PER_TASK:-8}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python_bin="${FOUNDATION_PREP_PYTHON:-$PWD/.venv/bin/python}"
cd "${FOUNDATION_PREP_CODE:-$2/more/prep_code}"
case "$1" in
    pairs) exec "$python_bin" -m campaign.foundation_more_data draw --run "$2" --threads "$POLARS_MAX_THREADS" --task "$SLURM_ARRAY_TASK_ID" ;;
    mlm) exec "$python_bin" -m campaign.foundation_more_mlm --run "$2" --threads "$POLARS_MAX_THREADS" --bucket "$SLURM_ARRAY_TASK_ID" ;;
    audit) exec "$python_bin" -m campaign.foundation_more_data audit --run "$2" ;;
    *) exit 2 ;;
esac
