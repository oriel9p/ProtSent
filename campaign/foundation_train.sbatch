#!/usr/bin/env bash
#SBATCH --partition=low
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --requeue
#SBATCH --signal=B:USR1@240
#SBATCH --open-mode=append
set -euo pipefail

# Submit from the ProtSent checkout. The first argument is a fresh arm directory.
cd "${PROTSENT_CHECKOUT:-${SLURM_SUBMIT_DIR:?}}"
python_bin="${FOUNDATION_PYTHON:-$PWD/.cache/foundation-300m/runtime/.venv/bin/python}"
arm_dir="${1:?pass the output directory before trainer options}"
shift
export HF_HOME="${HF_HOME:-/storage/models/hf_home}"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
# The B300 partition's partial-node allocations cannot bind NVLS multicast memory.
export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
mkdir -p "$arm_dir"
rm -f -- "$arm_dir/.stop"
trap 'touch "$arm_dir/.stop"' USR1 TERM
gpus="${SLURM_GPUS_ON_NODE:?request GPUs with --gres=gpu:b300:N}"
attempt="${SLURM_RESTART_COUNT:-0}"
if (( attempt > 0 )); then
    latest=$(find "$arm_dir" -maxdepth 1 -type d -name 'checkpoint-[0-9]*' | sort -V | tail -1)
    if [[ -n "$latest" ]]; then
        set -- "$@" --resume "$latest"
    fi
fi
printf 'Slurm job %s, attempt %s, %s GPUs, trainer arguments:\n' "$SLURM_JOB_ID" "$attempt" "$gpus"
printf '%q ' "$@"
printf '\n'
nvidia-smi --query-gpu=index,name,memory.total --format=csv
"$python_bin" -m torch.distributed.run --standalone --nproc-per-node "$gpus" \
    --module campaign.train_foundation --output-dir "$arm_dir" "$@" &
trainer_pid=$!
while true; do
    if wait "$trainer_pid"; then exit 0; else result=$?; fi
    if ! kill -0 "$trainer_pid" 2>/dev/null; then exit "$result"; fi
done
