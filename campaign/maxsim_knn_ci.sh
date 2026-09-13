#!/usr/bin/env bash
# Rerun MaxSim-kNN with bootstrap intervals and per-query vectors. The first pass reported point
# estimates only, so Table B's 27-of-30 had no way to say which individual wins were resolvable.
set -uo pipefail
cd /opt/hpc/ddofer/ProtSent
export HF_HOME=/storage/models/hf_home TOKENIZERS_PARALLELISM=false
M=$(pwd)/models/late_interaction
log(){ echo "$(date +%H:%M) $*"; }
gpus_busy(){ [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]]; }
while gpus_busy; do sleep 30; done
log "GPUs free"

MODELS=(
  --models "esm2_35m_frozen=zeroshot:facebook/esm2_t12_35M_UR50D"
  --models "esm2_150m_frozen=zeroshot:facebook/esm2_t30_150M_UR50D"
  --models "protsent_v2_35m_frozen=zeroshot:GrimSqueaker/ProtSent-V2-35M"
  --models "protsent_v2_150m_frozen=zeroshot:GrimSqueaker/ProtSent-V2-150M"
  --models "late-r2-esm2-150m_s10000=late:$M/late-r2-esm2-150m/snapshots/step-10000"
  --models "late-r2-protsentv2-150m_s10000=late:$M/late-r2-protsentv2-150m/snapshots/step-10000"
)
TASKS=(remote_homology metal_ion_binding subcellular_loc beta_lactamase_peer optimal_ph)
# 5 tasks over 4 GPUs: first four in parallel, the fifth on whichever frees first.
pids=()
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i uv run --no-sync python maxsim_knn_bench.py \
    --task "${TASKS[$i]}" "${MODELS[@]}" --knn_k 3 --batch_size 32 --n_boot 2000 --device cuda:0 \
    > "logs/maxsimci_${TASKS[$i]}.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || log "  a task failed"; done
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python maxsim_knn_bench.py \
  --task "${TASKS[4]}" "${MODELS[@]}" --knn_k 3 --batch_size 32 --n_boot 2000 --device cuda:0 \
  > "logs/maxsimci_${TASKS[4]}.log" 2>&1 || log "  ${TASKS[4]} failed"
log "MAXSIM_KNN_CI COMPLETE"
