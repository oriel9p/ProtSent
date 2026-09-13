#!/usr/bin/env bash
# ProteinGym for the FROZEN (vanilla / zero-shot) arms, which every earlier attempt lost to OOM.
# Unblocked by query_chunk_for_dim: an unprojected 640-d arm now holds 1,638 queries at a time
# instead of 8,192, so residency matches the projected arms that always completed.
#
# Substitutions has no frozen arm at all yet, so MaxSim-vs-vanilla cannot be read from it. Indels
# already has the two 35M frozen arms; this adds the two 150M ones.
set -uo pipefail
cd /opt/hpc/ddofer/ProtSent
export HF_HOME=/storage/models/hf_home TOKENIZERS_PARALLELISM=false
OUT=$(pwd)/results/late_interaction/r2_final
log(){ echo "$(date +%H:%M) $*"; }
gpus_busy(){ [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]]; }
while gpus_busy; do sleep 30; done
log "GPUs free"

run(){ local name=$1 spec=$2 gpu=$3 v=$4
  local d="$OUT/_parallel/$name"; mkdir -p "$d"
  CUDA_VISIBLE_DEVICES=$gpu uv run --no-sync python late_interaction_eval.py proteingym \
    --models "$name=$spec" --variant "$v" --max_seq_length 1024 --batch_size 256 \
    --out_dir "$d" > "$d/log_$v" 2>&1 && log "  $name $v done" || log "  $name $v FAILED"; }

for v in dms_substitutions dms_indels; do
  log "$v: frozen arms, one per GPU"
  run esm2_zeroshot             zeroshot:facebook/esm2_t12_35M_UR50D   0 "$v" &
  run esm2_150m_zeroshot        zeroshot:facebook/esm2_t30_150M_UR50D  1 "$v" &
  run protsent_v2_zeroshot      zeroshot:GrimSqueaker/ProtSent-V2-35M  2 "$v" &
  run protsent_v2_150m_zeroshot zeroshot:GrimSqueaker/ProtSent-V2-150M 3 "$v" &
  wait
done

uv run --no-sync python - "$OUT" <<'PY'
import glob, os, sys
import pandas as pd
out = sys.argv[1]
frames = [pd.read_csv(f) for f in glob.glob(os.path.join(out, "_parallel", "*", "proteingym_maxsim.csv"))]
merged = os.path.join(out, "proteingym_maxsim.csv")
if os.path.exists(merged):
    frames.append(pd.read_csv(merged))
d = pd.concat(frames, ignore_index=True).drop_duplicates(["variant", "model"], keep="last")
d.to_csv(merged, index=False)
print(f"{len(d)} rows -> {merged}")
PY
log "PGYM_FROZEN COMPLETE"
