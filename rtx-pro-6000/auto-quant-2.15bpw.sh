#!/usr/bin/env bash
# Watches the resumable download of thinkingmachines/Inkling-2-Small, then cleanly stops
# inkling2-gpu0 & inkling2-gpu1 (without removing them) and runs the dual-GPU 2.15 bpw EXL3 mcg quantizer.
set -euo pipefail

SRC="${SRC:-$HOME/models/hf/Inkling-2-Small}"
OUT="${OUT:-$HOME/models/Inkling-2-Small-EXL3-2.15bpw}"
REPO="$(cd "$(dirname "$0")" && pwd)"
PLAN="$REPO/plan-2.15bpw.json"
PY="${PYTHON:-python3}"
DL_LOG="$REPO/download-inkling2-small.log"

log() { printf '[%s] %s\n' "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" "$*"; }

is_download_complete() {
  [[ -s "$SRC/config.json" && -s "$SRC/model.safetensors.index.json" && -s "$SRC/tokenizer.json" && -s "$SRC/mtp.safetensors" ]] || return 1
  "$PY" - "$SRC" <<'PY' >/dev/null 2>&1
import json, os, sys
src = sys.argv[1]
wm = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
shards = sorted(set(wm.values()))
assert len(shards) == 24, f"expected 24 shards, got {len(shards)}"
for s in shards:
    p = os.path.join(src, s)
    assert os.path.isfile(p) and os.path.getsize(p) > 100_000_000, f"incomplete {s}"
PY
}

log "=== auto-quant-2.15bpw.sh started ==="
log "Waiting for thinkingmachines/Inkling-2-Small download to finish in $SRC (Inkling-2-Mini stays LIVE while downloading)..."

while ! is_download_complete; do
  if ! pgrep -f "hf download thinkingmachines/Inkling-2-Small" >/dev/null 2>&1; then
    log "hf download not running yet / exited early; (re)launching resumable hf download..."
    nohup /usr/local/bin/hf download thinkingmachines/Inkling-2-Small \
      --local-dir "$SRC" >> "$DL_LOG" 2>&1 < /dev/null &
    sleep 10
  fi
  SZ=$(du -sh "$SRC" 2>/dev/null | awk '{print $1}')
  DONE_SHARDS=$(ls -1 "$SRC"/model-*.safetensors 2>/dev/null | wc -l || true)
  log "Download progress: $SZ / ~366.5 GiB ($DONE_SHARDS/24 shards completed)"
  sleep 120
done

log "Download 100% VERIFIED (all 24 shards + mtp.safetensors + index + tokenizer present)!"
log "Stopping inkling2-gpu0 and inkling2-gpu1 (containers preserved for restart anytime)..."
docker stop inkling2-gpu0 inkling2-gpu1 || true
sleep 5

log "GPU & power limit check (must stay at 300 W):"
nvidia-smi --query-gpu=index,name,power.limit,memory.used,memory.free --format=csv,noheader

log "Launching dual-GPU EXL3 mcg 2.15 bpw quantization across CUDA_VISIBLE_DEVICES=0,1..."
CUDA_VISIBLE_DEVICES=0,1 "$PY" -u "$REPO/quantize_inkling2_small.py" \
  --src "$SRC" \
  --out "$OUT" \
  --plan "$PLAN" \
  --cal-rows 128 \
  --cal-len 2048 \
  --micro-bsz 2 \
  --resume

log "=== Verifying packaged TensorFold EXL3 mcg checkpoint at $OUT ==="
"$PY" - "$OUT" <<'PY'
import json, os, sys
d = sys.argv[1]
cfg = json.load(open(os.path.join(d, "config.json")))
assert cfg["model_type"] == "inkling2"
q = cfg["quantization_config"]
assert q["quant_method"] == "exl3" and q["codebook"] == "mcg"
idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))
shards = sorted(set(idx["weight_map"].values()))
tot = sum(os.path.getsize(os.path.join(d, s)) for s in shards) / 1024**3
print(f"CHECKPOINT VERIFIED: EXL3 mcg {q['bits']} bpw, {len(idx['weight_map'])} tensors in {len(shards)} shards ({tot:.2f} GiB)")
PY

log "=== ALL DONE! Ready to launch TP=2 sm_120 server with: MODEL_DIR=$OUT $REPO/start-sm120.sh ==="
