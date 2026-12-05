# Shared settings for start.sh, stop.sh and scripts/*.sh. A setting's value comes from the first of these that sets it:
#   1. the environment: `PORT=9000 ./start.sh`, `CONTEXT=131072 ./start.sh restart`
#   2. ./.env (KEY=value lines, read, never run)
if [[ -f .env ]]; then
  while IFS= read -r _line || [[ -n "$_line" ]]; do
    [[ "$_line" =~ ^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    _key=${BASH_REMATCH[2]}; _value=${BASH_REMATCH[3]}
    if [[ "$_value" =~ ^\"([^\"]*)\"[[:space:]]*(#.*)?$ || "$_value" =~ ^\'([^\']*)\'[[:space:]]*(#.*)?$ ]]; then
      _value=${BASH_REMATCH[1]}
    else
      _value=${_value%%#*}; _value=${_value%"${_value##*[![:space:]]}"}
    fi
    [[ -n "${!_key+set}" ]] || export "$_key=$_value"
  done < .env
fi
unset _line _key _value

# Local Inkling-2-Small checkpoint on spark1, mounted read-only at /models/ink on every rank (over NFS on workers).
# Default (DERISKED=0): Inkling-2-Small-EXL3-2.55bpw-g28 (HF: https://huggingface.co/Mia-AiLab/Inkling-2-Small-EXL3-2.55bpw).
# With DERISKED=1: Inkling-2-Small-Derisked-EXL3-2.55bpw-s28 (HF: https://huggingface.co/Mia-AiLab/Inkling-2-Small-DERISKED-Cyber-2.55bpw).
DERISKED="${DERISKED:-0}"
AUTO_DOWNLOAD="${AUTO_DOWNLOAD:-1}"
if [[ "$DERISKED" == 1 ]]; then
  HF_REPO="${HF_REPO:-Mia-AiLab/Inkling-2-Small-DERISKED-Cyber-2.55bpw}"
  MODEL_DIR="${MODEL_DIR:-$HOME/models/hf/Inkling-2-Small-Derisked-EXL3-2.55bpw-s28}"
  MODEL_LABEL="${MODEL_LABEL:-Inkling-2-Small-DERISKED}"
else
  HF_REPO="${HF_REPO:-Mia-AiLab/Inkling-2-Small-EXL3-2.55bpw}"
  MODEL_DIR="${MODEL_DIR:-$HOME/models/hf/Inkling-2-Small-EXL3-2.55bpw-g28}"
  MODEL_LABEL="${MODEL_LABEL:-Inkling-2-Small}"
fi
MODEL_MOUNT=/models/ink
# QUANT_KIND / QUANT_LABEL come from the checkpoint's config.json (quantization_config.quant_method, .bits, .codebook).
if [[ -f "$MODEL_DIR/config.json" ]] && grep -qs '"quant_method": *"exl3"' "$MODEL_DIR/config.json"; then
  _bits=$(sed -n 's/^[[:space:]]*"bits":[[:space:]]*\([0-9.]*\).*/\1/p' "$MODEL_DIR/config.json" | head -n 1)
  _book=$(sed -n 's/^[[:space:]]*"codebook":[[:space:]]*"\([a-z0-9]*\)".*/\1/p' "$MODEL_DIR/config.json" | head -n 1)
  QUANT_KIND="EXL3 ${_bits:-2.55} bpw"
  QUANT_LABEL="${QUANT_LABEL:-EXL3 ${_bits:-2.55} bpw ${_book:-mcg} routed experts (L0-47), BF16 attention/embed/vision}"
  unset _bits _book
elif [[ ! -f "$MODEL_DIR/config.json" && "$HF_REPO" == *EXL3* || ! -f "$MODEL_DIR/config.json" && "$HF_REPO" == *2.55bpw* ]]; then
  QUANT_KIND="EXL3 2.55 bpw"
  QUANT_LABEL="${QUANT_LABEL:-EXL3 2.55 bpw mcg routed experts (L0-47), BF16 attention/embed/vision}"
else
  QUANT_KIND=NVFP4
  QUANT_LABEL="${QUANT_LABEL:-ModelOpt NVFP4 routed experts (L0-47), BF16 attention/embed/vision}"
fi

# Cluster: spark1 is rank 0 (API + NFS server); the workers follow it.
#   TP=2 (./start.sh, default):     spark1 + spark2              (ranks 0..1)
#   TP=4 (TP=4 ./start.sh): spark1 + spark2..spark4      (ranks 0..3)
# WORKER1..WORKER3 are always defined; only the first TP-1 of them (active_worker_ids) are prepared, checked and
# launched. ./stop.sh cleans every worker (all_worker_ids), whichever TP ran last.
TP="${TP:-2}"
[[ "$TP" == 2 || "$TP" == 4 ]] || { printf '[%s] ERROR: TP must be 2 or 4, not %s\n' "$(basename "$0")" "$TP" >&2; exit 1; }
WORKER1="${WORKER1:-spark2}"
WORKER2="${WORKER2:-spark3}"
WORKER3="${WORKER3:-spark4}"
MAX_WORKERS=3
active_worker_ids() { seq 1 $(( TP - 1 )); }
all_worker_ids() { seq 1 "$MAX_WORKERS"; }
# The active workers' hosts (spark2 at TP=2; spark2,spark3,spark4 at TP=4), joined by $1 (default ",").
active_workers() {
  local sep=${1:-,} i v out=''
  for i in $(active_worker_ids); do v="WORKER$i"; out+="${out:+$sep}${!v#*@}"; done
  printf '%s' "$out"
}
ACTIVE_WORKERS=()
for _i in $(active_worker_ids); do _v="WORKER$_i"; ACTIVE_WORKERS+=("${!_v}"); done
unset _i _v
SSH_OPTS="${SSH_OPTS:--o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=accept-new}"
REMOTE_TIMEOUT="${REMOTE_TIMEOUT:-120}"
SHIP_TIMEOUT="${SHIP_TIMEOUT:-3600}"

# Workers read weights from spark1 over read-only NFSv4.2 on the ConnectX-7 fabric (WORKER_WEIGHTS=nfs).
# Set WORKER_WEIGHTS=check if each worker holds its own local copy at WORKER_MODEL_DIR.
WORKER_WEIGHTS="${WORKER_WEIGHTS:-nfs}"
WORKER_MODEL_DIR="${WORKER_MODEL_DIR:-$MODEL_DIR}"
NFS_SERVER="${NFS_SERVER:-}"
NFS_MODEL_PATH="${NFS_MODEL_PATH:-$MODEL_DIR}"
# The workers' Docker volume is named after MODEL_DIR (inkling2-small-derisked-exl3-255bpw-s28 for the default), so
# switching checkpoints makes a new volume instead of tripping over one that points at another export.
_vol=$(basename "$MODEL_DIR" | tr '[:upper:]' '[:lower:]' | sed 's/^inkling-2-/inkling2-/; s/\.//g; s/[^a-z0-9_-]/-/g')
NFS_MODEL_VOLUME="${NFS_MODEL_VOLUME:-$_vol}"
unset _vol
NFS_OPTS="${NFS_OPTS:-ro,nfsvers=4.2,rsize=1048576,wsize=1048576,hard,proto=tcp,nconnect=8,timeo=600,retrans=2}"
TP4_PIN_WEIGHTS="${TP4_PIN_WEIGHTS:-1}"

# NCCL / ConnectX-7 RoCE fabric
# NCCL bootstrap rides ConnectX-7: rank 0's 10.80.0.1, which every worker routes over CX7. Each rank's NCCL socket
# interface is the one that reaches MASTER_ADDR (tp4_detect_links), never a Wi-Fi port (spark2's RJ45 was down).
MASTER_ADDR="${MASTER_ADDR:-10.80.0.1}"
NCCL_PORT="${NCCL_PORT:-29561}"
NCCL_CHANNELS="${NCCL_CHANNELS:-4}"
NCCL_PROTO="${NCCL_PROTO:-}" # empty: NCCL picks (LL/LL128/Simple); set to force one, e.g. NCCL_PROTO=LL
SOCKET_IFNAME="${SOCKET_IFNAME:-}"
# TF_ROCE: the engine's own RoCE v2 all-gather (zig/src/cuda/roce.zig, one-shot RDMA writes of each rank's partial
# over the CX7 HCAs in NCCL_IB_HCA) for every gather up to a prompt call's fp32 partial; NCCL keeps the rest.
# On at TP=2 (two ranks; any rank that cannot bring it up puts both back on NCCL), off at TP=4 (NCCL only: at four
# ranks the engine takes it only for TF_ROCE=1). Override either way: TF_ROCE=0 ./start.sh, TF_ROCE=1 TP=4 ./start.sh.
if [[ "$TP" == 2 ]]; then TF_ROCE="${TF_ROCE:-1}"; else TF_ROCE="${TF_ROCE:-0}"; fi

# Engine: TensorFold PR #4841 (ajensenwaud/TensorFold ink-small-tp2) + patches/0001 for TP=4 & ModelOpt NVFP4/MXFP8
# (patch 0008: EXL3 mcg routed experts beside BF16 dense weights; per-expert widths 2..8 bits, so mixed 2/3/4-bit
# projections such as Inkling-2-Small-Derisked-EXL3-2.55bpw-s27 load on core's tf_exl3_grouped_1 with no rebuild).
TF_REPO="${TF_REPO:-https://github.com/ajensenwaud/TensorFold.git}"
TF_REF="${TF_REF:-29b5f9385c290b21da5721c8f6c5a63cea4085b6}"
ZIG_VERSION="${ZIG_VERSION:-0.17.0}"
ZIG_SHA256="${ZIG_SHA256:-9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8}"
BASE_IMAGE="${BASE_IMAGE:-nvcr.io/nvidia/pytorch:26.07-py3}"
XGRAMMAR_REPO="${XGRAMMAR_REPO:-https://github.com/mlc-ai/xgrammar}"
XGRAMMAR_TAG=v0.2.8
XGRAMMAR_REF=97787376faee5ed8466cfad57c99855e4ce2f6aa
TF_TAG="tp4-${TF_REF:0:7}"
IMAGE="${IMAGE:-tensorfold-inkling2-small:${TF_TAG}}"
image_hash() {
  ( cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
    if compgen -G '../patches/*.patch' >/dev/null; then
      cat ../patches/*.patch 2>/dev/null
    else
      cat patches/*.patch 2>/dev/null
    fi
    sed -n "/<<'DOCKERFILE'/,/^DOCKERFILE\$/p" scripts/prepare.sh
    echo "$TF_REPO $TF_REF zig-$ZIG_VERSION $ZIG_SHA256 $BASE_IMAGE xgrammar-$XGRAMMAR_TAG-$XGRAMMAR_REF"
  ) | sha256sum | cut -c1-12
}
CONTAINER_NAME="${CONTAINER_NAME:-inkling2-small-tf}"

SERVED_NAME="${SERVED_NAME:-$MODEL_LABEL}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
CONTEXT="${CONTEXT:-1048576}"
# Default streams: 4 concurrent streams sharing a 1M-token paged global KV pool (patch 0065 + 0095-v2 Anchor2).
PARALLEL="${PARALLEL:-4}"
# Attention cache format: int4 (patch 0009; upgraded to 2.25b Anchor2 when TF_INKLING2_KV_ANCHOR2=1), fp8 or bf16.
KV_DTYPE="${KV_DTYPE:-int4}"
# Total pooled global KV tokens shared across all concurrent streams (1024-token pages, patch 0065; 0 = legacy per-slot).
export TF_INKLING2_GLOBAL_POOL_TOKENS="${TF_INKLING2_GLOBAL_POOL_TOKENS:-1048576}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
# DRAFTS=1: rank 0 drafts with the checkpoint's DSpark head (mtp.safetensors, 7 drafts a block, patch 0006; FP8
# weights and batched holds, patch 0007) and every rank verifies width-8 windows; DRAFTS=0 passes --no-drafts.
# TP=2: on by default since Phase 10 (0001-0016): 1x decode +16-158% at T=0, 0.7 and 1.0; 2x distinct +4.5% at T=0,
# -0.9 to -2.3% at T=0.7/1.0; cold prefill 1.5-9% slower and a 4.1 instead of 7.1 GiB prompt cache. DRAFTS=0 for
# long-prompt or many-concurrent-sampled loads. TP=4: off (Phase 4B: +8.5% 1x T=0, ties or loses 0.5-2.5% at T=0.7 and 4x).
if [[ "$TP" == 2 ]]; then DRAFTS="${DRAFTS:-1}"; else DRAFTS="${DRAFTS:-0}"; fi
# L2 staging (0018) and the next layer's q prefetch (0014) help single-row decode only (measured at TP=2 only, so TP=4 keeps
# both off). Phase 12, s28 TP=2: DRAFTS=0 1x
# prose 28.33 -> 28.91 (stage) -> 30.57 (+ 0019's merged grid, now the engine default) -> 30.77 (+ q prefetch); with
# DRAFTS=1 staging costs 2-3% (code 44.00 -> 43.05, count 69.48 -> 67.21), so both stay off there. Hints only: same bits.
if [[ "$TP" == 2 && "$DRAFTS" == 0 ]]; then
  export TF_INKLING2_L2_STAGE="${TF_INKLING2_L2_STAGE:-1}"
  export TF_INKLING2_L2_PREFETCH="${TF_INKLING2_L2_PREFETCH:-1}"
fi
# The depth rule's verify costs with drafts, measured on this cluster (TF_INKLING2_VERIFY_TRACE=1, distinct prompts):
# a lone stream's window ms by rows, and a shared forward's ms by total rows. Without them it drafts full blocks in
# shared rounds (4x distinct 42.6 tok/s instead of 58.9).
# Phase 10 measured TP=2 tables from 1,101 traces (lone 1:40.3 ... 7:84.3, shared 2:49.5 ... 8:84.0); with them the
# depth rule drafted shallower and lost 5-10% on count (60.0 vs 63.0-66.6 tok/s) for +2% prose, so both TPs keep these.
if [[ "$DRAFTS" == 1 ]]; then
  if [[ "$TP" == 2 ]]; then
    export TF_INKLING2_LONE_COSTS="${TF_INKLING2_LONE_COSTS:-1:32.9,2:39.7,3:45.2,4:50.8,5:55.6,6:61.2,7:66.4,8:71.4}"
    export TF_INKLING2_SHARED_COSTS="${TF_INKLING2_SHARED_COSTS:-1:32.9,2:41.6,3:47.4,4:53.0,5:57.7,6:62.3,7:66.7,8:67.5,12:79.0,16:90.0,20:103.0,24:116.0,28:129.0,32:142.0}"
  else
    export TF_INKLING2_LONE_COSTS="${TF_INKLING2_LONE_COSTS:-1:37.1,2:47.4,3:55.8,4:62.1,5:68.3,6:74.5,7:80.8,8:87.0}"
    export TF_INKLING2_SHARED_COSTS="${TF_INKLING2_SHARED_COSTS:-1:37.1,2:48.7,3:59.3,4:67.3,8:87.4,12:107.5,16:127.7,20:150.0,24:172.3,28:186.1,32:199.9}"
  fi
fi
VISION="${VISION:-1}"
VISION_URLS="${VISION_URLS:-0}"
VISION_MAX_IMAGES="${VISION_MAX_IMAGES:-}"
VISION_IMAGE_TOKENS="${VISION_IMAGE_TOKENS:-}"
THINKING="${THINKING:-1}"
REASONING_EFFORT="${REASONING_EFFORT:-}"
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-1.0}"
TOP_K="${TOP_K:-0}"
# Memory the engine leaves free on each rank: 9 GiB at TP=4; 4 GiB at TP=2 (verified 1M context with Anchor2 KV
# leaves ~5.0 GiB min MemAvailable on rank 0 during 981K needle and ~10.5 GiB on rank 1).
if [[ "$TP" == 2 ]]; then
  export TENSORFOLD_MEMORY_RESERVE_GIB="${TENSORFOLD_MEMORY_RESERVE_GIB:-4}"
else
  export TENSORFOLD_MEMORY_RESERVE_GIB="${TENSORFOLD_MEMORY_RESERVE_GIB:-9}"
fi
# Verified spark-r11 1M TP=2 speed-climb defaults (Patches 0091..0100; override any flag to 0 for strict bit-exact):
if [[ "$TP" == 2 ]]; then
  export TF_INKLING2_KV_ANCHOR2="${TF_INKLING2_KV_ANCHOR2:-1}"
  export TF_INKLING2_FREE_RIDE="${TF_INKLING2_FREE_RIDE:-1}"
  export TF_INKLING2_FREE_RIDE_KMIN="${TF_INKLING2_FREE_RIDE_KMIN:-2}"
  export TF_INKLING2_FREE_RIDE_PCORE="${TF_INKLING2_FREE_RIDE_PCORE:-75}"
  export TF_INKLING2_FREE_RIDE_RENORM="${TF_INKLING2_FREE_RIDE_RENORM:-0}"
  export TF_INKLING2_MXFP8_CACHE="${TF_INKLING2_MXFP8_CACHE:-1}"
  export TF_INKLING2_COPY_DRAFTS="${TF_INKLING2_COPY_DRAFTS:-1}"
  export TF_INKLING2_JSON_COPY="${TF_INKLING2_JSON_COPY:-1}"
  export TF_INKLING2_DIFF_MIRROR="${TF_INKLING2_DIFF_MIRROR:-1}"
  export TF_INKLING2_PREFILL_MOE_SKIP_TIERA="${TF_INKLING2_PREFILL_MOE_SKIP_TIERA:-2}"
  export TF_INKLING2_EXL3_DEC_DOWN_NK="${TF_INKLING2_EXL3_DEC_DOWN_NK:-1}"
  export TF_INKLING2_ROCE_COMP="${TF_INKLING2_ROCE_COMP:-2}"
  export TF_INKLING2_L2_STAGE="${TF_INKLING2_L2_STAGE:-1}"
  export TF_INKLING2_L2_PREFETCH="${TF_INKLING2_L2_PREFETCH:-1}"
  export TF_INKLING2_EXL3_DEC_SWAP="${TF_INKLING2_EXL3_DEC_SWAP:-1}"
  export TF_INKLING2_DSPARK_GRANT="${TF_INKLING2_DSPARK_GRANT:-1}"
fi
# Opt-in lossy kernels (patches 0005, 0012), exported so start.sh passes the same value to every rank:
#   TF_INKLING2_DENSE_FP8=1   (0012) q, k, v, r, gate and o load as 8-bit weights (int8 codes, an fp32 scale a
#                             128-column group) and their BF16 copies are freed: decode on 8-bit rows, prompt GEMMs
#                             on a bf16 expansion made a layer ahead. Replaces TF_INKLING2_ATTN_FP8's copies.
#   TF_INKLING2_HEAD_FP8=1    (0012) the rank's head rows likewise (the DSpark drafter keeps its own head copy)
#                             Both at TP=2 rank 0: -4.26 GiB (101.41 -> ~97.15), output relL2 0.006-0.009 a projection.
#   TF_INKLING2_ATTN_FP8=1    decode rows read e4m3 row-scaled copies of q, gate and o (+~1.9 GiB a rank at TP=2);
#                             ignored while TF_INKLING2_DENSE_FP8=1
#   TF_INKLING2_PREFILL_TC=1  prompt experts quantize activations to NVFP4 on sm_121a's block-scaled FP4 mma
#                             (ModelOpt experts only: an EXL3 checkpoint ignores it and runs its exact grouped path)
# On by default here since Phase 3 (coherence + speed gates in BENCHMARK-LOG.md; the engine's own default is 0).
# TF_INKLING2_DENSE_FP8 and _HEAD_FP8 on by default since 0012 (kernel gates: /tmp/test_fp8_dense_head.cu, README).
# TF_INKLING2_ATTN_FP8=0 TF_INKLING2_PREFILL_TC=0 TF_INKLING2_DENSE_FP8=0 TF_INKLING2_HEAD_FP8=0 ./start.sh restart:
# the exact path (greedy token_sha 09ca1f2cb435).
export TF_INKLING2_ATTN_FP8="${TF_INKLING2_ATTN_FP8:-1}"
export TF_INKLING2_PREFILL_TC="${TF_INKLING2_PREFILL_TC:-1}"
export TF_INKLING2_DENSE_FP8="${TF_INKLING2_DENSE_FP8:-1}"
export TF_INKLING2_HEAD_FP8="${TF_INKLING2_HEAD_FP8:-1}"

# Per-rank memory estimate (start.sh checks every active rank against rank 0's):
#   EXL3-2.55bpw-s27: 187.9 GiB checkpoint (13.0 GiB dense + 174.9 GiB experts), the experts in 18 column blocks of 128.
#     TP=4: blocks split 5/5/4/4, so ranks 0-1 hold ~58 GiB and ranks 2-3 ~48 GiB (scaled from EXL3-4bpw's measured
#           85.7 GiB on rank 0).
#     TP=2: blocks split 9/9, so each rank holds about half the split tensors + the whole embedding, routers and,
#           on rank 0, the vision tower: rank 0 measured model 101.41 GiB (2026-11-29, BF16 dense + ATTN_FP8 copies).
#           Patch 0012's DENSE_FP8 + HEAD_FP8 (both on by default) take 4.26 GiB off rank 0: 4.38 GiB BF16 dense and
#           1.90 GiB e4m3 copies become 2.26 GiB of 8-bit weights + 0.18 GiB of prompt expansion slots, and the
#           0.86 GiB BF16 head half becomes 0.44 GiB, so ~97.15 GiB.
#   NVFP4: ~320.6 GiB checkpoint.
#     TP=4: ~82 GiB weights/rank + ~1 GiB scratch + ~0.6 GiB vision (rank 0) ~= 84 GiB.
#     TP=2: ~163 GiB/rank, which does not fit a 121 GiB Spark: serve NVFP4 with TP=4 ./start.sh.
#   (WEIGHTS_GIB=84 with MODEL_DIR=.../Inkling-2-Small-Derisked-NVFP4 at TP=4.)
#   Global KV cache per rank: 8 global layers x (8 / TP) KV heads x 128 dim x 2 K/V:
#     TP=4 (2 heads a rank): bf16  8,192 bytes/token; fp8 4,224 bytes/token (e4m3 codes + fp32 scale/head/pos);
#                            int4 2,304 bytes/token (64 B codes + 4 fp16 scales = 72 B a K or V head, 144 B both)
#     TP=2 (4 heads a rank): bf16 16,384 bytes/token; fp8 8,448 bytes/token; int4 4,608 bytes/token
if [[ "$QUANT_KIND" == NVFP4 ]]; then
  if [[ "$TP" == 2 ]]; then WEIGHTS_GIB="${WEIGHTS_GIB:-163}"; else WEIGHTS_GIB="${WEIGHTS_GIB:-84}"; fi
else
  if [[ "$TP" == 2 ]]; then
    if [[ "$TF_INKLING2_DENSE_FP8" == 1 && "$TF_INKLING2_HEAD_FP8" == 1 ]]; then WEIGHTS_GIB="${WEIGHTS_GIB:-97}"; else WEIGHTS_GIB="${WEIGHTS_GIB:-101}"; fi
  else
    WEIGHTS_GIB="${WEIGHTS_GIB:-58}"
  fi
fi
CKPT_GIB="${CKPT_GIB:-$(du -sbL --apparent-size "$MODEL_DIR"/model*.safetensors 2>/dev/null | awk '{ s += $1 } END { printf "%d", s / 1073741824 + 0.5 }')}"
GLOBAL_KV_HEADS=8
kv_bytes_per_token() {
  local heads=$(( GLOBAL_KV_HEADS / TP ))
  case "$KV_DTYPE" in
    int4)
      if [[ "${TF_INKLING2_KV_ANCHOR2:-0}" == 1 ]]; then
        echo $(( heads * 8 * 76 ))
      else
        echo $(( heads * 8 * 144 ))
      fi
      ;;
    fp8)  echo $(( heads * 8 * 264 )) ;;
    *)    echo $(( heads * 8 * 512 )) ;;
  esac
}
# One stream's KV cache in whole GiB, plus 128 MiB of slack, rounded up.
kv_gib() {
  local ctx=${1:-$CONTEXT} per
  per=$(kv_bytes_per_token)
  [[ "$ctx" =~ ^[0-9]+$ ]] || ctx=$CONTEXT
  echo $(( (per * ctx + 134217728 + 1073741823) / 1073741824 ))
}
mem_need_gib() {
  local ctx=${1:-$CONTEXT}
  if [[ "$KV_DTYPE" == int4 && "${TF_INKLING2_GLOBAL_POOL_TOKENS:-0}" -gt 0 ]]; then
    local pool_kv dspark_kv=0
    pool_kv=$(kv_gib "$TF_INKLING2_GLOBAL_POOL_TOKENS")
    if [[ "$DRAFTS" == 1 ]]; then
      local heads=$(( GLOBAL_KV_HEADS / TP ))
      dspark_kv=$(( (TF_INKLING2_GLOBAL_POOL_TOKENS * heads * 264 + 1073741823) / 1073741824 ))
    fi
    echo $(( WEIGHTS_GIB + pool_kv + dspark_kv + 1 + MEM_FLOOR_GIB ))
  else
    echo $(( WEIGHTS_GIB + PARALLEL * $(kv_gib "$ctx") + 2 + MEM_FLOOR_GIB ))
  fi
}
MEM_NEED_GIB="${MEM_NEED_GIB:-}"
MEM_FLOOR_GIB="${MEM_FLOOR_GIB:-$TENSORFOLD_MEMORY_RESERVE_GIB}"
drafts_label() { if [[ "$DRAFTS" == 1 ]]; then echo on; else echo off; fi; }

KERNEL_CACHE="${KERNEL_CACHE:-$HOME/.cache/tensorfold-inkling2-small}"
STATE_DIR="${STATE_DIR:-$HOME/.local/state/inkling2-small-tf}"
LOG_DIR="${LOG_DIR:-$HOME/.cache/tensorfold-inkling2-small/logs}"
IMAGE_FREE_GB="${IMAGE_FREE_GB:-40}"
PREPARED_MARKER="$STATE_DIR/prepared"

_c() { [[ -t "$1" ]] && printf '\033[%sm' "$2" || true; }
log()  { printf '%s[%s]%s %s\n' "$(_c 1 '1;36')" "$(basename "$0")" "$(_c 1 0)" "$*"; }
warn() { printf '%s[%s] WARN:%s %s\n' "$(_c 2 '1;33')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; }
die()  { printf '%s[%s] ERROR:%s %s\n' "$(_c 2 '1;31')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; exit 1; }

prepared_state() {
  local label
  label=$(docker image inspect -f '{{.Id}}' "$IMAGE" 2>/dev/null || echo missing)
  echo "model=$MODEL_DIR tp=$TP workers=$(active_workers) nfs=$WORKER_WEIGHTS image=$label patches=$(image_hash)"
}
