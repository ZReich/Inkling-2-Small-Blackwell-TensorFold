#!/usr/bin/env bash
# Single-host 2x RTX PRO 6000 Blackwell (sm_120) TP=2 launcher for Inkling-2-Small on TensorFold.
# Both ranks run inside one container with --ipc=host and local PCIe Gen5 NCCL (TF_ROCE=0, NCCL_IB_DISABLE=1).
#
# Verified sm_120 engine defaults (patches 0001-0086, currentCapability() >= 120):
#   ON  by default in engine: TF_INKLING2_EXL3_PROMPT_MXFP8 (0064), TF_INKLING2_PREFILL_MXFP8 (0057),
#       TF_INKLING2_Q8_TC (0051), TF_INKLING2_Q8_TOP1 (0061), TF_INKLING2_Q8_DENSE_X (0048),
#       TF_INKLING2_DSPARK_TP2 (0015), TF_INKLING2_DSPARK_FP8 (0007), TF_INKLING2_DSPARK_Q4 (0063),
#       TF_INKLING2_DSPARK_ATTN_TC (0056), TF_INKLING2_DSPARK_GRANT (0025), TF_INKLING2_DSPARK_COUPLED_SAMPLE (0079),
#       TF_INKLING2_BATCH_SAMPLE (0074), TF_INKLING2_PROMPT4_FP8 (0071), TF_INKLING2_PROMPT4_PREEXP (0076),
#       TF_INKLING2_FA2_SLIDING (0053), TF_INKLING2_PDL (0014), TF_INKLING2_ATTN_DB (auto: int4 always ON).
#   OPT-IN set here: TF_INKLING2_DENSE_FP8=1, TF_INKLING2_HEAD_FP8=1 (-4.26 GiB Rank 0 + unlocks Q8_TC/DSPARK_TP2).
#   SPEED-CLIMB A/B targets on sm_120 (188 SMs, 128 MB L2, 3,584 GB/s):
#       TF_INKLING2_EXL3_PROMPT_128=1  (128-member tiled EXL3 prompt items at >= 3072 rows)
#       TF_INKLING2_L2_STAGE=1 / TF_INKLING2_L2_PREFETCH=1  (auto-on for DRAFTS=0; A/B test with DRAFTS=1)
#       TF_INKLING2_ATTN_DB=1          (force double-buffered KV decode attention everywhere)
#       TF_INKLING2_DSPARK_CALIB=1     (Phase 13C landing-rate calibration)
#       TF_INKLING2_LONE_COSTS / TF_INKLING2_SHARED_COSTS  (calibrate via TF_INKLING2_VERIFY_TRACE=1 on sm_120!)
set -euo pipefail

IMAGE="${IMAGE:-tensorfold-inkling2-small:sm120}"
CONTAINER_NAME="${CONTAINER_NAME:-inkling2-small-tp2}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/Inkling-2-Small-EXL3-2.15bpw-sharedgu}"
GPUS="${GPUS:-0,1}"
PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"
NCCL_PORT="${NCCL_PORT:-29500}"
SERVED_NAME="${SERVED_NAME:-Inkling-2-Small}"
CONTEXT="${CONTEXT:-1048576}"
PARALLEL="${PARALLEL:-3}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
KV_DTYPE="${KV_DTYPE:-int4}"
DRAFTS="${DRAFTS:-1}"
VISION="${VISION:-1}"
THINKING="${THINKING:-1}"
KERNEL_CACHE="${KERNEL_CACHE:-$HOME/.cache/tensorfold-inkling2-small/nv}"
LOG_DIR="${LOG_DIR:-$HOME/.cache/tensorfold-inkling2-small/logs-sm120}"

# Core sm_120 runtime flags (overridable from caller environment)
export TF_ROCE="${TF_ROCE:-0}"
export TF_INKLING2_DENSE_FP8="${TF_INKLING2_DENSE_FP8:-1}"
export TF_INKLING2_HEAD_FP8="${TF_INKLING2_HEAD_FP8:-1}"
# Patch 0063 colsAs/reduced OOB bug in TP=2: keep DSpark Q4 off until reduced() supports Q4
export TF_INKLING2_DSPARK_Q4="${TF_INKLING2_DSPARK_Q4:-0}"
export TF_INKLING2_EXL3_PROMPT_MXFP8="${TF_INKLING2_EXL3_PROMPT_MXFP8:-1}"
export TF_INKLING2_EXL3_PROMPT_128="${TF_INKLING2_EXL3_PROMPT_128:-0}"
export TF_INKLING2_GLOBAL_POOL_TOKENS="${TF_INKLING2_GLOBAL_POOL_TOKENS:-1048576}"
export TENSORFOLD_MEMORY_RESERVE_GIB="${TENSORFOLD_MEMORY_RESERVE_GIB:-1.5}"
# Hints-only L2 staging/prefetch: proven +8% at DRAFTS=0; leave off by default at DRAFTS=1 until A/B tested on 128MB L2
if [[ "$DRAFTS" == 0 ]]; then
  export TF_INKLING2_L2_STAGE="${TF_INKLING2_L2_STAGE:-1}"
  export TF_INKLING2_L2_PREFETCH="${TF_INKLING2_L2_PREFETCH:-1}"
fi
# sm_120 Speed Climb Session #1 & #2 verified winners (300W cap, A-B-B-A +14.4% DEC_GEO, +10% Prefill vs untuned):
#   - Patch 0087: fixes Patch 0063 DSpark Q4 non-RoCE OOB bug (Q4=0 stays default: FP8 DSpark +10.7% DEC_GEO on GDDR7)
#   - Patch 0088: TF_KPROF=1 per-kernel CUDA event profiler (zero overhead when unset)
#   - Patch 0089: mix_cl_rows 12->32 on >=96-SM GPUs (eliminates +3.5 ms/round tf_ink2_mix cliff on 2x/3x decode)
#   - Patch 0090: TF_P2P=1 single-host direct CUDA P2P IPC all-gather & 1-round BF16 all-reduce (+4.9% DEC_GEO, +5.7% PF)
#   - Calibrated sm_120+P2P+mix_cl_32 cost tables + DSPARK_GRANT=0/CHANCES=0 (+7.9% DEC_GEO, +28% on C2/C3, +31-43% Sampled)
#   - Reverted: DSPARK_Q4=1 (-9.6% DEC_GEO), NCCL_PROTO=LL (-7% PF), EXL3_PROMPT_128=1 (-7.5% PF), L2_STAGE/PREFETCH (-0.5%), MOE_HALF (-1.1%), EXL3_DEC_SWAP (-1.5%), DSPARK_CALIB (-14%)
export TF_P2P="${TF_P2P:-1}"
export TF_INKLING2_DSPARK_GRANT="${TF_INKLING2_DSPARK_GRANT:-0}"
export TF_INKLING2_DSPARK_CHANCES="${TF_INKLING2_DSPARK_CHANCES:-0}"
# Patch 0091+0097 (EXP-010/030/116 Anchor-Protected Dual-Threshold FREE_RIDE): SWA k_min=1/p_core=65%, Anchor (global+L0+L47) k_min=6/p_core=90%, RENORM=0
# (+2.18% A-B-B-A agentic GEO_ALL, +3.64% diff_patch, +3.0% C2, eval_suite 3x=342, Math 90%/Code 100%/Hard20 17/20/170k Needle PASS; =0 bit-exact)
export TF_INKLING2_FREE_RIDE="${TF_INKLING2_FREE_RIDE:-1}"
export TF_INKLING2_FREE_RIDE_KMIN="${TF_INKLING2_FREE_RIDE_KMIN:-1}"
export TF_INKLING2_FREE_RIDE_PCORE="${TF_INKLING2_FREE_RIDE_PCORE:-65}"
export TF_INKLING2_FREE_RIDE_GKMIN="${TF_INKLING2_FREE_RIDE_GKMIN:-6}"
export TF_INKLING2_FREE_RIDE_GPCORE="${TF_INKLING2_FREE_RIDE_GPCORE:-90}"
export TF_INKLING2_FREE_RIDE_RENORM="${TF_INKLING2_FREE_RIDE_RENORM:-0}"
export TF_INKLING2_FREE_RIDE_B1="${TF_INKLING2_FREE_RIDE_B1:-0}"
export TF_INKLING2_MXFP8_CACHE="${TF_INKLING2_MXFP8_CACHE:-1}"
# Patch 0094 (EXP-031 JSON-DUAL-SAM16): window_rows=16 + dual raw/JSON-escaped copy proposer (+42.5% agentic, +51.0% JSON tool calls, 9/9 bit-exact)
export TF_INKLING2_COPY_DRAFTS="${TF_INKLING2_COPY_DRAFTS:-1}"
export TF_INKLING2_JSON_COPY="${TF_INKLING2_JSON_COPY:-1}"
# Patch 0098 (EXP-193 DIFF-MIRROR): pure-CPU unified-diff shadow suffix proposer (context ' ' + deleted '-', +49.7% A-B-B-A diff_patch, +9.66% GEO_ALL, 0 GPU sync)
export TF_INKLING2_DIFF_MIRROR="${TF_INKLING2_DIFF_MIRROR:-1}"
# Patch 0095 (EXP-009 ANCHOR2 2.25bpp KV): Page-0 BF16 + 64-tok FP8 Anchor + 2-bit WHT global KV (-4.48 GiB VRAM, PF +2.2-2.6%, Math 90%/Code 100%/135k Needle PASS)
export TF_INKLING2_KV_ANCHOR2="${TF_INKLING2_KV_ANCHOR2:-1}"
# Patch 0096 (EXP-042-Norm + EXP-069 Tier-A): Global-Boundary-Protected Tier-A ||x||_2 long-prefill (>=256 rows) MoE skip
# TIERA=2: L12..16=40%, L18..22 & L24..28=55%, L30..34=45%, L36..40=30%, 0% on all global/AttnRes boundaries (i%6==5)
# (+10.8% PF32k vs SKIP=0, +3.4% vs uniform 35%, Math 90%/Code 100%/Hard20 17/20/64k+135k Needles PASS; TIERA=0,SKIP=0 bit-exact)
export TF_INKLING2_PREFILL_MOE_SKIP="${TF_INKLING2_PREFILL_MOE_SKIP:-0}"
export TF_INKLING2_PREFILL_MOE_SKIP_TIERA="${TF_INKLING2_PREFILL_MOE_SKIP_TIERA:-2}"
export TF_INKLING2_PREFILL_MOE_SKIP_LO="${TF_INKLING2_PREFILL_MOE_SKIP_LO:-12}"
export TF_INKLING2_PREFILL_MOE_SKIP_HI="${TF_INKLING2_PREFILL_MOE_SKIP_HI:-35}"
export TF_INKLING2_LONE_COSTS="${TF_INKLING2_LONE_COSTS-1:9.1,2:12.0,3:12.9,4:13.4,5:14.2,6:15.2,7:16.0,8:17.8}"
export TF_INKLING2_SHARED_COSTS="${TF_INKLING2_SHARED_COSTS-1:9.1,2:12.0,3:12.9,4:13.4,5:14.2,6:15.2,7:16.0,8:17.8,12:20.5,16:25.8,20:30.2,24:34.8,28:39.2,32:43.8}"
export NCCL_MIN_NCHANNELS="${NCCL_MIN_NCHANNELS:-8}"
export NCCL_MAX_NCHANNELS="${NCCL_MAX_NCHANNELS:-8}"

[[ -d "$MODEL_DIR" ]] || { echo "ERROR: MODEL_DIR not found: $MODEL_DIR" >&2; exit 1; }
mkdir -p "$LOG_DIR" "$KERNEL_CACHE"

if docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
  docker rm -f "$CONTAINER_NAME" >/dev/null
fi

cat > "$LOG_DIR/runner.sh" <<'RUNNER'
#!/usr/bin/env bash
set -u
IFS=, read -r -a devs <<< "$RANK_DEVICES"
world=${#devs[@]}
visible() { local d out=${devs[$1]}; for d in "${devs[@]}"; do [[ "$d" == "${devs[$1]}" ]] || out+=",$d"; done; printf '%s' "$out"; }
declare -a pids=()
stop_ranks() {
  kill -TERM "${pids[0]}" 2>/dev/null || true
  for _ in $(seq 1 100); do kill -0 "${pids[0]}" 2>/dev/null || break; sleep 0.1; done
  kill -TERM "${pids[@]}" 2>/dev/null || true
  sleep 1
  kill -KILL "${pids[@]}" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap 'stop_ranks; exit 143' TERM INT
printf '[runner] %s ranks on GPUs %s; %s\n' "$world" "$RANK_DEVICES" "$(tensorfold-native --version 2>&1)" | tee -a /logs/rank0.log
for (( rank = world - 1; rank >= 1; rank-- )); do
  env CUDA_VISIBLE_DEVICES="$(visible "$rank")" TF_CUDA_DEVICE=0 \
      TF_INKLING2_RANK="$rank" TF_INKLING2_WORLD="$world" \
      tensorfold-native serve /model "$@" > "/logs/rank$rank.log" 2>&1 &
  pids[rank]=$!
done
env CUDA_VISIBLE_DEVICES="$(visible 0)" TF_CUDA_DEVICE=0 \
    TF_INKLING2_RANK=0 TF_INKLING2_WORLD="$world" \
    tensorfold-native serve /model "$@" > >(tee -a /logs/rank0.log) 2>&1 &
pids[0]=$!
wait -n "${pids[@]}"
code=$?
stop_ranks
exit "$code"
RUNNER
chmod +x "$LOG_DIR/runner.sh"

SERVE_ARGS=(
  --name "$SERVED_NAME" --host "$HOST" --port "$PORT"
  --context "$CONTEXT" --parallel "$PARALLEL" --max-tokens "$MAX_TOKENS"
  --kv-cache "$KV_DTYPE" --no-update-check
)
[[ "$THINKING" == 1 ]] && SERVE_ARGS+=(--thinking) || SERVE_ARGS+=(--no-thinking)
[[ "$DRAFTS" == 1 ]] && SERVE_ARGS+=(--drafter /model) || SERVE_ARGS+=(--no-drafts)
[[ "$VISION" == 1 ]] && SERVE_ARGS+=(--vision)

# Forward all TF_INKLING2_*, TENSORFOLD_*, TF_REASONING_*, TF_TOOL_CALL_*, TF_ROCE env overrides cleanly
ENV_ARGS=(
  -e "RANK_DEVICES=0,1"
  -e "NCCL_COMM_ID=127.0.0.1:$NCCL_PORT"
  -e "NCCL_IB_DISABLE=1"
  -e "NCCL_P2P_LEVEL=SYS"
  -e "NCCL_SOCKET_IFNAME=lo"
  -e "TF_ROCE=$TF_ROCE"
)
for v in TF_P2P TF_P2P_DMA TF_KPROF TF_GRAPH_CACHE TF_TIMING TF_SHARED_PRICE_LOG TF_EXL3_PDL NCCL_PROTO NCCL_MIN_NCHANNELS NCCL_MAX_NCHANNELS NCCL_ALGO NCCL_P2P_DISABLE; do
  [[ -n "${!v:-}" ]] && ENV_ARGS+=(-e "$v=${!v}")
done
while IFS='=' read -r name _; do
  [[ "$name" == TF_INKLING2_RANK || "$name" == TF_INKLING2_WORLD ]] && continue
  ENV_ARGS+=(-e "$name")
done < <(env | grep -E '^(TENSORFOLD|TF_INKLING2|TF_REASONING|TF_TOOL_CALL|TF_KPROF)_[A-Z0-9_]+=' || true)

docker run -d --name "$CONTAINER_NAME" \
  --init --restart=unless-stopped \
  --gpus "\"device=$GPUS\"" --ipc=host --network host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  "${ENV_ARGS[@]}" \
  -v "$MODEL_DIR:/model:ro" \
  -v "$KERNEL_CACHE:/cache/nv" \
  -v "$LOG_DIR:/logs" \
  --entrypoint /logs/runner.sh \
  "$IMAGE" "${SERVE_ARGS[@]}" "$@"

echo "Started $CONTAINER_NAME on http://127.0.0.1:$PORT (logs: $LOG_DIR/rank0.log, rank1.log)"
