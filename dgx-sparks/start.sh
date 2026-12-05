#!/usr/bin/env bash
# Serve Inkling-2-Small (default: EXL3-2.55bpw-g28; DERISKED=1 loads Derisked EXL3-2.55bpw-s28; MODEL_DIR overrides) on NVIDIA DGX Spark with
# TensorFold (tensorfold-native): TP=2 on spark1 + spark2 by default, TP=4 on spark1..spark4 with TP=4 ./start.sh.
# spark1 (rank 0) serves the OpenAI-compatible API and exports the local checkpoint over read-only NFSv4.2 on ConnectX-7;
# the workers (spark2, or spark2..spark4) mount the weights over NFS and follow rank 0 over NCCL/RoCE.
# A TP=2 start never touches spark3 or spark4.
#
# Usage: ./start.sh [restart] [extra tensorfold-native serve args]
#   ./start.sh                           # TP=2, 262,144-token window, 2 concurrent streams, vision on
#   TP=4 ./start.sh                      # TP=4 on spark1..spark4, 4 concurrent streams
#   ./start.sh restart                   # stop this TP's ranks, then start again
#   CONTEXT=131072 PARALLEL=4 ./start.sh restart
#   VISION=0 ./start.sh restart          # text only
#   DRY_RUN=1 ./start.sh                 # print the commands and exit without changing anything
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh
source ./scripts/tp4.sh

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }
# EXL3 boots are slow (222,602 per-expert tensors sliced on the host; the 4bpw quant took 38-80 min), so 90 min.
if [[ "$QUANT_KIND" == NVFP4 ]]; then WAIT_TIMEOUT="${WAIT_TIMEOUT:-3600}"; else WAIT_TIMEOUT="${WAIT_TIMEOUT:-5400}"; fi
MODE=start
case "${1:-}" in
  restart) MODE=restart; shift ;;
  help) usage; exit 0 ;;
esac
for arg in "$@"; do [[ "$arg" == -h || "$arg" == --help ]] && { usage; exit 0; }; done

[[ "$TP" == 2 || "$TP" == 4 ]] || die "This recipe runs TP=2 (spark1, spark2) or TP=4 (spark1..spark4), not TP=$TP"
[[ "$CONTEXT" =~ ^[1-9][0-9]*$ && "$CONTEXT" -le 1048576 ]] || die "CONTEXT must be 1..1048576, not $CONTEXT"
[[ "$PARALLEL" =~ ^([1-9]|1[0-6])$ ]] || die "PARALLEL must be 1..16, not $PARALLEL"
[[ "$MAX_TOKENS" =~ ^[1-9][0-9]*$ ]] || die "MAX_TOKENS must be a positive integer, not $MAX_TOKENS"
for v in THINKING DRAFTS VISION VISION_URLS; do [[ "${!v}" =~ ^[01]$ ]] || die "$v must be 0 or 1, not ${!v}"; done
[[ -z "$REASONING_EFFORT" || "$REASONING_EFFORT" =~ ^(none|minimal|low|medium|high|xhigh|max|0(\.[0-9]+)?)$ ]] ||
  die "REASONING_EFFORT must be none/minimal/low/medium/high/xhigh/max or 0..0.99, not $REASONING_EFFORT"
DRY=0; [[ "${DRY_RUN:-0}" == 1 ]] && DRY=1

SERVE_ARGS=(--context "$CONTEXT" --parallel "$PARALLEL" --max-tokens "$MAX_TOKENS"
            --temperature "$TEMPERATURE" --top-p "$TOP_P" --top-k "$TOP_K" --no-update-check)
if [[ "$THINKING" == 1 ]]; then SERVE_ARGS+=(--thinking); else SERVE_ARGS+=(--no-thinking); fi
[[ -z "$REASONING_EFFORT" ]] || SERVE_ARGS+=(--reasoning-effort "$REASONING_EFFORT")
# DRAFTS=1: the checkpoint's DSpark head (mtp.safetensors) drafts on rank 0 (patch 0006); DRAFTS=0: plain decode.
if [[ "$DRAFTS" == 1 ]]; then SERVE_ARGS+=(--drafter "$MODEL_MOUNT"); else SERVE_ARGS+=(--no-drafts); fi
if [[ "$VISION" == 1 ]]; then
  SERVE_ARGS+=(--vision)
  [[ "$VISION_URLS" == 1 ]] && SERVE_ARGS+=(--vision-urls)
  [[ -z "$VISION_MAX_IMAGES" ]] || SERVE_ARGS+=(--vision-max-images "$VISION_MAX_IMAGES")
  [[ -z "$VISION_IMAGE_TOKENS" ]] || SERVE_ARGS+=(--vision-image-tokens "$VISION_IMAGE_TOKENS")
fi
[[ "$KV_DTYPE" =~ ^(bf16|fp8|int4)$ ]] || die "KV_DTYPE must be bf16, fp8 or int4, not $KV_DTYPE"
[[ "$KV_DTYPE" == bf16 ]] || SERVE_ARGS+=(--kv-cache "$KV_DTYPE")
USER_ARGS=("$@")
arg_value() {
  local flag=$1 value="" i
  local -a all=("${SERVE_ARGS[@]}" "${USER_ARGS[@]}")
  for (( i = 0; i < ${#all[@]}; i++ )); do
    case "${all[i]}" in
      "$flag") value="${all[i + 1]:-}" ;;
      "$flag="*) value="${all[i]#*=}" ;;
    esac
  done
  echo "$value"
}

API_HOST="$HOST"; [[ "$HOST" == 0.0.0.0 || "$HOST" == "::" ]] && API_HOST=127.0.0.1
[[ "$API_HOST" == *:* ]] && API_HOST="[$API_HOST]"
URL="http://$API_HOST:$PORT"
running() { [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" == true ]]; }
served_name() {
  curl -s --max-time 5 "$URL/v1/models" 2>/dev/null |
    python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null
}

B=$'\033[1m'; M=$'\033[1;35m'; G=$'\033[1;32m'; D=$'\033[2m'; R=$'\033[0m'
[[ -t 1 ]] || { B=; M=; G=; D=; R=; }
source ./scripts/banner.sh
echo
banner
printf '\n%s  Mia'"'"'s TensorFold TP=%s Start Script (NFS)%s\n' "$M" "$TP" "$R"
printf '%s  %s · TP=%s (%s, %s) · %s at once · %s-token window · port %s%s\n\n' "$D" "$MODEL_LABEL" \
  "$TP" "$(hostname)" "$(active_workers ', ')" "$(arg_value --parallel)" "$(arg_value --context)" "$PORT" "$R"
STEPS=5
step() { printf '%s[%s/%s]%s %s%s%s\n' "$M" "$1" "$STEPS" "$R" "$B" "$2" "$R"; }

command -v docker >/dev/null || die "docker is not installed"
mkdir -p "$KERNEL_CACHE" "$STATE_DIR" "$LOG_DIR"
exec 8>"$STATE_DIR/start.lock"
flock -n 8 || die "another ./start.sh is already running; wait for it to finish"
(( DRY )) && log "DRY_RUN=1: printing the commands; nothing is stopped or started"

if (( ! DRY )) && [[ "$MODE" == start ]] && running; then
  log "$CONTAINER_NAME is already running (TP=$(cat "$STATE_DIR/launched_tp" 2>/dev/null || echo ?), model: $(served_name || echo "not answering yet"), port $PORT): nothing to do."
  log "Use ./start.sh restart (TP=2) or TP=4 ./start.sh restart (TP=4) to restart it, or ./stop.sh to stop it."
  exit 0
fi

step 1 "Setup: image, checkpoint, workers & NFS"
if [[ "${PREPARE:-auto}" == 1 || ( "${PREPARE:-auto}" != 0 && "$(prepared_state 2>/dev/null)" != "$(cat "$PREPARED_MARKER" 2>/dev/null)" ) ]]; then
  if (( DRY )); then log "DRY_RUN: scripts/prepare.sh would run now"
  else
    log "Running scripts/prepare.sh"
    ./scripts/prepare.sh
  fi
else
  log "Ready: $IMAGE (patches $(image_hash)) and $MODEL_DIR"
fi
have_image=1
docker image inspect "$IMAGE" >/dev/null 2>&1 || { have_image=0; (( DRY )) && warn "image $IMAGE missing" || die "image $IMAGE missing"; }
KCACHE=$(docker image inspect -f '{{index .Config.Labels "tf.patches"}}' "$IMAGE" 2>/dev/null || true)
[[ "$KCACHE" =~ ^[0-9a-f]{12}$ ]] || KCACHE=$(image_hash)
[[ -f "$MODEL_DIR/config.json" && -f "$MODEL_DIR/model.safetensors.index.json" ]] || { (( DRY )) && warn "checkpoint missing in $MODEL_DIR" || die "checkpoint missing in $MODEL_DIR"; }

step 2 "Checks: arguments, previous server, port, memory, CX7 fabric"
if (( have_image )); then
  code=0
  docker run --rm --network none --entrypoint /opt/tensorfold/native/bin/tensorfold-native "$IMAGE" \
    serve /nonexistent/argument-check --name "$SERVED_NAME" --host "$HOST" --port "$PORT" "${SERVE_ARGS[@]}" "${USER_ARGS[@]}" \
    >/dev/null 2>"$STATE_DIR/args.err" || code=$?
  if (( code == 2 )) || ! grep -q 'neither a directory' "$STATE_DIR/args.err"; then
    if (( DRY )); then warn "DRY_RUN: tensorfold-native rejects these arguments: $(grep -v '^usage:' "$STATE_DIR/args.err" | tail -1)"
    else cat "$STATE_DIR/args.err" >&2; die "tensorfold-native serve rejects these arguments; nothing was changed"; fi
  fi
fi
# Only this TP's ranks are stopped here (a TP=2 start leaves spark3/spark4 alone); ./stop.sh alone cleans all four.
last_tp=$(cat "$STATE_DIR/launched_tp" 2>/dev/null || true)
if [[ "$last_tp" =~ ^[0-9]+$ ]] && (( last_tp > TP )); then
  warn "the last launch was TP=$last_tp; its ranks beyond $(active_workers ', ') are not stopped by a TP=$TP start. Run ./stop.sh to clean all of spark1..spark4."
fi
if (( ! DRY )); then
  STOP_WORKERS=active ./stop.sh
fi
if ss -ltn "sport = :$PORT" 2>/dev/null | grep -q LISTEN; then
  if (( DRY )); then log "DRY_RUN: port $PORT is in use"
  else die "port $PORT is already in use"; fi
fi

tp4_probe_workers
tp4_detect_links
tp4_prepare_worker_weights

need_gib=${MEM_NEED_GIB:-$(mem_need_gib "$(arg_value --context)")}
avail_gb=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
if (( avail_gb >= need_gib )); then
  log "Rank 0 ($(hostname)): ${avail_gb} GiB MemAvailable (needs ~${need_gib} GiB)"
else
  msg="rank 0 ($(hostname)) has only ${avail_gb} GiB MemAvailable; needs ~${need_gib} GiB"
  if (( DRY )) || [[ "${MEM_CHECK:-1}" == 0 ]]; then warn "$msg"; else die "$msg (MEM_CHECK=0 starts anyway)"; fi
fi
tp4_check_worker_memory "$need_gib"

ENV_ARGS=()
while IFS='=' read -r name _; do
  [[ "$name" == TENSORFOLD_API_KEY || "$name" == TF_INKLING2_RANK || "$name" == TF_INKLING2_WORLD ]] && continue
  ENV_ARGS+=(-e "$name=${!name}")
done < <(env | grep -E '^(TENSORFOLD|TF_INKLING2|TF_REASONING|TF_TOOL_CALL)_[A-Z0-9_]+=' || true)
KEY_ARGS=(); [[ -z "${TENSORFOLD_API_KEY:-}" ]] || { export TENSORFOLD_API_KEY; KEY_ARGS=(-e TENSORFOLD_API_KEY); }

RUN_ARGS=(--gpus all --ipc=host --network host --shm-size 16g --cap-add IPC_LOCK
          --ulimit memlock=-1 --ulimit stack=67108864 --ulimit core=0)
[[ ! -e /dev/infiniband ]] || RUN_ARGS+=(--device /dev/infiniband)

RUN_LOG_DIR="$LOG_DIR/run-$(date -u +%Y%m%dT%H%M%SZ)-$$"
if (( ! DRY )); then
  mkdir -p "$RUN_LOG_DIR" "$KERNEL_CACHE/$KCACHE" "$KERNEL_CACHE/home"
  ln -sfn -- "$RUN_LOG_DIR" "$LOG_DIR/current"
  echo "$TP" > "$STATE_DIR/launched_tp" # read by the next start (stale-rank warning); cleared by a full ./stop.sh
fi

launch_order=""; for i in $(worker_ids | sort -rn); do launch_order+="${launch_order:+, }$i ($(whost "$i"))"; done
step 3 "Launch: rank$( (( TP > 2 )) && echo s) $launch_order, then rank 0 on $(hostname)"
for i in $(worker_ids | sort -rn); do
  tp4_rank_env "$i"
  tp4_worker_mounts "$i" "$KCACHE"
  wcmd=(docker run -d --name "$CONTAINER_NAME" --init --restart=no
        "${RUN_ARGS[@]}"
        ${ENV_ARGS[@]+"${ENV_ARGS[@]}"} "${RANK_ENV[@]}"
        "${WMOUNTS[@]}"
        "$IMAGE"
        tensorfold-native serve "$MODEL_MOUNT" --name "$SERVED_NAME" --host "$HOST" --port "$PORT"
        "${SERVE_ARGS[@]}" ${USER_ARGS[@]+"${USER_ARGS[@]}"})
  if (( DRY )); then
    printf '[dry-run rank %s on %s]\n  %s\n' "$i" "$(whost "$i")" "$(printf '%q ' "${wcmd[@]}" | sed 's/ $//')"
  else
    wssh_n "$i" mkdir -p "${WORKER_CACHE[i]}/$KCACHE" "${WORKER_CACHE[i]}/home" || die "Could not create cache dir on $(whost "$i")"
    wssh_n "$i" "${wcmd[@]}" >/dev/null || { STOP_WORKERS=active ./stop.sh >/dev/null 2>&1 || true; die "Failed to start rank $i on $(whost "$i")"; }
    log "Started rank $i on $(whost "$i")"
  fi
done

tp4_rank_env 0
# RANK0_PREFIX: words put before rank 0's command inside its container, for profiling (unset by default), e.g.
# RANK0_PREFIX="nsys launch --trace=cuda,nvtx --cuda-graph-trace=node --session-new=tf" then
# docker exec inkling2-small-tf nsys start --session=tf -o /cache/prof ... nsys stop --session=tf.
# The host's RmProfilingAdminOnly=1 makes CUPTI need CAP_SYS_ADMIN, granted to rank 0 only while profiling.
read -r -a RANK0_PRE <<< "${RANK0_PREFIX:-}"
RANK0_CAPS=(); [[ -n "${RANK0_PREFIX:-}" ]] && RANK0_CAPS=(--cap-add SYS_ADMIN)
here_cmd=(docker run -d --name "$CONTAINER_NAME" --init --restart=no
          "${RUN_ARGS[@]}" ${RANK0_CAPS[@]+"${RANK0_CAPS[@]}"}
          ${ENV_ARGS[@]+"${ENV_ARGS[@]}"} ${KEY_ARGS[@]+"${KEY_ARGS[@]}"} "${RANK_ENV[@]}"
          -v "$MODEL_DIR":"$MODEL_MOUNT":ro
          -v "$KERNEL_CACHE/$KCACHE":/cache
          -v "$KERNEL_CACHE/home":/cache/home
          "$IMAGE" ${RANK0_PRE[@]+"${RANK0_PRE[@]}"}
          tensorfold-native serve "$MODEL_MOUNT" --name "$SERVED_NAME" --host "$HOST" --port "$PORT"
          "${SERVE_ARGS[@]}" ${USER_ARGS[@]+"${USER_ARGS[@]}"})
if (( DRY )); then
  printf '[dry-run rank 0 on %s]\n  %s\n' "$(hostname)" "$(printf '%q ' "${here_cmd[@]}" | sed 's/ $//')"
  exit 0
fi
"${here_cmd[@]}" >/dev/null || { STOP_WORKERS=active ./stop.sh >/dev/null 2>&1 || true; die "Failed to start rank 0 on $(hostname)"; }
log "Started rank 0 on $(hostname) (logs: $RUN_LOG_DIR)"

if [[ "${FOREGROUND:-0}" == 1 ]]; then
  trap 'STOP_WORKERS=active ./stop.sh; exit 130' INT TERM
  docker logs -f "$CONTAINER_NAME" || true
  exit "$(docker inspect -f '{{.State.ExitCode}}' "$CONTAINER_NAME" 2>/dev/null || echo 1)"
fi

step 4 "Loading: ~${WEIGHTS_GIB} GiB/rank (workers over NFS) + NCCL TP=$TP init"
NOISE='^\s*$|^=+$|^== PyTorch ==|^NVIDIA Release|Copyright|All rights reserved|PyTorch Version|Various files include|NOTE: CUDA Forward|Using CUDA|cuda-compatibility|Container image|^\[tensorfold\] [^ ]+ "GET /(health|v1/models|models|metrics|stats|slots)[ ?]'
docker logs -f "$CONTAINER_NAME" > >(grep --line-buffered -v -E "$NOISE" | sed -u "s/^/  ${D}│${R} /") 2>&1 &
LOGS_PID=$!
trap 'kill $LOGS_PID 2>/dev/null || true' EXIT

fail() {
  kill $LOGS_PID 2>/dev/null || true
  sleep 0.5
  tp4_collect_logs "$RUN_LOG_DIR"
  printf '\n%s── last rank 0 log lines ──%s\n' "$D" "$R"
  tail -n 30 "$RUN_LOG_DIR/rank0.log" 2>/dev/null | sed 's/^/  │ /'
  die "$1 (full rank logs in $RUN_LOG_DIR/rank*.log)"
}

start=$SECONDS
next_beat=30
until curl -sf --max-time 5 "$URL/health" >/dev/null 2>&1; do
  running || fail "rank 0 exited (code $(docker inspect -f '{{.State.ExitCode}}' "$CONTAINER_NAME")) before ready"
  if (( (SECONDS - start) % 30 < 3 )); then
    for i in $(worker_ids); do
      wrun=$(wssh_n "$i" docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null || echo dead)
      [[ "$wrun" == true ]] || fail "rank $i on $(whost "$i") stopped running ($wrun)"
    done
  fi
  (( SECONDS - start < WAIT_TIMEOUT )) || fail "not ready after ${WAIT_TIMEOUT}s"
  if (( SECONDS - start >= next_beat )); then
    a=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
    printf '  %s⋯ %ss elapsed (rank 0: %s GiB free; first boot hashes ~%s GiB over NFS)%s\n' "$D" "$((SECONDS - start))" "$a" "$CKPT_GIB" "$R"
    next_beat=$((next_beat + 30))
  fi
  sleep 3
done
kill $LOGS_PID 2>/dev/null || true
sleep 0.3
LOADED_S=$((SECONDS - start))
log "Cluster ready after ${LOADED_S}s"

step 5 "Smoke test: one chat completion"
SERVED=$(served_name || echo "$SERVED_NAME")
body="{\"model\": \"$SERVED\", \"max_tokens\": 256, \"temperature\": 0, \"chat_template_kwargs\": {\"reasoning_effort\": \"none\"}, \"messages\": [{\"role\": \"user\", \"content\": \"Reply with OK.\"}]}"
if smoke=$(curl -s --max-time 180 "$URL/v1/chat/completions" -H 'Content-Type: application/json' -d "$body" |
           python3 -c 'import json,sys; r = json.load(sys.stdin); m = r["choices"][0]["message"]; c = (m.get("content") or m.get("reasoning") or m.get("reasoning_content") or "").strip(); assert c; print(repr(c[:40]) + ",", r["usage"]["completion_tokens"], "tokens")' 2>/dev/null); then
  log "OK: $smoke"
else
  fail "the smoke test request failed; the server is still running"
fi

IP=$(hostname -I 2>/dev/null | awk '{print $1}')
[[ "$HOST" == 0.0.0.0 || "$HOST" == "::" ]] || IP="$HOST"
printf '\n%s  ✔ %s is now LIVE! on port %s (TP=%s, NFS)%s\n\n' "$G" "$SERVED" "$PORT" "$TP" "$R"
cat <<EOF
    API      http://${IP:-<spark-address>}:$PORT/v1   (model: $SERVED)
    Cluster  $(hostname) (rank 0, NFS server) + $(active_workers ', ') (rank$( (( TP > 2 )) && echo s) 1$( (( TP > 2 )) && echo "-$((TP - 1))"), NFS)
    Loaded   in ${LOADED_S}s
    Model    $MODEL_DIR ($QUANT_LABEL)
    Window   $(arg_value --context) tokens · $(arg_value --parallel) at once · vision=$VISION · drafts $(drafts_label)
    Logs     docker logs -f $CONTAINER_NAME  (or $LOG_DIR/current/rank*.log)
    Restart  $( [[ "$TP" == 4 ]] && echo "TP=4 ./start.sh" || echo ./start.sh ) restart
    Stop     ./stop.sh   (all of spark1..spark4)

EOF
