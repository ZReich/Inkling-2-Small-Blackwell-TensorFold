#!/usr/bin/env bash
# Stop the Inkling-2-Small server on spark1 (rank 0) and every worker (spark2..spark4), freeing GPU memory.
# It cleans all of spark1..spark4 whether ./start.sh (TP=2) or TP=4 ./start.sh (TP=4) launched the cluster; a worker
# that does not answer over ssh is reported and skipped.
# Usage: ./stop.sh      Env: CONTAINER_NAME, PORT, STOP_TIMEOUT,
#                       STOP_WORKERS=all (default: spark2..spark4) | active (only the current TP's workers)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh
source ./scripts/tp4.sh

STOP_TIMEOUT="${STOP_TIMEOUT:-30}"
STOP_WORKERS="${STOP_WORKERS:-all}"
case "$STOP_WORKERS" in
  all) ids=$(all_worker_ids) ;;
  active) ids=$(active_worker_ids) ;;
  *) die "STOP_WORKERS must be all or active, not $STOP_WORKERS" ;;
esac

stop_local() {
  if ! docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
    return 0
  fi
  if [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null || true)" == true ]]; then
    log "Stopping $CONTAINER_NAME on $(hostname) (rank 0, up to ${STOP_TIMEOUT}s)"
    docker stop -t "$STOP_TIMEOUT" "$CONTAINER_NAME" >/dev/null 2>&1 || true
  fi
  docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
  log "Stopped and removed $CONTAINER_NAME on $(hostname)"
}

stop_worker() {
  local i=$1 names
  names=$(wssh_n "$i" docker ps -a --format '{{.Names}}' 2>/dev/null) || {
    warn "$(whost "$i") (WORKER$i) did not answer over ssh; skipped"
    return 0
  }
  grep -qx "$CONTAINER_NAME" <<<"$names" || return 0
  log "Stopping $CONTAINER_NAME on $(whost "$i") (rank $i)"
  wssh_n "$i" docker stop -t "$STOP_TIMEOUT" "$CONTAINER_NAME" >/dev/null 2>&1 || true
  wssh_n "$i" docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
  if wssh_n "$i" docker ps -a --format '{{.Names}}' 2>/dev/null | grep -qx "$CONTAINER_NAME"; then
    warn "$CONTAINER_NAME is still present on $(whost "$i")"
    return 1
  fi
  log "Stopped and removed $CONTAINER_NAME on $(whost "$i")"
}

# Stop rank 0 first so followers exit cleanly, then remove the workers' containers (in parallel).
stop_local
pids=()
for i in $ids; do
  stop_worker "$i" &
  pids+=($!)
done
failed=0
for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || failed=1; done
(( failed == 0 )) || die "Could not remove $CONTAINER_NAME on every worker (see warnings above)"
# start.sh records the TP it launched; a full clean forgets it (an active-only stop leaves it for start.sh's warning).
[[ "$STOP_WORKERS" != all ]] || rm -f "$STATE_DIR/launched_tp" 2>/dev/null || true
