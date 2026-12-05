# Multi-node helpers for spark1 (rank 0) + the active workers (TP=2: spark2; TP=4: spark2..spark4):
# SSH reachability, ConnectX-7 RoCE discovery, image shipping, read-only NFS Docker volumes + st_dev pinning, and logs.
# Every helper here walks worker_ids, i.e. only the TP-1 active workers; stop.sh walks all_worker_ids instead.
[[ "${_INK2_TP4_LOADED:-0}" == 1 ]] && return 0
_INK2_TP4_LOADED=1

worker_ids() { active_worker_ids; }
wtarget() {
  local v="WORKER$1"
  printf '%s' "${!v}"
}
whost() {
  local t
  t=$(wtarget "$1")
  printf '%s' "${t#*@}"
}

SSH_ALIVE='-o ServerAliveInterval=15 -o ServerAliveCountMax=4'
wssh_n() {
  local i=$1 a remote=''
  shift
  for a in "$@"; do
    case "$a" in '$HOME'|'$HOME'/*) remote+=" \"$a\"" ;; *) remote+=" $(printf '%q' "$a")" ;; esac
  done
  # shellcheck disable=SC2086
  timeout -k 10 "$REMOTE_TIMEOUT" ssh $SSH_OPTS $SSH_ALIVE -- "$(wtarget "$i")" "$remote"
}
# shellcheck disable=SC2086
wsh_n() { timeout -k 10 "$REMOTE_TIMEOUT" ssh $SSH_OPTS $SSH_ALIVE -- "$(wtarget "$1")" bash -s <<< "$2"; }
wfn_n() {
  local i=$1
  shift
  local -a names=()
  while (( $# )) && [[ "$1" != -- ]]; do names+=("$1"); shift; done
  shift || true
  wsh_n "$i" "$(declare -f "${names[@]}"); $*"
}

declare -a WORKER_HOME=() WORKER_NAME=() WORKER_CACHE=()
tp4_nvidia_ready() {
  local runtimes
  runtimes=$(wssh_n "$1" docker info --format '{{json .Runtimes}}' 2>/dev/null || true)
  [[ "$runtimes" != *'"nvidia"'* ]] || return 0
  wssh_n "$1" test -x /usr/bin/nvidia-container-runtime-hook >/dev/null 2>&1 && return 0
  wssh_n "$1" test -x /usr/bin/nvidia-ctk >/dev/null 2>&1 && return 0
  return 1
}

tp4_probe_workers() {
  local i out m home name gpu
  for i in $(worker_ids); do
    out=$(wssh_n "$i" sh -c 'printf "%s %s %s\n" "$(uname -m)" "$HOME" "$(hostname)"' 2>/dev/null) \
      || die "Cannot reach $(wtarget "$i") (rank $i) over ssh ($SSH_OPTS). Check key-based SSH and WORKER$i."
    read -r m home name <<< "$out"
    [[ "$m" == aarch64 ]] || die "$(whost "$i") reports $m, not aarch64."
    [[ "$home" == /* ]] || die "Could not read HOME on $(whost "$i")."
    wssh_n "$i" docker info >/dev/null 2>&1 || die "$(whost "$i") cannot talk to Docker (is your user in the docker group?)."
    tp4_nvidia_ready "$i" || die "$(whost "$i") has no NVIDIA Container Toolkit runtime."
    gpu=$(wssh_n "$i" nvidia-smi -L 2>/dev/null | head -1) || die "nvidia-smi failed on $(whost "$i")."
    WORKER_HOME[i]=$home
    WORKER_NAME[i]=$name
    WORKER_CACHE[i]="$home/.cache/tensorfold-inkling2-small"
    log "Rank $i: $name ($(whost "$i")) OK — ${gpu%% (UUID*}"
  done
}

tp4_check_worker_memory() {
  local need=$1 i avail
  for i in $(worker_ids); do
    avail=$(wssh_n "$i" awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo 2>/dev/null || echo 0)
    if (( avail >= need )); then
      log "Rank $i ($(whost "$i")): ${avail} GiB MemAvailable (needs ~${need} GiB)"
    else
      local msg="rank $i ($(whost "$i")) has only ${avail} GiB MemAvailable; needs ~${need} GiB"
      if [[ "${DRY_RUN:-0}" == 1 || "${MEM_CHECK:-1}" == 0 ]]; then warn "$msg"; else die "$msg (MEM_CHECK=0 starts anyway)"; fi
    fi
  done
}

# --- image shipping ---------------------------------------------------------------------------------------------------
IMAGE_IDENT='{{.Id}}|{{index .Config.Labels "tf.patches"}}'
image_ident() { docker image inspect -f "$IMAGE_IDENT" "$1" 2>/dev/null || echo missing; }
tp4_image_ident() { wssh_n "$1" docker image inspect -f "$IMAGE_IDENT" "$2" 2>/dev/null || echo missing; }

tp4_ship_image() {
  local i here there rc failed=0
  local -a pids=() ranks=()
  if [[ "${DRY_RUN:-0}" == 1 ]]; then
    for i in $(worker_ids); do log "DRY_RUN: would ensure $IMAGE is on $(whost "$i") (docker save | ssh docker load if missing)"; done
    return 0
  fi
  here=$(image_ident "$IMAGE")
  [[ "$here" != missing ]] || die "Image $IMAGE is not on this Spark; run scripts/prepare.sh --image first."
  for i in $(worker_ids); do
    there=$(tp4_image_ident "$i" "$IMAGE")
    if [[ "$here" == "$there" ]]; then
      log "Rank $i ($(whost "$i")) already has $IMAGE (${here#*|})"
      continue
    fi
    log "Shipping $IMAGE to $(whost "$i") (docker save | ssh docker load, in parallel)..."
    # One subshell per worker; pipefail makes a failure of either docker save or ssh docker load fail the subshell.
    (
      set -o pipefail
      # shellcheck disable=SC2086
      docker save "$IMAGE" | timeout -k 30 "$SHIP_TIMEOUT" ssh $SSH_OPTS $SSH_ALIVE -o Compression=no -- "$(wtarget "$i")" docker load >/dev/null
    ) &
    pids+=($!)
    ranks+=("$i")
  done
  for i in "${!pids[@]}"; do
    if wait "${pids[i]}"; then
      log "Rank ${ranks[i]} ($(whost "${ranks[i]}")) docker load finished"
    else
      rc=$?
      warn "Failed to load $IMAGE on $(whost "${ranks[i]}") (exit $rc). Check disk space and Docker access."
      failed=1
    fi
  done
  (( failed == 0 )) || die "Shipping $IMAGE failed on at least one worker."
  for i in $(worker_ids); do
    there=$(tp4_image_ident "$i" "$IMAGE")
    [[ "$here" == "$there" ]] || die "$(whost "$i") reports ${there} for $IMAGE, not ${here} (rank 0)."
  done
  log "All $TP ranks have identical $IMAGE (${here%%|*} | ${here#*|})"
}

# --- ConnectX-7 RoCE fabric discovery (adapted from GLM-5.3 TP6 recipe) -----------------------------------------------
node_inventory() {
  local n dev hca cidr want idx f u
  echo "default $(ip -o -4 route show default 2>/dev/null | sed -n 's/.* dev \([^ ]*\).*/\1/p' | head -1)"
  [[ -z "${1:-}" ]] || { ip -o -4 route get "$1" >/dev/null 2>&1 && echo "master ok" || echo "master none"; }
  # the interface NCCL's socket bootstrap uses: the one holding MASTER_ADDR (rank 0), else the one routing to it
  if [[ -n "${1:-}" ]]; then
    f=$(ip -o -4 addr show | awk -v a="$1" '{split($4, x, "/"); if (x[1] == a) {print $2; exit}}')
    [[ -n "$f" ]] || f=$(ip -o -4 route get "$1" 2>/dev/null | sed -n 's/.* dev \([^ ]*\).*/\1/p' | head -1)
    if [[ -z "$f" ]]; then echo "bootdev - none"
    elif [[ -d /sys/class/net/$f/wireless ]]; then echo "bootdev $f wireless"
    else echo "bootdev $f $(cat /sys/class/net/"$f"/speed 2>/dev/null || echo 0)"; fi
  fi
  for n in $(for n in /sys/class/net/*; do
               [[ -d $n/device/infiniband ]] || continue
               u=$(ls "$n/device/infiniband_verbs" 2>/dev/null | head -1); u=${u#uverbs}
               [[ "$u" =~ ^[0-9]+$ ]] || u=9999; echo "$u $n"
             done | sort -n | cut -d' ' -f2); do
    dev=${n##*/}
    [[ -d $n/device/infiniband && "$(cat "$n/operstate" 2>/dev/null)" == up ]] || continue
    hca=$(ls "$n/device/infiniband" | head -1)
    for cidr in $(ip -o -4 addr show dev "$dev" | awk '{print $4}'); do
      # shellcheck disable=SC2046
      want=$(printf '0000:0000:0000:0000:0000:ffff:%02x%02x:%02x%02x' $(tr '.' ' ' <<<"${cidr%/*}"))
      idx=-
      for f in /sys/class/infiniband/"$hca"/ports/1/gids/*; do
        [[ "$(cat "$f" 2>/dev/null)" == "$want" ]] || continue
        [[ "$(cat /sys/class/infiniband/"$hca"/ports/1/gid_attrs/types/"${f##*/}" 2>/dev/null)" == *v2* ]] && { idx=${f##*/}; break; }
      done
      echo "$dev $hca $cidr $idx"
    done
  done
}

pair_links() {
  python3 -c '
import ipaddress, sys
nodes, default = {}, {}
for line in sys.stdin:
    f = line.split()
    if len(f) == 3 and f[1] == "default":
        default[int(f[0])] = f[2]
    elif len(f) == 5:
        nodes.setdefault(int(f[0]), []).append((f[1], f[2], ipaddress.ip_interface(f[3]), f[4]))
ranks = [int(x) for x in sys.argv[1:]]
linked = lambda e, others: any(e[2].network == o[2].network for o in others)
for r in ranks:
    used = set()
    for s in ranks:
        if s == r:
            continue
        mine = [e for e in nodes.get(r, []) if linked(e, nodes.get(s, []))]
        if not mine:
            if r < s:
                print("missing", r, s)
            continue
        used.update(id(e) for e in mine)
        if r == 0:
            print("peer", s, min(o[2].ip for o in nodes[s] if linked(o, mine)))
    hcas, gids = [], set()
    for e in nodes.get(r, []):
        if id(e) in used and e[1] not in hcas:
            hcas.append(e[1]); gids.add(e[3])
    print("rank", r, default.get(r) or "-", ",".join(hcas) or "-", gids.pop() if len(gids) == 1 else "-")
' "$@"
}

declare -a NODE_DEV=() NODE_HCAS=() NODE_GID=() LINK_HEAD_ADDR=() LINK_WORKER_ADDR=()
tp4_detect_links() {
  local i r kind a b c d pairs missing='' peer
  local -a inv=()
  if [[ -z "$MASTER_ADDR" ]]; then
    MASTER_ADDR=$(ip -o -4 route show default 2>/dev/null | sed -n 's/.* src \([^ ]*\).*/\1/p' | head -1)
    [[ -n "$MASTER_ADDR" ]] || MASTER_ADDR=$(ip -o -4 addr show dev "$(ip -o -4 route show default 2>/dev/null | sed -n 's/.* dev \([^ ]*\).*/\1/p' | head -1)" 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -1)
    [[ -n "$MASTER_ADDR" ]] || die "MASTER_ADDR is empty and no default route was found; set MASTER_ADDR."
  fi
  inv[0]=$(node_inventory "$MASTER_ADDR")
  for i in $(worker_ids); do
    inv[i]=$(wfn_n "$i" node_inventory -- "node_inventory $(printf '%q' "$MASTER_ADDR")") \
      || die "Could not read rank $i's ($(whost "$i")) ConnectX-7 ports over ssh."
    [[ "${inv[i]}" != *'master none'* ]] \
      || die "$(whost "$i") has no route to MASTER_ADDR=$MASTER_ADDR."
  done
  pairs=$(for r in $(seq 0 $(( TP - 1 ))); do sed "s/^/$r /" <<<"${inv[r]}"; done | pair_links $(seq 0 $(( TP - 1 )))) \
    || die "Could not pair ConnectX-7 links across ranks 0..$((TP - 1))."
  while read -r kind a b c d; do
    case "$kind" in
      rank) NODE_DEV[a]=${SOCKET_IFNAME:-$b}; NODE_HCAS[a]=$c; NODE_GID[a]=$d; [[ "$d" != - ]] || NODE_GID[a]='' ;;
      peer) LINK_WORKER_ADDR[a]=$b ;;
      missing) missing+=" $a-$b" ;;
    esac
  done <<<"$pairs"
  [[ -z "$missing" ]] || die "Some Sparks share no RoCE subnet (ranks$missing): check ConnectX-7 addresses."
  local dev speed
  for r in $(seq 0 $(( TP - 1 ))); do
    read -r _ dev speed < <(grep '^bootdev ' <<<"${inv[r]}" || echo "bootdev - none")
    [[ "$dev" != - ]] || die "Rank $r has no interface toward MASTER_ADDR=$MASTER_ADDR."
    [[ "$speed" != wireless ]] || die "Rank $r reaches MASTER_ADDR=$MASTER_ADDR over Wi-Fi ($dev); use a ConnectX-7 address (default 10.80.0.1)."
    [[ "$speed" =~ ^[0-9]+$ ]] && (( speed >= 1000 )) || die "Rank $r's route to MASTER_ADDR=$MASTER_ADDR is $dev at ${speed} Mb/s."
    NODE_DEV[r]=${SOCKET_IFNAME:-$dev}
  done
  for i in $(worker_ids); do
    peer=${LINK_WORKER_ADDR[i]:-}
    [[ -n "$peer" ]] || peer=$(getent ahostsv4 "$(whost "$i")" | awk 'NR==1{print $1}')
    LINK_HEAD_ADDR[i]=$(ip -o -4 route get "$peer" 2>/dev/null | sed -n 's/.* src \([^ ]*\).*/\1/p' | head -1)
    [[ -n "${LINK_HEAD_ADDR[i]:-}" ]] || die "No route from this Spark to $peer (rank $i)."
  done
  for r in $(seq 0 $(( TP - 1 ))); do
    [[ -n "${NODE_DEV[r]:-}" && "${NODE_DEV[r]}" != - ]] || die "Rank $r has no bootstrap interface; set SOCKET_IFNAME."
    [[ -n "${NODE_HCAS[r]:-}" && "${NODE_HCAS[r]}" != - ]] || die "Rank $r has no RoCE HCA on the shared subnet."
    log "Fabric rank $r: HCAs=${NODE_HCAS[r]} GID=${NODE_GID[r]:-auto} bootstrap=${NODE_DEV[r]}"
  done
  tp4_check_rdma
}

# TF_ROCE=1: the engine's RoCE all-gather opens the HCAs' verbs inside each rank's container, which start.sh runs
# with --device /dev/infiniband, --cap-add IPC_LOCK and --ulimit memlock=-1 (the pinned region it registers). Every
# active rank needs /dev/infiniband/uverbs0; one without it puts the launch on NCCL (TF_ROCE=0) for every rank.
tp4_check_rdma() {
  local i missing=''
  [[ "${TF_ROCE:-0}" == 1 ]] || { log "RoCE all-gather: off (TF_ROCE=${TF_ROCE:-0}): NCCL carries every collective"; return 0; }
  [[ -c /dev/infiniband/uverbs0 ]] || missing+=" 0"
  for i in $(worker_ids); do
    [[ "${DRY_RUN:-0}" == 1 ]] && continue
    wssh_n "$i" test -c /dev/infiniband/uverbs0 >/dev/null 2>&1 || missing+=" $i"
  done
  if [[ -n "$missing" ]]; then
    warn "TF_ROCE=1 but rank(s)$missing have no /dev/infiniband/uverbs0: TF_ROCE=0, NCCL carries every collective."
    TF_ROCE=0
    return 0
  fi
  log "RoCE all-gather: on (TF_ROCE=1, ${TP} ranks): small gathers as RDMA writes on each rank's HCAs, NCCL the rest"
}

# --- NFS weights on workers -------------------------------------------------------------------------------------------
tp4_nfs_server() {
  local v="NFS_SERVER$1"
  printf '%s' "${!v:-${NFS_SERVER:-${LINK_HEAD_ADDR[$1]}}}"
}

tp4_pin_volume() {
  local i=$1 vol=$2 pin="$2-pin" state
  [[ "$TP4_PIN_WEIGHTS" == 1 ]] || return 0
  state=$(wssh_n "$i" docker inspect -f '{{.State.Running}}' "$pin" 2>/dev/null || true)
  [[ "$state" != true ]] || return 0
  [[ -z "$state" ]] || wssh_n "$i" docker rm -f "$pin" >/dev/null 2>&1 || true
  wssh_n "$i" docker run -d --name "$pin" --label tf.recipe=inkling2-small-pin --restart unless-stopped --network none \
    --memory 64m -v "$vol:/w:ro" --entrypoint /usr/bin/sleep "$IMAGE" infinity >/dev/null \
    || { warn "Could not start $pin on $(whost "$i"); checkpoint digest cache may miss across restarts."; return 0; }
  log "Rank $i ($(whost "$i")): $pin pins $vol (stable st_dev for digest cache)"
}

tp4_nfs_volume() {
  local i=$1 vol=$2 path=$3 probe=${4:-config.json} server have
  server=$(tp4_nfs_server "$i")
  [[ -n "$server" ]] || die "No NFS server address for rank $i; set NFS_SERVER."
  if [[ "${DRY_RUN:-0}" == 1 ]]; then
    log "DRY_RUN: on $(whost "$i"): docker volume create --driver local --opt type=nfs --opt device=:$path --opt o=addr=$server,$NFS_OPTS $vol"
    return 0
  fi
  have=$(wssh_n "$i" docker volume inspect -f '{{index .Options "device"}} {{index .Options "o"}}' "$vol" 2>/dev/null || true)
  if [[ -z "$have" ]]; then
    wssh_n "$i" docker volume create --driver local --opt type=nfs --opt "device=:$path" --opt "o=addr=$server,$NFS_OPTS" "$vol" >/dev/null \
      || die "Could not create NFS Docker volume $vol on $(whost "$i")."
  elif [[ "${have%% *}" != ":$path" || "$have" != *"addr=$server,"* ]]; then
    die "$(whost "$i")'s volume $vol points to ${have%% *} (${have#* }), not :$path from $server. Remove it (docker rm -f $vol-pin; docker volume rm $vol)."
  fi
  wssh_n "$i" docker run --rm --network host -v "$vol:/w:ro" --entrypoint /bin/sh "$IMAGE" -c "test -f /w/$probe" >/dev/null 2>&1 \
    || die "$(whost "$i") cannot read $path over NFS from $server (volume $vol). Export $path read-only in /etc/exports on spark1 and run 'sudo exportfs -ra'."
  tp4_pin_volume "$i" "$vol"
  log "Rank $i ($(whost "$i")): NFS OK ($server:$path -> $vol)"
}

tp4_prepare_worker_weights() {
  local i
  for i in $(worker_ids); do
    case "$WORKER_WEIGHTS" in
      nfs)
        tp4_nfs_volume "$i" "$NFS_MODEL_VOLUME" "$NFS_MODEL_PATH" config.json ;;
      check)
        [[ "${DRY_RUN:-0}" == 1 ]] && continue
        wssh_n "$i" test -f "$WORKER_MODEL_DIR/config.json" >/dev/null 2>&1 \
          || die "$(whost "$i") has no checkpoint in $WORKER_MODEL_DIR (WORKER_WEIGHTS=check)."
        log "Rank $i ($(whost "$i")): local checkpoint OK ($WORKER_MODEL_DIR)" ;;
      *) die "WORKER_WEIGHTS must be nfs or check, not $WORKER_WEIGHTS" ;;
    esac
  done
}

# --- per-rank env and mounts ------------------------------------------------------------------------------------------
tp4_rank_env() {
  local r=$1
  RANK_ENV=(
    -e "HOME=/cache/home"
    -e "HF_HUB_OFFLINE=1"
    -e "TENSORFOLD_NO_UPDATE_CHECK=1"
    -e "TENSORFOLD_NO_LIVE=1"
    -e "CUDA_DEVICE_ORDER=PCI_BUS_ID"
    -e "TF_INKLING2_RANK=$r"
    -e "TF_INKLING2_WORLD=$TP"
    -e "NCCL_COMM_ID=$MASTER_ADDR:$NCCL_PORT"
    -e "NCCL_IB_HCA=${NODE_HCAS[r]}"
    -e "NCCL_P2P_DISABLE=1"
    -e "NCCL_SHM_DISABLE=1"
    -e "NCCL_RUNTIME_CONNECT=1"
    -e "NCCL_CUMEM_ENABLE=1"
    -e "NCCL_CUMEM_HOST_ENABLE=0"
    -e "NCCL_MIN_NCHANNELS=$NCCL_CHANNELS"
    -e "NCCL_MAX_NCHANNELS=$NCCL_CHANNELS"
    -e "TF_ROCE=$TF_ROCE"
  )
  RANK_ENV+=(-e "NCCL_SOCKET_IFNAME=${NODE_DEV[r]}") # every rank bootstraps on its route to MASTER_ADDR (CX7)
  [[ -z "${NODE_GID[r]:-}" ]] || RANK_ENV+=(-e "NCCL_IB_GID_INDEX=${NODE_GID[r]}")
  [[ -z "${NCCL_PROTO:-}" ]] || RANK_ENV+=(-e "NCCL_PROTO=$NCCL_PROTO")
}

tp4_worker_mounts() {
  local i=$1 kcache=$2
  WMOUNTS=()
  if [[ "$WORKER_WEIGHTS" == nfs ]]; then
    WMOUNTS+=(-v "$NFS_MODEL_VOLUME:$MODEL_MOUNT:ro")
  else
    WMOUNTS+=(-v "$WORKER_MODEL_DIR:$MODEL_MOUNT:ro")
  fi
  WMOUNTS+=(-v "${WORKER_CACHE[i]}/$kcache:/cache" -v "${WORKER_CACHE[i]}/home:/cache/home")
}

tp4_collect_logs() {
  local dir=$1 i
  mkdir -p "$dir"
  docker logs "$CONTAINER_NAME" > "$dir/rank0.log" 2>&1 || true
  for i in $(worker_ids); do
    wssh_n "$i" docker logs "$CONTAINER_NAME" > "$dir/rank$i.log" 2>&1 || true
  done
}
