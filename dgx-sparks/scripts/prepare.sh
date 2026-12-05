#!/usr/bin/env bash
# Prepare spark1 and the active workers to serve $MODEL_LABEL (default Inkling-2-Small-EXL3-2.55bpw-g28; DERISKED=1 for Derisked) with
# TensorFold (tensorfold-native): TP=2 (default) prepares spark1 + spark2 only, TP=4 prepares spark1..spark4:
#   1. Preflight checks on spark1 (memory, docker, GPU, disk)
#   2. Build $IMAGE from ajensenwaud/TensorFold (PR #4841) + patches/*.patch (TP=4, ModelOpt NVFP4/MXFP8, EXL3 mcg experts)
#      with Zig 0.17.0, embedded CUDA fatbins, libtfgrammar.so (xgrammar v0.2.8), and JPEG/WebP codecs
#   3. Verify the local Inkling-2-Small checkpoint in MODEL_DIR (config.json + every indexed shard): ModelOpt
#      NVFP4/MXFP8, or EXL3 mcg routed experts (2..8 bits per projection) with BF16 dense weights (patch 0008)
#   4. Probe the active workers (TP=2: spark2; TP=4: spark2..spark4), ship $IMAGE if needed, verify read-only NFS mounts
# Usage: ./scripts/prepare.sh [--rebuild] [--image] [--skip-workers]
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh
source ./scripts/tp4.sh

REBUILD=0
IMAGE_ONLY=0
SKIP_WORKERS=0
for arg in "$@"; do
  case "$arg" in
    --rebuild) REBUILD=1 ;;
    --image) IMAGE_ONLY=1 ;;
    --skip-workers) SKIP_WORKERS=1 ;;
    -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
    *) die "unknown argument: $arg" ;;
  esac
done

mkdir -p "$KERNEL_CACHE" "$STATE_DIR"
exec 9>"$STATE_DIR/prepare.lock"
flock -n 9 || die "another prepare.sh is already running; wait for it or stop it"

log "Preflight checks on $(hostname)"
command -v docker >/dev/null || die "docker is not installed"
docker info >/dev/null 2>&1 || die "cannot talk to the docker daemon (is your user in the docker group?)"
if ! command -v nvidia-smi >/dev/null; then warn "nvidia-smi not found"
elif ! nvidia-smi -L >/dev/null 2>&1; then warn "nvidia-smi failed: is the NVIDIA driver working?"; fi

PATCHES_HASH=$(image_hash)
built_hash=$(docker image inspect -f '{{index .Config.Labels "tf.patches"}}' "$IMAGE" 2>/dev/null || true)
free_gb() { df -BG --output=avail "$1" 2>/dev/null | tail -1 | tr -dc '0-9'; }
DOCKER_ROOT=$(docker info -f '{{.DockerRootDir}}' 2>/dev/null || echo /var/lib/docker)
need_img=0; [[ $REBUILD -eq 0 && "$built_hash" == "$PATCHES_HASH" ]] || need_img=$IMAGE_FREE_GB
have=$(free_gb "$DOCKER_ROOT"); have=${have:-0}
(( have >= need_img )) || die "only ${have} GB free under Docker's root ($DOCKER_ROOT); the image needs ~${need_img} GB"
log "Disk: ${have} GB free under Docker's root"

if [[ $REBUILD -eq 1 || "$built_hash" != "$PATCHES_HASH" ]]; then
  docker image inspect "$BASE_IMAGE" >/dev/null 2>&1 && [[ $REBUILD -eq 0 ]] || { log "Pulling base image $BASE_IMAGE"; docker pull "$BASE_IMAGE"; }
  log "Building $IMAGE (TensorFold ${TF_REF:0:12} from $TF_REPO, Zig $ZIG_VERSION, patches $PATCHES_HASH)"
  ctx=$(mktemp -d "$STATE_DIR/build.XXXXXX")
  trap 'rm -rf -- "$ctx"' EXIT
  mkdir -p "$ctx/patches"
  if compgen -G '../patches/*.patch' >/dev/null; then
    cp -- ../patches/*.patch "$ctx/patches/"
  elif compgen -G 'patches/*.patch' >/dev/null; then
    cp -- patches/*.patch "$ctx/patches/"
  fi
  nocache=(); [[ $REBUILD -eq 1 ]] && nocache=(--no-cache)
  # shellcheck disable=SC2086
  docker build ${DOCKER_BUILD_ARGS:-} "${nocache[@]}" -t "$IMAGE" --build-arg BASE_IMAGE="$BASE_IMAGE" \
    --build-arg TF_REPO="$TF_REPO" --build-arg TF_REF="$TF_REF" \
    --build-arg ZIG_VERSION="$ZIG_VERSION" --build-arg ZIG_SHA256="$ZIG_SHA256" \
    --build-arg XGRAMMAR_REPO="$XGRAMMAR_REPO" --build-arg XGRAMMAR_TAG="$XGRAMMAR_TAG" --build-arg XGRAMMAR_REF="$XGRAMMAR_REF" \
    --build-arg PATCHES_HASH="$PATCHES_HASH" \
    -f - "$ctx" <<'DOCKERFILE'
ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:26.07-py3
FROM ${BASE_IMAGE} AS codecs
RUN apt-get update && \
    apt-get install -y --no-install-recommends cmake make && \
    rm -rf /var/lib/apt/lists/* && \
    mkdir -p /opt/codecs/lib /opt/codecs/doc && \
    curl -fsSL --retry 3 -o /tmp/libjpeg-turbo.tar.gz "https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/3.1.4.1/libjpeg-turbo-3.1.4.1.tar.gz" && \
    tar -xzf /tmp/libjpeg-turbo.tar.gz -C /tmp && \
    cmake -S /tmp/libjpeg-turbo-3.1.4.1 -B /tmp/build-jpeg -DCMAKE_BUILD_TYPE=Release -DENABLE_SHARED=ON -DENABLE_STATIC=OFF -DWITH_TURBOJPEG=ON && \
    cmake --build /tmp/build-jpeg --target turbojpeg -j"$(nproc)" && \
    cp -a /tmp/build-jpeg/libturbojpeg.so.0* /opt/codecs/lib/ && \
    cp /tmp/libjpeg-turbo-3.1.4.1/LICENSE.md /opt/codecs/doc/libjpeg-turbo-LICENSE.md && \
    curl -fsSL --retry 3 -o /tmp/libwebp.tar.gz "https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-1.6.0.tar.gz" && \
    tar -xzf /tmp/libwebp.tar.gz -C /tmp && \
    cmake -S /tmp/libwebp-1.6.0 -B /tmp/build-webp -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DWEBP_BUILD_ANIM_UTILS=OFF -DWEBP_BUILD_CWEBP=OFF -DWEBP_BUILD_DWEBP=OFF -DWEBP_BUILD_GIF2WEBP=OFF -DWEBP_BUILD_IMG2WEBP=OFF -DWEBP_BUILD_VWEBP=OFF -DWEBP_BUILD_WEBPINFO=OFF -DWEBP_BUILD_WEBPMUX=OFF -DWEBP_BUILD_EXTRAS=OFF -DWEBP_BUILD_LIBWEBPMUX=OFF && \
    cmake --build /tmp/build-webp --target webpdecoder -j"$(nproc)" && \
    cp -a /tmp/build-webp/libwebpdecoder.so.3* /opt/codecs/lib/ && \
    cp /tmp/libwebp-1.6.0/COPYING /opt/codecs/doc/libwebp-BSD-3-Clause.txt && \
    rm -rf /tmp/libjpeg-turbo* /tmp/build-jpeg /tmp/libwebp* /tmp/build-webp

FROM ${BASE_IMAGE} AS build
ARG ZIG_VERSION
ARG ZIG_SHA256
RUN curl -fsSL -o /tmp/zig.tar.xz "https://ziglang.org/download/${ZIG_VERSION}/zig-aarch64-linux-${ZIG_VERSION}.tar.xz" && \
    echo "${ZIG_SHA256}  /tmp/zig.tar.xz" | sha256sum -c - && \
    mkdir -p /opt/zig && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 && rm /tmp/zig.tar.xz && \
    /opt/zig/zig version
ARG TF_REPO
ARG TF_REF
RUN git init -q /tensorfold && cd /tensorfold && git remote add origin "${TF_REPO}" && \
    git fetch -q --depth 1 origin "${TF_REF}" && git checkout -q --detach FETCH_HEAD && \
    test "$(git rev-parse HEAD)" = "${TF_REF}"
COPY patches /opt/tf-patches
RUN cd /tensorfold && \
    for p in /opt/tf-patches/*.patch; do [ -e "$p" ] || continue; echo "applying $p"; git apply --check "$p" && git apply "$p" || exit 1; done
RUN cd /tensorfold && \
    /opt/zig/zig build -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=fast --prefix /opt/tensorfold \
      -j"$(nproc)" fatbins native && \
    test -x /opt/tensorfold/native/bin/tensorfold-native
ARG XGRAMMAR_REPO
ARG XGRAMMAR_TAG
ARG XGRAMMAR_REF
RUN git clone -q --depth 1 --branch "${XGRAMMAR_TAG}" --recurse-submodules --shallow-submodules "${XGRAMMAR_REPO}" /opt/xgrammar && \
    test "$(git -C /opt/xgrammar rev-parse HEAD)" = "${XGRAMMAR_REF}" && \
    cd /tensorfold && /opt/zig/zig build grammar -Dxgrammar=/opt/xgrammar -Doptimize=ReleaseFast --prefix /opt/tensorfold -j"$(nproc)" && \
    test -s /opt/tensorfold/native/lib/libtfgrammar.so && \
    mkdir -p /opt/tensorfold/share/doc/tensorfold/LICENSES-grammar && \
    cp /opt/xgrammar/LICENSE /opt/tensorfold/share/doc/tensorfold/LICENSES-grammar/xgrammar-Apache-2.0.txt && \
    cp /opt/xgrammar/NOTICE /opt/tensorfold/share/doc/tensorfold/LICENSES-grammar/xgrammar-NOTICE.txt && \
    cp /opt/xgrammar/3rdparty/dlpack/LICENSE /opt/tensorfold/share/doc/tensorfold/LICENSES-grammar/dlpack-Apache-2.0.txt
RUN mkdir -p /opt/tensorfold/share/doc/tensorfold && cd /tensorfold && \
    for f in LICENSE LICENSE.md LICENSES NOTICE THIRD_PARTY_NOTICES.md; do \
      if [ -e "$f" ]; then cp -a "$f" /opt/tensorfold/share/doc/tensorfold/ || exit 1; fi; done

FROM ${BASE_IMAGE}
RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates && \
    rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/tensorfold /opt/tensorfold
COPY --from=codecs /opt/codecs/lib/ /opt/tensorfold/native/lib/
COPY --from=codecs /opt/codecs/doc/ /opt/tensorfold/share/doc/tensorfold/LICENSES-codecs/
RUN ln -s /opt/tensorfold/native/bin/tensorfold-native /usr/local/bin/tensorfold-native
ARG PATCHES_HASH
LABEL tf.patches=${PATCHES_HASH} tf.kernels=embedded
ENV CUDA_CACHE_PATH=/cache/nv
WORKDIR /workspace
DOCKERFILE
  rm -rf -- "$ctx"; trap - EXIT
else
  log "Image $IMAGE already built with patches $PATCHES_HASH"
fi

docker run --rm --network none --entrypoint test "$IMAGE" -x /opt/tensorfold/native/bin/tensorfold-native ||
  die "$IMAGE has no tensorfold-native"
log "Image $IMAGE OK (tensorfold-native + embedded kernels + libtfgrammar.so)"
[[ $IMAGE_ONLY -eq 0 ]] || exit 0

log "Verifying checkpoint at $MODEL_DIR ($MODEL_LABEL)"
CHECK_PY='
import json, os, sys
d = sys.argv[1]
if not os.path.isdir(d):
    sys.exit("directory does not exist")
cfg = json.load(open(os.path.join(d, "config.json")))
if cfg.get("model_type") != "inkling2":
    sys.exit("model_type is %r, not inkling2" % cfg.get("model_type"))
q = cfg.get("quantization_config") or {}
method = str(q.get("quant_method", "")).lower()
if method == "modelopt":
    kind = "ModelOpt %s" % q.get("quant_algo")
elif method == "exl3":
    book = q.get("codebook")
    if book not in ("mcg", "mul1"):
        sys.exit("EXL3 codebook %r: the engine runs mcg (routed experts) or mul1 packs" % book)
    kind = "EXL3 %s %s bpw" % (book, q.get("bits"))
else:
    sys.exit("quant_method %r is neither modelopt nor exl3" % q.get("quant_method"))
t = cfg.get("text_config") or {}
idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))
shards = sorted(set(idx["weight_map"].values()))
bad = [s for s in shards if not os.path.isfile(os.path.join(d, s)) or os.path.getsize(os.path.join(d, s)) == 0]
if bad:
    sys.exit("missing or empty shards: " + ", ".join(bad[:5]))
total_gib = sum(os.path.getsize(os.path.join(d, s)) for s in shards) / (1024 ** 3)
print("inkling2, %s, %d layers, %d experts, %d tensors in %d shards (%.1f GiB)" % (
    kind, t.get("num_hidden_layers", 0), t.get("n_routed_experts", 0),
    len(idx["weight_map"]), len(shards), total_gib))'

if ! info=$(python3 -I -c "$CHECK_PY" "$MODEL_DIR" 2>&1); then
  if [[ "$AUTO_DOWNLOAD" == 1 && -n "${HF_REPO:-}" ]]; then
    log "Checkpoint missing or incomplete at $MODEL_DIR ($info)"
    log "Downloading $HF_REPO -> $MODEL_DIR (~188 GiB)..."
    mkdir -p "$MODEL_DIR"
    have_m=$(free_gb "$MODEL_DIR"); have_m=${have_m:-0}
    (( have_m >= 195 )) || warn "only ${have_m} GB free at $MODEL_DIR; checkpoint is ~188 GiB"
    if command -v hf >/dev/null 2>&1; then
      hf download "$HF_REPO" --local-dir "$MODEL_DIR"
    elif command -v huggingface-cli >/dev/null 2>&1; then
      huggingface-cli download "$HF_REPO" --local-dir "$MODEL_DIR"
    else
      log "Host hf CLI not found; downloading via $IMAGE's huggingface_hub..."
      docker run --rm --network host \
        -u "$(id -u):$(id -g)" \
        -e HF_REPO="$HF_REPO" \
        ${HF_TOKEN:+-e HF_TOKEN} \
        -v "$MODEL_DIR:/dl" \
        --entrypoint python3 "$IMAGE" -c \
        "import os; from huggingface_hub import snapshot_download; snapshot_download(repo_id=os.environ['HF_REPO'], local_dir='/dl')"
    fi
    chmod -R a+rX "$MODEL_DIR" 2>/dev/null || true
    info=$(python3 -I -c "$CHECK_PY" "$MODEL_DIR" 2>&1) || die "checkpoint at $MODEL_DIR still not ready after download: $info"
  else
    die "checkpoint at $MODEL_DIR is not ready: $info (set AUTO_DOWNLOAD=1 or download $HF_REPO manually)"
  fi
fi
log "Checkpoint OK: $info"

if [[ $SKIP_WORKERS -eq 0 ]]; then
  log "Workers for TP=$TP: $(active_workers ', ')"
  tp4_probe_workers
  tp4_detect_links
  tp4_ship_image
  tp4_prepare_worker_weights
fi

prepared_state > "$PREPARED_MARKER"
log "Prepared. Start the TP=$TP cluster with $( [[ "$TP" == 4 ]] && echo "TP=4 ./start.sh" || echo ./start.sh ) (port $PORT)."
