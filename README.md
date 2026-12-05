<div align="center">

# Inkling-2-Small on Blackwell (TensorFold)

**Turnkey deployment for 594B `Inkling-2-Small` on `2x RTX PRO 6000 Blackwell (sm_120)` and `2x NVIDIA DGX Spark GB10 (sm_121)` — unified `0001–0099` patch stack**

[2x RTX PRO 6000 Quick Start](#quick-start-2x-rtx-pro-6000-blackwell-sm_120) | [2x DGX Spark Quick Start](#quick-start-2x-nvidia-dgx-spark-gb10-sm_121) | [Unified Patch Stack](#unified-patch-stack-00010099) | [Verify Endpoint](#verify-your-deployment) | [Attribution](#attribution--license)

</div>

---

Turnkey deployment repository for running the 594-billion-parameter **`Inkling-2-Small`** MoE model at full local speed on **both** NVIDIA Blackwell desktop platforms:

1. **`2x NVIDIA RTX PRO 6000 Blackwell Max-Q (sm_120)`** — `192 GiB` GDDR7, locked at `300 W/card`, `2.15 bpw` sensitivity-weighted EXL3, **`1M` context (`512K` & `989K` ~1M Needles PASS!)**, **`370.5–375.6 tok/s` agentic `GEO_ALL`**, **`384.2 tok/s` `GEO_JSON`** (`525–565` single-stream), **`346.1 tok/s` `diff_patch`** (`372.5` Zig), **`422.5 tok/s` `C3`**, **`9,758 tok/s` PF16k / `9,792 tok/s` PF32k**.
2. **`2x NVIDIA DGX Spark GB10 (sm_121)`** — `256 GB` unified LPDDR5X over `200 GbE` RoCE v2, `2.55 bpw` EXL3, **`1M` context (`4.0x` stock, `512K` & `981K` ~1M Needles PASS!)**, **`113.2 tok/s` `GEO_JSON` (`+57.2%` vs stock)**, **`104.1 tok/s` `C3` at 1M (`105.2` pk)**, **`102.9 tok/s` `diff_patch` (`113.0` Zig)**, **`72.2 tok/s` `DEC_GEO` (`80.0` C1)**, **`2,878 tok/s` PF16k / `2,901 tok/s` PF32k** (`2,929` pk).

---

## Live Dual-Cluster Scoreboard (`1M` Context Verified on Both Platforms)

| 2× NVIDIA DGX Sparks (`256 GB` · `1M` Context) | 2× NVIDIA RTX PRO 6000 (`192 GB` · `300 W` · `1M` Context) |
| :---: | :---: |
| ![2x NVIDIA DGX Sparks 1M Context Benchmarks](assets/bench_dgx_sparks_1m.png) | ![2x NVIDIA RTX PRO 6000 1M Context Benchmarks](assets/bench_rtx_pro_6000_1m.png) |

| Benchmark | 2x DGX Spark (`spark-r11`, **`1M` ctx**) | 2x PRO 6000 Baseline | 2x RTX PRO 6000 (`0001–0098`, **`1M` ctx**) | Quality / Exactness |
| :--- | :---: | :---: | :---: | :--- |
| **Context Window (`P0095-v2`)** | **`1M` (`1,048,576`, `4.0x` stock)** | `1M` INT4 KV | **`1M` (`1,048,576`)** | `-4.48 GiB` VRAM freed · `5.0+ GiB` Spark RAM free |
| **JSON Tool Calls (`P0094`)** | **`113.2 tok/s`** *(+57.2% vs stock 72.0)* | `~360 tok/s` | **`384.2 GEO_JSON` / `525–565` 1x** | **100% Bit-Exact** (identical SHA) |
| **3x Code Batch (`P0091+95+99`)** | **`104.1 tok/s @ 1M`** *(+57.3%, `105.2` pk)* | `283.1 tok/s` | **`414.6–422.5 tok/s`** *(eval 3x `342.0`)* | `Math 90%` · `Code 100%` |
| **`diff_patch` Zig / Avg (`P0098`)** | **`113.0 Zig / 102.9 avg tok/s`** *(+57.8% / +49.8%)* | `227.9 / 225.8` | **`372.5 Zig / 346.1 avg`** *(+63.5% / +49.7%)* | **100% Lossless** (target-verified) |
| **Decode Geomean (`DEC_GEO`)** | **`72.2 tok/s @ 1M`** *(+44.7%, `80.0` C1)* | `204.1 tok/s` | **`256.7–267.1 tok/s`** *(+30.9%)* | `300.00 W/GPU` locked on PRO 6000 |
| **16k / 32k Prompt Prefill (`P0096-v2`)** | **`2,878` PF16k / `2,901` PF32k** *(`2,929` pk)* | `5,530 tok/s` | **`9,758` PF16k · `9,760–9,792` PF32k** | `0%` skip on all 9 Global/AttnRes anchors |
| **`512K` & `~1M` Needles (Verbatim)** | **`511K` (`1,825 tok/s`) & `981K` (`1,285 tok/s`) PASS** | `—` | **`512K` (`5,293 tok/s`) & `989K` (`3,343 tok/s`) PASS** | **100% Verbatim Recall at ~1M** (`35.7 tok/s` decode) |

---

## Quick Start: 2x RTX PRO 6000 Blackwell (`sm_120`)

Runs both TP=2 ranks inside a single container over direct PCIe Gen5 CUDA IPC P2P (`114.4 GB/s` bidirectional = 92.3% PCIe Gen5 SOL) with **`1M` context** at `300 W/GPU`.

### 1. Build the `sm_120` Production Docker Image (`0001–0099` Applied Automatically)

```bash
git clone https://github.com/ZReich/Inkling-2-Small-Blackwell-TensorFold.git
cd Inkling-2-Small-Blackwell-TensorFold

DOCKER_BUILDKIT=1 docker build \
  -f rtx-pro-6000/Dockerfile.sm120 \
  -t tensorfold-inkling2-small:sm120 .
```

The Dockerfile pins `TensorFold@29b5f9385`, compiles `Zig 0.17.0` with `-Dsm=120 -Doptimize=fast` (auto-upgrading MXFP8/EXL3/PATTN kernels to `sm_120a`), builds `xgrammar v0.2.8` (`libtfgrammar.so`), `libjpeg-turbo 3.1.4.1`, and `libwebp 1.6.0`, and applies all 99 patches in `patches/`.

### 2. Quantize `Inkling-2-Small` to `2.15 bpw` EXL3 (Fits `2x 96 GiB` + `1M` KV!)

Stock `2.55 bpw` (`~97.15 GiB` Rank 0) does not fit inside `2x 96 GiB` GDDR7. Our sensitivity-weighted 48-layer bit-plan ([`rtx-pro-6000/plan-2.15bpw.json`](rtx-pro-6000/plan-2.15bpw.json)) allocates `g3u3d3` on `L0`, `g2u2d3` on the 19 highest-Hessian layers, and `g2u2d2` on the remaining 28 layers (`2.1528 bpw` exact -> `~83.6 GiB` Rank 0, leaving **`~7.4 GiB/GPU`** headroom *after* the `1M` KV pool):

```bash
# Quantize from HF BF16 weights using plan-2.15bpw.json
SRC=$HOME/models/hf/Inkling-2-Small \
OUT=$HOME/models/Inkling-2-Small-EXL3-2.15bpw \
./rtx-pro-6000/auto-quant-2.15bpw.sh

# Optional: convert to shared_gu layout for maximum TensorFold throughput
python3 rtx-pro-6000/requant_shared_gu.py \
  --src $HOME/models/hf/Inkling-2-Small \
  --base-exl3 $HOME/models/Inkling-2-Small-EXL3-2.15bpw \
  --out $HOME/models/Inkling-2-Small-EXL3-2.15bpw-sharedgu
```

### 3. Launch the Server (Default Port `:8000`)

```bash
MODEL_DIR=$HOME/models/Inkling-2-Small-EXL3-2.15bpw-sharedgu \
PORT=8000 \
./rtx-pro-6000/start-sm120.sh
```

> **Want 100% bit-exact mode (zero lossy optimizations)?** Override opt-in flags at launch:
> ```bash
> TF_INKLING2_FREE_RIDE=0 TF_INKLING2_KV_ANCHOR2=0 TF_INKLING2_PREFILL_MOE_SKIP_TIERA=0 \
> MODEL_DIR=$HOME/models/Inkling-2-Small-EXL3-2.15bpw-sharedgu ./rtx-pro-6000/start-sm120.sh
> ```
> Direct PCIe5 P2P (`0090`), DMA Prefill (`0092`), MXFP8 Cache (`0093`), `JSON-DUAL-SAM16` (`0094`), and `DIFF-MIRROR` (`0098`) all stay **100% lossless / bit-exact** even in strict mode.

---

## Quick Start: 2x NVIDIA DGX Spark GB10 (`sm_121`)

Full walkthrough and `spark-r11` launch environment (**`1M` context (`4.0x` stock)**, `113.2` `GEO_JSON`, `104.1` `C3` at `1M` / `105.2` pk, `2,878` PF16k / `2,901` PF32k, **`512K` & `~1M` (`981K`) Verbatim Needles PASS**) live in **[`dgx-sparks/README.md`](dgx-sparks/README.md)**.

```bash
# Configure node hostnames & MODEL_DIR in dgx-sparks/scripts/config.sh, then:
./dgx-sparks/start.sh
```

---

## Verify Your Deployment

Run our zero-dependency verifier against your live OpenAI-compatible endpoint (`1x/2x/3x` SSE throughput, pinned-seed SHA-256 determinism, 5 Math/Code/JSON checks, and verbatim `4k/16k` Needle-in-a-Haystack recall):

```bash
# Built-in mock self-test (no GPU required)
python3 scripts/verify_endpoint.py --self-test

# Live endpoint verification
python3 scripts/verify_endpoint.py --base-url http://127.0.0.1:8000/v1 --concurrency 1,2,3
```

---

## Unified Patch Stack (`0001–0099`)

All 99 patches in [`patches/`](patches/) are pure-LF, strictly sanitized, and compile with **`0 B` stack frame and `0 B` register spills** across `sm_80`, `sm_90`, `sm_120`, and `sm_121`:

- **`0001–0085`**: Upstream [`MiaAI-Lab/Inkling-2-Small-DGX-Sparks`](https://github.com/MiaAI-Lab/Inkling-2-Small-DGX-Sparks) base stack on `TensorFold@29b5f9385`.
- **`0086`**: Admit `sm_120` (RTX PRO 6000 Blackwell) in Inkling-2-Small arch gate.
- **`0087`**: Fix Patch `0063` Q4 DSpark `reduced()` OOB crash on discrete GDDR7 (`100%` bit-exact).
- **`0088`**: `TF_KPROF` per-kernel CUDA event profiler (`100%` bit-exact).
- **`0089`**: Lift `mix_cl_rows 12 -> 32` on `>=96`-SM GPUs (`+11.2%` C3, `100%` bit-exact).
- **`0090` & `0092`**: Direct PCIe Gen5 CUDA IPC P2P (`114.4 GB/s` bidir) + Hardware DMA prefill (`13.6x` faster P2P, `0` extra VRAM, `100%` bit-exact).
- **`0091`**: Unrescaled Free-Ride-MoE (`RENORM=0`, opt-in, default `0`).
- **`0093`**: Static MXFP8 dense weight cache (eliminates 1,156 conversions/prefill, `100%` bit-exact).
- **`0094`**: `JSON-DUAL-SAM16` dual raw + JSON-escaped coding-agent suffix drafter (`+51%` JSON, `0` CUDA changes, `100%` bit-exact).
- **`0095-v2`**: `2.25b` Sink-Protected Page-0 Anchor-WHT Global KV (`-4.48 GiB` @ `1M`, doubles Sparks `262K -> 512K`, opt-in, default `0`).
- **`0096-v2`**: Anchor-Protected Tier-A `||x||_2` prefill MoE skip (`0%` on Global/AttnRes anchors, opt-in, default `0`).
- **`0097`**: Anchor-Protected Dual-Threshold `FREE_RIDE` (SWA `k1/p65` + Anchor `k6/p90`, pure Zig, opt-in).
- **`0098`**: **`DIFF-MIRROR`** pure-Zig unified-diff edit-cursor speculative drafter (**`+49.7%` `diff_patch`**, **`+63.5%` `diff_patch_zig`**, **`368.8 tok/s` `GEO_ALL`**, `0` CUDA changes, `0` VRAM, mathematically lossless).
- **`0099`**: **`sm_121a` 128-Col L2-Cached EXL3 `down_proj` Decode Kernel** (`TF_INKLING2_EXL3_DEC_DOWN_NK=1`, drives `2x DGX Spark` `spark-r9` to `105.2 pk` C3 & `109.4` `GEO_JSON`, `100%` bit-exact).

---

## Repository Layout

```text
README.md              Dual-cluster scoreboard, Quick Start (sm_120 & sm_121), and patch map
patches/               99 unified pure-LF patches (0001-0085 MiaAI-Lab + 0086-0099 Blackwell climb)
rtx-pro-6000/          Dockerfile.sm120, start-sm120.sh, plan-2.15bpw.json & EXL3 quantizers
dgx-sparks/            2x DGX Spark GB10 (200G RoCE) spark-r9 README, start.sh, stop.sh & scripts/
scripts/               Zero-dependency verify_endpoint.py throughput/determinism/quality/needle suite
assets/                Unified Instrument Panel dual-cluster speed chart
.github/workflows/     CI gate verifying all 99 pure-LF patches, 0 privacy leaks & verifier self-test
LICENSE                Apache-2.0
```

---

## Attribution & License

Licensed under **Apache-2.0** ([`LICENSE`](LICENSE)). Built standing on the shoulders of:
- **[`ashhart/TensorFold`](https://github.com/ashhart/TensorFold)** (and `ajensenwaud/TensorFold` @ `29b5f9385`)
- **[`MiaAI-Lab/Inkling-2-Small-DGX-Sparks`](https://github.com/MiaAI-Lab/Inkling-2-Small-DGX-Sparks)** (base patches `0001–0085` and `dgx-sparks/` cluster scripts)
