# Inkling-2-Small on 2x NVIDIA DGX Spark GB10 (`sm_121`, 200G RoCE)

Turnkey deployment guide for running **594B `Inkling-2-Small` (`2.55 bpw` EXL3)** across **2x NVIDIA DGX Spark GB10 (`sm_121a`, 256 GB unified LPDDR5X, 200 GbE RoCE v2)** at full **`1,048,576` (`1M`) context (`4.0x` stock)** using our unified `0001–0100` TensorFold patch stack (`spark-r11` live champion).

## Verified Live Scorecard (`spark-r11` `1M` vs Stock Baseline)

Measured on the exact same `2x DGX Spark GB10` cluster (`2.55 bpw` EXL3 `shared_gu_in`):

| Metric | Stock Baseline (`256K` / `262,144` ctx) | Live `spark-r11` (**`1M` / `1,048,576` ctx**) | Gain |
| :--- | :---: | :---: | :---: |
| **Context Window (`P0095-v2`)** | `256K` (`262,144`, `int4` KV) | **`1M` (`1,048,576`, `2.25b` Anchor2 KV)** | **`4.0x`** (`4.98 GiB` min free RAM at `981K`) |
| **8-Task Agentic `GEO_ALL`** | `68.5 tok/s` | **`108.3–110.1 tok/s`** *(`AGG 110.4`)* | **`+60.7%`** |
| **JSON Tool Calls (`GEO_JSON`)** | `72.0 tok/s` | **`111.4–113.2 tok/s`** | **`+57.2%`** (bit-exact) |
| **3x Code Batch (`C3`)** | `66.2 tok/s` | **`104.1` avg / `114.8` peak tok/s** | **`+57.3%` avg / `+73%` pk** |
| **`diff_patch` Avg / Zig (`P0098`)** | `68.7 tok/s` (avg) | **`102.9` avg / `113.0` Zig tok/s** *(lossless)* | **`+49.8%` / `+57.8%`** |
| **Decode Geomean (`DEC_GEO`)** | `49.9 tok/s` | **`72.2–72.7 tok/s`** *(`C1 80.0–82.4`, `S2 65.6`)* | **`+45.8%`** |
| **16k / 32k / 64k Prefill (`P0096-v2` + `P0100`)** | `2,330` / `~2,365` / `2,357` | **`2,903` (`2,918` pk, `eval 2,929`) / `2,901–2,924` / `2,827–2,873`** | **`+25.7%` eval PF16k** |
| **`6/6` Verbatim Needles (`78.5K` to `~1M`)** | OOMs above `262K` | **`78.5K` (`28.4s`) · `135K` (`52.7s`) · `262K` (`118.7s`) · `350K` (`168.4s`) · `512K` (`511,135` tok, `280.1s`, `1,825 tok/s`) · `~1M` (`981,321` tok, `763.8s`, `1,285 tok/s`)** | **ALL `6/6` PASS** |
| **Quality** | Baseline | **`Math 90.0% (9/10)` · `Code 100.0% (5/5)`** *(`Tok/Solve 462.9`)* | **Zero regression at `1M`** |

## Active Spark Patch Stack (`0001–0085` + Blackwell Speed-Climb `0086–0100`)

All **100 patches** in `../patches/` apply cleanly onto `TensorFold@29b5f9385` (automatically picked up by `dgx-sparks/scripts/prepare.sh`). On `2x DGX Spark` (`TF_ROCE=1`), PCIe-only patches (`0089`, `0090`, `0092`) stay automatically inactive while these Spark winners engage:

- **`0088`**: `TF_KPROF` microsecond profiler (zero overhead when unset)
- **`0091`**: Unrescaled Free-Ride-MoE (`TF_INKLING2_FREE_RIDE=1`, `KMIN=2`, `PCORE=75`, `RENORM=0`)
- **`0093`**: Static MXFP8 dense weight cache (`TF_INKLING2_MXFP8_CACHE=1`, `+4.0%` PF16k, bit-exact)
- **`0094`**: `JSON-DUAL-SAM16` coding-agent suffix drafter (`TF_INKLING2_COPY_DRAFTS=1`, `TF_INKLING2_JSON_COPY=1`, bit-exact)
- **`0095-v2`**: `2.25b` Sink-Protected Page-0 Anchor KV (`TF_INKLING2_KV_ANCHOR2=1` -> quadruples `262K -> 1,048,576 [1M]`!)
- **`0096-v2`**: Anchor-Protected Tier-A prefill MoE skip (`TF_INKLING2_PREFILL_MOE_SKIP_TIERA=2`, `0%` skip on all 9 Global/AttnRes anchor layers)
- **`0098`**: Pure-Zig `DIFF-MIRROR` edit-cursor drafter (`TF_INKLING2_DIFF_MIRROR=1`, lossless, `0` CUDA, `0` VRAM)
- **`0099`**: **`sm_121a` 128-Col L2-Cached EXL3 `down_proj` Decode Kernel** (`TF_INKLING2_EXL3_DEC_DOWN_NK=1`, `0 B` spills across `sm_80..sm_121a`, `6/6` deterministic legs)
- **`0100`**: **Coalesced `LAPR-AR` 200G RoCE Prefill Compression (`EXP-139`)** (`TF_INKLING2_ROCE_COMP=2`, 256-block WHT32-INT4 `3.56x` wire cut on SWA/MLP + 128-block FP8-E4M3 `1.88x` cut on global attention + exact BF16 on L0/L47, `0 B` spills across `sm_80..sm_121a`, bit-identical across ranks -> `PF16k 2,903`, `eval 2,929` `+25.7%` vs stock!)

## Recommended `spark-r11` `1M` Runtime Environment

`dgx-sparks/scripts/config.sh` now defaults TP=2 to our verified `1M` `spark-r11` profile out of the box (every flag remains overridable from the caller environment or `.env`):

```bash
export CONTEXT=1048576
export TF_INKLING2_GLOBAL_POOL_TOKENS=1048576
export TENSORFOLD_MEMORY_RESERVE_GIB=4
export TF_ROCE=1
export TF_INKLING2_KV_ANCHOR2=1
export TF_INKLING2_FREE_RIDE=1
export TF_INKLING2_FREE_RIDE_KMIN=2
export TF_INKLING2_FREE_RIDE_PCORE=75
export TF_INKLING2_FREE_RIDE_RENORM=0
export TF_INKLING2_MXFP8_CACHE=1
export TF_INKLING2_COPY_DRAFTS=1
export TF_INKLING2_JSON_COPY=1
export TF_INKLING2_DIFF_MIRROR=1
export TF_INKLING2_PREFILL_MOE_SKIP_TIERA=2
export TF_INKLING2_EXL3_DEC_DOWN_NK=1
export TF_INKLING2_ROCE_COMP=2
export TF_INKLING2_L2_STAGE=1
export TF_INKLING2_L2_PREFETCH=1
export TF_INKLING2_EXL3_DEC_SWAP=1
export TF_INKLING2_DSPARK_GRANT=1

# Launch cluster (adjust MODEL_DIR & node hostnames in dgx-sparks/scripts/config.sh)
./dgx-sparks/start.sh
```

> **Want strict 100% bit-exact mode (zero lossy optimizations)?** Override opt-in lossy flags to `0`:
> ```bash
> TF_INKLING2_FREE_RIDE=0 TF_INKLING2_KV_ANCHOR2=0 TF_INKLING2_PREFILL_MOE_SKIP_TIERA=0 TF_INKLING2_ROCE_COMP=0 \
> CONTEXT=262144 ./dgx-sparks/start.sh restart
> ```
>
> **Verify after boot:**
> ```bash
> python3 scripts/verify_endpoint.py --base-url http://127.0.0.1:8000/v1 --concurrency 1,2,3
> ```
