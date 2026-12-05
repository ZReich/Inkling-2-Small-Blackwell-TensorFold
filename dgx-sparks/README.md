# Inkling-2-Small on 2x NVIDIA DGX Spark GB10 (`sm_121`, 200G RoCE)

Turnkey deployment guide for running **594B `Inkling-2-Small` (`2.55 bpw` EXL3)** across **2x NVIDIA DGX Spark GB10 (`sm_121a`, 256 GB unified LPDDR5X, 200 GbE RoCE v2)** using our unified TensorFold patch stack (`spark-r11` live champion).

## Verified Live Scorecard (`spark-r11` vs Stock Baseline)

Measured on the exact same `2x DGX Spark GB10` cluster (`2.55 bpw` EXL3 `shared_gu_in`):

| Metric | Stock Baseline (`256K` / `262,144` ctx) | Live `spark-r11` (**`1M` / `1,048,576` ctx**) | Gain |
| :--- | :---: | :---: | :---: |
| **Context Window** | `256K` (`262,144`, `int4` KV) | **`1M` (`1,048,576`, `2.25b` Anchor2 KV)** | **`4.0x`** (`5.0 / 10.5 GiB` free RAM) |
| **JSON Tool Calls (`GEO_JSON`)** | `72.0 tok/s` | **`113.2 tok/s`** | **`+57.2%`** |
| **3x Code Batch (`C3`)** | `66.2 tok/s` | **`104.1 tok/s @ 1M`** *(105.2 peak)* | **`+57.3%`** |
| **`diff_patch` Zig / Avg (`P0098`)** | `68.7 tok/s` (avg) | **`102.9 avg / 113.0 Zig tok/s`** *(lossless)* | **`+49.8%` / `+57.8%`** |
| **Decode Geomean (`DEC_GEO`)** | `49.9 tok/s` | **`72.2 tok/s @ 1M`** *(`80.0` C1)* | **`+44.7%`** |
| **16k / 32k / 64k Prefill** | `2,330` / — / `2,357` | **`2,878` / `2,901` / `2,781 tok/s`** *(`2,929` pk)* | **`+23.5%` PF16k** |
| **`512K` & `~1M` Verbatim Needles** | OOMs above `262K` | **`511,135` (`280s`, `1,825 tok/s`) & `981,321` (`764s`, `1,285 tok/s`) PASS** | **6/6 PASS (`78K` to `981K`)** |
| **Quality** | Baseline | **`Math 90% (9/10)` · `Code 100% (5/5)`** | **Zero regression at `1M`** |

## Active Spark Patch Stack (`0001–0085` + Blackwell Speed-Climb)

All 99 patches in `../patches/` apply cleanly onto `TensorFold@29b5f9385`. On `2x DGX Spark` (`TF_ROCE=1`), PCIe-only patches (`0089`, `0090`, `0092`) stay automatically inactive while these Spark winners engage:

- **`0088`**: `TF_KPROF` microsecond profiler (zero overhead when unset)
- **`0091`**: Unrescaled Free-Ride-MoE (`TF_INKLING2_FREE_RIDE=1`, `KMIN=2`, `PCORE=75`, `RENORM=0`)
- **`0093`**: Static MXFP8 dense weight cache (`TF_INKLING2_MXFP8_CACHE=1`, `+4.0%` PF16k)
- **`0094`**: `JSON-DUAL-SAM16` coding-agent suffix drafter (`TF_INKLING2_COPY_DRAFTS=1`, `TF_INKLING2_JSON_COPY=1`, bit-exact)
- **`0095-v2`**: `2.25b` Sink-Protected Page-0 Anchor KV (`TF_INKLING2_KV_ANCHOR2=1` -> doubles `262K -> 512K`!)
- **`0096-v2`**: Anchor-Protected Tier-A prefill MoE skip (`TF_INKLING2_PREFILL_MOE_SKIP_TIERA=2`, `0%` on Global/AttnRes boundaries)
- **`0098`**: Pure-Zig `DIFF-MIRROR` edit-cursor drafter (`TF_INKLING2_DIFF_MIRROR=1`, lossless)
- **`0099`**: **`sm_121a` 128-Col L2-Cached EXL3 `down_proj` Decode Kernel** (`TF_INKLING2_EXL3_DEC_DOWN_NK=1`, `0 B` register spills across `sm_80..sm_121a`, `6/6` deterministic legs!)

## Recommended `spark-r9` Runtime Environment

Set these alongside your standard `dgx-sparks/start.sh` RoCE cluster config (`--kv-cache int4`, `CONTEXT=1048576` for full `1M` context, or `524288` for extra RAM headroom):

```bash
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
export TF_INKLING2_L2_STAGE=1
export TF_INKLING2_L2_PREFETCH=1
export TF_INKLING2_EXL3_DEC_SWAP=1
export TF_INKLING2_DSPARK_GRANT=1

# Launch cluster (adjust MODEL_DIR & node hostnames in dgx-sparks/scripts/config.sh)
./dgx-sparks/start.sh
```

> **Verify after boot:**
> ```bash
> python scripts/verify_endpoint.py --base-url http://127.0.0.1:8000/v1 --concurrency 1,2,3
> ```

*(Note: the coalesced 200G RoCE prefill compression patch used in `spark-r10`/`r11` will be bundled in the next patch sync once final long-context validation completes.)*
