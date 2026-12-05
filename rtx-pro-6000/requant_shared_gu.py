#!/usr/bin/env python3
"""
Fast Dual-GPU Batched Gate/Up Re-Quantizer for Inkling-2-Small EXL3 (shared_gu_in = true).

Creates a NEW checkpoint directory (never modifies --base-exl3):
  - Hardlinks all dense shards, mtp.safetensors, config.json, tokenizer files from --base-exl3.
  - Copies all 384 experts' down_proj EXL3 tensors verbatim per layer from --base-exl3.
  - Re-quantizes ONLY gate_proj + up_proj (768 matrices/layer) from HF --src per --plan using:
      * ONE shared layer-wide Hessian H_all_gu finalized ONCE before GPU dispatch
      * ONE shared input-channel scale vector shared_rms + g_shared (shared_in)
      * quantize_exl3_batch(chunk=32) across 2 GPUs with fast_g_scale=True, no_refit=True, post_ldlq_sv=True
      * HARD assertion that all 768 gate_proj.suh & up_proj.suh tensors per layer are 100% byte-identical!
"""

import argparse
import concurrent.futures
import gc
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

# Reuse verified helpers directly from quantize_inkling2_small.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from quantize_inkling2_small import (
    CheckpointReader,
    build_calibration_tokens,
    dequant_one_expert,
    load_layer_dense_into_module,
    load_layer_experts_raw,
    softcapped_swiglu_fp32,
)


def hardlink_or_copy(src: Path, dst: Path):
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def prepare_base_files(base_dir: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted(base_dir.iterdir()):
        if not p.is_file():
            continue
        name = p.name
        if name.startswith("model-experts-") or name == "model.safetensors.index.json":
            continue
        hardlink_or_copy(p, out_dir / name)


def quantize_layer_shared_gu(
    layer_idx: int,
    text_cfg,
    reader: CheckpointReader,
    base_dir: Path,
    layer_bits: dict,
    hidden_states: torch.Tensor,
    block_states: torch.Tensor,
    causal_masks: dict,
    rel_dists: dict,
    position_ids: torch.Tensor,
    devices: list[torch.device],
    out_dir: Path,
    micro_bsz: int = 2,
    chunk_experts: int = 16,
):
    from transformers.models.inkling2.modeling_inkling2 import (
        Inkling2SlidingDecoderLayer,
        Inkling2FullDecoderLayer,
    )
    from exllamav3.modules.quant.exl3_lib.quantize import (
        finalize_capture_H,
        quantize_exl3_batch,
    )

    t0 = time.time()
    n_rows, seq_len, H_dim = hidden_states.shape
    n_tokens = n_rows * seq_len
    n_experts = text_cfg.n_routed_experts
    gate_cap = float(text_cfg.mlp_gate_softcap)
    up_cap = float(text_cfg.mlp_up_softcap)

    g_bits = int(layer_bits["gate"])
    u_bits = int(layer_bits["up"])
    assert g_bits == u_bits, f"Layer {layer_idx}: shared_gu_in requires gate_bits == up_bits ({g_bits} vs {u_bits})"
    g_shared = {2: 0.98, 3: 0.94, 4: 1.00}[g_bits]

    dev0 = devices[0]
    is_sliding = text_cfg.layer_types[layer_idx] == "hybrid_sliding"
    LayerCls = Inkling2SlidingDecoderLayer if is_sliding else Inkling2FullDecoderLayer
    with torch.device("meta"):
        layer_mod = LayerCls(text_cfg, layer_idx)
    layer_mod = layer_mod.to_empty(device="cpu")
    load_layer_dense_into_module(reader, layer_idx, layer_mod)
    layer_mod.mlp.experts.gate_up_proj = torch.nn.Parameter(torch.empty(0), requires_grad=False)
    layer_mod.mlp.experts.down_proj = torch.nn.Parameter(torch.empty(0), requires_grad=False)
    layer_mod.to(device=dev0)
    layer_mod.mlp.gate.float()
    layer_mod.post_attention_convolution.float()
    layer_mod.post_mlp_convolution.float()
    layer_mod.eval()

    # Phase 1: Attention + AttnRes + Router -> capture mlp_in, residuals, routing, H_all_gu
    t_cal0 = time.time()
    mlp_in_cpu = torch.empty((n_tokens, H_dim), dtype=torch.bfloat16, pin_memory=True)
    residual_cpu = torch.empty((n_rows, seq_len, H_dim), dtype=torch.float32)
    topk_idx_cpu = torch.empty((n_tokens, text_cfg.num_experts_per_tok), dtype=torch.int32)
    topk_wt_cpu = torch.empty((n_tokens, text_cfg.num_experts_per_tok), dtype=torch.float32)
    H_all_gu = torch.zeros((H_dim, H_dim), dtype=torch.float64, device=dev0)

    attn_type = layer_mod.attention_type
    attn_mask_dev = causal_masks[attn_type].to(dev0) if causal_masks[attn_type] is not None else None
    conv_mask_dev = causal_masks["linear_attention"].to(dev0) if causal_masks["linear_attention"] is not None else None
    rel_dist_dev = rel_dists[attn_type].to(dev0) if rel_dists[attn_type] is not None else None
    pos_ids_dev = position_ids.to(dev0)

    with torch.no_grad():
        for start in range(0, n_rows, micro_bsz):
            end = min(n_rows, start + micro_bsz)
            hs = hidden_states[start:end].to(dev0, dtype=torch.bfloat16)
            bs = block_states[start:end].to(dev0, dtype=torch.bfloat16)
            block_residual = hs
            if is_sliding:
                if layer_mod.attention_input is not None:
                    hs = layer_mod.attention_input(bs, hs)[0]
                hs_norm = layer_mod.input_layernorm(hs).to(torch.bfloat16)
                hs_attn, _ = layer_mod.self_attn(
                    hidden_states=hs_norm,
                    attention_mask=attn_mask_dev,
                    relative_distance=rel_dist_dev,
                    conv_mask=conv_mask_dev,
                    position_ids=pos_ids_dev,
                )
            else:
                if layer_mod.attention_input is None:
                    q_in = k_in = v_in = layer_mod.input_layernorm(hs).to(torch.bfloat16)
                else:
                    q_h, k_h, v_h = layer_mod.attention_input(bs, hs)
                    q_in = layer_mod.q_input_layernorm(q_h).to(torch.bfloat16)
                    k_in = layer_mod.k_input_layernorm(k_h).to(torch.bfloat16)
                    v_in = layer_mod.v_input_layernorm(v_h).to(torch.bfloat16)
                hs_attn, _ = layer_mod.self_attn(
                    hidden_states=q_in,
                    key_hidden_states=k_in,
                    value_hidden_states=v_in,
                    attention_mask=attn_mask_dev,
                    relative_distance=rel_dist_dev,
                    conv_mask=conv_mask_dev,
                    position_ids=pos_ids_dev,
                )
            hs_conv = layer_mod.post_attention_convolution(hs_attn, cache=None, conv_mask=conv_mask_dev)
            res = hs_conv.float()
            if layer_mod.is_block_boundary:
                bs_mlp = torch.cat([bs, block_residual.unsqueeze(-2)], dim=-2)
            else:
                bs_mlp = bs
                res = block_residual.float() + res
            residual_cpu[start:end].copy_(res.cpu())

            mlp_pre = layer_mod.mlp_input(bs_mlp, res)[0]
            mlp_x = layer_mod.post_attention_layernorm(mlp_pre).to(torch.bfloat16)
            flat_x = mlp_x.reshape(-1, H_dim)
            _, rw, si = layer_mod.mlp.gate(flat_x)

            t_s, t_e = start * seq_len, end * seq_len
            mlp_in_cpu[t_s:t_e].copy_(flat_x.cpu(), non_blocking=False)
            topk_idx_cpu[t_s:t_e].copy_(si.to(torch.int32).cpu())
            topk_wt_cpu[t_s:t_e].copy_(rw.float().cpu())

            fx64 = flat_x.double()
            H_all_gu.addmm_(fx64.T, fx64)

    H_all_gu /= float(n_tokens)
    H_all_gu_cpu = H_all_gu.cpu()
    del H_all_gu, attn_mask_dev, rel_dist_dev
    torch.cuda.empty_cache()

    flat_e = topk_idx_cpu.reshape(-1).to(torch.int64)
    flat_tok = torch.arange(n_tokens, dtype=torch.int64).repeat_interleave(text_cfg.num_experts_per_tok)
    flat_wt = topk_wt_cpu.reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    sorted_e = flat_e[order]
    sorted_tok = flat_tok[order]
    sorted_wt = flat_wt[order]
    counts = torch.bincount(sorted_e, minlength=n_experts)
    offsets = torch.zeros(n_experts + 1, dtype=torch.int64)
    offsets[1:] = torch.cumsum(counts, dim=0)
    t_cal = time.time() - t_cal0

    # Phase 2A: Dual-GPU dequant + shared_rms + exact HF MLP forward (for L+1 activations)
    t_q0 = time.time()
    raw_experts = load_layer_experts_raw(reader, layer_idx)
    n_dev = len(devices)
    splits = [list(range(e0, n_experts, n_dev)) for e0 in range(n_dev)]

    mlp_out_accum = [None] * n_dev
    row_sq_accum = [None] * n_dev
    gu_weights_cpu = [None] * n_experts  # list of (gate_bf16_cpu, up_bf16_cpu)

    def prep_worker(slot: int, dev: torch.device, expert_ids: list[int]):
        torch.cuda.set_device(dev)
        out_local = torch.zeros((n_tokens, H_dim), dtype=torch.float32, device="cpu")
        row_sq = torch.zeros((H_dim,), dtype=torch.float64, device=dev)
        with torch.no_grad():
            for e in expert_ids:
                gate_w, up_w, down_w = dequant_one_expert(raw_experts, e, dev)

                # Accumulate pooled post-out-scale input-channel RMS across all 768 gate+up matrices
                for W in (gate_w, up_w):
                    osc = W.square().mean(dim=0, keepdim=True).sqrt()
                    m = osc.mean().item()
                    if m > 1e-30:
                        osc = osc / m
                        osc[osc.abs() < 1e-30] = 0.1
                        W_os = W / osc
                    else:
                        W_os = W
                    row_sq += W_os.square().mean(dim=1, dtype=torch.float64)

                # Forward pass using HF experts to feed clean hidden_states to L+1
                s_idx = int(offsets[e].item())
                e_idx = int(offsets[e + 1].item())
                if e_idx > s_idx:
                    tok_ids = sorted_tok[s_idx:e_idx]
                    wts = sorted_wt[s_idx:e_idx].to(dev)
                    x_e = mlp_in_cpu[tok_ids].to(dev, dtype=torch.float32)
                    mid = softcapped_swiglu_fp32(x_e @ gate_w, x_e @ up_w, gate_cap, up_cap)
                    y_e = (mid @ down_w) * wts.unsqueeze(-1)
                    out_local.index_add_(0, tok_ids, y_e.cpu())
                    del x_e, wts, mid, y_e

                gu_weights_cpu[e] = (
                    gate_w.to(torch.bfloat16).cpu().contiguous(),
                    up_w.to(torch.bfloat16).cpu().contiguous(),
                )
                del gate_w, up_w, down_w
        mlp_out_accum[slot] = out_local
        row_sq_accum[slot] = row_sq.cpu()

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_dev) as ex:
        futs = [ex.submit(prep_worker, s, devices[s], splits[s]) for s in range(n_dev)]
        for f in futs:
            f.result()
    del raw_experts

    row_sq_total = sum(row_sq_accum)
    shared_rms_cpu = (row_sq_total / float(2 * n_experts)).sqrt().float().view(H_dim, 1).contiguous()
    shared_rms_cpu[shared_rms_cpu.abs() < 1e-30] = 0.1

    # Phase 2B: Pre-finalize ONE shared H_all_gu ONCE on cuda:0 so su is 100% identical across both GPUs
    torch.cuda.set_device(dev0)
    H_master = {
        "H": (H_all_gu_cpu * float(n_tokens)).to(dev0, dtype=torch.float32),
        "count": n_tokens,
        "finalized": False,
        "device": dev0,
    }
    h_seed = layer_idx * 10000 + 1
    gen_h = torch.Generator(device=dev0).manual_seed(h_seed)
    q_fb, H_fin, L_fin, su_fin, H_diag_fin = finalize_capture_H(
        H_master,
        {"K": g_bits, "devices": [dev0], "seed": h_seed},
        verbose=False,
        generator=gen_h,
    )
    assert not q_fb, f"Layer {layer_idx}: H_all_gu fell back to uncalibrated!"
    H_fin_cpu = H_fin.cpu()
    L_fin_cpu = L_fin.cpu()
    su_fin_cpu = su_fin.cpu()
    H_diag_cpu = H_diag_fin.cpu() if H_diag_fin is not None else None
    del H_master, H_fin, L_fin, su_fin, H_diag_fin
    torch.cuda.empty_cache()

    # Phase 2C: Dual-GPU batched quantization of gate_proj + up_proj with shared_in + post_ldlq_sv
    saved_tensors_parts = [{} for _ in range(n_dev)]
    proxy_stats = {"gate": [], "up": []}
    proxy_lock = threading.Lock()

    def quant_worker(slot: int, dev: torch.device, expert_ids: list[int]):
        torch.cuda.set_device(dev)
        H_dev = H_fin_cpu.to(dev)
        L_dev = L_fin_cpu.to(dev)
        su_dev = su_fin_cpu.to(dev)
        H_diag_dev = H_diag_cpu.to(dev) if H_diag_cpu is not None else None
        shared_rms_dev = shared_rms_cpu.to(dev)
        shared_in_dict = {"scale": shared_rms_dev, "g": g_shared}

        # Independent per-device finalized H_data dict pointing to identical H/L/su/diag -> zero lock contention
        H_data_dev = {
            "H": H_dev,
            "L": L_dev,
            "su": su_dev,
            "diag": H_diag_dev,
            "count": n_tokens,
            "finalized": True,
            "q_fallback": False,
            "device": dev,
            "dev_cache": {("L", dev.index): L_dev, ("H", dev.index): H_dev},
        }

        tensors_local = {}
        g_errs, u_errs = [], []

        for c0 in range(0, len(expert_ids), chunk_experts):
            chunk_e = expert_ids[c0 : c0 + chunk_experts]
            weights_b = []
            hdatas_b = []
            qas_b = []
            meta_b = []

            for e in chunk_e:
                gw_cpu, uw_cpu = gu_weights_cpu[e]
                gu_weights_cpu[e] = None
                seed_base = layer_idx * 10000 + e * 10

                weights_b.append(gw_cpu)
                hdatas_b.append(H_data_dev)
                qas_b.append({
                    "seed": seed_base + 1,
                    "K": g_bits,
                    "devices": [dev],
                    "device_ratios": None,
                    "apply_out_scales": True,
                    "mcg": True,
                    "fast_g_scale": True,
                    "no_refit": True,
                    "post_ldlq_sv": True,
                    "shared_in": shared_in_dict,
                    "key": f"L{layer_idx}.e{e}.gate",
                })
                meta_b.append((e, "gate_proj"))

                weights_b.append(uw_cpu)
                hdatas_b.append(H_data_dev)
                qas_b.append({
                    "seed": seed_base + 2,
                    "K": u_bits,
                    "devices": [dev],
                    "device_ratios": None,
                    "apply_out_scales": True,
                    "mcg": True,
                    "fast_g_scale": True,
                    "no_refit": True,
                    "post_ldlq_sv": True,
                    "shared_in": shared_in_dict,
                    "key": f"L{layer_idx}.e{e}.up",
                })
                meta_b.append((e, "up_proj"))

            res_b = quantize_exl3_batch(weights_b, hdatas_b, qas_b, progress_str=None, verbose=False)
            for (e, proj_name), (perr, tdict) in zip(meta_b, res_b):
                base = f"model.llm.layers.{layer_idx}.mlp.experts.{e}.{proj_name}"
                for tk, tv in tdict.items():
                    tensors_local[f"{base}.{tk}"] = tv.cpu().contiguous()
                if proj_name == "gate_proj":
                    g_errs.append(float(perr))
                else:
                    u_errs.append(float(perr))

            del weights_b, hdatas_b, qas_b, res_b

        saved_tensors_parts[slot] = tensors_local
        with proxy_lock:
            proxy_stats["gate"].extend(g_errs)
            proxy_stats["up"].extend(u_errs)
        del H_data_dev, H_dev, L_dev, su_dev, H_diag_dev, shared_rms_dev

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_dev) as ex:
        futs = [ex.submit(quant_worker, s, devices[s], splits[s]) for s in range(n_dev)]
        for f in futs:
            f.result()

    t_q = time.time() - t_q0

    # Phase 2D: Merge down_proj verbatim from --base-exl3 + HARD byte-identical suh assertion
    all_exp_tensors = {}
    for part in saved_tensors_parts:
        all_exp_tensors.update(part)
    saved_tensors_parts.clear()

    base_shard = base_dir / f"model-experts-{layer_idx:02d}.safetensors"
    orig_keys = set()
    with safe_open(str(base_shard), framework="pt", device="cpu") as f:
        for k in f.keys():
            orig_keys.add(k)
            if ".down_proj." in k:
                all_exp_tensors[k] = f.get_tensor(k)

    # Hard verification gates BEFORE writing shard!
    assert set(all_exp_tensors.keys()) == orig_keys, (
        f"Layer {layer_idx} key mismatch! missing={len(orig_keys - set(all_exp_tensors))}, "
        f"extra={len(set(all_exp_tensors) - orig_keys)}"
    )
    gu_suh_bytes = {
        t.numpy().tobytes()
        for k, t in all_exp_tensors.items()
        if k.endswith(("gate_proj.suh", "up_proj.suh"))
    }
    assert len(gu_suh_bytes) == 1, f"Layer {layer_idx} FAILED shared_gu_in gate: got {len(gu_suh_bytes)} unique suh!"

    out_file = out_dir / f"model-experts-{layer_idx:02d}.safetensors"
    tmp_file = out_dir / f"model-experts-{layer_idx:02d}.safetensors.tmp"
    save_file(all_exp_tensors, str(tmp_file))
    os.replace(tmp_file, out_file)
    file_bytes = os.path.getsize(out_file)
    del all_exp_tensors

    # Phase 3: post_mlp_convolution + residual -> updated hidden_states & block_states
    t_fwd0 = time.time()
    mlp_out_total = mlp_out_accum[0]
    for s in range(1, n_dev):
        mlp_out_total += mlp_out_accum[s]
    mlp_out_accum.clear()
    mlp_out_total = mlp_out_total.reshape(n_rows, seq_len, H_dim)

    new_hidden = torch.empty_like(hidden_states)
    with torch.no_grad():
        for start in range(0, n_rows, micro_bsz):
            end = min(n_rows, start + micro_bsz)
            mo = mlp_out_total[start:end].to(dev0, dtype=torch.bfloat16)
            mo_conv = layer_mod.post_mlp_convolution(mo, cache=None, conv_mask=conv_mask_dev)
            res = residual_cpu[start:end].to(dev0)
            new_hidden[start:end].copy_((res + mo_conv.float()).to(torch.bfloat16).cpu())

    if layer_mod.is_block_boundary:
        block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
    t_fwd = time.time() - t_fwd0

    del layer_mod, mlp_in_cpu, residual_cpu, mlp_out_total, conv_mask_dev, pos_ids_dev
    gc.collect()
    for d in devices:
        with torch.cuda.device(d):
            torch.cuda.empty_cache()

    t_tot = time.time() - t0
    stats = {
        "layer": layer_idx,
        "bits": {"gate": g_bits, "up": u_bits, "down": int(layer_bits["down"])},
        "shared_gu_suh_unique": 1,
        "g_shared": g_shared,
        "file": out_file.name,
        "bytes": file_bytes,
        "proxy_mean": {
            "gate": sum(proxy_stats["gate"]) / len(proxy_stats["gate"]),
            "up": sum(proxy_stats["up"]) / len(proxy_stats["up"]),
        },
        "seconds": {"calibrate": round(t_cal, 1), "quantize": round(t_q, 1), "forward": round(t_fwd, 1), "total": round(t_tot, 1)},
    }
    return new_hidden, block_states, stats


def finalize_index(base_dir: Path, out_dir: Path):
    print("==> Building model.safetensors.index.json and verifying 48/48 layers...", flush=True)
    new_wm = {}
    for p in sorted(out_dir.glob("model-dense-*.safetensors")):
        with safe_open(str(p), framework="pt", device="cpu") as f:
            for k in f.keys():
                new_wm[k] = p.name

    for L in range(48):
        ef = f"model-experts-{L:02d}.safetensors"
        p = out_dir / ef
        assert p.is_file(), f"Missing {p}"
        gu_suhs = set()
        with safe_open(str(p), framework="pt", device="cpu") as f:
            for k in f.keys():
                new_wm[k] = ef
                if k.endswith(("gate_proj.suh", "up_proj.suh")):
                    gu_suhs.add(f.get_tensor(k).numpy().tobytes())
        assert len(gu_suhs) == 1, f"Final check FAILED on L{L:02d}: unique gu suh = {len(gu_suhs)}"

    base_idx = json.load(open(base_dir / "model.safetensors.index.json"))
    assert set(new_wm.keys()) == set(base_idx["weight_map"].keys()), (
        f"Total key mismatch: new={len(new_wm)} vs base={len(base_idx['weight_map'])}"
    )

    total_size = sum(os.path.getsize(out_dir / s) for s in sorted(set(new_wm.values())))
    with open(out_dir / "model.safetensors.index.json", "w") as f:
        json.dump({"metadata": {"total_size": total_size}, "weight_map": new_wm}, f, indent=2)

    print(
        f"==> VERIFIED 48/48 layers shared_gu_in=1! {len(new_wm)} tensors across "
        f"{len(set(new_wm.values()))} shards ({total_size/1024**3:.2f} GiB) -> {out_dir}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(Path.home() / "models/hf/Inkling-2-Small"))
    ap.add_argument("--base-exl3", default=str(Path.home() / "models/Inkling-2-Small-EXL3-2.15bpw"))
    ap.add_argument("--out", default=str(Path.home() / "models/Inkling-2-Small-EXL3-2.15bpw-sharedgu"))
    ap.add_argument("--plan", default=str(Path(__file__).resolve().parent / "plan-2.15bpw.json"))
    ap.add_argument("--cal-rows", type=int, default=64)
    ap.add_argument("--cal-len", type=int, default=2048)
    ap.add_argument("--micro-bsz", type=int, default=2)
    ap.add_argument("--chunk-experts", type=int, default=16)
    ap.add_argument("--max-layer", type=int, default=47)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    src_dir = Path(args.src)
    base_dir = Path(args.base_exl3)
    out_dir = Path(args.out)
    assert src_dir.resolve() != out_dir.resolve() and base_dir.resolve() != out_dir.resolve(), "Refusing to overwrite source/base!"

    plan = json.load(open(args.plan))
    prepare_base_files(base_dir, out_dir)
    work_dir = out_dir / "_work"
    stats_dir = out_dir / "_stats"
    work_dir.mkdir(parents=True, exist_ok=True)
    stats_dir.mkdir(parents=True, exist_ok=True)

    n_gpu = torch.cuda.device_count()
    assert n_gpu >= 1, "No CUDA GPUs found!"
    devices = [torch.device(f"cuda:{i}") for i in range(n_gpu)]
    print(f"==> requant_shared_gu.py: {n_gpu} GPUs ({[torch.cuda.get_device_name(i) for i in range(n_gpu)]})", flush=True)
    print(f"    base={base_dir} (read-only) -> out={out_dir} | cal={args.cal_rows}x{args.cal_len} | chunk={args.chunk_experts} experts ({args.chunk_experts*2} mats)", flush=True)

    from transformers.models.inkling2.configuration_inkling2 import Inkling2Config
    from transformers.models.inkling2.modeling_inkling2 import (
        Inkling2NormedEmbedding,
        get_relative_distance,
    )
    from transformers.masking_utils import (
        create_causal_mask,
        create_sliding_window_causal_mask,
        create_recurrent_attention_mask,
    )

    cfg = Inkling2Config.from_pretrained(str(src_dir))
    tcfg = cfg.text_config
    reader = CheckpointReader(str(src_dir))

    cal_cache = str(work_dir / f"cal_tokens_{args.cal_rows}x{args.cal_len}.pt")
    cal_toks = build_calibration_tokens(str(src_dir), args.cal_rows, args.cal_len, cache_path=cal_cache)

    start_layer = 0
    if args.resume:
        for L in range(48):
            ef = out_dir / f"model-experts-{L:02d}.safetensors"
            sf = work_dir / f"state_after_L{L:02d}.pt"
            if ef.is_file() and sf.is_file():
                start_layer = L + 1
            else:
                break

    if start_layer > 0:
        print(f"==> Resuming from Layer {start_layer}...", flush=True)
        st = torch.load(work_dir / f"state_after_L{start_layer-1:02d}.pt", map_location="cpu", weights_only=True)
        hidden_states = st["hidden_states"]
        block_states = st["block_states"]
    else:
        print("==> Computing initial embeddings on cuda:0...", flush=True)
        emb = Inkling2NormedEmbedding(tcfg.vocab_size, tcfg.hidden_size, tcfg.pad_token_id, tcfg.rms_norm_eps)
        emb.load_state_dict({
            "weight": reader.get("model.llm.embed.weight"),
            "embed_norm.weight": reader.get("model.llm.embed_norm.weight"),
        })
        emb.to(device=devices[0], dtype=torch.bfloat16).eval()
        with torch.no_grad():
            chunks = [emb(cal_toks[i : i + 16].to(devices[0])).cpu() for i in range(0, args.cal_rows, 16)]
        hidden_states = torch.cat(chunks, dim=0)
        block_states = hidden_states.new_zeros(*hidden_states.shape[:-1], 0, hidden_states.shape[-1])
        del emb
        torch.cuda.empty_cache()

    dummy_in = hidden_states[: args.micro_bsz].to(devices[0], dtype=torch.bfloat16)
    position_ids = torch.arange(args.cal_len, device=devices[0]).unsqueeze(0)
    mask_kwargs = {
        "config": tcfg,
        "inputs_embeds": dummy_in,
        "attention_mask": None,
        "cache": None,
        "position_ids": position_ids,
    }
    causal_masks = {
        "full_attention": create_causal_mask(**mask_kwargs),
        "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
        "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
    }
    rel_dists = {
        "full_attention": get_relative_distance(dummy_in, None, is_sliding=False),
        "sliding_attention": get_relative_distance(dummy_in, None, is_sliding=True),
    }
    causal_masks = {k: (v.cpu() if v is not None else None) for k, v in causal_masks.items()}
    rel_dists = {k: (v.cpu() if v is not None else None) for k, v in rel_dists.items()}
    position_ids = position_ids.cpu()
    del dummy_in
    torch.cuda.empty_cache()

    t_run0 = time.time()
    layer_times = []
    for L in range(start_layer, min(48, args.max_layer + 1)):
        lb = plan["layers"][str(L)]
        print(f"\n==> [Layer {L:02d}/47] shared_gu g=u={lb['gate']} (down={lb['down']} copied) ...", flush=True)
        hidden_states, block_states, stats = quantize_layer_shared_gu(
            L, tcfg, reader, base_dir, lb, hidden_states, block_states,
            causal_masks, rel_dists, position_ids, devices, out_dir,
            micro_bsz=args.micro_bsz, chunk_experts=args.chunk_experts,
        )
        with open(stats_dir / f"L{L:02d}.json", "w") as f:
            json.dump(stats, f, indent=2)

        state_path = work_dir / f"state_after_L{L:02d}.pt"
        torch.save({"hidden_states": hidden_states, "block_states": block_states}, state_path)
        prev_state = work_dir / f"state_after_L{L-1:02d}.pt"
        if prev_state.is_file():
            prev_state.unlink()

        layer_times.append(stats["seconds"]["total"])
        avg_s = sum(layer_times) / len(layer_times)
        rem_layers = 47 - L
        eta_min = rem_layers * avg_s / 60.0
        print(
            f"    DONE L{L:02d} in {stats['seconds']['total']:.1f}s "
            f"(cal={stats['seconds']['calibrate']}s, quant={stats['seconds']['quantize']}s, fwd={stats['seconds']['forward']}s) | "
            f"proxy g={stats['proxy_mean']['gate']:.5f} u={stats['proxy_mean']['up']:.5f} | "
            f"shared_suh=1 PASS | size={stats['bytes']/1024**3:.3f} GiB | ETA={eta_min:.1f} min",
            flush=True,
        )

    reader.close()
    if args.max_layer >= 47:
        finalize_index(base_dir, out_dir)
        shutil.rmtree(work_dir, ignore_errors=True)
        print(f"==> ALL 48 LAYERS COMPLETE in {(time.time() - t_run0)/60.0:.1f} min! Output: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
