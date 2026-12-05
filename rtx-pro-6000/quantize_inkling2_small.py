#!/usr/bin/env python3
"""
Dual-GPU sequential EXL3 (mcg codebook) quantizer for thinkingmachines/Inkling-2-Small.
Produces a 100% TensorFold-native checkpoint matching Mia-AiLab's EXL3 mcg schema
(model-experts-00..47.safetensors + BF16/FP32 dense shards + mtp.safetensors).

Usage:
  CUDA_VISIBLE_DEVICES=0,1 python3 quantize_inkling2_small.py \
      --src $HOME/models/hf/Inkling-2-Small \
      --out $HOME/models/Inkling-2-Small-EXL3-2.15bpw \
      --plan ./rtx-pro-6000/plan-2.15bpw.json \
      --cal-rows 128 --cal-len 2048 --resume
"""
import argparse
import concurrent.futures
import gc
import json
import math
import os
import re
import shutil
import threading
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


# ---------------------------------------------------------------------------
# Exact Inkling-2-Small NVFP4 (L0-39) & MXFP8 (L40-47) -> FP32 dequantizers
# Verified against TensorFold patches/0001, patches/0005, and transformers 5.25.1
# ---------------------------------------------------------------------------
FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def dequant_nvfp4_2d(w_u8: torch.Tensor, scale_e4m3: torch.Tensor, amax: float, denom: float) -> torch.Tensor:
    """Dequantize one expert's NVFP4 matrix: u8 [out, in//2], e4m3 [out, in//16] -> fp32 [out, in]."""
    dev = w_u8.device
    lut = FP4_LUT.to(dev)
    lo = (w_u8 & 0x0F).to(torch.int64)
    hi = ((w_u8 >> 4) & 0x0F).to(torch.int64)
    # Low nibble is even column (matches TensorFold nvfp4q::e2m1 << (4*i))
    vals = torch.stack((lut[lo], lut[hi]), dim=-1).reshape(w_u8.shape[0], -1)
    sc = scale_e4m3.to(torch.float32).repeat_interleave(16, dim=-1)
    outer = float(amax) / float(denom)
    return vals * sc * outer


def dequant_mxfp8_2d(w_e4m3: torch.Tensor, scale_ue8m0: torch.Tensor) -> torch.Tensor:
    """Dequantize one expert's MXFP8 matrix: f8_e4m3 [out, in], u8 UE8M0 [out, in//32] -> fp32 [out, in]."""
    vals = w_e4m3.to(torch.float32)
    sc = torch.exp2(scale_ue8m0.to(torch.float32) - 127.0).repeat_interleave(32, dim=-1)
    return vals * sc


# ---------------------------------------------------------------------------
# Exact transformers 5.25.1 inkling2_text key renamer for a single layer
# ---------------------------------------------------------------------------
LAYER_KEY_RULES = [
    (re.compile(r"^model\.llm\.layers\.\d+\."), ""),
    (re.compile(r"^mlp\.gate\.bias$"), "mlp.gate.e_score_correction_bias"),
    (re.compile(r"^attn\."), "self_attn."),
    (re.compile(r"^self_attn\.wq_du"), "self_attn.q_proj.linear"),
    (re.compile(r"^self_attn\.wk_dv"), "self_attn.k_proj.linear"),
    (re.compile(r"^self_attn\.wv_dv"), "self_attn.v_proj.linear"),
    (re.compile(r"^self_attn\.k_sconv\."), "self_attn.k_proj.sconv."),
    (re.compile(r"^self_attn\.v_sconv\."), "self_attn.v_proj.sconv."),
    (re.compile(r"^self_attn\.rel_logits_proj\."), "self_attn.relative_position_bias."),
    (re.compile(r"^self_attn\.wr_du"), "self_attn.relative_position_bias.linear"),
    (re.compile(r"^self_attn\.q_l2_clip\."), "self_attn.q_proj.norm."),
    (re.compile(r"^self_attn\.rel_l2_clip\."), "self_attn.relative_position_bias.norm."),
    (re.compile(r"^self_attn\.wo_ud"), "self_attn.o_proj.linear"),
    (re.compile(r"^self_attn\.gate_attn"), "self_attn.o_proj.gate_proj"),
    (re.compile(r"^self_attn\.attn_sink_proj"), "self_attn.sink_proj"),
    (re.compile(r"^attn_sconv\."), "post_attention_convolution."),
    (re.compile(r"^mlp_sconv\."), "post_mlp_convolution."),
    (re.compile(r"(convolution|sconv)\.weight(?!_)"), r"\1.conv1d.weight"),
    (re.compile(r"(convolution|sconv)\.static_w"), r"\1.static_weight"),
    (re.compile(r"(convolution|sconv)\.weight_proj"), r"\1.weight_proj.weight"),
    (re.compile(r"^mlp_norm"), "post_attention_layernorm"),
    (re.compile(r"^attn_norm"), "input_layernorm"),
    (re.compile(r"^(q|k|v)_input_norm"), r"\1_input_layernorm"),
]


def map_layer_key(src_key: str) -> str:
    k = src_key
    for pat, repl in LAYER_KEY_RULES:
        k = pat.sub(repl, k)
    return k


class CheckpointReader:
    """Lazy safetensors reader backed by model.safetensors.index.json."""

    def __init__(self, src_dir: str):
        self.src_dir = Path(src_dir)
        idx_path = self.src_dir / "model.safetensors.index.json"
        self.weight_map = json.load(open(idx_path))["weight_map"]
        self._handles = {}

    def _open(self, shard: str):
        if shard not in self._handles:
            if len(self._handles) >= 4:
                old = next(iter(self._handles))
                del self._handles[old]
            self._handles[shard] = safe_open(str(self.src_dir / shard), framework="pt", device="cpu")
        return self._handles[shard]

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def get(self, key: str) -> torch.Tensor:
        return self._open(self.weight_map[key]).get_tensor(key)

    def keys_with_prefix(self, prefix: str) -> list[str]:
        return [k for k in self.weight_map if k.startswith(prefix)]

    def close(self):
        self._handles.clear()


def build_calibration_tokens(src_dir: str, cal_rows: int, cal_len: int, cache_path: str | None = None) -> torch.Tensor:
    """Build deterministic calibration token matrix [cal_rows, cal_len] from exllamav3 standard_cal_data."""
    if cache_path and os.path.isfile(cache_path):
        toks = torch.load(cache_path, map_location="cpu", weights_only=True)
        if toks.shape == (cal_rows, cal_len):
            return toks

    from transformers import AutoTokenizer
    import exllamav3
    cal_dir = Path(exllamav3.__file__).resolve().parent / "conversion" / "standard_cal_data"
    sources = [
        ("code.utf8", 0.35),
        ("technical.utf8", 0.25),
        ("wiki.utf8", 0.20),
        ("c4.utf8", 0.15),
        ("multilingual.utf8", 0.05),
    ]
    tok = AutoTokenizer.from_pretrained(src_dir, use_fast=True)
    rows = []
    for fname, frac in sources:
        n_want = max(1, round(cal_rows * frac))
        text = (cal_dir / fname).read_text(encoding="utf-8", errors="ignore")
        ids = tok.encode(text, add_special_tokens=False)
        while len(ids) < n_want * cal_len:
            ids = ids + ids
        for r in range(n_want):
            rows.append(ids[r * cal_len : (r + 1) * cal_len])
    rows = rows[:cal_rows]
    toks = torch.tensor(rows, dtype=torch.long)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        torch.save(toks, cache_path)
    return toks


def load_layer_dense_into_module(reader: CheckpointReader, layer_idx: int, layer_mod: torch.nn.Module):
    """Load non-expert weights for decoder layer `layer_idx` into a transformers Inkling2DecoderLayer."""
    prefix = f"model.llm.layers.{layer_idx}."
    sd = {}
    for k in reader.keys_with_prefix(prefix):
        if ".mlp.experts." in k:
            continue
        tgt = map_layer_key(k)
        sd[tgt] = reader.get(k)
    if layer_idx >= 1:
        aq_key = f"model.llm.attn_res.attn_queries.{layer_idx - 1}"
        if reader.has(aq_key):
            sd["attention_input.query"] = reader.get(aq_key)
    mq_key = f"model.llm.attn_res.mlp_queries.{layer_idx}"
    if reader.has(mq_key):
        sd["mlp_input.query"] = reader.get(mq_key)

    missing, unexpected = layer_mod.load_state_dict(sd, strict=False, assign=True)
    real_missing = [m for m in missing if not m.startswith("mlp.experts.")]
    if real_missing or unexpected:
        raise RuntimeError(
            f"Layer {layer_idx} dense key mismatch! missing={real_missing}, unexpected={unexpected}"
        )


def load_layer_experts_raw(reader: CheckpointReader, layer_idx: int) -> dict:
    """Load raw packed NVFP4 or MXFP8 expert tensors for layer `layer_idx` onto CPU."""
    p = f"model.llm.layers.{layer_idx}.mlp.experts."
    w13 = reader.get(p + "w13_weight")
    w2 = reader.get(p + "w2_weight")
    fmt = "nvfp4" if w13.dtype == torch.uint8 else "mxfp8"
    out = {
        "fmt": fmt,
        "w13": w13,
        "w13_scale": reader.get(p + "w13_weight_scale"),
        "w2": w2,
        "w2_scale": reader.get(p + "w2_weight_scale"),
    }
    if fmt == "nvfp4":
        out["w13_amax"] = reader.get(p + "w13_weight_amax").float()
        out["w13_denom"] = float(reader.get(p + "w13_weight_outer_scale_denominator").float().item())
        out["w2_amax"] = reader.get(p + "w2_weight_amax").float()
        out["w2_denom"] = float(reader.get(p + "w2_weight_outer_scale_denominator").float().item())
    return out


def dequant_one_expert(raw: dict, e: int, device: torch.device):
    """Dequantize expert `e` to fp32 (gate_w [H, inter], up_w [H, inter], down_w [inter, H]) on `device`."""
    if raw["fmt"] == "nvfp4":
        w13 = dequant_nvfp4_2d(
            raw["w13"][e].to(device),
            raw["w13_scale"][e].to(device),
            raw["w13_amax"][e].item(),
            raw["w13_denom"],
        )
        w2 = dequant_nvfp4_2d(
            raw["w2"][e].to(device),
            raw["w2_scale"][e].to(device),
            raw["w2_amax"][e].item(),
            raw["w2_denom"],
        )
    else:
        w13 = dequant_mxfp8_2d(raw["w13"][e].to(device), raw["w13_scale"][e].to(device))
        w2 = dequant_mxfp8_2d(raw["w2"][e].to(device), raw["w2_scale"][e].to(device))
    # CRITICAL: w13 is row-interleaved [gate_0, up_0, gate_1, up_1, ...] (Interleave(dim=1))!
    # exllamav3 quantize_exl3 expects row-major (in_features, out_features)
    gate_w = w13[0::2, :].T.contiguous()   # [4608, 2304]
    up_w = w13[1::2, :].T.contiguous()     # [4608, 2304]
    down_w = w2.T.contiguous()             # [2304, 4608]
    return gate_w, up_w, down_w


def softcapped_swiglu_fp32(gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    g = torch.tanh(gate / gate_cap) * gate_cap * torch.sigmoid(gate)
    u = torch.tanh(up / up_cap) * up_cap
    return g * u


def quantize_layer(
    layer_idx: int,
    text_cfg,
    reader: CheckpointReader,
    layer_bits: dict,
    hidden_states: torch.Tensor,
    block_states: torch.Tensor,
    causal_masks: dict,
    rel_dists: dict,
    position_ids: torch.Tensor,
    devices: list[torch.device],
    out_dir: Path,
    eb_alpha: float = 0.1,
    eb_floor: float = 1024.0,
    micro_bsz: int = 2,
):
    from transformers.models.inkling2.modeling_inkling2 import (
        Inkling2SlidingDecoderLayer,
        Inkling2FullDecoderLayer,
    )
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3

    t0 = time.time()
    n_rows, seq_len, H_dim = hidden_states.shape
    n_tokens = n_rows * seq_len
    n_experts = text_cfg.n_routed_experts
    inter_dim = text_cfg.moe_intermediate_size
    gate_cap = float(text_cfg.mlp_gate_softcap)
    up_cap = float(text_cfg.mlp_up_softcap)

    dev0 = devices[0]
    is_sliding = text_cfg.layer_types[layer_idx] == "hybrid_sliding"
    LayerCls = Inkling2SlidingDecoderLayer if is_sliding else Inkling2FullDecoderLayer
    with torch.device("meta"):
        layer_mod = LayerCls(text_cfg, layer_idx)
    layer_mod = layer_mod.to_empty(device="cpu")
    load_layer_dense_into_module(reader, layer_idx, layer_mod)
    layer_mod.mlp.experts.gate_up_proj = torch.nn.Parameter(torch.empty(0), requires_grad=False)
    layer_mod.mlp.experts.down_proj = torch.nn.Parameter(torch.empty(0), requires_grad=False)
    # Move to dev0 preserving exact checkpoint dtypes (bf16 projections, fp32 router/sconv/attn_res!)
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
                    q_hs = k_hs = v_hs = hs
                else:
                    q_hs, k_hs, v_hs = layer_mod.attention_input(bs, hs)
                q_in = layer_mod.q_input_layernorm(q_hs).to(torch.bfloat16)
                k_in = layer_mod.k_input_layernorm(k_hs).to(torch.bfloat16)
                v_in = layer_mod.v_input_layernorm(v_hs).to(torch.bfloat16)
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

    # Phase 2: Dual-GPU parallel quantization of all 384 experts
    t_q0 = time.time()
    raw_experts = load_layer_experts_raw(reader, layer_idx)
    g_bits = int(layer_bits["gate"])
    u_bits = int(layer_bits["up"])
    d_bits = int(layer_bits["down"])

    n_dev = len(devices)
    splits = [list(range(e0, n_experts, n_dev)) for e0 in range(n_dev)]
    mlp_out_accum = [torch.zeros((n_tokens, H_dim), dtype=torch.float32) for _ in range(n_dev)]
    saved_tensors_parts = [{} for _ in range(n_dev)]
    proxy_stats = {"gate": [], "up": [], "down": []}
    proxy_lock = threading.Lock()

    def worker(slot: int, dev: torch.device, expert_ids: list[int]):
        torch.cuda.set_device(dev)
        H_all_dev = H_all_gu_cpu.to(dev)
        out_local = torch.zeros((n_tokens, H_dim), dtype=torch.float32, device="cpu")
        tensors_local = {}
        g_errs, u_errs, d_errs = [], [], []
        eye_down = torch.eye(inter_dim, dtype=torch.float64, device=dev)

        for e in expert_ids:
            s_idx = int(offsets[e].item())
            e_idx = int(offsets[e + 1].item())
            n_e = e_idx - s_idx

            if n_e > 0:
                tok_ids = sorted_tok[s_idx:e_idx]
                wts = sorted_wt[s_idx:e_idx].to(dev)
                x_e = mlp_in_cpu[tok_ids].to(dev, dtype=torch.float32)
                H_e = (x_e.T.double() @ x_e.double()) / float(n_e)
                w_all = max(eb_alpha, eb_floor / (float(n_e) + eb_floor))
                H_gu = (1.0 - w_all) * H_e + w_all * H_all_dev
                H_gu_count = max(n_e, int(eb_floor))
            else:
                x_e = None
                wts = None
                H_gu = H_all_dev.clone()
                H_gu_count = int(eb_floor)

            gate_w, up_w, down_w = dequant_one_expert(raw_experts, e, dev)

            H_gu_data = {
                "H": (H_gu * float(H_gu_count)).to(torch.float32),
                "count": H_gu_count,
                "finalized": False,
                "device": dev,
            }
            seed_base = layer_idx * 10000 + e * 10
            qa_g = {
                "seed": seed_base + 1,
                "K": g_bits,
                "devices": [dev],
                "device_ratios": None,
                "apply_out_scales": True,
                "mcg": True,
                "key": f"L{layer_idx}.e{e}.gate",
            }
            gate_q, g_err, g_tensors = quantize_exl3(gate_w, H_gu_data, qa_g, return_weight_q=True)

            qa_u = {
                "seed": seed_base + 2,
                "K": u_bits,
                "devices": [dev],
                "device_ratios": None,
                "apply_out_scales": True,
                "mcg": True,
                "key": f"L{layer_idx}.e{e}.up",
            }
            up_q, u_err, u_tensors = quantize_exl3(up_w, H_gu_data, qa_u, return_weight_q=True)

            if n_e > 0:
                g_act = x_e @ gate_q
                u_act = x_e @ up_q
                mid = softcapped_swiglu_fp32(g_act, u_act, gate_cap, up_cap)
                H_d = (mid.T.double() @ mid.double()) / float(n_e)
                if n_e < eb_floor:
                    d_scale = float(torch.diag(H_d).mean().item())
                    if not math.isfinite(d_scale) or d_scale <= 0:
                        d_scale = 1.0
                    w_reg = eb_floor / (float(n_e) + eb_floor) * eb_alpha
                    H_d = (1.0 - w_reg) * H_d + w_reg * d_scale * eye_down
                H_d_count = max(n_e, int(eb_floor))
            else:
                mid = None
                H_d = eye_down.clone()
                H_d_count = int(eb_floor)

            H_d_data = {
                "H": (H_d * float(H_d_count)).to(torch.float32),
                "count": H_d_count,
                "finalized": False,
                "device": dev,
            }
            qa_d = {
                "seed": seed_base + 3,
                "K": d_bits,
                "devices": [dev],
                "device_ratios": None,
                "apply_out_scales": True,
                "mcg": True,
                "key": f"L{layer_idx}.e{e}.down",
            }
            down_q, d_err, d_tensors = quantize_exl3(down_w, H_d_data, qa_d, return_weight_q=True)

            if n_e > 0:
                y_e = (mid @ down_q) * wts.unsqueeze(-1)
                out_local.index_add_(0, tok_ids, y_e.cpu())

            base = f"model.llm.layers.{layer_idx}.mlp.experts.{e}"
            for proj_name, tdict in (("gate_proj", g_tensors), ("up_proj", u_tensors), ("down_proj", d_tensors)):
                for tk, tv in tdict.items():
                    tensors_local[f"{base}.{proj_name}.{tk}"] = tv.cpu().contiguous()

            g_errs.append(float(g_err))
            u_errs.append(float(u_err))
            d_errs.append(float(d_err))

            del gate_w, up_w, down_w, gate_q, up_q, down_q, H_gu_data, H_d_data
            if x_e is not None:
                del x_e, wts, mid, y_e

        mlp_out_accum[slot] = out_local
        saved_tensors_parts[slot] = tensors_local
        with proxy_lock:
            proxy_stats["gate"].extend(g_errs)
            proxy_stats["up"].extend(u_errs)
            proxy_stats["down"].extend(d_errs)

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_dev) as ex:
        futs = [ex.submit(worker, slot, devices[slot], splits[slot]) for slot in range(n_dev)]
        for f in futs:
            f.result()

    t_q = time.time() - t_q0

    all_exp_tensors = {}
    for part in saved_tensors_parts:
        all_exp_tensors.update(part)
    saved_tensors_parts.clear()
    out_file = out_dir / f"model-experts-{layer_idx:02d}.safetensors"
    tmp_file = out_dir / f"model-experts-{layer_idx:02d}.safetensors.tmp"
    save_file(all_exp_tensors, str(tmp_file))
    os.replace(tmp_file, out_file)
    file_bytes = os.path.getsize(out_file)
    del all_exp_tensors, raw_experts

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
        "bits": {"gate": g_bits, "up": u_bits, "down": d_bits},
        "file": out_file.name,
        "bytes": file_bytes,
        "routed": {
            "min": int(counts.min().item()),
            "median": float(counts.float().median().item()),
            "max": int(counts.max().item()),
            "zero": int((counts == 0).sum().item()),
        },
        "proxy_mean": {
            "gate": sum(proxy_stats["gate"]) / len(proxy_stats["gate"]),
            "up": sum(proxy_stats["up"]) / len(proxy_stats["up"]),
            "down": sum(proxy_stats["down"]) / len(proxy_stats["down"]),
        },
        "seconds": {"calibrate": round(t_cal, 1), "quantize": round(t_q, 1), "forward": round(t_fwd, 1), "total": round(t_tot, 1)},
    }
    return new_hidden, block_states, stats


def package_checkpoint(src_dir: Path, out_dir: Path, plan: dict):
    """Package dense BF16/FP32 tensors, mtp.safetensors, config.json, tokenizer, and index."""
    print("==> Packaging dense weights, MTP, config.json, and model.safetensors.index.json...", flush=True)
    src_idx = json.load(open(src_dir / "model.safetensors.index.json"))
    src_wm = src_idx["weight_map"]

    for fname in [
        "chat_template.jinja", "generation_config.json", "processor_config.json",
        "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "mtp.safetensors",
    ]:
        sp = src_dir / fname
        if sp.is_file():
            dp = out_dir / fname
            if not dp.is_file() or os.path.getsize(dp) != os.path.getsize(sp):
                shutil.copy2(sp, dp)

    dense_keys = sorted(k for k in src_wm if ".mlp.experts." not in k)
    reader = CheckpointReader(str(src_dir))
    new_wm = {}
    shard_tensors = {}
    shard_bytes = 0
    shard_idx = 0
    SHARD_LIMIT = 4 * 1024**3

    def flush_shard():
        nonlocal shard_idx, shard_tensors, shard_bytes
        if not shard_tensors:
            return
        shard_idx += 1
        sname = f"model-dense-{shard_idx:05d}.safetensors"
        save_file(shard_tensors, str(out_dir / sname))
        for k in shard_tensors:
            new_wm[k] = sname
        shard_tensors = {}
        shard_bytes = 0

    for k in dense_keys:
        t = reader.get(k)
        nb = t.numel() * t.element_size()
        if shard_bytes > 0 and shard_bytes + nb > SHARD_LIMIT:
            flush_shard()
        shard_tensors[k] = t
        shard_bytes += nb
    flush_shard()
    reader.close()

    for L in range(48):
        ef = f"model-experts-{L:02d}.safetensors"
        with safe_open(str(out_dir / ef), framework="pt", device="cpu") as f:
            for k in f.keys():
                new_wm[k] = ef

    total_size = sum(os.path.getsize(out_dir / s) for s in sorted(set(new_wm.values())))
    with open(out_dir / "model.safetensors.index.json", "w") as f:
        json.dump({"metadata": {"total_size": total_size}, "weight_map": new_wm}, f, indent=2)

    cfg = json.load(open(src_dir / "config.json"))
    bpw = round(float(plan["expert_bpw_nominal"]), 2)
    cfg["quantization_config"] = {
        "quant_method": "exl3",
        "bits": bpw,
        "expert_bpw": bpw,
        "head_bits": 16,
        "codebook": "mcg",
        "out_scales": "always",
    }
    with open(out_dir / "config.json", "w") as f:
        json.dump(cfg, f, indent=2)
    shutil.copy2(plan["_plan_path"], out_dir / "plan.json")
    print(f"==> Packaged {len(new_wm)} tensors across {len(set(new_wm.values()))} shards ({total_size/1024**3:.2f} GiB)!", flush=True)


def run_self_test(plan_path: str):
    """CPU-only self-test: verifies NVFP4/MXFP8 dequant math, Interleave, key mapping, and plan schema."""
    from transformers.models.inkling2.configuration_inkling2 import Inkling2Config
    from transformers.models.inkling2.modeling_inkling2 import (
        Inkling2SlidingDecoderLayer,
        Inkling2FullDecoderLayer,
    )
    from exllamav3.modules.quant.exl3_lib.quantize import codebook_mcg_mult

    print("=== [SELF-TEST] Checking exllamav3 & plan ===")
    assert codebook_mcg_mult == 0xCBAC1FED
    plan = json.load(open(plan_path))
    assert len(plan["layers"]) == 48
    for i in range(48):
        b = plan["layers"][str(i)]
        assert b["gate"] == b["up"], f"Layer {i} gate != up"
        assert b["gate"] in (2, 3, 4) and b["down"] in (2, 3, 4)
    print(f"  Plan OK: {plan['total_projection_bits']}/144 = {plan['expert_bpw_nominal']:.4f} bpw")

    print("=== [SELF-TEST] Checking NVFP4 & MXFP8 exact dequantizers ===")
    w_u8 = torch.full((2, 8), 0x21, dtype=torch.uint8)
    sc_e4m3 = torch.full((2, 1), 2.0, dtype=torch.float8_e4m3fn)
    dq4 = dequant_nvfp4_2d(w_u8, sc_e4m3, amax=2688.0, denom=2688.0)
    assert torch.allclose(dq4[:, 0::2], torch.full((2, 8), 1.0))
    assert torch.allclose(dq4[:, 1::2], torch.full((2, 8), 2.0))
    w_f8 = torch.full((2, 32), 1.5, dtype=torch.float8_e4m3fn)
    sc_ue8 = torch.full((2, 1), 129, dtype=torch.uint8)
    dq8 = dequant_mxfp8_2d(w_f8, sc_ue8)
    assert torch.allclose(dq8, torch.full((2, 32), 6.0))
    print("  NVFP4 & MXFP8 dequant math OK!")

    print("=== [SELF-TEST] Checking Inkling2SlidingDecoderLayer & Inkling2FullDecoderLayer key mapping ===")
    cfg_path = os.path.join(os.path.expanduser("~"), "models", "hf", "Inkling-2-Small", "config.json")
    cfg = Inkling2Config.from_dict(json.load(open(cfg_path)))
    tcfg = cfg.text_config
    with torch.device("meta"):
        l0 = Inkling2SlidingDecoderLayer(tcfg, 0)
        l5 = Inkling2FullDecoderLayer(tcfg, 5)
    l0_need = {k for k in l0.state_dict() if not k.startswith("mlp.experts.")}
    l5_need = {k for k in l5.state_dict() if not k.startswith("mlp.experts.")}
    print(f"  L0 sliding expects {len(l0_need)} dense keys; L5 global expects {len(l5_need)} dense keys")
    idx_local = Path.home() / "models/hf/Inkling-2-Small/model.safetensors.index.json"
    if idx_local.is_file():
        wm = json.load(open(idx_local))["weight_map"]
    else:
        import urllib.request
        wm = json.loads(urllib.request.urlopen(
            "https://huggingface.co/thinkingmachines/Inkling-2-Small/resolve/main/model.safetensors.index.json"
        ).read())["weight_map"]
    for L, need in ((0, l0_need), (5, l5_need)):
        got = {map_layer_key(k) for k in wm if k.startswith(f"model.llm.layers.{L}.") and ".mlp.experts." not in k}
        if L >= 1:
            got.add("attention_input.query")
        got.add("mlp_input.query")
        miss = need - got
        extra = got - need
        assert not miss and not extra, f"L{L} mismatch! miss={miss}, extra={extra}"
        print(f"  Layer {L} key mapping 100% EXACT ({len(got)}/{len(need)} keys matched!)")
    print("=== [SELF-TEST] ALL CHECKS PASSED! ===")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=str, default=str(Path.home() / "models/hf/Inkling-2-Small"))
    ap.add_argument("--out", type=str, default=str(Path.home() / "models/Inkling-2-Small-EXL3-2.15bpw"))
    ap.add_argument("--plan", type=str, default=str(Path(__file__).resolve().parent / "plan-2.15bpw.json"))
    ap.add_argument("--cal-rows", type=int, default=128)
    ap.add_argument("--cal-len", type=int, default=2048)
    ap.add_argument("--micro-bsz", type=int, default=2)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-layer", type=int, default=47)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test(args.plan)
        return

    src_dir = Path(args.src)
    out_dir = Path(args.out)
    work_dir = out_dir / "_work"
    stats_dir = out_dir / "quant_layers"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    stats_dir.mkdir(parents=True, exist_ok=True)

    plan = json.load(open(args.plan))
    plan["_plan_path"] = args.plan

    n_gpus = torch.cuda.device_count()
    assert n_gpus >= 1, "No CUDA GPUs visible!"
    devices = [torch.device(f"cuda:{i}") for i in range(n_gpus)]
    print(f"==> Inkling-2-Small EXL3 mcg quantizer | {n_gpus} GPU(s): {[torch.cuda.get_device_name(i) for i in range(n_gpus)]}", flush=True)
    print(f"==> Plan: {args.plan} ({plan['expert_bpw_nominal']:.4f} bpw, {plan['total_projection_bits']}/144 bits)", flush=True)
    print(f"==> Calibration: {args.cal_rows} rows x {args.cal_len} tokens = {args.cal_rows * args.cal_len:,} tokens", flush=True)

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

    cfg = Inkling2Config.from_dict(json.load(open(src_dir / "config.json")))
    tcfg = cfg.text_config
    tcfg._attn_implementation = "sdpa"
    reader = CheckpointReader(str(src_dir))

    cal_toks = build_calibration_tokens(str(src_dir), args.cal_rows, args.cal_len, str(work_dir / "cal_tokens.pt"))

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
        print(f"==> Resuming from Layer {start_layer} (loading saved activations from L{start_layer-1:02d})...", flush=True)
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
        print(f"\n==> [Layer {L:02d}/47] g={lb['gate']} u={lb['up']} d={lb['down']} ...", flush=True)
        hidden_states, block_states, stats = quantize_layer(
            L, tcfg, reader, lb, hidden_states, block_states,
            causal_masks, rel_dists, position_ids, devices, out_dir,
            micro_bsz=args.micro_bsz,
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
            f"proxy g={stats['proxy_mean']['gate']:.5f} u={stats['proxy_mean']['up']:.5f} d={stats['proxy_mean']['down']:.5f} | "
            f"size={stats['bytes']/1024**3:.3f} GiB | ETA={eta_min:.1f} min",
            flush=True,
        )

    reader.close()
    if args.max_layer >= 47:
        package_checkpoint(src_dir, out_dir, plan)
        shutil.rmtree(work_dir, ignore_errors=True)
        print(f"==> ALL 48 LAYERS COMPLETE in {(time.time() - t_run0)/60.0:.1f} min! Output: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
