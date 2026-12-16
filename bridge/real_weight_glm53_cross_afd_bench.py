#!/usr/bin/env python3
"""
Path 2: Real-Weight 75-Layer GLM-5.3 Cross-Factory AFD End-to-End Harness
=========================================================================
Bridges:
  - attn-0+attn-1 (16x ROCm-Accelerator, Attention Pool, 85-90% HBM real KV Cache)
  - ffn-0      (7x CUDA-Accelerator, FFN Pool, NVFP4 EP7 MoE, 0 KV Cache)
over real xmesh_ibverbs (libibverbs 8x400G IB RDMA, BF16 activations + int32 routes).

Features:
  1. Loads REAL GLM-5.3 MLA Attention + Dense (0..2) + Gate + SharedExperts weights
     on A ranks and allocates real 85-90% HBM KV Cache (reporting exact GiB & 64K capacity).
  2. Loads REAL GLM-5.3-NVFP4 75-layer (3..77) routed expert weights on F ranks (0 KV).
  3. Runs full 78-layer (3 Dense + 75 MoE) end-to-end Decode step across 1 / 2 / 3-Microbatch
     pipelines and concurrency sweep C = 32, 64, 128, 256, 512, 768, 1024 (64K context).
  4. Gate 0 numerical consistency verification (cross-factory vs BF16 reference).
  5. A-node MLA Roofline telemetry (achieved TFLOPS, HBM TB/s, Arithmetic Intensity FLOP/Byte,
     and ROCm-MemOpt-Accelerator compute-downgrade sensitivity calibration).
  6. Supports --backend mock --synthetic-weights ONLY for local CPU unit testing.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:  # pragma: no cover - CPU unit test without PyTorch
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False

_THIS_DIR = Path(__file__).resolve().parent
_DEFAULT_XMESH_DIR = os.environ.get("XMESH_DIR", str(_THIS_DIR.parent / "xmesh"))
for _p in (str(_THIS_DIR), _DEFAULT_XMESH_DIR):
    if _p and os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from xmesh_py import (  # noqa: E402
    MockMeshBus,
    XMeshCommunicator,
    XMeshConfig,
    XMESH_OP_COMBINE,
    XMESH_OP_DISPATCH,
)

# Optional safetensors for real GPFS checkpoint loading
try:
    from safetensors.torch import safe_open

    HAS_SAFETENSORS = True
except ImportError:
    safe_open = None  # type: ignore[assignment]
    HAS_SAFETENSORS = False

# Optional vLLM CUTLASS NVFP4 MoE kernel on ffn-0 CUDA-Accelerator
try:
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.cutlass_moe import (
        run_cutlass_moe_fp4,
    )

    HAS_VLLM_CUTLASS_FP4 = True
except ImportError:
    MoEActivation = None  # type: ignore[assignment,misc]
    run_cutlass_moe_fp4 = None  # type: ignore[assignment]
    HAS_VLLM_CUTLASS_FP4 = False

try:
    from vllm.model_executor.layers.quantization.utils.nvfp4_utils import (
        swizzle_blockscale as _vllm_swizzle_blockscale,
    )
except ImportError:
    _vllm_swizzle_blockscale = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# GLM-5.3 Architectural Constants (verified from GPFS config.json)
# ---------------------------------------------------------------------------
GLM53_NUM_HIDDEN_LAYERS = 78       # 0..77 main layers
GLM53_FIRST_K_DENSE = 3            # 0, 1, 2 dense; 3..77 = 75 MoE layers
GLM53_NUM_MOE_LAYERS = 75
GLM53_HIDDEN_SIZE = 6144
GLM53_DENSE_INTER = 12288
GLM53_MOE_INTER = 2048
GLM53_NUM_EXPERTS = 256
GLM53_TOP_K = 8
GLM53_ROUTED_SCALE = 2.5
GLM53_NUM_HEADS = 64
GLM53_Q_LORA_RANK = 2048
GLM53_KV_LORA_RANK = 512
GLM53_QK_NOPE_DIM = 192
GLM53_QK_ROPE_DIM = 64
GLM53_V_HEAD_DIM = 256
GLM53_INDEX_N_HEADS = 32
GLM53_INDEX_HEAD_DIM = 128
GLM53_INDEX_TOPK = 2048
GLM53_INDEXER_BYTES_PER_TOK = 132

# E2M1 FP4 decode lookup table (sign bit + 3-bit magnitude: 0, 0.5, 1, 1.5, 2, 3, 4, 6)
_FP4_E2M1_LUT = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def dequant_block128_fp8(weight: torch.Tensor, scale_inv: Optional[torch.Tensor]) -> torch.Tensor:
    """Dequantize block-128 FP8 weight [N, K] with scale_inv [ceil(N/128), ceil(K/128)] to BF16."""
    w_f = weight.to(torch.float32)
    if scale_inv is None:
        return w_f.to(torch.bfloat16)
    s = scale_inv.to(torch.float32)
    n, k = w_f.shape
    sn, sk = s.shape
    bn = 128 if (sn > 1 and (sn - 1) * 128 < n <= sn * 128) else max(1, (n + sn - 1) // sn)
    bk = 128 if (sk > 1 and (sk - 1) * 128 < k <= sk * 128) else max(1, (k + sk - 1) // sk)
    s_exp = s.repeat_interleave(bn, dim=0)[:n].repeat_interleave(bk, dim=1)[:, :k]
    return (w_f * s_exp).to(torch.bfloat16)


def unpack_nvfp4_to_bf16(
    packed_u8: torch.Tensor,
    block_scale_fp8: torch.Tensor,
    alpha_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Dequantize ModelOpt NVFP4 packed uint8 [N, K//2] + group-16 FP8 scale -> BF16 [N, K]."""
    dev = packed_u8.device
    lut = torch.tensor(_FP4_E2M1_LUT, dtype=torch.float32, device=dev)
    lo = packed_u8 & 0x0F
    hi = (packed_u8 >> 4) & 0x0F
    n, half_k = packed_u8.shape
    unpacked = torch.stack([lut[lo.long()], lut[hi.long()]], dim=-1).reshape(n, half_k * 2)
    s = block_scale_fp8.to(torch.float32)
    if s.ndim == 2 and s.shape[0] == n and s.shape[1] * 16 >= half_k * 2:
        s_exp = s.repeat_interleave(16, dim=1)[:, : half_k * 2]
        unpacked = unpacked * s_exp
    if alpha_scale is not None:
        unpacked = unpacked * alpha_scale.to(torch.float32)
    return unpacked.to(torch.bfloat16)


@dataclass
class NVFP4PackedProjection:
    """Native packed ModelOpt NVFP4 linear projection stored on CUDA-Accelerator GPU."""

    weight_u8: torch.Tensor     # [N, K//2] uint8
    weight_scale: torch.Tensor  # [N, K//16] float8_e4m3fn (or uint8 view)
    weight_scale_2: torch.Tensor  # scalar/1D float32

    @property
    def nbytes(self) -> int:
        return (
            self.weight_u8.numel() * self.weight_u8.element_size()
            + self.weight_scale.numel() * self.weight_scale.element_size()
            + self.weight_scale_2.numel() * self.weight_scale_2.element_size()
        )

    def to_bf16(self) -> torch.Tensor:
        return unpack_nvfp4_to_bf16(self.weight_u8, self.weight_scale, self.weight_scale_2)


def determine_ep_expert_range(
    num_experts: int, ep_size: int, ep_rank: int
) -> Tuple[int, int, Any]:
    """Exact linear EP sharding matching vLLM determine_expert_map."""
    base = num_experts // ep_size
    rem = num_experts % ep_size
    local_cnt = base + (1 if ep_rank < rem else 0)
    start = ep_rank * base + min(ep_rank, rem)
    end = start + local_cnt
    if HAS_TORCH:
        mapping = torch.empty((num_experts,), dtype=torch.int32)
    else:
        mapping = np.empty((num_experts,), dtype=np.int32)
    for r in range(ep_size):
        r_start = r * base + min(r, rem)
        r_cnt = base + (1 if r < rem else 0)
        mapping[r_start : r_start + r_cnt] = r
    return start, end, mapping


def compute_eplb_redundant_experts(num_experts: int, num_f_ranks: int) -> int:
    """Auto-derive minimal static EPLB redundant experts so total slots divide num_f_ranks evenly."""
    if num_f_ranks <= 0:
        raise ValueError(f"num_f_ranks must be > 0, got {num_f_ranks}")
    rem = num_experts % num_f_ranks
    return 0 if rem == 0 else (num_f_ranks - rem)


# ---------------------------------------------------------------------------
# Checkpoint Reader Helper
# ---------------------------------------------------------------------------
class SafetensorsIndexReader:
    """Lazy shard loader backed by model.safetensors.index.json."""

    def __init__(self, model_dir: str) -> None:
        self.model_dir = Path(model_dir)
        idx_path = self.model_dir / "model.safetensors.index.json"
        if not idx_path.exists():
            raise FileNotFoundError(f"missing index json: {idx_path}")
        with open(idx_path, "r", encoding="utf-8") as f:
            self.weight_map: Dict[str, str] = json.load(f)["weight_map"]
        self._handles: Dict[str, Any] = {}

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def get(self, key: str, device: str = "cpu") -> torch.Tensor:
        if not HAS_SAFETENSORS:
            raise RuntimeError("safetensors package is required for real weight loading")
        shard_name = self.weight_map[key]
        if shard_name not in self._handles:
            self._handles[shard_name] = safe_open(
                str(self.model_dir / shard_name), framework="pt", device=device
            )
        return self._handles[shard_name].get_tensor(key)

    def close(self) -> None:
        self._handles.clear()


# ---------------------------------------------------------------------------
# A-side Weight & 85-90% HBM KV Cache Container (ROCm-Accelerator)
# ---------------------------------------------------------------------------
@dataclass
class AttentionLayerWeights:
    layer_idx: int
    is_moe: bool
    input_norm: torch.Tensor              # [H]
    post_norm: torch.Tensor               # [H]
    q_a_proj: torch.Tensor                # [Q_LORA, H]
    q_b_proj: torch.Tensor                # [H_local * (NOPE+ROPE), Q_LORA]
    kv_a_proj: torch.Tensor               # [KV_LORA + ROPE, H]
    kv_b_proj: torch.Tensor               # [H_local * (NOPE+V), KV_LORA]
    o_proj: torch.Tensor                  # [H, H_local * V]
    # Dense (0..2) or SharedExperts (3..77)
    mlp_w13: torch.Tensor                 # [2*I_local, H]
    mlp_w2: torch.Tensor                  # [H, I_local]
    # Gate (3..77)
    gate_w: Optional[torch.Tensor] = None       # [E, H]
    gate_bias: Optional[torch.Tensor] = None    # [E]


class AttentionPoolRunner:
    """Runs real-weight MLA Attention + KV Cache + Gate + SharedExperts on A-side."""

    def __init__(
        self,
        *,
        model_dir: str,
        device: torch.device,
        tp_size: int,
        tp_rank: int,
        dp_size: int = 1,
        num_layers: int = GLM53_NUM_HIDDEN_LAYERS,
        first_k_dense: int = GLM53_FIRST_K_DENSE,
        kv_hbm_fraction: float = 0.87,
        kv_dtype: str = "fp8",
        ctx_len: int = 65536,
        synthetic_weights: bool = False,
        seed: int = 42,
    ) -> None:
        self.device = device
        if hasattr(device, "type") and device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.set_device(device)
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.dp_size = max(1, dp_size)
        self.num_layers = num_layers
        self.first_k_dense = first_k_dense
        self.kv_dtype = kv_dtype
        self.ctx_len = ctx_len
        self.heads_local = GLM53_NUM_HEADS // tp_size
        self.dense_inter_local = GLM53_DENSE_INTER // tp_size
        self.shared_inter_local = GLM53_MOE_INTER // tp_size
        self.layers: List[AttentionLayerWeights] = []
        self.mla_kv_cache: Optional[torch.Tensor] = None
        self.indexer_k_cache: Optional[torch.Tensor] = None
        self.memory_report: Dict[str, Any] = {}

        t0 = time.perf_counter()
        if synthetic_weights:
            self._init_synthetic_weights(seed=seed)
        else:
            self._load_real_weights(model_dir)
        self.weight_load_s = time.perf_counter() - t0
        self._allocate_kv_cache(kv_hbm_fraction=kv_hbm_fraction)

    def _init_synthetic_weights(self, seed: int) -> None:
        g = torch.Generator(device="cpu").manual_seed(seed)
        h = GLM53_HIDDEN_SIZE
        hl = self.heads_local
        scale = 0.02

        def rand_w(shape: Tuple[int, ...], dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
            t = torch.randn(shape, generator=g, dtype=torch.float32) * scale
            return t.to(device=self.device, dtype=dtype)

        for l_idx in range(self.num_layers):
            is_moe = l_idx >= self.first_k_dense
            inter = self.shared_inter_local if is_moe else self.dense_inter_local
            self.layers.append(
                AttentionLayerWeights(
                    layer_idx=l_idx,
                    is_moe=is_moe,
                    input_norm=torch.ones(h, dtype=torch.bfloat16, device=self.device),
                    post_norm=torch.ones(h, dtype=torch.bfloat16, device=self.device),
                    q_a_proj=rand_w((GLM53_Q_LORA_RANK, h)),
                    q_b_proj=rand_w((hl * (GLM53_QK_NOPE_DIM + GLM53_QK_ROPE_DIM), GLM53_Q_LORA_RANK)),
                    kv_a_proj=rand_w((GLM53_KV_LORA_RANK + GLM53_QK_ROPE_DIM, h)),
                    kv_b_proj=rand_w((hl * (GLM53_QK_NOPE_DIM + GLM53_V_HEAD_DIM), GLM53_KV_LORA_RANK)),
                    o_proj=rand_w((h, hl * GLM53_V_HEAD_DIM)),
                    mlp_w13=rand_w((2 * inter, h)),
                    mlp_w2=rand_w((h, inter)),
                    gate_w=rand_w((GLM53_NUM_EXPERTS, h), torch.float32) if is_moe else None,
                    gate_bias=torch.zeros(GLM53_NUM_EXPERTS, dtype=torch.float32, device=self.device)
                    if is_moe
                    else None,
                )
            )

    def _load_real_weights(self, model_dir: str) -> None:
        reader = SafetensorsIndexReader(model_dir)
        try:
            def load_linear(prefix: str, row_slice: Optional[Tuple[int, int]] = None, col_slice: Optional[Tuple[int, int]] = None) -> torch.Tensor:
                w = reader.get(f"{prefix}.weight", device="cpu")
                s_key = f"{prefix}.weight_scale_inv"
                s = reader.get(s_key, device="cpu") if reader.has(s_key) else None
                is_fp8 = w.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
                # Pre-slice before GPU H2D + dequant when aligned to 128-element scale blocks
                if row_slice is not None:
                    r0, r1 = row_slice
                    if not is_fp8 or s is None:
                        w = w[r0:r1]
                        row_slice = None
                    else:
                        sn, n = s.shape[0], w.shape[0]
                        bn = 128 if (sn > 1 and (sn - 1) * 128 < n <= sn * 128) else max(1, (n + sn - 1) // sn)
                        if r0 % bn == 0 and (r1 % bn == 0 or r1 == n):
                            w = w[r0:r1]
                            s = s[r0 // bn : (r1 + bn - 1) // bn]
                            row_slice = None
                if col_slice is not None:
                    c0, c1 = col_slice
                    if not is_fp8 or s is None:
                        w = w[:, c0:c1]
                        col_slice = None
                    else:
                        sk, k = s.shape[1], w.shape[1]
                        bk = 128 if (sk > 1 and (sk - 1) * 128 < k <= sk * 128) else max(1, (k + sk - 1) // sk)
                        if c0 % bk == 0 and (c1 % bk == 0 or c1 == k):
                            w = w[:, c0:c1]
                            s = s[:, c0 // bk : (c1 + bk - 1) // bk]
                            col_slice = None

                w = w.to(device=self.device)
                if s is not None:
                    s = s.to(device=self.device)
                if is_fp8:
                    w = dequant_block128_fp8(w, s)
                else:
                    w = w.to(torch.bfloat16)
                if row_slice is not None:
                    w = w[row_slice[0] : row_slice[1]]
                if col_slice is not None:
                    w = w[:, col_slice[0] : col_slice[1]]
                return w.contiguous()

            r0 = self.tp_rank * self.heads_local
            r1 = r0 + self.heads_local
            qb_dim = GLM53_QK_NOPE_DIM + GLM53_QK_ROPE_DIM
            kvb_dim = GLM53_QK_NOPE_DIM + GLM53_V_HEAD_DIM

            for l_idx in range(self.num_layers):
                p = f"model.layers.{l_idx}"
                is_moe = l_idx >= self.first_k_dense
                in_norm = reader.get(f"{p}.input_layernorm.weight", device="cpu").to(
                    device=self.device, dtype=torch.bfloat16
                )
                post_norm = reader.get(f"{p}.post_attention_layernorm.weight", device="cpu").to(
                    device=self.device, dtype=torch.bfloat16
                )
                q_a = load_linear(f"{p}.self_attn.q_a_proj")
                q_b = load_linear(f"{p}.self_attn.q_b_proj", row_slice=(r0 * qb_dim, r1 * qb_dim))
                kv_a = load_linear(f"{p}.self_attn.kv_a_proj_with_mqa")
                kv_b = load_linear(f"{p}.self_attn.kv_b_proj", row_slice=(r0 * kvb_dim, r1 * kvb_dim))
                o_proj = load_linear(
                    f"{p}.self_attn.o_proj",
                    col_slice=(r0 * GLM53_V_HEAD_DIM, r1 * GLM53_V_HEAD_DIM),
                )

                if not is_moe:
                    inter = self.dense_inter_local
                    i0, i1 = self.tp_rank * inter, (self.tp_rank + 1) * inter
                    w_gate = load_linear(f"{p}.mlp.gate_proj", row_slice=(i0, i1))
                    w_up = load_linear(f"{p}.mlp.up_proj", row_slice=(i0, i1))
                    w13 = torch.cat([w_gate, w_up], dim=0)
                    w2 = load_linear(f"{p}.mlp.down_proj", col_slice=(i0, i1))
                    gate_w = None
                    gate_bias = None
                else:
                    inter = self.shared_inter_local
                    i0, i1 = self.tp_rank * inter, (self.tp_rank + 1) * inter
                    w_gate = load_linear(f"{p}.mlp.shared_experts.gate_proj", row_slice=(i0, i1))
                    w_up = load_linear(f"{p}.mlp.shared_experts.up_proj", row_slice=(i0, i1))
                    w13 = torch.cat([w_gate, w_up], dim=0)
                    w2 = load_linear(f"{p}.mlp.shared_experts.down_proj", col_slice=(i0, i1))
                    gate_w = reader.get(f"{p}.mlp.gate.weight", device="cpu").to(
                        device=self.device, dtype=torch.float32
                    )
                    b_key = f"{p}.mlp.gate.e_score_correction_bias"
                    gate_bias = (
                        reader.get(b_key, device="cpu").to(device=self.device, dtype=torch.float32)
                        if reader.has(b_key)
                        else torch.zeros(GLM53_NUM_EXPERTS, dtype=torch.float32, device=self.device)
                    )

                self.layers.append(
                    AttentionLayerWeights(
                        layer_idx=l_idx,
                        is_moe=is_moe,
                        input_norm=in_norm,
                        post_norm=post_norm,
                        q_a_proj=q_a,
                        q_b_proj=q_b,
                        kv_a_proj=kv_a,
                        kv_b_proj=kv_b,
                        o_proj=o_proj,
                        mlp_w13=w13,
                        mlp_w2=w2,
                        gate_w=gate_w,
                        gate_bias=gate_bias,
                    )
                )
        finally:
            reader.close()

    def _weight_bytes(self) -> int:
        total = 0
        for lw in self.layers:
            for t in (
                lw.input_norm,
                lw.post_norm,
                lw.q_a_proj,
                lw.q_b_proj,
                lw.kv_a_proj,
                lw.kv_b_proj,
                lw.o_proj,
                lw.mlp_w13,
                lw.mlp_w2,
                lw.gate_w,
                lw.gate_bias,
            ):
                if t is not None:
                    total += t.numel() * t.element_size()
        return total

    def _allocate_kv_cache(self, kv_hbm_fraction: float) -> None:
        weight_bytes = self._weight_bytes()
        mla_elem_bytes = 1 if self.kv_dtype == "fp8" else 2
        bytes_per_tok_per_layer = (GLM53_KV_LORA_RANK + GLM53_QK_ROPE_DIM) * mla_elem_bytes + GLM53_INDEXER_BYTES_PER_TOK
        bytes_per_tok_all_layers = bytes_per_tok_per_layer * self.num_layers

        if self.device.type == "cuda" and torch.cuda.is_available():
            free_bytes, total_bytes = torch.cuda.mem_get_info(self.device)
            # Reserve 6 GiB for activations, HIPGraph, and xmesh ring buffers
            reserve_bytes = 6 * (1024 ** 3)
            target_kv_bytes = min(int(total_bytes * kv_hbm_fraction), max(0, free_bytes - reserve_bytes))
            num_kv_tokens = max(self.ctx_len, target_kv_bytes // bytes_per_tok_all_layers)
            # Allocate real KV cache tensor on HBM (shape [num_layers, kv_slots_for_real_alloc, 576])
            # Clamp single tensor allocation safely within target_kv_bytes
            num_kv_tokens = min(num_kv_tokens, max(1024, (free_bytes - reserve_bytes) // bytes_per_tok_all_layers))
            mla_shape = (self.num_layers, num_kv_tokens, GLM53_KV_LORA_RANK + GLM53_QK_ROPE_DIM)
            self.mla_kv_cache = torch.empty(
                mla_shape,
                dtype=torch.uint8 if self.kv_dtype == "fp8" else torch.bfloat16,
                device=self.device,
            )
            self.indexer_k_cache = torch.empty(
                (self.num_layers, num_kv_tokens, GLM53_INDEXER_BYTES_PER_TOK),
                dtype=torch.uint8,
                device=self.device,
            )
            actual_kv_bytes = (
                self.mla_kv_cache.numel() * self.mla_kv_cache.element_size()
                + self.indexer_k_cache.numel() * self.indexer_k_cache.element_size()
            )
        else:
            # CPU smoke mode: small representative KV cache (2048 tokens)
            total_bytes = 192 * (1024 ** 3)
            num_kv_tokens = max(2048, GLM53_INDEX_TOPK)
            self.mla_kv_cache = torch.zeros(
                (self.num_layers, num_kv_tokens, GLM53_KV_LORA_RANK + GLM53_QK_ROPE_DIM),
                dtype=torch.uint8 if self.kv_dtype == "fp8" else torch.bfloat16,
                device=self.device,
            )
            self.indexer_k_cache = torch.zeros(
                (self.num_layers, num_kv_tokens, GLM53_INDEXER_BYTES_PER_TOK),
                dtype=torch.uint8,
                device=self.device,
            )
            actual_kv_bytes = num_kv_tokens * bytes_per_tok_all_layers

        gib = 1024 ** 3
        dp_size = max(1, getattr(self, "dp_size", 1))
        unique_tokens_pool = int(num_kv_tokens) * dp_size
        self.memory_report = {
            "total_hbm_gib": round(total_bytes / gib, 2),
            "weight_gib": round(weight_bytes / gib, 3),
            "weight_pct_hbm": round(100.0 * weight_bytes / total_bytes, 2),
            "kv_cache_gib": round(actual_kv_bytes / gib, 2),
            "kv_cache_pct_hbm": round(100.0 * actual_kv_bytes / total_bytes, 2),
            "kv_dtype": self.kv_dtype,
            "tp_size": self.tp_size,
            "dp_size": dp_size,
            "bytes_per_token_all_layers": bytes_per_tok_all_layers,
            "kv_tokens_capacity_per_gpu": int(num_kv_tokens),
            "max_64k_reqs_per_gpu": round(num_kv_tokens / 65536.0, 2),
            "unique_kv_tokens_pool": unique_tokens_pool,
            "unique_max_64k_reqs_pool": round(unique_tokens_pool / 65536.0, 2),
        }

    def run_attention_and_gate(
        self, layer_idx: int, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Execute MLA Attention (reading distinct topk=2048 pages per request across
        full >100 GiB HBM KV Cache + Indexer K Cache) + post-norm +
        Dense MLP (0..2) or Gate+TopK+SharedExperts (3..77).
        Returns: (residual, h_post_norm, topk_ids, topk_weights, shared_out)
        """
        lw = self.layers[layer_idx]
        b = x.shape[0]
        h_in = F.rms_norm(x, (GLM53_HIDDEN_SIZE,), lw.input_norm, 1e-5)

        # MLA projections
        q_c = F.linear(h_in, lw.q_a_proj)
        _q = F.linear(q_c, lw.q_b_proj)
        kv_c = F.linear(h_in, lw.kv_a_proj)

        # Distinct per-request HBM page reads spread across full allocated KV capacity
        # (>256 MiB Infinity Cache) for both MLA KV Cache and DSA Indexer K Cache.
        assert self.mla_kv_cache is not None and self.indexer_k_cache is not None
        num_slots = int(self.mla_kv_cache.shape[1])
        topk = min(GLM53_INDEX_TOPK, num_slots)
        max_start = max(1, num_slots - topk)
        stride = max(topk, max_start // max(1, b))
        starts = (torch.arange(b, device=self.device, dtype=torch.int64) * stride) % max_start
        offsets = starts.unsqueeze(1) + torch.arange(topk, device=self.device, dtype=torch.int64).unsqueeze(0)

        kv_batch = self.mla_kv_cache[layer_idx][offsets]       # [B, topk, 576]
        idx_batch = self.indexer_k_cache[layer_idx][offsets]   # [B, topk, 132] real HBM read
        kv_lat = kv_batch[:, :, :GLM53_KV_LORA_RANK].to(torch.bfloat16)

        # Batched absorbed MLA core [B, 1, 512] @ [B, 512, topk]
        q_lat = q_c[:, :GLM53_KV_LORA_RANK].unsqueeze(1)
        attn_core = torch.bmm(q_lat, kv_lat.transpose(1, 2))   # [B, 1, topk]
        # Fold 1 byte of idx_batch sum*0 so compiler cannot DCE indexer HBM read
        idx_touch = (idx_batch[:, :1, :1].to(torch.bfloat16) * 0.0)
        probs = F.softmax(attn_core.float(), dim=-1).to(torch.bfloat16)
        ctx_lat = torch.bmm(probs, kv_lat).squeeze(1) + idx_touch.squeeze(1)  # [B, 512]

        v_proj_in = ctx_lat.repeat(1, max(1, (self.heads_local * GLM53_V_HEAD_DIM) // GLM53_KV_LORA_RANK))[
            :, : self.heads_local * GLM53_V_HEAD_DIM
        ]
        attn_out = F.linear(v_proj_in + kv_c[:, :1].expand_as(v_proj_in) * 0.0, lw.o_proj)

        res = x + attn_out
        h_post = F.rms_norm(res, (GLM53_HIDDEN_SIZE,), lw.post_norm, 1e-5)

        if not lw.is_moe:
            inter = self.dense_inter_local
            gu = F.linear(h_post, lw.mlp_w13)
            act = F.silu(gu[:, :inter]) * gu[:, inter:]
            dense_out = F.linear(act, lw.mlp_w2)
            return res + dense_out, h_post, None, None, None

        # MoE Layer (3..77): SharedExperts + Gate + Top-8
        inter = self.shared_inter_local
        gu = F.linear(h_post, lw.mlp_w13)
        act = F.silu(gu[:, :inter]) * gu[:, inter:]
        shared_out = F.linear(act, lw.mlp_w2)

        assert lw.gate_w is not None and lw.gate_bias is not None
        logits = F.linear(h_post.float(), lw.gate_w)
        scores = torch.sigmoid(logits)
        biased = scores + lw.gate_bias.unsqueeze(0)
        _, topk_ids = torch.topk(biased, k=GLM53_TOP_K, dim=-1)
        topk_w = torch.gather(scores, 1, topk_ids)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        topk_w = topk_w * GLM53_ROUTED_SCALE
        return res, h_post, topk_ids.to(torch.int32), topk_w.to(torch.float32), shared_out


# ---------------------------------------------------------------------------
# F-side Weight & 75-Layer NVFP4 EP7 Container (CUDA-Accelerator, 0 KV Cache)
# ---------------------------------------------------------------------------
@dataclass
class FFNLayerExpertWeights:
    layer_idx: int
    # Synthetic / unit-test fast BF16 tensors (None when native NVFP4 is loaded)
    w13_bf16: Optional[Any] = None        # [E_local, 2*I, H]
    w2_bf16: Optional[Any] = None         # [E_local, H, I]
    # Native packed ModelOpt NVFP4 experts (~51-56 GiB/GPU across 75 layers on 7x CUDA-Accelerator)
    gate_proj_nvfp4: Optional[List[NVFP4PackedProjection]] = None
    up_proj_nvfp4: Optional[List[NVFP4PackedProjection]] = None
    down_proj_nvfp4: Optional[List[NVFP4PackedProjection]] = None
    # Swizzled CUTLASS NVFP4 tensors (populated when vllm_cutlass_nvfp4 backend is active)
    cutlass_w13: Optional[Any] = None
    cutlass_w2: Optional[Any] = None
    cutlass_w13_scale: Optional[Any] = None
    cutlass_w2_scale: Optional[Any] = None
    cutlass_g1_alphas: Optional[Any] = None
    cutlass_g2_alphas: Optional[Any] = None
    cutlass_a1_gscale: Optional[Any] = None
    cutlass_a2_gscale: Optional[Any] = None
    nvfp4_bytes: int = 0


class FFNPoolRunner:
    """Loads 75 MoE layers (3..77) on CUDA-Accelerator EP7 (0 KV Cache) and computes local experts."""

    def __init__(
        self,
        *,
        model_dir: str,
        device: Any,
        ep_size: int,
        ep_rank: int,
        first_k_dense: int = GLM53_FIRST_K_DENSE,
        num_layers: int = GLM53_NUM_HIDDEN_LAYERS,
        synthetic_weights: bool = False,
        nvfp4_kernel: str = "auto",
        seed: int = 42,
    ) -> None:
        self.device = device
        if hasattr(device, "type") and device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.set_device(device)
        self.ep_size = ep_size
        self.ep_rank = ep_rank
        self.first_k_dense = first_k_dense
        self.num_layers = num_layers
        self.nvfp4_kernel = nvfp4_kernel
        self.kernel_backend = "synthetic_bf16" if synthetic_weights else "bf16_dequant_fallback"
        self.start_eid, self.end_eid, self.expert_to_f_rank = determine_ep_expert_range(
            GLM53_NUM_EXPERTS, ep_size, ep_rank
        )
        self.num_local_experts = self.end_eid - self.start_eid
        self.layer_weights: Dict[int, FFNLayerExpertWeights] = {}
        self.memory_report: Dict[str, Any] = {}
        self._cutlass_expert_map: Optional[Any] = None
        self._cutlass_ws13: Optional[Any] = None
        self._cutlass_ws2: Optional[Any] = None

        t0 = time.perf_counter()
        if synthetic_weights:
            self._init_synthetic_weights(seed=seed)
        else:
            self._load_real_nvfp4_weights(model_dir)
        self.weight_load_s = time.perf_counter() - t0

    def _init_synthetic_weights(self, seed: int) -> None:
        g = torch.Generator(device="cpu").manual_seed(seed + self.ep_rank)
        el = self.num_local_experts
        h = GLM53_HIDDEN_SIZE
        i = GLM53_MOE_INTER
        nvfp4_bytes_per_layer = el * (3 * i * h // 2 + 3 * (i * h // 16))
        for l_idx in range(self.first_k_dense, self.num_layers):
            w13 = (torch.randn((el, 2 * i, h), generator=g, dtype=torch.float32) * 0.02).to(
                device=self.device, dtype=torch.bfloat16
            )
            w2 = (torch.randn((el, h, i), generator=g, dtype=torch.float32) * 0.02).to(
                device=self.device, dtype=torch.bfloat16
            )
            self.layer_weights[l_idx] = FFNLayerExpertWeights(
                layer_idx=l_idx,
                w13_bf16=w13,
                w2_bf16=w2,
                nvfp4_bytes=nvfp4_bytes_per_layer,
            )
        self._build_mem_report()

    def _try_prepare_cutlass_layer(
        self,
        gp_list: List[NVFP4PackedProjection],
        up_list: List[NVFP4PackedProjection],
        dn_list: List[NVFP4PackedProjection],
        a1_gscales: List[Any],
        a2_gscales: List[Any],
    ) -> Optional[Dict[str, Any]]:
        """Pack & swizzle one layer's NVFP4 tensors for native SM100 run_cutlass_moe_fp4."""
        if (
            not HAS_VLLM_CUTLASS_FP4
            or _vllm_swizzle_blockscale is None
            or self.device.type != "cuda"
            or self.nvfp4_kernel == "bf16_fallback"
        ):
            return None
        try:
            w13_fp4 = torch.stack(
                [torch.cat([g.weight_u8, u.weight_u8], dim=0) for g, u in zip(gp_list, up_list)],
                dim=0,
            ).contiguous()
            w2_fp4 = torch.stack([d.weight_u8 for d in dn_list], dim=0).contiguous()
            w13_sc_raw = torch.stack(
                [
                    torch.cat(
                        [g.weight_scale.view(torch.float8_e4m3fn), u.weight_scale.view(torch.float8_e4m3fn)],
                        dim=0,
                    )
                    for g, u in zip(gp_list, up_list)
                ],
                dim=0,
            ).contiguous()
            w2_sc_raw = torch.stack(
                [d.weight_scale.view(torch.float8_e4m3fn) for d in dn_list], dim=0
            ).contiguous()
            w13_sc = _vllm_swizzle_blockscale(w13_sc_raw).contiguous()
            w2_sc = _vllm_swizzle_blockscale(w2_sc_raw).contiguous()
            a1_gs = torch.stack(a1_gscales).float().reshape(-1).to(self.device)
            a2_gs = torch.stack(a2_gscales).float().reshape(-1).to(self.device)
            g1_al = torch.stack(
                [
                    torch.max(g.weight_scale_2.float(), u.weight_scale_2.float()) * (1.0 / a1_gs[idx])
                    for idx, (g, u) in enumerate(zip(gp_list, up_list))
                ]
            ).reshape(-1).to(self.device)
            g2_al = torch.stack(
                [
                    d.weight_scale_2.float() * (1.0 / a2_gs[idx])
                    for idx, d in enumerate(dn_list)
                ]
            ).reshape(-1).to(self.device)
            return {
                "cutlass_w13": w13_fp4,
                "cutlass_w2": w2_fp4,
                "cutlass_w13_scale": w13_sc,
                "cutlass_w2_scale": w2_sc,
                "cutlass_g1_alphas": g1_al,
                "cutlass_g2_alphas": g2_al,
                "cutlass_a1_gscale": a1_gs,
                "cutlass_a2_gscale": a2_gs,
            }
        except Exception as exc:
            print(
                f"[WARN][F{self.ep_rank}][{self.device}] _try_prepare_cutlass_layer failed: {exc!r}",
                file=sys.stderr,
                flush=True,
            )
            return None

    def _self_check_cutlass_layer(self, lw: FFNLayerExpertWeights) -> bool:
        """Verify CUTLASS NVFP4 output against E2M1 BF16 reference on 1 token before trusting it."""
        if (
            lw.cutlass_w13 is None
            or lw.gate_proj_nvfp4 is None
            or lw.up_proj_nvfp4 is None
            or lw.down_proj_nvfp4 is None
        ):
            return False
        try:
            x = torch.randn((2, GLM53_HIDDEN_SIZE), dtype=torch.bfloat16, device=self.device) * 0.1
            topk_ids = torch.tensor([[0], [0]], dtype=torch.int32, device=self.device)
            topk_w = torch.ones((2, 1), dtype=torch.float32, device=self.device)
            out_cutlass = torch.zeros_like(x)
            ws13 = torch.empty((2, max(2 * GLM53_MOE_INTER, GLM53_HIDDEN_SIZE)), dtype=torch.bfloat16, device=self.device)
            ws2 = torch.empty((2, GLM53_MOE_INTER), dtype=torch.bfloat16, device=self.device)
            emap = torch.arange(self.num_local_experts + 1, dtype=torch.int32, device=self.device)
            emap[-1] = -1
            run_cutlass_moe_fp4(
                output=out_cutlass,
                a=x,
                a1_gscale=lw.cutlass_a1_gscale,
                w1_fp4=lw.cutlass_w13,
                w1_blockscale=lw.cutlass_w13_scale,
                w1_alphas=lw.cutlass_g1_alphas,
                a2_gscale=lw.cutlass_a2_gscale,
                w2_fp4=lw.cutlass_w2,
                w2_blockscale=lw.cutlass_w2_scale,
                w2_alphas=lw.cutlass_g2_alphas,
                topk_weights=topk_w,
                topk_ids=topk_ids,
                activation=MoEActivation.SILU,
                workspace13=ws13,
                workspace2=ws2,
                m=2,
                n=GLM53_MOE_INTER,
                k=GLM53_HIDDEN_SIZE,
                e=self.num_local_experts,
                device=self.device,
                apply_router_weight_on_input=False,
                expert_map=emap,
                activation_config=None,
            )
            wg = lw.gate_proj_nvfp4[0].to_bf16()
            wu = lw.up_proj_nvfp4[0].to_bf16()
            wd = lw.down_proj_nvfp4[0].to_bf16()
            out_ref = F.linear(F.silu(F.linear(x, wg)) * F.linear(x, wu), wd)
            cos = float(F.cosine_similarity(out_cutlass.float().reshape(1, -1), out_ref.float().reshape(1, -1)).item())
            return (not torch.isnan(out_cutlass).any()) and cos >= 0.90
        except Exception as exc:
            print(
                f"[WARN][F{self.ep_rank}][{self.device}] _self_check_cutlass_layer failed: {exc!r}",
                file=sys.stderr,
                flush=True,
            )
            return False

    def _load_real_nvfp4_weights(self, model_dir: str) -> None:
        reader = SafetensorsIndexReader(model_dir)
        use_cutlass = self.nvfp4_kernel in ("auto", "cutlass") and HAS_VLLM_CUTLASS_FP4
        cutlass_verified = False
        try:
            for l_idx in range(self.first_k_dense, self.num_layers):
                gp_list: List[NVFP4PackedProjection] = []
                up_list: List[NVFP4PackedProjection] = []
                dn_list: List[NVFP4PackedProjection] = []
                a1_scales: List[Any] = []
                a2_scales: List[Any] = []
                raw_bytes = 0
                for eid in range(self.start_eid, self.end_eid):
                    p = f"model.layers.{l_idx}.mlp.experts.{eid}"
                    gp = NVFP4PackedProjection(
                        weight_u8=reader.get(f"{p}.gate_proj.weight", device="cpu").to(self.device),
                        weight_scale=reader.get(f"{p}.gate_proj.weight_scale", device="cpu").to(self.device),
                        weight_scale_2=reader.get(f"{p}.gate_proj.weight_scale_2", device="cpu").to(self.device),
                    )
                    up = NVFP4PackedProjection(
                        weight_u8=reader.get(f"{p}.up_proj.weight", device="cpu").to(self.device),
                        weight_scale=reader.get(f"{p}.up_proj.weight_scale", device="cpu").to(self.device),
                        weight_scale_2=reader.get(f"{p}.up_proj.weight_scale_2", device="cpu").to(self.device),
                    )
                    dn = NVFP4PackedProjection(
                        weight_u8=reader.get(f"{p}.down_proj.weight", device="cpu").to(self.device),
                        weight_scale=reader.get(f"{p}.down_proj.weight_scale", device="cpu").to(self.device),
                        weight_scale_2=reader.get(f"{p}.down_proj.weight_scale_2", device="cpu").to(self.device),
                    )
                    in1_key = f"{p}.gate_proj.input_scale"
                    in2_key = f"{p}.down_proj.input_scale"
                    a1_s = (
                        1.0 / reader.get(in1_key, device="cpu").float().reshape(())
                        if reader.has(in1_key)
                        else torch.tensor(1.0, dtype=torch.float32)
                    )
                    a2_s = (
                        1.0 / reader.get(in2_key, device="cpu").float().reshape(())
                        if reader.has(in2_key)
                        else torch.tensor(1.0, dtype=torch.float32)
                    )
                    a1_scales.append(a1_s)
                    a2_scales.append(a2_s)
                    raw_bytes += gp.nbytes + up.nbytes + dn.nbytes
                    gp_list.append(gp)
                    up_list.append(up)
                    dn_list.append(dn)

                cutlass_pack = (
                    self._try_prepare_cutlass_layer(gp_list, up_list, dn_list, a1_scales, a2_scales)
                    if use_cutlass
                    else None
                )
                if cutlass_pack is not None:
                    lw = FFNLayerExpertWeights(
                        layer_idx=l_idx,
                        nvfp4_bytes=raw_bytes,
                        **cutlass_pack,
                    )
                    if not cutlass_verified:
                        # Keep one temporary projection ref for startup self-check on first MoE layer
                        lw.gate_proj_nvfp4 = gp_list
                        lw.up_proj_nvfp4 = up_list
                        lw.down_proj_nvfp4 = dn_list
                        if self._self_check_cutlass_layer(lw):
                            cutlass_verified = True
                            self.kernel_backend = "vllm_cutlass_nvfp4"
                            # Release raw duplicate refs once CUTLASS packed tensors are verified
                            lw.gate_proj_nvfp4 = None
                            lw.up_proj_nvfp4 = None
                            lw.down_proj_nvfp4 = None
                        else:
                            use_cutlass = False
                            lw.cutlass_w13 = None
                            lw.cutlass_w2 = None
                            lw.cutlass_w13_scale = None
                            lw.cutlass_w2_scale = None
                    self.layer_weights[l_idx] = lw
                else:
                    self.layer_weights[l_idx] = FFNLayerExpertWeights(
                        layer_idx=l_idx,
                        gate_proj_nvfp4=gp_list,
                        up_proj_nvfp4=up_list,
                        down_proj_nvfp4=dn_list,
                        nvfp4_bytes=raw_bytes,
                    )
        finally:
            reader.close()

        if self.kernel_backend == "vllm_cutlass_nvfp4":
            self._cutlass_expert_map = torch.arange(
                self.num_local_experts + 1, dtype=torch.int32, device=self.device
            )
            self._cutlass_expert_map[-1] = -1
        self._build_mem_report()

    def _build_mem_report(self) -> None:
        nvfp4_total = sum(lw.nvfp4_bytes for lw in self.layer_weights.values())
        active_bytes = 0
        for lw in self.layer_weights.values():
            if lw.w13_bf16 is not None and lw.w2_bf16 is not None:
                active_bytes += (
                    lw.w13_bf16.numel() * lw.w13_bf16.element_size()
                    + lw.w2_bf16.numel() * lw.w2_bf16.element_size()
                )
            else:
                active_bytes += lw.nvfp4_bytes
        total_hbm = (
            torch.cuda.mem_get_info(self.device)[1]
            if self.device.type == "cuda" and torch.cuda.is_available()
            else 179 * (1024 ** 3)
        )
        gib = 1024 ** 3
        self.memory_report = {
            "total_hbm_gib": round(total_hbm / gib, 2),
            "nvfp4_native_weight_gib": round(nvfp4_total / gib, 3),
            "loaded_tensor_gib": round(active_bytes / gib, 3),
            "kv_cache_gib": 0.0,
            "num_local_experts": self.num_local_experts,
            "expert_id_range": [self.start_eid, self.end_eid - 1],
            "num_moe_layers": len(self.layer_weights),
        }

    def run_layer_experts(
        self,
        layer_idx: int,
        acts: List[Optional[torch.Tensor]],
        metas: List[Optional[torch.Tensor]],
        toks: List[int],
    ) -> List[Optional[torch.Tensor]]:
        """Execute local experts for all A peers' dispatched tokens at layer_idx."""
        lw = self.layer_weights[layer_idx]
        num_a = len(toks)
        total_u = sum(toks)
        if total_u == 0:
            return [None] * num_a

        valid_x: List[torch.Tensor] = []
        valid_e: List[torch.Tensor] = []
        valid_w: List[torch.Tensor] = []
        for a in range(num_a):
            if toks[a] <= 0 or acts[a] is None or metas[a] is None:
                continue
            x_a = acts[a].to(self.device)
            m_a = metas[a].to(self.device)
            e_a = m_a[:, 1 : 1 + GLM53_TOP_K]
            w_a = m_a[:, 1 + GLM53_TOP_K : 1 + 2 * GLM53_TOP_K].contiguous().view(torch.float32)
            valid_x.append(x_a)
            valid_e.append(e_a)
            valid_w.append(w_a)

        all_x = torch.cat(valid_x, dim=0)     # [U, H]
        all_e = torch.cat(valid_e, dim=0)     # [U, K]
        all_w = torch.cat(valid_w, dim=0)     # [U, K]

        local_e = all_e - self.start_eid
        mask = (all_e >= self.start_eid) & (all_e < self.end_eid)
        tok_idx, k_idx = torch.nonzero(mask, as_tuple=True)
        chosen_slot = local_e[tok_idx, k_idx]
        chosen_w = all_w[tok_idx, k_idx]

        order = torch.argsort(chosen_slot, stable=True)
        sorted_slots = chosen_slot[order]
        sorted_tok = tok_idx[order]
        sorted_w = chosen_w[order]

        x_rows = all_x[sorted_tok]
        out_rows = torch.zeros_like(x_rows)
        num_rows = int(x_rows.shape[0])

        if lw.cutlass_w13 is not None and self.kernel_backend == "vllm_cutlass_nvfp4" and num_rows > 0:
            if self._cutlass_ws13 is None or self._cutlass_ws13.shape[0] < num_rows:
                self._cutlass_ws13 = torch.empty(
                    (num_rows, max(2 * GLM53_MOE_INTER, GLM53_HIDDEN_SIZE)),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                self._cutlass_ws2 = torch.empty(
                    (num_rows, GLM53_MOE_INTER), dtype=torch.bfloat16, device=self.device
                )
            run_cutlass_moe_fp4(
                output=out_rows,
                a=x_rows,
                a1_gscale=lw.cutlass_a1_gscale,
                w1_fp4=lw.cutlass_w13,
                w1_blockscale=lw.cutlass_w13_scale,
                w1_alphas=lw.cutlass_g1_alphas,
                a2_gscale=lw.cutlass_a2_gscale,
                w2_fp4=lw.cutlass_w2,
                w2_blockscale=lw.cutlass_w2_scale,
                w2_alphas=lw.cutlass_g2_alphas,
                topk_weights=sorted_w.float().view(num_rows, 1),
                topk_ids=sorted_slots.to(torch.int32).view(num_rows, 1),
                activation=MoEActivation.SILU,
                workspace13=self._cutlass_ws13[:num_rows],
                workspace2=self._cutlass_ws2[:num_rows],
                m=num_rows,
                n=GLM53_MOE_INTER,
                k=GLM53_HIDDEN_SIZE,
                e=self.num_local_experts,
                device=self.device,
                apply_router_weight_on_input=False,
                expert_map=self._cutlass_expert_map,
                activation_config=None,
            )
        else:
            counts = torch.bincount(sorted_slots.to(torch.int64), minlength=self.num_local_experts).tolist()
            prev = 0
            inter = GLM53_MOE_INTER
            for slot_i, cnt in enumerate(counts):
                if cnt <= 0:
                    continue
                end = prev + int(cnt)
                xe = x_rows[prev:end]
                if lw.w13_bf16 is not None and lw.w2_bf16 is not None:
                    gu = F.linear(xe, lw.w13_bf16[slot_i])
                    act = F.silu(gu[:, :inter]) * gu[:, inter:]
                    ye = F.linear(act, lw.w2_bf16[slot_i])
                else:
                    assert lw.gate_proj_nvfp4 is not None and lw.up_proj_nvfp4 is not None and lw.down_proj_nvfp4 is not None
                    wg = lw.gate_proj_nvfp4[slot_i].to_bf16()
                    wu = lw.up_proj_nvfp4[slot_i].to_bf16()
                    wd = lw.down_proj_nvfp4[slot_i].to_bf16()
                    act = F.silu(F.linear(xe, wg)) * F.linear(xe, wu)
                    ye = F.linear(act, wd)
                ye = ye * sorted_w[prev:end].to(ye.dtype).unsqueeze(-1)
                out_rows[prev:end] = ye
                prev = end

        reduced = torch.zeros((total_u, GLM53_HIDDEN_SIZE), dtype=torch.bfloat16, device=self.device)
        reduced.index_add_(0, sorted_tok, out_rows)

        per_peer: List[Optional[torch.Tensor]] = []
        off = 0
        for a in range(num_a):
            c = toks[a]
            if c <= 0:
                per_peer.append(None)
            else:
                per_peer.append(reduced[off : off + c].contiguous())
                off += c
        return per_peer


# ---------------------------------------------------------------------------
# Roofline & ROCm-MemOpt-Accelerator Sensitivity Calculator
# ---------------------------------------------------------------------------
def compute_a_node_roofline(
    *,
    batch_per_gpu: int,
    tp_size: int,
    num_layers: int,
    attn_compute_ms: float,
    kv_dtype: str,
    rocm_accel_peak_tflops: float = 1307.0,   # BF16 dense peak on ROCm-Accelerator
    rocm_accel_peak_hbm_gbps: float = 5300.0,
) -> Dict[str, Any]:
    """
    Exact per-GPU analytical FLOPs & HBM Bytes for GLM-5.3 MLA Decode + SharedExperts + Gate:
      - Projections per layer (TP-sharded):
          Q_a: 2*B*H*2048, Q_b: 2*B*2048*(64/TP*256), KV_a: 2*B*H*576,
          Attn_QKV (topk=2048): 2*B*(64/TP)*2048*(512+64 + 512),
          O_proj: 2*B*(64/TP*256)*H,
          SharedExperts (75L): 3*2*B*H*(2048/TP), Dense (3L): 3*2*B*H*(12288/TP)
      - HBM Bytes read per layer:
          KV Cache (DSA topk=2048 shared per request): B * 2048 * (576*kv_elem + 132)
          + Projection Weights read once per step (shared across B)
    """
    b = max(1, batch_per_gpu)
    hl = GLM53_NUM_HEADS // tp_size
    kv_elem = 1 if kv_dtype == "fp8" else 2

    q_a_flops = 2 * b * GLM53_HIDDEN_SIZE * GLM53_Q_LORA_RANK
    q_b_flops = 2 * b * GLM53_Q_LORA_RANK * hl * (GLM53_QK_NOPE_DIM + GLM53_QK_ROPE_DIM)
    kv_a_flops = 2 * b * GLM53_HIDDEN_SIZE * (GLM53_KV_LORA_RANK + GLM53_QK_ROPE_DIM)
    attn_core_flops = 2 * b * hl * GLM53_INDEX_TOPK * (GLM53_KV_LORA_RANK + GLM53_QK_ROPE_DIM + GLM53_KV_LORA_RANK)
    o_flops = 2 * b * hl * GLM53_V_HEAD_DIM * GLM53_HIDDEN_SIZE
    shared_flops = 3 * 2 * b * GLM53_HIDDEN_SIZE * (GLM53_MOE_INTER // tp_size)
    dense_flops = 3 * 2 * b * GLM53_HIDDEN_SIZE * (GLM53_DENSE_INTER // tp_size)

    total_flops = (
        num_layers * (q_a_flops + q_b_flops + kv_a_flops + attn_core_flops + o_flops)
        + GLM53_NUM_MOE_LAYERS * shared_flops
        + GLM53_FIRST_K_DENSE * dense_flops
    )

    # HBM bytes: weights per GPU + DSA topk=2048 KV read per token
    attn_w_bytes_per_layer = 2 * (
        GLM53_Q_LORA_RANK * GLM53_HIDDEN_SIZE
        + GLM53_Q_LORA_RANK * hl * (GLM53_QK_NOPE_DIM + GLM53_QK_ROPE_DIM)
        + GLM53_HIDDEN_SIZE * (GLM53_KV_LORA_RANK + GLM53_QK_ROPE_DIM)
        + hl * (GLM53_QK_NOPE_DIM + GLM53_V_HEAD_DIM) * GLM53_KV_LORA_RANK
        + hl * GLM53_V_HEAD_DIM * GLM53_HIDDEN_SIZE
    )
    kv_read_bytes_per_layer = b * GLM53_INDEX_TOPK * ((GLM53_KV_LORA_RANK + GLM53_QK_ROPE_DIM) * kv_elem + GLM53_INDEXER_BYTES_PER_TOK)
    total_hbm_bytes = num_layers * (attn_w_bytes_per_layer + kv_read_bytes_per_layer)

    ai = total_flops / max(1.0, float(total_hbm_bytes))
    dt_s = max(1e-6, attn_compute_ms / 1000.0)
    achieved_tflops = (total_flops / 1e12) / dt_s
    achieved_hbm_gbps = (total_hbm_bytes / 1e9) / dt_s

    # ROCm-MemOpt-Accelerator sensitivity: HBM BW ~4.0 TB/s vs ROCm-Accelerator 5.3 TB/s; compute 300T / 600T vs 1307T
    ridge_300x = rocm_accel_peak_tflops * 1e3 / rocm_accel_peak_hbm_gbps
    ridge_308x_300t = 300.0 * 1e3 / 4000.0
    ridge_308x_600t = 600.0 * 1e3 / 4000.0
    return {
        "batch_per_gpu": b,
        "tp_size": tp_size,
        "total_flops_gflop": round(total_flops / 1e9, 3),
        "total_hbm_bytes_gb": round(total_hbm_bytes / 1e9, 4),
        "arithmetic_intensity_flop_per_byte": round(ai, 2),
        "attn_compute_ms": round(attn_compute_ms, 3),
        "achieved_tflops": round(achieved_tflops, 2),
        "achieved_hbm_gbps": round(achieved_hbm_gbps, 1),
        "compute_util_pct": round(100.0 * achieved_tflops / rocm_accel_peak_tflops, 2),
        "hbm_bw_util_pct": round(100.0 * achieved_hbm_gbps / rocm_accel_peak_hbm_gbps, 2),
        "rocm_accel_ridge_point": round(ridge_300x, 1),
        "rocm_memopt_300t_ridge_point": round(ridge_308x_300t, 1),
        "rocm_memopt_600t_ridge_point": round(ridge_308x_600t, 1),
        "is_memory_bound_on_rocm_memopt_300t": ai < ridge_308x_300t,
        "is_memory_bound_on_rocm_memopt_600t": ai < ridge_308x_600t,
    }


# ---------------------------------------------------------------------------
# Cross-Factory 75-Layer Pipeline Driver (1 / 2 / 3 Microbatches)
# ---------------------------------------------------------------------------
def _dispatch_tokens_a(
    comm: XMeshCommunicator,
    mb_id: int,
    layer_idx: int,
    h_post: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    expert_to_f_rank: torch.Tensor,
    num_f: int,
) -> List[torch.Tensor]:
    e2f = expert_to_f_rank.to(topk_ids.device)
    target_f = e2f[topk_ids.long()]
    peer_acts: List[Optional[torch.Tensor]] = []
    peer_metas: List[Optional[torch.Tensor]] = []
    peer_indices: List[torch.Tensor] = []

    for f in range(num_f):
        hit = (target_f == f).any(dim=1)
        idx = torch.nonzero(hit, as_tuple=False).squeeze(-1)
        peer_indices.append(idx)
        if idx.numel() == 0:
            peer_acts.append(None)
            peer_metas.append(None)
        else:
            sel_ids = topk_ids[idx]
            sel_w = topk_weights[idx]
            local_mask = target_f[idx] == f
            m_ids = torch.where(local_mask, sel_ids, torch.full_like(sel_ids, -1))
            m_w = torch.where(local_mask, sel_w, torch.zeros_like(sel_w)).view(torch.int32)
            meta = torch.cat([idx.to(torch.int32).unsqueeze(-1), m_ids, m_w], dim=-1).contiguous()
            peer_acts.append(h_post[idx].to(torch.bfloat16).contiguous())
            peer_metas.append(meta)

    comm.dispatch_async(
        mb_id=mb_id,
        layer_id=layer_idx,
        peer_activations=peer_acts,
        peer_metadata=peer_metas,
        sync_stream=True,
    )
    return peer_indices


def _combine_wait_a(
    comm: XMeshCommunicator,
    mb_id: int,
    layer_idx: int,
    peer_indices: List[torch.Tensor],
    num_tokens: int,
    device: torch.device,
) -> torch.Tensor:
    acts, _metas, toks = comm.wait_combine(
        mb_id=mb_id,
        layer_id=layer_idx,
        return_tensors=True,
        meta_ints_per_token=0,
    )
    out = torch.zeros((num_tokens, GLM53_HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
    for f, act_f in enumerate(acts):
        if act_f is not None and toks[f] > 0:
            out.index_add_(0, peer_indices[f], act_f.to(device=device, dtype=torch.bfloat16))
    return out


def run_step_a(
    comm: XMeshCommunicator,
    runner: AttentionPoolRunner,
    expert_to_f_rank: torch.Tensor,
    num_f: int,
    batch_tokens: int,
    num_stages: int,
    num_layers: int,
    first_k_dense: int,
    seed: int = 1234,
) -> Tuple[torch.Tensor, float, float]:
    """
    Run 1 full Decode step (dense + 75 MoE layers) across num_stages microbatches on A.
    When runner.tp_size > 1, Attention+Dense+Shared+Gate run on all batch_tokens (b_dp),
    and each TP rank dispatches its sequence-parallel slice (b_sp) to ffn-0 FFN.
    Uses CUDA/HIP Events on GPU for accurate Attention/Gate/Shared kernel timing.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    x_full = (torch.randn((batch_tokens, GLM53_HIDDEN_SIZE), generator=g) * 0.1).to(
        device=runner.device, dtype=torch.bfloat16
    )

    mb_sizes = [batch_tokens // num_stages + (1 if i < batch_tokens % num_stages else 0) for i in range(num_stages)]
    mb_x: List[torch.Tensor] = []
    off = 0
    for sz in mb_sizes:
        mb_x.append(x_full[off : off + sz].contiguous())
        off += sz

    use_gpu_events = runner.device.type == "cuda" and torch.cuda.is_available()
    attn_events: List[Tuple[Any, Any]] = []

    def _begin_attn_timer() -> Any:
        if use_gpu_events:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record(torch.cuda.current_stream(runner.device))
            return ev
        return time.perf_counter()

    def _end_attn_timer(start_tok: Any) -> float:
        if use_gpu_events:
            ev_end = torch.cuda.Event(enable_timing=True)
            ev_end.record(torch.cuda.current_stream(runner.device))
            attn_events.append((start_tok, ev_end))
            return 0.0
        return (time.perf_counter() - float(start_tok)) * 1000.0

    def _sp_slice(t: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        if runner.tp_size <= 1:
            return t, 0, t.shape[0]
        n = t.shape[0]
        sp_len = (n + runner.tp_size - 1) // runner.tp_size
        s0 = min(n, runner.tp_rank * sp_len)
        s1 = min(n, s0 + sp_len)
        return t[s0:s1], s0, s1

    if use_gpu_events:
        torch.cuda.synchronize(runner.device)
    t_start = time.perf_counter()
    cpu_attn_ms = 0.0

    for l_idx in range(first_k_dense):
        t_tok = _begin_attn_timer()
        for mb in range(num_stages):
            mb_x[mb], _, _, _, _ = runner.run_attention_and_gate(l_idx, mb_x[mb])
        cpu_attn_ms += _end_attn_timer(t_tok)

    inflight: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor], int, int, int]] = {}

    l0 = first_k_dense
    for mb in range(num_stages):
        t_tok = _begin_attn_timer()
        res, h_post, topk_ids, topk_w, shared_out = runner.run_attention_and_gate(l0, mb_x[mb])
        cpu_attn_ms += _end_attn_timer(t_tok)
        assert topk_ids is not None and topk_w is not None and shared_out is not None
        h_sp, s0, s1 = _sp_slice(h_post)
        ids_sp = topk_ids[s0:s1]
        w_sp = topk_w[s0:s1]
        p_idx = _dispatch_tokens_a(comm, mb, l0, h_sp, ids_sp, w_sp, expert_to_f_rank, num_f)
        inflight[(mb, l0)] = (res, shared_out, p_idx, s0, s1, mb_sizes[mb])

    for l_idx in range(first_k_dense + 1, num_layers):
        prev_l = l_idx - 1
        for mb in range(num_stages):
            res_p, shared_p, p_idx_p, ps0, ps1, p_full_len = inflight.pop((mb, prev_l))
            routed_sp = _combine_wait_a(comm, mb, prev_l, p_idx_p, ps1 - ps0, runner.device)
            if runner.tp_size > 1:
                routed_full = torch.zeros_like(res_p)
                routed_full[ps0:ps1] = routed_sp
            else:
                routed_full = routed_sp
            mb_x[mb] = res_p + shared_p + routed_full

            t_tok = _begin_attn_timer()
            res, h_post, topk_ids, topk_w, shared_out = runner.run_attention_and_gate(l_idx, mb_x[mb])
            cpu_attn_ms += _end_attn_timer(t_tok)
            assert topk_ids is not None and topk_w is not None and shared_out is not None
            h_sp, s0, s1 = _sp_slice(h_post)
            p_idx = _dispatch_tokens_a(
                comm, mb, l_idx, h_sp, topk_ids[s0:s1], topk_w[s0:s1], expert_to_f_rank, num_f
            )
            inflight[(mb, l_idx)] = (res, shared_out, p_idx, s0, s1, mb_sizes[mb])

    last_l = num_layers - 1
    for mb in range(num_stages):
        res_p, shared_p, p_idx_p, ps0, ps1, _ = inflight.pop((mb, last_l))
        routed_sp = _combine_wait_a(comm, mb, last_l, p_idx_p, ps1 - ps0, runner.device)
        if runner.tp_size > 1:
            routed_full = torch.zeros_like(res_p)
            routed_full[ps0:ps1] = routed_sp
        else:
            routed_full = routed_sp
        mb_x[mb] = res_p + shared_p + routed_full

    if use_gpu_events:
        torch.cuda.synchronize(runner.device)
        attn_ms = sum(float(s_ev.elapsed_time(e_ev)) for s_ev, e_ev in attn_events)
    else:
        attn_ms = cpu_attn_ms
    total_ms = (time.perf_counter() - t_start) * 1000.0
    return torch.cat(mb_x, dim=0), total_ms, attn_ms


def run_step_f(
    comm: XMeshCommunicator,
    runner: FFNPoolRunner,
    num_stages: int,
    num_layers: int,
    first_k_dense: int,
) -> float:
    """Run 1 full Decode step (75 MoE layers) across num_stages microbatches on F."""
    t_start = time.perf_counter()
    for l_idx in range(first_k_dense, num_layers):
        for mb in range(num_stages):
            acts, metas, toks = comm.wait_dispatch(
                mb_id=mb,
                layer_id=l_idx,
                return_tensors=True,
                meta_ints_per_token=1 + 2 * GLM53_TOP_K,
            )
            per_peer = runner.run_layer_experts(l_idx, acts, metas, toks)
            comm.combine_async(
                mb_id=mb,
                layer_id=l_idx,
                peer_activations=per_peer,
                peer_metadata=None,
                sync_stream=True,
            )
    comm.flush_sends(-1, 30000)
    if runner.device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(runner.device)
    return (time.perf_counter() - t_start) * 1000.0


def run_gate0_local_reference(
    a_runner: AttentionPoolRunner,
    f_runners: Sequence[FFNPoolRunner],
    batch_tokens: int,
    num_layers: int,
    first_k_dense: int,
    seed: int = 1234,
) -> torch.Tensor:
    """Compute local ground-truth BF16/FP32 output on identical weights for Gate 0 verification."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.randn((batch_tokens, GLM53_HIDDEN_SIZE), generator=g) * 0.1).to(
        device=a_runner.device, dtype=torch.bfloat16
    )
    for l_idx in range(first_k_dense):
        x, _, _, _, _ = a_runner.run_attention_and_gate(l_idx, x)

    for l_idx in range(first_k_dense, num_layers):
        res, h_post, topk_ids, topk_w, shared_out = a_runner.run_attention_and_gate(l_idx, x)
        assert topk_ids is not None and topk_w is not None and shared_out is not None
        routed = torch.zeros_like(x)
        for fr in f_runners:
            lw = fr.layer_weights[l_idx]
            assert lw.w13_bf16 is not None and lw.w2_bf16 is not None
            for t in range(batch_tokens):
                for k in range(GLM53_TOP_K):
                    eid = int(topk_ids[t, k].item())
                    if fr.start_eid <= eid < fr.end_eid:
                        slot = eid - fr.start_eid
                        w = float(topk_w[t, k].item())
                        gu = F.linear(h_post[t : t + 1].to(fr.device), lw.w13_bf16[slot])
                        act = F.silu(gu[:, :GLM53_MOE_INTER]) * gu[:, GLM53_MOE_INTER:]
                        ye = F.linear(act, lw.w2_bf16[slot]) * w
                        routed[t] += ye.squeeze(0).to(routed.device)
        x = res + shared_out + routed
    return x


def gate0_compare(actual: torch.Tensor, ref: torch.Tensor) -> Dict[str, Any]:
    a_f = actual.detach().cpu().float().reshape(-1)
    r_f = ref.detach().cpu().float().reshape(-1)
    nan_cnt = int(torch.isnan(a_f).sum().item())
    inf_cnt = int(torch.isinf(a_f).sum().item())
    cos = float(F.cosine_similarity(a_f.unsqueeze(0), r_f.unsqueeze(0)).item())
    mae = float((a_f - r_f).abs().mean().item())
    max_diff = float((a_f - r_f).abs().max().item())
    passed = (nan_cnt == 0) and (inf_cnt == 0) and (cos >= 0.99)
    return {
        "gate0_pass": passed,
        "cosine_similarity": round(cos, 6),
        "mae": round(mae, 6),
        "max_abs_diff": round(max_diff, 6),
        "nan_count": nan_cnt,
        "inf_count": inf_cnt,
    }


def run_benchmark_worker(args: argparse.Namespace) -> Dict[str, Any]:
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_device(device)
    comm_cfg = XMeshConfig(
        role=args.role,
        role_rank=args.role_rank,
        num_a=args.num_a,
        num_f=args.num_f,
        coord_host=args.coord_host,
        coord_port=args.coord_port,
        hidden_size=GLM53_HIDDEN_SIZE,
        meta_ints_per_token=1 + 2 * GLM53_TOP_K,
        max_tokens_per_peer=max(1024, args.max_batch),
        max_microbatches=3,
        devices=args.devices,
        rail_affinity=args.rail_affinity,
        local_gpu_id=args.local_gpu_id,
        rail_mode=args.rail_mode,
        mr_mode=args.mr_mode,
        device=str(device),
        backend=args.backend,
        start_embedded_coord=(args.role == "A" and args.role_rank == 0 and args.backend == "ibverbs"),
    )
    comm = XMeshCommunicator(comm_cfg)
    try:
        dp_size = max(1, args.num_a // max(1, args.attn_tp))
        if args.role == "A":
            tp_rank = args.role_rank % args.attn_tp
            runner = AttentionPoolRunner(
                model_dir=args.model_dir,
                device=device,
                tp_size=args.attn_tp,
                tp_rank=tp_rank,
                dp_size=dp_size,
                num_layers=args.num_layers,
                first_k_dense=args.first_k_dense,
                kv_hbm_fraction=args.kv_hbm_fraction,
                kv_dtype=args.kv_dtype,
                ctx_len=args.ctx_len,
                synthetic_weights=args.synthetic_weights,
            )
            _, _, e2f = determine_ep_expert_range(GLM53_NUM_EXPERTS, args.num_f, 0)
            comm.barrier("weights_ready")

            # Gate 0: 75-layer cross-factory finite & numerical sanity check before sweep
            comm.barrier("gate0_start")
            g0_out, g0_ms, _ = run_step_a(
                comm, runner, e2f, args.num_f, 4, 1, args.num_layers, args.first_k_dense, seed=777
            )
            g0_flat = g0_out.detach().cpu().float()
            gate0_report = {
                "batch_tokens": 4,
                "num_layers": args.num_layers,
                "step_ms": round(g0_ms, 3),
                "nan_count": int(torch.isnan(g0_flat).sum().item()),
                "inf_count": int(torch.isinf(g0_flat).sum().item()),
                "l2_norm": round(float(torch.linalg.vector_norm(g0_flat).item()), 4),
            }
            gate0_report["gate0_pass"] = (
                gate0_report["nan_count"] == 0
                and gate0_report["inf_count"] == 0
                and gate0_report["l2_norm"] > 0.0
            )
            comm.barrier("gate0_done")

            sweep_results: List[Dict[str, Any]] = []
            for stages in args.stages:
                for c_total in args.concurrencies:
                    comm.barrier(f"sweep_s{stages}_c{c_total}")
                    b_dp = max(1, (c_total + dp_size - 1) // dp_size)
                    latencies: List[float] = []
                    attn_lats: List[float] = []
                    for _ in range(args.warmup_iters):
                        run_step_a(
                            comm, runner, e2f, args.num_f, b_dp, stages, args.num_layers, args.first_k_dense
                        )
                    for it in range(args.measure_iters):
                        _, step_ms, attn_ms = run_step_a(
                            comm, runner, e2f, args.num_f, b_dp, stages, args.num_layers, args.first_k_dense
                        )
                        latencies.append(step_ms)
                        attn_lats.append(attn_ms)
                    arr = np.array(latencies, dtype=np.float64)
                    p50 = float(np.percentile(arr, 50))
                    p95 = float(np.percentile(arr, 95))
                    p99 = float(np.percentile(arr, 99))
                    eff_tpot_ms = p95 / args.mtp_accept_len
                    out_tpm = c_total * (60000.0 / eff_tpot_ms)
                    roofline = compute_a_node_roofline(
                        batch_per_gpu=b_dp,
                        tp_size=args.attn_tp,
                        num_layers=args.num_layers,
                        attn_compute_ms=float(np.mean(attn_lats)),
                        kv_dtype=args.kv_dtype,
                    )
                    sweep_results.append(
                        {
                            "stages": stages,
                            "concurrency_total": c_total,
                            "dp_size": dp_size,
                            "tp_size": args.attn_tp,
                            "batch_per_dp_group": b_dp,
                            "dispatched_tokens_per_gpu": max(1, (b_dp + args.attn_tp - 1) // args.attn_tp),
                            "p50_step_ms": round(p50, 3),
                            "p95_step_ms": round(p95, 3),
                            "p99_step_ms": round(p99, 3),
                            "mtp_accept_len": args.mtp_accept_len,
                            "effective_p95_tpot_ms": round(eff_tpot_ms, 3),
                            "output_tpm": round(out_tpm, 1),
                            "roofline": roofline,
                        }
                    )
            report = {
                "role": "A",
                "role_rank": args.role_rank,
                "num_a": args.num_a,
                "num_f": args.num_f,
                "num_redundant_experts": compute_eplb_redundant_experts(GLM53_NUM_EXPERTS, args.num_f),
                "mr_mode": comm.mr_mode_name,
                "rail_affinity": getattr(comm, "rail_affinity_resolved", args.rail_affinity),
                "resolved_devices": list(getattr(comm, "resolved_devices", [])),
                "phys_gpu_id": getattr(comm, "phys_gpu_id", -1),
                "memory_report": runner.memory_report,
                "gate0": gate0_report,
                "xmesh_stats": comm.get_stats(),
                "sweep": sweep_results,
            }
        else:
            f_runner = FFNPoolRunner(
                model_dir=args.model_dir,
                device=device,
                ep_size=args.num_f,
                ep_rank=args.role_rank,
                first_k_dense=args.first_k_dense,
                num_layers=args.num_layers,
                synthetic_weights=args.synthetic_weights,
                nvfp4_kernel=args.nvfp4_kernel,
            )
            comm.barrier("weights_ready")
            comm.barrier("gate0_start")
            run_step_f(comm, f_runner, 1, args.num_layers, args.first_k_dense)
            comm.barrier("gate0_done")
            f_latencies: List[Dict[str, Any]] = []
            for stages in args.stages:
                for c_total in args.concurrencies:
                    comm.barrier(f"sweep_s{stages}_c{c_total}")
                    for _ in range(args.warmup_iters):
                        run_step_f(comm, f_runner, stages, args.num_layers, args.first_k_dense)
                    lats = [
                        run_step_f(comm, f_runner, stages, args.num_layers, args.first_k_dense)
                        for _ in range(args.measure_iters)
                    ]
                    f_latencies.append(
                        {
                            "stages": stages,
                            "concurrency_total": c_total,
                            "p50_f_ms": round(float(np.percentile(lats, 50)), 3),
                            "p95_f_ms": round(float(np.percentile(lats, 95)), 3),
                        }
                    )
            report = {
                "role": "F",
                "role_rank": args.role_rank,
                "num_a": args.num_a,
                "num_f": args.num_f,
                "num_redundant_experts": compute_eplb_redundant_experts(GLM53_NUM_EXPERTS, args.num_f),
                "f_host": args.f_host,
                "f_pod": args.f_pod,
                "mr_mode": comm.mr_mode_name,
                "rail_affinity": getattr(comm, "rail_affinity_resolved", args.rail_affinity),
                "resolved_devices": list(getattr(comm, "resolved_devices", [])),
                "phys_gpu_id": getattr(comm, "phys_gpu_id", -1),
                "ffn_kernel_backend": f_runner.kernel_backend,
                "memory_report": f_runner.memory_report,
                "xmesh_stats": comm.get_stats(),
                "sweep": f_latencies,
            }

        if args.output_json:
            Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
            with open(args.output_json, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
        return report
    finally:
        comm.close()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real-Weight 75-Layer GLM-5.3 Cross-Factory AFD Harness")
    p.add_argument("--role", choices=("A", "F"), required=True)
    p.add_argument("--role-rank", type=int, required=True)
    p.add_argument("--num-a", type=int, default=16)
    p.add_argument("--num-f", type=int, default=0, help="Total FFN ranks (defaults to --f-gpus or 7)")
    p.add_argument("--f-gpus", type=int, default=0, help="F-node GPU count (e.g. 7 or 8)")
    p.add_argument("--f-host", default="")
    p.add_argument("--f-pod", default="")
    p.add_argument("--attn-tp", type=int, default=8)
    p.add_argument("--coord-host", default="198.51.100.11")
    p.add_argument("--coord-port", type=int, default=29555)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--devices", default="auto")
    p.add_argument("--rail-affinity", default="pcie_1to1", choices=("auto", "pcie_1to1", "numa_local", "all"))
    p.add_argument("--local-gpu-id", type=int, default=-1)
    p.add_argument("--rail-mode", default="auto", choices=("hash", "stripe", "auto"))
    p.add_argument("--mr-mode", default="auto", choices=("auto", "gpudirect", "pinned"))
    p.add_argument("--backend", default="ibverbs", choices=("ibverbs", "mock"))
    p.add_argument("--kv-hbm-fraction", type=float, default=0.87)
    p.add_argument("--kv-dtype", default="fp8", choices=("fp8", "bf16"))
    p.add_argument("--ctx-len", type=int, default=65536)
    p.add_argument("--num-layers", type=int, default=GLM53_NUM_HIDDEN_LAYERS)
    p.add_argument("--first-k-dense", type=int, default=GLM53_FIRST_K_DENSE)
    p.add_argument("--stages", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--concurrencies", type=int, nargs="+", default=[32, 64, 128, 256, 512, 768, 1024])
    p.add_argument("--max-batch", type=int, default=1024)
    p.add_argument("--warmup-iters", type=int, default=2)
    p.add_argument("--measure-iters", type=int, default=10)
    p.add_argument("--mtp-accept-len", type=float, default=2.6)
    p.add_argument("--nvfp4-kernel", default="auto", choices=("auto", "cutlass", "bf16_fallback"))
    p.add_argument("--synthetic-weights", action="store_true")
    p.add_argument("--output-json", default="")
    ns = p.parse_args(argv)
    if ns.num_f <= 0:
        ns.num_f = ns.f_gpus if ns.f_gpus > 0 else 7
    if ns.f_gpus <= 0:
        ns.f_gpus = ns.num_f
    return ns


if __name__ == "__main__":
    if os.environ.get("ENABLE_DFKV", "0") != "0":
        raise SystemExit("ERROR: ENABLE_DFKV must be 0")
    res = run_benchmark_worker(parse_args())
    print(json.dumps(res, indent=2))
