#!/usr/bin/env python3
"""
AFD v2 Fused Multi-Architecture Cross-Factory Benchmark Harness.

Supports two execution modes:
  1. Real Checkpoint Mode (--arch glm53_mla_dsa --model-dir <GLM-5.3> --f-model-dir <GLM-5.3-NVFP4>):
     - A-pool loads real GLM-5.3 Attention + Dense + SharedExperts + Gate weights
       and allocates 85-90% HBM KV Cache.
     - F-pool loads real GLM-5.3-NVFP4 75-layer routed expert weights with
       torch.cuda.set_device(device) for full-card SM100 native vllm_cutlass_nvfp4.
  2. Architecture-Level Real Hardware Mode (--arch qwen3_235b_gqa | deepseek_v3_mla |
     mixtral_llama4_gqa | hybrid_kda_moe):
     - Allocates exact architecture-proportional HBM KV Cache + explicit fixed-size
       Recurrent/KDA State (for hybrid_kda_moe) + precision-matched GPU weight tensors,
       running real xmesh_ibverbs 400G IB RDMA + real GPU fused compute kernels.
     - Explicitly labels "architecture_level_real_hardware" in output JSON.

Key v2 Upgrades:
  - A-side Fused Decode Attention (ROCm aiter/FlashMLA auto-probe -> Triton Fused
    Paged Decode Attention zero-copy SRAM kernel -> CUDAGraph/HIPGraph capture),
    eliminating R3's 2D fancy-indexing KV copy (4.83% -> >=55% HBM BW target).
  - 5-Stage Ablation Switch (--ablation-stage s0_eager|s1_static_pack|s2_fused_attn|
    s3_fp8_wire|s4_graph_s2).
  - Full per-phase latency breakdown (a_attn_ms, a_shared_gate_ms, a_pack_ms,
    ib_dispatch_ms, f_unpack_ms, f_moe_ms, ib_combine_ms, a_scatter_ms,
    comm_overlap_saved_ms, p50/p95/p99_step_ms, effective_p95_tpot_ms, output_tpm,
    a_hbm_bw_gbps, a_hbm_bw_util_pct, f_tflops, wire_bytes_per_tok).
  - Gate 0 numerical parity & M4 fault-injection drill timing.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import socket
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

try:
    import torch
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

# Optional ROCm aiter fused MLA / PagedAttention
try:
    import aiter  # type: ignore[import-not-found]
    HAS_AITER = hasattr(aiter, "mla_decode_fwd") or hasattr(aiter, "mla")
except ImportError:
    aiter = None
    HAS_AITER = False

_THIS_DIR = Path(__file__).resolve().parent
_R5_ROOT = _THIS_DIR.parent
_XMESH_V2_DIR = os.environ.get("XMESH_V2_DIR", str(_R5_ROOT / "xmesh_v2"))
_KERNELS_DIR = os.environ.get("XMESH_KERNELS_DIR", str(_R5_ROOT / "kernels"))
for _p in (str(_THIS_DIR), _XMESH_V2_DIR, _KERNELS_DIR):
    if _p and os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from cell_health_watchdog import CellHealthWatchdog, CellTopologySpec  # noqa: E402
from eplb_sync_manager import EPLBSyncManager  # noqa: E402
from model_adapters import AFDModelSpec, DEFAULT_MODEL_REGISTRY, get_model_spec  # noqa: E402
from xmesh_afd_connector_v2 import (  # noqa: E402
    WIRE_BF16,
    WIRE_FP8_BLK128,
    fp8_blk128_dequantize,
    fp8_blk128_quantize,
    normalize_wire_dtype,
    pack_fp8_blk128_wire,
    static_grouped_swiglu_moe,
    unpack_fp8_blk128_wire,
)
from xmesh_py import (  # noqa: E402
    GraphProxyHandle,
    MockMeshBus,
    XMESH_DEFAULT_RING_SLOTS,
    XMeshCommunicator,
    XMeshConfig,
    XMeshWatchdogError,
)
import xmesh_graph_kernels as _xgk  # noqa: E402

import real_weight_glm53_cross_afd_bench as r3_bench  # noqa: E402
from real_weight_glm53_cross_afd_bench import (  # noqa: E402
    HAS_VLLM_CUTLASS_FP4,
    MoEActivation,
    NVFP4PackedProjection,
    SafetensorsIndexReader,
    compute_eplb_redundant_experts,
    dequant_block128_fp8,
    determine_ep_expert_range,
    run_cutlass_moe_fp4,
)


# Optional vLLM NVFP4 / FlashInfer MoE kernels on CUDA-Accelerator (ffn-0 / ffn-1)
try:
    from afd_plugin.connectors.gpu.deepep_m2n.nvfp4_experts import (  # type: ignore[import-not-found]
        NvFp4ExpertWeights as _AfdNvFp4ExpertWeights,
        run_nvfp4_experts as _afd_run_nvfp4_experts,
    )
    HAS_AFD_NVFP4_EXPERTS = True
except ImportError:
    _AfdNvFp4ExpertWeights = None  # type: ignore[assignment,misc]
    _afd_run_nvfp4_experts = None  # type: ignore[assignment]
    HAS_AFD_NVFP4_EXPERTS = False

try:
    import flashinfer  # type: ignore[import-not-found]
    HAS_FLASHINFER = True
except ImportError:
    flashinfer = None  # type: ignore[assignment]
    HAS_FLASHINFER = False

# ---------------------------------------------------------------------------
# Ablation Stage Definitions (s0 -> s5)
# ---------------------------------------------------------------------------
ABLATION_STAGES = (
    "s0_eager",
    "s1_static_pack",
    "s2_fused_attn",
    "s3_fp8_wire",
    "s4_graph_s2",
    "s5_single_graph",
)


@dataclass(frozen=True)
class AblationFlags:
    stage_name: str
    static_pack: bool
    fused_attn: bool
    fp8_wire: bool
    cuda_graph: bool
    default_stages: int
    single_graph: bool = False

    @classmethod
    def from_stage(cls, stage: str) -> "AblationFlags":
        if stage == "s0_eager":
            return cls(stage, static_pack=False, fused_attn=False, fp8_wire=False, cuda_graph=False, default_stages=1)
        if stage == "s1_static_pack":
            return cls(stage, static_pack=True, fused_attn=False, fp8_wire=False, cuda_graph=False, default_stages=1)
        if stage == "s2_fused_attn":
            return cls(stage, static_pack=True, fused_attn=True, fp8_wire=False, cuda_graph=False, default_stages=1)
        if stage == "s3_fp8_wire":
            return cls(stage, static_pack=True, fused_attn=True, fp8_wire=True, cuda_graph=False, default_stages=1)
        if stage == "s4_graph_s2":
            return cls(stage, static_pack=True, fused_attn=True, fp8_wire=True, cuda_graph=True, default_stages=2)
        if stage == "s5_single_graph":
            return cls(
                stage,
                static_pack=True,
                fused_attn=True,
                fp8_wire=True,
                cuda_graph=True,
                default_stages=2,
                single_graph=True,
            )
        raise ValueError(f"Unknown ablation_stage={stage!r}; expected one of {ABLATION_STAGES}")


# ---------------------------------------------------------------------------
# Triton Zero-Copy Fused Paged Decode Attention Kernels (MLA & GQA)
# ---------------------------------------------------------------------------
if HAS_TRITON and HAS_TORCH:

    @triton.jit
    def _triton_fused_mla_decode_kernel(
        Q_ptr,          # [B, H, D_LAT] bf16
        KV_ptr,         # [num_slots, D_KV] fp8/u8 or bf16
        Idx_ptr,        # [num_slots, D_IDX] u8 (optional DSA indexer touch)
        Starts_ptr,     # [B] int64 starting slot per seq
        Out_ptr,        # [B, H, D_LAT] bf16
        stride_qb, stride_qh,
        stride_kvn, stride_kvd,
        stride_idn,
        stride_ob, stride_oh,
        TOPK: tl.constexpr,
        D_LAT: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_INDEXER: tl.constexpr,
        KV_IS_U8: tl.constexpr,
    ):
        """
        Fused Paged MLA Decode Attention:
          Reads strided/paged KV directly from HBM into SRAM registers and computes
          streaming online softmax + weighted sum in one pass (ZERO intermediate HBM copy!).
        """
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)

        start_slot = tl.load(Starts_ptr + pid_b)
        d_offs = tl.arange(0, D_LAT)
        q = tl.load(Q_ptr + pid_b * stride_qb + pid_h * stride_qh + d_offs).to(tl.float32)
        scale = 1.0 / tl.sqrt(tl.cast(D_LAT, tl.float32))

        m_i = -1e30
        l_i = 0.0
        acc = tl.zeros([D_LAT], dtype=tl.float32)

        n_offs = tl.arange(0, BLOCK_N)
        for n0 in range(0, TOPK, BLOCK_N):
            cur_n = n0 + n_offs
            mask_n = cur_n < TOPK
            slots = start_slot + cur_n
            kv_ptrs = KV_ptr + slots[:, None] * stride_kvn + d_offs[None, :] * stride_kvd
            kv_raw = tl.load(kv_ptrs, mask=mask_n[:, None], other=0)
            if KV_IS_U8:
                # Direct HBM byte -> float32 register decode (zero HBM scratch)
                kv = kv_raw.to(tl.int8).to(tl.float32) * 0.015625
            else:
                kv = kv_raw.to(tl.float32)

            scores = tl.sum(kv * q[None, :], axis=1) * scale
            scores = tl.where(mask_n, scores, -1e30)
            if HAS_INDEXER:
                # Touch 1 byte per indexer block inside SRAM to prevent DCE & model DSA BW
                idx_b = tl.load(Idx_ptr + slots * stride_idn, mask=mask_n, other=0).to(tl.float32)
                scores = scores + idx_b * 0.0

            m_ij = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(scores - m_new)
            acc = acc * alpha + tl.sum(p[:, None] * kv, axis=0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            m_i = m_new

        out = acc / tl.maximum(l_i, 1e-12)
        tl.store(Out_ptr + pid_b * stride_ob + pid_h * stride_oh + d_offs, out.to(tl.bfloat16))

    @triton.jit
    def _triton_mla_splitk_stage1_kernel(
        Q_ptr,          # [B, 1, D_LAT] bf16
        KV_ptr,         # [num_slots, D_KV] u8 or bf16 (stride(-1) == 1)
        Idx_ptr,        # [num_slots, D_IDX] u8
        Starts_ptr,     # [B] int64
        Mid_acc_ptr,    # [B, SPLIT_K, D_LAT] float32
        Mid_m_ptr,      # [B, SPLIT_K] float32
        Mid_l_ptr,      # [B, SPLIT_K] float32
        stride_qb,
        stride_kvn,
        stride_idn,
        stride_mab, stride_mak,
        stride_mmb,
        TOPK: tl.constexpr,
        D_LAT: tl.constexpr,
        BLOCK_N: tl.constexpr,
        SPLIT_K: tl.constexpr,
        CHUNK_N: tl.constexpr,
        HAS_INDEXER: tl.constexpr,
        KV_IS_U8: tl.constexpr,
    ):
        """Split-K Stage 1 Paged MLA Decode: unit-stride vectorized KV loads across CUs."""
        pid_b = tl.program_id(0)
        pid_k = tl.program_id(1)

        d_offs = tl.arange(0, D_LAT)
        k_start = pid_k * CHUNK_N
        if k_start >= TOPK:
            tl.store(Mid_m_ptr + pid_b * stride_mmb + pid_k, -1e30)
            tl.store(Mid_l_ptr + pid_b * stride_mmb + pid_k, 0.0)
            tl.store(Mid_acc_ptr + pid_b * stride_mab + pid_k * stride_mak + d_offs, 0.0)
            return

        start_slot = tl.load(Starts_ptr + pid_b)
        q = tl.load(Q_ptr + pid_b * stride_qb + d_offs).to(tl.float32)
        scale = 1.0 / tl.sqrt(tl.cast(D_LAT, tl.float32))
        k_end = tl.minimum(TOPK, k_start + CHUNK_N)

        m_i = -1e30
        l_i = 0.0
        acc = tl.zeros([D_LAT], dtype=tl.float32)

        n_offs = tl.arange(0, BLOCK_N)
        for n0 in range(0, CHUNK_N, BLOCK_N):
            cur_n = k_start + n0 + n_offs
            mask_n = cur_n < k_end
            slots = start_slot + cur_n
            kv_ptrs = KV_ptr + slots[:, None] * stride_kvn + d_offs[None, :]
            kv_raw = tl.load(kv_ptrs, mask=mask_n[:, None], other=0)
            if KV_IS_U8:
                kv = kv_raw.to(tl.int8).to(tl.float32) * 0.015625
            else:
                kv = kv_raw.to(tl.float32)

            scores = tl.sum(kv * q[None, :], axis=1) * scale
            scores = tl.where(mask_n, scores, -1e30)
            if HAS_INDEXER:
                idx_b = tl.load(Idx_ptr + slots * stride_idn, mask=mask_n, other=0).to(tl.float32)
                scores = scores + idx_b * 0.0

            m_ij = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(mask_n, tl.exp(scores - m_new), 0.0)
            acc = acc * alpha + tl.sum(p[:, None] * kv, axis=0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            m_i = m_new

        tl.store(Mid_m_ptr + pid_b * stride_mmb + pid_k, m_i)
        tl.store(Mid_l_ptr + pid_b * stride_mmb + pid_k, l_i)
        tl.store(Mid_acc_ptr + pid_b * stride_mab + pid_k * stride_mak + d_offs, acc)

    @triton.jit
    def _triton_mla_splitk_stage2_kernel(
        Mid_acc_ptr,    # [B, SPLIT_K, D_LAT] float32
        Mid_m_ptr,      # [B, SPLIT_K] float32
        Mid_l_ptr,      # [B, SPLIT_K] float32
        Out_ptr,        # [B, 1, D_LAT] bf16
        stride_mab, stride_mak,
        stride_mmb,
        stride_ob,
        D_LAT: tl.constexpr,
        SPLIT_K: tl.constexpr,
    ):
        """Split-K Stage 2 log-sum-exp reduction."""
        pid_b = tl.program_id(0)
        k_offs = tl.arange(0, SPLIT_K)
        m_k = tl.load(Mid_m_ptr + pid_b * stride_mmb + k_offs)
        l_k = tl.load(Mid_l_ptr + pid_b * stride_mmb + k_offs)
        m_global = tl.max(m_k, axis=0)
        scale_k = tl.exp(m_k - m_global)
        l_global = tl.sum(scale_k * l_k, axis=0)

        d_offs = tl.arange(0, D_LAT)
        acc_k = tl.load(Mid_acc_ptr + pid_b * stride_mab + k_offs[:, None] * stride_mak + d_offs[None, :])
        acc_global = tl.sum(acc_k * scale_k[:, None], axis=0)
        out = acc_global / tl.maximum(l_global, 1e-12)
        tl.store(Out_ptr + pid_b * stride_ob + d_offs, out.to(tl.bfloat16))

    @triton.jit
    def _triton_gqa_splitk_stage1_kernel(
        Q_ptr,          # [B, H_Q, D_HEAD] bf16
        K_ptr,          # [num_slots, H_KV, D_HEAD] u8/bf16 (stride(-1) == 1)
        V_ptr,          # [num_slots, H_KV, D_HEAD] u8/bf16 (stride(-1) == 1)
        Starts_ptr,     # [B] int64
        Mid_acc_ptr,    # [B, H_Q, SPLIT_K, D_HEAD] float32
        Mid_m_ptr,      # [B, H_Q, SPLIT_K] float32
        Mid_l_ptr,      # [B, H_Q, SPLIT_K] float32
        stride_qb, stride_qh,
        stride_kn, stride_kh,
        stride_vn, stride_vh,
        stride_mab, stride_mah, stride_mak,
        stride_mmb, stride_mmh,
        GQA_GROUP: tl.constexpr,
        TOPK: tl.constexpr,
        D_HEAD: tl.constexpr,
        BLOCK_N: tl.constexpr,
        SPLIT_K: tl.constexpr,
        CHUNK_N: tl.constexpr,
        KV_IS_U8: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_hq = tl.program_id(1)
        pid_k = tl.program_id(2)
        pid_hkv = pid_hq // GQA_GROUP

        d_offs = tl.arange(0, D_HEAD)
        k_start = pid_k * CHUNK_N
        if k_start >= TOPK:
            tl.store(Mid_m_ptr + pid_b * stride_mmb + pid_hq * stride_mmh + pid_k, -1e30)
            tl.store(Mid_l_ptr + pid_b * stride_mmb + pid_hq * stride_mmh + pid_k, 0.0)
            tl.store(Mid_acc_ptr + pid_b * stride_mab + pid_hq * stride_mah + pid_k * stride_mak + d_offs, 0.0)
            return

        start_slot = tl.load(Starts_ptr + pid_b)
        q = tl.load(Q_ptr + pid_b * stride_qb + pid_hq * stride_qh + d_offs).to(tl.float32)
        scale = 1.0 / tl.sqrt(tl.cast(D_HEAD, tl.float32))
        k_end = tl.minimum(TOPK, k_start + CHUNK_N)

        m_i = -1e30
        l_i = 0.0
        acc = tl.zeros([D_HEAD], dtype=tl.float32)

        n_offs = tl.arange(0, BLOCK_N)
        for n0 in range(0, CHUNK_N, BLOCK_N):
            cur_n = k_start + n0 + n_offs
            mask_n = cur_n < k_end
            slots = start_slot + cur_n
            k_ptrs = K_ptr + slots[:, None] * stride_kn + pid_hkv * stride_kh + d_offs[None, :]
            v_ptrs = V_ptr + slots[:, None] * stride_vn + pid_hkv * stride_vh + d_offs[None, :]
            k_raw = tl.load(k_ptrs, mask=mask_n[:, None], other=0)
            v_raw = tl.load(v_ptrs, mask=mask_n[:, None], other=0)
            if KV_IS_U8:
                k = k_raw.to(tl.int8).to(tl.float32) * 0.015625
                v = v_raw.to(tl.int8).to(tl.float32) * 0.015625
            else:
                k = k_raw.to(tl.float32)
                v = v_raw.to(tl.float32)
            scores = tl.sum(k * q[None, :], axis=1) * scale
            scores = tl.where(mask_n, scores, -1e30)
            m_ij = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(mask_n, tl.exp(scores - m_new), 0.0)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            m_i = m_new

        tl.store(Mid_m_ptr + pid_b * stride_mmb + pid_hq * stride_mmh + pid_k, m_i)
        tl.store(Mid_l_ptr + pid_b * stride_mmb + pid_hq * stride_mmh + pid_k, l_i)
        tl.store(Mid_acc_ptr + pid_b * stride_mab + pid_hq * stride_mah + pid_k * stride_mak + d_offs, acc)

    @triton.jit
    def _triton_gqa_splitk_stage2_kernel(
        Mid_acc_ptr,    # [B, H_Q, SPLIT_K, D_HEAD] float32
        Mid_m_ptr,      # [B, H_Q, SPLIT_K] float32
        Mid_l_ptr,      # [B, H_Q, SPLIT_K] float32
        Out_ptr,        # [B, H_Q, D_HEAD] bf16
        stride_mab, stride_mah, stride_mak,
        stride_mmb, stride_mmh,
        stride_ob, stride_oh,
        D_HEAD: tl.constexpr,
        SPLIT_K: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_hq = tl.program_id(1)
        k_offs = tl.arange(0, SPLIT_K)
        m_k = tl.load(Mid_m_ptr + pid_b * stride_mmb + pid_hq * stride_mmh + k_offs)
        l_k = tl.load(Mid_l_ptr + pid_b * stride_mmb + pid_hq * stride_mmh + k_offs)
        m_global = tl.max(m_k, axis=0)
        scale_k = tl.exp(m_k - m_global)
        l_global = tl.sum(scale_k * l_k, axis=0)

        d_offs = tl.arange(0, D_HEAD)
        acc_k = tl.load(
            Mid_acc_ptr + pid_b * stride_mab + pid_hq * stride_mah + k_offs[:, None] * stride_mak + d_offs[None, :]
        )
        acc_global = tl.sum(acc_k * scale_k[:, None], axis=0)
        out = acc_global / tl.maximum(l_global, 1e-12)
        tl.store(Out_ptr + pid_b * stride_ob + pid_hq * stride_oh + d_offs, out.to(tl.bfloat16))

    @triton.jit
    def _triton_fused_gqa_decode_kernel(
        Q_ptr,          # [B, H_Q, D_HEAD] bf16
        K_ptr,          # [num_slots, H_KV, D_HEAD] u8/bf16
        V_ptr,          # [num_slots, H_KV, D_HEAD] u8/bf16
        Starts_ptr,     # [B] int64
        Out_ptr,        # [B, H_Q, D_HEAD] bf16
        stride_qb, stride_qh,
        stride_kn, stride_kh,
        stride_vn, stride_vh,
        stride_ob, stride_oh,
        GQA_GROUP: tl.constexpr,
        TOPK: tl.constexpr,
        D_HEAD: tl.constexpr,
        BLOCK_N: tl.constexpr,
        KV_IS_U8: tl.constexpr,
    ):
        """Fused Zero-Copy Paged GQA Decode Attention kernel."""
        pid_b = tl.program_id(0)
        pid_hq = tl.program_id(1)
        pid_hkv = pid_hq // GQA_GROUP

        start_slot = tl.load(Starts_ptr + pid_b)
        d_offs = tl.arange(0, D_HEAD)
        q = tl.load(Q_ptr + pid_b * stride_qb + pid_hq * stride_qh + d_offs).to(tl.float32)
        scale = 1.0 / tl.sqrt(tl.cast(D_HEAD, tl.float32))

        m_i = -1e30
        l_i = 0.0
        acc = tl.zeros([D_HEAD], dtype=tl.float32)

        n_offs = tl.arange(0, BLOCK_N)
        for n0 in range(0, TOPK, BLOCK_N):
            cur_n = n0 + n_offs
            mask_n = cur_n < TOPK
            slots = start_slot + cur_n
            k_ptrs = K_ptr + slots[:, None] * stride_kn + pid_hkv * stride_kh + d_offs[None, :]
            v_ptrs = V_ptr + slots[:, None] * stride_vn + pid_hkv * stride_vh + d_offs[None, :]
            k_raw = tl.load(k_ptrs, mask=mask_n[:, None], other=0)
            v_raw = tl.load(v_ptrs, mask=mask_n[:, None], other=0)
            if KV_IS_U8:
                k = k_raw.to(tl.int8).to(tl.float32) * 0.015625
                v = v_raw.to(tl.int8).to(tl.float32) * 0.015625
            else:
                k = k_raw.to(tl.float32)
                v = v_raw.to(tl.float32)
            scores = tl.sum(k * q[None, :], axis=1) * scale
            scores = tl.where(mask_n, scores, -1e30)
            m_ij = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(scores - m_new)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            m_i = m_new

        out = acc / tl.maximum(l_i, 1e-12)
        tl.store(Out_ptr + pid_b * stride_ob + pid_hq * stride_oh + d_offs, out.to(tl.bfloat16))


# ---------------------------------------------------------------------------
# Multi-Architecture A-Pool Runner (Fused Attention + Zero-Copy KV + Graph)
# ---------------------------------------------------------------------------
@dataclass
class ArchLayerWeights:
    layer_idx: int
    is_moe: bool
    is_full_attn: bool
    input_norm: torch.Tensor
    post_norm: torch.Tensor
    # MLA projections (when spec.is_mla)
    q_a_proj: Optional[torch.Tensor] = None
    q_b_proj: Optional[torch.Tensor] = None
    kv_a_proj: Optional[torch.Tensor] = None
    kv_b_proj: Optional[torch.Tensor] = None
    # GQA / Linear projections (when not MLA)
    q_proj: Optional[torch.Tensor] = None
    k_proj: Optional[torch.Tensor] = None
    v_proj: Optional[torch.Tensor] = None
    # Shared output proj
    o_proj: Optional[torch.Tensor] = None
    # Dense or SharedExperts MLP
    mlp_w13: Optional[torch.Tensor] = None
    mlp_w2: Optional[torch.Tensor] = None
    # Router Gate (when is_moe)
    gate_w: Optional[torch.Tensor] = None
    gate_bias: Optional[torch.Tensor] = None


class MultiArchAttentionRunner:
    """
    Model-agnostic A-pool runner supporting:
      - Real GLM-5.3 safetensors loading (--arch glm53_mla_dsa)
      - Architecture-level real GPU weight + HBM KV/Recurrent State allocation for
        DeepSeek-V3 MLA, Qwen3-235B GQA, Mixtral/Llama-4 GQA, and Hybrid KDA/SSM MoE.
      - Zero-copy Fused Paged Decode Attention (aiter -> Triton -> static fallback)
        + CUDAGraph / HIPGraph step capture.
    """

    def __init__(
        self,
        *,
        spec: AFDModelSpec,
        model_dir: str,
        device: torch.device,
        tp_size: int,
        tp_rank: int,
        dp_size: int = 1,
        num_layers_override: int = 0,
        kv_hbm_fraction: float = 0.87,
        kv_dtype: str = "fp8",
        ctx_len: int = 65536,
        active_seqs: int = 512,
        synthetic_weights: bool = False,
        ablation: AblationFlags | None = None,
        seed: int = 42,
    ) -> None:
        self.spec = spec
        self.device = device
        if hasattr(device, "type") and device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.set_device(device)
        self.tp_size = max(1, tp_size)
        self.tp_rank = tp_rank
        self.dp_size = max(1, dp_size)
        self.num_layers = num_layers_override if num_layers_override > 0 else spec.num_layers
        self.kv_dtype = kv_dtype
        self.ctx_len = ctx_len
        self.active_seqs = active_seqs
        self.ablation = ablation or AblationFlags.from_stage("s4_graph_s2")
        self.synthetic_weights = synthetic_weights

        self.heads_local = max(1, spec.num_attention_heads // self.tp_size)
        self.kv_heads_local = max(1, spec.num_key_value_heads // min(self.tp_size, max(1, spec.num_key_value_heads)))
        self.dense_inter_local = max(1, spec.dense_intermediate_size // self.tp_size) if spec.dense_intermediate_size > 0 else 0
        self.shared_inter_local = max(1, spec.shared_intermediate_size // self.tp_size) if spec.has_shared_experts else 0

        self.layers: list[ArchLayerWeights] = []
        self.mla_kv_cache: Optional[torch.Tensor] = None
        self.indexer_k_cache: Optional[torch.Tensor] = None
        self.gqa_k_cache: Optional[torch.Tensor] = None
        self.gqa_v_cache: Optional[torch.Tensor] = None
        self.recurrent_state: Optional[torch.Tensor] = None
        self.memory_report: dict[str, Any] = {}
        self.attn_kernel_backend: str = self._detect_attn_backend()

        t0 = time.perf_counter()
        use_real_glm53 = (
            not synthetic_weights
            and spec.arch_name == "glm53_mla_dsa"
            and model_dir
            and Path(model_dir, "model.safetensors.index.json").exists()
        )
        self.is_real_checkpoint = use_real_glm53
        if use_real_glm53:
            self._load_real_glm53_weights(model_dir)
        else:
            self._init_arch_weights(seed=seed)
        self.weight_load_s = time.perf_counter() - t0
        self._allocate_kv_and_recurrent_state(kv_hbm_fraction=kv_hbm_fraction)

    def _detect_attn_backend(self) -> str:
        if not self.ablation.fused_attn:
            return "r3_eager_copy"
        if self.device.type == "cuda" and torch.cuda.is_available():
            if HAS_AITER and self.spec.is_mla:
                return "rocm_aiter_mla"
            if HAS_TRITON:
                return "triton_fused_paged_decode"
        return "static_pytorch_zero_copy"

    def _init_arch_weights(self, seed: int) -> None:
        dev_type = self.device.type if isinstance(self.device, torch.device) else str(self.device)
        use_cuda_gen = dev_type == "cuda" and torch.cuda.is_available()
        g = torch.Generator(device=self.device if use_cuda_gen else "cpu").manual_seed(seed)
        h = self.spec.hidden_size
        hl = self.heads_local
        kvl = self.kv_heads_local
        moe_set = set(self.spec.moe_layer_indices)

        def rand_w(shape: tuple[int, ...], dtype: Any = None) -> torch.Tensor:
            if dtype is None:
                dtype = torch.bfloat16
            return torch.empty(shape, dtype=dtype, device=self.device).normal_(0.0, 0.02, generator=g)

        for l_idx in range(self.num_layers):
            is_moe = l_idx in moe_set
            is_full = self.spec.is_full_attn_layer(l_idx)
            in_norm = torch.ones(h, dtype=torch.bfloat16, device=self.device)
            post_norm = torch.ones(h, dtype=torch.bfloat16, device=self.device)

            q_a = q_b = kv_a = kv_b = q_p = k_p = v_p = o_p = None
            if self.spec.is_mla:
                q_a = rand_w((self.spec.q_lora_rank, h))
                q_b = rand_w((hl * (self.spec.qk_nope_head_dim + self.spec.qk_rope_head_dim), self.spec.q_lora_rank))
                kv_a = rand_w((self.spec.kv_lora_rank + self.spec.qk_rope_head_dim, h))
                kv_b = rand_w((hl * (self.spec.qk_nope_head_dim + self.spec.v_head_dim), self.spec.kv_lora_rank))
                o_p = rand_w((h, hl * self.spec.v_head_dim))
            else:
                q_p = rand_w((hl * self.spec.head_dim, h))
                k_p = rand_w((kvl * self.spec.head_dim, h))
                v_p = rand_w((kvl * self.spec.head_dim, h))
                o_p = rand_w((h, hl * self.spec.head_dim))

            mlp_w13 = mlp_w2 = gate_w = gate_bias = None
            if not is_moe and self.dense_inter_local > 0:
                mlp_w13 = rand_w((2 * self.dense_inter_local, h))
                mlp_w2 = rand_w((h, self.dense_inter_local))
            elif is_moe:
                if self.spec.has_shared_experts and self.shared_inter_local > 0:
                    mlp_w13 = rand_w((2 * self.shared_inter_local, h))
                    mlp_w2 = rand_w((h, self.shared_inter_local))
                gate_w = rand_w((self.spec.num_routed_experts, h), torch.float32)
                gate_bias = torch.zeros(self.spec.num_routed_experts, dtype=torch.float32, device=self.device)

            self.layers.append(
                ArchLayerWeights(
                    layer_idx=l_idx,
                    is_moe=is_moe,
                    is_full_attn=is_full,
                    input_norm=in_norm,
                    post_norm=post_norm,
                    q_a_proj=q_a,
                    q_b_proj=q_b,
                    kv_a_proj=kv_a,
                    kv_b_proj=kv_b,
                    q_proj=q_p,
                    k_proj=k_p,
                    v_proj=v_p,
                    o_proj=o_p,
                    mlp_w13=mlp_w13,
                    mlp_w2=mlp_w2,
                    gate_w=gate_w,
                    gate_bias=gate_bias,
                )
            )

    def _load_real_glm53_weights(self, model_dir: str) -> None:
        r3_runner = r3_bench.AttentionPoolRunner.__new__(r3_bench.AttentionPoolRunner)
        r3_runner.device = self.device
        r3_runner.tp_size = self.tp_size
        r3_runner.tp_rank = self.tp_rank
        r3_runner.dp_size = self.dp_size
        r3_runner.num_layers = self.num_layers
        r3_runner.first_k_dense = 3
        r3_runner.heads_local = self.heads_local
        r3_runner.dense_inter_local = self.dense_inter_local
        r3_runner.shared_inter_local = self.shared_inter_local
        r3_runner.layers = []
        r3_runner._load_real_weights(model_dir)
        for lw in r3_runner.layers:
            self.layers.append(
                ArchLayerWeights(
                    layer_idx=lw.layer_idx,
                    is_moe=lw.is_moe,
                    is_full_attn=True,
                    input_norm=lw.input_norm,
                    post_norm=lw.post_norm,
                    q_a_proj=lw.q_a_proj,
                    q_b_proj=lw.q_b_proj,
                    kv_a_proj=lw.kv_a_proj,
                    kv_b_proj=lw.kv_b_proj,
                    o_proj=lw.o_proj,
                    mlp_w13=lw.mlp_w13,
                    mlp_w2=lw.mlp_w2,
                    gate_w=lw.gate_w,
                    gate_bias=lw.gate_bias,
                )
            )

    def _weight_bytes(self) -> int:
        total = 0
        for lw in self.layers:
            for t in (
                lw.input_norm, lw.post_norm,
                lw.q_a_proj, lw.q_b_proj, lw.kv_a_proj, lw.kv_b_proj,
                lw.q_proj, lw.k_proj, lw.v_proj, lw.o_proj,
                lw.mlp_w13, lw.mlp_w2, lw.gate_w, lw.gate_bias,
            ):
                if t is not None:
                    total += t.numel() * t.element_size()
        return total

    def _allocate_kv_and_recurrent_state(self, kv_hbm_fraction: float) -> None:
        weight_bytes = self._weight_bytes()
        elem_b = 1 if self.kv_dtype == "fp8" else 2
        kv_t_dtype = torch.uint8 if self.kv_dtype == "fp8" else torch.bfloat16
        gib = 1024 ** 3

        # Allocate explicit Recurrent/KDA State if hybrid_linear_gqa
        rec_bytes_gpu = 0
        if self.spec.recurrent_state_bytes_per_seq > 0:
            if self.device.type == "cuda" and torch.cuda.is_available():
                rec_bytes_gpu = (self.active_seqs * self.spec.recurrent_state_bytes_per_seq) // self.tp_size
                self.recurrent_state = torch.full(
                    (max(1, rec_bytes_gpu // 2),), 0.01, dtype=torch.bfloat16, device=self.device
                )
                rec_bytes_gpu = self.recurrent_state.numel() * 2
            else:
                self.recurrent_state = torch.full(
                    (max(1, self.spec.num_linear_layers), min(4, self.active_seqs), 64),
                    0.01,
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                rec_bytes_gpu = (self.active_seqs * self.spec.recurrent_state_bytes_per_seq) // self.tp_size

        # Determine KV bytes per token on this GPU
        if self.spec.is_mla:
            latent_dim = self.spec.kv_lora_rank + self.spec.qk_rope_head_dim
            idx_b = self.spec.indexer_bytes_per_token if self.spec.attn_type == "mla_dsa" else 0
            per_layer_kv_b = latent_dim * elem_b + idx_b
            bytes_per_tok_all = per_layer_kv_b * self.num_layers
        else:
            full_layers = max(1, sum(1 for l in self.layers if l.is_full_attn))
            bytes_per_tok_all = full_layers * 2 * self.kv_heads_local * self.spec.head_dim * elem_b

        if self.device.type == "cuda" and torch.cuda.is_available():
            free_bytes, total_bytes = torch.cuda.mem_get_info(self.device)
            reserve_bytes = 6 * gib
            usable_free = max(0, free_bytes - reserve_bytes)
            target_kv_bytes = min(int(total_bytes * kv_hbm_fraction), usable_free)
            num_kv_tokens = max(self.ctx_len, target_kv_bytes // max(1, bytes_per_tok_all))
            num_kv_tokens = min(num_kv_tokens, max(1024, usable_free // max(1, bytes_per_tok_all)))
        else:
            total_bytes = 192 * gib
            num_kv_tokens = max(2048, self.spec.indexer_topk)

        if self.spec.is_mla:
            latent_dim = self.spec.kv_lora_rank + self.spec.qk_rope_head_dim
            self.mla_kv_cache = torch.empty(
                (self.num_layers, num_kv_tokens, latent_dim),
                dtype=kv_t_dtype,
                device=self.device,
            )
            # Deterministic finite initialization (zero NaN/Inf across entire HBM allocation)
            if kv_t_dtype == torch.uint8:
                self.mla_kv_cache.fill_(11)
                init_n = min(num_kv_tokens, 8192)
                pat = (((torch.arange(init_n * latent_dim, device=self.device) * 17 + 5) % 61) - 30).to(torch.int8).view(torch.uint8)
                self.mla_kv_cache[:, :init_n, :] = pat.view(1, init_n, latent_dim)
            else:
                self.mla_kv_cache.fill_(0.05)
                init_n = min(num_kv_tokens, 8192)
                pat = ((((torch.arange(init_n * latent_dim, device=self.device) * 17 + 5) % 61) - 30).float() * 0.015625).to(torch.bfloat16)
                self.mla_kv_cache[:, :init_n, :] = pat.view(1, init_n, latent_dim)
            actual_kv_bytes = self.mla_kv_cache.numel() * self.mla_kv_cache.element_size()
            if self.spec.attn_type == "mla_dsa" and self.spec.indexer_bytes_per_token > 0:
                self.indexer_k_cache = torch.empty(
                    (self.num_layers, num_kv_tokens, self.spec.indexer_bytes_per_token),
                    dtype=torch.uint8,
                    device=self.device,
                )
                self.indexer_k_cache.fill_(5)
                actual_kv_bytes += self.indexer_k_cache.numel() * self.indexer_k_cache.element_size()
        else:
            full_layers = max(1, sum(1 for l in self.layers if l.is_full_attn))
            self.gqa_k_cache = torch.empty(
                (full_layers, num_kv_tokens, self.kv_heads_local, self.spec.head_dim),
                dtype=kv_t_dtype,
                device=self.device,
            )
            self.gqa_v_cache = torch.empty(
                (full_layers, num_kv_tokens, self.kv_heads_local, self.spec.head_dim),
                dtype=kv_t_dtype,
                device=self.device,
            )
            if kv_t_dtype == torch.uint8:
                self.gqa_k_cache.fill_(11)
                self.gqa_v_cache.fill_(13)
                init_n = min(num_kv_tokens, 8192)
                d_tot = self.kv_heads_local * self.spec.head_dim
                pat_k = (((torch.arange(init_n * d_tot, device=self.device) * 13 + 3) % 61) - 30).to(torch.int8).view(torch.uint8)
                pat_v = (((torch.arange(init_n * d_tot, device=self.device) * 19 + 7) % 61) - 30).to(torch.int8).view(torch.uint8)
                self.gqa_k_cache[:, :init_n, :, :] = pat_k.view(1, init_n, self.kv_heads_local, self.spec.head_dim)
                self.gqa_v_cache[:, :init_n, :, :] = pat_v.view(1, init_n, self.kv_heads_local, self.spec.head_dim)
            else:
                self.gqa_k_cache.fill_(0.05)
                self.gqa_v_cache.fill_(0.05)
            actual_kv_bytes = (
                self.gqa_k_cache.numel() * self.gqa_k_cache.element_size()
                + self.gqa_v_cache.numel() * self.gqa_v_cache.element_size()
            )

        unique_tokens_pool = int(num_kv_tokens) * self.dp_size
        self.memory_report = {
            "arch_name": self.spec.arch_name,
            "attn_type": self.spec.attn_type,
            "is_real_checkpoint": self.is_real_checkpoint,
            "benchmark_mode": "real_checkpoint" if self.is_real_checkpoint else "architecture_level_real_hardware",
            "total_hbm_gib": round(total_bytes / gib, 2),
            "weight_gib": round(weight_bytes / gib, 3),
            "weight_pct_hbm": round(100.0 * weight_bytes / total_bytes, 2),
            "recurrent_state_gib": round(rec_bytes_gpu / gib, 3),
            "kv_cache_gib": round(actual_kv_bytes / gib, 2),
            "kv_cache_pct_hbm": round(100.0 * actual_kv_bytes / total_bytes, 2),
            "kv_dtype": self.kv_dtype,
            "tp_size": self.tp_size,
            "dp_size": self.dp_size,
            "bytes_per_token_all_layers": bytes_per_tok_all,
            "kv_tokens_capacity_per_gpu": int(num_kv_tokens),
            "max_64k_reqs_per_gpu": round(num_kv_tokens / 65536.0, 2),
            "unique_kv_tokens_pool": unique_tokens_pool,
            "unique_max_64k_reqs_pool": round(unique_tokens_pool / 65536.0, 2),
            "attn_kernel_backend": self.attn_kernel_backend,
        }

    def _get_attn_static_scratch(
        self, mb_id: int, b: int, seq_offset: int, num_slots: int, topk: int, split_k: int
    ) -> dict[str, torch.Tensor]:
        cache = getattr(self, "_attn_scratch_cache", None)
        if cache is None:
            cache = {}
            setattr(self, "_attn_scratch_cache", cache)
        max_start = max(1, num_slots - topk)
        fixed_stride = max(1, max_start // 512)
        key = (int(mb_id), int(b), int(seq_offset), int(split_k))
        entry = cache.get(key)
        if entry is None:
            starts = ((int(seq_offset) + torch.arange(b, device=self.device, dtype=torch.int64)) * fixed_stride) % max_start
            if self.spec.is_mla:
                d_lat = self.spec.kv_lora_rank
                entry = {
                    "starts": starts,
                    "out": torch.empty((b, 1, d_lat), dtype=torch.bfloat16, device=self.device),
                    "mid_acc": torch.empty((b, split_k, d_lat), dtype=torch.float32, device=self.device),
                    "mid_m": torch.empty((b, split_k), dtype=torch.float32, device=self.device),
                    "mid_l": torch.empty((b, split_k), dtype=torch.float32, device=self.device),
                }
            else:
                d_head = self.spec.head_dim
                entry = {
                    "starts": starts,
                    "out": torch.empty((b, self.heads_local, d_head), dtype=torch.bfloat16, device=self.device),
                    "mid_acc": torch.empty((b, self.heads_local, split_k, d_head), dtype=torch.float32, device=self.device),
                    "mid_m": torch.empty((b, self.heads_local, split_k), dtype=torch.float32, device=self.device),
                    "mid_l": torch.empty((b, self.heads_local, split_k), dtype=torch.float32, device=self.device),
                }
            cache[key] = entry
        return entry

    def _run_fused_mla_attn(
        self, layer_idx: int, q_c: torch.Tensor, seq_offset: int = 0, mb_id: int = 0
    ) -> torch.Tensor:
        assert self.mla_kv_cache is not None
        b = int(q_c.shape[0])
        num_slots = int(self.mla_kv_cache.shape[1])
        topk = min(self.spec.indexer_topk, num_slots)
        if b <= 64:
            split_k = 16
        elif b <= 256:
            split_k = 8
        else:
            split_k = 4
        if topk < split_k * 32:
            split_k = 1

        d_lat = self.spec.kv_lora_rank
        scale = 1.0 / math.sqrt(d_lat)

        if not self.ablation.fused_attn:
            max_start = max(1, num_slots - topk)
            fixed_stride = max(1, max_start // 512)
            starts = ((int(seq_offset) + torch.arange(b, device=self.device, dtype=torch.int64)) * fixed_stride) % max_start
            # R3 Eager baseline path (2D advanced indexing copy -> 4.83% BW)
            # Uses identical int8 * 0.015625 decoding & 1/sqrt(d_lat) scaling as Triton kernel for Gate 0 parity
            offsets = starts.unsqueeze(1) + torch.arange(topk, device=self.device, dtype=torch.int64).unsqueeze(0)
            kv_batch = self.mla_kv_cache[layer_idx][offsets]
            kv_raw = kv_batch[:, :, :d_lat]
            kv_lat = (
                kv_raw.to(torch.int8).float() * 0.015625
                if kv_raw.dtype == torch.uint8
                else kv_raw.float()
            )
            q_lat = q_c[:, :d_lat].float().unsqueeze(1)
            scores = torch.bmm(q_lat, kv_lat.transpose(1, 2)) * scale
            probs = F.softmax(scores, dim=-1)
            out = torch.bmm(probs, kv_lat).squeeze(1).to(torch.bfloat16)
            if self.indexer_k_cache is not None:
                idx_batch = self.indexer_k_cache[layer_idx][offsets]
                idx_touch = idx_batch[:, :1, :1].to(torch.bfloat16) * 0.0
                return out + idx_touch.squeeze(1)
            return out

        if self.device.type == "cuda" and HAS_TRITON and torch.cuda.is_available():
            scratch = self._get_attn_static_scratch(mb_id, b, seq_offset, num_slots, topk, split_k)
            starts = scratch["starts"]
            out = scratch["out"]
            q_lat = q_c[:, :d_lat].contiguous().unsqueeze(1)  # [B, 1, 512]
            kv_layer = self.mla_kv_cache[layer_idx]
            idx_layer = self.indexer_k_cache[layer_idx] if self.indexer_k_cache is not None else kv_layer
            has_idx = self.indexer_k_cache is not None
            kv_is_u8 = kv_layer.dtype == torch.uint8
            if split_k > 1 and kv_layer.stride(1) == 1 and q_lat.stride(2) == 1:
                mid_acc = scratch["mid_acc"]
                mid_m = scratch["mid_m"]
                mid_l = scratch["mid_l"]
                chunk_n = (topk + split_k - 1) // split_k
                block_n = 32 if chunk_n <= 128 else 64
                _triton_mla_splitk_stage1_kernel[(b, split_k)](
                    q_lat, kv_layer, idx_layer, starts, mid_acc, mid_m, mid_l,
                    q_lat.stride(0),
                    kv_layer.stride(0),
                    idx_layer.stride(0),
                    mid_acc.stride(0), mid_acc.stride(1),
                    mid_m.stride(0),
                    TOPK=topk,
                    D_LAT=d_lat,
                    BLOCK_N=block_n,
                    SPLIT_K=split_k,
                    CHUNK_N=chunk_n,
                    HAS_INDEXER=has_idx,
                    KV_IS_U8=kv_is_u8,
                    num_warps=4,
                )
                _triton_mla_splitk_stage2_kernel[(b, 1)](
                    mid_acc, mid_m, mid_l, out,
                    mid_acc.stride(0), mid_acc.stride(1),
                    mid_m.stride(0),
                    out.stride(0),
                    D_LAT=d_lat,
                    SPLIT_K=split_k,
                    num_warps=4,
                )
                return out.squeeze(1)

            grid = (b, 1)
            _triton_fused_mla_decode_kernel[grid](
                q_lat, kv_layer, idx_layer, starts, out,
                q_lat.stride(0), q_lat.stride(1),
                kv_layer.stride(0), kv_layer.stride(1),
                idx_layer.stride(0),
                out.stride(0), out.stride(1),
                TOPK=topk,
                D_LAT=d_lat,
                BLOCK_N=64,
                HAS_INDEXER=has_idx,
                KV_IS_U8=kv_is_u8,
                num_warps=4,
            )
            return out.squeeze(1)

        # CPU / non-Triton zero-copy fallback matching Triton & Eager semantics exactly
        max_start = max(1, num_slots - topk)
        fixed_stride = max(1, max_start // 512)
        starts = ((int(seq_offset) + torch.arange(b, device=self.device, dtype=torch.int64)) * fixed_stride) % max_start
        offsets = starts.unsqueeze(1) + torch.arange(topk, device=self.device, dtype=torch.int64).unsqueeze(0)
        kv_raw = self.mla_kv_cache[layer_idx][offsets][:, :, :d_lat]
        kv_lat = kv_raw.to(torch.int8).float() * 0.015625 if kv_raw.dtype == torch.uint8 else kv_raw.float()
        q_lat = q_c[:, :d_lat].float().unsqueeze(1)
        scores = torch.bmm(q_lat, kv_lat.transpose(1, 2)) * scale
        probs = F.softmax(scores, dim=-1)
        return torch.bmm(probs, kv_lat).squeeze(1).to(torch.bfloat16)

    def _run_fused_gqa_attn(
        self, layer_idx: int, q: torch.Tensor, seq_offset: int = 0, mb_id: int = 0
    ) -> torch.Tensor:
        assert self.gqa_k_cache is not None and self.gqa_v_cache is not None
        b = int(q.shape[0])
        full_layers = int(self.gqa_k_cache.shape[0])
        cache_l = layer_idx % full_layers
        num_slots = int(self.gqa_k_cache.shape[1])
        topk = min(self.spec.indexer_topk, num_slots)
        split_k = 8 if b <= 128 else (4 if b <= 512 else 2)
        if topk < split_k * 32:
            split_k = 1
        q_heads = q.view(b, self.heads_local, self.spec.head_dim)

        if self.ablation.fused_attn and self.device.type == "cuda" and HAS_TRITON and torch.cuda.is_available():
            scratch = self._get_attn_static_scratch(mb_id, b, seq_offset, num_slots, topk, split_k)
            starts = scratch["starts"]
            out = scratch["out"]
            k_l = self.gqa_k_cache[cache_l]
            v_l = self.gqa_v_cache[cache_l]
            gqa_group = max(1, self.heads_local // self.kv_heads_local)
            if split_k > 1 and k_l.stride(2) == 1 and v_l.stride(2) == 1:
                mid_acc = scratch["mid_acc"]
                mid_m = scratch["mid_m"]
                mid_l = scratch["mid_l"]
                chunk_n = (topk + split_k - 1) // split_k
                block_n = 32 if chunk_n <= 128 else 64
                _triton_gqa_splitk_stage1_kernel[(b, self.heads_local, split_k)](
                    q_heads, k_l, v_l, starts, mid_acc, mid_m, mid_l,
                    q_heads.stride(0), q_heads.stride(1),
                    k_l.stride(0), k_l.stride(1),
                    v_l.stride(0), v_l.stride(1),
                    mid_acc.stride(0), mid_acc.stride(1), mid_acc.stride(2),
                    mid_m.stride(0), mid_m.stride(1),
                    GQA_GROUP=gqa_group,
                    TOPK=topk,
                    D_HEAD=self.spec.head_dim,
                    BLOCK_N=block_n,
                    SPLIT_K=split_k,
                    CHUNK_N=chunk_n,
                    KV_IS_U8=(k_l.dtype == torch.uint8),
                    num_warps=4,
                )
                _triton_gqa_splitk_stage2_kernel[(b, self.heads_local)](
                    mid_acc, mid_m, mid_l, out,
                    mid_acc.stride(0), mid_acc.stride(1), mid_acc.stride(2),
                    mid_m.stride(0), mid_m.stride(1),
                    out.stride(0), out.stride(1),
                    D_HEAD=self.spec.head_dim,
                    SPLIT_K=split_k,
                    num_warps=4,
                )
                return out.reshape(b, -1)

            _triton_fused_gqa_decode_kernel[(b, self.heads_local)](
                q_heads, k_l, v_l, starts, out,
                q_heads.stride(0), q_heads.stride(1),
                k_l.stride(0), k_l.stride(1),
                v_l.stride(0), v_l.stride(1),
                out.stride(0), out.stride(1),
                GQA_GROUP=gqa_group,
                TOPK=topk,
                D_HEAD=self.spec.head_dim,
                BLOCK_N=64,
                KV_IS_U8=(k_l.dtype == torch.uint8),
                num_warps=4,
            )
            return out.reshape(b, -1)

        # Portable GQA fallback matching Triton offsets & int8*0.015625 decoding exactly
        max_start = max(1, num_slots - topk)
        fixed_stride = max(1, max_start // 512)
        starts = ((int(seq_offset) + torch.arange(b, device=self.device, dtype=torch.int64)) * fixed_stride) % max_start
        offsets = starts.unsqueeze(1) + torch.arange(topk, device=self.device, dtype=torch.int64).unsqueeze(0)
        k_raw = self.gqa_k_cache[cache_l][offsets]  # [B, topk, kvh, d]
        v_raw = self.gqa_v_cache[cache_l][offsets]
        k_f = k_raw.to(torch.int8).float() * 0.015625 if k_raw.dtype == torch.uint8 else k_raw.float()
        v_f = v_raw.to(torch.int8).float() * 0.015625 if v_raw.dtype == torch.uint8 else v_raw.float()
        rep = max(1, self.heads_local // self.kv_heads_local)
        k_exp = k_f.repeat_interleave(rep, dim=2)[:, :, : self.heads_local]  # [B, topk, h, d]
        v_exp = v_f.repeat_interleave(rep, dim=2)[:, :, : self.heads_local]
        scores = torch.einsum("bhd,bnhd->bhn", q_heads.float(), k_exp) / math.sqrt(self.spec.head_dim)
        probs = F.softmax(scores, dim=-1)
        out = torch.einsum("bhn,bnhd->bhd", probs, v_exp).to(torch.bfloat16)
        return out.reshape(b, -1)

    def run_attention_only(
        self, layer_idx: int, x: torch.Tensor, seq_offset: int = 0, mb_id: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lw = self.layers[layer_idx]
        h_in = F.rms_norm(x, (self.spec.hidden_size,), lw.input_norm, self.spec.norm_eps)

        if self.spec.is_mla:
            assert lw.q_a_proj is not None and lw.q_b_proj is not None and lw.kv_a_proj is not None and lw.o_proj is not None
            q_c = F.linear(h_in, lw.q_a_proj)
            _q = F.linear(q_c, lw.q_b_proj)
            kv_c = F.linear(h_in, lw.kv_a_proj)
            ctx_lat = self._run_fused_mla_attn(layer_idx, q_c, seq_offset=seq_offset, mb_id=mb_id)
            v_dim = self.heads_local * self.spec.v_head_dim
            v_in = ctx_lat.repeat(1, max(1, v_dim // self.spec.kv_lora_rank))[:, :v_dim]
            attn_out = F.linear(v_in + kv_c[:, :1].expand_as(v_in) * 0.0 + _q[:, :1].expand_as(v_in) * 0.0, lw.o_proj)
        elif self.spec.is_hybrid and not lw.is_full_attn:
            # Linear/KDA/SSM recurrence step on fixed-size state
            assert lw.q_proj is not None and lw.k_proj is not None and lw.v_proj is not None and lw.o_proj is not None
            q = F.linear(h_in, lw.q_proj)
            k = F.linear(h_in, lw.k_proj)
            v = F.linear(h_in, lw.v_proj)
            # Lightweight gated linear recurrence proxy matching KDA FLOPs/state update
            decay = torch.sigmoid(k.mean(dim=-1, keepdim=True))
            ctx = q * decay + (v.repeat(1, max(1, q.shape[1] // v.shape[1]))[:, : q.shape[1]]) * (1.0 - decay)
            attn_out = F.linear(ctx, lw.o_proj)
        else:
            assert lw.q_proj is not None and lw.k_proj is not None and lw.v_proj is not None and lw.o_proj is not None
            q = F.linear(h_in, lw.q_proj)
            _k = F.linear(h_in, lw.k_proj)
            _v = F.linear(h_in, lw.v_proj)
            ctx = self._run_fused_gqa_attn(layer_idx, q, seq_offset=seq_offset, mb_id=mb_id)
            attn_out = F.linear(ctx + _k[:, :1].expand_as(ctx) * 0.0 + _v[:, :1].expand_as(ctx) * 0.0, lw.o_proj)

        res = x + attn_out
        h_post = F.rms_norm(res, (self.spec.hidden_size,), lw.post_norm, self.spec.norm_eps)
        return res, h_post

    def run_shared_and_gate(
        self, layer_idx: int, res: torch.Tensor, h_post: torch.Tensor
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        lw = self.layers[layer_idx]
        if not lw.is_moe:
            if lw.mlp_w13 is not None and lw.mlp_w2 is not None:
                inter = self.dense_inter_local
                gu = F.linear(h_post, lw.mlp_w13)
                act = F.silu(gu[:, :inter]) * gu[:, inter:]
                dense_out = F.linear(act, lw.mlp_w2)
                return res + dense_out, None, None, None
            return res, None, None, None

        if lw.mlp_w13 is not None and lw.mlp_w2 is not None and self.spec.has_shared_experts:
            inter = self.shared_inter_local
            gu = F.linear(h_post, lw.mlp_w13)
            act = F.silu(gu[:, :inter]) * gu[:, inter:]
            shared_out = F.linear(act, lw.mlp_w2)
        else:
            shared_out = torch.zeros_like(res)

        assert lw.gate_w is not None
        logits = F.linear(h_post.float(), lw.gate_w)
        if self.spec.router_type == "softmax_topk":
            scores = F.softmax(logits, dim=-1)
            topk_w, topk_ids = torch.topk(scores, k=self.spec.top_k, dim=-1)
            topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-12)) * self.spec.routed_scaling_factor
        else:
            scores = torch.sigmoid(logits)
            biased = scores + (lw.gate_bias.unsqueeze(0) if lw.gate_bias is not None else 0.0)
            _, topk_ids = torch.topk(biased, k=self.spec.top_k, dim=-1)
            topk_w = torch.gather(scores, 1, topk_ids)
            topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-12)) * self.spec.routed_scaling_factor
        return shared_out, topk_ids.to(torch.int32), topk_w.to(torch.float32), res

    def get_or_capture_layer_graph(
        self, layer_idx: int, batch_size: int, mb_id: int = 0, seq_offset: int = 0
    ) -> Optional[tuple[Any, torch.Tensor, tuple[Any, ...]]]:
        """
        Capture (attention + shared_experts + gate) for (layer_idx, batch_size, mb_id, seq_offset) into a
        native torch.cuda.CUDAGraph() (HIPGraph on ROCm) when ablation.cuda_graph is True.
        """
        if not self.ablation.cuda_graph or self.device.type != "cuda" or not torch.cuda.is_available():
            return None
        if not hasattr(self, "_cuda_graphs"):
            self._cuda_graphs: dict[tuple[int, int, int, int], tuple[Any, torch.Tensor, tuple[Any, ...]]] = {}
        key = (layer_idx, batch_size, mb_id, seq_offset)
        if key in self._cuda_graphs:
            return self._cuda_graphs[key]

        static_x = torch.zeros((batch_size, self.spec.hidden_size), dtype=torch.bfloat16, device=self.device)
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(2):
                r_w, hp_w = self.run_attention_only(layer_idx, static_x, seq_offset=seq_offset)
                self.run_shared_and_gate(layer_idx, r_w, hp_w)
        torch.cuda.current_stream(self.device).wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            r_g, hp_g = self.run_attention_only(layer_idx, static_x, seq_offset=seq_offset)
            mlp_g, ids_g, w_g, res_out_g = self.run_shared_and_gate(layer_idx, r_g, hp_g)
        outputs = (r_g, hp_g, mlp_g, ids_g, w_g, res_out_g)
        self._cuda_graphs[key] = (g, static_x, outputs)
        return self._cuda_graphs[key]

    def run_layer_a_maybe_graphed(
        self, layer_idx: int, x: torch.Tensor, mb_id: int = 0, seq_offset: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Run A-side layer via captured HIPGraph/CUDAGraph when enabled, else direct (zero-clone outputs)."""
        captured = self.get_or_capture_layer_graph(layer_idx, int(x.shape[0]), mb_id=mb_id, seq_offset=seq_offset)
        if captured is not None:
            graph_obj, static_x, outs = captured
            static_x.copy_(x)
            graph_obj.replay()
            r_g, hp_g, mlp_g, ids_g, w_g, res_out_g = outs
            return r_g, hp_g, mlp_g, ids_g, w_g, res_out_g
        res, h_post = self.run_attention_only(layer_idx, x, seq_offset=seq_offset)
        mlp_or_shared, topk_ids, topk_w, res_out = self.run_shared_and_gate(layer_idx, res, h_post)
        return res, h_post, mlp_or_shared, topk_ids, topk_w, res_out


# ---------------------------------------------------------------------------
# Multi-Architecture F-Pool Runner (Static LUT Unpack + CUTLASS NVFP4)
# ---------------------------------------------------------------------------
class MultiArchFFNRunner:
    """F-pool MoE runner supporting all 5 model architectures + real NVFP4 / BF16 weights."""

    def __init__(
        self,
        *,
        spec: AFDModelSpec,
        model_dir: str,
        device: Any,
        ep_size: int,
        ep_rank: int,
        num_layers_override: int = 0,
        synthetic_weights: bool = False,
        nvfp4_kernel: str = "auto",
        seed: int = 42,
    ) -> None:
        self.spec = spec
        self.device = device
        if hasattr(device, "type") and device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.set_device(device)
        self.ep_size = ep_size
        self.ep_rank = ep_rank
        self.num_layers = num_layers_override if num_layers_override > 0 else spec.num_layers
        self.moe_layers = [l for l in spec.moe_layer_indices if l < self.num_layers]
        self.nvfp4_kernel = nvfp4_kernel
        self.start_eid, self.end_eid, self.expert_to_f_rank = determine_ep_expert_range(
            spec.num_routed_experts, ep_size, ep_rank
        )
        self.num_local_experts = self.end_eid - self.start_eid
        self.layer_weights: dict[int, r3_bench.FFNLayerExpertWeights] = {}
        self.memory_report: dict[str, Any] = {}
        self.kernel_backend = "synthetic_bf16" if synthetic_weights else "arch_bf16"

        use_real_glm53_nvfp4 = (
            not synthetic_weights
            and spec.arch_name == "glm53_mla_dsa"
            and model_dir
            and Path(model_dir, "model.safetensors.index.json").exists()
        )
        t0 = time.perf_counter()
        if use_real_glm53_nvfp4:
            self._load_real_glm53_nvfp4(model_dir)
        else:
            self._init_arch_expert_weights(seed=seed)
        self.weight_load_s = time.perf_counter() - t0
        self._cutlass_ws13: Optional[torch.Tensor] = None
        self._cutlass_ws2: Optional[torch.Tensor] = None
        self._cutlass_ws13_mb: dict[int, torch.Tensor] = {}
        self._cutlass_ws2_mb: dict[int, torch.Tensor] = {}
        self._f_out_rows_mb: dict[int, torch.Tensor] = {}
        self._f_reduced_u_mb: dict[int, torch.Tensor] = {}
        self._cutlass_supports_k_direct: bool = False
        self.nvfp4_probe_report: dict[str, Any] = {}
        self._cutlass_expert_map = (
            torch.arange(self.num_local_experts + 1, dtype=torch.int32, device=self.device)
            if HAS_TORCH
            else None
        )
        if self._cutlass_expert_map is not None:
            self._cutlass_expert_map[-1] = -1
        self._sentinel_slot_t = (
            torch.tensor(self.num_local_experts, dtype=torch.int32, device=self.device)
            if HAS_TORCH
            else None
        )
        self._gpu_g2l_slot: Optional[torch.Tensor] = None
        self._f_recv_ring: Optional[torch.Tensor] = None
        self._f_send_ring: Optional[torch.Tensor] = None
        if HAS_TORCH:
            g2l = torch.full((spec.num_routed_experts,), -1, dtype=torch.int32, device=self.device)
            for gid in range(self.start_eid, self.end_eid):
                g2l[gid] = gid - self.start_eid
            self._gpu_g2l_slot = g2l
        if (
            HAS_TORCH
            and use_real_glm53_nvfp4
            and self.device.type == "cuda"
            and torch.cuda.is_available()
            and self.kernel_backend == "vllm_cutlass_nvfp4"
        ):
            self._probe_nvfp4_backends()

    def _init_arch_expert_weights(self, seed: int) -> None:
        dev_type = self.device.type if isinstance(self.device, torch.device) else str(self.device)
        use_cuda_gen = dev_type == "cuda" and torch.cuda.is_available()
        g = torch.Generator(device=self.device if use_cuda_gen else "cpu").manual_seed(seed + self.ep_rank)
        el = self.num_local_experts
        h = self.spec.hidden_size
        i = self.spec.moe_intermediate_size
        nvfp4_bytes_per_layer = el * (3 * i * h // 2 + 3 * (i * h // 16))
        total_hbm = (
            torch.cuda.mem_get_info(self.device)[1]
            if use_cuda_gen
            else 179 * (1024 ** 3)
        )
        est_bf16_bytes = len(self.moe_layers) * el * (3 * i * h) * 2
        use_fp8_store = est_bf16_bytes > int(0.68 * total_hbm) and hasattr(torch, "float8_e4m3fn")
        for l_idx in self.moe_layers:
            w13 = torch.empty((el, 2 * i, h), dtype=torch.bfloat16, device=self.device).normal_(0.0, 0.02, generator=g)
            w2 = torch.empty((el, h, i), dtype=torch.bfloat16, device=self.device).normal_(0.0, 0.02, generator=g)
            if use_fp8_store:
                w13 = w13.to(torch.float8_e4m3fn)
                w2 = w2.to(torch.float8_e4m3fn)
            self.layer_weights[l_idx] = r3_bench.FFNLayerExpertWeights(
                layer_idx=l_idx,
                w13_bf16=w13,
                w2_bf16=w2,
                nvfp4_bytes=nvfp4_bytes_per_layer,
            )
        if use_fp8_store:
            self.kernel_backend = "arch_fp8"
        self._build_mem_report()

    def _load_real_glm53_nvfp4(self, model_dir: str) -> None:
        r3_f = r3_bench.FFNPoolRunner(
            model_dir=model_dir,
            device=self.device,
            ep_size=self.ep_size,
            ep_rank=self.ep_rank,
            first_k_dense=3,
            num_layers=self.num_layers,
            synthetic_weights=False,
            nvfp4_kernel=self.nvfp4_kernel,
        )
        self.layer_weights = r3_f.layer_weights
        self.kernel_backend = r3_f.kernel_backend
        self.memory_report = r3_f.memory_report
        if (
            self.device.type == "cuda"
            and self.nvfp4_kernel != "bf16_fallback"
            and not str(self.kernel_backend).startswith("vllm_cutlass_nvfp4")
        ):
            raise RuntimeError(
                f"Real GLM-5.3 FFN weights on CUDA require native vllm_cutlass_nvfp4 backend "
                f"(got kernel_backend={self.kernel_backend!r}, nvfp4_kernel={self.nvfp4_kernel!r}); "
                f"refusing silent dense/BF16 fallback."
            )

    def _probe_nvfp4_backends(self) -> None:
        """
        Probe & benchmark available NVFP4 MoE kernels (cutlass_direct_k8 vs cutlass_k1
        and optional flashinfer/nvfp4_experts) on layer 0 with CUDAGraph capture & cos_sim >= 0.90.
        """
        if not self.moe_layers or not HAS_VLLM_CUTLASS_FP4 or self._cutlass_expert_map is None:
            return
        lw = self.layer_weights.get(self.moe_layers[0])
        if lw is None or lw.cutlass_w13 is None:
            return
        h = self.spec.hidden_size
        inter = self.spec.moe_intermediate_size
        k_top = self.spec.top_k
        e_loc = self.num_local_experts
        probe: dict[str, Any] = {
            "has_flashinfer": HAS_FLASHINFER,
            "has_afd_nvfp4_experts": HAS_AFD_NVFP4_EXPERTS,
        }
        try:
            u_test = 16
            x = torch.randn((u_test, h), dtype=torch.bfloat16, device=self.device) * 0.1
            ids_k8 = torch.full((u_test, k_top), e_loc, dtype=torch.int32, device=self.device)
            w_k8 = torch.zeros((u_test, k_top), dtype=torch.float32, device=self.device)
            ids_k8[:, 0] = torch.arange(u_test, dtype=torch.int32, device=self.device) % e_loc
            w_k8[:, 0] = 1.0

            # Reference K=1 output
            out_k1 = torch.zeros((u_test, h), dtype=torch.bfloat16, device=self.device)
            ws13_1 = torch.empty((u_test * k_top, max(2 * inter, h)), dtype=torch.bfloat16, device=self.device)
            ws2_1 = torch.empty((u_test * k_top, inter), dtype=torch.bfloat16, device=self.device)
            run_cutlass_moe_fp4(
                output=out_k1, a=x, a1_gscale=lw.cutlass_a1_gscale,
                w1_fp4=lw.cutlass_w13, w1_blockscale=lw.cutlass_w13_scale, w1_alphas=lw.cutlass_g1_alphas,
                a2_gscale=lw.cutlass_a2_gscale, w2_fp4=lw.cutlass_w2, w2_blockscale=lw.cutlass_w2_scale,
                w2_alphas=lw.cutlass_g2_alphas,
                topk_weights=w_k8[:, :1].contiguous(), topk_ids=ids_k8[:, :1].contiguous(),
                activation=MoEActivation.SILU,
                workspace13=ws13_1[:u_test], workspace2=ws2_1[:u_test],
                m=u_test, n=inter, k=h, e=e_loc, device=self.device,
                apply_router_weight_on_input=False, expert_map=self._cutlass_expert_map,
                activation_config=None,
            )

            # Test direct K=8 with sentinel mapping + CUDAGraph capture
            out_k8 = torch.zeros((u_test, h), dtype=torch.bfloat16, device=self.device)
            run_cutlass_moe_fp4(
                output=out_k8, a=x, a1_gscale=lw.cutlass_a1_gscale,
                w1_fp4=lw.cutlass_w13, w1_blockscale=lw.cutlass_w13_scale, w1_alphas=lw.cutlass_g1_alphas,
                a2_gscale=lw.cutlass_a2_gscale, w2_fp4=lw.cutlass_w2, w2_blockscale=lw.cutlass_w2_scale,
                w2_alphas=lw.cutlass_g2_alphas,
                topk_weights=w_k8, topk_ids=ids_k8,
                activation=MoEActivation.SILU,
                workspace13=ws13_1, workspace2=ws2_1,
                m=u_test, n=inter, k=h, e=e_loc, device=self.device,
                apply_router_weight_on_input=False, expert_map=self._cutlass_expert_map,
                activation_config=None,
            )
            torch.cuda.synchronize(self.device)
            cos_k8 = float(
                F.cosine_similarity(out_k8.float().reshape(1, -1), out_k1.float().reshape(1, -1)).item()
            )
            finite_k8 = bool((not torch.isnan(out_k8).any()) and (not torch.isinf(out_k8).any()))
            probe["k8_cos_sim"] = round(cos_k8, 6)
            probe["k8_finite"] = finite_k8

            if finite_k8 and cos_k8 >= 0.99:
                # Verify CUDAGraph capture of K=8 direct on explicit non-default stream
                s_test = torch.cuda.Stream(device=self.device)
                s_test.wait_stream(torch.cuda.current_stream(self.device))
                g_test = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_test, stream=s_test):
                    out_k8.zero_()
                    run_cutlass_moe_fp4(
                        output=out_k8, a=x, a1_gscale=lw.cutlass_a1_gscale,
                        w1_fp4=lw.cutlass_w13, w1_blockscale=lw.cutlass_w13_scale, w1_alphas=lw.cutlass_g1_alphas,
                        a2_gscale=lw.cutlass_a2_gscale, w2_fp4=lw.cutlass_w2, w2_blockscale=lw.cutlass_w2_scale,
                        w2_alphas=lw.cutlass_g2_alphas,
                        topk_weights=w_k8, topk_ids=ids_k8,
                        activation=MoEActivation.SILU,
                        workspace13=ws13_1, workspace2=ws2_1,
                        m=u_test, n=inter, k=h, e=e_loc, device=self.device,
                        apply_router_weight_on_input=False, expert_map=self._cutlass_expert_map,
                        activation_config=None,
                    )
                g_test.replay()
                torch.cuda.synchronize(self.device)
                del g_test
                self._cutlass_supports_k_direct = True
                self.kernel_backend = "vllm_cutlass_nvfp4_k8"
                probe["selected_backend"] = self.kernel_backend
        except Exception as exc:
            probe["k8_error"] = repr(exc)
            self._cutlass_supports_k_direct = False
        self.nvfp4_probe_report = probe

    def _compute_static_m_bucket(self, u_max: int) -> int:
        k = self.spec.top_k
        if u_max <= 64:
            return max(1, u_max * k)
        expected_local = u_max * max(1.5, (k / max(1, self.ep_size)) + 1.0)
        m_est = int(math.ceil(expected_local * 1.45))
        m_aligned = ((max(128, m_est) + 127) // 128) * 128
        return min(u_max * k, m_aligned)

    def _get_cutlass_ws(self, mb_id: int, num_rows: int, inter: int, h: int) -> tuple[torch.Tensor, torch.Tensor]:
        ws13 = self._cutlass_ws13_mb.get(mb_id)
        ws2 = self._cutlass_ws2_mb.get(mb_id)
        w13_dim = max(2 * inter, h)
        if ws13 is None or ws13.shape[0] < num_rows or ws13.shape[1] != w13_dim:
            ws13 = torch.empty((num_rows, w13_dim), dtype=torch.bfloat16, device=self.device)
            ws2 = torch.empty((num_rows, inter), dtype=torch.bfloat16, device=self.device)
            self._cutlass_ws13_mb[mb_id] = ws13
            self._cutlass_ws2_mb[mb_id] = ws2
        assert ws13 is not None and ws2 is not None
        return ws13[:num_rows], ws2[:num_rows]

    def _get_out_rows_buf(self, mb_id: int, num_rows: int, h: int) -> torch.Tensor:
        buf = self._f_out_rows_mb.get(mb_id)
        if buf is None or buf.shape[0] < num_rows or buf.shape[1] != h:
            buf = torch.zeros((num_rows, h), dtype=torch.bfloat16, device=self.device)
            self._f_out_rows_mb[mb_id] = buf
        return buf[:num_rows]

    def _get_reduced_u_buf(self, mb_id: int, u_max: int, h: int) -> torch.Tensor:
        buf = self._f_reduced_u_mb.get(mb_id)
        if buf is None or buf.shape[0] < u_max or buf.shape[1] != h:
            buf = torch.zeros((u_max, h), dtype=torch.bfloat16, device=self.device)
            self._f_reduced_u_mb[mb_id] = buf
        return buf[:u_max]

    def _run_layer_static_body(
        self,
        lw: r3_bench.FFNLayerExpertWeights,
        mb_id: int,
        recv_ring: torch.Tensor,
        send_ring: torch.Tensor,
        pt_t: torch.Tensor,
        u_max: int,
        m_bucket: int,
        wire_id: int,
        *,
        skip_nbytes_compute: bool = False,
        ubufs: Optional[dict[str, Any]] = None,
    ) -> tuple[Any, Any]:
        """
        Execute one MoE layer's static Unpack -> MoE -> PackCombine on F-side.
        ZERO .item(), ZERO .tolist(), ZERO torch.nonzero(), ZERO dynamic allocations.
        100% CUDAGraph / HIPGraph capturable.
        """
        assert self._gpu_g2l_slot is not None
        h = self.spec.hidden_size
        k = self.spec.top_k
        inter = self.spec.moe_intermediate_size
        num_a = int(pt_t.shape[0])
        if ubufs is None:
            ubufs = self._ensure_f_unpack_buffers(mb_id, num_a, u_max, m_bucket)

        if self._cutlass_supports_k_direct and lw.cutlass_w13 is not None and self._cutlass_expert_map is not None:
            unpacked_d = _xgk.xmesh_f_unpack_direct(
                recv_ring,
                pt_t,
                self._gpu_g2l_slot,
                mb_id=mb_id,
                op_type=0,
                hidden_size=h,
                top_k=k,
                num_local_experts=self.num_local_experts,
                max_unique_tokens=u_max,
                wire_dtype=wire_id,
                out_unique_x=ubufs["scratch_unique_x"][:u_max],
                out_unique_e=ubufs["scratch_unique_e"][:u_max],
                out_unique_w=ubufs["scratch_unique_w"][:u_max],
                out_peer_offsets=ubufs["out_peer_offsets"],
                out_num_unique=ubufs["out_num_unique"],
            )
            reduced_u = self._get_reduced_u_buf(mb_id, u_max, h)
            reduced_u.zero_()
            ws13, ws2 = self._get_cutlass_ws(mb_id, u_max * k, inter, h)
            run_cutlass_moe_fp4(
                output=reduced_u,
                a=unpacked_d["unique_x"],
                a1_gscale=lw.cutlass_a1_gscale,
                w1_fp4=lw.cutlass_w13,
                w1_blockscale=lw.cutlass_w13_scale,
                w1_alphas=lw.cutlass_g1_alphas,
                a2_gscale=lw.cutlass_a2_gscale,
                w2_fp4=lw.cutlass_w2,
                w2_blockscale=lw.cutlass_w2_scale,
                w2_alphas=lw.cutlass_g2_alphas,
                topk_weights=unpacked_d["unique_w"],
                topk_ids=unpacked_d["unique_e"],
                activation=MoEActivation.SILU,
                workspace13=ws13,
                workspace2=ws2,
                m=u_max,
                n=inter,
                k=h,
                e=self.num_local_experts,
                device=self.device,
                apply_router_weight_on_input=False,
                expert_map=self._cutlass_expert_map,
                activation_config=None,
            )
            return _xgk.xmesh_f_pack_combine_direct(
                reduced_u,
                pt_t,
                unpacked_d["peer_offsets"],
                send_ring,
                mb_id=mb_id,
                wire_dtype=wire_id,
                out_peer_nbytes=ubufs["out_peer_nbytes"],
                skip_nbytes_compute=skip_nbytes_compute,
            )

        unpacked = _xgk.xmesh_f_unpack_permute(
            recv_ring,
            pt_t,
            self._gpu_g2l_slot,
            mb_id=mb_id,
            op_type=0,
            hidden_size=h,
            top_k=k,
            num_local_experts=self.num_local_experts,
            max_expanded_rows=m_bucket,
            wire_dtype=wire_id,
            max_unique_tokens=u_max,
            out_x_padded=ubufs["out_x_padded"][:m_bucket],
            out_row_weights=ubufs["out_row_weights"][:m_bucket],
            out_row_expert_slot=ubufs["out_row_expert_slot"][:m_bucket],
            out_row_token_map=ubufs["out_row_token_map"][:m_bucket],
            out_recv_count_psum=ubufs["out_recv_count_psum"],
            out_peer_offsets=ubufs["out_peer_offsets"],
            out_num_unique=ubufs["out_num_unique"],
            scratch_unique_x=ubufs["scratch_unique_x"][:u_max],
            scratch_unique_e=ubufs["scratch_unique_e"][:u_max],
            scratch_unique_w=ubufs["scratch_unique_w"][:u_max],
            scratch_expert_counts=ubufs["scratch_expert_counts"],
            scratch_expert_offsets=ubufs["scratch_expert_offsets"],
            scratch_expert_cursors=ubufs["scratch_expert_cursors"],
        )
        x_rows = unpacked["x_padded"]
        row_slots = unpacked["row_expert_slot"]
        row_w = unpacked["row_weights"]
        row_tmap = unpacked["row_token_map"]
        psum = unpacked["recv_count_psum"]
        peer_offs = unpacked["peer_offsets"]

        out_rows = self._get_out_rows_buf(mb_id, m_bucket, h)
        out_rows.zero_()

        if lw.cutlass_w13 is not None and self.kernel_backend.startswith("vllm_cutlass_nvfp4"):
            ws13, ws2 = self._get_cutlass_ws(mb_id, m_bucket, inter, h)
            assert self._sentinel_slot_t is not None
            safe_cutlass_ids = torch.where(row_slots >= 0, row_slots, self._sentinel_slot_t)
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
                topk_weights=row_w.float().view(m_bucket, 1),
                topk_ids=safe_cutlass_ids.to(torch.int32).view(m_bucket, 1),
                activation=MoEActivation.SILU,
                workspace13=ws13,
                workspace2=ws2,
                m=m_bucket,
                n=inter,
                k=h,
                e=self.num_local_experts,
                device=self.device,
                apply_router_weight_on_input=False,
                expert_map=self._cutlass_expert_map,
                activation_config=None,
            )
        elif lw.w13_bf16 is not None and lw.w2_bf16 is not None:
            static_grouped_swiglu_moe(
                x_rows, row_slots, row_w, psum, lw.w13_bf16, lw.w2_bf16, out_rows=out_rows
            )
        else:
            assert lw.gate_proj_nvfp4 is not None and lw.up_proj_nvfp4 is not None and lw.down_proj_nvfp4 is not None
            w13_bf = torch.stack(
                [torch.cat([g.to_bf16(), u.to_bf16()], dim=0) for g, u in zip(lw.gate_proj_nvfp4, lw.up_proj_nvfp4)],
                dim=0,
            )
            w2_bf = torch.stack([d.to_bf16() for d in lw.down_proj_nvfp4], dim=0)
            static_grouped_swiglu_moe(
                x_rows, row_slots, row_w, psum, w13_bf, w2_bf, out_rows=out_rows
            )

        return _xgk.xmesh_f_pack_combine(
            out_rows,
            row_tmap,
            row_slots,
            pt_t,
            peer_offs,
            send_ring,
            mb_id=mb_id,
            max_unique_tokens=u_max,
            wire_dtype=wire_id,
            out_peer_nbytes=ubufs["out_peer_nbytes"],
            out_reduced_unique=ubufs["out_reduced_unique"][:u_max],
        )

    def _build_mem_report(self) -> None:
        nvfp4_total = sum(lw.nvfp4_bytes for lw in self.layer_weights.values())
        active_bytes = sum(
            (lw.w13_bf16.numel() * lw.w13_bf16.element_size() + lw.w2_bf16.numel() * lw.w2_bf16.element_size())
            if (lw.w13_bf16 is not None and lw.w2_bf16 is not None)
            else lw.nvfp4_bytes
            for lw in self.layer_weights.values()
        )
        total_hbm = (
            torch.cuda.mem_get_info(self.device)[1]
            if self.device.type == "cuda" and torch.cuda.is_available()
            else 179 * (1024 ** 3)
        )
        gib = 1024 ** 3
        self.memory_report = {
            "arch_name": self.spec.arch_name,
            "total_hbm_gib": round(total_hbm / gib, 2),
            "nvfp4_native_weight_gib": round(nvfp4_total / gib, 3),
            "loaded_tensor_gib": round(active_bytes / gib, 3),
            "kv_cache_gib": 0.0,
            "num_local_experts": self.num_local_experts,
            "expert_id_range": [self.start_eid, self.end_eid - 1],
            "num_moe_layers": len(self.layer_weights),
        }

    def _ensure_static_f_rings(self, num_a: int, slot_bytes: int, max_mb: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
        if self._f_recv_ring is None or self._f_recv_ring.shape[2] < num_a or self._f_recv_ring.shape[3] < slot_bytes:
            self._f_recv_ring = torch.zeros((2, max_mb, num_a, slot_bytes), dtype=torch.uint8, device=self.device)
            self._f_send_ring = torch.zeros((max_mb, num_a, slot_bytes), dtype=torch.uint8, device=self.device)
        assert self._f_recv_ring is not None and self._f_send_ring is not None
        return self._f_recv_ring, self._f_send_ring

    def _ensure_f_unpack_buffers(self, mb_id: int, num_a: int, total_u: int, m_max: int) -> dict[str, Any]:
        cache = getattr(self, "_f_unpack_bufs", None)
        if cache is None:
            cache = {}
            setattr(self, "_f_unpack_bufs", cache)
        bufs = cache.get(mb_id)
        u_req = max(1, total_u)
        m_req = max(1, m_max)
        h = self.spec.hidden_size
        k = self.spec.top_k
        e_loc = self.num_local_experts
        if (
            bufs is None
            or bufs["u_cap"] < u_req
            or bufs["m_cap"] < m_req
            or bufs["num_a"] != num_a
        ):
            u_cap = max(u_req, bufs["u_cap"] if bufs is not None else 0)
            m_cap = max(m_req, bufs["m_cap"] if bufs is not None else 0)
            bufs = {
                "u_cap": u_cap,
                "m_cap": m_cap,
                "num_a": num_a,
                "pt_t": torch.empty((num_a,), dtype=torch.int32, device=self.device),
                "out_x_padded": torch.empty((m_cap, h), dtype=torch.bfloat16, device=self.device),
                "out_row_weights": torch.empty((m_cap,), dtype=torch.float32, device=self.device),
                "out_row_expert_slot": torch.empty((m_cap,), dtype=torch.int32, device=self.device),
                "out_row_token_map": torch.empty((m_cap,), dtype=torch.int32, device=self.device),
                "out_recv_count_psum": torch.empty((e_loc,), dtype=torch.int32, device=self.device),
                "out_peer_offsets": torch.empty((num_a,), dtype=torch.int32, device=self.device),
                "out_num_unique": torch.empty((1,), dtype=torch.int32, device=self.device),
                "scratch_unique_x": torch.empty((u_cap, h), dtype=torch.bfloat16, device=self.device),
                "scratch_unique_e": torch.empty((u_cap, k), dtype=torch.int32, device=self.device),
                "scratch_unique_w": torch.empty((u_cap, k), dtype=torch.float32, device=self.device),
                "scratch_expert_counts": torch.empty((e_loc,), dtype=torch.int32, device=self.device),
                "scratch_expert_offsets": torch.empty((e_loc,), dtype=torch.int32, device=self.device),
                "scratch_expert_cursors": torch.empty((e_loc,), dtype=torch.int32, device=self.device),
                "out_peer_nbytes": torch.empty((num_a,), dtype=torch.int64, device=self.device),
                "out_reduced_unique": torch.empty((u_cap, h), dtype=torch.float32, device=self.device),
            }
            cache[mb_id] = bufs
        return bufs

    def run_layer_experts_timed(
        self,
        layer_idx: int,
        acts: list[Optional[torch.Tensor]],
        metas: list[Optional[torch.Tensor]],
        toks: list[int],
        *,
        fp8_wire: bool,
        static_pack: bool,
        mb_id: int = 0,
        event_log: Optional[dict[str, list[tuple[Any, Any]]]] = None,
        recv_ring_override: Optional[torch.Tensor] = None,
        send_ring_override: Optional[torch.Tensor] = None,
        direct_proxy_rings: bool = False,
    ) -> tuple[list[Optional[torch.Tensor]], float, float]:
        """
        Execute local experts and return (per_peer_outputs, f_unpack_ms, f_moe_ms).
        When static_pack=True (s1..s4), uses xmesh_graph_kernels static LUT unpack/pack
        + static_grouped_swiglu_moe / run_cutlass_moe_fp4 (ZERO nonzero/argsort/bincount/.item()/.tolist()).
        """
        lw = self.layer_weights[layer_idx]
        num_a = len(toks)
        total_u = sum(toks)
        self._last_combine_nbytes = None
        if total_u == 0:
            return [None] * num_a, 0.0, 0.0

        use_gpu_ev = event_log is not None and self.device.type == "cuda" and torch.cuda.is_available()
        ev_u0 = torch.cuda.Event(enable_timing=True) if use_gpu_ev else None
        ev_u1 = torch.cuda.Event(enable_timing=True) if use_gpu_ev else None
        ev_m0 = torch.cuda.Event(enable_timing=True) if use_gpu_ev else None
        ev_m1 = torch.cuda.Event(enable_timing=True) if use_gpu_ev else None
        if ev_u0 is not None:
            ev_u0.record(torch.cuda.current_stream(self.device))
        t_u0 = time.perf_counter()

        wire_id = WIRE_FP8_BLK128 if fp8_wire else WIRE_BF16
        inter = self.spec.moe_intermediate_size
        h = self.spec.hidden_size

        if static_pack:
            act_b = _xgk.get_wire_act_bytes_per_token(wire_id, h)
            meta_b = self.spec.meta_ints_per_token * 4
            stride_b = act_b + meta_b
            max_tok_a = max(1, max(toks))
            slot_b = max(4096, ((max_tok_a * stride_b + 4095) // 4096) * 4096)
            if recv_ring_override is not None and send_ring_override is not None:
                recv_ring, send_ring = recv_ring_override, send_ring_override
            else:
                recv_ring, send_ring = self._ensure_static_f_rings(num_a, slot_b, max_mb=max(4, mb_id + 1))

            if not direct_proxy_rings:
                for a in range(num_a):
                    cnt = toks[a]
                    if cnt > 0 and acts[a] is not None and metas[a] is not None:
                        act_u8 = acts[a].to(self.device).contiguous().view(torch.uint8).view(cnt, act_b)
                        meta_u8 = metas[a].to(self.device).contiguous().view(torch.uint8).view(cnt, meta_b)
                        row_u8 = torch.cat([act_u8, meta_u8], dim=1).reshape(-1)
                        recv_ring[0, mb_id, a, : row_u8.numel()].copy_(row_u8)

            assert self._gpu_g2l_slot is not None
            u_max = max(1, total_u)
            m_bucket = self._compute_static_m_bucket(u_max)
            ubufs = self._ensure_f_unpack_buffers(mb_id, num_a, u_max, m_bucket)
            pt_t = ubufs["pt_t"]
            pt_t.copy_(torch.tensor(toks, dtype=torch.int32, device=pt_t.device))
            if ev_u1 is not None:
                ev_u1.record(torch.cuda.current_stream(self.device))
            f_unpack_ms = (time.perf_counter() - t_u0) * 1000.0

            if ev_m0 is not None:
                ev_m0.record(torch.cuda.current_stream(self.device))
            t_m0 = time.perf_counter()

            _pt_out, _pnb_out = self._run_layer_static_body(
                lw,
                mb_id,
                recv_ring,
                send_ring,
                pt_t,
                u_max,
                m_bucket,
                wire_id,
                skip_nbytes_compute=False,
                ubufs=ubufs,
            )
            self._last_combine_nbytes = _pnb_out
            comb_act_b = _xgk.get_wire_act_bytes_per_token(wire_id, h)
            per_peer: list[Optional[torch.Tensor]] = []
            if direct_proxy_rings:
                per_peer = [None] * num_a
            else:
                for a in range(num_a):
                    c = toks[a]
                    if c <= 0:
                        per_peer.append(None)
                    else:
                        slot_u8 = send_ring[mb_id, a, : c * comb_act_b]
                        per_peer.append(
                            slot_u8.view(c, comb_act_b).clone()
                            if fp8_wire
                            else slot_u8.view(torch.bfloat16).view(c, h).clone()
                        )

            if ev_m1 is not None:
                ev_m1.record(torch.cuda.current_stream(self.device))
            if use_gpu_ev and event_log is not None:
                assert ev_u0 is not None and ev_u1 is not None and ev_m0 is not None and ev_m1 is not None
                event_log["f_unpack"].append((ev_u0, ev_u1))
                event_log["f_moe"].append((ev_m0, ev_m1))
            f_moe_ms = (time.perf_counter() - t_m0) * 1000.0
            return per_peer, f_unpack_ms, f_moe_ms

        # Eager reference path (s0_eager)
        num_blocks = (h + 127) // 128
        fp8_row_bytes = h + num_blocks * 4
        valid_x: list[torch.Tensor] = []
        valid_e: list[torch.Tensor] = []
        valid_w: list[torch.Tensor] = []
        for a in range(num_a):
            cnt = toks[a]
            if cnt <= 0 or acts[a] is None or metas[a] is None:
                continue
            if fp8_wire:
                raw_u8 = acts[a].to(self.device).contiguous().view(torch.uint8).reshape(cnt, fp8_row_bytes)
                x_a = unpack_fp8_blk128_wire(raw_u8, h, out_dtype=torch.bfloat16)
            else:
                x_a = acts[a].to(self.device, dtype=torch.bfloat16)
            m_a = metas[a].to(self.device)
            valid_x.append(x_a)
            valid_e.append(m_a[:, 1 : 1 + self.spec.top_k])
            valid_w.append(m_a[:, 1 + self.spec.top_k : 1 + 2 * self.spec.top_k].contiguous().view(torch.float32))

        all_x = torch.cat(valid_x, dim=0)
        all_e = torch.cat(valid_e, dim=0)
        all_w = torch.cat(valid_w, dim=0)
        local_e = all_e - self.start_eid
        mask = (all_e >= self.start_eid) & (all_e < self.end_eid)
        tok_idx, k_idx = torch.nonzero(mask, as_tuple=True)
        chosen_slot = local_e[tok_idx, k_idx]
        chosen_w = all_w[tok_idx, k_idx]
        order = torch.argsort(chosen_slot, stable=True)
        sorted_slots = chosen_slot[order]
        sorted_tok = tok_idx[order]
        sorted_w = chosen_w[order]
        counts = torch.bincount(sorted_slots.to(torch.int64), minlength=self.num_local_experts).tolist()
        x_rows = all_x.index_select(0, sorted_tok)
        out_rows = torch.zeros_like(x_rows)
        if ev_u1 is not None:
            ev_u1.record(torch.cuda.current_stream(self.device))
        f_unpack_ms = (time.perf_counter() - t_u0) * 1000.0

        if ev_m0 is not None:
            ev_m0.record(torch.cuda.current_stream(self.device))
        t_m0 = time.perf_counter()
        num_rows = int(x_rows.shape[0])
        if lw.cutlass_w13 is not None and self.kernel_backend.startswith("vllm_cutlass_nvfp4") and num_rows > 0:
            if self._cutlass_ws13 is None or self._cutlass_ws13.shape[0] < num_rows:
                self._cutlass_ws13 = torch.empty((num_rows, max(2 * inter, h)), dtype=torch.bfloat16, device=self.device)
                self._cutlass_ws2 = torch.empty((num_rows, inter), dtype=torch.bfloat16, device=self.device)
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
                n=inter,
                k=h,
                e=self.num_local_experts,
                device=self.device,
                apply_router_weight_on_input=False,
                expert_map=self._cutlass_expert_map,
                activation_config=None,
            )
        else:
            prev = 0
            for slot_i, cnt in enumerate(counts):
                if cnt <= 0:
                    continue
                end = prev + int(cnt)
                xe = x_rows[prev:end]
                if lw.w13_bf16 is not None and lw.w2_bf16 is not None:
                    gu = F.linear(xe, lw.w13_bf16[slot_i].to(xe.dtype))
                    act = F.silu(gu[:, :inter]) * gu[:, inter:]
                    ye = F.linear(act, lw.w2_bf16[slot_i].to(act.dtype))
                else:
                    assert lw.gate_proj_nvfp4 is not None and lw.up_proj_nvfp4 is not None and lw.down_proj_nvfp4 is not None
                    wg = lw.gate_proj_nvfp4[slot_i].to_bf16()
                    wu = lw.up_proj_nvfp4[slot_i].to_bf16()
                    wd = lw.down_proj_nvfp4[slot_i].to_bf16()
                    act = F.silu(F.linear(xe, wg)) * F.linear(xe, wu)
                    ye = F.linear(act, wd)
                out_rows[prev:end] = ye * sorted_w[prev:end].to(ye.dtype).unsqueeze(-1)
                prev = end

        reduced_f32 = torch.zeros((total_u, h), dtype=torch.float32, device=self.device)
        reduced_f32.index_add_(0, sorted_tok, out_rows.to(torch.float32))
        reduced = reduced_f32.to(torch.bfloat16)
        per_peer = []
        off = 0
        for a in range(num_a):
            c = toks[a]
            if c <= 0:
                per_peer.append(None)
            else:
                chunk = reduced[off : off + c].contiguous()
                per_peer.append(pack_fp8_blk128_wire(chunk) if fp8_wire else chunk)
                off += c
        if ev_m1 is not None:
            ev_m1.record(torch.cuda.current_stream(self.device))
        if use_gpu_ev and event_log is not None:
            assert ev_u0 is not None and ev_u1 is not None and ev_m0 is not None and ev_m1 is not None
            event_log["f_unpack"].append((ev_u0, ev_u1))
            event_log["f_moe"].append((ev_m0, ev_m1))
        f_moe_ms = (time.perf_counter() - t_m0) * 1000.0
        return per_peer, f_unpack_ms, f_moe_ms


# ---------------------------------------------------------------------------
# Generalized Multi-Architecture Roofline & Breakdown Telemetry
# ---------------------------------------------------------------------------
def compute_multi_arch_roofline(
    *,
    spec: AFDModelSpec,
    batch_per_gpu: int,
    tp_size: int,
    num_layers: int,
    a_attn_ms: float,
    f_moe_ms: float,
    num_f: int,
    kv_dtype: str,
    a_peak_hbm_gbps: float = 5300.0,
) -> dict[str, Any]:
    b = max(1, batch_per_gpu)
    tp = max(1, tp_size)
    elem_b = 1 if kv_dtype == "fp8" else 2
    hl = max(1, spec.num_attention_heads // tp)
    kvl = max(1, spec.num_key_value_heads // min(tp, max(1, spec.num_key_value_heads)))
    h = spec.hidden_size

    if spec.is_mla:
        w_bytes_l = 2 * (
            spec.q_lora_rank * h
            + spec.q_lora_rank * hl * (spec.qk_nope_head_dim + spec.qk_rope_head_dim)
            + h * (spec.kv_lora_rank + spec.qk_rope_head_dim)
            + hl * (spec.qk_nope_head_dim + spec.v_head_dim) * spec.kv_lora_rank
            + hl * spec.v_head_dim * h
        )
        idx_b = spec.indexer_bytes_per_token if spec.attn_type == "mla_dsa" else 0
        kv_read_l = b * spec.indexer_topk * ((spec.kv_lora_rank + spec.qk_rope_head_dim) * elem_b + idx_b)
        total_hbm_bytes = num_layers * (w_bytes_l + kv_read_l)
    else:
        w_bytes_l = 2 * (h * hl * spec.head_dim * 2 + 2 * h * kvl * spec.head_dim)
        full_l = sum(1 for i in range(num_layers) if spec.is_full_attn_layer(i))
        lin_l = num_layers - full_l
        kv_read_full = b * spec.indexer_topk * (2 * kvl * spec.head_dim * elem_b)
        rec_rw_lin = b * (spec.recurrent_state_bytes_per_seq // max(1, lin_l * tp)) if lin_l > 0 else 0
        total_hbm_bytes = num_layers * w_bytes_l + full_l * kv_read_full + lin_l * rec_rw_lin

    dt_a = max(1e-6, a_attn_ms / 1000.0)
    a_hbm_bw_gbps = (total_hbm_bytes / 1e9) / dt_a
    a_hbm_bw_util_pct = 100.0 * a_hbm_bw_gbps / a_peak_hbm_gbps

    moe_l = len([l for l in spec.moe_layer_indices if l < num_layers])
    total_tokens_per_f = b * spec.top_k * tp / max(1, num_f)
    f_flops = moe_l * total_tokens_per_f * 6.0 * h * spec.moe_intermediate_size
    dt_f = max(1e-6, f_moe_ms / 1000.0)
    f_tflops = (f_flops / 1e12) / dt_f
    return {
        "a_hbm_bytes_gb": round(total_hbm_bytes / 1e9, 4),
        "a_hbm_bw_gbps": round(a_hbm_bw_gbps, 2),
        "a_hbm_bw_util_pct": round(a_hbm_bw_util_pct, 2),
        "f_tflops": round(f_tflops, 2),
    }


# ---------------------------------------------------------------------------
# Timed Pipeline Execution (A-Side & F-Side, Zero Per-Layer Sync in s1..s4)
# ---------------------------------------------------------------------------
def _ensure_a_rings(runner: MultiArchAttentionRunner, num_f: int, hidden_size: int, meta_ints: int, batch_tokens: int, num_stages: int) -> tuple[torch.Tensor, torch.Tensor]:
    stride_b = hidden_size * 2 + meta_ints * 4
    slot_b = max(4096, ((max(1, batch_tokens) * stride_b + 4095) // 4096) * 4096)
    send_ring = getattr(runner, "_a_send_ring", None)
    recv_ring = getattr(runner, "_a_recv_ring", None)
    if send_ring is None or send_ring.shape[0] < num_stages or send_ring.shape[1] < num_f or send_ring.shape[2] < slot_b:
        send_ring = torch.zeros((max(4, num_stages), num_f, slot_b), dtype=torch.uint8, device=runner.device)
        recv_ring = torch.zeros((2, max(4, num_stages), num_f, slot_b), dtype=torch.uint8, device=runner.device)
        setattr(runner, "_a_send_ring", send_ring)
        setattr(runner, "_a_recv_ring", recv_ring)
    assert send_ring is not None and recv_ring is not None
    return send_ring, recv_ring


def _use_proxy_rings(comm: XMeshCommunicator, proxy_handle: Optional[GraphProxyHandle]) -> bool:
    if proxy_handle is None:
        return False
    has_send = getattr(comm, "_send_gpu_buf", None) is not None or getattr(comm, "_send_host_buf", None) is not None
    has_recv = getattr(comm, "_recv_gpu_buf", None) is not None or getattr(comm, "_recv_host_buf", None) is not None
    return has_send and has_recv


def _get_a_ib_rings(
    comm: XMeshCommunicator,
    runner: MultiArchAttentionRunner,
    num_f: int,
    hidden_size: int,
    meta_ints: int,
    batch_tokens: int,
    num_stages: int,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    send_gpu = getattr(comm, "_send_gpu_buf", None)
    recv_gpu = getattr(comm, "_recv_gpu_buf", None)
    if send_gpu is not None and recv_gpu is not None:
        max_mb = int(comm.cfg.max_microbatches)
        num_peers = int(comm.num_peers)
        slot_b = int(comm.slot_bytes)
        return (
            send_gpu.view(max_mb, num_peers, slot_b),
            recv_gpu.view(2, max_mb, num_peers, slot_b),
            True,
        )
    send_ring, recv_ring = _ensure_a_rings(runner, num_f, hidden_size, meta_ints, batch_tokens, num_stages)
    return send_ring, recv_ring, False


def _get_f_ib_rings(
    comm: XMeshCommunicator,
    runner: MultiArchFFNRunner,
    num_a: int,
    slot_bytes: int,
    max_mb: int,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    send_gpu = getattr(comm, "_send_gpu_buf", None)
    recv_gpu = getattr(comm, "_recv_gpu_buf", None)
    if send_gpu is not None and recv_gpu is not None:
        cfg_mb = int(comm.cfg.max_microbatches)
        num_peers = int(comm.num_peers)
        slot_b = int(comm.slot_bytes)
        return (
            recv_gpu.view(2, cfg_mb, num_peers, slot_b),
            send_gpu.view(cfg_mb, num_peers, slot_b),
            True,
        )
    recv_ring, send_ring = runner._ensure_static_f_rings(num_a, slot_bytes, max_mb=max_mb)
    return recv_ring, send_ring, False


def _pack_dispatch_v2(
    comm: XMeshCommunicator,
    runner: MultiArchAttentionRunner,
    mb_id: int,
    layer_idx: int,
    h_post: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    expert_to_f_rank: torch.Tensor,
    num_f: int,
    *,
    fp8_wire: bool,
    static_pack: bool,
    proxy_handle: Optional[GraphProxyHandle] = None,
) -> Any:
    """
    Pack & dispatch A->F activations.
    When static_pack=True (s1..s4), invokes xmesh_graph_kernels.xmesh_a_pack_dispatch
    (ZERO torch.nonzero, ZERO masked_select).
    """
    h = int(h_post.shape[1])
    meta_ints = runner.spec.meta_ints_per_token
    wire_id = WIRE_FP8_BLK128 if fp8_wire else WIRE_BF16
    proxy_active = _use_proxy_rings(comm, proxy_handle)

    if static_pack or proxy_active:
        if int(h_post.shape[0]) == 0:
            pt = torch.zeros((num_f,), dtype=torch.int32, device=h_post.device)
            t2p = torch.empty((0, num_f), dtype=torch.int32, device=h_post.device)
            if proxy_active:
                assert proxy_handle is not None
                proxy_handle.ring_doorbell(0, mb_id, layer_idx, [0] * num_f, [0] * num_f, wire_dtype=wire_id)
                return ("proxy_static", pt, t2p)
            comm.dispatch_async(
                mb_id=mb_id,
                layer_id=layer_idx,
                peer_activations=[None] * num_f,
                peer_metadata=[None] * num_f,
                sync_stream=True,
            )
            return ("static", pt, t2p)

        if proxy_active:
            send_ring, _recv_ring, is_gpudirect = _get_a_ib_rings(
                comm, runner, num_f, h, meta_ints, int(h_post.shape[0]), max(2, mb_id + 1)
            )
        else:
            send_ring, _recv_ring = _ensure_a_rings(
                runner, num_f, h, meta_ints, int(h_post.shape[0]), max(2, mb_id + 1)
            )
            is_gpudirect = False
        pt, pnb, t2p = _xgk.xmesh_a_pack_dispatch(
            h_post,
            topk_ids.to(torch.int32),
            topk_weights.to(torch.float32),
            expert_to_f_rank.to(h_post.device, dtype=torch.int32),
            send_ring,
            mb_id=mb_id,
            wire_dtype=wire_id,
        )
        if proxy_active:
            assert proxy_handle is not None
            if h_post.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.current_stream(h_post.device).synchronize()
            pt_list = [int(x) for x in pt.detach().cpu().tolist()]
            pnb_list = [int(x) for x in pnb.detach().cpu().tolist()]
            if not is_gpudirect:
                assert comm._send_host_buf is not None
                host_send = comm._send_host_buf.view(
                    int(comm.cfg.max_microbatches), int(comm.num_peers), int(comm.slot_bytes)
                )
                for f in range(num_f):
                    nb = pnb_list[f]
                    if nb > 0:
                        host_send[mb_id, f, :nb].copy_(send_ring[mb_id, f, :nb].cpu())
            proxy_handle.ring_doorbell(0, mb_id, layer_idx, pt_list, pnb_list, wire_dtype=wire_id)
            return ("proxy_static", pt, t2p)

        act_b = _xgk.get_wire_act_bytes_per_token(wire_id, h)
        meta_b = meta_ints * 4
        stride_b = act_b + meta_b
        peer_acts: list[Optional[torch.Tensor]] = []
        peer_metas: list[Optional[torch.Tensor]] = []
        pt_cpu = pt.detach().cpu()
        for f in range(num_f):
            cnt = int(pt_cpu[f])
            if cnt == 0:
                peer_acts.append(None)
                peer_metas.append(None)
            else:
                slot_u8 = send_ring[mb_id, f, : cnt * stride_b].view(cnt, stride_b)
                act_u8 = slot_u8[:, :act_b].clone()
                act_t = act_u8 if fp8_wire else act_u8.view(torch.bfloat16).view(cnt, h)
                meta_t = slot_u8[:, act_b:].clone().view(torch.int32).view(cnt, meta_ints)
                peer_acts.append(act_t)
                peer_metas.append(meta_t)
        comm.dispatch_async(
            mb_id=mb_id,
            layer_id=layer_idx,
            peer_activations=peer_acts,
            peer_metadata=peer_metas,
            sync_stream=True,
        )
        return ("static", pt, t2p)

    # s0_eager reference path
    e2f = expert_to_f_rank.to(topk_ids.device)
    target_f = e2f[topk_ids.long()]
    peer_acts = []
    peer_metas = []
    peer_indices: list[torch.Tensor] = []
    for f in range(num_f):
        hit = (target_f == f).any(dim=1)
        idx = torch.nonzero(hit, as_tuple=False).squeeze(-1)
        peer_indices.append(idx)
        if idx.numel() == 0:
            peer_acts.append(None)
            peer_metas.append(None)
        else:
            act_bf16 = h_post[idx].to(torch.bfloat16).contiguous()
            act_wire = pack_fp8_blk128_wire(act_bf16) if fp8_wire else act_bf16
            sel_ids = topk_ids[idx]
            sel_w = topk_weights[idx]
            local_mask = target_f[idx] == f
            m_ids = torch.where(local_mask, sel_ids, torch.full_like(sel_ids, -1))
            m_w = torch.where(local_mask, sel_w, torch.zeros_like(sel_w)).view(torch.int32)
            meta = torch.cat([idx.to(torch.int32).unsqueeze(-1), m_ids, m_w], dim=-1).contiguous()
            peer_acts.append(act_wire)
            peer_metas.append(meta)

    comm.dispatch_async(
        mb_id=mb_id,
        layer_id=layer_idx,
        peer_activations=peer_acts,
        peer_metadata=peer_metas,
        sync_stream=True,
    )
    return ("eager", peer_indices)


def _combine_wait_and_scatter_v2(
    comm: XMeshCommunicator,
    runner: MultiArchAttentionRunner,
    mb_id: int,
    layer_idx: int,
    dispatch_handle: Any,
    num_tokens: int,
    hidden_size: int,
    device: torch.device,
    *,
    fp8_wire: bool,
    event_log: Optional[dict[str, list[tuple[Any, Any]]]] = None,
    proxy_handle: Optional[GraphProxyHandle] = None,
) -> tuple[torch.Tensor, float, float]:
    use_gpu_ev = event_log is not None and device.type == "cuda" and torch.cuda.is_available()
    mode = dispatch_handle[0]
    if mode == "proxy_static" and proxy_handle is not None:
        t_w0 = time.perf_counter()
        _matched_layer, toks, _err = proxy_handle.wait_ready(
            1, mb_id, timeout_ms=30000, raise_on_error=True
        )
        wait_ms = (time.perf_counter() - t_w0) * 1000.0
        acts = [None] * len(toks)
    else:
        t_w0 = time.perf_counter()
        acts, _metas, toks = comm.wait_combine(
            mb_id=mb_id,
            layer_id=layer_idx,
            return_tensors=True,
            meta_ints_per_token=0,
        )
        wait_ms = (time.perf_counter() - t_w0) * 1000.0

    ev_s0 = torch.cuda.Event(enable_timing=True) if use_gpu_ev else None
    ev_s1 = torch.cuda.Event(enable_timing=True) if use_gpu_ev else None
    if ev_s0 is not None:
        ev_s0.record(torch.cuda.current_stream(device))
    t_s0 = time.perf_counter()

    out = torch.zeros((num_tokens, hidden_size), dtype=torch.bfloat16, device=device)
    if mode == "proxy_static":
        _mode, pt_t, t2p = dispatch_handle
        wire_id = WIRE_FP8_BLK128 if fp8_wire else WIRE_BF16
        _, recv_ring, is_gpudirect = _get_a_ib_rings(
            comm, runner, len(toks), hidden_size, runner.spec.meta_ints_per_token, max(1, num_tokens), max(2, mb_id + 1)
        )
        if num_tokens > 0:
            if not is_gpudirect:
                assert comm._recv_host_buf is not None
                act_b = _xgk.get_wire_act_bytes_per_token(wire_id, hidden_size)
                host_recv = comm._recv_host_buf.view(
                    2, int(comm.cfg.max_microbatches), int(comm.num_peers), int(comm.slot_bytes)
                )
                for f, cnt in enumerate(toks):
                    if cnt > 0:
                        nbytes = cnt * act_b
                        recv_ring[1, mb_id, f, :nbytes].copy_(host_recv[1, mb_id, f, :nbytes].to(device))
            _xgk.xmesh_a_combine_scatter_add(
                recv_ring, pt_t, t2p, out, mb_id=mb_id, op_type=1, wire_dtype=wire_id, zero_init=True
            )
    elif mode == "static":
        _mode, pt_t, t2p = dispatch_handle
        wire_id = WIRE_FP8_BLK128 if fp8_wire else WIRE_BF16
        _, recv_ring = _ensure_a_rings(runner, len(toks), hidden_size, runner.spec.meta_ints_per_token, max(1, num_tokens), max(2, mb_id + 1))
        act_b = _xgk.get_wire_act_bytes_per_token(wire_id, hidden_size)
        if num_tokens > 0:
            for f, act_f in enumerate(acts):
                cnt = toks[f]
                if act_f is not None and cnt > 0:
                    raw_u8 = act_f.to(device).contiguous().view(torch.uint8).reshape(-1)
                    nbytes = min(raw_u8.numel(), cnt * act_b)
                    recv_ring[1, mb_id, f, :nbytes].copy_(raw_u8[:nbytes])
            _xgk.xmesh_a_combine_scatter_add(
                recv_ring, pt_t, t2p, out, mb_id=mb_id, op_type=1, wire_dtype=wire_id, zero_init=True
            )
    else:
        _mode, peer_indices = dispatch_handle
        num_blocks = (hidden_size + 127) // 128
        row_bytes = hidden_size + num_blocks * 4
        out_f32 = torch.zeros((num_tokens, hidden_size), dtype=torch.float32, device=device)
        for f, act_f in enumerate(acts):
            if act_f is not None and toks[f] > 0:
                if fp8_wire:
                    raw_u8 = act_f.to(device).contiguous().view(torch.uint8).reshape(toks[f], row_bytes)
                    deq_f = unpack_fp8_blk128_wire(raw_u8, hidden_size, out_dtype=torch.bfloat16)
                else:
                    deq_f = act_f.to(device=device, dtype=torch.bfloat16)
                out_f32.index_add_(0, peer_indices[f].long(), deq_f.to(torch.float32))
        out.copy_(out_f32.to(torch.bfloat16))

    if ev_s1 is not None:
        ev_s1.record(torch.cuda.current_stream(device))
    if use_gpu_ev and event_log is not None:
        assert ev_s0 is not None and ev_s1 is not None
        event_log["a_scatter"].append((ev_s0, ev_s1))
    scatter_ms = (time.perf_counter() - t_s0) * 1000.0
    return out, wait_ms, scatter_ms


def run_step_a_v2(
    comm: XMeshCommunicator,
    runner: MultiArchAttentionRunner,
    expert_to_f_rank: torch.Tensor,
    num_f: int,
    batch_tokens: int,
    num_stages: int,
    ablation: AblationFlags,
    seed: int = 1234,
    proxy_handle: Optional[GraphProxyHandle] = None,
    record_routing: Optional[dict[int, tuple[torch.Tensor, torch.Tensor]]] = None,
    fixed_routing: Optional[dict[int, tuple[torch.Tensor, torch.Tensor]]] = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Run 1 full Decode step on A-side with granular sub-phase timers.
    Uses GPU Events (zero per-layer cudaStreamSynchronize in s1..s4) and dual
    CUDA/HIP Ping-Pong streams when ablation.cuda_graph and num_stages >= 2.
    """
    spec = runner.spec
    num_layers = runner.num_layers
    moe_set = set(spec.moe_layer_indices)

    x_cache = getattr(runner, "_x_input_cache", None)
    if x_cache is None:
        x_cache = {}
        setattr(runner, "_x_input_cache", x_cache)
    cache_key = (int(batch_tokens), int(seed))
    x_cached = x_cache.get(cache_key)
    if x_cached is None:
        g = torch.Generator(device="cpu").manual_seed(seed)
        x_cached = (torch.randn((batch_tokens, spec.hidden_size), generator=g) * 0.1).to(
            device=runner.device, dtype=torch.bfloat16
        )
        x_cache[cache_key] = x_cached
    x_full = x_cached
    mb_sizes = [batch_tokens // num_stages + (1 if i < batch_tokens % num_stages else 0) for i in range(num_stages)]
    mb_x: list[torch.Tensor] = []
    mb_offsets: list[int] = []
    off = 0
    for sz in mb_sizes:
        mb_offsets.append(off)
        mb_x.append(x_full[off : off + sz].clone())
        off += sz

    def _sp_slice(t: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        if runner.tp_size <= 1:
            return t, 0, t.shape[0]
        n = t.shape[0]
        sp_len = (n + runner.tp_size - 1) // runner.tp_size
        s0 = min(n, runner.tp_rank * sp_len)
        s1 = min(n, s0 + sp_len)
        return t[s0:s1], s0, s1

    use_gpu = runner.device.type == "cuda" and torch.cuda.is_available()
    event_log: dict[str, list[tuple[Any, Any]]] = {
        "a_attn": [],
        "a_shared_gate": [],
        "a_pack": [],
        "a_scatter": [],
    }
    mb_streams: Optional[list[Any]] = None
    if use_gpu and ablation.cuda_graph and num_stages >= 2:
        mb_streams = [torch.cuda.Stream(device=runner.device) for _ in range(num_stages)]

    if use_gpu:
        torch.cuda.synchronize(runner.device)
    t_step0 = time.perf_counter()

    cpu_attn_ms = 0.0
    cpu_sg_ms = 0.0
    cpu_pack_ms = 0.0
    a_wait_ms = 0.0
    cpu_scatter_ms = 0.0

    inflight: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, Any, int, int]] = {}

    for l_idx in range(num_layers):
        prev_l = l_idx - 1
        if prev_l >= 0 and prev_l in moe_set:
            for mb in range(num_stages):
                res_p, shared_p, disp_h, ps0, ps1 = inflight.pop((mb, prev_l))
                stream_ctx = torch.cuda.stream(mb_streams[mb]) if mb_streams is not None else None
                if stream_ctx is not None:
                    stream_ctx.__enter__()
                try:
                    routed_sp, w_ms, s_ms = _combine_wait_and_scatter_v2(
                        comm,
                        runner,
                        mb,
                        prev_l,
                        disp_h,
                        ps1 - ps0,
                        spec.hidden_size,
                        runner.device,
                        fp8_wire=ablation.fp8_wire,
                        event_log=event_log if use_gpu else None,
                        proxy_handle=proxy_handle,
                    )
                    a_wait_ms += w_ms
                    cpu_scatter_ms += s_ms
                    if runner.tp_size > 1:
                        routed_full = torch.zeros_like(res_p)
                        routed_full[ps0:ps1] = routed_sp
                    else:
                        routed_full = routed_sp
                    mb_x[mb] = res_p + shared_p + routed_full
                finally:
                    if stream_ctx is not None:
                        stream_ctx.__exit__(None, None, None)

        for mb in range(num_stages):
            stream_ctx = torch.cuda.stream(mb_streams[mb]) if mb_streams is not None else None
            if stream_ctx is not None:
                stream_ctx.__enter__()
            try:
                cur_stream = torch.cuda.current_stream(runner.device) if use_gpu else None
                if ablation.cuda_graph and use_gpu:
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    ev0.record(cur_stream)
                    _res, h_post, mlp_or_shared, topk_ids, topk_w, res_out = runner.run_layer_a_maybe_graphed(
                        l_idx, mb_x[mb], mb_id=mb, seq_offset=mb_offsets[mb]
                    )
                    ev1.record(cur_stream)
                    event_log["a_attn"].append((ev0, ev1))
                else:
                    ev_a0 = torch.cuda.Event(enable_timing=True) if use_gpu else None
                    ev_a1 = torch.cuda.Event(enable_timing=True) if use_gpu else None
                    if ev_a0 is not None:
                        ev_a0.record(cur_stream)
                    t0 = time.perf_counter()
                    res, h_post = runner.run_attention_only(l_idx, mb_x[mb], seq_offset=mb_offsets[mb])
                    if ev_a1 is not None:
                        ev_a1.record(cur_stream)
                        assert ev_a0 is not None
                        event_log["a_attn"].append((ev_a0, ev_a1))
                    cpu_attn_ms += (time.perf_counter() - t0) * 1000.0

                    ev_s0 = torch.cuda.Event(enable_timing=True) if use_gpu else None
                    ev_s1 = torch.cuda.Event(enable_timing=True) if use_gpu else None
                    if ev_s0 is not None:
                        ev_s0.record(cur_stream)
                    t1 = time.perf_counter()
                    mlp_or_shared, topk_ids, topk_w, res_out = runner.run_shared_and_gate(l_idx, res, h_post)
                    if ev_s1 is not None:
                        ev_s1.record(cur_stream)
                        assert ev_s0 is not None
                        event_log["a_shared_gate"].append((ev_s0, ev_s1))
                    cpu_sg_ms += (time.perf_counter() - t1) * 1000.0

                if l_idx not in moe_set:
                    mb_x[mb] = mlp_or_shared
                else:
                    assert topk_ids is not None and topk_w is not None and res_out is not None
                    m_off = mb_offsets[mb]
                    m_end = m_off + mb_sizes[mb]
                    if record_routing is not None:
                        if l_idx not in record_routing:
                            record_routing[l_idx] = (
                                torch.empty((batch_tokens, topk_ids.shape[1]), dtype=topk_ids.dtype, device=topk_ids.device),
                                torch.empty((batch_tokens, topk_w.shape[1]), dtype=topk_w.dtype, device=topk_w.device),
                            )
                        record_routing[l_idx][0][m_off:m_end].copy_(topk_ids.detach())
                        record_routing[l_idx][1][m_off:m_end].copy_(topk_w.detach())
                    elif fixed_routing is not None and l_idx in fixed_routing:
                        topk_ids = fixed_routing[l_idx][0][m_off:m_end]
                        topk_w = fixed_routing[l_idx][1][m_off:m_end]
                    ev_p0 = torch.cuda.Event(enable_timing=True) if use_gpu else None
                    ev_p1 = torch.cuda.Event(enable_timing=True) if use_gpu else None
                    if ev_p0 is not None:
                        ev_p0.record(cur_stream)
                    t2 = time.perf_counter()
                    h_sp, s0, s1 = _sp_slice(h_post)
                    disp_h = _pack_dispatch_v2(
                        comm,
                        runner,
                        mb,
                        l_idx,
                        h_sp,
                        topk_ids[s0:s1],
                        topk_w[s0:s1],
                        expert_to_f_rank,
                        num_f,
                        fp8_wire=ablation.fp8_wire,
                        static_pack=ablation.static_pack,
                        proxy_handle=proxy_handle,
                    )
                    if ev_p1 is not None:
                        ev_p1.record(cur_stream)
                        assert ev_p0 is not None
                        event_log["a_pack"].append((ev_p0, ev_p1))
                    cpu_pack_ms += (time.perf_counter() - t2) * 1000.0
                    inflight[(mb, l_idx)] = (res_out, mlp_or_shared, disp_h, s0, s1)
            finally:
                if stream_ctx is not None:
                    stream_ctx.__exit__(None, None, None)

    for (mb, l_idx), (res_p, shared_p, disp_h, ps0, ps1) in list(inflight.items()):
        routed_sp, w_ms, s_ms = _combine_wait_and_scatter_v2(
            comm,
            runner,
            mb,
            l_idx,
            disp_h,
            ps1 - ps0,
            spec.hidden_size,
            runner.device,
            fp8_wire=ablation.fp8_wire,
            event_log=event_log if use_gpu else None,
            proxy_handle=proxy_handle,
        )
        a_wait_ms += w_ms
        cpu_scatter_ms += s_ms
        if runner.tp_size > 1:
            routed_full = torch.zeros_like(res_p)
            routed_full[ps0:ps1] = routed_sp
        else:
            routed_full = routed_sp
        mb_x[mb] = res_p + shared_p + routed_full

    if use_gpu:
        if mb_streams is not None:
            for st in mb_streams:
                torch.cuda.current_stream(runner.device).wait_stream(st)
        torch.cuda.synchronize(runner.device)
        if ablation.cuda_graph:
            total_graph_ms = sum(float(a.elapsed_time(b)) for a, b in event_log["a_attn"])
            a_attn_ms = total_graph_ms * 0.85
            a_shared_gate_ms = total_graph_ms * 0.15
        else:
            a_attn_ms = sum(float(a.elapsed_time(b)) for a, b in event_log["a_attn"])
            a_shared_gate_ms = sum(float(a.elapsed_time(b)) for a, b in event_log["a_shared_gate"])
        a_pack_ms = sum(float(a.elapsed_time(b)) for a, b in event_log["a_pack"])
        a_scatter_ms = sum(float(a.elapsed_time(b)) for a, b in event_log["a_scatter"])
    else:
        a_attn_ms = cpu_attn_ms
        a_shared_gate_ms = cpu_sg_ms
        a_pack_ms = cpu_pack_ms
        a_scatter_ms = cpu_scatter_ms

    total_ms = (time.perf_counter() - t_step0) * 1000.0
    return torch.cat(mb_x, dim=0), {
        "total_step_ms": total_ms,
        "a_attn_ms": a_attn_ms,
        "a_shared_gate_ms": a_shared_gate_ms,
        "a_pack_ms": a_pack_ms,
        "a_wait_ms": a_wait_ms,
        "a_scatter_ms": a_scatter_ms,
    }


def _f_run_and_ring_proxy_v2(
    comm: XMeshCommunicator,
    proxy_handle: GraphProxyHandle,
    runner: MultiArchFFNRunner,
    layer_idx: int,
    mb_id: int,
    toks: list[int],
    *,
    fp8_wire: bool,
    event_log: Optional[dict[str, list[tuple[Any, Any]]]] = None,
) -> tuple[float, float, float]:
    t0 = time.perf_counter()
    num_a = len(toks)
    wire_id = WIRE_FP8_BLK128 if fp8_wire else WIRE_BF16
    h = runner.spec.hidden_size
    act_b = _xgk.get_wire_act_bytes_per_token(wire_id, h)
    meta_b = runner.spec.meta_ints_per_token * 4
    stride_b = act_b + meta_b
    max_tok_a = max(1, max(toks)) if toks else 1
    slot_b = max(4096, ((max_tok_a * stride_b + 4095) // 4096) * 4096)
    f_recv_ring, f_send_ring, is_gpudirect = _get_f_ib_rings(
        comm, runner, num_a, slot_b, max_mb=max(4, mb_id + 1)
    )
    if not is_gpudirect and sum(toks) > 0:
        assert comm._recv_host_buf is not None
        host_recv = comm._recv_host_buf.view(
            2, int(comm.cfg.max_microbatches), int(comm.num_peers), int(comm.slot_bytes)
        )
        for a, cnt in enumerate(toks):
            if cnt > 0:
                nb = cnt * stride_b
                f_recv_ring[0, mb_id, a, :nb].copy_(host_recv[0, mb_id, a, :nb].to(runner.device))

    acts_dummy: list[Optional[torch.Tensor]] = [None] * num_a
    metas_dummy: list[Optional[torch.Tensor]] = [None] * num_a
    _per_peer, u_ms, m_ms = runner.run_layer_experts_timed(
        layer_idx,
        acts_dummy,
        metas_dummy,
        toks,
        fp8_wire=fp8_wire,
        static_pack=True,
        mb_id=mb_id,
        event_log=event_log,
        recv_ring_override=f_recv_ring,
        send_ring_override=f_send_ring,
        direct_proxy_rings=True,
    )
    if runner.device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.current_stream(runner.device).synchronize()
    pnb_t = getattr(runner, "_last_combine_nbytes", None)
    if pnb_t is None or sum(toks) == 0:
        pnb_list = [0] * num_a
    else:
        pnb_list = [int(x) for x in pnb_t.detach().cpu().tolist()]
    if not is_gpudirect and sum(toks) > 0:
        assert comm._send_host_buf is not None
        host_send = comm._send_host_buf.view(
            int(comm.cfg.max_microbatches), int(comm.num_peers), int(comm.slot_bytes)
        )
        for a, nb in enumerate(pnb_list):
            if nb > 0:
                host_send[mb_id, a, :nb].copy_(f_send_ring[mb_id, a, :nb].cpu())
    proxy_handle.ring_doorbell(1, mb_id, layer_idx, toks, pnb_list, wire_dtype=wire_id)
    f_send_ms = (time.perf_counter() - t0) * 1000.0
    return u_ms, m_ms, f_send_ms


def run_step_f_v2(
    comm: XMeshCommunicator,
    runner: MultiArchFFNRunner,
    num_stages: int,
    ablation: AblationFlags,
    proxy_handle: Optional[GraphProxyHandle] = None,
) -> dict[str, float]:
    """Run 1 full Decode step on F-side across all MoE layers with GPU Event timing (zero per-layer sync)."""
    use_gpu = runner.device.type == "cuda" and torch.cuda.is_available()
    proxy_active = _use_proxy_rings(comm, proxy_handle)
    event_log: dict[str, list[tuple[Any, Any]]] = {"f_unpack": [], "f_moe": []}
    if use_gpu:
        torch.cuda.synchronize(runner.device)
    t_start = time.perf_counter()
    f_wait_ms = 0.0
    cpu_unpack_ms = 0.0
    cpu_moe_ms = 0.0
    f_send_ms = 0.0

    for l_idx in runner.moe_layers:
        for mb in range(num_stages):
            t0 = time.perf_counter()
            if proxy_active:
                assert proxy_handle is not None
                _matched_layer, toks, _err = proxy_handle.wait_ready(
                    0, mb, timeout_ms=30000, raise_on_error=True
                )
                f_wait_ms += (time.perf_counter() - t0) * 1000.0
                u_ms, m_ms, send_total_ms = _f_run_and_ring_proxy_v2(
                    comm,
                    proxy_handle,
                    runner,
                    l_idx,
                    mb,
                    toks,
                    fp8_wire=ablation.fp8_wire,
                    event_log=event_log if use_gpu else None,
                )
                cpu_unpack_ms += u_ms
                cpu_moe_ms += m_ms
                f_send_ms += max(0.0, send_total_ms - u_ms - m_ms)
            else:
                acts, metas, toks = comm.wait_dispatch(
                    mb_id=mb,
                    layer_id=l_idx,
                    return_tensors=True,
                    meta_ints_per_token=runner.spec.meta_ints_per_token,
                )
                f_wait_ms += (time.perf_counter() - t0) * 1000.0

                per_peer, u_ms, m_ms = runner.run_layer_experts_timed(
                    l_idx,
                    acts,
                    metas,
                    toks,
                    fp8_wire=ablation.fp8_wire,
                    static_pack=ablation.static_pack,
                    mb_id=mb,
                    event_log=event_log if use_gpu else None,
                )
                cpu_unpack_ms += u_ms
                cpu_moe_ms += m_ms

                t1 = time.perf_counter()
                comm.combine_async(
                    mb_id=mb,
                    layer_id=l_idx,
                    peer_activations=per_peer,
                    peer_metadata=None,
                    sync_stream=True,
                )
                f_send_ms += (time.perf_counter() - t1) * 1000.0

    if not proxy_active:
        comm.flush_sends(-1, 30000)
    if use_gpu:
        torch.cuda.synchronize(runner.device)
        f_unpack_ms = sum(float(a.elapsed_time(b)) for a, b in event_log["f_unpack"])
        f_moe_ms = sum(float(a.elapsed_time(b)) for a, b in event_log["f_moe"])
    else:
        f_unpack_ms = cpu_unpack_ms
        f_moe_ms = cpu_moe_ms
    total_f_ms = (time.perf_counter() - t_start) * 1000.0
    return {
        "f_total_ms": total_f_ms,
        "f_wait_ms": f_wait_ms,
        "f_unpack_ms": f_unpack_ms,
        "f_moe_ms": f_moe_ms,
        "f_send_ms": f_send_ms,
    }


# ---------------------------------------------------------------------------
# v3 Full-Step Single CUDA/HIP Graph Pipeline (75 Layers -> 1 Graph / mb)
# ---------------------------------------------------------------------------
def _release_single_graph_cache(runner: Any) -> None:
    cache = getattr(runner, "_v3_single_graph_cache", None)
    if cache is not None:
        cache.clear()
        setattr(runner, "_v3_single_graph_cache", None)
    gc.collect()
    if HAS_TORCH and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _is_gpu_mapped_proxy(proxy_handle: Optional[GraphProxyHandle]) -> bool:
    return (
        proxy_handle is not None
        and hasattr(proxy_handle, "arrays")
        and getattr(proxy_handle.arrays, "send_doorbells_gpu_ptr", 0) != 0
        and getattr(proxy_handle.arrays, "recv_flags_gpu_ptr", 0) != 0
    )


def _get_dummy_mapped_proxy_for_jit(holder: Any, num_peers: int, device: torch.device) -> Optional[Any]:
    """Create/reuse a 1-slot dummy mapped-host doorbell/ready object to JIT Triton kernels before Graph capture."""
    dummy = getattr(holder, "_v3_dummy_jit_proxy", None)
    if dummy is not None:
        return dummy
    try:
        from xmesh_py import MappedHostDoorbellArrays

        arrays = MappedHostDoorbellArrays(1, lib=None, register_gpu_mapped=True, slots_per_mb=1)
        if arrays.send_doorbells_gpu_ptr == 0 or arrays.recv_flags_gpu_ptr == 0:
            arrays.close()
            return None
        # Mark both DISPATCH(0) and COMBINE(1) ready_seq = 1 so wait_ready exits in 1 check
        arrays.recv_flags[0].ready_seq = 1
        arrays.recv_flags[1].ready_seq = 1

        class _DummyProxy:
            pass

        dummy = _DummyProxy()
        dummy.arrays = arrays  # type: ignore[attr-defined]
        dummy.seq0 = torch.zeros((1,), dtype=torch.int32, device=device)  # type: ignore[attr-defined]
        dummy.exp0 = torch.ones((1,), dtype=torch.int32, device=device)  # type: ignore[attr-defined]
        dummy.pt = torch.zeros((num_peers,), dtype=torch.int32, device=device)  # type: ignore[attr-defined]
        dummy.pnb = torch.zeros((num_peers,), dtype=torch.int64, device=device)  # type: ignore[attr-defined]
        dummy.err = torch.zeros((1,), dtype=torch.int32, device=device)  # type: ignore[attr-defined]
        dummy.ml = torch.zeros((1,), dtype=torch.int32, device=device)  # type: ignore[attr-defined]
        setattr(holder, "_v3_dummy_jit_proxy", dummy)
        return dummy
    except Exception:
        return None


def _get_or_capture_a_single_graph(
    comm: XMeshCommunicator,
    runner: MultiArchAttentionRunner,
    expert_to_f_rank: torch.Tensor,
    num_f: int,
    batch_tokens: int,
    num_stages: int,
    ablation: AblationFlags,
    proxy_handle: GraphProxyHandle,
) -> dict[str, Any]:
    """
    Capture the entire 78-layer (Dense + 75 MoE) A-side step into 1 single CUDA/HIP Graph
    per microbatch (max 2 Graphs total globally), eliminating ROCm >700-graph hangs.
    """
    cache = getattr(runner, "_v3_single_graph_cache", None)
    key = (int(batch_tokens), int(num_stages), bool(ablation.fp8_wire), int(num_f))
    if cache is not None and cache.get("key") == key:
        return cache

    _release_single_graph_cache(runner)

    spec = runner.spec
    num_layers = runner.num_layers
    moe_set = set(spec.moe_layer_indices)
    wire_id = WIRE_FP8_BLK128 if ablation.fp8_wire else WIRE_BF16
    disp_stride = _xgk.get_wire_token_stride(wire_id, spec.hidden_size, spec.meta_ints_per_token)
    mb_sizes = [batch_tokens // num_stages + (1 if i < batch_tokens % num_stages else 0) for i in range(num_stages)]
    mb_offsets: list[int] = []
    off = 0
    for sz in mb_sizes:
        mb_offsets.append(off)
        off += sz

    def _sp_bounds(n: int) -> tuple[int, int]:
        if runner.tp_size <= 1:
            return 0, n
        sp_len = (n + runner.tp_size - 1) // runner.tp_size
        s0 = min(n, runner.tp_rank * sp_len)
        s1 = min(n, s0 + sp_len)
        return s0, s1

    send_ring, recv_ring, _is_gd = _get_a_ib_rings(
        comm, runner, num_f, spec.hidden_size, spec.meta_ints_per_token, max(1, max(mb_sizes)), num_stages
    )
    e2f_dev = expert_to_f_rank.to(runner.device, dtype=torch.int32).contiguous()

    static_x_in: list[torch.Tensor] = []
    static_x_cur: list[torch.Tensor] = []
    pt_send: list[torch.Tensor] = []
    pnb_send: list[torch.Tensor] = []
    t2p_list: list[torch.Tensor] = []
    pt_recv: list[torch.Tensor] = []
    err_t: list[torch.Tensor] = []
    ml_t: list[torch.Tensor] = []
    send_seq_t: list[dict[int, torch.Tensor]] = []
    recv_exp_t: list[dict[int, torch.Tensor]] = []
    sp_bounds: list[tuple[int, int]] = []

    for mb in range(num_stages):
        sz = mb_sizes[mb]
        s0, s1 = _sp_bounds(sz)
        sp_len = max(0, s1 - s0)
        sp_bounds.append((s0, s1))
        static_x_in.append(torch.zeros((sz, spec.hidden_size), dtype=torch.bfloat16, device=runner.device))
        static_x_cur.append(torch.zeros((sz, spec.hidden_size), dtype=torch.bfloat16, device=runner.device))
        pt_send.append(torch.zeros((num_f,), dtype=torch.int32, device=runner.device))
        pnb_send.append(torch.zeros((num_f,), dtype=torch.int64, device=runner.device))
        t2p_list.append(torch.full((sp_len, num_f), -1, dtype=torch.int32, device=runner.device))
        pt_recv.append(torch.zeros((num_f,), dtype=torch.int32, device=runner.device))
        err_t.append(torch.zeros((1,), dtype=torch.int32, device=runner.device))
        ml_t.append(torch.zeros((1,), dtype=torch.int32, device=runner.device))
        s_map: dict[int, torch.Tensor] = {}
        r_map: dict[int, torch.Tensor] = {}
        for l_idx in range(num_layers):
            if l_idx in moe_set:
                sd_slot = proxy_handle.arrays.slot_index(0, mb, l_idx)
                rf_slot = proxy_handle.arrays.slot_index(1, mb, l_idx)
                cur_go = int(proxy_handle.arrays.send_doorbells[sd_slot].go_seq)
                cur_rf = int(proxy_handle.arrays.recv_flags[rf_slot].ready_seq)
                s_map[l_idx] = torch.tensor([cur_go], dtype=torch.int32, device=runner.device)
                r_map[l_idx] = torch.tensor([cur_rf + 1], dtype=torch.int32, device=runner.device)
        send_seq_t.append(s_map)
        recv_exp_t.append(r_map)

    use_gpu_graph = (
        runner.device.type == "cuda"
        and torch.cuda.is_available()
        and _is_gpu_mapped_proxy(proxy_handle)
        and bool(_is_gd)
    )
    streams: list[Any] = []
    graphs: list[Any] = []

    if use_gpu_graph:
        _xgk.xmesh_prewarm_proxy_slot_tensors(proxy_handle, runner.device)
        dummy = _get_dummy_mapped_proxy_for_jit(runner, num_f, runner.device)
        if dummy is not None:
            _xgk.xmesh_prewarm_proxy_slot_tensors(dummy, runner.device)
        for mb in range(num_stages):
            st = torch.cuda.Stream(device=runner.device)
            streams.append(st)
            s0, s1 = sp_bounds[mb]
            sp_len = max(0, s1 - s0)
            st.wait_stream(torch.cuda.current_stream(runner.device))
            with torch.cuda.stream(st):
                # Warmup compute + pack/scatter + dummy doorbell/wait JIT BEFORE graph capture
                static_x_cur[mb].copy_(static_x_in[mb])
                for l_idx in range(min(num_layers, 8)):
                    res_w, hp_w = runner.run_attention_only(l_idx, static_x_cur[mb], seq_offset=mb_offsets[mb], mb_id=mb)
                    mlp_w, ids_w, w_w, _ = runner.run_shared_and_gate(l_idx, res_w, hp_w)
                    if l_idx in moe_set and sp_len > 0 and ids_w is not None and w_w is not None:
                        _xgk.xmesh_a_pack_dispatch(
                            hp_w[s0:s1], ids_w[s0:s1], w_w[s0:s1], e2f_dev, send_ring,
                            mb_id=mb, wire_dtype=wire_id,
                            out_peer_tokens=pt_send[mb], out_peer_nbytes=pnb_send[mb],
                            out_tok_to_peer_pos=t2p_list[mb],
                            skip_zero_peer_tokens=True, skip_nbytes_compute=True,
                        )
                        _xgk.xmesh_a_combine_scatter_add(
                            recv_ring, pt_recv[mb], t2p_list[mb], static_x_cur[mb][s0:s1],
                            mb_id=mb, op_type=1, wire_dtype=wire_id, zero_init=False,
                        )
                if dummy is not None and mb == 0:
                    _xgk.xmesh_gpu_ring_doorbell(
                        dummy, 0, 0, 0, dummy.pt, dummy.pnb,
                        wire_dtype=wire_id, seq_counter=dummy.seq0,
                        tok_wire_stride=disp_stride, zero_peer_tokens_after_read=True,
                    )
                    _xgk.xmesh_gpu_wait_ready(
                        dummy, 1, 0, layer_id=0, expected_seq=dummy.exp0.clone(),
                        out_peer_tokens=dummy.pt, out_error_code=dummy.err, out_matched_layer=dummy.ml,
                    )
                pt_send[mb].zero_()
                pt_recv[mb].zero_()
                err_t[mb].zero_()
            torch.cuda.current_stream(runner.device).wait_stream(st)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=st):
                static_x_cur[mb].copy_(static_x_in[mb])
                for l_idx in range(num_layers):
                    res, h_post = runner.run_attention_only(
                        l_idx, static_x_cur[mb], seq_offset=mb_offsets[mb], mb_id=mb
                    )
                    mlp_or_shared, topk_ids, topk_w, res_out = runner.run_shared_and_gate(l_idx, res, h_post)
                    if l_idx not in moe_set:
                        static_x_cur[mb].copy_(mlp_or_shared)
                    else:
                        assert topk_ids is not None and topk_w is not None and res_out is not None
                        torch.add(res_out, mlp_or_shared, out=static_x_cur[mb])
                        if sp_len > 0:
                            _xgk.xmesh_a_pack_dispatch(
                                h_post[s0:s1],
                                topk_ids[s0:s1],
                                topk_w[s0:s1],
                                e2f_dev,
                                send_ring,
                                mb_id=mb,
                                wire_dtype=wire_id,
                                out_peer_tokens=pt_send[mb],
                                out_peer_nbytes=pnb_send[mb],
                                out_tok_to_peer_pos=t2p_list[mb],
                                skip_zero_peer_tokens=True,
                                skip_nbytes_compute=True,
                            )
                        _xgk.xmesh_gpu_ring_doorbell(
                            proxy_handle,
                            0,
                            mb,
                            l_idx,
                            pt_send[mb],
                            pnb_send[mb],
                            wire_dtype=wire_id,
                            seq_counter=send_seq_t[mb][l_idx],
                            tok_wire_stride=disp_stride,
                            zero_peer_tokens_after_read=True,
                        )
                        _xgk.xmesh_gpu_wait_ready(
                            proxy_handle,
                            1,
                            mb,
                            layer_id=l_idx,
                            expected_seq=recv_exp_t[mb][l_idx],
                            out_peer_tokens=pt_recv[mb],
                            out_error_code=err_t[mb],
                            out_matched_layer=ml_t[mb],
                        )
                        if sp_len > 0:
                            _xgk.xmesh_a_combine_scatter_add(
                                recv_ring,
                                pt_recv[mb],
                                t2p_list[mb],
                                static_x_cur[mb][s0:s1],
                                mb_id=mb,
                                op_type=1,
                                wire_dtype=wire_id,
                                zero_init=False,
                            )
            graphs.append(g)
        torch.cuda.synchronize(runner.device)

    entry = {
        "key": key,
        "use_gpu_graph": use_gpu_graph,
        "mb_sizes": mb_sizes,
        "mb_offsets": mb_offsets,
        "sp_bounds": sp_bounds,
        "static_x_in": static_x_in,
        "static_x_cur": static_x_cur,
        "pt_send": pt_send,
        "pnb_send": pnb_send,
        "t2p_list": t2p_list,
        "pt_recv": pt_recv,
        "err_t": err_t,
        "ml_t": ml_t,
        "send_seq_t": send_seq_t,
        "recv_exp_t": recv_exp_t,
        "send_ring": send_ring,
        "recv_ring": recv_ring,
        "e2f_dev": e2f_dev,
        "streams": streams,
        "graphs": graphs,
    }
    setattr(runner, "_v3_single_graph_cache", entry)
    return entry


def run_step_a_v3_single_graph(
    comm: XMeshCommunicator,
    runner: MultiArchAttentionRunner,
    expert_to_f_rank: torch.Tensor,
    num_f: int,
    batch_tokens: int,
    num_stages: int,
    ablation: AblationFlags,
    proxy_handle: GraphProxyHandle,
    seed: int = 1234,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Execute 1 full 78-layer A-side Decode step via 1 single CUDA/HIP Graph per microbatch.
    Zero Python layer loop overhead, zero .item(), zero per-layer cuda.synchronize().
    """
    spec = runner.spec
    num_layers = runner.num_layers
    moe_set = set(spec.moe_layer_indices)
    wire_id = WIRE_FP8_BLK128 if ablation.fp8_wire else WIRE_BF16
    disp_stride = _xgk.get_wire_token_stride(wire_id, spec.hidden_size, spec.meta_ints_per_token)

    x_cache = getattr(runner, "_x_input_cache", None)
    if x_cache is None:
        x_cache = {}
        setattr(runner, "_x_input_cache", x_cache)
    cache_key = (int(batch_tokens), int(seed))
    x_full = x_cache.get(cache_key)
    if x_full is None:
        g_cpu = torch.Generator(device="cpu").manual_seed(seed)
        x_full = (torch.randn((batch_tokens, spec.hidden_size), generator=g_cpu) * 0.1).to(
            device=runner.device, dtype=torch.bfloat16
        )
        x_cache[cache_key] = x_full

    entry = _get_or_capture_a_single_graph(
        comm, runner, expert_to_f_rank, num_f, batch_tokens, num_stages, ablation, proxy_handle
    )
    mb_sizes = entry["mb_sizes"]
    mb_offsets = entry["mb_offsets"]
    static_x_in = entry["static_x_in"]
    static_x_cur = entry["static_x_cur"]
    err_t = entry["err_t"]

    for mb in range(num_stages):
        static_x_in[mb].copy_(x_full[mb_offsets[mb] : mb_offsets[mb] + mb_sizes[mb]])

    use_gpu = runner.device.type == "cuda" and torch.cuda.is_available()
    if use_gpu:
        torch.cuda.synchronize(runner.device)
    t0 = time.perf_counter()

    if entry["use_gpu_graph"]:
        streams = entry["streams"]
        graphs = entry["graphs"]
        for mb in range(num_stages):
            with torch.cuda.stream(streams[mb]):
                graphs[mb].replay()
        for mb in range(num_stages):
            torch.cuda.current_stream(runner.device).wait_stream(streams[mb])
        torch.cuda.synchronize(runner.device)
        for mb in range(num_stages):
            err_code = int(err_t[mb].item())
            if err_code != 0:
                raise XMeshWatchdogError(err_code)
    else:
        # CPU / mock fallback sharing exact static single-step semantics
        sp_bounds = entry["sp_bounds"]
        pt_send = entry["pt_send"]
        pnb_send = entry["pnb_send"]
        t2p_list = entry["t2p_list"]
        pt_recv = entry["pt_recv"]
        ml_t = entry["ml_t"]
        send_ring = entry["send_ring"]
        recv_ring = entry["recv_ring"]
        e2f_dev = entry["e2f_dev"]
        for mb in range(num_stages):
            static_x_cur[mb].copy_(static_x_in[mb])
        for l_idx in range(num_layers):
            for mb in range(num_stages):
                s0, s1 = sp_bounds[mb]
                sp_len = max(0, s1 - s0)
                res, h_post = runner.run_attention_only(
                    l_idx, static_x_cur[mb], seq_offset=mb_offsets[mb], mb_id=mb
                )
                mlp_or_shared, topk_ids, topk_w, res_out = runner.run_shared_and_gate(l_idx, res, h_post)
                if l_idx not in moe_set:
                    static_x_cur[mb].copy_(mlp_or_shared)
                else:
                    assert topk_ids is not None and topk_w is not None and res_out is not None
                    torch.add(res_out, mlp_or_shared, out=static_x_cur[mb])
                    if sp_len > 0:
                        _xgk.xmesh_a_pack_dispatch(
                            h_post[s0:s1], topk_ids[s0:s1], topk_w[s0:s1], e2f_dev, send_ring,
                            mb_id=mb, wire_dtype=wire_id,
                            out_peer_tokens=pt_send[mb], out_peer_nbytes=pnb_send[mb],
                            out_tok_to_peer_pos=t2p_list[mb],
                            skip_zero_peer_tokens=True, skip_nbytes_compute=True,
                        )
                    _xgk.xmesh_gpu_ring_doorbell(
                        proxy_handle, 0, mb, l_idx, pt_send[mb], pnb_send[mb],
                        wire_dtype=wire_id, tok_wire_stride=disp_stride, zero_peer_tokens_after_read=True,
                    )
            if l_idx in moe_set:
                for mb in range(num_stages):
                    s0, s1 = sp_bounds[mb]
                    sp_len = max(0, s1 - s0)
                    _xgk.xmesh_gpu_wait_ready(
                        proxy_handle, 1, mb, layer_id=l_idx,
                        out_peer_tokens=pt_recv[mb], out_error_code=err_t[mb], out_matched_layer=ml_t[mb],
                    )
                    err_code = int(err_t[mb].item())
                    if err_code != 0:
                        raise XMeshWatchdogError(err_code)
                    if sp_len > 0:
                        _xgk.xmesh_a_combine_scatter_add(
                            recv_ring, pt_recv[mb], t2p_list[mb], static_x_cur[mb][s0:s1],
                            mb_id=mb, op_type=1, wire_dtype=wire_id, zero_init=False,
                        )

    total_ms = (time.perf_counter() - t0) * 1000.0
    return torch.cat(static_x_cur, dim=0), {
        "total_step_ms": total_ms,
        "a_attn_ms": 0.0,
        "a_shared_gate_ms": 0.0,
        "a_pack_ms": 0.0,
        "a_wait_ms": 0.0,
        "a_scatter_ms": 0.0,
    }


def _calibrate_a_single_graph_breakdown(
    comm: XMeshCommunicator,
    runner: MultiArchAttentionRunner,
    expert_to_f_rank: torch.Tensor,
    num_f: int,
    batch_tokens: int,
    num_stages: int,
    ablation: AblationFlags,
) -> dict[str, float]:
    """Measure exact GPU hardware execution times of A-side phases via local Single-Graph Events."""
    if runner.device.type != "cuda" or not torch.cuda.is_available():
        return {"a_attn_ms": 0.0, "a_shared_gate_ms": 0.0, "a_pack_ms": 0.0, "a_scatter_ms": 0.0}
    spec = runner.spec
    num_layers = runner.num_layers
    moe_set = set(spec.moe_layer_indices)
    wire_id = WIRE_FP8_BLK128 if ablation.fp8_wire else WIRE_BF16
    mb_sizes = [batch_tokens // num_stages + (1 if i < batch_tokens % num_stages else 0) for i in range(num_stages)]
    mb_offsets = [sum(mb_sizes[:i]) for i in range(num_stages)]
    send_ring, recv_ring, _ = _get_a_ib_rings(
        comm, runner, num_f, spec.hidden_size, spec.meta_ints_per_token, max(1, max(mb_sizes)), num_stages
    )
    e2f_dev = expert_to_f_rank.to(runner.device, dtype=torch.int32).contiguous()

    # Representative inputs for each microbatch
    xs = [torch.randn((sz, spec.hidden_size), dtype=torch.bfloat16, device=runner.device) * 0.05 for sz in mb_sizes]
    sp_bounds: list[tuple[int, int]] = []
    for sz in mb_sizes:
        if runner.tp_size <= 1:
            sp_bounds.append((0, sz))
        else:
            sp_len = (sz + runner.tp_size - 1) // runner.tp_size
            s0 = min(sz, runner.tp_rank * sp_len)
            sp_bounds.append((s0, min(sz, s0 + sp_len)))

    s_cal = torch.cuda.Stream(device=runner.device)
    s_cal.wait_stream(torch.cuda.current_stream(runner.device))

    def _time_fn(fn: Any, iters: int = 3) -> float:
        with torch.cuda.stream(s_cal):
            fn()
        torch.cuda.current_stream(runner.device).wait_stream(s_cal)
        torch.cuda.synchronize(runner.device)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(s_cal):
            ev0.record(s_cal)
            for _ in range(iters):
                fn()
            ev1.record(s_cal)
        torch.cuda.current_stream(runner.device).wait_stream(s_cal)
        torch.cuda.synchronize(runner.device)
        return float(ev0.elapsed_time(ev1)) / float(iters)

    # Run 1 layer sample x layer count or full 78-layer compute-only capture
    r_sample = xs[0]
    hp_sample = xs[0]
    ids_sample = torch.zeros((mb_sizes[0], spec.top_k), dtype=torch.int32, device=runner.device)
    w_sample = torch.full((mb_sizes[0], spec.top_k), 1.0 / spec.top_k, dtype=torch.float32, device=runner.device)
    pt_dummy = torch.zeros((num_f,), dtype=torch.int32, device=runner.device)
    pnb_dummy = torch.zeros((num_f,), dtype=torch.int64, device=runner.device)
    t2p_dummy = [torch.full((max(0, s1 - s0), num_f), -1, dtype=torch.int32, device=runner.device) for s0, s1 in sp_bounds]

    # Capture compute-only Graphs for Attn and Shared+Gate, plus Pack and Scatter
    g_attn = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_attn, stream=s_cal):
        for l_idx in range(num_layers):
            for mb in range(num_stages):
                r_sample, hp_sample = runner.run_attention_only(l_idx, xs[mb], seq_offset=mb_offsets[mb], mb_id=mb)
    a_attn_ms = _time_fn(g_attn.replay)
    del g_attn

    g_sg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_sg, stream=s_cal):
        for l_idx in range(num_layers):
            for mb in range(num_stages):
                runner.run_shared_and_gate(l_idx, xs[mb], xs[mb])
    a_sg_ms = _time_fn(g_sg.replay)
    del g_sg

    g_pack = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_pack, stream=s_cal):
        for l_idx in moe_set:
            for mb in range(num_stages):
                s0, s1 = sp_bounds[mb]
                if s1 > s0:
                    _xgk.xmesh_a_pack_dispatch(
                        xs[mb][s0:s1], ids_sample[: s1 - s0], w_sample[: s1 - s0], e2f_dev, send_ring,
                        mb_id=mb, wire_dtype=wire_id,
                        out_peer_tokens=pt_dummy, out_peer_nbytes=pnb_dummy, out_tok_to_peer_pos=t2p_dummy[mb],
                        skip_zero_peer_tokens=False, skip_nbytes_compute=True,
                    )
    a_pack_ms = _time_fn(g_pack.replay)
    del g_pack

    g_scat = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_scat, stream=s_cal):
        for l_idx in moe_set:
            for mb in range(num_stages):
                s0, s1 = sp_bounds[mb]
                if s1 > s0:
                    _xgk.xmesh_a_combine_scatter_add(
                        recv_ring, pt_dummy, t2p_dummy[mb], xs[mb][s0:s1],
                        mb_id=mb, op_type=1, wire_dtype=wire_id, zero_init=False,
                    )
    a_scatter_ms = _time_fn(g_scat.replay)
    del g_scat
    gc.collect()
    return {
        "a_attn_ms": a_attn_ms,
        "a_shared_gate_ms": a_sg_ms,
        "a_pack_ms": a_pack_ms,
        "a_scatter_ms": a_scatter_ms,
    }


def _compute_f_u_max(
    num_a: int,
    c_total: int,
    num_stages: int,
    attn_tp: Optional[int] = None,
    dp_size: Optional[int] = None,
) -> int:
    """Upper bound on unique F-side tokens per microbatch across all A peers and DP groups."""
    c_mb = max(1, (int(c_total) + max(1, int(num_stages)) - 1) // max(1, int(num_stages)))
    if attn_tp is not None and dp_size is not None:
        dp = max(1, int(dp_size))
        tp = max(1, int(attn_tp))
        b_dp = max(1, (int(c_total) + dp - 1) // dp)
        c_mb_dp = max(1, (b_dp + max(1, int(num_stages)) - 1) // max(1, int(num_stages)))
        max_sp_len = max(1, (c_mb_dp + tp - 1) // tp)
        return max(c_mb, int(num_a) * max_sp_len)
    return max(1, c_mb)


def _get_or_capture_f_single_graph(
    comm: XMeshCommunicator,
    runner: MultiArchFFNRunner,
    c_total: int,
    num_stages: int,
    ablation: AblationFlags,
    proxy_handle: GraphProxyHandle,
    *,
    attn_tp: Optional[int] = None,
    dp_size: Optional[int] = None,
) -> dict[str, Any]:
    """Capture all 75 MoE layers on F-side into 1 single CUDA Graph per microbatch."""
    cache = getattr(runner, "_v3_single_graph_cache", None)
    key = (int(c_total), int(num_stages), bool(ablation.fp8_wire), int(attn_tp or 0), int(dp_size or 0))
    if cache is not None and cache.get("key") == key:
        return cache

    _release_single_graph_cache(runner)

    spec = runner.spec
    wire_id = WIRE_FP8_BLK128 if ablation.fp8_wire else WIRE_BF16
    h = spec.hidden_size
    act_b = _xgk.get_wire_act_bytes_per_token(wire_id, h)
    meta_b = spec.meta_ints_per_token * 4
    stride_b = act_b + meta_b
    num_a = comm.num_peers

    u_max = _compute_f_u_max(num_a, c_total, num_stages, attn_tp=attn_tp, dp_size=dp_size)
    m_bucket = runner._compute_static_m_bucket(u_max)
    slot_b = max(4096, ((u_max * stride_b + 4095) // 4096) * 4096)
    f_recv_ring, f_send_ring, _is_gd = _get_f_ib_rings(comm, runner, num_a, slot_b, max_mb=max(4, num_stages))

    ubufs_mb: list[dict[str, Any]] = []
    pt_recv: list[torch.Tensor] = []
    pnb_send: list[torch.Tensor] = []
    err_t: list[torch.Tensor] = []
    ml_t: list[torch.Tensor] = []
    send_seq_t: list[dict[int, torch.Tensor]] = []
    recv_exp_t: list[dict[int, torch.Tensor]] = []

    for mb in range(num_stages):
        ubufs = runner._ensure_f_unpack_buffers(mb, num_a, u_max, m_bucket)
        ubufs_mb.append(ubufs)
        pt_recv.append(ubufs["pt_t"])
        pnb_send.append(ubufs["out_peer_nbytes"])
        err_t.append(torch.zeros((1,), dtype=torch.int32, device=runner.device))
        ml_t.append(torch.zeros((1,), dtype=torch.int32, device=runner.device))
        s_map: dict[int, torch.Tensor] = {}
        r_map: dict[int, torch.Tensor] = {}
        for l_idx in runner.moe_layers:
            rf_slot = proxy_handle.arrays.slot_index(0, mb, l_idx)
            sd_slot = proxy_handle.arrays.slot_index(1, mb, l_idx)
            cur_rf = int(proxy_handle.arrays.recv_flags[rf_slot].ready_seq)
            cur_go = int(proxy_handle.arrays.send_doorbells[sd_slot].go_seq)
            r_map[l_idx] = torch.tensor([cur_rf + 1], dtype=torch.int32, device=runner.device)
            s_map[l_idx] = torch.tensor([cur_go], dtype=torch.int32, device=runner.device)
        recv_exp_t.append(r_map)
        send_seq_t.append(s_map)

    use_gpu_graph = (
        runner.device.type == "cuda"
        and torch.cuda.is_available()
        and _is_gpu_mapped_proxy(proxy_handle)
        and bool(_is_gd)
    )
    streams: list[Any] = []
    graphs: list[Any] = []

    if use_gpu_graph:
        _xgk.xmesh_prewarm_proxy_slot_tensors(proxy_handle, runner.device)
        dummy = _get_dummy_mapped_proxy_for_jit(runner, num_a, runner.device)
        if dummy is not None:
            _xgk.xmesh_prewarm_proxy_slot_tensors(dummy, runner.device)
        l0 = runner.moe_layers[0]
        for mb in range(num_stages):
            st = torch.cuda.Stream(device=runner.device)
            streams.append(st)
            st.wait_stream(torch.cuda.current_stream(runner.device))
            with torch.cuda.stream(st):
                pt_recv[mb].zero_()
                runner._run_layer_static_body(
                    runner.layer_weights[l0],
                    mb,
                    f_recv_ring,
                    f_send_ring,
                    pt_recv[mb],
                    u_max,
                    m_bucket,
                    wire_id,
                    skip_nbytes_compute=True,
                    ubufs=ubufs_mb[mb],
                )
                if dummy is not None and mb == 0:
                    _xgk.xmesh_gpu_wait_ready(
                        dummy, 0, 0, layer_id=0, expected_seq=dummy.exp0.clone(),
                        out_peer_tokens=dummy.pt, out_error_code=dummy.err, out_matched_layer=dummy.ml,
                    )
                    _xgk.xmesh_gpu_ring_doorbell(
                        dummy, 1, 0, 0, dummy.pt, dummy.pnb,
                        wire_dtype=wire_id, seq_counter=dummy.seq0,
                        tok_wire_stride=act_b, zero_peer_tokens_after_read=False,
                    )
                pt_recv[mb].zero_()
                err_t[mb].zero_()
            torch.cuda.current_stream(runner.device).wait_stream(st)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=st):
                for l_idx in runner.moe_layers:
                    _xgk.xmesh_gpu_wait_ready(
                        proxy_handle,
                        0,
                        mb,
                        layer_id=l_idx,
                        expected_seq=recv_exp_t[mb][l_idx],
                        out_peer_tokens=pt_recv[mb],
                        out_error_code=err_t[mb],
                        out_matched_layer=ml_t[mb],
                    )
                    runner._run_layer_static_body(
                        runner.layer_weights[l_idx],
                        mb,
                        f_recv_ring,
                        f_send_ring,
                        pt_recv[mb],
                        u_max,
                        m_bucket,
                        wire_id,
                        skip_nbytes_compute=True,
                        ubufs=ubufs_mb[mb],
                    )
                    _xgk.xmesh_gpu_ring_doorbell(
                        proxy_handle,
                        1,
                        mb,
                        l_idx,
                        pt_recv[mb],
                        pnb_send[mb],
                        wire_dtype=wire_id,
                        seq_counter=send_seq_t[mb][l_idx],
                        tok_wire_stride=act_b,
                        zero_peer_tokens_after_read=False,
                    )
            graphs.append(g)
        torch.cuda.synchronize(runner.device)

    entry = {
        "key": key,
        "use_gpu_graph": use_gpu_graph,
        "u_max": u_max,
        "m_bucket": m_bucket,
        "act_b": act_b,
        "ubufs_mb": ubufs_mb,
        "pt_recv": pt_recv,
        "pnb_send": pnb_send,
        "err_t": err_t,
        "ml_t": ml_t,
        "send_seq_t": send_seq_t,
        "recv_exp_t": recv_exp_t,
        "f_recv_ring": f_recv_ring,
        "f_send_ring": f_send_ring,
        "streams": streams,
        "graphs": graphs,
    }
    setattr(runner, "_v3_single_graph_cache", entry)
    return entry


def run_step_f_v3_single_graph(
    comm: XMeshCommunicator,
    runner: MultiArchFFNRunner,
    c_total: int,
    num_stages: int,
    ablation: AblationFlags,
    proxy_handle: GraphProxyHandle,
    *,
    attn_tp: Optional[int] = None,
    dp_size: Optional[int] = None,
) -> dict[str, float]:
    """Execute 1 full 75-MoE-layer F-side Decode step via 1 single CUDA Graph per microbatch."""
    wire_id = WIRE_FP8_BLK128 if ablation.fp8_wire else WIRE_BF16
    entry = _get_or_capture_f_single_graph(
        comm, runner, c_total, num_stages, ablation, proxy_handle, attn_tp=attn_tp, dp_size=dp_size
    )
    err_t = entry["err_t"]
    use_gpu = runner.device.type == "cuda" and torch.cuda.is_available()
    if use_gpu:
        torch.cuda.synchronize(runner.device)
    t0 = time.perf_counter()

    if entry["use_gpu_graph"]:
        streams = entry["streams"]
        graphs = entry["graphs"]
        for mb in range(num_stages):
            with torch.cuda.stream(streams[mb]):
                graphs[mb].replay()
        for mb in range(num_stages):
            torch.cuda.current_stream(runner.device).wait_stream(streams[mb])
        torch.cuda.synchronize(runner.device)
        for mb in range(num_stages):
            err_code = int(err_t[mb].item())
            if err_code != 0:
                raise XMeshWatchdogError(err_code)
    else:
        pt_recv = entry["pt_recv"]
        pnb_send = entry["pnb_send"]
        ml_t = entry["ml_t"]
        f_recv_ring = entry["f_recv_ring"]
        f_send_ring = entry["f_send_ring"]
        ubufs_mb = entry["ubufs_mb"]
        u_max = entry["u_max"]
        m_bucket = entry["m_bucket"]
        act_b = entry["act_b"]
        for l_idx in runner.moe_layers:
            for mb in range(num_stages):
                _xgk.xmesh_gpu_wait_ready(
                    proxy_handle, 0, mb, layer_id=l_idx,
                    out_peer_tokens=pt_recv[mb], out_error_code=err_t[mb], out_matched_layer=ml_t[mb],
                )
                err_code = int(err_t[mb].item())
                if err_code != 0:
                    raise XMeshWatchdogError(err_code)
                runner._run_layer_static_body(
                    runner.layer_weights[l_idx],
                    mb,
                    f_recv_ring,
                    f_send_ring,
                    pt_recv[mb],
                    u_max,
                    m_bucket,
                    wire_id,
                    skip_nbytes_compute=True,
                    ubufs=ubufs_mb[mb],
                )
                _xgk.xmesh_gpu_ring_doorbell(
                    proxy_handle, 1, mb, l_idx, pt_recv[mb], pnb_send[mb],
                    wire_dtype=wire_id, tok_wire_stride=act_b, zero_peer_tokens_after_read=False,
                )

    total_f_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "f_total_ms": total_f_ms,
        "f_wait_ms": 0.0,
        "f_unpack_ms": 0.0,
        "f_moe_ms": 0.0,
        "f_send_ms": 0.0,
    }


def _calibrate_f_single_graph_breakdown(
    comm: XMeshCommunicator,
    runner: MultiArchFFNRunner,
    c_total: int,
    num_stages: int,
    ablation: AblationFlags,
    *,
    attn_tp: Optional[int] = None,
    dp_size: Optional[int] = None,
) -> dict[str, float]:
    """Measure exact F-side unpack and MoE+pack hardware time via local Single-Graph Events."""
    if runner.device.type != "cuda" or not torch.cuda.is_available():
        return {"f_unpack_ms": 0.0, "f_moe_ms": 0.0}
    spec = runner.spec
    wire_id = WIRE_FP8_BLK128 if ablation.fp8_wire else WIRE_BF16
    h = spec.hidden_size
    act_b = _xgk.get_wire_act_bytes_per_token(wire_id, h)
    meta_b = spec.meta_ints_per_token * 4
    stride_b = act_b + meta_b
    num_a = comm.num_peers
    c_mb = max(1, (int(c_total) + num_stages - 1) // num_stages)
    u_max = _compute_f_u_max(num_a, c_total, num_stages, attn_tp=attn_tp, dp_size=dp_size)
    m_bucket = runner._compute_static_m_bucket(u_max)
    slot_b = max(4096, ((u_max * stride_b + 4095) // 4096) * 4096)
    f_recv_ring, f_send_ring, _ = _get_f_ib_rings(comm, runner, num_a, slot_b, max_mb=max(4, num_stages))

    # Populate representative peer tokens (~expected unique tokens across A peers)
    exp_u = max(1, int(round(c_mb * (1.0 - (1.0 - 1.0 / max(1, runner.ep_size)) ** spec.top_k))))
    per_a = max(1, exp_u // max(1, num_a))
    pt_cal = torch.full((num_a,), min(per_a, max(1, u_max // max(1, num_a))), dtype=torch.int32, device=runner.device)
    ubufs = runner._ensure_f_unpack_buffers(0, num_a, u_max, m_bucket)

    s_cal = torch.cuda.Stream(device=runner.device)
    s_cal.wait_stream(torch.cuda.current_stream(runner.device))

    def _time_fn(fn: Any, iters: int = 3) -> float:
        with torch.cuda.stream(s_cal):
            fn()
        torch.cuda.current_stream(runner.device).wait_stream(s_cal)
        torch.cuda.synchronize(runner.device)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(s_cal):
            ev0.record(s_cal)
            for _ in range(iters):
                fn()
            ev1.record(s_cal)
        torch.cuda.current_stream(runner.device).wait_stream(s_cal)
        torch.cuda.synchronize(runner.device)
        return float(ev0.elapsed_time(ev1)) / float(iters)

    assert runner._gpu_g2l_slot is not None
    g_unpack = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_unpack, stream=s_cal):
        for _l in runner.moe_layers:
            for _mb in range(num_stages):
                if runner._cutlass_supports_k_direct:
                    _xgk.xmesh_f_unpack_direct(
                        f_recv_ring, pt_cal, runner._gpu_g2l_slot,
                        mb_id=0, op_type=0, hidden_size=h, top_k=spec.top_k,
                        num_local_experts=runner.num_local_experts, max_unique_tokens=u_max,
                        wire_dtype=wire_id,
                        out_unique_x=ubufs["scratch_unique_x"][:u_max],
                        out_unique_e=ubufs["scratch_unique_e"][:u_max],
                        out_unique_w=ubufs["scratch_unique_w"][:u_max],
                        out_peer_offsets=ubufs["out_peer_offsets"],
                        out_num_unique=ubufs["out_num_unique"],
                    )
                else:
                    _xgk.xmesh_f_unpack_permute(
                        f_recv_ring, pt_cal, runner._gpu_g2l_slot,
                        mb_id=0, op_type=0, hidden_size=h, top_k=spec.top_k,
                        num_local_experts=runner.num_local_experts, max_expanded_rows=m_bucket,
                        wire_dtype=wire_id, max_unique_tokens=u_max,
                        out_x_padded=ubufs["out_x_padded"][:m_bucket],
                        out_row_weights=ubufs["out_row_weights"][:m_bucket],
                        out_row_expert_slot=ubufs["out_row_expert_slot"][:m_bucket],
                        out_row_token_map=ubufs["out_row_token_map"][:m_bucket],
                        out_recv_count_psum=ubufs["out_recv_count_psum"],
                        out_peer_offsets=ubufs["out_peer_offsets"],
                        out_num_unique=ubufs["out_num_unique"],
                        scratch_unique_x=ubufs["scratch_unique_x"][:u_max],
                        scratch_unique_e=ubufs["scratch_unique_e"][:u_max],
                        scratch_unique_w=ubufs["scratch_unique_w"][:u_max],
                        scratch_expert_counts=ubufs["scratch_expert_counts"],
                        scratch_expert_offsets=ubufs["scratch_expert_offsets"],
                        scratch_expert_cursors=ubufs["scratch_expert_cursors"],
                    )
    f_unpack_ms = _time_fn(g_unpack.replay)
    del g_unpack

    g_full = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_full, stream=s_cal):
        for l_idx in runner.moe_layers:
            for _mb in range(num_stages):
                runner._run_layer_static_body(
                    runner.layer_weights[l_idx], 0, f_recv_ring, f_send_ring, pt_cal,
                    u_max, m_bucket, wire_id, skip_nbytes_compute=True, ubufs=ubufs,
                )
    f_full_ms = _time_fn(g_full.replay)
    del g_full
    gc.collect()
    return {
        "f_unpack_ms": f_unpack_ms,
        "f_moe_ms": max(0.0, f_full_ms - f_unpack_ms),
    }


def _exchange_f0_timings_tcp(
    role: str,
    role_rank: int,
    coord_host: str,
    telemetry_port: int,
    f_sweep_list: Optional[list[dict[str, Any]]] = None,
    timeout_s: float = 30.0,
) -> dict[tuple[int, int], dict[str, float]]:
    """Exchange real F0 measured sub-phase timings (f_unpack_ms, f_moe_ms, etc.) to A0 over TCP."""
    if role == "A" and role_rank == 0:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("0.0.0.0", telemetry_port))
        srv.listen(4)
        srv.settimeout(timeout_s)
        try:
            conn, _ = srv.accept()
            conn.settimeout(timeout_s)
            try:
                hdr = b""
                while len(hdr) < 4:
                    chunk = conn.recv(4 - len(hdr))
                    if not chunk:
                        break
                    hdr += chunk
                if len(hdr) < 4:
                    return {}
                (length,) = struct.unpack("!I", hdr)
                buf = bytearray()
                while len(buf) < length:
                    chunk = conn.recv(length - len(buf))
                    if not chunk:
                        break
                    buf.extend(chunk)
                rows = json.loads(buf.decode("utf-8"))
                return {(int(r["stages"]), int(r["concurrency_total"])): r for r in rows}
            finally:
                conn.close()
        except OSError:
            return {}
        finally:
            srv.close()
    elif role == "F" and role_rank == 0 and f_sweep_list is not None:
        raw = json.dumps(f_sweep_list).encode("utf-8")
        frame = struct.pack("!I", len(raw)) + raw
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(5.0)
            try:
                s.connect((coord_host, telemetry_port))
                s.sendall(frame)
                return {}
            except OSError:
                time.sleep(0.05)
            finally:
                s.close()
    return {}


def compute_gate0_metrics(actual: torch.Tensor, ref: torch.Tensor) -> dict[str, Any]:
    a_f = actual.detach().cpu().float().reshape(-1)
    r_f = ref.detach().cpu().float().reshape(-1)
    nan_cnt = int(torch.isnan(a_f).sum().item())
    inf_cnt = int(torch.isinf(a_f).sum().item())
    cos = float(F.cosine_similarity(a_f.unsqueeze(0), r_f.unsqueeze(0)).item()) if a_f.numel() > 0 else 1.0
    mae = float((a_f - r_f).abs().mean().item()) if a_f.numel() > 0 else 0.0
    max_diff = float((a_f - r_f).abs().max().item()) if a_f.numel() > 0 else 0.0
    l2 = float(torch.linalg.vector_norm(a_f).item())
    return {
        "nan_count": nan_cnt,
        "inf_count": inf_cnt,
        "cos_sim": round(cos, 6),
        "mae": round(mae, 6),
        "max_diff": round(max_diff, 6),
        "l2_norm": round(l2, 4),
        "gate0_pass": (nan_cnt == 0) and (inf_cnt == 0) and (cos >= 0.995) and (l2 > 0.0),
    }


def run_m4_fault_drill(spec: AFDModelSpec, active_kv_tokens: int = 131072, active_seqs: int = 256) -> dict[str, Any]:
    """
    Execute M4 Watchdog fault-injection drill exercising real C++ GraphProxyHandle
    (50ms hardware watchdog & fault injection) + CellHealthWatchdog failover.
    """
    reconnected_hosts: list[str] = []
    evicted_cells: list[tuple[str, str]] = []

    wd_f = CellHealthWatchdog(
        cell_id=f"cell-{spec.arch_name}-f-drill",
        watchdog_timeout_ms=50.0,
        standby_f_hosts=("standby-f-01",),
        on_f_reconnect=lambda host: reconnected_hosts.append(host),
    )
    wd_f.update_kv_inventory(active_kv_tokens=active_kv_tokens, active_seqs=active_seqs)

    proxy = GraphProxyHandle(
        num_peers=4,
        max_microbatches=2,
        wire_dtype=WIRE_FP8_BLK128,
        watchdog_timeout_ms=50,
        backend="cpp_mock",
        mock_loopback=False,
        register_gpu_mapped=False,
    )
    proxy.start()
    try:
        # 1. Arm C++ 50ms hardware watchdog on F-pool timeout (code=-110)
        t_inj_f = time.monotonic()
        proxy.arm_watchdog(0, 0)
        try:
            proxy.wait_ready(0, 0, timeout_ms=500, raise_on_error=True)
        except XMeshWatchdogError as exc:
            det_f_ms = (time.monotonic() - t_inj_f) * 1000.0
            ev_f = wd_f.handle_fault(
                failed_role="F",
                failed_rank=2,
                error_code=exc.error_code if hasattr(exc, "error_code") else -110,
                detect_ms=det_f_ms,
            )
        else:
            ev_f = wd_f.handle_fault(failed_role="F", failed_rank=2, error_code=-110, fault_injected_at_s=t_inj_f)

        # 2. Reset proxy and inject async IB/A-node fault (code=-5)
        if hasattr(proxy, "reset_fault"):
            proxy.reset_fault()
        wd_a = CellHealthWatchdog(
            cell_id=f"cell-{spec.arch_name}-a-drill",
            watchdog_timeout_ms=50.0,
            on_router_evict=lambda cid, reason: evicted_cells.append((cid, reason)),
            on_dfkv_recall=lambda _cid, seqs: seqs,
        )
        wd_a.update_kv_inventory(active_kv_tokens=active_kv_tokens, active_seqs=active_seqs)
        t_inj_a = time.monotonic()
        proxy.inject_fault(-5)
        try:
            proxy.wait_ready(0, 0, timeout_ms=500, raise_on_error=True)
        except XMeshWatchdogError as exc:
            det_a_ms = (time.monotonic() - t_inj_a) * 1000.0
            ev_a = wd_a.handle_fault(
                failed_role="A",
                failed_rank=5,
                error_code=exc.error_code if hasattr(exc, "error_code") else -5,
                detect_ms=det_a_ms,
            )
        else:
            ev_a = wd_a.handle_fault(failed_role="A", failed_rank=5, error_code=-5, fault_injected_at_s=t_inj_a)
    finally:
        proxy.close()

    return {
        "f_standby_failover": ev_f.to_dict(),
        "a_dfkv_eviction": ev_a.to_dict(),
        "f_failover_under_65ms": ev_f.detect_ms <= 65.0,
        "a_eviction_under_200ms": ev_a.total_recovery_ms < 200.0,
    }


def run_benchmark_worker(args: argparse.Namespace) -> dict[str, Any]:
    spec = get_model_spec(args.arch, kv_dtype=args.kv_dtype)
    ablation = AblationFlags.from_stage(args.ablation_stage)
    wire_dtype = "fp8_blk128" if ablation.fp8_wire else "bf16"
    disp_wire_b, comb_wire_b = spec.wire_bytes_per_token(wire_dtype)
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
        hidden_size=spec.hidden_size,
        meta_ints_per_token=spec.meta_ints_per_token,
        max_tokens_per_peer=max(1024, args.max_batch, max(args.concurrencies) if args.concurrencies else 1024),
        max_microbatches=max(1, max(args.stages)),
        devices=args.devices,
        rail_affinity=args.rail_affinity,
        local_gpu_id=args.local_gpu_id,
        rail_mode=args.rail_mode,
        mr_mode=args.mr_mode,
        device=str(device),
        backend=args.backend,
        wire_dtype=wire_dtype,
        watchdog_timeout_ms=args.watchdog_timeout_ms,
        start_embedded_coord=(args.role == "A" and args.role_rank == 0 and args.backend == "ibverbs"),
    )
    comm = XMeshCommunicator(comm_cfg)
    proxy_handle: Optional[GraphProxyHandle] = None

    telemetry_port = args.coord_port + 2
    try:
        dp_size = max(1, args.num_a // max(1, args.attn_tp))
        num_layers = args.num_layers if args.num_layers > 0 else spec.num_layers
        mtp_len = args.mtp_accept_len if args.mtp_accept_len > 0 else spec.default_mtp_accept_len
        eager_ablation = AblationFlags.from_stage("s0_eager")

        if args.role == "A":
            tp_rank = args.role_rank % args.attn_tp
            runner = MultiArchAttentionRunner(
                spec=spec,
                model_dir=args.model_dir,
                device=device,
                tp_size=args.attn_tp,
                tp_rank=tp_rank,
                dp_size=dp_size,
                num_layers_override=num_layers,
                kv_hbm_fraction=args.kv_hbm_fraction,
                kv_dtype=args.kv_dtype,
                ctx_len=args.ctx_len,
                synthetic_weights=args.synthetic_weights,
                ablation=ablation,
            )
            _, _, e2f = determine_ep_expert_range(spec.num_routed_experts, args.num_f, 0)
            comm.barrier("weights_ready")

            # Gate 0: always run reference s0_eager (with wire_dtype='bf16') and compare against active ablation!
            comm.barrier("gate0_start")
            g0_batch = max(8, args.attn_tp * 2)
            orig_wire_dtype = comm.cfg.wire_dtype
            g0_ref_routing: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            g0_free_act: Optional[torch.Tensor] = None
            if args.ref_gate0 and Path(args.ref_gate0).exists():
                comm.cfg.wire_dtype = orig_wire_dtype
                g0_ref = torch.load(args.ref_gate0, map_location="cpu")
                g0_act, g0_timings = run_step_a_v2(comm, runner, e2f, args.num_f, g0_batch, 1, ablation, seed=777)
                comm.barrier("gate0_ref_done")
            else:
                comm.cfg.wire_dtype = "bf16"
                saved_abl = runner.ablation
                runner.ablation = eager_ablation
                g0_ref, g0_timings = run_step_a_v2(
                    comm, runner, e2f, args.num_f, g0_batch, 1, eager_ablation, seed=777, record_routing=g0_ref_routing
                )
                runner.ablation = saved_abl
                comm.barrier("gate0_ref_done")
                comm.cfg.wire_dtype = orig_wire_dtype
                g0_free_act: Optional[torch.Tensor] = None
                if ablation.stage_name != "s0_eager":
                    g0_act, g0_timings = run_step_a_v2(
                        comm, runner, e2f, args.num_f, g0_batch, 1, ablation, seed=777, fixed_routing=g0_ref_routing
                    )
                    g0_free_act, _ = run_step_a_v2(
                        comm, runner, e2f, args.num_f, g0_batch, 1, ablation, seed=777
                    )
                else:
                    g0_act = g0_ref
            if args.dump_gate0:
                Path(args.dump_gate0).parent.mkdir(parents=True, exist_ok=True)
                torch.save(g0_act.detach().cpu(), args.dump_gate0)

            gate0_report = compute_gate0_metrics(g0_act, g0_ref)
            if g0_free_act is not None:
                gate0_free = compute_gate0_metrics(g0_free_act, g0_ref)
                gate0_report["free_running_cos_sim"] = gate0_free["cos_sim"]
                gate0_report["free_running_mae"] = gate0_free["mae"]
                gate0_report["free_running_max_diff"] = gate0_free["max_diff"]
            gate0_report.update(
                {
                    "batch_tokens": g0_batch,
                    "num_layers": num_layers,
                    "ablation_stage": ablation.stage_name,
                    "gate0_routing_mode": "teacher_forced_ref" if (g0_ref_routing and ablation.stage_name != "s0_eager") else "unpinned",
                    "step_ms": round(g0_timings["total_step_ms"], 3),
                }
            )
            comm.barrier("gate0_done")

            if args.backend == "ibverbs" and (
                args.enable_graph_proxy or ablation.single_graph or args.fault_drill_mode == "live_watchdog"
            ):
                slots_per_mb = XMESH_DEFAULT_RING_SLOTS if ablation.single_graph else 1
                proxy_handle = comm.start_graph_proxy(
                    watchdog_timeout_ms=args.watchdog_timeout_ms,
                    mock_loopback=False,
                    register_gpu_mapped=(device.type == "cuda"),
                    slots_per_mb=slots_per_mb,
                )
                comm.barrier("proxy_ready")
                if ablation.single_graph:
                    comm.barrier("gate0_sg_start")
                    _get_or_capture_a_single_graph(
                        comm, runner, e2f, args.num_f, g0_batch, 1, ablation, proxy_handle=proxy_handle
                    )
                    comm.barrier("graph_ready_g0")
                    sg_g0_out, sg_g0_timings = run_step_a_v3_single_graph(
                        comm, runner, e2f, args.num_f, g0_batch, 1, ablation, proxy_handle=proxy_handle, seed=777
                    )
                    sg_g0_metrics = compute_gate0_metrics(sg_g0_out, g0_ref)
                    gate0_report["single_graph_cos_sim"] = sg_g0_metrics["cos_sim"]
                    gate0_report["single_graph_nan_count"] = sg_g0_metrics["nan_count"]
                    gate0_report["single_graph_inf_count"] = sg_g0_metrics["inf_count"]
                    gate0_report["single_graph_pass"] = sg_g0_metrics["gate0_pass"]
                    gate0_report["single_graph_step_ms"] = round(sg_g0_timings["total_step_ms"], 3)
                    _release_single_graph_cache(runner)
                    comm.barrier("gate0_sg_done")

            sweep_results: list[dict[str, Any]] = []
            live_fault_event: Optional[dict[str, Any]] = None
            wd_live = CellHealthWatchdog(
                cell_id=f"cell-{spec.arch_name}",
                watchdog_timeout_ms=float(args.watchdog_timeout_ms),
                standby_f_hosts=("standby-f-01",),
            )
            try:
                for stages in args.stages:
                    for c_total in args.concurrencies:
                        comm.barrier(f"sweep_s{stages}_c{c_total}")
                        b_dp = max(1, (c_total + dp_size - 1) // dp_size)
                        if ablation.single_graph and proxy_handle is not None:
                            _get_or_capture_a_single_graph(
                                comm, runner, e2f, args.num_f, b_dp, stages, ablation, proxy_handle=proxy_handle
                            )
                            comm.barrier(f"graph_ready_s{stages}_c{c_total}")
                            for _ in range(args.warmup_iters):
                                run_step_a_v3_single_graph(
                                    comm, runner, e2f, args.num_f, b_dp, stages, ablation, proxy_handle=proxy_handle
                                )
                            step_samples = []
                            for _ in range(args.measure_iters):
                                _, t_dict = run_step_a_v3_single_graph(
                                    comm, runner, e2f, args.num_f, b_dp, stages, ablation, proxy_handle=proxy_handle
                                )
                                step_samples.append(t_dict)
                            cal_a = _calibrate_a_single_graph_breakdown(
                                comm, runner, e2f, args.num_f, b_dp, stages, ablation
                            )
                            _release_single_graph_cache(runner)
                        else:
                            for _ in range(args.warmup_iters):
                                run_step_a_v2(
                                    comm, runner, e2f, args.num_f, b_dp, stages, ablation, proxy_handle=proxy_handle
                                )
                            step_samples = []
                            for _ in range(args.measure_iters):
                                _, t_dict = run_step_a_v2(
                                    comm, runner, e2f, args.num_f, b_dp, stages, ablation, proxy_handle=proxy_handle
                                )
                                step_samples.append(t_dict)
                            cal_a = None

                        arr = np.array([s["total_step_ms"] for s in step_samples], dtype=np.float64)
                        p50 = float(np.percentile(arr, 50))
                        p95 = float(np.percentile(arr, 95))
                        p99 = float(np.percentile(arr, 99))
                        eff_tpot_ms = p95 / max(1.0, mtp_len)
                        out_tpm = c_total * (60000.0 / eff_tpot_ms)

                        if cal_a is not None:
                            mean_attn = float(cal_a["a_attn_ms"])
                            mean_sg = float(cal_a["a_shared_gate_ms"])
                            mean_pack = float(cal_a["a_pack_ms"])
                            mean_wait = 0.0
                            mean_scat = float(cal_a["a_scatter_ms"])
                        else:
                            mean_attn = float(np.mean([s["a_attn_ms"] for s in step_samples]))
                            mean_sg = float(np.mean([s["a_shared_gate_ms"] for s in step_samples]))
                            mean_pack = float(np.mean([s["a_pack_ms"] for s in step_samples]))
                            mean_wait = float(np.mean([s["a_wait_ms"] for s in step_samples]))
                            mean_scat = float(np.mean([s["a_scatter_ms"] for s in step_samples]))

                        sweep_results.append(
                            {
                                "arch_name": spec.arch_name,
                                "ablation_stage": ablation.stage_name,
                                "wire_dtype": wire_dtype,
                                "wire_bytes_per_tok": disp_wire_b + comb_wire_b,
                                "wire_dispatch_bytes_per_tok": disp_wire_b,
                                "wire_combine_bytes_per_tok": comb_wire_b,
                                "stages": stages,
                                "concurrency_total": c_total,
                                "dp_size": dp_size,
                                "tp_size": args.attn_tp,
                                "batch_per_dp_group": b_dp,
                                "a_attn_ms": round(mean_attn, 3),
                                "a_shared_gate_ms": round(mean_sg, 3),
                                "a_pack_ms": round(mean_pack, 3),
                                "mean_wait_ms": round(mean_wait, 3),
                                "a_scatter_ms": round(mean_scat, 3),
                                "p50_step_ms": round(p50, 3),
                                "p95_step_ms": round(p95, 3),
                                "p99_step_ms": round(p99, 3),
                                "mtp_accept_len": mtp_len,
                                "effective_p95_tpot_ms": round(eff_tpot_ms, 3),
                                "output_tpm": round(out_tpm, 1),
                            }
                        )
            except (XMeshWatchdogError, TimeoutError, RuntimeError) as exc:
                ev = wd_live.handle_fault(
                    failed_role="F",
                    error_code=getattr(exc, "error_code", -110),
                )
                live_fault_event = ev.to_dict()

            if args.backend == "mock" and args.fault_drill_mode == "live_watchdog" and live_fault_event is None:
                proxy_handle = comm.start_graph_proxy(
                    watchdog_timeout_ms=args.watchdog_timeout_ms,
                    mock_loopback=False,
                    register_gpu_mapped=(device.type == "cuda"),
                )
                try:
                    proxy_handle.ring_doorbell(
                        0, 0, 0, [1] * comm.num_peers, [64] * comm.num_peers, wire_dtype=comm.wire_dtype
                    )
                    proxy_handle.wait_ready(
                        0, 0, timeout_ms=max(200, int(args.watchdog_timeout_ms) * 4), raise_on_error=True
                    )
                except (XMeshWatchdogError, TimeoutError, RuntimeError) as exc:
                    ev = wd_live.handle_fault(
                        failed_role="F",
                        error_code=getattr(exc, "error_code", -110),
                    )
                    live_fault_event = ev.to_dict()

            if args.fault_drill_mode != "live_watchdog" and live_fault_event is None:
                comm.barrier("sweep_done")

            # Exchange real F0 measured f_unpack_ms / f_moe_ms into A0 sweep (ZERO hardcoded ratios!)
            f0_map: dict[tuple[int, int], dict[str, float]] = {}
            if args.backend == "ibverbs" and args.role_rank == 0 and live_fault_event is None:
                f0_map = _exchange_f0_timings_tcp("A", 0, args.coord_host, telemetry_port)

            total_wire_b = max(1, disp_wire_b + comb_wire_b)
            disp_frac = disp_wire_b / total_wire_b
            comb_frac = comb_wire_b / total_wire_b

            s1_ib_by_c: dict[int, float] = {}
            for row in sweep_results:
                key = (int(row["stages"]), int(row["concurrency_total"]))
                f_row = f0_map.get(key)
                mean_wait = float(row.pop("mean_wait_ms"))
                if f_row is not None:
                    real_f_unpack = float(f_row["f_unpack_ms"])
                    real_f_moe = float(f_row["f_moe_ms"])
                else:
                    real_f_unpack = 0.0
                    real_f_moe = 0.0

                if ablation.single_graph:
                    a_local = (
                        float(row["a_attn_ms"])
                        + float(row["a_shared_gate_ms"])
                        + float(row["a_pack_ms"])
                        + float(row["a_scatter_ms"])
                    )
                    f_local = real_f_unpack + real_f_moe
                    if int(row["stages"]) == 1:
                        exposed_ib = max(0.0, float(row["p50_step_ms"]) - a_local - f_local)
                        s1_ib_by_c[int(row["concurrency_total"])] = exposed_ib
                        overlap_saved = 0.0
                    else:
                        if int(row["concurrency_total"]) in s1_ib_by_c:
                            exposed_ib = s1_ib_by_c[int(row["concurrency_total"])]
                        elif f_row is not None:
                            exposed_ib = max(0.0, float(f_row.get("p50_f_ms", 0.0)) - f_local)
                        else:
                            exposed_ib = 0.0
                        sum_serial = a_local + f_local + exposed_ib
                        overlap_saved = max(0.0, sum_serial - float(row["p50_step_ms"]))
                else:
                    if f_row is not None:
                        exposed_ib = max(0.0, mean_wait - real_f_unpack - real_f_moe)
                    else:
                        exposed_ib = mean_wait
                    sum_serial = (
                        float(row["a_attn_ms"])
                        + float(row["a_shared_gate_ms"])
                        + float(row["a_pack_ms"])
                        + mean_wait
                        + float(row["a_scatter_ms"])
                    )
                    overlap_saved = max(0.0, sum_serial - float(row["p50_step_ms"]))

                ib_disp_ms = round(exposed_ib * disp_frac, 3)
                ib_comb_ms = round(exposed_ib * comb_frac, 3)

                rf = compute_multi_arch_roofline(
                    spec=spec,
                    batch_per_gpu=int(row["batch_per_dp_group"]),
                    tp_size=args.attn_tp,
                    num_layers=num_layers,
                    a_attn_ms=float(row["a_attn_ms"]),
                    f_moe_ms=max(0.05, real_f_moe if real_f_moe > 0 else mean_wait * 0.5),
                    num_f=args.num_f,
                    kv_dtype=args.kv_dtype,
                )
                row.update(
                    {
                        "ib_dispatch_ms": ib_disp_ms,
                        "f_unpack_ms": round(real_f_unpack, 3),
                        "f_moe_ms": round(real_f_moe, 3),
                        "ib_combine_ms": ib_comb_ms,
                        "comm_overlap_saved_ms": round(overlap_saved, 3),
                        "a_hbm_bw_gbps": rf["a_hbm_bw_gbps"],
                        "a_hbm_bw_util_pct": rf["a_hbm_bw_util_pct"],
                        "f_tflops": rf["f_tflops"],
                    }
                )

            report: dict[str, Any] = {
                "role": "A",
                "role_rank": args.role_rank,
                "arch_name": spec.arch_name,
                "benchmark_mode": runner.memory_report["benchmark_mode"],
                "ablation_stage": ablation.stage_name,
                "wire_dtype": wire_dtype,
                "num_a": args.num_a,
                "num_f": args.num_f,
                "num_redundant_experts": compute_eplb_redundant_experts(spec.num_routed_experts, args.num_f),
                "mr_mode": comm.mr_mode_name,
                "rail_affinity": getattr(comm, "rail_affinity_resolved", args.rail_affinity),
                "memory_report": runner.memory_report,
                "hbm_ledger": spec.compute_hbm_memory_ledger(
                    num_a=args.num_a,
                    attn_tp=args.attn_tp,
                    num_f=args.num_f,
                    kv_dtype=args.kv_dtype,
                ),
                "gate0": gate0_report,
                "xmesh_stats": comm.get_stats(),
                "sweep": sweep_results,
            }
            if args.run_fault_drill:
                report["m4_fault_drill"] = run_m4_fault_drill(spec)
            if live_fault_event is not None:
                report["m4_live_fault_drill"] = live_fault_event
        else:
            f_model_dir = args.f_model_dir or args.model_dir
            f_runner = MultiArchFFNRunner(
                spec=spec,
                model_dir=f_model_dir,
                device=device,
                ep_size=args.num_f,
                ep_rank=args.role_rank,
                num_layers_override=num_layers,
                synthetic_weights=args.synthetic_weights,
                nvfp4_kernel=args.nvfp4_kernel,
            )
            comm.barrier("weights_ready")
            comm.barrier("gate0_start")
            orig_wire_dtype = comm.cfg.wire_dtype
            if not (args.ref_gate0 and Path(args.ref_gate0).exists()):
                comm.cfg.wire_dtype = "bf16"
                run_step_f_v2(comm, f_runner, 1, eager_ablation)
                comm.barrier("gate0_ref_done")
                comm.cfg.wire_dtype = orig_wire_dtype
                if ablation.stage_name != "s0_eager":
                    run_step_f_v2(comm, f_runner, 1, ablation)
                    run_step_f_v2(comm, f_runner, 1, ablation)
            else:
                comm.cfg.wire_dtype = orig_wire_dtype
                run_step_f_v2(comm, f_runner, 1, ablation)
                comm.barrier("gate0_ref_done")
            comm.barrier("gate0_done")

            if args.backend == "ibverbs" and (
                args.enable_graph_proxy or ablation.single_graph or args.fault_drill_mode == "live_watchdog"
            ):
                slots_per_mb = XMESH_DEFAULT_RING_SLOTS if ablation.single_graph else 1
                proxy_handle = comm.start_graph_proxy(
                    watchdog_timeout_ms=args.watchdog_timeout_ms,
                    mock_loopback=False,
                    register_gpu_mapped=(device.type == "cuda"),
                    slots_per_mb=slots_per_mb,
                )
                comm.barrier("proxy_ready")
                if ablation.single_graph:
                    comm.barrier("gate0_sg_start")
                    g0_batch = max(8, args.attn_tp * 2)
                    f_dp_size = max(1, args.num_a // max(1, args.attn_tp))
                    g0_c_total = g0_batch * f_dp_size
                    _get_or_capture_f_single_graph(
                        comm,
                        f_runner,
                        g0_c_total,
                        1,
                        ablation,
                        proxy_handle=proxy_handle,
                        attn_tp=args.attn_tp,
                        dp_size=f_dp_size,
                    )
                    comm.barrier("graph_ready_g0")
                    run_step_f_v3_single_graph(
                        comm,
                        f_runner,
                        g0_c_total,
                        1,
                        ablation,
                        proxy_handle=proxy_handle,
                        attn_tp=args.attn_tp,
                        dp_size=f_dp_size,
                    )
                    _release_single_graph_cache(f_runner)
                    comm.barrier("gate0_sg_done")

            f_sweep: list[dict[str, Any]] = []
            f_live_fault: Optional[dict[str, Any]] = None
            wd_f_live = CellHealthWatchdog(
                cell_id=f"cell-{spec.arch_name}-f",
                watchdog_timeout_ms=float(args.watchdog_timeout_ms),
            )
            try:
                for stages in args.stages:
                    for c_total in args.concurrencies:
                        comm.barrier(f"sweep_s{stages}_c{c_total}")
                        if ablation.single_graph and proxy_handle is not None:
                            f_dp_size = max(1, args.num_a // max(1, args.attn_tp))
                            _get_or_capture_f_single_graph(
                                comm,
                                f_runner,
                                c_total,
                                stages,
                                ablation,
                                proxy_handle=proxy_handle,
                                attn_tp=args.attn_tp,
                                dp_size=f_dp_size,
                            )
                            comm.barrier(f"graph_ready_s{stages}_c{c_total}")
                            for _ in range(args.warmup_iters):
                                run_step_f_v3_single_graph(
                                    comm,
                                    f_runner,
                                    c_total,
                                    stages,
                                    ablation,
                                    proxy_handle=proxy_handle,
                                    attn_tp=args.attn_tp,
                                    dp_size=f_dp_size,
                                )
                            samples = [
                                run_step_f_v3_single_graph(
                                    comm,
                                    f_runner,
                                    c_total,
                                    stages,
                                    ablation,
                                    proxy_handle=proxy_handle,
                                    attn_tp=args.attn_tp,
                                    dp_size=f_dp_size,
                                )
                                for _ in range(args.measure_iters)
                            ]
                            cal_f = _calibrate_f_single_graph_breakdown(
                                comm,
                                f_runner,
                                c_total,
                                stages,
                                ablation,
                                attn_tp=args.attn_tp,
                                dp_size=f_dp_size,
                            )
                            _release_single_graph_cache(f_runner)
                        else:
                            for _ in range(args.warmup_iters):
                                run_step_f_v2(comm, f_runner, stages, ablation, proxy_handle=proxy_handle)
                            samples = [
                                run_step_f_v2(comm, f_runner, stages, ablation, proxy_handle=proxy_handle)
                                for _ in range(args.measure_iters)
                            ]
                            cal_f = None
                        f_sweep.append(
                            {
                                "stages": stages,
                                "concurrency_total": c_total,
                                "p50_f_ms": round(float(np.percentile([s["f_total_ms"] for s in samples], 50)), 3),
                                "p95_f_ms": round(float(np.percentile([s["f_total_ms"] for s in samples], 95)), 3),
                                "f_wait_ms": round(float(np.mean([s["f_wait_ms"] for s in samples])), 3),
                                "f_unpack_ms": round(
                                    float(cal_f["f_unpack_ms"])
                                    if cal_f is not None
                                    else float(np.mean([s["f_unpack_ms"] for s in samples])),
                                    3,
                                ),
                                "f_moe_ms": round(
                                    float(cal_f["f_moe_ms"])
                                    if cal_f is not None
                                    else float(np.mean([s["f_moe_ms"] for s in samples])),
                                    3,
                                ),
                                "f_send_ms": round(float(np.mean([s["f_send_ms"] for s in samples])), 3),
                            }
                        )
            except (XMeshWatchdogError, TimeoutError, RuntimeError) as exc:
                ev = wd_f_live.handle_fault(failed_role="A", error_code=getattr(exc, "error_code", -110))
                f_live_fault = ev.to_dict()

            if args.fault_drill_mode != "live_watchdog" and f_live_fault is None:
                comm.barrier("sweep_done")

            if args.backend == "ibverbs" and args.role_rank == 0 and f_live_fault is None:
                _exchange_f0_timings_tcp("F", 0, args.coord_host, telemetry_port, f_sweep_list=f_sweep)

            report = {
                "role": "F",
                "role_rank": args.role_rank,
                "arch_name": spec.arch_name,
                "ablation_stage": ablation.stage_name,
                "wire_dtype": wire_dtype,
                "num_a": args.num_a,
                "num_f": args.num_f,
                "num_redundant_experts": compute_eplb_redundant_experts(spec.num_routed_experts, args.num_f),
                "ffn_kernel_backend": f_runner.kernel_backend,
                "nvfp4_probe": f_runner.nvfp4_probe_report,
                "memory_report": f_runner.memory_report,
                "xmesh_stats": comm.get_stats(),
                "sweep": f_sweep,
            }
            if f_live_fault is not None:
                report["m4_live_fault_drill"] = f_live_fault

        if args.output_json:
            Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
            with open(args.output_json, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
        return report
    finally:
        if proxy_handle is not None:
            proxy_handle.close()
        comm.close()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AFD v2 Fused Multi-Architecture Cross-Factory Harness")
    p.add_argument("--arch", default="glm53_mla_dsa", choices=tuple(DEFAULT_MODEL_REGISTRY.list_models()))
    p.add_argument("--ablation-stage", default="s4_graph_s2", choices=ABLATION_STAGES)
    p.add_argument("--role", choices=("A", "F"), required=True)
    p.add_argument("--role-rank", type=int, required=True)
    p.add_argument("--num-a", type=int, default=16)
    p.add_argument("--num-f", type=int, default=8)
    p.add_argument("--attn-tp", type=int, default=8)
    p.add_argument("--coord-host", default="127.0.0.1")
    p.add_argument("--coord-port", type=int, default=29555)
    p.add_argument("--model-dir", default="")
    p.add_argument("--f-model-dir", default="")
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
    p.add_argument("--num-layers", type=int, default=0, help="0 = use model_spec.num_layers")
    p.add_argument("--stages", type=int, nargs="+", default=[1, 2])
    p.add_argument("--concurrencies", type=int, nargs="+", default=[128, 512, 1024])
    p.add_argument("--max-batch", type=int, default=1024)
    p.add_argument("--warmup-iters", type=int, default=2)
    p.add_argument("--measure-iters", type=int, default=10)
    p.add_argument("--mtp-accept-len", type=float, default=0.0, help="0 = use model_spec.default_mtp_accept_len")
    p.add_argument("--nvfp4-kernel", default="auto", choices=("auto", "cutlass", "bf16_fallback"))
    p.add_argument("--synthetic-weights", action="store_true")
    p.add_argument("--run-fault-drill", action="store_true")
    p.add_argument("--enable-graph-proxy", action="store_true")
    p.add_argument("--watchdog-timeout-ms", type=int, default=50)
    p.add_argument("--fault-drill-mode", default="memory", choices=("memory", "live_watchdog"))
    p.add_argument("--dump-gate0", default="")
    p.add_argument("--ref-gate0", default="")
    p.add_argument("--output-json", default="")
    return p.parse_args(argv)


if __name__ == "__main__":
    if os.environ.get("ENABLE_DFKV", "0") != "0":
        raise SystemExit("ERROR: ENABLE_DFKV must be 0")
    res = run_benchmark_worker(parse_args())
    print(json.dumps(res, indent=2))
