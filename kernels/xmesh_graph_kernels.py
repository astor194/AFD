#!/usr/bin/env python3
"""
Static, Zero-Sync, CUDAGraph/HIPGraph-Capturable AFD Communication & Quantization Kernels (v2).

Provides dual Triton (CUDA + ROCm portable) and pure PyTorch static-tensor
implementations (plus a NumPy reference backend when PyTorch is absent) for:
  1. xmesh_a_pack_dispatch      : A-side pack + optional Blockwise-128 FP8 e4m3fn quant
  2. xmesh_f_unpack_permute     : F-side static unpack + LUT bucket permute (tail sentinel = -1)
  3. xmesh_f_pack_combine       : F-side reduce + pack + optional Blockwise-128 FP8 e4m3fn quant
  4. xmesh_a_combine_scatter_add: A-side unpack + scatter_add into residual stream
  5. xmesh_gpu_ring_doorbell    : Graph-capturable mapped-host doorbell trigger
  6. xmesh_gpu_wait_ready       : Graph-capturable mapped-host ready_seq wait + error_code check

Design invariants:
  - ZERO torch.nonzero(), ZERO .item(), ZERO argsort(), ZERO Python expert-ID loops,
    ZERO dynamic tensor allocations inside hot graph-capturable paths.
  - Blockwise-128 FP8 uses IEEE OCP float8_e4m3fn bit layout directly on BOTH AMD ROCm
    and NVIDIA CUDA (zero F-side fnuz->fn conversion overhead).
  - Exact wire sizes for GLM-5.3 (H=6144, meta=68B dispatch / 0B combine):
      BF16      : Dispatch 12,356 B/tok | Combine 12,288 B/tok
      FP8_BLK128: Dispatch  6,404 B/tok | Combine  6,336 B/tok (-48.2% / -48.4%)
"""

from __future__ import annotations

import ctypes
import os
import sys
import time
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import torch

    HAS_TORCH = True
except ImportError:  # pragma: no cover - CPU dev boxes without PyTorch
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

_IS_ROCM = bool(HAS_TORCH and getattr(getattr(torch, "version", None), "hip", None))
_HAS_TRITON_E4B8 = False
try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
    _HAS_TRITON_E4B8 = hasattr(tl, "float8e4b8")
except ImportError:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

XMESH_WIRE_BF16 = 0
XMESH_WIRE_FP8_BLK128 = 1
XMESH_FP8_BLOCK_SIZE = 128

XMESH_OP_DISPATCH = 0
XMESH_OP_COMBINE = 1

_FP8_E4M3FN_MAX = 448.0


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def get_wire_act_bytes_per_token(wire_dtype: int, hidden_size: int) -> int:
    """Activation bytes per token (payload + fp32 blockwise-128 scales if FP8)."""
    if wire_dtype == XMESH_WIRE_FP8_BLK128:
        num_blocks = (hidden_size + XMESH_FP8_BLOCK_SIZE - 1) // XMESH_FP8_BLOCK_SIZE
        return hidden_size + num_blocks * 4
    if wire_dtype == XMESH_WIRE_BF16:
        return hidden_size * 2
    raise ValueError(f"unsupported wire_dtype={wire_dtype}")


def get_wire_token_stride(
    wire_dtype: int,
    hidden_size: int,
    meta_ints_per_token: int = 0,
) -> int:
    """Exact byte stride per token in the v2 row-interleaved wire format."""
    return get_wire_act_bytes_per_token(wire_dtype, hidden_size) + int(meta_ints_per_token) * 4


# =============================================================================
# Bit-exact OCP float8_e4m3fn <-> float32 / bfloat16 conversion (CPU + PyTorch)
# =============================================================================

def _np_f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Convert float32 array to IEEE bfloat16 uint16 bits (round-to-nearest-even)."""
    x32 = np.ascontiguousarray(x, dtype=np.float32)
    u32 = x32.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)


def _np_bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Convert IEEE bfloat16 uint16 bits to float32."""
    return (np.ascontiguousarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def _np_f32_to_e4m3fn_u8(x: np.ndarray) -> np.ndarray:
    """
    Bit-exact IEEE float32 -> OCP float8_e4m3fn (bias=7, max=448.0, no Inf) uint8.
    Produces identical bytes on x86, ARM, CUDA, and ROCm.
    """
    f32 = np.clip(np.ascontiguousarray(x, dtype=np.float32), -_FP8_E4M3FN_MAX, _FP8_E4M3FN_MAX)
    u32 = f32.view(np.uint32)
    sign = ((u32 >> np.uint32(24)) & np.uint32(0x80)).astype(np.uint8)
    abs_u32 = u32 & np.uint32(0x7FFFFFFF)

    exp = (abs_u32 >> np.uint32(23)) & np.uint32(0xFF)
    mant = abs_u32 & np.uint32(0x7FFFFF)

    # Normal path: exp >= 121 (|v| >= 2^-6)
    new_exp = exp.astype(np.int32) - 120
    mant3 = (mant >> np.uint32(20)).astype(np.int32)
    rem = mant & np.uint32(0xFFFFF)
    round_up = (rem > np.uint32(0x80000)) | ((rem == np.uint32(0x80000)) & ((mant3 & 1) != 0))
    mant3 = mant3 + round_up.astype(np.int32)
    carry = mant3 >= 8
    mant3 = np.where(carry, 0, mant3)
    new_exp = np.where(carry, new_exp + 1, new_exp)

    # Clamp max finite to exp=15, mant=6 (0x7E -> 448.0)
    over = (new_exp > 15) | ((new_exp == 15) & (mant3 >= 7))
    new_exp = np.where(over, 15, new_exp)
    mant3 = np.where(over, 6, mant3)
    normal_byte = sign | ((new_exp.clip(0, 15) << 3) | (mant3.clip(0, 7))).astype(np.uint8)

    # Subnormal path: |v| < 2^-6 -> round abs(f32) * 512.0 to nearest even int in 0..8
    abs_f32 = np.abs(f32)
    scaled_sub = abs_f32 * np.float32(512.0)
    sub_int = np.rint(scaled_sub).astype(np.int32)
    sub_byte = np.where(
        sub_int >= 8,
        sign | np.uint8(0x08),
        sign | sub_int.clip(0, 7).astype(np.uint8),
    ).astype(np.uint8)

    is_zero = abs_u32 == np.uint32(0)
    is_normal = exp >= np.uint32(121)
    out = np.where(is_normal, normal_byte, sub_byte)
    out = np.where(is_zero, sign, out)
    return out.astype(np.uint8)


def _np_e4m3fn_u8_to_f32(b: np.ndarray) -> np.ndarray:
    """Bit-exact OCP float8_e4m3fn uint8 -> float32."""
    u = np.ascontiguousarray(b, dtype=np.uint8).astype(np.uint32)
    sign = (u & np.uint32(0x80)) << np.uint32(24)
    exp = (u >> np.uint32(3)) & np.uint32(0x0F)
    mant = u & np.uint32(0x07)

    # Subnormal / zero
    sub_val = mant.astype(np.float32) * np.float32(2.0 ** -9)
    sub_f32 = np.where((u & np.uint32(0x80)) != 0, -sub_val, sub_val)

    # Normal
    norm_u32 = sign | ((exp + np.uint32(120)) << np.uint32(23)) | (mant << np.uint32(20))
    norm_f32 = norm_u32.view(np.float32)

    is_nan = (exp == np.uint32(15)) & (mant == np.uint32(7))
    out = np.where(exp == np.uint32(0), sub_f32, norm_f32)
    out = np.where(is_nan, np.float32(float("nan")), out)
    return out.astype(np.float32)


def _torch_f32_to_e4m3fn_u8(x: "torch.Tensor") -> "torch.Tensor":
    """
    Pure PyTorch static OCP float8_e4m3fn uint8 encoder (zero ROCm fnuz ambiguity).
    """
    f32 = x.to(torch.float32).clamp(-_FP8_E4M3FN_MAX, _FP8_E4M3FN_MAX).contiguous()
    u32 = f32.view(torch.int32)
    sign = ((u32 >> 24) & 0x80).to(torch.uint8)
    abs_u32 = u32 & 0x7FFFFFFF
    exp = (abs_u32 >> 23) & 0xFF
    mant = abs_u32 & 0x7FFFFF

    new_exp = exp - 120
    mant3 = mant >> 20
    rem = mant & 0xFFFFF
    round_up = (rem > 0x80000) | ((rem == 0x80000) & ((mant3 & 1) != 0))
    mant3 = mant3 + round_up.to(torch.int32)
    carry = mant3 >= 8
    mant3 = torch.where(carry, torch.zeros_like(mant3), mant3)
    new_exp = torch.where(carry, new_exp + 1, new_exp)

    over = (new_exp > 15) | ((new_exp == 15) & (mant3 >= 7))
    new_exp = torch.where(over, torch.full_like(new_exp, 15), new_exp)
    mant3 = torch.where(over, torch.full_like(mant3, 6), mant3)
    normal_byte = sign | (((new_exp.clamp(0, 15) << 3) | mant3.clamp(0, 7)).to(torch.uint8))

    sub_int = torch.round(f32.abs() * 512.0).to(torch.int32)
    sub_byte = torch.where(
        sub_int >= 8,
        sign | torch.tensor(0x08, dtype=torch.uint8, device=f32.device),
        sign | sub_int.clamp(0, 7).to(torch.uint8),
    )

    is_zero = abs_u32 == 0
    is_normal = exp >= 121
    out = torch.where(is_normal, normal_byte, sub_byte)
    out = torch.where(is_zero, sign, out)
    return out


def _torch_e4m3fn_u8_to_f32(b: "torch.Tensor") -> "torch.Tensor":
    """Pure PyTorch static OCP float8_e4m3fn uint8 -> float32 decoder."""
    u = b.to(torch.int32)
    sign = (u & 0x80) << 24
    exp = (u >> 3) & 0x0F
    mant = u & 0x07

    sub_val = mant.to(torch.float32) * (2.0 ** -9)
    sub_f32 = torch.where((u & 0x80) != 0, -sub_val, sub_val)

    norm_i32 = sign | ((exp + 120) << 23) | (mant << 20)
    norm_f32 = norm_i32.view(torch.float32)

    out = torch.where(exp == 0, sub_f32, norm_f32)
    return out


def quantize_fp8_e4m3fn_blk128(
    x: Any,
    block_size: int = XMESH_FP8_BLOCK_SIZE,
) -> Tuple[Any, Any]:
    """
    Quantize [..., H] tensor/array into Blockwise-128 OCP float8_e4m3fn uint8 + float32 scales.
    Returns (q_u8 [..., H], scales_f32 [..., ceil(H / block_size)]).
    """
    if HAS_TORCH and isinstance(x, torch.Tensor):
        orig_shape = x.shape
        H = orig_shape[-1]
        n_blk = (H + block_size - 1) // block_size
        pad = n_blk * block_size - H
        x_f32 = x.to(torch.float32).reshape(-1, H)
        if pad > 0:
            x_f32 = torch.nn.functional.pad(x_f32, (0, pad), value=0.0)
        x_blk = x_f32.view(-1, n_blk, block_size)
        amax = x_blk.abs().amax(dim=-1)
        scales = (amax / _FP8_E4M3FN_MAX).clamp(min=1e-12)
        scaled = x_blk / scales.unsqueeze(-1)
        q_blk = _torch_f32_to_e4m3fn_u8(scaled).view(-1, n_blk * block_size)
        if pad > 0:
            q_blk = q_blk[:, :H]
        return q_blk.reshape(orig_shape), scales.reshape(*orig_shape[:-1], n_blk)

    arr = np.asarray(x, dtype=np.float32)
    orig_shape = arr.shape
    H = orig_shape[-1]
    n_blk = (H + block_size - 1) // block_size
    pad = n_blk * block_size - H
    x_2d = arr.reshape(-1, H)
    if pad > 0:
        x_2d = np.pad(x_2d, ((0, 0), (0, pad)), mode="constant", constant_values=0.0)
    x_blk = x_2d.reshape(-1, n_blk, block_size)
    amax = np.max(np.abs(x_blk), axis=-1)
    scales = np.maximum(amax / np.float32(_FP8_E4M3FN_MAX), np.float32(1e-12)).astype(np.float32)
    scaled = x_blk / scales[..., None]
    q_blk = _np_f32_to_e4m3fn_u8(scaled).reshape(-1, n_blk * block_size)
    if pad > 0:
        q_blk = q_blk[:, :H]
    return q_blk.reshape(orig_shape), scales.reshape(*orig_shape[:-1], n_blk)


def dequantize_fp8_e4m3fn_blk128(
    q_u8: Any,
    scales_f32: Any,
    block_size: int = XMESH_FP8_BLOCK_SIZE,
) -> Any:
    """Dequantize Blockwise-128 OCP float8_e4m3fn uint8 + float32 scales to float32."""
    if HAS_TORCH and isinstance(q_u8, torch.Tensor):
        orig_shape = q_u8.shape
        H = orig_shape[-1]
        n_blk = (H + block_size - 1) // block_size
        pad = n_blk * block_size - H
        f32 = _torch_e4m3fn_u8_to_f32(q_u8).reshape(-1, H)
        if pad > 0:
            f32 = torch.nn.functional.pad(f32, (0, pad), value=0.0)
        sc = scales_f32.to(torch.float32).reshape(-1, n_blk, 1)
        out = (f32.view(-1, n_blk, block_size) * sc).view(-1, n_blk * block_size)
        if pad > 0:
            out = out[:, :H]
        return out.reshape(orig_shape)

    q_arr = np.asarray(q_u8, dtype=np.uint8)
    s_arr = np.asarray(scales_f32, dtype=np.float32)
    orig_shape = q_arr.shape
    H = orig_shape[-1]
    n_blk = (H + block_size - 1) // block_size
    pad = n_blk * block_size - H
    f32 = _np_e4m3fn_u8_to_f32(q_arr).reshape(-1, H)
    if pad > 0:
        f32 = np.pad(f32, ((0, 0), (0, pad)), mode="constant", constant_values=0.0)
    sc = s_arr.reshape(-1, n_blk, 1)
    out = (f32.reshape(-1, n_blk, block_size) * sc).reshape(-1, n_blk * block_size)
    if pad > 0:
        out = out[:, :H]
    return out.reshape(orig_shape)


# =============================================================================
# Triton GPU Kernels (portable across NVIDIA CUDA & AMD ROCm/HIP)
# =============================================================================

if HAS_TRITON:

    @triton.jit
    def _triton_f32_to_e4m3fn_u8(x):
        f32 = tl.minimum(tl.maximum(x.to(tl.float32), -448.0), 448.0)
        u32 = f32.to(tl.uint32, bitcast=True)
        sign = ((u32 >> 24) & 0x80).to(tl.uint8)
        abs_u32 = u32 & 0x7FFFFFFF
        exp = ((abs_u32 >> 23) & 0xFF).to(tl.int32)
        mant = abs_u32 & 0x7FFFFF

        new_exp = exp - 120
        mant3 = (mant >> 20).to(tl.int32)
        rem = mant & 0xFFFFF
        round_up = (rem > 0x80000) | ((rem == 0x80000) & ((mant3 & 1) != 0))
        mant3 = mant3 + round_up.to(tl.int32)
        carry = mant3 >= 8
        mant3 = tl.where(carry, 0, mant3)
        new_exp = tl.where(carry, new_exp + 1, new_exp)

        over = (new_exp > 15) | ((new_exp == 15) & (mant3 >= 7))
        new_exp = tl.where(over, 15, new_exp)
        mant3 = tl.where(over, 6, mant3)
        normal_byte = sign | (((tl.maximum(tl.minimum(new_exp, 15), 0) << 3) | tl.minimum(mant3, 7)).to(tl.uint8))

        # Round-to-nearest-even for subnormals: |f32| * 512.0
        abs_f = tl.abs(f32)
        scaled_sub = abs_f * 512.0
        fl = tl.floor(scaled_sub)
        frac = scaled_sub - fl
        fl_i = fl.to(tl.int32)
        up = (frac > 0.5) | ((frac == 0.5) & ((fl_i & 1) != 0))
        sub_i = fl_i + up.to(tl.int32)
        sub_byte = tl.where(sub_i >= 8, sign | 0x08, sign | tl.minimum(sub_i, 7).to(tl.uint8))

        out = tl.where(exp >= 121, normal_byte, sub_byte)
        out = tl.where(abs_u32 == 0, sign, out)
        return out

    @triton.jit
    def _triton_e4m3fn_u8_to_f32(b):
        u = b.to(tl.uint32)
        sign = (u & 0x80) << 24
        exp = (u >> 3) & 0x0F
        mant = u & 0x07
        sub_val = mant.to(tl.float32) * (1.0 / 512.0)
        sub_f32 = tl.where((u & 0x80) != 0, -sub_val, sub_val)
        norm_u32 = sign | ((exp + 120) << 23) | (mant << 20)
        norm_f32 = norm_u32.to(tl.float32, bitcast=True)
        return tl.where(exp == 0, sub_f32, norm_f32)

    @triton.jit
    def _a_pack_dispatch_triton_kernel(
        hidden_ptr,          # bf16/fp16/fp32 [B_max, H]
        topk_ids_ptr,        # int32 [B_max, K]
        topk_w_ptr,          # float32 [B_max, K]
        e2f_ptr,             # int32 [E]
        send_buf_ptr,        # uint8 [..., F, slot_bytes] (offset to mb_id already added)
        peer_tokens_ptr,     # int32 [F] (must be zeroed before launch)
        tok_to_pos_ptr,      # int32 [B_max, F]
        stride_h_row,        # hidden_states.stride(0) in elements
        slot_bytes,          # bytes per peer slot
        tok_wire_stride,     # bytes per token on wire
        num_experts,
        hidden_size,
        num_f,
        K: tl.constexpr,
        K_PAD: tl.constexpr,
        WIRE_DTYPE: tl.constexpr,
        NUM_BLK: tl.constexpr,
        USE_HW_FNUZ: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_f = tl.program_id(1)

        k_offs = tl.arange(0, K_PAD)
        k_mask = k_offs < K
        eids = tl.load(topk_ids_ptr + pid_t * K + k_offs, mask=k_mask, other=-1)
        ws = tl.load(topk_w_ptr + pid_t * K + k_offs, mask=k_mask, other=0.0)

        valid = k_mask & (eids >= 0) & (eids < num_experts)
        safe_eids = tl.where(valid, eids, 0)
        target_f = tl.load(e2f_ptr + safe_eids, mask=valid, other=-1)
        local_match = valid & (target_f == pid_f)
        hit_count = tl.sum(local_match.to(tl.int32), axis=0)

        if hit_count == 0:
            tl.store(tok_to_pos_ptr + pid_t * num_f + pid_f, -1)
            return

        pos = tl.atomic_add(peer_tokens_ptr + pid_f, 1)
        tl.store(tok_to_pos_ptr + pid_t * num_f + pid_f, pos)

        dst_base = send_buf_ptr + pid_f.to(tl.int64) * slot_bytes + pos.to(tl.int64) * tok_wire_stride
        src_row = hidden_ptr + pid_t.to(tl.int64) * stride_h_row

        if WIRE_DTYPE == 0:
            # BF16: copy 128 elements per step as uint16
            for b_idx in range(0, NUM_BLK):
                offs = b_idx * 128 + tl.arange(0, 128)
                m = offs < hidden_size
                vals = tl.load(src_row + offs, mask=m, other=0.0).to(tl.bfloat16)
                u16 = vals.to(tl.uint16, bitcast=True)
                dst_u16 = (dst_base + b_idx * 128 * 2).to(tl.pointer_type(tl.uint16))
                tl.store(dst_u16 + tl.arange(0, 128), u16, mask=m)
            act_bytes = hidden_size * 2
        else:
            # FP8_BLK128: quantize 128-element blocks to IEEE e4m3fn + fp32 scales
            for b_idx in range(0, NUM_BLK):
                offs = b_idx * 128 + tl.arange(0, 128)
                m = offs < hidden_size
                vals = tl.load(src_row + offs, mask=m, other=0.0).to(tl.float32)
                amax = tl.max(tl.abs(vals), axis=0)
                scale = tl.maximum(amax / 448.0, 1e-12)
                if USE_HW_FNUZ:
                    # gfx942 native e4m3fnuz (bias=8): 0.5*clamp(x,-448,448) is bit-exact IEEE e4m3fn (bias=7)
                    q_f = tl.minimum(tl.maximum(vals / scale, -448.0), 448.0) * 0.5
                    q_u8 = q_f.to(tl.float8e4b8).to(tl.uint8, bitcast=True)
                else:
                    q_u8 = _triton_f32_to_e4m3fn_u8(vals / scale)
                tl.store(dst_base + offs, q_u8, mask=m)
                scale_ptr = (dst_base + hidden_size + b_idx * 4).to(tl.pointer_type(tl.float32))
                tl.store(scale_ptr, scale)
            act_bytes = hidden_size + NUM_BLK * 4

        meta_i32 = (dst_base + act_bytes).to(tl.pointer_type(tl.int32))
        tl.store(meta_i32, pid_t)
        masked_ids = tl.where(local_match, eids, -1)
        masked_ws = tl.where(local_match, ws, 0.0)
        w_bits = masked_ws.to(tl.int32, bitcast=True)
        tl.store(meta_i32 + 1 + k_offs, masked_ids, mask=k_mask)
        tl.store(meta_i32 + 1 + K + k_offs, w_bits, mask=k_mask)

    @triton.jit
    def _a_pack_dispatch_v2_triton_kernel(
        hidden_ptr,          # bf16/fp16/fp32 [B_max, H]
        topk_ids_ptr,        # int32 [B_max, K]
        topk_w_ptr,          # float32 [B_max, K]
        e2f_ptr,             # int32 [E]
        send_buf_ptr,        # uint8 [F, slot_bytes]
        peer_tokens_ptr,     # int32 [F] (overwritten deterministically; no pre-zero needed)
        tok_to_pos_ptr,      # int32 [B_max, F]
        stride_h_row,
        slot_bytes,
        tok_wire_stride,
        num_experts,
        hidden_size,
        B_max,
        B_PAD: tl.constexpr,
        K: tl.constexpr,
        K_PAD: tl.constexpr,
        NUM_F: tl.constexpr,
        WIRE_DTYPE: tl.constexpr,
        NUM_BLK: tl.constexpr,
        USE_HW_FNUZ: tl.constexpr,
    ):
        """R19 Step 1A 2D-parallel A-side pack+quant kernel for decode batches (B_max <= 64).

        Grid = (B_max, NUM_BLK + 1):
          - b_idx in [0, NUM_BLK): quantize each 128-elem block ONCE (native gfx942 float8e4b8
            when USE_HW_FNUZ=1) and scatter to all hit F peers using deterministic zero-atomic
            prefix-sum positions.
          - b_idx == NUM_BLK: write tok_to_pos, per-peer routing metadata, and (pid_t==0) peer_tokens.
        """
        pid_t = tl.program_id(0)
        b_idx = tl.program_id(1)

        t_offs = tl.arange(0, B_PAD)
        k_offs = tl.arange(0, K_PAD)
        t_mask = t_offs < B_max
        k_mask = k_offs < K
        bk_mask = t_mask[:, None] & k_mask[None, :]

        eids_bk = tl.load(topk_ids_ptr + t_offs[:, None] * K + k_offs[None, :], mask=bk_mask, other=-1)
        valid_bk = bk_mask & (eids_bk >= 0) & (eids_bk < num_experts)
        tf_bk = tl.load(e2f_ptr + tl.where(valid_bk, eids_bk, 0), mask=valid_bk, other=-1)

        before_mask = t_offs < pid_t
        self_mask = t_offs == pid_t

        if b_idx < NUM_BLK:
            src_row = hidden_ptr + pid_t.to(tl.int64) * stride_h_row
            h_lanes = tl.arange(0, 128)
            offs = b_idx * 128 + h_lanes
            m = offs < hidden_size
            if WIRE_DTYPE == 0:
                vals_u16 = tl.load(src_row + offs, mask=m, other=0.0).to(tl.bfloat16).to(tl.uint16, bitcast=True)
                for f in tl.static_range(0, NUM_F):
                    hit_b = tl.max((valid_bk & (tf_bk == f)).to(tl.int32), axis=1)
                    is_hit = tl.sum(tl.where(self_mask, hit_b, 0), axis=0)
                    if is_hit != 0:
                        pos = tl.sum(tl.where(before_mask, hit_b, 0), axis=0)
                        dst_base = send_buf_ptr + tl.full([], f, tl.int64) * slot_bytes + pos.to(tl.int64) * tok_wire_stride
                        dst_u16 = (dst_base + b_idx * 128 * 2).to(tl.pointer_type(tl.uint16))
                        tl.store(dst_u16 + h_lanes, vals_u16, mask=m)
            else:
                vals = tl.load(src_row + offs, mask=m, other=0.0).to(tl.float32)
                amax = tl.max(tl.abs(vals), axis=0)
                scale = tl.maximum(amax / 448.0, 1e-12)
                if USE_HW_FNUZ:
                    q_f = tl.minimum(tl.maximum(vals / scale, -448.0), 448.0) * 0.5
                    q_u8 = q_f.to(tl.float8e4b8).to(tl.uint8, bitcast=True)
                else:
                    q_u8 = _triton_f32_to_e4m3fn_u8(vals / scale)
                for f in tl.static_range(0, NUM_F):
                    hit_b = tl.max((valid_bk & (tf_bk == f)).to(tl.int32), axis=1)
                    is_hit = tl.sum(tl.where(self_mask, hit_b, 0), axis=0)
                    if is_hit != 0:
                        pos = tl.sum(tl.where(before_mask, hit_b, 0), axis=0)
                        dst_base = send_buf_ptr + tl.full([], f, tl.int64) * slot_bytes + pos.to(tl.int64) * tok_wire_stride
                        tl.store(dst_base + offs, q_u8, mask=m)
                        scale_ptr = (dst_base + hidden_size + b_idx * 4).to(tl.pointer_type(tl.float32))
                        tl.store(scale_ptr, scale)
        else:
            act_bytes = hidden_size * 2 if WIRE_DTYPE == 0 else (hidden_size + NUM_BLK * 4)
            cur_eids = tl.load(topk_ids_ptr + pid_t * K + k_offs, mask=k_mask, other=-1)
            cur_ws = tl.load(topk_w_ptr + pid_t * K + k_offs, mask=k_mask, other=0.0)
            cur_valid = k_mask & (cur_eids >= 0) & (cur_eids < num_experts)
            cur_tf = tl.load(e2f_ptr + tl.where(cur_valid, cur_eids, 0), mask=cur_valid, other=-1)
            for f in tl.static_range(0, NUM_F):
                hit_b = tl.max((valid_bk & (tf_bk == f)).to(tl.int32), axis=1)
                is_hit = tl.sum(tl.where(self_mask, hit_b, 0), axis=0)
                if is_hit != 0:
                    pos = tl.sum(tl.where(before_mask, hit_b, 0), axis=0)
                    tl.store(tok_to_pos_ptr + pid_t * NUM_F + f, pos)
                    dst_base = send_buf_ptr + tl.full([], f, tl.int64) * slot_bytes + pos.to(tl.int64) * tok_wire_stride
                    meta_i32 = (dst_base + act_bytes).to(tl.pointer_type(tl.int32))
                    tl.store(meta_i32, pid_t)
                    local_match = cur_valid & (cur_tf == f)
                    masked_ids = tl.where(local_match, cur_eids, -1)
                    masked_ws = tl.where(local_match, cur_ws, 0.0).to(tl.int32, bitcast=True)
                    tl.store(meta_i32 + 1 + k_offs, masked_ids, mask=k_mask)
                    tl.store(meta_i32 + 1 + K + k_offs, masked_ws, mask=k_mask)
                else:
                    tl.store(tok_to_pos_ptr + pid_t * NUM_F + f, -1)
                if pid_t == 0:
                    cnt_f = tl.sum(hit_b, axis=0)
                    tl.store(peer_tokens_ptr + f, cnt_f)

    @triton.jit
    def _a_fused_epilogue_pack_dispatch_triton_kernel(
        hidden_ptr,          # bf16/fp16/fp32 [B_max, H]
        residual_ptr,        # bf16/fp16/fp32 [B_max, H] (when HAS_RESIDUAL=1)
        shared_ptr,          # bf16/fp16/fp32 [B_max, H] (when HAS_SHARED=1)
        out_hidden_ptr,      # bf16/fp16/fp32 [B_max, H] (when HAS_OUT_HIDDEN=1)
        topk_ids_ptr,        # int32 [B_max, K]
        topk_w_ptr,          # float32 [B_max, K]
        e2f_ptr,             # int32 [E]
        send_buf_ptr,        # uint8 [..., F, slot_bytes] (offset to mb_id already added)
        peer_tokens_ptr,     # int32 [F] (must be zeroed before launch)
        tok_to_pos_ptr,      # int32 [B_max, F]
        stride_h_row,        # hidden_states.stride(0) in elements
        stride_res_row,      # residual.stride(0) in elements
        stride_sh_row,       # shared_output.stride(0) in elements
        stride_out_row,      # out_hidden.stride(0) in elements
        slot_bytes,          # bytes per peer slot
        tok_wire_stride,     # bytes per token on wire
        num_experts,
        hidden_size,
        num_f,
        residual_scale,
        shared_scale,
        K: tl.constexpr,
        K_PAD: tl.constexpr,
        WIRE_DTYPE: tl.constexpr,
        NUM_BLK: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
        HAS_SHARED: tl.constexpr,
        HAS_OUT_HIDDEN: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_f = tl.program_id(1)

        k_offs = tl.arange(0, K_PAD)
        k_mask = k_offs < K
        eids = tl.load(topk_ids_ptr + pid_t * K + k_offs, mask=k_mask, other=-1)
        ws = tl.load(topk_w_ptr + pid_t * K + k_offs, mask=k_mask, other=0.0)

        valid = k_mask & (eids >= 0) & (eids < num_experts)
        safe_eids = tl.where(valid, eids, 0)
        target_f = tl.load(e2f_ptr + safe_eids, mask=valid, other=-1)
        local_match = valid & (target_f == pid_f)
        hit_count = tl.sum(local_match.to(tl.int32), axis=0)

        if hit_count == 0:
            tl.store(tok_to_pos_ptr + pid_t * num_f + pid_f, -1)
            if not (HAS_OUT_HIDDEN and (pid_f == 0)):
                return
            pos = 0
        else:
            pos = tl.atomic_add(peer_tokens_ptr + pid_f, 1)
            tl.store(tok_to_pos_ptr + pid_t * num_f + pid_f, pos)

        dst_base = send_buf_ptr + pid_f.to(tl.int64) * slot_bytes + pos.to(tl.int64) * tok_wire_stride
        src_row = hidden_ptr + pid_t.to(tl.int64) * stride_h_row
        res_row = residual_ptr + pid_t.to(tl.int64) * stride_res_row
        sh_row = shared_ptr + pid_t.to(tl.int64) * stride_sh_row
        out_row = out_hidden_ptr + pid_t.to(tl.int64) * stride_out_row

        for b_idx in range(0, NUM_BLK):
            offs = b_idx * 128 + tl.arange(0, 128)
            m = offs < hidden_size
            vals = tl.load(src_row + offs, mask=m, other=0.0).to(tl.float32)
            if HAS_RESIDUAL:
                vals = vals + residual_scale * tl.load(res_row + offs, mask=m, other=0.0).to(tl.float32)
            if HAS_SHARED:
                vals = vals + shared_scale * tl.load(sh_row + offs, mask=m, other=0.0).to(tl.float32)
            if HAS_OUT_HIDDEN and (pid_f == 0):
                tl.store(out_row + offs, vals.to(out_row.dtype.element_ty), mask=m)
            if hit_count > 0:
                if WIRE_DTYPE == 0:
                    u16 = vals.to(tl.bfloat16).to(tl.uint16, bitcast=True)
                    dst_u16 = (dst_base + b_idx * 128 * 2).to(tl.pointer_type(tl.uint16))
                    tl.store(dst_u16 + tl.arange(0, 128), u16, mask=m)
                else:
                    amax = tl.max(tl.abs(vals), axis=0)
                    scale = tl.maximum(amax / 448.0, 1e-12)
                    q_u8 = _triton_f32_to_e4m3fn_u8(vals / scale)
                    tl.store(dst_base + offs, q_u8, mask=m)
                    scale_ptr = (dst_base + hidden_size + b_idx * 4).to(tl.pointer_type(tl.float32))
                    tl.store(scale_ptr, scale)

        if hit_count == 0:
            return

        act_bytes = hidden_size * 2 if WIRE_DTYPE == 0 else (hidden_size + NUM_BLK * 4)
        meta_i32 = (dst_base + act_bytes).to(tl.pointer_type(tl.int32))
        tl.store(meta_i32, pid_t)
        masked_ids = tl.where(local_match, eids, -1)
        masked_ws = tl.where(local_match, ws, 0.0)
        w_bits = masked_ws.to(tl.int32, bitcast=True)
        tl.store(meta_i32 + 1 + k_offs, masked_ids, mask=k_mask)
        tl.store(meta_i32 + 1 + K + k_offs, w_bits, mask=k_mask)

    @triton.jit
    def _f_unpack_stage1_triton_kernel(
        recv_buf_ptr,        # uint8 [A, slot_bytes]
        peer_tokens_ptr,     # int32 [A]
        peer_offsets_ptr,    # int32 [A]
        g2l_ptr,             # int32 [E]
        unique_x_ptr,        # bfloat16 [U_max, H]
        unique_e_ptr,        # int32 [U_max, K] (local slot or -1)
        unique_w_ptr,        # float32 [U_max, K]
        expert_counts_ptr,   # int32 [E_local]
        slot_bytes,
        tok_wire_stride,
        hidden_size,
        num_experts,
        U_max,
        K: tl.constexpr,
        K_PAD: tl.constexpr,
        WIRE_DTYPE: tl.constexpr,
        NUM_BLK: tl.constexpr,
    ):
        pid_a = tl.program_id(0)
        pos = tl.program_id(1)
        cnt_a = tl.load(peer_tokens_ptr + pid_a)
        if pos >= cnt_a:
            return

        u = tl.load(peer_offsets_ptr + pid_a) + pos
        if u >= U_max:
            return
        src_base = recv_buf_ptr + pid_a.to(tl.int64) * slot_bytes + pos.to(tl.int64) * tok_wire_stride
        dst_x = unique_x_ptr + u.to(tl.int64) * hidden_size

        if WIRE_DTYPE == 0:
            for b_idx in range(0, NUM_BLK):
                offs = b_idx * 128 + tl.arange(0, 128)
                m = offs < hidden_size
                src_u16 = (src_base + b_idx * 128 * 2).to(tl.pointer_type(tl.uint16))
                u16 = tl.load(src_u16 + tl.arange(0, 128), mask=m, other=0)
                bf = u16.to(tl.bfloat16, bitcast=True)
                tl.store(dst_x + offs, bf, mask=m)
            act_bytes = hidden_size * 2
        else:
            for b_idx in range(0, NUM_BLK):
                offs = b_idx * 128 + tl.arange(0, 128)
                m = offs < hidden_size
                q_u8 = tl.load(src_base + offs, mask=m, other=0)
                scale_ptr = (src_base + hidden_size + b_idx * 4).to(tl.pointer_type(tl.float32))
                scale = tl.load(scale_ptr)
                val_bf16 = (_triton_e4m3fn_u8_to_f32(q_u8) * scale).to(tl.bfloat16)
                tl.store(dst_x + offs, val_bf16, mask=m)
            act_bytes = hidden_size + NUM_BLK * 4

        meta_i32 = (src_base + act_bytes).to(tl.pointer_type(tl.int32))
        k_offs = tl.arange(0, K_PAD)
        k_mask = k_offs < K
        eids = tl.load(meta_i32 + 1 + k_offs, mask=k_mask, other=-1)
        w_bits = tl.load(meta_i32 + 1 + K + k_offs, mask=k_mask, other=0)
        ws = w_bits.to(tl.float32, bitcast=True)

        valid = k_mask & (eids >= 0) & (eids < num_experts)
        safe_eids = tl.where(valid, eids, 0)
        local_slot = tl.load(g2l_ptr + safe_eids, mask=valid, other=-1)
        local_slot = tl.where(valid, local_slot, -1)

        tl.store(unique_e_ptr + u * K + k_offs, local_slot, mask=k_mask)
        tl.store(unique_w_ptr + u * K + k_offs, tl.where(local_slot >= 0, ws, 0.0), mask=k_mask)
        tl.debug_barrier()

        # Atomic count per local expert (small K=2..8 loop inside CTA)
        for kk in range(0, K):
            ek = tl.load(unique_e_ptr + u * K + kk)
            if ek >= 0:
                tl.atomic_add(expert_counts_ptr + ek, 1)

    @triton.jit
    def _f_unpack_stage2_permute_triton_kernel(
        unique_x_ptr,        # bfloat16 [U_max, H]
        unique_e_ptr,        # int32 [U_max, K]
        unique_w_ptr,        # float32 [U_max, K]
        num_unique_ptr,      # int32 [1]
        expert_offsets_ptr,  # int32 [E_local]
        expert_cursors_ptr,  # int32 [E_local]
        out_x_ptr,           # bfloat16 [M_max, H]
        out_w_ptr,           # float32 [M_max]
        out_slot_ptr,        # int32 [M_max]
        out_tmap_ptr,        # int32 [M_max]
        out_token_row_map_ptr,  # int32 [U_max, K] (when HAS_TOKEN_ROW_MAP=1)
        out_overflow_ptr,    # int32 [1] (when HAS_OVERFLOW_COUNT=1)
        hidden_size,
        M_max,
        K: tl.constexpr,
        NUM_BLK: tl.constexpr,
        HAS_TOKEN_ROW_MAP: tl.constexpr,
        HAS_OVERFLOW_COUNT: tl.constexpr,
    ):
        u = tl.program_id(0)
        num_u = tl.load(num_unique_ptr)
        if u >= num_u:
            return
        src_x = unique_x_ptr + u.to(tl.int64) * hidden_size
        for kk in range(0, K):
            ek = tl.load(unique_e_ptr + u * K + kk)
            assigned_row = -1
            if ek >= 0:
                w = tl.load(unique_w_ptr + u * K + kk)
                base_off = tl.load(expert_offsets_ptr + ek)
                dst_row = base_off + tl.atomic_add(expert_cursors_ptr + ek, 1)
                if dst_row < M_max:
                    assigned_row = dst_row
                    tl.store(out_w_ptr + dst_row, w)
                    tl.store(out_slot_ptr + dst_row, ek)
                    tl.store(out_tmap_ptr + dst_row, u)
                    dst_x = out_x_ptr + dst_row.to(tl.int64) * hidden_size
                    for b_idx in range(0, NUM_BLK):
                        offs = b_idx * 128 + tl.arange(0, 128)
                        m = offs < hidden_size
                        vals = tl.load(src_x + offs, mask=m)
                        tl.store(dst_x + offs, vals, mask=m)
                else:
                    if HAS_OVERFLOW_COUNT:
                        tl.atomic_add(out_overflow_ptr, 1)
            if HAS_TOKEN_ROW_MAP:
                tl.store(out_token_row_map_ptr + u.to(tl.int64) * K + kk, assigned_row)

    @triton.jit
    def _f_unpack_direct_triton_kernel(
        recv_buf_ptr,        # uint8 [A, slot_bytes]
        peer_tokens_ptr,     # int32 [A]
        peer_offsets_ptr,    # int32 [A]
        g2l_ptr,             # int32 [E]
        unique_x_ptr,        # bfloat16 [U_max, H]
        unique_e_ptr,        # int32 [U_max, K] (local slot or sentinel_slot)
        unique_w_ptr,        # float32 [U_max, K]
        slot_bytes,
        tok_wire_stride,
        hidden_size,
        num_experts,
        sentinel_slot,
        U_max,
        K: tl.constexpr,
        K_PAD: tl.constexpr,
        WIRE_DTYPE: tl.constexpr,
        NUM_BLK: tl.constexpr,
    ):
        pid_a = tl.program_id(0)
        pos = tl.program_id(1)
        cnt_a = tl.load(peer_tokens_ptr + pid_a)
        if pos >= cnt_a:
            return
        u = tl.load(peer_offsets_ptr + pid_a) + pos
        if u >= U_max:
            return

        src_base = recv_buf_ptr + pid_a.to(tl.int64) * slot_bytes + pos.to(tl.int64) * tok_wire_stride
        dst_x = unique_x_ptr + u.to(tl.int64) * hidden_size

        if WIRE_DTYPE == 0:
            for b_idx in range(0, NUM_BLK):
                offs = b_idx * 128 + tl.arange(0, 128)
                m = offs < hidden_size
                src_u16 = (src_base + b_idx * 128 * 2).to(tl.pointer_type(tl.uint16))
                u16 = tl.load(src_u16 + tl.arange(0, 128), mask=m, other=0)
                bf = u16.to(tl.bfloat16, bitcast=True)
                tl.store(dst_x + offs, bf, mask=m)
            act_bytes = hidden_size * 2
        else:
            for b_idx in range(0, NUM_BLK):
                offs = b_idx * 128 + tl.arange(0, 128)
                m = offs < hidden_size
                q_u8 = tl.load(src_base + offs, mask=m, other=0)
                scale_ptr = (src_base + hidden_size + b_idx * 4).to(tl.pointer_type(tl.float32))
                scale = tl.load(scale_ptr)
                val_bf16 = (_triton_e4m3fn_u8_to_f32(q_u8) * scale).to(tl.bfloat16)
                tl.store(dst_x + offs, val_bf16, mask=m)
            act_bytes = hidden_size + NUM_BLK * 4

        meta_i32 = (src_base + act_bytes).to(tl.pointer_type(tl.int32))
        k_offs = tl.arange(0, K_PAD)
        k_mask = k_offs < K
        eids = tl.load(meta_i32 + 1 + k_offs, mask=k_mask, other=-1)
        w_bits = tl.load(meta_i32 + 1 + K + k_offs, mask=k_mask, other=0)
        ws = w_bits.to(tl.float32, bitcast=True)

        valid = k_mask & (eids >= 0) & (eids < num_experts)
        safe_eids = tl.where(valid, eids, 0)
        local_slot = tl.load(g2l_ptr + safe_eids, mask=valid, other=-1)
        local_slot = tl.where(valid & (local_slot >= 0), local_slot, sentinel_slot)

        tl.store(unique_e_ptr + u * K + k_offs, local_slot, mask=k_mask)
        tl.store(unique_w_ptr + u * K + k_offs, tl.where(local_slot != sentinel_slot, ws, 0.0), mask=k_mask)

    @triton.jit
    def _f_reduce_by_tmap_triton_kernel(
        out_rows_ptr,        # bf16/fp32 [M_max, H]
        row_tmap_ptr,        # int32 [M_max]
        row_slot_ptr,        # int32 [M_max]
        reduced_u_ptr,       # float32 [U_max, H] (must be zeroed before launch)
        stride_row,
        stride_u,
        hidden_size,
        U_max,
        BLOCK_H: tl.constexpr,
    ):
        r = tl.program_id(0)
        slot = tl.load(row_slot_ptr + r)
        if slot < 0:
            return
        u = tl.load(row_tmap_ptr + r)
        if u < 0 or u >= U_max:
            return
        pid_b = tl.program_id(1)
        offs = pid_b * BLOCK_H + tl.arange(0, BLOCK_H)
        m = offs < hidden_size
        vals = tl.load(out_rows_ptr + r.to(tl.int64) * stride_row + offs, mask=m, other=0.0).to(tl.float32)
        tl.atomic_add(reduced_u_ptr + u.to(tl.int64) * stride_u + offs, vals, mask=m)

    @triton.jit
    def _triton_f32_to_e2m1_nibble(v):
        """Round float32 value to 4-bit NVFP4 E2M1 code (sign<<3 | mag_code), ties-to-even."""
        sign = tl.where(v < 0.0, 8, 0).to(tl.uint8)
        a = tl.abs(v)
        code = tl.zeros_like(sign)
        code = tl.where(a > 0.25, 1, code)
        code = tl.where(a >= 0.75, 2, code)
        code = tl.where(a > 1.25, 3, code)
        code = tl.where(a >= 1.75, 4, code)
        code = tl.where(a > 2.5, 5, code)
        code = tl.where(a >= 3.5, 6, code)
        code = tl.where(a >= 5.0, 7, code)
        return (sign | code).to(tl.uint8)

    @triton.jit
    def _triton_f32_to_e4m3fn_hw_u8(v):
        """Hardware IEEE FP8 E4M3FN cast for CUDA sm_89+/sm_100+."""
        clamped = tl.minimum(tl.maximum(v, -448.0), 448.0)
        return clamped.to(tl.float8e4nv).to(tl.uint8, bitcast=True)

    @triton.jit
    def _f_unpack_direct_to_nvfp4_triton_kernel(
        recv_buf_ptr,        # uint8 [A, slot_bytes]
        peer_tokens_ptr,     # int32 [A]
        g2l_ptr,             # int32 [E]
        a1_gscale_ptr,       # float32 [1]
        out_x_fp4_ptr,       # uint8 [U_max, H // 2]
        out_x_sf_ptr,        # uint8 [U_max, H // 16] (viewed as float8_e4m3fn)
        out_unique_e_ptr,    # int32 [U_max, K]
        out_unique_w_ptr,    # float32 [U_max, K]
        out_peer_off_ptr,    # int32 [A]
        out_num_unique_ptr,  # int32 [1]
        slot_bytes,
        tok_wire_stride,
        hidden_size,
        num_experts,
        sentinel_slot,
        U_max,
        A_MAX: tl.constexpr,
        K: tl.constexpr,
        K_PAD: tl.constexpr,
        NUM_BLK128: tl.constexpr,
        BLK_PER_CTA: tl.constexpr,
    ):
        """Fused FP8_BLK128 Recv Ring -> NVFP4 E2M1 + UE4M3 block-16 scale + Top-K metadata.

        Eliminates intermediate BF16 HBM round-trip and separate `ops.scaled_fp4_quant` launch.
        Verified across 5-Stage AutoKernel harness (`BLK_PER_CTA=6, num_warps=1`).
        """
        u = tl.program_id(0)
        tile_h = tl.program_id(1)

        acc = 0
        found = 0
        peer_a = 0
        pos = 0
        for a in range(0, A_MAX):
            cnt = tl.load(peer_tokens_ptr + a)
            if u == 0 and tile_h == 0:
                tl.store(out_peer_off_ptr + a, acc)
            is_hit = (found == 0) & (u >= acc) & (u < acc + cnt)
            peer_a = tl.where(is_hit, a, peer_a)
            pos = tl.where(is_hit, u - acc, pos)
            found = tl.where(is_hit, 1, found)
            acc += cnt
        if u == 0 and tile_h == 0:
            tl.store(out_num_unique_ptr, acc)

        if found == 0:
            if tile_h == 0:
                k_offs = tl.arange(0, K_PAD)
                k_mask = k_offs < K
                tl.store(out_unique_e_ptr + u.to(tl.int64) * K + k_offs, sentinel_slot, mask=k_mask)
                tl.store(out_unique_w_ptr + u.to(tl.int64) * K + k_offs, 0.0, mask=k_mask)
            b_start = tile_h * BLK_PER_CTA
            for bi in range(0, BLK_PER_CTA):
                b_idx = b_start + bi
                if b_idx < NUM_BLK128:
                    fp4_offs = b_idx * 64 + tl.arange(0, 64)
                    tl.store(
                        out_x_fp4_ptr + u.to(tl.int64) * (hidden_size // 2) + fp4_offs,
                        tl.zeros((64,), dtype=tl.uint8),
                    )
                    sf_offs = b_idx * 8 + tl.arange(0, 8)
                    tl.store(
                        out_x_sf_ptr + u.to(tl.int64) * (hidden_size // 16) + sf_offs,
                        tl.zeros((8,), dtype=tl.uint8),
                    )
            return

        src_base = recv_buf_ptr + peer_a.to(tl.int64) * slot_bytes + pos.to(tl.int64) * tok_wire_stride
        gscale = tl.load(a1_gscale_ptr)

        if tile_h == 0:
            act_bytes = hidden_size + NUM_BLK128 * 4
            meta_i32 = (src_base + act_bytes).to(tl.pointer_type(tl.int32))
            k_offs = tl.arange(0, K_PAD)
            k_mask = k_offs < K
            eids = tl.load(meta_i32 + 1 + k_offs, mask=k_mask, other=-1)
            w_bits = tl.load(meta_i32 + 1 + K + k_offs, mask=k_mask, other=0)
            ws = w_bits.to(tl.float32, bitcast=True)
            valid = k_mask & (eids >= 0) & (eids < num_experts)
            safe_eids = tl.where(valid, eids, 0)
            local_slot = tl.load(g2l_ptr + safe_eids, mask=valid, other=-1)
            local_slot = tl.where(valid & (local_slot >= 0), local_slot, sentinel_slot)
            tl.store(out_unique_e_ptr + u.to(tl.int64) * K + k_offs, local_slot, mask=k_mask)
            tl.store(
                out_unique_w_ptr + u.to(tl.int64) * K + k_offs,
                tl.where(local_slot != sentinel_slot, ws, 0.0),
                mask=k_mask,
            )

        b_start = tile_h * BLK_PER_CTA
        dst_fp4_row = out_x_fp4_ptr + u.to(tl.int64) * (hidden_size // 2)
        dst_sf_row = out_x_sf_ptr + u.to(tl.int64) * (hidden_size // 16)

        for bi in range(0, BLK_PER_CTA):
            b_idx = b_start + bi
            if b_idx < NUM_BLK128:
                scale_128 = tl.load((src_base + hidden_size + b_idx * 4).to(tl.pointer_type(tl.float32)))
                src_u16 = (src_base + b_idx * 128).to(tl.pointer_type(tl.uint16))
                grp = tl.arange(0, 8)[:, None]
                pair = tl.arange(0, 8)[None, :]
                pair_idx = grp * 8 + pair
                q_u16 = tl.load(src_u16 + pair_idx)
                q_even = (q_u16 & 0xFF).to(tl.uint8)
                q_odd = (q_u16 >> 8).to(tl.uint8)
                v_even = _triton_e4m3fn_u8_to_f32(q_even) * scale_128
                v_odd = _triton_e4m3fn_u8_to_f32(q_odd) * scale_128

                pair_max = tl.maximum(tl.abs(v_even), tl.abs(v_odd))
                amax_16 = tl.max(pair_max, axis=1)

                sf_raw = (amax_16 * gscale) * (1.0 / 6.0)
                sf_u8 = _triton_f32_to_e4m3fn_hw_u8(tl.maximum(sf_raw, 0.0))
                sf_f32 = _triton_e4m3fn_u8_to_f32(sf_u8)
                inv_q = tl.where(sf_f32 > 0.0, gscale / sf_f32, 0.0)[:, None]

                n_even = _triton_f32_to_e2m1_nibble(v_even * inv_q)
                n_odd = _triton_f32_to_e2m1_nibble(v_odd * inv_q)
                packed = (n_even | (n_odd << 4)).to(tl.uint8)

                tl.store(dst_fp4_row + b_idx * 64 + pair_idx, packed)
                tl.store(dst_sf_row + b_idx * 8 + tl.arange(0, 8), sf_u8)

    @triton.jit
    def _f_pack_combine_direct_v2_triton_kernel(
        reduced_u_ptr,       # bf16/fp32 [U_max, H]
        send_buf_ptr,        # uint8 [A, slot_bytes]
        peer_tokens_ptr,     # int32 [A]
        stride_u_row,
        slot_bytes,
        tok_wire_stride,
        hidden_size,
        A_MAX: tl.constexpr,
        WIRE_DTYPE: tl.constexpr,
        NUM_BLK128: tl.constexpr,
        BLK_PER_CTA: tl.constexpr,
        USE_HW_E4M3NV: tl.constexpr,
    ):
        """Dense 2D-grid (U_max, h_tiles) combine pack with hardware FP8 E4M3FN cast on CUDA."""
        u = tl.program_id(0)
        tile_h = tl.program_id(1)

        acc = 0
        found = 0
        peer_a = 0
        pos = 0
        for a in range(0, A_MAX):
            cnt = tl.load(peer_tokens_ptr + a)
            is_hit = (found == 0) & (u >= acc) & (u < acc + cnt)
            peer_a = tl.where(is_hit, a, peer_a)
            pos = tl.where(is_hit, u - acc, pos)
            found = tl.where(is_hit, 1, found)
            acc += cnt
        if found == 0:
            return

        src_row = reduced_u_ptr + u.to(tl.int64) * stride_u_row
        dst_base = send_buf_ptr + peer_a.to(tl.int64) * slot_bytes + pos.to(tl.int64) * tok_wire_stride
        b_start = tile_h * BLK_PER_CTA

        if WIRE_DTYPE == 0:
            for bi in range(0, BLK_PER_CTA):
                b_idx = b_start + bi
                if b_idx < NUM_BLK128:
                    offs = b_idx * 128 + tl.arange(0, 128)
                    m = offs < hidden_size
                    vals = tl.load(src_row + offs, mask=m, other=0.0).to(tl.bfloat16)
                    u16 = vals.to(tl.uint16, bitcast=True)
                    dst_u16 = (dst_base + b_idx * 128 * 2).to(tl.pointer_type(tl.uint16))
                    tl.store(dst_u16 + tl.arange(0, 128), u16, mask=m)
        else:
            for bi in range(0, BLK_PER_CTA):
                b_idx = b_start + bi
                if b_idx < NUM_BLK128:
                    offs = b_idx * 128 + tl.arange(0, 128)
                    m = offs < hidden_size
                    vals = tl.load(src_row + offs, mask=m, other=0.0).to(tl.float32)
                    amax = tl.max(tl.abs(vals), axis=0)
                    scale = tl.maximum(amax * (1.0 / 448.0), 1e-12)
                    inv_scale = 1.0 / scale
                    if USE_HW_E4M3NV:
                        q_u8 = _triton_f32_to_e4m3fn_hw_u8(vals * inv_scale)
                    else:
                        q_u8 = _triton_f32_to_e4m3fn_u8(vals * inv_scale)
                    tl.store(dst_base + offs, q_u8, mask=m)
                    scale_ptr = (dst_base + hidden_size + b_idx * 4).to(tl.pointer_type(tl.float32))
                    tl.store(scale_ptr, scale)

    @triton.jit
    def _f_pack_combine_triton_kernel(
        reduced_u_ptr,       # bf16/fp32 [U_max, H]
        send_buf_ptr,        # uint8 [A, slot_bytes]
        peer_tokens_ptr,     # int32 [A]
        peer_offsets_ptr,    # int32 [A]
        stride_u_row,
        slot_bytes,
        tok_wire_stride,
        hidden_size,
        WIRE_DTYPE: tl.constexpr,
        NUM_BLK: tl.constexpr,
    ):
        pid_a = tl.program_id(0)
        pos = tl.program_id(1)
        cnt_a = tl.load(peer_tokens_ptr + pid_a)
        if pos >= cnt_a:
            return
        u = tl.load(peer_offsets_ptr + pid_a) + pos
        src_row = reduced_u_ptr + u.to(tl.int64) * stride_u_row
        dst_base = send_buf_ptr + pid_a.to(tl.int64) * slot_bytes + pos.to(tl.int64) * tok_wire_stride

        if WIRE_DTYPE == 0:
            for b_idx in range(0, NUM_BLK):
                offs = b_idx * 128 + tl.arange(0, 128)
                m = offs < hidden_size
                vals = tl.load(src_row + offs, mask=m, other=0.0).to(tl.bfloat16)
                u16 = vals.to(tl.uint16, bitcast=True)
                dst_u16 = (dst_base + b_idx * 128 * 2).to(tl.pointer_type(tl.uint16))
                tl.store(dst_u16 + tl.arange(0, 128), u16, mask=m)
        else:
            for b_idx in range(0, NUM_BLK):
                offs = b_idx * 128 + tl.arange(0, 128)
                m = offs < hidden_size
                vals = tl.load(src_row + offs, mask=m, other=0.0).to(tl.float32)
                amax = tl.max(tl.abs(vals), axis=0)
                scale = tl.maximum(amax / 448.0, 1e-12)
                q_u8 = _triton_f32_to_e4m3fn_u8(vals / scale)
                tl.store(dst_base + offs, q_u8, mask=m)
                scale_ptr = (dst_base + hidden_size + b_idx * 4).to(tl.pointer_type(tl.float32))
                tl.store(scale_ptr, scale)

    @triton.jit
    def _f_reduce_and_pack_combine_triton_kernel(
        out_rows_ptr,        # bf16/fp32 [M_max, H]
        row_tmap_ptr,        # int32 [M_max]
        row_slot_ptr,        # int32 [M_max]
        token_row_map_ptr,   # int32 [U_max, K] (when HAS_TOKEN_ROW_MAP=1)
        send_buf_ptr,        # uint8 [A, slot_bytes]
        peer_tokens_ptr,     # int32 [A]
        peer_offsets_ptr,    # int32 [A]
        stride_out_row,
        slot_bytes,
        tok_wire_stride,
        hidden_size,
        M_max,
        U_max,
        K: tl.constexpr,
        WIRE_DTYPE: tl.constexpr,
        HAS_TOKEN_ROW_MAP: tl.constexpr,
    ):
        pid_a = tl.program_id(0)
        pos = tl.program_id(1)
        b_idx = tl.program_id(2)

        cnt_a = tl.load(peer_tokens_ptr + pid_a)
        if pos >= cnt_a:
            return
        u = tl.load(peer_offsets_ptr + pid_a) + pos
        if u < 0 or u >= U_max:
            return

        offs = b_idx * 128 + tl.arange(0, 128)
        m = offs < hidden_size
        acc = tl.zeros([128], dtype=tl.float32)

        if HAS_TOKEN_ROW_MAP:
            base_trm = u.to(tl.int64) * K
            for kk in range(0, K):
                r = tl.load(token_row_map_ptr + base_trm + kk)
                if (r >= 0) and (r < M_max):
                    slot = tl.load(row_slot_ptr + r)
                    if slot >= 0:
                        vals = tl.load(
                            out_rows_ptr + r.to(tl.int64) * stride_out_row + offs,
                            mask=m,
                            other=0.0,
                        ).to(tl.float32)
                        acc += vals
        else:
            for r in range(0, M_max):
                slot = tl.load(row_slot_ptr + r)
                if slot >= 0:
                    tmap = tl.load(row_tmap_ptr + r)
                    if tmap == u:
                        vals = tl.load(
                            out_rows_ptr + r.to(tl.int64) * stride_out_row + offs,
                            mask=m,
                            other=0.0,
                        ).to(tl.float32)
                        acc += vals

        dst_base = send_buf_ptr + pid_a.to(tl.int64) * slot_bytes + pos.to(tl.int64) * tok_wire_stride
        if WIRE_DTYPE == 0:
            bf = acc.to(tl.bfloat16)
            u16 = bf.to(tl.uint16, bitcast=True)
            dst_u16 = (dst_base + b_idx.to(tl.int64) * 128 * 2).to(tl.pointer_type(tl.uint16))
            tl.store(dst_u16 + tl.arange(0, 128), u16, mask=m)
        else:
            amax = tl.max(tl.abs(acc), axis=0)
            scale = tl.maximum(amax / 448.0, 1e-12)
            q_u8 = _triton_f32_to_e4m3fn_u8(acc / scale)
            tl.store(dst_base + offs, q_u8, mask=m)
            scale_ptr = (dst_base + hidden_size + b_idx * 4).to(tl.pointer_type(tl.float32))
            tl.store(scale_ptr, scale)

    @triton.jit
    def _a_combine_scatter_add_triton_kernel(
        recv_buf_ptr,        # uint8 [F, slot_bytes]
        peer_tokens_ptr,     # int32 [F]
        tok_to_pos_ptr,      # int32 [B_max, F]
        out_res_ptr,         # bf16/fp16/fp32 [B_max, H]
        residual_ptr,        # bf16/fp16/fp32 [B_max, H] (when HAS_RESIDUAL=1)
        stride_out_row,
        stride_res_row,
        slot_bytes,
        tok_wire_stride,
        hidden_size,
        combine_scale,       # float32 scale applied to combined routed output before adding residual
        WIRE_DTYPE: tl.constexpr,
        ZERO_INIT: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
        APPLY_SCALE: tl.constexpr,
        NUM_F: tl.constexpr,
        BLOCK_H: tl.constexpr,
        USE_HW_FNUZ: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_b = tl.program_id(1)
        offs = pid_b * BLOCK_H + tl.arange(0, BLOCK_H)
        m = offs < hidden_size

        acc = tl.zeros([BLOCK_H], dtype=tl.float32)

        for f in tl.static_range(0, NUM_F):
            pos = tl.load(tok_to_pos_ptr + pid_t * NUM_F + f)
            cnt_f = tl.load(peer_tokens_ptr + f)
            if (pos >= 0) & (pos < cnt_f):
                src_base = recv_buf_ptr + tl.full([], f, tl.int64) * slot_bytes + pos.to(tl.int64) * tok_wire_stride
                if WIRE_DTYPE == 0:
                    src_u16 = (src_base + offs * 2).to(tl.pointer_type(tl.uint16))
                    u16 = tl.load(src_u16, mask=m, other=0)
                    acc += u16.to(tl.bfloat16, bitcast=True).to(tl.float32)
                else:
                    q_u8 = tl.load(src_base + offs, mask=m, other=0)
                    scale_ptr = (src_base + hidden_size + pid_b * 4).to(tl.pointer_type(tl.float32))
                    scale = tl.load(scale_ptr)
                    if USE_HW_FNUZ:
                        # CRITICAL NaN guard: CUDA IEEE e4m3fn emits 0x80 (-0.0), which is NaN in gfx942 fnuz!
                        safe_u8 = tl.where(q_u8 == 0x80, 0, q_u8).to(tl.uint8)
                        acc += safe_u8.to(tl.float8e4b8, bitcast=True).to(tl.float32) * (2.0 * scale)
                    else:
                        acc += _triton_e4m3fn_u8_to_f32(q_u8) * scale

        if APPLY_SCALE:
            acc = acc * combine_scale

        if HAS_RESIDUAL:
            acc = acc + tl.load(residual_ptr + pid_t.to(tl.int64) * stride_res_row + offs, mask=m, other=0.0).to(tl.float32)
        elif not ZERO_INIT:
            acc = acc + tl.load(out_res_ptr + pid_t.to(tl.int64) * stride_out_row + offs, mask=m, other=0.0).to(tl.float32)

        out_ptr = out_res_ptr + pid_t.to(tl.int64) * stride_out_row + offs
        tl.store(out_ptr, acc.to(out_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _gpu_ring_doorbell_triton_kernel(
        db_addr_ptr,         # int64 [1] holding mapped-host GPU ptr to xmesh_doorbell_slot_t
        peer_tokens_ptr,     # int32 [num_peers]
        peer_nbytes_ptr,     # int64 [num_peers]
        seq_counter_ptr,     # int32 [1] monotonic go_seq
        op_type,
        mb_id,
        layer_id,
        wire_dtype,
        NUM_PEERS: tl.constexpr,
        TOK_WIRE_STRIDE: tl.constexpr,
        ZERO_PEER_TOKENS: tl.constexpr,
    ):
        db_u32_ptr = tl.load(db_addr_ptr).to(tl.int64).to(tl.pointer_type(tl.uint32))
        z = tl.full((), 0, tl.int32)
        tl.store(db_u32_ptr + 1, (z + op_type).to(tl.uint32))
        tl.store(db_u32_ptr + 2, (z + mb_id).to(tl.uint32))
        tl.store(db_u32_ptr + 3, (z + layer_id).to(tl.uint32))
        tl.store(db_u32_ptr + 4, (z + wire_dtype).to(tl.uint32))
        for p in range(0, NUM_PEERS):
            tok = tl.load(peer_tokens_ptr + p).to(tl.uint32)
            tl.store(db_u32_ptr + 5 + p, tok)
            if TOK_WIRE_STRIDE > 0:
                nb = tok.to(tl.uint64) * tl.full([], TOK_WIRE_STRIDE, tl.uint64)
            else:
                nb = tl.load(peer_nbytes_ptr + p).to(tl.uint64)
            nb_ptr = (db_u32_ptr + 70 + p * 2).to(tl.pointer_type(tl.uint64))
            tl.store(nb_ptr, nb)
            if ZERO_PEER_TOKENS:
                tl.store(peer_tokens_ptr + p, 0)
        tl.debug_barrier()
        next_seq = tl.atomic_add(seq_counter_ptr, 1, sem="relaxed") + 1
        tl.atomic_xchg(db_u32_ptr, next_seq.to(tl.uint32), sem="release", scope="sys")

    @triton.jit
    def _gpu_wait_ready_triton_kernel(
        rf_addr_ptr,         # int64 [1] holding mapped-host GPU ptr to xmesh_recv_ready_slot_t
        expected_seq_ptr,    # int32 [1]
        out_peer_tokens_ptr, # int32 [num_peers]
        out_error_ptr,       # int32 [1]
        out_layer_ptr,       # int32 [1]
        NUM_PEERS: tl.constexpr,
    ):
        rf_u32_ptr = tl.load(rf_addr_ptr).to(tl.int64).to(tl.pointer_type(tl.uint32))
        rf_i32_ptr = rf_u32_ptr.to(tl.pointer_type(tl.int32))
        exp = tl.load(expected_seq_ptr).to(tl.uint32)
        cur = tl.atomic_add(rf_u32_ptr, 0, sem="acquire", scope="sys")
        err = tl.atomic_add(rf_i32_ptr + 66, 0, sem="acquire", scope="sys")
        while (cur < exp) and (err == 0):
            cur = tl.atomic_add(rf_u32_ptr, 0, sem="acquire", scope="sys")
            err = tl.atomic_add(rf_i32_ptr + 66, 0, sem="acquire", scope="sys")
        tl.debug_barrier()
        err = tl.atomic_add(rf_i32_ptr + 66, 0, sem="acquire", scope="sys")
        if err != 0:
            tl.store(out_layer_ptr, 0)
            tl.store(out_error_ptr, err)
            for p in range(0, NUM_PEERS):
                tl.store(out_peer_tokens_ptr + p, 0)
        else:
            tl.store(expected_seq_ptr, (exp + 1).to(tl.int32))
            matched_layer = tl.atomic_add(rf_u32_ptr + 1, 0, sem="relaxed", scope="sys").to(tl.int32)
            tl.store(out_layer_ptr, matched_layer)
            tl.store(out_error_ptr, 0)
            for p in range(0, NUM_PEERS):
                tok_p = tl.atomic_add(rf_u32_ptr + 2 + p, 0, sem="relaxed", scope="sys").to(tl.int32)
                tl.store(out_peer_tokens_ptr + p, tok_p)

    @triton.jit
    def _gpu_ring_doorbell_triton_kernel_noscope(
        db_addr_ptr,         # int64 [1] holding mapped-host GPU ptr to xmesh_doorbell_slot_t
        peer_tokens_ptr,     # int32 [num_peers]
        peer_nbytes_ptr,     # int64 [num_peers] (ignored when TOK_WIRE_STRIDE > 0)
        seq_counter_ptr,     # int32 [1] monotonically incremented on GPU
        op_type,
        mb_id,
        layer_id,
        wire_dtype,
        NUM_PEERS: tl.constexpr,
        TOK_WIRE_STRIDE: tl.constexpr,
        ZERO_PEER_TOKENS: tl.constexpr,
    ):
        db_u32_ptr = tl.load(db_addr_ptr).to(tl.int64).to(tl.pointer_type(tl.uint32))
        z = tl.full((), 0, tl.int32)
        tl.store(db_u32_ptr + 1, (z + op_type).to(tl.uint32))
        tl.store(db_u32_ptr + 2, (z + mb_id).to(tl.uint32))
        tl.store(db_u32_ptr + 3, (z + layer_id).to(tl.uint32))
        tl.store(db_u32_ptr + 4, (z + wire_dtype).to(tl.uint32))
        for p in range(0, NUM_PEERS):
            tok = tl.load(peer_tokens_ptr + p).to(tl.uint32)
            tl.store(db_u32_ptr + 5 + p, tok)
            if TOK_WIRE_STRIDE > 0:
                nb = tok.to(tl.uint64) * tl.full([], TOK_WIRE_STRIDE, tl.uint64)
            else:
                nb = tl.load(peer_nbytes_ptr + p).to(tl.uint64)
            nb_ptr = (db_u32_ptr + 70 + p * 2).to(tl.pointer_type(tl.uint64))
            tl.store(nb_ptr, nb)
            if ZERO_PEER_TOKENS:
                tl.store(peer_tokens_ptr + p, 0)
        tl.debug_barrier()
        next_seq = tl.atomic_add(seq_counter_ptr, 1, sem="relaxed") + 1
        tl.atomic_xchg(db_u32_ptr, next_seq.to(tl.uint32), sem="release")

    @triton.jit
    def _gpu_wait_ready_triton_kernel_noscope(
        rf_addr_ptr,         # int64 [1] holding mapped-host GPU ptr to xmesh_recv_ready_slot_t
        expected_seq_ptr,    # int32 [1]
        out_peer_tokens_ptr, # int32 [num_peers]
        out_error_ptr,       # int32 [1]
        out_layer_ptr,       # int32 [1]
        NUM_PEERS: tl.constexpr,
    ):
        rf_u32_ptr = tl.load(rf_addr_ptr).to(tl.int64).to(tl.pointer_type(tl.uint32))
        rf_i32_ptr = rf_u32_ptr.to(tl.pointer_type(tl.int32))
        exp = tl.load(expected_seq_ptr).to(tl.uint32)
        cur = tl.atomic_add(rf_u32_ptr, 0, sem="acquire")
        err = tl.atomic_add(rf_i32_ptr + 66, 0, sem="acquire")
        while (cur < exp) and (err == 0):
            cur = tl.atomic_add(rf_u32_ptr, 0, sem="acquire")
            err = tl.atomic_add(rf_i32_ptr + 66, 0, sem="acquire")
        tl.debug_barrier()
        err = tl.atomic_add(rf_i32_ptr + 66, 0, sem="acquire")
        if err != 0:
            tl.store(out_layer_ptr, 0)
            tl.store(out_error_ptr, err)
            for p in range(0, NUM_PEERS):
                tl.store(out_peer_tokens_ptr + p, 0)
        else:
            tl.store(expected_seq_ptr, (exp + 1).to(tl.int32))
            matched_layer = tl.atomic_add(rf_u32_ptr + 1, 0, sem="relaxed").to(tl.int32)
            tl.store(out_layer_ptr, matched_layer)
            tl.store(out_error_ptr, 0)
            for p in range(0, NUM_PEERS):
                tok_p = tl.atomic_add(rf_u32_ptr + 2 + p, 0, sem="relaxed").to(tl.int32)
                tl.store(out_peer_tokens_ptr + p, tok_p)

    @triton.jit
    def _scope_sys_probe_triton_kernel(ptr):
        _ = tl.atomic_add(ptr, 0, sem="acquire", scope="sys")
        tl.atomic_xchg(ptr, 0, sem="release", scope="sys")


_TRITON_SCOPE_SYS_CACHE: Dict[Tuple[str, Optional[int]], bool] = {}


def _check_triton_scope_sys(dev: Any) -> bool:
    if not (HAS_TORCH and HAS_TRITON):
        return False
    key = (str(dev.type), dev.index)
    cached = _TRITON_SCOPE_SYS_CACHE.get(key)
    if cached is not None:
        return cached
    is_capturing = getattr(torch.cuda, "is_current_stream_capturing", None)
    if callable(is_capturing) and is_capturing():
        return True
    try:
        probe = torch.zeros((1,), dtype=torch.uint32, device=dev)
        _scope_sys_probe_triton_kernel[(1,)](probe, num_warps=1)
        _TRITON_SCOPE_SYS_CACHE[key] = True
        return True
    except Exception as exc:
        print(
            f"[xmesh_graph_kernels] WARNING: Triton scope='sys' unsupported on {dev}, "
            f"falling back to default-scope doorbell/wait kernels ({exc})",
            file=sys.stderr,
        )
        _TRITON_SCOPE_SYS_CACHE[key] = False
        return False


# =============================================================================
# Unified Static Kernel Dispatchers (Triton / PyTorch Static / NumPy Fallback)
# =============================================================================

def _as_contiguous_dtype(t: Any, dtype: Any) -> Any:
    if t.dtype == dtype and t.is_contiguous():
        return t
    return t.to(dtype).contiguous()


def _resolve_send_view(send_ring_buf: Any, mb_id: int) -> Any:
    if send_ring_buf.ndim == 3:
        return send_ring_buf[mb_id]
    if send_ring_buf.ndim == 2:
        return send_ring_buf
    raise ValueError(f"expected send_ring_buf 2D [F, slot] or 3D [M_mb, F, slot], got {send_ring_buf.shape}")


def _resolve_recv_view(recv_ring_buf: Any, op_type: int, mb_id: int) -> Any:
    if recv_ring_buf.ndim == 4:
        return recv_ring_buf[op_type, mb_id]
    if recv_ring_buf.ndim == 3:
        return recv_ring_buf[mb_id]
    if recv_ring_buf.ndim == 2:
        return recv_ring_buf
    raise ValueError(f"expected recv_ring_buf 2D/3D/4D, got {recv_ring_buf.shape}")


def xmesh_a_pack_dispatch(
    hidden_states: Any,
    topk_ids: Any,
    topk_weights: Any,
    expert_to_f_rank: Any,
    send_ring_buf: Any,
    *,
    mb_id: int = 0,
    wire_dtype: int = XMESH_WIRE_BF16,
    out_peer_tokens: Optional[Any] = None,
    out_peer_nbytes: Optional[Any] = None,
    out_tok_to_peer_pos: Optional[Any] = None,
    prefer_triton: bool = True,
    skip_zero_peer_tokens: bool = False,
    skip_nbytes_compute: bool = False,
) -> Tuple[Any, Any, Any]:
    """
    A-side static single-launch pack + optional Blockwise-128 FP8 e4m3fn quantization.
    Zero torch.nonzero(), zero .item(), zero dynamic allocation when output buffers are passed.
    """
    B_max = int(hidden_states.shape[0])
    H = int(hidden_states.shape[1])
    K = int(topk_ids.shape[1])
    E = int(expert_to_f_rank.shape[0])
    send_mb = _resolve_send_view(send_ring_buf, mb_id)
    F = int(send_mb.shape[0])
    slot_bytes = int(send_mb.shape[1])
    meta_ints = 1 + 2 * K
    tok_wire_stride = get_wire_token_stride(wire_dtype, H, meta_ints)

    if HAS_TORCH and isinstance(hidden_states, torch.Tensor):
        dev = hidden_states.device
        use_triton = (
            prefer_triton
            and HAS_TRITON
            and dev.type == "cuda"
            and send_mb.is_contiguous()
            and hidden_states.is_contiguous()
        )
        if out_peer_tokens is None:
            out_peer_tokens = torch.zeros((F,), dtype=torch.int32, device=dev)
        elif not (use_triton and skip_zero_peer_tokens):
            out_peer_tokens.zero_()
        if out_peer_nbytes is None:
            out_peer_nbytes = torch.zeros((F,), dtype=torch.int64, device=dev)
        elif not (use_triton and skip_nbytes_compute):
            out_peer_nbytes.zero_()
        if out_tok_to_peer_pos is None:
            out_tok_to_peer_pos = torch.full((B_max, F), -1, dtype=torch.int32, device=dev)
        elif not use_triton:
            out_tok_to_peer_pos.fill_(-1)

        if B_max == 0 or F == 0:
            return out_peer_tokens, out_peer_nbytes, out_tok_to_peer_pos

        if use_triton:
            num_blk = (H + XMESH_FP8_BLOCK_SIZE - 1) // XMESH_FP8_BLOCK_SIZE
            k_pad = _next_pow2(K)
            use_hw_fnuz = 1 if (_IS_ROCM and _HAS_TRITON_E4B8) else 0
            pack_v2_en = os.environ.get("XMESH_R19_PACK_V2", "1").strip().lower() not in (
                "0", "false", "no", "off"
            )
            use_v2 = pack_v2_en and (B_max <= 64) and (F <= 16)
            if use_v2:
                b_pad = max(16, _next_pow2(B_max))
                nw = 1 if _IS_ROCM else 2
                _a_pack_dispatch_v2_triton_kernel[(B_max, num_blk + 1)](
                    hidden_states,
                    _as_contiguous_dtype(topk_ids, torch.int32),
                    _as_contiguous_dtype(topk_weights, torch.float32),
                    _as_contiguous_dtype(expert_to_f_rank, torch.int32),
                    send_mb,
                    out_peer_tokens,
                    out_tok_to_peer_pos,
                    hidden_states.stride(0),
                    slot_bytes,
                    tok_wire_stride,
                    E,
                    H,
                    B_max,
                    B_PAD=b_pad,
                    K=K,
                    K_PAD=k_pad,
                    NUM_F=F,
                    WIRE_DTYPE=wire_dtype,
                    NUM_BLK=num_blk,
                    USE_HW_FNUZ=use_hw_fnuz,
                    num_warps=nw,
                )
            else:
                _a_pack_dispatch_triton_kernel[(B_max, F)](
                    hidden_states,
                    _as_contiguous_dtype(topk_ids, torch.int32),
                    _as_contiguous_dtype(topk_weights, torch.float32),
                    _as_contiguous_dtype(expert_to_f_rank, torch.int32),
                    send_mb,
                    out_peer_tokens,
                    out_tok_to_peer_pos,
                    hidden_states.stride(0),
                    slot_bytes,
                    tok_wire_stride,
                    E,
                    H,
                    F,
                    K=K,
                    K_PAD=k_pad,
                    WIRE_DTYPE=wire_dtype,
                    NUM_BLK=num_blk,
                    USE_HW_FNUZ=use_hw_fnuz,
                    num_warps=2,
                )
            if not skip_nbytes_compute:
                out_peer_nbytes.copy_(out_peer_tokens.to(torch.int64) * tok_wire_stride)
            return out_peer_tokens, out_peer_nbytes, out_tok_to_peer_pos

        # Pure PyTorch static fallback (ZERO torch.nonzero, ZERO .item, ZERO loops)
        ids_i32 = topk_ids.to(torch.int32)
        w_f32 = topk_weights.to(torch.float32)
        valid = (ids_i32 >= 0) & (ids_i32 < E)
        safe_ids = ids_i32.clamp(0, E - 1)
        target_f = torch.where(valid, expert_to_f_rank[safe_ids], torch.full_like(ids_i32, -1))  # [B, K]

        f_range = torch.arange(F, dtype=torch.int32, device=dev).view(1, 1, F)
        match_bkf = valid.unsqueeze(-1) & (target_f.unsqueeze(-1) == f_range)  # [B, K, F]
        hit_bf = match_bkf.any(dim=1)  # [B, F]

        pos_bf = torch.cumsum(hit_bf.to(torch.int32), dim=0) - 1  # [B, F]
        out_tok_to_peer_pos.copy_(torch.where(hit_bf, pos_bf, torch.full_like(pos_bf, -1)))
        counts_f = hit_bf.to(torch.int32).sum(dim=0)
        out_peer_tokens.copy_(counts_f)
        out_peer_nbytes.copy_(counts_f.to(torch.int64) * tok_wire_stride)

        if wire_dtype == XMESH_WIRE_BF16:
            act_u8 = hidden_states.to(torch.bfloat16).contiguous().view(torch.uint8).view(B_max, H * 2)
        else:
            q_u8, sc_f32 = quantize_fp8_e4m3fn_blk128(hidden_states)
            sc_u8 = sc_f32.contiguous().view(torch.uint8).view(B_max, -1)
            act_u8 = torch.cat([q_u8.view(B_max, H), sc_u8], dim=1)

        tok_idx_col = torch.arange(B_max, dtype=torch.int32, device=dev).view(B_max, 1, 1).expand(B_max, 1, F)
        ids_bkf = ids_i32.unsqueeze(-1).expand(B_max, K, F)
        masked_ids = torch.where(match_bkf, ids_bkf, torch.full_like(ids_bkf, -1))
        ws_bkf = w_f32.unsqueeze(-1).expand(B_max, K, F)
        masked_ws_bits = torch.where(match_bkf, ws_bkf, torch.zeros_like(ws_bkf)).contiguous().view(torch.int32)

        meta_bf = torch.cat([tok_idx_col, masked_ids, masked_ws_bits], dim=1).permute(0, 2, 1).contiguous()
        meta_u8 = meta_bf.view(torch.uint8).view(B_max, F, meta_ints * 4)

        act_bf_u8 = act_u8.unsqueeze(1).expand(B_max, F, act_u8.shape[1])
        row_u8 = torch.cat([act_bf_u8, meta_u8], dim=-1)  # [B_max, F, tok_wire_stride]

        # Static scatter into send_mb[f, pos * tok_wire_stride : (pos + 1) * tok_wire_stride]
        # Uses scratch slot tail row (B_max) or clamps hit_bf=False writes to a throwaway row if needed;
        # we reshape slot_bytes into [max_rows, tok_wire_stride] and mask invalid tokens to row max_rows-1
        max_rows = slot_bytes // tok_wire_stride
        if max_rows >= B_max + 1:
            safe_pos = torch.where(hit_bf, pos_bf, torch.full_like(pos_bf, max_rows - 1))  # [B_max, F]
            dst_view = send_mb[:, : max_rows * tok_wire_stride].view(F, max_rows, tok_wire_stride)
            # Transpose row_u8 -> [F, B_max, tok_wire_stride], scatter along dim=1
            src_fb = row_u8.permute(1, 0, 2)
            idx_fb = safe_pos.t().unsqueeze(-1).expand(F, B_max, tok_wire_stride).to(torch.int64)
            dst_view.scatter_(1, idx_fb, src_fb)
            dst_view[:, max_rows - 1, :].zero_()
        else:
            # Small slot test case: scatter into [F, B_max + 1, tok_wire_stride] then copy valid prefix
            scratch = torch.zeros((F, B_max + 1, tok_wire_stride), dtype=torch.uint8, device=dev)
            safe_pos = torch.where(hit_bf, pos_bf, torch.full_like(pos_bf, B_max))
            src_fb = row_u8.permute(1, 0, 2)
            idx_fb = safe_pos.t().unsqueeze(-1).expand(F, B_max, tok_wire_stride).to(torch.int64)
            scratch.scatter_(1, idx_fb, src_fb)
            copy_bytes = min(slot_bytes, B_max * tok_wire_stride)
            send_mb[:, :copy_bytes].copy_(scratch[:, :B_max, :].reshape(F, -1)[:, :copy_bytes])
        return out_peer_tokens, out_peer_nbytes, out_tok_to_peer_pos

    # NumPy CPU reference implementation
    ids_np = np.asarray(topk_ids, dtype=np.int32)
    w_np = np.asarray(topk_weights, dtype=np.float32)
    e2f_np = np.asarray(expert_to_f_rank, dtype=np.int32)
    h_np = np.asarray(hidden_states)

    if out_peer_tokens is None:
        out_peer_tokens = np.zeros((F,), dtype=np.int32)
    else:
        out_peer_tokens.fill(0)
    if out_peer_nbytes is None:
        out_peer_nbytes = np.zeros((F,), dtype=np.int64)
    if out_tok_to_peer_pos is None:
        out_tok_to_peer_pos = np.full((B_max, F), -1, dtype=np.int32)
    else:
        out_tok_to_peer_pos.fill(-1)

    if B_max == 0 or F == 0:
        out_peer_nbytes.fill(0)
        return out_peer_tokens, out_peer_nbytes, out_tok_to_peer_pos

    valid = (ids_np >= 0) & (ids_np < E)
    safe_ids = np.clip(ids_np, 0, E - 1)
    target_f = np.where(valid, e2f_np[safe_ids], -1)

    if wire_dtype == XMESH_WIRE_BF16:
        if h_np.dtype == np.uint16:
            act_u8_all = np.ascontiguousarray(h_np).view(np.uint8).reshape(B_max, H * 2)
        else:
            act_u8_all = _np_f32_to_bf16_u16(h_np).view(np.uint8).reshape(B_max, H * 2)
    else:
        if h_np.dtype == np.uint16:
            h_f32 = _np_bf16_u16_to_f32(h_np)
        else:
            h_f32 = h_np.astype(np.float32)
        q_u8, sc_f32 = quantize_fp8_e4m3fn_blk128(h_f32)
        act_u8_all = np.concatenate(
            [q_u8.reshape(B_max, H), sc_f32.view(np.uint8).reshape(B_max, -1)],
            axis=1,
        )

    act_bytes = act_u8_all.shape[1]
    for f in range(F):
        match_bk = valid & (target_f == f)
        hit_b = np.any(match_bk, axis=1)
        pos = 0
        for t in range(B_max):
            if not hit_b[t]:
                continue
            out_tok_to_peer_pos[t, f] = pos
            off = pos * tok_wire_stride
            send_mb[f, off : off + act_bytes] = act_u8_all[t]
            masked_ids = np.where(match_bk[t], ids_np[t], -1).astype(np.int32)
            masked_ws = np.where(match_bk[t], w_np[t], np.float32(0.0)).astype(np.float32).view(np.int32)
            meta = np.concatenate([np.array([t], dtype=np.int32), masked_ids, masked_ws])
            send_mb[f, off + act_bytes : off + tok_wire_stride] = meta.view(np.uint8)
            pos += 1
        out_peer_tokens[f] = pos
        out_peer_nbytes[f] = pos * tok_wire_stride

    return out_peer_tokens, out_peer_nbytes, out_tok_to_peer_pos


def xmesh_a_fused_epilogue_pack_dispatch(
    hidden_states: Any,
    topk_ids: Any,
    topk_weights: Any,
    expert_to_f_rank: Any,
    send_ring_buf: Any,
    *,
    residual: Optional[Any] = None,
    shared_output: Optional[Any] = None,
    out_hidden: Optional[Any] = None,
    residual_scale: float = 1.0,
    shared_scale: float = 1.0,
    mb_id: int = 0,
    wire_dtype: int = XMESH_WIRE_FP8_BLK128,
    out_peer_tokens: Optional[Any] = None,
    out_peer_nbytes: Optional[Any] = None,
    out_tok_to_peer_pos: Optional[Any] = None,
    prefer_triton: bool = True,
    skip_zero_peer_tokens: bool = False,
    skip_nbytes_compute: bool = False,
) -> Tuple[Any, Any, Any]:
    """
    A-side zero-copy fused epilogue + Blockwise-128 OCP FP8 quant + pack_dispatch.
    Fuses `hidden_states + residual_scale * residual + shared_scale * shared_output`
    with wire quantization and scatter into `send_ring_buf[mb_id, F, slot_bytes]`
    in a single kernel launch (zero intermediate global memory read/write).
    """
    B_max = int(hidden_states.shape[0])
    H = int(hidden_states.shape[1])
    K = int(topk_ids.shape[1])
    E = int(expert_to_f_rank.shape[0])
    send_mb = _resolve_send_view(send_ring_buf, mb_id)
    F = int(send_mb.shape[0])
    slot_bytes = int(send_mb.shape[1])
    meta_ints = 1 + 2 * K
    tok_wire_stride = get_wire_token_stride(wire_dtype, H, meta_ints)

    if HAS_TORCH and isinstance(hidden_states, torch.Tensor):
        dev = hidden_states.device
        use_triton = (
            prefer_triton
            and HAS_TRITON
            and dev.type == "cuda"
            and send_mb.is_contiguous()
            and hidden_states.is_contiguous()
            and (residual is None or residual.is_contiguous())
            and (shared_output is None or shared_output.is_contiguous())
            and (out_hidden is None or out_hidden.is_contiguous())
        )
        if out_peer_tokens is None:
            out_peer_tokens = torch.zeros((F,), dtype=torch.int32, device=dev)
        elif not (use_triton and skip_zero_peer_tokens):
            out_peer_tokens.zero_()
        if out_peer_nbytes is None:
            out_peer_nbytes = torch.zeros((F,), dtype=torch.int64, device=dev)
        elif not (use_triton and skip_nbytes_compute):
            out_peer_nbytes.zero_()
        if out_tok_to_peer_pos is None:
            out_tok_to_peer_pos = torch.full((B_max, F), -1, dtype=torch.int32, device=dev)
        elif not use_triton:
            out_tok_to_peer_pos.fill_(-1)

        if B_max == 0 or F == 0:
            if out_hidden is not None and B_max > 0:
                fused_f32 = hidden_states.to(torch.float32)
                if residual is not None:
                    fused_f32 = fused_f32 + residual.to(torch.float32) * float(residual_scale)
                if shared_output is not None:
                    fused_f32 = fused_f32 + shared_output.to(torch.float32) * float(shared_scale)
                out_hidden.copy_(fused_f32.to(out_hidden.dtype))
            return out_peer_tokens, out_peer_nbytes, out_tok_to_peer_pos

        if use_triton:
            num_blk = (H + XMESH_FP8_BLOCK_SIZE - 1) // XMESH_FP8_BLOCK_SIZE
            k_pad = _next_pow2(K)
            has_res = 1 if residual is not None else 0
            has_sh = 1 if shared_output is not None else 0
            has_out_h = 1 if out_hidden is not None else 0
            res_t = residual if residual is not None else hidden_states
            sh_t = shared_output if shared_output is not None else hidden_states
            out_h_t = out_hidden if out_hidden is not None else hidden_states
            _a_fused_epilogue_pack_dispatch_triton_kernel[(B_max, F)](
                hidden_states,
                res_t,
                sh_t,
                out_h_t,
                _as_contiguous_dtype(topk_ids, torch.int32),
                _as_contiguous_dtype(topk_weights, torch.float32),
                _as_contiguous_dtype(expert_to_f_rank, torch.int32),
                send_mb,
                out_peer_tokens,
                out_tok_to_peer_pos,
                hidden_states.stride(0),
                res_t.stride(0) if has_res else 0,
                sh_t.stride(0) if has_sh else 0,
                out_h_t.stride(0) if has_out_h else 0,
                slot_bytes,
                tok_wire_stride,
                E,
                H,
                F,
                float(residual_scale),
                float(shared_scale),
                K=K,
                K_PAD=k_pad,
                WIRE_DTYPE=wire_dtype,
                NUM_BLK=num_blk,
                HAS_RESIDUAL=has_res,
                HAS_SHARED=has_sh,
                HAS_OUT_HIDDEN=has_out_h,
                num_warps=2,
            )
            if not skip_nbytes_compute:
                out_peer_nbytes.copy_(out_peer_tokens.to(torch.int64) * tok_wire_stride)
            return out_peer_tokens, out_peer_nbytes, out_tok_to_peer_pos

        # Pure PyTorch static fallback
        fused_f32 = hidden_states.to(torch.float32)
        if residual is not None:
            fused_f32 = fused_f32 + residual.to(torch.float32) * float(residual_scale)
        if shared_output is not None:
            fused_f32 = fused_f32 + shared_output.to(torch.float32) * float(shared_scale)
        if out_hidden is not None:
            out_hidden.copy_(fused_f32.to(out_hidden.dtype))
        return xmesh_a_pack_dispatch(
            fused_f32.to(torch.bfloat16) if wire_dtype == XMESH_WIRE_BF16 else fused_f32,
            topk_ids,
            topk_weights,
            expert_to_f_rank,
            send_ring_buf,
            mb_id=mb_id,
            wire_dtype=wire_dtype,
            out_peer_tokens=out_peer_tokens,
            out_peer_nbytes=out_peer_nbytes,
            out_tok_to_peer_pos=out_tok_to_peer_pos,
            prefer_triton=False,
            skip_zero_peer_tokens=False,
            skip_nbytes_compute=False,
        )

    # NumPy CPU reference implementation
    def _to_f32_np(arr: Any) -> np.ndarray:
        a_np = np.asarray(arr)
        if a_np.dtype == np.uint16:
            return _np_bf16_u16_to_f32(a_np)
        return a_np.astype(np.float32, copy=True)

    fused_np = _to_f32_np(hidden_states)
    if residual is not None:
        fused_np = fused_np + _to_f32_np(residual) * np.float32(residual_scale)
    if shared_output is not None:
        fused_np = fused_np + _to_f32_np(shared_output) * np.float32(shared_scale)
    if out_hidden is not None:
        if out_hidden.dtype == np.uint16:
            out_hidden[:] = _np_f32_to_bf16_u16(fused_np)
        else:
            out_hidden[:] = fused_np.astype(out_hidden.dtype)
    return xmesh_a_pack_dispatch(
        _np_f32_to_bf16_u16(fused_np) if wire_dtype == XMESH_WIRE_BF16 else fused_np,
        topk_ids,
        topk_weights,
        expert_to_f_rank,
        send_ring_buf,
        mb_id=mb_id,
        wire_dtype=wire_dtype,
        out_peer_tokens=out_peer_tokens,
        out_peer_nbytes=out_peer_nbytes,
        out_tok_to_peer_pos=out_tok_to_peer_pos,
        prefer_triton=False,
    )


def xmesh_f_unpack_permute(
    recv_ring_buf: Any,
    peer_tokens: Any,
    global_to_local_slot: Any,
    *,
    mb_id: int = 0,
    op_type: int = XMESH_OP_DISPATCH,
    hidden_size: int,
    top_k: int,
    num_local_experts: int,
    max_expanded_rows: int,
    wire_dtype: int = XMESH_WIRE_BF16,
    max_unique_tokens: Optional[int] = None,
    out_x_padded: Optional[Any] = None,
    out_row_weights: Optional[Any] = None,
    out_row_expert_slot: Optional[Any] = None,
    out_row_token_map: Optional[Any] = None,
    out_recv_count_psum: Optional[Any] = None,
    out_peer_offsets: Optional[Any] = None,
    out_num_unique: Optional[Any] = None,
    out_token_row_map: Optional[Any] = None,
    scratch_unique_x: Optional[Any] = None,
    scratch_unique_e: Optional[Any] = None,
    scratch_unique_w: Optional[Any] = None,
    scratch_expert_counts: Optional[Any] = None,
    scratch_expert_offsets: Optional[Any] = None,
    scratch_expert_cursors: Optional[Any] = None,
    out_overflow_count: Optional[Any] = None,
    prefer_triton: bool = True,
) -> Dict[str, Any]:
    """
    F-side static unpack + global-to-local LUT bucket permute into fixed [M_max, H].
    Tail rows are padded with sentinel `row_expert_slot == -1` and `row_weights == 0.0`.
    ZERO torch.nonzero(), ZERO argsort(), ZERO torch.where loop over experts.
    """
    recv_mb = _resolve_recv_view(recv_ring_buf, op_type, mb_id)
    A = int(recv_mb.shape[0])
    slot_bytes = int(recv_mb.shape[1])
    H = int(hidden_size)
    K = int(top_k)
    E = int(global_to_local_slot.shape[0])
    E_local = int(num_local_experts)
    M_max = int(max_expanded_rows)
    meta_ints = 1 + 2 * K
    tok_wire_stride = get_wire_token_stride(wire_dtype, H, meta_ints)
    U_max = int(max_unique_tokens) if max_unique_tokens is not None else max(M_max, A * max(1, slot_bytes // tok_wire_stride))

    if HAS_TORCH and isinstance(recv_mb, torch.Tensor):
        dev = recv_mb.device
        if out_x_padded is None:
            out_x_padded = torch.zeros((M_max, H), dtype=torch.bfloat16, device=dev)
        if out_row_weights is None:
            out_row_weights = torch.zeros((M_max,), dtype=torch.float32, device=dev)
        else:
            out_row_weights.zero_()
        if out_row_expert_slot is None:
            out_row_expert_slot = torch.full((M_max,), -1, dtype=torch.int32, device=dev)
        else:
            out_row_expert_slot.fill_(-1)
        if out_row_token_map is None:
            out_row_token_map = torch.full((M_max,), -1, dtype=torch.int32, device=dev)
        else:
            out_row_token_map.fill_(-1)
        if out_recv_count_psum is None:
            out_recv_count_psum = torch.zeros((E_local,), dtype=torch.int32, device=dev)
        if out_peer_offsets is None:
            out_peer_offsets = torch.zeros((A,), dtype=torch.int32, device=dev)
        if out_num_unique is None:
            out_num_unique = torch.zeros((1,), dtype=torch.int32, device=dev)
        if out_token_row_map is None:
            out_token_row_map = torch.full((U_max, K), -1, dtype=torch.int32, device=dev)

        pt_i32 = peer_tokens if peer_tokens.dtype == torch.int32 else peer_tokens.to(torch.int32)
        psum_a = torch.cumsum(pt_i32, dim=0)
        out_peer_offsets.copy_(psum_a - pt_i32)
        out_num_unique.copy_(psum_a[-1:].to(torch.int32))

        if scratch_unique_x is None:
            scratch_unique_x = torch.zeros((U_max, H), dtype=torch.bfloat16, device=dev)
        if scratch_unique_e is None:
            scratch_unique_e = torch.full((U_max, K), -1, dtype=torch.int32, device=dev)
        else:
            scratch_unique_e.fill_(-1)
        if scratch_unique_w is None:
            scratch_unique_w = torch.zeros((U_max, K), dtype=torch.float32, device=dev)

        if (
            prefer_triton
            and HAS_TRITON
            and dev.type == "cuda"
            and recv_mb.is_contiguous()
            and A > 0
        ):
            if scratch_expert_counts is None:
                scratch_expert_counts = torch.zeros((E_local,), dtype=torch.int32, device=dev)
            else:
                scratch_expert_counts.zero_()
            if scratch_expert_offsets is None:
                scratch_expert_offsets = torch.zeros((E_local,), dtype=torch.int32, device=dev)
            if scratch_expert_cursors is None:
                scratch_expert_cursors = torch.zeros((E_local,), dtype=torch.int32, device=dev)
            else:
                scratch_expert_cursors.zero_()

            max_pos = max(1, min(U_max, slot_bytes // tok_wire_stride))
            num_blk = (H + XMESH_FP8_BLOCK_SIZE - 1) // XMESH_FP8_BLOCK_SIZE
            k_pad = _next_pow2(K)
            _f_unpack_stage1_triton_kernel[(A, max_pos)](
                recv_mb,
                pt_i32,
                out_peer_offsets,
                _as_contiguous_dtype(global_to_local_slot, torch.int32),
                scratch_unique_x,
                scratch_unique_e,
                scratch_unique_w,
                scratch_expert_counts,
                slot_bytes,
                tok_wire_stride,
                H,
                E,
                U_max,
                K=K,
                K_PAD=k_pad,
                WIRE_DTYPE=wire_dtype,
                NUM_BLK=num_blk,
            )
            psum_e = torch.cumsum(scratch_expert_counts, dim=0).to(torch.int32)
            out_recv_count_psum.copy_(psum_e)
            scratch_expert_offsets.copy_(psum_e - scratch_expert_counts)
            has_overflow = 1 if out_overflow_count is not None else 0
            if out_overflow_count is not None:
                out_overflow_count.zero_()
                overflow_ptr_arg = out_overflow_count
            else:
                overflow_ptr_arg = out_num_unique
            _f_unpack_stage2_permute_triton_kernel[(U_max,)](
                scratch_unique_x,
                scratch_unique_e,
                scratch_unique_w,
                out_num_unique,
                scratch_expert_offsets,
                scratch_expert_cursors,
                out_x_padded,
                out_row_weights,
                out_row_expert_slot,
                out_row_token_map,
                out_token_row_map,
                overflow_ptr_arg,
                H,
                M_max,
                K=K,
                NUM_BLK=num_blk,
                HAS_TOKEN_ROW_MAP=1,
                HAS_OVERFLOW_COUNT=has_overflow,
            )
            return {
                "x_padded": out_x_padded,
                "row_weights": out_row_weights,
                "row_expert_slot": out_row_expert_slot,
                "row_token_map": out_row_token_map,
                "token_row_map": out_token_row_map,
                "recv_count_psum": out_recv_count_psum,
                "peer_offsets": out_peer_offsets,
                "num_unique": out_num_unique,
                "overflow_count": out_overflow_count,
            }

        # Pure PyTorch static fallback (ZERO nonzero, ZERO argsort, ZERO torch.where loop)
        max_pos = min(U_max, slot_bytes // tok_wire_stride)
        act_bytes = get_wire_act_bytes_per_token(wire_dtype, H)

        # Build static destination indices for [A, max_pos] -> [U_max + 1] (last index is sink)
        pos_grid = torch.arange(max_pos, dtype=torch.int32, device=dev).view(1, max_pos).expand(A, max_pos)
        valid_ap = pos_grid < pt_i32.view(A, 1)
        u_grid = out_peer_offsets.view(A, 1) + pos_grid
        safe_u = torch.where(valid_ap, u_grid, torch.full_like(u_grid, U_max)).reshape(-1).to(torch.int64)

        raw_ap = recv_mb[:, : max_pos * tok_wire_stride].view(A, max_pos, tok_wire_stride).reshape(A * max_pos, tok_wire_stride)
        act_ap_u8 = raw_ap[:, :act_bytes].contiguous()
        meta_ap_i32 = raw_ap[:, act_bytes:].contiguous().view(torch.int32).view(A * max_pos, meta_ints)

        if wire_dtype == XMESH_WIRE_BF16:
            x_ap = act_ap_u8.view(torch.bfloat16).view(A * max_pos, H)
        else:
            q_ap = act_ap_u8[:, :H]
            sc_ap = act_ap_u8[:, H:].contiguous().view(torch.float32)
            x_ap = dequantize_fp8_e4m3fn_blk128(q_ap, sc_ap).to(torch.bfloat16)

        sink_x = torch.zeros((U_max + 1, H), dtype=torch.bfloat16, device=dev)
        sink_e = torch.full((U_max + 1, K), -1, dtype=torch.int32, device=dev)
        sink_w = torch.zeros((U_max + 1, K), dtype=torch.float32, device=dev)

        sink_x.index_copy_(0, safe_u, x_ap)
        e_ap = meta_ap_i32[:, 1 : 1 + K]
        w_ap = meta_ap_i32[:, 1 + K : 1 + 2 * K].contiguous().view(torch.float32)
        valid_e = (e_ap >= 0) & (e_ap < E)
        local_slot_ap = torch.where(
            valid_e,
            global_to_local_slot[e_ap.clamp(0, E - 1)],
            torch.full_like(e_ap, -1),
        )
        sink_e.index_copy_(0, safe_u, local_slot_ap)
        sink_w.index_copy_(0, safe_u, w_ap)

        scratch_unique_x.copy_(sink_x[:U_max])
        scratch_unique_e.copy_(sink_e[:U_max])
        scratch_unique_w.copy_(sink_w[:U_max])

        # Static bucket permutation across E_local without nonzero or argsort
        flat_slots = scratch_unique_e.reshape(-1)  # [U_max * K]
        flat_w = scratch_unique_w.reshape(-1)
        flat_tmap = torch.arange(U_max, dtype=torch.int32, device=dev).unsqueeze(1).expand(U_max, K).reshape(-1)

        e_range = torch.arange(E_local, dtype=torch.int32, device=dev).unsqueeze(0)
        one_hot = (flat_slots.unsqueeze(1) == e_range).to(torch.int32)  # [U_max*K, E_local]
        counts_e = one_hot.sum(dim=0).to(torch.int32)
        psum_e = torch.cumsum(counts_e, dim=0).to(torch.int32)
        out_recv_count_psum.copy_(psum_e)
        expert_base = psum_e - counts_e

        within_e = torch.cumsum(one_hot, dim=0) - 1
        valid_pair = flat_slots >= 0
        safe_slot = flat_slots.clamp(0, max(0, E_local - 1)).to(torch.int64)
        dst_row = (within_e * one_hot).sum(dim=1) + expert_base[safe_slot]
        overflow_mask = valid_pair & (dst_row >= M_max)
        if out_overflow_count is not None:
            out_overflow_count.zero_()
            ov_cnt = overflow_mask.to(out_overflow_count.dtype).sum().view(1)
            out_overflow_count.reshape(-1)[:1].copy_(ov_cnt)
        safe_dst = torch.where(
            valid_pair & (dst_row < M_max),
            dst_row,
            torch.full_like(dst_row, M_max),
        ).to(torch.int64)

        pad_x = torch.zeros((M_max + 1, H), dtype=torch.bfloat16, device=dev)
        pad_w = torch.zeros((M_max + 1,), dtype=torch.float32, device=dev)
        pad_s = torch.full((M_max + 1,), -1, dtype=torch.int32, device=dev)
        pad_t = torch.full((M_max + 1,), -1, dtype=torch.int32, device=dev)

        x_rep = scratch_unique_x.unsqueeze(1).expand(U_max, K, H).reshape(U_max * K, H)
        pad_x.index_copy_(0, safe_dst, x_rep)
        pad_w.index_copy_(0, safe_dst, torch.where(valid_pair, flat_w, torch.zeros_like(flat_w)))
        pad_s.index_copy_(0, safe_dst, flat_slots)
        pad_t.index_copy_(0, safe_dst, torch.where(valid_pair, flat_tmap, torch.full_like(flat_tmap, -1)))

        out_x_padded.copy_(pad_x[:M_max])
        out_row_weights.copy_(pad_w[:M_max])
        out_row_expert_slot.copy_(pad_s[:M_max])
        out_row_token_map.copy_(pad_t[:M_max])
        tmap_val = torch.where(valid_pair & (dst_row < M_max), dst_row, torch.full_like(dst_row, -1))
        out_token_row_map.copy_(tmap_val.to(torch.int32).view(U_max, K))

        return {
            "x_padded": out_x_padded,
            "row_weights": out_row_weights,
            "row_expert_slot": out_row_expert_slot,
            "row_token_map": out_row_token_map,
            "token_row_map": out_token_row_map,
            "recv_count_psum": out_recv_count_psum,
            "peer_offsets": out_peer_offsets,
            "num_unique": out_num_unique,
            "overflow_count": out_overflow_count,
        }

    # NumPy CPU reference implementation
    pt_np = np.asarray(peer_tokens, dtype=np.int32)
    g2l_np = np.asarray(global_to_local_slot, dtype=np.int32)
    act_bytes = get_wire_act_bytes_per_token(wire_dtype, H)

    if out_overflow_count is not None:
        out_overflow_count.fill(0)

    if out_x_padded is None:
        out_x_padded = np.zeros((M_max, H), dtype=np.uint16)
    else:
        out_x_padded.fill(0)
    if out_row_weights is None:
        out_row_weights = np.zeros((M_max,), dtype=np.float32)
    else:
        out_row_weights.fill(0.0)
    if out_row_expert_slot is None:
        out_row_expert_slot = np.full((M_max,), -1, dtype=np.int32)
    else:
        out_row_expert_slot.fill(-1)
    if out_row_token_map is None:
        out_row_token_map = np.full((M_max,), -1, dtype=np.int32)
    else:
        out_row_token_map.fill(-1)
    if out_recv_count_psum is None:
        out_recv_count_psum = np.zeros((E_local,), dtype=np.int32)
    else:
        out_recv_count_psum.fill(0)
    if out_peer_offsets is None:
        out_peer_offsets = np.zeros((A,), dtype=np.int32)
    if out_num_unique is None:
        out_num_unique = np.zeros((1,), dtype=np.int32)
    if out_token_row_map is None:
        out_token_row_map = np.full((U_max, K), -1, dtype=np.int32)
    else:
        out_token_row_map.fill(-1)

    psum_a = np.cumsum(pt_np, dtype=np.int32)
    out_peer_offsets[:] = psum_a - pt_np
    total_u = int(psum_a[-1]) if A > 0 else 0
    out_num_unique[0] = total_u

    uniq_x = np.zeros((max(1, total_u), H), dtype=np.uint16)
    uniq_e = np.full((max(1, total_u), K), -1, dtype=np.int32)
    uniq_w = np.zeros((max(1, total_u), K), dtype=np.float32)

    for a in range(A):
        cnt = int(pt_np[a])
        base_u = int(out_peer_offsets[a])
        for pos in range(cnt):
            off = pos * tok_wire_stride
            raw_act = recv_mb[a, off : off + act_bytes]
            raw_meta = recv_mb[a, off + act_bytes : off + tok_wire_stride].view(np.int32)
            if wire_dtype == XMESH_WIRE_BF16:
                uniq_x[base_u + pos] = raw_act.view(np.uint16)
            else:
                q_u8 = raw_act[:H]
                sc_f32 = raw_act[H:].view(np.float32)
                uniq_x[base_u + pos] = _np_f32_to_bf16_u16(dequantize_fp8_e4m3fn_blk128(q_u8, sc_f32))
            eids = raw_meta[1 : 1 + K]
            ws = raw_meta[1 + K : 1 + 2 * K].view(np.float32)
            v = (eids >= 0) & (eids < E)
            lslots = np.where(v, g2l_np[np.clip(eids, 0, E - 1)], -1)
            uniq_e[base_u + pos] = lslots
            uniq_w[base_u + pos] = np.where(lslots >= 0, ws, np.float32(0.0))

    counts = np.zeros((E_local,), dtype=np.int32)
    for u in range(total_u):
        for k in range(K):
            ek = int(uniq_e[u, k])
            if ek >= 0:
                counts[ek] += 1
    out_recv_count_psum[:] = np.cumsum(counts, dtype=np.int32)
    offsets = out_recv_count_psum - counts
    cursors = np.zeros((E_local,), dtype=np.int32)

    for u in range(total_u):
        for k in range(K):
            ek = int(uniq_e[u, k])
            if ek >= 0:
                row = int(offsets[ek] + cursors[ek])
                cursors[ek] += 1
                if row < M_max:
                    out_x_padded[row] = uniq_x[u]
                    out_row_weights[row] = uniq_w[u, k]
                    out_row_expert_slot[row] = ek
                    out_row_token_map[row] = u
                    if u < U_max:
                        out_token_row_map[u, k] = row
                elif out_overflow_count is not None:
                    out_overflow_count.reshape(-1)[0] += 1

    return {
        "x_padded": out_x_padded,
        "row_weights": out_row_weights,
        "row_expert_slot": out_row_expert_slot,
        "row_token_map": out_row_token_map,
        "token_row_map": out_token_row_map,
        "recv_count_psum": out_recv_count_psum,
        "peer_offsets": out_peer_offsets,
        "num_unique": out_num_unique,
        "overflow_count": out_overflow_count,
    }


def xmesh_f_unpack_direct(
    recv_ring_buf: Any,
    peer_tokens: Any,
    global_to_local_slot: Any,
    *,
    mb_id: int = 0,
    op_type: int = XMESH_OP_DISPATCH,
    hidden_size: int,
    top_k: int,
    num_local_experts: int,
    max_unique_tokens: int,
    wire_dtype: int = XMESH_WIRE_BF16,
    out_unique_x: Optional[Any] = None,
    out_unique_e: Optional[Any] = None,
    out_unique_w: Optional[Any] = None,
    out_peer_offsets: Optional[Any] = None,
    out_num_unique: Optional[Any] = None,
    prefer_triton: bool = True,
) -> Dict[str, Any]:
    """
    F-side direct static unpack into [U_max, H] + [U_max, K] without stage-2 expansion.
    Non-local / tail slots are set to `num_local_experts` (sentinel for `expert_map[-1] = -1`)
    and `weight = 0.0`, enabling zero-copy direct execution of K-way NVFP4 MoE kernels.
    """
    recv_mb = _resolve_recv_view(recv_ring_buf, op_type, mb_id)
    A = int(recv_mb.shape[0])
    slot_bytes = int(recv_mb.shape[1])
    H = int(hidden_size)
    K = int(top_k)
    E = int(global_to_local_slot.shape[0])
    sentinel_slot = int(num_local_experts)
    U_max = int(max_unique_tokens)
    meta_ints = 1 + 2 * K
    tok_wire_stride = get_wire_token_stride(wire_dtype, H, meta_ints)

    if HAS_TORCH and isinstance(recv_mb, torch.Tensor):
        dev = recv_mb.device
        if out_unique_x is None:
            out_unique_x = torch.zeros((U_max, H), dtype=torch.bfloat16, device=dev)
        if out_unique_e is None:
            out_unique_e = torch.full((U_max, K), sentinel_slot, dtype=torch.int32, device=dev)
        else:
            out_unique_e.fill_(sentinel_slot)
        if out_unique_w is None:
            out_unique_w = torch.zeros((U_max, K), dtype=torch.float32, device=dev)
        else:
            out_unique_w.zero_()
        if out_peer_offsets is None:
            out_peer_offsets = torch.zeros((A,), dtype=torch.int32, device=dev)
        if out_num_unique is None:
            out_num_unique = torch.zeros((1,), dtype=torch.int32, device=dev)

        pt_i32 = peer_tokens if peer_tokens.dtype == torch.int32 else peer_tokens.to(torch.int32)
        psum_a = torch.cumsum(pt_i32, dim=0)
        out_peer_offsets.copy_(psum_a - pt_i32)
        out_num_unique.copy_(psum_a[-1:].to(torch.int32))

        if (
            prefer_triton
            and HAS_TRITON
            and dev.type == "cuda"
            and recv_mb.is_contiguous()
            and A > 0
        ):
            max_pos = max(1, min(U_max, slot_bytes // tok_wire_stride))
            num_blk = (H + XMESH_FP8_BLOCK_SIZE - 1) // XMESH_FP8_BLOCK_SIZE
            k_pad = _next_pow2(K)
            _f_unpack_direct_triton_kernel[(A, max_pos)](
                recv_mb,
                pt_i32,
                out_peer_offsets,
                global_to_local_slot.to(torch.int32).contiguous(),
                out_unique_x,
                out_unique_e,
                out_unique_w,
                slot_bytes,
                tok_wire_stride,
                H,
                E,
                sentinel_slot,
                U_max,
                K=K,
                K_PAD=k_pad,
                WIRE_DTYPE=wire_dtype,
                NUM_BLK=num_blk,
            )
            return {
                "unique_x": out_unique_x,
                "unique_e": out_unique_e,
                "unique_w": out_unique_w,
                "peer_offsets": out_peer_offsets,
                "num_unique": out_num_unique,
            }

        # Pure PyTorch static fallback
        max_pos = min(U_max, slot_bytes // tok_wire_stride)
        act_bytes = get_wire_act_bytes_per_token(wire_dtype, H)
        pos_grid = torch.arange(max_pos, dtype=torch.int32, device=dev).view(1, max_pos).expand(A, max_pos)
        valid_ap = pos_grid < pt_i32.view(A, 1)
        u_grid = out_peer_offsets.view(A, 1) + pos_grid
        safe_u = torch.where(valid_ap & (u_grid < U_max), u_grid, torch.full_like(u_grid, U_max)).reshape(-1).to(torch.int64)

        raw_ap = recv_mb[:, : max_pos * tok_wire_stride].view(A, max_pos, tok_wire_stride).reshape(A * max_pos, tok_wire_stride)
        act_ap_u8 = raw_ap[:, :act_bytes].contiguous()
        meta_ap_i32 = raw_ap[:, act_bytes:].contiguous().view(torch.int32).view(A * max_pos, meta_ints)

        if wire_dtype == XMESH_WIRE_BF16:
            x_ap = act_ap_u8.view(torch.bfloat16).view(A * max_pos, H)
        else:
            q_ap = act_ap_u8[:, :H]
            sc_ap = act_ap_u8[:, H:].contiguous().view(torch.float32)
            x_ap = dequantize_fp8_e4m3fn_blk128(q_ap, sc_ap).to(torch.bfloat16)

        sink_x = torch.zeros((U_max + 1, H), dtype=torch.bfloat16, device=dev)
        sink_e = torch.full((U_max + 1, K), sentinel_slot, dtype=torch.int32, device=dev)
        sink_w = torch.zeros((U_max + 1, K), dtype=torch.float32, device=dev)

        sink_x.index_copy_(0, safe_u, x_ap)
        e_ap = meta_ap_i32[:, 1 : 1 + K]
        w_ap = meta_ap_i32[:, 1 + K : 1 + 2 * K].contiguous().view(torch.float32)
        valid_e = (e_ap >= 0) & (e_ap < E)
        local_slot_ap = torch.where(
            valid_e,
            global_to_local_slot[e_ap.clamp(0, E - 1)],
            torch.full_like(e_ap, -1),
        )
        mapped_e = torch.where(local_slot_ap >= 0, local_slot_ap, torch.full_like(local_slot_ap, sentinel_slot))
        mapped_w = torch.where(local_slot_ap >= 0, w_ap, torch.zeros_like(w_ap))
        sink_e.index_copy_(0, safe_u, mapped_e)
        sink_w.index_copy_(0, safe_u, mapped_w)

        out_unique_x.copy_(sink_x[:U_max])
        out_unique_e.copy_(sink_e[:U_max])
        out_unique_w.copy_(sink_w[:U_max])
        return {
            "unique_x": out_unique_x,
            "unique_e": out_unique_e,
            "unique_w": out_unique_w,
            "peer_offsets": out_peer_offsets,
            "num_unique": out_num_unique,
        }

    # NumPy CPU fallback
    pt_np = np.asarray(peer_tokens, dtype=np.int32)
    g2l_np = np.asarray(global_to_local_slot, dtype=np.int32)
    act_bytes = get_wire_act_bytes_per_token(wire_dtype, H)

    if out_unique_x is None:
        out_unique_x = np.zeros((U_max, H), dtype=np.uint16)
    else:
        out_unique_x.fill(0)
    if out_unique_e is None:
        out_unique_e = np.full((U_max, K), sentinel_slot, dtype=np.int32)
    else:
        out_unique_e.fill(sentinel_slot)
    if out_unique_w is None:
        out_unique_w = np.zeros((U_max, K), dtype=np.float32)
    else:
        out_unique_w.fill(0.0)
    if out_peer_offsets is None:
        out_peer_offsets = np.zeros((A,), dtype=np.int32)
    if out_num_unique is None:
        out_num_unique = np.zeros((1,), dtype=np.int32)

    psum_a = np.cumsum(pt_np, dtype=np.int32)
    out_peer_offsets[:] = psum_a - pt_np
    total_u = int(psum_a[-1]) if A > 0 else 0
    out_num_unique[0] = total_u

    for a in range(A):
        cnt = int(pt_np[a])
        base_u = int(out_peer_offsets[a])
        for pos in range(cnt):
            u = base_u + pos
            if u >= U_max:
                break
            off = pos * tok_wire_stride
            raw_act = recv_mb[a, off : off + act_bytes]
            raw_meta = recv_mb[a, off + act_bytes : off + tok_wire_stride].view(np.int32)
            if wire_dtype == XMESH_WIRE_BF16:
                out_unique_x[u] = raw_act.view(np.uint16)
            else:
                q_u8 = raw_act[:H]
                sc_f32 = raw_act[H:].view(np.float32)
                out_unique_x[u] = _np_f32_to_bf16_u16(dequantize_fp8_e4m3fn_blk128(q_u8, sc_f32))
            eids = raw_meta[1 : 1 + K]
            ws = raw_meta[1 + K : 1 + 2 * K].view(np.float32)
            v = (eids >= 0) & (eids < E)
            lslots = np.where(v, g2l_np[np.clip(eids, 0, E - 1)], -1)
            out_unique_e[u] = np.where(lslots >= 0, lslots, sentinel_slot)
            out_unique_w[u] = np.where(lslots >= 0, ws, np.float32(0.0))

    return {
        "unique_x": out_unique_x,
        "unique_e": out_unique_e,
        "unique_w": out_unique_w,
        "peer_offsets": out_peer_offsets,
        "num_unique": out_num_unique,
    }


def xmesh_f_pack_combine(
    out_rows: Any,
    row_token_map: Any,
    row_expert_slot: Any,
    peer_tokens: Any,
    peer_offsets: Any,
    send_ring_buf: Any,
    *,
    mb_id: int = 0,
    max_unique_tokens: int,
    wire_dtype: int = XMESH_WIRE_BF16,
    out_peer_nbytes: Optional[Any] = None,
    out_reduced_unique: Optional[Any] = None,
    prefer_triton: bool = True,
) -> Tuple[Any, Any]:
    """
    F-side static reduce-by-token_map + Combine pack (BF16 or FP8_BLK128).
    Tail sentinel rows (`row_expert_slot < 0` or `row_token_map < 0`) are ignored.
    """
    send_mb = _resolve_send_view(send_ring_buf, mb_id)
    A = int(send_mb.shape[0])
    slot_bytes = int(send_mb.shape[1])
    M_max = int(out_rows.shape[0])
    H = int(out_rows.shape[1])
    U_max = int(max_unique_tokens)
    tok_wire_stride = get_wire_token_stride(wire_dtype, H, meta_ints_per_token=0)

    if HAS_TORCH and isinstance(out_rows, torch.Tensor):
        dev = out_rows.device
        if out_peer_nbytes is None:
            out_peer_nbytes = torch.zeros((A,), dtype=torch.int64, device=dev)
        if out_reduced_unique is None:
            out_reduced_unique = torch.zeros((U_max, H), dtype=torch.float32, device=dev)
        else:
            out_reduced_unique.zero_()

        pt_i32 = peer_tokens.to(torch.int32)
        po_i32 = peer_offsets.to(torch.int32)
        out_peer_nbytes.copy_(pt_i32.to(torch.int64) * tok_wire_stride)

        if (
            prefer_triton
            and HAS_TRITON
            and dev.type == "cuda"
            and send_mb.is_contiguous()
            and out_reduced_unique.is_contiguous()
        ):
            if M_max > 0 and H > 0:
                grid_h = (H + XMESH_FP8_BLOCK_SIZE - 1) // XMESH_FP8_BLOCK_SIZE
                _f_reduce_by_tmap_triton_kernel[(M_max, grid_h)](
                    out_rows,
                    row_token_map,
                    row_expert_slot,
                    out_reduced_unique,
                    out_rows.stride(0),
                    out_reduced_unique.stride(0),
                    H,
                    U_max,
                    BLOCK_H=XMESH_FP8_BLOCK_SIZE,
                )
            max_pos = max(1, min(U_max, slot_bytes // tok_wire_stride))
            num_blk = (H + XMESH_FP8_BLOCK_SIZE - 1) // XMESH_FP8_BLOCK_SIZE
            if A > 0:
                _f_pack_combine_triton_kernel[(A, max_pos)](
                out_reduced_unique,
                send_mb,
                pt_i32,
                po_i32,
                out_reduced_unique.stride(0),
                slot_bytes,
                tok_wire_stride,
                H,
                WIRE_DTYPE=wire_dtype,
                NUM_BLK=num_blk,
            )
            return pt_i32, out_peer_nbytes

        valid = (row_expert_slot >= 0) & (row_token_map >= 0) & (row_token_map < U_max)
        safe_tmap = torch.where(valid, row_token_map, torch.full_like(row_token_map, U_max)).to(torch.int64)
        sink_u = torch.zeros((U_max + 1, H), dtype=torch.float32, device=dev)
        masked_rows = torch.where(valid.unsqueeze(-1), out_rows.to(torch.float32), torch.zeros((1, 1), dtype=torch.float32, device=dev))
        sink_u.index_add_(0, safe_tmap, masked_rows)
        out_reduced_unique.copy_(sink_u[:U_max])

        # Pure PyTorch static fallback
        if wire_dtype == XMESH_WIRE_BF16:
            u_bytes = out_reduced_unique.to(torch.bfloat16).contiguous().view(torch.uint8).view(U_max, H * 2)
        else:
            q_u8, sc_f32 = quantize_fp8_e4m3fn_blk128(out_reduced_unique)
            u_bytes = torch.cat([q_u8.view(U_max, H), sc_f32.contiguous().view(torch.uint8).view(U_max, -1)], dim=1)

        max_pos = slot_bytes // tok_wire_stride
        pos_grid = torch.arange(max_pos, dtype=torch.int32, device=dev).view(1, max_pos).expand(A, max_pos)
        valid_ap = pos_grid < pt_i32.view(A, 1)
        u_grid = (po_i32.view(A, 1) + pos_grid).clamp(0, U_max - 1).to(torch.int64)
        gathered = u_bytes[u_grid.reshape(-1)].view(A, max_pos, tok_wire_stride)
        gathered = torch.where(valid_ap.unsqueeze(-1), gathered, torch.zeros_like(gathered))
        send_mb[:, : max_pos * tok_wire_stride].copy_(gathered.reshape(A, max_pos * tok_wire_stride))
        return pt_i32, out_peer_nbytes

    # NumPy CPU fallback
    rows_np = np.asarray(out_rows)
    if rows_np.dtype == np.uint16:
        rows_f32 = _np_bf16_u16_to_f32(rows_np)
    else:
        rows_f32 = rows_np.astype(np.float32)

    tmap_np = np.asarray(row_token_map, dtype=np.int32)
    slot_np = np.asarray(row_expert_slot, dtype=np.int32)
    pt_np = np.asarray(peer_tokens, dtype=np.int32)
    po_np = np.asarray(peer_offsets, dtype=np.int32)

    if out_peer_nbytes is None:
        out_peer_nbytes = np.zeros((A,), dtype=np.int64)
    if out_reduced_unique is None:
        out_reduced_unique = np.zeros((U_max, H), dtype=np.float32)
    else:
        out_reduced_unique.fill(0.0)

    for r in range(M_max):
        if slot_np[r] >= 0 and 0 <= tmap_np[r] < U_max:
            out_reduced_unique[tmap_np[r]] += rows_f32[r]

    if wire_dtype == XMESH_WIRE_BF16:
        u_bytes = _np_f32_to_bf16_u16(out_reduced_unique).view(np.uint8).reshape(U_max, H * 2)
    else:
        q_u8, sc_f32 = quantize_fp8_e4m3fn_blk128(out_reduced_unique)
        u_bytes = np.concatenate(
            [q_u8.reshape(U_max, H), sc_f32.view(np.uint8).reshape(U_max, -1)],
            axis=1,
        )

    for a in range(A):
        cnt = int(pt_np[a])
        base_u = int(po_np[a])
        for pos in range(cnt):
            off = pos * tok_wire_stride
            send_mb[a, off : off + tok_wire_stride] = u_bytes[base_u + pos]
        out_peer_nbytes[a] = cnt * tok_wire_stride

    return pt_np, out_peer_nbytes


def xmesh_f_reduce_and_pack_combine(
    out_rows: Any,
    row_token_map: Any,
    row_expert_slot: Any,
    peer_tokens: Any,
    peer_offsets: Any,
    send_ring_buf: Any,
    *,
    mb_id: int = 0,
    max_unique_tokens: int,
    wire_dtype: int = XMESH_WIRE_BF16,
    token_row_map: Optional[Any] = None,
    out_peer_nbytes: Optional[Any] = None,
    prefer_triton: bool = True,
    skip_nbytes_compute: bool = False,
) -> Tuple[Any, Any]:
    """
    Fused F-side register-level reduction + Combine wire packing (BF16 or FP8_BLK128).
    Reads `out_rows` directly via `token_row_map` (or `row_token_map` fallback),
    masks out dirty/sentinel tail rows with `row_expert_slot >= 0`, reduces in
    FP32 registers, and writes quantized BF16/FP8_BLK128 directly into
    `send_ring_buf[mb_id, peer, :]` without intermediate `sink` HBM traffic.
    """
    send_mb = _resolve_send_view(send_ring_buf, mb_id)
    A = int(send_mb.shape[0])
    slot_bytes = int(send_mb.shape[1])
    M_max = int(out_rows.shape[0])
    H = int(out_rows.shape[1])
    U_max = int(max_unique_tokens)
    tok_wire_stride = get_wire_token_stride(wire_dtype, H, meta_ints_per_token=0)

    if HAS_TORCH and isinstance(out_rows, torch.Tensor):
        dev = out_rows.device
        pt_i32 = _as_contiguous_dtype(peer_tokens, torch.int32)
        po_i32 = _as_contiguous_dtype(peer_offsets, torch.int32)
        if out_peer_nbytes is None:
            out_peer_nbytes = torch.zeros((A,), dtype=torch.int64, device=dev)
        if not skip_nbytes_compute:
            out_peer_nbytes.copy_(pt_i32.to(torch.int64) * tok_wire_stride)

        if U_max <= 0 or A <= 0 or H <= 0:
            return pt_i32, out_peer_nbytes

        rtm_i32 = _as_contiguous_dtype(row_token_map, torch.int32)
        res_i32 = _as_contiguous_dtype(row_expert_slot, torch.int32)
        has_trm = token_row_map is not None
        if has_trm:
            trm_i32 = _as_contiguous_dtype(token_row_map, torch.int32)
            k_trm = max(1, int(trm_i32.shape[1]))
        else:
            trm_i32 = rtm_i32
            k_trm = 1

        if (
            prefer_triton
            and HAS_TRITON
            and dev.type == "cuda"
            and send_mb.is_contiguous()
            and out_rows.is_contiguous()
        ):
            max_pos = max(1, min(U_max, slot_bytes // tok_wire_stride))
            num_blk = (H + XMESH_FP8_BLOCK_SIZE - 1) // XMESH_FP8_BLOCK_SIZE
            _f_reduce_and_pack_combine_triton_kernel[(A, max_pos, num_blk)](
                out_rows,
                rtm_i32,
                res_i32,
                trm_i32,
                send_mb,
                pt_i32,
                po_i32,
                out_rows.stride(0),
                slot_bytes,
                tok_wire_stride,
                H,
                M_max,
                U_max,
                K=k_trm,
                WIRE_DTYPE=wire_dtype,
                HAS_TOKEN_ROW_MAP=1 if has_trm else 0,
                num_warps=4,
            )
            return pt_i32, out_peer_nbytes

        # Pure PyTorch static fallback (matches Triton register-level FP32 reduction)
        valid = (res_i32 >= 0) & (rtm_i32 >= 0) & (rtm_i32 < U_max)
        safe_tmap = torch.where(valid, rtm_i32, torch.full_like(rtm_i32, U_max)).to(torch.int64)
        sink_u = torch.zeros((U_max + 1, H), dtype=torch.float32, device=dev)
        if M_max > 0:
            masked_rows = torch.where(
                valid.unsqueeze(-1),
                out_rows.to(torch.float32),
                torch.zeros((1, 1), dtype=torch.float32, device=dev),
            )
            sink_u.index_add_(0, safe_tmap, masked_rows)
        reduced_u = sink_u[:U_max]

        if wire_dtype == XMESH_WIRE_BF16:
            u_bytes = reduced_u.to(torch.bfloat16).contiguous().view(torch.uint8).view(U_max, H * 2)
        else:
            q_u8, sc_f32 = quantize_fp8_e4m3fn_blk128(reduced_u)
            u_bytes = torch.cat([q_u8.view(U_max, H), sc_f32.contiguous().view(torch.uint8).view(U_max, -1)], dim=1)

        max_pos = slot_bytes // tok_wire_stride
        if max_pos > 0:
            pos_grid = torch.arange(max_pos, dtype=torch.int32, device=dev).view(1, max_pos).expand(A, max_pos)
            valid_ap = pos_grid < pt_i32.view(A, 1)
            u_grid = (po_i32.view(A, 1) + pos_grid).clamp(0, max(0, U_max - 1)).to(torch.int64)
            gathered = u_bytes[u_grid.reshape(-1)].view(A, max_pos, tok_wire_stride)
            gathered = torch.where(valid_ap.unsqueeze(-1), gathered, torch.zeros_like(gathered))
            send_mb[:, : max_pos * tok_wire_stride].copy_(gathered.reshape(A, max_pos * tok_wire_stride))
        return pt_i32, out_peer_nbytes

    # NumPy CPU fallback
    rows_np = np.asarray(out_rows)
    if rows_np.dtype == np.uint16:
        rows_f32 = _np_bf16_u16_to_f32(rows_np)
    else:
        rows_f32 = rows_np.astype(np.float32)

    tmap_np = np.asarray(row_token_map, dtype=np.int32)
    slot_np = np.asarray(row_expert_slot, dtype=np.int32)
    pt_np = np.asarray(peer_tokens, dtype=np.int32)
    po_np = np.asarray(peer_offsets, dtype=np.int32)

    if out_peer_nbytes is None:
        out_peer_nbytes = np.zeros((A,), dtype=np.int64)
    if U_max <= 0 or A <= 0 or H <= 0:
        out_peer_nbytes.fill(0)
        return pt_np, out_peer_nbytes

    reduced_np = np.zeros((U_max, H), dtype=np.float32)
    for r in range(M_max):
        if slot_np[r] >= 0 and 0 <= tmap_np[r] < U_max:
            reduced_np[tmap_np[r]] += rows_f32[r]

    if wire_dtype == XMESH_WIRE_BF16:
        u_bytes = _np_f32_to_bf16_u16(reduced_np).view(np.uint8).reshape(U_max, H * 2)
    else:
        q_u8, sc_f32 = quantize_fp8_e4m3fn_blk128(reduced_np)
        u_bytes = np.concatenate(
            [q_u8.reshape(U_max, H), sc_f32.view(np.uint8).reshape(U_max, -1)],
            axis=1,
        )

    for a in range(A):
        cnt = int(pt_np[a])
        base_u = int(po_np[a])
        for pos in range(cnt):
            off = pos * tok_wire_stride
            send_mb[a, off : off + tok_wire_stride] = u_bytes[base_u + pos]
        out_peer_nbytes[a] = cnt * tok_wire_stride

    return pt_np, out_peer_nbytes


def xmesh_f_unpack_direct_to_nvfp4(
    recv_ring_buf: Any,
    peer_tokens: Any,
    global_to_local_slot: Any,
    a1_gscale: Any,
    *,
    mb_id: int = 0,
    op_type: int = XMESH_OP_DISPATCH,
    hidden_size: int,
    top_k: int,
    num_local_experts: int,
    max_unique_tokens: int,
    out_x_fp4: Optional[Any] = None,
    out_x_sf: Optional[Any] = None,
    out_unique_e: Optional[Any] = None,
    out_unique_w: Optional[Any] = None,
    out_peer_offsets: Optional[Any] = None,
    out_num_unique: Optional[Any] = None,
    blk_per_cta: int = 6,
    num_warps: int = 1,
    prefer_triton: bool = True,
) -> Dict[str, Any]:
    """Fused F-side FP8_BLK128 wire unpack directly into NVFP4 E2M1 + UE4M3 block-16 scales.

    Eliminates intermediate BF16 HBM round-trip and separate `ops.scaled_fp4_quant` launch
    on Blackwell/Hopper CUDA FFN ranks using `FLASHINFER_CUTEDSL` Direct K-way MoE.
    """
    recv_mb = _resolve_recv_view(recv_ring_buf, op_type, mb_id)
    A = int(recv_mb.shape[0])
    slot_bytes = int(recv_mb.shape[1])
    H = int(hidden_size)
    K = int(top_k)
    E = int(global_to_local_slot.shape[0])
    sentinel_slot = int(num_local_experts)
    U_max = int(max_unique_tokens)
    if H % 128 != 0:
        raise ValueError(f"xmesh_f_unpack_direct_to_nvfp4 requires hidden_size % 128 == 0 (got {H})")
    meta_ints = 1 + 2 * K
    tok_wire_stride = get_wire_token_stride(XMESH_WIRE_FP8_BLK128, H, meta_ints)
    num_blk128 = H // 128

    if HAS_TORCH and isinstance(recv_mb, torch.Tensor):
        dev = recv_mb.device
        if out_x_fp4 is None:
            out_x_fp4 = torch.zeros((U_max, H // 2), dtype=torch.uint8, device=dev)
        if out_x_sf is None:
            out_x_sf = torch.zeros((U_max, H // 16), dtype=torch.uint8, device=dev)
        if out_unique_e is None:
            out_unique_e = torch.full((U_max, K), sentinel_slot, dtype=torch.int32, device=dev)
        if out_unique_w is None:
            out_unique_w = torch.zeros((U_max, K), dtype=torch.float32, device=dev)
        if out_peer_offsets is None:
            out_peer_offsets = torch.zeros((A,), dtype=torch.int32, device=dev)
        if out_num_unique is None:
            out_num_unique = torch.zeros((1,), dtype=torch.int32, device=dev)

        pt_i32 = peer_tokens if peer_tokens.dtype == torch.int32 else peer_tokens.to(torch.int32)
        g2l_i32 = global_to_local_slot if global_to_local_slot.dtype == torch.int32 else global_to_local_slot.to(torch.int32)
        gs_f32 = a1_gscale if a1_gscale.dtype == torch.float32 else a1_gscale.to(torch.float32)
        is_nvidia_cuda = bool(dev.type == "cuda" and getattr(torch.version, "hip", None) is None)

        if (
            prefer_triton
            and is_nvidia_cuda
            and recv_mb.is_contiguous()
            and A > 0
            and U_max > 0
            and (H % 128) == 0
            and (H // 16) <= 1024
            and (slot_bytes % 4) == 0
            and (tok_wire_stride % 4) == 0
            and (recv_mb.data_ptr() % 4) == 0
            and (out_x_fp4.data_ptr() % 8) == 0
            and out_x_fp4.is_contiguous()
            and out_x_sf.is_contiguous()
            and out_unique_e.is_contiguous()
            and out_unique_w.is_contiguous()
            and out_peer_offsets.is_contiguous()
            and out_num_unique.is_contiguous()
        ):
            _f_ops = _get_r20_sm100_f_ops()
            _f_ext = None
            if _f_ops is not None and _f_ops.is_native_f_glue_enabled():
                _f_ext = _f_ops._EXT_MOD if _is_graph_capturing() else _f_ops.load_ext(fail_fast=False)
            if _f_ext is not None:
                _f_ext.launch_unpack_nvfp4(
                    recv_mb,
                    pt_i32.contiguous(),
                    g2l_i32.contiguous(),
                    gs_f32.contiguous(),
                    out_x_fp4,
                    out_x_sf,
                    out_unique_e,
                    out_unique_w,
                    out_peer_offsets,
                    out_num_unique,
                    slot_bytes,
                    tok_wire_stride,
                    H,
                    E,
                    sentinel_slot,
                    U_max,
                    K,
                )
                return {
                    "x_fp4": out_x_fp4,
                    "x_sf": out_x_sf,
                    "unique_e": out_unique_e,
                    "unique_w": out_unique_w,
                    "peer_offsets": out_peer_offsets,
                    "num_unique": out_num_unique,
                }

        if (
            prefer_triton
            and HAS_TRITON
            and is_nvidia_cuda
            and recv_mb.is_contiguous()
            and A > 0
        ):
            k_pad = _next_pow2(K)
            blk = max(1, int(blk_per_cta))
            h_tiles = (num_blk128 + blk - 1) // blk
            _f_unpack_direct_to_nvfp4_triton_kernel[(U_max, h_tiles)](
                recv_mb,
                pt_i32,
                g2l_i32.contiguous(),
                gs_f32.contiguous(),
                out_x_fp4,
                out_x_sf,
                out_unique_e,
                out_unique_w,
                out_peer_offsets,
                out_num_unique,
                slot_bytes,
                tok_wire_stride,
                H,
                E,
                sentinel_slot,
                U_max,
                A_MAX=A,
                K=K,
                K_PAD=k_pad,
                NUM_BLK128=num_blk128,
                BLK_PER_CTA=blk,
                num_warps=max(1, int(num_warps)),
            )
            return {
                "x_fp4": out_x_fp4,
                "x_sf": out_x_sf,
                "unique_e": out_unique_e,
                "unique_w": out_unique_w,
                "peer_offsets": out_peer_offsets,
                "num_unique": out_num_unique,
            }

        # Portable PyTorch reference fallback (CPU/unit-tests)
        unp = xmesh_f_unpack_direct(
            recv_ring_buf,
            pt_i32,
            g2l_i32,
            mb_id=mb_id,
            op_type=op_type,
            hidden_size=H,
            top_k=K,
            num_local_experts=num_local_experts,
            max_unique_tokens=U_max,
            wire_dtype=XMESH_WIRE_FP8_BLK128,
            out_unique_e=out_unique_e,
            out_unique_w=out_unique_w,
            out_peer_offsets=out_peer_offsets,
            out_num_unique=out_num_unique,
            prefer_triton=False,
        )
        x_f32 = unp["unique_x"].to(torch.float32).reshape(U_max, H // 16, 16)
        gscale_val = float(gs_f32.reshape(-1)[0].item())
        amax = x_f32.abs().amax(dim=-1)
        sf_raw = (amax * gscale_val) / 6.0
        sf_u8 = _torch_f32_to_e4m3fn_u8(sf_raw.clamp(0.0, 448.0))
        sf_f32 = _torch_e4m3fn_u8_to_f32(sf_u8)
        inv_q = torch.where(sf_f32 > 0.0, gscale_val / sf_f32, torch.zeros_like(sf_f32)).unsqueeze(-1)
        scaled = x_f32 * inv_q
        sign = torch.where(scaled < 0.0, torch.tensor(8, dtype=torch.uint8, device=dev), torch.tensor(0, dtype=torch.uint8, device=dev))
        a_abs = scaled.abs()
        code = torch.zeros_like(sign)
        code = torch.where(a_abs > 0.25, torch.tensor(1, dtype=torch.uint8, device=dev), code)
        code = torch.where(a_abs >= 0.75, torch.tensor(2, dtype=torch.uint8, device=dev), code)
        code = torch.where(a_abs > 1.25, torch.tensor(3, dtype=torch.uint8, device=dev), code)
        code = torch.where(a_abs >= 1.75, torch.tensor(4, dtype=torch.uint8, device=dev), code)
        code = torch.where(a_abs > 2.5, torch.tensor(5, dtype=torch.uint8, device=dev), code)
        code = torch.where(a_abs >= 3.5, torch.tensor(6, dtype=torch.uint8, device=dev), code)
        code = torch.where(a_abs >= 5.0, torch.tensor(7, dtype=torch.uint8, device=dev), code)
        nib = (sign | code).reshape(U_max, H // 2, 2)
        out_x_fp4.copy_(nib[..., 0] | (nib[..., 1] << 4))
        out_x_sf.copy_(sf_u8)
        return {
            "x_fp4": out_x_fp4,
            "x_sf": out_x_sf,
            "unique_e": out_unique_e,
            "unique_w": out_unique_w,
            "peer_offsets": out_peer_offsets,
            "num_unique": out_num_unique,
        }

    raise TypeError("xmesh_f_unpack_direct_to_nvfp4 requires torch.Tensor inputs")


def xmesh_f_pack_combine_direct_v2(
    reduced_unique: Any,
    peer_tokens: Any,
    peer_offsets: Any,
    send_ring_buf: Any,
    *,
    mb_id: int = 0,
    wire_dtype: int = XMESH_WIRE_BF16,
    out_peer_nbytes: Optional[Any] = None,
    blk_per_cta: int = 8,
    num_warps: int = 1,
    prefer_triton: bool = True,
    skip_nbytes_compute: bool = False,
) -> Tuple[Any, Any]:
    """Dense 2D-grid (U_max, h_tiles) direct combine pack with hardware FP8 E4M3FN cast on CUDA."""
    send_mb = _resolve_send_view(send_ring_buf, mb_id)
    A = int(send_mb.shape[0])
    slot_bytes = int(send_mb.shape[1])
    U_max = int(reduced_unique.shape[0])
    H = int(reduced_unique.shape[1])
    tok_wire_stride = get_wire_token_stride(wire_dtype, H, meta_ints_per_token=0)

    if HAS_TORCH and isinstance(reduced_unique, torch.Tensor):
        dev = reduced_unique.device
        pt_i32 = _as_contiguous_dtype(peer_tokens, torch.int32)
        if out_peer_nbytes is None:
            out_peer_nbytes = torch.zeros((A,), dtype=torch.int64, device=dev)
        if not skip_nbytes_compute:
            out_peer_nbytes.copy_(pt_i32.to(torch.int64) * tok_wire_stride)

        if (
            prefer_triton
            and dev.type == "cuda"
            and getattr(torch.version, "hip", None) is None
            and wire_dtype == XMESH_WIRE_FP8_BLK128
            and reduced_unique.dtype == torch.bfloat16
            and send_mb.is_contiguous()
            and reduced_unique.is_contiguous()
            and A > 0
            and U_max > 0
            and (H % 128) == 0
            and (H // 16) <= 1024
            and (slot_bytes % 16) == 0
            and (tok_wire_stride % 16) == 0
            and (send_mb.data_ptr() % 16) == 0
            and (reduced_unique.data_ptr() % 16) == 0
            and ((reduced_unique.stride(0) * 2) % 16) == 0
        ):
            _f_ops = _get_r20_sm100_f_ops()
            _f_ext = None
            if _f_ops is not None and _f_ops.is_native_f_glue_enabled():
                _f_ext = _f_ops._EXT_MOD if _is_graph_capturing() else _f_ops.load_ext(fail_fast=False)
            if _f_ext is not None:
                _f_ext.launch_pack_combine_fp8(
                    reduced_unique,
                    send_mb,
                    pt_i32,
                    slot_bytes,
                    tok_wire_stride,
                    H,
                )
                return pt_i32, out_peer_nbytes

        if (
            prefer_triton
            and HAS_TRITON
            and dev.type == "cuda"
            and send_mb.is_contiguous()
            and reduced_unique.is_contiguous()
            and A > 0
            and U_max > 0
        ):
            num_blk128 = (H + XMESH_FP8_BLOCK_SIZE - 1) // XMESH_FP8_BLOCK_SIZE
            blk = max(1, int(blk_per_cta))
            h_tiles = (num_blk128 + blk - 1) // blk
            use_hw_e4m3 = bool(getattr(torch.version, "hip", None) is None)
            _f_pack_combine_direct_v2_triton_kernel[(U_max, h_tiles)](
                reduced_unique,
                send_mb,
                pt_i32,
                reduced_unique.stride(0),
                slot_bytes,
                tok_wire_stride,
                H,
                A_MAX=A,
                WIRE_DTYPE=wire_dtype,
                NUM_BLK128=num_blk128,
                BLK_PER_CTA=blk,
                USE_HW_E4M3NV=use_hw_e4m3,
                num_warps=max(1, int(num_warps)),
            )
            return pt_i32, out_peer_nbytes

    return xmesh_f_pack_combine_direct(
        reduced_unique,
        peer_tokens,
        peer_offsets,
        send_ring_buf,
        mb_id=mb_id,
        wire_dtype=wire_dtype,
        out_peer_nbytes=out_peer_nbytes,
        prefer_triton=prefer_triton,
        skip_nbytes_compute=skip_nbytes_compute,
    )


def xmesh_f_pack_combine_direct(
    reduced_unique: Any,
    peer_tokens: Any,
    peer_offsets: Any,
    send_ring_buf: Any,
    *,
    mb_id: int = 0,
    wire_dtype: int = XMESH_WIRE_BF16,
    out_peer_nbytes: Optional[Any] = None,
    prefer_triton: bool = True,
    skip_nbytes_compute: bool = False,
) -> Tuple[Any, Any]:
    """Pack already-reduced [U_max, H] expert outputs directly to send_ring_buf[mb_id]."""
    send_mb = _resolve_send_view(send_ring_buf, mb_id)
    A = int(send_mb.shape[0])
    slot_bytes = int(send_mb.shape[1])
    U_max = int(reduced_unique.shape[0])
    H = int(reduced_unique.shape[1])
    tok_wire_stride = get_wire_token_stride(wire_dtype, H, meta_ints_per_token=0)

    if HAS_TORCH and isinstance(reduced_unique, torch.Tensor):
        dev = reduced_unique.device
        pt_i32 = _as_contiguous_dtype(peer_tokens, torch.int32)
        po_i32 = _as_contiguous_dtype(peer_offsets, torch.int32)
        if out_peer_nbytes is None:
            out_peer_nbytes = torch.zeros((A,), dtype=torch.int64, device=dev)
        if not skip_nbytes_compute:
            out_peer_nbytes.copy_(pt_i32.to(torch.int64) * tok_wire_stride)

        if (
            prefer_triton
            and HAS_TRITON
            and dev.type == "cuda"
            and send_mb.is_contiguous()
            and reduced_unique.is_contiguous()
            and A > 0
        ):
            max_pos = max(1, min(U_max, slot_bytes // tok_wire_stride))
            num_blk = (H + XMESH_FP8_BLOCK_SIZE - 1) // XMESH_FP8_BLOCK_SIZE
            _f_pack_combine_triton_kernel[(A, max_pos)](
                reduced_unique,
                send_mb,
                pt_i32,
                po_i32,
                reduced_unique.stride(0),
                slot_bytes,
                tok_wire_stride,
                H,
                WIRE_DTYPE=wire_dtype,
                NUM_BLK=num_blk,
                num_warps=2,
            )
            return pt_i32, out_peer_nbytes

        if wire_dtype == XMESH_WIRE_BF16:
            u_bytes = reduced_unique.to(torch.bfloat16).contiguous().view(torch.uint8).view(U_max, H * 2)
        else:
            q_u8, sc_f32 = quantize_fp8_e4m3fn_blk128(reduced_unique)
            u_bytes = torch.cat([q_u8.view(U_max, H), sc_f32.contiguous().view(torch.uint8).view(U_max, -1)], dim=1)
        max_pos = slot_bytes // tok_wire_stride
        pos_grid = torch.arange(max_pos, dtype=torch.int32, device=dev).view(1, max_pos).expand(A, max_pos)
        valid_ap = pos_grid < pt_i32.view(A, 1)
        u_grid = (po_i32.view(A, 1) + pos_grid).clamp(0, max(0, U_max - 1)).to(torch.int64)
        gathered = u_bytes[u_grid.reshape(-1)].view(A, max_pos, tok_wire_stride)
        gathered = torch.where(valid_ap.unsqueeze(-1), gathered, torch.zeros_like(gathered))
        send_mb[:, : max_pos * tok_wire_stride].copy_(gathered.reshape(A, max_pos * tok_wire_stride))
        return pt_i32, out_peer_nbytes

    # NumPy CPU fallback
    ru_np = np.asarray(reduced_unique)
    if ru_np.dtype == np.uint16:
        ru_f32 = _np_bf16_u16_to_f32(ru_np)
    else:
        ru_f32 = ru_np.astype(np.float32)
    pt_np = np.asarray(peer_tokens, dtype=np.int32)
    po_np = np.asarray(peer_offsets, dtype=np.int32)
    if out_peer_nbytes is None:
        out_peer_nbytes = np.zeros((A,), dtype=np.int64)
    if wire_dtype == XMESH_WIRE_BF16:
        u_bytes = _np_f32_to_bf16_u16(ru_f32).view(np.uint8).reshape(U_max, H * 2)
    else:
        q_u8, sc_f32 = quantize_fp8_e4m3fn_blk128(ru_f32)
        u_bytes = np.concatenate([q_u8.reshape(U_max, H), sc_f32.view(np.uint8).reshape(U_max, -1)], axis=1)
    for a in range(A):
        cnt = int(pt_np[a])
        base_u = int(po_np[a])
        for pos in range(cnt):
            off = pos * tok_wire_stride
            send_mb[a, off : off + tok_wire_stride] = u_bytes[base_u + pos]
        out_peer_nbytes[a] = cnt * tok_wire_stride
    return pt_np, out_peer_nbytes


def xmesh_a_combine_scatter_add(
    recv_ring_buf: Any,
    peer_tokens: Any,
    tok_to_peer_pos: Any,
    out_residual: Any,
    *,
    residual: Optional[Any] = None,
    combine_scale: float = 1.0,
    mb_id: int = 0,
    op_type: int = XMESH_OP_COMBINE,
    wire_dtype: int = XMESH_WIRE_BF16,
    zero_init: bool = False,
    prefer_triton: bool = True,
) -> Any:
    """
    A-side static unpack + scatter_add reduction from recv_ring_buf[COMBINE, mb, f]
    directly into residual stream out_residual[B_max, H].
    When `combine_scale != 1.0`, multiplies the combined routed output by `combine_scale`
    in FP32 before adding `residual` (fuses routed_scaling_factor + shared_output add).
    When `residual` is provided, stores `residual + combine_scale * combined` directly
    into `out_residual` in a single kernel.
    When `residual is None` and `zero_init=True`, directly overwrites `out_residual`
    without reading it or launching a prior `.zero_()` kernel.
    """
    recv_mb = _resolve_recv_view(recv_ring_buf, op_type, mb_id)
    F = int(recv_mb.shape[0])
    slot_bytes = int(recv_mb.shape[1])
    B_max = int(out_residual.shape[0])
    H = int(out_residual.shape[1])
    tok_wire_stride = get_wire_token_stride(wire_dtype, H, meta_ints_per_token=0)
    scale_f = float(combine_scale)
    apply_scale = 1 if scale_f != 1.0 else 0

    if HAS_TORCH and isinstance(out_residual, torch.Tensor):
        if B_max == 0 or F == 0 or H == 0:
            return out_residual
        dev = out_residual.device
        pt_i32 = _as_contiguous_dtype(peer_tokens, torch.int32)
        t2p_i32 = _as_contiguous_dtype(tok_to_peer_pos, torch.int32)
        has_res = 1 if residual is not None else 0

        if (
            prefer_triton
            and HAS_TRITON
            and dev.type == "cuda"
            and recv_mb.is_contiguous()
            and out_residual.is_contiguous()
            and (residual is None or residual.is_contiguous())
            and H % XMESH_FP8_BLOCK_SIZE == 0
        ):
            grid_h = (H + XMESH_FP8_BLOCK_SIZE - 1) // XMESH_FP8_BLOCK_SIZE
            res_arg = residual if residual is not None else out_residual
            use_hw_fnuz = 1 if (_IS_ROCM and _HAS_TRITON_E4B8) else 0
            nw = 1 if _IS_ROCM else 4
            _a_combine_scatter_add_triton_kernel[(B_max, grid_h)](
                recv_mb,
                pt_i32,
                t2p_i32,
                out_residual,
                res_arg,
                out_residual.stride(0),
                res_arg.stride(0) if has_res else 0,
                slot_bytes,
                tok_wire_stride,
                H,
                scale_f,
                WIRE_DTYPE=wire_dtype,
                ZERO_INIT=zero_init,
                HAS_RESIDUAL=has_res,
                APPLY_SCALE=apply_scale,
                NUM_F=F,
                BLOCK_H=XMESH_FP8_BLOCK_SIZE,
                USE_HW_FNUZ=use_hw_fnuz,
                num_warps=nw,
            )
            return out_residual

        # Pure PyTorch static fallback
        max_pos = slot_bytes // tok_wire_stride
        raw_fp = recv_mb[:, : max_pos * tok_wire_stride].view(F, max_pos, tok_wire_stride)
        if wire_dtype == XMESH_WIRE_BF16:
            decoded_fp = raw_fp.view(torch.bfloat16).view(F, max_pos, H).to(torch.float32)
        else:
            q_fp = raw_fp[:, :, :H]
            sc_fp = raw_fp[:, :, H:].contiguous().view(torch.float32)
            decoded_fp = dequantize_fp8_e4m3fn_blk128(q_fp, sc_fp)

        valid_bf = (t2p_i32 >= 0) & (t2p_i32 < pt_i32.view(1, F)) & (t2p_i32 < max_pos)
        safe_pos = torch.where(valid_bf, t2p_i32, torch.zeros_like(t2p_i32)).to(torch.int64)  # [B_max, F]

        f_idx = torch.arange(F, dtype=torch.int64, device=dev).view(1, F).expand(B_max, F)
        gathered = decoded_fp[f_idx, safe_pos]  # [B_max, F, H]
        gathered = torch.where(valid_bf.unsqueeze(-1), gathered, torch.zeros_like(gathered))
        summed = gathered.sum(dim=1)  # [B_max, H] fp32
        if apply_scale:
            summed = summed * scale_f
        if residual is not None:
            out_residual.copy_((residual.to(torch.float32) + summed).to(out_residual.dtype))
        elif zero_init:
            out_residual.copy_(summed.to(out_residual.dtype))
        else:
            out_residual.copy_((out_residual.to(torch.float32) + summed).to(out_residual.dtype))
        return out_residual

    # NumPy CPU fallback
    if B_max == 0 or F == 0 or H == 0:
        return out_residual
    pt_np = np.asarray(peer_tokens, dtype=np.int32)
    t2p_np = np.asarray(tok_to_peer_pos, dtype=np.int32)
    combined = np.zeros((B_max, H), dtype=np.float32)

    for f in range(F):
        cnt = int(pt_np[f])
        for t in range(B_max):
            pos = int(t2p_np[t, f])
            if 0 <= pos < cnt:
                off = pos * tok_wire_stride
                raw = recv_mb[f, off : off + tok_wire_stride]
                if wire_dtype == XMESH_WIRE_BF16:
                    combined[t] += _np_bf16_u16_to_f32(raw.view(np.uint16))
                else:
                    q_u8 = raw[:H]
                    sc_f32 = raw[H:].view(np.float32)
                    combined[t] += dequantize_fp8_e4m3fn_blk128(q_u8, sc_f32)

    if apply_scale:
        combined *= scale_f

    if residual is not None:
        res_np = np.asarray(residual)
        base = _np_bf16_u16_to_f32(res_np) if res_np.dtype == np.uint16 else res_np.astype(np.float32, copy=False)
        acc = base + combined
    elif zero_init:
        acc = combined
    elif out_residual.dtype == np.uint16:
        acc = _np_bf16_u16_to_f32(out_residual) + combined
    else:
        acc = out_residual.astype(np.float32, copy=False) + combined

    if out_residual.dtype == np.uint16:
        out_residual[:] = _np_f32_to_bf16_u16(acc)
    else:
        out_residual[:] = acc.astype(out_residual.dtype)
    return out_residual


# =============================================================================
# Graph-Capturable Mapped-Host Doorbell & Wait Primitives
# =============================================================================

def _try_stream_wait_value32(stream_ptr: int, dev_ptr: int, value: int, is_hip: bool = False) -> bool:
    """Best-effort CUDA/HIP driver cuStreamWaitValue32/hipStreamWaitValue32."""
    if stream_ptr == 0 or dev_ptr == 0:
        return False
    libs = ("libamdhip64.so",) if is_hip else ("libcuda.so.1", "libcuda.so")
    fn_name = "hipStreamWaitValue32" if is_hip else "cuStreamWaitValue32_v2"
    for lib_name in libs:
        try:
            lib = ctypes.CDLL(lib_name)
            fn = getattr(lib, fn_name, None) or (getattr(lib, "cuStreamWaitValue32", None) if not is_hip else None)
            if fn is None:
                continue
            # flag 1 = CU_STREAM_WAIT_VALUE_GEQ
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
            fn.restype = ctypes.c_int
            rc = fn(ctypes.c_void_p(stream_ptr), ctypes.c_void_p(dev_ptr), ctypes.c_uint32(value), ctypes.c_uint32(1))
            if rc == 0:
                return True
        except Exception:
            continue
    return False


def _canonical_gpu_device(dev: Any) -> Any:
    if HAS_TORCH and isinstance(dev, torch.device) and dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def _is_graph_capturing() -> bool:
    if not (HAS_TORCH and torch.cuda.is_available()):
        return False
    fn = getattr(torch.cuda, "is_current_stream_capturing", None)
    return bool(fn()) if callable(fn) else False


_R20_DOORBELL_OPS_MOD: Any = None
_R20_DOORBELL_OPS_TRIED: bool = False
_R20_SM100_F_OPS_MOD: Any = None
_R20_SM100_F_OPS_TRIED: bool = False


def _get_r20_sm100_f_ops() -> Any:
    global _R20_SM100_F_OPS_MOD, _R20_SM100_F_OPS_TRIED
    if _R20_SM100_F_OPS_TRIED:
        return _R20_SM100_F_OPS_MOD
    _R20_SM100_F_OPS_TRIED = True
    try:
        import r20_sm100_f_ops as mod  # type: ignore[import-not-found]
        _R20_SM100_F_OPS_MOD = mod
        return mod
    except Exception:
        pass
    try:
        import importlib.util
        mod_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r20_sm100_f_ops.py")
        if os.path.isfile(mod_path):
            spec = importlib.util.spec_from_file_location("r20_sm100_f_ops", mod_path)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                sys.modules["r20_sm100_f_ops"] = mod
                spec.loader.exec_module(mod)
                _R20_SM100_F_OPS_MOD = mod
                return mod
    except Exception:
        pass
    return None


def _get_r20_doorbell_ops() -> Any:
    global _R20_DOORBELL_OPS_MOD, _R20_DOORBELL_OPS_TRIED
    if _R20_DOORBELL_OPS_TRIED:
        return _R20_DOORBELL_OPS_MOD
    _R20_DOORBELL_OPS_TRIED = True
    try:
        import r20_doorbell_ops as mod  # type: ignore[import-not-found]
        _R20_DOORBELL_OPS_MOD = mod
        return mod
    except Exception:
        pass
    try:
        import importlib.util
        mod_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r20_doorbell_ops.py")
        if os.path.isfile(mod_path):
            spec = importlib.util.spec_from_file_location("r20_doorbell_ops", mod_path)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                sys.modules["r20_doorbell_ops"] = mod
                spec.loader.exec_module(mod)
                _R20_DOORBELL_OPS_MOD = mod
                return mod
    except Exception:
        pass
    return None


def xmesh_prewarm_proxy_slot_tensors(proxy_or_slot: Any, device: Any) -> None:
    """
    Pre-allocate all per-slot mapped-host pointer and sequence tensors on GPU
    BEFORE entering CUDA/HIP Graph capture (zero pageable H2D copies during capture).
    """
    if not (HAS_TORCH and hasattr(proxy_or_slot, "arrays")):
        return
    dev = _canonical_gpu_device(torch.device(device))
    if dev.type != "cuda" or not torch.cuda.is_available():
        return
    if _is_graph_capturing():
        raise RuntimeError("xmesh_prewarm_proxy_slot_tensors must be called BEFORE CUDA/HIP Graph capture.")
    arrays = proxy_or_slot.arrays
    total_slots = int(getattr(arrays, "num_slots", getattr(arrays, "total_slots", 0)))
    if total_slots <= 0:
        return

    if HAS_TRITON:
        _check_triton_scope_sys(dev)
    _r20_db_ops = _get_r20_doorbell_ops()
    if _r20_db_ops is not None:
        _r20_db_ops.load_ext(fail_fast=False)

    db_gpu_base = int(getattr(arrays, "send_doorbells_gpu_ptr", 0))
    if db_gpu_base != 0:
        db_stride = ctypes.sizeof(type(arrays.send_doorbells[0]))
        db_addrs = [db_gpu_base + s * db_stride for s in range(total_slots)]
        db_addrs_t = torch.tensor(db_addrs, dtype=torch.int64, device=dev)
        db_seqs = [int(arrays.send_doorbells[s].go_seq) for s in range(total_slots)]
        db_seqs_t = torch.tensor(db_seqs, dtype=torch.int32, device=dev)
        setattr(proxy_or_slot, f"_db_addrs_base_{dev.index}", db_addrs_t)
        setattr(proxy_or_slot, f"_db_seq_base_{dev.index}", db_seqs_t)
        addr_cache = getattr(proxy_or_slot, "_db_addr_tensors", None)
        if addr_cache is None:
            addr_cache = {}
            setattr(proxy_or_slot, "_db_addr_tensors", addr_cache)
        seq_cache = getattr(proxy_or_slot, "_db_seq_tensors", None)
        if seq_cache is None:
            seq_cache = {}
            setattr(proxy_or_slot, "_db_seq_tensors", seq_cache)
        for s in range(total_slots):
            addr_cache[(dev, s)] = db_addrs_t[s : s + 1]
            seq_cache[(dev, s)] = db_seqs_t[s : s + 1]

    rf_gpu_base = int(getattr(arrays, "recv_flags_gpu_ptr", 0))
    if rf_gpu_base != 0:
        rf_stride = ctypes.sizeof(type(arrays.recv_flags[0]))
        rf_addrs = [rf_gpu_base + s * rf_stride for s in range(total_slots)]
        rf_addrs_t = torch.tensor(rf_addrs, dtype=torch.int64, device=dev)
        rf_exps = [int(arrays.recv_flags[s].ready_seq) + 1 for s in range(total_slots)]
        rf_exps_t = torch.tensor(rf_exps, dtype=torch.int32, device=dev)
        setattr(proxy_or_slot, f"_rf_addrs_base_{dev.index}", rf_addrs_t)
        setattr(proxy_or_slot, f"_rf_exp_base_{dev.index}", rf_exps_t)
        addr_cache = getattr(proxy_or_slot, "_rf_addr_tensors", None)
        if addr_cache is None:
            addr_cache = {}
            setattr(proxy_or_slot, "_rf_addr_tensors", addr_cache)
        exp_cache = getattr(proxy_or_slot, "_rf_exp_tensors", None)
        if exp_cache is None:
            exp_cache = {}
            setattr(proxy_or_slot, "_rf_exp_tensors", exp_cache)
        for s in range(total_slots):
            addr_cache[(dev, s)] = rf_addrs_t[s : s + 1]
            exp_cache[(dev, s)] = rf_exps_t[s : s + 1]


def xmesh_prewarm_triton_kernels(
    *,
    role: str,
    device: Any,
    num_peers: int,
    hidden_size: int,
    top_k: int,
    num_experts: int,
    num_local_experts: int = 1,
    wire_dtype: int = XMESH_WIRE_FP8_BLK128,
) -> None:
    """
    JIT-compile all XMesh Triton communication/doorbell/wait kernels on dummy GPU
    buffers BEFORE entering CUDA/HIP Graph capture so capture never triggers
    runtime Triton compilation or module loading.
    """
    if not (HAS_TORCH and HAS_TRITON):
        return
    dev = _canonical_gpu_device(torch.device(device))
    if dev.type != "cuda" or not torch.cuda.is_available():
        return
    if _is_graph_capturing():
        raise RuntimeError("xmesh_prewarm_triton_kernels must be called BEFORE CUDA/HIP Graph capture.")

    meta_ints = 1 + 2 * int(top_k)
    disp_stride = get_wire_token_stride(wire_dtype, hidden_size, meta_ints)
    comb_stride = get_wire_token_stride(wire_dtype, hidden_size, 0)
    slot_bytes = max(4096, disp_stride * 2, comb_stride * 2)
    p_cnt = max(1, int(num_peers))

    use_sys = _check_triton_scope_sys(dev)
    _r20_db_ops = _get_r20_doorbell_ops()
    if _r20_db_ops is not None:
        _r20_db_ops.load_ext(fail_fast=False)
    if role == "F":
        _r20_f_ops = _get_r20_sm100_f_ops()
        if _r20_f_ops is not None:
            _r20_f_ops.load_ext(fail_fast=False)
    db_kernel = _gpu_ring_doorbell_triton_kernel if use_sys else _gpu_ring_doorbell_triton_kernel_noscope
    wr_kernel = _gpu_wait_ready_triton_kernel if use_sys else _gpu_wait_ready_triton_kernel_noscope

    dummy_db = torch.zeros((256,), dtype=torch.uint32, device=dev)
    dummy_db_addr = torch.tensor([dummy_db.data_ptr()], dtype=torch.int64, device=dev)
    dummy_rf = torch.ones((128,), dtype=torch.uint32, device=dev)
    dummy_rf_addr = torch.tensor([dummy_rf.data_ptr()], dtype=torch.int64, device=dev)
    dummy_seq = torch.zeros((1,), dtype=torch.int32, device=dev)
    dummy_exp = torch.ones((1,), dtype=torch.int32, device=dev)
    dummy_pt = torch.zeros((p_cnt,), dtype=torch.int32, device=dev)
    dummy_pnb = torch.zeros((p_cnt,), dtype=torch.int64, device=dev)
    dummy_err = torch.zeros((1,), dtype=torch.int32, device=dev)
    dummy_ml = torch.zeros((1,), dtype=torch.int32, device=dev)

    if role == "A":
        dummy_x = torch.zeros((1, hidden_size), dtype=torch.bfloat16, device=dev)
        dummy_ids = torch.full((1, top_k), -1, dtype=torch.int32, device=dev)
        dummy_w = torch.zeros((1, top_k), dtype=torch.float32, device=dev)
        dummy_e2f = torch.zeros((max(1, num_experts),), dtype=torch.int32, device=dev)
        dummy_send = torch.zeros((1, p_cnt, slot_bytes), dtype=torch.uint8, device=dev)
        dummy_recv = torch.zeros((2, 1, p_cnt, slot_bytes), dtype=torch.uint8, device=dev)
        _, _, dummy_t2p = xmesh_a_pack_dispatch(
            dummy_x, dummy_ids, dummy_w, dummy_e2f, dummy_send, mb_id=0, wire_dtype=wire_dtype
        )
        # Pre-warm R19 Step 1A pack_v2 B_PAD specializations (16, 32, 64) + v1 fallback (65)
        # so zero Triton JIT occurs inside HIPGraph/CUDAGraph capture for any decode batch size.
        for warm_b in (32, 64, 65):
            if warm_b * disp_stride <= slot_bytes:
                wx = torch.zeros((warm_b, hidden_size), dtype=torch.bfloat16, device=dev)
                wids = torch.full((warm_b, top_k), -1, dtype=torch.int32, device=dev)
                ww = torch.zeros((warm_b, top_k), dtype=torch.float32, device=dev)
                xmesh_a_pack_dispatch(
                    wx, wids, ww, dummy_e2f, dummy_send, mb_id=0, wire_dtype=wire_dtype
                )
        xmesh_a_fused_epilogue_pack_dispatch(
            dummy_x,
            dummy_ids,
            dummy_w,
            dummy_e2f,
            dummy_send,
            mb_id=0,
            wire_dtype=wire_dtype,
        )
        xmesh_a_fused_epilogue_pack_dispatch(
            dummy_x,
            dummy_ids,
            dummy_w,
            dummy_e2f,
            dummy_send,
            residual=dummy_x,
            shared_output=dummy_x,
            out_hidden=torch.zeros_like(dummy_x),
            mb_id=0,
            wire_dtype=wire_dtype,
        )
        for z_init in (True, False):
            xmesh_a_combine_scatter_add(
                dummy_recv, dummy_pt, dummy_t2p, dummy_x, mb_id=0, wire_dtype=wire_dtype, zero_init=z_init
            )
        for warm_scale in (1.0, 2.5):
            xmesh_a_combine_scatter_add(
                dummy_recv,
                dummy_pt,
                dummy_t2p,
                dummy_x,
                residual=torch.zeros_like(dummy_x),
                combine_scale=warm_scale,
                mb_id=0,
                wire_dtype=wire_dtype,
                zero_init=True,
            )
        for z_pt in (True, False):
            db_kernel[(1,)](
                dummy_db_addr,
                dummy_pt,
                dummy_pnb,
                dummy_seq,
                0,
                0,
                0,
                wire_dtype,
                NUM_PEERS=p_cnt,
                TOK_WIRE_STRIDE=disp_stride,
                ZERO_PEER_TOKENS=z_pt,
                num_warps=1,
            )
        # Pre-load R19 gfx942 DSA & Attention HIP ops & static workspaces BEFORE HIPGraph capture
        if _IS_ROCM:
            try:
                import r19_dsa_ops  # type: ignore[import-not-found]

                r19_dsa_ops.warmup_r19_dsa_ops(dev)
            except Exception:
                pass
            try:
                import r19_attn_ops  # type: ignore[import-not-found]

                r19_attn_ops.warmup_r19_attn_ops(dev)
            except Exception:
                pass
        wr_kernel[(1,)](
            dummy_rf_addr,
            dummy_exp,
            dummy_pt,
            dummy_err,
            dummy_ml,
            NUM_PEERS=p_cnt,
            num_warps=1,
        )
    else:
        dummy_recv = torch.zeros((2, 1, p_cnt, slot_bytes), dtype=torch.uint8, device=dev)
        dummy_send = torch.zeros((1, p_cnt, slot_bytes), dtype=torch.uint8, device=dev)
        dummy_g2l = torch.full((max(1, num_experts),), -1, dtype=torch.int32, device=dev)
        dummy_po = torch.zeros((p_cnt,), dtype=torch.int32, device=dev)
        dummy_ru = torch.zeros((1, hidden_size), dtype=torch.bfloat16, device=dev)
        dummy_rt = torch.zeros((1,), dtype=torch.int32, device=dev)
        dummy_re = torch.full((1,), -1, dtype=torch.int32, device=dev)
        dummy_trm = torch.full((1, max(1, int(top_k))), -1, dtype=torch.int32, device=dev)
        dummy_ov = torch.zeros((1,), dtype=torch.int32, device=dev)
        xmesh_f_unpack_permute(
            dummy_recv,
            dummy_pt,
            dummy_g2l,
            mb_id=0,
            hidden_size=hidden_size,
            top_k=top_k,
            num_local_experts=max(1, num_local_experts),
            max_expanded_rows=1,
            wire_dtype=wire_dtype,
            max_unique_tokens=1,
            out_token_row_map=dummy_trm,
        )
        xmesh_f_unpack_permute(
            dummy_recv,
            dummy_pt,
            dummy_g2l,
            mb_id=0,
            hidden_size=hidden_size,
            top_k=top_k,
            num_local_experts=max(1, num_local_experts),
            max_expanded_rows=1,
            wire_dtype=wire_dtype,
            max_unique_tokens=1,
            out_token_row_map=dummy_trm,
            out_overflow_count=dummy_ov,
        )
        xmesh_f_unpack_direct(
            dummy_recv,
            dummy_pt,
            dummy_g2l,
            mb_id=0,
            hidden_size=hidden_size,
            top_k=top_k,
            num_local_experts=max(1, num_local_experts),
            max_unique_tokens=1,
            wire_dtype=wire_dtype,
        )
        if wire_dtype == XMESH_WIRE_FP8_BLK128 and hidden_size % 128 == 0:
            dummy_gscale = torch.ones((1,), dtype=torch.float32, device=dev)
            xmesh_f_unpack_direct_to_nvfp4(
                dummy_recv,
                dummy_pt,
                dummy_g2l,
                dummy_gscale,
                mb_id=0,
                hidden_size=hidden_size,
                top_k=top_k,
                num_local_experts=max(1, num_local_experts),
                max_unique_tokens=1,
            )
        xmesh_f_pack_combine(
            dummy_ru,
            dummy_rt,
            dummy_re,
            dummy_pt,
            dummy_po,
            dummy_send,
            mb_id=0,
            max_unique_tokens=1,
            wire_dtype=wire_dtype,
        )
        xmesh_f_pack_combine_direct(
            dummy_ru,
            dummy_pt,
            dummy_po,
            dummy_send,
            mb_id=0,
            wire_dtype=wire_dtype,
        )
        xmesh_f_pack_combine_direct_v2(
            dummy_ru,
            dummy_pt,
            dummy_po,
            dummy_send,
            mb_id=0,
            wire_dtype=wire_dtype,
        )
        xmesh_f_reduce_and_pack_combine(
            dummy_ru,
            dummy_rt,
            dummy_re,
            dummy_pt,
            dummy_po,
            dummy_send,
            mb_id=0,
            max_unique_tokens=1,
            wire_dtype=wire_dtype,
            token_row_map=dummy_trm,
            skip_nbytes_compute=True,
        )
        xmesh_f_reduce_and_pack_combine(
            dummy_ru,
            dummy_rt,
            dummy_re,
            dummy_pt,
            dummy_po,
            dummy_send,
            mb_id=0,
            max_unique_tokens=1,
            wire_dtype=wire_dtype,
            token_row_map=None,
            skip_nbytes_compute=True,
        )
        for z_pt in (False, True):
            db_kernel[(1,)](
                dummy_db_addr,
                dummy_pt,
                dummy_pnb,
                dummy_seq,
                1,
                0,
                0,
                wire_dtype,
                NUM_PEERS=p_cnt,
                TOK_WIRE_STRIDE=comb_stride,
                ZERO_PEER_TOKENS=z_pt,
                num_warps=1,
            )
        wr_kernel[(1,)](
            dummy_rf_addr,
            dummy_exp,
            dummy_pt,
            dummy_err,
            dummy_ml,
            NUM_PEERS=p_cnt,
            num_warps=1,
        )
    torch.cuda.synchronize(dev)


def xmesh_gpu_ring_doorbell(
    proxy_or_slot: Any,
    op_type: int,
    mb_id: int,
    layer_id: int,
    peer_tokens: Any,
    peer_nbytes: Any = None,
    *,
    wire_dtype: int = XMESH_WIRE_BF16,
    seq_counter: Optional[Any] = None,
    prefer_triton: bool = True,
    tok_wire_stride: int = 0,
    zero_peer_tokens_after_read: bool = False,
) -> Optional[int]:
    """
    Graph-capturable lightweight doorbell trigger:
      - On CUDA/ROCm GPU with mapped-host GPU pointer + Triton: launches 1-thread
        Triton kernel directly updating `xmesh_doorbell_slot_t` & bumping `go_seq`
        with system-scope release semantics.
      - On CPU / Mock (GraphProxyHandle): calls `ring_doorbell(...)`.
    """
    if (
        prefer_triton
        and HAS_TORCH
        and HAS_TRITON
        and isinstance(peer_tokens, torch.Tensor)
        and peer_tokens.device.type == "cuda"
        and hasattr(proxy_or_slot, "arrays")
        and getattr(proxy_or_slot.arrays, "send_doorbells_gpu_ptr", 0) != 0
    ):
        slot_idx = proxy_or_slot.arrays.slot_index(op_type, mb_id, layer_id)
        db_stride = ctypes.sizeof(type(proxy_or_slot.arrays.send_doorbells[0]))
        slot_gpu_ptr = proxy_or_slot.arrays.send_doorbells_gpu_ptr + slot_idx * db_stride
        dev = _canonical_gpu_device(peer_tokens.device)
        addr_cache = getattr(proxy_or_slot, "_db_addr_tensors", None)
        if addr_cache is None:
            addr_cache = {}
            setattr(proxy_or_slot, "_db_addr_tensors", addr_cache)
        addr_t = addr_cache.get((dev, slot_idx))
        if addr_t is None:
            if _is_graph_capturing():
                raise RuntimeError(
                    f"xmesh_gpu_ring_doorbell cache miss for (dev={dev}, slot={slot_idx}) during CUDA/HIP Graph "
                    f"capture; call xmesh_prewarm_proxy_slot_tensors(proxy, device) before capture."
                )
            addr_t = torch.tensor([slot_gpu_ptr], dtype=torch.int64, device=dev)
            addr_cache[(dev, slot_idx)] = addr_t
        if seq_counter is None:
            seq_cache = getattr(proxy_or_slot, "_db_seq_tensors", None)
            if seq_cache is None:
                seq_cache = {}
                setattr(proxy_or_slot, "_db_seq_tensors", seq_cache)
            seq_counter = seq_cache.get((dev, slot_idx))
            if seq_counter is None:
                if _is_graph_capturing():
                    raise RuntimeError(
                        f"xmesh_gpu_ring_doorbell seq_counter cache miss for (dev={dev}, slot={slot_idx}) during "
                        f"CUDA/HIP Graph capture; call xmesh_prewarm_proxy_slot_tensors(proxy, device) before capture."
                    )
                init_seq = int(proxy_or_slot.arrays.send_doorbells[slot_idx].go_seq)
                seq_counter = torch.tensor([init_seq], dtype=torch.int32, device=dev)
                seq_cache[(dev, slot_idx)] = seq_counter
        nbytes_arg = (
            _as_contiguous_dtype(peer_nbytes, torch.int64)
            if peer_nbytes is not None
            else _as_contiguous_dtype(peer_tokens, torch.int64)
        )
        pt_arg = _as_contiguous_dtype(peer_tokens, torch.int32)
        num_peers_i = int(peer_tokens.shape[0])
        _r20_db_ops = _get_r20_doorbell_ops()
        _r20_ext = None
        if (
            _r20_db_ops is not None
            and num_peers_i <= 64
            and _r20_db_ops.is_native_doorbell_enabled()
            and seq_counter.dtype == torch.int32
            and seq_counter.is_contiguous()
        ):
            if not _is_graph_capturing():
                _r20_ext = _r20_db_ops.load_ext(fail_fast=False)
            else:
                _r20_ext = _r20_db_ops._EXT_MOD
        if _r20_ext is not None:
            _r20_ext.launch_ring_doorbell(
                addr_t,
                pt_arg,
                nbytes_arg,
                seq_counter,
                int(op_type),
                int(mb_id),
                int(layer_id),
                int(wire_dtype),
                num_peers_i,
                int(tok_wire_stride),
                bool(zero_peer_tokens_after_read),
            )
            return None
        db_kernel = (
            _gpu_ring_doorbell_triton_kernel
            if _check_triton_scope_sys(dev)
            else _gpu_ring_doorbell_triton_kernel_noscope
        )
        db_kernel[(1,)](
            addr_t,
            pt_arg,
            nbytes_arg,
            seq_counter,
            op_type,
            mb_id,
            layer_id,
            wire_dtype,
            NUM_PEERS=num_peers_i,
            TOK_WIRE_STRIDE=int(tok_wire_stride),
            ZERO_PEER_TOKENS=bool(zero_peer_tokens_after_read),
            num_warps=1,
        )
        return None

    # CPU / Mock / Host path
    pt_list = peer_tokens.tolist() if hasattr(peer_tokens, "tolist") else list(peer_tokens)
    if peer_nbytes is not None:
        nb_list = peer_nbytes.tolist() if hasattr(peer_nbytes, "tolist") else list(peer_nbytes)
    else:
        nb_list = [int(t) * int(tok_wire_stride) for t in pt_list]
    if zero_peer_tokens_after_read:
        if HAS_TORCH and isinstance(peer_tokens, torch.Tensor):
            peer_tokens.zero_()
        elif isinstance(peer_tokens, np.ndarray):
            peer_tokens.fill(0)
    if hasattr(proxy_or_slot, "ring_doorbell"):
        return int(proxy_or_slot.ring_doorbell(op_type, mb_id, layer_id, pt_list, nb_list, wire_dtype=wire_dtype))
    raise TypeError(f"unsupported proxy_or_slot type: {type(proxy_or_slot).__name__}")


def xmesh_gpu_wait_ready(
    proxy_or_slot: Any,
    op_type: int,
    mb_id: int,
    *,
    layer_id: int = 0,
    expected_seq: Optional[Any] = None,
    out_peer_tokens: Optional[Any] = None,
    out_error_code: Optional[Any] = None,
    out_matched_layer: Optional[Any] = None,
    timeout_ms: int = 5000,
    use_stream_wait_value: bool = False,
    prefer_triton: bool = True,
) -> Tuple[int, Any, int]:
    """
    Graph-capturable lightweight wait primitive:
      - On GPU with mapped-host `recv_flags_gpu_ptr`: optionally issues `cuStreamWaitValue32` /
        `hipStreamWaitValue32` or 1-thread Triton spin-poll kernel (system-scope acquire),
        returning `(0, out_peer_tokens, 0)`.
      - On CPU / Mock (GraphProxyHandle): waits atomically via `wait_ready(...)` and writes
        `out_peer_tokens` / `out_error_code` / `out_matched_layer` if supplied.
    """
    if (
        prefer_triton
        and HAS_TORCH
        and isinstance(out_peer_tokens, torch.Tensor)
        and out_peer_tokens.device.type == "cuda"
        and hasattr(proxy_or_slot, "arrays")
        and getattr(proxy_or_slot.arrays, "recv_flags_gpu_ptr", 0) != 0
    ):
        slot_idx = proxy_or_slot.arrays.slot_index(op_type, mb_id, layer_id)
        rf_stride = ctypes.sizeof(type(proxy_or_slot.arrays.recv_flags[0]))
        rf_gpu_ptr = proxy_or_slot.arrays.recv_flags_gpu_ptr + slot_idx * rf_stride
        dev = _canonical_gpu_device(out_peer_tokens.device)
        if out_error_code is None:
            out_error_code = torch.zeros((1,), dtype=torch.int32, device=dev)
        if out_matched_layer is None:
            out_matched_layer = torch.zeros((1,), dtype=torch.int32, device=dev)
        if expected_seq is None:
            exp_cache = getattr(proxy_or_slot, "_rf_exp_tensors", None)
            if exp_cache is None:
                exp_cache = {}
                setattr(proxy_or_slot, "_rf_exp_tensors", exp_cache)
            expected_seq = exp_cache.get((dev, slot_idx))
            if expected_seq is None:
                if _is_graph_capturing():
                    raise RuntimeError(
                        f"xmesh_gpu_wait_ready expected_seq cache miss for (dev={dev}, slot={slot_idx}) during "
                        f"CUDA/HIP Graph capture; call xmesh_prewarm_proxy_slot_tensors(proxy, device) before capture."
                    )
                init_exp = int(proxy_or_slot.arrays.recv_flags[slot_idx].ready_seq) + 1
                expected_seq = torch.tensor([init_exp], dtype=torch.int32, device=dev)
                exp_cache[(dev, slot_idx)] = expected_seq

        if use_stream_wait_value:
            is_hip = getattr(torch.version, "hip", None) is not None
            stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
            exp_val = int(expected_seq.item()) if isinstance(expected_seq, torch.Tensor) else int(expected_seq)
            if _try_stream_wait_value32(stream_ptr, rf_gpu_ptr, exp_val, is_hip=is_hip):
                return 0, out_peer_tokens, 0

        if HAS_TRITON:
            addr_cache = getattr(proxy_or_slot, "_rf_addr_tensors", None)
            if addr_cache is None:
                addr_cache = {}
                setattr(proxy_or_slot, "_rf_addr_tensors", addr_cache)
            addr_t = addr_cache.get((dev, slot_idx))
            if addr_t is None:
                if _is_graph_capturing():
                    raise RuntimeError(
                        f"xmesh_gpu_wait_ready cache miss for (dev={dev}, slot={slot_idx}) during CUDA/HIP Graph "
                        f"capture; call xmesh_prewarm_proxy_slot_tensors(proxy, device) before capture."
                    )
                addr_t = torch.tensor([rf_gpu_ptr], dtype=torch.int64, device=dev)
                addr_cache[(dev, slot_idx)] = addr_t
            num_peers_i = int(out_peer_tokens.shape[0])
            _r20_db_ops = _get_r20_doorbell_ops()
            _r20_ext = None
            if (
                _r20_db_ops is not None
                and num_peers_i <= 64
                and _r20_db_ops.is_native_doorbell_enabled()
                and out_peer_tokens.dtype == torch.int32
                and out_peer_tokens.is_contiguous()
                and expected_seq.dtype == torch.int32
                and expected_seq.is_contiguous()
                and out_error_code.dtype == torch.int32
                and out_matched_layer.dtype == torch.int32
            ):
                if not _is_graph_capturing():
                    _r20_ext = _r20_db_ops.load_ext(fail_fast=False)
                else:
                    _r20_ext = _r20_db_ops._EXT_MOD
            if _r20_ext is not None:
                _r20_ext.launch_wait_ready(
                    addr_t,
                    expected_seq,
                    out_peer_tokens,
                    out_error_code,
                    out_matched_layer,
                    num_peers_i,
                )
            else:
                wr_kernel = (
                    _gpu_wait_ready_triton_kernel
                    if _check_triton_scope_sys(dev)
                    else _gpu_wait_ready_triton_kernel_noscope
                )
                wr_kernel[(1,)](
                    addr_t,
                    expected_seq,
                    out_peer_tokens,
                    out_error_code,
                    out_matched_layer,
                    NUM_PEERS=num_peers_i,
                    num_warps=1,
                )
            host_err = 0
            if not _is_graph_capturing():
                try:
                    host_err = int(proxy_or_slot.arrays.recv_flags[slot_idx].error_code)
                except Exception:
                    host_err = 0
                if host_err != 0:
                    print(
                        f"[xmesh_gpu_wait_ready] FAULT latched on op={op_type} mb={mb_id} "
                        f"layer={layer_id} slot={slot_idx}: error_code={host_err}",
                        file=sys.stderr,
                    )
            return 0, out_peer_tokens, host_err

    # CPU / Mock / Host path
    if hasattr(proxy_or_slot, "wait_ready"):
        exp_int = int(expected_seq) if isinstance(expected_seq, int) else None
        matched_layer, toks, err = proxy_or_slot.wait_ready(
            op_type, mb_id, expected_seq=exp_int, timeout_ms=timeout_ms, raise_on_error=False, layer_id=layer_id
        )
        if out_peer_tokens is not None:
            if HAS_TORCH and isinstance(out_peer_tokens, torch.Tensor):
                out_peer_tokens.copy_(torch.tensor(toks, dtype=torch.int32, device=out_peer_tokens.device))
            else:
                out_peer_tokens[:] = np.asarray(toks, dtype=np.int32)
        if out_error_code is not None:
            if HAS_TORCH and isinstance(out_error_code, torch.Tensor):
                out_error_code.fill_(err)
            else:
                out_error_code[0] = err
        if out_matched_layer is not None:
            if HAS_TORCH and isinstance(out_matched_layer, torch.Tensor):
                out_matched_layer.fill_(matched_layer)
            else:
                out_matched_layer[0] = matched_layer
        return matched_layer, toks, err

    raise TypeError(f"unsupported proxy_or_slot type: {type(proxy_or_slot).__name__}")


__all__ = [
    "HAS_TORCH",
    "HAS_TRITON",
    "XMESH_FP8_BLOCK_SIZE",
    "XMESH_OP_COMBINE",
    "XMESH_OP_DISPATCH",
    "XMESH_WIRE_BF16",
    "XMESH_WIRE_FP8_BLK128",
    "dequantize_fp8_e4m3fn_blk128",
    "get_wire_act_bytes_per_token",
    "get_wire_token_stride",
    "quantize_fp8_e4m3fn_blk128",
    "xmesh_a_combine_scatter_add",
    "xmesh_a_fused_epilogue_pack_dispatch",
    "xmesh_a_pack_dispatch",
    "xmesh_f_pack_combine",
    "xmesh_f_pack_combine_direct",
    "xmesh_f_pack_combine_direct_v2",
    "xmesh_f_reduce_and_pack_combine",
    "xmesh_f_unpack_direct",
    "xmesh_f_unpack_direct_to_nvfp4",
    "xmesh_f_unpack_permute",
    "xmesh_gpu_ring_doorbell",
    "xmesh_gpu_wait_ready",
    "xmesh_prewarm_proxy_slot_tensors",
    "xmesh_prewarm_triton_kernels",
]
