# SPDX-License-Identifier: Apache-2.0
"""Batched Async Triton & PyTorch ROCm-to-CUDA FP8 + tile-layout converter (v2).

Upgrades Round 1 `indexer_fnuz_to_fn.py` from per-layer sequential launches
(101 layers -> ~200+ kernel launches / H2D copies, ~60ms) to batched multi-layer
Triton kernels executing on asynchronous CUDA streams (<= 2 kernel launches total):
1. `_batched_unshuffle_fnuz_to_fn_indexer_kernel`:
   Converts ALL DSA Indexer K layers (`22` layers x `N` blocks) in 1 single
   in-place Triton launch without temporary `index_select` buffer copies.
2. `_batched_lut_convert_u8_kernel`:
   Converts ALL MLA FP8 latent layers (`79` layers x `N` blocks) in 1 single
   Triton launch via cached GPU layer-pointer/stride arrays.

100% preserves Round 1 bit-exact math, 4D `[N, 1, B, D]` zero-copy views,
block-ID deduplication, and pure-Python/PyTorch fallback paths.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from typing import Any

INDEXER_HEAD_DIM = 128
INDEXER_SCALE_BYTES = 4
INDEXER_ENTRY_BYTES = INDEXER_HEAD_DIM + INDEXER_SCALE_BYTES  # 132
BLOCK_TILE_SIZE = 16
HEAD_TILE_SIZE = 16

try:
    import torch
except ImportError:  # pragma: no cover - CPU unit tests without torch
    torch = None  # type: ignore[assignment]

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


def fnuz_byte_to_float(byte: int) -> float:
    """Decode one `float8_e4m3fnuz` (bias=8, 0x80=NaN, no Inf) byte to Python float."""
    if not 0 <= byte <= 255:
        raise ValueError(f"byte must be in 0..255, got {byte}")
    if byte == 0x80:
        return float("nan")
    sign = -1.0 if (byte & 0x80) else 1.0
    exp = (byte >> 3) & 0x0F
    mant = byte & 0x07
    if exp == 0:
        return 0.0 if mant == 0 else sign * (mant / 8.0) * (2.0**-7)
    return sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 8))


def fn_byte_to_float(byte: int) -> float:
    """Decode one OCP `float8_e4m3fn` (bias=7, 0x7F/0xFF=NaN, no Inf) byte to Python float."""
    if not 0 <= byte <= 255:
        raise ValueError(f"byte must be in 0..255, got {byte}")
    if byte in (0x7F, 0xFF):
        return float("nan")
    sign = -1.0 if (byte & 0x80) else 1.0
    exp = (byte >> 3) & 0x0F
    mant = byte & 0x07
    if exp == 0:
        return (-0.0 if sign < 0 else 0.0) if mant == 0 else sign * (mant / 8.0) * (2.0**-6)
    return sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))


def sanitize_fnuz_byte_for_fn_half_scale(byte: int) -> int:
    """Sanitize one `fnuz` byte for exact `fn` reinterpretation with `0.5x` scale."""
    if byte == 0x80:
        return 0x00
    if byte == 0x7F:
        return 0x7E
    if byte == 0xFF:
        return 0xFE
    return byte


def sanitize_fn_byte_for_fnuz_double_scale(byte: int) -> int:
    """Sanitize one `fn` byte for exact `fnuz` reinterpretation with `2.0x` scale."""
    if byte in (0x80, 0x7F, 0xFF):
        return 0x00
    return byte


def build_fnuz_to_fn_lut() -> list[int]:
    """Build a 256-entry `uint8` LUT mapping `float8_e4m3fnuz` -> `float8_e4m3fn`."""
    finite_fn_pairs = [
        (b, fn_byte_to_float(b))
        for b in range(256)
        if b not in (0x7F, 0xFF)
    ]
    lut: list[int] = []
    for b in range(256):
        if b == 0x80:
            lut.append(0x00)
            continue
        val = fnuz_byte_to_float(b)
        best_b = 0
        best_err = float("inf")
        for cand_b, cand_v in finite_fn_pairs:
            err = abs(cand_v - val)
            if err < best_err or (
                err == best_err and (cand_b & 1) == 0 and (best_b & 1) == 1
            ):
                best_err = err
                best_b = cand_b
        lut.append(best_b)
    return lut


def build_fn_to_fnuz_lut() -> list[int]:
    """Build a 256-entry `uint8` LUT mapping `float8_e4m3fn` -> `float8_e4m3fnuz`."""
    finite_fnuz_pairs = [
        (b, fnuz_byte_to_float(b))
        for b in range(256)
        if b != 0x80
    ]
    lut: list[int] = []
    for b in range(256):
        if b in (0x7F, 0xFF, 0x80, 0x00):
            lut.append(0x00)
            continue
        val = fn_byte_to_float(b)
        best_b = 0
        best_err = float("inf")
        for cand_b, cand_v in finite_fnuz_pairs:
            err = abs(cand_v - val)
            if err < best_err or (
                err == best_err and (cand_b & 1) == 0 and (best_b & 1) == 1
            ):
                best_err = err
                best_b = cand_b
        lut.append(best_b)
    return lut


FNUZ_TO_FN_LUT: tuple[int, ...] = tuple(build_fnuz_to_fn_lut())
FN_TO_FNUZ_LUT: tuple[int, ...] = tuple(build_fn_to_fnuz_lut())


def unshuffle_and_convert_indexer_k_bytes(
    block_bytes: bytes | bytearray,
    block_size: int,
    head_dim: int = INDEXER_HEAD_DIM,
    block_tile_size: int = BLOCK_TILE_SIZE,
    head_tile_size: int = HEAD_TILE_SIZE,
) -> bytearray:
    """Pure-Python reference converting one ROCm SHUFFLE+FNUZ indexer block to CUDA NORMAL+FN."""
    import struct

    if block_size <= 1:
        raise ValueError(f"Expected block_size > 1 for SHUFFLE layout, got {block_size}")
    if block_size % block_tile_size != 0 or head_dim % head_tile_size != 0:
        raise ValueError(
            f"block_size={block_size} and head_dim={head_dim} must be divisible by "
            f"{block_tile_size}x{head_tile_size}"
        )
    expected_len = block_size * (head_dim + INDEXER_SCALE_BYTES)
    if len(block_bytes) != expected_len:
        raise ValueError(f"Expected {expected_len} bytes, got {len(block_bytes)}")

    val_bytes_len = block_size * head_dim
    out = bytearray(expected_len)
    tiles_h = head_dim // head_tile_size

    for row in range(block_size):
        tb = row // block_tile_size
        rb = row % block_tile_size
        for col in range(head_dim):
            th = col // head_tile_size
            ch = col % head_tile_size
            src_idx = (
                tb * (tiles_h * block_tile_size * head_tile_size)
                + th * (block_tile_size * head_tile_size)
                + rb * head_tile_size
                + ch
            )
            dst_idx = row * head_dim + col
            out[dst_idx] = sanitize_fnuz_byte_for_fn_half_scale(block_bytes[src_idx])

    scales = list(struct.unpack(f"<{block_size}f", block_bytes[val_bytes_len:]))
    scaled = [s * 0.5 for s in scales]
    out[val_bytes_len:] = struct.pack(f"<{block_size}f", *scaled)
    return out


def shuffle_and_convert_indexer_fn_to_fnuz_bytes(
    block_bytes: bytes | bytearray,
    block_size: int,
    head_dim: int = INDEXER_HEAD_DIM,
    block_tile_size: int = BLOCK_TILE_SIZE,
    head_tile_size: int = HEAD_TILE_SIZE,
) -> bytearray:
    """Pure-Python reference converting one CUDA NORMAL+FN indexer block to ROCm SHUFFLE+FNUZ."""
    import struct

    if block_size <= 1:
        raise ValueError(f"Expected block_size > 1 for SHUFFLE layout, got {block_size}")
    if block_size % block_tile_size != 0 or head_dim % head_tile_size != 0:
        raise ValueError(
            f"block_size={block_size} and head_dim={head_dim} must be divisible by "
            f"{block_tile_size}x{head_tile_size}"
        )
    expected_len = block_size * (head_dim + INDEXER_SCALE_BYTES)
    if len(block_bytes) != expected_len:
        raise ValueError(f"Expected {expected_len} bytes, got {len(block_bytes)}")

    val_bytes_len = block_size * head_dim
    out = bytearray(expected_len)
    tiles_h = head_dim // head_tile_size

    for row in range(block_size):
        tb = row // block_tile_size
        rb = row % block_tile_size
        for col in range(head_dim):
            th = col // head_tile_size
            ch = col % head_tile_size
            src_idx = row * head_dim + col
            dst_idx = (
                tb * (tiles_h * block_tile_size * head_tile_size)
                + th * (block_tile_size * head_tile_size)
                + rb * head_tile_size
                + ch
            )
            out[dst_idx] = sanitize_fn_byte_for_fnuz_double_scale(block_bytes[src_idx])

    scales = list(struct.unpack(f"<{block_size}f", block_bytes[val_bytes_len:]))
    scaled = [s * 2.0 for s in scales]
    out[val_bytes_len:] = struct.pack(f"<{block_size}f", *scaled)
    return out


def _normalize_block_ids(block_ids: Sequence[int] | Any) -> list[int]:
    tensor_cls = getattr(torch, "Tensor", None) if torch is not None else None
    if tensor_cls is not None and isinstance(block_ids, tensor_cls):
        raw = block_ids.tolist()
    else:
        raw = block_ids
    return list(dict.fromkeys(int(b) for b in raw if int(b) >= 0))


def _as_3d_indexer_view(kv_cache: Any) -> Any:
    """Normalize 3D [N, B, D] or 4D [N, 1, B, D] indexer cache to a zero-copy 3D view."""
    if kv_cache.ndim == 4 and int(kv_cache.shape[1]) == 1:
        kv_cache = kv_cache.squeeze(1)
    if kv_cache.ndim != 3 or kv_cache.dtype != torch.uint8:
        raise ValueError(
            f"Expected uint8 [num_blocks, block_size, head_dim+4] "
            f"(or [num_blocks, 1, block_size, head_dim+4]), got "
            f"shape={tuple(kv_cache.shape)} dtype={kv_cache.dtype}"
        )
    return kv_cache


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def unshuffle_and_convert_indexer_k_torch(
    kv_cache: Any,
    block_ids: Sequence[int] | Any,
    *,
    block_tile_size: int = BLOCK_TILE_SIZE,
    head_tile_size: int = HEAD_TILE_SIZE,
) -> None:
    """In-place PyTorch conversion of selected ROCm SHUFFLE+FNUZ indexer blocks to CUDA NORMAL+FN."""
    if torch is None:
        raise RuntimeError("PyTorch is required for unshuffle_and_convert_indexer_k_torch")

    ids_list = _normalize_block_ids(block_ids)
    if not ids_list:
        return

    kv_cache = _as_3d_indexer_view(kv_cache)

    block_size = int(kv_cache.shape[1])
    entry_bytes = int(kv_cache.shape[2])
    head_dim = entry_bytes - INDEXER_SCALE_BYTES
    if head_dim <= 0 or head_dim % head_tile_size != 0:
        raise ValueError(f"Unsupported indexer entry_bytes={entry_bytes}")

    idx = torch.tensor(ids_list, dtype=torch.long, device=kv_cache.device)
    selected = kv_cache.index_select(0, idx).reshape(len(ids_list), block_size * entry_bytes)
    val_len = block_size * head_dim

    vals = selected[:, :val_len]
    if block_size > 1:
        if block_size % block_tile_size != 0:
            raise ValueError(f"block_size={block_size} must be divisible by {block_tile_size}")
        vals = (
            vals.reshape(
                len(ids_list),
                block_size // block_tile_size,
                head_dim // head_tile_size,
                block_tile_size,
                head_tile_size,
            )
            .transpose(-3, -2)
            .reshape(len(ids_list), val_len)
        )

    vals = torch.where(vals == 0x80, torch.zeros_like(vals), vals)
    vals = torch.where(vals == 0x7F, torch.full_like(vals, 0x7E), vals)
    vals = torch.where(vals == 0xFF, torch.full_like(vals, 0xFE), vals)

    scales = selected[:, val_len:].contiguous().view(torch.float32) * 0.5
    scales_u8 = scales.view(torch.uint8)

    converted = torch.cat((vals, scales_u8), dim=1).reshape(
        len(ids_list), block_size, entry_bytes
    )
    kv_cache.index_copy_(0, idx, converted)


def shuffle_and_convert_indexer_fn_to_fnuz_torch(
    kv_cache: Any,
    block_ids: Sequence[int] | Any,
    *,
    block_tile_size: int = BLOCK_TILE_SIZE,
    head_tile_size: int = HEAD_TILE_SIZE,
) -> None:
    """In-place PyTorch conversion of selected CUDA NORMAL+FN indexer blocks to ROCm SHUFFLE+FNUZ."""
    if torch is None:
        raise RuntimeError("PyTorch is required for shuffle_and_convert_indexer_fn_to_fnuz_torch")

    ids_list = _normalize_block_ids(block_ids)
    if not ids_list:
        return

    kv_cache = _as_3d_indexer_view(kv_cache)

    block_size = int(kv_cache.shape[1])
    entry_bytes = int(kv_cache.shape[2])
    head_dim = entry_bytes - INDEXER_SCALE_BYTES
    if head_dim <= 0 or head_dim % head_tile_size != 0:
        raise ValueError(f"Unsupported indexer entry_bytes={entry_bytes}")

    idx = torch.tensor(ids_list, dtype=torch.long, device=kv_cache.device)
    selected = kv_cache.index_select(0, idx).reshape(len(ids_list), block_size * entry_bytes)
    val_len = block_size * head_dim

    vals = selected[:, :val_len]
    vals = torch.where(
        (vals == 0x80) | (vals == 0x7F) | (vals == 0xFF),
        torch.zeros_like(vals),
        vals,
    )

    if block_size > 1:
        if block_size % block_tile_size != 0:
            raise ValueError(f"block_size={block_size} must be divisible by {block_tile_size}")
        vals = (
            vals.reshape(
                len(ids_list),
                block_size // block_tile_size,
                block_tile_size,
                head_dim // head_tile_size,
                head_tile_size,
            )
            .transpose(-3, -2)
            .reshape(len(ids_list), val_len)
        )

    scales = selected[:, val_len:].contiguous().view(torch.float32) * 2.0
    scales_u8 = scales.view(torch.uint8)

    converted = torch.cat((vals, scales_u8), dim=1).reshape(
        len(ids_list), block_size, entry_bytes
    )
    kv_cache.index_copy_(0, idx, converted)


if _HAS_TRITON:

    @triton.jit
    def _unshuffle_fnuz_to_fn_indexer_kernel(
        src_ptr,
        dst_ptr,
        block_ids_ptr,
        src_stride_bytes,
        dst_stride_bytes,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_TILE: tl.constexpr,
        HEAD_TILE: tl.constexpr,
        SHUFFLE: tl.constexpr,
    ):
        pid_blk = tl.program_id(0)
        pid_row = tl.program_id(1)
        blk_id = tl.load(block_ids_ptr + pid_blk).to(tl.int64)
        if blk_id < 0:
            return

        src_base = src_ptr + pid_blk * src_stride_bytes
        dst_base = dst_ptr + blk_id * dst_stride_bytes
        offs = tl.arange(0, HEAD_DIM)
        if SHUFFLE:
            tb = pid_row // BLOCK_TILE
            rb = pid_row % BLOCK_TILE
            th = offs // HEAD_TILE
            ch = offs % HEAD_TILE
            tiles_h = HEAD_DIM // HEAD_TILE
            src_off = (
                tb * (tiles_h * BLOCK_TILE * HEAD_TILE)
                + th * (BLOCK_TILE * HEAD_TILE)
                + rb * HEAD_TILE
                + ch
            )
        else:
            src_off = pid_row * HEAD_DIM + offs

        raw = tl.load(src_base + src_off)
        sanitized = tl.where(raw == 0x80, 0, raw)
        sanitized = tl.where(sanitized == 0x7F, 0x7E, sanitized)
        sanitized = tl.where(sanitized == 0xFF, 0xFE, sanitized)
        tl.store(dst_base + pid_row * HEAD_DIM + offs, sanitized)

        src_scale_ptr = (src_base + BLOCK_SIZE * HEAD_DIM + pid_row * 4).to(
            tl.pointer_type(tl.float32)
        )
        dst_scale_ptr = (dst_base + BLOCK_SIZE * HEAD_DIM + pid_row * 4).to(
            tl.pointer_type(tl.float32)
        )
        scale_val = tl.load(src_scale_ptr)
        tl.store(dst_scale_ptr, scale_val * 0.5)

    @triton.jit
    def _batched_unshuffle_fnuz_to_fn_indexer_kernel(
        layer_ptrs_ptr,     # int64 [num_layers]
        layer_strides_ptr,  # int64 [num_layers] (stride(0) in bytes)
        block_ids_ptr,      # int64 [num_selected]
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_TILE: tl.constexpr,
        HEAD_TILE: tl.constexpr,
        SHUFFLE: tl.constexpr,
    ):
        """1-launch in-place batched converter across all Indexer layers & blocks.

        Each CTA loads the full [BLOCK_SIZE, HEAD_DIM] byte tile + [BLOCK_SIZE]
        fp32 scales of one (layer, block) into registers before writing back in-place,
        eliminating per-layer launches and temporary `index_select` copies.
        """
        pid_layer = tl.program_id(0)
        pid_blk = tl.program_id(1)
        blk_id = tl.load(block_ids_ptr + pid_blk).to(tl.int64)
        if blk_id < 0:
            return

        base_i64 = tl.load(layer_ptrs_ptr + pid_layer).to(tl.int64)
        stride_b = tl.load(layer_strides_ptr + pid_layer).to(tl.int64)
        blk_ptr = base_i64.to(tl.pointer_type(tl.uint8)) + blk_id * stride_b

        rows = tl.arange(0, BLOCK_SIZE)[:, None]
        cols = tl.arange(0, HEAD_DIM)[None, :]
        if SHUFFLE:
            tb = rows // BLOCK_TILE
            rb = rows % BLOCK_TILE
            th = cols // HEAD_TILE
            ch = cols % HEAD_TILE
            tiles_h = HEAD_DIM // HEAD_TILE
            src_offs = (
                tb * (tiles_h * BLOCK_TILE * HEAD_TILE)
                + th * (BLOCK_TILE * HEAD_TILE)
                + rb * HEAD_TILE
                + ch
            )
        else:
            src_offs = rows * HEAD_DIM + cols

        raw = tl.load(blk_ptr + src_offs)
        sanitized = tl.where(raw == 0x80, 0, raw)
        sanitized = tl.where(sanitized == 0x7F, 0x7E, sanitized)
        sanitized = tl.where(sanitized == 0xFF, 0xFE, sanitized)

        row_idx = tl.arange(0, BLOCK_SIZE)
        scale_base_ptr = (blk_ptr + BLOCK_SIZE * HEAD_DIM).to(
            tl.pointer_type(tl.float32)
        )
        scale_ptrs = scale_base_ptr + row_idx
        scales = tl.load(scale_ptrs) * 0.5

        # Synchronize all warps in the CTA after all loads complete and before any
        # in-place store to prevent intra-CTA WAR races across shuffled tiles.
        tl.debug_barrier()

        dst_offs = rows * HEAD_DIM + cols
        tl.store(blk_ptr + dst_offs, sanitized)
        tl.store(scale_ptrs, scales)

    @triton.jit
    def _lut_convert_u8_kernel(
        data_ptr,
        lut_ptr,
        block_ids_ptr,
        stride_blk,
        block_elems,
        BLOCK_N: tl.constexpr,
    ):
        pid_blk = tl.program_id(0)
        pid_chunk = tl.program_id(1)
        blk_id = tl.load(block_ids_ptr + pid_blk).to(tl.int64)
        if blk_id < 0:
            return
        offs = pid_chunk * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < block_elems
        ptrs = data_ptr + blk_id * stride_blk + offs
        vals = tl.load(ptrs, mask=mask, other=0).to(tl.int32)
        mapped = tl.load(lut_ptr + vals, mask=mask, other=0)
        tl.store(ptrs, mapped, mask=mask)

    @triton.jit
    def _batched_lut_convert_u8_kernel(
        layer_ptrs_ptr,     # int64 [num_layers]
        layer_strides_ptr,  # int64 [num_layers] (stride(0) in bytes)
        lut_ptr,            # uint8 [256]
        block_ids_ptr,      # int64 [num_selected]
        block_elems,
        BLOCK_N: tl.constexpr,
    ):
        """1-launch in-place batched 256-entry LUT conversion across all MLA FP8 layers."""
        pid_layer = tl.program_id(0)
        pid_blk = tl.program_id(1)
        pid_chunk = tl.program_id(2)
        blk_id = tl.load(block_ids_ptr + pid_blk).to(tl.int64)
        if blk_id < 0:
            return

        base_i64 = tl.load(layer_ptrs_ptr + pid_layer).to(tl.int64)
        stride_b = tl.load(layer_strides_ptr + pid_layer).to(tl.int64)
        blk_ptr = base_i64.to(tl.pointer_type(tl.uint8)) + blk_id * stride_b

        offs = pid_chunk * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < block_elems
        ptrs = blk_ptr + offs
        vals = tl.load(ptrs, mask=mask, other=0).to(tl.int32)
        mapped = tl.load(lut_ptr + vals, mask=mask, other=0)
        tl.store(ptrs, mapped, mask=mask)


_LUT_CACHE: dict[tuple[Any, tuple[int, ...]], Any] = {}
_LAYER_META_CACHE: dict[tuple[Any, tuple[int, ...], tuple[int, ...]], tuple[Any, Any]] = {}
_STREAM_PAIR_CACHE: dict[Any, tuple[Any, Any]] = {}


def _get_lut_tensor(device: Any, lut_tuple: tuple[int, ...]) -> Any:
    key = (device, lut_tuple)
    lut = _LUT_CACHE.get(key)
    if lut is None:
        lut = torch.tensor(lut_tuple, dtype=torch.uint8, device=device)
        _LUT_CACHE[key] = lut
    return lut


def _get_layer_meta_tensors(
    device: Any, ptrs: Sequence[int], strides: Sequence[int]
) -> tuple[Any, Any]:
    key = (device, tuple(ptrs), tuple(strides))
    cached = _LAYER_META_CACHE.get(key)
    if cached is None:
        if len(_LAYER_META_CACHE) >= 256:
            _LAYER_META_CACHE.clear()
        ptrs_t = torch.tensor(ptrs, dtype=torch.int64, device=device)
        strides_t = torch.tensor(strides, dtype=torch.int64, device=device)
        cached = (ptrs_t, strides_t)
        _LAYER_META_CACHE[key] = cached
    return cached


def _get_async_streams(device: Any) -> tuple[Any, Any] | None:
    if torch is None or getattr(device, "type", None) != "cuda":
        return None
    if not hasattr(torch.cuda, "Stream"):
        return None
    pair = _STREAM_PAIR_CACHE.get(device)
    if pair is None:
        pair = (torch.cuda.Stream(device=device), torch.cuda.Stream(device=device))
        _STREAM_PAIR_CACHE[device] = pair
    return pair


def unshuffle_and_convert_indexer_k_triton(
    kv_cache: Any,
    block_ids: Sequence[int] | Any,
    *,
    block_tile_size: int = BLOCK_TILE_SIZE,
    head_tile_size: int = HEAD_TILE_SIZE,
) -> None:
    """Single-layer Triton unshuffle + FNUZ->FN sanitize + 0.5x scale on CUDA."""
    if not _HAS_TRITON or torch is None:
        raise RuntimeError("Triton and PyTorch CUDA are required")
    if kv_cache.device.type != "cuda":
        raise RuntimeError(f"Expected CUDA tensor, got {kv_cache.device}")

    ids_list = _normalize_block_ids(block_ids)
    if not ids_list:
        return

    kv_cache = _as_3d_indexer_view(kv_cache)
    if not kv_cache.is_contiguous():
        raise ValueError("unshuffle_and_convert_indexer_k_triton requires a contiguous kv_cache tensor")

    block_size = int(kv_cache.shape[1])
    entry_bytes = int(kv_cache.shape[2])
    head_dim = entry_bytes - INDEXER_SCALE_BYTES
    flat = kv_cache.view(kv_cache.shape[0], -1)
    idx = torch.tensor(ids_list, dtype=torch.int64, device=kv_cache.device)
    src_flat = flat.index_select(0, idx).contiguous()
    _unshuffle_fnuz_to_fn_indexer_kernel[(len(ids_list), block_size)](
        src_flat,
        flat,
        idx,
        src_flat.stride(0),
        flat.stride(0),
        BLOCK_SIZE=block_size,
        HEAD_DIM=head_dim,
        BLOCK_TILE=block_tile_size,
        HEAD_TILE=head_tile_size,
        SHUFFLE=block_size > 1,
    )


def convert_indexer_k_blocks(
    kv_cache: Any,
    block_ids: Sequence[int] | Any,
    *,
    prefer_triton: bool = True,
) -> None:
    """Convert selected ROCm Indexer K blocks to CUDA format in-place (single layer)."""
    if torch is None:
        raise RuntimeError("PyTorch is required")
    if (
        prefer_triton
        and _HAS_TRITON
        and getattr(kv_cache, "device", None) is not None
        and kv_cache.device.type == "cuda"
        and kv_cache.is_contiguous()
    ):
        unshuffle_and_convert_indexer_k_triton(kv_cache, block_ids)
    else:
        unshuffle_and_convert_indexer_k_torch(kv_cache, block_ids)


def convert_mla_fp8_triton(
    kv_cache: Any,
    block_ids: Sequence[int] | Any,
    *,
    lut_tuple: tuple[int, ...] = FNUZ_TO_FN_LUT,
    block_n: int = 2048,
) -> None:
    """In-place fused Triton 256-entry uint8 LUT conversion for one MLA FP8 layer on CUDA."""
    if not _HAS_TRITON or torch is None:
        raise RuntimeError("Triton and PyTorch CUDA are required")
    if kv_cache.device.type != "cuda":
        raise RuntimeError(f"Expected CUDA tensor, got {kv_cache.device}")
    if not kv_cache.is_contiguous():
        raise ValueError("convert_mla_fp8_triton requires a contiguous kv_cache tensor")

    ids_list = _normalize_block_ids(block_ids)
    if not ids_list:
        return

    u8_view = kv_cache.view(torch.uint8)
    flat = u8_view.view(u8_view.shape[0], -1)
    block_elems = int(flat.shape[1])
    if block_elems == 0:
        return

    lut = _get_lut_tensor(kv_cache.device, lut_tuple)
    idx = torch.tensor(ids_list, dtype=torch.int64, device=kv_cache.device)
    grid = (len(ids_list), triton.cdiv(block_elems, block_n))
    _lut_convert_u8_kernel[grid](
        flat,
        lut,
        idx,
        flat.stride(0),
        block_elems,
        BLOCK_N=block_n,
    )


def convert_mla_fp8_torch(
    kv_cache: Any,
    block_ids: Sequence[int] | Any,
    *,
    lut_tuple: tuple[int, ...] = FNUZ_TO_FN_LUT,
) -> None:
    """In-place PyTorch 256-entry uint8 LUT conversion for MLA FP8 blocks."""
    if torch is None:
        raise RuntimeError("PyTorch is required")
    ids_list = _normalize_block_ids(block_ids)
    if not ids_list:
        return

    lut = _get_lut_tensor(kv_cache.device, lut_tuple)
    idx = torch.tensor(ids_list, dtype=torch.long, device=kv_cache.device)
    u8_view = kv_cache.view(torch.uint8)
    selected = u8_view.index_select(0, idx)
    converted = lut[selected.long()]
    u8_view.index_copy_(0, idx, converted)


def convert_mla_fp8_blocks(
    kv_cache: Any,
    block_ids: Sequence[int] | Any,
    *,
    prefer_triton: bool = True,
    lut_tuple: tuple[int, ...] = FNUZ_TO_FN_LUT,
) -> None:
    """In-place `float8_e4m3fnuz <-> float8_e4m3fn` LUT conversion for one MLA layer."""
    if torch is None:
        raise RuntimeError("PyTorch is required")
    if (
        prefer_triton
        and _HAS_TRITON
        and getattr(kv_cache, "device", None) is not None
        and kv_cache.device.type == "cuda"
        and kv_cache.is_contiguous()
    ):
        convert_mla_fp8_triton(kv_cache, block_ids, lut_tuple=lut_tuple)
    else:
        convert_mla_fp8_torch(kv_cache, block_ids, lut_tuple=lut_tuple)


def batched_convert_indexer_k_blocks(
    kv_caches: Sequence[Any],
    block_ids: Sequence[int] | Any,
    *,
    prefer_triton: bool = True,
    block_tile_size: int = BLOCK_TILE_SIZE,
    head_tile_size: int = HEAD_TILE_SIZE,
    block_ids_tensor: Any = None,
) -> int:
    """Convert all Indexer K layers for `block_ids` in a single batched Triton launch.

    Returns the number of Triton/kernel batches launched.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required")
    if not kv_caches:
        return 0

    ids_list = _normalize_block_ids(block_ids)
    if not ids_list:
        return 0

    if not (prefer_triton and _HAS_TRITON):
        for cache in kv_caches:
            unshuffle_and_convert_indexer_k_torch(
                cache, ids_list, block_tile_size=block_tile_size, head_tile_size=head_tile_size
            )
        return len(kv_caches)

    buckets: dict[tuple[Any, int, int], list[Any]] = {}
    fallback: list[Any] = []
    for raw_cache in kv_caches:
        view3d = _as_3d_indexer_view(raw_cache)
        block_size = int(view3d.shape[1])
        entry_bytes = int(view3d.shape[2])
        head_dim = entry_bytes - INDEXER_SCALE_BYTES
        if head_dim <= 0 or head_dim % head_tile_size != 0:
            raise ValueError(f"Unsupported indexer entry_bytes={entry_bytes}")
        if (
            getattr(view3d, "device", None) is not None
            and view3d.device.type == "cuda"
            and view3d.is_contiguous()
            and _is_pow2(block_size)
            and _is_pow2(head_dim)
            and block_size * head_dim <= 16384
            and (block_size <= 1 or block_size % block_tile_size == 0)
        ):
            buckets.setdefault((view3d.device, block_size, entry_bytes), []).append(view3d)
        else:
            fallback.append(raw_cache)

    launches = 0
    for (device, block_size, entry_bytes), views in buckets.items():
        head_dim = entry_bytes - INDEXER_SCALE_BYTES
        ptrs = [int(v.data_ptr()) for v in views]
        strides = [int(v.stride(0)) * int(v.element_size()) for v in views]
        layer_ptrs_t, layer_strides_t = _get_layer_meta_tensors(device, ptrs, strides)
        idx_t = (
            block_ids_tensor
            if block_ids_tensor is not None and block_ids_tensor.device == device
            else torch.tensor(ids_list, dtype=torch.int64, device=device)
        )
        _batched_unshuffle_fnuz_to_fn_indexer_kernel[(len(views), len(ids_list))](
            layer_ptrs_t,
            layer_strides_t,
            idx_t,
            BLOCK_SIZE=block_size,
            HEAD_DIM=head_dim,
            BLOCK_TILE=block_tile_size,
            HEAD_TILE=head_tile_size,
            SHUFFLE=block_size > 1,
        )
        launches += 1

    for cache in fallback:
        convert_indexer_k_blocks(cache, ids_list, prefer_triton=prefer_triton)
        launches += 1

    return launches


def batched_convert_mla_fp8_blocks(
    kv_caches: Sequence[Any],
    block_ids: Sequence[int] | Any,
    *,
    prefer_triton: bool = True,
    lut_tuple: tuple[int, ...] = FNUZ_TO_FN_LUT,
    block_n: int = 2048,
    block_ids_tensor: Any = None,
) -> int:
    """Convert all MLA FP8 layers for `block_ids` in a single batched Triton launch.

    Returns the number of Triton/kernel batches launched.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required")
    if not kv_caches:
        return 0

    ids_list = _normalize_block_ids(block_ids)
    if not ids_list:
        return 0

    if not (prefer_triton and _HAS_TRITON):
        for cache in kv_caches:
            convert_mla_fp8_torch(cache, ids_list, lut_tuple=lut_tuple)
        return len(kv_caches)

    buckets: dict[tuple[Any, int], list[Any]] = {}
    fallback: list[Any] = []
    for raw_cache in kv_caches:
        if (
            getattr(raw_cache, "device", None) is not None
            and raw_cache.device.type == "cuda"
            and raw_cache.is_contiguous()
        ):
            u8_view = raw_cache.view(torch.uint8)
            flat = u8_view.view(u8_view.shape[0], -1)
            block_elems = int(flat.shape[1])
            if block_elems > 0:
                buckets.setdefault((raw_cache.device, block_elems), []).append(flat)
        else:
            fallback.append(raw_cache)

    launches = 0
    for (device, block_elems), flats in buckets.items():
        ptrs = [int(f.data_ptr()) for f in flats]
        strides = [int(f.stride(0)) * int(f.element_size()) for f in flats]
        layer_ptrs_t, layer_strides_t = _get_layer_meta_tensors(device, ptrs, strides)
        lut = _get_lut_tensor(device, lut_tuple)
        idx_t = (
            block_ids_tensor
            if block_ids_tensor is not None and block_ids_tensor.device == device
            else torch.tensor(ids_list, dtype=torch.int64, device=device)
        )
        grid = (len(flats), len(ids_list), triton.cdiv(block_elems, block_n))
        _batched_lut_convert_u8_kernel[grid](
            layer_ptrs_t,
            layer_strides_t,
            lut,
            idx_t,
            block_elems,
            BLOCK_N=block_n,
        )
        launches += 1

    for cache in fallback:
        convert_mla_fp8_blocks(cache, ids_list, prefer_triton=prefer_triton, lut_tuple=lut_tuple)
        launches += 1

    return launches


def _record_stream_if_cuda(tensor: Any, stream: Any) -> None:
    if stream is not None and tensor is not None and hasattr(tensor, "record_stream"):
        tensor.record_stream(stream)


def batched_convert_kv_groups_async(
    indexer_tasks: Sequence[tuple[Sequence[Any], Sequence[int]]],
    mla_tasks: Sequence[tuple[Sequence[Any], Sequence[int]]],
    *,
    prefer_triton: bool = True,
    use_async_streams: bool = True,
    lut_tuple: tuple[int, ...] = FNUZ_TO_FN_LUT,
) -> int:
    """Execute batched Indexer + MLA conversions concurrently across async CUDA streams.

    Pre-constructs shared GPU index/LUT/metadata tensors on `caller_stream` BEFORE
    recording `wait_stream(caller_stream)` on the async streams, and calls
    `record_stream(...)` on cross-stream tensors so `CUDACachingAllocator` cannot
    reclaim them early. Uses GPU-side `wait_stream` dependencies without CPU blocking.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required")

    sample_device = None
    for caches, _ in indexer_tasks:
        if caches:
            sample_device = getattr(caches[0], "device", None)
            break
    if sample_device is None:
        for caches, _ in mla_tasks:
            if caches:
                sample_device = getattr(caches[0], "device", None)
                break

    # 1. Materialize all shared block_ids tensors (and LUT on MLA) on caller_stream
    # BEFORE async streams wait on caller_stream, avoiding cross-stream H2D races.
    shared_idx_tensors: dict[tuple[int, ...], Any] = {}
    prewarmed_lut = None
    is_cuda_dev = sample_device is not None and getattr(sample_device, "type", None) == "cuda"
    if is_cuda_dev:
        for _, ids in (*indexer_tasks, *mla_tasks):
            norm_key = tuple(_normalize_block_ids(ids))
            if norm_key and norm_key not in shared_idx_tensors:
                shared_idx_tensors[norm_key] = torch.tensor(
                    list(norm_key), dtype=torch.int64, device=sample_device
                )
        if mla_tasks and prefer_triton and _HAS_TRITON:
            prewarmed_lut = _get_lut_tensor(sample_device, lut_tuple)

    streams = (
        _get_async_streams(sample_device)
        if (use_async_streams and is_cuda_dev)
        else None
    )
    caller_stream = (
        torch.cuda.current_stream(sample_device)
        if streams is not None and hasattr(torch.cuda, "current_stream")
        else None
    )

    if streams is not None and caller_stream is not None:
        idx_stream, mla_stream = streams
        if indexer_tasks:
            idx_stream.wait_stream(caller_stream)
        if mla_tasks:
            mla_stream.wait_stream(caller_stream)
        idx_ctx = torch.cuda.stream(idx_stream)
        mla_ctx = torch.cuda.stream(mla_stream)
    else:
        idx_stream = mla_stream = None
        idx_ctx = nullcontext()
        mla_ctx = nullcontext()

    def _get_shared_idx(ids: Sequence[int]) -> Any:
        if not is_cuda_dev:
            return None
        norm_key = tuple(_normalize_block_ids(ids))
        return shared_idx_tensors.get(norm_key)

    total_launches = 0
    with idx_ctx:
        for caches, ids in indexer_tasks:
            idx_t = _get_shared_idx(ids)
            _record_stream_if_cuda(idx_t, idx_stream)
            for c in caches:
                _record_stream_if_cuda(c, idx_stream)
            total_launches += batched_convert_indexer_k_blocks(
                caches,
                ids,
                prefer_triton=prefer_triton,
                block_ids_tensor=idx_t,
            )

    with mla_ctx:
        _record_stream_if_cuda(prewarmed_lut, mla_stream)
        for caches, ids in mla_tasks:
            idx_t = _get_shared_idx(ids)
            _record_stream_if_cuda(idx_t, mla_stream)
            for c in caches:
                _record_stream_if_cuda(c, mla_stream)
            total_launches += batched_convert_mla_fp8_blocks(
                caches,
                ids,
                prefer_triton=prefer_triton,
                lut_tuple=lut_tuple,
                block_ids_tensor=idx_t,
            )

    if caller_stream is not None and idx_stream is not None and mla_stream is not None:
        if indexer_tasks:
            caller_stream.wait_stream(idx_stream)
        if mla_tasks:
            caller_stream.wait_stream(mla_stream)

    return total_launches
