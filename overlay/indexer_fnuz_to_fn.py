# SPDX-License-Identifier: Apache-2.0
"""Portable ROCm-to-CUDA FP8 & tile-layout converter for cross-vendor Mooncake KV transfer.

Converts ROCm-Accelerator (gfx942) KV cache blocks received over RDMA on CUDA-Accelerator:
1. DSA Indexer K cache (`DeepseekV32ROCmIndexerCache`, 132 bytes/token = 128 FP8 + 4B fp32 scale):
   - Unshuffles 16x16 SHUFFLE tiles -> flat row-major NORMAL layout (`block_size > 1`).
   - Sanitizes edge-case FNUZ bytes (`0x80 -> 0x00`, `0x7F -> 0x7E`, `0xFF -> 0xFE`).
   - Multiplies each token's `float32` scale by `0.5f` so `val_fn(b) * (0.5 * s) == val_fnuz(b) * s`
     with 0.0 ULP error across all normals and subnormals.
2. Optional MLA FP8 latent KV cache (`576` elements/token/layer when `--kv-cache-dtype fp8`):
   - Maps `float8_e4m3fnuz` -> `float8_e4m3fn` via a 256-entry `uint8` lookup table.

Operates purely on `uint8` + `float32` so it requires no cross-architecture FP8 intrinsics.
"""

from __future__ import annotations

from collections.abc import Sequence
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
    """Build a 256-entry `uint8` LUT mapping `float8_e4m3fnuz` -> `float8_e4m3fn` (same numeric value)."""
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
            # Prefer +0.0 (0x00) over -0.0 (0x80), and round ties to even mantissa.
            err = abs(cand_v - val)
            if err < best_err or (
                err == best_err and (cand_b & 1) == 0 and (best_b & 1) == 1
            ):
                best_err = err
                best_b = cand_b
        lut.append(best_b)
    return lut


def build_fn_to_fnuz_lut() -> list[int]:
    """Build a 256-entry `uint8` LUT mapping `float8_e4m3fn` -> `float8_e4m3fnuz` (same numeric value)."""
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

    # Unshuffle [blk/16, head_dim/16, 16, 16] -> [blk, head_dim] and sanitize FNUZ edge bytes.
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

    # Multiply per-token float32 scale by 0.5f.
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
    if torch is not None and isinstance(block_ids, torch.Tensor):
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
            f"Expected uint8 [num_blocks, block_size, head_dim+4] (or [num_blocks, 1, block_size, head_dim+4]), got "
            f"shape={tuple(kv_cache.shape)} dtype={kv_cache.dtype}"
        )
    return kv_cache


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
            raise ValueError(
                f"block_size={block_size} must be divisible by {block_tile_size}"
            )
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

    # Sanitize FNUZ edge bytes (0x80 -> 0x00, 0x7F -> 0x7E, 0xFF -> 0xFE).
    vals = torch.where(vals == 0x80, torch.zeros_like(vals), vals)
    vals = torch.where(vals == 0x7F, torch.full_like(vals, 0x7E), vals)
    vals = torch.where(vals == 0xFF, torch.full_like(vals, 0xFE), vals)

    # Multiply per-token float32 scale by 0.5f.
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
    # Sanitize FN NaN / -0.0 bytes (0x80, 0x7F, 0xFF -> 0x00) because 0x80 is NaN in FNUZ.
    vals = torch.where(
        (vals == 0x80) | (vals == 0x7F) | (vals == 0xFF),
        torch.zeros_like(vals),
        vals,
    )

    if block_size > 1:
        if block_size % block_tile_size != 0:
            raise ValueError(
                f"block_size={block_size} must be divisible by {block_tile_size}"
            )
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

    # Multiply per-token float32 scale by 2.0f so val_fnuz(b) * (2*s) == val_fn(b) * s.
    scales = selected[:, val_len:].contiguous().view(torch.float32) * 2.0
    scales_u8 = scales.view(torch.uint8)

    converted = torch.cat((vals, scales_u8), dim=1).reshape(
        len(ids_list), block_size, entry_bytes
    )
    kv_cache.index_copy_(0, idx, converted)


if _HAS_TRITON:

    @triton.jit
    def _unshuffle_fnuz_to_fn_indexer_kernel(
        src_ptr,  # uint8 [num_selected, block_size * (head_dim + 4)]
        dst_ptr,  # uint8 [num_blocks, block_size * (head_dim + 4)]
        block_ids_ptr,  # int64 [num_selected]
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
    def _lut_convert_u8_kernel(
        data_ptr,  # uint8 [num_blocks, block_elems]
        lut_ptr,  # uint8 [256]
        block_ids_ptr,  # int64 [num_selected]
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


def unshuffle_and_convert_indexer_k_triton(
    kv_cache: Any,
    block_ids: Sequence[int] | Any,
    *,
    block_tile_size: int = BLOCK_TILE_SIZE,
    head_tile_size: int = HEAD_TILE_SIZE,
) -> None:
    """Fused out-of-place-read Triton unshuffle + FNUZ->FN sanitize + 0.5x scale on CUDA."""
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
    """Convert selected ROCm Indexer K blocks to CUDA format in-place."""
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


_LUT_CACHE: dict[tuple[Any, tuple[int, ...]], Any] = {}


def _get_lut_tensor(device: Any, lut_tuple: tuple[int, ...]) -> Any:
    key = (device, lut_tuple)
    lut = _LUT_CACHE.get(key)
    if lut is None:
        lut = torch.tensor(lut_tuple, dtype=torch.uint8, device=device)
        _LUT_CACHE[key] = lut
    return lut


def convert_mla_fp8_triton(
    kv_cache: Any,
    block_ids: Sequence[int] | Any,
    *,
    lut_tuple: tuple[int, ...] = FNUZ_TO_FN_LUT,
    block_n: int = 1024,
) -> None:
    """In-place fused Triton 256-entry uint8 LUT conversion for MLA FP8 blocks on CUDA."""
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
    """In-place `float8_e4m3fnuz <-> float8_e4m3fn` LUT conversion for full-FP8 MLA KV."""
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
