# SPDX-License-Identifier: Apache-2.0
"""Non-invasive ROCm-Accelerator ROCm Consumer (D) MooncakeConnector post-RDMA-recv reverse overlay.

When receiving KV blocks from an CUDA-Accelerator (CUDA / sm100) Producer (P) into
an ROCm-Accelerator (ROCm / gfx942, vLLM 0.34.0) Consumer (D) for Scheme B
(`1P CUDA-Accelerator NVFP4 -> 2x[ROCm-Accelerator 4A+4F AFD]`):
- CUDA-Accelerator P remains 100% native CUDA (`float8_e4m3fn + NORMAL`).
- Immediately after all RDMA writes for a request complete on ROCm-Accelerator D
  (`pull_tasks_count` reaches 0, before `finished_recving_reqs` is published),
  this overlay converts ONLY the newly pulled `pull_meta.local_block_ids`
  in-place on GPU:
  1. DSA Indexer K cache (`132 B/tok`):
     - Sanitizes FN NaN / `-0.0` (`0x80, 0x7F, 0xFF -> 0x00`, never emitting `0x80` FNUZ NaN).
     - Shuffles flat row-major NORMAL -> 16x16 SHUFFLE tiles (`block_size > 1`).
     - Multiplies each token's `float32` scale by `2.0f` so
       `val_fnuz(b) * (2.0 * s) == val_fn(b) * s` with 0.0 ULP error.
  2. Optional MLA FP8 latent cache (`576 B/tok` when `MOONCAKE_CONVERT_MLA_FP8=1`):
     - Maps `float8_e4m3fn -> float8_e4m3fnuz` via `FN_TO_FNUZ_LUT`.

Batched async Triton execution on ROCm/HIP streams (`<= 2` kernel launches per
request across all 101 GLM-5.3 layers), with vectorized PyTorch fallback,
fail-fast validation, 4D `[N, 1, 64, D]` zero-copy support, and thread-safe
`79:22` conversion accounting.

Activation:
  Set `MOONCAKE_CROSS_VENDOR_SRC=cuda_fn` and call
  `mooncake_cross_vendor_reverse_overlay.install_if_enabled(fail_fast=True)`.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from collections.abc import Iterable, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from indexer_fnuz_to_fn_v2 import (
    BLOCK_TILE_SIZE,
    FN_TO_FNUZ_LUT,
    HEAD_TILE_SIZE,
    INDEXER_ENTRY_BYTES,
    INDEXER_SCALE_BYTES,
    _as_3d_indexer_view,
    _get_async_streams,
    _get_layer_meta_tensors,
    _get_lut_tensor,
    _is_pow2,
    _normalize_block_ids,
    _record_stream_if_cuda,
    batched_convert_mla_fp8_blocks,
    shuffle_and_convert_indexer_fn_to_fnuz_torch,
)

_PATCH_MARKER = "_mooncake_cross_vendor_reverse_overlay_installed"
_ENV_SRC_KEY = "MOONCAKE_CROSS_VENDOR_SRC"
_ENV_CONVERT_MLA_KEY = "MOONCAKE_CONVERT_MLA_FP8"
_ENV_ASYNC_STREAMS_KEY = "MOONCAKE_OVERLAY_ASYNC_STREAMS"
_ENV_STATS_FILE_KEY = "MOONCAKE_OVERLAY_STATS_FILE"
_ENV_STATS_DIR_KEY = "MOONCAKE_OVERLAY_STATS_DIR"
_ENV_LOG_EVERY_KEY = "MOONCAKE_OVERLAY_LOG_EVERY"
_ENV_LOG_INTERVAL_KEY = "MOONCAKE_OVERLAY_LOG_INTERVAL_S"


def _init_logger() -> logging.Logger:
    log = logging.getLogger(__name__)
    if log.level == logging.NOTSET:
        log.setLevel(logging.INFO)
    if not log.handlers and not logging.getLogger().handlers:
        handler = logging.StreamHandler()
        handler.setLevel(logging.INFO)
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
        log.addHandler(handler)
        log.propagate = False
    return log


logger = _init_logger()

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

try:
    from prometheus_client import Counter as _PromCounter

    _PROM_INDEXER_BLOCKS = _PromCounter(
        "mooncake_cross_vendor_reverse_converted_indexer_blocks_total",
        "Total DSA Indexer KV blocks converted from CUDA FN+NORMAL to ROCm FNUZ+SHUFFLE",
    )
    _PROM_MLA_BLOCKS = _PromCounter(
        "mooncake_cross_vendor_reverse_converted_mla_blocks_total",
        "Total MLA FP8 KV blocks converted from CUDA FN to ROCm FNUZ",
    )
    _PROM_REQUESTS = _PromCounter(
        "mooncake_cross_vendor_reverse_converted_requests_total",
        "Total requests processed by the Mooncake reverse cross-vendor overlay",
    )
    _PROM_CONVERT_MS = _PromCounter(
        "mooncake_cross_vendor_reverse_convert_duration_ms_total",
        "Cumulative GPU reverse conversion duration in milliseconds",
    )
    _PROM_KERNEL_LAUNCHES = _PromCounter(
        "mooncake_cross_vendor_reverse_kernel_launches_total",
        "Cumulative batched Triton/kernel launches executed by the reverse overlay",
    )
except Exception:  # pragma: no cover
    _PROM_INDEXER_BLOCKS = None
    _PROM_MLA_BLOCKS = None
    _PROM_REQUESTS = None
    _PROM_CONVERT_MS = None
    _PROM_KERNEL_LAUNCHES = None


_STATS_LOCK = threading.Lock()
_STATS: dict[str, Any] = {
    "converted_requests": 0,
    "converted_indexer_blocks": 0,
    "converted_mla_blocks": 0,
    "total_convert_ms": 0.0,
    "total_kernel_launches": 0,
}
_LAST_LOG_TIME = 0.0
_LAST_FILE_FLUSH_TIME = 0.0


def get_conversion_stats() -> dict[str, Any]:
    """Return a thread-safe snapshot of reverse conversion counters."""
    with _STATS_LOCK:
        return {
            "pid": os.getpid(),
            "direction": "cuda_fn_to_rocm_fnuz",
            "converted_requests": int(_STATS["converted_requests"]),
            "converted_indexer_blocks": int(_STATS["converted_indexer_blocks"]),
            "converted_mla_blocks": int(_STATS["converted_mla_blocks"]),
            "total_convert_ms": round(float(_STATS["total_convert_ms"]), 3),
            "total_kernel_launches": int(_STATS["total_kernel_launches"]),
        }


def reset_conversion_stats() -> None:
    """Reset in-process reverse conversion counters."""
    global _LAST_LOG_TIME, _LAST_FILE_FLUSH_TIME
    with _STATS_LOCK:
        _STATS["converted_requests"] = 0
        _STATS["converted_indexer_blocks"] = 0
        _STATS["converted_mla_blocks"] = 0
        _STATS["total_convert_ms"] = 0.0
        _STATS["total_kernel_launches"] = 0
        _LAST_LOG_TIME = 0.0
        _LAST_FILE_FLUSH_TIME = 0.0


def _write_stats_file(snapshot: dict[str, Any]) -> None:
    explicit_file = os.environ.get(_ENV_STATS_FILE_KEY, "").strip()
    if explicit_file:
        target = Path(explicit_file)
    else:
        stats_dir = os.environ.get(
            _ENV_STATS_DIR_KEY, "/tmp/mooncake_cross_vendor_reverse_overlay"
        ).strip()
        if not stats_dir:
            return
        target = Path(stats_dir) / f"stats.{os.getpid()}.json"
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_name(f"{target.name}.{os.getpid()}.tmp")
        tmp_path.write_text(json.dumps(snapshot) + "\n", encoding="utf-8")
        tmp_path.replace(target)
    except OSError as exc:
        logger.debug("Failed to write reverse overlay stats file %s: %s", target, exc)


def _record_conversion_stats(
    indexer_blocks: int,
    mla_blocks: int,
    elapsed_ms: float,
    kernel_launches: int = 0,
) -> None:
    global _LAST_LOG_TIME, _LAST_FILE_FLUSH_TIME
    if indexer_blocks <= 0 and mla_blocks <= 0:
        return

    log_every = max(1, int(os.environ.get(_ENV_LOG_EVERY_KEY, "50")))
    log_interval_s = float(os.environ.get(_ENV_LOG_INTERVAL_KEY, "10.0"))
    now = time.monotonic()

    should_log = False
    is_first = False
    should_flush_file = bool(os.environ.get(_ENV_STATS_FILE_KEY, "").strip())
    with _STATS_LOCK:
        _STATS["converted_requests"] += 1
        _STATS["converted_indexer_blocks"] += indexer_blocks
        _STATS["converted_mla_blocks"] += mla_blocks
        _STATS["total_convert_ms"] += elapsed_ms
        _STATS["total_kernel_launches"] += kernel_launches

        req_count = int(_STATS["converted_requests"])
        if req_count == 1:
            is_first = True
            should_log = True
            should_flush_file = True
            _LAST_LOG_TIME = now
            _LAST_FILE_FLUSH_TIME = now
        elif req_count % log_every == 0 or (now - _LAST_LOG_TIME) >= log_interval_s:
            should_log = True
            should_flush_file = True
            _LAST_LOG_TIME = now
            _LAST_FILE_FLUSH_TIME = now
        elif (now - _LAST_FILE_FLUSH_TIME) >= 2.0:
            should_flush_file = True
            _LAST_FILE_FLUSH_TIME = now

        snapshot = {
            "pid": os.getpid(),
            "direction": "cuda_fn_to_rocm_fnuz",
            "converted_requests": req_count,
            "converted_indexer_blocks": int(_STATS["converted_indexer_blocks"]),
            "converted_mla_blocks": int(_STATS["converted_mla_blocks"]),
            "total_convert_ms": round(float(_STATS["total_convert_ms"]), 3),
            "total_kernel_launches": int(_STATS["total_kernel_launches"]),
        }

    if _PROM_INDEXER_BLOCKS is not None and indexer_blocks > 0:
        _PROM_INDEXER_BLOCKS.inc(indexer_blocks)
    if _PROM_MLA_BLOCKS is not None and mla_blocks > 0:
        _PROM_MLA_BLOCKS.inc(mla_blocks)
    if _PROM_REQUESTS is not None:
        _PROM_REQUESTS.inc(1)
    if _PROM_CONVERT_MS is not None:
        _PROM_CONVERT_MS.inc(elapsed_ms)
    if _PROM_KERNEL_LAUNCHES is not None and kernel_launches > 0:
        _PROM_KERNEL_LAUNCHES.inc(kernel_launches)

    if should_flush_file:
        _write_stats_file(snapshot)

    if should_log:
        logger.info(
            "Mooncake reverse cross-vendor overlay conversion%s: "
            "req_indexer_blocks=%d req_mla_blocks=%d launches=%d elapsed_ms=%.3f "
            "converted_indexer_blocks=%d converted_mla_blocks=%d "
            "converted_requests=%d total_convert_ms=%.3f total_kernel_launches=%d",
            " (first)" if is_first else "",
            indexer_blocks,
            mla_blocks,
            kernel_launches,
            elapsed_ms,
            snapshot["converted_indexer_blocks"],
            snapshot["converted_mla_blocks"],
            snapshot["converted_requests"],
            snapshot["total_convert_ms"],
            snapshot["total_kernel_launches"],
        )


if _HAS_TRITON:

    @triton.jit
    def _batched_shuffle_fn_to_fnuz_indexer_kernel(
        layer_ptrs_ptr,     # int64 [num_layers]
        layer_strides_ptr,  # int64 [num_layers]
        block_ids_ptr,      # int64 [num_selected]
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_TILE: tl.constexpr,
        HEAD_TILE: tl.constexpr,
        SHUFFLE: tl.constexpr,
    ):
        """1-launch in-place batched converter: CUDA NORMAL+FN -> ROCm SHUFFLE+FNUZ."""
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
        src_offs = rows * HEAD_DIM + cols

        raw = tl.load(blk_ptr + src_offs)
        # Never emit 0x80 (NaN in FNUZ) or FN NaNs (0x7F, 0xFF)
        sanitized = tl.where((raw == 0x80) | (raw == 0x7F) | (raw == 0xFF), 0, raw)

        row_idx = tl.arange(0, BLOCK_SIZE)
        scale_base_ptr = (blk_ptr + BLOCK_SIZE * HEAD_DIM).to(
            tl.pointer_type(tl.float32)
        )
        scale_ptrs = scale_base_ptr + row_idx
        scales = tl.load(scale_ptrs) * 2.0

        # Intra-CTA barrier after all loads finish and before any in-place store.
        tl.debug_barrier()

        if SHUFFLE:
            tb = rows // BLOCK_TILE
            rb = rows % BLOCK_TILE
            th = cols // HEAD_TILE
            ch = cols % HEAD_TILE
            tiles_h = HEAD_DIM // HEAD_TILE
            dst_offs = (
                tb * (tiles_h * BLOCK_TILE * HEAD_TILE)
                + th * (BLOCK_TILE * HEAD_TILE)
                + rb * HEAD_TILE
                + ch
            )
        else:
            dst_offs = src_offs

        tl.store(blk_ptr + dst_offs, sanitized)
        tl.store(scale_ptrs, scales)


def batched_reverse_convert_indexer_k_blocks(
    kv_caches: Sequence[Any],
    block_ids: Sequence[int] | Any,
    *,
    prefer_triton: bool = True,
    block_tile_size: int = BLOCK_TILE_SIZE,
    head_tile_size: int = HEAD_TILE_SIZE,
    block_ids_tensor: Any = None,
) -> int:
    """Convert all Indexer K layers from CUDA NORMAL+FN -> ROCm SHUFFLE+FNUZ in 1 launch."""
    if torch is None:
        raise RuntimeError("PyTorch is required")
    if not kv_caches:
        return 0

    ids_list = _normalize_block_ids(block_ids)
    if not ids_list:
        return 0

    if not (prefer_triton and _HAS_TRITON):
        for cache in kv_caches:
            shuffle_and_convert_indexer_fn_to_fnuz_torch(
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
        _batched_shuffle_fn_to_fnuz_indexer_kernel[(len(views), len(ids_list))](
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
        shuffle_and_convert_indexer_fn_to_fnuz_torch(
            cache, ids_list, block_tile_size=block_tile_size, head_tile_size=head_tile_size
        )
        launches += 1

    return launches


def batched_reverse_convert_kv_groups_async(
    indexer_tasks: Sequence[tuple[Sequence[Any], Sequence[int]]],
    mla_tasks: Sequence[tuple[Sequence[Any], Sequence[int]]],
    *,
    prefer_triton: bool = True,
    use_async_streams: bool = True,
    lut_tuple: tuple[int, ...] = FN_TO_FNUZ_LUT,
) -> int:
    """Execute batched reverse Indexer + MLA conversions concurrently on async streams."""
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
        return shared_idx_tensors.get(tuple(_normalize_block_ids(ids)))

    total_launches = 0
    with idx_ctx:
        for caches, ids in indexer_tasks:
            idx_t = _get_shared_idx(ids)
            _record_stream_if_cuda(idx_t, idx_stream)
            for c in caches:
                _record_stream_if_cuda(c, idx_stream)
            total_launches += batched_reverse_convert_indexer_k_blocks(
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


def _cache_per_token_bytes(cache: Any) -> int | None:
    shape = getattr(cache, "shape", None)
    elem_sz_fn = getattr(cache, "element_size", None)
    if shape is None or not callable(elem_sz_fn) or len(shape) < 3:
        return None
    try:
        elem_sz = int(elem_sz_fn())
        if len(shape) == 3:
            return int(shape[2]) * elem_sz
        if len(shape) == 4 and (int(shape[1]) == 1 or int(shape[2]) == 1):
            return int(shape[3]) * elem_sz
        return int(math.prod(int(d) for d in shape[2:]) * elem_sz)
    except Exception:
        return None


def _is_indexer_k_layer(layer_name: str, layer_spec: Any, cache: Any) -> bool:
    if layer_spec is not None:
        cache_role = getattr(layer_spec, "cache_role", None)
        if cache_role is not None and str(cache_role).endswith("INDEXER"):
            return True
    per_tok = _cache_per_token_bytes(cache)
    is_u8 = torch is not None and getattr(cache, "dtype", None) == torch.uint8
    if ".indexer" in layer_name:
        if is_u8 and (
            per_tok == INDEXER_ENTRY_BYTES
            or (getattr(cache, "ndim", 0) in (3, 4) and int(cache.shape[-1]) == INDEXER_ENTRY_BYTES)
        ):
            return True
        if layer_spec is not None and getattr(layer_spec, "head_size", None) == INDEXER_ENTRY_BYTES:
            return True
    if is_u8 and per_tok == INDEXER_ENTRY_BYTES:
        if layer_spec is not None and getattr(layer_spec, "head_size", None) == INDEXER_ENTRY_BYTES:
            return True
    return False


def _is_mla_fp8_layer(
    layer_spec: Any,
    cache: Any,
    *,
    layer_name: str = "",
    convert_mla_fp8: bool = False,
) -> bool:
    if torch is None or cache is None:
        return False
    if _is_indexer_k_layer(layer_name, layer_spec, cache):
        return False

    dtype = getattr(cache, "dtype", None)
    per_tok = _cache_per_token_bytes(cache)
    spec_dtype = getattr(layer_spec, "dtype", None) if layer_spec is not None else None
    cache_dtype_str = (
        str(getattr(layer_spec, "cache_dtype_str", "") or "")
        if layer_spec is not None
        else ""
    )
    head_size = getattr(layer_spec, "head_size", None) if layer_spec is not None else None

    is_ds_mla_656 = (
        cache_dtype_str == "fp8_ds_mla"
        or "fp8_ds_mla" in str(spec_dtype).lower()
        or per_tok == 656
        or head_size == 656
    )
    if is_ds_mla_656:
        if convert_mla_fp8:
            raise RuntimeError(
                f"Unsupported mixed fp8_ds_mla layout (656 B/tok) on layer {layer_name!r} "
                f"(shape={getattr(cache, 'shape', None)}, dtype={dtype}); "
                "cannot apply whole-tensor FP8 LUT without corrupting scales/BF16 RoPE"
            )
        return False

    fp8_fn = getattr(torch, "float8_e4m3fn", None)
    fp8_fnuz = getattr(torch, "float8_e4m3fnuz", None)
    if dtype in (fp8_fn, fp8_fnuz) and dtype is not None:
        return True
    if spec_dtype in (fp8_fn, fp8_fnuz) and spec_dtype is not None:
        return True
    if spec_dtype is not None and "fp8" in str(spec_dtype).lower():
        return True
    if cache_dtype_str in ("fp8", "fp8_e4m3"):
        return True
    if convert_mla_fp8 and dtype == torch.uint8 and per_tok == 576:
        return True
    return False


def _build_layer_spec_and_group_maps(
    worker: Any,
) -> tuple[dict[str, Any], dict[str, int]]:
    layer_specs: dict[str, Any] = dict(getattr(worker, "_layer_specs", {}) or {})
    kv_cache_config = getattr(worker, "kv_cache_config", None)
    group_by_layer: dict[str, int] = {}
    if kv_cache_config is not None:
        raw_group_map = getattr(kv_cache_config, "transfer_group_index_by_layer", None)
        if raw_group_map:
            group_by_layer.update(raw_group_map)
        for g_idx, group in enumerate(getattr(kv_cache_config, "kv_cache_groups", ()) or ()):
            spec = getattr(group, "kv_cache_spec", None)
            for lname in getattr(group, "layer_names", ()) or ():
                if spec is not None:
                    layer_specs.setdefault(lname, spec)
                group_by_layer.setdefault(lname, g_idx)
    return layer_specs, group_by_layer


def _filter_valid_block_ids(block_ids: Iterable[int], null_block_id: int) -> list[int]:
    return [int(b) for b in block_ids if int(b) != null_block_id and int(b) >= 0]


def convert_pulled_blocks_for_worker(
    worker: Any,
    local_block_ids_by_group: list[list[int]],
    *,
    convert_mla_fp8: bool = False,
    null_block_id: int = -1,
    use_async_streams: bool | None = None,
) -> dict[str, int]:
    """Convert newly RDMA-pulled CUDA blocks to ROCm format in-place."""
    device_kv_caches: dict[str, Any] = getattr(worker, "device_kv_caches", {})
    if not device_kv_caches:
        return {"indexer_blocks": 0, "mla_blocks": 0, "kernel_launches": 0}

    layer_specs, group_by_layer = _build_layer_spec_and_group_maps(worker)

    if getattr(worker, "_physical_blocks_per_logical_kv_block", 1) > 1 and hasattr(
        worker, "_logical_to_kernel_block_ids"
    ):
        kernel_blocks_by_group = worker._logical_to_kernel_block_ids(
            local_block_ids_by_group
        )
    else:
        kernel_blocks_by_group = local_block_ids_by_group

    unique_by_group: dict[int, tuple[int, ...]] = {}
    for g_idx, g_blocks in enumerate(kernel_blocks_by_group):
        valid = _filter_valid_block_ids(g_blocks, null_block_id)
        if valid:
            unique_by_group[g_idx] = tuple(_normalize_block_ids(valid))

    if not unique_by_group:
        return {"indexer_blocks": 0, "mla_blocks": 0, "kernel_launches": 0}

    t0 = time.perf_counter()
    idx_by_ids: dict[tuple[int, ...], list[Any]] = {}
    mla_by_ids: dict[tuple[int, ...], list[Any]] = {}
    indexer_blocks = 0
    mla_blocks = 0

    for layer_name, cache in device_kv_caches.items():
        layer_spec = layer_specs.get(layer_name)
        g_idx = group_by_layer.get(layer_name, 0)
        unique_ids = unique_by_group.get(g_idx)
        if not unique_ids:
            continue

        if _is_indexer_k_layer(layer_name, layer_spec, cache):
            idx_by_ids.setdefault(unique_ids, []).append(cache)
            indexer_blocks += len(unique_ids)
        elif convert_mla_fp8 and _is_mla_fp8_layer(
            layer_spec, cache, layer_name=layer_name, convert_mla_fp8=convert_mla_fp8
        ):
            mla_by_ids.setdefault(unique_ids, []).append(cache)
            mla_blocks += len(unique_ids)

    if indexer_blocks == 0 or (convert_mla_fp8 and mla_blocks == 0):
        cache_diag = [
            {
                "layer": lname,
                "shape": tuple(getattr(c, "shape", ())) if hasattr(c, "shape") else None,
                "dtype": str(getattr(c, "dtype", None)),
                "group": group_by_layer.get(lname, 0),
                "spec_dtype": str(getattr(layer_specs.get(lname), "dtype", None))
                if lname in layer_specs
                else None,
                "cache_role": str(getattr(layer_specs.get(lname), "cache_role", None))
                if lname in layer_specs
                else None,
            }
            for lname, c in list(device_kv_caches.items())[:16]
        ]
        msg = (
            "Mooncake reverse cross-vendor overlay fail-fast: pulled blocks matched zero target caches "
            f"(indexer_blocks={indexer_blocks}, mla_blocks={mla_blocks}, "
            f"convert_mla_fp8={convert_mla_fp8}, pulled_groups={list(unique_by_group.keys())}, "
            f"sample_caches={cache_diag})"
        )
        logger.error(msg)
        raise RuntimeError(msg)

    if use_async_streams is None:
        use_async_streams = os.environ.get(_ENV_ASYNC_STREAMS_KEY, "1").strip() not in (
            "0",
            "false",
            "FALSE",
            "no",
        )

    indexer_tasks = [(caches, list(ids_tup)) for ids_tup, caches in idx_by_ids.items()]
    mla_tasks = [(caches, list(ids_tup)) for ids_tup, caches in mla_by_ids.items()]
    kernel_launches = batched_reverse_convert_kv_groups_async(
        indexer_tasks,
        mla_tasks,
        use_async_streams=use_async_streams,
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _record_conversion_stats(
        indexer_blocks, mla_blocks, elapsed_ms, kernel_launches=kernel_launches
    )
    return {
        "indexer_blocks": indexer_blocks,
        "mla_blocks": mla_blocks,
        "kernel_launches": kernel_launches,
    }


def _get_worker_pending_state(worker: Any) -> tuple[threading.Lock, dict[str, list[list[int]]]]:
    lock = getattr(worker, "_cross_vendor_reverse_pending_lock", None)
    pending = getattr(worker, "_pending_cross_vendor_reverse_blocks", None)
    if lock is None or pending is None:
        lock = threading.Lock()
        pending = {}
        worker._cross_vendor_reverse_pending_lock = lock
        worker._pending_cross_vendor_reverse_blocks = pending
    return lock, pending


def _import_mooncake_connector() -> Any:
    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (
            mooncake_connector,
        )

        return mooncake_connector
    except ImportError:
        from vllm.distributed.kv_transfer.kv_connector.v1 import (
            mooncake_connector,
        )

        return mooncake_connector


def install_mooncake_cross_vendor_reverse_overlay(
    worker_cls: type[Any] | None = None,
    *,
    convert_mla_fp8: bool | None = None,
    null_block_id: int | None = None,
    fail_fast: bool = True,
) -> bool:
    """Wrap ROCm `MooncakeConnectorWorker` (`process_pulling_result` + `get_finished`)."""
    try:
        if worker_cls is None:
            mooncake_connector = _import_mooncake_connector()
            worker_cls = mooncake_connector.MooncakeConnectorWorker
            if null_block_id is None:
                null_block_id = int(getattr(mooncake_connector, "NULL_BLOCK_ID", -1))

        if null_block_id is None:
            null_block_id = -1

        if getattr(worker_cls, _PATCH_MARKER, False):
            return False

        if convert_mla_fp8 is None:
            convert_mla_fp8 = os.environ.get(_ENV_CONVERT_MLA_KEY, "0").strip() in (
                "1",
                "true",
                "TRUE",
                "yes",
            )

        original_process = worker_cls.process_pulling_result
        original_get_finished = worker_cls.get_finished
    except Exception as exc:
        logger.error("Failed to install Mooncake reverse cross-vendor overlay: %s", exc)
        if fail_fast:
            raise
        return False

    def wrapped_process_pulling_result(
        self: Any,
        response: Any,
        pull_metas: dict[str, Any],
    ) -> Any:
        candidates: list[tuple[str, Any, list[list[int]]]] = []
        ok_reqs = getattr(response, "ok_reqs", None) or ()
        if ok_reqs and getattr(self, "is_kv_consumer", True):
            for req_id in ok_reqs:
                pull_meta = pull_metas.get(req_id)
                if pull_meta is None or getattr(pull_meta, "failed", False):
                    continue
                local_blocks = getattr(pull_meta, "local_block_ids", ())
                if getattr(pull_meta, "pull_tasks_count", 0) == 1 and any(local_blocks):
                    d_req_id = getattr(pull_meta, "d_req_id", None) or req_id
                    copied_blocks = [list(g) for g in local_blocks]
                    candidates.append((str(d_req_id), pull_meta, copied_blocks))

        result = original_process(self, response, pull_metas)

        if candidates:
            lock, pending = _get_worker_pending_state(self)
            with lock:
                for d_req_id, pull_meta, copied_blocks in candidates:
                    if (
                        getattr(pull_meta, "pull_tasks_count", -1) == 0
                        and not getattr(pull_meta, "failed", False)
                    ):
                        pending[d_req_id] = copied_blocks
        return result

    def wrapped_get_finished(self: Any, *args: Any, **kwargs: Any) -> Any:
        finished_sending, finished_recving = original_get_finished(self, *args, **kwargs)
        if finished_recving and getattr(self, "is_kv_consumer", True):
            lock, pending = _get_worker_pending_state(self)
            to_convert: list[list[list[int]]] = []
            with lock:
                for req_id in finished_recving:
                    blocks = pending.pop(str(req_id), None)
                    if blocks is not None:
                        to_convert.append(blocks)
            for blocks in to_convert:
                convert_pulled_blocks_for_worker(
                    self,
                    blocks,
                    convert_mla_fp8=convert_mla_fp8,
                    null_block_id=null_block_id,
                )
        return finished_sending, finished_recving

    worker_cls.process_pulling_result = wrapped_process_pulling_result
    worker_cls.get_finished = wrapped_get_finished
    setattr(worker_cls, _PATCH_MARKER, True)
    logger.info(
        "Installed Mooncake reverse cross-vendor post-RDMA-recv overlay "
        "(convert_mla_fp8=%s, null_block_id=%s)",
        convert_mla_fp8,
        null_block_id,
    )
    return True


def install_if_enabled(*, fail_fast: bool = True) -> bool:
    """Install reverse overlay automatically if `MOONCAKE_CROSS_VENDOR_SRC=cuda_fn`.

    Also chains `mooncake_cross_vendor_pull_adapter.install_if_enabled` when
    `MOONCAKE_PULL_READ_MODE` is set so Scheme B containers only need the env var.
    """
    src = os.environ.get(_ENV_SRC_KEY, "").strip().lower()
    reverse_ok = False
    if src:
        if src != "cuda_fn":
            msg = f"Unsupported {_ENV_SRC_KEY}={src!r} for reverse overlay; expected 'cuda_fn'"
            logger.error(msg)
            if fail_fast:
                raise ValueError(msg)
            return False

        installed = install_mooncake_cross_vendor_reverse_overlay(fail_fast=fail_fast)
        if not installed:
            try:
                mooncake_connector = _import_mooncake_connector()
                reverse_ok = bool(
                    getattr(mooncake_connector.MooncakeConnectorWorker, _PATCH_MARKER, False)
                )
            except Exception:
                if fail_fast:
                    raise
                return False
        else:
            reverse_ok = True

    pull_mode = os.environ.get("MOONCAKE_PULL_READ_MODE", "").strip()
    if pull_mode and pull_mode.lower() not in ("0", "false", "no", "off"):
        import mooncake_cross_vendor_pull_adapter

        pull_ok = mooncake_cross_vendor_pull_adapter.install_if_enabled(
            fail_fast=fail_fast
        )
        return reverse_ok or pull_ok

    return reverse_ok


__all__ = [
    "batched_reverse_convert_indexer_k_blocks",
    "batched_reverse_convert_kv_groups_async",
    "convert_pulled_blocks_for_worker",
    "get_conversion_stats",
    "install_if_enabled",
    "install_mooncake_cross_vendor_reverse_overlay",
    "reset_conversion_stats",
]
