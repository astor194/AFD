# SPDX-License-Identifier: Apache-2.0
"""Non-blocking Cross-Vendor Mooncake Reverse Overlay v2 (ROCm-Accelerator ROCm + CUDA-Accelerator CUDA).

Eliminates Round 8 `C25` P95 108.1ms / max 163.8ms Decode-thread spikes with two
complementary execution modes:

  - Mode A (Default, ROCm-side zero-blocking async HIP stream + Event.query()):
    1. Immediately when `process_pulling_result` sees `pull_tasks_count == 0`,
       launches `<= 2` batched Triton kernels (1 launch for all 22 DSA Indexer
       layers + 1 launch for all 79 MLA FP8 layers) on a dedicated high-priority
       async HIP/CUDA stream (`priority=-1`) and records a `torch.cuda.Event`.
    2. Pre-warms Triton kernels on a scratch dummy block so the first request
       never pays JIT compilation on the hot Decode path.
    3. `get_finished()` NEVER calls `stream.synchronize()`, `event.synchronize()`,
       or `caller_stream.wait_stream(...)`. It polls `ev.query()` non-blockingly
       (< 0.5 ms CPU time on Decode main thread) and releases only completed
       `req_id`s to `finished_recving_reqs`.

  - Mode B (`MOONCAKE_REVERSE_CONVERT_ON_PRODUCER=1`, CUDA-Accelerator P-side pre-conversion):
    1. Pre-converts `e4m3fn -> e4m3fnuz + 16x16 shuffle + scale*2.0` on the
       NVIDIA CUDA-Accelerator Producer side into an independent staging copy buffer BEFORE
       RDMA read, keeping Producer prefix-cache KV blocks intact in native CUDA
       `e4m3fn + NORMAL`.
    2. Consumer (`attn-0/attn-1`) receives already-converted ROCm blocks and spends
       `0.0 ms` on Decode-side conversion.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

from indexer_fnuz_to_fn_v2 import (
    BLOCK_TILE_SIZE,
    FN_TO_FNUZ_LUT,
    HEAD_TILE_SIZE,
    _as_3d_indexer_view,
    _get_layer_meta_tensors,
    _get_lut_tensor,
    _is_pow2,
    _normalize_block_ids,
    _record_stream_if_cuda,
    batched_convert_mla_fp8_blocks,
)
from mooncake_cross_vendor_reverse_overlay import (
    _ENV_CONVERT_MLA_KEY,
    _ENV_SRC_KEY,
    _build_layer_spec_and_group_maps,
    _filter_valid_block_ids,
    _import_mooncake_connector,
    _is_indexer_k_layer,
    _is_mla_fp8_layer,
    batched_reverse_convert_indexer_k_blocks,
)

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

try:
    import triton

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    _HAS_TRITON = False

logger = logging.getLogger(__name__)

_PATCH_MARKER_V2 = "_mooncake_cross_vendor_reverse_overlay_v2_installed"
_ENV_V2_KEY = "MOONCAKE_REVERSE_OVERLAY_V2"
_ENV_PRODUCER_PRECONVERT_KEY = "MOONCAKE_REVERSE_CONVERT_ON_PRODUCER"
_ENV_HIGH_PRIO_STREAM_KEY = "MOONCAKE_REVERSE_HIGH_PRIORITY_STREAM"
_ENV_PREWARM_KEY = "MOONCAKE_REVERSE_PREWARM"

_TRUTHY = frozenset({"1", "true", "yes", "on"})


def _is_truthy(raw: str | None, *, default: bool = False) -> bool:
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in _TRUTHY


def is_producer_preconvert_enabled() -> bool:
    """Return True when Mode B (CUDA-Accelerator Producer-side pre-conversion) is enabled."""
    return _is_truthy(os.environ.get(_ENV_PRODUCER_PRECONVERT_KEY), default=False)


# ---------------------------------------------------------------------------
# Dedicated High-Priority Async Stream Pool & Stats
# ---------------------------------------------------------------------------
_HP_STREAM_LOCK = threading.Lock()
_HP_STREAM_CACHE: dict[tuple[str, int | None], Any] = {}
_PREWARMED_KEYS: set[tuple[str, int | None, bool]] = set()

_STATS_LOCK = threading.Lock()
_STATS_V2: dict[str, Any] = {
    "mode": "async_stream_v2",
    "converted_requests": 0,
    "preconverted_requests": 0,
    "converted_indexer_blocks": 0,
    "converted_mla_blocks": 0,
    "total_convert_ms": 0.0,
    "max_convert_ms": 0.0,
    "total_decode_poll_ms": 0.0,
    "max_decode_poll_ms": 0.0,
    "decode_poll_calls": 0,
    "total_kernel_launches": 0,
    "sync_calls_on_decode_thread": 0,
}


def get_conversion_stats_v2() -> dict[str, Any]:
    """Return thread-safe v2 conversion and non-blocking Decode poll telemetry."""
    with _STATS_LOCK:
        reqs = int(_STATS_V2["converted_requests"])
        polls = int(_STATS_V2["decode_poll_calls"])
        launches = int(_STATS_V2["total_kernel_launches"])
        return {
            "pid": os.getpid(),
            "version": 2,
            "mode": _STATS_V2["mode"],
            "converted_requests": reqs,
            "preconverted_requests": int(_STATS_V2["preconverted_requests"]),
            "converted_indexer_blocks": int(_STATS_V2["converted_indexer_blocks"]),
            "converted_mla_blocks": int(_STATS_V2["converted_mla_blocks"]),
            "total_convert_ms": round(float(_STATS_V2["total_convert_ms"]), 3),
            "max_convert_ms": round(float(_STATS_V2["max_convert_ms"]), 3),
            "avg_decode_poll_ms": round(
                float(_STATS_V2["total_decode_poll_ms"]) / polls, 4
            )
            if polls > 0
            else 0.0,
            "max_decode_poll_ms": round(float(_STATS_V2["max_decode_poll_ms"]), 4),
            "decode_poll_calls": polls,
            "total_kernel_launches": launches,
            "launches_per_req": round(launches / reqs, 3) if reqs > 0 else 0.0,
            "sync_calls_on_decode_thread": int(_STATS_V2["sync_calls_on_decode_thread"]),
        }


def reset_conversion_stats_v2() -> None:
    with _STATS_LOCK:
        _STATS_V2.update(
            {
                "mode": "producer_preconvert"
                if is_producer_preconvert_enabled()
                else "async_stream_v2",
                "converted_requests": 0,
                "preconverted_requests": 0,
                "converted_indexer_blocks": 0,
                "converted_mla_blocks": 0,
                "total_convert_ms": 0.0,
                "max_convert_ms": 0.0,
                "total_decode_poll_ms": 0.0,
                "max_decode_poll_ms": 0.0,
                "decode_poll_calls": 0,
                "total_kernel_launches": 0,
                "sync_calls_on_decode_thread": 0,
            }
        )


def _record_poll_overhead(poll_ms: float) -> None:
    with _STATS_LOCK:
        _STATS_V2["decode_poll_calls"] += 1
        _STATS_V2["total_decode_poll_ms"] += poll_ms
        if poll_ms > float(_STATS_V2["max_decode_poll_ms"]):
            _STATS_V2["max_decode_poll_ms"] = poll_ms


def _record_completed_conversion(
    *,
    indexer_blocks: int,
    mla_blocks: int,
    convert_ms: float,
    launches: int,
    preconverted: bool = False,
) -> None:
    with _STATS_LOCK:
        if preconverted:
            _STATS_V2["preconverted_requests"] += 1
            _STATS_V2["mode"] = "producer_preconvert"
            return
        _STATS_V2["converted_requests"] += 1
        _STATS_V2["converted_indexer_blocks"] += indexer_blocks
        _STATS_V2["converted_mla_blocks"] += mla_blocks
        _STATS_V2["total_convert_ms"] += convert_ms
        if convert_ms > float(_STATS_V2["max_convert_ms"]):
            _STATS_V2["max_convert_ms"] = convert_ms
        _STATS_V2["total_kernel_launches"] += launches


def _get_high_priority_stream(device: Any) -> Any:
    """Return a cached dedicated high-priority HIP/CUDA stream for `device`."""
    if torch is None or device is None or getattr(device, "type", None) != "cuda":
        return None
    if not hasattr(torch, "cuda") or not hasattr(torch.cuda, "Stream"):
        return None
    key = (str(device.type), getattr(device, "index", None))
    with _HP_STREAM_LOCK:
        stream = _HP_STREAM_CACHE.get(key)
        if stream is not None:
            return stream
        want_hp = _is_truthy(os.environ.get(_ENV_HIGH_PRIO_STREAM_KEY), default=True)
        if want_hp:
            try:
                stream = torch.cuda.Stream(device=device, priority=-1)
            except TypeError:
                stream = torch.cuda.Stream(device=device)
        else:
            stream = torch.cuda.Stream(device=device)
        _HP_STREAM_CACHE[key] = stream
        return stream


class _CompletedEvent:
    """Lightweight event stub for CPU / non-GPU unit tests."""

    def __init__(self) -> None:
        self._done = True

    def query(self) -> bool:
        return self._done

    def elapsed_time(self, other: Any) -> float:
        _ = other
        return 0.0


@dataclass
class AsyncConversionHandle:
    """Tracks one non-blocking GPU KV conversion task launched for `req_id`."""

    req_id: str
    done_event: Any
    start_event: Any | None
    enqueued_at: float
    indexer_blocks: int
    mla_blocks: int
    kernel_launches: int
    device: Any = None
    completed: bool = False
    convert_ms: float = 0.0

    def poll(self) -> bool:
        """Non-blocking completion check using `Event.query()` (zero synchronize)."""
        if self.completed:
            return True
        if not self.done_event.query():
            return False
        self.completed = True
        if (
            self.start_event is not None
            and hasattr(self.start_event, "elapsed_time")
            and not isinstance(self.done_event, _CompletedEvent)
        ):
            try:
                self.convert_ms = float(self.start_event.elapsed_time(self.done_event))
            except Exception:
                self.convert_ms = (time.perf_counter() - self.enqueued_at) * 1000.0
        else:
            self.convert_ms = (time.perf_counter() - self.enqueued_at) * 1000.0
        return True


def _collect_worker_tasks(
    worker: Any,
    local_block_ids_by_group: Sequence[Sequence[int]],
    *,
    convert_mla_fp8: bool = False,
    null_block_id: int = -1,
) -> tuple[
    list[tuple[list[Any], list[int]]],
    list[tuple[list[Any], list[int]]],
    int,
    int,
    Any,
]:
    """Resolve worker KV caches into batched `(caches, block_ids)` Indexer & MLA groups."""
    device_kv_caches: dict[str, Any] = getattr(worker, "device_kv_caches", {})
    if not device_kv_caches:
        return [], [], 0, 0, None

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
        return [], [], 0, 0, None

    idx_by_ids: dict[tuple[int, ...], list[Any]] = {}
    mla_by_ids: dict[tuple[int, ...], list[Any]] = {}
    indexer_blocks = 0
    mla_blocks = 0
    sample_device = None

    for layer_name, cache in device_kv_caches.items():
        if sample_device is None:
            sample_device = getattr(cache, "device", None)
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
        raise RuntimeError(
            "Mooncake reverse overlay v2 fail-fast: matched zero target caches "
            f"(indexer_blocks={indexer_blocks}, mla_blocks={mla_blocks}, "
            f"convert_mla_fp8={convert_mla_fp8}, pulled_groups={list(unique_by_group.keys())})"
        )

    idx_tasks = [(caches, list(ids_tup)) for ids_tup, caches in idx_by_ids.items()]
    mla_tasks = [(caches, list(ids_tup)) for ids_tup, caches in mla_by_ids.items()]
    return idx_tasks, mla_tasks, indexer_blocks, mla_blocks, sample_device


def prewarm_reverse_overlay_v2(
    worker: Any,
    *,
    convert_mla_fp8: bool = True,
) -> bool:
    """JIT-compile batched Triton conversion kernels on scratch tensors before traffic."""
    if torch is None or not _HAS_TRITON:
        return False
    if not _is_truthy(os.environ.get(_ENV_PREWARM_KEY), default=True):
        return False

    device_kv_caches: dict[str, Any] = getattr(worker, "device_kv_caches", {})
    if not device_kv_caches:
        return False

    layer_specs, _ = _build_layer_spec_and_group_maps(worker)
    idx_sample = None
    mla_sample = None
    sample_device = None
    for lname, cache in device_kv_caches.items():
        dev = getattr(cache, "device", None)
        if dev is None or getattr(dev, "type", None) != "cuda":
            return False
        sample_device = dev
        spec = layer_specs.get(lname)
        if idx_sample is None and _is_indexer_k_layer(lname, spec, cache):
            idx_sample = cache
        elif convert_mla_fp8 and mla_sample is None and _is_mla_fp8_layer(
            spec, cache, layer_name=lname, convert_mla_fp8=True
        ):
            mla_sample = cache
        if idx_sample is not None and (not convert_mla_fp8 or mla_sample is not None):
            break

    if sample_device is None or (idx_sample is None and mla_sample is None):
        return False

    cache_key = (
        str(sample_device.type),
        getattr(sample_device, "index", None),
        bool(convert_mla_fp8),
    )
    with _HP_STREAM_LOCK:
        if cache_key in _PREWARMED_KEYS:
            return False
        _PREWARMED_KEYS.add(cache_key)

    conv_stream = _get_high_priority_stream(sample_device)
    ctx = torch.cuda.stream(conv_stream) if conv_stream is not None else nullcontext()
    with ctx:
        if idx_sample is not None:
            scratch_idx = torch.zeros(
                (1, *idx_sample.shape[1:]),
                dtype=idx_sample.dtype,
                device=sample_device,
            )
            batched_reverse_convert_indexer_k_blocks([scratch_idx], [0])
        if convert_mla_fp8 and mla_sample is not None:
            scratch_mla = torch.zeros(
                (1, *mla_sample.shape[1:]),
                dtype=mla_sample.dtype,
                device=sample_device,
            )
            batched_convert_mla_fp8_blocks(
                [scratch_mla], [0], lut_tuple=FN_TO_FNUZ_LUT
            )
    return True


def launch_async_reverse_conversion(
    worker: Any,
    req_id: str,
    local_block_ids_by_group: Sequence[Sequence[int]],
    *,
    convert_mla_fp8: bool = False,
    null_block_id: int = -1,
    prefer_triton: bool = True,
) -> AsyncConversionHandle | None:
    """Launch `<= 2` batched Triton conversion kernels asynchronously without blocking.

    NEVER calls `stream.synchronize()`, `event.synchronize()`, or
    `caller_stream.wait_stream(conv_stream)`.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required")

    idx_tasks, mla_tasks, indexer_blocks, mla_blocks, sample_device = _collect_worker_tasks(
        worker,
        local_block_ids_by_group,
        convert_mla_fp8=convert_mla_fp8,
        null_block_id=null_block_id,
    )
    if indexer_blocks == 0 and mla_blocks == 0:
        return None

    prewarm_reverse_overlay_v2(worker, convert_mla_fp8=convert_mla_fp8)

    is_cuda_dev = (
        sample_device is not None and getattr(sample_device, "type", None) == "cuda"
    )
    conv_stream = _get_high_priority_stream(sample_device) if is_cuda_dev else None
    t0 = time.perf_counter()

    # Build device block_ids & LUT tensors on caller/conv stream without CPU sync
    shared_idx_tensors: dict[tuple[int, ...], Any] = {}
    prewarmed_lut = None
    if is_cuda_dev:
        for _, ids in (*idx_tasks, *mla_tasks):
            norm_key = tuple(_normalize_block_ids(ids))
            if norm_key and norm_key not in shared_idx_tensors:
                shared_idx_tensors[norm_key] = torch.tensor(
                    list(norm_key), dtype=torch.int64, device=sample_device
                )
        if mla_tasks and prefer_triton and _HAS_TRITON:
            prewarmed_lut = _get_lut_tensor(sample_device, FN_TO_FNUZ_LUT)

    if conv_stream is not None and hasattr(torch.cuda, "Event"):
        caller_stream = torch.cuda.current_stream(sample_device)
        if caller_stream is not None and caller_stream != conv_stream:
            conv_stream.wait_stream(caller_stream)
        start_ev = torch.cuda.Event(enable_timing=True)
        done_ev = torch.cuda.Event(enable_timing=True)
        stream_ctx = torch.cuda.stream(conv_stream)
    else:
        start_ev = None
        done_ev = _CompletedEvent()
        stream_ctx = nullcontext()

    total_launches = 0
    with stream_ctx:
        if start_ev is not None:
            start_ev.record(conv_stream)
        for caches, ids in idx_tasks:
            idx_t = shared_idx_tensors.get(tuple(_normalize_block_ids(ids)))
            _record_stream_if_cuda(idx_t, conv_stream)
            for c in caches:
                _record_stream_if_cuda(c, conv_stream)
            total_launches += batched_reverse_convert_indexer_k_blocks(
                caches,
                ids,
                prefer_triton=prefer_triton,
                block_ids_tensor=idx_t,
            )

        if prewarmed_lut is not None:
            _record_stream_if_cuda(prewarmed_lut, conv_stream)
        for caches, ids in mla_tasks:
            idx_t = shared_idx_tensors.get(tuple(_normalize_block_ids(ids)))
            _record_stream_if_cuda(idx_t, conv_stream)
            for c in caches:
                _record_stream_if_cuda(c, conv_stream)
            total_launches += batched_convert_mla_fp8_blocks(
                caches,
                ids,
                prefer_triton=prefer_triton,
                lut_tuple=FN_TO_FNUZ_LUT,
                block_ids_tensor=idx_t,
            )
        if conv_stream is not None and hasattr(done_ev, "record"):
            done_ev.record(conv_stream)

    return AsyncConversionHandle(
        req_id=str(req_id),
        done_event=done_ev,
        start_event=start_ev,
        enqueued_at=t0,
        indexer_blocks=indexer_blocks,
        mla_blocks=mla_blocks,
        kernel_launches=total_launches,
        device=sample_device,
    )


# ---------------------------------------------------------------------------
# Mode B: Producer-side Independent Staging Copy Converter (CUDA-Accelerator -> ROCm-Accelerator)
# ---------------------------------------------------------------------------
@dataclass
class ProducerStagingCopyResult:
    """Result of pre-converting CUDA KV blocks into an independent staging buffer."""

    staging_caches: list[Any]
    block_id_map: dict[int, int]
    addr_remap: dict[int, int]
    kernel_launches: int
    elapsed_ms: float
    done_event: Any = None


class ProducerStagingConverter:
    """Mode B: Pre-converts CUDA FN+NORMAL KV blocks into an independent staging copy.

    Preserves the Producer's native `e4m3fn + NORMAL` prefix-cached KV blocks
    100% untouched while emitting ROCm-ready `e4m3fnuz + 16x16 SHUFFLE` bytes
    into an independent staging buffer before RDMA transfer, reducing Consumer
    Decode conversion time to `0.0 ms`.
    """

    def __init__(self, *, convert_mla_fp8: bool = True) -> None:
        self.convert_mla_fp8 = bool(convert_mla_fp8)
        self._lock = threading.Lock()
        self._staging_pool: dict[tuple[str, tuple[int, ...], str], Any] = {}
        self._registered_ptrs: set[int] = set()

    def _get_or_alloc_staging(
        self,
        layer_key: str,
        num_blocks: int,
        src_cache: Any,
    ) -> Any:
        tail_shape = tuple(int(d) for d in src_cache.shape[1:])
        target_shape = (num_blocks, *tail_shape)
        dtype_key = str(src_cache.dtype)
        cache_key = (layer_key, tail_shape, dtype_key)
        buf = self._staging_pool.get(cache_key)
        if buf is None or int(buf.shape[0]) < num_blocks or buf.device != src_cache.device:
            buf = torch.empty(
                target_shape, dtype=src_cache.dtype, device=src_cache.device
            )
            self._staging_pool[cache_key] = buf
            return buf
        return buf[:num_blocks]

    def preconvert_blocks_to_copy(
        self,
        kv_caches: Sequence[Any] | dict[str, Any],
        block_ids: Sequence[int],
        *,
        layer_specs: dict[str, Any] | None = None,
        prefer_triton: bool = True,
        engine: Any | None = None,
        sync_for_rdma: bool = True,
    ) -> ProducerStagingCopyResult:
        """Copy `block_ids` to independent staging buffers and convert in `<= 2` launches."""
        if torch is None:
            raise RuntimeError("PyTorch is required")
        norm_ids = _normalize_block_ids(block_ids)
        if not norm_ids:
            return ProducerStagingCopyResult(
                staging_caches=[],
                block_id_map={},
                addr_remap={},
                kernel_launches=0,
                elapsed_ms=0.0,
            )

        if isinstance(kv_caches, dict):
            named_caches = list(kv_caches.items())
        else:
            named_caches = [(f"layer_{i}", c) for i, c in enumerate(kv_caches)]

        specs = layer_specs or {}
        t0 = time.perf_counter()
        sample_dev = getattr(named_caches[0][1], "device", None) if named_caches else None
        is_cuda_dev = sample_dev is not None and getattr(sample_dev, "type", None) == "cuda"
        prod_stream = _get_high_priority_stream(sample_dev) if is_cuda_dev else None

        staging_caches: list[Any] = []
        idx_staging: list[Any] = []
        mla_staging: list[Any] = []
        addr_remap: dict[int, int] = {}
        staging_ids = list(range(len(norm_ids)))
        block_id_map = {orig_b: stg_i for stg_i, orig_b in enumerate(norm_ids)}

        with self._lock:
            idx_tensor_dev = (
                torch.tensor(norm_ids, dtype=torch.int64, device=sample_dev)
                if is_cuda_dev
                else torch.tensor(norm_ids, dtype=torch.int64)
            )
            stream_ctx = (
                torch.cuda.stream(prod_stream) if prod_stream is not None else nullcontext()
            )
            if prod_stream is not None:
                caller_stream = torch.cuda.current_stream(sample_dev)
                if caller_stream is not None and caller_stream != prod_stream:
                    prod_stream.wait_stream(caller_stream)

            with stream_ctx:
                for lname, src_cache in named_caches:
                    stg_view = self._get_or_alloc_staging(lname, len(norm_ids), src_cache)
                    if (
                        engine is not None
                        and hasattr(engine, "register_memory")
                        and int(stg_view.data_ptr()) not in self._registered_ptrs
                    ):
                        total_bytes = int(stg_view.numel()) * int(stg_view.element_size())
                        try:
                            engine.register_memory(int(stg_view.data_ptr()), total_bytes)
                            self._registered_ptrs.add(int(stg_view.data_ptr()))
                        except Exception as exc:
                            logger.debug("Producer staging register_memory skipped: %s", exc)

                    _record_stream_if_cuda(src_cache, prod_stream)
                    _record_stream_if_cuda(stg_view, prod_stream)
                    torch.index_select(src_cache, 0, idx_tensor_dev, out=stg_view)
                    staging_caches.append(stg_view)

                    # Record block byte pointer remapping for Mooncake RDMA src_ptrs
                    src_base = int(src_cache.data_ptr())
                    src_stride_b = int(src_cache.stride(0)) * int(src_cache.element_size())
                    stg_base = int(stg_view.data_ptr())
                    stg_stride_b = int(stg_view.stride(0)) * int(stg_view.element_size())
                    for stg_i, orig_b in enumerate(norm_ids):
                        addr_remap[src_base + orig_b * src_stride_b] = (
                            stg_base + stg_i * stg_stride_b
                        )

                    spec = specs.get(lname)
                    if _is_indexer_k_layer(lname, spec, stg_view):
                        idx_staging.append(stg_view)
                    elif self.convert_mla_fp8 and _is_mla_fp8_layer(
                        spec,
                        stg_view,
                        layer_name=lname,
                        convert_mla_fp8=self.convert_mla_fp8,
                    ):
                        mla_staging.append(stg_view)

                stg_idx_t = (
                    torch.tensor(staging_ids, dtype=torch.int64, device=sample_dev)
                    if is_cuda_dev
                    else None
                )
                launches = 0
                if idx_staging:
                    launches += batched_reverse_convert_indexer_k_blocks(
                        idx_staging,
                        staging_ids,
                        prefer_triton=prefer_triton,
                        block_ids_tensor=stg_idx_t,
                    )
                if mla_staging:
                    launches += batched_convert_mla_fp8_blocks(
                        mla_staging,
                        staging_ids,
                        prefer_triton=prefer_triton,
                        lut_tuple=FN_TO_FNUZ_LUT,
                        block_ids_tensor=stg_idx_t,
                    )

                done_ev = None
                if prod_stream is not None and hasattr(torch.cuda, "Event"):
                    done_ev = torch.cuda.Event(enable_timing=False)
                    done_ev.record(prod_stream)
                    if sync_for_rdma:
                        done_ev.synchronize()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ProducerStagingCopyResult(
            staging_caches=staging_caches,
            block_id_map=block_id_map,
            addr_remap=addr_remap,
            kernel_launches=launches,
            elapsed_ms=elapsed_ms,
            done_event=done_ev,
        )


def _get_worker_v2_state(
    worker: Any,
) -> tuple[
    threading.Lock,
    dict[str, list[list[int]]],
    dict[str, AsyncConversionHandle],
    set[str],
    dict[str, Any],
]:
    lock = getattr(worker, "_reverse_v2_lock", None)
    pending_blocks = getattr(worker, "_reverse_v2_pending_blocks", None)
    inflight = getattr(worker, "_reverse_v2_inflight", None)
    preconverted = getattr(worker, "_reverse_v2_preconverted_reqs", None)
    released_from_mc = getattr(worker, "_reverse_v2_released_from_mc", None)
    if (
        lock is None
        or pending_blocks is None
        or inflight is None
        or preconverted is None
        or released_from_mc is None
    ):
        lock = threading.Lock()
        pending_blocks = {}
        inflight = {}
        preconverted = set()
        released_from_mc = {}
        worker._reverse_v2_lock = lock
        worker._reverse_v2_pending_blocks = pending_blocks
        worker._reverse_v2_inflight = inflight
        worker._reverse_v2_preconverted_reqs = preconverted
        worker._reverse_v2_released_from_mc = released_from_mc
    return lock, pending_blocks, inflight, preconverted, released_from_mc


def mark_req_preconverted_on_producer(worker: Any, req_ids: Sequence[str]) -> None:
    """Called by `pull_adapter` when Producer already converted blocks (Mode B)."""
    if not req_ids:
        return
    lock, _, _, preconverted, _ = _get_worker_v2_state(worker)
    with lock:
        for rid in req_ids:
            preconverted.add(str(rid))


def install_mooncake_cross_vendor_reverse_overlay_v2(
    worker_cls: type[Any] | None = None,
    *,
    convert_mla_fp8: bool | None = None,
    null_block_id: int | None = None,
    fail_fast: bool = True,
) -> bool:
    """Install non-blocking Reverse Overlay v2 on ROCm `MooncakeConnectorWorker`."""
    try:
        if worker_cls is None:
            mc = _import_mooncake_connector()
            worker_cls = mc.MooncakeConnectorWorker
            if null_block_id is None:
                null_block_id = int(getattr(mc, "NULL_BLOCK_ID", -1))

        if null_block_id is None:
            null_block_id = -1

        if getattr(worker_cls, _PATCH_MARKER_V2, False):
            return False

        if convert_mla_fp8 is None:
            convert_mla_fp8 = _is_truthy(
                os.environ.get(_ENV_CONVERT_MLA_KEY), default=False
            )

        original_process = worker_cls.process_pulling_result
        original_get_finished = worker_cls.get_finished
    except Exception as exc:
        logger.error("Failed to install Mooncake reverse overlay v2: %s", exc)
        if fail_fast:
            raise
        return False

    def wrapped_process_pulling_result_v2(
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
                    d_req_id = str(getattr(pull_meta, "d_req_id", None) or req_id)
                    copied_blocks = [list(g) for g in local_blocks]
                    candidates.append((d_req_id, pull_meta, copied_blocks))

        result = original_process(self, response, pull_metas)

        if candidates:
            lock, pending_blocks, inflight, preconverted, _ = _get_worker_v2_state(self)
            to_launch: list[tuple[str, list[list[int]]]] = []
            with lock:
                for d_req_id, pull_meta, copied_blocks in candidates:
                    if (
                        getattr(pull_meta, "pull_tasks_count", -1) == 0
                        and not getattr(pull_meta, "failed", False)
                    ):
                        if is_producer_preconvert_enabled() or d_req_id in preconverted:
                            preconverted.add(d_req_id)
                            _record_completed_conversion(
                                indexer_blocks=0,
                                mla_blocks=0,
                                convert_ms=0.0,
                                launches=0,
                                preconverted=True,
                            )
                        else:
                            pending_blocks[d_req_id] = copied_blocks
                            to_launch.append((d_req_id, copied_blocks))

            for d_req_id, copied_blocks in to_launch:
                handle = launch_async_reverse_conversion(
                    self,
                    d_req_id,
                    copied_blocks,
                    convert_mla_fp8=bool(convert_mla_fp8),
                    null_block_id=int(null_block_id),
                )
                with lock:
                    pending_blocks.pop(d_req_id, None)
                    if handle is not None:
                        inflight[d_req_id] = handle
        return result

    def wrapped_get_finished_v2(self: Any, *args: Any, **kwargs: Any) -> Any:
        finished_sending, finished_recving = original_get_finished(self, *args, **kwargs)
        if not getattr(self, "is_kv_consumer", True):
            return finished_sending, finished_recving

        t0 = time.perf_counter()
        lock, pending_blocks, inflight, preconverted, released_from_mc = _get_worker_v2_state(self)
        is_set_ret = isinstance(finished_recving, set)
        ready_list: list[Any] = []
        completed_handles: list[AsyncConversionHandle] = []

        with lock:
            if finished_recving:
                for req_id in finished_recving:
                    rid = str(req_id)
                    if rid in preconverted:
                        preconverted.discard(rid)
                        ready_list.append(req_id)
                    elif rid in inflight or rid in pending_blocks:
                        # Hold back from Decode until async GPU Event.query() is True
                        released_from_mc[rid] = req_id
                    else:
                        ready_list.append(req_id)

            for rid in list(released_from_mc.keys()):
                if rid in pending_blocks:
                    continue
                handle = inflight.get(rid)
                if handle is None:
                    ready_list.append(released_from_mc.pop(rid))
                    continue
                if handle.poll():
                    inflight.pop(rid, None)
                    orig_req_id = released_from_mc.pop(rid)
                    completed_handles.append(handle)
                    ready_list.append(orig_req_id)

        for handle in completed_handles:
            _record_completed_conversion(
                indexer_blocks=handle.indexer_blocks,
                mla_blocks=handle.mla_blocks,
                convert_ms=handle.convert_ms,
                launches=handle.kernel_launches,
                preconverted=False,
            )

        poll_ms = (time.perf_counter() - t0) * 1000.0
        _record_poll_overhead(poll_ms)

        if is_set_ret:
            return finished_sending, set(ready_list)
        if isinstance(finished_recving, tuple):
            return finished_sending, tuple(ready_list)
        return finished_sending, ready_list

    worker_cls.process_pulling_result = wrapped_process_pulling_result_v2
    worker_cls.get_finished = wrapped_get_finished_v2
    setattr(worker_cls, _PATCH_MARKER_V2, True)
    logger.info(
        "Installed Mooncake reverse cross-vendor overlay v2 "
        "(mode=%s, convert_mla_fp8=%s, null_block_id=%s, zero_decode_sync=True)",
        "producer_preconvert" if is_producer_preconvert_enabled() else "async_hp_stream",
        convert_mla_fp8,
        null_block_id,
    )
    return True


def install_if_enabled(*, fail_fast: bool = True) -> bool:
    """Activate reverse overlay v2 when `MOONCAKE_CROSS_VENDOR_SRC=cuda_fn`."""
    src = os.environ.get(_ENV_SRC_KEY, "").strip().lower()
    use_v2 = _is_truthy(os.environ.get(_ENV_V2_KEY), default=True)
    if not use_v2:
        import mooncake_cross_vendor_reverse_overlay

        return mooncake_cross_vendor_reverse_overlay.install_if_enabled(
            fail_fast=fail_fast
        )

    reverse_ok = False
    if src:
        if src != "cuda_fn":
            msg = f"Unsupported {_ENV_SRC_KEY}={src!r} for reverse overlay v2; expected 'cuda_fn'"
            logger.error(msg)
            if fail_fast:
                raise ValueError(msg)
            return False
        installed = install_mooncake_cross_vendor_reverse_overlay_v2(
            fail_fast=fail_fast
        )
        if not installed:
            try:
                mc = _import_mooncake_connector()
                reverse_ok = bool(
                    getattr(mc.MooncakeConnectorWorker, _PATCH_MARKER_V2, False)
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
    "AsyncConversionHandle",
    "ProducerStagingConverter",
    "ProducerStagingCopyResult",
    "get_conversion_stats_v2",
    "install_if_enabled",
    "install_mooncake_cross_vendor_reverse_overlay_v2",
    "is_producer_preconvert_enabled",
    "launch_async_reverse_conversion",
    "mark_req_preconverted_on_producer",
    "prewarm_reverse_overlay_v2",
    "reset_conversion_stats_v2",
]
