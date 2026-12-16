# SPDX-License-Identifier: Apache-2.0
"""Batched Async CUDA-Accelerator Consumer (D) MooncakeConnector post-RDMA-recv overlay (v2 + MultiConnector).

Upgrades Round 2 `mooncake_cross_vendor_overlay_v2.py` with full `MultiConnector`
(`MooncakeConnector` + `dfkv` / `LMCache`) compatibility for Phase B (`Exp-9`):
- Wraps BOTH `MooncakeConnectorWorker.get_finished` AND
  `MooncakeConnectorWorker.get_transfer_results` idempotently (via single-consume
  `pending.pop` per request ID) so `MultiConnector.get_finished()` ->
  `MultiConnector.get_transfer_results()` -> `MooncakeConnector.get_transfer_results()`
  never skips or double-converts blocks.
- Isolates RDMA-pulled blocks from L3-loaded blocks: `DfkvStoreConnector` / L3
  hits on CUDA-Accelerator (using an isolated CUDA `model_hash`) do not enter
  `MooncakeConnectorWorker.process_pulling_result`, so they are never falsely
  converted.
- Adds `verify_multiconnector_compatibility()` (checks child ordering so
  `MooncakeConnector` precedes L3 connectors on `kv_consumer`) and
  `check_deterministic_hash_env()` (`PYTHONHASHSEED=0` readiness).
- Preserves 100% of v2 guarantees: <= 2 batched Triton launches on dual async
  CUDA streams, fail-fast on bad `MOONCAKE_CROSS_VENDOR_SRC` / 656B
  `fp8_ds_mla` / zero matched target caches, zero-copy 4D `[N,1,64,D]`, and
  exact `79:22` block accounting.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from indexer_fnuz_to_fn_v2 import (
    INDEXER_ENTRY_BYTES,
    _normalize_block_ids,
    batched_convert_kv_groups_async,
)

_PATCH_MARKER = "_mooncake_cross_vendor_overlay_installed"
_PATCH_VERSION_MARKER = "_mooncake_cross_vendor_overlay_version"
_ENV_SRC_KEY = "MOONCAKE_CROSS_VENDOR_SRC"
_ENV_CONVERT_MLA_KEY = "MOONCAKE_CONVERT_MLA_FP8"
_ENV_ASYNC_STREAMS_KEY = "MOONCAKE_OVERLAY_ASYNC_STREAMS"
_ENV_STATS_FILE_KEY = "MOONCAKE_OVERLAY_STATS_FILE"
_ENV_STATS_DIR_KEY = "MOONCAKE_OVERLAY_STATS_DIR"
_ENV_LOG_EVERY_KEY = "MOONCAKE_OVERLAY_LOG_EVERY"
_ENV_LOG_INTERVAL_KEY = "MOONCAKE_OVERLAY_LOG_INTERVAL_S"
_ENV_REQUIRE_PYTHONHASHSEED0_KEY = "MOONCAKE_REQUIRE_PYTHONHASHSEED0"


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
    from prometheus_client import Counter as _PromCounter

    _PROM_INDEXER_BLOCKS = _PromCounter(
        "mooncake_cross_vendor_converted_indexer_blocks_total",
        "Total DSA Indexer KV blocks converted from ROCm FNUZ+SHUFFLE to CUDA FN+NORMAL",
    )
    _PROM_MLA_BLOCKS = _PromCounter(
        "mooncake_cross_vendor_converted_mla_blocks_total",
        "Total MLA FP8 KV blocks converted from ROCm FNUZ to CUDA FN",
    )
    _PROM_REQUESTS = _PromCounter(
        "mooncake_cross_vendor_converted_requests_total",
        "Total requests processed by the Mooncake cross-vendor overlay",
    )
    _PROM_CONVERT_MS = _PromCounter(
        "mooncake_cross_vendor_convert_duration_ms_total",
        "Cumulative GPU conversion duration in milliseconds",
    )
    _PROM_KERNEL_LAUNCHES = _PromCounter(
        "mooncake_cross_vendor_kernel_launches_total",
        "Cumulative batched Triton/kernel launches executed by the overlay",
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


def check_deterministic_hash_env(*, strict: bool | None = None) -> bool:
    """Verify `PYTHONHASHSEED=0` is set for deterministic cross-process hashing."""
    seed = os.environ.get("PYTHONHASHSEED", "").strip()
    ok = seed == "0"
    if strict is None:
        strict = os.environ.get(_ENV_REQUIRE_PYTHONHASHSEED0_KEY, "0").strip() in (
            "1",
            "true",
            "TRUE",
            "yes",
        )
    if not ok:
        msg = (
            f"PYTHONHASHSEED={seed!r} != '0'; deterministic prefix/connector hashing "
            "requires PYTHONHASHSEED=0 across all P and D ranks."
        )
        if strict:
            logger.error(msg)
            raise RuntimeError(msg)
        logger.warning(msg)
    return ok


def get_conversion_stats() -> dict[str, Any]:
    """Return a thread-safe snapshot of conversion counters."""
    with _STATS_LOCK:
        return {
            "pid": os.getpid(),
            "overlay_version": "v2_batched_async_multiconnector",
            "multiconnector_compat": True,
            "pythonhashseed": os.environ.get("PYTHONHASHSEED", ""),
            "pythonhashseed_ok": os.environ.get("PYTHONHASHSEED", "").strip() == "0",
            "converted_requests": int(_STATS["converted_requests"]),
            "converted_indexer_blocks": int(_STATS["converted_indexer_blocks"]),
            "converted_mla_blocks": int(_STATS["converted_mla_blocks"]),
            "total_convert_ms": round(float(_STATS["total_convert_ms"]), 3),
            "total_kernel_launches": int(_STATS["total_kernel_launches"]),
        }


def reset_conversion_stats() -> None:
    """Reset in-process conversion counters (primarily for unit tests)."""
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
            _ENV_STATS_DIR_KEY, "/tmp/mooncake_cross_vendor_overlay"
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
        logger.debug("Failed to write overlay stats file %s: %s", target, exc)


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
            "overlay_version": "v2_batched_async_multiconnector",
            "multiconnector_compat": True,
            "pythonhashseed": os.environ.get("PYTHONHASHSEED", ""),
            "pythonhashseed_ok": os.environ.get("PYTHONHASHSEED", "").strip() == "0",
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
            "Mooncake cross-vendor overlay v2 conversion%s: "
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
    """Identify DeepSeek-V3.2 / GLM-5.3 DSA Indexer K cache tensor."""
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
    """Identify quantized FP8 MLA latent KV cache (`fp8` / `fp8_e4m3`, not `fp8_ds_mla`)."""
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
    """Batch-convert newly RDMA-pulled blocks in-place on `MooncakeConnectorWorker`."""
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
            "Mooncake cross-vendor overlay v2 fail-fast: pulled blocks matched zero target caches "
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
    kernel_launches = batched_convert_kv_groups_async(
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
    lock = getattr(worker, "_cross_vendor_pending_lock", None)
    pending = getattr(worker, "_pending_cross_vendor_blocks", None)
    if lock is None or pending is None:
        lock = threading.Lock()
        pending = {}
        worker._cross_vendor_pending_lock = lock
        worker._pending_cross_vendor_blocks = pending
    return lock, pending


def _consume_pending_for_reqs(
    worker: Any,
    finished_recving: Iterable[Any] | None,
    *,
    convert_mla_fp8: bool,
    null_block_id: int,
) -> int:
    """Idempotently pop and convert any pending RDMA blocks for `finished_recving`."""
    if not finished_recving or not getattr(worker, "is_kv_consumer", True):
        return 0
    lock, pending = _get_worker_pending_state(worker)
    to_convert: list[list[list[int]]] = []
    with lock:
        for req_id in finished_recving:
            blocks = pending.pop(str(req_id), None)
            if blocks is not None:
                to_convert.append(blocks)
    for blocks in to_convert:
        convert_pulled_blocks_for_worker(
            worker,
            blocks,
            convert_mla_fp8=convert_mla_fp8,
            null_block_id=null_block_id,
        )
    return len(to_convert)


def install_mooncake_cross_vendor_overlay(
    worker_cls: type[Any] | None = None,
    *,
    convert_mla_fp8: bool | None = None,
    null_block_id: int | None = None,
    fail_fast: bool = True,
) -> bool:
    """Wrap `process_pulling_result` + `get_finished` + `get_transfer_results`."""
    try:
        if worker_cls is None:
            from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (
                mooncake_connector,
            )

            worker_cls = mooncake_connector.MooncakeConnectorWorker
            if null_block_id is None:
                null_block_id = int(getattr(mooncake_connector, "NULL_BLOCK_ID", -1))

        if null_block_id is None:
            null_block_id = -1

        if worker_cls.__dict__.get(_PATCH_MARKER, False):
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
        original_get_transfer_results = getattr(worker_cls, "get_transfer_results", None)
    except Exception as exc:
        logger.error("Failed to install Mooncake cross-vendor overlay v2: %s", exc)
        if fail_fast:
            raise
        return False

    patched_any = False

    if not getattr(original_process, "_overlay_wrapped", False):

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

        setattr(wrapped_process_pulling_result, "_overlay_wrapped", True)
        worker_cls.process_pulling_result = wrapped_process_pulling_result
        patched_any = True

    if not getattr(original_get_finished, "_overlay_wrapped", False):

        def wrapped_get_finished(self: Any, *args: Any, **kwargs: Any) -> Any:
            finished_sending, finished_recving = original_get_finished(self, *args, **kwargs)
            _consume_pending_for_reqs(
                self,
                finished_recving,
                convert_mla_fp8=bool(convert_mla_fp8),
                null_block_id=int(null_block_id),
            )
            return finished_sending, finished_recving

        setattr(wrapped_get_finished, "_overlay_wrapped", True)
        worker_cls.get_finished = wrapped_get_finished
        patched_any = True

    if callable(original_get_transfer_results) and not getattr(
        original_get_transfer_results, "_overlay_wrapped", False
    ):

        def wrapped_get_transfer_results(self: Any, *args: Any, **kwargs: Any) -> Any:
            results = original_get_transfer_results(self, *args, **kwargs)
            finished_recving = getattr(results, "finished_recving", None)
            if finished_recving is None and isinstance(results, dict):
                finished_recving = results.get("finished_recving")
            _consume_pending_for_reqs(
                self,
                finished_recving,
                convert_mla_fp8=bool(convert_mla_fp8),
                null_block_id=int(null_block_id),
            )
            return results

        setattr(wrapped_get_transfer_results, "_overlay_wrapped", True)
        worker_cls.get_transfer_results = wrapped_get_transfer_results
        patched_any = True

    setattr(worker_cls, _PATCH_MARKER, True)
    setattr(worker_cls, _PATCH_VERSION_MARKER, "v2_batched_async_multiconnector")
    if not patched_any:
        return False
    logger.info(
        "Installed Mooncake cross-vendor post-RDMA-recv overlay v2 (MultiConnector-ready) "
        "(convert_mla_fp8=%s, null_block_id=%s, has_get_transfer_results=%s)",
        convert_mla_fp8,
        null_block_id,
        callable(original_get_transfer_results),
    )
    return True


def verify_multiconnector_compatibility(
    connector: Any,
    *,
    is_kv_consumer: bool = True,
    fail_fast: bool = True,
) -> dict[str, Any]:
    """Validate that a `MultiConnector` (or single `MooncakeConnector`) has overlay hooks ready."""
    children = getattr(connector, "sub_connectors", None)
    if children is None:
        children = getattr(connector, "_connectors", None)
    if children is None:
        children = [connector]
    child_list = list(children)
    child_names = [type(c).__name__ for c in child_list]

    mooncake_indices = [
        i
        for i, c in enumerate(child_list)
        if "mooncake" in type(c).__name__.lower()
        or getattr(c, "connector_worker", None).__class__.__name__ == "MooncakeConnectorWorker"
    ]
    if not mooncake_indices:
        msg = f"No MooncakeConnector child found in {child_names}"
        if fail_fast:
            raise RuntimeError(msg)
        return {"ok": False, "error": msg, "children": child_names}

    mc_idx = mooncake_indices[0]
    mc = child_list[mc_idx]
    worker = getattr(mc, "connector_worker", None)
    worker_cls = type(worker) if worker is not None else None
    worker_patched = bool(worker_cls is not None and getattr(worker_cls, _PATCH_MARKER, False))

    if is_kv_consumer and len(child_list) > 1 and mc_idx != 0:
        msg = (
            "Consumer MultiConnector must list MooncakeConnector first before L3 connectors "
            f"(got {child_names}) so PD requests pull via RDMA rather than falling back to L3 first"
        )
        if fail_fast:
            raise ValueError(msg)
        return {
            "ok": False,
            "error": msg,
            "children": child_names,
            "worker_patched": worker_patched,
        }

    if not worker_patched:
        msg = (
            f"MooncakeConnectorWorker ({worker_cls}) is missing overlay patch marker {_PATCH_MARKER}"
        )
        if fail_fast:
            raise RuntimeError(msg)
        return {
            "ok": False,
            "error": msg,
            "children": child_names,
            "worker_patched": False,
        }

    return {
        "ok": True,
        "children": child_names,
        "mooncake_index": mc_idx,
        "worker_patched": worker_patched,
        "pythonhashseed_ok": check_deterministic_hash_env(strict=False),
    }


def install_on_connector(
    connector: Any,
    *,
    convert_mla_fp8: bool | None = None,
    null_block_id: int | None = None,
    is_kv_consumer: bool = True,
    fail_fast: bool = True,
) -> dict[str, Any]:
    """Install overlay on the Mooncake child inside a `MultiConnector` and verify."""
    children = getattr(connector, "sub_connectors", None)
    if children is None:
        children = getattr(connector, "_connectors", None)
    if children is None:
        children = [connector]
    for child in children:
        worker = getattr(child, "connector_worker", None)
        if worker is not None and (
            "mooncake" in type(child).__name__.lower()
            or "mooncake" in type(worker).__name__.lower()
        ):
            install_mooncake_cross_vendor_overlay(
                worker_cls=type(worker),
                convert_mla_fp8=convert_mla_fp8,
                null_block_id=null_block_id,
                fail_fast=fail_fast,
            )
    return verify_multiconnector_compatibility(
        connector, is_kv_consumer=is_kv_consumer, fail_fast=fail_fast
    )


def install_if_enabled(*, fail_fast: bool = True) -> bool:
    """Install overlay v2 automatically if `MOONCAKE_CROSS_VENDOR_SRC=rocm_fnuz`."""
    src = os.environ.get(_ENV_SRC_KEY, "").strip().lower()
    if not src:
        return False
    if src != "rocm_fnuz":
        msg = f"Unsupported {_ENV_SRC_KEY}={src!r}; expected 'rocm_fnuz'"
        logger.error(msg)
        if fail_fast:
            raise ValueError(msg)
        return False

    check_deterministic_hash_env(strict=None)
    installed = install_mooncake_cross_vendor_overlay(fail_fast=fail_fast)
    if not installed:
        try:
            from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (
                mooncake_connector,
            )

            return bool(getattr(mooncake_connector.MooncakeConnectorWorker, _PATCH_MARKER, False))
        except Exception:
            if fail_fast:
                raise
            return False
    return True


__all__ = [
    "check_deterministic_hash_env",
    "convert_pulled_blocks_for_worker",
    "get_conversion_stats",
    "install_if_enabled",
    "install_mooncake_cross_vendor_overlay",
    "install_on_connector",
    "reset_conversion_stats",
    "verify_multiconnector_compatibility",
]
