# SPDX-License-Identifier: Apache-2.0
"""Non-invasive cross-version & cross-vendor Mooncake compatibility shim.

Bridges:
  - Producer: `ffn-0` vLLM 0.32.0 (`mooncake-transfer-engine-cuda13==0.3.13.post1`)
  - Consumer: `attn-0/attn-1` vLLM 0.34.0 (`mooncake-transfer-engine-rocm==0.3.14`)

Why this shim is required for `1P [ffn-0] -> 16A [attn-0+attn-1 DP16xTP1] <-> 8F [ffn-1]`:
  1. TransferEngine 0.3.13.post1 `batch_transfer_sync_write` toward 0.3.14 fails
     inside C++ jsoncpp `SegmentDesc` deserialization with
     `RuntimeError: Type is not convertible to string`. Reversing the RDMA op
     via `mooncake_cross_vendor_pull_adapter` (`0.3.14` `batch_transfer_sync_read`
     from `0.3.13.post1`) succeeds cleanly.
  2. vLLM 0.34.0 adds `layout_id` / `LAYOUT_MISS` / `MooncakeLeaseHeartbeat`
     which vLLM 0.32.0 lacks:
     - Producer side (`0.32.0`) gracefully handles optional `MooncakeLeaseHeartbeat`
       frames if any arrive, and `msgspec` ignores `layout_id` on `MooncakeXferMetadata`.
     - Consumer side (`0.34.0`) keeps `include_layout=True` when talking to
       `0.32.0` peers (which do not echo `layout_id`) and runs
       `mooncake_cross_vendor_reverse_overlay` (`cuda_fn -> rocm_fnuz + 16x16 shuffle`).

Activation:
  Set `MOONCAKE_CROSS_VERSION_COMPAT=1` (and optionally `MOONCAKE_PULL_READ_MODE`,
  `MOONCAKE_CROSS_VENDOR_SRC=cuda_fn`, `MOONCAKE_CONVERT_MLA_FP8=1`).
"""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

_ENV_COMPAT_KEY = "MOONCAKE_CROSS_VERSION_COMPAT"
_ENV_PULL_MODE_KEY = "MOONCAKE_PULL_READ_MODE"
_ENV_CROSS_VENDOR_SRC_KEY = "MOONCAKE_CROSS_VENDOR_SRC"
_COMPAT_MARKER = "_mooncake_cross_version_compat_installed"
_HEARTBEAT_GUARD_MARKER = "_mooncake_cross_version_heartbeat_guard"

_TRUTHY = frozenset({"1", "true", "yes", "on"})


def _is_truthy(raw: str | None) -> bool:
    return bool(raw and raw.strip().lower() in _TRUTHY)


def _import_mooncake_connector() -> Any:
    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (
            mooncake_connector,
        )

        return mooncake_connector
    except ImportError:
        from vllm.distributed.kv_transfer.kv_connector.v1 import mooncake_connector

        return mooncake_connector


def is_lease_heartbeat_payload(raw: bytes) -> bool:
    """Return True if raw msgpack bytes represent a v0.34+ MooncakeLeaseHeartbeat."""
    try:
        import msgspec

        decoded = msgspec.msgpack.decode(raw)
    except Exception:
        return False
    return (
        isinstance(decoded, dict)
        and "lease_transfer_ids" in decoded
        and "req_blocks" not in decoded
    )


def install_heartbeat_compat_guard(
    worker_cls: type[Any] | None = None,
    *,
    mc_module: Any | None = None,
) -> bool:
    """Allow v0.32.0 producers without `_decode_heartbeat` to tolerate v0.34+ heartbeats."""
    if mc_module is None:
        mc_module = _import_mooncake_connector()
    if worker_cls is None:
        worker_cls = mc_module.MooncakeConnectorWorker
    if getattr(worker_cls, _HEARTBEAT_GUARD_MARKER, False):
        return False
    if hasattr(worker_cls, "_decode_heartbeat"):
        # v0.34+ already supports MooncakeLeaseHeartbeat natively.
        setattr(worker_cls, _HEARTBEAT_GUARD_MARKER, True)
        return False

    orig_send_kv = getattr(worker_cls, "send_kv_to_decode", None)
    orig_sender_listener = getattr(worker_cls, "_mooncake_sender_listener", None)
    MooncakeXferResponse = getattr(mc_module, "MooncakeXferResponse", None)
    MooncakeXferResponseStatus = getattr(mc_module, "MooncakeXferResponseStatus", None)
    if not callable(orig_sender_listener) or MooncakeXferResponse is None or MooncakeXferResponseStatus is None:
        setattr(worker_cls, _HEARTBEAT_GUARD_MARKER, True)
        return False

    # Wrap queue.put inside _mooncake_sender_listener if not already handled
    if not getattr(orig_sender_listener, "_compat_hb_wrapped", False):

        async def hb_safe_sender_listener(self: Any, ready_event: Any) -> Any:
            q = getattr(self, "sender_worker_queue", None)
            if q is not None and not getattr(q, "_compat_hb_queue_wrapped", False):
                orig_put = q.put

                async def compat_put(item: Any) -> Any:
                    if (
                        isinstance(item, tuple)
                        and len(item) == 2
                        and isinstance(item[1], (bytes, bytearray, memoryview))
                    ):
                        raw = bytes(item[1])
                        if is_lease_heartbeat_payload(raw):
                            logger.debug(
                                "Compat shim ignored v0.34+ MooncakeLeaseHeartbeat on v0.32 producer"
                            )
                            return None
                    return await orig_put(item)

                q.put = compat_put
                q._compat_hb_queue_wrapped = True
            return await orig_sender_listener(self, ready_event)

        setattr(hb_safe_sender_listener, "_compat_hb_wrapped", True)
        worker_cls._mooncake_sender_listener = hb_safe_sender_listener

    _ = orig_send_kv
    setattr(worker_cls, _HEARTBEAT_GUARD_MARKER, True)
    return True


def install_cross_version_compat(
    worker_cls: type[Any] | None = None,
    *,
    mc_module: Any | None = None,
    pull_mode: str | None = None,
    enable_reverse_overlay: bool | None = None,
    fail_fast: bool = True,
) -> bool:
    """Install Mooncake v0.32.0 <-> v0.34.0 protocol & cross-vendor shims idempotently."""
    try:
        if mc_module is None:
            mc_module = _import_mooncake_connector()
        if worker_cls is None:
            worker_cls = mc_module.MooncakeConnectorWorker
    except Exception as exc:
        logger.error("Failed to import MooncakeConnectorWorker for compat shim: %s", exc)
        if fail_fast:
            raise
        return False

    if getattr(worker_cls, _COMPAT_MARKER, False):
        return True

    changed = False

    # 1. Heartbeat guard on older v0.32 producers
    if install_heartbeat_compat_guard(worker_cls, mc_module=mc_module):
        changed = True

    # 2. Reverse-RDMA pull adapter (0.3.14 batch_transfer_sync_read from 0.3.13.post1)
    eff_pull_mode = (
        pull_mode
        if pull_mode is not None
        else os.environ.get(_ENV_PULL_MODE_KEY, "").strip()
    )
    if not eff_pull_mode and _is_truthy(os.environ.get(_ENV_COMPAT_KEY)):
        eff_pull_mode = "auto"

    if eff_pull_mode and eff_pull_mode.lower() not in ("0", "false", "no", "off"):
        import mooncake_cross_vendor_pull_adapter  # type: ignore[import-not-found]

        if mooncake_cross_vendor_pull_adapter.install_pull_read_adapter(
            worker_cls,
            mode=eff_pull_mode,
            mc_module=mc_module,
            fail_fast=fail_fast,
        ):
            changed = True

    # 3. Cross-vendor reverse FP8/shuffle overlay on ROCm consumer (v2 default, v1 fallback)
    src_env = os.environ.get(_ENV_CROSS_VENDOR_SRC_KEY, "").strip().lower()
    want_reverse = (
        enable_reverse_overlay
        if enable_reverse_overlay is not None
        else (src_env == "cuda_fn")
    )
    if want_reverse:
        use_v2 = os.environ.get("MOONCAKE_REVERSE_OVERLAY_V2", "1").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
            "",
        )
        if use_v2:
            import mooncake_cross_vendor_reverse_overlay_v2  # type: ignore[import-not-found]

            if mooncake_cross_vendor_reverse_overlay_v2.install_mooncake_cross_vendor_reverse_overlay_v2(
                worker_cls,
                fail_fast=fail_fast,
            ):
                changed = True
        else:
            import mooncake_cross_vendor_reverse_overlay  # type: ignore[import-not-found]

            if mooncake_cross_vendor_reverse_overlay.install_mooncake_cross_vendor_reverse_overlay(
                worker_cls,
                fail_fast=fail_fast,
            ):
                changed = True

    setattr(worker_cls, _COMPAT_MARKER, True)
    logger.info(
        "Installed Mooncake cross-version compat shim on %s (pull_mode=%r, reverse_overlay=%s, changed=%s)",
        worker_cls.__name__,
        eff_pull_mode,
        want_reverse,
        changed,
    )
    return True


def install_if_enabled(*, fail_fast: bool = True) -> bool:
    """Activate compat shim if MOONCAKE_CROSS_VERSION_COMPAT=1 or pull/reverse env vars are set."""
    compat_on = _is_truthy(os.environ.get(_ENV_COMPAT_KEY))
    pull_mode = os.environ.get(_ENV_PULL_MODE_KEY, "").strip()
    src_env = os.environ.get(_ENV_CROSS_VENDOR_SRC_KEY, "").strip().lower()

    if not compat_on and not (pull_mode and pull_mode.lower() not in ("0", "false", "no", "off")) and src_env != "cuda_fn":
        return False

    return install_cross_version_compat(
        pull_mode=pull_mode or ("auto" if compat_on else None),
        enable_reverse_overlay=(src_env == "cuda_fn"),
        fail_fast=fail_fast,
    )


__all__ = [
    "install_cross_version_compat",
    "install_heartbeat_compat_guard",
    "install_if_enabled",
    "is_lease_heartbeat_payload",
]
