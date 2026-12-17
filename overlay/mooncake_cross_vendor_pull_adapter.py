# SPDX-License-Identifier: Apache-2.0
"""Mooncake cross-version P-push -> D-pull adapter for Scheme B (ffn-0 -> attn-0/attn-1).

Background:
  - `ffn-0` (`vllm 0.32.0`) uses `mooncake-transfer-engine-cuda13==0.3.13.post1`.
  - `attn-0/attn-1` (`vllm 0.34.0`) uses `mooncake-transfer-engine-rocm==0.3.14`
    (with NIC path intern pool in SegmentDesc JSON).
  - Calling `0.3.13.post1` `batch_transfer_sync_write` toward `0.3.14` fails with
    `RuntimeError: Type is not convertible to string`.
  - Calling `0.3.14` `batch_transfer_sync_read` toward `0.3.13.post1` succeeds
    cleanly.

Protocol over the existing Mooncake ZMQ DEALER<->ROUTER side channel:
  1. D (`receive_kv_from_single_worker`) sends normal `MooncakeXferMetadata` to P.
  2. P (`send_kv_to_decode`) waits for `SendBlockMeta.ready` and computes
     `(src_ptrs, dst_ptrs, lengths)` via `_build_transfer_params`.
  3. Instead of calling `batch_transfer_sync_write`, P sends a `CONTINUE`
     `MooncakeXferResponse` carrying `err_msg="__PULL_XFER__:<json>"` (or
     `"__PULL_XFER_Z__:<b64-zlib-json>"`) with `p_session`, `ack_id`, and the
     address/length lists, then awaits an asyncio `Future` for `ack_id`.
  4. D intercepts `__PULL_XFER__:` / `__PULL_XFER_Z__:` BEFORE
     `process_pulling_result`, executes
     `self.engine.batch_transfer_sync_read(p_session, dst_ptrs, src_ptrs, lengths)`
     in a device-bound thread pool, sends `b"__PULL_ACK__:<json>"` back on the
     same DEALER socket, and continues waiting in its recv loop.
  5. P's `_mooncake_sender_loop` queue-put interceptor catches `b"__PULL_ACK__:"`
     without enqueueing it into `sender_worker_queue`, resolves `ack_fut`,
     releases `send_meta` (`sent += 1` / `finished_sending_reqs`), and sends the
     final `MooncakeXferResponse` (`ok_reqs` / `err_reqs` / `status=FINISH|CONTINUE`).
  6. D receives the final response and passes it to `process_pulling_result`,
     which triggers `mooncake_cross_vendor_reverse_overlay` seamlessly.
"""
from __future__ import annotations

import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
import threading
import time
import uuid
import zlib
from typing import Any

logger = logging.getLogger(__name__)

_ENV_PULL_MODE_KEY = "MOONCAKE_PULL_READ_MODE"
_PRODUCER_PATCH_MARKER = "_mooncake_pull_adapter_producer_installed"
_CONSUMER_PATCH_MARKER = "_mooncake_pull_adapter_consumer_installed"

_PULL_XFER_PREFIX = "__PULL_XFER__:"
_PULL_XFER_Z_PREFIX = "__PULL_XFER_Z__:"
_PULL_ACK_PREFIX = b"__PULL_ACK__:"
_JSON_COMPRESS_THRESHOLD = 32768

_STATS_LOCK = threading.Lock()
_PULL_ADAPTER_STATS: dict[str, Any] = {
    "producer_offers_sent": 0,
    "producer_acks_ok": 0,
    "producer_acks_failed": 0,
    "producer_ack_timeouts": 0,
    "consumer_reads_ok": 0,
    "consumer_reads_failed": 0,
    "consumer_total_bytes": 0,
    "consumer_total_ms": 0.0,
}


def get_pull_adapter_stats() -> dict[str, Any]:
    with _STATS_LOCK:
        return dict(_PULL_ADAPTER_STATS)


def reset_pull_adapter_stats() -> None:
    with _STATS_LOCK:
        for k, v in list(_PULL_ADAPTER_STATS.items()):
            _PULL_ADAPTER_STATS[k] = 0.0 if isinstance(v, float) else 0


def _inc_stat(key: str, delta: int | float = 1) -> None:
    with _STATS_LOCK:
        _PULL_ADAPTER_STATS[key] = _PULL_ADAPTER_STATS.get(key, 0) + delta


def encode_pull_xfer_payload(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, separators=(",", ":"))
    if len(raw) <= _JSON_COMPRESS_THRESHOLD:
        return _PULL_XFER_PREFIX + raw
    compressed = zlib.compress(raw.encode("utf-8"), level=1)
    return _PULL_XFER_Z_PREFIX + base64.b64encode(compressed).decode("ascii")


def decode_pull_xfer_payload(err_msg: str | None) -> dict[str, Any] | None:
    if not isinstance(err_msg, str):
        return None
    if err_msg.startswith(_PULL_XFER_PREFIX):
        return json.loads(err_msg[len(_PULL_XFER_PREFIX) :])
    if err_msg.startswith(_PULL_XFER_Z_PREFIX):
        raw_b64 = err_msg[len(_PULL_XFER_Z_PREFIX) :]
        raw = zlib.decompress(base64.b64decode(raw_b64)).decode("utf-8")
        return json.loads(raw)
    return None


def encode_pull_ack(ack_id: str, ret: int, err: str | None = None) -> bytes:
    body: dict[str, Any] = {"ack_id": ack_id, "ret": int(ret)}
    if err is not None:
        body["err"] = err
    return _PULL_ACK_PREFIX + json.dumps(body, separators=(",", ":")).encode("utf-8")


def decode_pull_ack(raw: bytes) -> dict[str, Any]:
    return json.loads(raw[len(_PULL_ACK_PREFIX) :].decode("utf-8"))


def _import_mooncake_connector() -> Any:
    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (
            mooncake_connector,
        )

        return mooncake_connector
    except ImportError:
        from vllm.distributed.kv_transfer.kv_connector.v1 import mooncake_connector

        return mooncake_connector


def _get_ack_futures_map(worker: Any) -> dict[str, asyncio.Future[dict[str, Any]]]:
    futs = getattr(worker, "_pull_ack_futures", None)
    if futs is None:
        futs = {}
        worker._pull_ack_futures = futs
    return futs


def _handle_pull_ack_message(worker: Any, raw_msg: bytes) -> None:
    try:
        ack_payload = decode_pull_ack(raw_msg)
        ack_id = str(ack_payload["ack_id"])
    except Exception as exc:
        logger.error("Failed to decode Mooncake __PULL_ACK__ message: %s", exc)
        return
    futs = _get_ack_futures_map(worker)
    fut = futs.pop(ack_id, None)
    if fut is not None and not fut.done():
        fut.set_result(ack_payload)


def _get_or_create_pull_read_executor(
    worker: Any, current_platform: Any
) -> ThreadPoolExecutor:
    executor = getattr(worker, "_pull_read_executor", None)
    if executor is not None:
        return executor

    device_id = getattr(worker, "device_id", None)

    def _bind_device() -> None:
        if current_platform is not None and device_id is not None:
            current_platform.set_device(device_id)

    max_workers = max(4, int(getattr(worker, "num_sender_workers", 4)))
    executor = ThreadPoolExecutor(
        max_workers=max_workers,
        thread_name_prefix="vllm-mooncake-pull-read",
        initializer=_bind_device,
    )
    worker._pull_read_executor = executor
    return executor


def _execute_pull_read_sync(
    worker: Any,
    p_session: str,
    dst_ptrs: list[int],
    src_ptrs: list[int],
    lengths: list[int],
) -> int:
    start_time = time.perf_counter()
    ret_value = worker.engine.batch_transfer_sync_read(
        p_session, dst_ptrs, src_ptrs, lengths
    )
    duration = time.perf_counter() - start_time
    total_bytes = sum(lengths)
    xfer_stats = getattr(worker, "xfer_stats", None)
    if ret_value == 0:
        _inc_stat("consumer_reads_ok", 1)
        _inc_stat("consumer_total_bytes", total_bytes)
        _inc_stat("consumer_total_ms", duration * 1000.0)
        if xfer_stats is not None and hasattr(xfer_stats, "record_transfer"):
            xfer_stats.record_transfer(
                duration_s=duration,
                total_bytes=total_bytes,
                num_descs=len(dst_ptrs),
            )
    else:
        _inc_stat("consumer_reads_failed", 1)
        if xfer_stats is not None and hasattr(xfer_stats, "record_failed_transfer"):
            xfer_stats.record_failed_transfer()
        logger.warning(
            "Pull read from %s failed (ret=%s) after %.4fs (%d descriptors, %d bytes)",
            p_session,
            ret_value,
            duration,
            len(dst_ptrs),
            total_bytes,
        )
    return int(ret_value)


def install_producer_pull_mode(
    worker_cls: type[Any] | None = None,
    *,
    mc_module: Any | None = None,
    fail_fast: bool = True,
) -> bool:
    """Patch producer (`ffn-0`) to advertise `(src_ptrs, dst_ptrs, lengths)` and await D ACK."""
    try:
        if mc_module is None:
            mc_module = _import_mooncake_connector()
        if worker_cls is None:
            worker_cls = mc_module.MooncakeConnectorWorker
        if worker_cls.__dict__.get(_PRODUCER_PATCH_MARKER, False):
            return False

        sender_listener_attr = (
            "_mooncake_sender_listener"
            if callable(getattr(worker_cls, "_mooncake_sender_listener", None))
            else "_mooncake_sender_loop"
        )
        orig_sender_loop = getattr(worker_cls, sender_listener_attr, None)
        orig_send_kv_to_decode = getattr(worker_cls, "send_kv_to_decode", None)
        if not callable(orig_sender_loop) or not callable(orig_send_kv_to_decode):
            raise RuntimeError(
                f"{worker_cls.__name__} missing _mooncake_sender_listener/_mooncake_sender_loop or send_kv_to_decode"
            )

        SendBlockMeta = mc_module.SendBlockMeta
        MooncakeXferResponse = mc_module.MooncakeXferResponse
        MooncakeXferResponseStatus = mc_module.MooncakeXferResponseStatus
        envs = mc_module.envs
        pp_mismatch_fn = getattr(mc_module, "_pp_mismatch_hides_packed_layers", None)
        validate_asym_fn = getattr(mc_module, "_validate_asymmetric_region_lengths", None)
    except Exception as exc:
        logger.error("Failed to install Mooncake producer pull-mode adapter: %s", exc)
        if fail_fast:
            raise
        return False

    if not getattr(orig_sender_loop, "_pull_adapter_wrapped", False):

        async def wrapped_mooncake_sender_listener(
            self: Any, ready_event: Any
        ) -> Any:
            queue = getattr(self, "sender_worker_queue", None)
            if queue is not None and not getattr(queue, "_pull_ack_wrapped", False):
                orig_put = queue.put

                async def intercepting_put(item: Any) -> Any:
                    if (
                        isinstance(item, tuple)
                        and len(item) == 2
                        and isinstance(item[1], (bytes, bytearray, memoryview))
                    ):
                        raw = bytes(item[1])
                        if raw.startswith(_PULL_ACK_PREFIX):
                            _handle_pull_ack_message(self, raw)
                            return None
                    return await orig_put(item)

                queue.put = intercepting_put
                queue._pull_ack_wrapped = True
            return await orig_sender_loop(self, ready_event)

        setattr(wrapped_mooncake_sender_listener, "_pull_adapter_wrapped", True)
        setattr(worker_cls, sender_listener_attr, wrapped_mooncake_sender_listener)

    if not getattr(orig_send_kv_to_decode, "_pull_adapter_wrapped", False):

        async def pull_send_kv_to_decode(
            self: Any,
            identity: bytes,
            sock: Any,
            meta: Any,
        ) -> None:
            pending_reqs: dict[Any, Any] = {}
            remote_tp_ranks = self.transfer_topo.handshake_target_ranks(
                meta.remote_tp_size
            )
            if meta.remote_tp_rank not in remote_tp_ranks:
                msg = (
                    "This D tp_rank "
                    f"{meta.remote_tp_rank} is not paired with P tp_rank "
                    f"{self.tp_rank}; expected one of {remote_tp_ranks}."
                )
                logger.error(msg)
                response = MooncakeXferResponse(
                    status=MooncakeXferResponseStatus.ERROR,
                    err_msg=msg,
                )
                await sock.send_multipart((identity, self._encoder.encode(response)))
                return

            if callable(pp_mismatch_fn) and pp_mismatch_fn(
                self.pp_size,
                meta.remote_pp_size,
                local_has_opaque_row=bool(getattr(self, "opaque_packed_storages", ())),
                remote_row_offsets=getattr(meta, "registered_row_offsets", ()),
                remote_kv_block_lens=getattr(meta, "kv_block_lens", ()),
                remote_block_lens=getattr(meta, "block_lens", ()),
            ):
                msg = (
                    "Mooncake non-page-contiguous packed regions keep only the "
                    "first layer name, so they cannot be aligned across PP sizes "
                    f"{self.pp_size} and {meta.remote_pp_size}."
                )
                logger.error(msg)
                response = MooncakeXferResponse(
                    status=MooncakeXferResponseStatus.ERROR,
                    err_msg=msg,
                )
                await sock.send_multipart((identity, self._encoder.encode(response)))
                return

            local_regions, remote_regions, prep_err = self._prepare_transfer_regions(
                meta
            )
            if prep_err is not None:
                response = MooncakeXferResponse(
                    status=MooncakeXferResponseStatus.ERROR,
                    err_msg=prep_err,
                )
                await sock.send_multipart((identity, self._encoder.encode(response)))
                return

            if callable(validate_asym_fn):
                kv_cfg = getattr(self, "kv_cache_config", None)
                has_mamba = bool(getattr(kv_cfg, "has_mamba_layers", False))
                validation_err = validate_asym_fn(
                    local_regions=local_regions,
                    remote_regions=remote_regions,
                    local_tp_size=self.tp_size,
                    remote_tp_size=meta.remote_tp_size,
                    producer_cache_replicated=self._producer_cache_is_replicated(),
                    total_num_kv_heads=(
                        None
                        if getattr(self, "use_mla", False) or has_mamba
                        else self.transfer_topo.total_num_kv_heads
                    ),
                )
                if validation_err is not None:
                    response = MooncakeXferResponse(
                        status=MooncakeXferResponseStatus.ERROR,
                        err_msg=validation_err,
                    )
                    await sock.send_multipart(
                        (identity, self._encoder.encode(response))
                    )
                    return

            for d_req_id, (transfer_id, _) in meta.req_blocks.items():
                if transfer_id not in self.reqs_need_send:
                    self.reqs_need_send[transfer_id] = SendBlockMeta(
                        p_req_id="",
                        transfer_id=transfer_id,
                        local_block_ids=[],
                        ready=asyncio.Event(),
                    )
                pending_reqs[d_req_id] = self.reqs_need_send[transfer_id]

            async def wait_and_ret(d_req_id: Any, send_meta: Any) -> tuple[Any, Any]:
                await send_meta.ready.wait()
                return d_req_id, send_meta

            wait_tasks = [
                asyncio.create_task(wait_and_ret(d_req_id, send_meta))
                for d_req_id, send_meta in pending_reqs.items()
            ]
            abort_timeout = float(
                getattr(envs, "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", 120)
            )
            rpc_port = getattr(self, "rpc_port", None)
            if not rpc_port and hasattr(self, "engine"):
                rpc_port = self.engine.get_rpc_port()
            p_session = f"{self.hostname}:{rpc_port}"
            futures_map = _get_ack_futures_map(self)

            while wait_tasks:
                done, pending = await asyncio.wait(
                    wait_tasks,
                    timeout=abort_timeout,
                    return_when=asyncio.FIRST_COMPLETED,
                )

                if not done:
                    for task in wait_tasks:
                        task.cancel()
                    logger.warning(
                        "Timeout waiting for P side ready: %s", list(pending_reqs)
                    )
                    response = MooncakeXferResponse(
                        status=MooncakeXferResponseStatus.FINISH,
                        err_reqs=list(pending_reqs),
                        err_msg="Timeout waiting for P side ready.",
                    )
                    await sock.send_multipart(
                        (identity, self._encoder.encode(response))
                    )
                    break

                wait_tasks = list(pending)
                response_status = (
                    MooncakeXferResponseStatus.CONTINUE
                    if wait_tasks
                    else MooncakeXferResponseStatus.FINISH
                )
                ready_reqs: list[tuple[Any, Any]] = []
                for task in done:
                    d_req_id, send_meta = task.result()
                    del pending_reqs[d_req_id]
                    if send_meta.transfer_id in self.reqs_need_send:
                        send_meta.sending += 1
                        if not send_meta.need_send:
                            self.resolve_need_send(
                                send_meta, remote_tp_ranks, meta.remote_pp_size
                            )
                        ready_reqs.append((d_req_id, send_meta))
                    else:
                        logger.warning(
                            "Request %s expired before sending on P side.", d_req_id
                        )

                (
                    src_ptrs,
                    dst_ptrs,
                    lengths,
                    err_reqs,
                    err_msg,
                ) = await self._build_transfer_params(
                    ready_reqs,
                    meta,
                    local_regions,
                    remote_regions,
                )
                err_req_set = set(err_reqs)
                ok_ready_reqs = [
                    (d_req_id, send_meta)
                    for d_req_id, send_meta in ready_reqs
                    if d_req_id not in err_req_set
                ]

                if src_ptrs and ok_ready_reqs:
                    preconverted_to_rocm = False
                    if os.environ.get("MOONCAKE_REVERSE_CONVERT_ON_PRODUCER", "0").strip().lower() in (
                        "1",
                        "true",
                        "yes",
                        "on",
                    ) and getattr(self, "device_kv_caches", None):
                        try:
                            import mooncake_cross_vendor_reverse_overlay_v2 as _rev_v2

                            converter = getattr(self, "_producer_staging_converter", None)
                            if converter is None:
                                conv_mla = os.environ.get("MOONCAKE_CONVERT_MLA_FP8", "1").strip().lower() in (
                                    "1",
                                    "true",
                                    "yes",
                                    "on",
                                )
                                converter = _rev_v2.ProducerStagingConverter(
                                    convert_mla_fp8=conv_mla
                                )
                                self._producer_staging_converter = converter

                            block_ids_all: list[int] = []
                            for _, smeta in ok_ready_reqs:
                                for grp in getattr(smeta, "local_block_ids", ()) or ():
                                    block_ids_all.extend(int(b) for b in grp if int(b) >= 0)
                            if block_ids_all:
                                stg_res = converter.preconvert_blocks_to_copy(
                                    self.device_kv_caches,
                                    block_ids_all,
                                    layer_specs=getattr(self, "_layer_specs", None),
                                    engine=getattr(self, "engine", None),
                                    sync_for_rdma=True,
                                )
                                remapped = [
                                    stg_res.addr_remap.get(int(p), int(p))
                                    for p in src_ptrs
                                ]
                                if all(int(p) in stg_res.addr_remap for p in src_ptrs):
                                    src_ptrs = remapped
                                    preconverted_to_rocm = True
                        except Exception as pre_exc:
                            logger.warning(
                                "Producer pre-conversion skipped, falling back to Consumer convert: %s",
                                pre_exc,
                            )

                    ack_id = uuid.uuid4().hex
                    loop = getattr(self, "sender_loop", None) or asyncio.get_running_loop()
                    ack_fut = loop.create_future()
                    futures_map[ack_id] = ack_fut

                    xfer_payload_str = encode_pull_xfer_payload(
                        {
                            "ack_id": ack_id,
                            "p_session": p_session,
                            "src_ptrs": src_ptrs,
                            "dst_ptrs": dst_ptrs,
                            "lengths": lengths,
                            "preconverted_to_rocm": preconverted_to_rocm,
                            "d_req_ids": [str(r) for r, _ in ok_ready_reqs],
                        }
                    )
                    offer_resp = MooncakeXferResponse(
                        status=MooncakeXferResponseStatus.CONTINUE,
                        ok_reqs=None,
                        err_reqs=None,
                        err_msg=xfer_payload_str,
                    )
                    t_start = time.perf_counter()
                    _inc_stat("producer_offers_sent", 1)
                    try:
                        await sock.send_multipart(
                            (identity, self._encoder.encode(offer_resp))
                        )
                        ack_payload = await asyncio.wait_for(
                            ack_fut, timeout=abort_timeout + 30.0
                        )
                        ret_value = int(ack_payload.get("ret", -1))
                    except asyncio.TimeoutError:
                        _inc_stat("producer_ack_timeouts", 1)
                        ret_value = -110
                        ack_payload = {"err": "Mooncake pull ACK timeout"}
                    except Exception as exc:
                        _inc_stat("producer_acks_failed", 1)
                        ret_value = -1
                        ack_payload = {"err": str(exc)}
                    finally:
                        futures_map.pop(ack_id, None)

                    duration = time.perf_counter() - t_start
                    xfer_stats = getattr(self, "xfer_stats", None)
                    if ret_value == 0:
                        _inc_stat("producer_acks_ok", 1)
                        if xfer_stats is not None and hasattr(
                            xfer_stats, "record_transfer"
                        ):
                            xfer_stats.record_transfer(
                                duration_s=duration,
                                total_bytes=sum(lengths),
                                num_descs=len(src_ptrs),
                            )
                    else:
                        _inc_stat("producer_acks_failed", 1)
                        if xfer_stats is not None and hasattr(
                            xfer_stats, "record_failed_transfer"
                        ):
                            xfer_stats.record_failed_transfer()
                        extra_err = ack_payload.get("err")
                        pull_err_msg = (
                            f"Mooncake pull read returned {ret_value}"
                            + (f" ({extra_err})" if extra_err else "")
                        )
                        err_msg = (
                            pull_err_msg
                            if err_msg is None
                            else f"{err_msg}; {pull_err_msg}"
                        )
                        err_reqs = list(err_reqs)
                        for d_req_id, _ in ok_ready_reqs:
                            err_reqs.append(d_req_id)
                            err_req_set.add(d_req_id)
                        ok_ready_reqs = []

                for d_req_id, send_meta in ready_reqs:
                    send_meta.sending -= 1
                    if d_req_id in err_req_set:
                        continue
                    send_meta.sent += 1
                    if (
                        send_meta.sent == send_meta.need_send
                        and self.reqs_need_send.pop(send_meta.transfer_id, None)
                        is not None
                    ):
                        self.finished_sending_reqs.add(send_meta.p_req_id)

                response = MooncakeXferResponse(
                    status=response_status,
                    ok_reqs=[d_req_id for d_req_id, _ in ok_ready_reqs] or None,
                    err_reqs=err_reqs or None,
                    err_msg=err_msg,
                )
                await sock.send_multipart((identity, self._encoder.encode(response)))

        setattr(pull_send_kv_to_decode, "_pull_adapter_wrapped", True)
        worker_cls.send_kv_to_decode = pull_send_kv_to_decode

    setattr(worker_cls, _PRODUCER_PATCH_MARKER, True)
    logger.info("Installed Mooncake pull-mode producer adapter on %s", worker_cls.__name__)
    return True


def install_consumer_pull_mode(
    worker_cls: type[Any] | None = None,
    *,
    mc_module: Any | None = None,
    fail_fast: bool = True,
) -> bool:
    """Patch consumer (`attn-0/attn-1`) to intercept `__PULL_XFER__:` and run `batch_transfer_sync_read`."""
    try:
        if mc_module is None:
            mc_module = _import_mooncake_connector()
        if worker_cls is None:
            worker_cls = mc_module.MooncakeConnectorWorker
        if worker_cls.__dict__.get(_CONSUMER_PATCH_MARKER, False):
            return False

        orig_recv = getattr(worker_cls, "receive_kv_from_single_worker", None)
        if not callable(orig_recv):
            raise RuntimeError(
                f"{worker_cls.__name__} missing receive_kv_from_single_worker"
            )

        MooncakeXferResponseStatus = mc_module.MooncakeXferResponseStatus
        make_zmq_socket = mc_module.make_zmq_socket
        zmq = mc_module.zmq
        envs = mc_module.envs
        current_platform = getattr(mc_module, "current_platform", None)
    except Exception as exc:
        logger.error("Failed to install Mooncake consumer pull-mode adapter: %s", exc)
        if fail_fast:
            raise
        return False

    if not getattr(orig_recv, "_pull_adapter_wrapped", False):
        layout_miss_status = getattr(MooncakeXferResponseStatus, "LAYOUT_MISS", None)

        async def pull_receive_kv_from_single_worker(
            self: Any,
            worker_addr: str,
            pull_metas: dict[Any, Any],
        ) -> None:
            pull_metas = pull_metas.copy()
            req_ids = set(pull_metas)
            kv_layout_id = getattr(self, "_kv_layout_id", 0)
            acked_peers = getattr(self, "_acked_layout_peers", None)
            include_layout = (
                not kv_layout_id
                or acked_peers is None
                or worker_addr not in acked_peers
            )
            abort_timeout = int(
                getattr(envs, "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", 120)
            )

            while True:
                if kv_layout_id:
                    metadata = self._build_pull_metadata(
                        pull_metas, include_layout=include_layout
                    )
                else:
                    try:
                        metadata = self._build_pull_metadata(
                            pull_metas, include_layout=include_layout
                        )
                    except TypeError:
                        metadata = self._build_pull_metadata(pull_metas)
                encoded_data = self._encoder.encode(metadata)
                try:
                    with make_zmq_socket(
                        self.async_zmq_ctx,
                        worker_addr,
                        zmq.DEALER,
                        bind=False,
                        linger=0,
                    ) as sock:
                        sock.setsockopt(
                            zmq.RCVTIMEO,
                            (abort_timeout + 60) * 1000,
                        )
                        await sock.send(encoded_data)
                        while True:
                            ret_msg = await sock.recv()
                            response = self._xfer_resp_decoder.decode(ret_msg)
                            status = response.status
                            if (
                                layout_miss_status is not None
                                and status == layout_miss_status
                            ):
                                if acked_peers is not None:
                                    acked_peers.discard(worker_addr)
                                if not include_layout:
                                    logger.info(
                                        "Mooncake prefill %s lost the KV layout; resending it.",
                                        worker_addr,
                                    )
                                    include_layout = True
                                    break
                            if status == MooncakeXferResponseStatus.ERROR or (
                                layout_miss_status is not None
                                and status == layout_miss_status
                            ):
                                self._handle_failed_recv(
                                    pull_metas,
                                    req_ids,
                                    response.err_msg or "transfer error",
                                )
                                return

                            resp_layout_id = getattr(response, "layout_id", 0)
                            if (
                                kv_layout_id
                                and acked_peers is not None
                                and resp_layout_id == kv_layout_id
                            ):
                                acked_peers.add(worker_addr)

                            xfer_payload = decode_pull_xfer_payload(
                                getattr(response, "err_msg", None)
                            )
                            if xfer_payload is not None:
                                ack_id = str(xfer_payload["ack_id"])
                                p_session = str(xfer_payload["p_session"])
                                src_ptrs = xfer_payload["src_ptrs"]
                                dst_ptrs = xfer_payload["dst_ptrs"]
                                lengths = xfer_payload["lengths"]
                                if xfer_payload.get("preconverted_to_rocm"):
                                    try:
                                        import mooncake_cross_vendor_reverse_overlay_v2 as _rev_v2

                                        d_rids = xfer_payload.get("d_req_ids") or [
                                            str(getattr(pm, "d_req_id", None) or rid)
                                            for rid, pm in pull_metas.items()
                                        ]
                                        _rev_v2.mark_req_preconverted_on_producer(
                                            self, list(d_rids)
                                        )
                                    except Exception:
                                        pass
                                loop = (
                                    getattr(self, "receiver_loop", None)
                                    or asyncio.get_running_loop()
                                )
                                executor = _get_or_create_pull_read_executor(
                                    self, current_platform
                                )
                                try:
                                    ret_val = await loop.run_in_executor(
                                        executor,
                                        _execute_pull_read_sync,
                                        self,
                                        p_session,
                                        dst_ptrs,
                                        src_ptrs,
                                        lengths,
                                    )
                                    ack_bytes = encode_pull_ack(ack_id, ret_val)
                                except Exception as read_exc:
                                    _inc_stat("consumer_reads_failed", 1)
                                    logger.error(
                                        "Mooncake pull read exception from %s: %s",
                                        p_session,
                                        read_exc,
                                    )
                                    ack_bytes = encode_pull_ack(
                                        ack_id, -1, str(read_exc)
                                    )
                                await sock.send(ack_bytes)
                                continue

                            self.process_pulling_result(response, pull_metas)
                            if status == MooncakeXferResponseStatus.FINISH:
                                self._handle_failed_recv(
                                    pull_metas,
                                    list(pull_metas),
                                    "peer finished without reporting a transfer result",
                                )
                                return
                except zmq.ContextTerminated:
                    logger.debug(
                        "ZMQ context terminated, exiting Mooncake receiver thread."
                    )
                    return
                except Exception as exc:
                    self._handle_failed_recv(
                        pull_metas, req_ids, f"transfer failed: {exc}"
                    )
                    return

        setattr(pull_receive_kv_from_single_worker, "_pull_adapter_wrapped", True)
        worker_cls.receive_kv_from_single_worker = pull_receive_kv_from_single_worker

    setattr(worker_cls, _CONSUMER_PATCH_MARKER, True)
    logger.info("Installed Mooncake pull-mode consumer adapter on %s", worker_cls.__name__)
    return True


def install_pull_read_adapter(
    worker_cls: type[Any] | None = None,
    *,
    mode: str = "auto",
    mc_module: Any | None = None,
    fail_fast: bool = True,
) -> bool:
    norm = mode.strip().lower()
    if norm in ("", "0", "false", "no", "off"):
        return False
    if norm in ("1", "true", "yes", "auto", "both"):
        p_ok = install_producer_pull_mode(
            worker_cls, mc_module=mc_module, fail_fast=fail_fast
        )
        c_ok = install_consumer_pull_mode(
            worker_cls, mc_module=mc_module, fail_fast=fail_fast
        )
        return p_ok or c_ok
    if norm == "producer":
        return install_producer_pull_mode(
            worker_cls, mc_module=mc_module, fail_fast=fail_fast
        )
    if norm == "consumer":
        return install_consumer_pull_mode(
            worker_cls, mc_module=mc_module, fail_fast=fail_fast
        )
    raise ValueError(f"Unsupported {_ENV_PULL_MODE_KEY}={mode!r}")


def install_if_enabled(*, fail_fast: bool = True) -> bool:
    mode = os.environ.get(_ENV_PULL_MODE_KEY, "").strip()
    if not mode or mode.lower() in ("0", "false", "no", "off"):
        return False
    installed = install_pull_read_adapter(mode=mode, fail_fast=fail_fast)
    if not installed:
        try:
            mc_module = _import_mooncake_connector()
            wcls = mc_module.MooncakeConnectorWorker
            return bool(
                wcls.__dict__.get(_PRODUCER_PATCH_MARKER, False)
                or wcls.__dict__.get(_CONSUMER_PATCH_MARKER, False)
            )
        except Exception:
            if fail_fast:
                raise
            return False
    return True


__all__ = [
    "decode_pull_ack",
    "decode_pull_xfer_payload",
    "encode_pull_ack",
    "encode_pull_xfer_payload",
    "get_pull_adapter_stats",
    "install_consumer_pull_mode",
    "install_if_enabled",
    "install_producer_pull_mode",
    "install_pull_read_adapter",
    "reset_pull_adapter_stats",
]
