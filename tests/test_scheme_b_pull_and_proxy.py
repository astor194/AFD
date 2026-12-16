# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Scheme B pull-read adapter and DP7 PD proxy."""
from __future__ import annotations
import os as _os, sys as _sys
_REPO_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..'))
for _sub in ('overlay', 'routing', 'xmesh', 'bridge', 'kernels', 'tests'):
    _p = _os.path.join(_REPO_ROOT, _sub)
    if _os.path.isdir(_p) and _p not in _sys.path:
        _sys.path.insert(0, _p)

import asyncio
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest

CODE_DIR = Path(__file__).resolve().parent.parent / "overlay"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import mooncake_cross_vendor_pull_adapter as pull_adapter  # noqa: E402
import mooncake_cross_vendor_reverse_overlay as rev_overlay  # noqa: E402
import scheme_b_dp7_pd_proxy as sb_proxy  # noqa: E402


def test_encode_decode_pull_payload_plain_and_compressed():
    small = {
        "ack_id": "abc123",
        "p_session": "192.0.2.21:15251",
        "src_ptrs": [100, 200],
        "dst_ptrs": [300, 400],
        "lengths": [64, 64],
    }
    enc_small = pull_adapter.encode_pull_xfer_payload(small)
    assert enc_small.startswith("__PULL_XFER__:")
    assert pull_adapter.decode_pull_xfer_payload(enc_small) == small

    large = {
        "ack_id": "big1",
        "p_session": "192.0.2.21:15251",
        "src_ptrs": list(range(10000, 15000)),
        "dst_ptrs": list(range(20000, 25000)),
        "lengths": [1024] * 5000,
    }
    enc_large = pull_adapter.encode_pull_xfer_payload(large)
    assert enc_large.startswith("__PULL_XFER_Z__:")
    assert pull_adapter.decode_pull_xfer_payload(enc_large) == large

    ack_raw = pull_adapter.encode_pull_ack("abc123", 0)
    assert ack_raw.startswith(b"__PULL_ACK__:")
    assert pull_adapter.decode_pull_ack(ack_raw) == {"ack_id": "abc123", "ret": 0}


def test_producer_consumer_pull_protocol_and_reverse_overlay_chain(monkeypatch):
    pull_adapter.reset_pull_adapter_stats()

    class Status:
        FINISH = 0
        CONTINUE = 1
        ERROR = 2
        LAYOUT_MISS = 3

    @dataclass
    class FakeResp:
        status: int
        ok_reqs: list[str] | None = None
        err_reqs: list[str] | None = None
        err_msg: str | None = None
        layout_id: int = 0

    @dataclass
    class FakeSendMeta:
        p_req_id: str
        transfer_id: str
        local_block_ids: list[list[int]]
        ready: asyncio.Event
        sending: int = 0
        sent: int = 0
        need_send: int = 0

    @dataclass
    class FakePullMeta:
        d_req_id: str
        transfer_id: str
        local_block_ids: list[list[int]]
        remote_engine_id: str = "eng_dp3"
        remote_bootstrap_addr: str = "http://192.0.2.21:8998"
        pull_tasks_count: int = 1
        failed: bool = False

    class FakeCodec:
        def encode(self, obj: Any) -> bytes:
            return json.dumps(obj.__dict__).encode("utf-8")

        def decode(self, raw: bytes) -> FakeResp:
            return FakeResp(**json.loads(raw.decode("utf-8")))

    class FakeZmq:
        DEALER = 1
        RCVTIMEO = 2

        class ContextTerminated(Exception):
            pass

    events: list[str] = []

    async def _run_case(read_ret: int):
        d_to_p: asyncio.Queue[bytes] = asyncio.Queue()
        p_to_d: asyncio.Queue[bytes] = asyncio.Queue()

        class FakeDealerSocket:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def setsockopt(self, *args):
                pass

            async def send(self, data: bytes):
                await d_to_p.put(data)

            async def recv(self) -> bytes:
                return await p_to_d.get()

        class FakeRouterSocket:
            async def send_multipart(self, parts: tuple[bytes, bytes]):
                await p_to_d.put(parts[1])

        fake_mc = SimpleNamespace(
            SendBlockMeta=FakeSendMeta,
            MooncakeXferResponse=FakeResp,
            MooncakeXferResponseStatus=Status,
            envs=SimpleNamespace(VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=10),
            make_zmq_socket=lambda *a, **kw: FakeDealerSocket(),
            zmq=FakeZmq,
            current_platform=None,
        )

        class FakeProducerWorker:
            def __init__(self, loop: asyncio.AbstractEventLoop):
                self.hostname = "192.0.2.21"
                self.rpc_port = 15251
                self.tp_rank = 0
                self.tp_size = 1
                self.pp_size = 1
                self.sender_loop = loop
                self.sender_worker_queue: asyncio.Queue[tuple[bytes, bytes]] = (
                    asyncio.Queue()
                )
                self.reqs_need_send: dict[str, FakeSendMeta] = {}
                self.finished_sending_reqs: set[str] = set()
                self._encoder = FakeCodec()
                self.xfer_stats = SimpleNamespace(
                    ok=0,
                    fail=0,
                    record_transfer=lambda **kw: setattr(
                        self.xfer_stats, "ok", self.xfer_stats.ok + 1
                    ),
                    record_failed_transfer=lambda: setattr(
                        self.xfer_stats, "fail", self.xfer_stats.fail + 1
                    ),
                )
                self.transfer_topo = SimpleNamespace(
                    handshake_target_ranks=lambda remote_tp: [0],
                    total_num_kv_heads=1,
                )
                self.engine = SimpleNamespace(
                    batch_transfer_sync_write=lambda *a: (_ for _ in ()).throw(
                        AssertionError("P must NOT call batch_transfer_sync_write")
                    )
                )

            def _prepare_transfer_regions(self, meta):
                return ["lr"], ["rr"], None

            def resolve_need_send(self, send_meta, remote_tp_ranks, remote_pp_size=1):
                send_meta.need_send = len(remote_tp_ranks)

            async def _build_transfer_params(self, ready_reqs, meta, lr, rr):
                return [0x1000, 0x2000], [0xA000, 0xB000], [4096, 8192], [], None

            async def _mooncake_sender_listener(self, ready_event: asyncio.Event):
                sock = FakeRouterSocket()
                ready_event.set()
                while True:
                    item = await d_to_p.get()
                    if item == b"STOP":
                        break
                    await self.sender_worker_queue.put((b"peer-1", item))
                return sock

            async def send_kv_to_decode(self, identity, sock, meta):
                raise AssertionError("unpatched")

        class FakeConsumerWorker:
            def __init__(self, loop: asyncio.AbstractEventLoop, read_ret_val: int = 0):
                self.is_kv_consumer = True
                self.receiver_loop = loop
                self.async_zmq_ctx = object()
                self._encoder = FakeCodec()
                self._xfer_resp_decoder = FakeCodec()
                self.finished_recving_reqs: set[str] = set()
                self.failed_reasons: list[str] = []
                self.read_calls: list[
                    tuple[str, list[int], list[int], list[int]]
                ] = []
                self.xfer_stats = SimpleNamespace(
                    ok=0,
                    fail=0,
                    record_transfer=lambda **kw: setattr(
                        self.xfer_stats, "ok", self.xfer_stats.ok + 1
                    ),
                    record_failed_transfer=lambda: setattr(
                        self.xfer_stats, "fail", self.xfer_stats.fail + 1
                    ),
                    record_failed_recv=lambda: None,
                )

                def _fake_read(session, dst_ptrs, src_ptrs, lengths):
                    self.read_calls.append(
                        (session, list(dst_ptrs), list(src_ptrs), list(lengths))
                    )
                    events.append(f"read:{session}:{read_ret_val}")
                    return read_ret_val

                self.engine = SimpleNamespace(batch_transfer_sync_read=_fake_read)

            def _build_pull_metadata(self, pull_metas, include_layout=True):
                return SimpleNamespace(req_ids=list(pull_metas.keys()))

            def _handle_failed_recv(self, pull_metas, req_ids, reason):
                failed = []
                for r in list(req_ids):
                    pm = pull_metas.pop(r, None)
                    if pm:
                        pm.failed = True
                        failed.append(r)
                if failed:
                    self.failed_reasons.append(reason)
                    events.append(f"failed_recv:{reason}")

            def process_pulling_result(self, response, pull_metas):
                events.append(
                    f"process_pulling:{response.status}:{response.ok_reqs}:{response.err_reqs}"
                )
                if response.err_reqs:
                    self._handle_failed_recv(
                        pull_metas, response.err_reqs, response.err_msg or "err"
                    )
                for req_id in response.ok_reqs or []:
                    pm = pull_metas.pop(req_id, None)
                    if pm is not None:
                        pm.pull_tasks_count -= 1
                        self.finished_recving_reqs.add(pm.d_req_id)

            def get_finished(self, finished_req_ids):
                recving = set(self.finished_recving_reqs)
                self.finished_recving_reqs.clear()
                return set(), recving

            async def receive_kv_from_single_worker(self, worker_addr, pull_metas):
                raise AssertionError("unpatched")

        assert pull_adapter.install_producer_pull_mode(
            FakeProducerWorker, mc_module=fake_mc
        )
        assert pull_adapter.install_consumer_pull_mode(
            FakeConsumerWorker, mc_module=fake_mc
        )
        converted_calls: list[list[list[int]]] = []
        monkeypatch.setattr(
            rev_overlay,
            "convert_pulled_blocks_for_worker",
            lambda w, blocks, **kw: converted_calls.append(blocks)
            or {"indexer_blocks": 1, "mla_blocks": 1, "kernel_launches": 2},
        )
        assert rev_overlay.install_mooncake_cross_vendor_reverse_overlay(
            FakeConsumerWorker, convert_mla_fp8=True, null_block_id=-1
        )

        events.clear()
        loop = asyncio.get_running_loop()
        p_worker = FakeProducerWorker(loop)
        c_worker = FakeConsumerWorker(loop, read_ret_val=read_ret)
        ready_ev = asyncio.Event()
        sender_task = asyncio.create_task(p_worker._mooncake_sender_listener(ready_ev))
        await ready_ev.wait()

        send_ready = asyncio.Event()
        send_ready.set()
        p_worker.reqs_need_send["xfer-1"] = FakeSendMeta(
            p_req_id="p-req-1",
            transfer_id="xfer-1",
            local_block_ids=[[1, 2], [3, 4]],
            ready=send_ready,
        )

        meta = SimpleNamespace(
            remote_tp_size=1,
            remote_tp_rank=0,
            remote_pp_size=1,
            req_blocks={"d-req-1": ("xfer-1", [[10, 11], [12, 13]])},
        )
        pull_metas = {
            "d-req-1": FakePullMeta(
                d_req_id="d-req-1",
                transfer_id="xfer-1",
                local_block_ids=[[10, 11], [12, 13]],
            )
        }

        recv_task = asyncio.create_task(
            c_worker.receive_kv_from_single_worker("tcp://192.0.2.21:35507", pull_metas)
        )
        identity, _raw_meta = await p_worker.sender_worker_queue.get()
        await p_worker.send_kv_to_decode(identity, FakeRouterSocket(), meta)
        await recv_task
        await d_to_p.put(b"STOP")
        await sender_task
        _, recving = c_worker.get_finished({"d-req-1"})
        return p_worker, c_worker, recving, list(converted_calls)

    # Case 1: read succeeds -> read happens BEFORE process_pulling_result & reverse overlay conversion
    p_ok, c_ok, recving_ok, conv_ok = asyncio.run(_run_case(0))
    assert c_ok.read_calls == [
        ("192.0.2.21:15251", [0xA000, 0xB000], [0x1000, 0x2000], [4096, 8192])
    ]
    assert events == [
        "read:192.0.2.21:15251:0",
        "process_pulling:0:['d-req-1']:None",
    ]
    assert p_ok.finished_sending_reqs == {"p-req-1"}
    assert p_ok.reqs_need_send == {}
    assert p_ok.sender_worker_queue.empty()  # __PULL_ACK__ never queued into worker queue!
    assert recving_ok == {"d-req-1"}
    assert conv_ok == [[[10, 11], [12, 13]]]

    # Case 2: read fails -> P does NOT release/mark sent, D handles failure cleanly
    p_fail, c_fail, recving_fail, conv_fail = asyncio.run(_run_case(-5))
    assert p_fail.finished_sending_reqs == set()
    assert "xfer-1" in p_fail.reqs_need_send
    assert p_fail.reqs_need_send["xfer-1"].sent == 0
    assert p_fail.reqs_need_send["xfer-1"].sending == 0
    assert c_fail.failed_reasons
    assert recving_fail == set()
    assert conv_fail == []


def test_scheme_b_dp7_pd_proxy_routing_and_sse():
    async def _run():
        prefill_seen: list[dict[str, Any]] = []
        decode_seen: list[dict[str, Any]] = []
        reset_seen: list[str] = []
        prefill_status = 200
        d_hang_ev = asyncio.Event()

        class FakeStreamResponse:
            def __init__(self, *, status: int, headers: dict[str, str]):
                self.status = status
                self.headers = headers
                self.chunks: list[bytes] = []
                self.eof_written = False

            async def prepare(self, request):
                return None

            async def write(self, chunk: bytes):
                self.chunks.append(chunk)

            async def write_eof(self):
                self.eof_written = True

        class FakeUpstreamResp:
            def __init__(
                self,
                *,
                status: int = 200,
                headers: dict[str, str] | None = None,
                chunks: list[bytes] | None = None,
                hang: bool = False,
            ):
                self.status = status
                self.headers = headers or {"Content-Type": "application/json"}
                self._chunks = chunks or [b"{}"]
                self._hang = hang

                class _Content:
                    def __init__(self, outer):
                        self._outer = outer

                    async def iter_any(self):
                        if self._outer._hang:
                            d_hang_ev.set()
                            await asyncio.sleep(60)
                        for c in self._outer._chunks:
                            yield c

                self.content = _Content(self)

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def read(self) -> bytes:
                return b"".join(self._chunks)

        class FakeSession:
            def post(self, url: str, data: bytes = b"", headers: dict[str, str] | None = None):
                headers = headers or {}
                if url.endswith("/reset_prefix_cache"):
                    reset_seen.append(url)
                    return FakeUpstreamResp(status=200, chunks=[b'{"ok":true}'])
                body = json.loads(data.decode("utf-8"))
                if url.startswith("http://p0:8100"):
                    prefill_seen.append(
                        {"dp_rank": headers.get("X-data-parallel-rank"), "body": body}
                    )
                    if prefill_status != 200:
                        return FakeUpstreamResp(
                            status=prefill_status, chunks=[b'{"error":"prefill boom"}']
                        )
                    return FakeUpstreamResp(
                        status=200, chunks=[b'{"id":"p-1","choices":[{"text":"x"}]}']
                    )
                if url.startswith("http://d0:8200") or url.startswith("http://d1:8200"):
                    decode_seen.append({"url": url, "headers": dict(headers), "body": body})
                    if body.get("hang"):
                        return FakeUpstreamResp(
                            status=200,
                            headers={"Content-Type": "text/event-stream"},
                            hang=True,
                        )
                    if body.get("stream"):
                        return FakeUpstreamResp(
                            status=200,
                            headers={"Content-Type": "text/event-stream"},
                            chunks=[b'data: {"choices":[{"text":"hello"}]}\n\n', b"data: [DONE]\n\n"],
                        )
                    return FakeUpstreamResp(status=200, chunks=[b'{"id":"d-1"}'])
                raise AssertionError(f"Unexpected URL {url}")

            def request(self, method: str, url: str, data: bytes = b"", headers: dict[str, str] | None = None):
                return FakeUpstreamResp(status=200, chunks=[b'{"data":[{"id":"glm-5.3"}]}'])

        class FakeRequest:
            def __init__(self, path: str, body: dict[str, Any] | None = None, method: str = "POST"):
                self.path = path
                self.rel_url = path
                self.method = method
                self.headers = {"Host": "localhost", "X-data-parallel-rank": "stale"}
                self._body = json.dumps(body).encode() if body is not None else b""

            async def read(self) -> bytes:
                return self._body

        static_boot = {
            str(r): {
                "engine_id": f"eng-uuid_dp{r}",
                "worker_addr": {"0": {"0": f"tcp://192.0.2.21:{35000 + r}"}},
            }
            for r in range(7)
        }
        proxy = sb_proxy.SchemeBDP7PDProxy(
            sb_proxy.SchemeBProxyConfig(
                prefill_url="http://p0:8100",
                bootstrap_url="http://192.0.2.21:8998",
                decode_urls=("http://d0:8200", "http://d1:8200"),
                dp_policy="least_inflight",
                bootstrap_refresh_s=0.0,
                static_bootstrap_map=static_boot,
            )
        )
        proxy.session = FakeSession()  # type: ignore[assignment]
        proxy._stream_response = lambda *, status, headers: FakeStreamResponse(  # type: ignore[method-assign]
            status=status, headers=headers
        )

        # 1. 7 streaming requests balance across all 7 DP ranks and d0/d1
        for _ in range(7):
            resp = await proxy.handle_request(
                FakeRequest(
                    "/v1/completions",
                    {
                        "model": "glm-5.3",
                        "prompt": "hello " * 100,
                        "max_tokens": 128,
                        "max_completion_tokens": 128,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    },
                )  # type: ignore[arg-type]
            )
            assert resp.status == 200
            assert b"".join(resp.chunks) == b'data: {"choices":[{"text":"hello"}]}\n\ndata: [DONE]\n\n'
            assert resp.eof_written is True
            dp_rank = resp.headers["X-Proxy-DP-Rank"]
            assert resp.headers["X-Proxy-Engine-Id"] == f"eng-uuid_dp{dp_rank}"

        assert sorted(x["dp_rank"] for x in prefill_seen) == [str(r) for r in range(7)]
        for p_req, d_req in zip(prefill_seen, decode_seen):
            pb = p_req["body"]
            db = d_req["body"]
            assert pb["max_tokens"] == 1
            assert "max_completion_tokens" not in pb
            assert pb["stream"] is False
            assert "stream_options" not in pb
            assert pb["kv_transfer_params"]["do_remote_decode"] is True
            assert pb["kv_transfer_params"]["do_remote_prefill"] is False
            tid = pb["kv_transfer_params"]["transfer_id"]
            assert db["kv_transfer_params"] == {
                "do_remote_prefill": True,
                "do_remote_decode": False,
                "remote_bootstrap_addr": "http://192.0.2.21:8998",
                "remote_engine_id": f"eng-uuid_dp{p_req['dp_rank']}",
                "transfer_id": tid,
            }
            assert db["max_tokens"] == 128
            assert db["stream"] is True
            assert "X-data-parallel-rank" not in {k.lower(): v for k, v in d_req["headers"].items()}

        assert sum("d0:8200" in x["url"] for x in decode_seen) in (3, 4)

        # 2. Prefill 500 aborts cleanly before touching Decode
        prefill_status = 500
        before_d = len(decode_seen)
        err_resp = await proxy.handle_request(
            FakeRequest("/v1/completions", {"model": "glm-5.3", "prompt": "fail"})  # type: ignore[arg-type]
        )
        assert err_resp.status == 500
        assert err_resp.headers["X-Proxy-Stage"] == "prefill"
        assert len(decode_seen) == before_d

        # 3. Client cancel during Decode releases all inflight counters
        prefill_status = 200
        cancel_task = asyncio.create_task(
            proxy.handle_request(
                FakeRequest("/v1/completions", {"model": "glm-5.3", "prompt": "hang", "hang": True})  # type: ignore[arg-type]
            )
        )
        await d_hang_ev.wait()
        assert sum(proxy.decode_inflight_reqs.values()) == 1
        assert sum(proxy.dp_inflight_reqs.values()) == 0  # prefill already released!
        cancel_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancel_task
        assert sum(proxy.decode_inflight_reqs.values()) == 0
        assert sum(proxy.dp_inflight_reqs.values()) == 0

        # 4. /stats, /health, /reset_prefix_cache
        stats_resp = await proxy.handle_request(FakeRequest("/stats", method="GET"))  # type: ignore[arg-type]
        stats_body = stats_resp.json if hasattr(stats_resp, "json") else json.loads(stats_resp.text)
        assert stats_body["total_requests"] == 9
        assert stats_body["prefill_errors"] == 1

        reset_resp = await proxy.handle_request(FakeRequest("/reset_prefix_cache", method="POST"))  # type: ignore[arg-type]
        assert reset_resp.status == 200
        assert len(reset_seen) == 3

    asyncio.run(_run())


def test_reverse_overlay_install_if_enabled_chains_pull_mode(monkeypatch):
    class FakeStatus:
        FINISH = 0
        CONTINUE = 1
        ERROR = 2

    class FakeWorker:
        is_kv_consumer = True

        def process_pulling_result(self, response, pull_metas):
            return None

        def get_finished(self, finished_req_ids):
            return set(), set()

        async def receive_kv_from_single_worker(self, worker_addr, pull_metas):
            return None

    fake_mc = SimpleNamespace(
        MooncakeConnectorWorker=FakeWorker,
        NULL_BLOCK_ID=-1,
        MooncakeXferResponseStatus=FakeStatus,
        make_zmq_socket=lambda *a, **kw: None,
        zmq=SimpleNamespace(DEALER=1, RCVTIMEO=2, ContextTerminated=Exception),
        envs=SimpleNamespace(VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=60),
        current_platform=None,
    )
    monkeypatch.setattr(rev_overlay, "_import_mooncake_connector", lambda: fake_mc)
    monkeypatch.setattr(pull_adapter, "_import_mooncake_connector", lambda: fake_mc)
    monkeypatch.setenv("MOONCAKE_CROSS_VENDOR_SRC", "cuda_fn")
    monkeypatch.setenv("MOONCAKE_PULL_READ_MODE", "consumer")

    assert rev_overlay.install_if_enabled(fail_fast=True) is True
    assert FakeWorker.__dict__.get("_mooncake_cross_vendor_reverse_overlay_installed") is True
    assert FakeWorker.__dict__.get("_mooncake_pull_adapter_consumer_installed") is True
