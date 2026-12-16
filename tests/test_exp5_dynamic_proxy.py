# SPDX-License-Identifier: Apache-2.0
"""Unit and in-process async streaming tests for exp5_dynamic_proxy.py."""
from __future__ import annotations
import os as _os, sys as _sys
_REPO_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..'))
for _sub in ('overlay', 'routing', 'xmesh', 'bridge', 'kernels', 'tests'):
    _p = _os.path.join(_REPO_ROOT, _sub)
    if _os.path.isdir(_p) and _p not in _sys.path:
        _sys.path.insert(0, _p)

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest

CODE_DIR = Path(__file__).resolve().parent.parent / "overlay"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from exp5_dynamic_proxy import (  # noqa: E402
    DynamicOverflowProxy,
    DynamicProxyConfig,
    estimate_prompt_tokens,
    extract_request_metadata,
    parse_args,
    parse_vllm_metrics,
)


def test_estimate_prompt_tokens_and_metadata():
    assert estimate_prompt_tokens({"prompt": [1, 2, 3, 4, 5]}) == 5
    toks = estimate_prompt_tokens({"prompt": "a" * 3800}, chars_per_token=3.8)
    assert toks == 1000
    chat_toks = estimate_prompt_tokens(
        {"messages": [{"role": "user", "content": [{"type": "text", "text": "x" * 760}]}]},
        chars_per_token=3.8,
    )
    assert chat_toks > 200

    est, is_warmup, tier = extract_request_metadata(
        json.dumps({"prompt": "hi" * 100, "max_tokens": 8}).encode(),
        {"X-SLA-Tier": "VIP"},
    )
    assert est > 0
    assert is_warmup is True
    assert tier == "fast"

    _, is_warmup2, tier2 = extract_request_metadata(
        json.dumps({"prompt": "hello", "max_tokens": 512}).encode(),
        {"x-sla-tier": "bulk"},
    )
    assert is_warmup2 is False
    assert tier2 == "bulk"


def test_parse_vllm_metrics_and_cli_args():
    sample = """
# HELP vllm:kv_cache_usage_perc KV cache usage
vllm:kv_cache_usage_perc{engine="0"} 0.42
vllm:kv_cache_usage_perc{engine="1"} 0.87
vllm:num_requests_waiting{engine="0"} 3
vllm:num_requests_waiting{engine="1"} 5
vllm:num_requests_running{engine="0"} 12
"""
    parsed = parse_vllm_metrics(sample)
    assert parsed["kv_cache_usage"] == pytest.approx(0.87)
    assert parsed["num_waiting"] == pytest.approx(8.0)
    assert parsed["num_running"] == pytest.approx(12.0)

    args = parse_args(["--mode", "dual_sla", "--port", "9001", "--fast-allow-vip-spill"])
    assert args.mode == "dual_sla"
    assert args.port == 9001
    assert args.fast_allow_vip_spill is True


def test_dynamic_token_budget_overflow_and_d_pressure_adaptation():
    async def _run() -> None:
        cfg = DynamicProxyConfig(
            mode="dynamic_overflow",
            pd_url="http://pd:8000",
            direct_url="http://direct:8200",
            max_pd_prefill_tokens=10_000,
            max_pd_prefill_inflight=10,
            hard_max_pd_prefill_tokens=15_000,
            hard_max_pd_prefill_inflight=15,
            max_d_inflight=10,
            d_low_watermark=0.40,
            d_high_watermark=0.80,
            low_pressure_budget_scale=0.80,   # 8,000 tokens when D idle
            high_pressure_budget_scale=1.20,  # 12,000 tokens when D busy
            chars_per_token=1.0,
        )
        proxy = DynamicOverflowProxy(cfg)

        body_3k = json.dumps({"prompt": "x" * 3000, "max_tokens": 256}).encode()
        l1 = await proxy.acquire_route(body_3k)
        l2 = await proxy.acquire_route(body_3k)
        assert l1.pool == "pd"
        assert l2.pool == "pd"
        assert proxy.pd_prefill_tokens == 6000

        # 3rd 3k request (6000 + 3000 = 9000 > 8000) overflows to direct
        l3 = await proxy.acquire_route(body_3k)
        assert l3.pool == "direct"
        assert l3.route_reason == "overflow_token_budget"

        # High D-side KV pressure (0.90 >= 0.85) scales budget up to 12,000 to shield D decode
        proxy.update_live_metrics(d_kv_usage=0.90)
        l4 = await proxy.acquire_route(body_3k)
        assert l4.pool == "pd"
        assert proxy.pd_prefill_tokens == 9000

        l5 = await proxy.acquire_route(body_3k)
        assert l5.pool == "pd"
        l6 = await proxy.acquire_route(body_3k)
        assert l6.pool == "direct"

        # First-chunk release frees prefill budget, keeps d_inflight until release_all
        await proxy.release_prefill(l1)
        assert proxy.pd_prefill_tokens == 9000
        assert proxy.pd_prefill_inflight == 3
        assert proxy.d_inflight_requests == 6

        for lease in (l1, l2, l3, l4, l5, l6):
            await proxy.release_all(lease)
            await proxy.release_all(lease)  # idempotent

        assert proxy.pd_prefill_inflight == 0
        assert proxy.pd_prefill_tokens == 0
        assert proxy.d_inflight_requests == 0
        assert proxy.d_inflight_tokens == 0

    asyncio.run(_run())


def test_dual_sla_routing_headers_long_context_and_overflow():
    async def _run() -> None:
        cfg = DynamicProxyConfig(
            mode="dual_sla",
            fast_url="http://ffn-0:8200",
            bulk_url="http://attn-1:8200",
            fast_max_inflight=2,
            fast_max_tokens=10_000,
            fast_max_prompt_tokens=4000,
            fast_vip_hard_inflight=5,
            chars_per_token=1.0,
        )
        proxy = DynamicOverflowProxy(cfg)

        small = json.dumps({"prompt": "a" * 1000, "max_tokens": 128}).encode()
        huge = json.dumps({"prompt": "a" * 5000, "max_tokens": 128}).encode()

        lb = await proxy.acquire_route(small, {"X-SLA-Tier": "bulk"})
        assert lb.pool == "bulk"
        assert lb.route_reason == "sla_bulk_header"

        lh = await proxy.acquire_route(huge, {})
        assert lh.pool == "bulk"
        assert lh.route_reason == "long_context_bulk"

        lf1 = await proxy.acquire_route(small, {})
        lf2 = await proxy.acquire_route(small, {})
        lf_spill = await proxy.acquire_route(small, {})
        assert lf1.pool == "fast"
        assert lf2.pool == "fast"
        assert lf_spill.pool == "bulk"
        assert lf_spill.route_reason == "fast_pool_overflow"

        # Explicit X-SLA-Tier: fast stays on fast pool up to hard cap
        lvip = await proxy.acquire_route(small, {"X-SLA-Tier": "fast"})
        assert lvip.pool == "fast"
        assert lvip.route_reason == "sla_fast_header"

        for lease in (lb, lh, lf1, lf2, lf_spill, lvip):
            await proxy.release_all(lease)
        assert proxy.fast_inflight == 0
        assert proxy.fast_inflight_tokens == 0
        assert proxy.bulk_inflight == 0
        assert proxy.bulk_inflight_tokens == 0

    asyncio.run(_run())


def test_handle_forward_streaming_release_errors_and_cancellation():
    async def _run() -> None:
        pd_entered = asyncio.Event()
        pd_allow_first_chunk = asyncio.Event()
        pd_allow_finish = asyncio.Event()
        cancel_entered = asyncio.Event()

        class FakeContent:
            def __init__(self, chunks_gen):
                self._gen = chunks_gen

            async def iter_any(self):
                async for item in self._gen():
                    yield item

        class FakeUpstreamResp:
            def __init__(self, status: int, chunks_gen):
                self.status = status
                self.headers = {"Content-Type": "text/event-stream"}
                self.content = FakeContent(chunks_gen)

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

        class FakeSession:
            def request(self, method: str, url: str, *, data: bytes, headers: dict[str, str]):
                payload = json.loads(data)
                if payload.get("fail"):
                    async def _err_chunks():
                        yield b'{"error":"boom"}'
                    return FakeUpstreamResp(500, _err_chunks)
                if payload.get("hang"):
                    async def _hang_chunks():
                        cancel_entered.set()
                        await asyncio.sleep(60.0)
                        yield b"never"
                    return FakeUpstreamResp(200, _hang_chunks)
                if url.startswith("http://pd:8000"):
                    async def _pd_chunks():
                        pd_entered.set()
                        await pd_allow_first_chunk.wait()
                        yield b"data: chunk1\n\n"
                        await pd_allow_finish.wait()
                        yield b"data: [DONE]\n\n"
                    return FakeUpstreamResp(200, _pd_chunks)
                async def _direct_chunks():
                    yield b'{"pool":"direct"}'
                return FakeUpstreamResp(200, _direct_chunks)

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

        class FakeRequest:
            def __init__(self, path: str, body: dict[str, Any] | None = None, method: str = "POST"):
                self.path = path
                self.rel_url = path
                self.method = method
                self.headers = {"Host": "localhost"}
                self._body = json.dumps(body).encode() if body is not None else b""

            async def read(self) -> bytes:
                return self._body

        cfg = DynamicProxyConfig(
            mode="dynamic_overflow",
            pd_url="http://pd:8000",
            direct_url="http://direct:8200",
            max_pd_prefill_tokens=1000,
            max_pd_prefill_inflight=1,
            hard_max_pd_prefill_tokens=1000,
            hard_max_pd_prefill_inflight=1,
            chars_per_token=1.0,
        )
        proxy = DynamicOverflowProxy(cfg)
        proxy.session = FakeSession()  # type: ignore[assignment]
        proxy._stream_response = lambda *, status, headers: FakeStreamResponse(  # type: ignore[method-assign]
            status=status, headers=headers
        )

        # 1. Start slow streaming request on PD
        req1_task = asyncio.create_task(
            proxy.handle_forward(FakeRequest("/v1/completions", {"prompt": "a" * 500, "max_tokens": 100}))  # type: ignore[arg-type]
        )
        await pd_entered.wait()
        assert proxy.pd_prefill_inflight == 1
        assert proxy.pd_prefill_tokens == 500
        assert proxy.d_inflight_requests == 1

        # 2. Concurrent request overflows to direct while PD prefill is busy
        resp2 = await proxy.handle_forward(
            FakeRequest("/v1/completions", {"prompt": "b" * 500, "max_tokens": 100})  # type: ignore[arg-type]
        )
        assert resp2.headers["X-Proxy-Pool"] == "direct"
        assert resp2.eof_written is True

        # 3. Allow first chunk -> PD prefill frees, D decode remains active until EOF
        pd_allow_first_chunk.set()
        await asyncio.sleep(0.01)
        assert proxy.pd_prefill_inflight == 0
        assert proxy.pd_prefill_tokens == 0
        assert proxy.d_inflight_requests == 1

        pd_allow_finish.set()
        resp1 = await req1_task
        assert resp1.headers["X-Proxy-Pool"] == "pd"
        assert resp1.chunks == [b"data: chunk1\n\n", b"data: [DONE]\n\n"]
        assert proxy.d_inflight_requests == 0

        # 4. Upstream 500 releases all slots and increments error counter
        resp_err = await proxy.handle_forward(
            FakeRequest("/v1/completions", {"prompt": "c" * 200, "max_tokens": 100, "fail": True})  # type: ignore[arg-type]
        )
        assert resp_err.status == 500
        assert proxy.pd_prefill_inflight == 0
        assert proxy.d_inflight_requests == 0

        # 5. Cancelled request must NOT leak prefill or decode slots
        cancel_task = asyncio.create_task(
            proxy.handle_forward(
                FakeRequest("/v1/completions", {"prompt": "d" * 300, "max_tokens": 100, "hang": True})  # type: ignore[arg-type]
            )
        )
        await cancel_entered.wait()
        assert proxy.pd_prefill_inflight == 1
        assert proxy.d_inflight_requests == 1
        cancel_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancel_task

        assert proxy.pd_prefill_inflight == 0
        assert proxy.pd_prefill_tokens == 0
        assert proxy.d_inflight_requests == 0
        assert proxy.d_inflight_tokens == 0

        snap = await proxy.snapshot_stats()
        assert snap["pd_requests"] == 3
        assert snap["direct_requests"] == 1
        assert snap["pd_errors"] == 1

    asyncio.run(_run())
