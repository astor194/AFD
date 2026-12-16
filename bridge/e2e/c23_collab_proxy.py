#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""C23b Dynamic Early-Overflow Collaborative Proxy (`16A<->8F` AFD + `ffn-0 DP7`).

Balances OpenAI `/v1/completions` and `/v1/chat/completions` traffic dynamically
between:
  - Primary AFD Pool (`--afd-url`, e.g., `16A [attn-0+attn-1] <-> 8F [ffn-1]`)
  - Collaborative Early-Overflow Pool (`--collab-url`, e.g., `ffn-0 7x CUDA-Accelerator DP7`)

Routing policy (`dynamic_collab`):
  - Tracks live inflight requests, inflight prefill tokens (until first SSE chunk),
    EWMA TTFT, and async-polled Prometheus `kv_cache_usage` / `num_requests_waiting`.
  - Protects the collaborative pool (`ffn-0 DP7`, smaller KV capacity) with a hard
    `--collab-kv-watermark` and `--collab-max-inflight` cap so it never suffers
    KV eviction thrashing while contributing full NVFP4 throughput.
  - Alternates warmup requests across both pools so CUDA/HIP graphs and prefix
    caches stay warm on both sides.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import time
from dataclasses import dataclass
from typing import Any

try:
    import aiohttp
    from aiohttp import web
except ImportError:  # pragma: no cover
    aiohttp = None  # type: ignore[assignment]
    web = None  # type: ignore[assignment]

_KV_USAGE_RE = re.compile(
    r"^(?:vllm:)?(?:gpu_cache_usage_perc|kv_cache_usage_perc)(?:\{[^}]*\})?\s+([0-9eE.+\-]+)",
    re.MULTILINE,
)
_NUM_WAITING_RE = re.compile(
    r"^(?:vllm:)?num_requests_waiting(?:\{[^}]*\})?\s+([0-9eE.+\-]+)",
    re.MULTILINE,
)
_NUM_RUNNING_RE = re.compile(
    r"^(?:vllm:)?num_requests_running(?:\{[^}]*\})?\s+([0-9eE.+\-]+)",
    re.MULTILINE,
)

_HOP_BY_HOP_REQ_HEADERS = frozenset(
    {"host", "content-length", "transfer-encoding", "connection", "keep-alive"}
)
_HOP_BY_HOP_RESP_HEADERS = frozenset(
    {"transfer-encoding", "content-length", "connection", "keep-alive"}
)


def estimate_prompt_tokens(payload: dict[str, Any] | None, *, chars_per_token: float = 3.8) -> int:
    if not isinstance(payload, dict):
        return 1024
    cpt = max(1.0, float(chars_per_token))
    prompt = payload.get("prompt")
    if prompt is not None:
        if isinstance(prompt, list):
            if not prompt:
                return 1
            if all(isinstance(x, int) for x in prompt):
                return len(prompt)
            return max(1, int(math.ceil(sum(len(str(x)) for x in prompt) / cpt)))
        return max(1, int(math.ceil(len(str(prompt)) / cpt)))
    messages = payload.get("messages")
    if isinstance(messages, list) and messages:
        total_chars = 0
        for msg in messages:
            if isinstance(msg, dict):
                content = msg.get("content", "")
                total_chars += len(content) if isinstance(content, str) else len(str(content))
            else:
                total_chars += len(str(msg))
        return max(1, int(math.ceil(total_chars / cpt)))
    return 1024


def parse_vllm_metrics(text: str) -> dict[str, float]:
    kv_vals = [float(m.group(1)) for m in _KV_USAGE_RE.finditer(text)]
    waiting_vals = [float(m.group(1)) for m in _NUM_WAITING_RE.finditer(text)]
    running_vals = [float(m.group(1)) for m in _NUM_RUNNING_RE.finditer(text)]
    out: dict[str, float] = {}
    if kv_vals:
        out["kv_cache_usage"] = max(0.0, min(1.0, max(kv_vals)))
    if waiting_vals:
        out["num_waiting"] = max(0.0, sum(waiting_vals))
    if running_vals:
        out["num_running"] = max(0.0, sum(running_vals))
    return out


@dataclass(frozen=True)
class CollabProxyConfig:
    afd_url: str = "http://192.0.2.11:8200"
    collab_url: str = "http://192.0.2.19:8200"
    afd_capacity: int = 256
    collab_capacity: int = 128
    collab_max_inflight: int = 160
    collab_kv_watermark: float = 0.85
    afd_kv_watermark: float = 0.92
    collab_spill_threshold: float = 0.25
    warmup_collab_interval: int = 3
    chars_per_token: float = 3.8
    request_timeout_s: float = 1800.0
    afd_metrics_urls: tuple[str, ...] = ()
    collab_metrics_urls: tuple[str, ...] = ()
    metrics_poll_interval_s: float = 0.5


@dataclass
class CollabLease:
    pool: str  # "afd" | "collab"
    target_url: str
    route_reason: str
    est_tokens: int
    is_warmup: bool
    started_at: float
    prefill_released: bool = False
    total_released: bool = False


@dataclass
class PoolMetrics:
    kv_cache_usage: float = 0.0
    num_waiting: float = 0.0
    num_running: float = 0.0
    updated_at: float = 0.0


class C23CollabProxy:
    """Dynamic early-overflow proxy for `16A<->8F` AFD + `ffn-0 DP7`."""

    def __init__(self, config: CollabProxyConfig) -> None:
        self.config = config
        self.afd_url = config.afd_url.rstrip("/")
        self.collab_url = config.collab_url.rstrip("/")
        self.lock = asyncio.Lock()

        self.afd_inflight = 0
        self.afd_prefill_inflight = 0
        self.afd_prefill_tokens = 0
        self.collab_inflight = 0
        self.collab_prefill_inflight = 0
        self.collab_prefill_tokens = 0
        self.afd_ttft_ewma_s = 0.0
        self.collab_ttft_ewma_s = 0.0
        self._warmup_seq = 0

        self.afd_metrics = PoolMetrics()
        self.collab_metrics = PoolMetrics()

        self.stats: dict[str, Any] = {
            "total_requests": 0,
            "afd_requests": 0,
            "collab_requests": 0,
            "afd_errors": 0,
            "collab_errors": 0,
            "warmup_afd": 0,
            "warmup_collab": 0,
            "max_afd_inflight_seen": 0,
            "max_collab_inflight_seen": 0,
        }

        self.session: aiohttp.ClientSession | None = None
        self._poller_task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        if aiohttp is None:
            raise RuntimeError("aiohttp is required to start C23CollabProxy")
        connector = aiohttp.TCPConnector(limit=2048, limit_per_host=1024, enable_cleanup_closed=True)
        timeout = aiohttp.ClientTimeout(
            total=None,
            connect=30.0,
            sock_connect=30.0,
            sock_read=self.config.request_timeout_s,
        )
        self.session = aiohttp.ClientSession(connector=connector, timeout=timeout)
        if self.config.afd_metrics_urls or self.config.collab_metrics_urls:
            self._poller_task = asyncio.create_task(self._metrics_poll_loop())

    async def close(self) -> None:
        if self._poller_task is not None:
            self._poller_task.cancel()
            try:
                await self._poller_task
            except asyncio.CancelledError:
                pass
            self._poller_task = None
        if self.session is not None:
            await self.session.close()
            self.session = None

    async def _scrape_urls(self, urls: tuple[str, ...]) -> PoolMetrics | None:
        assert self.session is not None
        kv_max = 0.0
        wait_sum = 0.0
        run_sum = 0.0
        got_any = False
        for url in urls:
            try:
                async with self.session.get(url, timeout=aiohttp.ClientTimeout(total=2.0)) as resp:
                    if resp.status >= 400:
                        continue
                    text = await resp.text()
                parsed = parse_vllm_metrics(text)
                if parsed:
                    got_any = True
                    kv_max = max(kv_max, parsed.get("kv_cache_usage", 0.0))
                    wait_sum += parsed.get("num_waiting", 0.0)
                    run_sum += parsed.get("num_running", 0.0)
            except Exception:
                continue
        if not got_any:
            return None
        return PoolMetrics(
            kv_cache_usage=kv_max,
            num_waiting=wait_sum,
            num_running=run_sum,
            updated_at=time.monotonic(),
        )

    async def _metrics_poll_loop(self) -> None:
        interval = max(0.1, float(self.config.metrics_poll_interval_s))
        while True:
            try:
                if self.config.afd_metrics_urls:
                    snap = await self._scrape_urls(self.config.afd_metrics_urls)
                    if snap is not None:
                        async with self.lock:
                            self.afd_metrics = snap
                if self.config.collab_metrics_urls:
                    snap = await self._scrape_urls(self.config.collab_metrics_urls)
                    if snap is not None:
                        async with self.lock:
                            self.collab_metrics = snap
            except asyncio.CancelledError:
                raise
            except Exception:
                pass
            await asyncio.sleep(interval)

    def _pool_score_locked(self, pool: str) -> float:
        cfg = self.config
        if pool == "afd":
            req_ratio = self.afd_inflight / max(1, cfg.afd_capacity)
            prefill_penalty = 0.5 * (self.afd_prefill_inflight / max(1, cfg.afd_capacity // 4))
            kv_penalty = (
                max(0.0, self.afd_metrics.kv_cache_usage / max(1e-6, cfg.afd_kv_watermark) - 0.7)
                if self.afd_metrics.updated_at > 0.0
                else 0.0
            )
            ttft_penalty = 0.02 * self.afd_ttft_ewma_s
            return req_ratio + prefill_penalty + kv_penalty + ttft_penalty

        req_ratio = self.collab_inflight / max(1, cfg.collab_capacity)
        prefill_penalty = 0.5 * (self.collab_prefill_inflight / max(1, cfg.collab_capacity // 4))
        kv_penalty = (
            max(0.0, self.collab_metrics.kv_cache_usage / max(1e-6, cfg.collab_kv_watermark) - 0.7)
            if self.collab_metrics.updated_at > 0.0
            else 0.0
        )
        ttft_penalty = 0.02 * self.collab_ttft_ewma_s
        return req_ratio + prefill_penalty + kv_penalty + ttft_penalty

    async def acquire_route(self, req_json: dict[str, Any]) -> CollabLease:
        cfg = self.config
        est_tokens = estimate_prompt_tokens(req_json, chars_per_token=cfg.chars_per_token)
        max_toks = req_json.get("max_tokens")
        if max_toks is None:
            max_toks = req_json.get("max_completion_tokens")
        is_warmup = max_toks is not None and int(max_toks) <= 16

        async with self.lock:
            now = time.monotonic()
            collab_kv_hot = (
                self.collab_metrics.updated_at > 0.0
                and self.collab_metrics.kv_cache_usage >= cfg.collab_kv_watermark
            )
            collab_capped = self.collab_inflight >= cfg.collab_max_inflight or collab_kv_hot

            if is_warmup:
                seq = self._warmup_seq
                self._warmup_seq += 1
                choose_collab = (seq % max(1, cfg.warmup_collab_interval) == 0) and not collab_capped
                reason = "warmup_collab" if choose_collab else "warmup_afd"
            elif collab_capped:
                choose_collab = False
                reason = "collab_capped_to_afd"
            else:
                afd_score = self._pool_score_locked("afd")
                collab_score = self._pool_score_locked("collab")
                if afd_score < cfg.collab_spill_threshold and self.collab_inflight == 0:
                    # Keep light single/tiny traffic on AFD unless collab is strictly cheaper
                    choose_collab = False
                    reason = "afd_primary_headroom"
                elif collab_score < afd_score:
                    choose_collab = True
                    reason = "dynamic_collab_balance"
                else:
                    choose_collab = False
                    reason = "dynamic_afd_balance"

            self.stats["total_requests"] += 1
            if choose_collab:
                self.collab_inflight += 1
                self.collab_prefill_inflight += 1
                self.collab_prefill_tokens += est_tokens
                self.stats["collab_requests"] += 1
                if is_warmup:
                    self.stats["warmup_collab"] += 1
                self.stats["max_collab_inflight_seen"] = max(
                    self.stats["max_collab_inflight_seen"], self.collab_inflight
                )
                return CollabLease(
                    pool="collab",
                    target_url=self.collab_url,
                    route_reason=reason,
                    est_tokens=est_tokens,
                    is_warmup=is_warmup,
                    started_at=now,
                )

            self.afd_inflight += 1
            self.afd_prefill_inflight += 1
            self.afd_prefill_tokens += est_tokens
            self.stats["afd_requests"] += 1
            if is_warmup:
                self.stats["warmup_afd"] += 1
            self.stats["max_afd_inflight_seen"] = max(
                self.stats["max_afd_inflight_seen"], self.afd_inflight
            )
            return CollabLease(
                pool="afd",
                target_url=self.afd_url,
                route_reason=reason,
                est_tokens=est_tokens,
                is_warmup=is_warmup,
                started_at=now,
            )

    async def release_prefill(self, lease: CollabLease) -> None:
        if lease.prefill_released:
            return
        async with self.lock:
            if not lease.prefill_released:
                ttft = max(0.0, time.monotonic() - lease.started_at)
                if lease.pool == "collab":
                    self.collab_prefill_inflight = max(0, self.collab_prefill_inflight - 1)
                    self.collab_prefill_tokens = max(0, self.collab_prefill_tokens - lease.est_tokens)
                    self.collab_ttft_ewma_s = (
                        ttft if self.collab_ttft_ewma_s == 0.0 else (0.8 * self.collab_ttft_ewma_s + 0.2 * ttft)
                    )
                else:
                    self.afd_prefill_inflight = max(0, self.afd_prefill_inflight - 1)
                    self.afd_prefill_tokens = max(0, self.afd_prefill_tokens - lease.est_tokens)
                    self.afd_ttft_ewma_s = (
                        ttft if self.afd_ttft_ewma_s == 0.0 else (0.8 * self.afd_ttft_ewma_s + 0.2 * ttft)
                    )
                lease.prefill_released = True

    async def release_all(self, lease: CollabLease) -> None:
        await self.release_prefill(lease)
        if lease.total_released:
            return
        async with self.lock:
            if not lease.total_released:
                if lease.pool == "collab":
                    self.collab_inflight = max(0, self.collab_inflight - 1)
                else:
                    self.afd_inflight = max(0, self.afd_inflight - 1)
                lease.total_released = True

    async def snapshot_stats(self) -> dict[str, Any]:
        async with self.lock:
            return {
                "mode": "c23b_dynamic_collab",
                "afd_url": self.afd_url,
                "collab_url": self.collab_url,
                **self.stats,
                "afd_inflight": self.afd_inflight,
                "afd_prefill_inflight": self.afd_prefill_inflight,
                "afd_prefill_tokens": self.afd_prefill_tokens,
                "afd_ttft_ewma_s": round(self.afd_ttft_ewma_s, 4),
                "afd_kv_usage": round(self.afd_metrics.kv_cache_usage, 4),
                "collab_inflight": self.collab_inflight,
                "collab_prefill_inflight": self.collab_prefill_inflight,
                "collab_prefill_tokens": self.collab_prefill_tokens,
                "collab_ttft_ewma_s": round(self.collab_ttft_ewma_s, 4),
                "collab_kv_usage": round(self.collab_metrics.kv_cache_usage, 4),
            }

    async def reset_stats(self) -> None:
        async with self.lock:
            for k in self.stats:
                self.stats[k] = 0
            self._warmup_seq = 0

    async def handle_request(self, request: web.Request) -> web.StreamResponse:
        assert self.session is not None
        if request.path in ("/stats", "/proxy_stats"):
            return web.json_response(await self.snapshot_stats())
        if request.path == "/reset_stats" and request.method == "POST":
            await self.reset_stats()
            return web.json_response({"ok": True})
        if request.path == "/health":
            return web.json_response(
                {"status": "ok", "mode": "c23b_dynamic_collab", "afd_url": self.afd_url, "collab_url": self.collab_url}
            )
        if request.path == "/reset_prefix_cache" and request.method == "POST":
            body = await request.read()
            results: dict[str, int] = {}
            for base in (self.afd_url, self.collab_url):
                async with self.session.post(f"{base}{request.rel_url}", data=body) as r:
                    await r.read()
                    results[base] = r.status
            ok = all(200 <= s < 300 for s in results.values())
            return web.json_response({"ok": ok, "statuses": results}, status=200 if ok else 502)

        body = await request.read()
        is_inference_post = (
            request.path in ("/v1/completions", "/v1/chat/completions")
            and request.method == "POST"
        )
        lease: CollabLease | None = None
        if is_inference_post:
            try:
                req_json = json.loads(body)
            except Exception as exc:
                return web.json_response({"error": f"Invalid JSON body: {exc}"}, status=400)
            lease = await self.acquire_route(req_json)
            target_base = lease.target_url
            pool = lease.pool
        else:
            target_base = self.afd_url
            pool = "afd"

        target_url = f"{target_base}{request.rel_url}"
        fwd_headers = {
            k: v
            for k, v in request.headers.items()
            if k.lower() not in _HOP_BY_HOP_REQ_HEADERS
        }

        try:
            async with self.session.request(
                request.method, target_url, data=body, headers=fwd_headers
            ) as upstream:
                resp_headers = {
                    k: v
                    for k, v in upstream.headers.items()
                    if k.lower() not in _HOP_BY_HOP_RESP_HEADERS
                }
                if lease is not None:
                    resp_headers["X-Proxy-Pool"] = lease.pool
                    resp_headers["X-Proxy-Reason"] = lease.route_reason
                resp = web.StreamResponse(status=upstream.status, headers=resp_headers)
                await resp.prepare(request)
                async for chunk in upstream.content.iter_any():
                    if not chunk:
                        continue
                    if lease is not None and not lease.prefill_released:
                        await self.release_prefill(lease)
                    await resp.write(chunk)
                await resp.write_eof()
                if upstream.status >= 400:
                    async with self.lock:
                        self.stats[f"{pool}_errors"] += 1
                return resp
        except asyncio.CancelledError:
            raise
        except Exception:
            async with self.lock:
                self.stats[f"{pool}_errors"] += 1
            raise
        finally:
            if lease is not None:
                await self.release_all(lease)


def create_app(proxy: C23CollabProxy) -> web.Application:
    if web is None:
        raise RuntimeError("aiohttp is required to create web.Application")
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.router.add_route("*", "/{tail:.*}", proxy.handle_request)
    return app


async def run_server(args: argparse.Namespace) -> None:
    config = CollabProxyConfig(
        afd_url=args.afd_url,
        collab_url=args.collab_url,
        afd_capacity=args.afd_capacity,
        collab_capacity=args.collab_capacity,
        collab_max_inflight=args.collab_max_inflight,
        collab_kv_watermark=args.collab_kv_watermark,
        afd_kv_watermark=args.afd_kv_watermark,
        collab_spill_threshold=args.collab_spill_threshold,
        warmup_collab_interval=args.warmup_collab_interval,
        chars_per_token=args.chars_per_token,
        request_timeout_s=args.request_timeout_s,
        afd_metrics_urls=tuple(u for u in args.afd_metrics_url if u),
        collab_metrics_urls=tuple(u for u in args.collab_metrics_url if u),
        metrics_poll_interval_s=args.metrics_poll_interval_s,
    )
    proxy = C23CollabProxy(config)
    await proxy.start()
    app = create_app(proxy)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, args.host, args.port, backlog=1024)
    await site.start()
    print(
        f"C23_COLLAB_PROXY listening={args.host}:{args.port} "
        f"afd={proxy.afd_url} collab={proxy.collab_url}",
        flush=True,
    )
    try:
        while True:
            await asyncio.sleep(3600)
    finally:
        await proxy.close()
        await runner.cleanup()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="C23b Dynamic Collaborative AFD+DP7 Proxy")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--afd-url", default="http://192.0.2.11:8200")
    p.add_argument("--collab-url", default="http://192.0.2.19:8200")
    p.add_argument("--afd-capacity", type=int, default=256)
    p.add_argument("--collab-capacity", type=int, default=128)
    p.add_argument("--collab-max-inflight", type=int, default=160)
    p.add_argument("--collab-kv-watermark", type=float, default=0.85)
    p.add_argument("--afd-kv-watermark", type=float, default=0.92)
    p.add_argument("--collab-spill-threshold", type=float, default=0.25)
    p.add_argument("--warmup-collab-interval", type=int, default=3)
    p.add_argument("--chars-per-token", type=float, default=3.8)
    p.add_argument("--request-timeout-s", type=float, default=1800.0)
    p.add_argument("--afd-metrics-url", action="append", default=[])
    p.add_argument("--collab-metrics-url", action="append", default=[])
    p.add_argument("--metrics-poll-interval-s", type=float, default=0.5)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    asyncio.run(run_server(args))


if __name__ == "__main__":
    main()
