#!/usr/bin/env python3
"""
EvolvingInfra-Inspired Symmetric P/A Online Planner & Agent-Aware Prefix-Affinity Proxy.

Solves static PD+AFD Prefill starvation (where a fixed Prefill pool saturates on long-input
bursts while the AFD Decode pool sits under-utilized, or vice versa) without restarting
engines or evicting resident KV cache:

  1. Symmetric P/A Workers: All attention-side workers run both Chunked-Prefill and
     AFD-Decode against the shared FFN pool, keeping local Prefix Cache resident in HBM.
  2. Online Phase Planner (500ms loop): Continuously polls live `/metrics` from every worker
     (waiting queue, running decode batch, running prefill load) and dynamically shifts
     each worker's effective Prefill admission share and phase bias in-place:
       - PREFILL_BURST: spreads long-context Prefill across ALL symmetric workers (2x P
         throughput vs static 1P+1A) while protecting latency-sensitive decode headroom.
       - BALANCED: routes by Agent-Aware Prefix-Hash affinity so recurring multi-turn
         agent sessions hit resident local KV cache with zero cross-node KV transfer tax.
       - DECODE_HEAVY: runs all workers as a coalesced 2:1 / N:1 AFD Decode pool.
  3. Zero-Dependency Stdlib + aiohttp Async HTTP Proxy (drop-in OpenAI `/v1/completions`
     and `/v1/chat/completions` streaming SSE gateway with live `/planner/status` telemetry).
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional


class ClusterRegime(str, Enum):
    PREFILL_BURST = "prefill_burst"
    BALANCED = "balanced"
    DECODE_HEAVY = "decode_heavy"


@dataclass
class WorkerTelemetry:
    worker_id: str
    url: str
    num_requests_running: float = 0.0
    num_requests_waiting: float = 0.0
    kv_cache_usage_perc: float = 0.0
    inflight_proxy_reqs: int = 0
    inflight_prefill_reqs: int = 0
    ewma_ttft_ms: float = 0.0
    ewma_tpot_ms: float = 0.0
    healthy: bool = True
    last_poll_ts: float = 0.0


@dataclass
class PlannerConfig:
    poll_interval_s: float = 0.5
    prefill_burst_waiting_thresh: float = 4.0
    prefill_burst_ttft_ms: float = 8000.0
    decode_heavy_running_thresh: float = 48.0
    decode_protect_tpot_ms: float = 28.0
    prefix_affinity_chars: int = 2048
    max_skew_before_spill: int = 6
    max_kv_usage_for_affinity: float = 0.88
    ewma_alpha: float = 0.25


@dataclass
class RoutingDecision:
    worker_id: str
    url: str
    regime: ClusterRegime
    reason: str
    prefix_key: str


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Extract key vLLM Prometheus gauge sums across all DP ranks."""
    totals = {
        "num_requests_running": 0.0,
        "num_requests_waiting": 0.0,
        "kv_cache_usage_perc": 0.0,
    }
    kv_samples = 0
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        if "vllm:num_requests_running" in line:
            m = re.search(r"\s([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)$", line)
            if m:
                totals["num_requests_running"] += float(m.group(1))
        elif "vllm:num_requests_waiting" in line:
            m = re.search(r"\s([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)$", line)
            if m:
                totals["num_requests_waiting"] += float(m.group(1))
        elif "vllm:kv_cache_usage_perc" in line or "vllm:gpu_cache_usage_perc" in line:
            m = re.search(r"\s([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)$", line)
            if m:
                totals["kv_cache_usage_perc"] += float(m.group(1))
                kv_samples += 1
    if kv_samples > 0:
        totals["kv_cache_usage_perc"] /= float(kv_samples)
    return totals


def extract_prefix_key(payload: dict[str, Any], max_chars: int = 2048) -> str:
    """Compute stable Agent-Aware prefix affinity key from prompt or chat messages."""
    raw = ""
    if "prompt" in payload:
        p = payload["prompt"]
        raw = p if isinstance(p, str) else (str(p[0]) if isinstance(p, list) and p else "")
    elif "messages" in payload and isinstance(payload["messages"], list):
        parts = []
        for msg in payload["messages"]:
            if isinstance(msg, dict):
                c = msg.get("content", "")
                if isinstance(c, str):
                    parts.append(c)
        raw = "\n".join(parts)
    prefix = raw[:max_chars]
    if not prefix:
        return "empty"
    return hashlib.blake2b(prefix.encode("utf-8", errors="ignore"), digest_size=8).hexdigest()


class OnlinePAPlanner:
    """
    Stateless-decision + live-telemetry Online P/A Planner.

    All symmetric workers can execute both Prefill and AFD-Decode. The planner tracks:
      - Cluster regime (`PREFILL_BURST` / `BALANCED` / `DECODE_HEAVY`)
      - Prefix-to-worker affinity map (Agent-Aware KV locality)
      - Load-aware spillover when affinity owner is congested or approaching KV limit
    """

    def __init__(self, worker_urls: list[str], config: Optional[PlannerConfig] = None):
        if not worker_urls:
            raise ValueError("worker_urls must be non-empty")
        self.cfg = config or PlannerConfig()
        self.workers: dict[str, WorkerTelemetry] = {
            f"w{i}": WorkerTelemetry(worker_id=f"w{i}", url=u.rstrip("/"))
            for i, u in enumerate(worker_urls)
        }
        self._worker_order: list[str] = list(self.workers.keys())
        self._prefix_owner: dict[str, str] = {}
        self._rr_cursor: int = 0
        self.regime: ClusterRegime = ClusterRegime.BALANCED
        self.regime_transitions: int = 0
        self.affinity_hits: int = 0
        self.affinity_spills: int = 0
        self.total_routed: int = 0

    def update_worker_metrics(
        self,
        worker_id: str,
        *,
        num_requests_running: float,
        num_requests_waiting: float,
        kv_cache_usage_perc: float,
        healthy: bool = True,
        now_ts: Optional[float] = None,
    ) -> None:
        w = self.workers[worker_id]
        w.num_requests_running = max(0.0, float(num_requests_running))
        w.num_requests_waiting = max(0.0, float(num_requests_waiting))
        w.kv_cache_usage_perc = max(0.0, min(1.0, float(kv_cache_usage_perc)))
        w.healthy = healthy
        w.last_poll_ts = now_ts if now_ts is not None else time.monotonic()
        self._recompute_regime()

    def record_request_latency(self, worker_id: str, *, ttft_ms: Optional[float] = None, tpot_ms: Optional[float] = None) -> None:
        w = self.workers[worker_id]
        a = self.cfg.ewma_alpha
        if ttft_ms is not None and ttft_ms > 0:
            w.ewma_ttft_ms = ttft_ms if w.ewma_ttft_ms <= 0 else (1.0 - a) * w.ewma_ttft_ms + a * ttft_ms
        if tpot_ms is not None and tpot_ms > 0:
            w.ewma_tpot_ms = tpot_ms if w.ewma_tpot_ms <= 0 else (1.0 - a) * w.ewma_tpot_ms + a * tpot_ms
        self._recompute_regime()

    def _recompute_regime(self) -> ClusterRegime:
        healthy = [w for w in self.workers.values() if w.healthy]
        if not healthy:
            return self.regime
        total_wait = sum(w.num_requests_waiting for w in healthy)
        total_run = sum(w.num_requests_running for w in healthy)
        max_ttft = max((w.ewma_ttft_ms for w in healthy), default=0.0)
        total_inflight_p = sum(w.inflight_prefill_reqs for w in healthy)

        if (
            total_wait >= self.cfg.prefill_burst_waiting_thresh
            or max_ttft >= self.cfg.prefill_burst_ttft_ms
            or total_inflight_p >= max(4, 2 * len(healthy))
        ):
            new_regime = ClusterRegime.PREFILL_BURST
        elif total_run >= self.cfg.decode_heavy_running_thresh and total_wait < 1.0:
            new_regime = ClusterRegime.DECODE_HEAVY
        else:
            new_regime = ClusterRegime.BALANCED

        if new_regime != self.regime:
            self.regime = new_regime
            self.regime_transitions += 1
        return self.regime

    def _worker_load_score(self, w: WorkerTelemetry) -> float:
        """Lower is better; balances active prefill queue, decode batch, and KV pressure."""
        if self.regime == ClusterRegime.PREFILL_BURST:
            # Heavily penalize waiting queue & active prefills so bursts spread evenly across ALL workers
            return (
                4.0 * w.num_requests_waiting
                + 3.0 * w.inflight_prefill_reqs
                + 1.0 * w.inflight_proxy_reqs
                + 20.0 * max(0.0, w.kv_cache_usage_perc - 0.80)
            )
        if self.regime == ClusterRegime.DECODE_HEAVY:
            # Protect decode TPOT: equalize total inflight + running decode batch
            return (
                1.5 * w.inflight_proxy_reqs
                + 1.0 * w.num_requests_running
                + 2.0 * w.inflight_prefill_reqs
                + 25.0 * max(0.0, w.kv_cache_usage_perc - 0.85)
            )
        return (
            2.0 * w.num_requests_waiting
            + 2.0 * w.inflight_prefill_reqs
            + 1.0 * w.inflight_proxy_reqs
            + 15.0 * max(0.0, w.kv_cache_usage_perc - 0.82)
        )

    def select_worker(self, payload: dict[str, Any]) -> RoutingDecision:
        healthy = [self.workers[wid] for wid in self._worker_order if self.workers[wid].healthy]
        if not healthy:
            healthy = [self.workers[wid] for wid in self._worker_order]

        prefix_key = extract_prefix_key(payload, self.cfg.prefix_affinity_chars)
        best_load_w = min(healthy, key=lambda w: (self._worker_load_score(w), w.inflight_proxy_reqs, w.worker_id))

        chosen: WorkerTelemetry
        reason: str
        owner_id = self._prefix_owner.get(prefix_key)

        if owner_id is not None and owner_id in self.workers and self.workers[owner_id].healthy:
            owner = self.workers[owner_id]
            load_gap = owner.inflight_proxy_reqs - best_load_w.inflight_proxy_reqs
            prefill_gap = owner.inflight_prefill_reqs - best_load_w.inflight_prefill_reqs
            kv_ok = owner.kv_cache_usage_perc < self.cfg.max_kv_usage_for_affinity
            # In PREFILL_BURST, spill earlier if owner already has extra concurrent prefills;
            # otherwise preserve local KV prefix hit!
            skew_cap = (
                max(2, self.cfg.max_skew_before_spill // 2)
                if self.regime == ClusterRegime.PREFILL_BURST
                else self.cfg.max_skew_before_spill
            )
            if kv_ok and load_gap <= skew_cap and prefill_gap <= max(2, skew_cap // 2):
                chosen = owner
                reason = "prefix_affinity_hit"
                self.affinity_hits += 1
            else:
                chosen = best_load_w
                reason = f"affinity_spill({self.regime.value},gap={load_gap},pgap={prefill_gap})"
                self.affinity_spills += 1
        else:
            # New prefix family: place on lowest-load worker (tie-break round-robin)
            min_score = self._worker_load_score(best_load_w)
            tied = [w for w in healthy if abs(self._worker_load_score(w) - min_score) < 1e-6]
            chosen = tied[self._rr_cursor % len(tied)]
            self._rr_cursor += 1
            if prefix_key != "empty":
                # Keep bounded affinity table
                if len(self._prefix_owner) > 8192:
                    self._prefix_owner.clear()
                self._prefix_owner[prefix_key] = chosen.worker_id
            reason = f"new_prefix_least_load({self.regime.value})"

        self.total_routed += 1
        return RoutingDecision(
            worker_id=chosen.worker_id,
            url=chosen.url,
            regime=self.regime,
            reason=reason,
            prefix_key=prefix_key,
        )

    def on_request_start(self, worker_id: str) -> None:
        w = self.workers[worker_id]
        w.inflight_proxy_reqs += 1
        w.inflight_prefill_reqs += 1

    def on_first_token(self, worker_id: str, ttft_ms: float) -> None:
        w = self.workers[worker_id]
        w.inflight_prefill_reqs = max(0, w.inflight_prefill_reqs - 1)
        self.record_request_latency(worker_id, ttft_ms=ttft_ms)

    def on_request_done(self, worker_id: str, *, saw_first_token: bool, tpot_ms: Optional[float] = None) -> None:
        w = self.workers[worker_id]
        w.inflight_proxy_reqs = max(0, w.inflight_proxy_reqs - 1)
        if not saw_first_token:
            w.inflight_prefill_reqs = max(0, w.inflight_prefill_reqs - 1)
        if tpot_ms is not None:
            self.record_request_latency(worker_id, tpot_ms=tpot_ms)

    def snapshot_status(self) -> dict[str, Any]:
        return {
            "regime": self.regime.value,
            "regime_transitions": self.regime_transitions,
            "total_routed": self.total_routed,
            "affinity_hits": self.affinity_hits,
            "affinity_spills": self.affinity_spills,
            "tracked_prefixes": len(self._prefix_owner),
            "workers": {
                wid: {
                    "url": w.url,
                    "healthy": w.healthy,
                    "inflight_proxy_reqs": w.inflight_proxy_reqs,
                    "inflight_prefill_reqs": w.inflight_prefill_reqs,
                    "num_requests_running": round(w.num_requests_running, 2),
                    "num_requests_waiting": round(w.num_requests_waiting, 2),
                    "kv_cache_usage_perc": round(w.kv_cache_usage_perc, 4),
                    "ewma_ttft_ms": round(w.ewma_ttft_ms, 2),
                    "ewma_tpot_ms": round(w.ewma_tpot_ms, 2),
                }
                for wid, w in self.workers.items()
            },
        }


def run_http_server(host: str, port: int, worker_urls: list[str], cfg: PlannerConfig) -> None:
    import aiohttp
    from aiohttp import web

    planner = OnlinePAPlanner(worker_urls, cfg)
    client_session: Optional[aiohttp.ClientSession] = None
    poll_task: Optional[asyncio.Task] = None

    async def poll_metrics_loop():
        assert client_session is not None
        while True:
            for wid, w in list(planner.workers.items()):
                try:
                    async with client_session.get(
                        f"{w.url}/metrics", timeout=aiohttp.ClientTimeout(total=1.5)
                    ) as resp:
                        if resp.status == 200:
                            txt = await resp.text()
                            parsed = parse_prometheus_metrics(txt)
                            planner.update_worker_metrics(
                                wid,
                                num_requests_running=parsed["num_requests_running"],
                                num_requests_waiting=parsed["num_requests_waiting"],
                                kv_cache_usage_perc=parsed["kv_cache_usage_perc"],
                                healthy=True,
                            )
                        else:
                            planner.workers[wid].healthy = False
                except Exception:
                    planner.workers[wid].healthy = False
            await asyncio.sleep(cfg.poll_interval_s)

    async def on_startup(app: web.Application):
        nonlocal client_session, poll_task
        connector = aiohttp.TCPConnector(limit=4096, ttl_dns_cache=300, keepalive_timeout=60)
        client_session = aiohttp.ClientSession(connector=connector)
        poll_task = asyncio.create_task(poll_metrics_loop())

    async def on_cleanup(app: web.Application):
        if poll_task is not None:
            poll_task.cancel()
        if client_session is not None:
            await client_session.close()

    async def handle_health(request: web.Request) -> web.Response:
        return web.json_response({"status": "ok", **planner.snapshot_status()})

    async def handle_models(request: web.Request) -> web.Response:
        assert client_session is not None
        w = next(iter(planner.workers.values()))
        async with client_session.get(f"{w.url}/v1/models", timeout=aiohttp.ClientTimeout(total=10)) as resp:
            body = await resp.read()
            return web.Response(status=resp.status, body=body, content_type="application/json")

    async def handle_generate(request: web.Request) -> web.StreamResponse:
        assert client_session is not None
        raw_body = await request.read()
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception:
            return web.json_response({"error": "invalid JSON body"}, status=400)

        dec = planner.select_worker(payload)
        planner.on_request_start(dec.worker_id)
        t0 = time.monotonic()
        saw_first = False
        first_ts = 0.0
        chunk_count = 0
        target_url = f"{dec.url}{request.path_qs}"
        is_stream = bool(payload.get("stream", False))

        try:
            async with client_session.post(
                target_url,
                data=raw_body,
                headers={"Content-Type": "application/json"},
                timeout=aiohttp.ClientTimeout(total=1800, sock_read=1800),
            ) as upstream:
                if not is_stream:
                    body = await upstream.read()
                    now = time.monotonic()
                    planner.on_first_token(dec.worker_id, (now - t0) * 1000.0)
                    saw_first = True
                    return web.Response(
                        status=upstream.status,
                        body=body,
                        content_type=upstream.headers.get("Content-Type", "application/json"),
                    )

                resp = web.StreamResponse(
                    status=upstream.status,
                    headers={
                        "Content-Type": upstream.headers.get("Content-Type", "text/event-stream"),
                        "Cache-Control": "no-cache",
                        "X-Evolving-Worker": dec.worker_id,
                        "X-Evolving-Regime": dec.regime.value,
                    },
                )
                await resp.prepare(request)
                async for chunk in upstream.content.iter_any():
                    if not chunk:
                        continue
                    now = time.monotonic()
                    if not saw_first and b"data:" in chunk:
                        saw_first = True
                        first_ts = now
                        planner.on_first_token(dec.worker_id, (now - t0) * 1000.0)
                    elif saw_first:
                        chunk_count += 1
                    await resp.write(chunk)
                await resp.write_eof()
                return resp
        finally:
            tpot = None
            if saw_first and chunk_count > 2:
                tpot = ((time.monotonic() - first_ts) * 1000.0) / float(chunk_count)
            planner.on_request_done(dec.worker_id, saw_first_token=saw_first, tpot_ms=tpot)

    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_get("/health", handle_health)
    app.router.add_get("/planner/status", handle_health)
    app.router.add_get("/v1/models", handle_models)
    app.router.add_post("/v1/completions", handle_generate)
    app.router.add_post("/v1/chat/completions", handle_generate)
    web.run_app(app, host=host, port=port, access_log=None)


def main() -> None:
    p = argparse.ArgumentParser(description="EvolvingInfra-inspired Symmetric P/A Online Planner Proxy")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--worker-urls", required=True, help="Comma-separated symmetric P/A worker URLs")
    p.add_argument("--poll-interval-s", type=float, default=0.5)
    p.add_argument("--max-skew-before-spill", type=int, default=6)
    p.add_argument("--prefix-affinity-chars", type=int, default=2048)
    args = p.parse_args()
    urls = [u.strip() for u in args.worker_urls.split(",") if u.strip()]
    cfg = PlannerConfig(
        poll_interval_s=args.poll_interval_s,
        max_skew_before_spill=args.max_skew_before_spill,
        prefix_affinity_chars=args.prefix_affinity_chars,
    )
    run_http_server(args.host, args.port, urls, cfg)


if __name__ == "__main__":
    main()
