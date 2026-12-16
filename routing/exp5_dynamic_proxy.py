#!/usr/bin/env python3
"""Exp-5 Dynamic Token-Budget Overflow & Scheme-C Dual-SLA Proxy.

Upgrades Round 1 `exp4_overflow_proxy.py` with two scheduling modes:
1. `dynamic_overflow` (Campaign 1 / Exp-5):
   Replaces static `pd_prefill_inflight < 68` with real-time Token-Budget
   tracking of P0/P1 inflight prompt tokens + D-side concurrency/KV pressure:
   - Tracks `pd_prefill_inflight` and `pd_prefill_tokens` from dispatch until
     the first response chunk arrives (when PD prefill + RDMA completes).
   - Tracks `d_inflight_requests` and `d_inflight_tokens` across ALL active
     requests (both PD and Direct) until full stream EOF/completion, plus
     optional asynchronous Prometheus scraping of D-side `kv_cache_usage_perc`
     and `num_requests_waiting`.
   - Dynamically scales the effective PD token budget according to D-side
     pressure: when D-side is heavily loaded, protects D decode TPOT (<20ms
     SLO) by allowing PD to absorb up to `high_pressure_scale` of the budget;
     when D-side has spare headroom, tightens PD budget (`low_pressure_scale`)
     to spill bursts early to Direct (ffn-0).

2. `dual_sla` (Campaign 4 / Scheme C Dual-Pool Multi-SLA Routing):
   Routes between a Fast pool (`fast_url`, e.g., ffn-0 fast decode/PD) and a
   Bulk/Slow large-KV pool (`bulk_url`, e.g., attn-1 4A+4F AFD):
   - Honors `X-SLA-Tier: fast|vip` and `X-SLA-Tier: bulk|slow|batch` headers.
   - Automatically offloads long-context prompts (`> fast_max_prompt_tokens`)
     and fast-pool load overflows (concurrency, token budget, or live KV
     pressure) to `bulk_url`, keeping VIP traffic isolated on `fast_url`.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any

try:
    import aiohttp
    from aiohttp import web
except ImportError:  # pragma: no cover - allows unit tests without aiohttp installed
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
    """Estimate prompt token count from an OpenAI completions/chat JSON payload.

    Handles exact token-ID arrays (`list[int]`), string `prompt`, batched
    prompts, and `messages` arrays without requiring a heavy tokenizer.
    """
    if not isinstance(payload, dict):
        return 1024

    explicit_hint = payload.get("_est_prompt_tokens")
    if isinstance(explicit_hint, (int, float)) and explicit_hint > 0:
        return int(explicit_hint)

    cpt = max(1.0, float(chars_per_token))
    prompt = payload.get("prompt")
    if prompt is not None:
        if isinstance(prompt, list):
            if not prompt:
                return 1
            if all(isinstance(x, int) for x in prompt):
                return len(prompt)
            total_chars = sum(len(str(x)) for x in prompt)
            return max(1, int(math.ceil(total_chars / cpt)))
        return max(1, int(math.ceil(len(str(prompt)) / cpt)))

    messages = payload.get("messages")
    if isinstance(messages, list) and messages:
        total_chars = 0
        for msg in messages:
            if not isinstance(msg, dict):
                total_chars += len(str(msg))
                continue
            content = msg.get("content", "")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict):
                        total_chars += len(str(part.get("text", "")))
                    else:
                        total_chars += len(str(part))
            else:
                total_chars += len(str(content))
            total_chars += 16  # role/chat template overhead
        return max(1, int(math.ceil(total_chars / cpt)))

    return 1024


def extract_request_metadata(
    body: bytes,
    headers: Any,
    *,
    chars_per_token: float = 3.8,
) -> tuple[int, bool, str | None]:
    """Parse `(est_prompt_tokens, is_warmup, sla_tier)` from request body & headers."""
    sla_tier: str | None = None
    if headers is not None:
        raw_tier = headers.get("X-SLA-Tier") or headers.get("x-sla-tier")
        if raw_tier:
            norm = str(raw_tier).strip().lower()
            if norm in ("fast", "vip", "priority", "p0"):
                sla_tier = "fast"
            elif norm in ("bulk", "slow", "batch", "overflow", "p1"):
                sla_tier = "bulk"

    is_warmup = False
    est_tokens = 1024
    if body:
        try:
            payload = json.loads(body)
            if isinstance(payload, dict):
                est_tokens = estimate_prompt_tokens(payload, chars_per_token=chars_per_token)
                max_toks = payload.get("max_tokens")
                if max_toks is None:
                    max_toks = payload.get("max_completion_tokens")
                if max_toks is not None and int(max_toks) <= 16:
                    is_warmup = True
                if sla_tier is None and isinstance(payload.get("sla_tier"), str):
                    norm = payload["sla_tier"].strip().lower()
                    if norm in ("fast", "vip"):
                        sla_tier = "fast"
                    elif norm in ("bulk", "slow", "batch"):
                        sla_tier = "bulk"
        except Exception:
            est_tokens = max(1, int(math.ceil(len(body) / max(1.0, chars_per_token))))

    return est_tokens, is_warmup, sla_tier


def parse_vllm_metrics(text: str) -> dict[str, float]:
    """Extract KV cache usage, waiting, and running counts from Prometheus text.

    When multiple lines exist (e.g. multi-DP engine metrics), takes max KV usage
    and sum of waiting/running counts.
    """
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
class DynamicProxyConfig:
    mode: str = "dynamic_overflow"  # "dynamic_overflow" | "dual_sla"

    # Endpoints for dynamic_overflow mode
    pd_url: str = "http://192.0.2.11:8000"
    direct_url: str = "http://192.0.2.21:8200"

    # Endpoints for dual_sla mode (Scheme C)
    fast_url: str = "http://192.0.2.21:8200"
    bulk_url: str = "http://192.0.2.12:8200"

    # Dynamic Token-Budget & concurrency caps for PD prefill (P0/P1 + RDMA)
    max_pd_prefill_tokens: int = 4_400_000
    max_pd_prefill_inflight: int = 80
    hard_max_pd_prefill_tokens: int = 6_000_000
    hard_max_pd_prefill_inflight: int = 112

    # D-side pressure calibration
    max_d_inflight: int = 160
    d_low_watermark: float = 0.40
    d_high_watermark: float = 0.80
    low_pressure_budget_scale: float = 0.85
    high_pressure_budget_scale: float = 1.25
    d_kv_high_watermark: float = 0.85
    d_waiting_cap: int = 24
    chars_per_token: float = 3.8
    warmup_pd_interval: int = 4

    # Dual-SLA (Scheme C) limits
    fast_max_inflight: int = 96
    fast_max_tokens: int = 6_000_000
    fast_max_prompt_tokens: int = 65536
    fast_kv_watermark: float = 0.85
    fast_vip_hard_inflight: int = 160
    fast_allow_vip_spill: bool = False
    warmup_fast_interval: int = 2

    # Optional Prometheus polling for live KV / waiting pressure
    d_metrics_urls: tuple[str, ...] = ()
    fast_metrics_urls: tuple[str, ...] = ()
    metrics_poll_interval_s: float = 0.5


@dataclass
class RequestLease:
    """Tracks inflight slot & token reservations for one request until release."""

    target_url: str
    pool: str  # "pd" | "direct" | "fast" | "bulk"
    route_reason: str
    est_tokens: int
    is_warmup: bool
    sla_tier: str | None
    tracks_pd_prefill: bool
    tracks_d_decode: bool
    tracks_fast_pool: bool
    tracks_bulk_pool: bool
    prefill_released: bool = False
    total_released: bool = False


@dataclass
class LiveMetricsSnapshot:
    kv_cache_usage: float = 0.0
    num_waiting: float = 0.0
    num_running: float = 0.0
    updated_at: float = 0.0


class DynamicOverflowProxy:
    """Async HTTP/SSE proxy for Token-Budget Dynamic Overflow & Scheme C Dual-SLA."""

    def __init__(self, config: DynamicProxyConfig) -> None:
        if config.mode not in ("dynamic_overflow", "dual_sla"):
            raise ValueError(f"Unsupported proxy mode={config.mode!r}")
        self.config = config
        self.pd_url = config.pd_url.rstrip("/")
        self.direct_url = config.direct_url.rstrip("/")
        self.fast_url = config.fast_url.rstrip("/")
        self.bulk_url = config.bulk_url.rstrip("/")

        self.lock = asyncio.Lock()

        # Live inflight counters (always updated under self.lock)
        self.pd_prefill_inflight = 0
        self.pd_prefill_tokens = 0
        self.d_inflight_requests = 0
        self.d_inflight_tokens = 0
        self.fast_inflight = 0
        self.fast_inflight_tokens = 0
        self.bulk_inflight = 0
        self.bulk_inflight_tokens = 0
        self._warmup_seq = 0

        self.d_live_metrics = LiveMetricsSnapshot()
        self.fast_live_metrics = LiveMetricsSnapshot()

        self.stats: dict[str, Any] = {
            "pd_requests": 0,
            "direct_requests": 0,
            "fast_requests": 0,
            "bulk_requests": 0,
            "sla_fast_requests": 0,
            "sla_bulk_requests": 0,
            "sla_default_requests": 0,
            "warmup_pd": 0,
            "warmup_direct": 0,
            "warmup_fast": 0,
            "warmup_bulk": 0,
            "pd_errors": 0,
            "direct_errors": 0,
            "fast_errors": 0,
            "bulk_errors": 0,
            "overflow_token_budget": 0,
            "overflow_concurrency_cap": 0,
            "overflow_fast_load": 0,
            "overflow_long_context": 0,
            "max_pd_prefill_inflight_seen": 0,
            "max_pd_prefill_tokens_seen": 0,
            "max_d_inflight_seen": 0,
            "max_fast_inflight_seen": 0,
            "max_bulk_inflight_seen": 0,
        }

        self.session: aiohttp.ClientSession | None = None
        self._poller_task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        if aiohttp is None:
            raise RuntimeError("aiohttp is required to start DynamicOverflowProxy")
        connector = aiohttp.TCPConnector(limit=2048, limit_per_host=1024, enable_cleanup_closed=True)
        timeout = aiohttp.ClientTimeout(total=900, sock_connect=30, sock_read=600)
        self.session = aiohttp.ClientSession(connector=connector, timeout=timeout)
        if self.config.d_metrics_urls or self.config.fast_metrics_urls:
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

    async def _scrape_urls(self, urls: tuple[str, ...]) -> LiveMetricsSnapshot | None:
        assert self.session is not None
        kv_max = 0.0
        wait_sum = 0.0
        run_sum = 0.0
        got_any = False
        for url in urls:
            try:
                async with self.session.get(
                    url, timeout=aiohttp.ClientTimeout(total=2.0)
                ) as resp:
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
        return LiveMetricsSnapshot(
            kv_cache_usage=kv_max,
            num_waiting=wait_sum,
            num_running=run_sum,
            updated_at=time.monotonic(),
        )

    async def _metrics_poll_loop(self) -> None:
        interval = max(0.1, float(self.config.metrics_poll_interval_s))
        while True:
            try:
                if self.config.d_metrics_urls:
                    snap = await self._scrape_urls(self.config.d_metrics_urls)
                    if snap is not None:
                        async with self.lock:
                            self.d_live_metrics = snap
                if self.config.fast_metrics_urls:
                    snap = await self._scrape_urls(self.config.fast_metrics_urls)
                    if snap is not None:
                        async with self.lock:
                            self.fast_live_metrics = snap
            except asyncio.CancelledError:
                raise
            except Exception:
                pass
            await asyncio.sleep(interval)

    def update_live_metrics(
        self,
        *,
        d_kv_usage: float | None = None,
        d_waiting: float | None = None,
        fast_kv_usage: float | None = None,
        fast_waiting: float | None = None,
    ) -> None:
        """Update live Prometheus metrics snapshots synchronously (useful for tests/hooks)."""
        now = time.monotonic()
        if d_kv_usage is not None:
            self.d_live_metrics.kv_cache_usage = max(0.0, min(1.0, float(d_kv_usage)))
            self.d_live_metrics.updated_at = now
        if d_waiting is not None:
            self.d_live_metrics.num_waiting = max(0.0, float(d_waiting))
            self.d_live_metrics.updated_at = now
        if fast_kv_usage is not None:
            self.fast_live_metrics.kv_cache_usage = max(0.0, min(1.0, float(fast_kv_usage)))
            self.fast_live_metrics.updated_at = now
        if fast_waiting is not None:
            self.fast_live_metrics.num_waiting = max(0.0, float(fast_waiting))
            self.fast_live_metrics.updated_at = now

    def _compute_d_pressure_locked(self) -> float:
        cfg = self.config
        ratios = [self.d_inflight_requests / max(1, cfg.max_d_inflight)]
        if self.d_live_metrics.updated_at > 0.0:
            ratios.append(
                self.d_live_metrics.kv_cache_usage / max(1e-6, cfg.d_kv_high_watermark)
            )
            ratios.append(self.d_live_metrics.num_waiting / max(1, cfg.d_waiting_cap))
        return max(ratios)

    def _effective_pd_budgets_locked(self) -> tuple[int, int, float]:
        """Compute `(effective_token_budget, effective_req_cap, d_pressure)`."""
        cfg = self.config
        d_pressure = self._compute_d_pressure_locked()
        if d_pressure >= cfg.d_high_watermark:
            scale = cfg.high_pressure_budget_scale
        elif d_pressure <= cfg.d_low_watermark:
            scale = cfg.low_pressure_budget_scale
        else:
            frac = (d_pressure - cfg.d_low_watermark) / max(
                1e-6, cfg.d_high_watermark - cfg.d_low_watermark
            )
            scale = cfg.low_pressure_budget_scale + frac * (
                cfg.high_pressure_budget_scale - cfg.low_pressure_budget_scale
            )

        eff_tokens = min(
            cfg.hard_max_pd_prefill_tokens,
            max(1, int(round(cfg.max_pd_prefill_tokens * scale))),
        )
        eff_reqs = min(
            cfg.hard_max_pd_prefill_inflight,
            max(1, int(round(cfg.max_pd_prefill_inflight * scale))),
        )
        return eff_tokens, eff_reqs, d_pressure

    def _record_max_seen_locked(self) -> None:
        if self.pd_prefill_inflight > self.stats["max_pd_prefill_inflight_seen"]:
            self.stats["max_pd_prefill_inflight_seen"] = self.pd_prefill_inflight
        if self.pd_prefill_tokens > self.stats["max_pd_prefill_tokens_seen"]:
            self.stats["max_pd_prefill_tokens_seen"] = self.pd_prefill_tokens
        if self.d_inflight_requests > self.stats["max_d_inflight_seen"]:
            self.stats["max_d_inflight_seen"] = self.d_inflight_requests
        if self.fast_inflight > self.stats["max_fast_inflight_seen"]:
            self.stats["max_fast_inflight_seen"] = self.fast_inflight
        if self.bulk_inflight > self.stats["max_bulk_inflight_seen"]:
            self.stats["max_bulk_inflight_seen"] = self.bulk_inflight

    async def acquire_route(self, body: bytes, headers: Any = None) -> RequestLease:
        """Select upstream pool atomically and reserve inflight request/token budgets."""
        cfg = self.config
        est_tokens, is_warmup, sla_tier = extract_request_metadata(
            body, headers, chars_per_token=cfg.chars_per_token
        )

        async with self.lock:
            if cfg.mode == "dual_sla":
                lease = self._choose_dual_sla_locked(est_tokens, is_warmup, sla_tier)
            else:
                lease = self._choose_dynamic_overflow_locked(est_tokens, is_warmup, sla_tier)
            self._record_max_seen_locked()
            return lease

    def _choose_dynamic_overflow_locked(
        self, est_tokens: int, is_warmup: bool, sla_tier: str | None
    ) -> RequestLease:
        cfg = self.config
        if is_warmup:
            seq = self._warmup_seq
            self._warmup_seq += 1
            if seq % max(1, cfg.warmup_pd_interval) == 0:
                self.stats["warmup_pd"] += 1
                self.pd_prefill_inflight += 1
                self.pd_prefill_tokens += est_tokens
                self.d_inflight_requests += 1
                self.d_inflight_tokens += est_tokens
                return RequestLease(
                    target_url=self.pd_url,
                    pool="pd",
                    route_reason="warmup_pd",
                    est_tokens=est_tokens,
                    is_warmup=True,
                    sla_tier=sla_tier,
                    tracks_pd_prefill=True,
                    tracks_d_decode=True,
                    tracks_fast_pool=False,
                    tracks_bulk_pool=False,
                )
            self.stats["warmup_direct"] += 1
            self.d_inflight_requests += 1
            self.d_inflight_tokens += est_tokens
            return RequestLease(
                target_url=self.direct_url,
                pool="direct",
                route_reason="warmup_direct",
                est_tokens=est_tokens,
                is_warmup=True,
                sla_tier=sla_tier,
                tracks_pd_prefill=False,
                tracks_d_decode=True,
                tracks_fast_pool=False,
                tracks_bulk_pool=False,
            )

        eff_tokens, eff_reqs, _ = self._effective_pd_budgets_locked()
        under_req_cap = self.pd_prefill_inflight < eff_reqs
        # Always allow at least 1 inflight request on PD even if a single prompt > eff_tokens
        under_tok_cap = (
            self.pd_prefill_inflight == 0
            or (self.pd_prefill_tokens + est_tokens) <= eff_tokens
        )

        if under_req_cap and under_tok_cap:
            self.pd_prefill_inflight += 1
            self.pd_prefill_tokens += est_tokens
            self.d_inflight_requests += 1
            self.d_inflight_tokens += est_tokens
            self.stats["pd_requests"] += 1
            return RequestLease(
                target_url=self.pd_url,
                pool="pd",
                route_reason="pd_budget_ok",
                est_tokens=est_tokens,
                is_warmup=False,
                sla_tier=sla_tier,
                tracks_pd_prefill=True,
                tracks_d_decode=True,
                tracks_fast_pool=False,
                tracks_bulk_pool=False,
            )

        if not under_tok_cap:
            reason = "overflow_token_budget"
            self.stats["overflow_token_budget"] += 1
        else:
            reason = "overflow_concurrency_cap"
            self.stats["overflow_concurrency_cap"] += 1

        self.stats["direct_requests"] += 1
        self.d_inflight_requests += 1
        self.d_inflight_tokens += est_tokens
        return RequestLease(
            target_url=self.direct_url,
            pool="direct",
            route_reason=reason,
            est_tokens=est_tokens,
            is_warmup=False,
            sla_tier=sla_tier,
            tracks_pd_prefill=False,
            tracks_d_decode=True,
            tracks_fast_pool=False,
            tracks_bulk_pool=False,
        )

    def _choose_dual_sla_locked(
        self, est_tokens: int, is_warmup: bool, sla_tier: str | None
    ) -> RequestLease:
        cfg = self.config
        if is_warmup:
            seq = self._warmup_seq
            self._warmup_seq += 1
            if seq % max(1, cfg.warmup_fast_interval) == 0:
                self.stats["warmup_fast"] += 1
                self.fast_inflight += 1
                self.fast_inflight_tokens += est_tokens
                return RequestLease(
                    target_url=self.fast_url,
                    pool="fast",
                    route_reason="warmup_fast",
                    est_tokens=est_tokens,
                    is_warmup=True,
                    sla_tier=sla_tier,
                    tracks_pd_prefill=False,
                    tracks_d_decode=False,
                    tracks_fast_pool=True,
                    tracks_bulk_pool=False,
                )
            self.stats["warmup_bulk"] += 1
            self.bulk_inflight += 1
            self.bulk_inflight_tokens += est_tokens
            return RequestLease(
                target_url=self.bulk_url,
                pool="bulk",
                route_reason="warmup_bulk",
                est_tokens=est_tokens,
                is_warmup=True,
                sla_tier=sla_tier,
                tracks_pd_prefill=False,
                tracks_d_decode=False,
                tracks_fast_pool=False,
                tracks_bulk_pool=True,
            )

        if sla_tier == "fast":
            self.stats["sla_fast_requests"] += 1
        elif sla_tier == "bulk":
            self.stats["sla_bulk_requests"] += 1
        else:
            self.stats["sla_default_requests"] += 1

        fast_kv_hot = (
            self.fast_live_metrics.updated_at > 0.0
            and self.fast_live_metrics.kv_cache_usage >= cfg.fast_kv_watermark
        )
        fast_over_soft = (
            self.fast_inflight >= cfg.fast_max_inflight
            or (self.fast_inflight > 0 and (self.fast_inflight_tokens + est_tokens) > cfg.fast_max_tokens)
            or fast_kv_hot
        )

        if sla_tier == "bulk":
            route_to_fast = False
            reason = "sla_bulk_header"
        elif sla_tier == "fast":
            if self.fast_inflight >= cfg.fast_vip_hard_inflight:
                route_to_fast = False
                reason = "vip_hard_overflow"
                self.stats["overflow_fast_load"] += 1
            elif cfg.fast_allow_vip_spill and fast_over_soft:
                route_to_fast = False
                reason = "vip_soft_overflow"
                self.stats["overflow_fast_load"] += 1
            else:
                route_to_fast = True
                reason = "sla_fast_header"
        else:
            if est_tokens > cfg.fast_max_prompt_tokens:
                route_to_fast = False
                reason = "long_context_bulk"
                self.stats["overflow_long_context"] += 1
            elif fast_over_soft:
                route_to_fast = False
                reason = "fast_pool_overflow"
                self.stats["overflow_fast_load"] += 1
            else:
                route_to_fast = True
                reason = "default_fast_pool"

        if route_to_fast:
            self.stats["fast_requests"] += 1
            self.fast_inflight += 1
            self.fast_inflight_tokens += est_tokens
            return RequestLease(
                target_url=self.fast_url,
                pool="fast",
                route_reason=reason,
                est_tokens=est_tokens,
                is_warmup=False,
                sla_tier=sla_tier,
                tracks_pd_prefill=False,
                tracks_d_decode=False,
                tracks_fast_pool=True,
                tracks_bulk_pool=False,
            )

        self.stats["bulk_requests"] += 1
        self.bulk_inflight += 1
        self.bulk_inflight_tokens += est_tokens
        return RequestLease(
            target_url=self.bulk_url,
            pool="bulk",
            route_reason=reason,
            est_tokens=est_tokens,
            is_warmup=False,
            sla_tier=sla_tier,
            tracks_pd_prefill=False,
            tracks_d_decode=False,
            tracks_fast_pool=False,
            tracks_bulk_pool=True,
        )

    async def release_prefill(self, lease: RequestLease) -> None:
        """Release PD prefill token/req reservation once first chunk arrives."""
        if lease.prefill_released or not lease.tracks_pd_prefill:
            lease.prefill_released = True
            return
        async with self.lock:
            if not lease.prefill_released and lease.tracks_pd_prefill:
                self.pd_prefill_inflight = max(0, self.pd_prefill_inflight - 1)
                self.pd_prefill_tokens = max(0, self.pd_prefill_tokens - lease.est_tokens)
                lease.prefill_released = True

    async def release_all(self, lease: RequestLease) -> None:
        """Idempotently release all remaining reservations on completion/error/cancel."""
        if lease.total_released and lease.prefill_released:
            return
        async with self.lock:
            if not lease.prefill_released and lease.tracks_pd_prefill:
                self.pd_prefill_inflight = max(0, self.pd_prefill_inflight - 1)
                self.pd_prefill_tokens = max(0, self.pd_prefill_tokens - lease.est_tokens)
                lease.prefill_released = True
            if not lease.total_released:
                if lease.tracks_d_decode:
                    self.d_inflight_requests = max(0, self.d_inflight_requests - 1)
                    self.d_inflight_tokens = max(0, self.d_inflight_tokens - lease.est_tokens)
                if lease.tracks_fast_pool:
                    self.fast_inflight = max(0, self.fast_inflight - 1)
                    self.fast_inflight_tokens = max(0, self.fast_inflight_tokens - lease.est_tokens)
                if lease.tracks_bulk_pool:
                    self.bulk_inflight = max(0, self.bulk_inflight - 1)
                    self.bulk_inflight_tokens = max(0, self.bulk_inflight_tokens - lease.est_tokens)
                lease.total_released = True

    async def snapshot_stats(self) -> dict[str, Any]:
        async with self.lock:
            eff_tokens, eff_reqs, d_pressure = self._effective_pd_budgets_locked()
            return {
                "mode": self.config.mode,
                **self.stats,
                "pd_prefill_inflight": self.pd_prefill_inflight,
                "pd_prefill_tokens": self.pd_prefill_tokens,
                "effective_pd_prefill_tokens": eff_tokens,
                "effective_pd_prefill_inflight": eff_reqs,
                "d_inflight_requests": self.d_inflight_requests,
                "d_inflight_tokens": self.d_inflight_tokens,
                "d_pressure": round(d_pressure, 4),
                "d_live_kv_usage": round(self.d_live_metrics.kv_cache_usage, 4),
                "d_live_waiting": self.d_live_metrics.num_waiting,
                "fast_inflight": self.fast_inflight,
                "fast_inflight_tokens": self.fast_inflight_tokens,
                "fast_live_kv_usage": round(self.fast_live_metrics.kv_cache_usage, 4),
                "bulk_inflight": self.bulk_inflight,
                "bulk_inflight_tokens": self.bulk_inflight_tokens,
            }

    async def reset_stats(self) -> None:
        async with self.lock:
            for k in self.stats:
                self.stats[k] = 0
            self._warmup_seq = 0

    async def handle_forward(self, request: web.Request) -> web.StreamResponse:
        assert self.session is not None
        if request.path in ("/stats", "/proxy_stats"):
            return self._json_response(await self.snapshot_stats())
        if request.path == "/reset_stats" and request.method == "POST":
            await self.reset_stats()
            return self._json_response({"ok": True})
        if request.path == "/health":
            return self._json_response({"status": "ok", "mode": self.config.mode})

        body = await request.read()
        is_inference_post = (
            request.path in ("/v1/completions", "/v1/chat/completions")
            and request.method == "POST"
        )
        lease: RequestLease | None = None
        if is_inference_post:
            lease = await self.acquire_route(body, request.headers)
            target_base = lease.target_url
            pool = lease.pool
        else:
            target_base = self.fast_url if self.config.mode == "dual_sla" else self.direct_url
            pool = "fast" if self.config.mode == "dual_sla" else "direct"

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
                resp = self._stream_response(status=upstream.status, headers=resp_headers)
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

    @staticmethod
    def _json_response(data: dict[str, Any]) -> Any:
        if web is None:
            return {"status": 200, "json": data}
        return web.json_response(data)

    @staticmethod
    def _stream_response(*, status: int, headers: dict[str, str]) -> Any:
        if web is None:
            raise RuntimeError("aiohttp.web is required for streaming responses")
        return web.StreamResponse(status=status, headers=headers)


def create_app(proxy: DynamicOverflowProxy) -> web.Application:
    if web is None:
        raise RuntimeError("aiohttp is required to create web.Application")
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.router.add_route("*", "/{tail:.*}", proxy.handle_forward)
    return app


async def run_server(args: argparse.Namespace) -> None:
    config = DynamicProxyConfig(
        mode=args.mode,
        pd_url=args.pd_url,
        direct_url=args.direct_url,
        fast_url=args.fast_url,
        bulk_url=args.bulk_url,
        max_pd_prefill_tokens=args.max_pd_prefill_tokens,
        max_pd_prefill_inflight=args.max_pd_prefill_inflight,
        hard_max_pd_prefill_tokens=args.hard_max_pd_prefill_tokens,
        hard_max_pd_prefill_inflight=args.hard_max_pd_prefill_inflight,
        max_d_inflight=args.max_d_inflight,
        d_low_watermark=args.d_low_watermark,
        d_high_watermark=args.d_high_watermark,
        low_pressure_budget_scale=args.low_pressure_budget_scale,
        high_pressure_budget_scale=args.high_pressure_budget_scale,
        d_kv_high_watermark=args.d_kv_high_watermark,
        d_waiting_cap=args.d_waiting_cap,
        chars_per_token=args.chars_per_token,
        fast_max_inflight=args.fast_max_inflight,
        fast_max_tokens=args.fast_max_tokens,
        fast_max_prompt_tokens=args.fast_max_prompt_tokens,
        fast_kv_watermark=args.fast_kv_watermark,
        fast_vip_hard_inflight=args.fast_vip_hard_inflight,
        fast_allow_vip_spill=args.fast_allow_vip_spill,
        d_metrics_urls=tuple(u for u in args.d_metrics_url if u),
        fast_metrics_urls=tuple(u for u in args.fast_metrics_url if u),
        metrics_poll_interval_s=args.metrics_poll_interval_s,
    )
    proxy = DynamicOverflowProxy(config)
    await proxy.start()
    app = create_app(proxy)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, args.host, args.port, backlog=1024)
    await site.start()
    print(
        f"EXP5_DYNAMIC_PROXY listening={args.host}:{args.port} mode={config.mode} "
        f"pd={proxy.pd_url} direct={proxy.direct_url} "
        f"fast={proxy.fast_url} bulk={proxy.bulk_url} "
        f"max_pd_prefill_tokens={config.max_pd_prefill_tokens} "
        f"max_pd_prefill_inflight={config.max_pd_prefill_inflight}",
        flush=True,
    )
    try:
        while True:
            await asyncio.sleep(3600)
    finally:
        await proxy.close()
        await runner.cleanup()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Exp-5 Dynamic Token-Budget & Dual-SLA Proxy")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--mode", choices=("dynamic_overflow", "dual_sla"), default="dynamic_overflow")

    p.add_argument("--pd-url", default="http://192.0.2.11:8000")
    p.add_argument("--direct-url", default="http://192.0.2.21:8200")
    p.add_argument("--fast-url", default="http://192.0.2.21:8200")
    p.add_argument("--bulk-url", default="http://192.0.2.12:8200")

    p.add_argument("--max-pd-prefill-tokens", type=int, default=4_400_000)
    p.add_argument("--max-pd-prefill-inflight", type=int, default=80)
    p.add_argument("--hard-max-pd-prefill-tokens", type=int, default=6_000_000)
    p.add_argument("--hard-max-pd-prefill-inflight", type=int, default=112)

    p.add_argument("--max-d-inflight", type=int, default=160)
    p.add_argument("--d-low-watermark", type=float, default=0.40)
    p.add_argument("--d-high-watermark", type=float, default=0.80)
    p.add_argument("--low-pressure-budget-scale", type=float, default=0.85)
    p.add_argument("--high-pressure-budget-scale", type=float, default=1.25)
    p.add_argument("--d-kv-high-watermark", type=float, default=0.85)
    p.add_argument("--d-waiting-cap", type=int, default=24)
    p.add_argument("--chars-per-token", type=float, default=3.8)

    p.add_argument("--fast-max-inflight", type=int, default=96)
    p.add_argument("--fast-max-tokens", type=int, default=6_000_000)
    p.add_argument("--fast-max-prompt-tokens", type=int, default=65536)
    p.add_argument("--fast-kv-watermark", type=float, default=0.85)
    p.add_argument("--fast-vip-hard-inflight", type=int, default=160)
    p.add_argument("--fast-allow-vip-spill", action="store_true")

    p.add_argument("--d-metrics-url", action="append", default=[])
    p.add_argument("--fast-metrics-url", action="append", default=[])
    p.add_argument("--metrics-poll-interval-s", type=float, default=0.5)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    asyncio.run(run_server(args))


if __name__ == "__main__":
    main()
