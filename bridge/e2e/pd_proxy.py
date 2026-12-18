# SPDX-License-Identifier: Apache-2.0
"""Scheme B DP7-aware Disaggregated PD Proxy (`ffn-0 DP7 P -> attn-0/attn-1 AFD D`).

Why this proxy is needed:
  - `atomesh --backend vllm` pairs `ffn-0` without sending `X-data-parallel-rank`,
    and `--dp-aware` only supports SGLang/ATOM (`/kv_transfer_info` returns 404 on
    vLLM). Consequently `ffn-0` routes requests across DP0..DP6 while `atomesh`
    always sends `engine_id=..._dp0`, stalling all non-DP0 requests.
  - `ffn-0` (`vllm 0.32.0`) exposes all 7 DP ranks on `http://192.0.2.19:8998/query`
    and honors `"X-data-parallel-rank": "<rank>"` on `:8100`.

This proxy:
  1. Queries `--bootstrap-url` (`/query`) at startup and refreshes periodically
     to maintain `{dp_rank: engine_id}` for `0..6`.
  2. Balances across all active DP ranks (`least_inflight` or `round_robin`) and
     across `--decode-url` endpoints (`attn-0:8200`, `attn-1:8200`).
  3. Sends a non-streaming `max_tokens=1` prefill request to `--prefill-url`
     with `"X-data-parallel-rank": dp_rank` and
     `kv_transfer_params={"do_remote_decode": True, "do_remote_prefill": False, "transfer_id": tid}`.
  4. Upon prefill completion, forwards the full request (preserving `stream`,
     `max_tokens`, etc.) to the selected decode URL with
     `kv_transfer_params={"do_remote_prefill": True, "do_remote_decode": False, "remote_bootstrap_addr": bootstrap_url, "remote_engine_id": engine_id, "transfer_id": tid}`
     and streams SSE/JSON verbatim back to the client.
"""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass, field
import hashlib
import json
import logging
import time
from types import SimpleNamespace
from typing import Any
import uuid

try:
    import aiohttp
    from aiohttp import web
except ImportError:  # pragma: no cover - allow unit-testing routing logic offline
    aiohttp = None  # type: ignore[assignment]
    web = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_HOP_BY_HOP_REQ_HEADERS = frozenset(
    {
        "host",
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "content-length",
        "x-data-parallel-rank",
    }
)
_HOP_BY_HOP_RESP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "content-length",
    }
)


@dataclass
class SchemeBProxyConfig:
    prefill_url: str = "http://127.0.0.1:8100"
    bootstrap_url: str = "http://127.0.0.1:8998"
    decode_urls: tuple[str, ...] = (
        "http://192.0.2.11:8200",
        "http://192.0.2.12:8201",
    )
    dp_policy: str = "least_inflight"  # least_inflight | round_robin
    decode_policy: str = "prefix_least_inflight"  # prefix_least_inflight | least_inflight | round_robin
    prefix_chars: int = 8192
    decode_max_skew_reqs: int = 8
    bootstrap_refresh_s: float = 15.0
    chars_per_token: float = 3.8
    request_timeout_s: float = 1800.0
    connector_limit: int = 2048
    connector_limit_per_host: int = 1024
    keepalive_timeout_s: float = 15.0
    max_reconnect_retries: int = 2
    static_bootstrap_map: dict[str, dict[str, Any]] = field(default_factory=dict)


def _reconnect_exceptions() -> tuple[type[BaseException], ...]:
    if aiohttp is None:
        return (OSError,)
    excs: list[type[BaseException]] = []
    for name in ("ServerDisconnectedError", "ClientOSError"):
        cls = getattr(aiohttp, name, None)
        if isinstance(cls, type) and issubclass(cls, BaseException):
            excs.append(cls)
    return tuple(excs) if excs else (OSError,)


def extract_prefix_key(req_json: dict[str, Any], *, prefix_chars: int = 8192) -> str:
    """Extract a stable prefix hash for routing shared prefixes to the same DP8 pool."""
    if prefix_chars <= 0:
        return ""
    prompt = req_json.get("prompt")
    if isinstance(prompt, str) and prompt:
        raw = prompt[:prefix_chars].encode("utf-8", errors="ignore")
        return hashlib.blake2b(raw, digest_size=8).hexdigest()
    if isinstance(prompt, list) and prompt:
        if all(isinstance(x, int) for x in prompt):
            tok_slice = prompt[: max(1, prefix_chars // 4)]
            raw = ",".join(str(t) for t in tok_slice).encode("utf-8")
        else:
            raw = "|".join(str(x) for x in prompt)[:prefix_chars].encode("utf-8", errors="ignore")
        return hashlib.blake2b(raw, digest_size=8).hexdigest()
    messages = req_json.get("messages")
    if isinstance(messages, list) and messages:
        parts: list[str] = []
        acc = 0
        for msg in messages:
            if isinstance(msg, dict):
                role = str(msg.get("role", ""))
                content = msg.get("content", "")
                txt = content if isinstance(content, str) else str(content)
                chunk = f"{role}:{txt}"
                parts.append(chunk)
                acc += len(chunk)
                if acc >= prefix_chars:
                    break
        raw = "\n".join(parts)[:prefix_chars].encode("utf-8", errors="ignore")
        return hashlib.blake2b(raw, digest_size=8).hexdigest()
    return ""


def estimate_prompt_tokens(
    req_json: dict[str, Any], *, chars_per_token: float = 3.8
) -> int:
    prompt = req_json.get("prompt")
    if isinstance(prompt, str):
        return max(1, int(len(prompt) / max(0.5, chars_per_token)))
    if isinstance(prompt, list):
        if prompt and all(isinstance(x, int) for x in prompt):
            return max(1, len(prompt))
        total_chars = sum(len(str(x)) for x in prompt)
        return max(1, int(total_chars / max(0.5, chars_per_token)))
    messages = req_json.get("messages")
    if isinstance(messages, list):
        total_chars = 0
        for msg in messages:
            if isinstance(msg, dict):
                content = msg.get("content", "")
                total_chars += len(content) if isinstance(content, str) else len(str(content))
        return max(1, int(total_chars / max(0.5, chars_per_token)))
    return 1


def parse_bootstrap_query(payload: dict[str, Any]) -> dict[str, str]:
    """Parse `/query` payload into sorted `{dp_rank_str: engine_id}` mapping."""
    result: dict[str, str] = {}
    if not isinstance(payload, dict):
        return result
    for rank_key, entry in payload.items():
        if isinstance(entry, dict) and entry.get("engine_id"):
            result[str(rank_key)] = str(entry["engine_id"])
    return dict(
        sorted(
            result.items(),
            key=lambda kv: (0, int(kv[0])) if kv[0].isdigit() else (1, kv[0]),
        )
    )


@dataclass
class SchemeBLease:
    dp_rank: str
    engine_id: str
    decode_url: str
    est_tokens: int
    transfer_id: str
    prefill_released: bool = False
    decode_released: bool = False


class SchemeBDP7PDProxy:
    """DP7-aware Prefill+Decode orchestrating HTTP proxy for Scheme B."""

    def __init__(self, config: SchemeBProxyConfig) -> None:
        self.config = config
        self.prefill_url = config.prefill_url.rstrip("/")
        self.bootstrap_url = config.bootstrap_url.rstrip("/")
        self.decode_urls: tuple[str, ...] = tuple(u.rstrip("/") for u in config.decode_urls)
        if not self.decode_urls:
            raise ValueError("At least one decode_url is required")

        self._lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None
        self.session: aiohttp.ClientSession | None = None
        self._refresh_task: asyncio.Task[None] | None = None

        self.bootstrap_ranks: dict[str, str] = parse_bootstrap_query(
            config.static_bootstrap_map
        )
        self._bootstrap_updated_at: float = (
            time.monotonic() if self.bootstrap_ranks else 0.0
        )

        self._dp_rr_cursor: int = 0
        self._decode_rr_cursor: int = 0

        self.dp_inflight_reqs: dict[str, int] = {r: 0 for r in self.bootstrap_ranks}
        self.dp_inflight_tokens: dict[str, int] = {r: 0 for r in self.bootstrap_ranks}
        self.decode_inflight_reqs: dict[str, int] = {u: 0 for u in self.decode_urls}
        self.decode_inflight_tokens: dict[str, int] = {u: 0 for u in self.decode_urls}

        self.stats: dict[str, Any] = {
            "total_requests": 0,
            "prefill_requests": 0,
            "prefill_errors": 0,
            "decode_requests": 0,
            "decode_errors": 0,
            "proxy_reconnect_retries": 0,
            "dp_requests": {},
            "decode_url_requests": {u: 0 for u in self.decode_urls},
            "prefix_affinity_hits": 0,
            "prefix_affinity_spills": 0,
            "bootstrap_refreshes": 0,
            "bootstrap_errors": 0,
        }

    @property
    def lock(self) -> asyncio.Lock:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if self._lock is None or (loop is not None and self._lock_loop is not loop):
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        return self._lock

    async def start(self) -> None:
        if aiohttp is None:
            raise RuntimeError("aiohttp is required to run SchemeBDP7PDProxy")
        if self.session is None:
            connector = aiohttp.TCPConnector(
                limit=int(self.config.connector_limit),
                limit_per_host=int(self.config.connector_limit_per_host),
                keepalive_timeout=float(self.config.keepalive_timeout_s),
                force_close=False,
                enable_cleanup_closed=True,
                ttl_dns_cache=300,
            )
            timeout = aiohttp.ClientTimeout(
                total=None,
                connect=30.0,
                sock_connect=30.0,
                sock_read=self.config.request_timeout_s,
            )
            self.session = aiohttp.ClientSession(connector=connector, timeout=timeout)

        if not self.bootstrap_ranks:
            try:
                await self.refresh_bootstrap(force=True)
            except Exception as exc:
                logger.warning("Initial bootstrap query failed (will retry on demand): %s", exc)

        if self.config.bootstrap_refresh_s > 0 and self._refresh_task is None:
            self._refresh_task = asyncio.create_task(self._bootstrap_refresh_loop())

    async def close(self) -> None:
        if self._refresh_task is not None:
            self._refresh_task.cancel()
            try:
                await self._refresh_task
            except asyncio.CancelledError:
                pass
            self._refresh_task = None
        if self.session is not None:
            await self.session.close()
            self.session = None

    async def _bootstrap_refresh_loop(self) -> None:
        interval = max(1.0, float(self.config.bootstrap_refresh_s))
        while True:
            await asyncio.sleep(interval)
            try:
                await self.refresh_bootstrap(force=True)
            except Exception as exc:
                logger.warning("Periodic bootstrap refresh failed: %s", exc)

    async def refresh_bootstrap(self, *, force: bool = False) -> dict[str, str]:
        if self.config.static_bootstrap_map and not force:
            return dict(self.bootstrap_ranks)
        if self.session is None:
            return dict(self.bootstrap_ranks)
        if (
            not force
            and self.bootstrap_ranks
            and (time.monotonic() - self._bootstrap_updated_at) < self.config.bootstrap_refresh_s
        ):
            return dict(self.bootstrap_ranks)

        query_url = f"{self.bootstrap_url}/query"
        try:
            async with self.session.get(
                query_url, timeout=aiohttp.ClientTimeout(total=10.0)
            ) as resp:
                resp.raise_for_status()
                raw = await resp.json(content_type=None)
            parsed = parse_bootstrap_query(raw)
            if not parsed:
                raise RuntimeError(f"Empty bootstrap response from {query_url}: {raw!r}")
            async with self.lock:
                self.bootstrap_ranks = parsed
                self._bootstrap_updated_at = time.monotonic()
                for r in parsed:
                    self.dp_inflight_reqs.setdefault(r, 0)
                    self.dp_inflight_tokens.setdefault(r, 0)
                self.stats["bootstrap_refreshes"] += 1
            return parsed
        except Exception:
            async with self.lock:
                self.stats["bootstrap_errors"] += 1
            raise

    def _select_decode_url_locked(self, prefix_key: str) -> str:
        n_dec = len(self.decode_urls)
        start_dec = self._decode_rr_cursor % n_dec
        ordered_dec = [
            self.decode_urls[(start_dec + i) % n_dec] for i in range(n_dec)
        ]
        if self.config.decode_policy == "round_robin" or n_dec == 1:
            chosen_decode = ordered_dec[0]
        else:
            least_decode = min(
                ordered_dec,
                key=lambda u: (
                    self.decode_inflight_reqs.get(u, 0),
                    self.decode_inflight_tokens.get(u, 0),
                ),
            )
            if self.config.decode_policy == "prefix_least_inflight" and prefix_key:
                # Rendezvous / HRW hashing for consistent prefix affinity across G independent DP8 pools
                preferred = max(
                    self.decode_urls,
                    key=lambda u: hashlib.blake2b(
                        f"{prefix_key}:{u}".encode("utf-8"), digest_size=8
                    ).digest(),
                )
                skew = self.decode_inflight_reqs.get(preferred, 0) - self.decode_inflight_reqs.get(least_decode, 0)
                if skew <= max(0, int(self.config.decode_max_skew_reqs)):
                    chosen_decode = preferred
                    self.stats["prefix_affinity_hits"] += 1
                else:
                    chosen_decode = least_decode
                    self.stats["prefix_affinity_spills"] += 1
            else:
                chosen_decode = least_decode
        self._decode_rr_cursor = (self.decode_urls.index(chosen_decode) + 1) % n_dec
        return chosen_decode

    async def acquire_lease(self, est_tokens: int, *, prefix_key: str = "") -> SchemeBLease:
        if not self.bootstrap_ranks:
            await self.refresh_bootstrap(force=True)

        async with self.lock:
            ranks = list(self.bootstrap_ranks.keys())
            if not ranks:
                raise RuntimeError(
                    f"No DP ranks discovered from bootstrap {self.bootstrap_url}/query"
                )

            n_ranks = len(ranks)
            start_dp = self._dp_rr_cursor % n_ranks
            ordered_ranks = [ranks[(start_dp + i) % n_ranks] for i in range(n_ranks)]
            if self.config.dp_policy == "round_robin":
                chosen_rank = ordered_ranks[0]
            else:
                chosen_rank = min(
                    ordered_ranks,
                    key=lambda r: (
                        self.dp_inflight_tokens.get(r, 0),
                        self.dp_inflight_reqs.get(r, 0),
                    ),
                )
            self._dp_rr_cursor = (ranks.index(chosen_rank) + 1) % n_ranks
            engine_id = self.bootstrap_ranks[chosen_rank]

            chosen_decode = self._select_decode_url_locked(prefix_key)

            self.dp_inflight_reqs[chosen_rank] = (
                self.dp_inflight_reqs.get(chosen_rank, 0) + 1
            )
            self.dp_inflight_tokens[chosen_rank] = (
                self.dp_inflight_tokens.get(chosen_rank, 0) + est_tokens
            )
            self.decode_inflight_reqs[chosen_decode] = (
                self.decode_inflight_reqs.get(chosen_decode, 0) + 1
            )
            self.decode_inflight_tokens[chosen_decode] = (
                self.decode_inflight_tokens.get(chosen_decode, 0) + est_tokens
            )

            self.stats["total_requests"] += 1
            self.stats["prefill_requests"] += 1
            dp_map = self.stats["dp_requests"]
            dp_map[chosen_rank] = dp_map.get(chosen_rank, 0) + 1
            dec_map = self.stats["decode_url_requests"]
            dec_map[chosen_decode] = dec_map.get(chosen_decode, 0) + 1

            return SchemeBLease(
                dp_rank=chosen_rank,
                engine_id=engine_id,
                decode_url=chosen_decode,
                est_tokens=est_tokens,
                transfer_id=f"sb-{uuid.uuid4().hex}",
            )

    async def release_prefill(self, lease: SchemeBLease) -> None:
        if lease.prefill_released:
            return
        async with self.lock:
            if not lease.prefill_released:
                self.dp_inflight_reqs[lease.dp_rank] = max(
                    0, self.dp_inflight_reqs.get(lease.dp_rank, 0) - 1
                )
                self.dp_inflight_tokens[lease.dp_rank] = max(
                    0, self.dp_inflight_tokens.get(lease.dp_rank, 0) - lease.est_tokens
                )
                lease.prefill_released = True

    async def release_decode(self, lease: SchemeBLease) -> None:
        if lease.decode_released:
            return
        async with self.lock:
            if not lease.decode_released:
                self.decode_inflight_reqs[lease.decode_url] = max(
                    0, self.decode_inflight_reqs.get(lease.decode_url, 0) - 1
                )
                self.decode_inflight_tokens[lease.decode_url] = max(
                    0,
                    self.decode_inflight_tokens.get(lease.decode_url, 0)
                    - lease.est_tokens,
                )
                lease.decode_released = True

    async def release_all(self, lease: SchemeBLease) -> None:
        await self.release_prefill(lease)
        await self.release_decode(lease)

    async def snapshot_stats(self) -> dict[str, Any]:
        async with self.lock:
            return {
                "dp_policy": self.config.dp_policy,
                "decode_policy": self.config.decode_policy,
                "prefill_url": self.prefill_url,
                "bootstrap_url": self.bootstrap_url,
                "decode_urls": list(self.decode_urls),
                "bootstrap_ranks": dict(self.bootstrap_ranks),
                "dp_inflight_reqs": dict(self.dp_inflight_reqs),
                "dp_inflight_tokens": dict(self.dp_inflight_tokens),
                "decode_inflight_reqs": dict(self.decode_inflight_reqs),
                "decode_inflight_tokens": dict(self.decode_inflight_tokens),
                **self.stats,
                "dp_requests": dict(self.stats["dp_requests"]),
                "decode_url_requests": dict(self.stats["decode_url_requests"]),
            }

    async def reset_stats(self) -> None:
        async with self.lock:
            self.stats["total_requests"] = 0
            self.stats["prefill_requests"] = 0
            self.stats["prefill_errors"] = 0
            self.stats["decode_requests"] = 0
            self.stats["decode_errors"] = 0
            self.stats["proxy_reconnect_retries"] = 0
            self.stats["dp_requests"] = {}
            self.stats["decode_url_requests"] = {u: 0 for u in self.decode_urls}
            self.stats["prefix_affinity_hits"] = 0
            self.stats["prefix_affinity_spills"] = 0
            self.stats["bootstrap_refreshes"] = 0
            self.stats["bootstrap_errors"] = 0

    def build_prefill_payload(
        self, req_json: dict[str, Any], lease: SchemeBLease
    ) -> dict[str, Any]:
        payload = dict(req_json)
        payload["max_tokens"] = 1
        payload.pop("max_completion_tokens", None)
        payload["stream"] = False
        payload.pop("stream_options", None)
        payload["kv_transfer_params"] = {
            "do_remote_decode": True,
            "do_remote_prefill": False,
            "transfer_id": lease.transfer_id,
        }
        return payload

    def build_decode_payload(
        self,
        req_json: dict[str, Any],
        lease: SchemeBLease,
        prefill_resp_json: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        d_kv: dict[str, Any] = {}
        if isinstance(prefill_resp_json, dict):
            p_kv = prefill_resp_json.get("kv_transfer_params")
            if isinstance(p_kv, dict):
                d_kv.update(p_kv)
        d_kv.update(
            {
                "do_remote_prefill": True,
                "do_remote_decode": False,
                "remote_bootstrap_addr": self.bootstrap_url,
                "remote_engine_id": lease.engine_id,
                "transfer_id": lease.transfer_id,
            }
        )
        payload = dict(req_json)
        payload["kv_transfer_params"] = d_kv
        return payload

    async def handle_request(self, request: web.Request) -> web.StreamResponse:
        assert self.session is not None
        if request.path in ("/stats", "/proxy_stats"):
            return self._json_response(await self.snapshot_stats())
        if request.path == "/reset_stats" and request.method == "POST":
            await self.reset_stats()
            return self._json_response({"ok": True})
        if request.path == "/health":
            return self._json_response(
                {
                    "status": "ok",
                    "dp_ranks": list(self.bootstrap_ranks.keys()),
                    "decode_urls": list(self.decode_urls),
                }
            )
        if request.path == "/reset_prefix_cache" and request.method == "POST":
            body = await request.read()
            targets = [self.prefill_url, *self.decode_urls]
            results: dict[str, int] = {}
            for base in targets:
                async with self.session.post(f"{base}{request.rel_url}", data=body) as r:
                    await r.read()
                    results[base] = r.status
            ok = all(200 <= s < 300 for s in results.values())
            return self._json_response(
                {"ok": ok, "statuses": results}, status=200 if ok else 502
            )

        is_inference_post = (
            request.path in ("/v1/completions", "/v1/chat/completions")
            and request.method == "POST"
        )
        if not is_inference_post:
            target_url = f"{self.decode_urls[0]}{request.rel_url}"
            body = await request.read()
            fwd_headers = {
                k: v
                for k, v in request.headers.items()
                if k.lower() not in _HOP_BY_HOP_REQ_HEADERS
            }
            async with self.session.request(
                request.method, target_url, data=body, headers=fwd_headers
            ) as upstream:
                resp_headers = {
                    k: v
                    for k, v in upstream.headers.items()
                    if k.lower() not in _HOP_BY_HOP_RESP_HEADERS
                }
                resp_body = await upstream.read()
                return self._raw_response(
                    status=upstream.status, headers=resp_headers, body=resp_body
                )

        body = await request.read()
        try:
            req_json = json.loads(body)
        except Exception as exc:
            return self._json_response({"error": f"Invalid JSON body: {exc}"}, status=400)

        est_tokens = estimate_prompt_tokens(
            req_json, chars_per_token=self.config.chars_per_token
        )
        prefix_key = extract_prefix_key(
            req_json, prefix_chars=self.config.prefix_chars
        )
        lease = await self.acquire_lease(est_tokens, prefix_key=prefix_key)
        fwd_headers = {
            k: v
            for k, v in request.headers.items()
            if k.lower() not in _HOP_BY_HOP_REQ_HEADERS
        }
        fwd_headers["Content-Type"] = "application/json"

        prefill_headers = dict(fwd_headers)
        prefill_headers["X-data-parallel-rank"] = lease.dp_rank
        prefill_payload = self.build_prefill_payload(req_json, lease)
        prefill_bytes = json.dumps(prefill_payload, separators=(",", ":")).encode("utf-8")

        prefill_resp_json: dict[str, Any] | None = None
        max_retries = max(0, int(self.config.max_reconnect_retries))
        reconn_excs = _reconnect_exceptions()
        try:
            try:
                p_attempt = 0
                while True:
                    try:
                        async with self.session.post(
                            f"{self.prefill_url}{request.rel_url}",
                            data=prefill_bytes,
                            headers=prefill_headers,
                        ) as p_resp:
                            p_body = await p_resp.read()
                            if p_resp.status >= 400:
                                async with self.lock:
                                    self.stats["prefill_errors"] += 1
                                p_headers = {
                                    k: v
                                    for k, v in p_resp.headers.items()
                                    if k.lower() not in _HOP_BY_HOP_RESP_HEADERS
                                }
                                p_headers["X-Proxy-DP-Rank"] = lease.dp_rank
                                p_headers["X-Proxy-Stage"] = "prefill"
                                return self._raw_response(
                                    status=p_resp.status, headers=p_headers, body=p_body
                                )
                            try:
                                parsed = json.loads(p_body)
                                if isinstance(parsed, dict):
                                    prefill_resp_json = parsed
                            except Exception:
                                prefill_resp_json = None
                            break
                    except reconn_excs as exc:
                        if p_attempt >= max_retries:
                            raise
                        p_attempt += 1
                        async with self.lock:
                            self.stats["proxy_reconnect_retries"] += 1
                        logger.warning(
                            "Prefill reconnect retry %d/%d after %s: %s",
                            p_attempt,
                            max_retries,
                            type(exc).__name__,
                            exc,
                        )
                        await asyncio.sleep(0)
            except Exception:
                async with self.lock:
                    self.stats["prefill_errors"] += 1
                raise
            finally:
                await self.release_prefill(lease)

            async with self.lock:
                self.stats["decode_requests"] += 1

            decode_payload = self.build_decode_payload(
                req_json, lease, prefill_resp_json
            )
            decode_bytes = json.dumps(decode_payload, separators=(",", ":")).encode("utf-8")

            try:
                d_attempt = 0
                while True:
                    resp_prepared = False
                    try:
                        async with self.session.post(
                            f"{lease.decode_url}{request.rel_url}",
                            data=decode_bytes,
                            headers=fwd_headers,
                        ) as d_resp:
                            resp_headers = {
                                k: v
                                for k, v in d_resp.headers.items()
                                if k.lower() not in _HOP_BY_HOP_RESP_HEADERS
                            }
                            resp_headers["X-Proxy-DP-Rank"] = lease.dp_rank
                            resp_headers["X-Proxy-Engine-Id"] = lease.engine_id
                            resp_headers["X-Proxy-Decode-Url"] = lease.decode_url
                            resp_headers["X-Proxy-Transfer-Id"] = lease.transfer_id
                            resp = self._stream_response(status=d_resp.status, headers=resp_headers)
                            async for chunk in d_resp.content.iter_any():
                                if chunk:
                                    if not resp_prepared:
                                        await resp.prepare(request)
                                        resp_prepared = True
                                    await resp.write(chunk)
                            if not resp_prepared:
                                await resp.prepare(request)
                                resp_prepared = True
                            await resp.write_eof()
                            if d_resp.status >= 400:
                                async with self.lock:
                                    self.stats["decode_errors"] += 1
                            return resp
                    except reconn_excs as exc:
                        if resp_prepared or d_attempt >= max_retries:
                            raise
                        d_attempt += 1
                        async with self.lock:
                            self.stats["proxy_reconnect_retries"] += 1
                        logger.warning(
                            "Decode reconnect retry %d/%d after %s: %s",
                            d_attempt,
                            max_retries,
                            type(exc).__name__,
                            exc,
                        )
                        await asyncio.sleep(0)
            except asyncio.CancelledError:
                raise
            except Exception:
                async with self.lock:
                    self.stats["decode_errors"] += 1
                raise
        finally:
            await self.release_all(lease)

    @staticmethod
    def _json_response(data: dict[str, Any], *, status: int = 200) -> Any:
        if web is None:
            return SimpleNamespace(status=status, json=data, headers={"Content-Type": "application/json"})
        return web.json_response(data, status=status)

    @staticmethod
    def _raw_response(*, status: int, headers: dict[str, str], body: bytes) -> Any:
        if web is None:
            return SimpleNamespace(status=status, headers=headers, body=body)
        return web.Response(status=status, headers=headers, body=body)

    @staticmethod
    def _stream_response(*, status: int, headers: dict[str, str]) -> Any:
        if web is None:
            raise RuntimeError("aiohttp.web is required for streaming responses")
        return web.StreamResponse(status=status, headers=headers)


def create_app(proxy: SchemeBDP7PDProxy) -> web.Application:
    if web is None:
        raise RuntimeError("aiohttp is required to create web.Application")
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.router.add_route("*", "/{tail:.*}", proxy.handle_request)
    return app


async def run_server(args: argparse.Namespace) -> None:
    decode_urls = tuple(args.decode_url) if args.decode_url else (
        "http://192.0.2.11:8200",
        "http://192.0.2.12:8201",
    )
    config = SchemeBProxyConfig(
        prefill_url=args.prefill_url,
        bootstrap_url=args.bootstrap_url,
        decode_urls=decode_urls,
        dp_policy=args.dp_policy,
        decode_policy=args.decode_policy,
        prefix_chars=args.prefix_chars,
        decode_max_skew_reqs=args.decode_max_skew_reqs,
        bootstrap_refresh_s=args.bootstrap_refresh_s,
        chars_per_token=args.chars_per_token,
        request_timeout_s=args.request_timeout_s,
    )
    proxy = SchemeBDP7PDProxy(config)
    await proxy.start()
    app = create_app(proxy)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, args.host, args.port, backlog=1024)
    await site.start()
    print(
        f"SCHEME_B_DP7_PD_PROXY listening={args.host}:{args.port} "
        f"prefill={proxy.prefill_url} bootstrap={proxy.bootstrap_url} "
        f"decode={proxy.decode_urls} dp_policy={config.dp_policy} "
        f"discovered_ranks={list(proxy.bootstrap_ranks.keys())}",
        flush=True,
    )
    try:
        while True:
            await asyncio.sleep(3600)
    finally:
        await proxy.close()
        await runner.cleanup()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Scheme B DP7-aware PD Proxy")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--prefill-url", default="http://127.0.0.1:8100")
    p.add_argument("--bootstrap-url", default="http://127.0.0.1:8998")
    p.add_argument("--decode-url", action="append", default=[])
    p.add_argument(
        "--dp-policy",
        choices=("least_inflight", "round_robin"),
        default="least_inflight",
    )
    p.add_argument(
        "--decode-policy",
        choices=("prefix_least_inflight", "least_inflight", "round_robin"),
        default="prefix_least_inflight",
    )
    p.add_argument("--prefix-chars", type=int, default=8192)
    p.add_argument("--decode-max-skew-reqs", type=int, default=8)
    p.add_argument("--bootstrap-refresh-s", type=float, default=15.0)
    p.add_argument("--chars-per-token", type=float, default=3.8)
    p.add_argument("--request-timeout-s", type=float, default=1800.0)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    asyncio.run(run_server(args))


if __name__ == "__main__":
    main()
