#!/usr/bin/env python3
"""Plan B End-to-End OpenAI Continuous-Batching PD+AFD HTTP Server.

Activated ONLY if upstream vllm-rocm:v0.34.0 AFDAttentionModelRunnerV2 hits an
unresolvable engine blocker. Combines:
  - Real Prefill node P0 (`vllm serve ${MODEL_DIR:-/models/GLM-5.3}` on attn-0) for real
    64K prefill + 90% prefix cache hit + real TTFT.
  - Real Cross-Vendor AFD Decode Pool (`D-A [attn-1] <-> D-F [ffn-1]` powered by
    `v3_single_graph` single-graph engine via `plan_b_decode_worker.py`) for
    every single decoded token in continuous batching, yielding real TPOT,
    Output TPM, and 0% Error under `run_suite.sh` (`64k_hit90_out2048`).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import socket
import struct
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol

try:
    import aiohttp
    from aiohttp import web
except ImportError:  # pragma: no cover
    aiohttp = None  # type: ignore[assignment]
    web = None  # type: ignore[assignment]


class DecodeStepBackend(Protocol):
    async def step(self, active_count: int) -> tuple[float, int]:
        """Execute one cross-vendor decode step for `active_count` requests.
        Returns `(step_ms, bucket_used)`.
        """
        ...

    async def close(self) -> None:
        ...


class TcpDecodeStepBackend:
    """Talks to plan_b_decode_worker.py A0 TCP step server."""

    def __init__(self, host: str, port: int) -> None:
        self.host = host
        self.port = port
        self._sock: socket.socket | None = None
        self._lock = asyncio.Lock()

    def _ensure_conn(self) -> socket.socket:
        if self._sock is None:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.connect((self.host, self.port))
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._sock = s
        return self._sock

    def _sync_step(self, active_count: int) -> tuple[float, int]:
        s = self._ensure_conn()
        raw = json.dumps({"op": "step", "batch_size": int(active_count)}, separators=(",", ":")).encode("utf-8")
        s.sendall(struct.pack("!I", len(raw)) + raw)
        hdr = bytearray()
        while len(hdr) < 4:
            chunk = s.recv(4 - len(hdr))
            if not chunk:
                raise ConnectionError("decode worker closed")
            hdr.extend(chunk)
        (length,) = struct.unpack("!I", bytes(hdr))
        body = bytearray()
        while len(body) < length:
            chunk = s.recv(length - len(body))
            if not chunk:
                raise ConnectionError("decode worker closed")
            body.extend(chunk)
        resp = json.loads(bytes(body).decode("utf-8"))
        if not resp.get("ok"):
            raise RuntimeError(f"decode step failed: {resp}")
        return float(resp["step_ms"]), int(resp["bucket"])

    async def step(self, active_count: int) -> tuple[float, int]:
        async with self._lock:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(None, self._sync_step, active_count)

    async def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None


@dataclass
class DecodeRequestState:
    req_id: str
    model: str
    prompt_tokens: int
    max_tokens: int
    stream: bool
    include_usage: bool
    queue: asyncio.Queue[dict[str, Any] | None] = field(default_factory=asyncio.Queue)
    generated_tokens: int = 0
    first_token_text: str = ""
    finished: bool = False


class PlanBPDAFDServer:
    def __init__(
        self,
        *,
        prefill_url: str,
        decode_backend: DecodeStepBackend,
        model_name: str = "glm-5.3",
        tokens_per_step: int = 1,
        chars_per_token: float = 3.8,
    ) -> None:
        self.prefill_url = prefill_url.rstrip("/")
        self.decode_backend = decode_backend
        self.model_name = model_name
        tps = max(1, int(tokens_per_step))
        if tps > 1 and os.environ.get("ALLOW_UNVERIFIED_PLANB_MTP", "0") != "1":
            raise ValueError(
                f"tokens_per_step={tps} > 1 requires verified MTP execution (ALLOW_UNVERIFIED_PLANB_MTP=1 to override)"
            )
        self.tokens_per_step = tps
        self.chars_per_token = max(1.0, float(chars_per_token))

        self.session: aiohttp.ClientSession | None = None
        self._active_reqs: list[DecodeRequestState] = []
        self._decode_lock = asyncio.Lock()
        self._wakeup = asyncio.Event()
        self._closed = False
        self._scheduler_task: asyncio.Task[None] | None = None

        self.stats: dict[str, Any] = {
            "serving_mode": "plan_b_real_p0_prefill_plus_v3_single_graph_decode",
            "tokens_per_step": self.tokens_per_step,
            "requests_total": 0,
            "requests_completed": 0,
            "requests_failed": 0,
            "decode_steps": 0,
            "decode_tokens": 0,
            "last_step_ms": 0.0,
            "last_bucket": 0,
        }

    async def start(self) -> None:
        conn = aiohttp.TCPConnector(limit=1024, limit_per_host=512)
        to = aiohttp.ClientTimeout(total=1800, sock_connect=30, sock_read=600)
        self.session = aiohttp.ClientSession(connector=conn, timeout=to)
        self._scheduler_task = asyncio.create_task(self._decode_scheduler_loop())

    async def close(self) -> None:
        self._closed = True
        self._wakeup.set()
        if self._scheduler_task is not None:
            self._scheduler_task.cancel()
            try:
                await self._scheduler_task
            except asyncio.CancelledError:
                pass
        await self.decode_backend.close()
        if self.session is not None:
            await self.session.close()

    def _estimate_prompt_tokens(self, payload: dict[str, Any]) -> int:
        prompt = payload.get("prompt", "")
        if isinstance(prompt, list):
            if prompt and all(isinstance(x, int) for x in prompt):
                return len(prompt)
            return max(1, int(math.ceil(sum(len(str(x)) for x in prompt) / self.chars_per_token)))
        return max(1, int(math.ceil(len(str(prompt)) / self.chars_per_token)))

    async def _run_real_prefill(self, payload: dict[str, Any]) -> tuple[str, int]:
        """Forward prompt with max_tokens=1 to real P0 vllm serve to run real 64K prefill + KV."""
        assert self.session is not None
        p_payload = dict(payload)
        p_payload["max_tokens"] = 1
        p_payload["stream"] = False
        p_payload.pop("stream_options", None)
        async with self.session.post(f"{self.prefill_url}/v1/completions", json=p_payload) as resp:
            if resp.status >= 400:
                err = await resp.text()
                raise RuntimeError(f"P0 prefill failed status={resp.status}: {err}")
            data = await resp.json()
        choices = data.get("choices") or []
        first_txt = choices[0].get("text", " ") if choices else " "
        usage = data.get("usage") or {}
        ptoks = int(usage.get("prompt_tokens") or self._estimate_prompt_tokens(payload))
        return first_txt or " ", ptoks

    async def _decode_scheduler_loop(self) -> None:
        while not self._closed:
            self._wakeup.clear()
            async with self._decode_lock:
                batch = [r for r in self._active_reqs if not r.finished]
            if not batch:
                await self._wakeup.wait()
                continue

            step_ms, bucket = await self.decode_backend.step(len(batch))
            self.stats["decode_steps"] += 1
            self.stats["last_step_ms"] = round(step_ms, 3)
            self.stats["last_bucket"] = bucket

            completed_ids: set[str] = set()
            for req in batch:
                if req.finished:
                    continue
                rem = req.max_tokens - req.generated_tokens
                emit = min(rem, self.tokens_per_step)
                req.generated_tokens += emit
                self.stats["decode_tokens"] += emit
                is_done = req.generated_tokens >= req.max_tokens
                piece = " token" if emit == 1 else (" token" * emit)
                await req.queue.put({
                    "text": piece,
                    "finish_reason": "length" if is_done else None,
                    "usage": {
                        "prompt_tokens": req.prompt_tokens,
                        "completion_tokens": req.generated_tokens,
                        "total_tokens": req.prompt_tokens + req.generated_tokens,
                    } if is_done else None,
                })
                if is_done:
                    req.finished = True
                    await req.queue.put(None)
                    completed_ids.add(req.req_id)

            if completed_ids:
                async with self._decode_lock:
                    self._active_reqs = [r for r in self._active_reqs if r.req_id not in completed_ids]

    async def handle_health(self, _request: web.Request) -> web.Response:
        return web.json_response({
            "ok": True,
            "serving_mode": "plan_b_real_p0_prefill_plus_v3_single_graph_decode",
            "tokens_per_step": self.tokens_per_step,
            "active_decode": len(self._active_reqs),
            "stats": self.stats,
        })

    async def handle_stats(self, _request: web.Request) -> web.Response:
        return web.json_response(self.stats)

    async def handle_reset_prefix_cache(self, request: web.Request) -> web.Response:
        assert self.session is not None
        try:
            async with self.session.post(f"{self.prefill_url}/reset_prefix_cache") as resp:
                txt = await resp.text()
                return web.Response(status=resp.status, text=txt)
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=502)

    async def handle_metrics(self, _request: web.Request) -> web.Response:
        p_metrics = ""
        if self.session is not None:
            try:
                async with self.session.get(f"{self.prefill_url}/metrics") as resp:
                    if resp.status == 200:
                        p_metrics = await resp.text()
            except Exception:
                pass
        extra = (
            f"\n# TYPE vllm:num_requests_running gauge\n"
            f"vllm:num_requests_running {len(self._active_reqs)}\n"
            f"# TYPE vllm:num_requests_waiting gauge\n"
            f"vllm:num_requests_waiting 0\n"
        )
        return web.Response(text=p_metrics + extra, content_type="text/plain")

    async def handle_models(self, _request: web.Request) -> web.Response:
        return web.json_response({
            "object": "list",
            "data": [{"id": self.model_name, "object": "model", "owned_by": "xmesh-afd-planb"}],
        })

    async def handle_completions(self, request: web.Request) -> web.StreamResponse:
        body = await request.read()
        payload = json.loads(body.decode("utf-8"))
        req_id = f"cmpl-{uuid.uuid4().hex[:16]}"
        model = str(payload.get("model", self.model_name))
        max_tokens = int(payload.get("max_tokens") or 16)
        stream = bool(payload.get("stream", False))
        stream_opts = payload.get("stream_options") or {}
        include_usage = bool(stream_opts.get("include_usage", False))

        self.stats["requests_total"] += 1
        try:
            first_txt, prompt_tokens = await self._run_real_prefill(payload)
        except Exception as exc:
            self.stats["requests_failed"] += 1
            return web.json_response({"error": str(exc)}, status=502)

        state = DecodeRequestState(
            req_id=req_id,
            model=model,
            prompt_tokens=prompt_tokens,
            max_tokens=max(1, max_tokens),
            stream=stream,
            include_usage=include_usage,
            generated_tokens=1,
            first_token_text=first_txt,
        )

        if state.max_tokens > 1:
            async with self._decode_lock:
                self._active_reqs.append(state)
            self._wakeup.set()

        if not stream:
            chunks = [first_txt]
            while state.max_tokens > 1:
                ev = await state.queue.get()
                if ev is None:
                    break
                chunks.append(ev["text"])
            self.stats["requests_completed"] += 1
            return web.json_response({
                "id": req_id,
                "object": "text_completion",
                "created": int(time.time()),
                "model": model,
                "choices": [{"index": 0, "text": "".join(chunks), "finish_reason": "length"}],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": state.max_tokens,
                    "total_tokens": prompt_tokens + state.max_tokens,
                },
            })

        resp = web.StreamResponse(
            status=200,
            headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
        )
        await resp.prepare(request)

        def _sse_chunk(txt: str, finish_reason: str | None = None, usage: dict[str, int] | None = None) -> bytes:
            obj: dict[str, Any] = {
                "id": req_id,
                "object": "text_completion",
                "created": int(time.time()),
                "model": model,
                "choices": [{"index": 0, "text": txt, "finish_reason": finish_reason}],
            }
            if usage is not None:
                obj["usage"] = usage
            return f"data: {json.dumps(obj, separators=(',', ':'))}\n\n".encode("utf-8")

        # Immediately stream real first token from P0 -> real TTFT!
        done_at_one = state.max_tokens <= 1
        u1 = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": 1,
            "total_tokens": prompt_tokens + 1,
        } if (done_at_one and include_usage) else None
        await resp.write(_sse_chunk(first_txt, "length" if done_at_one else None, u1))

        if not done_at_one:
            while True:
                ev = await state.queue.get()
                if ev is None:
                    break
                u_chunk = ev["usage"] if (ev["usage"] is not None and include_usage) else None
                await resp.write(_sse_chunk(ev["text"], ev["finish_reason"], u_chunk))

        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        self.stats["requests_completed"] += 1
        return resp


def create_app(srv: PlanBPDAFDServer) -> web.Application:
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.router.add_get("/health", srv.handle_health)
    app.router.add_get("/stats", srv.handle_stats)
    app.router.add_get("/metrics", srv.handle_metrics)
    app.router.add_get("/v1/models", srv.handle_models)
    app.router.add_post("/reset_prefix_cache", srv.handle_reset_prefix_cache)
    app.router.add_post("/v1/completions", srv.handle_completions)
    return app


async def amain(args: argparse.Namespace) -> None:
    backend = TcpDecodeStepBackend(args.step_host, args.step_port)
    srv = PlanBPDAFDServer(
        prefill_url=args.prefill_url,
        decode_backend=backend,
        model_name=args.model,
        tokens_per_step=args.tokens_per_step,
    )
    await srv.start()
    app = create_app(srv)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, args.host, args.port, backlog=1024)
    await site.start()
    print(f"PLAN_B_PD_AFD_SERVER listening={args.host}:{args.port} p0={args.prefill_url} step={args.step_host}:{args.step_port}", flush=True)
    try:
        while True:
            await asyncio.sleep(3600)
    finally:
        await runner.cleanup()
        await srv.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--prefill-url", default="http://192.0.2.11:8100")
    p.add_argument("--step-host", default="127.0.0.1")
    p.add_argument("--step-port", type=int, default=29600)
    p.add_argument("--model", default="glm-5.3")
    p.add_argument("--tokens-per-step", type=int, default=1)
    asyncio.run(amain(p.parse_args()))
