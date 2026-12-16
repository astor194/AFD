#!/usr/bin/env python3
"""Lightweight 8:7 weighted least-inflight load balancer for 2D direct overflow."""
import argparse
import asyncio
import aiohttp
from aiohttp import web

HOP = frozenset({"host", "content-length", "transfer-encoding", "connection", "keep-alive"})


class WeightedDecodeLB:
    def __init__(self, backends):
        self.backends = [{"url": u.rstrip("/"), "weight": w, "inflight": 0} for u, w in backends]
        self.session = None

    async def start(self):
        conn = aiohttp.TCPConnector(limit=2048, limit_per_host=1024)
        to = aiohttp.ClientTimeout(total=900, sock_connect=30, sock_read=600)
        self.session = aiohttp.ClientSession(connector=conn, timeout=to)

    async def close(self):
        if self.session:
            await self.session.close()

    def pick(self):
        return min(self.backends, key=lambda b: b["inflight"] / max(1.0, b["weight"]))

    async def handle(self, request: web.Request) -> web.StreamResponse:
        if request.path == "/health":
            return web.json_response({"ok": True, "backends": self.backends})
        body = await request.read()
        b = self.pick()
        b["inflight"] += 1
        try:
            url = f"{b['url']}{request.rel_url}"
            hdrs = {k: v for k, v in request.headers.items() if k.lower() not in HOP}
            async with self.session.request(request.method, url, headers=hdrs, data=body) as up:
                rhdrs = {k: v for k, v in up.headers.items() if k.lower() not in HOP}
                resp = web.StreamResponse(status=up.status, headers=rhdrs)
                await resp.prepare(request)
                async for chunk in up.content.iter_any():
                    if chunk:
                        await resp.write(chunk)
                await resp.write_eof()
                return resp
        finally:
            b["inflight"] = max(0, b["inflight"] - 1)


async def amain(args):
    backends = []
    for item in args.backend:
        u, w = item.rsplit("=", 1) if "=" in item else (item, "1")
        backends.append((u, float(w)))
    lb = WeightedDecodeLB(backends)
    await lb.start()
    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", lb.handle)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, args.host, args.port)
    await site.start()
    try:
        while True:
            await asyncio.sleep(3600)
    finally:
        await runner.cleanup()
        await lb.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8002)
    p.add_argument("--backend", action="append", required=True)
    asyncio.run(amain(p.parse_args()))
