#!/usr/bin/env python3
"""Live Multi-Rank 2PC Hot-Reload Controller for AFD FFN Workers (RSInfer Track D).

Drives an epoch-aligned 2PC transaction (`prepare -> drain -> apply -> verify -> commit`)
across N live FFN ranks exposing localhost HTTP control agents (`127.0.0.1:base..base+N-1`),
verifying that long-lived State Unit GPU pointers (weights, scratch, RDMA MR handles)
remain 100% immutable across every Rung 0-2 hot reload, with atomic rollback on any fault.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from hot_reload_manager import derive_minimal_rung


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout_s: float = 10.0) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="GET" if data is None else "POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body)
        except Exception:
            parsed = {"ok": False, "error": body or str(exc)}
        parsed.setdefault("ok", False)
        return parsed


def _fanout(urls: list[str], path: str, payload_fn) -> tuple[float, list[dict[str, Any]]]:
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(urls))) as ex:
        futs = [ex.submit(_http_json, f"{u}{path}", payload_fn(idx)) for idx, u in enumerate(urls)]
        results = [f.result() for f in futs]
    return (time.perf_counter() - t0) * 1000.0, results


def execute_live_2pc(
    base_port: int,
    num_ranks: int,
    updates: dict[str, Any],
    *,
    inject_fail_rank: int = -1,
    inject_fail_phase: str = "",
) -> dict[str, Any]:
    urls = [f"http://127.0.0.1:{base_port + r}" for r in range(num_ranks)]
    tx_id = f"tx-{uuid.uuid4().hex[:10]}"
    rung = derive_minimal_rung(set(updates.keys()))

    t_total = time.perf_counter()
    _, status_before = _fanout(urls, "/status", lambda _i: None)
    if not all(s.get("ok") for s in status_before):
        raise RuntimeError(f"Pre-flight status check failed: {status_before}")

    phase_ms: dict[str, float] = {}
    reverted = False
    reason = "committed"

    def _mk_payload(idx: int, phase: str) -> dict[str, Any]:
        p: dict[str, Any] = {"tx_id": tx_id, "updates": updates}
        if idx == inject_fail_rank and phase == inject_fail_phase:
            p["inject_fail_phase"] = phase
        return p

    for phase in ("prepare", "drain", "apply", "verify"):
        dt_ms, res = _fanout(urls, f"/tx/{phase}", lambda i, ph=phase: _mk_payload(i, ph))
        phase_ms[f"{phase}_ms"] = round(dt_ms, 3)
        if not all(r.get("ok") for r in res):
            failed = [r for r in res if not r.get("ok")]
            reason = f"{phase}_failed:{failed[0].get('error', 'unknown')}"
            rb_ms, _ = _fanout(urls, "/tx/rollback", lambda _i: {"tx_id": tx_id})
            phase_ms["rollback_ms"] = round(rb_ms, 3)
            reverted = True
            break

    if not reverted:
        c_ms, c_res = _fanout(urls, "/tx/commit", lambda _i: {"tx_id": tx_id})
        phase_ms["commit_ms"] = round(c_ms, 3)
        if not all(r.get("ok") for r in c_res):
            reverted = True
            reason = f"commit_failed:{c_res}"

    _, status_after = _fanout(urls, "/status", lambda _i: None)
    reload_ms = round((time.perf_counter() - t_total) * 1000.0, 3)

    ptrs_immutable = True
    for sb, sa in zip(status_before, status_after):
        if sb.get("state_unit_ptrs") != sa.get("state_unit_ptrs"):
            ptrs_immutable = False
            break

    return {
        "tx_id": tx_id,
        "num_ranks": num_ranks,
        "rung": int(rung),
        "rung_name": rung.name,
        "updates": updates,
        "reverted": reverted,
        "reason": reason,
        "reload_ms": reload_ms,
        "phase_ms": phase_ms,
        "state_unit_ptrs_immutable": ptrs_immutable,
        "epochs_before": [s.get("epoch") for s in status_before],
        "epochs_after": [s.get("epoch") for s in status_after],
        "status_after": status_after,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Live multi-rank 2PC hot-reload controller")
    ap.add_argument("--base-port", type=int, default=19200)
    ap.add_argument("--num-ranks", type=int, default=8)
    ap.add_argument("--status-only", action="store_true")
    ap.add_argument("--updates-json", type=str, default="{}")
    ap.add_argument("--inject-fail-rank", type=int, default=-1)
    ap.add_argument("--inject-fail-phase", type=str, default="")
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    if args.status_only:
        urls = [f"http://127.0.0.1:{args.base_port + r}" for r in range(args.num_ranks)]
        _, res = _fanout(urls, "/status", lambda _i: None)
        print(json.dumps(res, indent=2))
        return

    updates = json.loads(args.updates_json)
    out = execute_live_2pc(
        args.base_port,
        args.num_ranks,
        updates,
        inject_fail_rank=args.inject_fail_rank,
        inject_fail_phase=args.inject_fail_phase,
    )
    txt = json.dumps(out, indent=2)
    print(txt)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
