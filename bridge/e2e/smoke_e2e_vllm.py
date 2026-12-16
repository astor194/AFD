#!/usr/bin/env python3
"""Smoke test & OpenAI /v1/completions verifier for live cross-vendor vLLM AFD."""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request


def wait_health(url: str, timeout_s: float) -> None:
    health_url = f"{url.rstrip('/')}/health"
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=5) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:
            last_err = str(exc)
        time.sleep(3.0)
    raise TimeoutError(f"Timed out waiting for {health_url} ({timeout_s}s): {last_err}")


def run_completion(url: str, model: str, prompt: str, max_tokens: int) -> dict:
    req_url = f"{url.rstrip('/')}/v1/completions"
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        req_url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_tok_t = None
    chunks: list[str] = []
    usage = None
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                txt = choices[0].get("text") or ""
                if txt:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    chunks.append(txt)
    t_end = time.perf_counter()
    text = "".join(chunks)
    ttft_s = (first_tok_t - t0) if first_tok_t is not None else (t_end - t0)
    comp_tokens = (usage or {}).get("completion_tokens", len(chunks))
    decode_s = max(1e-6, t_end - (first_tok_t or t0))
    tpot_ms = (decode_s * 1000.0 / max(1, comp_tokens - 1)) if comp_tokens > 1 else 0.0
    return {
        "ok": len(text.strip()) > 0 and comp_tokens > 0,
        "ttft_s": round(ttft_s, 4),
        "tpot_ms": round(tpot_ms, 3),
        "e2e_s": round(t_end - t0, 4),
        "completion_tokens": comp_tokens,
        "text": text,
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", required=True)
    p.add_argument("--ffn-url", default="")
    p.add_argument("--model", default="glm-5.3")
    p.add_argument("--wait-s", type=float, default=900.0)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument(
        "--prompt",
        default="Write a concise 3-bullet summary of why Attention-FFN Disaggregation improves long-context MoE inference.",
    )
    args = p.parse_args()

    wait_health(args.base_url, args.wait_s)
    if args.ffn_url:
        wait_health(args.ffn_url, 60.0)
    res = run_completion(args.base_url, args.model, args.prompt, args.max_tokens)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
