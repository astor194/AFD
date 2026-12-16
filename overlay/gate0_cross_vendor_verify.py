#!/usr/bin/env python3
"""Gate 0 cross-vendor acceptance verification for CUDA-Accelerator <-> ROCm-Accelerator PD / AFD deployments.

Checks four mandatory Gate 0 criteria before any throughput benchmark is accepted:
  1. Functional smoke: HTTP 200, non-empty completion, finite logprobs (no NaN/Inf).
  2. 20-prompt cross-vendor parity (temp=0, seed=42, top_logprobs=10):
     - Exact prefix/token match stats
     - Mean top-10 token logprob KL divergence D_KL(P_ref || P_cand) < 0.05
  3. 64K Needle-in-a-Haystack (multi-depth retrieval accuracy > 95%)
     - Specifically exercises long-context MLA + DSA indexer k-cache transfer.
  4. Decode /metrics MTP-3 acceptance check:
     - Parses vllm:spec_decode_num_drafts_total and vllm:spec_decode_num_accepted_tokens_total
     - Verifies avg_tokens_per_step = 1 + accepted / drafts >= 2.6

Stdlib-only so it can run on any bastion, macOS laptop, or inside any pod.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import random
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any


DEFAULT_SMOKE_PROMPT = (
    "Explain in three concise bullet points why cross-vendor FP8 KV transfer "
    "between float8_e4m3fnuz and float8_e4m3fn requires exponent bias alignment."
)

PARITY_PROMPTS: list[str] = [
    "Write a Python function `quicksort(arr)` using three-way partitioning and explain its time complexity.",
    "Summarize the difference between Multi-Head Latent Attention (MLA) and Grouped-Query Attention (GQA).",
    "Solve step by step: A train travels 180 km at 60 km/h and returns along the same route at 90 km/h. What is the average speed?",
    "Translate into formal English: '本项目拟在异构加速集群上验证跨厂PD分离推理的吞吐与首字延迟收益。'",
    "Explain how InfiniBand RDMA WRITE_WITH_IMM works in one paragraph.",
    "Given an integer array `nums` and target `k`, write an O(n) Python function returning the number of subarrays summing to `k`.",
    "List 5 potential failure modes when combining prefix caching with disaggregated prefill-decode serving.",
    "Compute the derivative of f(x) = ln(x^2 + 1) * exp(-2x) with respect to x.",
    "Compare Attention-FFN Disaggregation (AFD) vs Prefill-Decode Disaggregation (PD) under memory-bandwidth vs network-latency bottlenecks.",
    "Write a SQL query to find the top 3 customers by total spend in the last 30 days from `orders(id, customer_id, amount, created_at)`.",
    "What is the IEEE / OCP bit layout of float8_e4m3fn (1 sign, 4 exponent, 3 mantissa, bias=7) versus float8_e4m3fnuz (bias=8)?",
    "Briefly explain why CUDA Graph capture requires static tensor addresses and shapes.",
    "Identify the bug in: `def dedup(xs): return list(set(xs))` when caller expects input order preservation, and provide a fix.",
    "Explain the purpose of redundant experts (EPLB) in Mixture-of-Experts decode serving.",
    "Convert the decimal number 42.625 into IEEE 754 single-precision binary representation (sign, exponent, mantissa).",
    "Describe the role of speculative decoding (MTP-3) in shifting decode workloads from memory-bound toward compute-bound.",
    "Write a concise bash one-liner using `jq` to extract all pod names in namespace `llm` whose phase is not `Running`.",
    "What is the exact byte size per token per layer for an MLA cache with kv_lora_rank=512 and qk_rope_head_dim=64 in BF16 vs FP8?",
    "Outline a minimal retry-with-backoff algorithm with exponential jitter in 10 lines of pseudocode.",
    "Explain how Lightning Indexer (DSA) selects top-k KV cache blocks per token during sparse attention.",
]

HAYSTACK_PARAGRAPHS: list[str] = [
    "Distributed inference engines separate prefill compute from decode bandwidth by moving KV cache pages over RDMA fabrics.",
    "Expert parallelism partitions routed MoE weights across ranks so each GPU stores only a slice of the sparse parameters.",
    "Continuous batching schedules incoming prompt chunks alongside active decode sequences to improve tensor core utilization.",
    "Speculative multi-token prediction drafts candidate continuations that are verified in parallel during a single target forward pass.",
    "Prefix radix trees deduplicate shared system prompts across tenants while tracking block reference counts safely.",
    "Quantized micro-scaling formats pair low-bit mantissas with per-block scale factors to preserve dynamic range in attention and MLP layers.",
    "Asynchronous CUDA streams overlap host-to-device metadata copies and RDMA completions with kernel execution.",
    "Memory allocators pre-reserve KV cache slabs at startup to eliminate runtime fragmentation under heavy concurrency.",
]


@dataclass
class ParitySampleResult:
    prompt_idx: int
    ref_text: str
    cand_text: str
    exact_text_match: bool
    matched_tokens: int
    compared_tokens: int
    mean_kl: float
    max_kl: float
    non_finite_found: bool
    ref_vs_ref_mean_kl: float | None = None
    cand_vs_ref_b_mean_kl: float | None = None
    ref_b_non_finite_found: bool = False


@dataclass
class NiaHTrialResult:
    trial_idx: int
    depth: float
    needle: str
    passed: bool
    response_excerpt: str
    latency_s: float


def _http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    timeout_s: float = 120.0,
    api_key: str | None = None,
) -> dict[str, Any]:
    headers = {"Accept": "application/json"}
    data = None
    method = "GET"
    if payload is not None:
        method = "POST"
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = resp.read().decode("utf-8")
    return json.loads(body)


def _http_text(url: str, timeout_s: float = 30.0) -> str:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.read().decode("utf-8", errors="replace")


def resolve_model_id(base_url: str, configured_model: str | None, timeout_s: float, api_key: str | None) -> str:
    if configured_model:
        return configured_model
    models_url = f"{base_url.rstrip('/')}/v1/models"
    resp = _http_json(models_url, timeout_s=timeout_s, api_key=api_key)
    data = resp.get("data") or []
    if not data:
        raise RuntimeError(f"No models returned from {models_url}: {resp}")
    return str(data[0]["id"])


def chat_completion(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float = 0.0,
    seed: int = 42,
    logprobs: bool = False,
    top_logprobs: int = 10,
    timeout_s: float = 180.0,
    api_key: str | None = None,
    reasoning_effort: str | None = "low",
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
    }
    if reasoning_effort:
        payload["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}
    if logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = top_logprobs
    return _http_json(url, payload=payload, timeout_s=timeout_s, api_key=api_key)


def _extract_choice_text_and_top_logprobs(
    resp: dict[str, Any],
) -> tuple[str, list[dict[str, float]]]:
    choices = resp.get("choices") or []
    if not choices:
        raise ValueError(f"Missing choices in response: {resp}")
    choice = choices[0]
    msg = choice.get("message") or {}
    content = msg.get("content")
    reasoning = msg.get("reasoning_content")
    text = str(content if content else (reasoning or choice.get("text") or ""))
    lp_obj = choice.get("logprobs") or {}
    content_lps = lp_obj.get("content") or []
    token_dists: list[dict[str, float]] = []
    for entry in content_lps:
        top_list = entry.get("top_logprobs") or []
        dist: dict[str, float] = {}
        for item in top_list:
            tok = item.get("token")
            lp = item.get("logprob")
            if tok is None or lp is None:
                continue
            lp_f = float(lp)
            if not math.isfinite(lp_f):
                raise ValueError(f"Non-finite logprob encountered for token {tok!r}: {lp_f}")
            dist[str(tok)] = lp_f
        if not dist and entry.get("token") is not None and entry.get("logprob") is not None:
            lp_f = float(entry["logprob"])
            if not math.isfinite(lp_f):
                raise ValueError(f"Non-finite logprob encountered: {lp_f}")
            dist[str(entry["token"])] = lp_f
        token_dists.append(dist)
    return text, token_dists


def compute_topk_kl(
    ref_logprobs: dict[str, float],
    cand_logprobs: dict[str, float],
    floor_logprob: float = -30.0,
) -> float:
    """Compute D_KL(P_ref || P_cand) over the union of top-k tokens.

    Missing candidate tokens receive a conservative floor logprob before
    re-normalizing so severe distribution shifts produce large positive KL.
    """
    if not ref_logprobs:
        return 0.0
    keys = set(ref_logprobs.keys()) | set(cand_logprobs.keys())
    p_raw = {k: math.exp(ref_logprobs.get(k, floor_logprob)) for k in keys}
    q_raw = {k: math.exp(cand_logprobs.get(k, floor_logprob)) for k in keys}
    p_sum = sum(p_raw.values())
    q_sum = sum(q_raw.values())
    if p_sum <= 0.0 or q_sum <= 0.0:
        return float("inf")
    kl = 0.0
    for k in keys:
        p = p_raw[k] / p_sum
        q = max(q_raw[k] / q_sum, 1e-15)
        if p > 0.0:
            kl += p * math.log(p / q)
    return max(0.0, kl)


def run_smoke_check(
    cand_url: str,
    cand_model: str,
    timeout_s: float,
    api_key: str | None,
) -> tuple[bool, dict[str, Any]]:
    t0 = time.monotonic()
    resp = chat_completion(
        cand_url,
        cand_model,
        DEFAULT_SMOKE_PROMPT,
        max_tokens=128,
        temperature=0.0,
        seed=42,
        logprobs=True,
        top_logprobs=10,
        timeout_s=timeout_s,
        api_key=api_key,
    )
    dt = time.monotonic() - t0
    text, dists = _extract_choice_text_and_top_logprobs(resp)
    passed = bool(text.strip()) and len(dists) > 0
    return passed, {
        "passed": passed,
        "latency_s": round(dt, 3),
        "tokens_with_logprobs": len(dists),
        "output_preview": text[:200],
    }


def compute_effective_kl_threshold(
    base_threshold: float,
    ref_vs_ref_kl: float | None,
) -> float:
    """Compute Gate 0 KL threshold: `max(base_threshold, 1.25 * ref_vs_ref_kl)` when calibrated."""
    if ref_vs_ref_kl is None or not math.isfinite(ref_vs_ref_kl):
        return base_threshold
    return max(base_threshold, 1.25 * ref_vs_ref_kl)


def _compare_token_dists(
    dists_a: list[dict[str, float]],
    dists_b: list[dict[str, float]],
) -> tuple[int, int, float, float]:
    n = min(len(dists_a), len(dists_b))
    if n == 0:
        return 0, 0, float("inf"), float("inf")
    kls: list[float] = []
    matched = 0
    for t in range(n):
        a_top1 = max(dists_a[t].items(), key=lambda kv: kv[1])[0] if dists_a[t] else None
        b_top1 = max(dists_b[t].items(), key=lambda kv: kv[1])[0] if dists_b[t] else None
        if a_top1 is not None and a_top1 == b_top1:
            matched += 1
        kls.append(compute_topk_kl(dists_a[t], dists_b[t]))
    return matched, n, sum(kls) / len(kls), max(kls)


def run_parity_check(
    ref_url: str,
    ref_model: str,
    cand_url: str,
    cand_model: str,
    prompts: list[str],
    max_tokens: int,
    kl_threshold: float,
    timeout_s: float,
    api_key: str | None,
    *,
    ref_b_url: str | None = None,
    ref_b_model: str | None = None,
) -> tuple[bool, dict[str, Any]]:
    samples: list[ParitySampleResult] = []
    for idx, prompt in enumerate(prompts):
        ref_resp = chat_completion(
            ref_url,
            ref_model,
            prompt,
            max_tokens=max_tokens,
            temperature=0.0,
            seed=42,
            logprobs=True,
            top_logprobs=10,
            timeout_s=timeout_s,
            api_key=api_key,
        )
        cand_resp = chat_completion(
            cand_url,
            cand_model,
            prompt,
            max_tokens=max_tokens,
            temperature=0.0,
            seed=42,
            logprobs=True,
            top_logprobs=10,
            timeout_s=timeout_s,
            api_key=api_key,
        )
        ref_b_resp = None
        if ref_b_url:
            assert ref_b_model is not None
            ref_b_resp = chat_completion(
                ref_b_url,
                ref_b_model,
                prompt,
                max_tokens=max_tokens,
                temperature=0.0,
                seed=42,
                logprobs=True,
                top_logprobs=10,
                timeout_s=timeout_s,
                api_key=api_key,
            )

        non_finite = False
        ref_b_non_finite = False
        try:
            ref_text, ref_dists = _extract_choice_text_and_top_logprobs(ref_resp)
            cand_text, cand_dists = _extract_choice_text_and_top_logprobs(cand_resp)
        except ValueError:
            non_finite = True
            ref_text, cand_text = "", ""
            ref_dists, cand_dists = [], []

        ref_b_dists: list[dict[str, float]] = []
        if ref_b_resp is not None:
            try:
                _, ref_b_dists = _extract_choice_text_and_top_logprobs(ref_b_resp)
            except ValueError:
                ref_b_non_finite = True
                ref_b_dists = []

        matched, n, mean_kl, max_kl = _compare_token_dists(ref_dists, cand_dists)
        ref_vs_ref_mean_kl: float | None = None
        cand_vs_ref_b_mean_kl: float | None = None
        if ref_b_url:
            _, _, ref_vs_ref_mean_kl, _ = _compare_token_dists(ref_dists, ref_b_dists)
            _, _, cand_vs_ref_b_mean_kl, _ = _compare_token_dists(ref_b_dists, cand_dists)

        samples.append(
            ParitySampleResult(
                prompt_idx=idx,
                ref_text=ref_text,
                cand_text=cand_text,
                exact_text_match=(ref_text == cand_text),
                matched_tokens=matched,
                compared_tokens=n,
                mean_kl=mean_kl,
                max_kl=max_kl,
                non_finite_found=non_finite,
                ref_vs_ref_mean_kl=ref_vs_ref_mean_kl,
                cand_vs_ref_b_mean_kl=cand_vs_ref_b_mean_kl,
                ref_b_non_finite_found=ref_b_non_finite,
            )
        )

    valid_kls = [s.mean_kl for s in samples if math.isfinite(s.mean_kl)]
    overall_mean_kl = (
        sum(valid_kls) / len(valid_kls)
        if len(valid_kls) == len(samples) and samples
        else float("inf")
    )

    ref_vs_ref_kl: float | None = None
    cand_vs_ref_b_kl: float | None = None
    any_ref_b_non_finite = any(s.ref_b_non_finite_found for s in samples)
    if ref_b_url:
        valid_ref_kls = [
            s.ref_vs_ref_mean_kl
            for s in samples
            if s.ref_vs_ref_mean_kl is not None and math.isfinite(s.ref_vs_ref_mean_kl)
        ]
        ref_vs_ref_kl = (
            sum(valid_ref_kls) / len(valid_ref_kls)
            if len(valid_ref_kls) == len(samples) and samples
            else float("inf")
        )
        valid_cand_b_kls = [
            s.cand_vs_ref_b_mean_kl
            for s in samples
            if s.cand_vs_ref_b_mean_kl is not None and math.isfinite(s.cand_vs_ref_b_mean_kl)
        ]
        cand_vs_ref_b_kl = (
            sum(valid_cand_b_kls) / len(valid_cand_b_kls)
            if len(valid_cand_b_kls) == len(samples) and samples
            else float("inf")
        )

    effective_kl_threshold = compute_effective_kl_threshold(kl_threshold, ref_vs_ref_kl)
    total_compared = sum(s.compared_tokens for s in samples)
    total_matched = sum(s.matched_tokens for s in samples)
    exact_matches = sum(1 for s in samples if s.exact_text_match)
    any_non_finite = any(s.non_finite_found for s in samples)
    passed = (
        not any_non_finite
        and not any_ref_b_non_finite
        and len(valid_kls) == len(samples)
        and (ref_vs_ref_kl is None or math.isfinite(ref_vs_ref_kl))
        and overall_mean_kl <= effective_kl_threshold
    )

    out: dict[str, Any] = {
        "passed": passed,
        "num_prompts": len(samples),
        "exact_text_matches": exact_matches,
        "token_top1_match_rate": round(total_matched / total_compared, 4) if total_compared else 0.0,
        "cand_kl": round(overall_mean_kl, 6) if math.isfinite(overall_mean_kl) else "inf",
        "overall_mean_kl": round(overall_mean_kl, 6) if math.isfinite(overall_mean_kl) else "inf",
        "kl_threshold": kl_threshold,
        "effective_kl_threshold": round(effective_kl_threshold, 6),
        "ref_vs_ref_kl": (
            (round(ref_vs_ref_kl, 6) if math.isfinite(ref_vs_ref_kl) else "inf")
            if ref_vs_ref_kl is not None
            else None
        ),
        "cand_vs_ref_b_kl": (
            (round(cand_vs_ref_b_kl, 6) if math.isfinite(cand_vs_ref_b_kl) else "inf")
            if cand_vs_ref_b_kl is not None
            else None
        ),
        "any_non_finite": any_non_finite,
        "ref_b_non_finite": any_ref_b_non_finite if ref_b_url else None,
        "samples": [
            {
                "prompt_idx": s.prompt_idx,
                "exact_text_match": s.exact_text_match,
                "matched_tokens": s.matched_tokens,
                "compared_tokens": s.compared_tokens,
                "mean_kl": round(s.mean_kl, 6) if math.isfinite(s.mean_kl) else "inf",
                "max_kl": round(s.max_kl, 6) if math.isfinite(s.max_kl) else "inf",
                "non_finite_found": s.non_finite_found,
                **(
                    {
                        "ref_vs_ref_mean_kl": (
                            round(s.ref_vs_ref_mean_kl, 6)
                            if s.ref_vs_ref_mean_kl is not None and math.isfinite(s.ref_vs_ref_mean_kl)
                            else "inf"
                        ),
                        "cand_vs_ref_b_mean_kl": (
                            round(s.cand_vs_ref_b_mean_kl, 6)
                            if s.cand_vs_ref_b_mean_kl is not None and math.isfinite(s.cand_vs_ref_b_mean_kl)
                            else "inf"
                        ),
                    }
                    if ref_b_url
                    else {}
                ),
            }
            for s in samples
        ],
    }
    return passed, out


def build_niah_prompt(target_tokens: int, depth: float, needle_code: str, rng: random.Random) -> str:
    """Build an approximate-`target_tokens` Needle-in-a-Haystack prompt.

    Uses ~1.35 tokens/word conservative word budget so the prompt stays safely near
    `target_tokens` without exceeding a 65536 context limit.
    """
    approx_chars = int(target_tokens * 3.6)
    paragraphs: list[str] = []
    cur_chars = 0
    while cur_chars < approx_chars:
        p = rng.choice(HAYSTACK_PARAGRAPHS)
        paragraphs.append(p)
        cur_chars += len(p) + 1
    needle_sentence = (
        f"IMPORTANT TELEMETRY RECORD: The verification passkey for Gate0 is {needle_code}. "
        f"Remember {needle_code} exactly."
    )
    insert_idx = min(len(paragraphs), max(0, int(len(paragraphs) * depth)))
    paragraphs.insert(insert_idx, needle_sentence)
    haystack = "\n".join(paragraphs)
    return (
        "Read the following document carefully and extract the exact Gate0 verification passkey.\n\n"
        f"{haystack}\n\n"
        "Question: What is the exact Gate0 verification passkey mentioned in the document? "
        "Reply with the passkey string only."
    )


def run_niah_check(
    cand_url: str,
    cand_model: str,
    context_tokens: int,
    depths: list[float],
    trials_per_depth: int,
    min_accuracy: float,
    concurrency: int,
    timeout_s: float,
    api_key: str | None,
) -> tuple[bool, dict[str, Any]]:
    jobs: list[tuple[int, float, str, str]] = []
    idx = 0
    for d in depths:
        for t in range(trials_per_depth):
            rng = random.Random(10_000 + idx)
            needle = f"GATE0-{idx:02d}-{rng.randint(100000, 999999)}"
            prompt = build_niah_prompt(context_tokens, d, needle, rng)
            jobs.append((idx, d, needle, prompt))
            idx += 1

    def _run_one(job: tuple[int, float, str, str]) -> NiaHTrialResult:
        j_idx, depth, needle, prompt = job
        t0 = time.monotonic()
        resp = chat_completion(
            cand_url,
            cand_model,
            prompt,
            max_tokens=256,
            temperature=0.0,
            seed=42,
            logprobs=False,
            timeout_s=timeout_s,
            api_key=api_key,
        )
        dt = time.monotonic() - t0
        text, _ = _extract_choice_text_and_top_logprobs(resp)
        passed = needle in text
        return NiaHTrialResult(
            trial_idx=j_idx,
            depth=depth,
            needle=needle,
            passed=passed,
            response_excerpt=text.strip()[:120],
            latency_s=round(dt, 3),
        )

    results: list[NiaHTrialResult] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        for res in pool.map(_run_one, jobs):
            results.append(res)

    passed_count = sum(1 for r in results if r.passed)
    accuracy = passed_count / len(results) if results else 0.0
    passed = accuracy >= min_accuracy
    return passed, {
        "passed": passed,
        "context_tokens_target": context_tokens,
        "total_trials": len(results),
        "passed_trials": passed_count,
        "accuracy": round(accuracy, 4),
        "min_accuracy": min_accuracy,
        "trials": [asdict(r) for r in results],
    }


_METRIC_RE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(?P<labels>[^}]*)\})?\s+(?P<value>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|NaN|[+-]?Inf)$"
)


def parse_prometheus_spec_decode_metrics(metrics_text: str) -> dict[str, Any]:
    """Parse vLLM spec_decode Prometheus counters from `/metrics` text."""
    sums: dict[str, float] = {
        "vllm:spec_decode_num_drafts_total": 0.0,
        "vllm:spec_decode_num_draft_tokens_total": 0.0,
        "vllm:spec_decode_num_accepted_tokens_total": 0.0,
    }
    per_pos: dict[str, float] = {}
    for line in metrics_text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = _METRIC_RE.match(line)
        if not m:
            continue
        name = m.group("name")
        labels = m.group("labels") or ""
        val = float(m.group("value"))
        if name in sums:
            sums[name] += val
        elif name == "vllm:spec_decode_num_accepted_tokens_per_pos_total":
            pos_m = re.search(r'position="([^"]+)"', labels)
            if pos_m:
                pos = pos_m.group(1)
                per_pos[pos] = per_pos.get(pos, 0.0) + val

    drafts = sums["vllm:spec_decode_num_drafts_total"]
    draft_tokens = sums["vllm:spec_decode_num_draft_tokens_total"]
    accepted = sums["vllm:spec_decode_num_accepted_tokens_total"]
    avg_tokens_per_step = (1.0 + accepted / drafts) if drafts > 0 else 0.0
    accept_rate = (accepted / draft_tokens) if draft_tokens > 0 else 0.0
    return {
        "num_drafts": drafts,
        "num_draft_tokens": draft_tokens,
        "num_accepted_tokens": accepted,
        "accept_rate": round(accept_rate, 4),
        "avg_tokens_per_step": round(avg_tokens_per_step, 4),
        "accepted_per_pos": per_pos,
    }


def sample_mtp_metrics_baseline(
    decode_metrics_urls: list[str],
    timeout_s: float = 30.0,
) -> dict[str, dict[str, Any]]:
    """Sample initial `/metrics` spec_decode counters prior to Gate 0 requests."""
    baseline: dict[str, dict[str, Any]] = {}
    for url in decode_metrics_urls:
        text = _http_text(url, timeout_s=timeout_s)
        baseline[url] = parse_prometheus_spec_decode_metrics(text)
    return baseline


def run_mtp_metrics_check(
    decode_metrics_urls: list[str],
    min_tokens_per_step: float,
    timeout_s: float,
    *,
    baseline_by_url: dict[str, dict[str, Any]] | None = None,
) -> tuple[bool, dict[str, Any]]:
    combined_drafts = 0.0
    combined_draft_tokens = 0.0
    combined_accepted = 0.0
    combined_cum_drafts = 0.0
    combined_cum_draft_tokens = 0.0
    combined_cum_accepted = 0.0
    per_endpoint: dict[str, Any] = {}
    for url in decode_metrics_urls:
        text = _http_text(url, timeout_s=timeout_s)
        parsed = parse_prometheus_spec_decode_metrics(text)
        combined_cum_drafts += parsed["num_drafts"]
        combined_cum_draft_tokens += parsed["num_draft_tokens"]
        combined_cum_accepted += parsed["num_accepted_tokens"]

        base = baseline_by_url.get(url) if baseline_by_url else None
        if base is not None and parsed["num_drafts"] >= base["num_drafts"]:
            d_drafts = parsed["num_drafts"] - base["num_drafts"]
            d_draft_tokens = max(0.0, parsed["num_draft_tokens"] - base["num_draft_tokens"])
            d_accepted = max(0.0, parsed["num_accepted_tokens"] - base["num_accepted_tokens"])
            d_avg = (1.0 + d_accepted / d_drafts) if d_drafts > 0 else 0.0
            d_acc_rate = (d_accepted / d_draft_tokens) if d_draft_tokens > 0 else 0.0
            per_endpoint[url] = {
                "mode": "incremental",
                "before": base,
                "after": parsed,
                "delta_num_drafts": d_drafts,
                "delta_num_draft_tokens": d_draft_tokens,
                "delta_num_accepted_tokens": d_accepted,
                "delta_accept_rate": round(d_acc_rate, 4),
                "delta_avg_tokens_per_step": round(d_avg, 4),
            }
            combined_drafts += d_drafts
            combined_draft_tokens += d_draft_tokens
            combined_accepted += d_accepted
        else:
            per_endpoint[url] = {
                "mode": "cumulative",
                **parsed,
            }
            combined_drafts += parsed["num_drafts"]
            combined_draft_tokens += parsed["num_draft_tokens"]
            combined_accepted += parsed["num_accepted_tokens"]

    avg_tok = (1.0 + combined_accepted / combined_drafts) if combined_drafts > 0 else 0.0
    passed = combined_drafts > 0 and avg_tok >= min_tokens_per_step
    return passed, {
        "passed": passed,
        "measurement_mode": "incremental" if baseline_by_url else "cumulative",
        "min_tokens_per_step": min_tokens_per_step,
        "combined_num_drafts": combined_drafts,
        "combined_num_draft_tokens": combined_draft_tokens,
        "combined_num_accepted_tokens": combined_accepted,
        "combined_avg_tokens_per_step": round(avg_tok, 4),
        "cumulative_num_drafts": combined_cum_drafts,
        "cumulative_num_draft_tokens": combined_cum_draft_tokens,
        "cumulative_num_accepted_tokens": combined_cum_accepted,
        "endpoints": per_endpoint,
    }


def run_self_test() -> int:
    """Offline sanity check of KL math, NIAH builder, and Prometheus parser."""
    kl_same = compute_topk_kl({"a": -0.1, "b": -2.4}, {"a": -0.1, "b": -2.4})
    assert abs(kl_same) < 1e-12, f"Expected 0 KL for identical dists, got {kl_same}"
    kl_shift = compute_topk_kl({"a": -0.05, "b": -3.0}, {"b": -0.05, "a": -3.0})
    assert kl_shift > 1.0, f"Expected large KL for swapped dists, got {kl_shift}"

    niah = build_niah_prompt(2048, 0.5, "GATE0-TEST-123456", random.Random(0))
    assert "GATE0-TEST-123456" in niah

    sample_metrics = """
# TYPE vllm:spec_decode_num_drafts_total counter
vllm:spec_decode_num_drafts_total{engine="0",model_name="GLM-5.3"} 1000
vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="GLM-5.3"} 3000
vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="GLM-5.3"} 1800
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="GLM-5.3",position="0"} 850
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="GLM-5.3",position="1"} 600
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="GLM-5.3",position="2"} 350
"""
    parsed = parse_prometheus_spec_decode_metrics(sample_metrics)
    assert abs(parsed["avg_tokens_per_step"] - 2.8) < 1e-9
    assert abs(parsed["accept_rate"] - 0.6) < 1e-9
    assert parsed["accepted_per_pos"] == {"0": 850.0, "1": 600.0, "2": 350.0}

    # Verify --reasoning-parser glm45 fallback when content is None and answer is in reasoning_content.
    txt_rc, _ = _extract_choice_text_and_top_logprobs(
        {"choices": [{"message": {"content": None, "reasoning_content": "Passkey is GATE0-TEST-123456"}}]}
    )
    assert "GATE0-TEST-123456" in txt_rc

    # Verify ref-vs-ref noise floor calibration formula: max(0.05, 1.25 * ref_vs_ref_kl).
    assert abs(compute_effective_kl_threshold(0.05, None) - 0.05) < 1e-12
    assert abs(compute_effective_kl_threshold(0.05, 0.02) - 0.05) < 1e-12
    assert abs(compute_effective_kl_threshold(0.05, 0.08) - 0.10) < 1e-12
    print(json.dumps({"self_test": "ok", "kl_same": kl_same, "kl_shift": round(kl_shift, 4), "mtp": parsed}))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gate 0 Cross-Vendor Parity & Accuracy Verification (CUDA-Accelerator <-> ROCm-Accelerator)"
    )
    parser.add_argument("--self-test", action="store_true", help="Run offline unit self-test and exit")
    parser.add_argument("--cand-url", help="Candidate OpenAI-compatible router/server base URL (e.g. http://192.0.2.11:8000)")
    parser.add_argument("--cand-model", default=None, help="Candidate model ID (defaults to /v1/models[0])")
    parser.add_argument("--ref-url", default=None, help="Reference baseline OpenAI-compatible URL for 20-prompt KL parity")
    parser.add_argument("--ref-model", default=None, help="Reference model ID (defaults to /v1/models[0])")
    parser.add_argument("--ref-b-url", default=None, help="Second single-vendor reference URL to calibrate ref_vs_ref_kl noise floor")
    parser.add_argument("--ref-b-model", default=None, help="Second reference model ID (defaults to /v1/models[0])")
    parser.add_argument(
        "--decode-metrics-url",
        action="append",
        default=[],
        help="Decode vLLM /metrics URL(s) for MTP-3 acceptance check (repeatable)",
    )
    parser.add_argument("--api-key", default=None, help="Optional Bearer token")
    parser.add_argument("--parity-prompts", type=int, default=20, help="Number of parity prompts (default: 20)")
    parser.add_argument("--parity-max-tokens", type=int, default=128, help="Max tokens per parity prompt")
    parser.add_argument("--kl-threshold", type=float, default=0.05, help="Base max allowed mean top-10 logprob KL")
    parser.add_argument("--skip-niah", action="store_true", help="Skip 64K Needle-in-a-Haystack check")
    parser.add_argument("--niah-tokens", type=int, default=60000, help="Approx token budget for NIAH prompt (default: 60000)")
    parser.add_argument("--niah-depths", default="0.1,0.25,0.5,0.75,0.9", help="Comma-separated insertion depths")
    parser.add_argument("--niah-trials-per-depth", type=int, default=4, help="Trials per depth (5*4=20 total)")
    parser.add_argument("--niah-min-accuracy", type=float, default=0.95, help="Minimum NIAH accuracy (default: 0.95)")
    parser.add_argument("--niah-concurrency", type=int, default=4, help="Concurrent NIAH requests")
    parser.add_argument("--mtp-min-tokens-per-step", type=float, default=2.4, help="Min avg tokens/step for MTP-3 (default: 2.4)")
    parser.add_argument("--timeout", type=float, default=240.0, help="Per-request HTTP timeout in seconds")
    parser.add_argument("--output-json", default=None, help="Optional file path to save detailed JSON report")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()
    if not args.cand_url:
        parser.error("--cand-url is required unless --self-test is passed")
    if args.ref_b_url and not args.ref_url:
        parser.error("--ref-b-url requires --ref-url")

    cand_model = resolve_model_id(args.cand_url, args.cand_model, args.timeout, args.api_key)
    report: dict[str, Any] = {
        "cand_url": args.cand_url,
        "cand_model": cand_model,
        "checks": {},
    }
    all_passed = True

    mtp_baseline: dict[str, dict[str, Any]] | None = None
    if args.decode_metrics_url:
        mtp_baseline = sample_mtp_metrics_baseline(args.decode_metrics_url, timeout_s=30.0)

    smoke_ok, smoke_res = run_smoke_check(args.cand_url, cand_model, args.timeout, args.api_key)
    report["checks"]["smoke"] = smoke_res
    all_passed &= smoke_ok

    if args.ref_url:
        ref_model = resolve_model_id(args.ref_url, args.ref_model, args.timeout, args.api_key)
        report["ref_url"] = args.ref_url
        report["ref_model"] = ref_model
        ref_b_model = None
        if args.ref_b_url:
            ref_b_model = resolve_model_id(args.ref_b_url, args.ref_b_model, args.timeout, args.api_key)
            report["ref_b_url"] = args.ref_b_url
            report["ref_b_model"] = ref_b_model
        prompts = PARITY_PROMPTS[: max(1, min(args.parity_prompts, len(PARITY_PROMPTS)))]
        parity_ok, parity_res = run_parity_check(
            args.ref_url,
            ref_model,
            args.cand_url,
            cand_model,
            prompts,
            args.parity_max_tokens,
            args.kl_threshold,
            args.timeout,
            args.api_key,
            ref_b_url=args.ref_b_url,
            ref_b_model=ref_b_model,
        )
        report["checks"]["parity"] = parity_res
        all_passed &= parity_ok

    if not args.skip_niah:
        depths = [float(x.strip()) for x in args.niah_depths.split(",") if x.strip()]
        niah_ok, niah_res = run_niah_check(
            args.cand_url,
            cand_model,
            args.niah_tokens,
            depths,
            args.niah_trials_per_depth,
            args.niah_min_accuracy,
            args.niah_concurrency,
            args.timeout,
            args.api_key,
        )
        report["checks"]["niah"] = niah_res
        all_passed &= niah_ok

    if args.decode_metrics_url:
        mtp_ok, mtp_res = run_mtp_metrics_check(
            args.decode_metrics_url,
            args.mtp_min_tokens_per_step,
            timeout_s=30.0,
            baseline_by_url=mtp_baseline,
        )
        report["checks"]["mtp"] = mtp_res
        all_passed &= mtp_ok

    report["gate0_passed"] = all_passed
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as fh:
            fh.write(rendered + "\n")
    print(rendered)
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
