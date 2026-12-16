#!/usr/bin/env python3
"""Prometheus & vLLM bench result summarizer for Campaign 5 (Exp-9 dfkv L3 A/B)."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

_METRIC_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([+-]?[0-9eE.+\-]+|NaN|[+-]?Inf)$"
)


def _parse_labels(raw: str | None) -> dict[str, str]:
    if not raw:
        return {}
    labels: dict[str, str] = {}
    for part in raw.split(","):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        labels[k.strip()] = v.strip().strip('"')
    return labels


def parse_prometheus_text(text: str) -> dict[str, list[tuple[dict[str, str], float]]]:
    parsed: dict[str, list[tuple[dict[str, str], float]]] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        m = _METRIC_LINE_RE.match(s)
        if not m:
            continue
        name, raw_labels, raw_val = m.groups()
        try:
            val = float(raw_val)
        except ValueError:
            continue
        parsed.setdefault(name, []).append((_parse_labels(raw_labels), val))
    return parsed


def _sum_metric(parsed: dict[str, list[tuple[dict[str, str], float]]], names: tuple[str, ...]) -> float:
    for name in names:
        entries = parsed.get(name)
        if entries:
            return sum(v for _, v in entries)
    return 0.0


def _sum_by_label(
    parsed: dict[str, list[tuple[dict[str, str], float]]],
    metric_name: str,
    label_key: str,
) -> dict[str, float]:
    out: dict[str, float] = {}
    for labels, val in parsed.get(metric_name, []):
        lv = labels.get(label_key, "unknown")
        out[lv] = out.get(lv, 0.0) + val
    return out


def compute_metrics_delta(before_text: str, after_text: str) -> dict[str, Any]:
    b = parse_prometheus_text(before_text)
    a = parse_prometheus_text(after_text)

    queries = max(0.0, _sum_metric(a, ("vllm:prefix_cache_queries_total", "vllm:prefix_cache_queries")) - _sum_metric(b, ("vllm:prefix_cache_queries_total", "vllm:prefix_cache_queries")))
    local_hits = max(0.0, _sum_metric(a, ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_hits")) - _sum_metric(b, ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_hits")))
    ext_queries = max(0.0, _sum_metric(a, ("vllm:external_prefix_cache_queries_total", "vllm:external_prefix_cache_queries")) - _sum_metric(b, ("vllm:external_prefix_cache_queries_total", "vllm:external_prefix_cache_queries")))
    ext_hits = max(0.0, _sum_metric(a, ("vllm:external_prefix_cache_hits_total", "vllm:external_prefix_cache_hits")) - _sum_metric(b, ("vllm:external_prefix_cache_hits_total", "vllm:external_prefix_cache_hits")))

    b_src = _sum_by_label(b, "vllm:prompt_tokens_cached_by_source_total", "source")
    a_src = _sum_by_label(a, "vllm:prompt_tokens_cached_by_source_total", "source")
    by_source = {
        k: max(0.0, a_src.get(k, 0.0) - b_src.get(k, 0.0))
        for k in sorted(set(b_src) | set(a_src))
    }

    dfkv_extra: dict[str, float] = {}
    for name in sorted(set(a.keys())):
        low = name.lower()
        if ("dfkv" in low or "lmcache" in low) and name.endswith("_total"):
            delta = _sum_metric(a, (name,)) - _sum_metric(b, (name,))
            dfkv_extra[name] = max(0.0, delta)

    total_hits = local_hits + ext_hits
    return {
        "prefix_cache_queries": queries,
        "prefix_cache_hits_local": local_hits,
        "external_prefix_cache_queries": ext_queries,
        "external_prefix_cache_hits": ext_hits,
        "total_prefix_cache_hits": total_hits,
        "local_hit_rate": round(local_hits / queries, 4) if queries > 0 else 0.0,
        "external_hit_rate": round(ext_hits / queries, 4) if queries > 0 else 0.0,
        "combined_hit_rate": round(total_hits / queries, 4) if queries > 0 else 0.0,
        "cached_tokens_by_source": by_source,
        "dfkv_extra_counters": dfkv_extra,
    }


def summarize_run_dir(run_dir: Path, *, phase_prefix: str = "") -> dict[str, Any]:
    prefix = f"{phase_prefix}_" if phase_prefix else ""
    result_path = run_dir / f"{prefix}result.json"
    if not result_path.is_file():
        result_path = run_dir / "result.json"
    result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else {}

    role_deltas: dict[str, Any] = {}
    for after_file in sorted(run_dir.glob(f"metrics_{prefix}after_*.txt")):
        role = after_file.name[len(f"metrics_{prefix}after_") : -4]
        before_file = run_dir / f"metrics_{prefix}before_{role}.txt"
        before_text = before_file.read_text(encoding="utf-8", errors="ignore") if before_file.is_file() else ""
        after_text = after_file.read_text(encoding="utf-8", errors="ignore")
        role_deltas[role] = compute_metrics_delta(before_text, after_text)

    completed = int(result.get("completed", 0) or 0)
    failed = int(result.get("failed", 0) or 0)
    total_output_tokens = float(result.get("total_output_tokens", 0.0) or 0.0)
    duration_s = float(result.get("duration", 0.0) or 0.0)
    output_tok_s = float(result.get("output_throughput", 0.0) or (total_output_tokens / duration_s if duration_s > 0 else 0.0))

    p_roles = {k: v for k, v in role_deltas.items() if k.startswith("p")}
    agg_roles = p_roles if p_roles else role_deltas
    agg_queries = sum(r["prefix_cache_queries"] for r in agg_roles.values())
    agg_local = sum(r["prefix_cache_hits_local"] for r in agg_roles.values())
    agg_ext = sum(r["external_prefix_cache_hits"] for r in agg_roles.values())

    return {
        "run_dir": str(run_dir),
        "phase": phase_prefix or "main",
        "completed": completed,
        "failed": failed,
        "duration_s": round(duration_s, 3),
        "output_tok_s": round(output_tok_s, 2),
        "output_tpm": round(output_tok_s * 60.0, 1),
        "p50_ttft_s": round((result.get("p50_ttft_ms", 0.0) or 0.0) / 1000.0, 4) if "p50_ttft_ms" in result else result.get("p50_ttft_s"),
        "p95_ttft_s": round((result.get("p95_ttft_ms", 0.0) or 0.0) / 1000.0, 4) if "p95_ttft_ms" in result else result.get("p95_ttft_s"),
        "p95_tpot_ms": result.get("p95_tpot_ms"),
        "p99_tpot_ms": result.get("p99_tpot_ms"),
        "prefix_cache_queries_p": agg_queries,
        "prefix_cache_hits_local_p": agg_local,
        "external_prefix_cache_hits_p": agg_ext,
        "local_hit_rate_p": round(agg_local / agg_queries, 4) if agg_queries > 0 else 0.0,
        "external_hit_rate_p": round(agg_ext / agg_queries, 4) if agg_queries > 0 else 0.0,
        "combined_hit_rate_p": round((agg_local + agg_ext) / agg_queries, 4) if agg_queries > 0 else 0.0,
        "roles": role_deltas,
    }


def compare_ab(baseline: dict[str, Any], dfkv: dict[str, Any]) -> dict[str, Any]:
    b_tpm = float(baseline.get("output_tpm") or 0.0)
    d_tpm = float(dfkv.get("output_tpm") or 0.0)
    b_ttft = float(baseline.get("p95_ttft_s") or 0.0)
    d_ttft = float(dfkv.get("p95_ttft_s") or 0.0)
    b_tpot = float(baseline.get("p95_tpot_ms") or 0.0)
    d_tpot = float(dfkv.get("p95_tpot_ms") or 0.0)
    return {
        "baseline_hbm_only": baseline,
        "champion_plus_dfkv": dfkv,
        "output_tpm_speedup": round(d_tpm / b_tpm, 4) if b_tpm > 0 else None,
        "output_tpm_gain_pct": round((d_tpm - b_tpm) / b_tpm * 100.0, 2) if b_tpm > 0 else None,
        "p95_ttft_reduction_pct": round((b_ttft - d_ttft) / b_ttft * 100.0, 2) if b_ttft > 0 else None,
        "p95_tpot_delta_ms": round(d_tpot - b_tpot, 3),
        "external_hit_rate_gain": round(
            float(dfkv.get("external_hit_rate_p", 0.0)) - float(baseline.get("external_hit_rate_p", 0.0)),
            4,
        ),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Summarize and compare Exp-9 dfkv telemetry")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--phase", default="", help="Optional metric/result prefix (e.g. cold or hot)")
    p.add_argument("--baseline-dir", type=Path, default=None, help="Optional HBM-only baseline dir for A/B diff")
    p.add_argument("--out-file", type=Path, default=None)
    args = p.parse_args(argv)

    summary = summarize_run_dir(args.run_dir, phase_prefix=args.phase)
    if args.baseline_dir is not None:
        base_summary = summarize_run_dir(args.baseline_dir, phase_prefix=args.phase)
        out: Any = compare_ab(base_summary, summary)
    else:
        out = summary

    rendered = json.dumps(out, indent=2, ensure_ascii=False)
    if args.out_file is not None:
        args.out_file.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
