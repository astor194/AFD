#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Safe, subprocess-isolated AITER a8w8_blockscale GEMM tuner for DPxTP1 ROCm-Accelerator (gfx942, cu_num=304).

Fixes the R8 `tune_aiter_a8w8_dp_tp1.py` HSA_STATUS_ERROR_MEMORY_FAULT crash by:
  1. Inspecting `gemm_a8w8_blockscale_cktile` C++ override signature dynamically
     (`preshuffleB` vs `isBpreshuffled`) instead of assuming stub parameter names.
  2. Validating `x_scale` layout (`[k_blocks, M]` vs `[M, k_blocks]`) per backend
     inside isolated subprocesses with `torch.cuda.synchronize()` + FP32 reference check.
  3. Filtering out empty/NaN kernelNames and running candidate benchmarks inside
     isolated worker subprocesses with line-by-line JSONL checkpointing. Any
     HSA_STATUS_ERROR_MEMORY_FAULT / SIGSEGV / SIGABRT / timeout only kills the
     child worker; the faulting `(N, K, libtype, kernelName, splitK)` is
     quarantined and a fresh subprocess continues with the remaining tasks.
  4. Enforcing Gate 0 numerical accuracy (`cos_sim >= 0.999` and `errRatio <= 0.05`
     against PyTorch FP32 reference) on every accepted row.
  5. Deduplicating merged CSV rows and verifying `verify_misses == 0` through
     AITER's own `get_CKGEMM_config()`.
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

DEFAULT_NK_SHAPES: list[tuple[int, int]] = [
    (4096, 6144),
    (16384, 2048),
    (24576, 6144),
    (6144, 12288),
    (6144, 16384),
    (28672, 512),
]

DEFAULT_M_VALUES: list[int] = [
    1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36,
    40, 44, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128,
    160, 192, 224, 256, 320, 384, 448, 512, 640,
]

CSV_FIELDS = [
    "gfx",
    "cu_num",
    "M",
    "N",
    "K",
    "libtype",
    "kernelId",
    "splitK",
    "us",
    "kernelName",
    "tflops",
    "bw",
    "errRatio",
]

DEFAULT_MIN_COS_SIM = 0.999
DEFAULT_MAX_ERR_RATIO = 0.05


def parse_warnings_file(path: Path) -> set[tuple[int, int, int]]:
    """Extract (M, N, K) triples from AITER fallback warning lines."""
    pat = re.compile(r"shape is M:(\d+),\s*N:(\d+),\s*K:(\d+),\s*not found tuned config")
    shapes: set[tuple[int, int, int]] = set()
    if not path.exists():
        return shapes
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = pat.search(line)
        if m:
            shapes.add((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    return shapes


def is_valid_kernel_name(kname: str | None) -> bool:
    """Reject empty, whitespace-only, or placeholder NaN/None kernel names."""
    if kname is None:
        return False
    s = kname.strip()
    if not s or s.lower() in ("nan", "none", "null"):
        return False
    return True


def load_candidate_kernels(
    base_csv: Path,
    gfx_filter: str = "gfx942",
    include_cktile: bool = True,
) -> list[tuple[str, int, str]]:
    """Collect unique valid (libtype, kernelId, kernelName) from existing AITER tuned CSV."""
    allowed_libs = ("ck", "cktile") if include_cktile else ("ck",)
    candidates: dict[tuple[str, str], int] = {}
    with base_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            gfx = (row.get("gfx") or "").strip()
            if gfx_filter and gfx and gfx != gfx_filter:
                continue
            libtype = (row.get("libtype") or "").strip()
            kname = (row.get("kernelName") or "").strip()
            if libtype not in allowed_libs or not is_valid_kernel_name(kname):
                continue
            try:
                kid = int(float(row.get("kernelId") or 0))
            except ValueError:
                kid = 0
            key = (libtype, kname)
            if key not in candidates:
                candidates[key] = kid
    # Prefer smaller-tile CK kernels first, then CKTile
    out = [(lib, kid, name) for (lib, name), kid in candidates.items()]
    out.sort(
        key=lambda x: (
            0 if x[0] == "ck" else 1,
            0 if "16x" in x[2] else 1,
            x[1],
            x[2],
        )
    )
    return out


def load_merged_csv(
    base_csv: Path,
) -> dict[tuple[str, int, int, int, int], dict[str, str]]:
    """Load CSV rows keyed by (gfx, cu_num, M, N, K), deduplicated by lowest `us`."""
    merged: dict[tuple[str, int, int, int, int], dict[str, str]] = {}
    if not base_csv.exists():
        return merged
    with base_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            gfx = (row.get("gfx") or "").strip()
            kname = (row.get("kernelName") or "").strip()
            if not gfx or not is_valid_kernel_name(kname):
                continue
            try:
                cu = int(float(row["cu_num"]))
                m = int(float(row["M"]))
                n = int(float(row["N"]))
                k = int(float(row["K"]))
                us_val = float(row.get("us") or "inf")
            except (KeyError, ValueError, TypeError):
                continue
            key = (gfx, cu, m, n, k)
            prev = merged.get(key)
            if prev is None:
                merged[key] = row
            else:
                try:
                    prev_us = float(prev.get("us") or "inf")
                except ValueError:
                    prev_us = float("inf")
                if us_val < prev_us:
                    merged[key] = row
    return merged


def compute_accuracy_metrics(out_tensor, ref_tensor) -> tuple[float, float, bool]:
    """Compute (cos_sim, err_ratio, all_finite) against FP32 reference."""
    import torch
    import torch.nn.functional as F

    out_f = out_tensor.float()
    ref_f = ref_tensor.float()
    all_finite = bool(torch.isfinite(out_f).all().item())
    if not all_finite:
        return float("nan"), float("inf"), False

    ref_norm = float(ref_f.norm().item())
    out_norm = float(out_f.norm().item())
    if ref_norm == 0.0 and out_norm == 0.0:
        cos_sim = 1.0
    elif ref_norm == 0.0 or out_norm == 0.0:
        cos_sim = 0.0
    else:
        cos_sim = float(
            F.cosine_similarity(out_f.reshape(-1), ref_f.reshape(-1), dim=0).item()
        )
    denom = ref_f.abs().sum().clamp(min=1e-6)
    err_ratio = float(((out_f - ref_f).abs().sum() / denom).item())
    return cos_sim, err_ratio, all_finite


def is_accuracy_acceptable(
    cos_sim: float,
    err_ratio: float,
    all_finite: bool,
    min_cos_sim: float = DEFAULT_MIN_COS_SIM,
    max_err_ratio: float = DEFAULT_MAX_ERR_RATIO,
) -> bool:
    if not all_finite:
        return False
    if not (math.isfinite(cos_sim) and math.isfinite(err_ratio)):
        return False
    return cos_sim >= min_cos_sim and err_ratio <= max_err_ratio


def _build_kernel_kwargs(fn, split_k: int, kernel_name: str, is_cktile: bool) -> dict[str, Any]:
    """Build exact keyword arguments matching the runtime C++/pybind signature."""
    kwargs: dict[str, Any] = {}
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        params = {}
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if is_cktile and not has_varkw:
        if "preshuffleB" in params:
            kwargs["preshuffleB"] = False
        elif "isBpreshuffled" in params:
            kwargs["isBpreshuffled"] = False
    if not params or has_varkw or "splitK" in params:
        kwargs["splitK"] = int(split_k)
    if not params or has_varkw or "kernelName" in params:
        kwargs["kernelName"] = str(kernel_name)
    return kwargs


def _make_inputs(m: int, n: int, k: int, device: str = "cuda"):
    import torch
    from aiter.utility import dtypes

    torch.manual_seed(0)
    x_bf16 = (torch.randn((m, k), device=device, dtype=torch.bfloat16) * 0.25).contiguous()
    w_bf16 = (torch.randn((n, k), device=device, dtype=torch.bfloat16) * 0.25).contiguous()

    fp8_max = torch.finfo(dtypes.fp8).max
    k_blocks = math.ceil(k / 128)
    n_blocks = math.ceil(n / 128)

    x_pad = torch.zeros((m, k_blocks * 128), device=device, dtype=torch.float32)
    x_pad[:, :k] = x_bf16.float()
    x_blk = x_pad.view(m, k_blocks, 128)
    xs_mk = (x_blk.abs().amax(dim=2).clamp(min=1e-6) / fp8_max).contiguous()  # [M, k_blocks]
    xq = (x_blk / xs_mk.unsqueeze(2)).view(m, k_blocks * 128)[:, :k].to(dtypes.fp8).contiguous()

    w_pad = torch.zeros((n_blocks * 128, k_blocks * 128), device=device, dtype=torch.float32)
    w_pad[:n, :k] = w_bf16.float()
    w_blk = w_pad.view(n_blocks, 128, k_blocks, 128)
    ws_nk = (w_blk.abs().amax(dim=(1, 3)).clamp(min=1e-6) / fp8_max).contiguous()  # [n_blocks, k_blocks]
    wq = (
        (w_blk / ws_nk[:, None, :, None])
        .view(n_blocks * 128, k_blocks * 128)[:n, :k]
        .to(dtypes.fp8)
        .contiguous()
    )

    xs_full = xs_mk.repeat_interleave(128, dim=1)[:, :k]
    ws_full = ws_nk.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)[:n, :k]
    ref = torch.matmul(xq.float() * xs_full, (wq.float() * ws_full).t())
    return xq, wq, xs_mk, ws_nk, ref


def _validate_launch_tensors(xq, wq, xs, ws_nk, out, kernel_name: str) -> str | None:
    if not is_valid_kernel_name(kernel_name):
        return "invalid_kernel_name"
    for name, t in (("xq", xq), ("wq", wq), ("x_scale", xs), ("w_scale", ws_nk), ("out", out)):
        if not t.is_contiguous():
            return f"{name}_not_contiguous"
    if xs.dtype != ws_nk.dtype:
        return "scale_dtype_mismatch"
    return None


def _run_single_bench(
    fn,
    is_cktile: bool,
    xq,
    wq,
    xs,
    ws_nk,
    out,
    split_k: int,
    kernel_name: str,
    ref,
    warmup: int,
    iters: int,
    min_cos_sim: float,
    max_err_ratio: float,
) -> dict[str, Any]:
    import torch

    err_msg = _validate_launch_tensors(xq, wq, xs, ws_nk, out, kernel_name)
    if err_msg is not None:
        return {"status": "REJECT", "reason": err_msg}

    kwargs = _build_kernel_kwargs(fn, split_k=split_k, kernel_name=kernel_name, is_cktile=is_cktile)
    try:
        out.zero_()
        fn(xq, wq, xs, ws_nk, out, **kwargs)
        torch.cuda.synchronize()
    except Exception as exc:
        return {"status": "REJECT", "reason": f"launch_exc:{type(exc).__name__}:{exc}"}

    cos_sim, err_ratio, all_finite = compute_accuracy_metrics(out, ref)
    if not is_accuracy_acceptable(
        cos_sim, err_ratio, all_finite, min_cos_sim=min_cos_sim, max_err_ratio=max_err_ratio
    ):
        return {
            "status": "REJECT",
            "reason": "accuracy_fail",
            "cos_sim": cos_sim,
            "err_ratio": err_ratio,
            "all_finite": all_finite,
        }

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    try:
        for _ in range(warmup):
            fn(xq, wq, xs, ws_nk, out, **kwargs)
        torch.cuda.synchronize()

        start.record()
        for _ in range(iters):
            fn(xq, wq, xs, ws_nk, out, **kwargs)
        end.record()
        torch.cuda.synchronize()
    except Exception as exc:
        return {"status": "REJECT", "reason": f"timing_exc:{type(exc).__name__}:{exc}"}

    us = (start.elapsed_time(end) * 1000.0) / float(max(1, iters))
    if not math.isfinite(us) or us <= 0.0:
        return {"status": "REJECT", "reason": "invalid_us"}
    return {
        "status": "OK",
        "us": us,
        "cos_sim": cos_sim,
        "err_ratio": err_ratio,
    }


def _emit_jsonl(record: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(record, sort_keys=True) + "\n")
    sys.stdout.flush()


def _worker_probe_layout(libtype: str, kernel_name: str) -> int:
    """Subprocess probe: detect exact x_scale layout using synchronize() + FP32 reference."""
    import torch
    from aiter.utility import dtypes
    from aiter.ops.gemm_op_a8w8 import (
        gemm_a8w8_blockscale_ck,
        gemm_a8w8_blockscale_cktile,
    )

    fn = gemm_a8w8_blockscale_ck if libtype == "ck" else gemm_a8w8_blockscale_cktile
    is_cktile = libtype == "cktile"
    m, n, k = 16, 4096, 6144
    xq, wq, xs_mk, ws_nk, ref = _make_inputs(m, n, k)
    xs_km = xs_mk.t().contiguous()
    out = torch.empty((m, n), device="cuda", dtype=dtypes.bf16)

    best_layout = None
    best_cos = -1.0
    for layout_name, xs in (("km", xs_km), ("mk", xs_mk)):
        kwargs = _build_kernel_kwargs(fn, split_k=0, kernel_name=kernel_name, is_cktile=is_cktile)
        try:
            out.zero_()
            fn(xq, wq, xs, ws_nk, out, **kwargs)
            torch.cuda.synchronize()
            cos_sim, err_ratio, all_finite = compute_accuracy_metrics(out, ref)
            _emit_jsonl(
                {
                    "event": "probe",
                    "libtype": libtype,
                    "layout": layout_name,
                    "cos_sim": cos_sim,
                    "err_ratio": err_ratio,
                    "all_finite": all_finite,
                }
            )
            if is_accuracy_acceptable(cos_sim, err_ratio, all_finite) and cos_sim > best_cos:
                best_cos = cos_sim
                best_layout = layout_name
        except Exception as exc:
            _emit_jsonl(
                {
                    "event": "probe_err",
                    "libtype": libtype,
                    "layout": layout_name,
                    "error": f"{type(exc).__name__}:{exc}",
                }
            )
    _emit_jsonl({"event": "probe_result", "libtype": libtype, "layout": best_layout})
    return 0 if best_layout is not None else 1


def _worker_run_tasks(tasks_file: Path, warmup: int, iters: int, min_cos_sim: float, max_err_ratio: float) -> int:
    """Subprocess worker: execute benchmark tasks from JSONL file with line-by-line STARTED/RESULT flush."""
    import torch
    from aiter.utility import dtypes
    from aiter.ops.gemm_op_a8w8 import (
        gemm_a8w8_blockscale_ck,
        gemm_a8w8_blockscale_cktile,
    )

    tasks = [
        json.loads(line)
        for line in tasks_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    input_cache: dict[tuple[int, int, int], tuple[Any, Any, Any, Any, Any, Any, Any]] = {}

    for task in tasks:
        task_id = task["task_id"]
        _emit_jsonl({"event": "STARTED", "task_id": task_id})

        m = int(task["m"])
        n = int(task["n"])
        k = int(task["k"])
        libtype = task["libtype"]
        kernel_name = task["kernel_name"]
        split_k = int(task["split_k"])
        xs_layout = task["xs_layout"]

        shape_key = (m, n, k)
        if shape_key not in input_cache:
            # Keep cache small to avoid OOM across many shapes
            if len(input_cache) >= 2:
                input_cache.clear()
            xq, wq, xs_mk, ws_nk, ref = _make_inputs(m, n, k)
            xs_km = xs_mk.t().contiguous()
            out = torch.empty((m, n), device="cuda", dtype=dtypes.bf16)
            input_cache[shape_key] = (xq, wq, xs_km, xs_mk, ws_nk, out, ref)

        xq, wq, xs_km, xs_mk, ws_nk, out, ref = input_cache[shape_key]
        xs = xs_km if xs_layout == "km" else xs_mk
        fn = gemm_a8w8_blockscale_ck if libtype == "ck" else gemm_a8w8_blockscale_cktile
        res = _run_single_bench(
            fn=fn,
            is_cktile=(libtype == "cktile"),
            xq=xq,
            wq=wq,
            xs=xs,
            ws_nk=ws_nk,
            out=out,
            split_k=split_k,
            kernel_name=kernel_name,
            ref=ref,
            warmup=warmup,
            iters=iters,
            min_cos_sim=min_cos_sim,
            max_err_ratio=max_err_ratio,
        )
        res["event"] = "RESULT"
        res["task_id"] = task_id
        _emit_jsonl(res)
    return 0


def probe_x_scale_layout_isolated(
    libtype: str,
    kernel_name: str,
    worker_cmd_prefix: list[str] | None = None,
    timeout_s: float = 60.0,
) -> str | None:
    """Run x_scale layout probe inside an isolated subprocess."""
    cmd = (worker_cmd_prefix or [sys.executable, str(Path(__file__).resolve())]) + [
        "--worker-probe",
        "--probe-libtype",
        libtype,
        "--probe-kernel-name",
        kernel_name,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        print(f"[tuner-safe] layout probe for {libtype} timed out after {timeout_s}s")
        return None

    layout: str | None = None
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("event") == "probe":
            print(
                f"[tuner-safe] probe {libtype} layout={rec.get('layout')} "
                f"cos_sim={rec.get('cos_sim')} err_ratio={rec.get('err_ratio')} finite={rec.get('all_finite')}"
            )
        elif rec.get("event") == "probe_result":
            layout = rec.get("layout")
    if proc.returncode != 0 or layout is None:
        stderr_tail = "\n".join(proc.stderr.splitlines()[-10:])
        print(f"[tuner-safe] layout probe failed for {libtype} (rc={proc.returncode}): {stderr_tail}")
        return None
    return layout


def run_tasks_isolated(
    tasks: list[dict[str, Any]],
    *,
    warmup: int,
    iters: int,
    min_cos_sim: float,
    max_err_ratio: float,
    isolation_mode: str = "adaptive",
    task_timeout_s: float = 120.0,
    worker_cmd_prefix: list[str] | None = None,
) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
    """Execute benchmark tasks in isolated subprocesses, quarantining any crashing kernel.

    Returns (results_by_task_id, fault_events).
    """
    base_cmd = worker_cmd_prefix or [sys.executable, str(Path(__file__).resolve())]
    results: dict[int, dict[str, Any]] = {}
    fault_events: list[dict[str, Any]] = []
    banned_combos: set[tuple[int, int, str, str, int]] = set()

    if isolation_mode == "per-task":
        batches: list[list[dict[str, Any]]] = [[t] for t in tasks]
    elif isolation_mode == "per-candidate":
        grouped: dict[tuple[int, int, str, str, int], list[dict[str, Any]]] = {}
        for t in tasks:
            ck = (t["n"], t["k"], t["libtype"], t["kernel_name"], t["split_k"])
            grouped.setdefault(ck, []).append(t)
        batches = list(grouped.values())
    else:
        # Adaptive: group by (N, K) so input cache stays warm & crashes trigger instant bisect/respawn
        grouped_nk: dict[tuple[int, int], list[dict[str, Any]]] = {}
        for t in tasks:
            grouped_nk.setdefault((t["n"], t["k"]), []).append(t)
        batches = list(grouped_nk.values())

    with tempfile.TemporaryDirectory(prefix="aiter_safe_tune_") as td:
        td_path = Path(td)
        batch_idx = 0
        for batch in batches:
            pending = [
                t
                for t in batch
                if (t["n"], t["k"], t["libtype"], t["kernel_name"], t["split_k"]) not in banned_combos
            ]
            while pending:
                batch_idx += 1
                tasks_file = td_path / f"tasks_{batch_idx}.jsonl"
                tasks_file.write_text(
                    "\n".join(json.dumps(t, sort_keys=True) for t in pending) + "\n",
                    encoding="utf-8",
                )
                cmd = base_cmd + [
                    "--worker-tasks",
                    str(tasks_file),
                    "--warmup",
                    str(warmup),
                    "--iters",
                    str(iters),
                    "--min-cos-sim",
                    str(min_cos_sim),
                    "--max-err-ratio",
                    str(max_err_ratio),
                ]
                batch_timeout = max(task_timeout_s, min(900.0, 20.0 + len(pending) * 3.0))
                timed_out = False
                try:
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=batch_timeout)
                    stdout_text = proc.stdout
                    stderr_text = proc.stderr
                    rc = proc.returncode
                except subprocess.TimeoutExpired as exc:
                    timed_out = True
                    stdout_text = (
                        exc.stdout.decode("utf-8", errors="ignore")
                        if isinstance(exc.stdout, bytes)
                        else (exc.stdout or "")
                    )
                    stderr_text = (
                        exc.stderr.decode("utf-8", errors="ignore")
                        if isinstance(exc.stderr, bytes)
                        else (exc.stderr or "")
                    )
                    rc = -9

                last_started_id: int | None = None
                for line in stdout_text.splitlines():
                    line = line.strip()
                    if not line.startswith("{"):
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    ev = rec.get("event")
                    if ev == "STARTED":
                        last_started_id = int(rec["task_id"])
                    elif ev == "RESULT":
                        tid = int(rec["task_id"])
                        results[tid] = rec

                # Identify unfinished tasks
                remaining = [t for t in pending if t["task_id"] not in results]
                if not remaining and rc == 0 and not timed_out:
                    break

                # Quarantine the faulting task (the one that started right before crash/timeout)
                culprit = None
                if last_started_id is not None:
                    for t in remaining:
                        if t["task_id"] == last_started_id:
                            culprit = t
                            break
                if culprit is None and remaining:
                    culprit = remaining[0]

                if culprit is not None:
                    combo = (
                        culprit["n"],
                        culprit["k"],
                        culprit["libtype"],
                        culprit["kernel_name"],
                        culprit["split_k"],
                    )
                    banned_combos.add(combo)
                    stderr_tail = " | ".join(stderr_text.splitlines()[-5:])
                    fault_rec = {
                        "task_id": culprit["task_id"],
                        "shape": [culprit["m"], culprit["n"], culprit["k"]],
                        "libtype": culprit["libtype"],
                        "kernel_name": culprit["kernel_name"],
                        "split_k": culprit["split_k"],
                        "returncode": rc,
                        "timed_out": timed_out,
                        "stderr_tail": stderr_tail,
                    }
                    fault_events.append(fault_rec)
                    results[culprit["task_id"]] = {
                        "status": "FAULT",
                        "task_id": culprit["task_id"],
                        "reason": f"subprocess_crash_rc_{rc}",
                    }
                    print(
                        f"[tuner-safe] QUARANTINED faulting kernel: "
                        f"M={culprit['m']} N={culprit['n']} K={culprit['k']} "
                        f"{culprit['libtype']} splitK={culprit['split_k']} "
                        f"name={culprit['kernel_name']} rc={rc} ({stderr_tail})"
                    )
                    pending = [
                        t
                        for t in remaining
                        if t["task_id"] != culprit["task_id"]
                        and (t["n"], t["k"], t["libtype"], t["kernel_name"], t["split_k"])
                        not in banned_combos
                    ]
                else:
                    break

    return results, fault_events


def verify_csv_with_aiter(
    out_csv: Path,
    targets: set[tuple[int, int, int]],
    gfx: str,
    cu_num: int,
) -> tuple[int, list[tuple[int, int, int]]]:
    """Clear AITER config cache and verify every target shape hits via get_CKGEMM_config()."""
    from aiter.ops import gemm_op_a8w8 as gmod

    if hasattr(gmod, "_CKGEMM_CONFIG_CACHE"):
        gmod._CKGEMM_CONFIG_CACHE.clear()
    if hasattr(gmod, "_CKGEMM_HAS_GFX"):
        gmod._CKGEMM_HAS_GFX.clear()
    gmod.get_CKGEMM_config.cache_clear()

    misses: list[tuple[int, int, int]] = []
    for m, n, k in sorted(targets):
        cfg = gmod.get_CKGEMM_config(m, n, k, str(out_csv), gfx=gfx, cu_num=cu_num)
        if cfg is None or not is_valid_kernel_name(str(cfg.get("kernelName", ""))):
            misses.append((m, n, k))
    return len(misses), misses


def _worker_verify_e2e(
    shapes_file: Path, xs_layout: str, min_cos_sim: float, max_err_ratio: float
) -> int:
    """Subprocess worker: verify real AITER `gemm_a8w8_blockscale` dispatch on every shape."""
    import torch
    from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale
    from aiter.utility import dtypes

    shapes = json.loads(shapes_file.read_text(encoding="utf-8"))
    failures = 0
    for m, n, k in shapes:
        xq, wq, xs_mk, ws_nk, ref = _make_inputs(int(m), int(n), int(k))
        xs = xs_mk.t().contiguous() if xs_layout == "km" else xs_mk
        try:
            out = gemm_a8w8_blockscale(xq, wq, xs, ws_nk, dtype=dtypes.bf16)
            torch.cuda.synchronize()
            cos_sim, err_ratio, all_finite = compute_accuracy_metrics(out, ref)
            ok = is_accuracy_acceptable(
                cos_sim, err_ratio, all_finite, min_cos_sim=min_cos_sim, max_err_ratio=max_err_ratio
            )
            if not ok:
                failures += 1
            _emit_jsonl(
                {
                    "event": "E2E_VERIFY",
                    "shape": [m, n, k],
                    "ok": ok,
                    "cos_sim": cos_sim,
                    "err_ratio": err_ratio,
                }
            )
        except Exception as exc:
            failures += 1
            _emit_jsonl(
                {
                    "event": "E2E_VERIFY",
                    "shape": [m, n, k],
                    "ok": False,
                    "error": f"{type(exc).__name__}:{exc}",
                }
            )
    return 0 if failures == 0 else 3


def verify_e2e_dispatch_isolated(
    out_csv: Path,
    shapes: list[tuple[int, int, int]],
    xs_layout: str,
    min_cos_sim: float,
    max_err_ratio: float,
) -> tuple[int, list[dict[str, Any]]]:
    """Run real `gemm_a8w8_blockscale` dispatch check with AITER_CONFIG_GEMM_A8W8_BLOCKSCALE=out_csv."""
    if not shapes:
        return 0, []
    with tempfile.TemporaryDirectory(prefix="aiter_verify_e2e_") as td:
        sf = Path(td) / "shapes.json"
        sf.write_text(json.dumps([list(s) for s in shapes]), encoding="utf-8")
        env = os.environ.copy()
        env["AITER_CONFIG_GEMM_A8W8_BLOCKSCALE"] = str(out_csv)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker-verify-e2e",
            "--verify-shapes-file",
            str(sf),
            "--verify-xs-layout",
            xs_layout,
            "--min-cos-sim",
            str(min_cos_sim),
            "--max-err-ratio",
            str(max_err_ratio),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600.0)
        failed_recs: list[dict[str, Any]] = []
        checked = 0
        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("event") == "E2E_VERIFY":
                checked += 1
                if not rec.get("ok"):
                    failed_recs.append(rec)
        if proc.returncode != 0 and not failed_recs:
            failed_recs.append({"error": f"rc={proc.returncode}", "stderr": proc.stderr[-500:]})
        print(
            f"[tuner-safe] e2e gemm_a8w8_blockscale dispatch check: "
            f"checked={checked}/{len(shapes)} failures={len(failed_recs)}"
        )
        return len(failed_recs), failed_recs


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Subprocess-isolated safe AITER a8w8_blockscale tuner for DPxTP1 shapes"
    )
    parser.add_argument(
        "--base-csv",
        type=Path,
        default=None,
        help="Base CSV path (auto-resolves AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_FILE if omitted)",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=Path("${DEPLOY_DIR:-/workspace/afd}/aiter_configs/a8w8_blockscale_tuned_gemm_dp_tp1.csv"),
    )
    parser.add_argument(
        "--warnings-log",
        type=Path,
        default=None,
        help="Optional log/txt file containing '[aiter] shape is M:...' warnings to include",
    )
    parser.add_argument("--split-ks", type=str, default="0,1,2,3")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--min-cos-sim", type=float, default=DEFAULT_MIN_COS_SIM)
    parser.add_argument("--max-err-ratio", type=float, default=DEFAULT_MAX_ERR_RATIO)
    parser.add_argument(
        "--isolation-mode",
        choices=("adaptive", "per-candidate", "per-task"),
        default="adaptive",
    )
    parser.add_argument("--skip-cktile", action="store_true")
    parser.add_argument("--report-json", type=Path, default=None)

    # Internal subprocess worker flags
    parser.add_argument("--worker-probe", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--probe-libtype", type=str, default="ck", help=argparse.SUPPRESS)
    parser.add_argument("--probe-kernel-name", type=str, default="", help=argparse.SUPPRESS)
    parser.add_argument("--worker-tasks", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-verify-e2e", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--verify-shapes-file", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--verify-xs-layout", type=str, default="mk", help=argparse.SUPPRESS)

    args = parser.parse_args()

    if args.worker_probe:
        return _worker_probe_layout(args.probe_libtype, args.probe_kernel_name)
    if args.worker_tasks is not None:
        return _worker_run_tasks(
            args.worker_tasks,
            warmup=args.warmup,
            iters=args.iters,
            min_cos_sim=args.min_cos_sim,
            max_err_ratio=args.max_err_ratio,
        )
    if args.worker_verify_e2e and args.verify_shapes_file is not None:
        return _worker_verify_e2e(
            args.verify_shapes_file,
            xs_layout=args.verify_xs_layout,
            min_cos_sim=args.min_cos_sim,
            max_err_ratio=args.max_err_ratio,
        )

    from aiter.jit.core import AITER_CONFIGS
    from aiter.jit.utils.chip_info import get_cu_num
    from aiter.jit.utils.chip_info import get_gfx_runtime as get_gfx

    if args.base_csv is None or not args.base_csv.exists():
        resolved = Path(AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_FILE)
        args.base_csv = resolved

    gfx = get_gfx()
    cu_num = int(get_cu_num())
    split_ks = [int(x.strip()) for x in args.split_ks.split(",") if x.strip()]

    candidates = load_candidate_kernels(
        args.base_csv,
        gfx_filter=gfx,
        include_cktile=not args.skip_cktile,
    )
    print(
        f"[tuner-safe] gfx={gfx} cu_num={cu_num} base_csv={args.base_csv} "
        f"candidates={len(candidates)} isolation={args.isolation_mode}"
    )
    if not candidates:
        raise RuntimeError(f"No {gfx} ck/cktile candidates found in {args.base_csv}")

    merged = load_merged_csv(args.base_csv)

    targets: set[tuple[int, int, int]] = set()
    for n, k in DEFAULT_NK_SHAPES:
        for m in DEFAULT_M_VALUES:
            targets.add((m, n, k))
    if args.warnings_log is not None:
        warn_shapes = parse_warnings_file(args.warnings_log)
        print(f"[tuner-safe] parsed {len(warn_shapes)} shapes from {args.warnings_log}")
        targets.update(warn_shapes)

    missing = sorted(s for s in targets if (gfx, cu_num, s[0], s[1], s[2]) not in merged)
    print(f"[tuner-safe] total target shapes={len(targets)}, missing for ({gfx},{cu_num})={len(missing)}")

    # Probe x_scale layout safely in isolated subprocesses per libtype
    layout_by_lib: dict[str, str] = {}
    for libtype in ("ck", "cktile"):
        lib_cands = [c for c in candidates if c[0] == libtype]
        if not lib_cands:
            continue
        layout = probe_x_scale_layout_isolated(libtype, lib_cands[0][2])
        if layout is not None:
            layout_by_lib[libtype] = layout
            print(f"[tuner-safe] verified x_scale layout for {libtype}: {layout}")
        else:
            print(f"[tuner-safe] excluding {libtype}: failed isolated x_scale layout probe")

    if not layout_by_lib:
        raise RuntimeError("No backend passed isolated x_scale layout probe!")

    active_candidates = [c for c in candidates if c[0] in layout_by_lib]

    # Build task list
    tasks: list[dict[str, Any]] = []
    task_id = 0
    for m, n, k in missing:
        for libtype, kid, kname in active_candidates:
            for sk in split_ks:
                task_id += 1
                tasks.append(
                    {
                        "task_id": task_id,
                        "m": m,
                        "n": n,
                        "k": k,
                        "libtype": libtype,
                        "kernel_id": kid,
                        "kernel_name": kname,
                        "split_k": sk,
                        "xs_layout": layout_by_lib[libtype],
                    }
                )

    t0 = time.time()
    results_by_id, fault_events = run_tasks_isolated(
        tasks,
        warmup=args.warmup,
        iters=args.iters,
        min_cos_sim=args.min_cos_sim,
        max_err_ratio=args.max_err_ratio,
        isolation_mode=args.isolation_mode,
    )

    # Aggregate best valid kernel per missing shape
    best_by_shape: dict[tuple[int, int, int], tuple[float, dict[str, str], float]] = {}
    for t in tasks:
        res = results_by_id.get(t["task_id"])
        if not res or res.get("status") != "OK":
            continue
        us = float(res["us"])
        err = float(res["err_ratio"])
        cos_sim = float(res["cos_sim"])
        shape = (t["m"], t["n"], t["k"])
        prev = best_by_shape.get(shape)
        if prev is None or us < prev[0]:
            m, n, k = shape
            flops = 2.0 * m * n * k
            tflops = round(flops / (us * 1e-6) / 1e12, 2)
            bytes_moved = (m * k + n * k) * 1.0 + (m * n) * 2.0
            bw = round(bytes_moved / (us * 1e-6) / 1e9, 2)
            row = {
                "gfx": gfx,
                "cu_num": str(cu_num),
                "M": str(m),
                "N": str(n),
                "K": str(k),
                "libtype": t["libtype"],
                "kernelId": str(t["kernel_id"]),
                "splitK": str(t["split_k"]),
                "us": f"{us:.4f}",
                "kernelName": t["kernel_name"],
                "tflops": str(tflops),
                "bw": str(bw),
                "errRatio": f"{err:.6f}",
            }
            best_by_shape[shape] = (us, row, cos_sim)

    tuned_count = 0
    min_observed_cos = 1.0
    max_observed_err = 0.0
    for shape in missing:
        best_entry = best_by_shape.get(shape)
        if best_entry is not None:
            _, row, cos_sim = best_entry
            merged[(gfx, cu_num, shape[0], shape[1], shape[2])] = row
            tuned_count += 1
            min_observed_cos = min(min_observed_cos, cos_sim)
            max_observed_err = max(max_observed_err, float(row["errRatio"]))

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for key in sorted(merged.keys()):
            writer.writerow({col: merged[key][col] for col in CSV_FIELDS})

    misses, miss_list = verify_csv_with_aiter(args.out_csv, targets, gfx=gfx, cu_num=cu_num)
    e2e_failures, e2e_fail_list = verify_e2e_dispatch_isolated(
        args.out_csv,
        sorted(targets),
        xs_layout=layout_by_lib.get("ck", next(iter(layout_by_lib.values()))),
        min_cos_sim=args.min_cos_sim,
        max_err_ratio=args.max_err_ratio,
    )
    elapsed = time.time() - t0
    print(
        f"[tuner-safe] wrote {args.out_csv} ({len(merged)} rows, tuned={tuned_count}/{len(missing)}, "
        f"faults_quarantined={len(fault_events)}, min_cos_sim={min_observed_cos:.6f}, "
        f"max_err_ratio={max_observed_err:.6f}, verify_misses={misses}, "
        f"e2e_failures={e2e_failures}, elapsed={elapsed:.1f}s)"
    )
    if misses > 0:
        print(f"[tuner-safe] ERROR: missing shapes after merge: {miss_list[:10]}")
    if e2e_failures > 0:
        print(f"[tuner-safe] ERROR: e2e dispatch failures: {e2e_fail_list[:10]}")

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(
            json.dumps(
                {
                    "gfx": gfx,
                    "cu_num": cu_num,
                    "base_csv": str(args.base_csv),
                    "out_csv": str(args.out_csv),
                    "total_targets": len(targets),
                    "missing_before_tune": len(missing),
                    "tuned_count": tuned_count,
                    "total_csv_rows": len(merged),
                    "verify_misses": misses,
                    "missing_after_tune": miss_list,
                    "e2e_failures": e2e_failures,
                    "e2e_fail_list": e2e_fail_list[:20],
                    "layout_by_lib": layout_by_lib,
                    "faults_quarantined": len(fault_events),
                    "fault_events": fault_events,
                    "min_cos_sim": min_observed_cos if tuned_count > 0 else None,
                    "max_err_ratio": max_observed_err if tuned_count > 0 else None,
                    "elapsed_s": round(elapsed, 2),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return 0 if (misses == 0 and e2e_failures == 0) else 2


if __name__ == "__main__":
    sys.exit(main())
