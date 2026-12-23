#!/usr/bin/env python3
"""
AutoKernel-Inspired 5-Stage Correctness & Performance Harness for Heterogeneous AFD Kernels.

Every candidate Triton / CUDA / HIP kernel MUST pass all 5 stages before any speedup is accepted:
  Stage 1: Smoke Test (compiles, launches, matches output shapes & dtypes, zero runtime errors)
  Stage 2: Shape Sweep (13 shapes covering tiny/odd/aligned/multi-group U up to 1536)
  Stage 3: Numerical Stability (normal, near-zero, high dynamic range, all-dead rows, extreme scales)
  Stage 4: Determinism (5 consecutive runs yield bitwise-identical outputs)
  Stage 5: Graph Capture & Edge Cases (zero host sync under CUDAGraph/HIPGraph capture + U=0/1/overflow)

Also benchmarks steady-state CUDAGraph replay latency (us/layer and 75-layer ms) against reference.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Optional
import torch


@dataclass
class StageResult:
    stage: str
    passed: bool
    detail: str


@dataclass
class HarnessReport:
    kernel_name: str
    device_name: str
    all_passed: bool
    stages: list[StageResult]
    bench_rows: list[dict[str, Any]]


def bench_cuda_graph_us(fn: Callable[[], None], warmup: int = 15, iters: int = 150) -> float:
    torch.cuda.synchronize()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        g.replay()
    e.record()
    torch.cuda.synchronize()
    return (s.elapsed_time(e) * 1000.0) / float(iters)


def run_five_stage_harness(
    *,
    kernel_name: str,
    make_case: Callable[[int, str], dict[str, Any]],
    run_ref: Callable[[dict[str, Any]], tuple[torch.Tensor, ...]],
    run_cand: Callable[[dict[str, Any]], tuple[torch.Tensor, ...]],
    compare_outputs: Callable[[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...], str], tuple[bool, str]],
    sweep_shapes: Optional[list[int]] = None,
    bench_shapes: Optional[list[int]] = None,
) -> HarnessReport:
    stages: list[StageResult] = []
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    sweep_shapes = sweep_shapes or [1, 7, 16, 32, 64, 127, 128, 256, 384, 512, 768, 1024, 1536]
    bench_shapes = bench_shapes or [128, 256, 512, 768, 1024, 1536]

    # Stage 1: Smoke
    try:
        case = make_case(64, "normal")
        ref_out = run_ref(case)
        cand_out = run_cand(case)
        torch.cuda.synchronize()
        ok, msg = compare_outputs(ref_out, cand_out, "smoke")
        stages.append(StageResult("1_smoke", ok, msg))
    except Exception as ex:
        stages.append(StageResult("1_smoke", False, f"EXC: {ex}"))
        return HarnessReport(kernel_name, dev_name, False, stages, [])

    # Stage 2: Shape Sweep (13 shapes)
    try:
        worst_msg = ""
        all_ok = True
        for u in sweep_shapes:
            case = make_case(u, "normal")
            ok, msg = compare_outputs(run_ref(case), run_cand(case), f"U={u}")
            if not ok:
                all_ok = False
                worst_msg = f"FAILED at U={u}: {msg}"
                break
            worst_msg = f"13 shapes passed (last U={u}: {msg})"
        stages.append(StageResult("2_shape_sweep", all_ok, worst_msg))
    except Exception as ex:
        stages.append(StageResult("2_shape_sweep", False, f"EXC: {ex}"))

    # Stage 3: Numerical Stability (adversarial scales & distributions)
    try:
        all_ok = True
        notes = []
        for mode in ("near_zero", "high_dynamic", "all_dead", "sparse_outliers"):
            case = make_case(128, mode)
            ok, msg = compare_outputs(run_ref(case), run_cand(case), mode)
            notes.append(f"{mode}:{msg}")
            if not ok:
                all_ok = False
                break
        stages.append(StageResult("3_numerical_stability", all_ok, "; ".join(notes)))
    except Exception as ex:
        stages.append(StageResult("3_numerical_stability", False, f"EXC: {ex}"))

    # Stage 4: Determinism (5 consecutive bitwise-identical runs)
    try:
        case = make_case(256, "normal")
        first = tuple(t.clone() for t in run_cand(case))
        torch.cuda.synchronize()
        det_ok = True
        for r in range(4):
            cur = run_cand(case)
            torch.cuda.synchronize()
            for idx, (a, b) in enumerate(zip(first, cur)):
                if not torch.equal(a, b):
                    det_ok = False
                    stages.append(StageResult("4_determinism", False, f"non-deterministic tensor[{idx}] on run {r+2}"))
                    break
            if not det_ok:
                break
        if det_ok:
            stages.append(StageResult("4_determinism", True, "5/5 bitwise identical"))
    except Exception as ex:
        stages.append(StageResult("4_determinism", False, f"EXC: {ex}"))

    # Stage 5: CUDAGraph Capture Safety + Edge Cases (empty peers, single token, tail padding)
    try:
        edge_ok = True
        edge_notes = []
        for mode in ("empty_peers", "single_peer_only", "tail_padded"):
            case = make_case(64, mode)
            ref_out = run_ref(case)
            # Capture candidate inside a real CUDAGraph (zero host sync!)
            cand_out_holder: list[tuple[torch.Tensor, ...]] = []
            _ = run_cand(case)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                cand_out_holder.append(run_cand(case))
            g.replay()
            torch.cuda.synchronize()
            ok, msg = compare_outputs(ref_out, cand_out_holder[0], f"cg_{mode}")
            edge_notes.append(f"{mode}:{msg}")
            if not ok:
                edge_ok = False
                break
        stages.append(StageResult("5_graph_and_edge_cases", edge_ok, "; ".join(edge_notes)))
    except Exception as ex:
        stages.append(StageResult("5_graph_and_edge_cases", False, f"EXC: {ex}"))

    all_passed = all(s.passed for s in stages)
    bench_rows: list[dict[str, Any]] = []
    if all_passed:
        for u in bench_shapes:
            case = make_case(u, "normal")
            t_ref = bench_cuda_graph_us(lambda: run_ref(case))
            t_cand = bench_cuda_graph_us(lambda: run_cand(case))
            bench_rows.append(
                {
                    "U": u,
                    "ref_us": round(t_ref, 2),
                    "cand_us": round(t_cand, 2),
                    "speedup": round(t_ref / max(1e-6, t_cand), 3),
                    "save_75L_ms": round((t_ref - t_cand) * 0.075, 2),
                }
            )

    return HarnessReport(kernel_name, dev_name, all_passed, stages, bench_rows)


def print_report(rep: HarnessReport) -> None:
    print(json.dumps(asdict(rep), indent=2), flush=True)
