#!/usr/bin/env python3
"""
Real-Hardware Microbenchmark Suite for xmesh_ibverbs (attn-0/attn-1 ROCm <-> ffn-0 CUDA).

Measures:
  1) 1-layer Dispatch+Combine RTT (P50 / P95 / P99 us) across B = 16,64,128,256,512,1024
  2) 75-layer continuous stress test: 1-stage serial vs 2-stage vs 3-stage Microbatch
     pipeline hiding ratio (%) and 8-rail aggregate bandwidth (GB/s)
  3) 10,000-iteration BF16 + int32 metadata byte-for-byte zero-corruption verification

Strictly requires real libibverbs hardware (never runs mock in benchmark mode).
"""

import argparse
import json
import math
import os
import statistics
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from xmesh_py import (
    XMESH_OP_COMBINE,
    XMESH_OP_DISPATCH,
    XMeshCommunicator,
    XMeshConfig,
    list_ib_devices,
)


def percentile(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def make_deterministic_bf16_and_meta(
    seed: int,
    num_tokens: int,
    hidden_size: int,
    meta_ints: int,
    device: str,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Generate deterministic non-trivial BF16 bit patterns + int32 metadata on CPU/GPU
    suitable for exact byte-for-byte verification across vendor boundaries.
    """
    if num_tokens == 0:
        act = torch.empty((0, hidden_size), dtype=torch.bfloat16, device=device)
        meta = torch.empty((0, meta_ints), dtype=torch.int32, device=device) if meta_ints > 0 else None
        return act, meta

    # Fast deterministic 16-bit finite BF16 pattern (bit15=0, exp=0x78..0x7E)
    idx_row = torch.arange(num_tokens, device=device, dtype=torch.int32).unsqueeze(1)
    idx_col = torch.arange(hidden_size, device=device, dtype=torch.int32).unsqueeze(0)
    pattern = ((idx_row * 131 + idx_col * 17 + seed * 997) & 0x3FFF) | 0x3C00
    act = pattern.to(torch.int16).view(torch.bfloat16)

    meta = None
    if meta_ints > 0:
        m_col = torch.arange(meta_ints, device=device, dtype=torch.int32).unsqueeze(0)
        meta = (idx_row * 1000 + m_col + seed * 31).to(torch.int32)
    return act, meta


def run_gpu_compute_interval(
    gemm_a: torch.Tensor,
    gemm_b: torch.Tensor,
    target_us: float,
    device: str,
) -> None:
    """Run real GPU BF16 matmul kernels calibrated or timed to ~target_us."""
    if target_us <= 0:
        return
    t_end = time.perf_counter_ns() + int(target_us * 1000.0)
    if device.startswith("cuda") and torch.cuda.is_available():
        while time.perf_counter_ns() < t_end:
            _ = torch.matmul(gemm_a, gemm_b)
            torch.cuda.synchronize(device)
    else:
        while time.perf_counter_ns() < t_end:
            pass


def split_batch_for_peers(total_tokens: int, num_peers: int) -> List[int]:
    base = total_tokens // num_peers
    rem = total_tokens % num_peers
    return [base + (1 if p < rem else 0) for p in range(num_peers)]


def bench_suite1_rtt(
    comm: XMeshCommunicator,
    args: argparse.Namespace,
    batch_sizes: List[int],
) -> List[Dict[str, Any]]:
    role = args.role
    num_peers = comm.num_peers
    H = args.hidden_size
    meta_ints = args.meta_ints
    device = args.device
    results: List[Dict[str, Any]] = []

    for B in batch_sizes:
        # In M-to-N, each A rank holds B / num_a (or B per-rank if --per-rank-batch)
        # Standard AFD convention: B is total tokens per A rank (or per peer);
        # let's compute per-peer token count cleanly.
        if role == "A":
            tokens_this_rank = B if args.per_rank_batch else max(1, B // args.num_a)
            send_counts = split_batch_for_peers(tokens_this_rank, num_peers)
        else:
            # F waits for A's dispatch, then sends back identical token counts to each A
            send_counts = [0] * num_peers

        # Pre-allocate send/reply tensors so benchmark measures pure communication + optional D2D copy
        a_acts: List[torch.Tensor] = []
        a_metas: List[Optional[torch.Tensor]] = []
        if role == "A":
            for p, cnt in enumerate(send_counts):
                act, meta = make_deterministic_bf16_and_meta(100 + p, cnt, H, meta_ints, device)
                a_acts.append(act)
                a_metas.append(meta)

        comm.barrier(f"s1_start_B{B}")

        rtts_us: List[float] = []
        total_iters = args.warmup + args.iters
        for it in range(total_iters):
            layer_id = it % 75
            mb_id = 0
            if role == "A":
                t0 = time.perf_counter_ns()
                comm.dispatch_async(
                    mb_id=mb_id,
                    layer_id=layer_id,
                    peer_activations=a_acts,
                    peer_metadata=a_metas if meta_ints > 0 else None,
                    peer_token_counts=send_counts,
                    sync_stream=True,
                )
                comm.wait_combine(
                    mb_id=mb_id,
                    layer_id=layer_id,
                    return_tensors=not args.no_recv_tensor,
                )
                t1 = time.perf_counter_ns()
                if it >= args.warmup:
                    rtts_us.append((t1 - t0) / 1000.0)
            else:
                acts_in, metas_in, tok_counts = comm.wait_dispatch(
                    mb_id=mb_id,
                    layer_id=layer_id,
                    return_tensors=True,
                )
                comm.combine_async(
                    mb_id=mb_id,
                    layer_id=layer_id,
                    peer_activations=acts_in,
                    peer_metadata=metas_in if meta_ints > 0 else None,
                    peer_token_counts=tok_counts,
                    sync_stream=True,
                )

        comm.flush_sends()
        comm.barrier(f"s1_done_B{B}")

        if role == "A":
            s_rtts = sorted(rtts_us)
            bytes_per_token = H * 2 + meta_ints * 4
            total_rank_tokens = sum(send_counts)
            # Round-trip bytes per A rank = 2 * total_rank_tokens * bytes_per_token
            rtt_bytes = 2 * total_rank_tokens * bytes_per_token
            p50 = percentile(s_rtts, 50.0)
            p95 = percentile(s_rtts, 95.0)
            p99 = percentile(s_rtts, 99.0)
            bw_gbps = (rtt_bytes / (p50 * 1e-6)) / 1e9 if p50 > 0 else 0.0
            row = {
                "batch_B": B,
                "tokens_per_a_rank": total_rank_tokens,
                "rtt_bytes_per_a": rtt_bytes,
                "iters": args.iters,
                "p50_us": round(p50, 2),
                "p95_us": round(p95, 2),
                "p99_us": round(p99, 2),
                "mean_us": round(statistics.mean(s_rtts), 2),
                "min_us": round(s_rtts[0], 2),
                "effective_bidir_gbps_per_a": round(bw_gbps, 2),
            }
            results.append(row)
            print(
                f"[Suite 1 RTT] B={B:4d} toks/A={total_rank_tokens:4d} "
                f"P50={p50:7.2f}us P95={p95:7.2f}us P99={p99:7.2f}us "
                f"BW={bw_gbps:6.2f} GB/s",
                flush=True,
            )
    return results


def _run_75layer_pipeline_stage(
    comm: XMeshCommunicator,
    args: argparse.Namespace,
    num_stages: int,
    stage_peer_counts: List[List[int]],
    sim_compute_us: float,
    gemm_a: torch.Tensor,
    gemm_b: torch.Tensor,
) -> Dict[str, Any]:
    role = args.role
    num_layers = args.num_layers
    H = args.hidden_size
    meta_ints = args.meta_ints
    device = args.device

    # Pre-build per-mb send buffers on A (exact token distribution across S microbatches)
    stage_acts: List[List[torch.Tensor]] = []
    stage_metas: List[List[Optional[torch.Tensor]]] = []
    if role == "A":
        for mb in range(num_stages):
            acts_mb, metas_mb = [], []
            for p, cnt in enumerate(stage_peer_counts[mb]):
                a, m = make_deterministic_bf16_and_meta(200 + mb * 17 + p, cnt, H, meta_ints, device)
                acts_mb.append(a)
                metas_mb.append(m)
            stage_acts.append(acts_mb)
            stage_metas.append(metas_mb)

    # Warmup 3 layers (including GPU compute kernel warmup to avoid hipBLAS/cuBLAS cold-start bias)
    for wl in range(3):
        for mb in range(num_stages):
            if role == "A":
                if sim_compute_us > 0:
                    run_gpu_compute_interval(gemm_a, gemm_b, min(50.0, sim_compute_us / float(num_stages)), device)
                comm.dispatch_async(mb, wl, stage_acts[mb], stage_metas[mb] if meta_ints > 0 else None, stage_peer_counts[mb])
                comm.wait_combine(mb, wl, return_tensors=False)
            else:
                ai, mi, tc = comm.wait_dispatch(mb, wl, return_tensors=True)
                if sim_compute_us > 0:
                    run_gpu_compute_interval(gemm_a, gemm_b, min(50.0, sim_compute_us / float(num_stages)), device)
                comm.combine_async(mb, wl, ai, mi if meta_ints > 0 else None, tc)
    comm.flush_sends()
    comm.barrier(f"s2_ready_S{num_stages}_sim{int(sim_compute_us)}")

    f_layer0_tokens = 0
    t0 = time.perf_counter_ns()
    if num_stages == 1:
        # Strict serial 1-stage: A_compute -> Dispatch -> F_compute -> Combine
        for layer in range(num_layers):
            if role == "A":
                run_gpu_compute_interval(gemm_a, gemm_b, sim_compute_us, device)
                comm.dispatch_async(0, layer, stage_acts[0], stage_metas[0] if meta_ints > 0 else None, stage_peer_counts[0])
                comm.wait_combine(0, layer, return_tensors=True)
            else:
                ai, mi, tc = comm.wait_dispatch(0, layer, return_tensors=True)
                if layer == 0:
                    f_layer0_tokens += sum(tc)
                run_gpu_compute_interval(gemm_a, gemm_b, sim_compute_us, device)
                comm.combine_async(0, layer, ai, mi if meta_ints > 0 else None, tc)
    else:
        # Bubble-free S-stage (2 or 3 microbatch) continuous Ping-Pong ring across all 75 layers:
        # Total steps = num_layers * num_stages. Step k -> (layer = k // S, mb = k % S).
        # A maintains up to S microbatches in flight continuously across layer boundaries!
        stage_compute_us = sim_compute_us / float(num_stages)
        total_steps = num_layers * num_stages
        if role == "A":
            inflight_q: List[Tuple[int, int]] = []
            for step in range(total_steps):
                layer = step // num_stages
                mb = step % num_stages
                if len(inflight_q) >= num_stages:
                    done_mb, done_layer = inflight_q.pop(0)
                    comm.wait_combine(done_mb, done_layer, return_tensors=True)
                run_gpu_compute_interval(gemm_a, gemm_b, stage_compute_us, device)
                comm.dispatch_async(
                    mb,
                    layer,
                    stage_acts[mb],
                    stage_metas[mb] if meta_ints > 0 else None,
                    stage_peer_counts[mb],
                )
                inflight_q.append((mb, layer))
            while inflight_q:
                done_mb, done_layer = inflight_q.pop(0)
                comm.wait_combine(done_mb, done_layer, return_tensors=True)
        else:
            for step in range(total_steps):
                layer = step // num_stages
                mb = step % num_stages
                ai, mi, tc = comm.wait_dispatch(mb, layer, return_tensors=True)
                if layer == 0:
                    f_layer0_tokens += sum(tc)
                run_gpu_compute_interval(gemm_a, gemm_b, stage_compute_us, device)
                comm.combine_async(
                    mb,
                    layer,
                    ai,
                    mi if meta_ints > 0 else None,
                    tc,
                )

    comm.flush_sends()
    comm.barrier(f"s2_done_S{num_stages}_sim{int(sim_compute_us)}")
    t1 = time.perf_counter_ns()

    elapsed_ms = (t1 - t0) / 1e6
    per_layer_us = (elapsed_ms * 1000.0) / float(num_layers)
    bytes_per_token = H * 2 + meta_ints * 4
    total_tokens_per_layer = sum(sum(pc) for pc in stage_peer_counts) if role == "A" else f_layer0_tokens
    total_bytes_75l = num_layers * 2 * total_tokens_per_layer * bytes_per_token * (args.num_a if role == "A" else args.num_f)
    agg_gbps = (total_bytes_75l / (elapsed_ms * 1e-3)) / 1e9 if elapsed_ms > 0 else 0.0

    return {
        "num_stages": num_stages,
        "sim_compute_us_per_layer": sim_compute_us,
        "num_layers": num_layers,
        "tokens_per_layer_per_rank": total_tokens_per_layer,
        "total_elapsed_ms": round(elapsed_ms, 3),
        "per_layer_us": round(per_layer_us, 2),
        "aggregate_gbps": round(agg_gbps, 2),
    }


def _build_stage_peer_counts(args: argparse.Namespace, num_peers: int, num_stages: int) -> List[List[int]]:
    B = args.pipe_batch
    tokens_this_rank = B if args.per_rank_batch else max(num_stages, B // args.num_a)
    mb_totals = split_batch_for_peers(tokens_this_rank, num_stages)
    return [split_batch_for_peers(mb_toks, num_peers) for mb_toks in mb_totals]


def bench_suite2_75layer(
    comm: XMeshCommunicator,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    B = args.pipe_batch
    device = args.device
    gemm_a = torch.randn((256, 256), dtype=torch.bfloat16, device=device)
    gemm_b = torch.randn((256, 256), dtype=torch.bfloat16, device=device)
    # Warm up cuBLAS / hipBLAS lazy initialization once before any S=1/2/3 timing
    for _ in range(10):
        _ = torch.matmul(gemm_a, gemm_b)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    comm.barrier("s2_blas_warmed")

    # Part A: Pure RDMA 75-layer throughput (sim_compute_us = 0) across S=1, 2, 3
    pure_runs: List[Dict[str, Any]] = []
    for S in (1, 2, 3):
        stage_peer_counts = _build_stage_peer_counts(args, comm.num_peers, S)
        r = _run_75layer_pipeline_stage(comm, args, S, stage_peer_counts, 0.0, gemm_a, gemm_b)
        pure_runs.append(r)
        if args.role == "A":
            print(
                f"[Suite 2 Pure-RDMA] S={S} B={B} toks/L={r['tokens_per_layer_per_rank']} "
                f"75L={r['total_elapsed_ms']:.2f}ms ({r['per_layer_us']:.2f}us/L) "
                f"AggBW={r['aggregate_gbps']:.2f} GB/s",
                flush=True,
            )

    # Part B: Compute-overlapped 75-layer pipeline (measure hiding ratio %)
    overlap_runs: List[Dict[str, Any]] = []
    if args.sim_compute_us > 0:
        for S in (1, 2, 3):
            stage_peer_counts = _build_stage_peer_counts(args, comm.num_peers, S)
            r = _run_75layer_pipeline_stage(comm, args, S, stage_peer_counts, args.sim_compute_us, gemm_a, gemm_b)
            overlap_runs.append(r)

        if args.role == "A":
            t_s1 = overlap_runs[0]["per_layer_us"]
            t_pure_comm = pure_runs[0]["per_layer_us"]
            # Ideal compute baseline per layer across A + F in serial = 2 * sim_compute_us (or t_s1 - t_pure_comm)
            t_compute_base = max(1.0, t_s1 - t_pure_comm)
            for r in overlap_runs:
                exposed_comm = max(0.0, r["per_layer_us"] - t_compute_base)
                hiding_pct = max(0.0, min(100.0, (1.0 - exposed_comm / max(1e-6, t_pure_comm)) * 100.0))
                r["comm_hiding_pct"] = round(hiding_pct, 2)
                r["speedup_vs_s1"] = round(t_s1 / max(1e-6, r["per_layer_us"]), 3)
                print(
                    f"[Suite 2 Overlap] S={r['num_stages']} simCompute={args.sim_compute_us}us "
                    f"perLayer={r['per_layer_us']:.2f}us hiding={r['comm_hiding_pct']:.1f}% "
                    f"speedup={r['speedup_vs_s1']:.2f}x",
                    flush=True,
                )

    return {"pure_rdma": pure_runs, "compute_overlap": overlap_runs}


def bench_suite3_integrity(
    comm: XMeshCommunicator,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """
    10,000-iteration byte-for-byte BF16 + int32 metadata integrity verification.
    """
    role = args.role
    num_peers = comm.num_peers
    H = args.hidden_size
    meta_ints = args.meta_ints
    device = args.device
    iters = args.integrity_iters
    toks_per_peer = args.integrity_tokens_per_peer

    comm.barrier("s3_start")
    t0 = time.perf_counter_ns()
    mismatches = 0
    bytes_verified = 0

    for it in range(iters):
        mb_id = it % args.max_microbatches
        layer_id = it % 75
        if role == "A":
            send_acts = []
            send_metas = []
            counts = [toks_per_peer] * num_peers
            for p in range(num_peers):
                a, m = make_deterministic_bf16_and_meta(
                    seed=(it * 31 + args.role_rank * 7 + p),
                    num_tokens=toks_per_peer,
                    hidden_size=H,
                    meta_ints=meta_ints,
                    device=device,
                )
                send_acts.append(a)
                send_metas.append(m)

            comm.dispatch_async(
                mb_id, layer_id, send_acts, send_metas if meta_ints > 0 else None, counts
            )
            recv_acts, recv_metas, recv_counts = comm.wait_combine(mb_id, layer_id, return_tensors=True)

            for p in range(num_peers):
                if recv_counts[p] != toks_per_peer:
                    raise AssertionError(
                        f"[A{args.role_rank}] iter={it} peer={p} count mismatch {recv_counts[p]} != {toks_per_peer}"
                    )
                # Expected combine transforms 16-bit payload by XOR 0x0001 and meta + 1
                exp_a = (send_acts[p].view(torch.int16) ^ 0x0001).view(torch.bfloat16)
                if not torch.equal(recv_acts[p].view(torch.int16), exp_a.view(torch.int16)):
                    mismatches += 1
                    raise AssertionError(
                        f"[A{args.role_rank}] iter={it} peer={p} BF16 byte mismatch on combine!"
                    )
                if meta_ints > 0 and send_metas[p] is not None and recv_metas[p] is not None:
                    if not torch.equal(recv_metas[p], send_metas[p] + 1):
                        mismatches += 1
                        raise AssertionError(
                            f"[A{args.role_rank}] iter={it} peer={p} int32 meta mismatch on combine!"
                        )
                bytes_verified += toks_per_peer * (H * 2 + meta_ints * 4) * 2
        else:
            recv_acts, recv_metas, recv_counts = comm.wait_dispatch(mb_id, layer_id, return_tensors=True)
            out_acts = []
            out_metas = []
            for p in range(num_peers):
                exp_a, exp_m = make_deterministic_bf16_and_meta(
                    seed=(it * 31 + p * 7 + args.role_rank),
                    num_tokens=toks_per_peer,
                    hidden_size=H,
                    meta_ints=meta_ints,
                    device=device,
                )
                if recv_counts[p] != toks_per_peer or not torch.equal(recv_acts[p].view(torch.int16), exp_a.view(torch.int16)):
                    mismatches += 1
                    raise AssertionError(
                        f"[F{args.role_rank}] iter={it} peer={p} BF16 byte mismatch on dispatch!"
                    )
                if meta_ints > 0 and exp_m is not None and recv_metas[p] is not None:
                    if not torch.equal(recv_metas[p], exp_m):
                        mismatches += 1
                        raise AssertionError(
                            f"[F{args.role_rank}] iter={it} peer={p} int32 meta mismatch on dispatch!"
                        )
                out_acts.append((recv_acts[p].view(torch.int16) ^ 0x0001).view(torch.bfloat16))
                out_metas.append(recv_metas[p] + 1 if (meta_ints > 0 and recv_metas[p] is not None) else None)
                bytes_verified += toks_per_peer * (H * 2 + meta_ints * 4)
            comm.combine_async(
                mb_id, layer_id, out_acts, out_metas if meta_ints > 0 else None, recv_counts
            )

        if (it + 1) % 2000 == 0:
            print(f"[Suite 3 Integrity] role={role}{args.role_rank} verified {it + 1}/{iters} iters (0 errors)", flush=True)

    comm.flush_sends()
    comm.barrier("s3_done")
    t1 = time.perf_counter_ns()

    return {
        "iterations": iters,
        "tokens_per_peer": toks_per_peer,
        "bytes_verified": bytes_verified,
        "mismatches": mismatches,
        "elapsed_s": round((t1 - t0) / 1e9, 3),
        "pass": (mismatches == 0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="xmesh_ibverbs real-hardware microbenchmark")
    parser.add_argument("--role", choices=["A", "F"], required=True)
    parser.add_argument("--role-rank", type=int, default=0)
    parser.add_argument("--num-a", type=int, default=1)
    parser.add_argument("--num-f", type=int, default=1)
    parser.add_argument("--coord-host", required=True)
    parser.add_argument("--coord-port", type=int, default=29555)
    parser.add_argument("--start-coord", action="store_true")
    parser.add_argument("--devices", default="auto")
    parser.add_argument("--rail-affinity", choices=["pcie_1to1", "numa_local", "all", "auto"], default="pcie_1to1")
    parser.add_argument("--local-gpu-id", type=int, default=-1)
    parser.add_argument("--num-rails", type=int, default=0)
    parser.add_argument("--rail-mode", choices=["auto", "hash", "stripe"], default="auto")
    parser.add_argument("--mr-mode", choices=["auto", "gpudirect", "pinned"], default="auto")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--hidden-size", type=int, default=6144)
    parser.add_argument("--meta-ints", type=int, default=8)
    parser.add_argument("--max-tokens-per-peer", type=int, default=1024)
    parser.add_argument("--max-microbatches", type=int, default=3)
    parser.add_argument("--batches", default="16,64,128,256,512,1024")
    parser.add_argument("--per-rank-batch", action="store_true", help="Treat B as per-rank tokens rather than dividing by num_a")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--num-layers", type=int, default=75)
    parser.add_argument("--pipe-batch", type=int, default=1024)
    parser.add_argument("--sim-compute-us", type=float, default=150.0)
    parser.add_argument("--integrity-iters", type=int, default=10000)
    parser.add_argument("--integrity-tokens-per-peer", type=int, default=16)
    parser.add_argument("--no-recv-tensor", action="store_true")
    parser.add_argument("--suites", default="1,2,3", help="Comma-separated suites to run: 1,2,3")
    parser.add_argument("--output-json", default="")
    args = parser.parse_args()

    ib_devs = list_ib_devices(active_only=True)
    if not ib_devs:
        raise RuntimeError("No active InfiniBand devices found! xmesh_bench.py requires real IB hardware.")

    cfg = XMeshConfig(
        role=args.role,
        role_rank=args.role_rank,
        num_a=args.num_a,
        num_f=args.num_f,
        coord_host=args.coord_host,
        coord_port=args.coord_port,
        hidden_size=args.hidden_size,
        meta_ints_per_token=args.meta_ints,
        max_tokens_per_peer=args.max_tokens_per_peer,
        max_microbatches=args.max_microbatches,
        devices=args.devices,
        rail_affinity=args.rail_affinity,
        local_gpu_id=args.local_gpu_id,
        num_rails=args.num_rails,
        rail_mode=args.rail_mode,
        mr_mode=args.mr_mode,
        device=args.device,
        backend="ibverbs",
        start_embedded_coord=args.start_coord,
    )

    suites = {s.strip() for s in args.suites.split(",") if s.strip()}
    batch_sizes = [int(x.strip()) for x in args.batches.split(",") if x.strip()]

    with XMeshCommunicator(cfg) as comm:
        print(
            f"[xmesh_bench] role={args.role}{args.role_rank} ({args.num_a}A<->{args.num_f}F) "
            f"phys_gpu={comm.phys_gpu_id} affinity={comm.rail_affinity_resolved} "
            f"resolved_devs={comm.resolved_devices} mr_mode={comm.mr_mode_name} "
            f"rails={comm._num_rails} rail_mode={args.rail_mode}",
            flush=True,
        )
        out: Dict[str, Any] = {
            "role": args.role,
            "role_rank": args.role_rank,
            "num_a": args.num_a,
            "num_f": args.num_f,
            "phys_gpu_id": comm.phys_gpu_id,
            "rail_affinity": comm.rail_affinity_resolved,
            "resolved_devices": comm.resolved_devices,
            "mr_mode": comm.mr_mode_name,
            "num_rails": comm._num_rails,
            "rail_mode": args.rail_mode,
            "ib_devices": ib_devs,
            "hidden_size": args.hidden_size,
            "meta_ints": args.meta_ints,
        }

        if "1" in suites:
            out["suite1_rtt"] = bench_suite1_rtt(comm, args, batch_sizes)
        if "2" in suites:
            out["suite2_75layer"] = bench_suite2_75layer(comm, args)
        if "3" in suites:
            out["suite3_integrity"] = bench_suite3_integrity(comm, args)

        out["rdma_stats"] = comm.get_stats()

    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"[xmesh_bench] wrote {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
