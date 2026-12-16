#!/usr/bin/env python3
"""Plan B Decode Worker: wraps v3_single_graph (D-A <-> D-F) as a step-driven continuous batching engine."""
from __future__ import annotations

import argparse
import json
import os
import socket
import struct
import sys
import time
from pathlib import Path
from typing import Any

import torch

_THIS_DIR = Path(__file__).resolve().parent
_VLLM_E2E_ROOT = _THIS_DIR.parent
_V3_ROOT = Path(os.environ.get("V3_SINGLE_GRAPH_DIR", "${DEPLOY_DIR:-/workspace/afd}/v3_single_graph"))
if not _V3_ROOT.is_dir():
    _V3_ROOT = _VLLM_E2E_ROOT.parent / "v3_single_graph"

for _p in (
    str(_V3_ROOT / "bridge_v2"),
    str(_V3_ROOT / "xmesh_v2"),
    str(_V3_ROOT / "kernels"),
):
    if _p and os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import afd_v2_fused_bench as v3  # noqa: E402
from model_adapters import get_model_spec  # noqa: E402
from real_weight_glm53_cross_afd_bench import determine_ep_expert_range  # noqa: E402
from xmesh_py import XMeshCommunicator, XMeshConfig  # noqa: E402


def _send_json(sock: socket.socket, obj: dict[str, Any]) -> None:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    sock.sendall(struct.pack("!I", len(raw)) + raw)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("socket closed")
        buf.extend(chunk)
    return bytes(buf)


def _recv_json(sock: socket.socket) -> dict[str, Any]:
    (length,) = struct.unpack("!I", _recv_exact(sock, 4))
    return json.loads(_recv_exact(sock, length).decode("utf-8"))


def pick_bucket(active_reqs: int, buckets: list[int]) -> int:
    for b in buckets:
        if active_reqs <= b:
            return b
    return buckets[-1]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--role", choices=("A", "F"), required=True)
    p.add_argument("--role-rank", type=int, required=True)
    p.add_argument("--num-a", type=int, default=8)
    p.add_argument("--num-f", type=int, default=8)
    p.add_argument("--attn-tp", type=int, default=8)
    p.add_argument("--coord-host", default="198.51.100.12")
    p.add_argument("--coord-port", type=int, default=29575)
    p.add_argument("--step-host", default="127.0.0.1")
    p.add_argument("--step-port", type=int, default=29600)
    p.add_argument("--bcast-port", type=int, default=29601)
    p.add_argument("--model-dir", default="${MODEL_DIR:-/models/GLM-5.3}")
    p.add_argument("--f-model-dir", default="/models/GLM-5.3-NVFP4")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--local-gpu-id", type=int, default=0)
    p.add_argument("--kv-hbm-fraction", type=float, default=0.80)
    p.add_argument("--stages", type=int, default=2)
    p.add_argument("--buckets", default="128,256,512")
    p.add_argument("--nvfp4-kernel", default="cutlass")
    p.add_argument("--watchdog-timeout-ms", type=int, default=5000)
    args = p.parse_args()

    buckets = sorted({int(x.strip()) for x in args.buckets.split(",") if x.strip()})
    spec = get_model_spec("glm53_mla_dsa")
    ablation = v3.AblationFlags.from_stage("s5_single_graph")
    dev = torch.device(args.device)
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_device(dev)

    dp_size = max(1, args.num_a // max(1, args.attn_tp))
    tp_rank = args.role_rank % max(1, args.attn_tp)
    _, _, e2f = determine_ep_expert_range(spec.num_routed_experts, args.num_f, 0)

    runner: Any
    if args.role == "A":
        runner = v3.MultiArchAttentionRunner(
            spec=spec,
            model_dir=args.model_dir,
            device=dev,
            tp_size=args.attn_tp,
            tp_rank=tp_rank,
            dp_size=dp_size,
            kv_hbm_fraction=args.kv_hbm_fraction,
            kv_dtype="fp8",
            ctx_len=65536,
            active_seqs=max(buckets),
            synthetic_weights=False,
            ablation=ablation,
        )
    else:
        runner = v3.MultiArchFFNRunner(
            spec=spec,
            model_dir=args.f_model_dir,
            device=dev,
            ep_size=args.num_f,
            ep_rank=args.role_rank,
            synthetic_weights=False,
            nvfp4_kernel=args.nvfp4_kernel,
        )
        if not runner.kernel_backend.startswith("vllm_cutlass_nvfp4"):
            raise RuntimeError(
                f"ffn-1 FFN requires native vllm_cutlass_nvfp4*, got {runner.kernel_backend!r}"
            )

    cfg = XMeshConfig(
        role=args.role,
        role_rank=args.role_rank,
        num_a=args.num_a,
        num_f=args.num_f,
        coord_host=args.coord_host,
        coord_port=args.coord_port,
        hidden_size=spec.hidden_size,
        meta_ints_per_token=spec.meta_ints_per_token,
        max_tokens_per_peer=max(2048, max(buckets)),
        max_microbatches=max(4, args.stages),
        devices="auto",
        rail_affinity="pcie_1to1",
        local_gpu_id=args.local_gpu_id,
        device=str(dev),
        backend="ibverbs",
        start_embedded_coord=(args.role == "A" and args.role_rank == 0),
        wire_dtype="fp8_blk128",
        watchdog_timeout_ms=args.watchdog_timeout_ms,
    )
    comm = XMeshCommunicator(cfg)
    proxy = comm.start_graph_proxy(
        watchdog_timeout_ms=args.watchdog_timeout_ms,
        register_gpu_mapped=(dev.type == "cuda"),
        slots_per_mb=v3.XMESH_DEFAULT_RING_SLOTS,
    )

    def _bucket_dims(bucket: int) -> tuple[int, int]:
        b_dp = max(1, (bucket + dp_size - 1) // dp_size)
        return b_dp, b_dp * dp_size

    def _ensure_bucket_graph(bucket: int) -> None:
        b_dp, c_total = _bucket_dims(bucket)
        comm.barrier(f"plan_b_cap_b{bucket}")
        if args.role == "A":
            v3._get_or_capture_a_single_graph(
                comm, runner, e2f, args.num_f, b_dp, args.stages, ablation, proxy_handle=proxy
            )
        else:
            v3._get_or_capture_f_single_graph(
                comm, runner, c_total, args.stages, ablation, proxy_handle=proxy,
                attn_tp=args.attn_tp, dp_size=dp_size,
            )
        comm.barrier(f"plan_b_ready_b{bucket}")

    # Pre-capture default bucket (lowest latency startup, barrier-safe switching on demand)
    current_bucket = buckets[0]
    _ensure_bucket_graph(current_bucket)

    is_master = (args.role == "A" and args.role_rank == 0)
    total_followers = (args.num_a + args.num_f) - 1

    if is_master:
        bcast_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        bcast_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        bcast_srv.bind(("0.0.0.0", args.bcast_port))
        bcast_srv.listen(max(32, total_followers * 2))
        followers: list[socket.socket] = []
        while len(followers) < total_followers:
            conn, _ = bcast_srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            followers.append(conn)

        step_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        step_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        step_srv.bind((args.step_host, args.step_port))
        step_srv.listen(16)
        print(
            f"PLAN_B_DECODE_WORKER_READY host={args.step_host}:{args.step_port} "
            f"buckets={buckets} stages={args.stages}",
            flush=True,
        )
        try:
            while True:
                client, _ = step_srv.accept()
                client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                try:
                    while True:
                        req = _recv_json(client)
                        op = req.get("op", "step")
                        if op == "ping":
                            _send_json(client, {"ok": True, "buckets": buckets, "stages": args.stages})
                            continue
                        if op == "shutdown":
                            for fs in followers:
                                _send_json(fs, {"op": "shutdown"})
                            _send_json(client, {"ok": True})
                            return 0
                        bucket = pick_bucket(int(req.get("batch_size", buckets[0])), buckets)
                        for fs in followers:
                            _send_json(fs, {"op": "step", "bucket": bucket})
                        if bucket != current_bucket:
                            _ensure_bucket_graph(bucket)
                            current_bucket = bucket
                        b_dp, c_total = _bucket_dims(bucket)
                        t0 = time.perf_counter()
                        _, res = v3.run_step_a_v3_single_graph(
                            comm, runner, e2f, args.num_f, b_dp, args.stages, ablation, proxy
                        )
                        step_ms = (time.perf_counter() - t0) * 1000.0
                        _send_json(client, {"ok": True, "bucket": c_total, "b_dp": b_dp, "step_ms": step_ms, "a_total_ms": res.get("a_total_ms", step_ms)})
                except EOFError:
                    pass
                finally:
                    client.close()
        finally:
            step_srv.close()
            for fs in followers:
                fs.close()
            bcast_srv.close()
            proxy.close()
            comm.close()
    else:
        while True:
            fs = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                fs.connect((args.coord_host, args.bcast_port))
                fs.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                break
            except OSError:
                fs.close()
                time.sleep(0.1)
        try:
            while True:
                msg = _recv_json(fs)
                if msg.get("op") == "shutdown":
                    break
                bucket = int(msg["bucket"])
                if bucket != current_bucket:
                    _ensure_bucket_graph(bucket)
                    current_bucket = bucket
                b_dp, c_total = _bucket_dims(bucket)
                if args.role == "A":
                    v3.run_step_a_v3_single_graph(
                        comm, runner, e2f, args.num_f, b_dp, args.stages, ablation, proxy
                    )
                else:
                    v3.run_step_f_v3_single_graph(
                        comm, runner, c_total, args.stages, ablation, proxy,
                        attn_tp=args.attn_tp, dp_size=dp_size,
                    )
        finally:
            fs.close()
            proxy.close()
            comm.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
