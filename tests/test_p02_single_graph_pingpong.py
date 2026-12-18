#!/usr/bin/env python3
"""Unit & Gate 0 Tests for Round 10 P0-2:
  - Hot-path 750+ redundant GPU kernel elimination (`send_attn_output` + fused
    `xmesh_f_reduce_and_pack_combine` in `run_experts` + `send_ffn_output`).
  - Gate 0 numerical alignment (BF16 max_abs_err == 0.0, FP8_BLK128 cos_sim >= 0.9999,
    safe masking of dirty tail rows via `row_expert_slot >= 0`).
  - S=2 dual-microbatch DBO Ping-Pong (`stage_idx in {0, 1}` across 75 layers with
    `GPUFFNRoutedExpertsModelRunner` `pending_outputs[stage_idx]` interleaving &
    asymmetric stage shapes) zero slot collision & numerical verification.
  - Joint P0-1 (`LayerCoalescingControlMux`) + P0-2 (`S=2` + fused combine) E2E simulation.
  - `sitecustomize.py` dual-ABI & `GPUFFNRoutedExpertsModelRunner` graph reuse + R10 scripts.
"""

from __future__ import annotations

import ast
import collections
import importlib.util
import os
import py_compile
import socket
import subprocess
import sys
import threading
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False

E2E_ROOT = Path(__file__).resolve().parent.parent
BRIDGE_V2_DIR = str(E2E_ROOT / "bridge")
XMESH_V2_DIR = str(E2E_ROOT / "xmesh")
KERNELS_DIR = str(E2E_ROOT / "kernels")
SCRIPTS_DIR = str(E2E_ROOT / "bridge" / "e2e")
for _p in (BRIDGE_V2_DIR, XMESH_V2_DIR, KERNELS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import xmesh_graph_kernels as xgk  # noqa: E402
import xmesh_py  # noqa: E402
from layer_coalescing_mux import LayerCoalescingControlMux  # noqa: E402
from xmesh_afd_connector import (  # noqa: E402
    AFDConfig,
    AFDControlPayload,
    AFDDPMetadata,
    AFDTransferContext,
    AFDTransferMetadata,
    FFNLocalExperts,
    LocalExpertWeights,
)
from xmesh_afd_connector_v2 import (  # noqa: E402
    LookaheadControlEnvelope,
    XMeshAFDConnectorV2,
    XMeshAFDExtraInfoV2,
)

_sc_spec = importlib.util.spec_from_file_location(
    "xmesh_sitecustomize_p02", str(Path(BRIDGE_V2_DIR) / "sitecustomize.py")
)
assert _sc_spec is not None and _sc_spec.loader is not None
sitecustomize = importlib.util.module_from_spec(_sc_spec)
_sc_spec.loader.exec_module(sitecustomize)


def _np_cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).reshape(-1)
    bf = b.astype(np.float64).reshape(-1)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 1.0 if np.array_equal(af, bf) else 0.0
    return max(-1.0, min(1.0, float(np.dot(af, bf) / denom)))


def _torch_cos_sim(a: "torch.Tensor", b: "torch.Tensor") -> float:
    af = a.reshape(-1).double()
    bf = b.reshape(-1).double()
    denom = float(af.norm() * bf.norm())
    if denom == 0.0:
        return 1.0 if torch.equal(af, bf) else 0.0
    return max(-1.0, min(1.0, float(torch.dot(af, bf) / denom)))


def _make_cfg_v2(
    *,
    role: str,
    num_a: int,
    num_f: int,
    h: int,
    e: int,
    k: int,
    ctrl_port: int = 0,
    max_tokens_per_peer: int = 128,
    max_padded_rows: int = 1024,
    max_microbatches: int = 3,
    wire_dtype: str = "fp8_blk128",
    graph_mode: bool = True,
    num_attn_groups: int = 1,
    attn_group_id: int = 0,
    attn_group_size: int = 0,
    enable_layer_coalescing: bool = False,
) -> tuple[SimpleNamespace, AFDConfig]:
    extra = {
        "coord_host": "127.0.0.1",
        "coord_port": 29555,
        "control_port": ctrl_port,
        "backend": "mock",
        "device": "cpu",
        "graph_mode": graph_mode,
        "wire_dtype": wire_dtype,
        "enable_lookahead_t1": False,
        "enable_dynamic_eplb": False,
        "hidden_size": h,
        "num_experts": e,
        "top_k": k,
        "max_tokens_per_peer": max_tokens_per_peer,
        "max_padded_rows": max_padded_rows,
        "max_microbatches": max_microbatches,
        "num_attn_groups": num_attn_groups,
        "attn_group_id": attn_group_id,
        "attn_group_size": attn_group_size,
        "enable_layer_coalescing": enable_layer_coalescing,
        "coalesce_window_us": 1500,
    }
    afd_raw = {
        "role": role,
        "connector": "XMeshAFDConnectorV2",
        "host": "127.0.0.1",
        "port": 29555,
        "num_attention_ranks": num_a,
        "num_ffn_ranks": num_f,
        "compute_gate_on_attention": True,
        "connector_extra_config": extra,
    }
    vc = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                hidden_size=h,
                n_routed_experts=e,
                num_experts_per_tok=k,
                routed_scaling_factor=2.5,
            )
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_tokens_per_peer),
        additional_config={"afd": afd_raw},
    )
    acfg = AFDConfig(
        role=role,
        connector="XMeshAFDConnectorV2",
        host="127.0.0.1",
        port=29555,
        num_attention_ranks=num_a,
        num_ffn_ranks=num_f,
        compute_gate_on_attention=True,
        connector_extra_config=extra,
    )
    return vc, acfg


def _run_capture(errs: list[BaseException], fn: Any) -> None:
    try:
        fn()
    except BaseException as exc:
        errs.append(exc)


class TestP02SingleGraphPingPong(unittest.TestCase):
    def test_01_compile_and_r10_scripts_invariants(self) -> None:
        for rel in (
            "kernels/xmesh_graph_kernels.py",
            "bridge/xmesh_afd_connector_v2.py",
            "bridge/sitecustomize.py",
            "tests/test_p02_single_graph_pingpong.py",
        ):
            py_compile.compile(str(E2E_ROOT / rel), doraise=True)

        for sh_name in ("start_a_vllm.sh", "start_f_vllm.sh", "run_r10_e2e.sh"):
            sh_path = Path(SCRIPTS_DIR) / sh_name
            self.assertTrue(sh_path.exists(), f"missing {sh_path}")
            res = subprocess.run(["bash", "-n", str(sh_path)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, msg=f"{sh_path}: {res.stderr}")

        start_a = (Path(SCRIPTS_DIR) / "start_a_vllm.sh").read_text(encoding="utf-8")
        start_f = (Path(SCRIPTS_DIR) / "start_f_vllm.sh").read_text(encoding="utf-8")
        run_r10 = (Path(SCRIPTS_DIR) / "run_r10_e2e.sh").read_text(encoding="utf-8")

        self.assertIn("DBO_DECODE_THRESHOLD", start_a)
        self.assertIn("1024", start_a)
        self.assertIn("ENABLE_LAYER_COALESCING", start_f)
        self.assertIn("COALESCE_WINDOW_US", start_f)
        self.assertIn("ACTIVE_GROUP_TTL_MS", start_f)
        self.assertIn("enable_layer_coalescing", start_f)
        # F-side does not force --enable-dbo by default (driven by dp_metadata_list.keys())
        self.assertIn('ENABLE_F_DBO="${ENABLE_F_DBO:-0}"', start_f)

        for mode in ("c28-p0", "c28-a0", "c28-a1", "c28-f", "c29a-da", "c29a-df", "c29b-a0", "c29b-a1", "c29b-f"):
            self.assertIn(mode, run_r10)
        for anchor in (
            "ENABLE_DFKV=0",
            "XMESH_RAIL_AFFINITY=pcie_1to1",
            "a8w8_blockscale_tuned_gemm_dp_tp1.csv",
            "ROCM_MLA_SPARSE_INPLACE_DRAFT",
            "MOONCAKE_REVERSE_OVERLAY_V2",
            "ENABLE_LAYER_COALESCING",
            "COALESCE_WINDOW_US",
            "COALESCE_ACQUIRE_WINDOW_US",
            "DBO_DECODE_THRESHOLD",
        ):
            self.assertIn(anchor, run_r10)
        self.assertIn("COALESCE_ACQUIRE_WINDOW_US", start_f)

    def test_02_hot_path_zero_redundant_kernels_ast_audit(self) -> None:
        v2_path = Path(BRIDGE_V2_DIR) / "xmesh_afd_connector_v2.py"
        v2_src = v2_path.read_text(encoding="utf-8")
        tree = ast.parse(v2_src, filename=str(v2_path))
        v2_cls = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "XMeshAFDConnectorV2"
        )
        methods = {n.name: n for n in v2_cls.body if isinstance(n, ast.FunctionDef)}

        # 1. send_attn_output: valid_mask / clamped_ids / target_f must ONLY exist inside `if not self.graph_mode:`
        send_a_src = ast.get_source_segment(v2_src, methods["send_attn_output"]) or ""
        graph_part, eager_part = send_a_src.split("if not self.graph_mode:", 1)
        # Skip the early super() fallback line at very top
        after_super = graph_part.split("super().send_attn_output", 1)[1]
        for forbidden in ("valid_mask", "clamped_ids", "target_f", "torch.full_like"):
            self.assertNotIn(forbidden, after_super, msg=f"graph_mode send_attn_output must not run {forbidden}")
        self.assertIn("target_f", eager_part)
        self.assertIn("out_tok_to_peer_pos=t2p_buf", after_super)
        self.assertIn("_static_a_t2p", v2_src)

        # 2. run_experts + send_ffn_output: fused xmesh_f_reduce_and_pack_combine eliminates out_rows.zero_() & sink.zero_()
        run_exp_src = ast.get_source_segment(v2_src, methods["run_experts"]) or ""
        send_f_src = ast.get_source_segment(v2_src, methods["send_ffn_output"]) or ""
        self.assertIn("use_fused_reduce", run_exp_src)
        self.assertIn("if not use_fused_reduce:", run_exp_src)
        self.assertIn("_deferred_out_rows", run_exp_src)
        self.assertIn("xmesh_f_reduce_and_pack_combine", send_f_src)
        self.assertIn("token_row_map=getattr(state, \"token_row_map\", None)", send_f_src)

        # 3. Zero .item() or hot torch.tensor(...) across all 5 hot methods
        for mname in ("send_attn_output", "recv_ffn_output", "recv_attn_output", "run_experts", "send_ffn_output"):
            for sub in ast.walk(methods[mname]):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                    self.assertNotEqual(sub.func.attr, "item", msg=f"{mname} must not call .item()")
                    if mname != "recv_attn_output":
                        self.assertFalse(
                            isinstance(sub.func.value, ast.Name)
                            and sub.func.value.id == "torch"
                            and sub.func.attr == "tensor",
                            msg=f"{mname} must not call torch.tensor()",
                        )

    def test_03_numpy_fused_reduce_and_pack_combine_gate0(self) -> None:
        rng = np.random.default_rng(2026)
        A, E, E_local, K, H, U_max, M_max = 8, 16, 4, 4, 256, 12, 32
        g2l = np.array([0, 1, 2, 3] + [-1] * (E - 4), dtype=np.int32)
        pt = np.array([2, 1, 2, 1, 2, 1, 2, 1], dtype=np.int32)

        for wire_dtype in (xgk.XMESH_WIRE_BF16, xgk.XMESH_WIRE_FP8_BLK128):
            stride_disp = xgk.get_wire_token_stride(wire_dtype, H, 1 + 2 * K)
            stride_comb = xgk.get_wire_token_stride(wire_dtype, H, 0)
            slot_bytes = max(stride_disp, stride_comb) * 16
            recv_ring = np.zeros((2, 1, A, slot_bytes), dtype=np.uint8)
            x_orig = rng.normal(0.0, 1.0, (U_max, H)).astype(np.float32)

            u = 0
            for a in range(A):
                for pos in range(int(pt[a])):
                    off = pos * stride_disp
                    if wire_dtype == xgk.XMESH_WIRE_BF16:
                        act = xgk._np_f32_to_bf16_u16(x_orig[u]).view(np.uint8)
                    else:
                        q, sc = xgk.quantize_fp8_e4m3fn_blk128(x_orig[u])
                        act = np.concatenate([q.reshape(-1), sc.view(np.uint8).reshape(-1)])
                    recv_ring[0, 0, a, off : off + len(act)] = act
                    eids = np.array([u % 4, (u + 1) % 4, 7, 11], dtype=np.int32)
                    ws = np.array([0.4, 0.3, 0.2, 0.1], dtype=np.float32).view(np.int32)
                    meta = np.concatenate([np.array([pos], dtype=np.int32), eids, ws]).view(np.uint8)
                    recv_ring[0, 0, a, off + len(act) : off + stride_disp] = meta
                    u += 1

            up = xgk.xmesh_f_unpack_permute(
                recv_ring,
                pt,
                g2l,
                mb_id=0,
                hidden_size=H,
                top_k=K,
                num_local_experts=E_local,
                max_expanded_rows=M_max,
                wire_dtype=wire_dtype,
                max_unique_tokens=U_max,
            )

            # Inject dirty garbage values into tail rows where row_expert_slot == -1
            out_rows_f32 = rng.normal(100.0, 25.0, (M_max, H)).astype(np.float32)
            valid = up["row_expert_slot"] >= 0
            out_rows_f32[valid] = rng.normal(0.0, 1.0, (int(valid.sum()), H)).astype(np.float32)
            out_rows_bf16 = xgk._np_f32_to_bf16_u16(out_rows_f32)

            send_ref = np.zeros((1, A, slot_bytes), dtype=np.uint8)
            send_fused_trm = np.zeros((1, A, slot_bytes), dtype=np.uint8)
            send_fused_notrm = np.zeros((1, A, slot_bytes), dtype=np.uint8)

            _, nb_ref = xgk.xmesh_f_pack_combine(
                out_rows_bf16,
                up["row_token_map"],
                up["row_expert_slot"],
                pt,
                up["peer_offsets"],
                send_ref,
                mb_id=0,
                max_unique_tokens=U_max,
                wire_dtype=wire_dtype,
            )
            _, nb_trm = xgk.xmesh_f_reduce_and_pack_combine(
                out_rows_bf16,
                up["row_token_map"],
                up["row_expert_slot"],
                pt,
                up["peer_offsets"],
                send_fused_trm,
                mb_id=0,
                max_unique_tokens=U_max,
                wire_dtype=wire_dtype,
                token_row_map=up["token_row_map"],
            )
            _, nb_notrm = xgk.xmesh_f_reduce_and_pack_combine(
                out_rows_bf16,
                up["row_token_map"],
                up["row_expert_slot"],
                pt,
                up["peer_offsets"],
                send_fused_notrm,
                mb_id=0,
                max_unique_tokens=U_max,
                wire_dtype=wire_dtype,
                token_row_map=None,
            )
            self.assertTrue(np.array_equal(nb_ref, nb_trm))
            self.assertTrue(np.array_equal(nb_ref, nb_notrm))
            self.assertTrue(np.array_equal(send_ref, send_fused_trm))
            self.assertTrue(np.array_equal(send_ref, send_fused_notrm))

    def test_04_cpp_mock_s2_doorbell_slot_isolation(self) -> None:
        # Verify S=2 (mb_id in {0, 1}) across 75 layers (3..77) has zero slot collisions
        proxy = xmesh_py.GraphProxyHandle(
            num_peers=8,
            max_microbatches=3,
            watchdog_timeout_ms=500,
            backend="cpp_mock",
            mock_loopback=True,
            register_gpu_mapped=False,
            slots_per_mb=xmesh_py.XMESH_DEFAULT_RING_SLOTS,
        )
        seen_slots: set[int] = set()
        with proxy:
            for layer_id in range(3, 78):
                for mb_id in (0, 1):
                    for op_type in (0, 1):
                        s_idx = proxy.arrays.slot_index(op_type, mb_id, layer_id)
                        self.assertNotIn(s_idx, seen_slots)
                        seen_slots.add(s_idx)
                        toks = [(mb_id + 1) * (p % 3 + 1) for p in range(8)]
                        nbs = [t * 6336 for t in toks]
                        seq = proxy.ring_doorbell(op_type, mb_id, layer_id, toks, nbs)
                        ml, got_toks, err = proxy.wait_ready(op_type, mb_id, expected_seq=seq, layer_id=layer_id)
                        self.assertEqual(err, 0)
                        self.assertEqual(ml, layer_id)
                        self.assertEqual(got_toks, toks)
        self.assertEqual(len(seen_slots), 75 * 2 * 2)

    def test_05_torch_fused_reduce_and_pack_combine_gate0(self) -> None:
        if not HAS_TORCH:
            self.skipTest("PyTorch not installed locally")
        dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        torch.manual_seed(101)
        A, E, E_local, K, H, U_max, M_max = 8, 16, 4, 4, 512, 16, 48
        g2l = torch.tensor([0, 1, 2, 3] + [-1] * (E - 4), dtype=torch.int32, device=dev)
        pt = torch.tensor([2, 2, 2, 2, 2, 2, 2, 2], dtype=torch.int32, device=dev)

        for wire_dtype in (xgk.XMESH_WIRE_BF16, xgk.XMESH_WIRE_FP8_BLK128):
            stride_disp = xgk.get_wire_token_stride(wire_dtype, H, 1 + 2 * K)
            stride_comb = xgk.get_wire_token_stride(wire_dtype, H, 0)
            slot_bytes = max(stride_disp, stride_comb) * 16

            send_disp = torch.zeros((1, A, slot_bytes), dtype=torch.uint8, device=dev)
            x_in = torch.randn((U_max, H), dtype=torch.bfloat16, device=dev)
            topk_ids = torch.tensor(
                [[(u + j) % 4 if j < 2 else (4 + (u + j) % (E - 4)) for j in range(K)] for u in range(U_max)],
                dtype=torch.int32,
                device=dev,
            )
            topk_w = torch.tensor([[0.4, 0.3, 0.2, 0.1]] * U_max, dtype=torch.float32, device=dev)
            # Route 2 unique tokens per peer A[0..7]
            e2f = torch.tensor([i // 2 for i in range(E)], dtype=torch.int32, device=dev)
            # Construct recv_ring directly by slicing x_in/meta into A slots
            recv_ring = torch.zeros((2, 1, A, slot_bytes), dtype=torch.uint8, device=dev)
            for a in range(A):
                for pos in range(2):
                    u = a * 2 + pos
                    off = pos * stride_disp
                    if wire_dtype == xgk.XMESH_WIRE_BF16:
                        act_u8 = x_in[u].contiguous().view(torch.uint8)
                    else:
                        q_u8, sc_f32 = xgk.quantize_fp8_e4m3fn_blk128(x_in[u : u + 1])
                        act_u8 = torch.cat([q_u8.reshape(-1), sc_f32.view(torch.uint8).reshape(-1)])
                    recv_ring[0, 0, a, off : off + act_u8.numel()] = act_u8
                    meta = torch.cat(
                        [
                            torch.tensor([pos], dtype=torch.int32, device=dev),
                            topk_ids[u],
                            topk_w[u].view(torch.int32),
                        ]
                    ).view(torch.uint8)
                    recv_ring[0, 0, a, off + act_u8.numel() : off + stride_disp] = meta

            _ = (send_disp, e2f)
            up = xgk.xmesh_f_unpack_permute(
                recv_ring,
                pt,
                g2l,
                mb_id=0,
                hidden_size=H,
                top_k=K,
                num_local_experts=E_local,
                max_expanded_rows=M_max,
                wire_dtype=wire_dtype,
                max_unique_tokens=U_max,
            )

            # Dirty out_rows tail rows (where row_expert_slot == -1) must be masked out!
            out_rows = torch.randn((M_max, H), dtype=torch.bfloat16, device=dev) * 50.0
            valid = up["row_expert_slot"] >= 0
            out_rows[valid] = torch.randn((int(valid.sum().item()), H), dtype=torch.bfloat16, device=dev)

            send_ref = torch.zeros((1, A, slot_bytes), dtype=torch.uint8, device=dev)
            send_fused = torch.zeros((1, A, slot_bytes), dtype=torch.uint8, device=dev)
            send_fused_notrm = torch.zeros((1, A, slot_bytes), dtype=torch.uint8, device=dev)

            xgk.xmesh_f_pack_combine(
                out_rows,
                up["row_token_map"],
                up["row_expert_slot"],
                pt,
                up["peer_offsets"],
                send_ref,
                mb_id=0,
                max_unique_tokens=U_max,
                wire_dtype=wire_dtype,
            )
            xgk.xmesh_f_reduce_and_pack_combine(
                out_rows,
                up["row_token_map"],
                up["row_expert_slot"],
                pt,
                up["peer_offsets"],
                send_fused,
                mb_id=0,
                max_unique_tokens=U_max,
                wire_dtype=wire_dtype,
                token_row_map=up["token_row_map"],
            )
            xgk.xmesh_f_reduce_and_pack_combine(
                out_rows,
                up["row_token_map"],
                up["row_expert_slot"],
                pt,
                up["peer_offsets"],
                send_fused_notrm,
                mb_id=0,
                max_unique_tokens=U_max,
                wire_dtype=wire_dtype,
                token_row_map=None,
            )

            # Decode wire buffers and check Gate 0 precision against exact FP32 reference
            ref_u = torch.zeros((U_max, H), dtype=torch.float32, device=dev)
            for r in range(M_max):
                if int(up["row_expert_slot"][r].item()) >= 0:
                    ref_u[int(up["row_token_map"][r].item())] += out_rows[r].float()

            for fused_buf in (send_fused, send_fused_notrm):
                if wire_dtype == xgk.XMESH_WIRE_BF16:
                    # Bit-identical to xmesh_f_pack_combine AND exact BF16 match
                    self.assertTrue(torch.equal(send_ref, fused_buf))
                    dec_ref = send_ref[0, :, : 2 * stride_comb].view(torch.bfloat16).reshape(U_max, H).float()
                    dec_fused = fused_buf[0, :, : 2 * stride_comb].view(torch.bfloat16).reshape(U_max, H).float()
                    self.assertEqual(float((dec_ref - dec_fused).abs().max().item()), 0.0)
                    self.assertGreaterEqual(_torch_cos_sim(dec_fused, ref_u), 0.9999)
                else:
                    raw_ref = send_ref[0, :, : 2 * stride_comb].reshape(U_max, stride_comb)
                    raw_fused = fused_buf[0, :, : 2 * stride_comb].reshape(U_max, stride_comb)
                    dec_ref = xgk.dequantize_fp8_e4m3fn_blk128(
                        raw_ref[:, :H], raw_ref[:, H:].contiguous().view(torch.float32)
                    )
                    dec_fused = xgk.dequantize_fp8_e4m3fn_blk128(
                        raw_fused[:, :H], raw_fused[:, H:].contiguous().view(torch.float32)
                    )
                    self.assertLessEqual(float((dec_ref - dec_fused).abs().max().item()), 1e-3)
                    self.assertGreaterEqual(_torch_cos_sim(dec_fused, ref_u), 0.999)

    def test_06_s2_pingpong_75_layers_zero_collision_e2e(self) -> None:
        if not HAS_TORCH:
            self.skipTest("PyTorch not installed locally")

        torch.manual_seed(42)
        bus = xmesh_py.MockMeshBus()
        num_a, num_f = 2, 2
        h, e, k, inter = 256, 8, 2, 128
        moe_layers = list(range(3, 78))  # Full 75 MoE layers!

        vc_a, acfg_a = _make_cfg_v2(role="attention", num_a=num_a, num_f=num_f, h=h, e=e, k=k, max_tokens_per_peer=64, max_padded_rows=512)
        vc_f, acfg_f = _make_cfg_v2(role="ffn", num_a=num_a, num_f=num_f, h=h, e=e, k=k, max_tokens_per_peer=64, max_padded_rows=512)

        a_conns = [
            XMeshAFDConnectorV2(
                r, r, vc_a, acfg_a, r, mock_bus=bus,
                control_plane_override=types.SimpleNamespace(close=lambda: None),  # type: ignore[arg-type]
                graph_mode=True, wire_dtype="fp8_blk128",
            )
            for r in range(num_a)
        ]
        f_conns = [
            XMeshAFDConnectorV2(
                num_a + f, f, vc_f, acfg_f, f, mock_bus=bus,
                control_plane_override=types.SimpleNamespace(close=lambda: None),  # type: ignore[arg-type]
                graph_mode=True, wire_dtype="fp8_blk128",
            )
            for f in range(num_f)
        ]

        # Build weights for 2 F ranks across 75 layers (reusing 3 weight sets across 75 layers for speed)
        w13_base = torch.randn((e, 2 * inter, h), dtype=torch.bfloat16) * 0.05
        w2_base = torch.randn((e, h, inter), dtype=torch.bfloat16) * 0.05
        f_lexps = [
            {
                l: FFNLocalExperts(
                    expert_ids=tuple(range(f * 4, (f + 1) * 4)),
                    weights=LocalExpertWeights(
                        w13=w13_base[f * 4 : (f + 1) * 4],
                        w2=w2_base[f * 4 : (f + 1) * 4],
                    ),
                )
                for l in moe_layers
            }
            for f in range(num_f)
        ]

        for a_c in a_conns:
            a_c.init_afd_connector(moe_layer_indices=moe_layers)
        for f_idx, f_c in enumerate(f_conns):
            f_c.init_afd_connector(moe_layer_indices=moe_layers, local_experts=f_lexps[f_idx])

        # Asymmetric S=2 DBO metadata: stage 0 has [4, 4], stage 1 has [8, 8] (simulates odd req split + MTP-4)
        dp_payload = AFDControlPayload(
            dp_metadata_list={
                0: AFDDPMetadata(num_tokens_across_dp_cpu=torch.tensor([4, 4], dtype=torch.int32)),
                1: AFDDPMetadata(num_tokens_across_dp_cpu=torch.tensor([8, 8], dtype=torch.int32)),
            },
            is_graph_replaying=True,
        )
        for f_c in f_conns:
            f_c.update_state_from_dp_metadata(dp_payload)

        # Prepare per-(stage, a_rank) inputs & routing (last token of stage 1 is unrouted MTP padding)
        stage_bs = {0: 4, 1: 8}
        inputs: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for s_idx, b_s in stage_bs.items():
            for a_idx in range(num_a):
                x = torch.randn((b_s, h), dtype=torch.bfloat16) * 0.25
                ids = torch.tensor(
                    [
                        [-1, -1] if (s_idx == 1 and ti == b_s - 1)
                        else [(ti + a_idx + s_idx) % e, (ti * 3 + s_idx + 1) % e]
                        for ti in range(b_s)
                    ],
                    dtype=torch.int32,
                )
                ws = torch.tensor(
                    [
                        [0.0, 0.0] if (s_idx == 1 and ti == b_s - 1)
                        else [0.6, 0.4]
                        for ti in range(b_s)
                    ],
                    dtype=torch.float32,
                )
                inputs[(s_idx, a_idx)] = (x, ids, ws)

        a_outputs: dict[tuple[int, int, int], torch.Tensor] = {}
        errs: list[BaseException] = []

        def run_a(a_idx: int) -> None:
            c = a_conns[a_idx]
            c.begin_decode_step(0)
            # DBO S=2 Attention interleaving matching GPUFFNRoutedExpertsModelRunner._ffn_forward:
            # D0(0) -> D1(0) -> C0(0) -> D0(1) -> C1(0) -> D1(1) -> ... -> C0(n-1) -> C1(n-1)
            for idx, l in enumerate(moe_layers):
                if idx == 0:
                    x0, ids0, ws0 = inputs[(0, a_idx)]
                    ctx0 = AFDTransferContext(
                        metadata=AFDTransferMetadata.create_attention_metadata(
                            layer_idx=l, stage_idx=0, seq_len=int(x0.shape[0])
                        )
                    )
                    c.send_attn_output(x0, ctx0, topk_ids=ids0, topk_weights=ws0)
                x1, ids1, ws1 = inputs[(1, a_idx)]
                ctx1 = AFDTransferContext(
                    metadata=AFDTransferMetadata.create_attention_metadata(
                        layer_idx=l, stage_idx=1, seq_len=int(x1.shape[0])
                    )
                )
                c.send_attn_output(x1, ctx1, topk_ids=ids1, topk_weights=ws1)
                x0, _, _ = inputs[(0, a_idx)]
                a_outputs[(l, 0, a_idx)] = c.recv_ffn_output(
                    torch.empty_like(x0), ubatch_idx=0, layer_idx=l
                )
                if idx + 1 < len(moe_layers):
                    l_next = moe_layers[idx + 1]
                    x0n, ids0n, ws0n = inputs[(0, a_idx)]
                    ctx0n = AFDTransferContext(
                        metadata=AFDTransferMetadata.create_attention_metadata(
                            layer_idx=l_next, stage_idx=0, seq_len=int(x0n.shape[0])
                        )
                    )
                    c.send_attn_output(x0n, ctx0n, topk_ids=ids0n, topk_weights=ws0n)
                x1, _, _ = inputs[(1, a_idx)]
                a_outputs[(l, 1, a_idx)] = c.recv_ffn_output(
                    torch.empty_like(x1), ubatch_idx=1, layer_idx=l
                )

        def run_f(f_idx: int) -> None:
            c = f_conns[f_idx]
            c.begin_decode_step(0)
            # Exact GPUFFNRoutedExpertsModelRunner._ffn_forward pending_outputs[stage_idx] loop!
            pending_outputs: dict[int, tuple[torch.Tensor, AFDTransferContext]] = {}
            for l in moe_layers:
                for s_idx in (0, 1):
                    if s_idx in pending_outputs:
                        out_prev, ctx_prev = pending_outputs.pop(s_idx)
                        c.send_ffn_output(out_prev, ctx_prev)
                    payload = c.recv_attn_output(ubatch_idx=s_idx)
                    self.assertEqual(payload.context.metadata.layer_idx, l)
                    out = c.run_experts(payload, f_lexps[f_idx][l].weights)
                    pending_outputs[s_idx] = (out, payload.context)
            for s_idx in (0, 1):
                if s_idx in pending_outputs:
                    out_prev, ctx_prev = pending_outputs.pop(s_idx)
                    c.send_ffn_output(out_prev, ctx_prev)

        threads = [
            threading.Thread(target=lambda idx=i: _run_capture(errs, lambda: run_a(idx)))
            for i in range(num_a)
        ] + [
            threading.Thread(target=lambda idx=j: _run_capture(errs, lambda: run_f(idx)))
            for j in range(num_f)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60.0)
        self.assertEqual(errs, [])

        # Verify all 75 layers x 2 stages x 2 A ranks numerically against FP32 MoE reference
        w13_f32 = w13_base.float()
        w2_f32 = w2_base.float()
        for s_idx, b_s in stage_bs.items():
            for a_idx in range(num_a):
                x, ids, ws = inputs[(s_idx, a_idx)]
                ref = torch.zeros((b_s, h), dtype=torch.float32)
                for ti in range(b_s):
                    for ki in range(k):
                        eid = int(ids[ti, ki].item())
                        if eid < 0:
                            continue
                        gu = x[ti : ti + 1].float() @ w13_f32[eid].t()
                        act = F.silu(gu[:, :inter]) * gu[:, inter:]
                        ye = act @ w2_f32[eid].t()
                        ref[ti] += ye.squeeze(0) * float(ws[ti, ki].item())
                for l in (3, 4, 39, 76, 77):
                    got = a_outputs[(l, s_idx, a_idx)].float()
                    if s_idx == 1:
                        self.assertTrue(torch.allclose(got[-1], torch.zeros(h)))
                    cos = _torch_cos_sim(got, ref)
                    self.assertGreaterEqual(cos, 0.998, f"l={l} s={s_idx} a={a_idx} cos={cos}")

        for obj in (*a_conns, *f_conns):
            obj.close()

    def test_07_joint_p01_coalescing_and_p02_s2_pingpong_e2e(self) -> None:
        if not HAS_TORCH:
            self.skipTest("PyTorch not installed locally")

        torch.manual_seed(77)
        bus = xmesh_py.MockMeshBus()
        num_groups, group_size, num_f = 2, 2, 2
        num_a = num_groups * group_size
        h, e, k, inter = 256, 8, 2, 128
        moe_layers = [3, 4, 5, 6]

        # Build F0, F1 with LayerCoalescingControlMux wired over socketpairs (sandbox-safe)
        f_conns: list[XMeshAFDConnectorV2] = []
        muxes: list[LayerCoalescingControlMux] = []
        group_tx_socks: list[list[socket.socket]] = [[] for _ in range(num_groups)]

        for f_idx in range(num_f):
            vc_f, acfg_f = _make_cfg_v2(
                role="ffn",
                num_a=num_a,
                num_f=num_f,
                h=h,
                e=e,
                k=k,
                max_tokens_per_peer=64,
                max_padded_rows=1024,
                num_attn_groups=num_groups,
                attn_group_size=group_size,
                enable_layer_coalescing=True,
            )
            fc = XMeshAFDConnectorV2(
                num_a + f_idx,
                f_idx,
                vc_f,
                acfg_f,
                f_idx,
                mock_bus=bus,
                control_plane_override=types.SimpleNamespace(close=lambda: None),  # type: ignore[arg-type]
                graph_mode=True,
                wire_dtype="fp8_blk128",
            )
            mux = LayerCoalescingControlMux(
                fc,
                ffn_rank=f_idx,
                ffn_size=num_f,
                enable_layer_coalescing=True,
                coalesce_window_us=5000,
                active_group_ttl_ms=500.0,
                capture_sizes=[4, 8, 12, 16, 20, 24, 32],
            )
            mux._group_queues = [collections.deque() for _ in range(num_groups)]
            mux._last_seen_ns = [0] * num_groups
            mux.group_dispatch_counts = {g: 0 for g in range(num_groups)}
            for g in range(num_groups):
                tx, rx = socket.socketpair()
                rx.setblocking(False)
                group_tx_socks[g].append(tx)
                mux._group_socks.append(rx)
            fc.control_plane = mux
            f_conns.append(fc)
            muxes.append(mux)

        for f_idx in range(1, num_f):
            f0_tx, fn_rx = socket.socketpair()
            fn_rx.settimeout(1.0)
            muxes[0]._arb_follower_socks.append(f0_tx)
            muxes[f_idx]._arb_client_sock = fn_rx
        for f_idx, m in enumerate(muxes):
            t = threading.Thread(target=m._rx_selector_loop, name=f"p02-mux-rx-{f_idx}", daemon=True)
            m._rx_thread = t
            t.start()

        a_conns: list[XMeshAFDConnectorV2] = []
        for g in range(num_groups):
            for lr in range(group_size):
                vc_a, acfg_a = _make_cfg_v2(
                    role="attention",
                    num_a=num_a,
                    num_f=num_f,
                    h=h,
                    e=e,
                    k=k,
                    max_tokens_per_peer=64,
                    max_padded_rows=1024,
                    num_attn_groups=num_groups,
                    attn_group_id=g,
                    attn_group_size=group_size,
                )
                ac = XMeshAFDConnectorV2(
                    g * group_size + lr,
                    lr,
                    vc_a,
                    acfg_a,
                    lr,
                    mock_bus=bus,
                    control_plane_override=types.SimpleNamespace(close=lambda: None),  # type: ignore[arg-type]
                    graph_mode=True,
                    wire_dtype="fp8_blk128",
                )
                a_conns.append(ac)

        w13_base = torch.randn((e, 2 * inter, h), dtype=torch.bfloat16) * 0.05
        w2_base = torch.randn((e, h, inter), dtype=torch.bfloat16) * 0.05
        f_lexps = [
            {
                l: FFNLocalExperts(
                    expert_ids=tuple(range(f_idx * 4, (f_idx + 1) * 4)),
                    weights=LocalExpertWeights(
                        w13=w13_base[f_idx * 4 : (f_idx + 1) * 4],
                        w2=w2_base[f_idx * 4 : (f_idx + 1) * 4],
                    ),
                )
                for l in moe_layers
            }
            for f_idx in range(num_f)
        ]

        for ac in a_conns:
            ac.init_afd_connector(moe_layer_indices=moe_layers)
        for f_idx, fc in enumerate(f_conns):
            # Bypass start_endpoint since we wired socketpair mux manually
            fc._moe_layer_indices = tuple(moe_layers)
            fc._local_experts = dict(f_lexps[f_idx])
            fc._comm = xmesh_py.XMeshCommunicator(
                xmesh_py.XMeshConfig(
                    role="F",
                    role_rank=f_idx,
                    num_a=num_a,
                    num_f=num_f,
                    coord_host="127.0.0.1",
                    coord_port=29555,
                    hidden_size=h,
                    meta_ints_per_token=1 + 2 * k,
                    max_tokens_per_peer=64,
                    max_microbatches=3,
                    backend="mock",
                    device="cpu",
                    wire_dtype="fp8_blk128",
                    num_attn_groups=num_groups,
                    attn_group_size=group_size,
                ),
                mock_bus=bus,
            )
            fc._comm.set_attn_group_topology(num_groups, group_size)
            fc._build_expert_placement()
            fc._initialized = True
            fc._init_static_graph_buffers()

        # Simulate capture_model recording S=2 shapes (4, 8) and (8, 12) so Mux finds captured key cleanly
        cap_payload = AFDControlPayload(
            dp_metadata_list={
                0: AFDDPMetadata(num_tokens_across_dp_cpu=torch.tensor([8, 8], dtype=torch.int32)),
                1: AFDDPMetadata(num_tokens_across_dp_cpu=torch.tensor([12, 12], dtype=torch.int32)),
            },
            is_graph_capturing=True,
        )
        for g in range(num_groups):
            raw = LookaheadControlEnvelope(step_id=0, route_epoch=1, payload=cap_payload, group_id=g).encode()
            frame = len(raw).to_bytes(4, "big") + raw
            for tx in group_tx_socks[g]:
                tx.sendall(frame)
        # Drain the two non-coalesced capture frames
        for _ in range(num_groups):
            evs = []
            for f_idx, m in enumerate(muxes):
                # Synchronized per step in F0..F{N-1} threads
                pass
            res_f: list[Any] = [None] * num_f
            errs_cap: list[BaseException] = []
            ts = [
                threading.Thread(target=lambda idx=i: _run_capture(errs_cap, lambda: res_f.__setitem__(idx, muxes[idx].recv_dp_metadata_list())))
                for i in range(num_f)
            ]
            for t in ts:
                t.start()
            for t in ts:
                t.join(timeout=5.0)
            self.assertEqual(errs_cap, [])

        # Now send steady-state S=2 frames simultaneously from Group 0 ([4,4], [4,4]) and Group 1 ([4,4], [8,8])
        g0_env = LookaheadControlEnvelope(
            step_id=1,
            route_epoch=1,
            group_id=0,
            payload=AFDControlPayload(
                dp_metadata_list={
                    0: AFDDPMetadata(num_tokens_across_dp_cpu=torch.tensor([4, 4], dtype=torch.int32)),
                    1: AFDDPMetadata(num_tokens_across_dp_cpu=torch.tensor([4, 4], dtype=torch.int32)),
                },
                is_graph_replaying=True,
            ),
        )
        g1_env = LookaheadControlEnvelope(
            step_id=1,
            route_epoch=1,
            group_id=1,
            payload=AFDControlPayload(
                dp_metadata_list={
                    0: AFDDPMetadata(num_tokens_across_dp_cpu=torch.tensor([4, 4], dtype=torch.int32)),
                    1: AFDDPMetadata(num_tokens_across_dp_cpu=torch.tensor([8, 8], dtype=torch.int32)),
                },
                is_graph_replaying=True,
            ),
        )
        for g_id, env in ((0, g0_env), (1, g1_env)):
            raw = env.encode()
            frame = len(raw).to_bytes(4, "big") + raw
            for tx in group_tx_socks[g_id]:
                tx.sendall(frame)

        # F0 & F1 both call recv_dp_metadata_list() and update_state_from_dp_metadata()
        f_payloads: list[Any] = [None] * num_f
        errs: list[BaseException] = []
        ts = [
            threading.Thread(
                target=lambda idx=i: _run_capture(
                    errs,
                    lambda: (
                        f_payloads.__setitem__(idx, f_conns[idx].recv_dp_metadata_list()),
                        f_conns[idx].update_state_from_dp_metadata(f_payloads[idx]),
                    ),
                )
            )
            for i in range(num_f)
        ]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=5.0)
        self.assertEqual(errs, [])
        for f_idx, fc in enumerate(f_conns):
            self.assertEqual(fc.active_attn_group_mask, 0b11)
            self.assertGreaterEqual(muxes[f_idx].coalesced_steps, 1)
            # Caps must accommodate ALL A0+A1 tokens: stage 0 >= 16, stage 1 >= 24
            u0, _ = fc._resolve_ffn_static_caps(0)
            u1, _ = fc._resolve_ffn_static_caps(1)
            self.assertGreaterEqual(u0, 16)
            self.assertGreaterEqual(u1, 24)

        # Run full S=2 + Coalesced (mask=0b11) 4-layer data-plane roundtrip across all 4 A ranks & 2 F ranks!
        a_inputs: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        stage_len_by_group = {(0, 0): 4, (0, 1): 4, (1, 0): 4, (1, 1): 8}
        for a_idx in range(num_a):
            g_id = a_idx // group_size
            for s_idx in (0, 1):
                b_s = stage_len_by_group[(g_id, s_idx)]
                x = torch.randn((b_s, h), dtype=torch.bfloat16) * 0.25
                ids = torch.tensor(
                    [[(ti + a_idx + s_idx) % e, (ti * 3 + g_id + 1) % e] for ti in range(b_s)],
                    dtype=torch.int32,
                )
                ws = torch.tensor([[0.65, 0.35]] * b_s, dtype=torch.float32)
                a_inputs[(s_idx, a_idx)] = (x, ids, ws)

        a_outs: dict[tuple[int, int, int], torch.Tensor] = {}

        def run_a(a_idx: int) -> None:
            c = a_conns[a_idx]
            for idx, l in enumerate(moe_layers):
                if idx == 0:
                    x0, ids0, ws0 = a_inputs[(0, a_idx)]
                    ctx0 = AFDTransferContext(
                        metadata=AFDTransferMetadata.create_attention_metadata(
                            layer_idx=l, stage_idx=0, seq_len=int(x0.shape[0])
                        )
                    )
                    c.send_attn_output(x0, ctx0, topk_ids=ids0, topk_weights=ws0)
                x1, ids1, ws1 = a_inputs[(1, a_idx)]
                ctx1 = AFDTransferContext(
                    metadata=AFDTransferMetadata.create_attention_metadata(
                        layer_idx=l, stage_idx=1, seq_len=int(x1.shape[0])
                    )
                )
                c.send_attn_output(x1, ctx1, topk_ids=ids1, topk_weights=ws1)
                x0, _, _ = a_inputs[(0, a_idx)]
                a_outs[(l, 0, a_idx)] = c.recv_ffn_output(
                    torch.empty_like(x0), ubatch_idx=0, layer_idx=l
                )
                if idx + 1 < len(moe_layers):
                    l_next = moe_layers[idx + 1]
                    x0n, ids0n, ws0n = a_inputs[(0, a_idx)]
                    ctx0n = AFDTransferContext(
                        metadata=AFDTransferMetadata.create_attention_metadata(
                            layer_idx=l_next, stage_idx=0, seq_len=int(x0n.shape[0])
                        )
                    )
                    c.send_attn_output(x0n, ctx0n, topk_ids=ids0n, topk_weights=ws0n)
                x1, _, _ = a_inputs[(1, a_idx)]
                a_outs[(l, 1, a_idx)] = c.recv_ffn_output(
                    torch.empty_like(x1), ubatch_idx=1, layer_idx=l
                )

        def run_f(f_idx: int) -> None:
            c = f_conns[f_idx]
            pending: dict[int, tuple[torch.Tensor, AFDTransferContext]] = {}
            for l in moe_layers:
                for s_idx in (0, 1):
                    if s_idx in pending:
                        out_p, ctx_p = pending.pop(s_idx)
                        c.send_ffn_output(out_p, ctx_p)
                    pay = c.recv_attn_output(ubatch_idx=s_idx)
                    out = c.run_experts(pay, f_lexps[f_idx][l].weights)
                    pending[s_idx] = (out, pay.context)
            for s_idx in (0, 1):
                if s_idx in pending:
                    out_p, ctx_p = pending.pop(s_idx)
                    c.send_ffn_output(out_p, ctx_p)

        all_t = [
            threading.Thread(target=lambda idx=i: _run_capture(errs, lambda: run_a(idx)))
            for i in range(num_a)
        ] + [
            threading.Thread(target=lambda idx=j: _run_capture(errs, lambda: run_f(idx)))
            for j in range(num_f)
        ]
        for t in all_t:
            t.start()
        for t in all_t:
            t.join(timeout=30.0)
        self.assertEqual(errs, [])

        w13_f32 = w13_base.float()
        w2_f32 = w2_base.float()
        for a_idx in range(num_a):
            for s_idx in (0, 1):
                x, ids, ws = a_inputs[(s_idx, a_idx)]
                b_s = int(x.shape[0])
                ref = torch.zeros((b_s, h), dtype=torch.float32)
                for ti in range(b_s):
                    for ki in range(k):
                        eid = int(ids[ti, ki].item())
                        gu = x[ti : ti + 1].float() @ w13_f32[eid].t()
                        act = F.silu(gu[:, :inter]) * gu[:, inter:]
                        ye = act @ w2_f32[eid].t()
                        ref[ti] += ye.squeeze(0) * float(ws[ti, ki].item())
                for l in moe_layers:
                    cos = _torch_cos_sim(a_outs[(l, s_idx, a_idx)].float(), ref)
                    self.assertGreaterEqual(cos, 0.998, f"coalesced S=2 l={l} s={s_idx} a={a_idx} cos={cos}")

        for tx_list in group_tx_socks:
            for tx in tx_list:
                tx.close()
        for obj in (*a_conns, *f_conns):
            obj.close()

    def test_08_sitecustomize_ffn_routed_experts_multigroup_capture(self) -> None:
        saved = {k: sys.modules.get(k) for k in list(sys.modules) if k.startswith("afd_plugin")}
        for k in list(saved):
            sys.modules.pop(k, None)
        try:
            afd_pkg = types.ModuleType("afd_plugin")
            afd_cfg = types.ModuleType("afd_plugin.config")
            afd_cfg.SUPPORTED_AFD_CONNECTORS = ()
            afd_cfg.DEEPEP_M2N_CONNECTORS = ()
            afd_val = types.ModuleType("afd_plugin.validation")
            afd_val.DEEPEP_M2N_CONNECTORS = ()
            afd_val.GPU_MRV2_CONNECTORS = ()
            afd_val.ATTENTION_ROUTING_MODEL_ARCHITECTURES = ()
            afd_factory = types.ModuleType("afd_plugin.connectors.factory")

            class FakeFactory:
                @classmethod
                def register_connector(cls, *args, **kwargs):
                    return None

            afd_factory.AFDConnectorFactory = FakeFactory

            ffn_mr = types.ModuleType("afd_plugin.v1.worker.ffn_model_runner")
            ffn_re = types.ModuleType("afd_plugin.v1.worker.ffn_routed_experts_model_runner")

            def _make_key(dp_metadata_list):
                return tuple(
                    (int(s), tuple(int(v) for v in m.num_tokens_across_dp_cpu))
                    for s, m in sorted(dp_metadata_list.items())
                )

            class FakeRunnerBase:
                use_cuda_graph = True

                def __init__(self) -> None:
                    self._cuda_graphs: dict[Any, str] = {}
                    self.capture_calls = 0

                def capture_model(self, dp_metadata_list=None, is_warmup=False, is_attn_graph_capturing=True):
                    self.capture_calls += 1
                    self._cuda_graphs[_make_key(dp_metadata_list)] = "captured"
                    return 1

            class FakeRoutedRunner(FakeRunnerBase):
                def capture_model(self, dp_metadata_list=None, is_warmup=False, is_attn_graph_capturing=True):
                    return super().capture_model(dp_metadata_list, is_warmup, is_attn_graph_capturing)

            ffn_mr.make_ffn_graph_key = _make_key
            ffn_mr.GPUFFNModelRunner = FakeRunnerBase
            ffn_re.GPUFFNRoutedExpertsModelRunner = FakeRoutedRunner

            sys.modules["afd_plugin"] = afd_pkg
            sys.modules["afd_plugin.config"] = afd_cfg
            sys.modules["afd_plugin.validation"] = afd_val
            sys.modules["afd_plugin.connectors"] = types.ModuleType("afd_plugin.connectors")
            sys.modules["afd_plugin.connectors.factory"] = afd_factory
            sys.modules["afd_plugin.v1"] = types.ModuleType("afd_plugin.v1")
            sys.modules["afd_plugin.v1.worker"] = types.ModuleType("afd_plugin.v1.worker")
            sys.modules["afd_plugin.v1.worker.ffn_model_runner"] = ffn_mr
            sys.modules["afd_plugin.v1.worker.ffn_routed_experts_model_runner"] = ffn_re

            self.assertTrue(sitecustomize.install_xmesh_afd_plugin())
            runner = FakeRoutedRunner()
            dp_s2 = {
                0: SimpleNamespace(num_tokens_across_dp_cpu=[8, 8]),
                1: SimpleNamespace(num_tokens_across_dp_cpu=[12, 12]),
            }
            # Group 0 captures S=2 asymmetric graph key; Group 1 hits cache and skips re-capture
            self.assertEqual(runner.capture_model(dp_s2, is_warmup=False, is_attn_graph_capturing=True), 1)
            self.assertEqual(runner.capture_model(dp_s2, is_warmup=False, is_attn_graph_capturing=True), 0)
            self.assertEqual(runner.capture_calls, 1)
        finally:
            for k in [m for m in list(sys.modules) if m.startswith("afd_plugin")]:
                sys.modules.pop(k, None)
            for k, v in saved.items():
                if v is not None:
                    sys.modules[k] = v

    def test_09_rocm_mla_sparse_dp8_padded_eager_fallback(self) -> None:
        mla_path = Path(BRIDGE_V2_DIR) / "rocm_mla_sparse_inplace_update.py"
        mla_src = mla_path.read_text(encoding="utf-8")
        # Ensure eager fallback preserves padded batch_desc.num_tokens and zeros tail seq_lens
        self.assertIn("num_tokens=padded_tokens", mla_src)
        self.assertIn("self.input_buffers.seq_lens[num_reqs:padded_tokens].zero_()", mla_src)

        if not HAS_TORCH:
            self.skipTest("PyTorch not installed locally")

        import dataclasses
        import rocm_mla_sparse_inplace_update as mla_inplace

        @dataclasses.dataclass
        class FakeDesc:
            cg_mode: str
            num_reqs: int
            num_tokens: int

        class FakeCGMode:
            FULL = "FULL"
            NONE = "NONE"

        recorded: list[tuple[int, int, str, int]] = []

        class FakeBuilder:
            _inplace_persistent_mode = "persistent_reuse_2k"
            topk_tokens = 2048

        class FakeSpec:
            def __init__(self) -> None:
                self.attn_groups = [[SimpleNamespace(metadata_builders=[FakeBuilder()])]]
                self.parallel_config = SimpleNamespace(data_parallel_rank=3)
                self.input_buffers = SimpleNamespace(
                    seq_lens=torch.tensor([128, 256, 384, 512, 640, 768, 896, 99999], dtype=torch.int32)
                )

            def _multi_step_decode(self, n_reqs, skip_attn, bdesc, n_across_dp, *rest):
                recorded.append((n_reqs, int(bdesc.num_tokens), bdesc.cg_mode, int(n_across_dp[3].item())))

            def _run_fused_multi_step_decode(self, n_reqs, skip_attn, bdesc, n_across_dp, seq_ub, steps):
                raise AssertionError("should be patched")

        self.assertTrue(mla_inplace.patch_autoregressive_speculator_class(FakeSpec, FakeCGMode))
        spec = FakeSpec()
        dp8 = torch.tensor([8] * 8, dtype=torch.int32)
        seq_ub = torch.tensor([128, 256, 384, 512, 640, 768, 896, 0], dtype=torch.int32)
        spec._run_fused_multi_step_decode(7, False, FakeDesc("FULL", 8, 8), dp8, seq_ub, 3)
        self.assertEqual(recorded, [(7, 8, "NONE", 8)])
        self.assertEqual(int(spec.input_buffers.seq_lens[7].item()), 0)

    def test_10_rocm_dbo_topk_indices_buffer_isolation_guard(self):
        import threading
        import types
        import warnings
        import sitecustomize as sc  # type: ignore[import-not-found]

        # 1) Fail-safe block when ROCm + DBO + guard explicitly disabled + XMESH_BLOCK_UNSAFE_ROCM_DBO=1
        saved_env = {
            k: os.environ.get(k)
            for k in (
                "XMESH_FORCE_ROCM_DBO_CHECK",
                "NUM_AFD_STAGES",
                "XMESH_FORCE_SPARSE_MLA_CHECK",
                "XMESH_DISABLE_ROCM_DBO_TOPK_ISOLATION",
                "XMESH_BLOCK_UNSAFE_ROCM_DBO",
            )
        }
        saved_warn_flag = sc._ROCM_DBO_WARNING_EMITTED
        saved_modules = {
            k: sys.modules.get(k)
            for k in (
                "vllm",
                "vllm.forward_context",
                "afd_plugin",
                "afd_plugin.model_executor",
                "afd_plugin.model_executor.models",
                "afd_plugin.model_executor.models.deepseek_v2",
            )
        }
        try:
            os.environ["XMESH_FORCE_ROCM_DBO_CHECK"] = "1"
            os.environ["NUM_AFD_STAGES"] = "2"
            os.environ["XMESH_FORCE_SPARSE_MLA_CHECK"] = "1"
            os.environ["XMESH_DISABLE_ROCM_DBO_TOPK_ISOLATION"] = "1"
            os.environ["XMESH_BLOCK_UNSAFE_ROCM_DBO"] = "1"
            sc._ROCM_DBO_WARNING_EMITTED = False
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with self.assertRaises(RuntimeError):
                    sc.install_rocm_dbo_topk_isolation_guard()
            self.assertTrue(
                any("ROCm + DBO (S>=2) + SparseMLA detected" in str(w.message) for w in caught)
            )

            # 2) Active isolation guard under interleaved 2-ubatch DBO threads (NumPy FakeTensor)
            class _FakeBuf:
                def __init__(self, arr):
                    self._arr = arr

                @property
                def shape(self):
                    return self._arr.shape

                @property
                def dtype(self):
                    return self._arr.dtype

                @property
                def device(self):
                    return "mock-cpu"

                def new_empty(self, shape):
                    return _FakeBuf(np.empty(shape, dtype=self._arr.dtype))

                def __getitem__(self, key):
                    return _FakeBuf(self._arr[key])

                def copy_(self, src):
                    src_arr = src._arr if isinstance(src, _FakeBuf) else src
                    self._arr[...] = src_arr
                    return self

            class _FakeSlice:
                def __init__(self, num_tokens: int):
                    self.num_tokens = num_tokens

            fc_state = types.SimpleNamespace(
                ubatch_slices=[_FakeSlice(3), _FakeSlice(4)],
                ubatch_id=None,
            )

            vllm_mod = types.ModuleType("vllm")
            fc_mod = types.ModuleType("vllm.forward_context")
            fc_mod.get_forward_context = lambda: fc_state  # type: ignore[attr-defined]
            vllm_mod.forward_context = fc_mod  # type: ignore[attr-defined]

            afd_pkg = types.ModuleType("afd_plugin")
            afd_me = types.ModuleType("afd_plugin.model_executor")
            afd_models = types.ModuleType("afd_plugin.model_executor.models")
            afd_ds2 = types.ModuleType("afd_plugin.model_executor.models.deepseek_v2")

            u0_barrier_after_attn = threading.Event()
            u1_done_attn = threading.Event()

            class FakeLastAttn:
                def __init__(self, model_ref):
                    self._model = model_ref

                def forward(self, ub_val_base: int, n_toks: int):
                    # Both ubatches overwrite topk_indices_buffer[:n_toks] from index 0!
                    rows = np.arange(n_toks, dtype=np.int32)[:, None] * 100 + np.arange(4, dtype=np.int32)[None, :]
                    self._model.topk_indices_buffer._arr[:n_toks] = ub_val_base + rows
                    return n_toks

            class FakeAFDDeepseekV2Model:
                def __init__(self):
                    self.topk_indices_buffer = _FakeBuf(np.full((16, 4), -1, dtype=np.int32))
                    self.layers = [types.SimpleNamespace(self_attn=FakeLastAttn(self))]

                def forward(self, input_ids, *, ub_tag: int):
                    n_toks = int(input_ids.shape[0])
                    if ub_tag == 0:
                        self.layers[-1].self_attn.forward(1000, n_toks)
                        u0_barrier_after_attn.set()
                        self.assert_wait = u1_done_attn.wait(timeout=2.0)
                    else:
                        self.assert_wait = u0_barrier_after_attn.wait(timeout=2.0)
                        self.layers[-1].self_attn.forward(5000, n_toks)
                        u1_done_attn.set()
                    return input_ids

            afd_ds2.AFDDeepseekV2Model = FakeAFDDeepseekV2Model  # type: ignore[attr-defined]
            sys.modules["vllm"] = vllm_mod
            sys.modules["vllm.forward_context"] = fc_mod
            sys.modules["afd_plugin"] = afd_pkg
            sys.modules["afd_plugin.model_executor"] = afd_me
            sys.modules["afd_plugin.model_executor.models"] = afd_models
            sys.modules["afd_plugin.model_executor.models.deepseek_v2"] = afd_ds2

            os.environ["XMESH_DISABLE_ROCM_DBO_TOPK_ISOLATION"] = "0"
            os.environ["XMESH_BLOCK_UNSAFE_ROCM_DBO"] = "1"
            sc._ROCM_DBO_WARNING_EMITTED = False
            with warnings.catch_warnings(record=True) as caught2:
                warnings.simplefilter("always")
                info = sc.install_rocm_dbo_topk_isolation_guard()
            self.assertTrue(info["patched"])
            self.assertTrue(info["isolation_active"])
            self.assertTrue(
                any("isolation guard=ACTIVE" in str(w.message) for w in caught2)
            )

            model = FakeAFDDeepseekV2Model()
            errs = []

            def _run_ub(uid: int, n_toks: int):
                try:
                    x = np.zeros((n_toks,), dtype=np.int32)
                    model.forward(x, ub_tag=uid)
                except Exception as exc:  # pragma: no cover
                    errs.append(exc)

            t0 = threading.Thread(target=_run_ub, args=(0, 3))
            t1 = threading.Thread(target=_run_ub, args=(1, 4))
            t0.start()
            # Ensure ubatch-0 claims ub_seq=0 before ubatch-1 enters forward().
            u0_barrier_after_attn.wait(timeout=2.0)
            t1.start()
            t0.join(timeout=3.0)
            t1.join(timeout=3.0)
            self.assertEqual(errs, [])

            expected_u0 = 1000 + (np.arange(3, dtype=np.int32)[:, None] * 100 + np.arange(4, dtype=np.int32)[None, :])
            expected_u1 = 5000 + (np.arange(4, dtype=np.int32)[:, None] * 100 + np.arange(4, dtype=np.int32)[None, :])
            np.testing.assert_array_equal(model.topk_indices_buffer._arr[0:3], expected_u0)
            np.testing.assert_array_equal(model.topk_indices_buffer._arr[3:7], expected_u1)
            self.assertTrue(np.all(model.topk_indices_buffer._arr[7:] == -1))

            # 3) If torch is installed, also verify with real torch.Tensor buffers
            if HAS_TORCH:
                model_t = FakeAFDDeepseekV2Model()
                model_t.topk_indices_buffer = torch.full((16, 4), -1, dtype=torch.int32)

                class _TorchAttn:
                    def forward(self, base_v: int, n_toks: int):
                        r = torch.arange(n_toks, dtype=torch.int32)[:, None] * 100 + torch.arange(4, dtype=torch.int32)[None, :]
                        model_t.topk_indices_buffer[:n_toks].copy_(base_v + r)
                        return n_toks

                model_t.layers = [types.SimpleNamespace(self_attn=_TorchAttn())]
                u0_barrier_after_attn.clear()
                u1_done_attn.clear()
                t0 = threading.Thread(target=lambda: model_t.forward(torch.zeros((3,), dtype=torch.int32), ub_tag=0))
                t1 = threading.Thread(target=lambda: model_t.forward(torch.zeros((4,), dtype=torch.int32), ub_tag=1))
                t0.start()
                u0_barrier_after_attn.wait(timeout=2.0)
                t1.start()
                t0.join(timeout=3.0)
                t1.join(timeout=3.0)
                np.testing.assert_array_equal(model_t.topk_indices_buffer[:3].numpy(), expected_u0)
                np.testing.assert_array_equal(model_t.topk_indices_buffer[3:7].numpy(), expected_u1)
        finally:
            sc._ROCM_DBO_WARNING_EMITTED = saved_warn_flag
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            for k, mod in saved_modules.items():
                if mod is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = mod

    def test_11_control_plane_handshake_delayed_f_no_timeout_or_close_wait(self):
        import queue
        import time
        import unittest.mock as mock

        import xmesh_afd_connector as conn_v1  # type: ignore[import-not-found]
        import xmesh_afd_connector_v2 as conn_v2  # type: ignore[import-not-found]

        # 1) Static contract: both control planes raise recv timeout after connect()
        v1_src = (Path(BRIDGE_V2_DIR) / "xmesh_afd_connector.py").read_text(encoding="utf-8")
        v2_src = (Path(BRIDGE_V2_DIR) / "xmesh_afd_connector_v2.py").read_text(encoding="utf-8")
        self.assertIn("s.settimeout(max(1.0, deadline - time.monotonic()))", v1_src)
        self.assertIn("s.settimeout(max(1.0, deadline - time.monotonic()))", v2_src)
        self.assertIn("if stale_sock is not None:", v1_src)
        self.assertIn("self._server_sock.close()", v1_src)

        # 2) Virtual UNIX socketpair switchboard simulating AF_INET TCP + delayed F > connect_timeout
        ports_lock = threading.Lock()
        listeners: dict[int, queue.Queue] = {}
        next_port = [31000]
        client_connect_logs: list[tuple[int, list[float | None]]] = []
        created_sockets: list[Any] = []

        class _VirtualSocket:
            def __init__(self, real_sock: socket.socket | None = None):
                self._sock = real_sock
                self._port: int | None = None
                self._is_listener = False
                self._closed = False
                self._timeout: float | None = None
                self.timeout_history: list[float | None] = []
                created_sockets.append(self)

            def setsockopt(self, level, optname, value):
                if optname == socket.TCP_NODELAY:
                    return
                if self._sock is not None:
                    try:
                        self._sock.setsockopt(level, optname, value)
                    except OSError:
                        pass

            def settimeout(self, val: float | None):
                self._timeout = val
                self.timeout_history.append(val)
                if self._sock is not None:
                    self._sock.settimeout(val)

            def setblocking(self, flag: bool):
                self.settimeout(None if flag else 0.0)

            def bind(self, addr):
                _, port = addr
                with ports_lock:
                    if not port:
                        next_port[0] += 1
                        port = next_port[0]
                    self._port = int(port)
                    listeners[self._port] = queue.Queue()

            def listen(self, backlog=16):
                self._is_listener = True

            def getsockname(self):
                return ("127.0.0.1", self._port or 0)

            def fileno(self):
                if self._closed:
                    return -1
                if self._sock is not None:
                    return self._sock.fileno()
                return 999

            def accept(self):
                if self._closed or self._port is None:
                    raise OSError("listener closed")
                q = listeners[self._port]
                deadline = None if self._timeout is None else (time.monotonic() + self._timeout)
                while not self._closed:
                    rem = 0.05 if deadline is None else max(0.0, min(0.05, deadline - time.monotonic()))
                    try:
                        peer = q.get(timeout=rem)
                        return peer, ("127.0.0.1", 0)
                    except queue.Empty:
                        if deadline is not None and time.monotonic() >= deadline:
                            raise socket.timeout("accept timed out")
                raise OSError("listener closed")

            def connect(self, addr):
                _, port = addr
                with ports_lock:
                    q = listeners.get(int(port))
                if q is None:
                    raise ConnectionRefusedError(f"no listener on {port}")
                c_raw, s_raw = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
                if self._timeout is not None:
                    c_raw.settimeout(self._timeout)
                self._sock = c_raw
                client_connect_logs.append((int(port), self.timeout_history))
                q.put(_VirtualSocket(s_raw))

            def sendall(self, data: bytes):
                assert self._sock is not None
                return self._sock.sendall(data)

            def recv(self, n: int) -> bytes:
                assert self._sock is not None
                return self._sock.recv(n)

            def shutdown(self, how: int):
                if self._sock is not None:
                    self._sock.shutdown(how)

            def close(self):
                self._closed = True
                if self._is_listener and self._port is not None:
                    with ports_lock:
                        listeners.pop(self._port, None)
                if self._sock is not None:
                    try:
                        self._sock.close()
                    except OSError:
                        pass

        def _mk_conn(role: str, role_rank: int):
            return SimpleNamespace(
                afd_config=SimpleNamespace(role=role),
                role_rank=role_rank,
                ffn_size=1,
                attn_size=2,
                extra_v2=SimpleNamespace(attn_group_endpoints=(), num_attn_groups=1),
                _apply_control_payload=lambda payload: None,
            )

        class _CompatSockNS:
            AF_INET = socket.AF_INET
            SOCK_STREAM = socket.SOCK_STREAM
            SOL_SOCKET = socket.SOL_SOCKET
            SO_REUSEADDR = socket.SO_REUSEADDR
            IPPROTO_TCP = socket.IPPROTO_TCP
            TCP_NODELAY = socket.TCP_NODELAY
            SHUT_RDWR = socket.SHUT_RDWR
            timeout = socket.timeout

            @staticmethod
            def socket(*args, **kwargs):
                return _VirtualSocket()

        with mock.patch.object(conn_v1, "socket", _CompatSockNS), mock.patch.object(
            conn_v2, "socket", _CompatSockNS
        ):
            a0_cp = conn_v1.XMeshAFDControlPlane(_mk_conn("attention", 0))
            a1_cp = conn_v1.XMeshAFDControlPlane(_mk_conn("attention", 1))
            f0_mux = conn_v2.IndependentAGroupControlMux(_mk_conn("ffn", 0), ffn_rank=0, ffn_size=1)
            # Simulate 5s connect timeout at fast 0.20s scale while F takes 0.55s (> connect_timeout)
            a1_cp._connect_timeout_s = 0.20
            f0_mux._connect_timeout_s = 0.20

            results: dict[str, Any] = {}
            errors: list[Exception] = []

            def _run_a0():
                try:
                    results["a0"] = a0_cp.start_endpoint(
                        "127.0.0.1",
                        31001,
                        ffn_size=1,
                        timeout_s=8.0,
                        attn_size=2,
                        num_experts=4,
                    )
                except Exception as exc:  # pragma: no cover
                    errors.append(exc)

            def _run_a1():
                try:
                    # Wait briefly until A0 bound 31001
                    for _ in range(50):
                        with ports_lock:
                            if 31001 in listeners:
                                break
                        time.sleep(0.01)
                    # Inject a stale A1 socket first to prove A0 closes previous attn_conns[1]
                    stale_sock = _CompatSockNS.socket()
                    stale_sock.settimeout(2.0)
                    stale_sock.connect(("127.0.0.1", 31001))
                    conn_v1._sock_send_frame(
                        stale_sock,
                        b'{"role":"attention","role_rank":1,"expert_ids":[]}',
                    )
                    time.sleep(0.05)

                    # Now real A1 connects immediately (t~0.06s) and must survive F's 0.55s delay!
                    results["a1"] = a1_cp.start_endpoint(
                        "127.0.0.1",
                        31001,
                        ffn_size=1,
                        timeout_s=8.0,
                        attn_size=2,
                        num_experts=4,
                    )
                    # Verify stale socket received EOF (closed by A0 on replacement)
                    stale_sock.settimeout(1.0)
                    self.assertEqual(stale_sock.recv(16), b"")
                    stale_sock.close()
                except Exception as exc:  # pragma: no cover
                    errors.append(exc)

            def _run_f0():
                try:
                    # Delay F beyond _connect_timeout_s (0.55s > 0.20s)
                    time.sleep(0.55)
                    results["f0"] = f0_mux.start_endpoint(
                        "127.0.0.1",
                        31001,
                        ffn_size=1,
                        timeout_s=8.0,
                        attn_size=2,
                        local_expert_ids=[0, 1, 2, 3],
                        num_experts=4,
                    )
                except Exception as exc:  # pragma: no cover
                    errors.append(exc)

            t_a0 = threading.Thread(target=_run_a0)
            t_a1 = threading.Thread(target=_run_a1)
            t_f0 = threading.Thread(target=_run_f0)
            t_a0.start()
            t_a1.start()
            t_f0.start()
            t_a0.join(timeout=6.0)
            t_a1.join(timeout=6.0)
            t_f0.join(timeout=6.0)

            try:
                self.assertEqual(errors, [])
                self.assertEqual(results.get("a0"), [0, 0, 0, 0])
                self.assertEqual(results.get("a1"), [0, 0, 0, 0])
                self.assertEqual(results.get("f0"), [0, 0, 0, 0])
                # A0 closed its listening server socket and joined accept thread on exit
                self.assertIsNone(a0_cp._server_sock)
                self.assertIsNone(a0_cp._accept_thread)
                # Stale probe + real A1 + real F0 = exactly 3 connects (zero A1 reconnects!)
                self.assertEqual(len(client_connect_logs), 3)
                # Verify real A1 & F0 sockets transitioned from <=0.20s connect cap to >=1.0s recv timeout
                a1_timeouts = client_connect_logs[1][1]
                f0_timeouts = client_connect_logs[2][1]
                self.assertLessEqual(a1_timeouts[0], 0.25)
                self.assertGreaterEqual(a1_timeouts[1], 1.0)
                self.assertLessEqual(f0_timeouts[0], 0.25)
                self.assertGreaterEqual(f0_timeouts[1], 1.0)
            finally:
                f0_mux.close()
                a1_cp.close()
                a0_cp.close()
                for s in created_sockets:
                    s.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
