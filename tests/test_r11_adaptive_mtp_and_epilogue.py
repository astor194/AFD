#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit & Gate 0 Tests for Round 11 (A-side Epilogue/Combine Fusion + Adaptive MTP + Hardened pd_proxy + Scripts)."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import py_compile
import subprocess
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np

try:
    import aiohttp

    HAS_AIOHTTP = True
except ImportError:  # pragma: no cover
    aiohttp = None  # type: ignore[assignment]
    HAS_AIOHTTP = False

try:
    import torch

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

E2E_ROOT = Path(__file__).resolve().parent.parent
BRIDGE_V2_DIR = E2E_ROOT / "bridge"
KERNELS_DIR = E2E_ROOT / "kernels"
SCRIPTS_DIR = E2E_ROOT / "bridge" / "e2e"
for _p in (str(BRIDGE_V2_DIR), str(KERNELS_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import adaptive_mtp_controller as amtp  # noqa: E402
import pd_proxy  # noqa: E402
import xmesh_graph_kernels as xgk  # noqa: E402

_sc_spec = importlib.util.spec_from_file_location(
    "xmesh_sitecustomize_r11", str(BRIDGE_V2_DIR / "sitecustomize.py")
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


def _make_dispatch_ring_from_tokens(
    x_f32: np.ndarray,
    topk_ids: np.ndarray,
    topk_w: np.ndarray,
    e2f: np.ndarray,
    *,
    num_a: int,
    num_f: int,
    wire_dtype: int,
    slot_bytes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack tokens round-robin across A peers into F's recv_ring[2, 1, A, slot_bytes]."""
    U, H = x_f32.shape
    K = topk_ids.shape[1]
    stride = xgk.get_wire_token_stride(wire_dtype, H, 1 + 2 * K)
    recv_ring = np.zeros((2, 1, num_a, slot_bytes), dtype=np.uint8)
    pt = np.zeros((num_a,), dtype=np.int32)
    for u in range(U):
        a = u % num_a
        pos = int(pt[a])
        pt[a] += 1
        off = pos * stride
        if wire_dtype == xgk.XMESH_WIRE_BF16:
            act = xgk._np_f32_to_bf16_u16(x_f32[u]).view(np.uint8)
        else:
            q, sc = xgk.quantize_fp8_e4m3fn_blk128(x_f32[u])
            act = np.concatenate([q.reshape(-1), sc.view(np.uint8).reshape(-1)])
        recv_ring[0, 0, a, off : off + len(act)] = act
        meta = np.concatenate(
            [
                np.array([u], dtype=np.int32),
                topk_ids[u].astype(np.int32),
                topk_w[u].astype(np.float32).view(np.int32),
            ]
        ).view(np.uint8)
        recv_ring[0, 0, a, off + len(act) : off + stride] = meta
    return recv_ring, pt


class TestR11AdaptiveMTPAndEpilogue(unittest.TestCase):
    def test_01_r11_compile_and_scripts_invariants(self) -> None:
        for p in (
            KERNELS_DIR / "xmesh_graph_kernels.py",
            BRIDGE_V2_DIR / "adaptive_mtp_controller.py",
            BRIDGE_V2_DIR / "sitecustomize.py",
            SCRIPTS_DIR / "pd_proxy.py",
            Path(__file__).resolve(),
        ):
            py_compile.compile(str(p), doraise=True)

        for sh_name in ("start_a_vllm.sh", "start_f_vllm.sh", "run_r11_e2e.sh"):
            sh_path = SCRIPTS_DIR / sh_name
            self.assertTrue(sh_path.exists(), f"missing {sh_path}")
            res = subprocess.run(["bash", "-n", str(sh_path)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, msg=f"{sh_path}: {res.stderr}")

        start_a = (SCRIPTS_DIR / "start_a_vllm.sh").read_text(encoding="utf-8")
        start_f = (SCRIPTS_DIR / "start_f_vllm.sh").read_text(encoding="utf-8")
        run_r11 = (SCRIPTS_DIR / "run_r11_e2e.sh").read_text(encoding="utf-8")

        for tok in (
            "pcie_numa_2rail",
            "ENABLE_ADAPTIVE_MTP",
            "ADAPTIVE_MTP_THRESHOLDS",
            "ADAPTIVE_MTP_CONF_THRESHOLD",
            "ENABLE_ASYNC_SCHEDULING",
            "--async-scheduling",
            "ENABLE_LOOKAHEAD_T1",
            "MTP_TOKENS",
        ):
            self.assertIn(tok, start_a, msg=f"start_a_vllm.sh missing {tok}")

        for tok in (
            "pcie_numa_2rail",
            "XMESH_F_EP_TIGHT_M_CAP",
            "XMESH_F_EP_SKEW_FACTOR",
            "ENABLE_LOOKAHEAD_T1",
            "ep_tight_m_cap",
            "ep_skew_factor",
        ):
            self.assertIn(tok, start_f, msg=f"start_f_vllm.sh missing {tok}")

        for tok in (
            "c30-p0)",
            "c30-a0)",
            "c30-a1)",
            "c30-f)",
            "c30-proxy)",
            "c30a-p0)",
            "c30b-mtp2-a0)",
            "c30b-mtp1-a0)",
            "c30c-a0)",
            "131072",
            "ENABLE_P0_DFKV",
            "ENABLE_DFKV",
            "DfkvStoreConnector",
        ):
            self.assertIn(tok, run_r11, msg=f"run_r11_e2e.sh missing {tok}")

    def test_02_ep_tight_m_max_overflow_guard_numpy_and_torch(self) -> None:
        rng = np.random.default_rng(11)
        A, E, E_local, K, H = 4, 16, 2, 4, 256
        g2l = np.array([0, 1] + [-1] * (E - 2), dtype=np.int32)
        e2f = np.zeros((E,), dtype=np.int32)

        # Case A: No overflow (U=8, all route to local experts 0 & 1 -> 16 rows <= M_max=16)
        U = 8
        x_a = rng.normal(0.0, 1.0, (U, H)).astype(np.float32)
        ids_a = np.tile(np.array([[0, 1, 2, 3]], dtype=np.int32), (U, 1))
        w_a = np.tile(np.array([[0.4, 0.3, 0.2, 0.1]], dtype=np.float32), (U, 1))
        stride = xgk.get_wire_token_stride(xgk.XMESH_WIRE_FP8_BLK128, H, 1 + 2 * K)
        recv_ring, pt = _make_dispatch_ring_from_tokens(
            x_a, ids_a, w_a, e2f, num_a=A, num_f=1, wire_dtype=xgk.XMESH_WIRE_FP8_BLK128, slot_bytes=stride * 8
        )
        ov_zero = np.full((1,), 99, dtype=np.int32)
        res_ok = xgk.xmesh_f_unpack_permute(
            recv_ring,
            pt,
            g2l,
            mb_id=0,
            hidden_size=H,
            top_k=K,
            num_local_experts=E_local,
            max_expanded_rows=16,
            wire_dtype=xgk.XMESH_WIRE_FP8_BLK128,
            max_unique_tokens=U,
            out_overflow_count=ov_zero,
        )
        self.assertEqual(int(ov_zero[0]), 0)
        self.assertEqual(int((res_ok["row_expert_slot"] >= 0).sum()), 16)

        # Case B: Skewed overflow (16 local expanded rows packed into tight M_max=10 -> overflow == 6)
        ov_hit = np.zeros((1,), dtype=np.int32)
        res_ov = xgk.xmesh_f_unpack_permute(
            recv_ring,
            pt,
            g2l,
            mb_id=0,
            hidden_size=H,
            top_k=K,
            num_local_experts=E_local,
            max_expanded_rows=10,
            wire_dtype=xgk.XMESH_WIRE_FP8_BLK128,
            max_unique_tokens=U,
            out_overflow_count=ov_hit,
        )
        self.assertEqual(int(ov_hit[0]), 6)
        self.assertEqual(res_ov["x_padded"].shape, (10, H))
        self.assertEqual(int((res_ov["row_expert_slot"] >= 0).sum()), 10)
        # Backward-compat with out_overflow_count=None
        res_none = xgk.xmesh_f_unpack_permute(
            recv_ring,
            pt,
            g2l,
            mb_id=0,
            hidden_size=H,
            top_k=K,
            num_local_experts=E_local,
            max_expanded_rows=10,
            wire_dtype=xgk.XMESH_WIRE_FP8_BLK128,
            max_unique_tokens=U,
        )
        self.assertIsNone(res_none["overflow_count"])

        if HAS_TORCH:
            devices = [torch.device("cpu")]
            if torch.cuda.is_available():
                devices.append(torch.device("cuda:0"))
            for dev in devices:
                recv_t = torch.from_numpy(recv_ring).to(dev)
                pt_t = torch.from_numpy(pt).to(dev)
                g2l_t = torch.from_numpy(g2l).to(dev)
                ov_t_ok = torch.full((1,), 77, dtype=torch.int32, device=dev)
                t_ok = xgk.xmesh_f_unpack_permute(
                    recv_t,
                    pt_t,
                    g2l_t,
                    mb_id=0,
                    hidden_size=H,
                    top_k=K,
                    num_local_experts=E_local,
                    max_expanded_rows=16,
                    wire_dtype=xgk.XMESH_WIRE_FP8_BLK128,
                    max_unique_tokens=U,
                    out_overflow_count=ov_t_ok,
                )
                self.assertEqual(int(ov_t_ok.item()), 0)
                self.assertEqual(int((t_ok["row_expert_slot"] >= 0).sum().item()), 16)

                ov_t_hit = torch.zeros((1,), dtype=torch.int32, device=dev)
                t_ov = xgk.xmesh_f_unpack_permute(
                    recv_t,
                    pt_t,
                    g2l_t,
                    mb_id=0,
                    hidden_size=H,
                    top_k=K,
                    num_local_experts=E_local,
                    max_expanded_rows=10,
                    wire_dtype=xgk.XMESH_WIRE_FP8_BLK128,
                    max_unique_tokens=U,
                    out_overflow_count=ov_t_hit,
                )
                self.assertEqual(int(ov_t_hit.item()), 6)
                self.assertEqual(tuple(t_ov["x_padded"].shape), (10, H))
                self.assertEqual(int((t_ov["row_expert_slot"] >= 0).sum().item()), 10)

    def test_03_a_fused_epilogue_pack_dispatch_gate0(self) -> None:
        rng = np.random.default_rng(2027)
        B, H, K, E, F_ranks = 12, 512, 4, 16, 4
        e2f = np.array([i // 4 for i in range(E)], dtype=np.int32)
        hidden_f32 = (rng.normal(0.0, 0.8, (B, H))).astype(np.float32)
        res_f32 = (rng.normal(0.0, 0.5, (B, H))).astype(np.float32)
        sh_f32 = (rng.normal(0.0, 0.3, (B, H))).astype(np.float32)
        hidden_bf16 = xgk._np_f32_to_bf16_u16(hidden_f32)
        res_bf16 = xgk._np_f32_to_bf16_u16(res_f32)
        sh_bf16 = xgk._np_f32_to_bf16_u16(sh_f32)
        ids = np.stack([rng.permutation(E)[:K] for _ in range(B)]).astype(np.int32)
        ws = rng.random((B, K), dtype=np.float32)
        ws /= ws.sum(axis=-1, keepdims=True)

        expected_f32 = (
            xgk._np_bf16_u16_to_f32(hidden_bf16)
            + 0.75 * xgk._np_bf16_u16_to_f32(res_bf16)
            + 0.5 * xgk._np_bf16_u16_to_f32(sh_bf16)
        )

        for wire_dtype in (xgk.XMESH_WIRE_BF16, xgk.XMESH_WIRE_FP8_BLK128):
            stride = xgk.get_wire_token_stride(wire_dtype, H, 1 + 2 * K)
            slot_bytes = stride * B
            send_fused = np.zeros((1, F_ranks, slot_bytes), dtype=np.uint8)
            send_ref = np.zeros((1, F_ranks, slot_bytes), dtype=np.uint8)
            out_h = np.zeros((B, H), dtype=np.uint16)

            pt_f, pnb_f, t2p_f = xgk.xmesh_a_fused_epilogue_pack_dispatch(
                hidden_bf16,
                ids,
                ws,
                e2f,
                send_fused,
                residual=res_bf16,
                shared_output=sh_bf16,
                out_hidden=out_h,
                residual_scale=0.75,
                shared_scale=0.5,
                mb_id=0,
                wire_dtype=wire_dtype,
            )
            pt_r, pnb_r, t2p_r = xgk.xmesh_a_pack_dispatch(
                xgk._np_f32_to_bf16_u16(expected_f32) if wire_dtype == xgk.XMESH_WIRE_BF16 else expected_f32,
                ids,
                ws,
                e2f,
                send_ref,
                mb_id=0,
                wire_dtype=wire_dtype,
            )
            self.assertTrue(np.array_equal(pt_f, pt_r))
            self.assertTrue(np.array_equal(pnb_f, pnb_r))
            self.assertTrue(np.array_equal(t2p_f, t2p_r))
            self.assertTrue(np.array_equal(send_fused, send_ref))
            self.assertTrue(np.array_equal(out_h, xgk._np_f32_to_bf16_u16(expected_f32)))

            # Verify decoded wire payload Gate 0 accuracy against expected_f32
            act_b = xgk.get_wire_act_bytes_per_token(wire_dtype, H)
            for t in range(B):
                for f in range(F_ranks):
                    pos = int(t2p_f[t, f])
                    if pos < 0:
                        continue
                    raw = send_fused[0, f, pos * stride : pos * stride + act_b]
                    if wire_dtype == xgk.XMESH_WIRE_BF16:
                        dec = xgk._np_bf16_u16_to_f32(raw.view(np.uint16))
                        ref_bf16 = xgk._np_bf16_u16_to_f32(xgk._np_f32_to_bf16_u16(expected_f32[t]))
                        self.assertEqual(float(np.max(np.abs(dec - ref_bf16))), 0.0)
                    else:
                        dec = xgk.dequantize_fp8_e4m3fn_blk128(raw[:H], raw[H:].view(np.float32))
                        raw_ref = send_ref[0, f, pos * stride : pos * stride + act_b]
                        dec_ref = xgk.dequantize_fp8_e4m3fn_blk128(raw_ref[:H], raw_ref[H:].view(np.float32))
                        self.assertGreaterEqual(_np_cos_sim(dec, dec_ref), 0.9999)
                        self.assertGreaterEqual(_np_cos_sim(dec, expected_f32[t]), 0.999)

        if HAS_TORCH:
            devices = [torch.device("cpu")]
            if torch.cuda.is_available():
                devices.append(torch.device("cuda:0"))
            for dev in devices:
                h_t = torch.from_numpy(hidden_f32).to(dev, dtype=torch.bfloat16)
                r_t = torch.from_numpy(res_f32).to(dev, dtype=torch.bfloat16)
                s_t = torch.from_numpy(sh_f32).to(dev, dtype=torch.bfloat16)
                ids_t = torch.from_numpy(ids).to(dev)
                w_t = torch.from_numpy(ws).to(dev)
                e2f_t = torch.from_numpy(e2f).to(dev)
                exp_t = h_t.float() + 0.75 * r_t.float() + 0.5 * s_t.float()

                for wire_dtype in (xgk.XMESH_WIRE_BF16, xgk.XMESH_WIRE_FP8_BLK128):
                    stride = xgk.get_wire_token_stride(wire_dtype, H, 1 + 2 * K)
                    slot_bytes = stride * B
                    send_fused_t = torch.zeros((1, F_ranks, slot_bytes), dtype=torch.uint8, device=dev)
                    send_ref_t = torch.zeros((1, F_ranks, slot_bytes), dtype=torch.uint8, device=dev)
                    out_ht = torch.zeros((B, H), dtype=torch.bfloat16, device=dev)
                    pt_ft, pnb_ft, t2p_ft = xgk.xmesh_a_fused_epilogue_pack_dispatch(
                        h_t,
                        ids_t,
                        w_t,
                        e2f_t,
                        send_fused_t,
                        residual=r_t,
                        shared_output=s_t,
                        out_hidden=out_ht,
                        residual_scale=0.75,
                        shared_scale=0.5,
                        mb_id=0,
                        wire_dtype=wire_dtype,
                    )
                    pt_rt, pnb_rt, t2p_rt = xgk.xmesh_a_pack_dispatch(
                        exp_t.to(torch.bfloat16) if wire_dtype == xgk.XMESH_WIRE_BF16 else exp_t,
                        ids_t,
                        w_t,
                        e2f_t,
                        send_ref_t,
                        mb_id=0,
                        wire_dtype=wire_dtype,
                        prefer_triton=False,
                    )
                    self.assertTrue(torch.equal(pt_ft, pt_rt))
                    self.assertTrue(torch.equal(pnb_ft, pnb_rt))
                    self.assertTrue(torch.equal(t2p_ft >= 0, t2p_rt >= 0))
                    self.assertEqual(float((out_ht - exp_t.to(torch.bfloat16)).abs().max().item()), 0.0)
                    act_b = xgk.get_wire_act_bytes_per_token(wire_dtype, H)
                    for f in range(F_ranks):
                        cnt = int(pt_ft[f].item())
                        assigned_pos = sorted(int(t2p_ft[t, f].item()) for t in range(B) if int(t2p_ft[t, f].item()) >= 0)
                        self.assertEqual(assigned_pos, list(range(cnt)))
                        for t in range(B):
                            pf = int(t2p_ft[t, f].item())
                            pr = int(t2p_rt[t, f].item())
                            if pf < 0:
                                continue
                            row_f = send_fused_t[0, f, pf * stride : (pf + 1) * stride]
                            row_r = send_ref_t[0, f, pr * stride : (pr + 1) * stride]
                            # Metadata bytes must match bit-for-bit regardless of atomic_add slot order
                            self.assertTrue(torch.equal(row_f[act_b:], row_r[act_b:]))
                            if wire_dtype == xgk.XMESH_WIRE_BF16:
                                self.assertTrue(torch.equal(row_f[:act_b], row_r[:act_b]))
                            else:
                                f_u8 = row_f[:act_b].unsqueeze(0)
                                r_u8 = row_r[:act_b].unsqueeze(0)
                                dec_f = xgk.dequantize_fp8_e4m3fn_blk128(f_u8[:, :H], f_u8[:, H:].contiguous().view(torch.float32))
                                dec_r = xgk.dequantize_fp8_e4m3fn_blk128(r_u8[:, :H], r_u8[:, H:].contiguous().view(torch.float32))
                                self.assertGreaterEqual(_torch_cos_sim(dec_f, dec_r), 0.9999)

    def test_04_a_combine_scatter_add_fused_zero_and_residual_gate0(self) -> None:
        rng = np.random.default_rng(2028)
        B, H, F_ranks = 10, 512, 4
        # Build 4 F-peers' combine contributions
        peer_vecs = [rng.normal(0.0, 0.5, (B, H)).astype(np.float32) for _ in range(F_ranks)]
        res_f32 = rng.normal(0.0, 0.4, (B, H)).astype(np.float32)
        t2p = np.zeros((B, F_ranks), dtype=np.int32)
        pt = np.zeros((F_ranks,), dtype=np.int32)
        for t in range(B):
            for f in range(F_ranks):
                if (t + f) % 3 == 0:
                    t2p[t, f] = -1
                else:
                    t2p[t, f] = pt[f]
                    pt[f] += 1

        ref_sum_f32 = np.zeros((B, H), dtype=np.float32)
        for t in range(B):
            for f in range(F_ranks):
                if t2p[t, f] >= 0:
                    ref_sum_f32[t] += xgk._np_bf16_u16_to_f32(xgk._np_f32_to_bf16_u16(peer_vecs[f][t]))

        for wire_dtype in (xgk.XMESH_WIRE_BF16, xgk.XMESH_WIRE_FP8_BLK128):
            stride = xgk.get_wire_token_stride(wire_dtype, H, 0)
            recv_ring = np.zeros((2, 1, F_ranks, stride * B), dtype=np.uint8)
            for t in range(B):
                for f in range(F_ranks):
                    pos = int(t2p[t, f])
                    if pos < 0:
                        continue
                    if wire_dtype == xgk.XMESH_WIRE_BF16:
                        act = xgk._np_f32_to_bf16_u16(peer_vecs[f][t]).view(np.uint8)
                    else:
                        q, sc = xgk.quantize_fp8_e4m3fn_blk128(peer_vecs[f][t])
                        act = np.concatenate([q.reshape(-1), sc.view(np.uint8).reshape(-1)])
                    recv_ring[1, 0, f, pos * stride : (pos + 1) * stride] = act

            # 1) Fused zero_init=True on dirty/NaN out_residual (no prior zero_())
            dirty_out = np.full((B, H), np.nan, dtype=np.float32)
            xgk.xmesh_a_combine_scatter_add(
                recv_ring, pt, t2p, dirty_out, mb_id=0, wire_dtype=wire_dtype, zero_init=True
            )
            self.assertFalse(np.isnan(dirty_out).any())
            ref_zero = np.zeros((B, H), dtype=np.float32)
            xgk.xmesh_a_combine_scatter_add(
                recv_ring, pt, t2p, ref_zero, mb_id=0, wire_dtype=wire_dtype, zero_init=False
            )
            if wire_dtype == xgk.XMESH_WIRE_BF16:
                self.assertEqual(float(np.max(np.abs(dirty_out - ref_sum_f32))), 0.0)
            else:
                self.assertGreaterEqual(_np_cos_sim(dirty_out, ref_zero), 0.9999)
                self.assertGreaterEqual(_np_cos_sim(dirty_out, ref_sum_f32), 0.999)

            # 2) Fused residual add into dirty out_residual without modifying residual
            dirty_out2 = np.full((B, H), np.nan, dtype=np.float32)
            res_copy = res_f32.copy()
            xgk.xmesh_a_combine_scatter_add(
                recv_ring,
                pt,
                t2p,
                dirty_out2,
                residual=res_copy,
                mb_id=0,
                wire_dtype=wire_dtype,
                zero_init=True,
            )
            self.assertTrue(np.array_equal(res_copy, res_f32))
            self.assertFalse(np.isnan(dirty_out2).any())
            expected_res_out = res_f32 + ref_sum_f32
            ref_res_unfused = res_f32.copy()
            xgk.xmesh_a_combine_scatter_add(
                recv_ring, pt, t2p, ref_res_unfused, mb_id=0, wire_dtype=wire_dtype, zero_init=False
            )
            if wire_dtype == xgk.XMESH_WIRE_BF16:
                self.assertLess(float(np.max(np.abs(dirty_out2 - expected_res_out))), 1e-6)
            else:
                self.assertGreaterEqual(_np_cos_sim(dirty_out2, ref_res_unfused), 0.9999)
                self.assertGreaterEqual(_np_cos_sim(dirty_out2, expected_res_out), 0.999)

            if HAS_TORCH:
                devices = [torch.device("cpu")]
                if torch.cuda.is_available():
                    devices.append(torch.device("cuda:0"))
                for dev in devices:
                    recv_t = torch.from_numpy(recv_ring).to(dev)
                    pt_t = torch.from_numpy(pt).to(dev)
                    t2p_t = torch.from_numpy(t2p).to(dev)
                    out_t = torch.full((B, H), float("nan"), dtype=torch.bfloat16, device=dev)
                    xgk.xmesh_a_combine_scatter_add(
                        recv_t, pt_t, t2p_t, out_t, mb_id=0, wire_dtype=wire_dtype, zero_init=True
                    )
                    self.assertFalse(torch.isnan(out_t).any().item())
                    ref_bf16 = torch.from_numpy(ref_sum_f32).to(dev, dtype=torch.bfloat16)
                    ref_t_zero = torch.zeros((B, H), dtype=torch.bfloat16, device=dev)
                    xgk.xmesh_a_combine_scatter_add(
                        recv_t, pt_t, t2p_t, ref_t_zero, mb_id=0, wire_dtype=wire_dtype, zero_init=False, prefer_triton=False
                    )
                    if wire_dtype == xgk.XMESH_WIRE_BF16:
                        self.assertEqual(float((out_t - ref_bf16).abs().max().item()), 0.0)
                    else:
                        self.assertGreaterEqual(_torch_cos_sim(out_t, ref_t_zero), 0.9999)
                        self.assertGreaterEqual(_torch_cos_sim(out_t, ref_bf16), 0.999)

                    res_t = torch.from_numpy(res_f32).to(dev, dtype=torch.bfloat16)
                    out_t2 = torch.full((B, H), float("nan"), dtype=torch.bfloat16, device=dev)
                    xgk.xmesh_a_combine_scatter_add(
                        recv_t,
                        pt_t,
                        t2p_t,
                        out_t2,
                        residual=res_t,
                        mb_id=0,
                        wire_dtype=wire_dtype,
                        zero_init=True,
                    )
                    self.assertFalse(torch.isnan(out_t2).any().item())
                    exp_res_bf16 = (res_t.float() + torch.from_numpy(ref_sum_f32).to(dev)).to(torch.bfloat16)
                    ref_t_res = res_t.clone()
                    xgk.xmesh_a_combine_scatter_add(
                        recv_t, pt_t, t2p_t, ref_t_res, mb_id=0, wire_dtype=wire_dtype, zero_init=False, prefer_triton=False
                    )
                    if wire_dtype == xgk.XMESH_WIRE_BF16:
                        self.assertEqual(float((out_t2 - ref_t_res).abs().max().item()), 0.0)
                        self.assertEqual(float((out_t2 - exp_res_bf16).abs().max().item()), 0.0)
                    else:
                        self.assertGreaterEqual(_torch_cos_sim(out_t2, ref_t_res), 0.9999)
                        self.assertGreaterEqual(_torch_cos_sim(out_t2, exp_res_bf16), 0.999)

    def test_05_adaptive_mtp_controller_and_sitecustomize_hook(self) -> None:
        ctrl = amtp.AdaptiveMTPController(
            amtp.AdaptiveMTPConfig(
                enabled=True,
                thresholds_spec="48:3,128:1,9999:0",
                conf_threshold=0.35,
            )
        )
        self.assertEqual(ctrl.choose_num_draft_steps(1, max_steps=3), 3)
        self.assertEqual(ctrl.choose_num_draft_steps(48, max_steps=3), 3)
        self.assertEqual(ctrl.choose_num_draft_steps(49, max_steps=3), 1)
        self.assertEqual(ctrl.choose_num_draft_steps(128, max_steps=3), 1)
        self.assertEqual(ctrl.choose_num_draft_steps(129, max_steps=3), 0)
        self.assertEqual(ctrl.choose_num_draft_steps(512, max_steps=3), 0)
        # Clamped by max_steps
        self.assertEqual(ctrl.choose_num_draft_steps(16, max_steps=1), 1)

        # Confidence early stopping (uniform low prob vs peaked high prob)
        low_logits = np.zeros((4, 64), dtype=np.float32)  # max_prob = 1/64 = 0.0156 < 0.35
        stop_low, p_low = ctrl.should_early_stop(low_logits, step_idx=0, planned_steps=3, num_reqs=4)
        self.assertTrue(stop_low)
        self.assertLess(p_low, 0.35)
        self.assertEqual(ctrl.early_stops_confidence, 1)
        self.assertEqual(ctrl.saved_spec_tokens_est, 8)  # 2 remaining * 4 reqs

        high_logits = np.full((4, 64), -10.0, dtype=np.float32)
        high_logits[:, 0] = 5.0  # max_prob ~= 1.0 >= 0.35
        stop_high, p_high = ctrl.should_early_stop(high_logits, step_idx=0, planned_steps=3, num_reqs=4)
        self.assertFalse(stop_high)
        self.assertGreater(p_high, 0.99)

        # Mock TargetDependentARSpeculator / MTPSpeculator (propose -> _run_fused -> _multi_step)
        ctrl.reset_stats()

        class FakeSpeculator:
            def __init__(self) -> None:
                self.calls: list[tuple[str, int, int]] = []
                self._last_draft_logits = high_logits

            def _multi_step_decode(
                self, num_reqs, skip_attn, batch_desc, num_tokens_across_dp, seq_lens_cpu_upper_bound, num_speculative_steps
            ):
                self.calls.append(("multi_step", num_reqs, num_speculative_steps))
                return num_speculative_steps

            def _run_fused_multi_step_decode(
                self, num_reqs, skip_attn, batch_desc, num_tokens_across_dp, seq_lens_cpu_upper_bound, num_speculative_steps
            ):
                self.calls.append(("fused", num_reqs, num_speculative_steps))
                return self._multi_step_decode(
                    num_reqs, skip_attn, batch_desc, num_tokens_across_dp, seq_lens_cpu_upper_bound, num_speculative_steps
                )

            def propose(self, input_batch, num_speculative_tokens=3):
                self.calls.append(("propose", input_batch.num_reqs, int(num_speculative_tokens)))
                if int(num_speculative_tokens) > 1:
                    self._run_fused_multi_step_decode(
                        input_batch.num_reqs, False, SimpleNamespace(cg_mode=None), None, None, int(num_speculative_tokens)
                    )
                return int(num_speculative_tokens)

        amtp.patch_speculator_class(FakeSpeculator, ctrl)
        spec = FakeSpeculator()

        # <= 48 -> 3 steps (MTP-4), high conf runs all 3 steps without double counting
        out32 = spec.propose(SimpleNamespace(num_reqs=32), num_speculative_tokens=3)
        self.assertEqual(out32, 3)
        # 49..128 -> 1 step (MTP-2)
        out80 = spec.propose(SimpleNamespace(num_reqs=80), num_speculative_tokens=3)
        self.assertEqual(out80, 1)
        # >128 -> 0 steps (MTP-1)
        out200 = spec.propose(SimpleNamespace(num_reqs=200), num_speculative_tokens=3)
        self.assertEqual(out200, 0)
        # Low confidence triggers early stop after 1 step inside _multi_step_decode
        spec._last_draft_logits = low_logits
        out_low = spec.propose(SimpleNamespace(num_reqs=16), num_speculative_tokens=3)
        self.assertEqual(out_low, 3)  # propose planned 3, _multi_step_decode stopped after step 0

        telem = ctrl.get_telemetry()
        self.assertEqual(telem["total_proposals"], 4)
        self.assertEqual(telem["early_stops_concurrency"], 2)  # 80->1 and 200->0
        self.assertEqual(telem["early_stops_confidence"], 1)   # 16 stopped after step 0
        self.assertEqual(telem["draft_steps_histogram"], {0: 1, 1: 2, 3: 1})
        self.assertGreater(telem["saved_spec_tokens_est"], 0)

        # Disabled controller or graph-capturing mode must pass through unchanged
        with mock.patch.object(amtp, "is_hip_or_cuda_graph_capturing", return_value=True):
            out_cap = spec.propose(SimpleNamespace(num_reqs=256), num_speculative_tokens=3)
            self.assertEqual(out_cap, 3)

        # sitecustomize.install_adaptive_mtp_hook gating
        old_env = os.environ.get("ENABLE_ADAPTIVE_MTP")
        try:
            os.environ["ENABLE_ADAPTIVE_MTP"] = "0"
            self.assertFalse(sitecustomize.install_adaptive_mtp_hook())

            fake_mtp_mod = types.ModuleType("vllm.v1.worker.gpu.spec_decode.mtp.speculator")

            class MockMTPSpeculator:
                def propose(self, input_batch, num_speculative_tokens=3):
                    return num_speculative_tokens

            fake_mtp_mod.MTPSpeculator = MockMTPSpeculator  # type: ignore[attr-defined]
            os.environ["ENABLE_ADAPTIVE_MTP"] = "1"
            with mock.patch.dict(sys.modules, {"vllm.v1.worker.gpu.spec_decode.mtp.speculator": fake_mtp_mod}):
                self.assertTrue(sitecustomize.install_adaptive_mtp_hook())
                self.assertTrue(getattr(MockMTPSpeculator, "_xmesh_adaptive_mtp_patched", False))
                inst = MockMTPSpeculator()
                self.assertEqual(inst.propose(SimpleNamespace(num_reqs=200), num_speculative_tokens=3), 0)
        finally:
            if old_env is None:
                os.environ.pop("ENABLE_ADAPTIVE_MTP", None)
            else:
                os.environ["ENABLE_ADAPTIVE_MTP"] = old_env

    @unittest.skipUnless(HAS_AIOHTTP, "requires aiohttp")
    def test_06_pd_proxy_hardened_connector_and_reconnect_retries(self) -> None:
        async def _run() -> None:
            cfg = pd_proxy.SchemeBProxyConfig(
                prefill_url="http://127.0.0.1:18100",
                bootstrap_url="http://127.0.0.1:18998",
                decode_urls=("http://127.0.0.1:18200",),
                bootstrap_refresh_s=0.0,
                static_bootstrap_map={"0": {"engine_id": "eng-0"}},
            )
            proxy = pd_proxy.SchemeBDP7PDProxy(cfg)

            # 1. Verify TCPConnector hardening flags in proxy.start()
            captured_connector_kwargs: dict[str, Any] = {}
            orig_tcp_conn = aiohttp.TCPConnector

            def _spy_connector(**kwargs: Any) -> Any:
                captured_connector_kwargs.update(kwargs)
                return orig_tcp_conn(**kwargs)

            with mock.patch.object(pd_proxy.aiohttp, "TCPConnector", side_effect=_spy_connector):
                await proxy.start()
            try:
                self.assertEqual(captured_connector_kwargs.get("limit"), 2048)
                self.assertEqual(captured_connector_kwargs.get("limit_per_host"), 1024)
                self.assertEqual(captured_connector_kwargs.get("keepalive_timeout"), 15.0)
                self.assertFalse(captured_connector_kwargs.get("force_close"))
                self.assertTrue(captured_connector_kwargs.get("enable_cleanup_closed"))
            finally:
                await proxy.close()

            # 2. Simulate ServerDisconnectedError & ClientOSError retries on Prefill + Decode
            class FakeContent:
                def __init__(self, chunks: list[bytes], fail_exc: BaseException | None = None) -> None:
                    self._chunks = chunks
                    self._fail_exc = fail_exc

                async def iter_any(self):
                    for ch in self._chunks:
                        yield ch
                    if self._fail_exc is not None:
                        raise self._fail_exc

            class FakeResp:
                def __init__(
                    self,
                    *,
                    status: int = 200,
                    body: bytes = b"{}",
                    chunks: list[bytes] | None = None,
                    fail_on_enter: BaseException | None = None,
                    fail_in_stream: BaseException | None = None,
                ) -> None:
                    self.status = status
                    self._body = body
                    self.headers: dict[str, str] = {"Content-Type": "application/json"}
                    self._fail_on_enter = fail_on_enter
                    self.content = FakeContent(chunks if chunks is not None else [body], fail_exc=fail_in_stream)

                async def __aenter__(self) -> "FakeResp":
                    if self._fail_on_enter is not None:
                        raise self._fail_on_enter
                    return self

                async def __aexit__(self, exc_type, exc, tb) -> None:
                    return None

                async def read(self) -> bytes:
                    return self._body

            class FakeStreamResp:
                def __init__(self, *, status: int, headers: dict[str, str]) -> None:
                    self.status = status
                    self.headers = headers
                    self.prepared = False
                    self.written: list[bytes] = []
                    self.eof = False

                async def prepare(self, request: Any) -> None:
                    self.prepared = True

                async def write(self, data: bytes) -> None:
                    self.written.append(data)

                async def write_eof(self) -> None:
                    self.eof = True

            class FakeSession:
                def __init__(self, prefill_resps: list[FakeResp], decode_resps: list[FakeResp]) -> None:
                    self._p = list(prefill_resps)
                    self._d = list(decode_resps)

                def post(self, url: str, **kwargs: Any) -> FakeResp:
                    if ":18100" in url:
                        return self._p.pop(0)
                    return self._d.pop(0)

            proxy._stream_response = lambda *, status, headers: FakeStreamResp(status=status, headers=headers)  # type: ignore[method-assign]

            def _make_req() -> Any:
                raw_body = json.dumps({"prompt": "hello", "max_tokens": 8, "stream": True}).encode("utf-8")

                async def _read() -> bytes:
                    return raw_body

                return SimpleNamespace(
                    path="/v1/completions",
                    rel_url="/v1/completions",
                    method="POST",
                    headers={},
                    read=_read,
                )

            # Case 2a: Prefill fails 2x (ServerDisconnectedError + ClientOSError), Decode fails 2x before first byte -> succeeds!
            proxy.session = FakeSession(
                prefill_resps=[
                    FakeResp(fail_on_enter=aiohttp.ServerDisconnectedError("stale conn")),
                    FakeResp(fail_on_enter=aiohttp.ClientOSError(104, "conn reset")),
                    FakeResp(status=200, body=b'{"kv_transfer_params":{"ok":1}}'),
                ],
                decode_resps=[
                    FakeResp(fail_on_enter=aiohttp.ServerDisconnectedError("decode stale")),
                    FakeResp(chunks=[], fail_in_stream=aiohttp.ClientOSError(32, "broken pipe before first byte")),
                    FakeResp(status=200, chunks=[b"data: ok\n\n"]),
                ],
            )  # type: ignore[assignment]
            resp = await proxy.handle_request(_make_req())
            self.assertEqual(resp.status, 200)
            self.assertTrue(resp.prepared)
            self.assertTrue(resp.eof)
            self.assertEqual(b"".join(resp.written), b"data: ok\n\n")
            stats = await proxy.snapshot_stats()
            self.assertEqual(stats["proxy_reconnect_retries"], 4)
            self.assertEqual(stats["prefill_errors"], 0)
            self.assertEqual(stats["decode_errors"], 0)

            # Case 2b: Decode disconnects AFTER first byte is written -> must NOT retry
            await proxy.reset_stats()
            proxy.session = FakeSession(
                prefill_resps=[FakeResp(status=200, body=b"{}")],
                decode_resps=[
                    FakeResp(
                        status=200,
                        chunks=[b"data: first\n\n"],
                        fail_in_stream=aiohttp.ServerDisconnectedError("mid-stream drop"),
                    ),
                    FakeResp(status=200, chunks=[b"data: should_not_use\n\n"]),
                ],
            )  # type: ignore[assignment]
            with self.assertRaises(aiohttp.ServerDisconnectedError):
                await proxy.handle_request(_make_req())
            stats2 = await proxy.snapshot_stats()
            self.assertEqual(stats2["proxy_reconnect_retries"], 0)
            self.assertEqual(stats2["decode_errors"], 1)

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
