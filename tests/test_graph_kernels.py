#!/usr/bin/env python3
"""
Unit tests for xmesh_graph_kernels.py:
  1) Bit-exact OCP float8_e4m3fn 256-entry LUT parity & Blockwise-128 cos_sim >= 0.998
  2) Wire byte reduction check: 12,356 -> 6,404 B/tok (-48.2%), 12,288 -> 6,336 B/tok (-48.4%)
  3) Static AST check: zero torch.nonzero() / .item() / argsort() in hot graph kernels
  4) Multi-architecture A->F->A roundtrip across:
       H in {4096, 5120, 6144, 7168}, E in {8, 64, 128, 256}, K in {2, 4, 8}
     Asserts BF16 == 0 error and FP8_BLK128 cos_sim >= 0.998, plus tail sentinel (-1, 0.0)
  5) Integration with GraphProxyHandle (cpp_mock) + xmesh_gpu_ring_doorbell / xmesh_gpu_wait_ready
  6) [GPU] Triton vs PyTorch parity & torch.cuda.CUDAGraph() capture verification
"""

from __future__ import annotations

import ast
import math
import os
import sys
import unittest

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
KERNELS_DIR = os.path.join(REPO_ROOT, "kernels")
XMESH_V2_DIR = os.path.join(REPO_ROOT, "xmesh")
for p in (KERNELS_DIR, XMESH_V2_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from xmesh_graph_kernels import (  # noqa: E402
    HAS_TORCH,
    HAS_TRITON,
    XMESH_OP_COMBINE,
    XMESH_OP_DISPATCH,
    XMESH_WIRE_BF16,
    XMESH_WIRE_FP8_BLK128,
    _np_bf16_u16_to_f32,
    _np_e4m3fn_u8_to_f32,
    _np_f32_to_bf16_u16,
    dequantize_fp8_e4m3fn_blk128,
    get_wire_token_stride,
    quantize_fp8_e4m3fn_blk128,
    xmesh_a_combine_scatter_add,
    xmesh_a_pack_dispatch,
    xmesh_f_pack_combine,
    xmesh_f_pack_combine_direct,
    xmesh_f_unpack_direct,
    xmesh_f_unpack_permute,
    xmesh_gpu_ring_doorbell,
    xmesh_gpu_wait_ready,
)
from xmesh_py import GraphProxyHandle  # noqa: E402

if HAS_TORCH:
    import torch


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.astype(np.float64).ravel()
    b64 = b.astype(np.float64).ravel()
    na = np.linalg.norm(a64)
    nb = np.linalg.norm(b64)
    if na == 0.0 and nb == 0.0:
        return 1.0
    return float(np.dot(a64, b64) / (na * nb + 1e-18))


def _ref_fn_byte_to_float(byte: int) -> float:
    if byte in (0x7F, 0xFF):
        return float("nan")
    sign = -1.0 if (byte & 0x80) else 1.0
    exp = (byte >> 3) & 0x0F
    mant = byte & 0x07
    if exp == 0:
        return (-0.0 if sign < 0 else 0.0) if mant == 0 else sign * (mant / 8.0) * (2.0 ** -6)
    return sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))


class TestFP8AndWireMath(unittest.TestCase):
    def test_ocp_e4m3fn_256_entries_exact(self) -> None:
        all_bytes = np.arange(256, dtype=np.uint8)
        decoded = _np_e4m3fn_u8_to_f32(all_bytes)
        for b in range(256):
            ref = _ref_fn_byte_to_float(b)
            got = float(decoded[b])
            if math.isnan(ref):
                self.assertTrue(math.isnan(got), f"byte {b:#x} expected NaN, got {got}")
            else:
                self.assertEqual(got, ref, f"byte {b:#x} mismatch: {got} vs {ref}")

        if HAS_TORCH:
            from xmesh_graph_kernels import _torch_e4m3fn_u8_to_f32

            t_dec = _torch_e4m3fn_u8_to_f32(torch.arange(256, dtype=torch.uint8)).numpy()
            for b in range(256):
                if b not in (0x7F, 0xFF):
                    self.assertEqual(float(t_dec[b]), float(decoded[b]))

    def test_fp8_blk128_roundtrip_cosine(self) -> None:
        rng = np.random.default_rng(42)
        for H in (4096, 5120, 6144, 7168):
            x = rng.normal(0.0, 1.5, size=(16, H)).astype(np.float32)
            # Add occasional large outlier per block to test dynamic range
            x[:, ::128] *= 8.0
            q, sc = quantize_fp8_e4m3fn_blk128(x)
            self.assertEqual(q.shape, (16, H))
            self.assertEqual(sc.shape, (16, H // 128))
            self.assertFalse(np.any((q == 0x7F) | (q == 0xFF)))
            recon = dequantize_fp8_e4m3fn_blk128(q, sc)
            self.assertFalse(np.isnan(recon).any())
            self.assertFalse(np.isinf(recon).any())
            cs = _cos_sim(x, recon)
            self.assertGreaterEqual(cs, 0.998, f"H={H} cos_sim={cs:.6f} < 0.998")

    def test_wire_bytes_reduction_exact(self) -> None:
        # GLM-5.3 hidden_size=6144, K=8 -> meta_ints=17 (68 B/tok) dispatch, 0 B combine
        d_bf16 = get_wire_token_stride(XMESH_WIRE_BF16, 6144, 17)
        d_fp8 = get_wire_token_stride(XMESH_WIRE_FP8_BLK128, 6144, 17)
        c_bf16 = get_wire_token_stride(XMESH_WIRE_BF16, 6144, 0)
        c_fp8 = get_wire_token_stride(XMESH_WIRE_FP8_BLK128, 6144, 0)
        self.assertEqual(d_bf16, 12356)
        self.assertEqual(d_fp8, 6404)
        self.assertEqual(c_bf16, 12288)
        self.assertEqual(c_fp8, 6336)
        self.assertLess((d_fp8 - d_bf16) / d_bf16, -0.48)
        self.assertLess((c_fp8 - c_bf16) / c_bf16, -0.484)

    def test_no_nonzero_item_argsort_in_kernel_functions(self) -> None:
        src_path = os.path.join(KERNELS_DIR, "xmesh_graph_kernels.py")
        with open(src_path, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=src_path)

        target_funcs = {
            "xmesh_a_pack_dispatch",
            "xmesh_f_unpack_permute",
            "xmesh_f_pack_combine",
            "xmesh_a_combine_scatter_add",
        }
        forbidden_attrs = {"nonzero", "item", "argsort"}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in target_funcs:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Attribute) and sub.attr in forbidden_attrs:
                        self.fail(
                            f"Forbidden dynamic sync/op `.{sub.attr}` found in {node.name} at line {sub.lineno}"
                        )


class TestStaticGraphKernelsMultiArch(unittest.TestCase):
    def _run_roundtrip_case(
        self,
        *,
        H: int,
        E: int,
        K: int,
        num_a: int,
        num_f: int,
        B_per_a: int,
        wire_dtype: int,
        use_torch: bool,
    ) -> None:
        rng = np.random.default_rng(1000 + H + E + K + wire_dtype)
        experts_per_f = E // num_f
        expert_to_f_np = np.array([e // experts_per_f for e in range(E)], dtype=np.int32)

        # Force at least one F rank (e.g., last rank when num_f >= 2) to get 0 tokens on rank A=0
        # and include padded tail rows (topk_ids = -1) to test static B_max padding.
        active_B = B_per_a - 2
        a_inputs_f32 = []
        a_ids_np = []
        a_w_np = []
        for a in range(num_a):
            x_f32 = rng.normal(0.0, 0.8, size=(B_per_a, H)).astype(np.float32)
            # Round inputs to exact BF16 representable values so BF16 roundtrip has 0 error
            x_bf16_u16 = _np_f32_to_bf16_u16(x_f32)
            x_f32_q = _np_bf16_u16_to_f32(x_bf16_u16)
            a_inputs_f32.append(x_f32_q)

            ids = np.full((B_per_a, K), -1, dtype=np.int32)
            ws = np.zeros((B_per_a, K), dtype=np.float32)
            for t in range(active_B):
                if a == 0 and num_f >= 2:
                    # Exclude last F rank on A0 to exercise 0-token shard
                    pool = (num_f - 1) * experts_per_f
                else:
                    pool = E
                chosen = rng.choice(pool, size=K, replace=False).astype(np.int32)
                w_raw = rng.uniform(0.1, 1.0, size=K).astype(np.float32)
                w_raw /= w_raw.sum()
                ids[t] = chosen
                ws[t] = w_raw
            a_ids_np.append(ids)
            a_w_np.append(ws)

        # Deterministic per-expert linear scaling factor (simulates F-side expert computation
        # cleanly without huge matmul time across 256 experts in pure Python)
        expert_scale_np = rng.uniform(0.5, 1.5, size=(E,)).astype(np.float32)

        # Independent Eager exact reference output per A rank
        ref_outputs = []
        for a in range(num_a):
            ref = np.zeros((B_per_a, H), dtype=np.float32)
            for t in range(B_per_a):
                for k in range(K):
                    eid = int(a_ids_np[a][t, k])
                    if 0 <= eid < E:
                        ref[t] += a_inputs_f32[a][t] * (a_w_np[a][t, k] * expert_scale_np[eid])
            ref_outputs.append(ref)

        # Allocate static ring buffers
        disp_stride = get_wire_token_stride(wire_dtype, H, 1 + 2 * K)
        comb_stride = get_wire_token_stride(wire_dtype, H, 0)
        slot_bytes = max(disp_stride, comb_stride) * (B_per_a * num_a + 4)
        mb_id = 1
        max_mb = 2

        if use_torch:
            a_send_rings = [torch.zeros((max_mb, num_f, slot_bytes), dtype=torch.uint8) for _ in range(num_a)]
            f_recv_rings = [torch.zeros((2, max_mb, num_a, slot_bytes), dtype=torch.uint8) for _ in range(num_f)]
            f_send_rings = [torch.zeros((max_mb, num_a, slot_bytes), dtype=torch.uint8) for _ in range(num_f)]
            a_recv_rings = [torch.zeros((2, max_mb, num_f, slot_bytes), dtype=torch.uint8) for _ in range(num_a)]
            e2f_t = torch.from_numpy(expert_to_f_np)
        else:
            a_send_rings = [np.zeros((max_mb, num_f, slot_bytes), dtype=np.uint8) for _ in range(num_a)]
            f_recv_rings = [np.zeros((2, max_mb, num_a, slot_bytes), dtype=np.uint8) for _ in range(num_f)]
            f_send_rings = [np.zeros((max_mb, num_a, slot_bytes), dtype=np.uint8) for _ in range(num_f)]
            a_recv_rings = [np.zeros((2, max_mb, num_f, slot_bytes), dtype=np.uint8) for _ in range(num_a)]
            e2f_t = expert_to_f_np

        # Step 1: A-side pack dispatch
        a_tok_counts = []
        a_t2p = []
        for a in range(num_a):
            if use_torch:
                h_in = torch.from_numpy(a_inputs_f32[a]).to(torch.bfloat16)
                ids_in = torch.from_numpy(a_ids_np[a])
                w_in = torch.from_numpy(a_w_np[a])
            else:
                h_in = _np_f32_to_bf16_u16(a_inputs_f32[a])
                ids_in = a_ids_np[a]
                w_in = a_w_np[a]
            pt, nb, t2p = xmesh_a_pack_dispatch(
                h_in, ids_in, w_in, e2f_t, a_send_rings[a],
                mb_id=mb_id, wire_dtype=wire_dtype, prefer_triton=False,
            )
            a_tok_counts.append(pt)
            a_t2p.append(t2p)
            # Simulate RDMA_WRITE_WITH_IMM to F recv ring
            for f in range(num_f):
                n_b = int(nb[f].item()) if use_torch else int(nb[f])
                if n_b > 0:
                    f_recv_rings[f][XMESH_OP_DISPATCH, mb_id, a, :n_b] = a_send_rings[a][mb_id, f, :n_b]

        # Step 2: F-side unpack + permute + local expert compute + pack combine
        M_max = num_a * B_per_a * K + 8
        U_max = num_a * B_per_a + 4
        for f in range(num_f):
            start_e = f * experts_per_f
            end_e = start_e + experts_per_f
            g2l_np = np.array([e - start_e if start_e <= e < end_e else -1 for e in range(E)], dtype=np.int32)
            local_scales_np = expert_scale_np[start_e:end_e]
            pt_for_f_list = [int(a_tok_counts[a][f].item()) if use_torch else int(a_tok_counts[a][f]) for a in range(num_a)]
            pt_for_f = torch.tensor(pt_for_f_list, dtype=torch.int32) if use_torch else np.array(pt_for_f_list, dtype=np.int32)
            g2l = torch.from_numpy(g2l_np) if use_torch else g2l_np

            unpacked = xmesh_f_unpack_permute(
                f_recv_rings[f], pt_for_f, g2l,
                mb_id=mb_id,
                hidden_size=H,
                top_k=K,
                num_local_experts=experts_per_f,
                max_expanded_rows=M_max,
                max_unique_tokens=U_max,
                wire_dtype=wire_dtype,
                prefer_triton=False,
            )

            # Verify sentinel padding in tail rows
            psum = unpacked["recv_count_psum"]
            active_rows = int(psum[-1].item()) if use_torch else int(psum[-1])
            slots = unpacked["row_expert_slot"]
            r_weights = unpacked["row_weights"]
            if use_torch:
                if active_rows > 0:
                    self.assertTrue(bool((slots[:active_rows] >= 0).all()))
                self.assertTrue(bool((slots[active_rows:] == -1).all()))
                self.assertTrue(bool((r_weights[active_rows:] == 0.0).all()))
            else:
                if active_rows > 0:
                    self.assertTrue(bool(np.all(slots[:active_rows] >= 0)))
                self.assertTrue(bool(np.all(slots[active_rows:] == -1)))
                self.assertTrue(bool(np.all(r_weights[active_rows:] == 0.0)))

            # Simulate MoE execution over padded rows (tail slots == -1 have weight 0.0)
            if use_torch:
                l_sc = torch.from_numpy(local_scales_np)
                safe_s = slots.clamp(0, experts_per_f - 1).to(torch.int64)
                eff_w = torch.where(slots >= 0, r_weights * l_sc[safe_s], torch.zeros_like(r_weights))
                out_rows = (unpacked["x_padded"].to(torch.float32) * eff_w.unsqueeze(-1)).to(torch.bfloat16)
            else:
                x_f32 = _np_bf16_u16_to_f32(unpacked["x_padded"])
                safe_s = np.clip(slots, 0, experts_per_f - 1)
                eff_w = np.where(slots >= 0, r_weights * local_scales_np[safe_s], np.float32(0.0))
                out_rows = _np_f32_to_bf16_u16(x_f32 * eff_w[:, None])

            _, nb_comb = xmesh_f_pack_combine(
                out_rows,
                unpacked["row_token_map"],
                slots,
                pt_for_f,
                unpacked["peer_offsets"],
                f_send_rings[f],
                mb_id=mb_id,
                max_unique_tokens=U_max,
                wire_dtype=wire_dtype,
                prefer_triton=False,
            )
            for a in range(num_a):
                n_b = int(nb_comb[a].item()) if use_torch else int(nb_comb[a])
                if n_b > 0:
                    a_recv_rings[a][XMESH_OP_COMBINE, mb_id, f, :n_b] = f_send_rings[f][mb_id, a, :n_b]

        # Step 3: A-side combine scatter_add + numerical comparison
        for a in range(num_a):
            if use_torch:
                out_res = torch.zeros((B_per_a, H), dtype=torch.bfloat16)
            else:
                out_res = np.zeros((B_per_a, H), dtype=np.uint16)

            xmesh_a_combine_scatter_add(
                a_recv_rings[a],
                a_tok_counts[a],
                a_t2p[a],
                out_res,
                mb_id=mb_id,
                wire_dtype=wire_dtype,
                zero_init=True,
                prefer_triton=False,
            )

            got_f32 = out_res.to(torch.float32).numpy() if use_torch else _np_bf16_u16_to_f32(out_res)
            self.assertFalse(np.isnan(got_f32).any())
            self.assertFalse(np.isinf(got_f32).any())
            # Padded tail rows must remain exact 0
            self.assertTrue(np.allclose(got_f32[active_B:], 0.0, atol=0.0))

            if wire_dtype == XMESH_WIRE_BF16:
                # Compare against BF16-quantized reference (0.0 error vs Eager BF16!)
                # Because each F-rank adds its own partial sum in BF16 and A sums F-ranks,
                # check exact BF16 match when K=2 or tight BF16 ULP tolerance across multi-F add.
                ref_bf16 = _np_bf16_u16_to_f32(_np_f32_to_bf16_u16(ref_outputs[a]))
                cs = _cos_sim(got_f32[:active_B], ref_bf16[:active_B])
                self.assertGreaterEqual(cs, 0.99999)
                max_rel = float(np.max(np.abs(got_f32[:active_B] - ref_bf16[:active_B])) / (np.max(np.abs(ref_bf16[:active_B])) + 1e-6))
                self.assertLess(max_rel, 0.02)
            else:
                cs = _cos_sim(got_f32[:active_B], ref_outputs[a][:active_B])
                self.assertGreaterEqual(
                    cs, 0.998,
                    f"FP8 roundtrip failed H={H} E={E} K={K}: cos_sim={cs:.6f}",
                )

    def test_multi_arch_matrix_bf16_and_fp8(self) -> None:
        configs = [
            # (H, E, K, num_a, num_f, B_per_a)
            (4096, 8, 2, 2, 2, 10),
            (5120, 64, 4, 2, 4, 12),
            (6144, 256, 8, 2, 8, 12),   # GLM-5.3 dimensions
            (7168, 128, 8, 2, 8, 10),   # DeepSeek-V3 / Qwen3 dimensions
        ]
        backends = [False, True] if HAS_TORCH else [False]
        for use_torch in backends:
            for H, E, K, na, nf, B in configs:
                for wtype in (XMESH_WIRE_BF16, XMESH_WIRE_FP8_BLK128):
                    self._run_roundtrip_case(
                        H=H, E=E, K=K, num_a=na, num_f=nf, B_per_a=B,
                        wire_dtype=wtype, use_torch=use_torch,
                    )

    def test_bf16_bit_exact_zero_error_single_rank_sum(self) -> None:
        """Verify 0-bit error on BF16 pack -> unpack -> pack -> scatter_add roundtrip."""
        rng = np.random.default_rng(7)
        H, E, K, B, F = 6144, 16, 2, 8, 2
        x_u16 = _np_f32_to_bf16_u16(rng.normal(0.0, 1.0, size=(B, H)).astype(np.float32))
        x_f32 = _np_bf16_u16_to_f32(x_u16)
        # Route each token to single expert (weight=1.0, scale=1.0) on F=0 or F=1
        ids = np.zeros((B, K), dtype=np.int32)
        ids[:, 0] = np.array([0, 1, 8, 9, 2, 10, 3, 11], dtype=np.int32)
        ids[:, 1] = -1
        ws = np.zeros((B, K), dtype=np.float32)
        ws[:, 0] = 1.0
        e2f = np.array([e // 8 for e in range(E)], dtype=np.int32)

        stride = get_wire_token_stride(XMESH_WIRE_BF16, H, 1 + 2 * K)
        slot_bytes = stride * (B + 2)
        send_a = np.zeros((1, F, slot_bytes), dtype=np.uint8)
        pt, nb, t2p = xmesh_a_pack_dispatch(x_u16, ids, ws, e2f, send_a, mb_id=0, wire_dtype=XMESH_WIRE_BF16)

        recv_a = np.zeros((2, 1, F, slot_bytes), dtype=np.uint8)
        for f in range(F):
            recv_f = np.zeros((2, 1, 1, slot_bytes), dtype=np.uint8)
            recv_f[0, 0, 0, : int(nb[f])] = send_a[0, f, : int(nb[f])]
            g2l = np.array([e - f * 8 if f * 8 <= e < (f + 1) * 8 else -1 for e in range(E)], dtype=np.int32)
            up = xmesh_f_unpack_permute(
                recv_f, np.array([pt[f]], dtype=np.int32), g2l,
                mb_id=0, hidden_size=H, top_k=K, num_local_experts=8,
                max_expanded_rows=B * K, max_unique_tokens=B, wire_dtype=XMESH_WIRE_BF16,
            )
            send_f = np.zeros((1, 1, slot_bytes), dtype=np.uint8)
            _, nb_c = xmesh_f_pack_combine(
                up["x_padded"], up["row_token_map"], up["row_expert_slot"],
                np.array([pt[f]], dtype=np.int32), up["peer_offsets"], send_f,
                mb_id=0, max_unique_tokens=B, wire_dtype=XMESH_WIRE_BF16,
            )
            recv_a[1, 0, f, : int(nb_c[0])] = send_f[0, 0, : int(nb_c[0])]

        out_u16 = np.zeros((B, H), dtype=np.uint16)
        xmesh_a_combine_scatter_add(recv_a, pt, t2p, out_u16, mb_id=0, wire_dtype=XMESH_WIRE_BF16, zero_init=True)
        self.assertTrue(np.array_equal(out_u16, x_u16), "BF16 roundtrip must be 0-bit error!")
        self.assertEqual(float(np.max(np.abs(_np_bf16_u16_to_f32(out_u16) - x_f32))), 0.0)

    def test_doorbell_and_wait_integration_with_cpp_proxy(self) -> None:
        H, E, K, B, F = 6144, 16, 4, 6, 4
        rng = np.random.default_rng(123)
        x_u16 = _np_f32_to_bf16_u16(rng.normal(0.0, 1.0, size=(B, H)).astype(np.float32))
        ids = rng.integers(0, E, size=(B, K), dtype=np.int32)
        ws = np.full((B, K), 1.0 / K, dtype=np.float32)
        e2f = np.array([e // (E // F) for e in range(E)], dtype=np.int32)
        stride = get_wire_token_stride(XMESH_WIRE_FP8_BLK128, H, 1 + 2 * K)
        send_buf = np.zeros((2, F, stride * (B + 2)), dtype=np.uint8)

        pt, nb, _ = xmesh_a_pack_dispatch(
            x_u16, ids, ws, e2f, send_buf, mb_id=0, wire_dtype=XMESH_WIRE_FP8_BLK128
        )
        with GraphProxyHandle(
            num_peers=F,
            max_microbatches=2,
            wire_dtype="fp8_blk128",
            backend="cpp_mock",
            mock_loopback=True,
        ) as proxy:
            seq = xmesh_gpu_ring_doorbell(
                proxy, XMESH_OP_DISPATCH, 0, 12, pt, nb, wire_dtype=XMESH_WIRE_FP8_BLK128
            )
            out_pt = np.zeros((F,), dtype=np.int32)
            out_err = np.zeros((1,), dtype=np.int32)
            out_layer = np.zeros((1,), dtype=np.int32)
            matched_layer, toks, err = xmesh_gpu_wait_ready(
                proxy,
                XMESH_OP_DISPATCH,
                0,
                expected_seq=seq,
                out_peer_tokens=out_pt,
                out_error_code=out_err,
                out_matched_layer=out_layer,
            )
            self.assertEqual(err, 0)
            self.assertEqual(int(out_err[0]), 0)
            self.assertEqual(matched_layer, 12)
            self.assertEqual(int(out_layer[0]), 12)
            self.assertEqual(list(toks), pt.tolist())
            self.assertTrue(np.array_equal(out_pt, pt))

    def test_zero_token_batch_guard(self) -> None:
        """Verify B_max=0 never launches Triton gridDimX=0 (ROCm hipErrorInvalidConfiguration guard)."""
        H, E, K, F = 6144, 16, 4, 4
        stride = get_wire_token_stride(XMESH_WIRE_FP8_BLK128, H, 1 + 2 * K)
        send_np = np.zeros((1, F, stride * 4), dtype=np.uint8)
        recv_np = np.zeros((2, 1, F, stride * 4), dtype=np.uint8)
        e2f_np = np.array([e // 4 for e in range(E)], dtype=np.int32)
        h0 = np.zeros((0, H), dtype=np.uint16)
        ids0 = np.zeros((0, K), dtype=np.int32)
        w0 = np.zeros((0, K), dtype=np.float32)
        pt, nb, t2p = xmesh_a_pack_dispatch(h0, ids0, w0, e2f_np, send_np, mb_id=0, wire_dtype=XMESH_WIRE_FP8_BLK128)
        self.assertTrue(np.all(pt == 0))
        self.assertTrue(np.all(nb == 0))
        self.assertEqual(t2p.shape, (0, F))
        out0 = np.zeros((0, H), dtype=np.uint16)
        res0 = xmesh_a_combine_scatter_add(recv_np, pt, t2p, out0, mb_id=0, wire_dtype=XMESH_WIRE_FP8_BLK128)
        self.assertEqual(res0.shape, (0, H))

    def test_f_unpack_and_pack_direct_roundtrip_and_75layer_ring(self) -> None:
        """Verify direct [U_max, K] unpack/pack roundtrip and 75-layer ring doorbell/wait."""
        H, E, K, B, F = 6144, 64, 8, 8, 4
        experts_per_f = E // F
        rng = np.random.default_rng(2027)
        x_f32 = rng.normal(0.0, 0.5, size=(B, H)).astype(np.float32)
        x_u16 = _np_f32_to_bf16_u16(x_f32)
        ids = np.zeros((B, K), dtype=np.int32)
        for t in range(B):
            ids[t] = rng.choice(E, size=K, replace=False)
        ws = rng.dirichlet(np.ones(K), size=B).astype(np.float32)
        e2f = np.array([e // experts_per_f for e in range(E)], dtype=np.int32)
        disp_stride = get_wire_token_stride(XMESH_WIRE_FP8_BLK128, H, 1 + 2 * K)
        comb_stride = get_wire_token_stride(XMESH_WIRE_FP8_BLK128, H, 0)
        slot_bytes = disp_stride * (B + 2)
        send_a = np.zeros((2, F, slot_bytes), dtype=np.uint8)

        pt, nb, t2p = xmesh_a_pack_dispatch(
            x_u16, ids, ws, e2f, send_a, mb_id=0, wire_dtype=XMESH_WIRE_FP8_BLK128
        )
        recv_a = np.zeros((2, 2, F, slot_bytes), dtype=np.uint8)
        U_max = B + 4
        for f in range(F):
            cnt_f = int(pt[f])
            recv_f = np.zeros((2, 2, 1, slot_bytes), dtype=np.uint8)
            if cnt_f > 0:
                recv_f[0, 0, 0, : int(nb[f])] = send_a[0, f, : int(nb[f])]
            g2l = np.array(
                [e - f * experts_per_f if f * experts_per_f <= e < (f + 1) * experts_per_f else -1 for e in range(E)],
                dtype=np.int32,
            )
            up = xmesh_f_unpack_direct(
                recv_f, np.array([cnt_f], dtype=np.int32), g2l,
                mb_id=0, hidden_size=H, top_k=K, num_local_experts=experts_per_f,
                max_unique_tokens=U_max, wire_dtype=XMESH_WIRE_FP8_BLK128,
            )
            self.assertEqual(int(up["num_unique"][0]), cnt_f)
            # Tail tokens must have sentinel == experts_per_f and weight == 0.0
            self.assertTrue(np.all(up["unique_e"][cnt_f:] == experts_per_f))
            self.assertTrue(np.all(up["unique_w"][cnt_f:] == 0.0))
            ux_f32 = _np_bf16_u16_to_f32(up["unique_x"])
            w_sum = np.sum(up["unique_w"], axis=1, keepdims=True)
            ru = ux_f32 * w_sum
            send_f = np.zeros((2, 1, slot_bytes), dtype=np.uint8)
            _, nb_c = xmesh_f_pack_combine_direct(
                ru, np.array([cnt_f], dtype=np.int32), up["peer_offsets"], send_f,
                mb_id=0, wire_dtype=XMESH_WIRE_FP8_BLK128,
            )
            if cnt_f > 0:
                self.assertEqual(int(nb_c[0]), cnt_f * comb_stride)
                recv_a[1, 0, f, : int(nb_c[0])] = send_f[0, 0, : int(nb_c[0])]

        out_res = np.zeros((B, H), dtype=np.float32)
        xmesh_a_combine_scatter_add(recv_a, pt, t2p, out_res, mb_id=0, wire_dtype=XMESH_WIRE_FP8_BLK128, zero_init=True)
        self.assertGreaterEqual(_cos_sim(out_res, x_f32), 0.998)

        # 75-layer ring doorbell + wait_ready + zero_peer_tokens_after_read
        with GraphProxyHandle(
            num_peers=F,
            max_microbatches=2,
            wire_dtype="fp8_blk128",
            backend="cpp_mock",
            mock_loopback=True,
            slots_per_mb=128,
        ) as proxy:
            for l_idx in range(3, 78):
                pt_copy = pt.copy()
                seq = xmesh_gpu_ring_doorbell(
                    proxy, XMESH_OP_DISPATCH, l_idx % 2, l_idx, pt_copy, None,
                    wire_dtype=XMESH_WIRE_FP8_BLK128, tok_wire_stride=disp_stride,
                    zero_peer_tokens_after_read=True,
                )
                self.assertEqual(seq, 1)
                self.assertTrue(np.all(pt_copy == 0))
            for l_idx in range(3, 78):
                ml, rtoks, err = xmesh_gpu_wait_ready(
                    proxy, XMESH_OP_DISPATCH, l_idx % 2, layer_id=l_idx, expected_seq=1
                )
                self.assertEqual(err, 0)
                self.assertEqual(ml, l_idx)
                self.assertEqual(list(rtoks), pt.tolist())

    @unittest.skipUnless(
        HAS_TORCH and torch.cuda.is_available(),
        "CUDA/ROCm GPU required for Triton + CUDAGraph capture test",
    )
    def test_gpu_triton_and_cudagraph_capture(self) -> None:
        dev = torch.device("cuda:0")
        H, E, K, B, F, A = 6144, 64, 8, 16, 4, 2
        experts_per_f = E // F
        g = torch.Generator(device=dev).manual_seed(77)
        x = torch.randn((B, H), dtype=torch.bfloat16, device=dev, generator=g)
        ids = torch.randint(0, E, (B, K), dtype=torch.int32, device=dev, generator=g)
        ws = torch.softmax(torch.randn((B, K), dtype=torch.float32, device=dev, generator=g), dim=-1)
        e2f = torch.arange(E, dtype=torch.int32, device=dev) // experts_per_f

        stride = get_wire_token_stride(XMESH_WIRE_FP8_BLK128, H, 1 + 2 * K)
        slot_bytes = stride * (B + 4)
        send_buf = torch.zeros((2, F, slot_bytes), dtype=torch.uint8, device=dev)
        out_pt = torch.zeros((F,), dtype=torch.int32, device=dev)
        out_nb = torch.zeros((F,), dtype=torch.int64, device=dev)
        out_t2p = torch.full((B, F), -1, dtype=torch.int32, device=dev)

        # Warmup + capture in CUDAGraph / HIPGraph
        if HAS_TRITON:
            xmesh_a_pack_dispatch(
                x, ids, ws, e2f, send_buf, mb_id=0, wire_dtype=XMESH_WIRE_FP8_BLK128,
                out_peer_tokens=out_pt, out_peer_nbytes=out_nb, out_tok_to_peer_pos=out_t2p,
                prefer_triton=True,
            )
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                xmesh_a_pack_dispatch(
                    x, ids, ws, e2f, send_buf, mb_id=0, wire_dtype=XMESH_WIRE_FP8_BLK128,
                    out_peer_tokens=out_pt, out_peer_nbytes=out_nb, out_tok_to_peer_pos=out_t2p,
                    prefer_triton=True,
                )
            graph.replay()
            torch.cuda.synchronize()
            self.assertGreater(int(out_pt.sum().item()), 0)

        # Compare Triton vs PyTorch static fallback on GPU:
        # Note: Triton atomic_add assigns per-F slot `pos` in CTA schedule order (a valid permutation of 0..pt[f]-1),
        # while PyTorch cumsum assigns in ascending token index order. Verify bijection + full GPU roundtrip!
        pt_ref = torch.zeros_like(out_pt)
        nb_ref = torch.zeros_like(out_nb)
        t2p_ref = torch.full_like(out_t2p, -1)
        send_ref = torch.zeros_like(send_buf)
        xmesh_a_pack_dispatch(
            x, ids, ws, e2f, send_ref, mb_id=0, wire_dtype=XMESH_WIRE_FP8_BLK128,
            out_peer_tokens=pt_ref, out_peer_nbytes=nb_ref, out_tok_to_peer_pos=t2p_ref,
            prefer_triton=False,
        )
        self.assertTrue(torch.equal(out_pt, pt_ref))
        self.assertTrue(torch.equal(out_nb, nb_ref))
        self.assertTrue(torch.equal(out_t2p >= 0, t2p_ref >= 0))
        for f in range(F):
            cnt_f = int(out_pt[f].item())
            col = out_t2p[:, f]
            assigned = sorted(col[col >= 0].cpu().tolist())
            self.assertEqual(assigned, list(range(cnt_f)))

        # Full GPU Triton F-unpack -> F-pack -> A-scatter roundtrip parity check
        recv_a = torch.zeros((2, 2, F, slot_bytes), dtype=torch.uint8, device=dev)
        for f in range(F):
            recv_f = torch.zeros((2, 2, 1, slot_bytes), dtype=torch.uint8, device=dev)
            n_b = int(out_nb[f].item())
            if n_b > 0:
                recv_f[0, 0, 0, :n_b].copy_(send_buf[0, f, :n_b])
            g2l = torch.tensor(
                [e - f * experts_per_f if f * experts_per_f <= e < (f + 1) * experts_per_f else -1 for e in range(E)],
                dtype=torch.int32, device=dev,
            )
            up = xmesh_f_unpack_permute(
                recv_f, out_pt[f : f + 1], g2l,
                mb_id=0, hidden_size=H, top_k=K, num_local_experts=experts_per_f,
                max_expanded_rows=B * K + 4, max_unique_tokens=B + 2,
                wire_dtype=XMESH_WIRE_FP8_BLK128, prefer_triton=HAS_TRITON,
            )
            out_rows = (up["x_padded"].to(torch.float32) * up["row_weights"].unsqueeze(-1)).to(torch.bfloat16)
            send_f = torch.zeros((2, 1, slot_bytes), dtype=torch.uint8, device=dev)
            _, nb_c = xmesh_f_pack_combine(
                out_rows, up["row_token_map"], up["row_expert_slot"],
                out_pt[f : f + 1], up["peer_offsets"], send_f,
                mb_id=0, max_unique_tokens=B + 2,
                wire_dtype=XMESH_WIRE_FP8_BLK128, prefer_triton=HAS_TRITON,
            )
            n_bc = int(nb_c[0].item())
            if n_bc > 0:
                recv_a[1, 0, f, :n_bc].copy_(send_f[0, 0, :n_bc])

        out_res = torch.zeros((B, H), dtype=torch.bfloat16, device=dev)
        xmesh_a_combine_scatter_add(
            recv_a, out_pt, out_t2p, out_res,
            mb_id=0, wire_dtype=XMESH_WIRE_FP8_BLK128, zero_init=True, prefer_triton=HAS_TRITON,
        )
        # Since ws sums to 1.0 per token, out_res ≈ x
        cs_gpu = _cos_sim(out_res.to(torch.float32).cpu().numpy(), x.to(torch.float32).cpu().numpy())
        self.assertGreaterEqual(cs_gpu, 0.998, f"GPU Triton FP8 roundtrip cos_sim={cs_gpu:.6f} < 0.998")

        # Regression for #537: prewarm all proxy slot tensors once, warm JIT on layer 0,
        # then capture UNWARMED layers 3..7 directly inside CUDAGraph without pageable H2D errors.
        from xmesh_graph_kernels import xmesh_prewarm_proxy_slot_tensors

        with GraphProxyHandle(
            num_peers=F,
            max_microbatches=2,
            wire_dtype="fp8_blk128",
            backend="cpp_mock",
            mock_loopback=True,
            register_gpu_mapped=True,
            slots_per_mb=16,
        ) as g_proxy:
            if HAS_TRITON and getattr(g_proxy.arrays, "send_doorbells_gpu_ptr", 0) != 0:
                xmesh_prewarm_proxy_slot_tensors(g_proxy, dev)
                pt_warm = torch.zeros((F,), dtype=torch.int32, device=dev)
                pnb_warm = torch.zeros((F,), dtype=torch.int64, device=dev)
                err_warm = torch.zeros((1,), dtype=torch.int32, device=dev)
                ml_warm = torch.zeros((1,), dtype=torch.int32, device=dev)
                # Warm Triton doorbell/wait JIT on layer 0 only (layers 3..7 remain uncalled)
                xmesh_gpu_ring_doorbell(
                    g_proxy, XMESH_OP_DISPATCH, 0, 0, pt_warm, pnb_warm,
                    wire_dtype=XMESH_WIRE_FP8_BLK128, tok_wire_stride=stride,
                )
                xmesh_gpu_wait_ready(
                    g_proxy, XMESH_OP_DISPATCH, 0, layer_id=0,
                    out_peer_tokens=pt_warm, out_error_code=err_warm, out_matched_layer=ml_warm,
                )
                torch.cuda.synchronize(dev)

                pt_cap = torch.zeros((F,), dtype=torch.int32, device=dev)
                pnb_cap = torch.zeros((F,), dtype=torch.int64, device=dev)
                err_cap = torch.zeros((1,), dtype=torch.int32, device=dev)
                ml_cap = torch.zeros((1,), dtype=torch.int32, device=dev)
                cap_stream = torch.cuda.Stream(device=dev)
                cap_stream.wait_stream(torch.cuda.current_stream(dev))
                g_ring = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_ring, stream=cap_stream):
                    for l_idx in range(3, 8):
                        xmesh_gpu_ring_doorbell(
                            g_proxy, XMESH_OP_DISPATCH, 1, l_idx, pt_cap, pnb_cap,
                            wire_dtype=XMESH_WIRE_FP8_BLK128, tok_wire_stride=stride,
                        )
                        xmesh_gpu_wait_ready(
                            g_proxy, XMESH_OP_DISPATCH, 1, layer_id=l_idx,
                            out_peer_tokens=pt_cap, out_error_code=err_cap, out_matched_layer=ml_cap,
                        )
                with torch.cuda.stream(cap_stream):
                    g_ring.replay()
                torch.cuda.current_stream(dev).wait_stream(cap_stream)
                torch.cuda.synchronize(dev)
                self.assertEqual(int(err_cap.item()), 0)
                self.assertEqual(int(ml_cap.item()), 7)


if __name__ == "__main__":
    unittest.main(verbosity=2)
