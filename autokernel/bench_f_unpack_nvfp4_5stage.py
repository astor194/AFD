#!/usr/bin/env python3
"""
Track A (AFD-AutoKernel): 5-Stage Correctness + CUDAGraph Benchmark for:
  1. `xmesh_f_unpack_direct_v2` (dense 2D grid + in-kernel peer offset & tail init — zero pre-kernels)
  2. `xmesh_f_unpack_direct_to_nvfp4` (FUSED FP8_BLK128 Recv Ring -> NVFP4 E2M1 + UE4M3 block-16 scale
     + routed expert/weight map, eliminating BF16 HBM round-trip and `ops.scaled_fp4_quant`!)
  3. `xmesh_f_pack_combine_direct_v2` (dense 2D grid combine pack)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import torch
import triton
import triton.language as tl

# Allow importing harness_5stage and xmesh_graph_kernels from repo or GPFS
THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from vllm import _custom_ops as ops
import xmesh_graph_kernels as xgk
from harness_5stage import print_report, run_five_stage_harness


@triton.jit
def _e4m3fn_u8_to_f32(q_u8):
    q = q_u8.to(tl.uint32)
    sign = (q >> 7) & 1
    exp = (q >> 3) & 0xF
    mant = q & 0x7
    is_zero = (exp == 0) & (mant == 0)
    is_sub = (exp == 0) & (mant != 0)
    # Normal: (-1)^s * 2^(exp - 7) * (1 + mant/8)
    # Subnormal: (-1)^s * 2^(-6) * (mant/8) = (-1)^s * mant * 2^(-9)
    norm_bits = (sign << 31) | ((exp + 120) << 23) | (mant << 20)
    norm_val = norm_bits.to(tl.float32, bitcast=True)
    sub_val = mant.to(tl.float32) * (1.0 / 512.0)
    sub_val = tl.where(sign != 0, -sub_val, sub_val)
    return tl.where(is_zero, 0.0, tl.where(is_sub, sub_val, norm_val))


@triton.jit
def _f32_to_e2m1_nibble(v):
    """Round float32 value to 4-bit NVFP4 E2M1 code (sign<<3 | mag_code), ties-to-even."""
    sign = tl.where(v < 0.0, 8, 0).to(tl.uint8)
    a = tl.abs(v)
    # Representable magnitudes: 0.0(0), 0.5(1), 1.0(2), 1.5(3), 2.0(4), 3.0(5), 4.0(6), 6.0(7)
    # Midpoints (ties-to-even): 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0
    code = tl.zeros_like(sign)
    code = tl.where(a > 0.25, 1, code)
    code = tl.where(a >= 0.75, 2, code)
    code = tl.where(a > 1.25, 3, code)
    code = tl.where(a >= 1.75, 4, code)
    code = tl.where(a > 2.5, 5, code)
    code = tl.where(a >= 3.5, 6, code)
    code = tl.where(a >= 5.0, 7, code)
    return (sign | code).to(tl.uint8)


@triton.jit
def _f32_to_e4m3fn_u8(v):
    """Cast positive float32 scale to IEEE FP8 E4M3FN byte."""
    clamped = tl.minimum(tl.maximum(v, 0.0), 448.0)
    fp8 = clamped.to(tl.float8e4nv)
    return fp8.to(tl.uint8, bitcast=True)


@triton.jit
def _f_unpack_direct_to_nvfp4_kernel(
    recv_buf_ptr,        # uint8 [A, slot_bytes]
    peer_tokens_ptr,     # int32 [A]
    g2l_ptr,             # int32 [E]
    a1_gscale_ptr,       # float32 [1]
    out_x_fp4_ptr,       # uint8 [U_max, H // 2]
    out_x_sf_ptr,        # uint8 [U_max, H // 16] (viewed as float8_e4m3fn)
    out_unique_e_ptr,    # int32 [U_max, K]
    out_unique_w_ptr,    # float32 [U_max, K]
    out_peer_off_ptr,    # int32 [A]
    slot_bytes,
    tok_wire_stride,
    hidden_size,
    num_experts,
    sentinel_slot,
    U_max,
    A_MAX: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    NUM_BLK128: tl.constexpr,
    BLK_PER_CTA: tl.constexpr,  # number of 128-elem FP8 blocks per CTA along H
):
    u = tl.program_id(0)
    tile_h = tl.program_id(1)

    # Map linear row u -> (peer_a, pos) in registers (zero pre-launch cumsum/copy kernels!)
    acc = 0
    found = 0
    peer_a = 0
    pos = 0
    for a in range(0, A_MAX):
        cnt = tl.load(peer_tokens_ptr + a)
        if u == 0 and tile_h == 0:
            tl.store(out_peer_off_ptr + a, acc)
        is_hit = (found == 0) & (u >= acc) & (u < acc + cnt)
        peer_a = tl.where(is_hit, a, peer_a)
        pos = tl.where(is_hit, u - acc, pos)
        found = tl.where(is_hit, 1, found)
        acc += cnt

    # Tail row (u >= total_tokens): write sentinel/zero metadata and zero FP4/SF in-kernel!
    if found == 0:
        if tile_h == 0:
            k_offs = tl.arange(0, K_PAD)
            k_mask = k_offs < K
            tl.store(out_unique_e_ptr + u.to(tl.int64) * K + k_offs, sentinel_slot, mask=k_mask)
            tl.store(out_unique_w_ptr + u.to(tl.int64) * K + k_offs, 0.0, mask=k_mask)
        # Zero activation bytes for clean determinism
        b_start = tile_h * BLK_PER_CTA
        for bi in range(0, BLK_PER_CTA):
            b_idx = b_start + bi
            if b_idx < NUM_BLK128:
                fp4_offs = b_idx * 64 + tl.arange(0, 64)
                tl.store(out_x_fp4_ptr + u.to(tl.int64) * (hidden_size // 2) + fp4_offs, tl.zeros((64,), dtype=tl.uint8))
                sf_offs = b_idx * 8 + tl.arange(0, 8)
                tl.store(out_x_sf_ptr + u.to(tl.int64) * (hidden_size // 16) + sf_offs, tl.zeros((8,), dtype=tl.uint8))
        return

    src_base = recv_buf_ptr + peer_a.to(tl.int64) * slot_bytes + pos.to(tl.int64) * tok_wire_stride
    gscale = tl.load(a1_gscale_ptr)

    # Tile-0 also unpacks & maps Top-K routing metadata
    if tile_h == 0:
        act_bytes = hidden_size + NUM_BLK128 * 4
        meta_i32 = (src_base + act_bytes).to(tl.pointer_type(tl.int32))
        k_offs = tl.arange(0, K_PAD)
        k_mask = k_offs < K
        eids = tl.load(meta_i32 + 1 + k_offs, mask=k_mask, other=-1)
        w_bits = tl.load(meta_i32 + 1 + K + k_offs, mask=k_mask, other=0)
        ws = w_bits.to(tl.float32, bitcast=True)
        valid = k_mask & (eids >= 0) & (eids < num_experts)
        safe_eids = tl.where(valid, eids, 0)
        local_slot = tl.load(g2l_ptr + safe_eids, mask=valid, other=-1)
        local_slot = tl.where(valid & (local_slot >= 0), local_slot, sentinel_slot)
        tl.store(out_unique_e_ptr + u.to(tl.int64) * K + k_offs, local_slot, mask=k_mask)
        tl.store(out_unique_w_ptr + u.to(tl.int64) * K + k_offs, tl.where(local_slot != sentinel_slot, ws, 0.0), mask=k_mask)

    # AutoKernel Iter-3: 100% coalesced uint16 pair load (128B single transaction) + bit-shift split!
    b_start = tile_h * BLK_PER_CTA
    dst_fp4_row = out_x_fp4_ptr + u.to(tl.int64) * (hidden_size // 2)
    dst_sf_row = out_x_sf_ptr + u.to(tl.int64) * (hidden_size // 16)

    for bi in range(0, BLK_PER_CTA):
        b_idx = b_start + bi
        if b_idx < NUM_BLK128:
            scale_128 = tl.load((src_base + hidden_size + b_idx * 4).to(tl.pointer_type(tl.float32)))
            src_u16 = (src_base + b_idx * 128).to(tl.pointer_type(tl.uint16))
            grp = tl.arange(0, 8)[:, None]
            pair = tl.arange(0, 8)[None, :]
            pair_idx = grp * 8 + pair  # [8, 8] contiguous 0..63
            q_u16 = tl.load(src_u16 + pair_idx)
            q_even = (q_u16 & 0xFF).to(tl.uint8)
            q_odd = (q_u16 >> 8).to(tl.uint8)
            v_even = _e4m3fn_u8_to_f32(q_even) * scale_128
            v_odd = _e4m3fn_u8_to_f32(q_odd) * scale_128

            pair_max = tl.maximum(tl.abs(v_even), tl.abs(v_odd))
            amax_16 = tl.max(pair_max, axis=1)  # [8]

            sf_raw = (amax_16 * gscale) * (1.0 / 6.0)
            sf_u8 = _f32_to_e4m3fn_u8(sf_raw)  # [8] uint8
            sf_f32 = _e4m3fn_u8_to_f32(sf_u8)  # [8]
            inv_q = tl.where(sf_f32 > 0.0, gscale / sf_f32, 0.0)[:, None]

            n_even = _f32_to_e2m1_nibble(v_even * inv_q)
            n_odd = _f32_to_e2m1_nibble(v_odd * inv_q)
            packed = (n_even | (n_odd << 4)).to(tl.uint8)  # [8, 8]

            tl.store(dst_fp4_row + b_idx * 64 + pair_idx, packed)
            tl.store(dst_sf_row + b_idx * 8 + tl.arange(0, 8), sf_u8)


def make_synthetic_case(U: int, mode: str, *, A: int = 8, H: int = 6144, K: int = 8, E_total: int = 256, E_local: int = 32):
    dev = torch.device("cuda:0")
    wire_id = xgk.XMESH_WIRE_FP8_BLK128
    meta_ints = 1 + 2 * K
    stride = xgk.get_wire_token_stride(wire_id, H, meta_ints)

    if mode == "empty_peers":
        pt_list = [0] * A
        pt_list[0] = min(U, 8)
        pt_list[A - 1] = min(max(0, U - pt_list[0]), 8)
    elif mode == "single_peer_only":
        pt_list = [0] * A
        pt_list[A // 2] = U
    elif mode == "tail_padded":
        active_u = max(1, U // 2)
        per_a, rem = divmod(active_u, A)
        pt_list = [per_a + (1 if i < rem else 0) for i in range(A)]
    else:
        per_a, rem = divmod(U, A)
        pt_list = [per_a + (1 if i < rem else 0) for i in range(A)]

    max_cnt = max(1, max(pt_list))
    slot_bytes = max(4096, ((max_cnt * stride + 4095) // 4096) * 4096)
    recv_ring = torch.zeros((2, 1, A, slot_bytes), dtype=torch.uint8, device=dev)

    torch.manual_seed(100 + U)
    g2l = torch.full((E_total,), -1, dtype=torch.int32, device=dev)
    g2l[:E_local] = torch.arange(E_local, dtype=torch.int32, device=dev)

    for a in range(A):
        cnt = pt_list[a]
        if cnt == 0:
            continue
        if mode == "near_zero":
            x = torch.randn((cnt, H), dtype=torch.bfloat16, device=dev) * 1e-4
        elif mode == "high_dynamic":
            x = torch.randn((cnt, H), dtype=torch.bfloat16, device=dev) * 15.0
        elif mode == "sparse_outliers":
            x = torch.randn((cnt, H), dtype=torch.bfloat16, device=dev) * 0.1
            x[:, ::128] = 12.0
        else:
            x = torch.randn((cnt, H), dtype=torch.bfloat16, device=dev) * 0.25

        q_u8, sc_f32 = xgk.quantize_fp8_e4m3fn_blk128(x)
        if mode == "all_dead":
            eids = torch.randint(E_local, E_total, (cnt, K), dtype=torch.int32, device=dev)
        else:
            scores = torch.randn((cnt, E_total), device=dev)
            eids = torch.topk(scores, k=K, dim=-1).indices.to(torch.int32)
        ws = torch.softmax(torch.randn((cnt, K), dtype=torch.float32, device=dev), dim=-1)
        tok_idx = torch.arange(cnt, dtype=torch.int32, device=dev).unsqueeze(1)
        meta_i32 = torch.cat([tok_idx, eids, ws.view(torch.int32)], dim=1).contiguous()
        row_u8 = torch.cat(
            [q_u8.view(cnt, H), sc_f32.contiguous().view(torch.uint8).view(cnt, -1), meta_i32.view(torch.uint8).view(cnt, meta_ints * 4)],
            dim=1,
        ).reshape(-1)
        recv_ring[0, 0, a, : row_u8.numel()].copy_(row_u8)

    a1_gscale = torch.tensor([1.0], dtype=torch.float32, device=dev)
    if mode == "high_dynamic":
        a1_gscale = torch.tensor([0.5], dtype=torch.float32, device=dev)

    return {
        "U": U, "A": A, "H": H, "K": K, "E_total": E_total, "E_local": E_local,
        "wire_id": wire_id, "slot_bytes": slot_bytes, "stride": stride,
        "recv_ring": recv_ring,
        "pt": torch.tensor(pt_list, dtype=torch.int32, device=dev),
        "g2l": g2l,
        "a1_gscale": a1_gscale,
        # Pre-allocated ref buffers
        "ref_ux": torch.zeros((U, H), dtype=torch.bfloat16, device=dev),
        "ref_ue": torch.full((U, K), E_local, dtype=torch.int32, device=dev),
        "ref_uw": torch.zeros((U, K), dtype=torch.float32, device=dev),
        "ref_poff": torch.zeros((A,), dtype=torch.int32, device=dev),
        "ref_numu": torch.zeros((1,), dtype=torch.int32, device=dev),
        # Pre-allocated cand buffers
        "cand_fp4": torch.zeros((U, H // 2), dtype=torch.uint8, device=dev),
        "cand_sf": torch.zeros((U, H // 16), dtype=torch.uint8, device=dev),
        "cand_ue": torch.full((U, K), E_local, dtype=torch.int32, device=dev),
        "cand_uw": torch.zeros((U, K), dtype=torch.float32, device=dev),
        "cand_poff": torch.zeros((A,), dtype=torch.int32, device=dev),
    }


def run_ref(c: dict):
    xgk.xmesh_f_unpack_direct(
        c["recv_ring"], c["pt"], c["g2l"],
        mb_id=0, op_type=0, hidden_size=c["H"], top_k=c["K"],
        num_local_experts=c["E_local"], max_unique_tokens=c["U"],
        wire_dtype=c["wire_id"],
        out_unique_x=c["ref_ux"], out_unique_e=c["ref_ue"], out_unique_w=c["ref_uw"],
        out_peer_offsets=c["ref_poff"], out_num_unique=c["ref_numu"],
    )
    x_fp4, x_sf = ops.scaled_fp4_quant(c["ref_ux"], c["a1_gscale"], is_sf_swizzled_layout=False)
    return (x_fp4, x_sf.view(torch.uint8), c["ref_ue"], c["ref_uw"])


def make_run_cand(blk_per_cta: int = 8, num_warps: int = 4):
    def _run(c: dict):
        num_blk128 = c["H"] // 128
        h_tiles = (num_blk128 + blk_per_cta - 1) // blk_per_cta
        _f_unpack_direct_to_nvfp4_kernel[(c["U"], h_tiles)](
            c["recv_ring"][0, 0],
            c["pt"],
            c["g2l"],
            c["a1_gscale"],
            c["cand_fp4"],
            c["cand_sf"],
            c["cand_ue"],
            c["cand_uw"],
            c["cand_poff"],
            c["slot_bytes"],
            c["stride"],
            c["H"],
            c["E_total"],
            c["E_local"],
            c["U"],
            A_MAX=c["A"],
            K=c["K"],
            K_PAD=8,
            NUM_BLK128=num_blk128,
            BLK_PER_CTA=blk_per_cta,
            num_warps=num_warps,
        )
        return (c["cand_fp4"], c["cand_sf"], c["cand_ue"], c["cand_uw"])
    return _run


def dequant_nvfp4(fp4_u8: torch.Tensor, sf_u8: torch.Tensor, gscale: float) -> torch.Tensor:
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32, device=fp4_u8.device,
    )
    lo = lut[(fp4_u8 & 0xF).to(torch.int64)]
    hi = lut[((fp4_u8 >> 4) & 0xF).to(torch.int64)]
    vals = torch.stack([lo, hi], dim=-1).reshape(fp4_u8.shape[0], -1)  # [U, H]
    sf = sf_u8.view(torch.float8_e4m3fn).to(torch.float32).repeat_interleave(16, dim=-1)
    return vals * (sf / max(gscale, 1e-12))


def compare_outputs(ref_out, cand_out, tag: str) -> tuple[bool, str]:
    r_fp4, r_sf, r_e, r_w = ref_out
    c_fp4, c_sf, c_e, c_w = cand_out
    if not torch.equal(r_e, c_e):
        return False, f"{tag}: unique_e mismatch"
    if not torch.allclose(r_w, c_w, atol=1e-6, rtol=1e-5):
        return False, f"{tag}: unique_w mismatch max={(r_w - c_w).abs().max().item()}"
    # Compare dequantized NVFP4 tensors (allows minor FP32->BF16->FP4 vs direct FP32->FP4 tie rounding!)
    # Only compare active rows (where ref_e or any value is nonzero)
    dq_r = dequant_nvfp4(r_fp4, r_sf, 1.0)
    dq_c = dequant_nvfp4(c_fp4, c_sf, 1.0)
    norm_r = dq_r.norm().item()
    if norm_r < 1e-6:
        ok = dq_c.abs().max().item() < 1e-4
        return ok, f"zero_norm max_c={dq_c.abs().max().item():.2e}"
    cos = torch.nn.functional.cosine_similarity(dq_r.flatten(), dq_c.flatten(), dim=0).item()
    sf_exact = (r_sf == c_sf).float().mean().item()
    fp4_exact = (r_fp4 == c_fp4).float().mean().item()
    ok = cos >= 0.998
    return ok, f"cos={cos:.6f} sf_eq={sf_exact:.3f} fp4_eq={fp4_exact:.3f}"


def main():
    # AutoKernel Iter-4: w=1 (zero cross-warp sync!) across blk=2,3,4,6
    for blk, nw in [(2, 1), (3, 1), (4, 1), (6, 1)]:
        rep = run_five_stage_harness(
            kernel_name=f"xmesh_f_unpack_direct_to_nvfp4_v2(blk={blk},w={nw})",
            make_case=make_synthetic_case,
            run_ref=run_ref,
            run_cand=make_run_cand(blk, nw),
            compare_outputs=compare_outputs,
        )
        print_report(rep)
        if not rep.all_passed:
            break


if __name__ == "__main__":
    main()
