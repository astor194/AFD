#!/usr/bin/env python3
"""
Track A (AFD-AutoKernel): 5-Stage Correctness + CUDAGraph Benchmark for
`xmesh_f_pack_combine_direct_v2` (dense 2D grid + hardware FP8 E4M3FN cast on CUDA).
"""
from __future__ import annotations

import sys
from pathlib import Path
import torch

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
REPO_ROOT = THIS_DIR.parent
if (REPO_ROOT / "kernels").is_dir():
    sys.path.insert(0, str(REPO_ROOT / "kernels"))

import xmesh_graph_kernels as xgk
from harness_5stage import print_report, run_five_stage_harness


def make_pack_case(U: int, mode: str, *, A: int = 8, H: int = 6144):
    dev = torch.device("cuda:0")
    wire_id = xgk.XMESH_WIRE_FP8_BLK128
    stride = xgk.get_wire_token_stride(wire_id, H, meta_ints_per_token=0)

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

    pt = torch.tensor(pt_list, dtype=torch.int32, device=dev)
    po = torch.cumsum(pt, dim=0) - pt
    max_cnt = max(1, max(pt_list))
    slot_bytes = max(4096, ((max_cnt * stride + 4095) // 4096) * 4096)

    torch.manual_seed(200 + U)
    if mode == "near_zero":
        ru = torch.randn((U, H), dtype=torch.bfloat16, device=dev) * 1e-4
    elif mode == "high_dynamic":
        ru = torch.randn((U, H), dtype=torch.bfloat16, device=dev) * 20.0
    elif mode == "sparse_outliers":
        ru = torch.randn((U, H), dtype=torch.bfloat16, device=dev) * 0.1
        ru[:, ::128] = 15.0
    elif mode == "all_dead":
        ru = torch.zeros((U, H), dtype=torch.bfloat16, device=dev)
    else:
        ru = torch.randn((U, H), dtype=torch.bfloat16, device=dev) * 0.35

    return {
        "U": U,
        "A": A,
        "H": H,
        "wire_id": wire_id,
        "stride": stride,
        "pt": pt,
        "po": po,
        "pt_list": pt_list,
        "ru": ru.contiguous(),
        "ref_send": torch.zeros((1, A, slot_bytes), dtype=torch.uint8, device=dev),
        "cand_send": torch.zeros((1, A, slot_bytes), dtype=torch.uint8, device=dev),
        "ref_pnb": torch.zeros((A,), dtype=torch.int64, device=dev),
        "cand_pnb": torch.zeros((A,), dtype=torch.int64, device=dev),
    }


def run_ref(c: dict):
    xgk.xmesh_f_pack_combine_direct(
        c["ru"],
        c["pt"],
        c["po"],
        c["ref_send"],
        mb_id=0,
        wire_dtype=c["wire_id"],
        out_peer_nbytes=c["ref_pnb"],
        skip_nbytes_compute=True,
    )
    return (c["ref_send"][0], c["pt"])


def make_run_cand(blk_per_cta: int = 6, num_warps: int = 1):
    def _run(c: dict):
        xgk.xmesh_f_pack_combine_direct_v2(
            c["ru"],
            c["pt"],
            c["po"],
            c["cand_send"],
            mb_id=0,
            wire_dtype=c["wire_id"],
            out_peer_nbytes=c["cand_pnb"],
            blk_per_cta=blk_per_cta,
            num_warps=num_warps,
            skip_nbytes_compute=True,
        )
        return (c["cand_send"][0], c["pt"])
    return _run


def _dequant_peer_slots(send_buf: torch.Tensor, pt_list: list[int], stride: int, H: int) -> torch.Tensor:
    rows = []
    for a, cnt in enumerate(pt_list):
        if cnt <= 0:
            continue
        raw = send_buf[a, : cnt * stride].view(cnt, stride)
        q_u8 = raw[:, :H]
        sc_f32 = raw[:, H:].contiguous().view(torch.float32)
        rows.append(xgk.dequantize_fp8_e4m3fn_blk128(q_u8, sc_f32))
    if not rows:
        return torch.zeros((1, H), dtype=torch.float32, device=send_buf.device)
    return torch.cat(rows, dim=0)


def compare_outputs(ref_out, cand_out, tag: str) -> tuple[bool, str]:
    r_buf, pt_t = ref_out
    c_buf, _ = cand_out
    pt_list = [int(x) for x in pt_t.tolist()]
    H = 6144
    stride = xgk.get_wire_token_stride(xgk.XMESH_WIRE_FP8_BLK128, H, meta_ints_per_token=0)
    dq_r = _dequant_peer_slots(r_buf, pt_list, stride, H)
    dq_c = _dequant_peer_slots(c_buf, pt_list, stride, H)
    norm_r = dq_r.norm().item()
    if norm_r < 1e-6:
        ok = dq_c.abs().max().item() < 1e-4
        return ok, f"zero_norm max_c={dq_c.abs().max().item():.2e}"
    cos = torch.nn.functional.cosine_similarity(dq_r.flatten(), dq_c.flatten(), dim=0).item()
    max_diff = (dq_r - dq_c).abs().max().item()
    exact_bytes = 0.0
    total_bytes = 0
    for a, cnt in enumerate(pt_list):
        if cnt > 0:
            n = cnt * stride
            exact_bytes += float((r_buf[a, :n] == c_buf[a, :n]).sum().item())
            total_bytes += n
    byte_eq = exact_bytes / max(1, total_bytes)
    ok = cos >= 0.9995
    return ok, f"cos={cos:.6f} byte_eq={byte_eq:.4f} max_diff={max_diff:.2e}"


def main():
    for blk, nw in [(2, 1), (4, 1), (6, 1), (8, 1), (6, 2)]:
        rep = run_five_stage_harness(
            kernel_name=f"xmesh_f_pack_combine_direct_v2(blk={blk},w={nw})",
            make_case=make_pack_case,
            run_ref=run_ref,
            run_cand=make_run_cand(blk, nw),
            compare_outputs=compare_outputs,
        )
        print_report(rep)
        if not rep.all_passed:
            break


if __name__ == "__main__":
    main()
