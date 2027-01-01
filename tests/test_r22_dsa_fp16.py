#!/usr/bin/env python3
"""Unit & L1 verification for R22 Track 2 FP16 DSA Indexer (both flat next_n=1 and native next_n=4).

Run on CDNA3 (gfx942):
  python3 test_r22_dsa_fp16.py
Also safe to import/collect under CPU pytest (GPU tests skipped cleanly when not on gfx942).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_KERNELS = Path(__file__).resolve().parent.parent / "kernels"
if str(_KERNELS) not in sys.path:
    sys.path.insert(0, str(_KERNELS))

import r19_dsa_ops


def test_r22_fp16_guard_and_handshake_logic_cpu():
    """Pure CPU metadata tests (no GPU or torch required)."""
    import types

    fake_f32 = object()
    fake_bf16 = object()
    had_torch = "torch" in sys.modules
    if not had_torch:
        sys.modules["torch"] = types.SimpleNamespace(float32=fake_f32, bfloat16=fake_bf16)
    try:
        import torch

        class FakeTensor:
            def __init__(self, shape, strides, dtype, ptr=0x10000):
                self.shape = shape
                self._strides = strides
                self.dtype = dtype
                self._ptr = ptr

            def dim(self):
                return len(self.shape)

            def stride(self, i):
                return self._strides[i]

            def data_ptr(self):
                return self._ptr

        ok = FakeTensor((16, 737280), (737280, 1), torch.float32)
        assert r19_dsa_ops.can_use_r22_fp16_dsa(ok, 16, 737280) is True
        assert r19_dsa_ops.can_use_r22_fp16_dsa(ok, 16, 2048, min_len=4096) is False
        bad_align = FakeTensor((16, 4100), (4100, 1), torch.float32)
        assert r19_dsa_ops.can_use_r22_fp16_dsa(bad_align, 16, 4100) is False
        bad_dtype = FakeTensor((16, 737280), (737280, 1), torch.bfloat16)
        assert r19_dsa_ops.can_use_r22_fp16_dsa(bad_dtype, 16, 737280) is False
    finally:
        if not had_torch:
            sys.modules.pop("torch", None)


def _bench_graph(fn, warmup=6, iters=30):
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        g.replay()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters


def test_r22_fp16_dsa_gfx942_accuracy_and_speed():
    import pytest
    if not r19_dsa_ops.is_gfx942_rocm():
        pytest.skip("Requires ROCm gfx942 GPU")
    run_gpu_suite()


def run_gpu_suite():
    import torch

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    ext = r19_dsa_ops.load_ext(fail_fast=True)
    assert hasattr(ext, "flat_shared_k_mqa_preshuffle_fp16")
    assert hasattr(ext, "nextn4_shared_k_mqa_preshuffle_fp16")
    assert hasattr(ext, "topk2048_304cu_decode_fp16")

    B, H, D, BS = 4, 32, 128, 64
    max_model_len = 737280
    max_blks = max_model_len // BS
    total_blks = B * max_blks + 16

    torch.manual_seed(42)
    kv_cache = torch.empty((total_blks, BS, D + 4), dtype=torch.uint8, device=device)
    kv_flat = kv_cache.view(total_blks, -1)
    kv_val = kv_flat[:, : BS * D].view(torch.float8_e4m3fnuz)
    kv_val.copy_((torch.randn((total_blks, BS * D), device=device, dtype=torch.float16) * 0.5).to(torch.float8_e4m3fnuz))
    kv_scale = kv_flat[:, BS * D :].view(torch.float32)
    kv_scale.fill_(0.05)

    out_logits_ref = torch.empty((16, max_model_len), dtype=torch.float32, device=device)
    out_logits_opt = torch.empty((16, max_model_len), dtype=torch.float32, device=device)
    out_idx_ref = torch.empty((16, 2048), dtype=torch.int32, device=device)
    out_idx_opt = torch.empty((16, 2048), dtype=torch.int32, device=device)

    for mode in ("flat_nextn1", "native_nextn4"):
        for seq_len in (1024, 4096, 65536, 725984):
            if mode == "native_nextn4":
                q_fp8 = (torch.randn((B, 4, H, D), device=device, dtype=torch.float16) * 0.5).to(torch.float8_e4m3fnuz)
                weights = torch.randn((B, 4, H), device=device, dtype=torch.float32).abs()
                block_tables = torch.arange(B * max_blks, dtype=torch.int32, device=device).view(B, max_blks)
                ctx_lens = torch.full((B,), seq_len, dtype=torch.int32, device=device)
                next_n = 4
            else:
                q_fp8 = (torch.randn((16, 1, H, D), device=device, dtype=torch.float16) * 0.5).to(torch.float8_e4m3fnuz)
                weights = torch.randn((16, H), device=device, dtype=torch.float32).abs()
                bt_base = torch.arange(B * max_blks, dtype=torch.int32, device=device).view(B, max_blks)
                block_tables = bt_base.repeat_interleave(4, dim=0).contiguous()
                ctx_lens = torch.tensor(
                    [seq_len - 3 + (i % 4) for i in range(16)], dtype=torch.int32, device=device
                )
                next_n = 1

            # Verify FP32 vs FP16 in-place scratch + handshake
            def run_fp32():
                assert r19_dsa_ops.nextn4_shared_k_paged_mqa(
                    q_fp8, kv_cache, weights, out_logits_ref, ctx_lens, block_tables, max_model_len, use_fp16=False
                )
                assert r19_dsa_ops.topk2048_304cu_decode(out_logits_ref, next_n, ctx_lens, out_idx_ref, 2048)

            def run_fp16():
                assert r19_dsa_ops.nextn4_shared_k_paged_mqa(
                    q_fp8, kv_cache, weights, out_logits_opt, ctx_lens, block_tables, max_model_len, use_fp16=True
                )
                assert r19_dsa_ops.topk2048_304cu_decode(out_logits_opt, next_n, ctx_lens, out_idx_opt, 2048)

            run_fp32()
            run_fp16()
            torch.cuda.synchronize()

            if seq_len <= 2048:
                assert torch.equal(out_idx_ref, out_idx_opt), f"Short-seq mismatch at {mode} len={seq_len}"
                ov_pct = 100.0
                min_ov = 2048
            else:
                overlaps = [
                    len(set(out_idx_ref[r].cpu().tolist()) & set(out_idx_opt[r].cpu().tolist()))
                    for r in range(16)
                ]
                min_ov = min(overlaps)
                ov_pct = sum(overlaps) / (16 * 2048) * 100.0
                assert ov_pct >= 99.7, f"Low overlap {ov_pct:.3f}% at {mode} len={seq_len}"

            # Check no invalid/OOB indices
            max_idx = int(out_idx_opt.max().item())
            min_idx = int(out_idx_opt.min().item())
            assert max_idx < seq_len, f"OOB max_idx={max_idx} >= {seq_len}"
            if seq_len > 2048:
                assert min_idx >= 0, f"Unexpected -1 index at len={seq_len}"

            us_fp32 = _bench_graph(run_fp32)
            us_fp16 = _bench_graph(run_fp16)
            delta_22l = (us_fp32 - us_fp16) * 22.0 / 1000.0
            print(
                f"[{mode:13s} len={seq_len:6d}] overlap={ov_pct:6.3f}% (min={min_ov:4d}) | "
                f"FP32={us_fp32:6.2f} us -> FP16={us_fp16:6.2f} us | Δ22L={delta_22l:+.2f} ms",
                flush=True,
            )


if __name__ == "__main__":
    test_r22_fp16_guard_and_handshake_logic_cpu()
    if r19_dsa_ops.is_gfx942_rocm():
        run_gpu_suite()
    else:
        print("CPU tests PASSED (no gfx942 GPU)")
