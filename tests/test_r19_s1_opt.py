"""Unit & contract tests for R19 S=1 Attention-side critical-path optimizations.

Covers:
  - Step 1A: xmesh_a_combine_scatter_add fused (combine_scale * routed + residual) on NumPy/Torch
  - Step 1B: r19_dsa_ops metadata/safety checks & HIP source invariants
  - Step 2 & B2: r19_attn_ops inference-mode _safe_version guard, cache contract & HIP source invariants
  - Step 3A: sitecustomize combine-epilogue hook export & RCCL DDA defaults in start_a_vllm.sh
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
for _sub in ("bridge", "kernels", "xmesh", "overlay"):
    _p = str(REPO_ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)


def test_r19_step1a_combine_scale_and_residual_numpy() -> None:
    import xmesh_graph_kernels as xgk

    B_max, H, F, K, E = 8, 256, 4, 4, 16
    rng = np.random.default_rng(19)
    residual = rng.standard_normal((B_max, H)).astype(np.float32)
    topk_ids = rng.integers(0, E, size=(B_max, K), dtype=np.int32)
    e2f = np.arange(E, dtype=np.int32) % F

    # Build synthetic recv buffer with known per-peer token vectors in BF16 wire format
    tok_stride = xgk.get_wire_token_stride(xgk.XMESH_WIRE_BF16, H)
    recv_ring = np.zeros((1, F, B_max * tok_stride), dtype=np.uint8)
    peer_tokens = np.zeros((F,), dtype=np.int32)
    tok_to_peer_pos = np.full((B_max, F), -1, dtype=np.int32)

    expected_routed = np.zeros((B_max, H), dtype=np.float32)
    for f in range(F):
        pos = 0
        for t in range(B_max):
            if np.any(e2f[topk_ids[t]] == f):
                tok_to_peer_pos[t, f] = pos
                vec = ((t + 1) * 0.1 + (f + 1) * 0.05) * np.ones((H,), dtype=np.float32)
                vec_u16 = xgk._np_f32_to_bf16_u16(vec)
                recv_ring[0, f, pos * tok_stride : (pos + 1) * tok_stride] = vec_u16.view(np.uint8)
                expected_routed[t] += xgk._np_bf16_u16_to_f32(vec_u16)
                pos += 1
        peer_tokens[f] = pos

    scale = 2.5
    out_fused = np.zeros((B_max, H), dtype=np.float32)
    xgk.xmesh_a_combine_scatter_add(
        recv_ring,
        peer_tokens,
        tok_to_peer_pos,
        out_fused,
        residual=residual,
        combine_scale=scale,
        mb_id=0,
        wire_dtype=xgk.XMESH_WIRE_BF16,
        zero_init=True,
    )
    expected = residual + scale * expected_routed
    np.testing.assert_allclose(out_fused, expected, rtol=1e-4, atol=1e-4)

    # Also verify non-zero_init path (in-place accumulation onto out_residual)
    out_accum = residual.copy()
    xgk.xmesh_a_combine_scatter_add(
        recv_ring,
        peer_tokens,
        tok_to_peer_pos,
        out_accum,
        combine_scale=scale,
        mb_id=0,
        wire_dtype=xgk.XMESH_WIRE_BF16,
        zero_init=False,
    )
    np.testing.assert_allclose(out_accum, expected, rtol=1e-4, atol=1e-4)


def test_r19_step1a_combine_scale_and_residual_torch_cpu() -> None:
    torch = pytest.importorskip("torch")
    import xmesh_graph_kernels as xgk

    B_max, H, F = 6, 256, 4
    tok_stride = xgk.get_wire_token_stride(xgk.XMESH_WIRE_BF16, H)
    recv_ring = torch.zeros((1, F, B_max * tok_stride), dtype=torch.uint8)
    peer_tokens = torch.zeros((F,), dtype=torch.int32)
    tok_to_peer_pos = torch.full((B_max, F), -1, dtype=torch.int32)

    torch.manual_seed(19)
    residual = torch.randn((B_max, H), dtype=torch.bfloat16)
    expected_routed = torch.zeros((B_max, H), dtype=torch.float32)
    for f in range(F):
        pos = 0
        for t in range(B_max):
            if (t + f) % 2 == 0:
                tok_to_peer_pos[t, f] = pos
                vec = torch.randn((H,), dtype=torch.bfloat16)
                recv_ring[0, f, pos * tok_stride : (pos + 1) * tok_stride] = vec.view(torch.uint8)
                expected_routed[t] += vec.float()
                pos += 1
        peer_tokens[f] = pos

    out = torch.empty((B_max, H), dtype=torch.bfloat16)
    xgk.xmesh_a_combine_scatter_add(
        recv_ring,
        peer_tokens,
        tok_to_peer_pos,
        out,
        residual=residual,
        combine_scale=2.5,
        mb_id=0,
        wire_dtype=xgk.XMESH_WIRE_BF16,
        zero_init=True,
    )
    ref = (residual.float() + 2.5 * expected_routed).to(torch.bfloat16)
    assert torch.allclose(out.float(), ref.float(), atol=1e-2, rtol=1e-2)


def test_r19_dsa_and_attn_ops_source_and_cpu_safety() -> None:
    import r19_attn_ops
    import r19_dsa_ops

    dsa_hip = (REPO_ROOT / "kernels" / "r19_dsa_ops_gfx942.hip").read_text(encoding="utf-8")
    attn_hip = (REPO_ROOT / "kernels" / "r19_attn_ops_gfx942.hip").read_text(encoding="utf-8")

    # Step 1B: CDNA3 MFMA flat_shared_k_mqa + 304-CU V4 Exact Top-2048 kernels present
    assert "flat_shared_k_mqa_kernel" in dsa_hip
    assert "topk2048_304cu" in dsa_hip
    assert "amdgcn_mfma" in dsa_hip

    # Step 2 + Option B2: fused attention glue & DualRMSNorm+FP8G128 kernels present
    assert "fused_decode_concat_quant_fp8" in attn_hip
    assert "fused_indexer_qk_prep" in attn_hip
    assert "fused_dual_rms_norm_quant_fp8" in attn_hip
    assert "240.0f" in attn_hip  # gfx942 group_fp8_quant scale constant

    # Non-gfx942 host safety: load_ext must cleanly return None without raising
    if not r19_dsa_ops.is_gfx942_rocm():
        assert r19_dsa_ops.load_ext(fail_fast=False) is None
    if not r19_attn_ops.is_gfx942_rocm():
        assert r19_attn_ops.load_ext(fail_fast=False) is None


def test_r19_attn_ops_safe_version_contract() -> None:
    """Verify _safe_version never reads ._version on inference-mode tensors (works w/ or w/o torch)."""
    import r19_attn_ops

    class _FakeNormalTensor:
        def __init__(self, ver: int) -> None:
            self._version = ver

        def is_inference(self) -> bool:
            return False

    class _FakeInferenceTensor:
        def is_inference(self) -> bool:
            return True

        @property
        def _version(self) -> int:
            raise RuntimeError("Inference tensors do not track version counter.")

    assert r19_attn_ops._safe_version(_FakeNormalTensor(7)) == 7
    assert r19_attn_ops._safe_version(_FakeInferenceTensor()) is None


def test_r19_attn_ops_safe_version_torch_inference_mode() -> None:
    torch = pytest.importorskip("torch")
    import r19_attn_ops

    normal = torch.ones((4, 8), dtype=torch.bfloat16)
    v0 = r19_attn_ops._safe_version(normal)
    assert isinstance(v0, int)
    normal.add_(1.0)
    assert r19_attn_ops._safe_version(normal) > v0

    with torch.inference_mode():
        inf_t = torch.ones((4, 8), dtype=torch.bfloat16)
        assert inf_t.is_inference()
        assert r19_attn_ops._safe_version(inf_t) is None


def test_r19_sitecustomize_and_launch_defaults() -> None:
    import sitecustomize

    assert callable(getattr(sitecustomize, "install_r19_combine_epilogue_fusion", None))
    old = os.environ.get("XMESH_R19_FUSE_COMBINE")
    try:
        os.environ["XMESH_R19_FUSE_COMBINE"] = "0"
        assert sitecustomize.install_r19_combine_epilogue_fusion() is False
    finally:
        if old is None:
            os.environ.pop("XMESH_R19_FUSE_COMBINE", None)
        else:
            os.environ["XMESH_R19_FUSE_COMBINE"] = old

    start_a = (REPO_ROOT / "bridge" / "e2e" / "start_a_vllm.sh").read_text(encoding="utf-8")
    assert "RCCL_DDA_THRESHOLD" in start_a
    assert "RCCL_DIRECT_REDUCE_SCATTER_THRESHOLD" in start_a
    assert "RCCL_DIRECT_ALLGATHER_THRESHOLD" in start_a
