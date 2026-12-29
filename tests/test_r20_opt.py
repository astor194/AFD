"""Unit & contract tests for R20 optimizations (Opt A native handshake, Opt B FP8 LM Head, Opt C sm_100a F-glue)."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
for _sub in ("bridge", "kernels", "xmesh", "overlay"):
    _p = str(REPO_ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)


def test_r20_opt_a_doorbell_toggle_and_source_invariants(monkeypatch) -> None:
    import r20_doorbell_ops
    import xmesh_graph_kernels

    monkeypatch.delenv("XMESH_R20_NATIVE_DOORBELL", raising=False)
    assert r20_doorbell_ops.is_native_doorbell_enabled() is True
    for off in ("0", "false", "no", "off", "FALSE"):
        monkeypatch.setenv("XMESH_R20_NATIVE_DOORBELL", off)
        assert r20_doorbell_ops.is_native_doorbell_enabled() is False
    monkeypatch.setenv("XMESH_R20_NATIVE_DOORBELL", "1")
    assert r20_doorbell_ops.is_native_doorbell_enabled() is True

    cu_src = (REPO_ROOT / "kernels" / "r20_doorbell_ops.cu").read_text(encoding="utf-8")
    assert "ld.acquire.sys.global.u32" in cu_src
    assert "st.release.sys.global.u32" in cu_src
    assert "__HIP_MEMORY_SCOPE_SYSTEM" in cu_src
    fn_pos = cu_src.index("xmesh_ring_doorbell_native_kernel")
    fence_pos = cu_src.index("__threadfence_system()", fn_pos)
    sync_pos = cu_src.index("__syncthreads()", fn_pos)
    assert fence_pos < sync_pos, "__threadfence_system() must run on all lanes BEFORE __syncthreads()"
    assert "0x3FFFFFFFu" in cu_src

    assert xmesh_graph_kernels._get_r20_doorbell_ops() is r20_doorbell_ops
    assert hasattr(r20_doorbell_ops, "load_ext")


def test_r20_opt_b_fp8_lmhead_modes_and_noop(monkeypatch) -> None:
    import r20_lmhead_ops

    monkeypatch.delenv("XMESH_R20_FP8_LM_HEAD", raising=False)
    assert r20_lmhead_ops.get_fp8_lmhead_mode() == "all"

    for v in ("0", "false", "off", "none", ""):
        monkeypatch.setenv("XMESH_R20_FP8_LM_HEAD", v)
        assert r20_lmhead_ops.get_fp8_lmhead_mode() == "off"

    for v in ("mtp", "draft", "mtp_only", "MTP"):
        monkeypatch.setenv("XMESH_R20_FP8_LM_HEAD", v)
        assert r20_lmhead_ops.get_fp8_lmhead_mode() == "mtp"

    for v in ("all", "1", "true", "on"):
        monkeypatch.setenv("XMESH_R20_FP8_LM_HEAD", v)
        assert r20_lmhead_ops.get_fp8_lmhead_mode() == "all"

    monkeypatch.setenv("XMESH_R20_FP8_LM_HEAD", "all")
    res = r20_lmhead_ops.install_runtime_hooks()
    assert res["mode"] == "all"
    assert res["patched"] is False


def test_r20_opt_c_sm100_f_glue_toggle_and_source_invariants(monkeypatch) -> None:
    import r20_sm100_f_ops
    import xmesh_graph_kernels

    monkeypatch.delenv("XMESH_R20_NATIVE_F_GLUE", raising=False)
    assert r20_sm100_f_ops.is_native_f_glue_enabled() is True
    for off in ("0", "false", "no", "off"):
        monkeypatch.setenv("XMESH_R20_NATIVE_F_GLUE", off)
        assert r20_sm100_f_ops.is_native_f_glue_enabled() is False
    monkeypatch.setenv("XMESH_R20_NATIVE_F_GLUE", "1")
    assert r20_sm100_f_ops.is_native_f_glue_enabled() is True

    cu_src = (REPO_ROOT / "kernels" / "r20_sm100_f_ops.cu").read_text(encoding="utf-8")
    assert "cvt.rn.satfinite.e2m1x2.f32" in cu_src
    assert "cvt.rn.satfinite.e4m3x2.f32" in cu_src
    assert "__shfl_xor_sync" in cu_src
    assert xmesh_graph_kernels._get_r20_sm100_f_ops() is r20_sm100_f_ops
