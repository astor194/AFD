# SPDX-License-Identifier: Apache-2.0
"""Unit tests for P1 non-invasive AFD runtime patches (`afd_p1_patches.py`)."""
from __future__ import annotations
import os as _os, sys as _sys
_REPO_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..'))
for _sub in ('overlay', 'routing', 'xmesh', 'bridge', 'kernels', 'tests'):
    _p = _os.path.join(_REPO_ROOT, _sub)
    if _os.path.isdir(_p) and _p not in _sys.path:
        _sys.path.insert(0, _p)

import sys
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pytest

CODE_DIR = Path(__file__).resolve().parent.parent / "overlay"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import afd_p1_patches as p1  # noqa: E402


def test_patch_fp8_nvfp4_payload_unlocks_settings_connector_and_experts():
    class FakeGPUFFNConfig:
        def __init__(self, payload_format: str, rewrap_proxy: bool = False):
            self.rewrap_proxy = rewrap_proxy
            self.connector_extra_config = MappingProxyType({"payload_format": payload_format})
            self.__post_init__()

        def __post_init__(self) -> None:
            fmt = self.connector_extra_config.get("payload_format", "bf16")
            if fmt != "bf16":
                raise ValueError(f"GPU standalone FFN supports only payload_format='bf16', got {fmt!r}")
            if self.rewrap_proxy:
                # Simulate upstream __post_init__ re-wrapping connector_extra_config
                object.__setattr__(
                    self,
                    "connector_extra_config",
                    MappingProxyType(dict(self.connector_extra_config)),
                )

    settings_mod = SimpleNamespace(BF16_PAYLOAD="bf16", GPUFFNConfig=FakeGPUFFNConfig)
    connector_mod = SimpleNamespace(
        FP8_PAYLOAD="fp8_block128_fp32",
        PAYLOAD_ALLOWED_WEIGHT_FORMATS={
            "bf16": frozenset({"bf16", "nvfp4_vllm_cutlass_w4a4", "nvfp4_flashinfer_cutedsl_w4a4"}),
            "fp8_block128_fp32": frozenset({"fp8_block128"}),
        },
    )

    class FakeNvFp4Weights:
        pass

    dequant_calls = []
    expert_calls = []

    class FakeTensor:
        def __init__(self, dtype):
            self.dtype = dtype

        def to(self, target_dtype):
            return FakeTensor(target_dtype)

    class FakeDeepEPM2NExperts:
        def __call__(self, recv_x, recv_scale, recv_topk_weights, recv_count_psum, weights, out=None):
            expert_calls.append((recv_x.dtype, recv_scale is None))
            if recv_x.dtype != "bfloat16":
                raise ValueError("expected bf16 after dequant")
            return "ok"

    # Mock torch minimally for patched_experts_call
    fake_torch = SimpleNamespace(bfloat16="bfloat16")
    sys_torch = sys.modules.get("torch")
    sys.modules["torch"] = fake_torch  # type: ignore[assignment]
    try:
        experts_mod = SimpleNamespace(FP8_DTYPE="float8_e4m3fn", DeepEPM2NExperts=FakeDeepEPM2NExperts)
        nvfp4_mod = SimpleNamespace(
            NVFP4_WEIGHT_FORMATS=frozenset({"nvfp4_vllm_cutlass_w4a4", "nvfp4_flashinfer_cutedsl_w4a4"}),
            NvFp4ExpertWeights=FakeNvFp4Weights,
            run_nvfp4_experts=lambda *a, **kw: None,
        )
        fp8_quant_mod = SimpleNamespace(
            dequantize_fp8_rows=lambda x, s: dequant_calls.append((x.dtype, s)) or FakeTensor("float32")
        )

        # Before patch: fp8_block128_fp32 fails in GPUFFNConfig
        with pytest.raises(ValueError, match="payload_format='bf16'"):
            FakeGPUFFNConfig("fp8_block128_fp32")

        assert p1.patch_fp8_nvfp4_payload(
            settings_mod=settings_mod,
            connector_mod=connector_mod,
            experts_mod=experts_mod,
            nvfp4_mod=nvfp4_mod,
            fp8_quant_mod=fp8_quant_mod,
        ) is True
        # Idempotent
        assert p1.patch_fp8_nvfp4_payload(
            settings_mod=settings_mod,
            connector_mod=connector_mod,
            experts_mod=experts_mod,
            nvfp4_mod=nvfp4_mod,
            fp8_quant_mod=fp8_quant_mod,
        ) is False

        cfg = FakeGPUFFNConfig("fp8_block128_fp32")
        assert cfg.connector_extra_config["payload_format"] == "fp8_block128_fp32"
        assert isinstance(cfg.connector_extra_config, MappingProxyType)

        cfg_rewrap = FakeGPUFFNConfig("fp8_block128_fp32", rewrap_proxy=True)
        assert cfg_rewrap.connector_extra_config["payload_format"] == "fp8_block128_fp32"
        assert isinstance(cfg_rewrap.connector_extra_config, MappingProxyType)
        assert "nvfp4_flashinfer_cutedsl_w4a4" in connector_mod.PAYLOAD_ALLOWED_WEIGHT_FORMATS["fp8_block128_fp32"]

        res = FakeDeepEPM2NExperts()(
            FakeTensor("float8_e4m3fn"),
            "scale",
            None,
            None,
            FakeNvFp4Weights(),
        )
        assert res == "ok"
        assert dequant_calls == [("float8_e4m3fn", "scale")]
        assert expert_calls == [("bfloat16", True)]
    finally:
        if sys_torch is not None:
            sys.modules["torch"] = sys_torch
        else:
            sys.modules.pop("torch", None)


def test_patch_flashinfer_cutlass_ep_and_v2_mtp(monkeypatch):
    seen_kwargs = []
    nvfp4_mod = SimpleNamespace(
        flashinfer_cutlass_fused_moe=lambda **kw: seen_kwargs.append(kw)
    )
    assert p1.patch_flashinfer_cutlass_ep(nvfp4_mod=nvfp4_mod) is True
    nvfp4_mod.flashinfer_cutlass_fused_moe(ep_size=2, ep_rank=0, tp_size=1)
    assert seen_kwargs == [{"ep_size": 1, "ep_rank": 0, "tp_size": 1}]

    class FakeSpecConfig:
        def __init__(self, method="mtp", draft_sample_method="greedy", rejection_sample_method="standard"):
            self.method = method
            self.draft_sample_method = draft_sample_method
            self.rejection_sample_method = rejection_sample_method
            self.__post_init__()

        def __post_init__(self):
            pass

    class FakeARSpeculator:
        def __init__(self):
            self.vllm_config = SimpleNamespace()
            self.device = "cuda:0"
            self.supports_decode_metadata_update = False
            self.decode_cudagraph_manager = None

        def init_cudagraph_manager(self, mode):
            self.decode_cudagraph_manager = ("mgr", mode)

    spec_mod = SimpleNamespace(SpeculativeConfig=FakeSpecConfig)
    ar_mod = SimpleNamespace(
        TargetDependentARSpeculator=FakeARSpeculator,
        SpeculatorCudaGraphManager=lambda vc, dev, mode, decode_query_len=1: ("eager_mgr", mode),
    )

    monkeypatch.setenv("AFD_MTP_DRAFT_METHOD", "probabilistic")
    monkeypatch.setenv("AFD_MTP_REJECTION_METHOD", "block")
    assert p1.patch_v2_mtp_acceptance(speculative_mod=spec_mod, target_ar_mod=ar_mod) is True

    cfg = FakeSpecConfig(method="mtp")
    assert cfg.draft_sample_method == "probabilistic"
    assert cfg.rejection_sample_method == "block"
