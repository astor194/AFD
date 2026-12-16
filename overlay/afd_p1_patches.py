# SPDX-License-Identifier: Apache-2.0
"""Non-invasive runtime patches for Campaign 2 (Scheme A: 2P ROCm-Accelerator + 1D CUDA-Accelerator AFD).

All patches are strictly gated by environment variables so baseline behavior
remains untouched unless explicitly enabled:

1. `AFD_UNLOCK_FP8_NVFP4=1`:
   - Relaxes `GPUFFNConfig.__post_init__` (`settings.py:61-66`) to allow
     `payload_format="fp8_block128_fp32"` alongside `"bf16"`.
   - Extends `PAYLOAD_ALLOWED_WEIGHT_FORMATS["fp8_block128_fp32"]`
     (`deepep_m2n/connector.py:160-163`) to include `NVFP4_WEIGHT_FORMATS`.
   - Patches `DeepEPM2NExperts.__call__` & `run_nvfp4_experts` to accept
     FP8 (`e4m3fn`) rows + fp32 block-128 scales from DeepEP and dequantize to
     BF16 on FFN right before NVFP4 quantization/GEMM, halving Attention<->FFN
     dispatch wire traffic.

2. `AFD_FIX_FI_CUTLASS_EP=1`:
   - Fixes the hardcoded `ep_size=2, ep_rank=0` in `nvfp4_experts.py:295-298`
     for `NvFp4MoeBackend.FLASHINFER_CUTLASS` when local experts are already
     pre-sliced by DeepEP M2N (`ep_size=1, ep_rank=0`). Note: for SM100
     SM100 routed-experts FFN, `--moe-backend flashinfer_cutedsl` already works
     natively without routing coupling, whereas `flashinfer_trtllm` is
     monolithic routing+MoE (`trtllm_fp4_block_scale_moe`) and cannot accept
     DeepEP pre-routed `recv_count_psum`.

3. `AFD_MTP_FIX=1` (and optional `AFD_MTP_DRAFT_METHOD=probabilistic` /
   `AFD_MTP_REJECTION_METHOD=block` / `AFD_MTP_EAGER_DRAFT_DECODE=1`):
   - Mitigates the V2 runner MTP acceptance drop (`2.29` vs V1 `2.48` at
     GLM-5.3's default `temperature=1.0, top_p=0.95`) by enabling probabilistic
     draft sampling (or block verification) and optionally disabling stale
     FULL-graph draft decode replay under `FLASHMLA_SPARSE`
     (`supports_decode_metadata_update=False`).
"""
from __future__ import annotations

import logging
import os
from types import MappingProxyType
from typing import Any

logger = logging.getLogger(__name__)

_ENV_UNLOCK_FP8_NVFP4 = "AFD_UNLOCK_FP8_NVFP4"
_ENV_FIX_FI_CUTLASS_EP = "AFD_FIX_FI_CUTLASS_EP"
_ENV_MTP_FIX = "AFD_MTP_FIX"
_ENV_MTP_DRAFT_METHOD = "AFD_MTP_DRAFT_METHOD"
_ENV_MTP_REJECTION_METHOD = "AFD_MTP_REJECTION_METHOD"
_ENV_MTP_EAGER_DRAFT_DECODE = "AFD_MTP_EAGER_DRAFT_DECODE"

_MARKER_FP8 = "_afd_p1_fp8_nvfp4_patched"
_MARKER_CUTLASS = "_afd_p1_fi_cutlass_ep_patched"
_MARKER_MTP = "_afd_p1_mtp_patched"


def _env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes")


def patch_fp8_nvfp4_payload(
    *,
    settings_mod: Any = None,
    connector_mod: Any = None,
    experts_mod: Any = None,
    nvfp4_mod: Any = None,
    fp8_quant_mod: Any = None,
) -> bool:
    """Unlock `payload_format='fp8_block128_fp32'` for NVFP4 routed experts."""
    if settings_mod is None:
        from afd_plugin.ffn_faas.platforms.gpu import settings as settings_mod
    if connector_mod is None:
        from afd_plugin.connectors.gpu.deepep_m2n import connector as connector_mod
    if experts_mod is None:
        from afd_plugin.connectors.gpu.deepep_m2n import experts as experts_mod
    if nvfp4_mod is None:
        from afd_plugin.connectors.gpu.deepep_m2n import nvfp4_experts as nvfp4_mod
    if fp8_quant_mod is None:
        from afd_plugin.connectors.gpu.deepep_m2n import fp8_quant as fp8_quant_mod

    if getattr(connector_mod, _MARKER_FP8, False):
        return False

    # 1. Allow fp8_block128_fp32 in GPUFFNConfig.__post_init__ (settings.py:61-66)
    gpu_ffn_cfg_cls = settings_mod.GPUFFNConfig
    orig_post_init = gpu_ffn_cfg_cls.__post_init__

    def patched_post_init(self: Any) -> None:
        orig_extra = self.connector_extra_config
        payload_fmt = orig_extra.get("payload_format", settings_mod.BF16_PAYLOAD)
        if payload_fmt == "fp8_block128_fp32":
            was_proxy = isinstance(orig_extra, MappingProxyType)
            proxy_cfg = dict(orig_extra)
            proxy_cfg["payload_format"] = settings_mod.BF16_PAYLOAD
            object.__setattr__(
                self,
                "connector_extra_config",
                MappingProxyType(proxy_cfg) if was_proxy else proxy_cfg,
            )
            try:
                orig_post_init(self)
            finally:
                restored = dict(self.connector_extra_config)
                restored["payload_format"] = payload_fmt
                use_proxy = was_proxy or isinstance(
                    self.connector_extra_config, MappingProxyType
                )
                object.__setattr__(
                    self,
                    "connector_extra_config",
                    MappingProxyType(restored) if use_proxy else restored,
                )
            return
        orig_post_init(self)

    gpu_ffn_cfg_cls.__post_init__ = patched_post_init

    # 2. Extend PAYLOAD_ALLOWED_WEIGHT_FORMATS (connector.py:160-163)
    fp8_key = connector_mod.FP8_PAYLOAD
    existing_allowed = connector_mod.PAYLOAD_ALLOWED_WEIGHT_FORMATS[fp8_key]
    new_allowed = frozenset(set(existing_allowed) | set(nvfp4_mod.NVFP4_WEIGHT_FORMATS))
    updated_map = dict(connector_mod.PAYLOAD_ALLOWED_WEIGHT_FORMATS)
    updated_map[fp8_key] = new_allowed
    connector_mod.PAYLOAD_ALLOWED_WEIGHT_FORMATS = updated_map

    # 3. Allow FP8 recv_x + recv_scale with NvFp4ExpertWeights in DeepEPM2NExperts
    experts_cls = experts_mod.DeepEPM2NExperts
    orig_experts_call = experts_cls.__call__

    import torch

    def patched_experts_call(
        self: Any,
        recv_x: Any,
        recv_scale: Any,
        recv_topk_weights: Any,
        recv_count_psum: Any,
        weights: Any,
        out: Any = None,
    ) -> Any:
        if (
            isinstance(weights, nvfp4_mod.NvFp4ExpertWeights)
            and recv_x.dtype == experts_mod.FP8_DTYPE
            and recv_scale is not None
        ):
            # Dequantize received block-128 FP8 rows to BF16 in-stream on FFN
            # before handing off to NVFP4 expert kernels.
            recv_bf16 = fp8_quant_mod.dequantize_fp8_rows(recv_x, recv_scale).to(
                torch.bfloat16
            )
            return orig_experts_call(
                self, recv_bf16, None, recv_topk_weights, recv_count_psum, weights, out=out
            )
        return orig_experts_call(
            self, recv_x, recv_scale, recv_topk_weights, recv_count_psum, weights, out=out
        )

    experts_cls.__call__ = patched_experts_call
    setattr(connector_mod, _MARKER_FP8, True)
    logger.info("AFD P1 patch installed: unlocked fp8_block128_fp32 payload for NVFP4 FFN")
    return True


def patch_flashinfer_cutlass_ep(*, nvfp4_mod: Any = None) -> bool:
    """Fix hardcoded `ep_size=2` in `nvfp4_experts.py` `FLASHINFER_CUTLASS` branch."""
    if nvfp4_mod is None:
        from afd_plugin.connectors.gpu.deepep_m2n import nvfp4_experts as nvfp4_mod

    if getattr(nvfp4_mod, _MARKER_CUTLASS, False):
        return False

    orig_fi_cutlass = nvfp4_mod.flashinfer_cutlass_fused_moe

    def wrapped_fi_cutlass(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("ep_size") == 2 and kwargs.get("ep_rank") == 0:
            kwargs["ep_size"] = 1
        return orig_fi_cutlass(*args, **kwargs)

    nvfp4_mod.flashinfer_cutlass_fused_moe = wrapped_fi_cutlass
    setattr(nvfp4_mod, _MARKER_CUTLASS, True)
    logger.info("AFD P1 patch installed: fixed FLASHINFER_CUTLASS ep_size=1 for DeepEP M2N")
    return True


def patch_v2_mtp_acceptance(
    *,
    speculative_mod: Any = None,
    target_ar_mod: Any = None,
) -> bool:
    """Mitigate V2 runner MTP acceptance drop (`2.29` vs V1 `2.48`)."""
    if speculative_mod is None:
        from vllm.config import speculative as speculative_mod
    if target_ar_mod is None:
        from vllm.v1.worker.gpu.spec_decode.target_dependent_ar import (
            speculator as target_ar_mod,
        )

    if getattr(speculative_mod, _MARKER_MTP, False):
        return False

    draft_method = os.environ.get(_ENV_MTP_DRAFT_METHOD, "probabilistic").strip().lower()
    rej_method = os.environ.get(_ENV_MTP_REJECTION_METHOD, "").strip().lower()
    eager_draft_decode = _env_flag(_ENV_MTP_EAGER_DRAFT_DECODE, "0")

    spec_cfg_cls = speculative_mod.SpeculativeConfig
    orig_post_init = getattr(spec_cfg_cls, "__post_init__", None)
    if callable(orig_post_init):
        def patched_spec_post_init(self: Any) -> None:
            if getattr(self, "method", None) == "mtp":
                if draft_method in ("greedy", "probabilistic") and getattr(
                    self, "draft_sample_method", "greedy"
                ) == "greedy":
                    self.draft_sample_method = draft_method
                if rej_method in ("standard", "block") and getattr(
                    self, "rejection_sample_method", "standard"
                ) == "standard":
                    self.rejection_sample_method = rej_method
            orig_post_init(self)

        spec_cfg_cls.__post_init__ = patched_spec_post_init

    if eager_draft_decode:
        spec_cls = target_ar_mod.TargetDependentARSpeculator
        orig_init_cg = spec_cls.init_cudagraph_manager

        def patched_init_cg(self: Any, cudagraph_mode: Any) -> None:
            orig_init_cg(self, cudagraph_mode)
            if (
                not getattr(self, "supports_decode_metadata_update", True)
                and getattr(self, "decode_cudagraph_manager", None) is not None
            ):
                # Force eager draft decode steps 1..K when FLASHMLA_SPARSE cannot
                # update decode metadata in place inside a captured FULL graph.
                from vllm.config.compilation import CUDAGraphMode

                self.decode_cudagraph_manager = target_ar_mod.SpeculatorCudaGraphManager(
                    self.vllm_config,
                    self.device,
                    CUDAGraphMode.NONE,
                    decode_query_len=1,
                )

        spec_cls.init_cudagraph_manager = patched_init_cg

    setattr(speculative_mod, _MARKER_MTP, True)
    logger.info(
        "AFD P1 patch installed: V2 MTP draft_method=%s rej_method=%s eager_draft_decode=%s",
        draft_method,
        rej_method or "default",
        eager_draft_decode,
    )
    return True


def install_p1_patches_if_enabled() -> dict[str, bool]:
    """Install enabled P1 non-invasive runtime patches from environment flags."""
    results = {
        "fp8_nvfp4": False,
        "fi_cutlass_ep": False,
        "v2_mtp": False,
    }
    if _env_flag(_ENV_UNLOCK_FP8_NVFP4):
        results["fp8_nvfp4"] = patch_fp8_nvfp4_payload()
    if _env_flag(_ENV_FIX_FI_CUTLASS_EP):
        results["fi_cutlass_ep"] = patch_flashinfer_cutlass_ep()
    if _env_flag(_ENV_MTP_FIX):
        results["v2_mtp"] = patch_v2_mtp_acceptance()
    return results


__all__ = [
    "install_p1_patches_if_enabled",
    "patch_flashinfer_cutlass_ep",
    "patch_fp8_nvfp4_payload",
    "patch_v2_mtp_acceptance",
]
