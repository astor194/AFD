#!/usr/bin/env python3
"""
Non-invasive runtime registration hook (sitecustomize.py) for XMeshAFDConnector.
Supports both:
  - attn-0/attn-1 ROCm vLLM 0.34.0 (Attention pool, 16x ROCm-Accelerator)
  - ffn-0      CUDA vLLM 0.32.0 (FFN pool, 7x CUDA-Accelerator NVFP4 EP7)

Activated automatically when BRIDGE_DIR is prepended to PYTHONPATH.
Zero edits to container site-packages or /workspace/afd/afd-plugin.
"""

from __future__ import annotations

import importlib
import inspect
import os
import sys
from pathlib import Path

_THIS_DIR = str(Path(__file__).resolve().parent)
_DEFAULT_XMESH_DIR = str(Path(__file__).resolve().parent.parent / "xmesh")
_FALLBACK_XMESH_DIR = str(Path(__file__).resolve().parent.parent / "xmesh")
_DEFAULT_KERNELS_DIR = str(Path(__file__).resolve().parent.parent / "kernels")


def _ensure_paths() -> None:
    xmesh_dir = os.environ.get("XMESH_DIR", _DEFAULT_XMESH_DIR)
    for p in (_THIS_DIR, xmesh_dir, _FALLBACK_XMESH_DIR, _DEFAULT_KERNELS_DIR):
        if p and os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)


def _append_unique(tup: tuple[str, ...], *items: str) -> tuple[str, ...]:
    lst = list(tup)
    for item in items:
        if item not in lst:
            lst.append(item)
    return tuple(lst)


def install_xmesh_afd_plugin() -> bool:
    """Register XMeshAFDConnector and apply dual-ABI patches idempotently."""
    _ensure_paths()

    try:
        import afd_plugin.config as afd_cfg
        import afd_plugin.connectors.factory as afd_factory
        import afd_plugin.validation as afd_val
    except ImportError:
        return False

    connector_name = "XMeshAFDConnector"
    runner_spec = (
        "afd_plugin.model_executor.ffn.remote",
        "AFDRoutedExpertsMoERunner",
    )

    # 1. Whitelist XMeshAFDConnector across config & validation tuples
    afd_cfg.SUPPORTED_AFD_CONNECTORS = _append_unique(
        afd_cfg.SUPPORTED_AFD_CONNECTORS, connector_name
    )
    afd_cfg.DEEPEP_M2N_CONNECTORS = _append_unique(
        afd_cfg.DEEPEP_M2N_CONNECTORS, connector_name
    )
    afd_val.DEEPEP_M2N_CONNECTORS = afd_cfg.DEEPEP_M2N_CONNECTORS
    afd_val.GPU_MRV2_CONNECTORS = _append_unique(
        afd_val.GPU_MRV2_CONNECTORS, connector_name
    )
    afd_val.ATTENTION_ROUTING_MODEL_ARCHITECTURES = _append_unique(
        afd_val.ATTENTION_ROUTING_MODEL_ARCHITECTURES,
        "GlmMoeDsaForCausalLM",
        "DeepseekV3ForCausalLM",
        "Qwen3MoeForCausalLM",
        "Llama4ForConditionalGeneration",
        "MixtralForCausalLM",
        "KimiK3ForCausalLM",
        "MiniMaxM2ForCausalLM",
        "JambaForCausalLM",
    )

    # 2. Register in AFDConnectorFactory (compatible with both v0.32 2-tuple & v0.34 3-tuple)
    reg_sig = inspect.signature(afd_factory.AFDConnectorFactory.register_connector)
    reg_kwargs: dict[str, object] = {
        "attention_moe_runner": runner_spec,
        "replace": True,
    }
    if "attention_moe_device" in reg_sig.parameters:
        reg_kwargs["attention_moe_device"] = "cuda"

    use_v2 = os.environ.get("XMESH_AFD_V2", "1") == "1"
    conn_mod = "xmesh_afd_connector_v2" if use_v2 else "xmesh_afd_connector"
    conn_cls = "XMeshAFDConnectorV2" if use_v2 else "XMeshAFDConnector"
    afd_factory.AFDConnectorFactory.register_connector(
        connector_name,
        conn_mod,
        conn_cls,
        **reg_kwargs,
    )
    afd_factory.AFDConnectorFactory.register_connector(
        "XMeshAFDConnectorV2",
        "xmesh_afd_connector_v2",
        "XMeshAFDConnectorV2",
        **reg_kwargs,
    )

    # 3. Eagerly import and propagate DEEPEP_M2N_CONNECTORS into model wrappers
    for mod_name in (
        "afd_plugin.model_executor.models.deepseek_v2",
        "afd_plugin.model_executor.models.deepseek_v32",
    ):
        try:
            mod = sys.modules.get(mod_name) or importlib.import_module(mod_name)
        except Exception:
            continue
        if hasattr(mod, "DEEPEP_M2N_CONNECTORS"):
            mod.DEEPEP_M2N_CONNECTORS = afd_cfg.DEEPEP_M2N_CONNECTORS
        if hasattr(mod, "_ATTENTION_SHARED_EXPERTS_CONNECTORS"):
            mod._ATTENTION_SHARED_EXPERTS_CONNECTORS = _append_unique(
                mod._ATTENTION_SHARED_EXPERTS_CONNECTORS, connector_name
            )

    # 4. Optional ROCm MTP gate bypass when ENABLE_MTP=1
    if os.environ.get("ENABLE_MTP", "0") == "1":
        try:
            _afd_ds2 = importlib.import_module("afd_plugin.model_executor.models.deepseek_v2")

            if hasattr(_afd_ds2, "reject_unsupported_features") and not getattr(
                _afd_ds2.reject_unsupported_features, "_xmesh_mtp_patched", False
            ):
                _orig_reject = _afd_ds2.reject_unsupported_features

                def _allow_mtp_reject(vllm_config, model_name, *unsupported):
                    filtered = tuple(u for u in unsupported if u != "speculative decoding")
                    if filtered:
                        _orig_reject(vllm_config, model_name, *filtered)

                _allow_mtp_reject._xmesh_mtp_patched = True  # type: ignore[attr-defined]
                _afd_ds2.reject_unsupported_features = _allow_mtp_reject
        except Exception:
            pass

    # 5. Optional FFN static EPLB redundant experts allowance (e.g. 256+3=259 on 7x CUDA-Accelerator)
    if os.environ.get("AFD_ALLOW_FFN_EPLB", "0") == "1":
        if not getattr(afd_val.validate_gpu_model_runner_v2_config, "_xmesh_eplb_patched", False):
            _orig_val = afd_val.validate_gpu_model_runner_v2_config

            def _validate_with_ffn_eplb(vllm_config, *, expected_role, device_type):
                parallel = vllm_config.parallel_config
                saved_eplb = getattr(parallel, "enable_eplb", False)
                if expected_role == "ffn" and saved_eplb:
                    parallel.enable_eplb = False
                    try:
                        return _orig_val(
                            vllm_config, expected_role=expected_role, device_type=device_type
                        )
                    finally:
                        parallel.enable_eplb = saved_eplb
                return _orig_val(
                    vllm_config, expected_role=expected_role, device_type=device_type
                )

            _validate_with_ffn_eplb._xmesh_eplb_patched = True  # type: ignore[attr-defined]
            afd_val.validate_gpu_model_runner_v2_config = _validate_with_ffn_eplb
            for worker_mod_name in (
                "afd_plugin.v1.worker.ffn_worker",
                "afd_plugin.v1.worker.attention_worker",
            ):
                try:
                    wmod = sys.modules.get(worker_mod_name) or importlib.import_module(worker_mod_name)
                except Exception:
                    continue
                if hasattr(wmod, "validate_gpu_model_runner_v2_config"):
                    wmod.validate_gpu_model_runner_v2_config = _validate_with_ffn_eplb

    return True


if os.environ.get("_XMESH_SITECUSTOMIZE_IN_PROGRESS") != "1":
    os.environ["_XMESH_SITECUSTOMIZE_IN_PROGRESS"] = "1"
    try:
        install_xmesh_afd_plugin()
    finally:
        os.environ.pop("_XMESH_SITECUSTOMIZE_IN_PROGRESS", None)
