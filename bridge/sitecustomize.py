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
_DEFAULT_OVERLAYS_DIR = str(Path(__file__).resolve().parent.parent / "overlay")


def _ensure_paths() -> None:
    xmesh_dir = os.environ.get("XMESH_DIR", _DEFAULT_XMESH_DIR)
    for p in (_THIS_DIR, xmesh_dir, _FALLBACK_XMESH_DIR, _DEFAULT_KERNELS_DIR, _DEFAULT_OVERLAYS_DIR):
        if p and os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)


def _append_unique(tup: tuple[str, ...], *items: str) -> tuple[str, ...]:
    lst = list(tup)
    for item in items:
        if item not in lst:
            lst.append(item)
    return tuple(lst)


def install_mooncake_compat(*, fail_fast: bool = True) -> bool:
    """Install Mooncake cross-version / cross-vendor shims independently of afd_plugin."""
    _ensure_paths()
    compat_on = os.environ.get("MOONCAKE_CROSS_VERSION_COMPAT", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    pull_mode = os.environ.get("MOONCAKE_PULL_READ_MODE", "").strip()
    src_env = os.environ.get("MOONCAKE_CROSS_VENDOR_SRC", "").strip().lower()
    prod_preconv = os.environ.get("MOONCAKE_REVERSE_CONVERT_ON_PRODUCER", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    if not compat_on and not pull_mode and src_env != "cuda_fn" and not prod_preconv:
        return False
    try:
        import mooncake_cross_version_compat  # type: ignore[import-not-found]

        return mooncake_cross_version_compat.install_if_enabled(fail_fast=fail_fast)
    except Exception as exc:
        print(
            f"[sitecustomize] WARNING: mooncake_cross_version_compat failed: {exc}",
            file=sys.stderr,
        )
        if fail_fast:
            raise
        return False


def install_rocm_mla_sparse_inplace_hook(*, fail_fast: bool = True) -> bool:
    """Activate GPU in-place draft decode metadata update when ROCM_MLA_SPARSE_INPLACE_DRAFT=1."""
    _ensure_paths()
    if os.environ.get("ROCM_MLA_SPARSE_INPLACE_DRAFT", "0").strip().lower() not in (
        "1",
        "true",
        "yes",
        "on",
    ):
        return False
    try:
        import rocm_mla_sparse_inplace_update  # type: ignore[import-not-found]

        return bool(rocm_mla_sparse_inplace_update.install_if_enabled(fail_fast=fail_fast))
    except Exception as exc:
        print(
            f"[sitecustomize] WARNING: rocm_mla_sparse_inplace_update failed: {exc}",
            file=sys.stderr,
        )
        if fail_fast:
            raise
        return False


def install_xmesh_afd_plugin() -> bool:
    """Register XMeshAFDConnector and apply dual-ABI patches idempotently."""
    _ensure_paths()
    install_mooncake_compat(fail_fast=True)
    install_rocm_mla_sparse_inplace_hook(fail_fast=True)

    try:
        import afd_plugin.config as afd_cfg
        import afd_plugin.connectors.factory as afd_factory
        import afd_plugin.validation as afd_val
    except ImportError:
        return False

    connector_name = "XMeshAFDConnector"
    connector_v2_name = "XMeshAFDConnectorV2"
    runner_spec = (
        "afd_plugin.model_executor.ffn.remote",
        "AFDRoutedExpertsMoERunner",
    )

    # 1. Whitelist both XMeshAFDConnector & XMeshAFDConnectorV2 across config & validation tuples
    afd_cfg.SUPPORTED_AFD_CONNECTORS = _append_unique(
        afd_cfg.SUPPORTED_AFD_CONNECTORS, connector_name, connector_v2_name
    )
    afd_cfg.DEEPEP_M2N_CONNECTORS = _append_unique(
        afd_cfg.DEEPEP_M2N_CONNECTORS, connector_name, connector_v2_name
    )
    afd_val.DEEPEP_M2N_CONNECTORS = afd_cfg.DEEPEP_M2N_CONNECTORS
    afd_val.GPU_MRV2_CONNECTORS = _append_unique(
        afd_val.GPU_MRV2_CONNECTORS, connector_name, connector_v2_name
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
        connector_v2_name,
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
                mod._ATTENTION_SHARED_EXPERTS_CONNECTORS,
                connector_name,
                connector_v2_name,
            )

    # 4. Optional ROCm MTP gate bypass & MTP-4 runner/model hooks when ENABLE_MTP=1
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

            # Expose `topk_indices_buffer` on AFDDeepseekV2Model for index_share_for_mtp_iteration=true
            _ds2_model_cls = getattr(_afd_ds2, "AFDDeepseekV2Model", None)
            if _ds2_model_cls is not None and not getattr(
                _ds2_model_cls.__init__, "_xmesh_topk_buf_patched", False
            ):
                _orig_ds2_init = _ds2_model_cls.__init__

                def _ds2_init_with_topk_buf(self, *args, **kwargs):
                    captured_buf = [None]
                    _native = getattr(_afd_ds2, "native", None)
                    _orig_builder = getattr(_native, "SparseMLAIndexGroupBuilder", None) if _native is not None else None
                    if callable(_orig_builder):
                        def _cap_builder(topk_buf, *b_args, **b_kwargs):
                            captured_buf[0] = topk_buf
                            return _orig_builder(topk_buf, *b_args, **b_kwargs)
                        _native.SparseMLAIndexGroupBuilder = _cap_builder
                    try:
                        _orig_ds2_init(self, *args, **kwargs)
                    finally:
                        if _native is not None and _orig_builder is not None:
                            _native.SparseMLAIndexGroupBuilder = _orig_builder
                    if not hasattr(self, "topk_indices_buffer"):
                        buf = captured_buf[0]
                        if buf is None and hasattr(self, "layers") and len(self.layers) > 0:
                            attn0 = getattr(self.layers[0], "self_attn", None)
                            buf = getattr(attn0, "topk_indices_buffer", None)
                            if buf is None and attn0 is not None:
                                idx_mod = getattr(attn0, "indexer", None)
                                buf = getattr(idx_mod, "topk_indices_buffer", None)
                        self.topk_indices_buffer = buf

                _ds2_init_with_topk_buf._xmesh_topk_buf_patched = True  # type: ignore[attr-defined]
                _ds2_model_cls.__init__ = _ds2_init_with_topk_buf
        except Exception:
            pass

        # Prevent speculator.propose() from sending duplicate AFDControlPayload in Eager Prefill
        try:
            _afd_meta_mod = importlib.import_module("afd_plugin.v1.worker.attention_metadata")
            _mixin_cls = getattr(_afd_meta_mod, "AFDMetadataProviderMixin", None)
            if _mixin_cls is not None and not getattr(
                _mixin_cls.install_afd_metadata_on_forward_context, "_xmesh_mtp_suppress_patched", False
            ):
                _orig_install_md = _mixin_cls.install_afd_metadata_on_forward_context

                def _install_md_and_suppress(self, forward_context):
                    already_suppressed = getattr(self, "_afd_suppress_metadata_send", False)
                    _orig_install_md(self, forward_context)
                    if (
                        not already_suppressed
                        and getattr(self, "connector", None) is not None
                        and getattr(self.connector, "control_plane", None) is not None
                        and getattr(self, "_afd_pending_metadata", None) is not None
                    ):
                        self._afd_suppress_metadata_send = True

                _install_md_and_suppress._xmesh_mtp_suppress_patched = True  # type: ignore[attr-defined]
                _mixin_cls.install_afd_metadata_on_forward_context = _install_md_and_suppress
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

    # 5b. Disable vLLM auto sequence-parallel MoE on multi-node AFD Attention (DP>1 & TP>1)
    if os.environ.get("AFD_DISABLE_SP_MOE", "0") == "1":
        try:
            _par_mod = importlib.import_module("vllm.config.parallel")
            _par_cls = getattr(_par_mod, "ParallelConfig", None)
            if _par_cls is not None and not getattr(_par_cls, "_xmesh_sp_moe_patched", False):
                _par_cls.use_sequence_parallel_moe = property(lambda self: False)
                _par_cls._xmesh_sp_moe_patched = True
        except Exception:
            pass

    # 5c. Multi-independent DP8 A-group world-size validation relaxation (G * group_size == configured)
    if hasattr(afd_val, "validate_afd_world_size") and not getattr(
        afd_val.validate_afd_world_size, "_xmesh_multigroup_patched", False
    ):
        _orig_validate_world_size = afd_val.validate_afd_world_size

        def _validate_afd_world_size_multigroup(vllm_config, afd_config):
            parallel = vllm_config.parallel_config
            distributed = int(parallel.data_parallel_size) * int(parallel.tensor_parallel_size)
            if getattr(afd_config, "is_attention_server", getattr(afd_config, "role", "") == "attention"):
                configured = int(afd_config.num_attention_ranks)
                extra = getattr(afd_config, "connector_extra_config", None) or {}
                num_groups = int(extra.get("num_attn_groups", os.environ.get("NUM_ATTN_GROUPS", 1)) or 1)
                group_size = int(extra.get("attn_group_size", os.environ.get("ATTN_GROUP_SIZE", 0)) or 0)
                if num_groups > 1:
                    if group_size <= 0 and configured % num_groups == 0:
                        group_size = configured // num_groups
                    if (
                        group_size > 0
                        and num_groups * group_size == configured
                        and distributed == group_size
                    ):
                        return None
            return _orig_validate_world_size(vllm_config, afd_config)

        _validate_afd_world_size_multigroup._xmesh_multigroup_patched = True  # type: ignore[attr-defined]
        afd_val.validate_afd_world_size = _validate_afd_world_size_multigroup

    # 5d. Multi-independent DP8 A-group CUDAGraph reuse on FFN runner (single [B]*8 graph key)
    try:
        _ffn_mr_mod = importlib.import_module("afd_plugin.v1.worker.ffn_model_runner")
        _ffn_runner_cls = getattr(_ffn_mr_mod, "GPUFFNModelRunner", None)
        if _ffn_runner_cls is not None and not getattr(
            _ffn_runner_cls, "_xmesh_multigroup_graph_patched", False
        ):
            _orig_capture_model = _ffn_runner_cls.capture_model
            _make_ffn_graph_key_fn = getattr(_ffn_mr_mod, "make_ffn_graph_key", None)

            def _multigroup_capture_model(
                self,
                dp_metadata_list=None,
                is_warmup: bool = False,
                is_attn_graph_capturing: bool = True,
            ) -> int:
                if (
                    self.use_cuda_graph
                    and not is_warmup
                    and is_attn_graph_capturing
                    and dp_metadata_list is not None
                    and callable(_make_ffn_graph_key_fn)
                ):
                    gkey = _make_ffn_graph_key_fn(dp_metadata_list)
                    if gkey in getattr(self, "_cuda_graphs", {}):
                        # Attention is only recording `torch.cuda.graph(...)` (zero wire RDMA);
                        # do NOT replay an existing F graph or wait on xmesh_gpu_wait_ready.
                        return 0
                return _orig_capture_model(
                    self,
                    dp_metadata_list=dp_metadata_list,
                    is_warmup=is_warmup,
                    is_attn_graph_capturing=is_attn_graph_capturing,
                )

            _ffn_runner_cls.capture_model = _multigroup_capture_model
            _ffn_runner_cls._xmesh_multigroup_graph_patched = True
    except Exception:
        pass

    # 6. Cross-version / cross-vendor Mooncake hooks are installed by install_mooncake_compat()
    #    at entry so P0 (`ffn-0`, without afd_plugin) and A (`attn-0/attn-1`, with afd_plugin) both activate.

    return True


if os.environ.get("_XMESH_SITECUSTOMIZE_IN_PROGRESS") != "1":
    os.environ["_XMESH_SITECUSTOMIZE_IN_PROGRESS"] = "1"
    try:
        install_xmesh_afd_plugin()
    finally:
        os.environ.pop("_XMESH_SITECUSTOMIZE_IN_PROGRESS", None)
