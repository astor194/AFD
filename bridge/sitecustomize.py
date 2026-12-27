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


def install_adaptive_mtp_hook(*, fail_fast: bool = False) -> bool:
    """Activate Adaptive MTP controller hook when ENABLE_ADAPTIVE_MTP=1 (default 0)."""
    _ensure_paths()
    if not _is_truthy_env("ENABLE_ADAPTIVE_MTP"):
        return False
    try:
        import adaptive_mtp_controller  # type: ignore[import-not-found]

        ctrl = adaptive_mtp_controller.get_global_adaptive_mtp_controller(refresh_from_env=True)
        patched_any = False
        candidates = (
            ("vllm.v1.worker.gpu.spec_decode.mtp.speculator", "MTPSpeculator"),
            ("vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator", "TargetDependentARSpeculator"),
            ("vllm.v1.worker.gpu.spec_decode.autoregressive.speculator", "AutoRegressiveSpeculator"),
            ("vllm.v1.worker.gpu.spec_decode.autoregressive.autoregressive_speculator", "AutoRegressiveSpeculator"),
            ("vllm.v1.spec_decode.mtp", "MtpProposer"),
            ("vllm.v1.spec_decode.eagle", "EagleProposer"),
        )
        for mod_path, cls_name in candidates:
            try:
                mod = importlib.import_module(mod_path)
            except Exception:
                continue
            cls_obj = getattr(mod, cls_name, None)
            if cls_obj is not None and adaptive_mtp_controller.patch_speculator_class(cls_obj, ctrl):
                patched_any = True
        try:
            spec_cfg_mod = importlib.import_module("vllm.config.speculative")
            spec_cfg_cls = getattr(spec_cfg_mod, "SpeculativeConfig", None)
            uses_dyn = getattr(spec_cfg_cls, "uses_dynamic_speculative_decoding", None)
            if callable(uses_dyn) and not getattr(uses_dyn, "_xmesh_adaptive_dyn_patched", False):
                def _adaptive_uses_dynamic_speculative_decoding(self) -> bool:
                    if getattr(self, "method", None) == "mtp":
                        return True
                    return bool(uses_dyn(self))

                _adaptive_uses_dynamic_speculative_decoding._xmesh_adaptive_dyn_patched = True  # type: ignore[attr-defined]
                spec_cfg_cls.uses_dynamic_speculative_decoding = _adaptive_uses_dynamic_speculative_decoding
        except Exception:
            pass
        return patched_any
    except Exception as exc:
        print(
            f"[sitecustomize] WARNING: adaptive_mtp_controller hook failed: {exc}",
            file=sys.stderr,
        )
        if fail_fast:
            raise
        return False


_ROCM_DBO_WARNING_EMITTED = False


def _is_truthy_env(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def _detect_rocm_dbo_sparse_context() -> dict[str, bool]:
    """Detect whether ROCm + DBO (S>=2) + SparseMLA signals are present."""
    is_rocm = _is_truthy_env("ROCM_MLA_SPARSE_INPLACE_DRAFT") or _is_truthy_env(
        "VLLM_ROCM_USE_AITER"
    ) or _is_truthy_env("XMESH_FORCE_ROCM_DBO_CHECK")
    if not is_rocm:
        try:
            import torch  # type: ignore[import-not-found]

            is_rocm = getattr(getattr(torch, "version", None), "hip", None) is not None
        except Exception:
            is_rocm = False

    try:
        num_stages = int(os.environ.get("NUM_AFD_STAGES", "1") or "1")
    except ValueError:
        num_stages = 1
    is_dbo = (
        num_stages >= 2
        or "--enable-dbo" in sys.argv
        or _is_truthy_env("XMESH_DBO_ENABLED")
    )
    is_sparse_mla = _is_truthy_env("ROCM_MLA_SPARSE_INPLACE_DRAFT") or _is_truthy_env(
        "XMESH_FORCE_SPARSE_MLA_CHECK"
    )
    return {
        "is_rocm": bool(is_rocm),
        "is_dbo": bool(is_dbo),
        "is_sparse_mla": bool(is_sparse_mla),
    }


def _emit_rocm_dbo_warning_once(*, isolation_active: bool, detail: str = "") -> None:
    global _ROCM_DBO_WARNING_EMITTED
    if _ROCM_DBO_WARNING_EMITTED:
        return
    _ROCM_DBO_WARNING_EMITTED = True
    import warnings

    status = "ACTIVE (per-ubatch shadow+stitch)" if isolation_active else "INACTIVE"
    extra = f" ({detail})" if detail else ""
    msg = (
        "[sitecustomize] WARNING: ROCm + DBO (S>=2) + SparseMLA detected"
        f"{extra}. topk_indices_buffer isolation guard={status}; "
        "note S=2 also doubles HBM expert/attention weight reads per step on HBM-BW-bound topologies."
    )
    warnings.warn(msg, RuntimeWarning, stacklevel=2)
    print(msg, file=sys.stderr, flush=True)


def install_rocm_dbo_topk_isolation_guard(*, fail_fast: bool = False) -> dict[str, object]:
    """Protect AFDDeepseekV2Model.topk_indices_buffer across S>=2 DBO ubatches on ROCm.

    In DBO (S=2), ubatch-0 and ubatch-1 both run SparseMLA indexers that write
    ``topk_indices_buffer[:ub_tokens]`` starting from index 0. Without isolation,
    ubatch-1 overwrites ubatch-0's top-k indices before MTP-4 ``propose()`` runs.
    """
    import importlib
    import threading

    _ensure_paths()
    ctx_info = _detect_rocm_dbo_sparse_context()
    disable_guard = _is_truthy_env("XMESH_DISABLE_ROCM_DBO_TOPK_ISOLATION")
    block_unsafe = _is_truthy_env("XMESH_BLOCK_UNSAFE_ROCM_DBO")

    if disable_guard:
        if ctx_info["is_rocm"] and ctx_info["is_dbo"]:
            _emit_rocm_dbo_warning_once(
                isolation_active=False,
                detail="XMESH_DISABLE_ROCM_DBO_TOPK_ISOLATION=1",
            )
            if block_unsafe:
                raise RuntimeError(
                    "[sitecustomize] XMESH_BLOCK_UNSAFE_ROCM_DBO=1: ROCm + DBO (S>=2) + "
                    "SparseMLA blocked because topk_indices_buffer isolation is disabled."
                )
        return {"patched": False, "isolation_active": False, "reason": "disabled", **ctx_info}

    try:
        afd_ds2 = importlib.import_module("afd_plugin.model_executor.models.deepseek_v2")
    except Exception as exc:
        if ctx_info["is_rocm"] and ctx_info["is_dbo"] and ctx_info["is_sparse_mla"]:
            _emit_rocm_dbo_warning_once(isolation_active=False, detail=f"import failed: {exc}")
            if block_unsafe or fail_fast:
                raise RuntimeError(
                    f"[sitecustomize] Cannot install ROCm DBO topk isolation guard: {exc}"
                ) from exc
        return {"patched": False, "isolation_active": False, "reason": "no_afd_ds2", **ctx_info}

    ds2_cls = getattr(afd_ds2, "AFDDeepseekV2Model", None)
    if ds2_cls is None:
        return {"patched": False, "isolation_active": False, "reason": "no_ds2_cls", **ctx_info}

    orig_ds2_forward = getattr(ds2_cls, "forward", None)
    if not callable(orig_ds2_forward):
        return {"patched": False, "isolation_active": False, "reason": "no_ds2_forward", **ctx_info}

    if getattr(orig_ds2_forward, "_xmesh_dbo_topk_isolation_patched", False):
        return {"patched": True, "isolation_active": True, "reason": "already_patched", **ctx_info}

    def _resolve_forward_context():
        try:
            fc_mod = importlib.import_module("vllm.forward_context")
            fn = getattr(fc_mod, "get_forward_context", None)
            return fn() if callable(fn) else None
        except Exception:
            return None

    def _extract_ub_tokens(ub_slice, args, kwargs) -> int:
        if ub_slice is not None:
            ntok = getattr(ub_slice, "num_tokens", None)
            if isinstance(ntok, int) and ntok > 0:
                return ntok
            ts = getattr(ub_slice, "token_slice", ub_slice if isinstance(ub_slice, slice) else None)
            if isinstance(ts, slice) and ts.start is not None and ts.stop is not None:
                return max(0, int(ts.stop) - int(ts.start))
        for key in ("input_ids", "positions", "hidden_states"):
            val = kwargs.get(key)
            if val is not None and hasattr(val, "shape") and len(val.shape) >= 1:
                return int(val.shape[0])
        for arg in args:
            if arg is not None and hasattr(arg, "shape") and len(arg.shape) >= 1:
                return int(arg.shape[0])
        return 0

    def _snapshot_ubatch_topk(model_obj, ub_idx: int, num_ubatches: int, ub_tokens: int) -> None:
        buf = getattr(model_obj, "topk_indices_buffer", None)
        if buf is None or ub_tokens <= 0 or ub_idx < 0 or ub_idx >= num_ubatches:
            return
        snap_len = min(int(ub_tokens), int(buf.shape[0]))
        if snap_len <= 0:
            return
        shadows = getattr(model_obj, "_xmesh_dbo_topk_shadows", None)
        if (
            shadows is None
            or len(shadows) < num_ubatches
            or shadows[0].shape != buf.shape
            or shadows[0].dtype != buf.dtype
            or shadows[0].device != buf.device
        ):
            shadows = [buf.new_empty(buf.shape) for _ in range(num_ubatches)]
            model_obj._xmesh_dbo_topk_shadows = shadows
        counts = getattr(model_obj, "_xmesh_dbo_ub_token_counts", None)
        if counts is None or len(counts) < num_ubatches:
            counts = [0] * num_ubatches
            model_obj._xmesh_dbo_ub_token_counts = counts
        shadows[ub_idx][:snap_len].copy_(buf[:snap_len])
        counts[ub_idx] = snap_len

    def _stitch_topk_shadows(model_obj, num_ubatches: int) -> None:
        buf = getattr(model_obj, "topk_indices_buffer", None)
        shadows = getattr(model_obj, "_xmesh_dbo_topk_shadows", None)
        counts = getattr(model_obj, "_xmesh_dbo_ub_token_counts", None)
        if buf is None or shadows is None or counts is None:
            return
        offset = 0
        buf_cap = int(buf.shape[0])
        for idx in range(num_ubatches):
            cnt = int(counts[idx])
            if cnt > 0 and offset + cnt <= buf_cap:
                buf[offset : offset + cnt].copy_(shadows[idx][:cnt])
                offset += cnt

    def _get_exec_key():
        tid = threading.get_ident()
        gl_mod = sys.modules.get("greenlet")
        if gl_mod is not None:
            get_cur = getattr(gl_mod, "getcurrent", None)
            if callable(get_cur):
                return (tid, id(get_cur()))
        return tid

    def _ensure_last_attn_hook(model_obj) -> None:
        if getattr(model_obj, "_xmesh_dbo_last_attn_hooked", False):
            return
        layers = getattr(model_obj, "layers", None)
        if not layers:
            return
        last_attn = getattr(layers[-1], "self_attn", None)
        if last_attn is None or not callable(getattr(last_attn, "forward", None)):
            return
        orig_attn_fwd = last_attn.forward
        if getattr(orig_attn_fwd, "_xmesh_dbo_last_attn_patched", False):
            model_obj._xmesh_dbo_last_attn_hooked = True
            return

        def _guarded_last_attn_forward(*attn_args, **attn_kwargs):
            res = orig_attn_fwd(*attn_args, **attn_kwargs)
            ub_map = getattr(model_obj, "_xmesh_dbo_active_ub_map", None)
            ub_ctx = ub_map.get(_get_exec_key()) if ub_map is not None else None
            if ub_ctx is not None:
                ub_idx, num_ubatches, ub_tokens, snapped_flag = ub_ctx
                _snapshot_ubatch_topk(model_obj, ub_idx, num_ubatches, ub_tokens)
                snapped_flag[0] = True
            return res

        _guarded_last_attn_forward._xmesh_dbo_last_attn_patched = True  # type: ignore[attr-defined]
        last_attn.forward = _guarded_last_attn_forward
        model_obj._xmesh_dbo_last_attn_hooked = True

    def _guarded_ds2_forward(self, *args, **kwargs):
        fc = _resolve_forward_context()
        ub_slices = getattr(fc, "ubatch_slices", None) if fc is not None else None
        if not isinstance(ub_slices, (list, tuple)) or len(ub_slices) < 2:
            return orig_ds2_forward(self, *args, **kwargs)

        has_topk_buf = getattr(self, "topk_indices_buffer", None) is not None
        if not (has_topk_buf or ctx_info["is_sparse_mla"]):
            return orig_ds2_forward(self, *args, **kwargs)

        if ctx_info["is_rocm"]:
            _emit_rocm_dbo_warning_once(isolation_active=True, detail="AFDDeepseekV2Model.forward")

        num_ubatches = len(ub_slices)
        lock = getattr(self, "_xmesh_dbo_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._xmesh_dbo_lock = lock
        ub_map = getattr(self, "_xmesh_dbo_active_ub_map", None)
        if ub_map is None:
            ub_map = {}
            self._xmesh_dbo_active_ub_map = ub_map

        _ensure_last_attn_hook(self)

        explicit_ub = getattr(
            fc,
            "ubatch_id",
            getattr(fc, "current_ubatch_id", kwargs.get("ubatch_id")),
        )
        with lock:
            if explicit_ub is not None:
                ub_idx = int(explicit_ub) % num_ubatches
            else:
                seq = int(getattr(self, "_xmesh_dbo_ub_seq", 0))
                ub_idx = seq % num_ubatches
                self._xmesh_dbo_ub_seq = (seq + 1) % num_ubatches
            if ub_idx == 0:
                self._xmesh_dbo_completed_ubs = 0

        ub_tokens = _extract_ub_tokens(ub_slices[ub_idx], args, kwargs)
        exec_key = _get_exec_key()
        snapped_flag = [False]
        prev_ub = ub_map.get(exec_key)
        ub_map[exec_key] = (ub_idx, num_ubatches, ub_tokens, snapped_flag)
        try:
            out = orig_ds2_forward(self, *args, **kwargs)
        finally:
            if prev_ub is None:
                ub_map.pop(exec_key, None)
            else:
                ub_map[exec_key] = prev_ub

        if getattr(self, "topk_indices_buffer", None) is not None and ub_tokens > 0:
            if not snapped_flag[0]:
                _snapshot_ubatch_topk(self, ub_idx, num_ubatches, ub_tokens)
            with lock:
                completed = int(getattr(self, "_xmesh_dbo_completed_ubs", 0)) + 1
                self._xmesh_dbo_completed_ubs = completed
                if completed >= num_ubatches:
                    _stitch_topk_shadows(self, num_ubatches)
                    self._xmesh_dbo_completed_ubs = 0
        return out

    _guarded_ds2_forward._xmesh_dbo_topk_isolation_patched = True  # type: ignore[attr-defined]
    ds2_cls.forward = _guarded_ds2_forward

    if ctx_info["is_rocm"] and ctx_info["is_dbo"] and (
        ctx_info["is_sparse_mla"] or hasattr(ds2_cls, "topk_indices_buffer")
    ):
        _emit_rocm_dbo_warning_once(isolation_active=True, detail="install")

    return {"patched": True, "isolation_active": True, "reason": "patched", **ctx_info}


def install_xmesh_afd_plugin() -> bool:
    """Register XMeshAFDConnector and apply dual-ABI patches idempotently."""
    _ensure_paths()
    install_mooncake_compat(fail_fast=True)
    install_rocm_mla_sparse_inplace_hook(fail_fast=True)
    install_adaptive_mtp_hook(fail_fast=False)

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
        _make_ffn_graph_key_fn = getattr(_ffn_mr_mod, "make_ffn_graph_key", None)
        _runner_classes = []
        _ffn_runner_cls = getattr(_ffn_mr_mod, "GPUFFNModelRunner", None)
        if _ffn_runner_cls is not None:
            _runner_classes.append(_ffn_runner_cls)
        try:
            _ffn_re_mod = importlib.import_module("afd_plugin.v1.worker.ffn_routed_experts_model_runner")
            _ffn_re_cls = getattr(_ffn_re_mod, "GPUFFNRoutedExpertsModelRunner", None)
            if _ffn_re_cls is not None and _ffn_re_cls not in _runner_classes:
                _runner_classes.append(_ffn_re_cls)
        except Exception:
            pass

        for _r_cls in _runner_classes:
            if getattr(_r_cls.capture_model, "_xmesh_multigroup_graph_patched", False):
                continue
            _orig_capture_model = _r_cls.capture_model

            def _make_multigroup_capture(orig_fn):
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
                    return orig_fn(
                        self,
                        dp_metadata_list=dp_metadata_list,
                        is_warmup=is_warmup,
                        is_attn_graph_capturing=is_attn_graph_capturing,
                    )

                _multigroup_capture_model._xmesh_multigroup_graph_patched = True  # type: ignore[attr-defined]
                return _multigroup_capture_model

            _r_cls.capture_model = _make_multigroup_capture(_orig_capture_model)
            _r_cls._xmesh_multigroup_graph_patched = True
    except Exception:
        pass

    # 6. ROCm + DBO (S>=2) + SparseMLA per-ubatch topk_indices_buffer isolation guard
    install_rocm_dbo_topk_isolation_guard(
        fail_fast=_is_truthy_env("XMESH_BLOCK_UNSAFE_ROCM_DBO")
    )

    # 6b. R19 Step 1A: fuse post-combine (*routed_scaling_factor + shared_output) into
    #     xmesh_a_combine_scatter_add (saves 2 BF16 elementwise launches per MoE layer)
    install_r19_combine_epilogue_fusion()

    # NOTE: R19 Step 1B/2 gfx942 DSA & Attention HIP ops hooks are installed inside worker
    # processes (XMeshAFDConnectorV2.__init__) via r19_dsa_ops / r19_attn_ops to avoid
    # initializing a HIP context in the parent process before multiprocessing fork/spawn.

    # 7. Cross-version / cross-vendor Mooncake hooks are installed by install_mooncake_compat()
    #    at entry so P0 (`ffn-0`, without afd_plugin) and A (`attn-0/attn-1`, with afd_plugin) both activate.

    return True


def install_r19_combine_epilogue_fusion() -> bool:
    """Fuse (*routed_scaling_factor + shared_output) into XMeshAFDConnectorV2.recv_ffn_output.

    Controlled by XMESH_R19_FUSE_COMBINE (default "1" when enabled; set "0" to disable).
    Active only on AFDRoutedExpertsMoERunner instances where:
      - shared_experts is present
      - routed_output_transform is None
      - _fused_output_is_reduced is False
      - hidden_states dtype != float16 and og_hidden_dim_pre_xform is None
    Preserves exact semantics of MoERunner.forward (including _maybe_reduce_final_output
    and _maybe_add_zero_expert_output) while eliminating two BF16 kernels per MoE layer.
    """
    if not _is_truthy_env("XMESH_R19_FUSE_COMBINE", default="1"):
        return False
    try:
        remote_mod = importlib.import_module("afd_plugin.model_executor.ffn.remote")
        moe_runner_mod = importlib.import_module(
            "vllm.model_executor.layers.fused_moe.runner.moe_runner"
        )
    except Exception:
        return False

    method_cls = getattr(remote_mod, "AFDRemoteMoEMethod", None)
    runner_cls = getattr(remote_mod, "AFDRoutedExpertsMoERunner", None)
    unpack_fn = getattr(moe_runner_mod, "_unpack", None)
    if method_cls is None or runner_cls is None or not callable(unpack_fn):
        return False

    if getattr(runner_cls, "_xmesh_r19_combine_fused", False):
        return True

    orig_runner_init = runner_cls.__init__
    orig_runner_fwd = runner_cls.forward
    orig_method_apply = method_cls.apply
    get_afd_meta = getattr(remote_mod, "_current_afd_metadata", None)
    get_stage_idx = getattr(remote_mod, "_current_stage_idx", None)
    stage_ntok = getattr(remote_mod, "_stage_num_tokens", None)
    unroute_tp = getattr(remote_mod, "_unroute_tp_padding", None)
    send_attn = getattr(remote_mod, "_send_attention_output", None)
    dbo_yield = getattr(remote_mod, "maybe_apply_dbo_yield", None)
    se_order = getattr(remote_mod, "SharedExpertsOrder", None)
    if any(x is None for x in (get_afd_meta, send_attn, dbo_yield, se_order)):
        return False

    import torch  # type: ignore[import-not-found]

    def _patched_runner_init(self, *args, **kwargs):
        orig_runner_init(self, *args, **kwargs)
        qm = getattr(self, "_quant_method", None)
        in_dtype = getattr(getattr(self, "moe_config", None), "in_dtype", None)
        can_fuse = (
            isinstance(qm, method_cls)
            and getattr(self, "_shared_experts", None) is not None
            and getattr(self, "shared_expert_gate", None) is None
            and getattr(self, "routed_output_transform", None) is None
            and not getattr(self, "_fused_output_is_reduced", False)
            and in_dtype != torch.float16
        )
        self._xmesh_r19_fuse_ok = bool(can_fuse)
        if can_fuse:
            apply_scale = getattr(self, "apply_routed_scale_to_output", True)
            qm._xmesh_r19_fuse_scale = (
                float(getattr(self, "routed_scaling_factor", 1.0)) if apply_scale else 1.0
            )
            qm._xmesh_r19_fuse_enabled = True
            qm._xmesh_r19_fused_last = False
        elif qm is not None:
            qm._xmesh_r19_fuse_enabled = False
            qm._xmesh_r19_fused_last = False

    def _patched_method_apply(
        self,
        layer,
        x,
        topk_weights,
        topk_ids,
        shared_experts,
        shared_experts_input,
    ):
        self._xmesh_r19_fused_last = False
        if not getattr(self, "_xmesh_r19_fuse_enabled", False) or shared_experts is None or x.dtype == torch.float16:
            return orig_method_apply(
                self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
            )
        afd_metadata = get_afd_meta()
        conn = getattr(afd_metadata, "connector", None)
        # Only fuse if connector accepts residual/combine_scale (XMeshAFDConnectorV2)
        if conn is None or not hasattr(conn, "_static_t2p_pending"):
            return orig_method_apply(
                self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
            )
        if self.tp_size > 1 and callable(stage_ntok) and callable(get_stage_idx) and callable(unroute_tp):
            num_tokens = stage_ntok(afd_metadata, get_stage_idx(afd_metadata))
            topk_ids = unroute_tp(topk_ids, num_tokens)
        stage_idx = send_attn(
            afd_metadata,
            x,
            layer_idx=self.layer_idx,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
        )
        assert shared_experts_input is not None
        shared_experts(shared_experts_input, se_order.MK_INTERNAL_OVERLAPPED)
        x = dbo_yield(x, role="attention")
        # Peek _output[_output_idx] WITHOUT calling shared_experts.output (which
        # pops the slot to None and would break MoERunner._apply_quant_method's
        # subsequent read of self._shared_experts.output).
        sh_buf = getattr(shared_experts, "_output", None)
        sh_idx = getattr(shared_experts, "_output_idx", 0)
        sh_out = sh_buf[sh_idx] if (sh_buf is not None and sh_idx < len(sh_buf)) else None
        if sh_out is not None and sh_out.shape == x.shape and sh_out.dtype == x.dtype:
            fuse_scale = float(getattr(self, "_xmesh_r19_fuse_scale", 1.0))
            self._xmesh_r19_fused_last = True
            return conn.recv_ffn_output(
                ref_tensor=torch.empty_like(x),
                ubatch_idx=stage_idx,
                residual=sh_out,
                combine_scale=fuse_scale,
            )
        return conn.recv_ffn_output(
            ref_tensor=torch.empty_like(x),
            ubatch_idx=stage_idx,
        )

    def _patched_runner_forward(
        self,
        hidden_states,
        router_logits,
        input_ids=None,
        shared_experts_input=None,
    ):
        if not getattr(self, "_xmesh_r19_fuse_ok", False) or hidden_states.dtype == torch.float16:
            return orig_runner_fwd(
                self,
                hidden_states,
                router_logits,
                input_ids=input_ids,
                shared_experts_input=shared_experts_input,
            )
        orig_hs, orig_sh = hidden_states, shared_experts_input
        if shared_experts_input is None:
            hidden_states, shared_experts_input = self.apply_routed_input_transform(hidden_states)
        hidden_states, og_hidden_dim_pre_xform, og_hidden_dim_post_xform = (
            self._maybe_pad_hidden_states(shared_experts_input, hidden_states)
        )
        if og_hidden_dim_pre_xform is not None:
            # Padding active: disable fused path cleanly and fall back
            self._quant_method._xmesh_r19_fuse_enabled = False
            return orig_runner_fwd(
                self,
                orig_hs,
                router_logits,
                input_ids=input_ids,
                shared_experts_input=orig_sh,
            )
        result = self._forward_entry(
            hidden_states,
            router_logits,
            shared_experts_input,
            input_ids,
            self._encode_layer_name(),
            self.moe_config.hidden_dim_unpadded
            if self._quant_method.has_unpadded_output
            else 0,
        )
        # fused_output already contains (shared_output + routed_scaling_factor * routed_output)
        _shared_output, fused_output = unpack_fn(result)
        if not getattr(self._quant_method, "_xmesh_r19_fused_last", False):
            if getattr(self, "apply_routed_scale_to_output", True) and self.routed_scaling_factor != 1.0:
                fused_output = fused_output * self.routed_scaling_factor
            if _shared_output is not None:
                fused_output = fused_output + _shared_output
        fused_output = self._maybe_reduce_final_output(
            fused_output, og_hidden_dim_post_xform, self._fused_output_is_reduced
        )
        return self._maybe_add_zero_expert_output(fused_output)

    runner_cls.__init__ = _patched_runner_init
    runner_cls.forward = _patched_runner_forward
    method_cls.apply = _patched_method_apply
    runner_cls._xmesh_r19_combine_fused = True
    return True


if os.environ.get("_XMESH_SITECUSTOMIZE_IN_PROGRESS") != "1":
    os.environ["_XMESH_SITECUSTOMIZE_IN_PROGRESS"] = "1"
    try:
        install_xmesh_afd_plugin()
    finally:
        os.environ.pop("_XMESH_SITECUSTOMIZE_IN_PROGRESS", None)
