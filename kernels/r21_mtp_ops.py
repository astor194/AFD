#!/usr/bin/env python3
"""R21-Opt 3: AMD gfx942 Fused MTP Pre-Projection (where+enorm+hnorm+cat+FP8) + FP8 eh_proj.

Motivation (R21 Step 0 Microscopy on A-side interstep):
  - `DeepSeekMultiTokenPredictorLayer.eh_proj` ([6144, 12288], 151 MB) is unquantized BF16
    and called 3x per decode step (453 MB weight traffic/step), preceded by 5 small kernels
    (eq, where, enorm, hnorm, cat).
  - Fusing where(pos==0)+enorm+hnorm+cat+per-token FP8 quant into 1 register-resident CDNA3
    HIP kernel and running `eh_proj` via per-row FP8 E4M3FNUZ `(16,16)` preshuffle +
    `aiter.gemm_a8w8_bpreshuffle` cuts weight bandwidth 2x, eliminates 5 glue launches x 3,
    and frees ~75 MB HBM per A rank.

Env toggle:
  XMESH_R21_FP8_EH_PROJ = "1" (default) | "0"
"""
from __future__ import annotations

import fcntl
import hashlib
import importlib
import importlib.util
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

_HERE = Path(__file__).resolve().parent
_HIP_SRC = _HERE / "r21_mtp_ops_gfx942.hip"

_FP8_MAX_FNUZ = 240.0
_EXT_MOD: Any = None
_LOAD_FAILED: bool = False
_FP8_EH_CACHE: Dict[int, Tuple[Any, Any]] = {}


def is_fp8_eh_proj_enabled() -> bool:
    raw = os.environ.get("XMESH_R21_FP8_EH_PROJ", "1").strip().lower()
    return raw in ("1", "true", "yes", "on")


def _is_gfx942_rocm() -> bool:
    try:
        import torch  # type: ignore[import-not-found]
        if getattr(getattr(torch, "version", None), "hip", None) is None:
            return False
        if not torch.cuda.is_available():
            return False
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        return "gfx942" in str(getattr(props, "gcnArchName", "") or "")
    except Exception:
        return False


def _source_tag() -> str:
    h = hashlib.sha256(_HIP_SRC.read_bytes()).hexdigest()[:12]
    py = f"py{sys.version_info.major}{sys.version_info.minor}"
    return f"r21_mtp_ops_gfx942_{py}_{h}"


def _resolve_cache_dir() -> Path:
    for env_key in ("XMESH_R21_EXT_CACHE", "XMESH_R20_EXT_CACHE", "XMESH_R19_EXT_CACHE"):
        c = os.environ.get(env_key, "").strip()
        if c:
            try:
                p = Path(c)
                p.mkdir(parents=True, exist_ok=True)
                return p
            except Exception:
                continue
    p = Path(tempfile.gettempdir()) / "r21_mtp_ext"
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_ext(*, fail_fast: bool = False) -> Any:
    global _EXT_MOD, _LOAD_FAILED
    if _EXT_MOD is not None:
        return _EXT_MOD
    if _LOAD_FAILED and not fail_fast:
        return None
    if not _HIP_SRC.is_file() or not _is_gfx942_rocm():
        _LOAD_FAILED = True
        if fail_fast:
            raise RuntimeError("r21_mtp_ops_gfx942 requires ROCm gfx942 and .hip source")
        return None
    try:
        import torch  # noqa: F401
        from torch.utils.cpp_extension import load

        tag = _source_tag()
        cache_root = _resolve_cache_dir()
        build_dir = cache_root / tag
        build_dir.mkdir(parents=True, exist_ok=True)
        so_path = build_dir / f"{tag}.so"
        lock_path = cache_root / f"{tag}.lock"

        if so_path.is_file():
            spec = importlib.util.spec_from_file_location(tag, str(so_path))
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                _EXT_MOD = mod
                return _EXT_MOD

        with open(lock_path, "w") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                if so_path.is_file():
                    spec = importlib.util.spec_from_file_location(tag, str(so_path))
                    if spec is not None and spec.loader is not None:
                        mod = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(mod)
                        _EXT_MOD = mod
                        return _EXT_MOD

                cu_copy = build_dir / f"{tag}.cu"
                shutil.copyfile(_HIP_SRC, cu_copy)
                prev_arch = os.environ.get("PYTORCH_ROCM_ARCH")
                os.environ["PYTORCH_ROCM_ARCH"] = "gfx942"
                try:
                    mod = load(
                        name=tag,
                        sources=[str(cu_copy)],
                        build_directory=str(build_dir),
                        extra_cuda_cflags=["-O3", "--offload-arch=gfx942"],
                        verbose=False,
                    )
                finally:
                    if prev_arch is None:
                        os.environ.pop("PYTORCH_ROCM_ARCH", None)
                    else:
                        os.environ["PYTORCH_ROCM_ARCH"] = prev_arch
                _EXT_MOD = mod
                return _EXT_MOD
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    except Exception as exc:
        _LOAD_FAILED = True
        print(f"[r21_mtp_ops] WARNING: failed to build/load gfx942 ext: {exc}", file=sys.stderr)
        if fail_fast:
            raise
        return None


def _quantize_and_preshuffle_eh_proj(eh_proj: Any) -> Optional[Tuple[Any, Any]]:
    entry = getattr(eh_proj, "_r21_fp8_entry", None)
    if entry is not None:
        return entry

    w = getattr(eh_proj, "weight", None)
    if w is None:
        return None
    wid = id(w)
    wptr = int(w.data_ptr())
    cached = _FP8_EH_CACHE.get(wid) or _FP8_EH_CACHE.get(wptr)
    if cached is not None:
        eh_proj._r21_fp8_entry = cached
        return cached

    import torch  # type: ignore[import-not-found]
    from aiter.ops.shuffle import shuffle_weight  # type: ignore[import-not-found]

    if w.dim() != 2 or not w.is_cuda or w.dtype != torch.bfloat16:
        return None
    N, K = int(w.shape[0]), int(w.shape[1])
    if (N % 16) != 0 or (K % 16) != 0 or N == 0 or K == 0:
        return None

    with torch.no_grad():
        wf = w.float()
        amax = wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
        w_scale = (amax / _FP8_MAX_FNUZ).contiguous()
        w_fp8 = (wf / w_scale).clamp(-_FP8_MAX_FNUZ, _FP8_MAX_FNUZ).to(torch.float8_e4m3fnuz)
        w_shuf = shuffle_weight(w_fp8, layout=(16, 16))
        del wf, amax, w_fp8

    entry = (w_shuf, w_scale)
    _FP8_EH_CACHE[wid] = entry
    _FP8_EH_CACHE[wptr] = entry
    _FP8_EH_CACHE[int(w_shuf.data_ptr())] = entry
    eh_proj._r21_fp8_entry = entry

    freed_bf16 = False
    try:
        w.data = w_shuf
        torch.cuda.empty_cache()
        freed_bf16 = True
    except Exception as exc:
        print(f"[r21_mtp_ops] WARNING: could not release BF16 eh_proj storage: {exc}", file=sys.stderr)

    print(
        f"[XMESH_R21_MTP] Quantized & preshuffled eh_proj ({N}x{K}) to FP8 (freed_bf16={freed_bf16})",
        file=sys.stderr,
        flush=True,
    )
    return entry


def install_runtime_hooks() -> Dict[str, Any]:
    """Install HIPGraph-safe fused MTP eh_proj hook on AMD gfx942."""
    enabled = is_fp8_eh_proj_enabled()
    out: Dict[str, Any] = {"enabled": enabled, "patched": False, "ext_loaded": False}
    if not enabled or not _is_gfx942_rocm():
        return out

    try:
        import torch  # type: ignore[import-not-found]
        import aiter  # type: ignore[import-not-found]
        from vllm.distributed import (  # type: ignore[import-not-found]
            tensor_model_parallel_all_gather,
            tensor_model_parallel_all_reduce,
        )

        ext = load_ext(fail_fast=False)
        out["ext_loaded"] = (ext is not None)
        if ext is None:
            return out

        def _run_fused_eh_proj(self, positions, previous_hidden_states, inputs_embeds, hit_logged):
            if (
                inputs_embeds is not None
                and inputs_embeds.is_cuda
                and previous_hidden_states.is_cuda
                and inputs_embeds.dtype == torch.bfloat16
                and previous_hidden_states.dtype == torch.bfloat16
                and inputs_embeds.dim() == 2
                and previous_hidden_states.shape == inputs_embeds.shape
                and inputs_embeds.shape[0] > 0
                and (inputs_embeds.shape[1] % 4) == 0
                and inputs_embeds.stride(-1) == 1
                and previous_hidden_states.stride(-1) == 1
                and getattr(self.eh_proj, "bias", None) is None
                and getattr(self.enorm, "weight", None) is not None
                and getattr(self.hnorm, "weight", None) is not None
            ):
                entry = getattr(self.eh_proj, "_r21_fp8_entry", None)
                if entry is None:
                    is_cap = getattr(torch.cuda, "is_current_stream_capturing", None)
                    if not (callable(is_cap) and is_cap()):
                        entry = _quantize_and_preshuffle_eh_proj(self.eh_proj)
                if entry is not None:
                    w_shuf, w_scale = entry
                    M, H = int(inputs_embeds.shape[0]), int(inputs_embeds.shape[1])
                    dev = inputs_embeds.device
                    out_fp8 = torch.empty((M, 2 * H), dtype=torch.float8_e4m3fnuz, device=dev)
                    out_scale = torch.empty((M, 1), dtype=torch.float32, device=dev)
                    pos_c = positions if positions.is_contiguous() else positions.contiguous()
                    ext.fused_mtp_eh_norm_cat_fp8(
                        inputs_embeds,
                        previous_hidden_states,
                        pos_c,
                        self.enorm.weight,
                        self.hnorm.weight,
                        out_fp8,
                        out_scale,
                        float(self.enorm.variance_epsilon),
                        float(self.hnorm.variance_epsilon),
                    )
                    hidden_states = aiter.gemm_a8w8_bpreshuffle(
                        out_fp8, w_shuf, out_scale, w_scale, None, torch.bfloat16
                    )
                    if not hit_logged[0]:
                        hit_logged[0] = True
                        print(
                            f"[XMESH_R21_MTP] Active fused where+enorm+hnorm+cat+FP8 eh_proj "
                            f"({type(self).__name__}): M={M} H={H} w={tuple(w_shuf.shape)}",
                            file=sys.stderr,
                            flush=True,
                        )
                    return hidden_states
            return None

        patched_classes = []

        # 1. AMD DeepseekV32 / GlmMoeDsa MTP layer (`vllm.models.deepseek_v32.amd.mtp`)
        try:
            v32_mtp_mod = importlib.import_module("vllm.models.deepseek_v32.amd.mtp")
            v32_cls = getattr(v32_mtp_mod, "DeepseekV32MultiTokenPredictorLayer", None)
            if v32_cls is not None and hasattr(v32_cls, "forward"):
                if not getattr(v32_cls, "_xmesh_r21_eh_proj_patched", False):
                    orig_v32_fwd = v32_cls.forward
                    _hit_v32 = [False]

                    def _r21_v32_mtp_forward(
                        self,
                        input_ids,
                        positions,
                        previous_hidden_states,
                        inputs_embeds=None,
                        spec_step_index=0,
                    ):
                        hs = _run_fused_eh_proj(
                            self, positions, previous_hidden_states, inputs_embeds, _hit_v32
                        )
                        if hs is not None:
                            hidden_states, residual = self.mtp_block(
                                positions=positions, hidden_states=hs, residual=None
                            )
                            hidden_states = tensor_model_parallel_all_reduce(hidden_states)
                            hidden_states = residual + hidden_states
                            hidden_states = self.shared_head.norm(hidden_states)
                            return hidden_states, hidden_states
                        return orig_v32_fwd(
                            self,
                            input_ids=input_ids,
                            positions=positions,
                            previous_hidden_states=previous_hidden_states,
                            inputs_embeds=inputs_embeds,
                            spec_step_index=spec_step_index,
                        )

                    v32_cls.forward = _r21_v32_mtp_forward
                    v32_cls._xmesh_r21_eh_proj_patched = True
                patched_classes.append("DeepseekV32MultiTokenPredictorLayer")
        except Exception:
            pass

        # 2. Generic DeepSeek MTP layer (`vllm.model_executor.models.deepseek_mtp`)
        try:
            mtp_mod = importlib.import_module("vllm.model_executor.models.deepseek_mtp")
            layer_cls = getattr(mtp_mod, "DeepSeekMultiTokenPredictorLayer", None)
            if layer_cls is not None and hasattr(layer_cls, "forward"):
                if not getattr(layer_cls, "_xmesh_r21_eh_proj_patched", False):
                    orig_forward = layer_cls.forward
                    _hit_ds = [False]

                    def _r21_mtp_layer_forward(
                        self,
                        input_ids,
                        positions,
                        previous_hidden_states,
                        inputs_embeds=None,
                        spec_step_index=0,
                    ):
                        hs = _run_fused_eh_proj(
                            self, positions, previous_hidden_states, inputs_embeds, _hit_ds
                        )
                        if hs is not None:
                            hidden_states, residual = self.mtp_block(
                                positions=positions,
                                hidden_states=hs,
                                residual=None,
                            )
                            hidden_states = residual + hidden_states
                            if self.mtp_block.use_sequence_parallel_moe:
                                hidden_states = tensor_model_parallel_all_gather(hidden_states, 0)
                                hidden_states = hidden_states[: positions.shape[0]]
                            return hidden_states, self.shared_head(hidden_states)
                        return orig_forward(
                            self,
                            input_ids=input_ids,
                            positions=positions,
                            previous_hidden_states=previous_hidden_states,
                            inputs_embeds=inputs_embeds,
                            spec_step_index=spec_step_index,
                        )

                    layer_cls.forward = _r21_mtp_layer_forward
                    layer_cls._xmesh_r21_eh_proj_patched = True
                patched_classes.append("DeepSeekMultiTokenPredictorLayer")
        except Exception:
            pass

        out["patched"] = len(patched_classes) > 0
        out["patched_classes"] = patched_classes
        return out
    except Exception as exc:
        print(f"[r21_mtp_ops] WARNING: install_runtime_hooks failed: {exc}", file=sys.stderr)
        return out
