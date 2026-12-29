#!/usr/bin/env python3
"""R20-Opt B: CDNA3 (gfx942) FP8 LM Head via AITER `gemm_a8w8_bpreshuffle`.

Motivation (A-side inter-step microscopy on gfx942):
  - `LM Head` (N=154880, K=6144, ~1.90 GB BF16 weights) is invoked 4x per decode step
    (1x Target + 3x MTP Draft), dominating A-side inter-step GPU time.
  - Quantizing `lm_head.weight` once to per-row FP8 E4M3FNUZ + layout=(16,16) preshuffle
    and running `ops.scaled_fp8_quant(..., use_per_token_if_dynamic=True)` +
    `aiter.gemm_a8w8_bpreshuffle` accelerates each LM Head projection >2.2x.
  - In `all` mode, when `lm_head.weight` is not tied to any embedding layer, replacing
    `lm_head.weight.data` with the preshuffled FP8 tensor during `profile_run` (before
    vLLM's `determine_available_memory`) frees ~0.95 GB HBM per Attention GPU for KV cache.

Env toggle:
  XMESH_R20_FP8_LM_HEAD = "all" (default) | "mtp" | "0"
"""
from __future__ import annotations

import gc
import importlib
import os
import sys
import threading
from typing import Any, Dict, Optional, Tuple

_FP8_MAX_FNUZ = 240.0
_QUANT_CHUNK_ROWS = 16384

_TLS = threading.local()
# Map orig_weight_id -> (w_shuf_fp8, w_scale_fp32)
_FP8_HEAD_CACHE: Dict[int, Tuple[Any, Any]] = {}


def get_fp8_lmhead_mode() -> str:
    raw = os.environ.get("XMESH_R20_FP8_LM_HEAD", "all").strip().lower()
    if raw in ("0", "false", "no", "off", "none", ""):
        return "off"
    if raw in ("mtp", "draft", "mtp_only"):
        return "mtp"
    if raw in ("all", "1", "true", "yes", "on"):
        return "all"
    return "off"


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


def _is_weight_tied_to_embedding(lm_head: Any) -> bool:
    """Return True if `lm_head.weight` shares storage with a non-LM-head embedding layer."""
    try:
        import torch  # type: ignore[import-not-found]
        vpe_mod = importlib.import_module("vllm.model_executor.layers.vocab_parallel_embedding")
        vpe_cls = getattr(vpe_mod, "VocabParallelEmbedding", None)
        plm_cls = getattr(vpe_mod, "ParallelLMHead", None)
        if vpe_cls is None or plm_cls is None:
            return True  # conservative
        w = getattr(lm_head, "weight", None)
        if w is None or not isinstance(w, torch.Tensor):
            return True
        target_ptr = int(w.data_ptr())
        for obj in gc.get_objects():
            if isinstance(obj, vpe_cls) and not isinstance(obj, plm_cls):
                ew = getattr(obj, "weight", None)
                if isinstance(ew, torch.Tensor) and int(ew.data_ptr()) == target_ptr:
                    return True
        return False
    except Exception:
        return True  # conservative on error


def _quantize_and_preshuffle_weight(
    lm_head: Any,
    *,
    replace_bf16_if_untied: bool,
) -> Optional[Tuple[Any, Any]]:
    """Lazily quantize BF16 `lm_head.weight` [N, K] to per-row FP8 E4M3FNUZ + preshuffle."""
    entry = getattr(lm_head, "_r20_fp8_entry", None)
    if entry is not None:
        return entry

    w = getattr(lm_head, "weight", None)
    if w is None:
        return None
    wid = id(w)
    wptr = int(w.data_ptr())
    cached = _FP8_HEAD_CACHE.get(wid) or _FP8_HEAD_CACHE.get(wptr)
    if cached is not None:
        lm_head._r20_fp8_entry = cached
        return cached

    import torch  # type: ignore[import-not-found]
    import aiter  # type: ignore[import-not-found]
    from aiter.ops.shuffle import shuffle_weight  # type: ignore[import-not-found]

    if w.dim() != 2 or not w.is_cuda or w.dtype != torch.bfloat16:
        return None
    N, K = int(w.shape[0]), int(w.shape[1])
    if (N % 16) != 0 or (K % 16) != 0 or N == 0 or K == 0:
        return None

    dev = w.device
    w_scale = torch.empty((N, 1), dtype=torch.float32, device=dev)
    w_fp8 = torch.empty((N, K), dtype=torch.float8_e4m3fnuz, device=dev)
    with torch.no_grad():
        for start in range(0, N, _QUANT_CHUNK_ROWS):
            end = min(start + _QUANT_CHUNK_ROWS, N)
            chunk = w[start:end].float()
            amax = chunk.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
            sc = amax / _FP8_MAX_FNUZ
            w_scale[start:end] = sc
            w_fp8[start:end] = (chunk / sc).clamp(-_FP8_MAX_FNUZ, _FP8_MAX_FNUZ).to(torch.float8_e4m3fnuz)
            del chunk, amax, sc
        w_shuf = shuffle_weight(w_fp8, layout=(16, 16))
        del w_fp8

    entry = (w_shuf, w_scale)
    _FP8_HEAD_CACHE[wid] = entry
    _FP8_HEAD_CACHE[wptr] = entry
    _FP8_HEAD_CACHE[int(w_shuf.data_ptr())] = entry
    lm_head._r20_fp8_entry = entry

    freed_bf16 = False
    if replace_bf16_if_untied and not _is_weight_tied_to_embedding(lm_head):
        try:
            w.data = w_shuf
            torch.cuda.empty_cache()
            freed_bf16 = True
        except Exception as exc:
            print(f"[r20_lmhead_ops] WARNING: could not release BF16 lm_head storage: {exc}", file=sys.stderr)

    print(
        f"[XMESH_R20_LMHEAD] Quantized & preshuffled lm_head weight ({N}x{K}) to FP8 "
        f"(freed_bf16={freed_bf16}, mode={get_fp8_lmhead_mode()})",
        file=sys.stderr,
        flush=True,
    )
    return entry


def install_runtime_hooks() -> Dict[str, Any]:
    """Install HIPGraph-safe FP8 LM Head hook on CDNA3 (`gfx942`)."""
    mode = get_fp8_lmhead_mode()
    out: Dict[str, Any] = {"mode": mode, "patched": False}
    if mode == "off" or not _is_gfx942_rocm():
        return out

    try:
        import torch  # type: ignore[import-not-found]
        import aiter  # type: ignore[import-not-found]
        from vllm import _custom_ops as ops  # type: ignore[import-not-found]
        lp_mod = importlib.import_module("vllm.model_executor.layers.logits_processor")
        lp_cls = getattr(lp_mod, "LogitsProcessor", None)
        if lp_cls is None or not hasattr(lp_cls, "_apply_head"):
            return out
        if getattr(lp_cls, "_xmesh_r20_fp8_lmhead_patched", False):
            out["patched"] = True
            return out

        # If mode == "mtp", wrap DeepSeekMultiTokenPredictor.compute_logits to set a TLS flag.
        if mode == "mtp":
            try:
                mtp_mod = importlib.import_module("vllm.model_executor.models.deepseek_mtp")
                mtp_cls = getattr(mtp_mod, "DeepSeekMultiTokenPredictor", None)
                if mtp_cls is not None and hasattr(mtp_cls, "compute_logits"):
                    orig_mtp_cl = mtp_cls.compute_logits

                    def _r20_mtp_compute_logits(self, hidden_states, spec_step_idx=0):
                        prev = getattr(_TLS, "in_mtp_lmhead", False)
                        _TLS.in_mtp_lmhead = True
                        try:
                            return orig_mtp_cl(self, hidden_states, spec_step_idx)
                        finally:
                            _TLS.in_mtp_lmhead = prev

                    mtp_cls.compute_logits = _r20_mtp_compute_logits
                    out["mtp_scoped"] = True
                else:
                    print("[r20_lmhead_ops] WARNING: DeepSeekMultiTokenPredictor not found; skipping mtp mode", file=sys.stderr)
                    return out
            except Exception as exc:
                print(f"[r20_lmhead_ops] WARNING: failed to wrap DeepSeekMultiTokenPredictor: {exc}", file=sys.stderr)
                return out

        orig_apply_head = lp_cls._apply_head
        _hit_logged = [False]

        def _r20_apply_head(self, lm_head, hidden_states, embedding_bias):
            use_fp8 = (mode == "all") or bool(getattr(_TLS, "in_mtp_lmhead", False))
            if (
                use_fp8
                and embedding_bias is None
                and hidden_states.is_cuda
                and hidden_states.dtype == torch.bfloat16
                and (self.head_dtype is None or self.head_dtype == torch.bfloat16)
            ):
                entry = getattr(lm_head, "_r20_fp8_entry", None)
                if entry is None:
                    # Never allocate/quantize inside HIPGraph capture
                    is_cap = getattr(torch.cuda, "is_current_stream_capturing", None)
                    if not (callable(is_cap) and is_cap()):
                        entry = _quantize_and_preshuffle_weight(
                            lm_head,
                            replace_bf16_if_untied=(mode == "all"),
                        )
                if entry is not None:
                    w_shuf, w_scale = entry
                    flat = hidden_states.reshape(-1, hidden_states.shape[-1])
                    if flat.shape[0] == 0:
                        return torch.empty(
                            (*hidden_states.shape[:-1], w_shuf.shape[0]),
                            dtype=torch.bfloat16,
                            device=flat.device,
                        )
                    if not flat.is_contiguous():
                        flat = flat.contiguous()
                    x_fp8, x_scale = ops.scaled_fp8_quant(flat, use_per_token_if_dynamic=True)
                    logits = aiter.gemm_a8w8_bpreshuffle(
                        x_fp8, w_shuf, x_scale, w_scale, None, torch.bfloat16
                    )
                    if not _hit_logged[0]:
                        _hit_logged[0] = True
                        print(
                            f"[XMESH_R20_LMHEAD] Active FP8 bpreshuffle GEMM: "
                            f"x={tuple(flat.shape)} w={tuple(w_shuf.shape)} mode={mode}",
                            file=sys.stderr,
                            flush=True,
                        )
                    return logits.view(*hidden_states.shape[:-1], w_shuf.shape[0])
            return orig_apply_head(self, lm_head, hidden_states, embedding_bias)

        lp_cls._apply_head = _r20_apply_head
        lp_cls._xmesh_r20_fp8_lmhead_patched = True
        out["patched"] = True
        return out
    except Exception as exc:
        print(f"[r20_lmhead_ops] WARNING: install_runtime_hooks failed: {exc}", file=sys.stderr)
        return out
