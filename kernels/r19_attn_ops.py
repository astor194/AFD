#!/usr/bin/env python3
"""R19 Step 2 Python loader & HIPGraph-safe runtime hooks for AMD gfx942 Attention glue ops:
  - Step 2A (XMESH_R19_FUSE_CONCAT_QUANT=1):
      Fuses _DecodeConcatQuantFP8 (torch.cat + scaled_fp8_quant) -> 1 HIP kernel (-0.65 ms/step).
  - Step 2B (XMESH_R19_FUSE_INDEXER_PREP=1):
      Fuses Indexer Q-RoPE+Quant+Weights & K-LayerNorm+RoPE -> 2 HIP kernels (-0.55 ms/step).
  - Step 2D-1 (XMESH_R19_FUSE_DUAL_RMSNORM=1):
      Provides fused_dual_rms_norm(q_c, q_w, kv_c, kv_w) helper for MLA q_a+kv_a norms.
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
from typing import Any, Dict, Optional

_HERE = Path(__file__).resolve().parent
_HIP_SRC = _HERE / "r19_attn_ops_gfx942.hip"

_EXT_MOD: Any = None
_LOAD_FAILED: bool = False
_B2_MAX_DECODE_M = 64
_B2_FP8_GROUP_MAX = 240.0  # verified vs rocm_aiter_ops.group_fp8_quant on gfx942!


def _safe_version(t: Any) -> Optional[int]:
    return None if t.is_inference() else int(t._version)


def is_rocm_build() -> bool:
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:
        return False
    return getattr(getattr(torch, "version", None), "hip", None) is not None


def is_gfx942_rocm() -> bool:
    if not is_rocm_build():
        return False
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:
        return False
    if not torch.cuda.is_available():
        return False
    try:
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        return "gfx942" in str(getattr(props, "gcnArchName", "") or "")
    except Exception:
        return False


def _source_tag() -> str:
    h = hashlib.sha256(_HIP_SRC.read_bytes()).hexdigest()[:12]
    py = f"py{sys.version_info.major}{sys.version_info.minor}"
    return f"r19_attn_ops_gfx942_{py}_{h}"


def _resolve_cache_dir() -> Path:
    env_dir = os.environ.get("XMESH_R19_EXT_CACHE", "").strip()
    candidates = [env_dir] if env_dir else []
    candidates.append(os.path.join(tempfile.gettempdir(), "r19_attn_ext"))
    for c in candidates:
        if not c:
            continue
        try:
            p = Path(c)
            p.mkdir(parents=True, exist_ok=True)
            return p
        except Exception:
            continue
    raise RuntimeError("Cannot create build cache dir for r19_attn_ops_gfx942")


def load_ext(*, fail_fast: bool = False) -> Any:
    global _EXT_MOD, _LOAD_FAILED
    if _EXT_MOD is not None:
        return _EXT_MOD
    if _LOAD_FAILED and not fail_fast:
        return None
    if not _HIP_SRC.is_file() or not is_gfx942_rocm():
        _LOAD_FAILED = True
        if fail_fast:
            raise RuntimeError("r19_attn_ops_gfx942 requires ROCm gfx942 and .hip source")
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
        print(f"[r19_attn_ops] WARNING: failed to build/load gfx942 ext: {exc}", file=sys.stderr)
        if fail_fast:
            raise
        return None


def fused_decode_concat_quant_fp8(
    decode_ql_nope: Any,
    decode_q_pe: Any,
    scale: Any,
) -> Optional[Any]:
    import torch

    ext = load_ext(fail_fast=False)
    if ext is None:
        return None
    if (
        decode_ql_nope.dim() != 3
        or decode_q_pe.dim() != 3
        or decode_ql_nope.dtype != torch.bfloat16
        or decode_q_pe.dtype != torch.bfloat16
        or scale is None
        or scale.dtype != torch.float32
        or scale.numel() != 1
        or decode_ql_nope.stride(-1) != 1
        or decode_q_pe.stride(-1) != 1
    ):
        return None
    M, H, D_nope = decode_ql_nope.shape
    M2, H2, D_pe = decode_q_pe.shape
    if (
        M != M2
        or H != H2
        or (D_nope % 4) != 0
        or (D_pe % 4) != 0
        or (decode_ql_nope.stride(0) % 4) != 0
        or (decode_ql_nope.stride(1) % 4) != 0
        or (decode_q_pe.stride(0) % 4) != 0
        or (decode_q_pe.stride(1) % 4) != 0
        or (decode_ql_nope.data_ptr() % 8) != 0
        or (decode_q_pe.data_ptr() % 8) != 0
    ):
        return None
    out = torch.empty((M, H, D_nope + D_pe), dtype=torch.float8_e4m3fnuz, device=decode_ql_nope.device)
    ext.fused_decode_concat_quant_fp8(decode_ql_nope, decode_q_pe, scale.reshape(1), out)
    return out


def fused_indexer_qk_prep(
    q: Any,
    kw: Any,
    positions: Any,
    cos_sin_cache: Any,
    ln_weight: Any,
    ln_bias: Optional[Any],
    *,
    combined_scale: float,
    ln_eps: float = 1e-6,
    is_neox: bool = True,
    use_ue8m0: bool = True,
):
    import torch

    ext = load_ext(fail_fast=False)
    if ext is None:
        return None
    if (
        q.dim() != 3
        or kw.dim() != 2
        or q.dtype != torch.bfloat16
        or kw.dtype != torch.bfloat16
        or q.size(2) != 128
        or q.stride(-1) != 1
        or kw.stride(-1) != 1
        or ln_weight.dtype != torch.float32
        or not ln_weight.is_contiguous()
        or cos_sin_cache.dim() != 2
        or cos_sin_cache.size(1) != 64
        or cos_sin_cache.stride(-1) != 1
        or cos_sin_cache.dtype not in (torch.float32, torch.bfloat16)
        or positions.dtype not in (torch.int64, torch.int32)
        or not positions.is_contiguous()
    ):
        return None
    if ln_bias is not None and (ln_bias.dtype != torch.float32 or not ln_bias.is_contiguous()):
        return None
    M, H, D = q.shape
    if kw.size(0) != M or kw.size(1) != D + H or positions.numel() < M:
        return None

    q_fp8 = torch.empty((M, H, D), dtype=torch.float8_e4m3fnuz, device=q.device)
    w_out = torch.empty((M, H), dtype=torch.float32, device=q.device)
    k_out = torch.empty((M, D), dtype=torch.bfloat16, device=q.device)
    ext.fused_indexer_qk_prep(
        q,
        kw,
        positions,
        cos_sin_cache,
        ln_weight,
        ln_bias,
        q_fp8,
        w_out,
        k_out,
        float(combined_scale),
        float(ln_eps),
        bool(is_neox),
        bool(use_ue8m0),
    )
    return q_fp8, k_out, w_out


def fused_dual_rms_norm(
    q_in: Any,
    q_w: Any,
    eps_q: float,
    kv_in: Any,
    kv_w: Any,
    eps_kv: float,
    *,
    emit_fp8_g128: bool = False,
    fp8_max: float = _B2_FP8_GROUP_MAX,
):
    import torch

    ext = load_ext(fail_fast=False)
    if ext is None:
        return None
    if (
        q_in.dim() != 2
        or kv_in.dim() != 2
        or q_in.size(0) != kv_in.size(0)
        or q_in.dtype != torch.bfloat16
        or kv_in.dtype != torch.bfloat16
        or q_w.dtype != torch.bfloat16
        or kv_w.dtype != torch.bfloat16
        or q_in.stride(-1) != 1
        or kv_in.stride(-1) != 1
        or not q_w.is_contiguous()
        or not kv_w.is_contiguous()
    ):
        return None
    M = int(q_in.size(0))
    D_q = int(q_in.size(1))
    D_kv = int(kv_in.size(1))
    q_out = torch.empty((M, D_q), dtype=torch.bfloat16, device=q_in.device)
    kv_out = torch.empty((M, D_kv), dtype=torch.bfloat16, device=kv_in.device)
    if (
        emit_fp8_g128
        and 0 < M <= _B2_MAX_DECODE_M
        and D_q == 2048
        and (q_in.stride(0) % 2) == 0
        and (q_in.data_ptr() % 4) == 0
    ):
        q_fp8 = torch.empty((M, D_q), dtype=torch.float8_e4m3fnuz, device=q_in.device)
        q_sc = torch.empty((M, D_q // 128), dtype=torch.float32, device=q_in.device)
        ext.fused_dual_rms_norm_quant_fp8(
            q_in, q_w, q_out, q_fp8, q_sc, float(eps_q),
            kv_in, kv_w, kv_out, float(eps_kv), float(fp8_max),
        )
        q_out._r19_fp8_g128 = (q_fp8, q_sc, _safe_version(q_out), q_out.shape)
        return q_out, kv_out
    ext.fused_dual_rms_norm(q_in, q_w, q_out, float(eps_q), kv_in, kv_w, kv_out, float(eps_kv))
    return q_out, kv_out


def fused_add_rmsnorm_group128_fp8(
    x: Any,
    residual: Any,
    weight: Any,
    eps: float,
    *,
    fp8_max: float = _B2_FP8_GROUP_MAX,
):
    import torch

    ext = load_ext(fail_fast=False)
    if ext is None:
        return None
    if (
        x.dim() != 2
        or residual.dim() != 2
        or x.shape != residual.shape
        or x.dtype != torch.bfloat16
        or residual.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or x.stride(-1) != 1
        or residual.stride(-1) != 1
        or (x.stride(0) % 2) != 0
        or (residual.stride(0) % 2) != 0
        or (x.data_ptr() % 4) != 0
        or (residual.data_ptr() % 4) != 0
        or not weight.is_contiguous()
    ):
        return None
    M, D = int(x.size(0)), int(x.size(1))
    if M <= 0 or M > _B2_MAX_DECODE_M or (D % 128) != 0 or D > 8192 or weight.numel() != D:
        return None
    y_bf16 = torch.empty((M, D), dtype=torch.bfloat16, device=x.device)
    y_fp8 = torch.empty((M, D), dtype=torch.float8_e4m3fnuz, device=x.device)
    y_sc = torch.empty((M, D // 128), dtype=torch.float32, device=x.device)
    ext.fused_add_rmsnorm_group128_fp8(
        x, residual, weight, y_bf16, y_fp8, y_sc, float(eps), float(fp8_max)
    )
    y_bf16._r19_fp8_g128 = (y_fp8, y_sc, _safe_version(y_bf16), y_bf16.shape)
    return y_bf16, residual


def warmup_r19_attn_ops(device: Optional[Any] = None) -> bool:
    return load_ext(fail_fast=False) is not None


def _is_truthy_env(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def install_runtime_hooks(device: Optional[Any] = None) -> Dict[str, bool]:
    """Install worker-process R19 Step 2 AMD gfx942 Attention glue hooks."""
    import torch

    en_catq = _is_truthy_env("XMESH_R19_FUSE_CONCAT_QUANT", default="1")
    en_idx = _is_truthy_env("XMESH_R19_FUSE_INDEXER_PREP", default="1")
    en_dual_rms = _is_truthy_env("XMESH_R19_FUSE_DUAL_RMSNORM", default="1")
    en_rms_fp8 = _is_truthy_env("XMESH_R19_FUSE_RMSNORM_FP8_G128", default="1")
    out = {
        "concat_quant_patched": False,
        "indexer_prep_patched": False,
        "dual_rmsnorm_patched": False,
        "rmsnorm_fp8_g128_patched": False,
    }
    if not (en_catq or en_idx or en_dual_rms or en_rms_fp8) or not is_gfx942_rocm():
        return out
    if not warmup_r19_attn_ops(device=device):
        return out

    # Step 2A: Hook _DecodeConcatQuantFP8.forward_hip
    if en_catq:
        _catq_logged = [False]
        try:
            mla_mod = importlib.import_module("vllm.model_executor.layers.attention.mla_attention")
            cls = getattr(mla_mod, "_DecodeConcatQuantFP8", None)
            if cls is not None and not getattr(cls, "_xmesh_r19_catq_patched", False):
                orig_fwd_hip = cls.forward_hip

                def _r19_forward_hip(self, decode_ql_nope, decode_q_pe, scale, scale_ub=None):
                    if (
                        scale_ub is None
                        and getattr(self, "static", False)
                        and getattr(self, "group_shape", None) is not None
                        and getattr(self.group_shape, "is_per_tensor", lambda: True)()
                    ):
                        res = fused_decode_concat_quant_fp8(decode_ql_nope, decode_q_pe, scale)
                        if res is not None:
                            if not _catq_logged[0]:
                                _catq_logged[0] = True
                                print(
                                    f"[XMESH_R19_ATTN] DecodeConcatQuantFP8 active: "
                                    f"nope={tuple(decode_ql_nope.shape)} pe={tuple(decode_q_pe.shape)}",
                                    file=sys.stderr,
                                    flush=True,
                                )
                            return res
                    return orig_fwd_hip(self, decode_ql_nope, decode_q_pe, scale, scale_ub)

                cls.forward_hip = _r19_forward_hip
                cls._xmesh_r19_catq_patched = True
                out["concat_quant_patched"] = True
            elif cls is not None:
                out["concat_quant_patched"] = True
        except Exception as exc:
            print(f"[r19_attn_ops] WARNING: DecodeConcatQuantFP8 hook failed: {exc}", file=sys.stderr)

    # Step 2B: Hook DeepseekV2 Indexer.forward (Q-RoPE+Quant+Weights & K-LayerNorm+RoPE)
    if en_idx:
        _idx_logged = [False]
        try:
            ds2_mod = importlib.import_module("vllm.model_executor.models.deepseek_v2")
            idx_cls = getattr(ds2_mod, "Indexer", None)
            if idx_cls is not None and not getattr(idx_cls, "_xmesh_r19_idx_patched", False):
                orig_idx_fwd = idx_cls.forward

                def _r19_indexer_forward(self, hidden_states, qr, positions, rotary_emb):
                    # Check ALL preconditions BEFORE running wq_b / wk_weights_proj so
                    # fallback never double-executes GEMMs!
                    cs = getattr(rotary_emb, "cos_sin_cache", None)
                    kn = getattr(self, "k_norm", None)
                    kn_w = getattr(kn, "weight", None)
                    can_fuse = (
                        self.head_dim == 128
                        and self.rope_dim == 64
                        and self.quant_block_size == 128
                        and hidden_states.dim() == 2
                        and hidden_states.size(0) > 0
                        and hidden_states.dtype == torch.bfloat16
                        and qr.dtype == torch.bfloat16
                        and cs is not None
                        and cs.dim() == 2
                        and cs.size(1) == 64
                        and cs.stride(-1) == 1
                        and cs.dtype in (torch.float32, torch.bfloat16)
                        and hasattr(rotary_emb, "is_neox_style")
                        and kn_w is not None
                        and positions.dtype in (torch.int64, torch.int32)
                        and positions.is_contiguous()
                        and positions.numel() >= hidden_states.size(0)
                    )
                    if not can_fuse:
                        return orig_idx_fwd(self, hidden_states, qr, positions, rotary_emb)

                    # Lazily cache FP32 contiguous k_norm weight & bias on the module
                    ln_w_f32 = getattr(self, "_r19_ln_w_f32", None)
                    if ln_w_f32 is None or ln_w_f32.device != kn_w.device:
                        ln_w_f32 = kn_w.detach().to(torch.float32).contiguous()
                        self._r19_ln_w_f32 = ln_w_f32
                        kn_b = getattr(kn, "bias", None)
                        self._r19_ln_b_f32 = (
                            kn_b.detach().to(torch.float32).contiguous()
                            if kn_b is not None
                            else None
                        )
                    ln_b_f32 = getattr(self, "_r19_ln_b_f32", None)

                    q, _ = self.wq_b(qr)
                    q = q.view(-1, self.n_head, self.head_dim)
                    kw, _ = self.wk_weights_proj(hidden_states)
                    res = fused_indexer_qk_prep(
                        q,
                        kw,
                        positions,
                        cs,
                        ln_w_f32,
                        ln_b_f32,
                        combined_scale=float(self.softmax_scale) * float(self.n_head_scale),
                        ln_eps=float(getattr(kn, "variance_epsilon", getattr(kn, "eps", 1e-6))),
                        is_neox=bool(rotary_emb.is_neox_style),
                        use_ue8m0=(self.scale_fmt is not None),
                    )
                    if res is not None:
                        q_fp8, k_rot, weights = res
                        if not _idx_logged[0]:
                            _idx_logged[0] = True
                            print(
                                f"[XMESH_R19_ATTN] IndexerQKPrep active: "
                                f"q={tuple(q.shape)} kw={tuple(kw.shape)} "
                                f"neox={rotary_emb.is_neox_style} ue8m0={self.scale_fmt is not None}",
                                file=sys.stderr,
                                flush=True,
                            )
                        return self.indexer_op(hidden_states, q_fp8, k_rot, weights)
                    # Post-GEMM fallback without re-running wq_b / wk_weights_proj
                    k = kw[:, : self.head_dim]
                    weights = kw[:, self.head_dim :]
                    k = self.k_norm(k)
                    rotary_emb(positions, q[..., : self.rope_dim], k[..., : self.rope_dim].unsqueeze(1))
                    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
                        per_token_group_quant_fp8,
                    )
                    q_fp8, q_scale = per_token_group_quant_fp8(
                        q.view(-1, self.head_dim),
                        self.quant_block_size,
                        column_major_scales=False,
                        use_ue8m0=self.scale_fmt is not None,
                    )
                    q_fp8 = q_fp8.view(-1, self.n_head, self.head_dim)
                    q_scale = q_scale.view(-1, self.n_head)
                    weights = weights * q_scale * (self.softmax_scale * self.n_head_scale)
                    return self.indexer_op(hidden_states, q_fp8, k, weights)

                idx_cls.forward = _r19_indexer_forward
                idx_cls._xmesh_r19_idx_patched = True
                out["indexer_prep_patched"] = True
            elif idx_cls is not None:
                out["indexer_prep_patched"] = True
        except Exception as exc:
            print(f"[r19_attn_ops] WARNING: IndexerQKPrep hook failed: {exc}", file=sys.stderr)

    # Step 2D-1: Hook MultiHeadLatentAttentionWrapper dual RMSNorm (q_a + kv_a in 1 kernel!)
    if en_dual_rms:
        _dual_logged = [False]
        try:
            mla_wrap_mod = importlib.import_module("vllm.model_executor.layers.mla")
            wrap_cls = getattr(mla_wrap_mod, "MultiHeadLatentAttentionWrapper", None)
            if wrap_cls is not None and not getattr(wrap_cls, "_xmesh_r19_dual_rms_patched", False):
                orig_wrap_init = wrap_cls.__init__
                orig_fused_fn = getattr(mla_wrap_mod, "fused_q_kv_rmsnorm", None)

                def _r19_fused_q_kv_rmsnorm(q_c, kv_c, q_w, kv_w, eps):
                    res = fused_dual_rms_norm(
                        q_c, q_w, float(eps), kv_c, kv_w, float(eps),
                        emit_fp8_g128=en_rms_fp8,
                    )
                    if res is not None:
                        if not _dual_logged[0]:
                            _dual_logged[0] = True
                            print(
                                f"[XMESH_R19_ATTN] DualRMSNorm active (emit_fp8_g128={en_rms_fp8}): "
                                f"q_c={tuple(q_c.shape)} kv_c={tuple(kv_c.shape)}",
                                file=sys.stderr,
                                flush=True,
                            )
                        return res
                    if callable(orig_fused_fn):
                        return orig_fused_fn(q_c, kv_c, q_w, kv_w, eps)
                    raise RuntimeError("fused_dual_rms_norm failed and no fallback available")

                def _enable_if_ok(inst):
                    if (
                        getattr(inst, "q_lora_rank", None) is not None
                        and getattr(inst, "q_a_layernorm", None) is not None
                        and getattr(inst, "kv_a_layernorm", None) is not None
                        and getattr(inst.q_a_layernorm, "variance_epsilon", None)
                        == getattr(inst.kv_a_layernorm, "variance_epsilon", None)
                    ):
                        inst.fuse_qkv_rmsnorm = True

                def _r19_wrap_init(self, *args, **kwargs):
                    orig_wrap_init(self, *args, **kwargs)
                    _enable_if_ok(self)

                mla_wrap_mod.fused_q_kv_rmsnorm = _r19_fused_q_kv_rmsnorm
                wrap_cls.__init__ = _r19_wrap_init
                # Also enable on any MultiHeadLatentAttentionWrapper already created before connector init
                import gc
                for obj in gc.get_objects():
                    if isinstance(obj, wrap_cls):
                        _enable_if_ok(obj)
                wrap_cls._xmesh_r19_dual_rms_patched = True
                out["dual_rmsnorm_patched"] = True
            elif wrap_cls is not None:
                out["dual_rmsnorm_patched"] = True
        except Exception as exc:
            print(f"[r19_attn_ops] WARNING: DualRMSNorm hook failed: {exc}", file=sys.stderr)

    # Option B2: Fused input_layernorm (Add+RMSNorm+Group128 FP8) + DualRMSNorm Q FP8 consumer hook
    # Zero global dict! Cached (fp8, scale, version, shape) lives solely on the returned BF16 tensor
    # instance for M <= 64 decode/MTP steps, consumed via try/finally override in apply_weights -> QuantFP8.
    if en_rms_fp8:
        _b2_norm_logged = [False]
        _b2_hit_logged = [False]
        try:
            ln_mod = importlib.import_module("vllm.model_executor.layers.layernorm")
            rms_cls = getattr(ln_mod, "RMSNorm", None)
            ds2_mod = importlib.import_module("vllm.model_executor.models.deepseek_v2")
            dec_cls = getattr(ds2_mod, "DeepseekV2DecoderLayer", None)
            from vllm.model_executor.kernels.linear import AiterFp8BlockScaledMMKernel
            bmm_base = AiterFp8BlockScaledMMKernel.__mro__[1]
            qfp8_mod = importlib.import_module("vllm.model_executor.layers.quantization.input_quant_fp8")
            qfp8_cls = getattr(qfp8_mod, "QuantFP8", None)

            if (
                rms_cls is not None
                and dec_cls is not None
                and bmm_base is not None
                and qfp8_cls is not None
                and not getattr(rms_cls, "_xmesh_r19_b2_patched", False)
            ):
                def _mark_input_ln(layer_obj):
                    iln = getattr(layer_obj, "input_layernorm", None)
                    if iln is not None:
                        iln._r19_emit_fp8_g128 = True
                        if hasattr(iln, "_forward_method"):
                            iln._forward_method = iln.forward_hip

                def _patch_dec_cls(cls_obj):
                    if cls_obj is None or getattr(cls_obj, "_xmesh_r19_dec_patched", False):
                        return
                    orig_init = cls_obj.__init__

                    def _wrapped_init(self, *args, **kwargs):
                        orig_init(self, *args, **kwargs)
                        _mark_input_ln(self)

                    cls_obj.__init__ = _wrapped_init
                    cls_obj._xmesh_r19_dec_patched = True

                _patch_dec_cls(dec_cls)
                try:
                    afd_ds2 = importlib.import_module("afd_plugin.model_executor.models.deepseek_v2")
                    _patch_dec_cls(getattr(afd_ds2, "AFDDeepseekV2DecoderLayer", None))
                except Exception:
                    pass
                orig_rms_hip = rms_cls.forward_hip

                def _r19_rms_forward_hip(self, x, residual=None):
                    if (
                        residual is not None
                        and getattr(self, "_r19_emit_fp8_g128", False)
                        and getattr(self, "weight", None) is not None
                        and getattr(self, "has_weight", True) is not False
                        and x.dim() == 2
                        and 0 < x.size(0) <= _B2_MAX_DECODE_M
                    ):
                        res = fused_add_rmsnorm_group128_fp8(
                            x, residual, self.weight, float(self.variance_epsilon)
                        )
                        if res is not None:
                            if not _b2_norm_logged[0]:
                                _b2_norm_logged[0] = True
                                print(
                                    f"[XMESH_R19_ATTN] FusedAddRMSNormFP8G128 active: x={tuple(x.shape)}",
                                    file=sys.stderr,
                                    flush=True,
                                )
                            return res
                    return orig_rms_hip(self, x, residual)

                rms_cls.forward_hip = _r19_rms_forward_hip

                orig_apply_weights = bmm_base.apply_weights
                orig_qfp8_hip = qfp8_cls.forward_hip

                def _r19_apply_weights(self, layer, x, bias=None, **kwargs):
                    cached = getattr(x, "_r19_fp8_g128", None)
                    if (
                        cached is not None
                        and x.dim() == 2
                        and self.apply_input_quant
                        and getattr(self, "quant_fp8", None) is not None
                    ):
                        y_fp8, y_sc, ver, shp = cached
                        qop = self.quant_fp8
                        if (
                            _safe_version(x) == ver
                            and x.shape == shp
                            and not getattr(qop, "static", True)
                            and getattr(qop, "group_size", 0) == 128
                            and not getattr(qop, "column_major_scales", False)
                            and not getattr(qop, "use_ue8m0", False)
                            and getattr(qop, "use_aiter", False)
                        ):
                            qop._r19_override = (int(x.data_ptr()), shp, y_fp8, y_sc)
                            try:
                                return orig_apply_weights(self, layer, x, bias=bias, **kwargs)
                            finally:
                                qop._r19_override = None
                    return orig_apply_weights(self, layer, x, bias=bias, **kwargs)

                def _r19_qfp8_forward_hip(self, x, scale=None, scale_ub=None, use_triton=False):
                    ov = getattr(self, "_r19_override", None)
                    if (
                        ov is not None
                        and scale_ub is None
                        and x.is_contiguous()
                        and int(x.data_ptr()) == ov[0]
                        and x.shape == ov[1]
                    ):
                        if not _b2_hit_logged[0]:
                            _b2_hit_logged[0] = True
                            print(
                                f"[XMESH_R19_ATTN] FusedFP8G128 cache hit in QuantFP8: x={tuple(x.shape)}",
                                file=sys.stderr,
                                flush=True,
                            )
                        return ov[2], ov[3]
                    return orig_qfp8_hip(self, x, scale, scale_ub, use_triton)

                bmm_base.apply_weights = _r19_apply_weights
                qfp8_cls.forward_hip = _r19_qfp8_forward_hip
                # Rebind _forward_method on any already-instantiated CustomOp objects!
                import gc
                for obj in gc.get_objects():
                    if isinstance(obj, dec_cls):
                        _mark_input_ln(obj)
                    elif type(obj) is qfp8_cls and hasattr(obj, "_forward_method"):
                        obj._forward_method = obj.forward_hip
                rms_cls._xmesh_r19_b2_patched = True
                out["rmsnorm_fp8_g128_patched"] = True
            elif rms_cls is not None and getattr(rms_cls, "_xmesh_r19_b2_patched", False):
                out["rmsnorm_fp8_g128_patched"] = True
        except Exception as exc:
            print(f"[r19_attn_ops] WARNING: FusedRMSNormFP8G128 hook failed: {exc}", file=sys.stderr)

    return out
