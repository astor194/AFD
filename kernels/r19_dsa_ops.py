#!/usr/bin/env python3
"""R19 Step 1B Python loader & HIPGraph-safe wrappers for AMD gfx942 DSA Indexer HIP ops.

Provides:
  1. nextn4_shared_k_paged_mqa(...) : drop-in accelerator for AITER deepgemm_fp8_paged_mqa_logits
     when Preshuffle=True, KVBlockSize=64, next_n=4, H=32, D=128 (232.8 -> 160.0 us/L, -1.60 ms/step).
  2. topk2048_304cu_decode(...)     : drop-in accelerator for vLLM/AITER indexer_top_k_decode
     when topk=2048 and 0 < num_rows <= 64 (108.9 -> 49.3 us/L, -1.31 ms/step).

Uses a shared build directory (default XMESH_R19_EXT_CACHE or /tmp/r19_dsa_ext) guarded
by fcntl.flock + source sha256 tag so multi-rank DP8 launches compile once and load in <50ms.
"""
from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

_HERE = Path(__file__).resolve().parent
_HIP_SRC = _HERE / "r19_dsa_ops_gfx942.hip"

_EXT_MOD: Any = None
_LOAD_FAILED: bool = False
_WORKSPACES: Dict[int, Tuple[Any, ...]] = {}
_MAX_TOPK_ROWS = 64
_PIVOT_CAP = 32768


def is_rocm_build() -> bool:
    """Pure metadata check (ZERO HIP/CUDA context initialization; safe in sitecustomize!)."""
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
        arch = str(getattr(props, "gcnArchName", "") or "")
        return "gfx942" in arch
    except Exception:
        return False


def _source_tag() -> str:
    h = hashlib.sha256(_HIP_SRC.read_bytes()).hexdigest()[:12]
    py = f"py{sys.version_info.major}{sys.version_info.minor}"
    return f"r19_dsa_ops_gfx942_{py}_{h}"


def _resolve_cache_dir() -> Path:
    env_dir = os.environ.get("XMESH_R19_EXT_CACHE", "").strip()
    candidates = [env_dir] if env_dir else []
    candidates.append(os.path.join(tempfile.gettempdir(), "r19_dsa_ext"))
    for c in candidates:
        if not c:
            continue
        try:
            p = Path(c)
            p.mkdir(parents=True, exist_ok=True)
            return p
        except Exception:
            continue
    raise RuntimeError("Cannot create build cache dir for r19_dsa_ops_gfx942")


def load_ext(*, fail_fast: bool = False) -> Any:
    """Load (compiling once under flock if needed) the gfx942 HIP extension."""
    global _EXT_MOD, _LOAD_FAILED
    if _EXT_MOD is not None:
        return _EXT_MOD
    if _LOAD_FAILED and not fail_fast:
        return None
    if not _HIP_SRC.is_file() or not is_gfx942_rocm():
        _LOAD_FAILED = True
        if fail_fast:
            raise RuntimeError("r19_dsa_ops_gfx942 requires ROCm gfx942 and .hip source")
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

        # Fast path: .so already built -> direct dlopen without touching ninja/hipcc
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

                # Copy .hip -> .cu inside build_dir so torch cpp_extension passes it to hipcc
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
        print(f"[r19_dsa_ops] WARNING: failed to build/load gfx942 ext: {exc}", file=sys.stderr)
        if fail_fast:
            raise
        return None


def _get_topk_workspace(device: Any) -> Tuple[Any, ...]:
    import torch

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    ws = _WORKSPACES.get(dev_idx)
    if ws is not None:
        return ws
    g_hist = torch.zeros((_MAX_TOPK_ROWS, 4096), dtype=torch.int32, device=device)
    row_meta = torch.empty((_MAX_TOPK_ROWS, 4), dtype=torch.int32, device=device)
    pivot_buf = torch.empty((_MAX_TOPK_ROWS, _PIVOT_CAP), dtype=torch.int64, device=device)
    out_cnt = torch.zeros((_MAX_TOPK_ROWS,), dtype=torch.int32, device=device)
    piv_cnt = torch.zeros((_MAX_TOPK_ROWS,), dtype=torch.int32, device=device)
    ws = (g_hist, row_meta, pivot_buf, out_cnt, piv_cnt)
    _WORKSPACES[dev_idx] = ws
    return ws


def can_run_nextn4_mqa(
    q_fp8: Any,
    kv_cache_fp8: Any,
    weights: Any,
    out_logits: Any,
    context_lens: Any,
    block_tables: Any,
    *,
    preshuffle: bool,
    kv_block_size: int,
) -> bool:
    import torch

    if not preshuffle or kv_block_size != 64:
        return False
    if q_fp8.dim() != 4:
        return False
    B, next_n, H, D = q_fp8.shape
    if B <= 0 or next_n not in (1, 4) or H != 32 or D != 128:
        return False
    if q_fp8.element_size() != 1 or q_fp8.dtype != torch.float8_e4m3fnuz:
        return False
    if weights.dtype != torch.float32 or out_logits.dtype != torch.float32:
        return False
    if block_tables.dim() != 2 or block_tables.dtype != torch.int32:
        return False
    if context_lens.dtype != torch.int32:
        return False
    if (
        q_fp8.stride(-1) != 1
        or weights.stride(-1) != 1
        or block_tables.stride(-1) != 1
        or out_logits.stride(-1) != 1
        or not kv_cache_fp8.is_contiguous()
    ):
        return False
    if weights.dim() == 2:
        if weights.shape != (B * next_n, H):
            return False
    elif weights.dim() == 3:
        if weights.shape != (B, next_n, H) or not weights.is_contiguous():
            return False
    else:
        return False
    return True


def nextn4_shared_k_paged_mqa(
    q_fp8: Any,
    kv_cache_fp8: Any,
    weights: Any,
    out_logits: Any,
    context_lens: Any,
    block_tables: Any,
    max_model_len: int,
    *,
    target_ctas: int = 1824,
) -> bool:
    """Run CDNA3 MFMA Shared-K Paged MQA for both native next_n=4 and flattened next_n=1."""
    import torch

    ext = load_ext(fail_fast=False)
    if ext is None:
        return False
    B, next_n, H, D = q_fp8.shape
    w2d = weights.reshape(B * next_n, H) if weights.dim() == 3 else weights
    block_size = kv_cache_fp8.shape[1]
    num_blocks = kv_cache_fp8.shape[0]
    kv_flat = kv_cache_fp8.view(num_blocks, -1)
    kv_val = kv_flat[:, : block_size * D].view(q_fp8.dtype)
    kv_scale = kv_flat[:, block_size * D :].view(torch.float32)
    if next_n == 4:
        split_kv = max(1, min(1824, (target_ctas + B - 1) // B))
        ext.nextn4_shared_k_mqa_preshuffle(
            q_fp8,
            kv_val,
            kv_scale,
            w2d,
            context_lens,
            block_tables,
            out_logits,
            int(max_model_len),
            int(split_kv),
        )
        return True
    if next_n == 1:
        G = (B + 3) // 4
        split_kv = max(1, min(1824, (target_ctas + G - 1) // G))
        ext.flat_shared_k_mqa_preshuffle(
            q_fp8,
            kv_val,
            kv_scale,
            w2d,
            context_lens,
            block_tables,
            out_logits,
            int(max_model_len),
            int(split_kv),
        )
        return True
    return False


def topk2048_304cu_decode(
    logits: Any,
    next_n: int,
    seq_lens: Any,
    out_indices: Any,
    topk_tokens: int = 2048,
) -> bool:
    """Run 304-CU V4 Exact Top-2048 Decode. Returns True if executed, False to fallback."""
    import torch

    if topk_tokens != 2048 or logits.dim() != 2:
        return False
    num_rows = int(logits.shape[0])
    if num_rows <= 0 or num_rows > _MAX_TOPK_ROWS:
        return False
    if (
        logits.dtype != torch.float32
        or logits.stride(1) != 1
        or out_indices.dtype != torch.int32
        or not out_indices.is_contiguous()
        or out_indices.shape[1] != 2048
        or seq_lens.dtype != torch.int32
    ):
        return False
    ext = load_ext(fail_fast=False)
    if ext is None:
        return False

    sl = seq_lens.reshape(-1).contiguous()
    if sl.numel() == num_rows:
        eff_next_n = 1
    elif sl.numel() > 0 and num_rows % sl.numel() == 0:
        eff_next_n = num_rows // sl.numel()
    else:
        eff_next_n = max(1, int(next_n))

    g_hist, row_meta, pivot_buf, out_cnt, piv_cnt = _get_topk_workspace(logits.device)
    # 768 CTAs total for num_rows=16 -> splits=48 (exact gfx942 sweet spot: 49.3us/L)
    num_splits = max(8, min(96, 768 // num_rows))
    ext.topk2048_304cu_decode(
        logits,
        sl,
        out_indices,
        g_hist,
        row_meta,
        pivot_buf,
        out_cnt,
        piv_cnt,
        int(eff_next_n),
        int(num_splits),
    )
    return True


def warmup_r19_dsa_ops(device: Optional[Any] = None) -> bool:
    """Pre-compile/load extension and pre-allocate static topk workspace BEFORE HIPGraph capture."""
    ext = load_ext(fail_fast=False)
    if ext is None:
        return False
    import torch

    dev = device if device is not None else torch.device("cuda", torch.cuda.current_device())
    _get_topk_workspace(dev)
    return True


def _is_truthy_env(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def install_runtime_hooks(device: Optional[Any] = None) -> Dict[str, bool]:
    """Install worker-process R19 Step 1B AMD gfx942 DSA Indexer hooks.

    Must be called inside the worker process (e.g. XMeshAFDConnectorV2.__init__) AFTER
    torch.cuda.set_device(local_rank) so zero HIP context is created in the parent process.
    """
    import importlib

    en_mqa = _is_truthy_env("XMESH_R19_NEXTN4_MQA", default="1")
    en_topk = _is_truthy_env("XMESH_R19_304CU_TOPK", default="1")
    out = {"mqa_patched": False, "topk_patched": False}
    if not (en_mqa or en_topk) or not is_gfx942_rocm():
        return out
    if not warmup_r19_dsa_ops(device=device):
        return out

    if en_mqa:
        _mqa_logged = [False]
        _mqa_fb_logged = [False]
        mqa_mods = []
        try:
            rms_mod = importlib.import_module("vllm.v1.attention.ops.rocm_aiter_mla_sparse")
            pm = rms_mod.paged_mqa_logits_module()
            if pm is not None:
                mqa_mods.append(pm)
        except Exception:
            pass
        for mod_name in ("aiter.ops.triton.attention.pa_mqa_logits", "aiter.ops.triton.pa_mqa_logits"):
            try:
                m = importlib.import_module(mod_name)
                if m not in mqa_mods:
                    mqa_mods.append(m)
            except Exception:
                pass

        for pa_mod in mqa_mods:
            try:
                orig_mqa = getattr(pa_mod, "deepgemm_fp8_paged_mqa_logits", None)
                if callable(orig_mqa) and not getattr(orig_mqa, "_xmesh_r19_nextn4_patched", False):
                    def _make_mqa_wrapper(orig_fn):
                        def _r19_deepgemm_fp8_paged_mqa_logits(
                            q_fp8,
                            kv_cache_fp8,
                            weights,
                            out_logits,
                            context_lens,
                            block_tables,
                            max_model_len,
                            *args,
                            **kwargs,
                        ):
                            preshuffle = bool(kwargs.get("Preshuffle", False))
                            kv_bs = int(kwargs.get("KVBlockSize", kv_cache_fp8.shape[1]))
                            if can_run_nextn4_mqa(
                                q_fp8,
                                kv_cache_fp8,
                                weights,
                                out_logits,
                                context_lens,
                                block_tables,
                                preshuffle=preshuffle,
                                kv_block_size=kv_bs,
                            ):
                                if nextn4_shared_k_paged_mqa(
                                    q_fp8,
                                    kv_cache_fp8,
                                    weights,
                                    out_logits,
                                    context_lens,
                                    block_tables,
                                    max_model_len,
                                ):
                                    if not _mqa_logged[0]:
                                        _mqa_logged[0] = True
                                        print(
                                            f"[XMESH_R19_DSA] MQA NextN4 active: q={tuple(q_fp8.shape)} "
                                            f"bt={tuple(block_tables.shape)} bt_stride={block_tables.stride()} "
                                            f"max_len={max_model_len}",
                                            file=sys.stderr,
                                            flush=True,
                                        )
                                    return out_logits
                            elif not _mqa_fb_logged[0]:
                                _mqa_fb_logged[0] = True
                                print(
                                    f"[XMESH_R19_DSA] MQA fallback: q={tuple(q_fp8.shape)}({q_fp8.dtype}) "
                                    f"w={tuple(weights.shape)}({weights.dtype}) kv_contig={kv_cache_fp8.is_contiguous()} "
                                    f"preshuf={preshuffle} bs={kv_bs} bt={tuple(block_tables.shape)}({block_tables.stride()})",
                                    file=sys.stderr,
                                    flush=True,
                                )
                            return orig_fn(
                                q_fp8,
                                kv_cache_fp8,
                                weights,
                                out_logits,
                                context_lens,
                                block_tables,
                                max_model_len,
                                *args,
                                **kwargs,
                            )
                        _r19_deepgemm_fp8_paged_mqa_logits._xmesh_r19_nextn4_patched = True  # type: ignore[attr-defined]
                        return _r19_deepgemm_fp8_paged_mqa_logits

                    pa_mod.deepgemm_fp8_paged_mqa_logits = _make_mqa_wrapper(orig_mqa)
                    out["mqa_patched"] = True
                elif callable(orig_mqa):
                    out["mqa_patched"] = True
            except Exception as exc:
                print(f"[r19_dsa_ops] WARNING: NextN4 MQA hook failed on {pa_mod}: {exc}", file=sys.stderr)

    if en_topk:
        _topk_logged = [False]
        # 1) Patch vllm._custom_ops.top_k_per_row_decode (used by IndexerTopK._per_row in
        #    glm5next/amd/sparse_indexer.py and sparse_attn_indexer.py on ROCm gfx942!)
        try:
            cops_mod = importlib.import_module("vllm._custom_ops")
            orig_cops_topk = getattr(cops_mod, "top_k_per_row_decode", None)
            if callable(orig_cops_topk) and not getattr(orig_cops_topk, "_xmesh_r19_topk_patched", False):
                def _r19_cops_top_k_per_row_decode(
                    logits,
                    next_n: int,
                    seq_lens,
                    raw_topk_indices,
                    num_rows: int,
                    stride0: int,
                    stride1: int,
                    topk_tokens: int,
                ) -> None:
                    if (
                        topk_tokens == 2048
                        and stride1 == 1
                        and stride0 == logits.stride(0)
                        and 0 < int(num_rows) <= _MAX_TOPK_ROWS
                    ):
                        l_view = logits[:num_rows] if logits.shape[0] != num_rows else logits
                        o_view = (
                            raw_topk_indices[:num_rows]
                            if raw_topk_indices.shape[0] != num_rows
                            else raw_topk_indices
                        )
                        if topk2048_304cu_decode(l_view, next_n, seq_lens, o_view, topk_tokens):
                            if not _topk_logged[0]:
                                _topk_logged[0] = True
                                print(
                                    f"[XMESH_R19_DSA] TopK2048 304CU active (via _custom_ops): "
                                    f"logits={tuple(l_view.shape)} next_n={next_n} seq_lens={tuple(seq_lens.shape)}",
                                    file=sys.stderr,
                                    flush=True,
                                )
                            return
                    orig_cops_topk(
                        logits,
                        next_n,
                        seq_lens,
                        raw_topk_indices,
                        num_rows,
                        stride0,
                        stride1,
                        topk_tokens,
                    )

                _r19_cops_top_k_per_row_decode._xmesh_r19_topk_patched = True  # type: ignore[attr-defined]
                cops_mod.top_k_per_row_decode = _r19_cops_top_k_per_row_decode
                out["topk_patched"] = True
            elif callable(orig_cops_topk):
                out["topk_patched"] = True
        except Exception as exc:
            print(f"[r19_dsa_ops] WARNING: _custom_ops TopK hook failed: {exc}", file=sys.stderr)

        # 2) Patch rocm_aiter_ops (used by rocm_aiter_mla_sparse.py & deepseek_v41)
        try:
            aiter_ops_mod = importlib.import_module("vllm._aiter_ops")
            ops_cls = getattr(aiter_ops_mod, "rocm_aiter_ops", None)
            if ops_cls is not None and not getattr(ops_cls, "_xmesh_r19_topk_patched", False):
                orig_supported = ops_cls.is_indexer_top_k_supported
                orig_prefers_native = getattr(ops_cls, "dsv4_indexer_prefers_native_top_k", None)
                orig_decode = ops_cls.indexer_top_k_decode

                @classmethod
                def _r19_is_indexer_top_k_supported(
                    cls,
                    *,
                    is_prefill: bool,
                    compress_ratio: int,
                    num_rows: int,
                    max_valid_seq_len=None,
                    topk_tokens=None,
                ) -> bool:
                    if (
                        not is_prefill
                        and compress_ratio == 1
                        and topk_tokens == 2048
                        and 0 < int(num_rows) <= _MAX_TOPK_ROWS
                    ):
                        return True
                    return bool(
                        orig_supported(
                            is_prefill=is_prefill,
                            compress_ratio=compress_ratio,
                            num_rows=num_rows,
                            max_valid_seq_len=max_valid_seq_len,
                            topk_tokens=topk_tokens,
                        )
                    )

                @staticmethod
                def _r19_dsv4_indexer_prefers_native_top_k(
                    *,
                    num_rows: int,
                    num_columns: int,
                    topk_tokens: int,
                ) -> bool:
                    if topk_tokens == 2048 and 0 < int(num_rows) <= _MAX_TOPK_ROWS:
                        return False
                    if callable(orig_prefers_native):
                        return bool(
                            orig_prefers_native(
                                num_rows=num_rows,
                                num_columns=num_columns,
                                topk_tokens=topk_tokens,
                            )
                        )
                    return False

                @staticmethod
                def _r19_indexer_top_k_decode(
                    logits,
                    next_n: int,
                    seq_lens,
                    topk_indices,
                    topk_tokens: int,
                ) -> None:
                    if topk2048_304cu_decode(
                        logits, next_n, seq_lens, topk_indices, topk_tokens
                    ):
                        if not _topk_logged[0]:
                            _topk_logged[0] = True
                            print(
                                f"[XMESH_R19_DSA] TopK2048 304CU active (via rocm_aiter_ops): "
                                f"logits={tuple(logits.shape)} next_n={next_n} seq_lens={tuple(seq_lens.shape)}",
                                file=sys.stderr,
                                flush=True,
                            )
                        return
                    try:
                        import torch

                        nr = int(logits.shape[0])
                        eff_n = 1 if seq_lens.numel() == nr else max(1, nr // max(1, seq_lens.numel()))
                        torch.ops._C.top_k_per_row_decode(
                            logits,
                            eff_n,
                            seq_lens,
                            topk_indices,
                            nr,
                            logits.stride(0),
                            logits.stride(1),
                            topk_tokens,
                        )
                    except Exception:
                        orig_decode(logits, next_n, seq_lens, topk_indices, topk_tokens)

                ops_cls.is_indexer_top_k_supported = _r19_is_indexer_top_k_supported
                if orig_prefers_native is not None:
                    ops_cls.dsv4_indexer_prefers_native_top_k = _r19_dsv4_indexer_prefers_native_top_k
                ops_cls.indexer_top_k_decode = _r19_indexer_top_k_decode
                ops_cls._xmesh_r19_topk_patched = True
                out["topk_patched"] = True
            elif ops_cls is not None:
                out["topk_patched"] = True
        except Exception as exc:
            print(f"[r19_dsa_ops] WARNING: rocm_aiter_ops TopK hook failed: {exc}", file=sys.stderr)

    return out
