#!/usr/bin/env python3
"""R20-Opt C Python loader for native NVIDIA Blackwell/Hopper CUDA F-side unpack & pack_combine.

Enabled by default when `XMESH_R20_NATIVE_F_GLUE` != "0" on NVIDIA CUDA sm_89+/sm_100a.
No-op on ROCm/CPU (falls back cleanly to Triton kernels).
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
from typing import Any

_HERE = Path(__file__).resolve().parent
_CU_SRC = _HERE / "r20_sm100_f_ops.cu"

_EXT_MOD: Any = None
_LOAD_FAILED: bool = False


def is_native_f_glue_enabled() -> bool:
    v = os.environ.get("XMESH_R20_NATIVE_F_GLUE", "1").strip().lower()
    return v not in ("0", "false", "no", "off")


def _detect_cuda_arch() -> tuple[str, str]:
    import torch  # type: ignore[import-not-found]
    major, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
    if major >= 9:
        return f"sm{major}{minor}a", f"{major}.{minor}a"
    return f"sm{major}{minor}", f"{major}.{minor}"


def _resolve_cache_dir() -> Path:
    candidates = [
        os.environ.get("XMESH_R20_EXT_CACHE", "").strip(),
        os.path.join(tempfile.gettempdir(), "r20_sm100_f_ext"),
    ]
    for c in candidates:
        if not c:
            continue
        try:
            p = Path(c)
            p.mkdir(parents=True, exist_ok=True)
            return p
        except Exception:
            continue
    raise RuntimeError("Cannot create build cache dir for r20_sm100_f_ops")


def load_ext(*, fail_fast: bool = False) -> Any:
    global _EXT_MOD, _LOAD_FAILED
    if _EXT_MOD is not None:
        return _EXT_MOD
    if _LOAD_FAILED and not fail_fast:
        return None
    if not is_native_f_glue_enabled() or not _CU_SRC.is_file():
        return None

    try:
        import torch  # type: ignore[import-not-found]
        if getattr(getattr(torch, "version", None), "hip", None) is not None:
            _LOAD_FAILED = True
            return None
        if not torch.cuda.is_available():
            _LOAD_FAILED = True
            return None
        major, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
        if major * 10 + minor < 89:
            _LOAD_FAILED = True
            return None

        from torch.utils.cpp_extension import load

        arch_tag, arch_list = _detect_cuda_arch()
        h = hashlib.sha256(_CU_SRC.read_bytes()).hexdigest()[:12]
        py = f"py{sys.version_info.major}{sys.version_info.minor}"
        tag = f"r20_sm100_f_{arch_tag}_{py}_{h}"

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
                shutil.copyfile(_CU_SRC, cu_copy)
                prev_val = os.environ.get("TORCH_CUDA_ARCH_LIST")
                os.environ["TORCH_CUDA_ARCH_LIST"] = arch_list
                try:
                    mod = load(
                        name=tag,
                        sources=[str(cu_copy)],
                        build_directory=str(build_dir),
                        extra_cuda_cflags=["-O3"],
                        verbose=False,
                    )
                finally:
                    if prev_val is None:
                        os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
                    else:
                        os.environ["TORCH_CUDA_ARCH_LIST"] = prev_val
                _EXT_MOD = mod
                print(f"[r20_sm100_f_ops] Loaded native {arch_tag} F-side glue ext: {so_path}", file=sys.stderr, flush=True)
                return _EXT_MOD
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    except Exception as exc:
        _LOAD_FAILED = True
        print(f"[r20_sm100_f_ops] WARNING: failed to build/load ext ({exc}); falling back to Triton", file=sys.stderr)
        if fail_fast:
            raise
        return None
