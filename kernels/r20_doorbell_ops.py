#!/usr/bin/env python3
"""R20-Opt A Python loader for native CUDA/HIP lockless PCIe doorbell & wait_ready kernels.

Enabled by default when `XMESH_R20_NATIVE_DOORBELL` != "0" on both NVIDIA CUDA (sm_80+/sm_100a)
and AMD ROCm (gfx942). Falls back cleanly to Triton kernels if disabled or unavailable.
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
from typing import Any, Optional

_HERE = Path(__file__).resolve().parent
_CU_SRC = _HERE / "r20_doorbell_ops.cu"

_EXT_MOD: Any = None
_LOAD_FAILED: bool = False


def is_native_doorbell_enabled() -> bool:
    v = os.environ.get("XMESH_R20_NATIVE_DOORBELL", "1").strip().lower()
    return v not in ("0", "false", "no", "off")


def _detect_platform_arch() -> tuple[str, str, Optional[str]]:
    """Return (platform_key, arch_tag, compiler_arch_val)."""
    import torch  # type: ignore[import-not-found]

    is_hip = getattr(getattr(torch, "version", None), "hip", None) is not None
    if is_hip:
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        raw = str(getattr(props, "gcnArchName", "") or "gfx942").split(":")[0]
        arch = raw if raw.startswith("gfx") else "gfx942"
        return "rocm", arch, arch
    major, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
    if major >= 9:
        arch_list = f"{major}.{minor}a"
        arch_tag = f"sm{major}{minor}a"
    else:
        arch_list = f"{major}.{minor}"
        arch_tag = f"sm{major}{minor}"
    return "cuda", arch_tag, arch_list


def _source_tag(plat: str, arch_tag: str) -> str:
    h = hashlib.sha256(_CU_SRC.read_bytes()).hexdigest()[:12]
    py = f"py{sys.version_info.major}{sys.version_info.minor}"
    return f"r20_doorbell_{plat}_{arch_tag}_{py}_{h}"


def _resolve_cache_dir() -> Path:
    candidates = [
        os.environ.get("XMESH_R20_EXT_CACHE", "").strip(),
        os.environ.get("XMESH_R19_EXT_CACHE", "").strip(),
        os.path.join(tempfile.gettempdir(), "r20_doorbell_ext"),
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
    raise RuntimeError("Cannot create build cache dir for r20_doorbell_ops")


def load_ext(*, fail_fast: bool = False) -> Any:
    global _EXT_MOD, _LOAD_FAILED
    if _EXT_MOD is not None:
        return _EXT_MOD
    if _LOAD_FAILED and not fail_fast:
        return None
    if not is_native_doorbell_enabled():
        return None
    if not _CU_SRC.is_file():
        _LOAD_FAILED = True
        if fail_fast:
            raise RuntimeError(f"Missing {_CU_SRC}")
        return None

    try:
        import torch  # type: ignore[import-not-found]
        if not torch.cuda.is_available():
            _LOAD_FAILED = True
            return None
        from torch.utils.cpp_extension import load

        plat, arch_tag, arch_val = _detect_platform_arch()
        tag = _source_tag(plat, arch_tag)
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
                env_key = "PYTORCH_ROCM_ARCH" if plat == "rocm" else "TORCH_CUDA_ARCH_LIST"
                prev_val = os.environ.get(env_key)
                if arch_val:
                    os.environ[env_key] = arch_val
                extra_cflags = ["-O3", f"--offload-arch={arch_val}"] if plat == "rocm" else ["-O3"]
                try:
                    mod = load(
                        name=tag,
                        sources=[str(cu_copy)],
                        build_directory=str(build_dir),
                        extra_cuda_cflags=extra_cflags,
                        verbose=False,
                    )
                finally:
                    if prev_val is None:
                        os.environ.pop(env_key, None)
                    else:
                        os.environ[env_key] = prev_val
                _EXT_MOD = mod
                print(f"[r20_doorbell_ops] Loaded native {plat}/{arch_tag} extension: {so_path}", file=sys.stderr)
                return _EXT_MOD
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    except Exception as exc:
        _LOAD_FAILED = True
        print(f"[r20_doorbell_ops] WARNING: failed to build/load native ext ({exc}); falling back to Triton", file=sys.stderr)
        if fail_fast:
            raise
        return None
