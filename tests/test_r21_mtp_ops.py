#!/usr/bin/env python3
"""Unit tests for R21-Opt 3 (`r21_mtp_ops.py`)."""
from __future__ import annotations

import sys
from pathlib import Path

_KDIR = Path(__file__).resolve().parent.parent / "kernels"
if str(_KDIR) not in sys.path:
    sys.path.insert(0, str(_KDIR))

import r21_mtp_ops


def test_env_toggle(monkeypatch):
    monkeypatch.delenv("XMESH_R21_FP8_EH_PROJ", raising=False)
    assert r21_mtp_ops.is_fp8_eh_proj_enabled() is True

    for v in ("0", "false", "off", "no", ""):
        monkeypatch.setenv("XMESH_R21_FP8_EH_PROJ", v)
        assert r21_mtp_ops.is_fp8_eh_proj_enabled() is False

    for v in ("1", "true", "yes", "on", "TRUE"):
        monkeypatch.setenv("XMESH_R21_FP8_EH_PROJ", v)
        assert r21_mtp_ops.is_fp8_eh_proj_enabled() is True


def test_non_rocm_noop(monkeypatch):
    monkeypatch.setenv("XMESH_R21_FP8_EH_PROJ", "1")
    res = r21_mtp_ops.install_runtime_hooks()
    assert res["enabled"] is True
    assert res["patched"] is False
    assert res["ext_loaded"] is False
