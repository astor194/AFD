"""Unit tests for R13 FLASHINFER_CUTEDSL Direct K-way backend, max_u=1536 default,
and zero-overhead opt-in 6-bucket profiler in xmesh_ibverbs.cpp."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bridge"))
sys.path.insert(0, str(ROOT / "xmesh"))
sys.path.insert(0, str(ROOT / "kernels"))

from xmesh_afd_connector_v2 import XMeshAFDExtraInfoV2


class TestR13CuteDSLAndProfiler(unittest.TestCase):
    def test_01_direct_kway_max_u_default_is_1536(self):
        old = os.environ.pop("XMESH_F_DIRECT_KWAY_MAX_U", None)
        try:
            cfg = XMeshAFDExtraInfoV2.from_mapping({"direct_kway_moe": True})
            self.assertTrue(cfg.direct_kway_moe)
            self.assertEqual(cfg.direct_kway_max_u, 1536)
        finally:
            if old is not None:
                os.environ["XMESH_F_DIRECT_KWAY_MAX_U"] = old

    def test_02_direct_kway_max_u_env_override(self):
        old = os.environ.get("XMESH_F_DIRECT_KWAY_MAX_U")
        try:
            os.environ["XMESH_F_DIRECT_KWAY_MAX_U"] = "2048"
            cfg = XMeshAFDExtraInfoV2.from_mapping({})
            self.assertEqual(cfg.direct_kway_max_u, 2048)
        finally:
            if old is None:
                os.environ.pop("XMESH_F_DIRECT_KWAY_MAX_U", None)
            else:
                os.environ["XMESH_F_DIRECT_KWAY_MAX_U"] = old

    def test_03_cutedsl_branch_present_in_connector_v2(self):
        src = (ROOT / "bridge" / "xmesh_afd_connector_v2.py").read_text(encoding="utf-8")
        self.assertIn("NvFp4MoeBackend.FLASHINFER_CUTEDSL", src)
        self.assertIn("flashinfer_cute_dsl_fused_moe_nvfp4", src)
        self.assertIn("is_sf_swizzled_layout=False", src)
        self.assertIn("num_experts=num_local_e + 1", src)

    def test_04_xmesh_ibverbs_has_opt_in_6bucket_profiler(self):
        cpp = (ROOT / "xmesh" / "xmesh_ibverbs.cpp").read_text(encoding="utf-8")
        self.assertIn("XMESH_PROFILE_BREAKDOWN", cpp)
        self.assertIn("[XMESH_PROF]", cpp)
        self.assertIn("[XMESH_PROXY_INIT]", cpp)
        self.assertIn("A_comb_skew=", cpp)
        self.assertIn("F_disp_skew=", cpp)


if __name__ == "__main__":
    unittest.main()
