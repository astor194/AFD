#!/usr/bin/env python3
"""Unit tests for fused NVFP4 unpack fallback, pack_combine_v2, and live HTTP 2PC hot-reload."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "bridge"))
sys.path.insert(0, str(REPO_ROOT / "kernels"))

import hot_reload_live_ctl as hr_ctl
from hot_reload_manager import ReloadRung, derive_minimal_rung
import xmesh_afd_connector_v2 as conn_v2
import xmesh_graph_kernels as xgk


class TestR15FusedKernelsAndLiveReload(unittest.TestCase):
    def test_01_rung_derivation_includes_new_kernel_flags(self):
        self.assertEqual(derive_minimal_rung({"direct_kway_max_u"}), ReloadRung.RUNG_0_PARAM)
        self.assertEqual(derive_minimal_rung({"fused_unpack_nvfp4"}), ReloadRung.RUNG_2_KERNEL_MODULE)
        self.assertEqual(derive_minimal_rung({"pack_combine_v2"}), ReloadRung.RUNG_2_KERNEL_MODULE)
        self.assertEqual(
            derive_minimal_rung({"direct_kway_max_u", "fused_unpack_nvfp4", "pack_combine_v2"}),
            ReloadRung.RUNG_2_KERNEL_MODULE,
        )

    def test_02_extra_info_roundtrip_new_flags(self):
        cfg = conn_v2.XMeshAFDExtraInfoV2.from_mapping(
            {"direct_kway_moe": True, "direct_kway_max_u": 1536, "fused_unpack_nvfp4": True, "pack_combine_v2": True}
        )
        self.assertTrue(cfg.fused_unpack_nvfp4)
        self.assertTrue(cfg.pack_combine_v2)
        m = cfg.to_mapping()
        self.assertTrue(m["fused_unpack_nvfp4"])
        self.assertTrue(m["pack_combine_v2"])

    def test_03_live_http_2pc_commit_and_fault_rollback(self):
        # Spin up two lightweight connector stubs with real _start_hot_reload_agent() on high ports
        base_port = 19840
        stubs = []
        for r in range(2):
            stub = object.__new__(conn_v2.XMeshAFDConnectorV2)
            stub.role_rank = r
            stub.is_ffn = True
            stub.extra_v2 = conn_v2.XMeshAFDExtraInfoV2.from_mapping(
                {"direct_kway_moe": True, "direct_kway_max_u": 512, "fused_unpack_nvfp4": False, "pack_combine_v2": False}
            )
            stub._hot_reload_epoch = 0
            stub._hot_reload_tx_snapshots = {}
            stub._hot_reload_applied_count = 0
            stub._hot_reload_fused_calls = 0
            stub._hot_reload_pack_v2_calls = 0
            stub._gpu_global_to_local_slot = SimpleNamespace(data_ptr=lambda _r=r: 0x100000 + _r * 0x1000)
            stub._static_f_scratch_per_stage = [
                {
                    "direct_out_u": SimpleNamespace(data_ptr=lambda _r=r: 0x200000 + _r * 0x1000),
                    "direct_x_fp4": SimpleNamespace(data_ptr=lambda _r=r: 0x300000 + _r * 0x1000),
                    "direct_x_sf": SimpleNamespace(data_ptr=lambda _r=r: 0x400000 + _r * 0x1000),
                }
            ]
            stub._comm = SimpleNamespace(
                _recv_gpu_buf=SimpleNamespace(data_ptr=lambda _r=r: 0x500000 + _r * 0x1000),
                _send_gpu_buf=SimpleNamespace(data_ptr=lambda _r=r: 0x600000 + _r * 0x1000),
            )
            stub._start_hot_reload_agent(base_port + r)
            stubs.append(stub)

        try:
            # 1) Rung 0 live commit: direct_kway_max_u 512 -> 1536
            res0 = hr_ctl.execute_live_2pc(base_port, 2, {"direct_kway_max_u": 1536})
            self.assertFalse(res0["reverted"])
            self.assertTrue(res0["state_unit_ptrs_immutable"])
            self.assertEqual(res0["rung"], 0)
            self.assertEqual(res0["epochs_after"], [1, 1])
            for s in stubs:
                self.assertEqual(s.extra_v2.direct_kway_max_u, 1536)

            # 2) Rung 2 live commit: enable fused_unpack_nvfp4 + pack_combine_v2
            res2 = hr_ctl.execute_live_2pc(base_port, 2, {"fused_unpack_nvfp4": True, "pack_combine_v2": True})
            self.assertFalse(res2["reverted"])
            self.assertTrue(res2["state_unit_ptrs_immutable"])
            self.assertEqual(res2["rung"], 2)
            self.assertEqual(res2["epochs_after"], [2, 2])
            for s in stubs:
                self.assertTrue(s.extra_v2.fused_unpack_nvfp4)
                self.assertTrue(s.extra_v2.pack_combine_v2)

            # 3) Fault-injected verify failure on rank 1 -> atomic rollback on BOTH ranks!
            res_rb = hr_ctl.execute_live_2pc(
                base_port,
                2,
                {"direct_kway_max_u": 256, "fused_unpack_nvfp4": False},
                inject_fail_rank=1,
                inject_fail_phase="verify",
            )
            self.assertTrue(res_rb["reverted"])
            self.assertIn("verify_failed", res_rb["reason"])
            self.assertTrue(res_rb["state_unit_ptrs_immutable"])
            self.assertEqual(res_rb["epochs_after"], [2, 2])
            for s in stubs:
                self.assertEqual(s.extra_v2.direct_kway_max_u, 1536)
                self.assertTrue(s.extra_v2.fused_unpack_nvfp4)
        finally:
            for s in stubs:
                if getattr(s, "_hot_reload_server", None) is not None:
                    s._hot_reload_server.shutdown()
                    s._hot_reload_server.server_close()

    def test_04_pack_combine_v2_numpy_parity(self):
        import numpy as np

        A, U, H = 4, 8, 256
        wire_id = xgk.XMESH_WIRE_FP8_BLK128
        stride = xgk.get_wire_token_stride(wire_id, H, meta_ints_per_token=0)
        slot_bytes = stride * U
        rng = np.random.default_rng(7)
        ru = rng.standard_normal((U, H)).astype(np.float32)
        pt = np.array([2, 0, 3, 3], dtype=np.int32)
        po = np.array([0, 2, 2, 5], dtype=np.int32)
        buf1 = np.zeros((1, A, slot_bytes), dtype=np.uint8)
        buf2 = np.zeros((1, A, slot_bytes), dtype=np.uint8)
        xgk.xmesh_f_pack_combine_direct(ru, pt, po, buf1, mb_id=0, wire_dtype=wire_id)
        xgk.xmesh_f_pack_combine_direct_v2(ru, pt, po, buf2, mb_id=0, wire_dtype=wire_id)
        np.testing.assert_array_equal(buf1, buf2)


if __name__ == "__main__":
    unittest.main()
