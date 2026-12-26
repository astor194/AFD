#!/usr/bin/env python3
"""Unit tests for R18 WP4a IB graph proxy optimizations (xmesh_ibverbs.cpp):
  - O(1) learned next-slot & wrap-slot doorbell polling across 768-slot rings (S=1, S=2, burst, late mb)
  - Send QP selective signaling & flush accounting source/runtime contracts
  - Deferred RX repost, dirty-mask arrival gating, time-gated async event check
  - Disjoint NUMA-local proxy CPU pinning helper & ring-rotated peer posting
  - Non-blocking AsyncProfLogger (zero shared-fs stall on hot path)
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bridge"))
sys.path.insert(0, str(ROOT / "xmesh"))
sys.path.insert(0, str(ROOT / "kernels"))

import xmesh_py as xp


def _has_local_so() -> bool:
    for env_k in ("XMESH_LIB_PATH", "XMESH_V2_DIR", "XMESH_DIR"):
        val = os.environ.get(env_k)
        if val:
            p = Path(val)
            if p.is_file():
                return True
            if (p / "libxmesh_ibverbs.so").is_file():
                return True
    return (ROOT / "xmesh" / "libxmesh_ibverbs.so").is_file()


class TestR18Wp4ProxyOptSourceContracts(unittest.TestCase):
    def setUp(self):
        self.cpp = (ROOT / "xmesh" / "xmesh_ibverbs.cpp").read_text(encoding="utf-8")

    def test_01_selective_signaling_and_flush_present(self):
        self.assertIn("XMESH_SELECTIVE_SIGNAL_K", self.cpp)
        self.assertIn("sig_ring", self.cpp)
        self.assertIn("flush_qp_unsignaled", self.cpp)
        self.assertIn("IBV_SEND_SIGNALED", self.cpp)
        self.assertIn("total_inflight_sends", self.cpp)

    def test_02_o1_doorbell_and_dirty_mask_and_deferred_repost(self):
        self.assertIn("XMESH_PROXY_OPT", self.cpp)
        self.assertIn("om_pred_next", self.cpp)
        self.assertIn("om_wrap_slot", self.cpp)
        self.assertIn("pending_arrival_mask", self.cpp)
        self.assertIn("flush_deferred_rx_reposts", self.cpp)
        self.assertIn("arrival_filter_epoch", self.cpp)

    def test_03_numa_pinning_ring_rotate_and_async_prof_logger(self):
        self.assertIn("resolve_numa_local_core", self.cpp)
        self.assertIn("XMESH_PROXY_AUTO_PIN", self.cpp)
        self.assertIn("XMESH_PROXY_RING_ROTATE", self.cpp)
        self.assertIn("XMESH_PROXY_COMBINE_SYNC", self.cpp)
        self.assertIn("XMESH_PROXY_SPIN_MS", self.cpp)
        self.assertIn("combine_peer_order", self.cpp)
        self.assertIn("peer_rot_start", self.cpp)
        self.assertIn("AsyncProfLogger", self.cpp)
        self.assertIn("XMESH_PROF_LOG_DIR", self.cpp)
        self.assertIn("[XMESH_PROXY_INIT]", self.cpp)
        self.assertIn("[XMESH_PROF]", self.cpp)


@unittest.skipUnless(_has_local_so(), "libxmesh_ibverbs.so not available")
class TestR18Wp4ProxyOptMockRuntime(unittest.TestCase):
    def _run_ring_case(self, opt_val: str, max_mb: int = 3, slots_per_mb: int = 128, steps: int = 8):
        old_opt = os.environ.get("XMESH_PROXY_OPT")
        os.environ["XMESH_PROXY_OPT"] = opt_val
        try:
            handle = xp.GraphProxyHandle(
                num_peers=8,
                max_microbatches=max_mb,
                wire_dtype="fp8_blk128",
                cpu_core_id=-1,
                watchdog_timeout_ms=80,
                backend="cpp_mock",
                lib_path=os.environ.get("XMESH_LIB_PATH"),
                mock_loopback=True,
                register_gpu_mapped=False,
                slots_per_mb=slots_per_mb,
            )
            handle.start()
            try:
                # 75 MoE layers (3..77) on mb=0 (S=1), then dynamically activate mb=1 and mb=2
                seq_expected = {}
                for step in range(1, steps + 1):
                    active_mbs = [0] if step <= 4 else ([0, 1] if step <= 6 else [0, 1, 2])
                    for layer in range(3, 78):
                        for mb in active_mbs:
                            toks = [(step + layer + mb * 7 + p) & 0xFF for p in range(8)]
                            nbytes = [t * 6404 for t in toks]
                            go_s = handle.ring_doorbell(
                                xp.XMESH_OP_DISPATCH, mb, layer, toks, nbytes,
                                wire_dtype=xp.XMESH_WIRE_FP8_BLK128,
                            )
                            key = (xp.XMESH_OP_DISPATCH, mb, layer)
                            seq_expected[key] = seq_expected.get(key, 0) + 1
                            self.assertEqual(go_s, seq_expected[key])
                            matched_layer, out_toks, err = handle.wait_ready(
                                xp.XMESH_OP_DISPATCH, mb,
                                expected_seq=seq_expected[key],
                                timeout_ms=2000,
                                layer_id=layer,
                            )
                            self.assertEqual(err, 0)
                            self.assertEqual(matched_layer, layer)
                            self.assertEqual(out_toks[:8], toks)

                # Fault injection + reset + recovery (verifies doorbell predictor re-learns cleanly)
                handle.inject_fault(xp.XMESH_ERR_IO)
                _, _, err = handle.wait_ready(
                    xp.XMESH_OP_DISPATCH, 0, expected_seq=1, timeout_ms=500,
                    raise_on_error=False, layer_id=3,
                )
                self.assertEqual(err, xp.XMESH_ERR_IO)
                handle.reset_fault()

                toks = [11 + p for p in range(8)]
                nbytes = [t * 6404 for t in toks]
                handle.ring_doorbell(xp.XMESH_OP_DISPATCH, 0, 3, toks, nbytes)
                matched_layer, out_toks, err = handle.wait_ready(
                    xp.XMESH_OP_DISPATCH, 0, expected_seq=1, timeout_ms=2000, layer_id=3,
                )
                self.assertEqual(err, 0)
                self.assertEqual(matched_layer, 3)
                self.assertEqual(out_toks[:8], toks)
            finally:
                handle.close()
        finally:
            if old_opt is None:
                os.environ.pop("XMESH_PROXY_OPT", None)
            else:
                os.environ["XMESH_PROXY_OPT"] = old_opt

    def test_04_768slot_ring_opt_on_s1_s2_s3_and_recovery(self):
        self._run_ring_case(opt_val="1")

    def test_05_768slot_ring_opt_off_compat(self):
        self._run_ring_case(opt_val="0", steps=2)

    def test_06_non_blocking_prof_logger_starts_and_stops_cleanly(self):
        old_prof = os.environ.get("XMESH_PROFILE_BREAKDOWN")
        old_dir = os.environ.get("XMESH_PROF_LOG_DIR")
        with tempfile.TemporaryDirectory() as tmpd:
            os.environ["XMESH_PROFILE_BREAKDOWN"] = "1"
            os.environ["XMESH_PROF_LOG_DIR"] = tmpd
            try:
                handle = xp.GraphProxyHandle(
                    num_peers=8,
                    max_microbatches=2,
                    wire_dtype="fp8_blk128",
                    cpu_core_id=-1,
                    watchdog_timeout_ms=100,
                    backend="cpp_mock",
                    lib_path=os.environ.get("XMESH_LIB_PATH"),
                    mock_loopback=True,
                    register_gpu_mapped=False,
                    slots_per_mb=128,
                )
                handle.start()
                try:
                    toks = [4] * 8
                    nbytes = [4 * 6404] * 8
                    handle.ring_doorbell(xp.XMESH_OP_DISPATCH, 0, 3, toks, nbytes)
                    m_ly, _, err = handle.wait_ready(
                        xp.XMESH_OP_DISPATCH, 0, expected_seq=1, timeout_ms=2000, layer_id=3
                    )
                    self.assertEqual(err, 0)
                    self.assertEqual(m_ly, 3)
                finally:
                    handle.close()
                self.assertTrue((Path(tmpd) / "xmesh_prof_rank0.log").exists())
            finally:
                if old_prof is None:
                    os.environ.pop("XMESH_PROFILE_BREAKDOWN", None)
                else:
                    os.environ["XMESH_PROFILE_BREAKDOWN"] = old_prof
                if old_dir is None:
                    os.environ.pop("XMESH_PROF_LOG_DIR", None)
                else:
                    os.environ["XMESH_PROF_LOG_DIR"] = old_dir


if __name__ == "__main__":
    unittest.main()
