"""Unit tests for RSInfer-inspired Rungs 0-3 Hot-Reload Transaction Manager."""
from __future__ import annotations

import importlib
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bridge"))

from hot_reload_manager import (
    GraphBucketHandle,
    HotReloadManager,
    HotReloadPatch,
    HotReloadTransaction,
    KernelModuleSpec,
    LocalRankParticipant,
    ProxyPolicy,
    ReloadRung,
    StateUnitHandle,
    StateUnitKind,
    StateUnitRegistry,
    compute_file_sha256,
    derive_minimal_rung,
)


def _make_state_units(rank_id: int) -> StateUnitRegistry:
    """Create pinned resident State Units (weights, KV cache, IB QP/MR handles)."""
    reg = StateUnitRegistry()
    weights_buf = bytearray(64)
    kv_buf = bytearray(64)
    qp_handle = object()
    mr_handle = object()
    reg.register(
        StateUnitHandle.from_object(
            f"rank{rank_id}_weights", StateUnitKind.RESIDENT_WEIGHTS, weights_buf, nbytes=1024
        )
    )
    reg.register(
        StateUnitHandle.from_object(
            f"rank{rank_id}_kv_cache", StateUnitKind.KV_CACHE, kv_buf, nbytes=2048
        )
    )
    reg.register(
        StateUnitHandle.from_object(
            f"rank{rank_id}_ib_qps", StateUnitKind.IB_QP_HANDLES, qp_handle, nbytes=0
        )
    )
    reg.register(
        StateUnitHandle.from_object(
            f"rank{rank_id}_ib_mrs", StateUnitKind.IB_MR_HANDLES, mr_handle, nbytes=0
        )
    )
    return reg


class _FaultInjectingRank(LocalRankParticipant):
    """Test helper that injects deterministic apply or verify failures on one rank."""

    def __init__(self, *args: Any, fail_on_apply: bool = False, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.fail_on_apply = fail_on_apply

    def apply_reload(self, tx: HotReloadTransaction) -> None:
        if self.fail_on_apply:
            raise RuntimeError(f"Injected apply failure on rank {self.rank_id}")
        super().apply_reload(tx)


class TestR15HotReloadTransactions(unittest.TestCase):
    def _build_rank_group(
        self,
        num_ranks: int = 4,
        *,
        initial_params: dict[str, Any] | None = None,
        initial_policy: ProxyPolicy | None = None,
        initial_buckets: dict[str, GraphBucketHandle] | None = None,
    ) -> list[LocalRankParticipant]:
        base_params = initial_params or {
            "direct_kway_max_u": 512,
            "ep_skew_factor": 2.5,
            "coalesce_window_us": 1500,
            "coalesce_acquire_window_us": 250,
            "adaptive_mtp_thresholds": "16:3,64:2,128:1",
        }
        base_policy = initial_policy or ProxyPolicy(
            async_ev_mask=63, wd_interval=256, spin_mode="adaptive", cpu_core_id=-1
        )
        base_buckets = initial_buckets or {
            "bs=16": GraphBucketHandle("bs=16", version=1, signature="orig-bs16"),
            "bs=64": GraphBucketHandle("bs=64", version=1, signature="orig-bs64"),
        }
        return [
            LocalRankParticipant(
                rank_id=r,
                initial_epoch=1,
                initial_params=dict(base_params),
                initial_proxy_policy=base_policy,
                initial_graph_buckets=dict(base_buckets),
                state_units=_make_state_units(r),
            )
            for r in range(num_ranks)
        ]

    # ------------------------------------------------------------------
    # 1. Minimal rung derivation across all 4 rungs & protected states
    # ------------------------------------------------------------------
    def test_01_derive_minimal_rung_all_four_rungs(self):
        self.assertEqual(derive_minimal_rung(set()), ReloadRung.RUNG_0_PARAM)
        self.assertEqual(
            derive_minimal_rung({"direct_kway_max_u", "ep_skew_factor", "coalesce_window_us"}),
            ReloadRung.RUNG_0_PARAM,
        )
        self.assertEqual(
            derive_minimal_rung({"coalesce_acquire_window_us", "adaptive_mtp_thresholds"}),
            ReloadRung.RUNG_0_PARAM,
        )
        self.assertEqual(
            derive_minimal_rung({"async_ev_mask", "wd_interval", "spin_mode", "cpu_core_id"}),
            ReloadRung.RUNG_1_PROXY_POLICY,
        )
        self.assertEqual(
            derive_minimal_rung({"direct_kway_max_u", "spin_mode"}),
            ReloadRung.RUNG_1_PROXY_POLICY,
        )
        self.assertEqual(
            derive_minimal_rung({"triton_kernel_module"}),
            ReloadRung.RUNG_2_KERNEL_MODULE,
        )
        self.assertEqual(
            derive_minimal_rung({"direct_kway_max_u", "wd_interval", "kernel_modules"}),
            ReloadRung.RUNG_2_KERNEL_MODULE,
        )
        self.assertEqual(
            derive_minimal_rung({"graph_buckets"}),
            ReloadRung.RUNG_3_LOCAL_GRAPH_RECAPTURE,
        )
        self.assertEqual(
            derive_minimal_rung({"direct_kway_max_u", "wire_dtype"}),
            ReloadRung.RUNG_3_LOCAL_GRAPH_RECAPTURE,
        )
        # Unknown key escalates conservatively to Rung 3
        self.assertEqual(
            derive_minimal_rung({"unregistered_experimental_flag"}),
            ReloadRung.RUNG_3_LOCAL_GRAPH_RECAPTURE,
        )
        # Protected State Units must be rejected
        for protected in ("resident_weights", "kv_cache", "ib_qp_handles", "ib_mr_handles"):
            with self.assertRaises(ValueError):
                derive_minimal_rung({protected})

    # ------------------------------------------------------------------
    # 2. Rung 0 zero-pause param update across multi-rank group
    # ------------------------------------------------------------------
    def test_02_rung0_zero_pause_param_update_atomic_epoch(self):
        ranks = self._build_rank_group(num_ranks=4)
        initial_fps = {r.rank_id: r.state_units.fingerprint() for r in ranks}
        mgr = HotReloadManager(ranks)

        patch = HotReloadPatch(
            params={
                "direct_kway_max_u": 1536,
                "coalesce_acquire_window_us": 400,
                "adaptive_mtp_thresholds": "32:3,96:2,192:1",
            },
            reason="tune_direct_kway_and_coalesce",
        )
        tel = mgr.execute_reload(patch)

        self.assertTrue(tel.committed)
        self.assertFalse(tel.reverted)
        self.assertEqual(tel.rung, ReloadRung.RUNG_0_PARAM)
        self.assertEqual(tel.previous_epoch, 1)
        self.assertEqual(tel.epoch, 2)
        self.assertTrue(tel.state_units_preserved)
        self.assertLess(tel.reload_ms, 5000.0)
        self.assertEqual(mgr.current_epoch, 2)

        for r in ranks:
            self.assertEqual(r.epoch, 2)
            self.assertEqual(r.drain_count, 0)  # Zero-pause for Rung 0
            self.assertEqual(r.logic_units.params["direct_kway_max_u"], 1536)
            self.assertEqual(r.logic_units.params["coalesce_acquire_window_us"], 400)
            self.assertEqual(r.logic_units.params["adaptive_mtp_thresholds"], "32:3,96:2,192:1")
            # Unmodified params remain intact
            self.assertEqual(r.logic_units.params["ep_skew_factor"], 2.5)
            # Resident State Units never touched
            self.assertEqual(r.state_units.fingerprint(), initial_fps[r.rank_id])

    # ------------------------------------------------------------------
    # 3. Rung 1 atomic proxy policy update
    # ------------------------------------------------------------------
    def test_03_rung1_proxy_policy_atomic_update(self):
        applied_policies: dict[int, list[ProxyPolicy]] = {}
        ranks = self._build_rank_group(num_ranks=4)
        for r in ranks:
            applied_policies[r.rank_id] = []
            r._on_proxy_policy_update = lambda pol, rid=r.rank_id: applied_policies[rid].append(pol)

        mgr = HotReloadManager(ranks)
        patch = HotReloadPatch(
            proxy_policy={
                "async_ev_mask": 4095,
                "wd_interval": 128,
                "spin_mode": "busy",
                "cpu_core_id": 6,
            },
            reason="enable_fast_poll_proxy_policy",
        )
        tel = mgr.execute_reload(patch)

        self.assertTrue(tel.committed)
        self.assertFalse(tel.reverted)
        self.assertEqual(tel.rung, ReloadRung.RUNG_1_PROXY_POLICY)
        self.assertEqual(tel.epoch, 2)
        for r in ranks:
            self.assertEqual(r.epoch, 2)
            self.assertEqual(r.logic_units.proxy_policy.async_ev_mask, 4095)
            self.assertEqual(r.logic_units.proxy_policy.wd_interval, 128)
            self.assertEqual(r.logic_units.proxy_policy.spin_mode, "busy")
            self.assertEqual(r.logic_units.proxy_policy.cpu_core_id, 6)
            self.assertEqual(len(applied_policies[r.rank_id]), 1)

    # ------------------------------------------------------------------
    # 4. Rung 2 kernel module reload + SHA-256 check + prewarm callback
    # ------------------------------------------------------------------
    def test_04_rung2_kernel_reload_sha256_and_prewarm(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mod_name = "afd_test_hot_kernel_v1"
            mod_path = Path(tmpdir) / f"{mod_name}.py"
            mod_path.write_text(
                "KERNEL_VERSION = 1\n"
                "PREWARM_COUNT = 0\n"
                "def compute(x):\n"
                "    return x * 2\n"
                "def prewarm():\n"
                "    global PREWARM_COUNT\n"
                "    PREWARM_COUNT += 1\n",
                encoding="utf-8",
            )
            sys.path.insert(0, tmpdir)
            try:
                mod = importlib.import_module(mod_name)
                ranks = self._build_rank_group(num_ranks=2)
                prewarm_events: list[tuple[int, str, int]] = []
                for r in ranks:
                    r.register_kernel_module(mod)
                    r._on_kernel_prewarm = lambda name, m, rid=r.rank_id: prewarm_events.append(
                        (rid, name, int(getattr(m, "KERNEL_VERSION", -1)))
                    )

                mgr = HotReloadManager(ranks)

                # Update source on disk to v2
                mod_path.write_text(
                    "KERNEL_VERSION = 2\n"
                    "PREWARM_COUNT = 0\n"
                    "def compute(x):\n"
                    "    return x * 3 + 1\n"
                    "def prewarm():\n"
                    "    global PREWARM_COUNT\n"
                    "    PREWARM_COUNT += 1\n",
                    encoding="utf-8",
                )
                v2_sha = compute_file_sha256(mod_path)

                # Wrong SHA-256 must fail in prepare without touching epoch or module v1
                bad_tel = mgr.execute_reload(
                    HotReloadPatch(
                        kernel_modules=(
                            KernelModuleSpec(
                                module_name=mod_name,
                                expected_sha256="0" * 64,
                                prewarm_fn_name="prewarm",
                            ),
                        ),
                        reason="bad_sha_should_reject",
                    )
                )
                self.assertFalse(bad_tel.committed)
                self.assertTrue(bad_tel.reverted)
                self.assertIn("SHA-256 mismatch", bad_tel.reason)
                self.assertEqual(mgr.current_epoch, 1)
                self.assertEqual(mod.KERNEL_VERSION, 1)
                self.assertEqual(mod.compute(4), 8)

                # Valid SHA-256 reloads module, drains step boundary, runs prewarm, advances epoch
                good_tel = mgr.execute_reload(
                    HotReloadPatch(
                        kernel_modules=(
                            KernelModuleSpec(
                                module_name=mod_name,
                                expected_sha256=v2_sha,
                                prewarm_fn_name="prewarm",
                            ),
                        ),
                        reason="upgrade_kernel_to_v2",
                    )
                )
                self.assertTrue(good_tel.committed)
                self.assertFalse(good_tel.reverted)
                self.assertEqual(good_tel.rung, ReloadRung.RUNG_2_KERNEL_MODULE)
                self.assertEqual(good_tel.epoch, 2)
                self.assertEqual(mod.KERNEL_VERSION, 2)
                self.assertEqual(mod.compute(4), 13)
                self.assertGreaterEqual(mod.PREWARM_COUNT, 1)
                self.assertEqual(len(prewarm_events), 2)
                for r in ranks:
                    self.assertEqual(r.drain_count, 1)
                    self.assertFalse(r.is_drained)
                    self.assertEqual(r.logic_units.kernel_sha256[mod_name], v2_sha)
            finally:
                sys.modules.pop(mod_name, None)
                if tmpdir in sys.path:
                    sys.path.remove(tmpdir)

    # ------------------------------------------------------------------
    # 5. Rung 3 targeted local graph recapture (weights untouched)
    # ------------------------------------------------------------------
    def test_05_rung3_targeted_graph_bucket_recapture(self):
        ranks = self._build_rank_group(num_ranks=2)
        initial_fps = {r.rank_id: r.state_units.fingerprint() for r in ranks}
        mgr = HotReloadManager(ranks)

        tel = mgr.execute_reload(
            HotReloadPatch(
                graph_buckets=("bs=64",),
                graph_config={"max_padded_rows": 4096},
                reason="recapture_bs64_only",
            )
        )
        self.assertTrue(tel.committed)
        self.assertEqual(tel.rung, ReloadRung.RUNG_3_LOCAL_GRAPH_RECAPTURE)
        self.assertEqual(tel.epoch, 2)
        for r in ranks:
            # Only bs=64 recaptured; bs=16 untouched
            self.assertEqual(r.logic_units.graph_buckets["bs=16"].version, 1)
            self.assertEqual(r.logic_units.graph_buckets["bs=16"].signature, "orig-bs16")
            self.assertEqual(r.logic_units.graph_buckets["bs=64"].version, 2)
            self.assertNotEqual(r.logic_units.graph_buckets["bs=64"].signature, "orig-bs64")
            self.assertEqual(r.state_units.fingerprint(), initial_fps[r.rank_id])

    # ------------------------------------------------------------------
    # 6. Multi-rank fault injection during APPLY -> atomic full rollback
    # ------------------------------------------------------------------
    def test_06_multirank_fault_during_apply_rolls_back_all_ranks(self):
        policy_events: dict[int, list[ProxyPolicy]] = {i: [] for i in range(4)}
        ranks: list[LocalRankParticipant] = []
        for i in range(4):
            cls = _FaultInjectingRank if i == 2 else LocalRankParticipant
            kwargs: dict[str, Any] = {
                "rank_id": i,
                "initial_epoch": 5,
                "initial_params": {"direct_kway_max_u": 512, "ep_skew_factor": 2.5},
                "initial_proxy_policy": ProxyPolicy(async_ev_mask=63, wd_interval=256),
                "initial_graph_buckets": {
                    "bs=32": GraphBucketHandle("bs=32", version=1, signature="v1-bs32")
                },
                "state_units": _make_state_units(i),
                "on_proxy_policy_update": lambda pol, rid=i: policy_events[rid].append(pol),
            }
            if i == 2:
                kwargs["fail_on_apply"] = True
            ranks.append(cls(**kwargs))

        mgr = HotReloadManager(ranks)
        tel = mgr.execute_reload(
            HotReloadPatch(
                params={"direct_kway_max_u": 2048, "ep_skew_factor": 1.8},
                proxy_policy={"async_ev_mask": 4095, "spin_mode": "busy"},
                graph_buckets=("bs=32",),
                reason="fault_injection_apply_test",
            )
        )

        self.assertFalse(tel.committed)
        self.assertTrue(tel.reverted)
        self.assertEqual(tel.failed_rank, 2)
        self.assertEqual(tel.epoch, 5)
        self.assertEqual(mgr.current_epoch, 5)
        self.assertIn("apply_failed(rank=2)", tel.reason)
        self.assertTrue(tel.state_units_preserved)

        # Ranks 0 & 1 had already applied before rank 2 failed; verify ZERO residue everywhere!
        for r in ranks:
            self.assertEqual(r.epoch, 5)
            self.assertFalse(r.is_drained)
            self.assertEqual(r.logic_units.params, {"direct_kway_max_u": 512, "ep_skew_factor": 2.5})
            self.assertEqual(r.logic_units.proxy_policy.async_ev_mask, 63)
            self.assertEqual(r.logic_units.proxy_policy.spin_mode, "adaptive")
            self.assertEqual(r.logic_units.graph_buckets["bs=32"].version, 1)
            self.assertEqual(r.logic_units.graph_buckets["bs=32"].signature, "v1-bs32")

        # Ranks 0 and 1 received apply + rollback policy restoration callbacks
        self.assertEqual(policy_events[0][-1].async_ev_mask, 63)
        self.assertEqual(policy_events[1][-1].async_ev_mask, 63)

    # ------------------------------------------------------------------
    # 7. Multi-rank fault during VERIFY (incl. Rung 2 kernel) -> full rollback
    # ------------------------------------------------------------------
    def test_07_multirank_fault_during_verify_rolls_back_kernel_and_params(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mod_name = "afd_test_rollback_kernel"
            mod_path = Path(tmpdir) / f"{mod_name}.py"
            mod_path.write_text(
                "KERNEL_TAG = 'stable_v1'\n"
                "def launch(x):\n"
                "    return x + 10\n",
                encoding="utf-8",
            )
            sys.path.insert(0, tmpdir)
            try:
                mod = importlib.import_module(mod_name)
                v1_sha = compute_file_sha256(mod_path)
                ranks = self._build_rank_group(num_ranks=4)
                for r in ranks:
                    r.register_kernel_module(mod)

                # Rank 3 fails post-reload smoke verification
                ranks[3]._on_smoke_verify = lambda rank, tx: False
                mgr = HotReloadManager(ranks)

                # Write broken candidate v2 to disk
                mod_path.write_text(
                    "KERNEL_TAG = 'bad_v2'\n"
                    "def launch(x):\n"
                    "    return x - 999\n",
                    encoding="utf-8",
                )
                v2_sha = compute_file_sha256(mod_path)

                tel = mgr.execute_reload(
                    HotReloadPatch(
                        params={"direct_kway_max_u": 1024},
                        kernel_modules=(
                            KernelModuleSpec(module_name=mod_name, expected_sha256=v2_sha),
                        ),
                        reason="smoke_verify_failure_rollback",
                    )
                )

                self.assertFalse(tel.committed)
                self.assertTrue(tel.reverted)
                self.assertEqual(tel.failed_rank, 3)
                self.assertEqual(tel.epoch, 1)
                self.assertEqual(mgr.current_epoch, 1)
                self.assertIn("verify_failed(rank=3)", tel.reason)

                # Module namespace and all ranks rolled back completely to stable_v1
                self.assertEqual(mod.KERNEL_TAG, "stable_v1")
                self.assertEqual(mod.launch(5), 15)
                for r in ranks:
                    self.assertEqual(r.epoch, 1)
                    self.assertFalse(r.is_drained)
                    self.assertEqual(r.logic_units.params["direct_kway_max_u"], 512)
                    self.assertEqual(r.logic_units.kernel_sha256[mod_name], v1_sha)
                    self.assertIs(r.logic_units.kernel_modules[mod_name], mod)
            finally:
                sys.modules.pop(mod_name, None)
                if tmpdir in sys.path:
                    sys.path.remove(tmpdir)


if __name__ == "__main__":
    unittest.main()
