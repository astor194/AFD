"""Unit tests for InferRSI Executable Frozen Harness."""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rsi_harness.runner import (
    ExperimentLedger,
    LedgerEntry,
    PreFlightContractChecker,
    PreFlightContractError,
    TaskSpec,
    Verdict,
    compute_env_fingerprint,
    evaluate_candidate,
    load_task_spec,
    paired_sign_test_ci,
)


class TestR15RSIHarness(unittest.TestCase):
    def _make_spec(self, **overrides) -> TaskSpec:
        data = {
            "task_id": "cross_vendor_afd_test",
            "description": "Sanitized unit-test frozen task spec",
            "primary_metric": "throughput_tok_s",
            "direction": "higher_is_better",
            "min_improvement_pct": 1.5,
            "max_regression_pct": 0.5,
            "max_error_rate": 0.0,
            "alpha": 0.05,
            "min_paired_trials": 8,
            "required_metrics": ["throughput_tok_s", "tpot_p99_ms"],
            "quality_oracle": {
                "require_explicit_pass": True,
                "accuracy_metric": "gsm8k_exact_match",
                "min_accuracy": 0.85,
            },
            "guardrails": {
                "tpot_p99_ms": {
                    "direction": "lower_is_better",
                    "max_regression_pct": 3.0,
                }
            },
            "preflight_contracts": {
                "pd_mode": True,
                "disaggregated_kv_disabled": True,
                "nvls_workaround": True,
            },
        }
        data.update(overrides)
        return TaskSpec.from_dict(data)

    # ------------------------------------------------------------------
    # 1. Frozen YAML / JSON spec loading (including stdlib-only YAML path)
    # ------------------------------------------------------------------
    def test_01_load_example_yaml_spec_stdlib_and_default(self):
        spec_path = ROOT / "rsi_harness" / "task_spec_example.yaml"
        spec_stdlib = load_task_spec(spec_path, force_stdlib_yaml=True)
        spec_default = load_task_spec(spec_path, force_stdlib_yaml=False)

        self.assertEqual(spec_stdlib.task_id, "cross_vendor_afd_decode_v1")
        self.assertEqual(spec_stdlib.primary_metric, "throughput_tok_s")
        self.assertTrue(spec_stdlib.higher_is_better)
        self.assertEqual(spec_stdlib.min_paired_trials, 8)
        self.assertTrue(spec_stdlib.preflight_contracts.get("pd_mode"))
        self.assertTrue(spec_stdlib.preflight_contracts.get("disaggregated_kv_disabled"))
        self.assertTrue(spec_stdlib.preflight_contracts.get("nvls_workaround"))
        self.assertEqual(spec_stdlib.spec_hash, spec_default.spec_hash)

        # JSON task spec loading
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = Path(tmpdir) / "spec.json"
            json_path.write_text(json.dumps(spec_stdlib.raw), encoding="utf-8")
            spec_json = load_task_spec(json_path)
            self.assertEqual(spec_json.spec_hash, spec_stdlib.spec_hash)

    # ------------------------------------------------------------------
    # 2. PreFlightContractChecker catching missing ENABLE_MOONCAKE_KV=1 etc.
    # ------------------------------------------------------------------
    def test_02_preflight_contract_checker_catches_missing_env(self):
        spec = self._make_spec()
        checker = PreFlightContractChecker()

        # Missing ENABLE_MOONCAKE_KV=1 in pd_mode must fail fast with actionable error
        bad_env = {
            "ENABLE_DFKV": "0",
            "NCCL_NVLS_ENABLE": "0",
        }
        report = checker.check(env=bad_env, spec=spec)
        self.assertFalse(report.ok)
        self.assertEqual(len(report.violations), 1)
        self.assertEqual(report.violations[0].contract, "pd_mode")
        self.assertEqual(report.violations[0].env_var, "ENABLE_MOONCAKE_KV")
        self.assertEqual(report.violations[0].expected, "1")
        self.assertIsNone(report.violations[0].actual)

        with self.assertRaises(PreFlightContractError) as ctx:
            checker.check_or_raise(env=bad_env, spec=spec)
        self.assertIn("ENABLE_MOONCAKE_KV", str(ctx.exception))

        # Multiple violations reported together before wasting accelerator time
        empty_report = checker.check(env={}, spec=spec)
        self.assertFalse(empty_report.ok)
        violated_vars = {v.env_var for v in empty_report.violations}
        self.assertEqual(
            violated_vars,
            {"ENABLE_MOONCAKE_KV", "ENABLE_DFKV", "NCCL_NVLS_ENABLE"},
        )

        # Fully compliant environment passes
        good_env = {
            "ENABLE_MOONCAKE_KV": "1",
            "ENABLE_DFKV": "0",
            "NCCL_NVLS_ENABLE": "0",
        }
        ok_report = checker.check_or_raise(env=good_env, spec=spec)
        self.assertTrue(ok_report.ok)
        self.assertEqual(len(ok_report.violations), 0)

    # ------------------------------------------------------------------
    # 3. 3-state verdict logic: quality veto, missing metric, real speedup
    # ------------------------------------------------------------------
    def test_03_three_state_verdict_logic(self):
        spec = self._make_spec()
        baseline = {
            "throughput_tok_s": 1000.0,
            "tpot_p99_ms": 25.0,
            "error_rate": 0.0,
            "quality_pass": True,
            "gsm8k_exact_match": 0.90,
        }

        # (a) Hard Quality Oracle veto -> FAIL regardless of massive speedup
        bad_quality_cand = {
            "throughput_tok_s": 1500.0,
            "tpot_p99_ms": 18.0,
            "error_rate": 0.0,
            "quality_pass": False,
            "gsm8k_exact_match": 0.91,
        }
        res_veto = evaluate_candidate(baseline, bad_quality_cand, spec)
        self.assertEqual(res_veto.verdict, Verdict.FAIL)
        self.assertFalse(res_veto.quality_passed)
        self.assertIn("quality_oracle_veto", res_veto.reason)

        # (a2) Accuracy drop below min_accuracy -> hard veto FAIL
        low_acc_cand = {
            "throughput_tok_s": 1400.0,
            "tpot_p99_ms": 20.0,
            "error_rate": 0.0,
            "quality_pass": True,
            "gsm8k_exact_match": 0.72,
        }
        res_acc = evaluate_candidate(baseline, low_acc_cand, spec)
        self.assertEqual(res_acc.verdict, Verdict.FAIL)
        self.assertIn("quality_oracle_veto", res_acc.reason)

        # (b) Missing / None / NaN metric -> INCONCLUSIVE (never zero-fill!)
        missing_metric_cand = {
            "throughput_tok_s": None,
            "tpot_p99_ms": 24.0,
            "error_rate": 0.0,
            "quality_pass": True,
            "gsm8k_exact_match": 0.90,
        }
        res_missing = evaluate_candidate(baseline, missing_metric_cand, spec)
        self.assertEqual(res_missing.verdict, Verdict.INCONCLUSIVE)
        self.assertIsNone(res_missing.candidate_value)
        self.assertIn("missing_or_invalid_candidate_metric", res_missing.reason)

        nan_metric_cand = dict(missing_metric_cand, throughput_tok_s=float("nan"))
        res_nan = evaluate_candidate(baseline, nan_metric_cand, spec)
        self.assertEqual(res_nan.verdict, Verdict.INCONCLUSIVE)

        # (c) Non-zero error_rate -> FAIL
        err_cand = {
            "throughput_tok_s": 1100.0,
            "tpot_p99_ms": 24.0,
            "error_rate": 0.02,
            "quality_pass": True,
            "gsm8k_exact_match": 0.90,
        }
        res_err = evaluate_candidate(baseline, err_cand, spec)
        self.assertEqual(res_err.verdict, Verdict.FAIL)
        self.assertIn("error_rate_exceeded", res_err.reason)

        # (d) Real speedup with passing quality and guardrails -> PASS
        good_cand = {
            "throughput_tok_s": 1085.0,
            "tpot_p99_ms": 24.2,
            "error_rate": 0.0,
            "quality_pass": True,
            "gsm8k_exact_match": 0.90,
        }
        res_pass = evaluate_candidate(baseline, good_cand, spec)
        self.assertEqual(res_pass.verdict, Verdict.PASS)
        self.assertTrue(res_pass.quality_passed)
        self.assertAlmostEqual(res_pass.delta_pct or 0.0, 8.5, places=4)

        # (e) Guardrail p99 regression (> 3%) -> FAIL
        guardrail_cand = {
            "throughput_tok_s": 1120.0,
            "tpot_p99_ms": 27.0,  # +8% latency regression
            "error_rate": 0.0,
            "quality_pass": True,
            "gsm8k_exact_match": 0.90,
        }
        res_guard = evaluate_candidate(baseline, guardrail_cand, spec)
        self.assertEqual(res_guard.verdict, Verdict.FAIL)
        self.assertIn("guardrail_regression", res_guard.reason)

    # ------------------------------------------------------------------
    # 4. Exact paired AB/BA non-parametric sign-test CI
    # ------------------------------------------------------------------
    def test_04_paired_sign_test_ci_noisy_vs_clear_wins(self):
        # Noisy 8 pairs hovering around zero -> INCONCLUSIVE (within_noise)
        base_noisy = [1000.0, 1005.0, 995.0, 1010.0, 990.0, 1002.0, 998.0, 1004.0]
        cand_noisy = [1012.0, 992.0, 1008.0, 996.0, 1015.0, 997.0, 1006.0, 999.0]
        res_noisy = paired_sign_test_ci(
            base_noisy, cand_noisy, higher_is_better=True, threshold_pct=1.0, alpha=0.05, min_pairs=8
        )
        self.assertEqual(res_noisy.verdict, Verdict.INCONCLUSIVE)
        self.assertTrue(res_noisy.within_noise)
        self.assertEqual(res_noisy.reason, "within_noise")
        self.assertIsNotNone(res_noisy.ci_low_pct)
        self.assertIsNotNone(res_noisy.ci_high_pct)
        self.assertLessEqual(res_noisy.ci_low_pct or 0.0, 1.0)

        # Clear 8/8 wins well above 1.5% threshold -> PASS
        base_win = [1000.0, 1002.0, 998.0, 1005.0, 995.0, 1001.0, 999.0, 1003.0]
        cand_win = [1062.0, 1068.0, 1055.0, 1071.0, 1050.0, 1065.0, 1059.0, 1069.0]
        res_win = paired_sign_test_ci(
            base_win, cand_win, higher_is_better=True, threshold_pct=1.5, alpha=0.05, min_pairs=8
        )
        self.assertEqual(res_win.verdict, Verdict.PASS)
        self.assertFalse(res_win.within_noise)
        self.assertEqual(res_win.wins, 8)
        self.assertEqual(res_win.losses, 0)
        self.assertGreater(res_win.ci_low_pct or 0.0, 1.5)
        self.assertAlmostEqual(res_win.p_value_two_sided or 1.0, 2.0 / 256.0, places=6)
        self.assertGreaterEqual(res_win.ci_coverage or 0.0, 0.95)

        # Clear 8/8 regressions -> FAIL
        cand_loss = [940.0, 945.0, 938.0, 950.0, 930.0, 942.0, 935.0, 948.0]
        res_loss = paired_sign_test_ci(
            base_win, cand_loss, higher_is_better=True, threshold_pct=1.5, alpha=0.05, min_pairs=8
        )
        self.assertEqual(res_loss.verdict, Verdict.FAIL)
        self.assertFalse(res_loss.within_noise)

        # Integration inside evaluate_candidate with paired_samples
        spec = self._make_spec()
        ev_noisy = evaluate_candidate(
            {
                "throughput_tok_s": 1000.5,
                "tpot_p99_ms": 25.0,
                "paired_samples": base_noisy,
            },
            {
                "throughput_tok_s": 1020.0,
                "tpot_p99_ms": 24.9,
                "error_rate": 0.0,
                "quality_pass": True,
                "gsm8k_exact_match": 0.90,
                "paired_samples": cand_noisy,
            },
            spec,
        )
        self.assertEqual(ev_noisy.verdict, Verdict.INCONCLUSIVE)
        self.assertEqual(ev_noisy.reason, "within_noise")
        self.assertIsNotNone(ev_noisy.sign_test)

        ev_pass = evaluate_candidate(
            {
                "throughput_tok_s": 1000.4,
                "tpot_p99_ms": 25.0,
                "paired_samples": base_win,
            },
            {
                "throughput_tok_s": 1062.4,
                "tpot_p99_ms": 24.1,
                "error_rate": 0.0,
                "quality_pass": True,
                "gsm8k_exact_match": 0.90,
                "paired_samples": cand_win,
            },
            spec,
        )
        self.assertEqual(ev_pass.verdict, Verdict.PASS)
        self.assertIsNotNone(ev_pass.sign_test)
        self.assertFalse(math.isnan(ev_pass.delta_pct or float("nan")))

    # ------------------------------------------------------------------
    # 5. Append-only ExperimentLedger persistence & revisit_when retrieval
    # ------------------------------------------------------------------
    def test_05_experiment_ledger_append_only_and_revisit_when(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "experiments.jsonl"
            ledger = ExperimentLedger(ledger_path)
            fp = compute_env_fingerprint(
                {"ENABLE_MOONCAKE_KV": "1", "XMESH_WIRE_DTYPE": "fp8_blk128", "UNRELATED": "x"}
            )
            self.assertIn("XMESH_WIRE_DTYPE", fp["vars"])
            self.assertNotIn("UNRELATED", fp["vars"])

            # FAIL / INCONCLUSIVE / tradeoff entries MUST provide revisit_when
            with self.assertRaises(ValueError):
                LedgerEntry(
                    exp_id="exp-bad-no-revisit",
                    parent_id="exp-000",
                    verdict=Verdict.FAIL,
                    metrics={"throughput_tok_s": 980.0},
                    delta_pct=-2.0,
                    git_sha="abc1234",
                    env_fingerprint=fp,
                    revisit_when=None,
                )

            with self.assertRaises(ValueError):
                LedgerEntry(
                    exp_id="exp-tradeoff-no-revisit",
                    parent_id="exp-000",
                    verdict=Verdict.PASS,
                    metrics={"throughput_tok_s": 1040.0},
                    delta_pct=4.0,
                    git_sha="abc1234",
                    env_fingerprint=fp,
                    is_tradeoff=True,
                    revisit_when="   ",
                )

            # Append valid lineage of PASS, FAIL, INCONCLUSIVE entries
            ledger.record(
                exp_id="exp-001",
                parent_id=None,
                verdict=Verdict.PASS,
                metrics={"throughput_tok_s": 1050.0, "tpot_p99_ms": 24.5},
                delta_pct=5.0,
                git_sha="1111111",
                env_fingerprint=fp,
                hypothesis="Enable Rung 0 direct_kway_max_u=1536",
            )
            first_line = ledger_path.read_text(encoding="utf-8").splitlines()[0]

            ledger.record(
                exp_id="exp-002",
                parent_id="exp-001",
                verdict=Verdict.FAIL,
                metrics={"throughput_tok_s": 1030.0, "tpot_p99_ms": 29.0},
                delta_pct=-1.9,
                git_sha="2222222",
                env_fingerprint=fp,
                revisit_when="when coalesce_acquire_window_us supports dynamic tail cap",
                hypothesis="Aggressive layer coalescing window 4000us",
            )
            ledger.record(
                exp_id="exp-003",
                parent_id="exp-001",
                verdict=Verdict.INCONCLUSIVE,
                metrics={"throughput_tok_s": 1056.0, "tpot_p99_ms": 24.4},
                delta_pct=0.57,
                git_sha="3333333",
                env_fingerprint=fp,
                revisit_when="when paired trials increase to 16 under steady load",
                hypothesis="Minor proxy wd_interval tweak",
            )

            # Verify append-only: first line byte-for-byte unchanged
            all_lines = ledger_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(all_lines), 3)
            self.assertEqual(all_lines[0], first_line)

            entries = ledger.read_all()
            self.assertEqual([e.exp_id for e in entries], ["exp-001", "exp-002", "exp-003"])

            # Retrieve revisit_when entries
            revisit_all = ledger.find_revisit_candidates()
            self.assertEqual([e.exp_id for e in revisit_all], ["exp-002", "exp-003"])

            revisit_coalesce = ledger.find_revisit_candidates(keyword="coalesce")
            self.assertEqual([e.exp_id for e in revisit_coalesce], ["exp-002"])

            revisit_inc = ledger.find_revisit_candidates(verdict=Verdict.INCONCLUSIVE)
            self.assertEqual([e.exp_id for e in revisit_inc], ["exp-003"])

            # Lineage check
            chain = ledger.lineage("exp-003")
            self.assertEqual([e.exp_id for e in chain], ["exp-001", "exp-003"])


if __name__ == "__main__":
    unittest.main()
