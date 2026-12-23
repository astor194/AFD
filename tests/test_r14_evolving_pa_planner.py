"""Unit tests for Track B: EvolvingInfra-inspired Symmetric P/A Online Planner."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "routing"))

from evolving_pa_planner import (
    ClusterRegime,
    OnlinePAPlanner,
    PlannerConfig,
    extract_prefix_key,
    parse_prometheus_metrics,
)


class TestEvolvingPAPlanner(unittest.TestCase):
    def test_01_prometheus_metric_parsing(self):
        sample = """
# HELP vllm:num_requests_running Number of requests in model execution batches.
vllm:num_requests_running{engine="0",model_name="m"} 12.0
vllm:num_requests_running{engine="1",model_name="m"} 14.0
vllm:num_requests_waiting{engine="0",model_name="m"} 3.0
vllm:num_requests_waiting{engine="1",model_name="m"} 5.0
vllm:kv_cache_usage_perc{engine="0",model_name="m"} 0.40
vllm:kv_cache_usage_perc{engine="1",model_name="m"} 0.60
"""
        parsed = parse_prometheus_metrics(sample)
        self.assertAlmostEqual(parsed["num_requests_running"], 26.0)
        self.assertAlmostEqual(parsed["num_requests_waiting"], 8.0)
        self.assertAlmostEqual(parsed["kv_cache_usage_perc"], 0.50)

    def test_02_agent_prefix_affinity_and_burst_spillover(self):
        planner = OnlinePAPlanner(
            ["http://worker-a:8200", "http://worker-b:8201"],
            PlannerConfig(prefill_burst_waiting_thresh=4.0, max_skew_before_spill=4),
        )
        shared_prompt = "System context: " + ("A" * 3000) + " Turn 1"
        d1 = planner.select_worker({"prompt": shared_prompt})
        planner.on_request_start(d1.worker_id)
        # Same agent prefix hits the same worker in BALANCED mode
        d2 = planner.select_worker({"prompt": shared_prompt + " follow-up"})
        self.assertEqual(d2.worker_id, d1.worker_id)
        self.assertEqual(d2.reason, "prefix_affinity_hit")
        self.assertEqual(planner.affinity_hits, 1)

        # Simulate Prefill Burst on owner -> regime transitions to PREFILL_BURST and spills to sibling!
        planner.update_worker_metrics(
            d1.worker_id, num_requests_running=16, num_requests_waiting=8, kv_cache_usage_perc=0.5
        )
        for _ in range(4):
            planner.on_request_start(d1.worker_id)
        self.assertEqual(planner.regime, ClusterRegime.PREFILL_BURST)
        d3 = planner.select_worker({"prompt": shared_prompt + " turn 3"})
        self.assertNotEqual(d3.worker_id, d1.worker_id)
        self.assertIn("affinity_spill", d3.reason)
        self.assertEqual(planner.affinity_spills, 1)

    def test_03_kv_pressure_triggers_affinity_spill(self):
        planner = OnlinePAPlanner(
            ["http://worker-a:8200", "http://worker-b:8201"],
            PlannerConfig(max_kv_usage_for_affinity=0.85),
        )
        req = {"messages": [{"role": "system", "content": "Long agent repo summary " * 200}]}
        d1 = planner.select_worker(req)
        planner.update_worker_metrics(
            d1.worker_id, num_requests_running=20, num_requests_waiting=0, kv_cache_usage_perc=0.92
        )
        d2 = planner.select_worker(req)
        self.assertNotEqual(d2.worker_id, d1.worker_id)
        self.assertIn("affinity_spill", d2.reason)

    def test_04_decode_heavy_regime_and_latency_bookkeeping(self):
        planner = OnlinePAPlanner(
            ["http://worker-a:8200", "http://worker-b:8201"],
            PlannerConfig(decode_heavy_running_thresh=40.0),
        )
        planner.update_worker_metrics("w0", num_requests_running=24, num_requests_waiting=0, kv_cache_usage_perc=0.4)
        planner.update_worker_metrics("w1", num_requests_running=24, num_requests_waiting=0, kv_cache_usage_perc=0.4)
        self.assertEqual(planner.regime, ClusterRegime.DECODE_HEAVY)
        planner.on_request_start("w0")
        planner.on_first_token("w0", ttft_ms=120.0)
        planner.on_request_done("w0", saw_first_token=True, tpot_ms=22.5)
        st = planner.snapshot_status()
        self.assertEqual(st["workers"]["w0"]["inflight_proxy_reqs"], 0)
        self.assertEqual(st["workers"]["w0"]["inflight_prefill_reqs"], 0)
        self.assertAlmostEqual(st["workers"]["w0"]["ewma_ttft_ms"], 120.0)
        self.assertAlmostEqual(st["workers"]["w0"]["ewma_tpot_ms"], 22.5)

    def test_05_prefix_key_stability(self):
        k1 = extract_prefix_key({"prompt": "Hello " * 500 + "suffix1"}, max_chars=512)
        k2 = extract_prefix_key({"prompt": "Hello " * 500 + "suffix2"}, max_chars=512)
        self.assertEqual(k1, k2)


if __name__ == "__main__":
    unittest.main()
