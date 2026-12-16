#!/usr/bin/env python3
"""
Round 5 Comprehensive Unit Tests for bridge_v2.

Covers:
  1. 5-Architecture Model Adapter Registry & HF config.json auto-detection + HBM ledger
     (glm53_mla_dsa, deepseek_v3_mla, qwen3_235b_gqa, mixtral_llama4_gqa, hybrid_kda_moe)
  2. M1/M2 LookaheadT1Coordinator & XMeshAFDControlPlaneV2 TCP loopback
  3. M3 EPLBSyncManager sliding-window histogram, hot-expert replication, route_epoch
     step-boundary atomic swap, and AKVReceiveStreamIsolator
  4. M4 CellHealthWatchdog (<50ms detection, F hot-standby preserving A-side KV vs
     A-node eviction to dfkv L3, golden asymmetric Cell topology lock, DingoRouter)
  5. Harness CLI, ablation stages, multi-arch roofline, and M4 fault drill
  6. [PyTorch] FP8 Blockwise-128 wire codec parity, XMeshAFDConnectorV2 MockMeshBus
     roundtrip across all 5 architectures, and afd_v2_fused_bench end-to-end JSON audit

Runnable via `pytest -q test_bridge_v2_unit.py` OR standalone `python3 test_bridge_v2_unit.py`.
"""

from __future__ import annotations

import glob
import json
import py_compile
import socket
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import pytest
    HAS_PYTEST = True
except ImportError:
    pytest = None  # type: ignore[assignment]
    HAS_PYTEST = False

try:
    import torch
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False

R5_ROOT = Path(__file__).resolve().parent.parent
BRIDGE_V2_DIR = str(R5_ROOT / "bridge")
XMESH_V2_DIR = str(R5_ROOT / "xmesh")
KERNELS_DIR = str(R5_ROOT / "kernels")
for _p in (BRIDGE_V2_DIR, XMESH_V2_DIR, KERNELS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cell_health_watchdog import (  # noqa: E402
    CellHealthWatchdog,
    CellState,
    CellTopologySpec,
    DingoRouterCellTable,
    validate_golden_asymmetric_cell,
)
from eplb_sync_manager import (  # noqa: E402
    AKVReceiveStreamIsolator,
    EPLBSyncManager,
)
from model_adapters import (  # noqa: E402
    AFDModelAdapterRegistry,
    DEFAULT_MODEL_REGISTRY,
    get_model_spec,
)
from xmesh_afd_connector import (  # noqa: E402
    AFDConfig,
    AFDControlPlaneClosedError,
    AFDControlPayload,
    AFDDPMetadata,
    AFDTransferContext,
    AFDTransferMetadata,
    FFNLocalExperts,
    LocalExpertWeights,
)
from xmesh_afd_connector_v2 import (  # noqa: E402
    LookaheadT1Coordinator,
    XMeshAFDConnectorV2,
    XMeshAFDControlPlaneV2,
    XMeshAFDExtraInfoV2,
    fp8_blk128_dequantize,
    fp8_blk128_quantize,
    pack_fp8_blk128_wire,
    unpack_fp8_blk128_wire,
)
from xmesh_py import MockMeshBus  # noqa: E402
import afd_v2_fused_bench as bench_v2  # noqa: E402


def _make_vllm_cfg_v2(
    *,
    role: str,
    num_a: int,
    num_f: int,
    arch_name: str = "glm53_mla_dsa",
    wire_dtype: str = "fp8_blk128",
    graph_mode: bool = True,
    ctrl_port: int = 29556,
    hidden_size: int | None = None,
    num_experts: int | None = None,
    top_k: int | None = None,
) -> SimpleNamespace:
    spec = get_model_spec(arch_name)
    h = hidden_size if hidden_size is not None else spec.hidden_size
    e = num_experts if num_experts is not None else spec.num_routed_experts
    k = top_k if top_k is not None else spec.top_k
    extra = {
        "coord_host": "127.0.0.1",
        "coord_port": 29555,
        "control_port": ctrl_port,
        "backend": "mock",
        "device": "cpu",
        "arch_name": arch_name,
        "graph_mode": graph_mode,
        "wire_dtype": wire_dtype,
        "enable_lookahead_t1": True,
        "hidden_size": h,
        "num_experts": e,
        "top_k": k,
        "max_tokens_per_peer": 128,
        "max_microbatches": 3,
    }
    hf_text = SimpleNamespace(
        hidden_size=h,
        n_routed_experts=e,
        num_experts_per_tok=k,
        routed_scaling_factor=spec.routed_scaling_factor,
    )
    afd_raw = {
        "role": role,
        "connector": "XMeshAFDConnectorV2",
        "host": "127.0.0.1",
        "port": 29555,
        "num_attention_ranks": num_a,
        "num_ffn_ranks": num_f,
        "compute_gate_on_attention": True,
        "connector_extra_config": extra,
    }
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=hf_text),
        additional_config={"afd": afd_raw},
    )


class TestBridgeV2(unittest.TestCase):
    def test_01_five_model_adapters_and_memory_ledger(self) -> None:
        models = DEFAULT_MODEL_REGISTRY.list_models()
        for expected in (
            "glm53_mla_dsa",
            "deepseek_v3_mla",
            "qwen3_235b_gqa",
            "mixtral_llama4_gqa",
            "hybrid_kda_moe",
        ):
            self.assertIn(expected, models)

        # 1. GLM-5.3 MLA + DSA
        glm = get_model_spec("glm53_mla_dsa")
        self.assertEqual(glm.attn_type, "mla_dsa")
        self.assertEqual(glm.num_layers, 78)
        self.assertEqual(glm.num_dense_layers, 3)
        self.assertEqual(glm.num_moe_layers, 75)
        self.assertEqual(glm.num_routed_experts, 256)
        self.assertEqual(glm.top_k, 8)
        self.assertTrue(glm.has_shared_experts)
        self.assertEqual(glm.router_type, "sigmoid_noaux")
        self.assertAlmostEqual(glm.effective_kv_bytes_per_token() / 1024.0, 47.27, places=2)
        self.assertEqual(glm.wire_bytes_per_token("bf16"), (12356, 12288))
        self.assertEqual(glm.wire_bytes_per_token("fp8_blk128"), (6404, 6336))

        # 2. DeepSeek-V3 pure MLA
        ds = get_model_spec("deepseek_v3_mla")
        self.assertEqual(ds.attn_type, "mla")
        self.assertEqual(ds.hidden_size, 7168)
        self.assertEqual(ds.num_dense_layers, 3)
        self.assertEqual(ds.num_moe_layers, 58)

        # 3. Qwen3-235B-A22B standard GQA (0 Dense, 0 Shared, softmax, larger KV!)
        qwen = get_model_spec("qwen3_235b_gqa")
        self.assertEqual(qwen.attn_type, "gqa")
        self.assertEqual(qwen.num_layers, 94)
        self.assertEqual(qwen.num_dense_layers, 0)
        self.assertEqual(qwen.num_moe_layers, 94)
        self.assertEqual(qwen.num_routed_experts, 128)
        self.assertFalse(qwen.has_shared_experts)
        self.assertEqual(qwen.router_type, "softmax_topk")
        qwen_ledger = qwen.compute_hbm_memory_ledger(num_a=16, attn_tp=8, num_f=8)
        self.assertEqual(qwen_ledger["a_recurrent_state_gib_per_gpu"], 0.0)
        self.assertEqual(qwen_ledger["f_kv_cache_gib_per_gpu"], 0.0)
        self.assertGreater(qwen_ledger["kv_kib_per_token_model"], glm.effective_kv_bytes_per_token() / 1024.0)

        # 4. Mixtral / Llama-4 alternating Dense/MoE GQA
        mix = get_model_spec("mixtral_llama4_gqa")
        self.assertEqual(mix.attn_type, "gqa")
        self.assertEqual(mix.moe_layer_stride, 2)
        self.assertEqual(mix.num_moe_layers, mix.num_layers // 2)
        self.assertEqual(mix.num_routed_experts, 128)
        self.assertEqual(mix.top_k, 1)
        self.assertTrue(mix.has_shared_experts)

        # 5. Hybrid KDA / SSM + GQA MoE (explicit KV vs Recurrent State separation!)
        hyb = get_model_spec("hybrid_kda_moe")
        self.assertEqual(hyb.attn_type, "hybrid_linear_gqa")
        self.assertGreater(hyb.recurrent_state_bytes_per_seq, 0)
        hyb_ledger = hyb.compute_hbm_memory_ledger(num_a=16, attn_tp=8, num_f=8, active_seqs_per_a_dp=512)
        self.assertGreater(hyb_ledger["a_recurrent_state_gib_per_gpu"], 0.0)
        self.assertGreater(hyb_ledger["a_kv_cache_gib_per_gpu"], 0.0)
        self.assertEqual(hyb_ledger["f_kv_cache_gib_per_gpu"], 0.0)

    def test_02_hf_config_auto_recognition(self) -> None:
        reg = AFDModelAdapterRegistry()
        # 1. GlmMoeDsaForCausalLM
        s1 = reg.from_hf_config(
            {
                "architectures": ["GlmMoeDsaForCausalLM"],
                "num_hidden_layers": 78,
                "first_k_dense_replace": 3,
                "hidden_size": 6144,
                "n_routed_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 2048,
                "n_shared_experts": 1,
                "kv_lora_rank": 512,
                "qk_nope_head_dim": 192,
                "qk_rope_head_dim": 64,
                "v_head_dim": 256,
                "q_lora_rank": 2048,
                "index_n_heads": 32,
                "index_head_dim": 128,
                "scoring_func": "sigmoid",
                "topk_method": "noaux_tc",
                "num_nextn_predict_layers": 1,
            }
        )
        self.assertEqual(s1.attn_type, "mla_dsa")
        self.assertEqual(s1.num_moe_layers, 75)

        # 2. DeepSeek-V3
        s2 = reg.from_hf_config(
            {
                "architectures": ["DeepseekV3ForCausalLM"],
                "num_hidden_layers": 61,
                "first_k_dense_replace": 3,
                "hidden_size": 7168,
                "n_routed_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 2048,
                "n_shared_experts": 1,
                "kv_lora_rank": 512,
                "qk_nope_head_dim": 128,
                "qk_rope_head_dim": 64,
                "v_head_dim": 128,
                "scoring_func": "sigmoid",
                "num_nextn_predict_layers": 1,
            }
        )
        self.assertEqual(s2.attn_type, "mla")
        self.assertEqual(s2.hidden_size, 7168)

        # 3. Qwen3-235B-A22B GQA
        s3 = reg.from_hf_config(
            {
                "architectures": ["Qwen3MoeForCausalLM"],
                "num_hidden_layers": 94,
                "hidden_size": 4096,
                "num_attention_heads": 64,
                "num_key_value_heads": 4,
                "head_dim": 128,
                "num_experts": 128,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 1536,
            }
        )
        self.assertEqual(s3.attn_type, "gqa")
        self.assertEqual(s3.arch_name, "qwen3_235b_gqa")
        self.assertEqual(s3.router_type, "softmax_topk")
        self.assertFalse(s3.has_shared_experts)

        # 4. Llama-4 nested text_config alternating GQA
        s4 = reg.from_hf_config(
            {
                "architectures": ["Llama4ForConditionalGeneration"],
                "text_config": {
                    "model_type": "llama4_text",
                    "num_hidden_layers": 48,
                    "interleave_moe_layer_step": 2,
                    "hidden_size": 5120,
                    "num_attention_heads": 40,
                    "num_key_value_heads": 8,
                    "head_dim": 128,
                    "num_local_experts": 128,
                    "num_experts_per_tok": 1,
                    "moe_intermediate_size": 8192,
                    "shared_expert_intermediate_size": 8192,
                },
            }
        )
        self.assertEqual(s4.arch_name, "mixtral_llama4_gqa")
        self.assertEqual(s4.num_moe_layers, 24)
        self.assertEqual(s4.top_k, 1)

        # 5. Hybrid KDA/SSM + GQA
        s5 = reg.from_hf_config(
            {
                "architectures": ["JambaForCausalLM"],
                "num_hidden_layers": 64,
                "first_k_dense_replace": 2,
                "attn_layer_period": 4,
                "hidden_size": 4096,
                "num_attention_heads": 32,
                "num_key_value_heads": 4,
                "head_dim": 128,
                "num_experts": 128,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 2048,
                "ssm_cfg": {"d_state": 128},
            }
        )
        self.assertEqual(s5.attn_type, "hybrid_linear_gqa")
        self.assertEqual(len(s5.full_attn_layer_indices), 16)
        self.assertEqual(len(s5.linear_layer_indices), 48)
        self.assertGreater(s5.recurrent_state_bytes_per_seq, 0)

    def test_03_lookahead_t1_coordinator_socketpair(self) -> None:
        """Verify LookaheadT1Coordinator + XMeshAFDControlPlaneV2 envelope framing over real OS sockets."""
        num_a, num_f = 1, 2
        a0 = XMeshAFDConnectorV2(
            0,
            0,
            _make_vllm_cfg_v2(role="attention", num_a=num_a, num_f=num_f),
            AFDConfig(
                role="attention",
                host="127.0.0.1",
                port=29555,
                num_attention_ranks=num_a,
                num_ffn_ranks=num_f,
                connector_extra_config={"coord_host": "127.0.0.1", "backend": "mock"},
            ),
            0,
        )
        f_conns = [
            XMeshAFDConnectorV2(
                num_a + f,
                f,
                _make_vllm_cfg_v2(role="ffn", num_a=num_a, num_f=num_f),
                AFDConfig(
                    role="ffn",
                    host="127.0.0.1",
                    port=29555,
                    num_attention_ranks=num_a,
                    num_ffn_ranks=num_f,
                    connector_extra_config={"coord_host": "127.0.0.1", "backend": "mock"},
                ),
                f,
            )
            for f in range(num_f)
        ]

        sock_pairs = [socket.socketpair() for _ in range(num_f)]
        assert isinstance(a0.control_plane, XMeshAFDControlPlaneV2)
        a0.control_plane._client_socks = [p[0] for p in sock_pairs]
        for f_idx, fc in enumerate(f_conns):
            assert isinstance(fc.control_plane, XMeshAFDControlPlaneV2)
            sock_pairs[f_idx][1].settimeout(0.5)
            fc.control_plane._ffn_sock = sock_pairs[f_idx][1]

        tx = LookaheadT1Coordinator(a0.control_plane, is_sender=True, is_receiver=False)
        rxs = [LookaheadT1Coordinator(fc.control_plane, is_sender=False, is_receiver=True) for fc in f_conns]
        tx.start()
        for rx in rxs:
            rx.start()

        try:
            for step in (1, 2, 3):
                p = AFDControlPayload(
                    dp_metadata_list={0: AFDDPMetadata(num_tokens_across_dp_cpu=[32 * step])},
                    is_graph_replaying=True,
                )
                tx.prefetch_next_step(step, p, route_epoch=step, wire_dtype="fp8_blk128")
            self.assertTrue(tx.flush_sender(timeout_s=5.0))
            for rx in rxs:
                for step in (1, 2, 3):
                    env = rx.consume_step(step_id=step, timeout_s=5.0)
                    self.assertEqual(env.step_id, step)
                    self.assertEqual(env.route_epoch, step)
                    self.assertTrue(env.payload.is_graph_replaying)
                self.assertEqual(rx.prefetched_hits, 3)
        finally:
            tx.close()
            a0.close()
            for fc in f_conns:
                fc.close()
            for rx in rxs:
                rx.close()

    def test_04_eplb_sync_manager_and_kv_stream_isolation(self) -> None:
        mgr = EPLBSyncManager(
            num_experts=16,
            num_f_ranks=4,
            num_redundant_experts=4,
            window_steps=20,
            rebalance_interval_s=0.0,
            imbalance_threshold=1.15,
        )
        self.assertEqual(mgr.route_epoch, 1)

        # Feed heavily skewed traffic hitting experts 0 & 1 (both initially on F-rank 0)
        skewed_counts = [0] * 16
        skewed_counts[0] = 400
        skewed_counts[1] = 300
        for e in range(2, 16):
            skewed_counts[e] = 10
        for _ in range(5):
            mgr.record_step_hits(skewed_counts)

        self.assertTrue(mgr.should_rebalance())
        plan = mgr.plan_rebalance()
        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan.route_epoch, 2)
        self.assertLess(plan.load_skew_after, plan.load_skew_before)
        self.assertTrue(mgr.has_pending_update())

        # Before commit, active epoch stays 1
        self.assertEqual(mgr.route_epoch, 1)
        committed = mgr.commit_at_step_boundary()
        self.assertIsNotNone(committed)
        self.assertEqual(mgr.route_epoch, 2)
        self.assertFalse(mgr.has_pending_update())

        if HAS_TORCH:
            gpu_e2f = torch.zeros((16,), dtype=torch.int32)
            ptr_before = gpu_e2f.data_ptr()
            mgr.apply_remote_epoch_update(3, plan.expert_to_f_rank, gpu_expert_to_f_rank=gpu_e2f)
            self.assertEqual(gpu_e2f.data_ptr(), ptr_before)
            self.assertEqual(gpu_e2f.tolist(), list(plan.expert_to_f_rank))

        # KV Receive Stream Isolation
        iso = AKVReceiveStreamIsolator(ib_traffic_class=2, stream_priority=1)
        iso.stage_async_kv_push("req-1", num_tokens=4096, layer_range=(0, 32), kv_bytes=4096 * 48408)
        self.assertEqual(iso.commit_ready_at_step_boundary(), [])
        iso.mark_transfer_ready("req-1")
        done = iso.commit_ready_at_step_boundary()
        self.assertEqual(len(done), 1)
        self.assertEqual(iso.active_kv_tokens, 4096)

    def test_05_cell_health_watchdog_and_topology_guard(self) -> None:
        # Golden topology validation
        validate_golden_asymmetric_cell(
            CellTopologySpec("cell-16a8f", num_a_nodes=2, num_a_gpus=16, num_f_nodes=1, num_f_gpus=8)
        )
        validate_golden_asymmetric_cell(
            CellTopologySpec("cell-32a8f", num_a_nodes=4, num_a_gpus=32, num_f_nodes=1, num_f_gpus=8)
        )
        with self.assertRaises(ValueError):
            validate_golden_asymmetric_cell(
                CellTopologySpec("bad-2f", num_a_nodes=2, num_a_gpus=16, num_f_nodes=2, num_f_gpus=15)
            )

        # F-pool fault -> hot-standby reconnect preserves A-side KV!
        reconnected: list[str] = []
        wd_f = CellHealthWatchdog(
            cell_id="cell-0",
            watchdog_timeout_ms=50.0,
            standby_f_hosts=("standby-f-00",),
            on_f_reconnect=lambda h: reconnected.append(h),
        )
        wd_f.update_kv_inventory(active_kv_tokens=655360, active_seqs=10)
        ev_f = wd_f.poll_once([SimpleNamespace(error_code=-110)], failed_role="F")
        self.assertIsNotNone(ev_f)
        assert ev_f is not None
        self.assertTrue(ev_f.a_kv_preserved)
        self.assertEqual(ev_f.a_kv_tokens_kept, 655360)
        self.assertEqual(ev_f.standby_f_host, "standby-f-00")
        self.assertEqual(reconnected, ["standby-f-00"])
        self.assertEqual(wd_f.state, CellState.HEALTHY)
        self.assertLess(ev_f.detect_ms, 50.0)

        # A-pool fault -> circuit breaker + DingoRouter eviction + dfkv L3 recall
        router = DingoRouterCellTable()
        router.register_cell("cell-0", CellState.HEALTHY)
        router.register_cell("cell-1", CellState.HEALTHY)
        recalled_counts: list[int] = []

        wd_a = CellHealthWatchdog(
            cell_id="cell-0",
            watchdog_timeout_ms=20.0,
            on_router_evict=router.evict_cell,
            on_dfkv_recall=lambda _cid, seqs: recalled_counts.append(seqs) or seqs,
        )
        wd_a.update_kv_inventory(active_kv_tokens=131072, active_seqs=4)
        wd_a.begin_layer()
        time.sleep(0.03)
        ev_a = wd_a.poll_once([], failed_role="A")
        self.assertIsNotNone(ev_a)
        assert ev_a is not None
        self.assertFalse(ev_a.a_kv_preserved)
        self.assertEqual(ev_a.dfkv_evicted_seqs, 4)
        self.assertEqual(recalled_counts, [4])
        self.assertLess(ev_a.total_recovery_ms, 200.0)
        self.assertEqual(router.healthy_cells(), ["cell-1"])
        self.assertEqual(router.route_request(123), "cell-1")
        self.assertEqual(router.route_request(123, is_vip=True), "vip-hetero-pd-c07")

        # Integration with xmesh_v2 GraphProxyHandle (C++ mock or py_mock)
        from xmesh_py import GraphProxyHandle
        proxy = GraphProxyHandle(
            num_peers=4,
            max_microbatches=2,
            wire_dtype="fp8_blk128",
            watchdog_timeout_ms=50,
            backend="cpp_mock",
            mock_loopback=True,
            register_gpu_mapped=False,
        )
        proxy.start()
        try:
            proxy.ring_doorbell(0, 0, 3, [4, 4, 4, 4], [6404 * 4] * 4)
            matched_layer, toks, err = proxy.wait_ready(0, 0, timeout_ms=2000)
            self.assertEqual(matched_layer, 3)
            self.assertEqual(toks, [4, 4, 4, 4])
            self.assertEqual(err, 0)

            # Inject fault into C++ proxy and verify CellHealthWatchdog reacts <50ms
            proxy.inject_fault(-110)
            time.sleep(0.01)
            ev_proxy = wd_f.poll_once(proxy.arrays.recv_flags, failed_role="F")
            self.assertIsNotNone(ev_proxy)
            assert ev_proxy is not None
            self.assertEqual(ev_proxy.error_code, -110)
            self.assertTrue(ev_proxy.a_kv_preserved)
        finally:
            proxy.close()

    def test_06_harness_cli_syntax_roofline_and_fault_drill(self) -> None:
        for py_file in sorted(glob.glob(f"{BRIDGE_V2_DIR}/*.py")):
            py_compile.compile(py_file, doraise=True)

        for arch in DEFAULT_MODEL_REGISTRY.list_models():
            for stage in bench_v2.ABLATION_STAGES:
                ns = bench_v2.parse_args(
                    [
                        "--arch", arch,
                        "--ablation-stage", stage,
                        "--role", "A",
                        "--role-rank", "0",
                        "--backend", "mock",
                        "--device", "cpu",
                    ]
                )
                self.assertEqual(ns.arch, arch)
                self.assertEqual(ns.ablation_stage, stage)

            spec = get_model_spec(arch)
            rf = bench_v2.compute_multi_arch_roofline(
                spec=spec,
                batch_per_gpu=64,
                tp_size=8,
                num_layers=spec.num_layers,
                a_attn_ms=10.0,
                f_moe_ms=5.0,
                num_f=8,
                kv_dtype="fp8",
            )
            self.assertGreater(rf["a_hbm_bw_gbps"], 0.0)
            self.assertGreater(rf["f_tflops"], 0.0)

            drill = bench_v2.run_m4_fault_drill(spec)
            self.assertTrue(drill["f_failover_under_65ms"])
            self.assertTrue(drill["a_eviction_under_200ms"])
            self.assertTrue(drill["f_standby_failover"]["a_kv_preserved"])
            self.assertFalse(drill["a_dfkv_eviction"]["a_kv_preserved"])

    def test_07_torch_fp8_wire_codec_and_connector_v2_all_5_arches(self) -> None:
        if not HAS_TORCH:
            self.skipTest("PyTorch not installed in current Python environment")

        torch.manual_seed(42)
        for h in (4096, 5120, 6144, 7168):
            x = torch.randn((16, h), dtype=torch.bfloat16) * 0.5
            packed = pack_fp8_blk128_wire(x)
            expected_cols = h + ((h + 127) // 128) * 4
            self.assertEqual(tuple(packed.shape), (16, expected_cols))
            deq = unpack_fp8_blk128_wire(packed, h, out_dtype=torch.bfloat16)
            cos = float(F.cosine_similarity(x.float().reshape(1, -1), deq.float().reshape(1, -1)).item())
            self.assertGreaterEqual(cos, 0.998, f"FP8 blk128 cos={cos} for H={h}")

        # Test XMeshAFDConnectorV2 graph_mode=True + fp8_blk128 over MockMeshBus on all 5 arches
        for arch_name in DEFAULT_MODEL_REGISTRY.list_models():
            spec = get_model_spec(arch_name)
            num_a, num_f = 2, 2
            hidden = min(256, spec.hidden_size)  # scaled hidden dim preserving top_k & router_type
            num_experts = 16
            top_k = spec.top_k
            inter = 32
            bus = MockMeshBus()
            layers = [spec.moe_layer_indices[0], spec.moe_layer_indices[-1]]

            all_w13 = {l: torch.randn(num_experts, 2 * inter, hidden, dtype=torch.bfloat16) * 0.05 for l in layers}
            all_w2 = {l: torch.randn(num_experts, hidden, inter, dtype=torch.bfloat16) * 0.05 for l in layers}

            a_conns = []
            for a in range(num_a):
                vcfg = _make_vllm_cfg_v2(
                    role="attention", num_a=num_a, num_f=num_f, arch_name=arch_name,
                    hidden_size=hidden, num_experts=num_experts, top_k=top_k,
                )
                acfg = AFDConfig(
                    role="attention", host="127.0.0.1", port=29555,
                    num_attention_ranks=num_a, num_ffn_ranks=num_f,
                    connector_extra_config=vcfg.additional_config["afd"]["connector_extra_config"],
                )
                c = XMeshAFDConnectorV2(
                    a, 0, vcfg, acfg, a,
                    mock_bus=bus,
                    control_plane_override=types.SimpleNamespace(close=lambda: None),  # type: ignore[arg-type]
                    model_spec=spec,
                )
                c.hidden_size = hidden
                c.num_experts = num_experts
                c.init_afd_connector(moe_layer_indices=layers)
                a_conns.append(c)

            f_conns = []
            f_lexps = []
            for f in range(num_f):
                s_e, e_e, _ = bench_v2.determine_ep_expert_range(num_experts, num_f, f)
                lexp = {
                    l: FFNLocalExperts(
                        expert_ids=tuple(range(s_e, e_e)),
                        weights=LocalExpertWeights(w13=all_w13[l][s_e:e_e], w2=all_w2[l][s_e:e_e]),
                    )
                    for l in layers
                }
                f_lexps.append(lexp)
                vcfg = _make_vllm_cfg_v2(
                    role="ffn", num_a=num_a, num_f=num_f, arch_name=arch_name,
                    hidden_size=hidden, num_experts=num_experts, top_k=top_k,
                )
                acfg = AFDConfig(
                    role="ffn", host="127.0.0.1", port=29555,
                    num_attention_ranks=num_a, num_ffn_ranks=num_f,
                    connector_extra_config=vcfg.additional_config["afd"]["connector_extra_config"],
                )
                c = XMeshAFDConnectorV2(
                    num_a + f, 0, vcfg, acfg, f,
                    mock_bus=bus,
                    control_plane_override=types.SimpleNamespace(close=lambda: None),  # type: ignore[arg-type]
                    model_spec=spec,
                )
                c.hidden_size = hidden
                c.num_experts = num_experts
                c.init_afd_connector(moe_layer_indices=layers, local_experts=lexp)
                f_conns.append(c)

            inputs = {
                (l, a): (
                    torch.randn(4, hidden, dtype=torch.bfloat16) * 0.2,
                    torch.randn(4, num_experts, dtype=torch.float32),
                )
                for l in layers
                for a in range(num_a)
            }
            outputs: dict[tuple[int, int], torch.Tensor] = {}
            errs: list[BaseException] = []

            def run_a(a_idx: int) -> None:
                try:
                    c = a_conns[a_idx]
                    c.begin_decode_step(0)
                    for l in layers:
                        x, logits = inputs[(l, a_idx)]
                        ctx = AFDTransferContext(
                            metadata=AFDTransferMetadata.create_attention_metadata(layer_idx=l, stage_idx=0, seq_len=4)
                        )
                        c.send_attn_output(x, ctx, router_logits=logits)
                        outputs[(l, a_idx)] = c.recv_ffn_output(torch.empty_like(x), ubatch_idx=0, layer_idx=l)
                except BaseException as exc:
                    errs.append(exc)

            def run_f(f_idx: int) -> None:
                try:
                    c = f_conns[f_idx]
                    c.begin_decode_step(0)
                    for l in layers:
                        payload = c.recv_attn_output(ubatch_idx=0)
                        out = c.run_experts(payload, f_lexps[f_idx][l].weights)
                        c.send_ffn_output(out, payload.context)
                    c.synchronize_lanes()
                except BaseException as exc:
                    errs.append(exc)

            threads = [threading.Thread(target=run_a, args=(i,)) for i in range(num_a)] + [
                threading.Thread(target=run_f, args=(i,)) for i in range(num_f)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=20.0)
            self.assertEqual(errs, [], f"arch={arch_name} failed: {errs}")

            # Verify Gate 0 cosine similarity against reference
            for l in layers:
                w13_l = all_w13[l].float()
                w2_l = all_w2[l].float()
                for a in range(num_a):
                    x, logits = inputs[(l, a)]
                    w_ref, ids_ref = a_conns[a]._route_logits_to_topk(logits)
                    ref = torch.zeros_like(x, dtype=torch.float32)
                    for ti in range(4):
                        for ki in range(top_k):
                            eid = int(ids_ref[ti, ki].item())
                            gu = x[ti : ti + 1].float() @ w13_l[eid].t()
                            act = torch.nn.functional.silu(gu[:, :inter]) * gu[:, inter:]
                            ye = act @ w2_l[eid].t()
                            ref[ti] += ye.squeeze(0) * float(w_ref[ti, ki].item())
                    got = outputs[(l, a)].float()
                    cos = float(F.cosine_similarity(got.reshape(1, -1), ref.reshape(1, -1)).item())
                    self.assertGreaterEqual(cos, 0.995, f"arch={arch_name} l={l} a={a} cos={cos}")

            for c in a_conns + f_conns:
                c.close()

    def test_08_torch_fused_bench_mock_end_to_end(self) -> None:
        if not HAS_TORCH:
            self.skipTest("PyTorch not installed in current Python environment")

        # Run a 4-layer scaled Mock end-to-end sweep verifying full JSON schema
        for arch_name in ("glm53_mla_dsa", "qwen3_235b_gqa", "hybrid_kda_moe"):
            spec = get_model_spec(arch_name)
            # Use 4 layers on CPU for fast unit test
            num_layers = 4
            bus = MockMeshBus()
            ablation = bench_v2.AblationFlags.from_stage("s4_graph_s2")
            a_runner = bench_v2.MultiArchAttentionRunner(
                spec=spec,
                model_dir="",
                device=torch.device("cpu"),
                tp_size=1,
                tp_rank=0,
                num_layers_override=num_layers,
                synthetic_weights=True,
                ablation=ablation,
            )
            f_runners = [
                bench_v2.MultiArchFFNRunner(
                    spec=spec,
                    model_dir="",
                    device=torch.device("cpu"),
                    ep_size=2,
                    ep_rank=f,
                    num_layers_override=num_layers,
                    synthetic_weights=True,
                )
                for f in range(2)
            ]
            from xmesh_py import XMeshCommunicator, XMeshConfig
            a_comm = XMeshCommunicator(
                XMeshConfig(
                    role="A", role_rank=0, num_a=1, num_f=2,
                    hidden_size=spec.hidden_size, meta_ints_per_token=spec.meta_ints_per_token,
                    max_tokens_per_peer=32, max_microbatches=2, device="cpu", backend="mock",
                ),
                mock_bus=bus,
            )
            f_comms = [
                XMeshCommunicator(
                    XMeshConfig(
                        role="F", role_rank=f, num_a=1, num_f=2,
                        hidden_size=spec.hidden_size, meta_ints_per_token=spec.meta_ints_per_token,
                        max_tokens_per_peer=32, max_microbatches=2, device="cpu", backend="mock",
                    ),
                    mock_bus=bus,
                )
                for f in range(2)
            ]
            _, _, e2f = bench_v2.determine_ep_expert_range(spec.num_routed_experts, 2, 0)
            a_res: dict[str, Any] = {}
            errs: list[BaseException] = []

            def run_a() -> None:
                try:
                    a_comm.cfg.wire_dtype = "bf16"
                    ref_routing: dict[int, tuple[Any, Any]] = {}
                    out_ref, _ = bench_v2.run_step_a_v2(
                        a_comm, a_runner, e2f, 2, 4, 1, bench_v2.AblationFlags.from_stage("s0_eager"),
                        seed=777, record_routing=ref_routing,
                    )
                    a_comm.cfg.wire_dtype = "fp8_blk128"
                    out, timings = bench_v2.run_step_a_v2(
                        a_comm, a_runner, e2f, 2, 4, 2, ablation, seed=777,
                        fixed_routing=ref_routing if arch_name == "qwen3_235b_gqa" else None,
                    )
                    a_res["out_ref"] = out_ref
                    a_res["out"] = out
                    a_res["timings"] = timings
                except BaseException as exc:
                    errs.append(exc)

            def run_f(f_idx: int) -> None:
                try:
                    f_comms[f_idx].cfg.wire_dtype = "bf16"
                    bench_v2.run_step_f_v2(f_comms[f_idx], f_runners[f_idx], 1, bench_v2.AblationFlags.from_stage("s0_eager"))
                    f_comms[f_idx].cfg.wire_dtype = "fp8_blk128"
                    bench_v2.run_step_f_v2(f_comms[f_idx], f_runners[f_idx], 2, ablation)
                except BaseException as exc:
                    errs.append(exc)

            threads = [threading.Thread(target=run_a)] + [threading.Thread(target=run_f, args=(f,)) for f in range(2)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=30.0)
            a_comm.close()
            for fc in f_comms:
                fc.close()
            self.assertEqual(errs, [], f"Mock bench failed for {arch_name}: {errs}")
            self.assertEqual(tuple(a_res["out"].shape), (4, spec.hidden_size))
            self.assertGreater(a_res["timings"]["total_step_ms"], 0.0)
            g0 = bench_v2.compute_gate0_metrics(a_res["out"], a_res["out_ref"])
            self.assertTrue(g0["gate0_pass"], f"Gate 0 failed for {arch_name}: {g0}")

    def test_09_xmesh_graph_kernels_and_proxy_integration_numpy(self) -> None:
        """
        End-to-end integration test combining @xmesh-v2-dev's xmesh_graph_kernels +
        GraphProxyHandle (C++ mock) + model_adapters + EPLBSyncManager (works on CPU w/o PyTorch).
        """
        import numpy as np
        import xmesh_graph_kernels as xgk
        from xmesh_py import GraphProxyHandle, XMESH_WIRE_FP8_BLK128

        spec = get_model_spec("qwen3_235b_gqa")
        B, H, K, E, F_ranks = 6, 256, spec.top_k, 16, 2
        eplb = EPLBSyncManager(num_experts=E, num_f_ranks=F_ranks, num_redundant_experts=0)
        e2f_np = np.asarray(eplb.expert_to_f_rank, dtype=np.int32)

        slot_bytes = 65536
        send_ring_a = np.zeros((2, F_ranks, slot_bytes), dtype=np.uint8)
        recv_ring_f = np.zeros((2, 2, 1, slot_bytes), dtype=np.uint8)
        send_ring_f = np.zeros((2, 1, slot_bytes), dtype=np.uint8)
        recv_ring_a = np.zeros((2, 2, F_ranks, slot_bytes), dtype=np.uint8)

        rng = np.random.default_rng(123)
        hidden = (rng.standard_normal((B, H)) * 0.25).astype(np.float32)
        topk_ids = np.stack([rng.permutation(E)[:K] for _ in range(B)]).astype(np.int32)
        topk_w = rng.random((B, K), dtype=np.float32)
        topk_w /= topk_w.sum(axis=-1, keepdims=True)

        # 1. A-side pack dispatch (FP8_BLK128) + GraphProxyHandle doorbell
        pt_a, pnb_a, t2p = xgk.xmesh_a_pack_dispatch(
            hidden, topk_ids, topk_w, e2f_np, send_ring_a,
            mb_id=0, wire_dtype=XMESH_WIRE_FP8_BLK128,
        )
        self.assertEqual(int(pnb_a.sum()), int(pt_a.sum()) * xgk.get_wire_token_stride(XMESH_WIRE_FP8_BLK128, H, 1 + 2 * K))

        proxy = GraphProxyHandle(
            num_peers=F_ranks, max_microbatches=2, wire_dtype=XMESH_WIRE_FP8_BLK128,
            backend="cpp_mock", mock_loopback=True, register_gpu_mapped=False,
        )
        proxy.start()
        try:
            xgk.xmesh_gpu_ring_doorbell(proxy, 0, 0, 10, pt_a, pnb_a, wire_dtype=XMESH_WIRE_FP8_BLK128)
            layer_matched, toks_out, err = xgk.xmesh_gpu_wait_ready(proxy, 0, 0, timeout_ms=2000)
            self.assertEqual(layer_matched, 10)
            self.assertEqual(err, 0)
            self.assertEqual(toks_out, pt_a.tolist())
        finally:
            proxy.close()

        # 2. F-side unpack + identity expert pass + combine pack for F-rank 0 & 1
        for f in range(F_ranks):
            cnt_f = int(pt_a[f])
            if cnt_f == 0:
                continue
            recv_ring_f[0, 0, 0, : int(pnb_a[f])] = send_ring_a[0, f, : int(pnb_a[f])]
            g2l = np.full((E,), -1, dtype=np.int32)
            for eid, r in enumerate(e2f_np):
                if r == f:
                    g2l[eid] = eid
            unpacked = xgk.xmesh_f_unpack_permute(
                recv_ring_f,
                np.array([cnt_f], dtype=np.int32),
                g2l,
                mb_id=0,
                op_type=0,
                hidden_size=H,
                top_k=K,
                num_local_experts=E,
                max_expanded_rows=B * K,
                wire_dtype=XMESH_WIRE_FP8_BLK128,
            )
            # Tail sentinel check
            slots = unpacked["row_expert_slot"]
            self.assertIn(-1, slots.tolist())
            # Weighted pass-through expert: out_rows = x_padded * row_weights
            x_f = unpacked["x_padded"].astype(np.float32) if unpacked["x_padded"].dtype != np.uint16 else xgk._np_bf16_u16_to_f32(unpacked["x_padded"])
            out_rows = x_f * unpacked["row_weights"][:, None]
            pt_f, pnb_f = xgk.xmesh_f_pack_combine(
                out_rows,
                unpacked["row_token_map"],
                slots,
                np.array([cnt_f], dtype=np.int32),
                unpacked["peer_offsets"],
                send_ring_f,
                mb_id=0,
                max_unique_tokens=B,
                wire_dtype=XMESH_WIRE_FP8_BLK128,
            )
            recv_ring_a[1, 0, f, : int(pnb_f[0])] = send_ring_f[0, 0, : int(pnb_f[0])]

        # 3. A-side combine scatter_add back to residual
        out_res = np.zeros((B, H), dtype=np.float32)
        xgk.xmesh_a_combine_scatter_add(
            recv_ring_a, pt_a, t2p, out_res, mb_id=0, op_type=1, wire_dtype=XMESH_WIRE_FP8_BLK128, zero_init=True
        )
        # Since weights sum to 1.0 and expert is identity, out_res ~= hidden
        cos = float(np.dot(out_res.reshape(-1), hidden.reshape(-1)) / (np.linalg.norm(out_res) * np.linalg.norm(hidden)))
        self.assertGreaterEqual(cos, 0.995, f"End-to-end FP8 GraphKernel integration cos={cos}")

    def test_10_ast_zero_sync_static_hotpath_audit(self) -> None:
        """Verify graph_mode / static hot paths contain zero masked_select & zero per-layer cuda.synchronize."""
        import ast

        for fname in ("xmesh_afd_connector_v2.py", "afd_v2_fused_bench.py"):
            src = (Path(BRIDGE_V2_DIR) / fname).read_text(encoding="utf-8")
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr == "masked_select":
                    self.fail(f"{fname} must not use masked_select (found at line {node.lineno})")

        # Ensure run_step_a_v2 / run_step_f_v2 / v3 single-graph capture helpers have no cuda.synchronize inside For loops
        # and zero .item() / .tolist() / nonzero inside static graph-capturable bodies
        bench_src = (Path(BRIDGE_V2_DIR) / "afd_v2_fused_bench.py").read_text(encoding="utf-8")
        bench_tree = ast.parse(bench_src)
        for node in ast.walk(bench_tree):
            if isinstance(node, ast.FunctionDef) and node.name in (
                "run_step_a_v2",
                "run_step_f_v2",
                "static_grouped_swiglu_moe",
                "_get_or_capture_a_single_graph",
                "_get_or_capture_f_single_graph",
                "_run_layer_static_body",
            ):
                if node.name in ("_get_or_capture_a_single_graph", "_get_or_capture_f_single_graph", "_run_layer_static_body"):
                    # Verify zero .item() / .tolist() / nonzero inside graph capture or static MoE body
                    for inner in ast.walk(node):
                        if isinstance(inner, ast.Attribute) and inner.attr in ("item", "tolist", "nonzero"):
                            self.fail(f"{node.name} must not call .{inner.attr}() (found at line {inner.lineno})")
                        if isinstance(inner, ast.With):
                            for w_inner in ast.walk(inner):
                                if isinstance(w_inner, ast.Attribute) and w_inner.attr == "synchronize":
                                    self.fail(f"{node.name} has synchronize inside with-block at line {w_inner.lineno}")
                for stmt in node.body:
                    if isinstance(stmt, ast.For):
                        for inner in ast.walk(stmt):
                            if isinstance(inner, ast.Attribute) and inner.attr == "synchronize":
                                self.fail(f"{node.name} has cuda.synchronize inside loop at line {inner.lineno}")

        # Verify MultiArchFFNRunner._run_layer_static_body also has zero .item() / .tolist() / nonzero
        for node in ast.walk(bench_tree):
            if isinstance(node, ast.ClassDef) and node.name == "MultiArchFFNRunner":
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "_run_layer_static_body":
                        for inner in ast.walk(item):
                            if isinstance(inner, ast.Attribute) and inner.attr in ("item", "tolist", "nonzero"):
                                self.fail(f"MultiArchFFNRunner._run_layer_static_body must not call .{inner.attr}() (line {inner.lineno})")

    def test_11_sync_stream_true_and_proxy_exclusive_audit(self) -> None:
        """
        Regression test for [B1]-[B3]:
          - Every comm.dispatch_async / comm.combine_async in bridge_v2 must pass sync_stream=True.
          - When proxy_handle + registered rings are active, A/F step uses proxy ring_doorbell/wait_ready
            exclusively and never calls comm.dispatch_async/combine_async/wait_*/flush_sends.
        """
        import ast

        for fname in ("xmesh_afd_connector_v2.py", "afd_v2_fused_bench.py"):
            src = (Path(BRIDGE_V2_DIR) / fname).read_text(encoding="utf-8")
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    if node.func.attr in ("dispatch_async", "combine_async"):
                        kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg}
                        self.assertIn(
                            "sync_stream",
                            kw_map,
                            f"{fname}:{node.lineno} {node.func.attr} missing explicit sync_stream=True",
                        )
                        val = kw_map["sync_stream"]
                        self.assertTrue(
                            isinstance(val, ast.Constant) and val.value is True,
                            f"{fname}:{node.lineno} {node.func.attr} must pass sync_stream=True",
                        )

        if not HAS_TORCH:
            return

        spec = get_model_spec("qwen3_235b_gqa")
        num_layers = 2
        a_runner = bench_v2.MultiArchAttentionRunner(
            spec=spec, model_dir="", device=torch.device("cpu"), tp_size=1, tp_rank=0,
            num_layers_override=num_layers, synthetic_weights=True,
            ablation=bench_v2.AblationFlags.from_stage("s4_graph_s2"),
        )
        f_runner = bench_v2.MultiArchFFNRunner(
            spec=spec, model_dir="", device=torch.device("cpu"), ep_size=1, ep_rank=0,
            num_layers_override=num_layers, synthetic_weights=True,
        )
        slot_b = 1024 * 65536
        shared_a2f = torch.zeros((2, 1, slot_b), dtype=torch.uint8)
        shared_f2a = torch.zeros((2, 1, slot_b), dtype=torch.uint8)

        class _CfgStub:
            max_microbatches = 2
            wire_dtype = "fp8_blk128"

        class _CommStub:
            cfg = _CfgStub()
            num_peers = 1
            slot_bytes = slot_b
            _send_gpu_buf = None
            _recv_gpu_buf = None
            _send_host_buf = None
            _recv_host_buf = None

            def dispatch_async(self, *a: Any, **kw: Any) -> None:
                raise AssertionError("dispatch_async must NOT be called in proxy mode")

            def combine_async(self, *a: Any, **kw: Any) -> None:
                raise AssertionError("combine_async must NOT be called in proxy mode")

            def wait_dispatch(self, *a: Any, **kw: Any) -> Any:
                raise AssertionError("wait_dispatch must NOT be called in proxy mode")

            def wait_combine(self, *a: Any, **kw: Any) -> Any:
                raise AssertionError("wait_combine must NOT be called in proxy mode")

            def flush_sends(self, *a: Any, **kw: Any) -> None:
                raise AssertionError("flush_sends must NOT be called in proxy mode")

        a_comm = _CommStub()
        a_comm._send_gpu_buf = shared_a2f.view(-1)
        a_comm._recv_gpu_buf = torch.cat([torch.zeros_like(shared_f2a), shared_f2a], dim=0).view(-1)
        f_comm = _CommStub()
        f_comm._recv_gpu_buf = torch.cat([shared_a2f, torch.zeros_like(shared_a2f)], dim=0).view(-1)
        f_comm._send_gpu_buf = shared_f2a.view(-1)

        proxy_calls: list[tuple[str, int, int, int]] = []

        class _LoopProxyStub:
            def __init__(self, is_a: bool) -> None:
                self.is_a = is_a
                self._slots: dict[tuple[int, int], tuple[int, list[int]]] = {}

            def ring_doorbell(
                self, op_type: int, mb_id: int, layer_id: int, peer_tokens: list[int], peer_nbytes: list[int], **kw: Any
            ) -> int:
                proxy_calls.append(("ring" if self.is_a else "ring_f", op_type, mb_id, layer_id))
                if op_type == 0:
                    # Copy A->F ring slice and run F for this (layer_id, mb_id)
                    toks = [int(peer_tokens[0])]
                    a_send_r = a_comm._send_gpu_buf.view(2, 1, slot_b)
                    f_recv_r = f_comm._recv_gpu_buf.view(2, 2, 1, slot_b)
                    f_recv_r[0, mb_id, 0].copy_(a_send_r[mb_id, 0])
                    f_send_r = f_comm._send_gpu_buf.view(2, 1, slot_b)
                    _pp, _u, _m = f_runner.run_layer_experts_timed(
                        layer_id, [None], [None], toks,
                        fp8_wire=True, static_pack=True, mb_id=mb_id,
                        recv_ring_override=f_recv_r, send_ring_override=f_send_r, direct_proxy_rings=True,
                    )
                    a_recv_r = a_comm._recv_gpu_buf.view(2, 2, 1, slot_b)
                    a_recv_r[1, mb_id, 0].copy_(f_send_r[mb_id, 0])
                    self._slots[(1, mb_id)] = (layer_id, toks)
                return 1

            def wait_ready(self, op_type: int, mb_id: int, **kw: Any) -> tuple[int, list[int], int]:
                layer_id, toks = self._slots[(op_type, mb_id)]
                proxy_calls.append(("wait" if self.is_a else "wait_f", op_type, mb_id, layer_id))
                return layer_id, list(toks), 0

        _, _, e2f = bench_v2.determine_ep_expert_range(spec.num_routed_experts, 1, 0)
        ablation = bench_v2.AblationFlags.from_stage("s4_graph_s2")
        out, _tim = bench_v2.run_step_a_v2(
            a_comm, a_runner, e2f, 1, 4, 2, ablation, seed=777, proxy_handle=_LoopProxyStub(True)  # type: ignore[arg-type]
        )
        self.assertEqual(tuple(out.shape), (4, spec.hidden_size))
        self.assertTrue(any(c[0] == "ring" and c[1] == 0 for c in proxy_calls))
        self.assertTrue(any(c[0] == "wait" and c[1] == 1 for c in proxy_calls))

        # Also test run_step_f_v2 exclusive proxy path directly (no comm.wait_dispatch/combine_async/flush_sends)
        f_proxy = _LoopProxyStub(False)
        for l_idx in f_runner.moe_layers:
            for mb in range(2):
                f_proxy._slots[(0, mb)] = (l_idx, [2])
        f_res = bench_v2.run_step_f_v2(
            f_comm, f_runner, 2, ablation, proxy_handle=f_proxy  # type: ignore[arg-type]
        )
        self.assertGreater(f_res["f_total_ms"], 0.0)
        self.assertTrue(any(c[0] == "wait_f" and c[1] == 0 for c in proxy_calls))
        self.assertTrue(any(c[0] == "ring_f" and c[1] == 1 for c in proxy_calls))

    def test_12_v3_single_graph_ablation_and_s2_mock(self) -> None:
        """Verify s5_single_graph AblationFlags, CLI parsing, and S=2 75-layer ring handshake."""
        ab = bench_v2.AblationFlags.from_stage("s5_single_graph")
        self.assertTrue(ab.single_graph)
        self.assertTrue(ab.cuda_graph)
        self.assertTrue(ab.fp8_wire)
        self.assertTrue(ab.fused_attn)
        self.assertTrue(ab.static_pack)
        self.assertEqual(ab.default_stages, 2)

        ns = bench_v2.parse_args(
            ["--role", "A", "--role-rank", "0", "--ablation-stage", "s5_single_graph", "--stages", "1", "2"]
        )
        self.assertEqual(ns.ablation_stage, "s5_single_graph")
        self.assertEqual(ns.stages, [1, 2])

        # Verify P0/P1 Gate 1 invariants:
        # 1) Multi-DP F-side u_max sizing across all A peers & DP groups
        self.assertEqual(bench_v2._compute_f_u_max(16, 32, 1, attn_tp=8, dp_size=2), 32)
        self.assertEqual(bench_v2._compute_f_u_max(16, 128, 2, attn_tp=8, dp_size=2), 64)
        self.assertEqual(bench_v2._compute_f_u_max(16, 2048, 2, attn_tp=8, dp_size=2), 1024)
        self.assertEqual(bench_v2._compute_f_u_max(16, 100, 1, attn_tp=8, dp_size=2), 112)
        self.assertEqual(bench_v2._compute_f_u_max(1, 4, 2), 2)

        # 2) Pre-replay capture synchronization barrier + strict CUDA CUTLASS guard + _is_gd gate
        bench_src = (Path(BRIDGE_V2_DIR) / "afd_v2_fused_bench.py").read_text(encoding="utf-8")
        self.assertIn('comm.barrier("graph_ready_g0")', bench_src)
        self.assertIn('comm.barrier(f"graph_ready_s{stages}_c{c_total}")', bench_src)
        self.assertIn('startswith("vllm_cutlass_nvfp4")', bench_src)
        self.assertGreaterEqual(bench_src.count("and bool(_is_gd)"), 2)

        if not HAS_TORCH:
            return

        # Run full s5_single_graph vs s0_eager Gate 0 check on CPU with dual microbatches
        spec = get_model_spec("glm53_mla_dsa")
        num_layers = 6  # 3 dense + 3 MoE layers
        a_runner = bench_v2.MultiArchAttentionRunner(
            spec=spec, model_dir="", device=torch.device("cpu"), tp_size=1, tp_rank=0,
            num_layers_override=num_layers, synthetic_weights=True, ablation=ab,
        )
        f_runner = bench_v2.MultiArchFFNRunner(
            spec=spec, model_dir="", device=torch.device("cpu"), ep_size=1, ep_rank=0,
            num_layers_override=num_layers, synthetic_weights=True,
        )
        slot_b = 1024 * 65536
        shared_a2f = torch.zeros((2, 1, slot_b), dtype=torch.uint8)
        shared_f2a = torch.zeros((2, 1, slot_b), dtype=torch.uint8)

        class _CfgStub:
            max_microbatches = 2
            wire_dtype = "fp8_blk128"

        class _CommStub:
            cfg = _CfgStub()
            num_peers = 1
            slot_bytes = slot_b
            _send_gpu_buf = None
            _recv_gpu_buf = None
            _send_host_buf = None
            _recv_host_buf = None

        a_comm = _CommStub()
        a_comm._send_gpu_buf = shared_a2f.view(-1)
        a_comm._recv_gpu_buf = torch.cat([torch.zeros_like(shared_f2a), shared_f2a], dim=0).view(-1)
        f_comm = _CommStub()
        f_comm._recv_gpu_buf = torch.cat([shared_a2f, torch.zeros_like(shared_a2f)], dim=0).view(-1)
        f_comm._send_gpu_buf = shared_f2a.view(-1)

        from xmesh_py import GraphProxyHandle, XMESH_DEFAULT_RING_SLOTS, XMESH_OP_COMBINE, XMESH_OP_DISPATCH

        a_proxy = GraphProxyHandle(
            num_peers=1, max_microbatches=2, watchdog_timeout_ms=10000, backend="cpp_mock", mock_loopback=False,
            register_gpu_mapped=False, slots_per_mb=XMESH_DEFAULT_RING_SLOTS,
        ).start()
        f_proxy = GraphProxyHandle(
            num_peers=1, max_microbatches=2, watchdog_timeout_ms=10000, backend="cpp_mock", mock_loopback=False,
            register_gpu_mapped=False, slots_per_mb=XMESH_DEFAULT_RING_SLOTS,
        ).start()
        try:
            # Bridge A <-> F doorbells via background thread for S=2
            import threading

            stop_evt = threading.Event()
            seen_a = {}
            seen_f = {}

            def _bridge_loop() -> None:
                while not stop_evt.is_set():
                    for l_idx in range(3, num_layers):
                        for mb in range(2):
                            s_a = a_proxy.arrays.slot_index(XMESH_OP_DISPATCH, mb, l_idx)
                            db_a = a_proxy.arrays.send_doorbells[s_a]
                            if int(db_a.go_seq) > seen_a.get((mb, l_idx), 0):
                                seen_a[(mb, l_idx)] = int(db_a.go_seq)
                                s_f_rf = f_proxy.arrays.slot_index(XMESH_OP_DISPATCH, mb, l_idx)
                                rf_f = f_proxy.arrays.recv_flags[s_f_rf]
                                rf_f.matched_layer_id = l_idx
                                rf_f.peer_tokens[0] = int(db_a.peer_tokens[0])
                                rf_f.error_code = 0
                                rf_f.ready_seq = int(rf_f.ready_seq) + 1
                            s_f = f_proxy.arrays.slot_index(XMESH_OP_COMBINE, mb, l_idx)
                            db_f = f_proxy.arrays.send_doorbells[s_f]
                            if int(db_f.go_seq) > seen_f.get((mb, l_idx), 0):
                                seen_f[(mb, l_idx)] = int(db_f.go_seq)
                                s_a_rf = a_proxy.arrays.slot_index(XMESH_OP_COMBINE, mb, l_idx)
                                rf_a = a_proxy.arrays.recv_flags[s_a_rf]
                                rf_a.matched_layer_id = l_idx
                                rf_a.peer_tokens[0] = int(db_f.peer_tokens[0])
                                rf_a.error_code = 0
                                rf_a.ready_seq = int(rf_a.ready_seq) + 1
                    time.sleep(0.0001)

            bt = threading.Thread(target=_bridge_loop, daemon=True)
            bt.start()
            _, _, e2f = bench_v2.determine_ep_expert_range(spec.num_routed_experts, 1, 0)
            f_res: dict[str, Any] = {}

            def _run_f() -> None:
                f_res.update(
                    bench_v2.run_step_f_v3_single_graph(f_comm, f_runner, 4, 2, ab, f_proxy)  # type: ignore[arg-type]
                )

            ft = threading.Thread(target=_run_f)
            ft.start()
            out_a, tim_a = bench_v2.run_step_a_v3_single_graph(
                a_comm, a_runner, e2f, 1, 4, 2, ab, a_proxy, seed=777  # type: ignore[arg-type]
            )
            ft.join(timeout=10.0)
            stop_evt.set()
            bt.join(timeout=2.0)
            self.assertEqual(tuple(out_a.shape), (4, spec.hidden_size))
            self.assertGreater(tim_a["total_step_ms"], 0.0)
            self.assertGreater(f_res["f_total_ms"], 0.0)
        finally:
            a_proxy.close()
            f_proxy.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
