#!/usr/bin/env python3
"""Round 12 Unit Tests: Direct K-way NVFP4 MegaMoE path, threshold cliff guard & single-group Lookahead t+1 socket isolation."""
from __future__ import annotations

import socket
import sys
import types
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "bridge"))
sys.path.insert(0, str(ROOT_DIR / "kernels"))
sys.path.insert(0, str(ROOT_DIR / "xmesh"))

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

from xmesh_afd_connector import (
    AFDConfig,
    AFDControlPayload,
    AFDDPMetadata,
    AFDTransferContext,
    AFDTransferMetadata,
    FFNLocalExperts,
    LocalExpertWeights,
)
from xmesh_afd_connector_v2 import (
    LookaheadT1Coordinator,
    XMeshAFDConnectorV2,
    XMeshAFDControlPlaneV2,
    XMeshAFDExtraInfoV2,
)
from xmesh_py import MockMeshBus


def _make_vllm_cfg(extra: dict):
    return types.SimpleNamespace(
        additional_config={"afd": {"connector_extra_config": dict(extra)}},
        model_config=types.SimpleNamespace(hf_config=types.SimpleNamespace(hidden_size=extra["hidden_size"])),
        parallel_config=types.SimpleNamespace(data_parallel_size=1, tensor_parallel_size=1),
    )


class TestR12DirectKwayMoE(unittest.TestCase):
    def test_01_extra_config_parsing(self):
        cfg = XMeshAFDExtraInfoV2.from_mapping({"direct_kway_moe": True, "direct_kway_max_u": 512})
        self.assertTrue(cfg.direct_kway_moe)
        self.assertEqual(cfg.direct_kway_max_u, 512)
        m = cfg.to_mapping()
        self.assertTrue(m["direct_kway_moe"])
        self.assertEqual(m["direct_kway_max_u"], 512)

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_02_direct_kway_exact_numerical_equivalence_vs_expanded(self):
        """Verify Direct K-way path matches R11 Expanded path on MockMeshBus round-trip."""
        torch.manual_seed(7)
        num_a, num_f, num_e, top_k, H, I = 2, 2, 16, 8, 128, 64
        B = 6
        x_in = torch.randn((B, H), dtype=torch.bfloat16) * 0.3
        scores = torch.randn((B, num_e))
        eids = torch.topk(scores, k=top_k, dim=-1).indices.to(torch.int32)
        ws = torch.softmax(torch.randn((B, top_k), dtype=torch.float32), dim=-1)

        w13_all = torch.randn((num_e, 2 * I, H), dtype=torch.bfloat16) * 0.05
        w2_all = torch.randn((num_e, H, I), dtype=torch.bfloat16) * 0.05

        outputs = {}
        for mode_name, dk_flag, max_u in [("expanded", False, 64), ("direct_kway", True, 64), ("fallback_over_max_u", True, 2)]:
            bus = MockMeshBus()
            extra = {
                "backend": "mock",
                "device": "cpu",
                "graph_mode": True,
                "wire_dtype": "fp8_blk128",
                "enable_lookahead_t1": False,
                "enable_dynamic_eplb": False,
                "num_experts": num_e,
                "top_k": top_k,
                "hidden_size": H,
                "max_tokens_per_peer": 32,
                "max_padded_rows": 256,
                "direct_kway_moe": dk_flag,
                "direct_kway_max_u": max_u,
            }
            vcfg = _make_vllm_cfg(extra)
            a_conns, f_conns = [], []
            for r in range(num_a):
                acfg = AFDConfig(
                    role="attention",
                    host="127.0.0.1",
                    port=29555,
                    num_attention_ranks=num_a,
                    num_ffn_ranks=num_f,
                    connector_extra_config=extra,
                )
                c = XMeshAFDConnectorV2(
                    r, 0, vcfg, acfg, r, mock_bus=bus, control_plane_override=types.SimpleNamespace(close=lambda: None)
                )
                c.hidden_size = H
                c.num_experts = num_e
                c.init_afd_connector(moe_layer_indices=[3])
                a_conns.append(c)

            for r in range(num_f):
                s_e = r * (num_e // num_f)
                e_e = (r + 1) * (num_e // num_f)
                lexp = {
                    3: FFNLocalExperts(
                        expert_ids=tuple(range(s_e, e_e)),
                        weights=LocalExpertWeights(w13=w13_all[s_e:e_e], w2=w2_all[s_e:e_e]),
                    )
                }
                fcfg = AFDConfig(
                    role="ffn",
                    host="127.0.0.1",
                    port=29555,
                    num_attention_ranks=num_a,
                    num_ffn_ranks=num_f,
                    connector_extra_config=extra,
                )
                c = XMeshAFDConnectorV2(
                    num_a + r, 0, vcfg, fcfg, r, mock_bus=bus, control_plane_override=types.SimpleNamespace(close=lambda: None)
                )
                c.hidden_size = H
                c.num_experts = num_e
                c.init_afd_connector(moe_layer_indices=[3], local_experts=lexp)
                f_conns.append(c)

            for ac in a_conns:
                md = AFDTransferMetadata.create_attention_metadata(layer_idx=3, stage_idx=0, seq_len=B)
                ac.send_attn_output(x_in, AFDTransferContext(metadata=md), topk_ids=eids, topk_weights=ws)

            for fc in f_conns:
                payload = fc.recv_attn_output(ubatch_idx=0, layer_idx=3)
                if mode_name == "direct_kway":
                    self.assertTrue(payload.context.states.is_direct_kway)
                else:
                    self.assertFalse(payload.context.states.is_direct_kway)
                local_gids = sorted(fc._local_global_to_slot.keys())
                lw = LocalExpertWeights(w13=w13_all[local_gids], w2=w2_all[local_gids])
                ffn_out = fc.run_experts(payload, lw)
                fc.send_ffn_output(ffn_out, payload.context)

            ref = torch.zeros_like(x_in)
            outputs[mode_name] = a_conns[0].recv_ffn_output(ref, ubatch_idx=0, layer_idx=3).float()

        for mode_name in ("direct_kway", "fallback_over_max_u"):
            diff = (outputs["expanded"] - outputs[mode_name]).abs().max().item()
            cos = torch.nn.functional.cosine_similarity(outputs["expanded"].flatten(), outputs[mode_name].flatten(), dim=0).item()
            self.assertGreater(cos, 0.9995, msg=f"{mode_name} cos={cos}")
            self.assertLess(diff, 5e-3, msg=f"{mode_name} diff={diff}")

    def test_03_lookahead_t1_single_group_no_dual_socket_reader_race(self):
        """Regression test: single-group LookaheadT1 routes send/recv exclusively via coordinator."""
        sock_a, sock_f = socket.socketpair()
        sock_a.settimeout(5.0)
        sock_f.settimeout(5.0)
        extra = XMeshAFDExtraInfoV2.from_mapping({"timeout_s": 5.0, "enable_lookahead_t1": True})
        a_conn = types.SimpleNamespace(
            afd_config=types.SimpleNamespace(role="attention"),
            role_rank=0,
            group_local_rank=0,
            attn_group_id=0,
            num_attn_groups=1,
            extra=extra,
            lookahead_coord=None,
            _tx_step_seq=0,
        )
        f_conn = types.SimpleNamespace(
            afd_config=types.SimpleNamespace(role="ffn"),
            role_rank=0,
            group_local_rank=0,
            attn_group_id=0,
            num_attn_groups=1,
            extra=extra,
            lookahead_coord=None,
        )

        cp_a = XMeshAFDControlPlaneV2(a_conn)
        cp_f = XMeshAFDControlPlaneV2(f_conn)
        cp_a._client_socks = [sock_a]
        cp_f._ffn_sock = sock_f

        coord_a = LookaheadT1Coordinator(cp_a, is_sender=True, is_receiver=False)
        coord_f = LookaheadT1Coordinator(cp_f, is_sender=False, is_receiver=True)
        a_conn.lookahead_coord = coord_a
        f_conn.lookahead_coord = coord_f

        def _sched(step_id: int, payload: AFDControlPayload) -> None:
            coord_a.prefetch_next_step(step_id, payload)

        a_conn.schedule_lookahead_next_step = _sched

        try:
            coord_a.start()
            coord_f.start()
            # Mix async decode steps and sync (warmup / graph capture) frames in one stream
            sent = [
                AFDControlPayload(dp_metadata_list={0: AFDDPMetadata(num_tokens_across_dp_cpu=[4, 4])}, is_warmup=True),
                AFDControlPayload(dp_metadata_list={0: AFDDPMetadata(num_tokens_across_dp_cpu=[8, 8])}),
                AFDControlPayload(dp_metadata_list={0: AFDDPMetadata(num_tokens_across_dp_cpu=[16, 16])}),
                AFDControlPayload(
                    dp_metadata_list={0: AFDDPMetadata(num_tokens_across_dp_cpu=[2, 2])}, is_graph_capturing=True
                ),
                AFDControlPayload(dp_metadata_list={0: AFDDPMetadata(num_tokens_across_dp_cpu=[12, 12])}),
            ]
            for p in sent:
                cp_a.send_dp_metadata_list(p)
            coord_a.flush_sender(timeout_s=5.0)

            got = [cp_f.recv_dp_metadata_list() for _ in sent]
            self.assertEqual(
                [list(p.dp_metadata_list[0].num_tokens_across_dp_cpu) for p in got],
                [list(p.dp_metadata_list[0].num_tokens_across_dp_cpu) for p in sent],
            )
            self.assertEqual(
                [(p.is_warmup, p.is_graph_capturing) for p in got],
                [(p.is_warmup, p.is_graph_capturing) for p in sent],
            )
            self.assertIsNone(coord_a._last_error)
            self.assertIsNone(coord_f._last_error)
        finally:
            coord_a.close()
            coord_f.close()
            cp_a.close()
            cp_f.close()


if __name__ == "__main__":
    unittest.main()
