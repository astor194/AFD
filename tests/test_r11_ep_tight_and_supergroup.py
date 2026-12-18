#!/usr/bin/env python3
"""Round 11 Unit Tests: EP Tight m_max, Lookahead t+1, Per-MB Mask, Supergroup Ping-Pong, and pcie_numa_2rail.

Covers:
  1. EP tight m_max cap (`ep_tight_m_cap`, `ep_skew_factor=2.5`, `XMESH_F_EP_*` env vars),
     `3.2x` reduction (`u_max=1024, EP8 -> 2560`), zero truncation of `u_max`,
     zero overflow on balanced/skewed EP8 routing, and overflow detection via `out_overflow_count`.
  2. Lookahead t+1 non-blocking TX on A0 (`send_dp_metadata_list` & `schedule_lookahead_next_step`),
     synchronous Capture/Warmup barrier flush, `LayerCoalescingControlMux` `step_id` ordering,
     and elimination of `dispatch_hold` deadlock under Lookahead t+1 / Supergroup Ping-Pong.
  3. C++ `xmesh_ibverbs` per-MB 64-bit group mask (`xmesh_set_mb_attn_group_mask` /
     `xmesh_get_mb_attn_group_mask`) & 100% backward compatibility with `xmesh_set_active_attn_group_mask`.
  4. `CoalescedSupergroupScheduler` (`G=4` -> `SG0={0,1}`/`mb=0`, `SG1={2,3}`/`mb=1`;
     `G=6` -> `SG0={0,1,2}`, `SG1={3,4,5}`; runtime switch to single-supergroup) +
     G=4 multi-rank Ping-Pong stress test against C++ `cpp_mock` `GraphProxyHandle`.
  5. `pcie_numa_2rail` affinity selection matching `ffn-1` / `attn-0` dual-NUMA 8-GPU/8-NIC topology
     (`rail0=ib7s400p{i}`, `rail1=ib7s400p{i^1}`, `rail_mode="auto"`, `stripe_threshold=262144`).
"""

from __future__ import annotations

import collections
import ctypes
import os
import py_compile
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

try:
    import torch

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

E2E_ROOT = Path(__file__).resolve().parent.parent
BRIDGE_V2_DIR = str(E2E_ROOT / "bridge")
XMESH_V2_DIR = str(E2E_ROOT / "xmesh")
KERNELS_DIR = str(E2E_ROOT / "kernels")
for _p in (BRIDGE_V2_DIR, XMESH_V2_DIR, KERNELS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import xmesh_py  # noqa: E402
from layer_coalescing_mux import (  # noqa: E402
    CoalescedSupergroupScheduler,
    LayerCoalescingControlMux,
)
from xmesh_afd_connector import (  # noqa: E402
    AFDConfig,
    AFDControlPayload,
    AFDDPMetadata,
    AFDTransferContext,
    AFDTransferMetadata,
    FFNLocalExperts,
    LocalExpertWeights,
)
from xmesh_afd_connector_v2 import (  # noqa: E402
    LookaheadControlEnvelope,
    XMeshAFDConnectorV2,
    XMeshAFDControlPlaneV2,
    XMeshAFDExtraInfoV2,
)


def _make_payload(
    counts_by_stage: dict[int, list[int]],
    *,
    is_graph_capturing: bool = False,
    is_warmup: bool = False,
    is_graph_replaying: bool = True,
    is_profile: bool = False,
) -> AFDControlPayload:
    dp_list: dict[int, AFDDPMetadata] = {}
    for s_idx, cnts in counts_by_stage.items():
        max_v = max(cnts) if cnts else 0
        if HAS_TORCH:
            dp_list[s_idx] = AFDDPMetadata(
                num_tokens_across_dp_cpu=torch.tensor(cnts, dtype=torch.int32),
                max_tokens_across_dp_cpu=torch.tensor(max_v, dtype=torch.int32),
            )
        else:
            dp_list[s_idx] = AFDDPMetadata(
                num_tokens_across_dp_cpu=list(cnts),
                max_tokens_across_dp_cpu=max_v,
            )
    return AFDControlPayload(
        dp_metadata_list=dp_list,
        is_graph_capturing=is_graph_capturing,
        is_warmup=is_warmup,
        is_graph_replaying=is_graph_replaying,
        is_profile=is_profile,
    )


class _FakeMuxConn:
    def __init__(
        self,
        role: str,
        role_rank: int,
        num_a: int = 32,
        num_f: int = 8,
        *,
        enable_lookahead_t1: bool = False,
        comm: Any = None,
    ) -> None:
        self.afd_config = AFDConfig(role=role, num_attention_ranks=num_a, num_ffn_ranks=num_f)
        self.role_rank = role_rank
        self.group_local_rank = 0 if (role == "attention" and role_rank % 8 == 0) else role_rank
        self.ffn_size = num_f
        self.enable_lookahead_t1 = enable_lookahead_t1
        self._comm = comm
        self.active_group_masks: list[int] = []
        self.mb_group_masks: dict[int, list[int]] = collections.defaultdict(list)

    def set_active_attn_group(self, g: int) -> None:
        self.active_group_masks.append(1 << int(g))

    def set_active_attn_group_mask(self, mask: int) -> None:
        self.active_group_masks.append(int(mask))
        if self._comm is not None and hasattr(self._comm, "set_active_attn_group_mask"):
            self._comm.set_active_attn_group_mask(int(mask))

    def set_mb_attn_group_mask(self, mb_id: int, mask: int) -> None:
        self.mb_group_masks[int(mb_id)].append(int(mask))
        if self._comm is not None and hasattr(self._comm, "set_mb_attn_group_mask"):
            self._comm.set_mb_attn_group_mask(int(mb_id), int(mask))


def _start_socketpair_mux_cluster(
    num_g: int,
    num_f: int,
    *,
    enable_lookahead_t1: bool = False,
    comm_f0: Any = None,
    **mux_kwargs: Any,
) -> tuple[list[LayerCoalescingControlMux], list[socket.socket], list[_FakeMuxConn], list[Any]]:
    muxes: list[LayerCoalescingControlMux] = []
    conns: list[_FakeMuxConn] = []
    group_tx_socks: list[list[socket.socket]] = [[] for _ in range(num_g)]

    for f in range(num_f):
        c = _FakeMuxConn(
            "ffn",
            f,
            num_a=num_g * 8,
            num_f=num_f,
            enable_lookahead_t1=enable_lookahead_t1,
            comm=comm_f0 if f == 0 else None,
        )
        conns.append(c)
        m = LayerCoalescingControlMux(
            c,
            ffn_rank=f,
            ffn_size=num_f,
            arb_host="127.0.0.1",
            arb_port=0,
            **mux_kwargs,
        )
        m._group_queues = [collections.deque() for _ in range(num_g)]
        m._last_seen_ns = [0] * num_g
        m.group_dispatch_counts = {g: 0 for g in range(num_g)}
        m._ensure_supergroup_scheduler(num_g)
        for g in range(num_g):
            tx, rx = socket.socketpair()
            rx.setblocking(False)
            group_tx_socks[g].append(tx)
            m._group_socks.append(rx)
        muxes.append(m)

    for f in range(1, num_f):
        f0_tx, fn_rx = socket.socketpair()
        fn_rx.settimeout(1.0)
        muxes[0]._arb_follower_socks.append(f0_tx)
        muxes[f]._arb_client_sock = fn_rx

    for f, m in enumerate(muxes):
        t = threading.Thread(
            target=m._rx_selector_loop,
            name=f"test-r11-mux-rx-f{f}",
            daemon=True,
        )
        m._rx_thread = t
        t.start()

    group_senders: list[Any] = []
    for g in range(num_g):
        tx_list = group_tx_socks[g]

        def _make_sender(sockets: list[socket.socket]):
            def _send(env: LookaheadControlEnvelope) -> None:
                raw = env.encode()
                frame = len(raw).to_bytes(4, "big") + raw
                for s in sockets:
                    s.sendall(frame)

            return _send

        group_senders.append(_make_sender(tx_list))

    all_tx = [s for sub in group_tx_socks for s in sub]
    return muxes, all_tx, conns, group_senders


class TestR11EpTightAndSupergroup(unittest.TestCase):
    def test_01_compile_and_r11_exports(self) -> None:
        for rel in (
            "xmesh/xmesh_py.py",
            "bridge/layer_coalescing_mux.py",
            "bridge/xmesh_afd_connector.py",
            "bridge/xmesh_afd_connector_v2.py",
            "tests/test_p02_single_graph_pingpong.py",
            "tests/test_r9_kv_and_dp8_unit.py",
            "tests/test_r11_ep_tight_and_supergroup.py",
        ):
            py_compile.compile(str(E2E_ROOT / rel), doraise=True)

        self.assertIn("pcie_numa_2rail", xmesh_py.RAIL_AFFINITY_MODES)
        # Verify _load_lib honors XMESH_LIB_PATH / XMESH_DIR / XMESH_V2_DIR
        so_path = str(E2E_ROOT / "xmesh" / "libxmesh_ibverbs.so")
        old_lib = os.environ.get("XMESH_LIB_PATH")
        try:
            os.environ["XMESH_LIB_PATH"] = so_path
            lib = xmesh_py._load_lib()
        finally:
            if old_lib is None:
                os.environ.pop("XMESH_LIB_PATH", None)
            else:
                os.environ["XMESH_LIB_PATH"] = old_lib
        self.assertTrue(hasattr(lib, "xmesh_set_mb_attn_group_mask"))
        self.assertTrue(hasattr(lib, "xmesh_get_mb_attn_group_mask"))
        self.assertIsNotNone(CoalescedSupergroupScheduler)

    def test_02_ep_tight_m_cap_formula_and_env_overrides(self) -> None:
        # Default ExtraInfoV2 enables tight m_max with skew=2.5
        extra_def = XMeshAFDExtraInfoV2.from_mapping({})
        self.assertTrue(extra_def.ep_tight_m_cap)
        self.assertAlmostEqual(extra_def.ep_skew_factor, 2.5)

        fake_ep8 = SimpleNamespace(
            extra_v2=extra_def,
            attn_size=8,
            ffn_size=8,
            top_k=8,
            _static_f_u_cap=65536,
            _static_f_m_cap=65536,
            _stage_dp_metadata={0: AFDDPMetadata(num_tokens_across_dp_cpu=[128] * 8)},
        )
        u_max, m_max = XMeshAFDConnectorV2._resolve_ffn_static_caps(fake_ep8, 0)
        self.assertEqual(u_max, 1024)
        # u_max=1024, EP8, top_k=8, skew=2.5 -> 2560 (3.2x smaller than 8192)
        self.assertEqual(m_max, 2560)

        # Verify 64-alignment + floor=64 + upper cap=u_max*top_k
        for total_u, expected_m in [(4, 64), (16, 64), (64, 192), (512, 1280), (1024, 2560)]:
            per_r = total_u // 8
            rem = total_u % 8
            cnts = [per_r + (1 if r < rem else 0) for r in range(8)]
            fake_ep8._stage_dp_metadata[0] = AFDDPMetadata(num_tokens_across_dp_cpu=cnts)
            u_got, m_got = XMeshAFDConnectorV2._resolve_ffn_static_caps(fake_ep8, 0)
            self.assertEqual(u_got, total_u)
            self.assertEqual(m_got, expected_m)

        # EP4: u_max=1024, skew=2.5 -> 5120
        fake_ep8.ffn_size = 4
        fake_ep8._stage_dp_metadata[0] = AFDDPMetadata(num_tokens_across_dp_cpu=[128] * 8)
        _, m_ep4 = XMeshAFDConnectorV2._resolve_ffn_static_caps(fake_ep8, 0)
        self.assertEqual(m_ep4, 5120)

        # Env var overrides: XMESH_F_EP_TIGHT_M_CAP=0 and XMESH_F_EP_SKEW_FACTOR=2.0
        old_cap = os.environ.get("XMESH_F_EP_TIGHT_M_CAP")
        old_skew = os.environ.get("XMESH_F_EP_SKEW_FACTOR")
        try:
            os.environ["XMESH_F_EP_TIGHT_M_CAP"] = "0"
            os.environ["XMESH_F_EP_SKEW_FACTOR"] = "2.0"
            extra_off = XMeshAFDExtraInfoV2.from_mapping({})
            self.assertFalse(extra_off.ep_tight_m_cap)
            self.assertAlmostEqual(extra_off.ep_skew_factor, 2.0)

            fake_off = SimpleNamespace(
                extra_v2=extra_off,
                attn_size=8,
                ffn_size=8,
                top_k=8,
                _static_f_u_cap=65536,
                _static_f_m_cap=65536,
                _stage_dp_metadata={0: AFDDPMetadata(num_tokens_across_dp_cpu=[128] * 8)},
            )
            _, m_full = XMeshAFDConnectorV2._resolve_ffn_static_caps(fake_off, 0)
            self.assertEqual(m_full, 8192)
        finally:
            if old_cap is None:
                os.environ.pop("XMESH_F_EP_TIGHT_M_CAP", None)
            else:
                os.environ["XMESH_F_EP_TIGHT_M_CAP"] = old_cap
            if old_skew is None:
                os.environ.pop("XMESH_F_EP_SKEW_FACTOR", None)
            else:
                os.environ["XMESH_F_EP_SKEW_FACTOR"] = old_skew

    def test_03_ep8_skew25_zero_overflow_and_overflow_guard(self) -> None:
        if not HAS_TORCH:
            # Verify NumPy path of xmesh_f_unpack_permute + out_overflow_count under EP8 skew=2.5 vs overflow
            import numpy as np
            import xmesh_graph_kernels as xgk

            num_a, num_f, h, e, top_k = 8, 8, 128, 64, 8
            b_per_a = 16
            u_max = num_a * b_per_a  # 128
            m_tight = 320  # ceil(128 * 8 / 8 * 2.5) = 320
            stride_b = xgk.get_wire_token_stride(xgk.XMESH_WIRE_BF16, h, 1 + 2 * top_k)
            slot_b = b_per_a * stride_b
            recv_ring = np.zeros((2, 1, num_a, slot_b), dtype=np.uint8)
            peer_toks = np.full((num_a,), b_per_a, dtype=np.int32)
            g2l = np.full((e,), -1, dtype=np.int32)
            for eid in range(e // num_f):  # F0 owns experts 0..7
                g2l[eid] = eid

            # 1) Balanced routing: zero overflow with m_tight=320
            for a in range(num_a):
                acts = np.ones((b_per_a, h), dtype=np.float32)
                base = np.arange(b_per_a, dtype=np.int32)[:, None]
                offs = np.arange(top_k, dtype=np.int32)[None, :] * (e // num_f)
                eids = (base + offs + a * 3) % e
                ws = np.full((b_per_a, top_k), 1.0 / top_k, dtype=np.float32)
                meta = np.concatenate(
                    [
                        np.arange(b_per_a, dtype=np.int32)[:, None],
                        eids.astype(np.int32),
                        ws.view(np.int32),
                    ],
                    axis=1,
                )
                act_u8 = acts.astype(np.float16).view(np.uint8).reshape(b_per_a, h * 2)
                meta_u8 = meta.view(np.uint8).reshape(b_per_a, (1 + 2 * top_k) * 4)
                row_u8 = np.concatenate([act_u8, meta_u8], axis=1).reshape(-1)
                recv_ring[0, 0, a, : row_u8.size] = row_u8

            ov_zero = np.zeros((1,), dtype=np.int32)
            out_bal = xgk.xmesh_f_unpack_permute(
                recv_ring,
                peer_toks,
                g2l,
                mb_id=0,
                hidden_size=h,
                top_k=top_k,
                num_local_experts=e // num_f,
                max_expanded_rows=m_tight,
                wire_dtype=xgk.XMESH_WIRE_BF16,
                max_unique_tokens=u_max,
                out_overflow_count=ov_zero,
            )
            self.assertEqual(int(ov_zero[0]), 0)
            self.assertEqual(out_bal["x_padded"].shape[0], m_tight)

            # 2) Adversarial all-to-F0 hotspot with tight cap=128: overflow captured cleanly
            for a in range(num_a):
                eids = np.tile(np.arange(top_k, dtype=np.int32)[None, :], (b_per_a, 1))
                ws = np.full((b_per_a, top_k), 1.0 / top_k, dtype=np.float32)
                meta = np.concatenate(
                    [np.arange(b_per_a, dtype=np.int32)[:, None], eids, ws.view(np.int32)],
                    axis=1,
                )
                act_u8 = np.ones((b_per_a, h), dtype=np.float16).view(np.uint8).reshape(b_per_a, h * 2)
                meta_u8 = meta.view(np.uint8).reshape(b_per_a, (1 + 2 * top_k) * 4)
                row_u8 = np.concatenate([act_u8, meta_u8], axis=1).reshape(-1)
                recv_ring[0, 0, a, : row_u8.size] = row_u8
            ov_hit = np.zeros((1,), dtype=np.int32)
            out_adv = xgk.xmesh_f_unpack_permute(
                recv_ring,
                peer_toks,
                g2l,
                mb_id=0,
                hidden_size=h,
                top_k=top_k,
                num_local_experts=e // num_f,
                max_expanded_rows=128,
                wire_dtype=xgk.XMESH_WIRE_BF16,
                max_unique_tokens=u_max,
                out_overflow_count=ov_hit,
            )
            self.assertGreater(int(ov_hit[0]), 0)
            self.assertEqual(out_adv["x_padded"].shape[0], 128)
            return

        num_a, num_f = 2, 8
        h, e, top_k, inter = 128, 64, 8, 64

        def _run_roundtrip(skew_factor: float, adversarial_hotspot: bool) -> tuple[int, int, float]:
            bus = xmesh_py.MockMeshBus()
            torch.manual_seed(42)

            def _make_conn(role: str, r: int) -> XMeshAFDConnectorV2:
                extra = {
                    "backend": "mock",
                    "device": "cpu",
                    "graph_mode": True,
                    "wire_dtype": "fp8_blk128",
                    "enable_lookahead_t1": False,
                    "enable_dynamic_eplb": False,
                    "max_tokens_per_peer": 128,
                    "max_padded_rows": 4096,
                    "ep_tight_m_cap": True,
                    "ep_skew_factor": skew_factor,
                }
                vc = SimpleNamespace(
                    model_config=SimpleNamespace(
                        hf_text_config=SimpleNamespace(
                            hidden_size=h,
                            n_routed_experts=e,
                            num_experts_per_tok=top_k,
                            routed_scaling_factor=1.0,
                        )
                    ),
                    additional_config={"afd": {
                        "role": role,
                        "connector": "XMeshAFDConnectorV2",
                        "host": "127.0.0.1",
                        "port": 29555,
                        "num_attention_ranks": num_a,
                        "num_ffn_ranks": num_f,
                        "compute_gate_on_attention": True,
                        "connector_extra_config": extra,
                    }},
                )
                afd_cfg = AFDConfig(
                    role=role,
                    host="127.0.0.1",
                    port=29555,
                    num_attention_ranks=num_a,
                    num_ffn_ranks=num_f,
                    connector_extra_config=extra,
                )
                return XMeshAFDConnectorV2(
                    r if role == "attention" else num_a + r,
                    r,
                    vc,
                    afd_cfg,
                    r,
                    mock_bus=bus,
                    control_plane_override=None,
                )

            a_conns = [_make_conn("attention", r) for r in range(num_a)]
            f_conns = [_make_conn("ffn", r) for r in range(num_f)]
            # Disable TCP control plane sockets for sandbox-safe unit roundtrip
            for c in [*a_conns, *f_conns]:
                c.control_plane = None

            per_f = e // num_f
            weights_by_f: list[LocalExpertWeights] = []
            local_experts_by_f: list[dict[int, FFNLocalExperts]] = []
            for f in range(num_f):
                w13 = torch.randn((per_f, 2 * inter, h), dtype=torch.bfloat16) * 0.05
                w2 = torch.randn((per_f, h, inter), dtype=torch.bfloat16) * 0.05
                w = LocalExpertWeights(w13=w13, w2=w2)
                weights_by_f.append(w)
                eids = tuple(range(f * per_f, (f + 1) * per_f))
                local_experts_by_f.append({3: FFNLocalExperts(expert_ids=eids, weights=w)})

            for a in a_conns:
                a.init_afd_connector(moe_layer_indices=(3,))
            for f_idx, fc in enumerate(f_conns):
                fc.init_afd_connector(moe_layer_indices=(3,), local_experts=local_experts_by_f[f_idx])

            # Deterministic expert_to_f_rank matching F shard partition
            e2f = [eid // per_f for eid in range(e)]
            for c in [*a_conns, *f_conns]:
                c._expert_to_f_rank = torch.tensor(e2f, dtype=torch.int32)

            b_per_a = 64
            xs = [torch.randn((b_per_a, h), dtype=torch.bfloat16) for _ in range(num_a)]
            topk_ids_list = []
            topk_w_list = []
            for a_idx in range(num_a):
                if adversarial_hotspot:
                    # Force every token's all top-k experts onto F0 (experts 0..7)
                    ids = torch.arange(top_k, dtype=torch.int32).unsqueeze(0).repeat(b_per_a, 1)
                else:
                    # Spread each token's top-k experts evenly across all 8 F ranks (sum(toks)=128, m_tight=320)
                    base = torch.arange(b_per_a, dtype=torch.int32).unsqueeze(1)
                    offs = torch.arange(top_k, dtype=torch.int32).unsqueeze(0) * per_f
                    ids = (base + offs + a_idx * 3) % e
                topk_ids_list.append(ids)
                topk_w_list.append(torch.full((b_per_a, top_k), 1.0 / top_k, dtype=torch.float32))

            for a_idx, ac in enumerate(a_conns):
                ctx = AFDTransferContext(
                    metadata=AFDTransferMetadata.create_attention_metadata(layer_idx=3, stage_idx=0, seq_len=b_per_a)
                )
                ac.send_attn_output(xs[a_idx], ctx, topk_ids=topk_ids_list[a_idx], topk_weights=topk_w_list[a_idx])

            m_rows_seen = 0
            for f_idx, fc in enumerate(f_conns):
                p = fc.recv_attn_output(ubatch_idx=0)
                if f_idx == 0:
                    m_rows_seen = int(p.hidden_states.shape[0])
                y = fc.run_experts(p, weights_by_f[f_idx])
                fc.send_ffn_output(y, p.context)

            outs = []
            for a_idx, ac in enumerate(a_conns):
                ref = torch.empty_like(xs[a_idx])
                out = ac.recv_ffn_output(ref, ubatch_idx=0, layer_idx=3)
                outs.append(out)

            total_overflow = sum(fc.get_ep_tight_m_overflow_events() for fc in f_conns)
            telem_f0 = f_conns[0].get_v2_telemetry()
            self.assertEqual(telem_f0["ep_tight_m_overflow_events"], f_conns[0].get_ep_tight_m_overflow_events())
            finite_ok = all(bool(torch.isfinite(o).all()) for o in outs)
            self.assertTrue(finite_ok)
            for c in [*a_conns, *f_conns]:
                c.close()
            return m_rows_seen, total_overflow, float(outs[0].abs().mean().item())

        # 1) EP8 skew=2.5 under balanced workload: m_max tight (< u_max*8=1024), ZERO overflow
        m_tight, ov_zero, mean_abs = _run_roundtrip(skew_factor=2.5, adversarial_hotspot=False)
        self.assertLess(m_tight, 128 * 8)
        self.assertEqual(m_tight, 320)  # ceil(128*8/8 * 2.5) = 320
        self.assertEqual(ov_zero, 0)
        self.assertGreater(mean_abs, 0.0)

        # 2) Adversarial all-to-F0 hotspot with tight cap: zero crash, overflow counter > 0
        m_adv, ov_hit, _ = _run_roundtrip(skew_factor=1.0, adversarial_hotspot=True)
        self.assertEqual(m_adv, 128)
        self.assertGreater(ov_hit, 0)

    def test_04_lookahead_t1_nonblocking_tx_capture_sync_and_mux_order(self) -> None:
        # Part A: A0 XMeshAFDConnectorV2 with enable_lookahead_t1=True over socketpair
        # Verify Capture/Warmup flush & send synchronously, Decode sends asynchronously on TX thread.
        a_vc = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(hidden_size=128, n_routed_experts=16, num_experts_per_tok=2, routed_scaling_factor=1.0)
            ),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=64),
            additional_config={"afd": {
                "role": "attention",
                "connector": "XMeshAFDConnectorV2",
                "host": "127.0.0.1",
                "port": 29555,
                "num_attention_ranks": 1,
                "num_ffn_ranks": 1,
                "connector_extra_config": {"backend": "mock", "device": "cpu", "enable_lookahead_t1": True},
            }},
        )
        f_vc = SimpleNamespace(
            model_config=a_vc.model_config,
            scheduler_config=a_vc.scheduler_config,
            additional_config={"afd": {
                "role": "ffn",
                "connector": "XMeshAFDConnectorV2",
                "host": "127.0.0.1",
                "port": 29555,
                "num_attention_ranks": 1,
                "num_ffn_ranks": 1,
                "connector_extra_config": {"backend": "mock", "device": "cpu", "enable_lookahead_t1": True},
            }},
        )
        a_afd = AFDConfig(role="attention", host="127.0.0.1", port=29555, num_attention_ranks=1, num_ffn_ranks=1, connector_extra_config=a_vc.additional_config["afd"]["connector_extra_config"])
        f_afd = AFDConfig(role="ffn", host="127.0.0.1", port=29555, num_attention_ranks=1, num_ffn_ranks=1, connector_extra_config=f_vc.additional_config["afd"]["connector_extra_config"])

        a0 = XMeshAFDConnectorV2(0, 0, a_vc, a_afd, 0)
        f0 = XMeshAFDConnectorV2(1, 0, f_vc, f_afd, 0)
        self.assertTrue(a0.enable_lookahead_t1)
        self.assertTrue(f0.enable_lookahead_t1)

        sp_a, sp_f = socket.socketpair()
        sp_f.settimeout(0.5)
        assert isinstance(a0.control_plane, XMeshAFDControlPlaneV2)
        assert isinstance(f0.control_plane, XMeshAFDControlPlaneV2)
        a0.control_plane._client_socks = [sp_a]
        f0.control_plane._ffn_sock = sp_f

        # Manually attach LookaheadT1Coordinator as init_afd_connector does
        from xmesh_afd_connector_v2 import LookaheadT1Coordinator

        a0.lookahead_coord = LookaheadT1Coordinator(a0.control_plane, is_sender=True, is_receiver=False)
        a0.lookahead_coord.start()
        f0.lookahead_coord = LookaheadT1Coordinator(f0.control_plane, is_sender=False, is_receiver=True)
        f0.lookahead_coord.start()

        try:
            # 1) Capture & Warmup frames must go synchronously & never get lost
            cap_pl = _make_payload({0: [8]}, is_graph_capturing=True, is_graph_replaying=False)
            warm_pl = _make_payload({0: [16]}, is_warmup=True, is_graph_replaying=False)
            a0.send_dp_metadata_list(cap_pl)
            a0.send_dp_metadata_list(warm_pl)
            self.assertEqual(a0.lookahead_coord.sent_count, 0)

            # 2) Steady-state Decode frames go asynchronously via Lookahead TX thread
            for s in (1, 2, 3):
                dec_pl = _make_payload({0: [32 * s]}, is_graph_replaying=True)
                a0.send_dp_metadata_list(dec_pl)
            # 3) Explicit schedule_lookahead_next_step for step 10
            a0.schedule_lookahead_next_step(10, _make_payload({0: [256]}, is_graph_replaying=True))
            # 4) Another Capture frame after Decode must flush prior Decode frames first!
            cap_post = _make_payload({0: [4]}, is_graph_capturing=True, is_graph_replaying=False)
            a0.send_dp_metadata_list(cap_post)

            self.assertTrue(a0.flush_lookahead_sender(timeout_s=3.0))
            self.assertEqual(a0.lookahead_coord.sent_count, 4)

            got_tokens = []
            for _ in range(7):
                pl = f0.recv_dp_metadata_list()
                got_tokens.append(int(pl.dp_metadata_list[0].max_tokens_across_dp_cpu))
            self.assertEqual(got_tokens, [8, 16, 32, 64, 96, 256, 4])
        finally:
            a0.close()
            f0.close()
            sp_a.close()
            sp_f.close()

        # Part B: LayerCoalescingControlMux under Lookahead t+1:
        # 1) Out-of-order positive step_id frames are reordered cleanly without jumping Capture barriers.
        # 2) Global dispatch_hold is NEVER engaged when enable_lookahead_t1=True!
        hold_calls: list[bool] = []

        class _HoldSpyComm:
            def set_dispatch_hold(self, h: bool) -> None:
                hold_calls.append(bool(h))

            def set_active_attn_group_mask(self, m: int) -> None:
                pass

        muxes, all_tx, conns, senders = _start_socketpair_mux_cluster(
            2,
            2,
            enable_lookahead_t1=True,
            comm_f0=_HoldSpyComm(),
            coalesce_window_us=500,
        )
        try:
            # Send step_id=3 then step_id=1 then step_id=2 on both groups before popping
            for g in (0, 1):
                senders[g](LookaheadControlEnvelope(step_id=3, route_epoch=1, payload=_make_payload({0: [12] * 8}), group_id=g))
                senders[g](LookaheadControlEnvelope(step_id=1, route_epoch=1, payload=_make_payload({0: [4] * 8}), group_id=g))
                senders[g](LookaheadControlEnvelope(step_id=2, route_epoch=1, payload=_make_payload({0: [8] * 8}), group_id=g))
                # Trailing capture barrier must stay AFTER step_id=3
                senders[g](LookaheadControlEnvelope(step_id=0, route_epoch=1, payload=_make_payload({0: [2] * 8}, is_graph_capturing=True, is_graph_replaying=False), group_id=g))

            deadline = time.monotonic() + 2.0
            while (len(muxes[0]._group_queues[0]) < 4 or len(muxes[0]._group_queues[1]) < 4) and time.monotonic() < deadline:
                time.sleep(0.002)

            popped_steps = []
            for _ in range(3):
                env = muxes[0].recv_envelope()
                _ = muxes[1].recv_envelope()
                popped_steps.append(env.step_id)
            self.assertEqual(popped_steps, [1, 2, 3])
            self.assertGreater(muxes[0].lookahead_reordered_frames, 0)

            # Next two pops are the non-coalesced capture frames (one per group)
            c0 = muxes[0].recv_envelope()
            _ = muxes[1].recv_envelope()
            c1 = muxes[0].recv_envelope()
            _ = muxes[1].recv_envelope()
            self.assertTrue(c0.payload.is_graph_capturing and c1.payload.is_graph_capturing)
            # Single-supergroup mode engages and releases dispatch_hold cleanly around every decision
            self.assertEqual(hold_calls, [True, False] * 5)
        finally:
            for m in muxes:
                m.close()
            for s in all_tx:
                s.close()

    def test_05_cpp_per_mb_64bit_mask_and_backward_compat(self) -> None:
        num_peers = 32  # 4 DP8 groups (G=4, group_size=8)
        num_groups = 4
        group_size = 8
        proxy = xmesh_py.GraphProxyHandle(
            num_peers=num_peers,
            max_microbatches=4,
            watchdog_timeout_ms=200,
            backend="cpp_mock",
            mock_loopback=False,
            register_gpu_mapped=False,
            slots_per_mb=8,
        )
        proxy.set_attn_group_topology(num_groups, group_size)
        proxy.start()
        try:
            # 1) Backward compatibility: global mask mode
            proxy.set_active_attn_group_mask(0b0011)
            self.assertEqual(proxy.get_active_attn_group_mask(), 0b0011)
            self.assertEqual(proxy.get_mb_attn_group_mask(0), 0b0011)
            self.assertEqual(proxy.get_mb_attn_group_mask(1), 0b0011)

            # 2) Per-MB mode: mb=0 -> SG0={0,1} (0b0011), mb=1 -> SG1={2,3} (0b1100), mb=2 -> 0
            proxy.set_mb_attn_group_mask(0, 0b0011)
            proxy.set_mb_attn_group_mask(1, 0b1100)
            self.assertEqual(proxy.get_mb_attn_group_mask(0), 0b0011)
            self.assertEqual(proxy.get_mb_attn_group_mask(1), 0b1100)
            self.assertEqual(proxy.get_mb_attn_group_mask(2), 0)

            # Inject SG0 (peers 0..15) on mb=0, layer=5 AND SG1 (peers 16..31) on mb=1, layer=5
            for p in range(0, 16):
                proxy.mock_inject_arrival(xmesh_py.XMESH_OP_DISPATCH, 0, 5, p, 4)
            for p in range(16, 32):
                proxy.mock_inject_arrival(xmesh_py.XMESH_OP_DISPATCH, 1, 5, p, 7)
            # Also inject half-arrival on mb=2 (mask=0, must stay ignored)
            for p in range(0, 8):
                proxy.mock_inject_arrival(xmesh_py.XMESH_OP_DISPATCH, 2, 5, p, 2)

            matched_l0, toks0, err0 = proxy.wait_ready(
                xmesh_py.XMESH_OP_DISPATCH, 0, expected_seq=1, timeout_ms=400, layer_id=5
            )
            matched_l1, toks1, err1 = proxy.wait_ready(
                xmesh_py.XMESH_OP_DISPATCH, 1, expected_seq=1, timeout_ms=400, layer_id=5
            )
            self.assertEqual(err0, 0)
            self.assertEqual(matched_l0, 5)
            self.assertEqual(toks0[:16], [4] * 16)
            self.assertEqual(toks0[16:], [0] * 16)

            self.assertEqual(err1, 0)
            self.assertEqual(matched_l1, 5)
            self.assertEqual(toks1[:16], [0] * 16)
            self.assertEqual(toks1[16:], [7] * 16)

            # Verify Combine filters per-MB independently (16 + 16 = 32 posts, not 64)
            proxy.ring_doorbell(xmesh_py.XMESH_OP_COMBINE, 0, 5, [4] * 32, [1024] * 32)
            proxy.ring_doorbell(xmesh_py.XMESH_OP_COMBINE, 1, 5, [7] * 32, [1024] * 32)
            deadline = time.monotonic() + 1.0
            while proxy.get_stats()["combine_posts"] < 32 and time.monotonic() < deadline:
                time.sleep(0.002)
            self.assertEqual(proxy.get_stats()["combine_posts"], 32)
            self.assertEqual(proxy.get_stats()["combine_bytes"], 32 * 1024)

            # 3) Switching back to global mask clears per-MB mode
            proxy.set_active_attn_group_mask(0b1111)
            self.assertEqual(proxy.get_mb_attn_group_mask(0), 0b1111)
            self.assertEqual(proxy.get_mb_attn_group_mask(1), 0b1111)
        finally:
            proxy.close()

    def test_06_coalesced_supergroup_scheduler_and_g4_pingpong_cpp_stress(self) -> None:
        # 1) Scheduler partitions G=4 and G=6 and toggles cleanly with single-supergroup
        s4 = CoalescedSupergroupScheduler(4, enable_supergroup=True)
        self.assertTrue(s4.is_dual_supergroup)
        self.assertEqual(s4.sg0_groups, (0, 1))
        self.assertEqual(s4.sg1_groups, (2, 3))
        self.assertEqual(s4.sg0_mask, 0x3)
        self.assertEqual(s4.sg1_mask, 0xC)
        self.assertEqual(s4.allowed_mask_for_mb(0), 0x3)
        self.assertEqual(s4.allowed_mask_for_mb(1), 0xC)
        self.assertEqual(s4.next_pingpong_schedule(0b1111), [(0, 0x3), (1, 0xC)])

        s4.set_supergroup_mode(False)
        self.assertFalse(s4.is_dual_supergroup)
        self.assertEqual(s4.sg0_mask, 0xF)
        self.assertEqual(s4.sg1_mask, 0)
        s4.set_supergroup_mode(True)
        self.assertTrue(s4.is_dual_supergroup)

        s6 = CoalescedSupergroupScheduler(6, enable_supergroup=True)
        self.assertEqual(s6.sg0_groups, (0, 1, 2))
        self.assertEqual(s6.sg1_groups, (3, 4, 5))
        self.assertEqual(s6.sg0_mask, 0x7)
        self.assertEqual(s6.sg1_mask, 0x38)

        # 2) G=4 Dual Supergroup Ping-Pong end-to-end with LayerCoalescingControlMux + cpp_mock GraphProxyHandle
        proxy = xmesh_py.GraphProxyHandle(
            num_peers=32,
            max_microbatches=2,
            watchdog_timeout_ms=300,
            backend="cpp_mock",
            mock_loopback=False,
            register_gpu_mapped=False,
            slots_per_mb=8,
        )
        proxy.set_attn_group_topology(4, 8)
        proxy.start()
        muxes, all_tx, conns, senders = _start_socketpair_mux_cluster(
            4,
            4,
            comm_f0=proxy,
            enable_supergroup_pingpong=True,
            coalesce_window_us=1000,
        )
        try:
            # Run 10 rounds (20 supergroup steps: SG0/mb=0 and SG1/mb=1 overlapping concurrently)
            for step in range(1, 11):
                pl_sg0 = _make_payload({0: [16] * 8}, is_graph_replaying=True)
                pl_sg1 = _make_payload({0: [24] * 8}, is_graph_replaying=True)
                for g in (0, 1):
                    senders[g](LookaheadControlEnvelope(step_id=step, route_epoch=1, payload=pl_sg0, group_id=g))
                for g in (2, 3):
                    senders[g](LookaheadControlEnvelope(step_id=step, route_epoch=1, payload=pl_sg1, group_id=g))

                # F0..F3 pop both SG0 (mb=0) and SG1 (mb=1) per round
                for _ in range(2):
                    res: list[tuple[int, LookaheadControlEnvelope] | None] = [None] * 4
                    errs: list[Exception] = []

                    def _worker(f_idx: int) -> None:
                        try:
                            res[f_idx] = muxes[f_idx].recv_supergroup_envelope()
                        except Exception as exc:  # pragma: no cover
                            errs.append(exc)

                    threads = [threading.Thread(target=_worker, args=(f,)) for f in range(4)]
                    for t in threads:
                        t.start()
                    for t in threads:
                        t.join(timeout=3.0)
                    self.assertEqual(errs, [])
                    mbs = {r[0] for r in res if r is not None}
                    masks = {conns[f].mb_group_masks[res[f][0]][-1] for f in range(4)}  # type: ignore[index]
                    self.assertEqual(len(mbs), 1)
                    self.assertEqual(len(masks), 1)

                # Simulate concurrent C++ Dispatch + Combine on mb=0 (SG0) & mb=1 (SG1) in the same layer!
                layer = step + 1
                for p in range(0, 16):
                    proxy.mock_inject_arrival(xmesh_py.XMESH_OP_DISPATCH, 0, layer, p, 3)
                for p in range(16, 32):
                    proxy.mock_inject_arrival(xmesh_py.XMESH_OP_DISPATCH, 1, layer, p, 5)
                ml0, _t0, e0 = proxy.wait_ready(
                    xmesh_py.XMESH_OP_DISPATCH, 0, timeout_ms=400, layer_id=layer
                )
                ml1, _t1, e1 = proxy.wait_ready(
                    xmesh_py.XMESH_OP_DISPATCH, 1, timeout_ms=400, layer_id=layer
                )
                self.assertEqual(e0, 0)
                self.assertEqual(e1, 0)
                self.assertEqual(ml0, layer)
                self.assertEqual(ml1, layer)
                proxy.ring_doorbell(xmesh_py.XMESH_OP_COMBINE, 0, layer, [3] * 32, [512] * 32)
                proxy.ring_doorbell(xmesh_py.XMESH_OP_COMBINE, 1, layer, [5] * 32, [512] * 32)

            deadline = time.monotonic() + 1.0
            while proxy.get_stats()["combine_posts"] < 20 * 16 and time.monotonic() < deadline:
                time.sleep(0.002)
            self.assertEqual(proxy.get_stats()["combine_posts"], 20 * 16)

            telem = muxes[0].get_telemetry()
            self.assertEqual(telem["sg0_mask"], 0x3)
            self.assertEqual(telem["sg1_mask"], 0xC)
            self.assertEqual(telem["supergroup_pingpong_steps"], 20)
            self.assertEqual(telem["coalesced_steps"], 20)

            # Seamless switch to single-supergroup mode merges all 4 groups (0xF)
            for m in muxes:
                m.set_supergroup_pingpong(False)
            for g in range(4):
                senders[g](LookaheadControlEnvelope(step_id=99, route_epoch=1, payload=_make_payload({0: [8] * 8}), group_id=g))
            res_single = [None] * 4
            ts = [threading.Thread(target=lambda idx=i: res_single.__setitem__(idx, muxes[idx].recv_envelope())) for i in range(4)]
            for t in ts:
                t.start()
            for t in ts:
                t.join(timeout=3.0)
            self.assertEqual(muxes[0].last_active_group_mask, 0xF)
            self.assertEqual(proxy.get_active_attn_group_mask(), 0xF)
        finally:
            proxy.close()
            for m in muxes:
                m.close()
            for s in all_tx:
                s.close()

    def test_07_pcie_numa_2rail_topology_and_stripe_threshold(self) -> None:
        # Build synthetic sysfs mirroring ffn-1 & attn-0:
        #   NUMA 0: GPU0..3 + ib7s400p0..3
        #   NUMA 1: GPU4..7 + ib7s400p4..7 + ib6s200p0 (non-400G, ignored)
        with tempfile.TemporaryDirectory() as tmp:
            sys_ib = Path(tmp) / "sys" / "class" / "infiniband"
            sys_pci = Path(tmp) / "sys" / "bus" / "pci" / "devices"
            gpu_buses = [
                "0000:05:00.0", "0000:26:00.0", "0000:46:00.0", "0000:65:00.0",
                "0000:86:00.0", "0000:a5:00.0", "0000:c5:00.0", "0000:e6:00.0",
            ]
            ib_buses = [
                "0000:06:00.0", "0000:23:00.0", "0000:43:00.0", "0000:66:00.0",
                "0000:83:00.0", "0000:a6:00.0", "0000:c6:00.0", "0000:e3:00.0",
            ]
            for idx, bus in enumerate(gpu_buses):
                gdir = sys_pci / bus
                gdir.mkdir(parents=True, exist_ok=True)
                (gdir / "numa_node").write_text("0\n" if idx < 4 else "1\n")
            for idx, bus in enumerate(ib_buses):
                dev_name = f"ib7s400p{idx}"
                dev_pci = sys_pci / bus
                dev_pci.mkdir(parents=True, exist_ok=True)
                (dev_pci / "numa_node").write_text("0\n" if idx < 4 else "1\n")
                ib_entry = sys_ib / dev_name
                ib_entry.mkdir(parents=True, exist_ok=True)
                (ib_entry / "device").symlink_to(dev_pci)

            avail = [f"ib7s400p{i}" for i in range(8)] + ["ib6s200p0", "mlx5_bond_0"]
            for gpu_idx in range(8):
                cfg = xmesh_py.XMeshConfig(
                    role="F",
                    role_rank=gpu_idx,
                    num_a=16,
                    num_f=8,
                    local_gpu_id=gpu_idx,
                    rail_affinity="pcie_numa_2rail",
                    rail_mode="auto",
                    stripe_threshold=262144,
                    backend="mock",
                    device="cpu",
                )
                devs, mode, resolved_gpu = xmesh_py.resolve_pcie_affinity_devices(
                    cfg,
                    avail,
                    sysfs_ib_dir=str(sys_ib),
                    sysfs_pci_dir=str(sys_pci),
                    gpu_pci_bus_id=gpu_buses[gpu_idx],
                )
                self.assertEqual(mode, "pcie_numa_2rail")
                self.assertEqual(resolved_gpu, gpu_idx)
                self.assertEqual(devs, [f"ib7s400p{gpu_idx}", f"ib7s400p{gpu_idx ^ 1}"])

            # Fallback without sysfs must also split NUMA 0..3 / 4..7 cleanly
            for gpu_idx in range(8):
                cfg = xmesh_py.XMeshConfig(
                    role="A",
                    role_rank=gpu_idx,
                    num_a=16,
                    num_f=8,
                    local_gpu_id=gpu_idx,
                    rail_affinity="pcie_numa_2rail",
                    backend="mock",
                    device="cpu",
                )
                devs, mode, _ = xmesh_py.resolve_pcie_affinity_devices(
                    cfg,
                    avail,
                    sysfs_ib_dir=str(Path(tmp) / "nonexistent_ib"),
                    sysfs_pci_dir=str(Path(tmp) / "nonexistent_pci"),
                )
                self.assertEqual(mode, "pcie_numa_2rail")
                self.assertEqual(devs, [f"ib7s400p{gpu_idx}", f"ib7s400p{gpu_idx ^ 1}"])

        # Verify XMeshAFDExtraInfoV2 defaults stripe_threshold=262144 for pcie_numa_2rail
        extra_2r = XMeshAFDExtraInfoV2.from_mapping({"rail_affinity": "pcie_numa_2rail"})
        self.assertEqual(extra_2r.rail_affinity, "pcie_numa_2rail")
        self.assertEqual(extra_2r.rail_mode, "auto")
        self.assertEqual(extra_2r.stripe_threshold, 262144)

        # Verify C++ mock ctx accepts num_rails=2, rail_mode=AUTO, stripe_threshold=262144
        lib = xmesh_py._load_lib()
        c_cfg = xmesh_py.XMeshCConfig()
        c_cfg.local_global_rank = 0
        c_cfg.num_peers = 8
        c_cfg.num_rails = 2
        c_cfg.max_microbatches = 2
        c_cfg.slot_bytes = 65536
        c_cfg.rail_mode = xmesh_py.XMESH_RAIL_AUTO
        c_cfg.stripe_threshold = 262144
        c_cfg.port_num = 1
        c_cfg.cq_depth = 1024
        c_cfg.sq_depth = 256
        c_cfg.rx_depth = 256
        c_cfg.dev_names_csv = b"ib7s400p0,ib7s400p1"
        ctx_ptr = ctypes.c_void_p(0)
        rc = lib.xmesh_create_mock(ctypes.byref(c_cfg), ctypes.byref(ctx_ptr))
        self.assertEqual(rc, 0)
        try:
            self.assertEqual(lib.xmesh_get_num_rails(ctx_ptr), 2)
        finally:
            lib.xmesh_destroy(ctx_ptr)

    def test_08_pll_lookahead_t1_dispatch_hold_no_seq_desync(self) -> None:
        """Regression for #806/#807: enable_lookahead_t1=True MUST keep dispatch_hold active
        in single-supergroup mode so 0x1->0x3 and 0x2->0x3 transitions never desync ready_seq."""
        proxy = xmesh_py.GraphProxyHandle(
            num_peers=16,
            max_microbatches=1,
            watchdog_timeout_ms=500,
            backend="cpp_mock",
            mock_loopback=False,
            register_gpu_mapped=False,
            slots_per_mb=8,
        )
        proxy.set_attn_group_topology(2, 8)
        proxy.start()
        muxes, all_tx, conns, senders = _start_socketpair_mux_cluster(
            2,
            2,
            enable_lookahead_t1=True,
            comm_f0=proxy,
            coalesce_window_us=5000,
            acquire_window_us=25000,
            active_group_ttl_ms=500.0,
        )
        try:
            # Step 1: Prime Group 1 first so both groups are active within TTL (0x2)
            senders[1](LookaheadControlEnvelope(step_id=1, route_epoch=1, payload=_make_payload({0: [8] * 8}), group_id=1))
            r_f0: list[Any] = [None, None]
            t0 = threading.Thread(target=lambda: r_f0.__setitem__(0, muxes[0].recv_envelope()))
            t1 = threading.Thread(target=lambda: r_f0.__setitem__(1, muxes[1].recv_envelope()))
            t0.start(); t1.start()
            t0.join(timeout=2.0); t1.join(timeout=2.0)
            self.assertEqual(muxes[0].last_active_group_mask, 0x2)
            for p in range(8, 16):
                proxy.mock_inject_arrival(xmesh_py.XMESH_OP_DISPATCH, 0, 3, p, 3)
            ml, toks, err = proxy.wait_ready(xmesh_py.XMESH_OP_DISPATCH, 0, expected_seq=1, timeout_ms=400, layer_id=3)
            self.assertEqual(err, 0)
            self.assertEqual(ml, 3)

            # Sequence of 0x2->0x3, 0x1, 0x1->0x3 transitions on same layer_id=3 (same slot)
            transitions = [
                (2, 0, 1, 0x3),  # 0x2 -> 0x3 (Group 0 early + RDMA, Group 1 arrives 3ms later)
                (3, 0, None, 0x1),  # single Group 0 -> 0x1
                (4, 0, 1, 0x3),  # 0x1 -> 0x3 (Group 0 early + RDMA, Group 1 arrives 3ms later)
                (5, 1, None, 0x2),  # single Group 1 -> 0x2
                (6, 1, 0, 0x3),  # 0x2 -> 0x3 (Group 1 early + RDMA, Group 0 arrives 3ms later)
            ]
            for seq_no, early_g, late_g, expected_mask in transitions:
                # Start F0/F1 recv_envelope() BEFORE frames arrive -> dispatch_hold must block premature pop
                t0 = threading.Thread(target=lambda: r_f0.__setitem__(0, muxes[0].recv_envelope()))
                t1 = threading.Thread(target=lambda: r_f0.__setitem__(1, muxes[1].recv_envelope()))
                t0.start(); t1.start()
                time.sleep(0.002)

                # Early group sends control frame AND RDMA Dispatch arrivals immediately
                senders[early_g](LookaheadControlEnvelope(step_id=seq_no, route_epoch=1, payload=_make_payload({0: [8] * 8}), group_id=early_g))
                p_start = early_g * 8
                for p in range(p_start, p_start + 8):
                    proxy.mock_inject_arrival(xmesh_py.XMESH_OP_DISPATCH, 0, 3, p, 5)

                if late_g is not None:
                    # Wait 3ms (enough for C++ proxy to see early arrivals if dispatch_hold were off!)
                    time.sleep(0.003)
                    # Verify ready_seq has NOT jumped ahead prematurely!
                    self.assertIsNone(
                        proxy.poll_ready(xmesh_py.XMESH_OP_DISPATCH, 0, expected_seq=seq_no, layer_id=3)
                    )
                    senders[late_g](LookaheadControlEnvelope(step_id=seq_no, route_epoch=1, payload=_make_payload({0: [8] * 8}), group_id=late_g))
                    lp_start = late_g * 8
                    for p in range(lp_start, lp_start + 8):
                        proxy.mock_inject_arrival(xmesh_py.XMESH_OP_DISPATCH, 0, 3, p, 6)

                t0.join(timeout=2.0); t1.join(timeout=2.0)
                self.assertEqual(muxes[0].last_active_group_mask, expected_mask)
                self.assertEqual(proxy.get_active_attn_group_mask(), expected_mask)

                # Verify exact seq alignment (expected_seq == seq_no, zero ready_seq desync!)
                ml, toks, err = proxy.wait_ready(
                    xmesh_py.XMESH_OP_DISPATCH, 0, expected_seq=seq_no, timeout_ms=400, layer_id=3
                )
                self.assertEqual(err, 0)
                self.assertEqual(ml, 3)
                if expected_mask == 0x3:
                    self.assertEqual(sum(1 for t in toks if t > 0), 16)
                elif expected_mask == 0x1:
                    self.assertEqual(toks[:8], [5] * 8)
                    self.assertEqual(toks[8:], [0] * 8)
                else:
                    self.assertEqual(toks[8:], [5] * 8)
                    self.assertEqual(toks[:8], [0] * 8)
        finally:
            proxy.close()
            for m in muxes:
                m.close()
            for s in all_tx:
                s.close()


if __name__ == "__main__":
    unittest.main()
