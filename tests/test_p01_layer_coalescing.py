#!/usr/bin/env python3
"""Unit tests for Round 10 P0-1: Layer-Level Multi-Group Coalescing.

Covers:
  1. C++ xmesh_ibverbs 64-bit active_attn_group_mask API, backward-compatible
     xmesh_set_active_attn_group, 16-peer Dispatch atomic pop (mask=0b01/0b10/0b11
     and mask=0 idle skip without false partial/timeout), and Combine parallel
     filtered send (zero redundant packets for unset groups).
  2. xmesh_py.MockMeshBus & XMeshCommunicator set/get_active_attn_group_mask
     for 16-peer Dispatch & Combine (0b01 / 0b10 / 0b11) and 32-peer sparse
     masks (0b101).
  3. LayerCoalescingControlMux multi-rank (F0 + F1..F7) arbitration:
     - Steady-state dual-group 0b11 coalescing (0 us wait when both ready,
       micro-window wait when second group arrives within coalesce_window_us).
     - Single-group active zero-HOL skip (idle/expired TTL group never blocks).
     - Strict safety gate: is_graph_capturing / is_warmup / is_profile frames are
       NEVER coalesced and immediately dispatch exclusively with mask (1 << g).
     - Incompatible frame isolation (different stage_ids / is_graph_replaying).
     - 16B F0->F1..F7 broadcast (arb_seq, chosen_mask) sync across all F ranks.
     - AFDControlPayload merging & CUDAGraph key alignment + telemetry checks.
"""

from __future__ import annotations

import collections
import ctypes
import py_compile
import socket
import sys
import threading
import time
import unittest
from pathlib import Path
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
for _p in (BRIDGE_V2_DIR, XMESH_V2_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import xmesh_py  # noqa: E402
from xmesh_afd_connector import (  # noqa: E402
    AFDConfig,
    AFDControlPayload,
    AFDDPMetadata,
)
from xmesh_afd_connector_v2 import (  # noqa: E402
    LookaheadControlEnvelope,
    XMeshAFDControlPlaneV2,
)
from layer_coalescing_mux import (  # noqa: E402
    LayerCoalescingControlMux,
    merge_afd_control_payloads,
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
    def __init__(self, role: str, role_rank: int, num_a: int = 16, num_f: int = 8) -> None:
        self.afd_config = AFDConfig(role=role, num_attention_ranks=num_a, num_ffn_ranks=num_f)
        self.role_rank = role_rank
        self.group_local_rank = 0 if (role == "attention" and role_rank % 8 == 0) else role_rank
        self.ffn_size = num_f
        self.active_group_masks: list[int] = []
        self.active_groups: list[int] = []

    def set_active_attn_group(self, g: int) -> None:
        self.active_groups.append(int(g))

    def set_active_attn_group_mask(self, mask: int) -> None:
        self.active_group_masks.append(int(mask))


def _start_socketpair_mux_cluster(
    num_g: int,
    num_f: int,
    **mux_kwargs: Any,
) -> tuple[list[LayerCoalescingControlMux], list[socket.socket], list[_FakeMuxConn]]:
    """Wire a full F0..F{num_f-1} mux cluster over socketpairs (works in any sandbox)."""
    muxes: list[LayerCoalescingControlMux] = []
    conns: list[_FakeMuxConn] = []
    group_tx_socks: list[list[socket.socket]] = [[] for _ in range(num_g)]

    for f in range(num_f):
        c = _FakeMuxConn("ffn", f, num_a=num_g * 8, num_f=num_f)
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
        for g in range(num_g):
            tx, rx = socket.socketpair()
            rx.setblocking(False)
            group_tx_socks[g].append(tx)
            m._group_socks.append(rx)
        muxes.append(m)

    # Wire intra-node F0 -> F1..F{num_f-1} 16B arbitration channel
    for f in range(1, num_f):
        f0_tx, fn_rx = socket.socketpair()
        fn_rx.settimeout(1.0)
        muxes[0]._arb_follower_socks.append(f0_tx)
        muxes[f]._arb_client_sock = fn_rx

    for f, m in enumerate(muxes):
        t = threading.Thread(
            target=m._rx_selector_loop,
            name=f"test-mux-rx-f{f}",
            daemon=True,
        )
        m._rx_thread = t
        t.start()

    # Create lightweight sender helpers (using one socketpair broadcast per group)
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
    return muxes, all_tx, conns, group_senders  # type: ignore[return-value]


class TestP01LayerCoalescing(unittest.TestCase):
    def test_01_compile_python_files(self) -> None:
        for rel in (
            "xmesh/xmesh_py.py",
            "bridge/layer_coalescing_mux.py",
            "tests/test_p01_layer_coalescing.py",
        ):
            py_compile.compile(str(E2E_ROOT / rel), doraise=True)

    def test_02_cpp_mock_16peer_mask_dispatch_and_combine(self) -> None:
        num_peers = 16
        num_groups = 2
        group_size = 8
        proxy = xmesh_py.GraphProxyHandle(
            num_peers=num_peers,
            max_microbatches=2,
            watchdog_timeout_ms=150,
            backend="cpp_mock",
            mock_loopback=False,
            register_gpu_mapped=False,
            slots_per_mb=8,
        )
        self.assertEqual(proxy.backend, "cpp_mock")
        proxy.set_attn_group_topology(num_groups, group_size)

        try:
            proxy.start()

            # 1) Backward-compatible set_active_attn_group -> mask mapping
            rc = proxy._lib.xmesh_set_active_attn_group(proxy._ctx, 1)
            self.assertEqual(rc, 0)
            self.assertEqual(proxy.get_active_attn_group_mask(), 0b10)
            rc = proxy._lib.xmesh_set_active_attn_group(proxy._ctx, 0)
            self.assertEqual(rc, 0)
            self.assertEqual(proxy.get_active_attn_group_mask(), 0b01)

            # 2) mask == 0 (unactivated): inject partial peers, verify proxy skips waiting & zero watchdog trip!
            proxy.set_active_attn_group_mask(0)
            self.assertEqual(proxy.get_active_attn_group_mask(), 0)
            proxy.mock_inject_arrival(xmesh_py.XMESH_OP_DISPATCH, 0, 3, 0, 5)
            time.sleep(0.20)  # > 150ms watchdog
            st_idle = proxy.get_v2_stats()
            self.assertEqual(st_idle["proxy_watchdog_trips"], 0)
            self.assertEqual(st_idle["proxy_ready_wakeups"], 0)

            # 3) mask == 0b01: inject Group 0 (0..7) for layer 3, Group 1 (8..15) for layer 3;
            #    proxy pops ONLY Group 0 and zeros out_toks[8..15]!
            for p in range(num_peers):
                proxy.mock_inject_arrival(xmesh_py.XMESH_OP_DISPATCH, 0, 3, p, 10 + p)
            proxy.set_active_attn_group_mask(0b01)
            matched_l, toks, err = proxy.wait_ready(
                xmesh_py.XMESH_OP_DISPATCH, 0, layer_id=3, timeout_ms=2000
            )
            self.assertEqual(err, 0)
            self.assertEqual(matched_l, 3)
            self.assertEqual(toks[:8], [10 + p for p in range(8)])
            self.assertEqual(toks[8:], [0] * 8)

            # 4) mask == 0b10: Group 1 arrivals from layer 3 are still intact and pop cleanly!
            proxy.set_active_attn_group_mask(0b10)
            matched_l2, toks2, err2 = proxy.wait_ready(
                xmesh_py.XMESH_OP_DISPATCH, 0, layer_id=3, timeout_ms=2000
            )
            self.assertEqual(err2, 0)
            self.assertEqual(matched_l2, 3)
            self.assertEqual(toks2[:8], [0] * 8)
            self.assertEqual(toks2[8:], [10 + p for p in range(8, 16)])

            # 5) mask == 0b11: atomic pop across all 16 peers ONLY after ALL 16 peers arrive!
            proxy.set_active_attn_group_mask(0b11)
            for p in range(15):
                proxy.mock_inject_arrival(xmesh_py.XMESH_OP_DISPATCH, 1, 5, p, 100 + p)
            time.sleep(0.02)
            # Peer 15 not arrived yet -> must NOT be ready
            self.assertIsNone(
                proxy.poll_ready(xmesh_py.XMESH_OP_DISPATCH, 1, layer_id=5)
            )
            # Peer 15 arrives -> atomically pops all 16 peers
            proxy.mock_inject_arrival(xmesh_py.XMESH_OP_DISPATCH, 1, 5, 15, 115)
            matched_l3, toks3, err3 = proxy.wait_ready(
                xmesh_py.XMESH_OP_DISPATCH, 1, layer_id=5, timeout_ms=2000
            )
            self.assertEqual(err3, 0)
            self.assertEqual(matched_l3, 5)
            self.assertEqual(toks3, [100 + p for p in range(16)])

            # 6) Combine parallel send filtering on doorbell (0b01 -> 8 posts, 0b10 -> 8 posts, 0b11 -> 16 posts)
            p_toks = [4] * num_peers
            p_nbytes = [1024] * num_peers

            proxy.set_active_attn_group_mask(0b01)
            s_before = proxy.get_stats()["combine_posts"]
            b_before = proxy.get_stats()["combine_bytes"]
            proxy.ring_doorbell(xmesh_py.XMESH_OP_COMBINE, 0, 3, p_toks, p_nbytes)
            deadline = time.monotonic() + 2.0
            while proxy.get_stats()["combine_posts"] < s_before + 8 and time.monotonic() < deadline:
                time.sleep(0.002)
            self.assertEqual(proxy.get_stats()["combine_posts"] - s_before, 8)
            self.assertEqual(proxy.get_stats()["combine_bytes"] - b_before, 8 * 1024)

            proxy.set_active_attn_group_mask(0b10)
            s_before = proxy.get_stats()["combine_posts"]
            b_before = proxy.get_stats()["combine_bytes"]
            proxy.ring_doorbell(xmesh_py.XMESH_OP_COMBINE, 0, 4, p_toks, p_nbytes)
            deadline = time.monotonic() + 2.0
            while proxy.get_stats()["combine_posts"] < s_before + 8 and time.monotonic() < deadline:
                time.sleep(0.002)
            self.assertEqual(proxy.get_stats()["combine_posts"] - s_before, 8)
            self.assertEqual(proxy.get_stats()["combine_bytes"] - b_before, 8 * 1024)

            proxy.set_active_attn_group_mask(0b11)
            s_before = proxy.get_stats()["combine_posts"]
            b_before = proxy.get_stats()["combine_bytes"]
            proxy.ring_doorbell(xmesh_py.XMESH_OP_COMBINE, 1, 5, p_toks, p_nbytes)
            deadline = time.monotonic() + 2.0
            while proxy.get_stats()["combine_posts"] < s_before + 16 and time.monotonic() < deadline:
                time.sleep(0.002)
            self.assertEqual(proxy.get_stats()["combine_posts"] - s_before, 16)
            self.assertEqual(proxy.get_stats()["combine_bytes"] - b_before, 16 * 1024)

            # 7b) dispatch_hold prevents premature 0b01 pop during 0b01 -> 0b11 transition
            proxy.set_active_attn_group_mask(0b01)
            proxy.set_dispatch_hold(True)
            for p in range(8):
                proxy.mock_inject_arrival(xmesh_py.XMESH_OP_DISPATCH, 0, 11, p, 30 + p)
            time.sleep(0.05)
            # Even though Group 0 (0..7) is completely ready and mask==0b01, dispatch_hold blocks pop!
            self.assertIsNone(proxy.poll_ready(xmesh_py.XMESH_OP_DISPATCH, 0, layer_id=11))
            # Now Mux selects 0b11, updates mask BEFORE releasing dispatch_hold, Group 1 arrives
            proxy.set_active_attn_group_mask(0b11)
            for p in range(8, 16):
                proxy.mock_inject_arrival(xmesh_py.XMESH_OP_DISPATCH, 0, 11, p, 30 + p)
            proxy.set_dispatch_hold(False)
            ml_hold, toks_hold, err_hold = proxy.wait_ready(
                xmesh_py.XMESH_OP_DISPATCH, 0, layer_id=11, timeout_ms=2000
            )
            self.assertEqual(err_hold, 0)
            self.assertEqual(ml_hold, 11)
            self.assertEqual(toks_hold, [30 + p for p in range(16)])

            # 8) Synchronous xmesh_post_send_all + xmesh_wait_op on C++ mock ctx
            c_nbytes = (ctypes.c_uint64 * num_peers)(*p_nbytes)
            c_toks = (ctypes.c_uint32 * num_peers)(*p_toks)
            proxy.set_active_attn_group_mask(0b10)
            s_before = proxy.get_stats()["combine_posts"]
            rc = proxy._lib.xmesh_post_send_all(
                proxy._ctx, xmesh_py.XMESH_OP_COMBINE, 0, 7, c_nbytes, c_toks
            )
            self.assertEqual(rc, 0)
            self.assertEqual(proxy.get_stats()["combine_posts"] - s_before, 8)

            # xmesh_wait_op with mask=0b11 via proxy stopped
            proxy.stop()
            for p in range(num_peers):
                proxy.mock_inject_arrival(xmesh_py.XMESH_OP_DISPATCH, 0, 9, p, 20 + p)
            proxy.set_active_attn_group_mask(0b11)
            out_toks = (ctypes.c_uint32 * num_peers)()
            out_layer = ctypes.c_int32(-1)
            rc = proxy._lib.xmesh_wait_op(
                proxy._ctx, xmesh_py.XMESH_OP_DISPATCH, 0, -1, 1000, out_toks, ctypes.byref(out_layer)
            )
            self.assertEqual(rc, 0)
            self.assertEqual(out_layer.value, 9)
            self.assertEqual([out_toks[p] for p in range(num_peers)], [20 + p for p in range(16)])
        finally:
            proxy.close()

    def test_03_mock_mesh_bus_multigroup_masks(self) -> None:
        bus = xmesh_py.MockMeshBus()
        num_a = 16
        num_f = 2
        f_cfg = xmesh_py.XMeshConfig(
            role="F",
            role_rank=0,
            num_a=num_a,
            num_f=num_f,
            hidden_size=128,
            meta_ints_per_token=5,
            max_tokens_per_peer=16,
            max_microbatches=2,
            backend="mock",
            device="cpu",
            num_attn_groups=2,
            attn_group_size=8,
        )
        f_comm = xmesh_py.XMeshCommunicator(f_cfg, mock_bus=bus)
        try:
            # Post Dispatch from all 16 A peers for layer 2
            for a in range(num_a):
                imm = xmesh_py.pack_imm(xmesh_py.XMESH_OP_DISPATCH, 0, 0, 2, 3)
                bus.post("F", 0, xmesh_py.XMESH_OP_DISPATCH, 0, 2, a, b"", 3, imm)

            # mask=0b01 receives peers 0..7 only
            f_comm.set_active_attn_group_mask(0b01)
            self.assertEqual(f_comm.get_active_attn_group_mask(), 0b01)
            _, _, toks0 = f_comm.wait_dispatch(0, layer_id=2, return_tensors=False)
            self.assertEqual(toks0[:8], [3] * 8)
            self.assertEqual(toks0[8:], [0] * 8)

            # mask=0b10 receives peers 8..15
            f_comm.set_active_attn_group_mask(0b10)
            _, _, toks1 = f_comm.wait_dispatch(0, layer_id=2, return_tensors=False)
            self.assertEqual(toks1[:8], [0] * 8)
            self.assertEqual(toks1[8:], [3] * 8)

            # mask=0b11 receives all 16 peers atomically for layer 4
            for a in range(num_a):
                imm = xmesh_py.pack_imm(xmesh_py.XMESH_OP_DISPATCH, 0, 1, 4, 2)
                bus.post("F", 0, xmesh_py.XMESH_OP_DISPATCH, 1, 4, a, b"", 2, imm)
            f_comm.set_active_attn_group_mask(0b11)
            _, _, toks_both = f_comm.wait_dispatch(1, layer_id=-1, return_tensors=False)
            self.assertEqual(toks_both, [2] * 16)
            self.assertEqual(f_comm.last_matched_layer[1], 4)

            # Combine with mask=0b01 sends ONLY to peers 0..7
            f_comm.set_active_attn_group_mask(0b01)
            c_before = f_comm.get_stats()["combine_posts"]
            f_comm.combine_async(0, 2, [None] * num_a, peer_token_counts=[0] * num_a)
            self.assertEqual(f_comm.get_stats()["combine_posts"] - c_before, 8)
        finally:
            f_comm.close()

    def test_04_mux_dual_group_coalescing_and_f0_f7_broadcast(self) -> None:
        muxes, tx_socks, conns, senders = _start_socketpair_mux_cluster(
            num_g=2,
            num_f=8,
            enable_layer_coalescing=True,
            coalesce_window_us=5000,
            active_group_ttl_ms=250.0,
            capture_sizes=[1, 2, 4, 8, 16, 32],
        )
        try:
            # Prime both groups so both frames are queued and within active_group_ttl_ms
            for g in (0, 1):
                pl = _make_payload({0: [4] * 8}, is_graph_replaying=True)
                senders[g](LookaheadControlEnvelope(step_id=0, route_epoch=1, payload=pl, group_id=g))
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                with muxes[0]._rx_cond:
                    if all(muxes[0]._group_queues[g] for g in (0, 1)):
                        break
                time.sleep(0.001)

            def _recv_steps(f_idx: int, n: int, out: list[list[Any]]) -> None:
                for _ in range(n):
                    env = muxes[f_idx].recv_envelope()
                    out[f_idx].append((env.step_id, env.group_id, muxes[f_idx].last_active_group_mask, env.payload))

            traces: list[list[Any]] = [[] for _ in range(8)]
            threads = [threading.Thread(target=_recv_steps, args=(f, 1, traces), daemon=True) for f in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5.0)
                self.assertFalse(t.is_alive())

            # Both ready -> coalesced into 1 step with mask=0b11, 0us wait, all 8 F ranks identical!
            for f in range(8):
                self.assertEqual(len(traces[f]), 1)
                self.assertEqual(traces[f][0][2], 0b11)
                self.assertEqual(conns[f].active_group_masks[-1], 0b11)
                merged_pl = traces[f][0][3]
                counts = merged_pl.dp_metadata_list[0].num_tokens_across_dp_cpu
                cnt_list = counts.tolist() if hasattr(counts, "tolist") else list(counts)
                # [4]*8 + [4]*8 => sum 64 => [8]*8
                self.assertEqual(cnt_list, [8] * 8)

            self.assertEqual(muxes[0].coalesced_steps, 1)
            self.assertEqual(muxes[0].single_group_steps, 0)
            self.assertEqual(muxes[0].total_groups_coalesced, 2)
            self.assertAlmostEqual(muxes[0].avg_coalesce_factor, 2.0)

            # Now Group 0 arrives first, Group 1 arrives 500 us later (inside 5000 us window)
            traces2: list[list[Any]] = [[] for _ in range(8)]
            threads2 = [threading.Thread(target=_recv_steps, args=(f, 1, traces2), daemon=True) for f in range(8)]
            for t in threads2:
                t.start()

            pl0 = _make_payload({0: [2] * 8}, is_graph_replaying=True)
            senders[0](LookaheadControlEnvelope(step_id=1, route_epoch=1, payload=pl0, group_id=0))
            time.sleep(0.0005)
            pl1 = _make_payload({0: [2] * 8}, is_graph_replaying=True)
            senders[1](LookaheadControlEnvelope(step_id=1, route_epoch=1, payload=pl1, group_id=1))

            for t in threads2:
                t.join(timeout=5.0)
                self.assertFalse(t.is_alive())

            for f in range(8):
                self.assertEqual(traces2[f][0][2], 0b11)
                self.assertEqual(conns[f].active_group_masks[-1], 0b11)

            telem = muxes[0].get_telemetry()
            self.assertEqual(telem["coalesced_steps"], 2)
            self.assertEqual(telem["total_groups_coalesced"], 4)
            self.assertEqual(telem["mask_histogram"], {"0x3": 2})
            self.assertGreater(telem["coalesce_wait_us_p95"], 0.0)
        finally:
            for m in muxes:
                m.close()
            for s in tx_socks:
                try:
                    s.close()
                except OSError:
                    pass

    def test_05_mux_single_group_zero_hol_skip(self) -> None:
        muxes, tx_socks, conns, senders = _start_socketpair_mux_cluster(
            num_g=2,
            num_f=4,
            enable_layer_coalescing=True,
            coalesce_window_us=50000,  # huge 50ms window to prove idle group does NOT cause waiting
            active_group_ttl_ms=20.0,
        )
        try:
            # Group 1 never sent anything -> Group 0 steps must complete in << 50ms (zero HOL!)
            t0 = time.monotonic()
            for step in range(4):
                pl = _make_payload({0: [8] * 8}, is_graph_replaying=True)
                senders[0](LookaheadControlEnvelope(step_id=step, route_epoch=1, payload=pl, group_id=0))

            traces: list[list[int]] = [[] for _ in range(4)]

            def _rx(f_idx: int) -> None:
                for _ in range(4):
                    muxes[f_idx].recv_envelope()
                    traces[f_idx].append(muxes[f_idx].last_active_group_mask)

            threads = [threading.Thread(target=_rx, args=(f,), daemon=True) for f in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5.0)
                self.assertFalse(t.is_alive())
            elapsed_ms = (time.monotonic() - t0) * 1000.0

            self.assertLess(elapsed_ms, 40.0)
            for f in range(4):
                self.assertEqual(traces[f], [0b01] * 4)
            self.assertEqual(muxes[0].single_group_steps, 4)
            self.assertEqual(muxes[0].coalesced_steps, 0)
            self.assertGreaterEqual(muxes[0].zero_hol_skips, 4)
        finally:
            for m in muxes:
                m.close()
            for s in tx_socks:
                try:
                    s.close()
                except OSError:
                    pass

    def test_06_mux_safety_gate_blocks_capture_warmup_profile_and_incompatible(self) -> None:
        muxes, tx_socks, conns, senders = _start_socketpair_mux_cluster(
            num_g=2,
            num_f=4,
            enable_layer_coalescing=True,
            coalesce_window_us=5000,
            active_group_ttl_ms=250.0,
        )
        try:
            # 1) Both groups send Capture frames simultaneously -> MUST NOT coalesce!
            for g in (0, 1):
                pl = _make_payload({0: [8] * 8}, is_graph_capturing=True, is_graph_replaying=False)
                senders[g](LookaheadControlEnvelope(step_id=10, route_epoch=1, payload=pl, group_id=g))

            # 2) Both groups send Warmup frames simultaneously -> MUST NOT coalesce!
            for g in (0, 1):
                pl = _make_payload({0: [8] * 8}, is_warmup=True, is_graph_replaying=False)
                senders[g](LookaheadControlEnvelope(step_id=11, route_epoch=1, payload=pl, group_id=g))

            # 3) Both groups send Profile frames simultaneously -> MUST NOT coalesce!
            for g in (0, 1):
                pl = _make_payload({0: [8] * 8}, is_profile=True, is_graph_replaying=False)
                senders[g](LookaheadControlEnvelope(step_id=12, route_epoch=1, payload=pl, group_id=g))

            # 4) Group 0 sends S=1 decode ([0]), Group 1 sends S=2 decode ([0, 1]) -> incompatible stage_ids, MUST NOT coalesce!
            senders[0](
                LookaheadControlEnvelope(
                    step_id=13,
                    route_epoch=1,
                    payload=_make_payload({0: [4] * 8}, is_graph_replaying=True),
                    group_id=0,
                )
            )
            senders[1](
                LookaheadControlEnvelope(
                    step_id=14,
                    route_epoch=1,
                    payload=_make_payload({0: [4] * 8, 1: [4] * 8}, is_graph_replaying=True),
                    group_id=1,
                )
            )

            # Give selector thread a moment to ingest all 8 frames
            time.sleep(0.02)

            masks_per_f: list[list[int]] = [[] for _ in range(4)]

            def _rx_all(f_idx: int) -> None:
                for _ in range(8):
                    muxes[f_idx].recv_envelope()
                    masks_per_f[f_idx].append(muxes[f_idx].last_active_group_mask)

            threads = [threading.Thread(target=_rx_all, args=(f,), daemon=True) for f in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5.0)
                self.assertFalse(t.is_alive())

            for f in range(4):
                self.assertEqual(len(masks_per_f[f]), 8)
                self.assertEqual(masks_per_f[f], masks_per_f[0])
                # Every single step must have popcount == 1 (either 0b01 or 0b10), NEVER 0b11!
                for m in masks_per_f[f]:
                    self.assertIn(m, (0b01, 0b10))
            self.assertEqual(muxes[0].coalesced_steps, 0)
            self.assertEqual(muxes[0].single_group_steps, 8)
        finally:
            for m in muxes:
                m.close()
            for s in tx_socks:
                try:
                    s.close()
                except OSError:
                    pass

    def test_07_merge_payload_cudagraph_key_alignment(self) -> None:
        capture_sizes = [1, 2, 4, 8, 16, 24, 32, 64]
        p0 = _make_payload({0: [3] * 8, 1: [5] * 8}, is_graph_replaying=True)
        p1 = _make_payload({0: [4] * 8, 1: [6] * 8}, is_graph_replaying=True)
        merged = merge_afd_control_payloads([p0, p1], capture_sizes=capture_sizes)
        self.assertFalse(merged.is_graph_capturing)
        self.assertFalse(merged.is_warmup)
        self.assertTrue(merged.is_graph_replaying)
        self.assertEqual(sorted(merged.dp_metadata_list.keys()), [0, 1])

        def _graph_key(dp_meta: dict[int, AFDDPMetadata]) -> tuple[Any, ...]:
            out = []
            for k, v in sorted(dp_meta.items()):
                vals = v.num_tokens_across_dp_cpu
                lst = vals.tolist() if hasattr(vals, "tolist") else list(vals)
                out.append((int(k), tuple(int(x) for x in lst)))
            return tuple(out)

        gkey = _graph_key(merged.dp_metadata_list)
        # Stage 0: per_rank_sum = 3+4 = 7 -> snaps to 8 -> [8]*8
        # Stage 1: per_rank_sum = 5+6 = 11 -> snaps to 16 -> [16]*8
        self.assertEqual(gkey, ((0, (8,) * 8), (1, (16,) * 8)))

        # Asymmetric per-rank counts: [4,0,...] + [4,0,...] -> max(per_rank_sum)=8 -> [8]*8 (sum 64 >= 8)
        pa = _make_payload({0: [4, 0, 0, 0, 0, 0, 0, 0]}, is_graph_replaying=True)
        pb = _make_payload({0: [4, 0, 0, 0, 0, 0, 0, 0]}, is_graph_replaying=True)
        merged_asym = merge_afd_control_payloads([pa, pb], capture_sizes=capture_sizes)
        self.assertEqual(_graph_key(merged_asym.dp_metadata_list), ((0, (8,) * 8),))

    def test_07b_mux_overflow_fallback_and_s2_observed_capture_alignment(self) -> None:
        muxes, tx_socks, _conns, senders = _start_socketpair_mux_cluster(
            num_g=2,
            num_f=2,
            enable_layer_coalescing=True,
            coalesce_window_us=5000,
            acquire_window_us=5000,
            active_group_ttl_ms=250.0,
            capture_sizes=[1, 2, 4, 8, 16, 32],
        )
        try:
            # 1) Record S=2 symmetric twin capture shapes (only [16]*8 and [32]*8 captured for S=2)
            for b_u in (16, 32):
                for g in (0, 1):
                    cap_pl = _make_payload(
                        {0: [b_u] * 8, 1: [b_u] * 8},
                        is_graph_capturing=True,
                        is_graph_replaying=False,
                    )
                    senders[g](LookaheadControlEnvelope(step_id=b_u, route_epoch=1, payload=cap_pl, group_id=g))
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    with muxes[0]._rx_cond:
                        if all(muxes[0]._group_queues[g] for g in (0, 1)):
                            break
                    time.sleep(0.001)
                for _ in range(2):
                    res_envs = [None, None]
                    ts = [
                        threading.Thread(
                            target=lambda i: res_envs.__setitem__(i, muxes[i].recv_envelope()),
                            args=(i,),
                            daemon=True,
                        )
                        for i in range(2)
                    ]
                    for t in ts:
                        t.start()
                    for t in ts:
                        t.join(timeout=5.0)
                    # Captures MUST NOT coalesce!
                    self.assertIn(muxes[0].last_active_group_mask, (0b01, 0b10))

            # 2) Now send S=2 decode frames: Group 0 has (12, 16), Group 1 has (8, 12)
            #    per_rank_sum -> stage 0 = 20, stage 1 = 28 -> observed symmetric S=2 shape snaps BOTH to 32!
            senders[0](
                LookaheadControlEnvelope(
                    step_id=100,
                    route_epoch=1,
                    payload=_make_payload({0: [12] * 8, 1: [16] * 8}, is_graph_replaying=True),
                    group_id=0,
                )
            )
            senders[1](
                LookaheadControlEnvelope(
                    step_id=100,
                    route_epoch=1,
                    payload=_make_payload({0: [8] * 8, 1: [12] * 8}, is_graph_replaying=True),
                    group_id=1,
                )
            )
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                with muxes[0]._rx_cond:
                    if all(muxes[0]._group_queues[g] for g in (0, 1)):
                        break
                time.sleep(0.001)

            envs_s2: list[Any] = [None, None]
            ts = [
                threading.Thread(
                    target=lambda i: envs_s2.__setitem__(i, muxes[i].recv_envelope()),
                    args=(i,),
                    daemon=True,
                )
                for i in range(2)
            ]
            for t in ts:
                t.start()
            for t in ts:
                t.join(timeout=5.0)
            self.assertEqual(muxes[0].last_active_group_mask, 0b11)
            self.assertEqual(muxes[1].last_active_group_mask, 0b11)
            for i in range(2):
                dm = envs_s2[i].payload.dp_metadata_list
                c0 = dm[0].num_tokens_across_dp_cpu
                c1 = dm[1].num_tokens_across_dp_cpu
                self.assertEqual(c0.tolist() if hasattr(c0, "tolist") else list(c0), [32] * 8)
                self.assertEqual(c1.tolist() if hasattr(c1, "tolist") else list(c1), [32] * 8)

            # 3) Overflow protection: Group 0 [24]*8 + Group 1 [24]*8 -> 48 > max_capture_size (32)
            #    MUST automatically fall back to single-group steps (0b01 then 0b10, zero Eager miss)!
            senders[0](
                LookaheadControlEnvelope(
                    step_id=101,
                    route_epoch=1,
                    payload=_make_payload({0: [24] * 8}, is_graph_replaying=True),
                    group_id=0,
                )
            )
            senders[1](
                LookaheadControlEnvelope(
                    step_id=101,
                    route_epoch=1,
                    payload=_make_payload({0: [24] * 8}, is_graph_replaying=True),
                    group_id=1,
                )
            )
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                with muxes[0]._rx_cond:
                    if all(muxes[0]._group_queues[g] for g in (0, 1)):
                        break
                time.sleep(0.001)

            fallback_masks: list[list[int]] = [[], []]
            for _ in range(2):
                ts = [
                    threading.Thread(
                        target=lambda i: (muxes[i].recv_envelope(), fallback_masks[i].append(muxes[i].last_active_group_mask)),
                        args=(i,),
                        daemon=True,
                    )
                    for i in range(2)
                ]
                for t in ts:
                    t.start()
                for t in ts:
                    t.join(timeout=5.0)
            self.assertEqual(fallback_masks[0], fallback_masks[1])
            self.assertEqual(sorted(fallback_masks[0]), [0b01, 0b10])
        finally:
            for m in muxes:
                m.close()
            for s in tx_socks:
                try:
                    s.close()
                except OSError:
                    pass

    def test_08_tcp_loopback_mux_e2e(self) -> None:
        """Full TCP loopback socket test (skips cleanly if sandbox forbids AF_INET connect)."""
        num_g, num_f = 2, 2
        group_servers: list[XMeshAFDControlPlaneV2] = []
        muxes: list[LayerCoalescingControlMux] = []
        for g in range(num_g):
            group_servers.append(XMeshAFDControlPlaneV2(_FakeMuxConn("attention", g * 8, 16, num_f)))  # type: ignore[arg-type]
        for f in range(num_f):
            muxes.append(
                LayerCoalescingControlMux(
                    _FakeMuxConn("ffn", f, 16, num_f),  # type: ignore[arg-type]
                    ffn_rank=f,
                    ffn_size=num_f,
                    arb_host="127.0.0.1",
                    arb_port=0,
                    coalesce_window_us=5000,
                )
            )
        try:
            # Probe whether sandbox allows TCP loopback bind + connect
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv_probe:
                    srv_probe.bind(("127.0.0.1", 0))
                    srv_probe.listen(1)
                    port_p = srv_probe.getsockname()[1]
                    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as cli_probe:
                        cli_probe.settimeout(0.5)
                        cli_probe.connect(("127.0.0.1", port_p))
            except PermissionError:
                self.skipTest("TCP loopback connect blocked in restricted sandbox")

            assigned: dict[int, int] = {}
            srv_threads = []
            for g_idx, srv in enumerate(group_servers):
                t = threading.Thread(
                    target=srv.start_endpoint,
                    kwargs={"host": "127.0.0.1", "port": 0, "ffn_size": num_f, "timeout_s": 5.0},
                    daemon=True,
                )
                t.start()
                srv_threads.append(t)
                dl = time.monotonic() + 3.0
                while srv.bound_port == 0 and time.monotonic() < dl:
                    time.sleep(0.005)
                assigned[g_idx] = srv.bound_port

            eps = [("127.0.0.1", assigned[g]) for g in range(num_g)]
            for m in muxes:
                m._explicit_endpoints = list(eps)

            f0_t = threading.Thread(
                target=muxes[0].start_endpoint,
                kwargs={"host": "127.0.0.1", "port": 0, "ffn_size": num_f, "timeout_s": 5.0},
                daemon=True,
            )
            f0_t.start()
            dl = time.monotonic() + 3.0
            while muxes[0].bound_arb_port == 0 and time.monotonic() < dl:
                time.sleep(0.005)
            arb_p = muxes[0].bound_arb_port
            muxes[1]._arb_port = arb_p
            muxes[1]._bound_arb_port = arb_p
            f1_t = threading.Thread(
                target=muxes[1].start_endpoint,
                kwargs={"host": "127.0.0.1", "port": 0, "ffn_size": num_f, "timeout_s": 5.0},
                daemon=True,
            )
            f1_t.start()
            for t in [*srv_threads, f0_t, f1_t]:
                t.join(timeout=5.0)
                self.assertFalse(t.is_alive())

            for g in (0, 1):
                group_servers[g].send_envelope(
                    LookaheadControlEnvelope(
                        step_id=1,
                        route_epoch=1,
                        payload=_make_payload({0: [4] * 8}, is_graph_replaying=True),
                        group_id=g,
                    )
                )
            time.sleep(0.01)
            res: list[int] = [0, 0]

            def _rx(idx: int) -> None:
                muxes[idx].recv_envelope()
                res[idx] = muxes[idx].last_active_group_mask

            ts = [threading.Thread(target=_rx, args=(i,), daemon=True) for i in range(num_f)]
            for t in ts:
                t.start()
            for t in ts:
                t.join(timeout=5.0)
            self.assertEqual(res, [0b11, 0b11])
        finally:
            for m in muxes:
                m.close()
            for s in group_servers:
                s.close()

    def test_09_pll_antiphase_acquisition_and_cooldown(self) -> None:
        """Verify Two-State PLL pulls 20ms anti-phase groups into 0x3 lockstep and backs off when peer goes idle."""
        muxes, tx_socks, conns, senders = _start_socketpair_mux_cluster(
            num_g=2,
            num_f=4,
            enable_layer_coalescing=True,
            coalesce_window_us=4000,        # 4ms tracking window
            acquire_window_us=35000,        # 35ms acquisition window
            acquire_fail_cooldown_steps=8,
            active_group_ttl_ms=250.0,
            capture_sizes=[1, 2, 4, 8, 16, 32],
        )
        try:
            def _recv_one_all() -> list[int]:
                masks = [0] * 4
                ts = [
                    threading.Thread(
                        target=lambda i: (muxes[i].recv_envelope(), masks.__setitem__(i, muxes[i].last_active_group_mask)),
                        args=(i,),
                        daemon=True,
                    )
                    for i in range(4)
                ]
                for t in ts:
                    t.start()
                for t in ts:
                    t.join(timeout=5.0)
                    self.assertFalse(t.is_alive())
                self.assertEqual(len(set(masks)), 1)
                return masks

            # Step 0: Group 0 arrives alone (Group 1 unseen -> 0b01)
            senders[0](LookaheadControlEnvelope(step_id=0, route_epoch=1, payload=_make_payload({0: [4] * 8}), group_id=0))
            m0 = _recv_one_all()
            self.assertEqual(m0[0], 0b01)

            # Group 1 arrives 18ms later (anti-phase!), while Group 0 arrives 20ms after Group 1
            time.sleep(0.005)
            senders[1](LookaheadControlEnvelope(step_id=0, route_epoch=1, payload=_make_payload({0: [4] * 8}), group_id=1))
            def _delayed_g0() -> None:
                time.sleep(0.020)
                senders[0](LookaheadControlEnvelope(step_id=1, route_epoch=1, payload=_make_payload({0: [4] * 8}), group_id=0))
            t_g0 = threading.Thread(target=_delayed_g0, daemon=True)
            t_g0.start()

            # Step 1: PLL enters Acquisition (35ms), catches Group 0 at ~20ms -> coalesces 0b11!
            m1 = _recv_one_all()
            t_g0.join(timeout=2.0)
            self.assertEqual(m1[0], 0b11)
            self.assertEqual(muxes[0].pll_acquisitions, 1)
            self.assertEqual(muxes[0].pll_acquire_failures, 0)

            # Steps 2..7: Now phase-locked; groups arrive within 1.5ms jitter -> all 6 steps coalesce 0b11 via 4ms track_window!
            for s_id in range(2, 8):
                senders[0](LookaheadControlEnvelope(step_id=s_id, route_epoch=1, payload=_make_payload({0: [4] * 8}), group_id=0))
                time.sleep(0.0015)
                senders[1](LookaheadControlEnvelope(step_id=s_id - 1, route_epoch=1, payload=_make_payload({0: [4] * 8}), group_id=1))
                mk = _recv_one_all()
                self.assertEqual(mk[0], 0b11)

            self.assertEqual(muxes[0].coalesced_steps, 7)
            self.assertEqual(muxes[0].single_group_steps, 1)
            self.assertGreater(muxes[0].avg_coalesce_factor, 1.85)

            # Now simulate Group 1 going completely silent while Group 0 runs 10 steps:
            # 1) First step after Group 1 silence misses 4ms track_window -> pops 0b01
            senders[0](LookaheadControlEnvelope(step_id=8, route_epoch=1, payload=_make_payload({0: [4] * 8}), group_id=0))
            self.assertEqual(_recv_one_all()[0], 0b01)
            # 2) Next step enters Acquisition (35ms) and times out -> pll_acquire_failures == 1, enters cooldown=8
            senders[0](LookaheadControlEnvelope(step_id=9, route_epoch=1, payload=_make_payload({0: [4] * 8}), group_id=0))
            self.assertEqual(_recv_one_all()[0], 0b01)
            self.assertEqual(muxes[0].pll_acquire_failures, 1)

            # 3) Next 8 steps during cooldown MUST complete in << 30ms total (0 us wait per step!)
            t_cd0 = time.monotonic()
            for s_id in range(10, 18):
                senders[0](LookaheadControlEnvelope(step_id=s_id, route_epoch=1, payload=_make_payload({0: [4] * 8}), group_id=0))
                self.assertEqual(_recv_one_all()[0], 0b01)
            cd_ms = (time.monotonic() - t_cd0) * 1000.0
            self.assertLess(cd_ms, 25.0)
            self.assertEqual(muxes[0].pll_acquire_failures, 1)
        finally:
            for m in muxes:
                m.close()
            for s in tx_socks:
                try:
                    s.close()
                except OSError:
                    pass


if __name__ == "__main__":
    unittest.main(verbosity=2)
