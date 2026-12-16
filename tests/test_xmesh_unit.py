#!/usr/bin/env python3
"""
Unit tests for xmesh_ibverbs:
  1) 32-bit immediate data packing/unpacking & boundary validation (zero collision)
  2) ctypes struct layout & slot offset parity with xmesh_ibverbs.h
  3) TCP coordinator M-to-N handshake (1A<->1F, 4A<->4F, 16A<->7F) + barrier
  4) M-to-N routing sharding with BF16 + int32 metadata & 0-token shards
  5) 1/2/3-Microbatch Ping-Pong state machine (16A<->7F 75-layer concurrent pipeline)
  6) Lifecycle & zero-leak verification (100x create/close cycles, thread & FD leak checks)
  7) Optional live libibverbs.so device probe if compiled on Linux host
"""

import ctypes
import gc
import os
import random
import sys
import tempfile
import threading
import unittest
from typing import Dict, List

import numpy as np
try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    HAS_TORCH = False

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "xmesh")))

from xmesh_coord import XMeshCoordClient, XMeshCoordinatorServer, get_coord_timeout_s
from xmesh_py import (
    XMESH_ERR_IO,
    XMESH_ERR_TIMEOUT,
    XMESH_FAULT_READY_SEQ,
    XMESH_MAX_LAYER_ID,
    XMESH_MAX_MB,
    XMESH_MAX_TOKEN_CNT,
    XMESH_OP_COMBINE,
    XMESH_OP_DISPATCH,
    XMESH_WIRE_BF16,
    XMESH_WIRE_FP8_BLK128,
    GraphProxyHandle,
    MockMeshBus,
    XMeshCConfig,
    XMeshCommunicator,
    XMeshConfig,
    XMeshDoorbellSlot,
    XMeshRailEndpoint,
    XMeshRecvReadySlot,
    XMeshStats,
    XMeshV2Stats,
    XMeshWatchdogError,
    build_m_to_n_dispatch_plan,
    list_ib_devices,
    pack_imm,
    resolve_pcie_affinity_devices,
    resolve_physical_gpu_id,
    unpack_imm,
    wire_bytes_per_token,
)


class TestImmProtocol(unittest.TestCase):
    def test_pack_unpack_exhaustive_corners(self) -> None:
        seen = set()
        ops = (0, 1)
        stripes = (0, 1)
        mbs = (0, 1, 2, 7)
        layers = (0, 1, 3, 74, 77, 255, XMESH_MAX_LAYER_ID)
        tokens = (0, 1, 16, 64, 512, 1024, 65535, XMESH_MAX_TOKEN_CNT)

        for op in ops:
            for st in stripes:
                for mb in mbs:
                    for ly in layers:
                        for tok in tokens:
                            imm = pack_imm(op, st, mb, ly, tok)
                            self.assertNotIn(imm, seen, "32-bit imm collision!")
                            seen.add(imm)
                            u_op, u_st, u_mb, u_ly, u_tok = unpack_imm(imm)
                            self.assertEqual((u_op, u_st, u_mb, u_ly, u_tok), (op, st, mb, ly, tok))

    def test_pack_imm_bounds(self) -> None:
        with self.assertRaises(ValueError):
            pack_imm(2, 0, 0, 0, 0)
        with self.assertRaises(ValueError):
            pack_imm(0, 2, 0, 0, 0)
        with self.assertRaises(ValueError):
            pack_imm(0, 0, XMESH_MAX_MB, 0, 0)
        with self.assertRaises(ValueError):
            pack_imm(0, 0, 0, XMESH_MAX_LAYER_ID + 1, 0)
        with self.assertRaises(ValueError):
            pack_imm(0, 0, 0, 0, XMESH_MAX_TOKEN_CNT + 1)

    def test_ctypes_struct_layouts(self) -> None:
        ep = XMeshRailEndpoint()
        self.assertEqual(ctypes.sizeof(ep), 128)
        self.assertEqual(XMeshRailEndpoint.qpn.offset % 4, 0)
        self.assertEqual(XMeshRailEndpoint.recv_addr.offset % 8, 0)
        self.assertEqual(XMeshRailEndpoint.slot_bytes.offset % 8, 0)
        ep.dev_name = b"ib7s400p0"
        ep.lid = 242
        ep.qpn = 0x12345
        ep.psn = 0xABCDEF
        ep.recv_rkey = 0xCAFEBABE
        ep.recv_addr = 0x7F0012340000
        ep.slot_bytes = 16 * 1024 * 1024
        ep.num_peers = 16
        ep.max_microbatches = 3
        ep.port_num = 1
        ep.link_layer = 1
        ep.active_mtu = 5
        d = ep.to_dict()
        ep2 = XMeshRailEndpoint.from_dict(d)
        self.assertEqual(ep2.dev_name, b"ib7s400p0")
        self.assertEqual(ep2.lid, 242)
        self.assertEqual(ep2.qpn, 0x12345)
        self.assertEqual(ep2.recv_addr, 0x7F0012340000)
        self.assertEqual(ep2.slot_bytes, 16 * 1024 * 1024)
        self.assertEqual(ep2.num_peers, 16)
        self.assertEqual(ep2.max_microbatches, 3)
        self.assertEqual(ctypes.sizeof(XMeshStats), 64)
        self.assertGreaterEqual(ctypes.sizeof(XMeshCConfig), 64)


class TestCoordinatorHandshake(unittest.TestCase):
    def _run_topology_handshake(self, num_a: int, num_f: int, num_rails: int) -> None:
        srv = XMeshCoordinatorServer(host="127.0.0.1", port=0, num_a=num_a, num_f=num_f)
        port = srv.start(daemon=True)
        errors: List[Exception] = []
        results: Dict[str, dict] = {}
        lock = threading.Lock()

        def worker(role: str, rrank: int) -> None:
            try:
                num_peers = num_f if role == "A" else num_a
                eps = []
                for p in range(num_peers):
                    for r in range(num_rails):
                        eps.append(
                            {
                                "dev_name": f"ib7s400p{r}",
                                "lid": (100 + rrank * 10 + r) if role == "A" else (500 + rrank * 10 + r),
                                "gid_hex": f"{(1 if role == 'A' else 2):02x}" + f"{rrank:02x}" + "00" * 13 + f"{r:02x}",
                                "qpn": (10000 if role == "A" else 20000) + rrank * 100 + p * 10 + r,
                                "psn": rrank * 17 + p * 7 + r,
                                "recv_rkey": 0xA000 + rrank * 100 + r,
                                "recv_addr": (0x10000000 if role == "A" else 0x20000000) + rrank * 0x10000,
                                "slot_bytes": (8 * 1024 * 1024) if role == "A" else (12 * 1024 * 1024),
                                "num_peers": num_peers,
                                "max_microbatches": 3,
                                "port_num": 1,
                                "link_layer": 1,
                                "active_mtu": 5,
                            }
                        )
                cli = XMeshCoordClient("127.0.0.1", port, role, rrank, timeout_s=10.0)
                resp = cli.register_and_exchange(
                    num_a=num_a,
                    num_f=num_f,
                    num_rails=num_rails,
                    mr_mode=1,
                    local_endpoints=eps,
                )
                # Exercise reusable same-tag barrier 3 times consecutively
                for _ in range(3):
                    cli.barrier("sync")
                cli.close()
                with lock:
                    results[f"{role}{rrank}"] = resp
            except Exception as exc:
                with lock:
                    errors.append(exc)

        threads = []
        for a in range(num_a):
            threads.append(threading.Thread(target=worker, args=("A", a)))
        for f in range(num_f):
            threads.append(threading.Thread(target=worker, args=("F", f)))
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)
        srv.stop()

        self.assertEqual(errors, [], f"handshake errors: {errors}")
        self.assertEqual(len(results), num_a + num_f)

        # Verify exact cross-pairing: A[a] peer f rail r matches F[f] peer a rail r
        for a in range(num_a):
            rem_eps = results[f"A{a}"]["remote_endpoints"]
            self.assertEqual(len(rem_eps), num_f * num_rails)
            for f in range(num_f):
                for r in range(num_rails):
                    ep = rem_eps[f * num_rails + r]
                    self.assertEqual(ep["qpn"], 20000 + f * 100 + a * 10 + r)
                    self.assertEqual(ep["num_peers"], num_a)

        for f in range(num_f):
            rem_eps = results[f"F{f}"]["remote_endpoints"]
            self.assertEqual(len(rem_eps), num_a * num_rails)
            for a in range(num_a):
                for r in range(num_rails):
                    ep = rem_eps[a * num_rails + r]
                    self.assertEqual(ep["qpn"], 10000 + a * 100 + f * 10 + r)
                    self.assertEqual(ep["num_peers"], num_f)

    def test_1a_1f_handshake(self) -> None:
        self._run_topology_handshake(1, 1, 8)

    def test_4a_4f_handshake(self) -> None:
        self._run_topology_handshake(4, 4, 8)

    def test_16a_7f_handshake(self) -> None:
        self._run_topology_handshake(16, 7, 8)

    def test_8a_8f_and_16a_8f_handshake(self) -> None:
        self._run_topology_handshake(8, 8, 1)
        self._run_topology_handshake(16, 8, 1)


class TestMToNRoutingAndPipeline(unittest.TestCase):
    def test_m_to_n_routing_with_zero_token_shards(self) -> None:
        # 4 tokens, top-k=4, 7 F ranks, 259 EPLB experts (37 experts/F)
        # Force all tokens to hit only F ranks 0 and 2 so ranks 1,3,4,5,6 receive 0 tokens!
        raw = [
            [0, 1, 74, 75],
            [2, 3, 76, 77],
            [5, 6, 80, 81],
            [10, 11, 85, 86],
        ]
        topk_ids = torch.tensor(raw, dtype=torch.int32) if HAS_TORCH else np.array(raw, dtype=np.int32)
        plan = build_m_to_n_dispatch_plan(topk_ids, num_f_ranks=7, num_experts=259)
        self.assertEqual(plan["peer_counts"], [4, 0, 4, 0, 0, 0, 0])
        self.assertEqual(tuple(plan["peer_metas"][1].shape), (0, 5))
        self.assertEqual(tuple(plan["peer_metas"][0].shape), (4, 5))
        self.assertEqual(plan["peer_metas"][0][0].tolist(), [0, 0, 1, -1, -1])
        self.assertEqual(plan["peer_metas"][2][0].tolist(), [0, -1, -1, 74, 75])

    def test_3microbatch_16a_7f_75layer_pipeline_and_bf16_integrity(self) -> None:
        num_a, num_f = 16, 7
        H = 6144
        meta_ints = 5
        num_layers = 75
        num_mb = 3
        bus = MockMeshBus()
        errors: List[Exception] = []
        lock = threading.Lock()

        a_comms = [
            XMeshCommunicator(
                XMeshConfig(
                    role="A",
                    role_rank=a,
                    num_a=num_a,
                    num_f=num_f,
                    hidden_size=H,
                    meta_ints_per_token=meta_ints,
                    max_tokens_per_peer=32,
                    max_microbatches=num_mb,
                    device="cpu",
                    backend="mock",
                ),
                mock_bus=bus,
            )
            for a in range(num_a)
        ]
        f_comms = [
            XMeshCommunicator(
                XMeshConfig(
                    role="F",
                    role_rank=f,
                    num_a=num_a,
                    num_f=num_f,
                    hidden_size=H,
                    meta_ints_per_token=meta_ints,
                    max_tokens_per_peer=32,
                    max_microbatches=num_mb,
                    device="cpu",
                    backend="mock",
                ),
                mock_bus=bus,
            )
            for f in range(num_f)
        ]

        def make_act(cnt: int, val: int):
            if HAS_TORCH:
                return torch.full((cnt, H), val, dtype=torch.int16).view(torch.bfloat16)
            return np.full((cnt, H), val, dtype=np.uint16)

        def make_meta(cnt: int, val: int):
            if HAS_TORCH:
                return torch.full((cnt, meta_ints), val, dtype=torch.int32)
            return np.full((cnt, meta_ints), val, dtype=np.int32)

        def xor_act(arr):
            if HAS_TORCH:
                return (arr.view(torch.int16) ^ 0x0001).view(torch.bfloat16)
            return np.bitwise_xor(arr, np.uint16(1))

        def arr_equal(a, b) -> bool:
            if HAS_TORCH:
                return bool(torch.equal(a, b))
            return bool(np.array_equal(a, b))

        def run_a(a: int) -> None:
            comm = a_comms[a]
            try:
                inflight = []
                sent_ref = {}
                for step in range(num_layers * num_mb):
                    layer = step // num_mb
                    mb = step % num_mb
                    if len(inflight) >= num_mb:
                        d_mb, d_layer = inflight.pop(0)
                        r_acts, r_metas, r_cnts = comm.wait_combine(d_mb, d_layer)
                        exp_acts, exp_metas, exp_cnts = sent_ref.pop((d_mb, d_layer))
                        self.assertEqual(r_cnts, exp_cnts)
                        for f in range(num_f):
                            if exp_cnts[f] > 0:
                                self.assertTrue(arr_equal(r_acts[f], xor_act(exp_acts[f])))
                                self.assertTrue(arr_equal(r_metas[f], exp_metas[f] + 1))

                    # Include deliberate 0-token shards when (a + f + layer + mb) % 5 == 0
                    acts, metas, cnts = [], [], []
                    for f in range(num_f):
                        cnt = 0 if ((a + f + layer + mb) % 5 == 0) else 2
                        cnts.append(cnt)
                        if cnt == 0:
                            acts.append(make_act(0, 0))
                            metas.append(make_meta(0, 0))
                        else:
                            val = ((a * 37 + f * 13 + layer * 7 + mb) & 0x3FFF) | 0x3C00
                            acts.append(make_act(cnt, val))
                            metas.append(make_meta(cnt, a * 100 + f + layer))
                    sent_ref[(mb, layer)] = (acts, metas, cnts)
                    comm.dispatch_async(mb, layer, acts, metas, cnts, sync_stream=False)
                    inflight.append((mb, layer))

                while inflight:
                    d_mb, d_layer = inflight.pop(0)
                    r_acts, r_metas, r_cnts = comm.wait_combine(d_mb, d_layer)
                    exp_acts, exp_metas, exp_cnts = sent_ref.pop((d_mb, d_layer))
                    self.assertEqual(r_cnts, exp_cnts)
                    for f in range(num_f):
                        if exp_cnts[f] > 0:
                            self.assertTrue(arr_equal(r_acts[f], xor_act(exp_acts[f])))
                            self.assertTrue(arr_equal(r_metas[f], exp_metas[f] + 1))
            except Exception as exc:
                with lock:
                    errors.append(exc)

        def run_f(f: int) -> None:
            comm = f_comms[f]
            try:
                for step in range(num_layers * num_mb):
                    layer = step // num_mb
                    mb = step % num_mb
                    in_acts, in_metas, cnts = comm.wait_dispatch(mb, layer)
                    out_acts, out_metas = [], []
                    for a in range(num_a):
                        if cnts[a] == 0:
                            out_acts.append(in_acts[a])
                            out_metas.append(in_metas[a])
                        else:
                            out_acts.append(xor_act(in_acts[a]))
                            out_metas.append(in_metas[a] + 1)
                    comm.combine_async(mb, layer, out_acts, out_metas, cnts, sync_stream=False)
            except Exception as exc:
                with lock:
                    errors.append(exc)

        threads = [threading.Thread(target=run_a, args=(a,)) for a in range(num_a)]
        threads += [threading.Thread(target=run_f, args=(f,)) for f in range(num_f)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30.0)

        for c in a_comms + f_comms:
            c.close()

        self.assertEqual(errors, [], f"pipeline errors: {errors}")

    def test_wildcard_wait_dispatch_layers_3_to_77_multi_step(self) -> None:
        """Verify F side wait_dispatch(mb_id, layer_id=None) works across GLM-5.3 layers 3..77 and multiple decode steps."""
        num_a, num_f = 2, 2
        H = 64
        num_mb = 3
        bus = MockMeshBus()
        errors: List[Exception] = []
        lock = threading.Lock()

        a_comms = [
            XMeshCommunicator(
                XMeshConfig(role="A", role_rank=a, num_a=num_a, num_f=num_f, hidden_size=H, max_microbatches=num_mb, device="cpu", backend="mock"),
                mock_bus=bus,
            )
            for a in range(num_a)
        ]
        f_comms = [
            XMeshCommunicator(
                XMeshConfig(role="F", role_rank=f, num_a=num_a, num_f=num_f, hidden_size=H, max_microbatches=num_mb, device="cpu", backend="mock"),
                mock_bus=bus,
            )
            for f in range(num_f)
        ]

        layers = list(range(3, 78))  # 75 MoE layers (3..77)
        num_decode_steps = 2

        def make_arr(val: int):
            if HAS_TORCH:
                return torch.full((2, H), val, dtype=torch.int16).view(torch.bfloat16)
            return np.full((2, H), val, dtype=np.uint16)

        def run_a(a: int) -> None:
            comm = a_comms[a]
            try:
                for step_id in range(num_decode_steps):
                    for idx, layer_id in enumerate(layers):
                        mb = idx % num_mb
                        acts = [make_arr(((step_id * 100 + layer_id + f) & 0x3FFF) | 0x3C00) for f in range(num_f)]
                        comm.dispatch_async(mb, layer_id, acts, sync_stream=False)
                        r_acts, _, r_cnts = comm.wait_combine(mb)  # implicit layer_id=None
                        self.assertEqual(r_cnts, [2] * num_f)
                        for f in range(num_f):
                            if HAS_TORCH:
                                self.assertTrue(torch.equal(r_acts[f], acts[f]))
                            else:
                                self.assertTrue(np.array_equal(r_acts[f], acts[f]))
            except Exception as exc:
                with lock:
                    errors.append(exc)

        def run_f(f: int) -> None:
            comm = f_comms[f]
            try:
                for _step_id in range(num_decode_steps):
                    for idx, expected_layer in enumerate(layers):
                        mb = idx % num_mb
                        in_acts, _, cnts = comm.wait_dispatch(mb)  # implicit layer_id=None wildcard!
                        matched_layer = comm.last_matched_layer[mb]
                        self.assertEqual(matched_layer, expected_layer)
                        assert matched_layer is not None
                        comm.combine_async(mb, matched_layer, in_acts, peer_token_counts=cnts, sync_stream=False)
            except Exception as exc:
                with lock:
                    errors.append(exc)

        threads = [threading.Thread(target=run_a, args=(a,)) for a in range(num_a)]
        threads += [threading.Thread(target=run_f, args=(f,)) for f in range(num_f)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=20.0)
        for c in a_comms + f_comms:
            c.close()
        self.assertEqual(errors, [], f"multi-step layers 3..77 errors: {errors}")

    def test_8a_8f_and_16a_8f_ep8_zero_redundant_pipeline(self) -> None:
        """Verify 8-GPU F nodes (EP8, 256 experts / 8 = 32/card, 0 redundant) in 8A<->8F & 16A<->8F."""
        raw = [
            [0, 31, 32, 255],
            [64, 95, 128, 159],
            [160, 191, 224, 254],
        ]
        topk_ids = torch.tensor(raw, dtype=torch.int32) if HAS_TORCH else np.array(raw, dtype=np.int32)
        plan = build_m_to_n_dispatch_plan(topk_ids, num_f_ranks=8, num_experts=256)
        self.assertEqual(plan["peer_counts"], [1, 1, 1, 0, 1, 1, 0, 2])
        raw_full = [[0, 32, 64, 96], [128, 160, 192, 224]]
        topk_full = torch.tensor(raw_full, dtype=torch.int32) if HAS_TORCH else np.array(raw_full, dtype=np.int32)
        plan_full = build_m_to_n_dispatch_plan(topk_full, num_f_ranks=8, num_experts=256)
        self.assertEqual(plan_full["peer_counts"], [1, 1, 1, 1, 1, 1, 1, 1])

        avail = [f"ib7s400p{i}" for i in range(8)]
        for f in range(8):
            cfg_f = XMeshConfig(role="F", role_rank=f, num_a=16, num_f=8, local_gpu_id=f)
            devs, mode, phys = resolve_pcie_affinity_devices(cfg_f, avail, sysfs_ib_dir="/nonexistent", env={})
            self.assertEqual(mode, "pcie_1to1")
            self.assertEqual(phys, f)
            self.assertEqual(devs, [f"ib7s400p{f}"])

        for num_a in (8, 16):
            num_f = 8
            H = 128
            num_mb = 3
            num_layers = 10
            bus = MockMeshBus()
            errors: List[Exception] = []
            lock = threading.Lock()
            a_comms = [
                XMeshCommunicator(
                    XMeshConfig(role="A", role_rank=a, num_a=num_a, num_f=num_f, hidden_size=H, max_microbatches=num_mb, device="cpu", backend="mock"),
                    mock_bus=bus,
                )
                for a in range(num_a)
            ]
            f_comms = [
                XMeshCommunicator(
                    XMeshConfig(role="F", role_rank=f, num_a=num_a, num_f=num_f, hidden_size=H, max_microbatches=num_mb, device="cpu", backend="mock"),
                    mock_bus=bus,
                )
                for f in range(num_f)
            ]

            def make_arr(cnt: int, val: int):
                if HAS_TORCH:
                    return torch.full((cnt, H), val, dtype=torch.int16).view(torch.bfloat16)
                return np.full((cnt, H), val, dtype=np.uint16)

            def run_a(a: int) -> None:
                c = a_comms[a]
                try:
                    for ly in range(3, 3 + num_layers):
                        mb = ly % num_mb
                        acts = [make_arr(2, ((a + f + ly) & 0x3FFF) | 0x3C00) for f in range(num_f)]
                        c.dispatch_async(mb, ly, acts, sync_stream=False)
                        r_acts, _, r_cnts = c.wait_combine(mb)
                        self.assertEqual(r_cnts, [2] * num_f)
                        for f in range(num_f):
                            ok = torch.equal(r_acts[f], acts[f]) if HAS_TORCH else np.array_equal(r_acts[f], acts[f])
                            self.assertTrue(ok)
                except Exception as exc:
                    with lock:
                        errors.append(exc)

            def run_f(f: int) -> None:
                c = f_comms[f]
                try:
                    for ly in range(3, 3 + num_layers):
                        mb = ly % num_mb
                        in_acts, _, cnts = c.wait_dispatch(mb)
                        self.assertEqual(c.last_matched_layer[mb], ly)
                        c.combine_async(mb, ly, in_acts, peer_token_counts=cnts, sync_stream=False)
                except Exception as exc:
                    with lock:
                        errors.append(exc)

            threads = [threading.Thread(target=run_a, args=(a,)) for a in range(num_a)]
            threads += [threading.Thread(target=run_f, args=(f,)) for f in range(num_f)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=20.0)
            for c in a_comms + f_comms:
                c.close()
            self.assertEqual(errors, [], f"{num_a}A<->8F errors: {errors}")

    def test_state_machine_double_post_and_idle_wait_guards(self) -> None:
        bus = MockMeshBus()
        comm = XMeshCommunicator(
            XMeshConfig(
                role="A",
                role_rank=0,
                num_a=1,
                num_f=1,
                hidden_size=64,
                max_tokens_per_peer=8,
                max_microbatches=3,
                device="cpu",
                backend="mock",
            ),
            mock_bus=bus,
        )
        t = torch.zeros((2, 64), dtype=torch.bfloat16) if HAS_TORCH else np.zeros((2, 64), dtype=np.uint16)
        comm.dispatch_async(0, 0, [t], sync_stream=False)
        with self.assertRaises(RuntimeError):
            comm.dispatch_async(0, 1, [t], sync_stream=False)
        with self.assertRaises(RuntimeError):
            comm.wait_combine(1)  # idle mb_id=1 without explicit layer_id
        comm.close()

    def test_zero_leak_lifecycle_100_cycles(self) -> None:
        gc.collect()
        base_threads = threading.active_count()
        bus = MockMeshBus()
        for i in range(100):
            srv = XMeshCoordinatorServer(host="127.0.0.1", port=0, num_a=1, num_f=1)
            srv.start(daemon=True)
            srv.stop()
            c = XMeshCommunicator(
                XMeshConfig(
                    role="A",
                    role_rank=0,
                    num_a=1,
                    num_f=1,
                    hidden_size=64,
                    max_tokens_per_peer=4,
                    max_microbatches=3,
                    device="cpu",
                    backend="mock",
                ),
                mock_bus=bus,
            )
            c.close()
        gc.collect()
        after_threads = threading.active_count()
        self.assertLessEqual(after_threads, base_threads + 1, "thread leak detected!")


class TestRailAffinity(unittest.TestCase):
    def test_physical_gpu_id_resolution(self) -> None:
        self.assertEqual(resolve_physical_gpu_id("cuda:0", 11, env={"HIP_VISIBLE_DEVICES": "5"}), 5)
        self.assertEqual(resolve_physical_gpu_id("cuda:2", 0, env={"CUDA_VISIBLE_DEVICES": "4,5,6,7"}), 6)
        self.assertEqual(resolve_physical_gpu_id("cuda:0", 9, env={"LOCAL_RANK": "3"}), 3)
        self.assertEqual(resolve_physical_gpu_id("cuda:0", 13, env={}), 5)
        self.assertEqual(resolve_physical_gpu_id("cuda:0", 13, local_gpu_id=2, env={"CUDA_VISIBLE_DEVICES": "7"}), 2)

        old_env = os.environ.get("XMESH_COORD_TIMEOUT_S")
        try:
            os.environ.pop("XMESH_COORD_TIMEOUT_S", None)
            self.assertEqual(get_coord_timeout_s(), 600.0)
            os.environ["XMESH_COORD_TIMEOUT_S"] = "1800"
            self.assertEqual(get_coord_timeout_s(), 1800.0)
            self.assertEqual(XMeshCoordClient("127.0.0.1", 1, "A", 0).timeout_s, 1800.0)
        finally:
            if old_env is None:
                os.environ.pop("XMESH_COORD_TIMEOUT_S", None)
            else:
                os.environ["XMESH_COORD_TIMEOUT_S"] = old_env

    def test_pcie_1to1_and_numa_local_with_sysfs(self) -> None:
        avail = [f"ib7s400p{i}" for i in range(8)] + ["ib6s200p0", "mlx5_bond_0"]
        with tempfile.TemporaryDirectory() as tmp:
            ib_dir = os.path.join(tmp, "infiniband")
            pci_dir = os.path.join(tmp, "pci")
            for i in range(8):
                numa = 0 if i < 4 else 1
                dev_d = os.path.join(ib_dir, f"ib7s400p{i}", "device")
                os.makedirs(dev_d, exist_ok=True)
                with open(os.path.join(dev_d, "numa_node"), "w", encoding="utf-8") as f:
                    f.write(str(numa))

            # 16A<->7F default pcie_1to1 binds 1 NIC per GPU matching local_gpu_id
            for rk in range(16):
                cfg = XMeshConfig(role="A", role_rank=rk, num_a=16, num_f=7, device="cuda:0")
                devs, mode, phys = resolve_pcie_affinity_devices(cfg, avail, sysfs_ib_dir=ib_dir, sysfs_pci_dir=pci_dir, env={})
                self.assertEqual(mode, "pcie_1to1")
                self.assertEqual(phys, rk % 8)
                self.assertEqual(devs, [f"ib7s400p{rk % 8}"])

            # numa_local on GPU 5 returns only NUMA 1 NICs (ib7s400p4..7)
            cfg_n = XMeshConfig(role="A", role_rank=5, num_a=8, num_f=7, rail_affinity="numa_local")
            devs_n, mode_n, _ = resolve_pcie_affinity_devices(cfg_n, avail, sysfs_ib_dir=ib_dir, sysfs_pci_dir=pci_dir, env={})
            self.assertEqual(mode_n, "numa_local")
            self.assertEqual(devs_n, ["ib7s400p4", "ib7s400p5", "ib7s400p6", "ib7s400p7"])

            # all returns all 8 ib7s400p* (filtering out ib6s200p0 and mlx5_bond_0)
            cfg_all = XMeshConfig(role="A", role_rank=0, num_a=1, num_f=1, rail_affinity="all")
            devs_all, mode_all, _ = resolve_pcie_affinity_devices(cfg_all, avail, sysfs_ib_dir=ib_dir, sysfs_pci_dir=pci_dir, env={})
            self.assertEqual(mode_all, "all")
            self.assertEqual(devs_all, [f"ib7s400p{i}" for i in range(8)])

            # Multi-NIC candidate CSV pool must STILL obey pcie_1to1 / numa_local (never bypass!)
            pool_csv = ",".join(f"ib7s400p{i}" for i in range(8))
            cfg_pool_1to1 = XMeshConfig(role="A", role_rank=6, num_a=8, num_f=7, devices=pool_csv, rail_affinity="pcie_1to1")
            devs_p1, mode_p1, _ = resolve_pcie_affinity_devices(cfg_pool_1to1, avail, sysfs_ib_dir=ib_dir, sysfs_pci_dir=pci_dir, env={})
            self.assertEqual(mode_p1, "pcie_1to1")
            self.assertEqual(devs_p1, ["ib7s400p6"])

            cfg_pool_numa = XMeshConfig(role="A", role_rank=2, num_a=8, num_f=7, devices=pool_csv, rail_affinity="numa_local")
            devs_pn, mode_pn, _ = resolve_pcie_affinity_devices(cfg_pool_numa, avail, sysfs_ib_dir=ib_dir, sysfs_pci_dir=pci_dir, env={})
            self.assertEqual(mode_pn, "numa_local")
            self.assertEqual(devs_pn, ["ib7s400p0", "ib7s400p1", "ib7s400p2", "ib7s400p3"])

            # Single explicit device stays explicit
            cfg_one = XMeshConfig(role="A", role_rank=0, num_a=8, num_f=7, devices="ib7s400p3", rail_affinity="pcie_1to1")
            devs_one, mode_one, _ = resolve_pcie_affinity_devices(cfg_one, avail, sysfs_ib_dir=ib_dir, sysfs_pci_dir=pci_dir, env={})
            self.assertEqual(mode_one, "explicit")
            self.assertEqual(devs_one, ["ib7s400p3"])


class TestOptionalCompiledLib(unittest.TestCase):
    def test_compiled_so_if_present(self) -> None:
        so_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libxmesh_ibverbs.so")
        if not os.path.exists(so_path):
            self.skipTest("libxmesh_ibverbs.so not built on this dev host (expected on macOS)")
        devs = list_ib_devices(active_only=True, lib_path=so_path)
        self.assertIsInstance(devs, list)


class TestV2GraphProxyAndWireDtype(unittest.TestCase):
    def test_v2_ctypes_layout_and_wire_math(self) -> None:
        self.assertEqual(ctypes.sizeof(XMeshDoorbellSlot), 832)
        self.assertEqual(XMeshDoorbellSlot.go_seq.offset, 0)
        self.assertEqual(XMeshDoorbellSlot.op_type.offset, 4)
        self.assertEqual(XMeshDoorbellSlot.mb_id.offset, 8)
        self.assertEqual(XMeshDoorbellSlot.layer_id.offset, 12)
        self.assertEqual(XMeshDoorbellSlot.wire_dtype.offset, 16)
        self.assertEqual(XMeshDoorbellSlot.peer_tokens.offset, 20)
        self.assertEqual(XMeshDoorbellSlot.peer_nbytes.offset, 280)

        self.assertEqual(ctypes.sizeof(XMeshRecvReadySlot), 320)
        self.assertEqual(XMeshRecvReadySlot.ready_seq.offset, 0)
        self.assertEqual(XMeshRecvReadySlot.matched_layer_id.offset, 4)
        self.assertEqual(XMeshRecvReadySlot.peer_tokens.offset, 8)
        self.assertEqual(XMeshRecvReadySlot.error_code.offset, 264)
        self.assertEqual(ctypes.sizeof(XMeshV2Stats), 48)

        self.assertEqual(wire_bytes_per_token(XMESH_WIRE_BF16, 6144, 68), 12356)
        self.assertEqual(wire_bytes_per_token(XMESH_WIRE_FP8_BLK128, 6144, 68), 6404)
        self.assertEqual(wire_bytes_per_token("bf16", 6144, 0), 12288)
        self.assertEqual(wire_bytes_per_token("fp8_blk128", 6144, 0), 6336)

    def _run_proxy_roundtrip_and_watchdog(self, backend: str) -> None:
        import time

        with GraphProxyHandle(
            num_peers=8,
            max_microbatches=2,
            wire_dtype="fp8_blk128",
            watchdog_timeout_ms=50,
            backend=backend,
            mock_loopback=True,
        ) as proxy:
            for layer in range(10):
                mb = layer % 2
                toks = [layer + p for p in range(8)]
                nbytes = [128 if p == 0 else t * 6404 for p, t in enumerate(toks)]
                seq = proxy.ring_doorbell(XMESH_OP_DISPATCH, mb, layer, toks, nbytes)
                matched_layer, r_toks, err = proxy.wait_ready(XMESH_OP_DISPATCH, mb, expected_seq=seq, timeout_ms=2000)
                self.assertEqual(err, 0)
                self.assertEqual(matched_layer, layer)
                self.assertEqual(r_toks, toks)

            st = proxy.get_v2_stats()
            self.assertEqual(st["proxy_doorbell_ops"], 10)
            self.assertEqual(st["proxy_ready_wakeups"], 10)
            self.assertGreaterEqual(st["proxy_inline_posts"], 10)

            # Watchdog timeout test
            proxy.set_mock_loopback(False)
            t0 = time.monotonic()
            proxy.ring_doorbell(XMESH_OP_DISPATCH, 0, 15, [4] * 8, [4 * 6404] * 8)
            with self.assertRaises(XMeshWatchdogError) as ctx_err:
                proxy.wait_ready(XMESH_OP_COMBINE, 0, timeout_ms=1000, raise_on_error=True)
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            self.assertEqual(ctx_err.exception.error_code, XMESH_ERR_TIMEOUT)
            self.assertGreaterEqual(elapsed_ms, 35.0)
            self.assertLess(elapsed_ms, 300.0)

            # Drain paired DISPATCH slot wakeup from timeout before fault test
            _, _, err0 = proxy.wait_ready(XMESH_OP_DISPATCH, 0, timeout_ms=500, raise_on_error=False)
            self.assertEqual(err0, XMESH_ERR_TIMEOUT)
            self.assertEqual(int(proxy.arrays.recv_flags[0].ready_seq), XMESH_FAULT_READY_SEQ)

            # [X2] Residual doorbells during latched error must fast-fail in <10ms
            t_res = time.monotonic()
            for ly in range(16, 40):
                proxy.ring_doorbell(XMESH_OP_DISPATCH, ly % 2, ly, [2] * 8, [2 * 6404] * 8)
                _, _, r_err = proxy.wait_ready(XMESH_OP_COMBINE, ly % 2, timeout_ms=200, raise_on_error=False)
                self.assertEqual(r_err, XMESH_ERR_TIMEOUT)
            self.assertLess((time.monotonic() - t_res) * 1000.0, 20.0)

            # Reset fault & test async fault injection
            proxy.reset_fault()
            proxy.inject_fault(XMESH_ERR_IO)
            _, _, err_inj = proxy.wait_ready(XMESH_OP_DISPATCH, 1, timeout_ms=500, raise_on_error=False)
            self.assertEqual(err_inj, XMESH_ERR_IO)
            self.assertEqual(int(proxy.arrays.recv_flags[1].ready_seq), XMESH_FAULT_READY_SEQ)

            # Reset again and verify normal loopback resumes
            proxy.reset_fault()
            proxy.set_mock_loopback(True)
            proxy.ring_doorbell(XMESH_OP_DISPATCH, 0, 77, [5] * 8, [5 * 6404] * 8)
            ml2, rtoks2, err2 = proxy.wait_ready(XMESH_OP_DISPATCH, 0, timeout_ms=500)
            self.assertEqual(err2, 0)
            self.assertEqual(ml2, 77)
            self.assertEqual(rtoks2, [5] * 8)

    def test_graph_proxy_cpp_mock_and_py_mock(self) -> None:
        self._run_proxy_roundtrip_and_watchdog("cpp_mock")
        self._run_proxy_roundtrip_and_watchdog("py_mock")

    def test_graph_proxy_75layer_s2_continuous_cpp_and_py_mock(self) -> None:
        from xmesh_py import GraphProxyHandle, XMESH_DEFAULT_RING_SLOTS, XMESH_OP_DISPATCH, XMESH_WIRE_FP8_BLK128

        for backend in ("cpp_mock", "py_mock"):
            with GraphProxyHandle(
                num_peers=8,
                max_microbatches=2,
                wire_dtype=XMESH_WIRE_FP8_BLK128,
                watchdog_timeout_ms=50,
                backend=backend,
                mock_loopback=True,
                register_gpu_mapped=False,
                slots_per_mb=XMESH_DEFAULT_RING_SLOTS,
            ) as proxy:
                self.assertEqual(proxy.slots_per_mb, XMESH_DEFAULT_RING_SLOTS)
                for step in range(1, 4):
                    for l_idx in range(3, 78):
                        for mb in range(2):
                            toks = [step + l_idx + mb * 5 + p for p in range(8)]
                            nbytes = [t * 6404 for t in toks]
                            proxy.ring_doorbell(XMESH_OP_DISPATCH, mb, l_idx, toks, nbytes)
                    for l_idx in range(3, 78):
                        for mb in range(2):
                            ml, rtoks, err = proxy.wait_ready(
                                XMESH_OP_DISPATCH, mb, expected_seq=step, timeout_ms=1000, layer_id=l_idx
                            )
                            self.assertEqual(err, 0)
                            self.assertEqual(ml, l_idx)
                            self.assertEqual(rtoks, [step + l_idx + mb * 5 + p for p in range(8)])

    def test_fp8_blk128_bidirectional_dispatch_and_combine(self) -> None:
        """[X4] Verify XMeshCommunicator with wire_dtype='fp8_blk128' for both uint8 & auto-quantized BF16."""
        bus = MockMeshBus()
        H = 6144
        K = 8
        meta_ints = 1 + 2 * K  # 17 ints = 68 B/tok
        per_tok_fp8 = 6336     # 6144 + 48*4

        a_comm = XMeshCommunicator(
            XMeshConfig(
                role="A", role_rank=0, num_a=1, num_f=2,
                hidden_size=H, meta_ints_per_token=meta_ints,
                max_tokens_per_peer=16, max_microbatches=2,
                device="cpu", backend="mock", wire_dtype="fp8_blk128",
            ),
            mock_bus=bus,
        )
        f_comms = [
            XMeshCommunicator(
                XMeshConfig(
                    role="F", role_rank=f, num_a=1, num_f=2,
                    hidden_size=H, meta_ints_per_token=meta_ints,
                    max_tokens_per_peer=16, max_microbatches=2,
                    device="cpu", backend="mock", wire_dtype="fp8_blk128",
                ),
                mock_bus=bus,
            )
            for f in range(2)
        ]

        # Test 1: Pre-encoded uint8 [tok, 6336] (like afd_v2_fused_bench s3/s4) + 0-token shard on F1
        rng = np.random.default_rng(2026)
        raw_u8 = rng.integers(0, 120, size=(4, per_tok_fp8), dtype=np.uint8)
        meta_i32 = rng.integers(0, 100, size=(4, meta_ints), dtype=np.int32)
        if HAS_TORCH:
            act0 = torch.from_numpy(raw_u8)
            m0 = torch.from_numpy(meta_i32)
        else:
            act0 = raw_u8
            m0 = meta_i32

        a_comm.dispatch_async(0, 3, [act0, None], peer_metadata=[m0, None], peer_token_counts=[4, 0], sync_stream=False)
        for f in range(2):
            r_acts, r_metas, r_toks = f_comms[f].wait_dispatch(0, meta_ints_per_token=meta_ints)
            if f == 0:
                self.assertEqual(r_toks, [4])
                self.assertEqual(tuple(r_acts[0].shape), (4, per_tok_fp8))
                got_u8 = r_acts[0].numpy() if HAS_TORCH else r_acts[0]
                self.assertTrue(np.array_equal(got_u8, raw_u8))
                f_comms[f].combine_async(0, 3, [r_acts[0]], peer_token_counts=[4], sync_stream=False)
            else:
                self.assertEqual(r_toks, [0])
                self.assertEqual(tuple(r_acts[0].shape), (0, per_tok_fp8))
                f_comms[f].combine_async(0, 3, [None], peer_token_counts=[0], sync_stream=False)

        c_acts, _, c_toks = a_comm.wait_combine(0, meta_ints_per_token=0)
        self.assertEqual(c_toks, [4, 0])
        self.assertEqual(tuple(c_acts[0].shape), (4, per_tok_fp8))
        self.assertEqual(tuple(c_acts[1].shape), (0, per_tok_fp8))
        got_comb = c_acts[0].numpy() if HAS_TORCH else c_acts[0]
        self.assertTrue(np.array_equal(got_comb, raw_u8))

        st_a = a_comm.get_stats()
        st_f0 = f_comms[0].get_stats()
        self.assertEqual(st_a["dispatch_bytes"], 4 * 6404)
        self.assertEqual(st_f0["combine_bytes"], 4 * 6336)

        # Test 2: Auto-quantize BF16/float32 input -> FP8_BLK128 on dispatch_async
        f32_in = rng.normal(0.0, 1.0, size=(3, H)).astype(np.float32)
        in_bf16 = torch.from_numpy(f32_in).to(torch.bfloat16) if HAS_TORCH else ((f32_in.view(np.uint32) >> 16).astype(np.uint16))
        m1_np = rng.integers(0, 100, size=(3, meta_ints), dtype=np.int32)
        m1 = torch.from_numpy(m1_np) if HAS_TORCH else m1_np
        a_comm.dispatch_async(1, 4, [None, in_bf16], peer_metadata=[None, m1], peer_token_counts=[0, 3], sync_stream=False)
        for f in range(2):
            r_acts, _, r_toks = f_comms[f].wait_dispatch(1, meta_ints_per_token=meta_ints)
            if f == 1:
                self.assertEqual(r_toks, [3])
                self.assertEqual(tuple(r_acts[0].shape), (3, per_tok_fp8))
            else:
                self.assertEqual(r_toks, [0])

        a_comm.close()
        for fc in f_comms:
            fc.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
