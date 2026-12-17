#!/usr/bin/env python3
"""Round 9 Unit Tests: Reverse Overlay v2 (Mode A/B), 2x-6x Independent DP8 ControlMux,
PD Proxy Prefix Affinity, sitecustomize R9 hooks, and 40-56 GPU Cell Templates.
"""
from __future__ import annotations

import ast
import asyncio
import importlib.util
import json
import os
import py_compile
import re
import subprocess
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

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
OVERLAYS_DIR = str(E2E_ROOT / "overlay")
SCRIPTS_DIR = str(E2E_ROOT / "bridge" / "e2e")
for _p in (BRIDGE_V2_DIR, XMESH_V2_DIR, KERNELS_DIR, OVERLAYS_DIR, SCRIPTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mooncake_cross_vendor_reverse_overlay_v2 as rev_v2  # noqa: E402
import pd_proxy  # noqa: E402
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
    IndependentAGroupControlMux,
    LookaheadControlEnvelope,
    XMeshAFDConnectorV2,
    XMeshAFDControlPlaneV2,
)
from xmesh_py import MockMeshBus  # noqa: E402

_sc_spec = importlib.util.spec_from_file_location(
    "xmesh_sitecustomize_r9", str(Path(BRIDGE_V2_DIR) / "sitecustomize.py")
)
assert _sc_spec is not None and _sc_spec.loader is not None
sitecustomize = importlib.util.module_from_spec(_sc_spec)
_sc_spec.loader.exec_module(sitecustomize)


def _cos_sim(a: "torch.Tensor", b: "torch.Tensor") -> float:
    af = a.reshape(-1).double()
    bf = b.reshape(-1).double()
    denom = float(af.norm() * bf.norm())
    if denom == 0.0:
        return 1.0 if torch.equal(af, bf) else 0.0
    return max(-1.0, min(1.0, float(torch.dot(af, bf) / denom)))


def _decode_indexer_fnuz(buf: "torch.Tensor", block_size: int, head_dim: int = 128) -> "torch.Tensor":
    """Decode ROCm SHUFFLE+FNUZ [N, B, D+4] uint8 cache into float32 [N, B, D]."""
    n = int(buf.shape[0])
    val_len = block_size * head_dim
    flat = buf.reshape(n, -1).cpu()
    vals = flat[:, :val_len]
    if block_size > 1:
        vals = (
            vals.reshape(n, block_size // 16, head_dim // 16, 16, 16)
            .transpose(-3, -2)
            .reshape(n, val_len)
        )
    # Decode FNUZ bytes in pure torch/int32
    u = vals.to(torch.int32)
    sign = torch.where((u & 0x80) != 0, -1.0, 1.0)
    exp = (u >> 3) & 0x0F
    mant = u & 0x07
    sub = sign * (mant.float() / 8.0) * (2.0**-7)
    norm = sign * (1.0 + mant.float() / 8.0) * torch.pow(2.0, exp.float() - 8.0)
    decoded = torch.where(exp == 0, torch.where(mant == 0, torch.zeros_like(sub), sub), norm)
    decoded = torch.where(u == 0x80, torch.zeros_like(decoded), decoded)
    scales = flat[:, val_len:].contiguous().view(torch.float32)
    return (decoded.reshape(n, block_size, head_dim) * scales.unsqueeze(-1)).float()


def _decode_indexer_fn(buf: "torch.Tensor", block_size: int, head_dim: int = 128) -> "torch.Tensor":
    """Decode CUDA NORMAL+FN [N, B, D+4] uint8 cache into float32 [N, B, D]."""
    n = int(buf.shape[0])
    val_len = block_size * head_dim
    flat = buf.reshape(n, -1).cpu()
    u = flat[:, :val_len].to(torch.int32)
    sign = torch.where((u & 0x80) != 0, -1.0, 1.0)
    exp = (u >> 3) & 0x0F
    mant = u & 0x07
    sub = sign * (mant.float() / 8.0) * (2.0**-6)
    norm = sign * (1.0 + mant.float() / 8.0) * torch.pow(2.0, exp.float() - 7.0)
    decoded = torch.where(exp == 0, torch.where(mant == 0, torch.zeros_like(sub), sub), norm)
    decoded = torch.where((u == 0x7F) | (u == 0xFF), torch.zeros_like(decoded), decoded)
    scales = flat[:, val_len:].contiguous().view(torch.float32)
    return (decoded.reshape(n, block_size, head_dim) * scales.unsqueeze(-1)).float()


class TestRound9KVAndDP8(unittest.TestCase):
    def test_01_compile_all_r9_python_and_shell(self) -> None:
        for pyf in sorted(E2E_ROOT.rglob("*.py")):
            if pyf.name.startswith("._"):
                continue
            py_compile.compile(str(pyf), doraise=True)
        for shf in sorted((E2E_ROOT / "bridge" / "e2e").glob("*.sh")):
            res = subprocess.run(["bash", "-n", str(shf)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, msg=f"{shf}: {res.stderr}")

    def test_02_reverse_overlay_v2_ast_zero_decode_sync(self) -> None:
        src = (Path(OVERLAYS_DIR) / "mooncake_cross_vendor_reverse_overlay_v2.py").read_text(
            encoding="utf-8"
        )
        tree = ast.parse(src)

        def _find_func(node: ast.AST, name: str) -> ast.FunctionDef | None:
            for child in ast.walk(node):
                if isinstance(child, ast.FunctionDef) and child.name == name:
                    return child
            return None

        gf_node = _find_func(tree, "wrapped_get_finished_v2")
        launch_node = _find_func(tree, "launch_async_reverse_conversion")
        self.assertIsNotNone(gf_node)
        self.assertIsNotNone(launch_node)
        assert gf_node is not None and launch_node is not None

        for fn_name, fn_node in (
            ("wrapped_get_finished_v2", gf_node),
            ("launch_async_reverse_conversion", launch_node),
        ):
            for node in ast.walk(fn_node):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    self.assertNotEqual(
                        node.func.attr,
                        "synchronize",
                        msg=f"{fn_name} must NEVER call synchronize()",
                    )
                    if fn_name == "wrapped_get_finished_v2":
                        self.assertNotEqual(
                            node.func.attr,
                            "wait_stream",
                            msg="wrapped_get_finished_v2 must NEVER call wait_stream()",
                        )

    def test_03_reverse_overlay_v2_nonblocking_event_query_hold_release(self) -> None:
        rev_v2.reset_conversion_stats_v2()

        class _ToggleEvent:
            def __init__(self) -> None:
                self.ready = False

            def query(self) -> bool:
                return self.ready

            def elapsed_time(self, other: object) -> float:
                _ = other
                return 1.25

        toggle_ev = _ToggleEvent()

        class _FakeWorker:
            is_kv_consumer = True

            def __init__(self) -> None:
                self._finished_queue: list[set[str]] = []

            def process_pulling_result(self, response, pull_metas) -> None:
                for rid in response.ok_reqs:
                    pm = pull_metas[rid]
                    pm.pull_tasks_count -= 1
                    if pm.pull_tasks_count == 0:
                        self._finished_queue.append({pm.d_req_id})

            def get_finished(self):
                if self._finished_queue:
                    return set(), self._finished_queue.pop(0)
                return set(), set()

        orig_launch = rev_v2.launch_async_reverse_conversion

        def _mock_launch(worker, req_id, local_block_ids_by_group, **kwargs):
            _ = (worker, local_block_ids_by_group, kwargs)
            return rev_v2.AsyncConversionHandle(
                req_id=str(req_id),
                done_event=toggle_ev,
                start_event=toggle_ev,
                enqueued_at=time.perf_counter(),
                indexer_blocks=22 * 4,
                mla_blocks=79 * 4,
                kernel_launches=2,
            )

        rev_v2.launch_async_reverse_conversion = _mock_launch  # type: ignore[assignment]
        try:
            old_prod = os.environ.pop("MOONCAKE_REVERSE_CONVERT_ON_PRODUCER", None)
            try:
                rev_v2.install_mooncake_cross_vendor_reverse_overlay_v2(_FakeWorker)
                w = _FakeWorker()
                pm = SimpleNamespace(
                    d_req_id="req-async-1",
                    pull_tasks_count=1,
                    failed=False,
                    local_block_ids=[[1, 2, 3, 4]],
                )
                resp = SimpleNamespace(ok_reqs=["req-async-1"])
                w.process_pulling_result(resp, {"req-async-1": pm})

                # While event is not ready, get_finished holds req back non-blockingly (<0.5ms)
                _, rec1 = w.get_finished()
                self.assertEqual(rec1, set())
                _, rec2 = w.get_finished()
                self.assertEqual(rec2, set())

                # Once event.query() becomes True, next poll releases req exactly once
                toggle_ev.ready = True
                _, rec3 = w.get_finished()
                self.assertEqual(rec3, {"req-async-1"})
                _, rec4 = w.get_finished()
                self.assertEqual(rec4, set())

                st = rev_v2.get_conversion_stats_v2()
                self.assertEqual(st["converted_requests"], 1)
                self.assertEqual(st["launches_per_req"], 2.0)
                self.assertEqual(st["sync_calls_on_decode_thread"], 0)
                self.assertLess(st["max_decode_poll_ms"], 1.0)
            finally:
                if old_prod is not None:
                    os.environ["MOONCAKE_REVERSE_CONVERT_ON_PRODUCER"] = old_prod
        finally:
            rev_v2.launch_async_reverse_conversion = orig_launch  # type: ignore[assignment]

    def test_04_reverse_overlay_v2_gate0_accuracy_and_launches(self) -> None:
        if not HAS_TORCH:
            self.skipTest("PyTorch not installed")
        from indexer_fnuz_to_fn_v2 import (
            FN_TO_FNUZ_LUT,
            shuffle_and_convert_indexer_fn_to_fnuz_torch,
        )

        dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        num_blocks = 8
        block_size = 64
        selected_ids = [1, 3, 5, 6]

        torch.manual_seed(42)
        caches: dict[str, torch.Tensor] = {}
        ref_idx: dict[str, torch.Tensor] = {}
        ref_mla: dict[str, torch.Tensor] = {}
        specs: dict[str, SimpleNamespace] = {}

        for l_idx in range(22):
            name = f"layer.{l_idx}.indexer.k_cache"
            raw = torch.randint(0, 256, (num_blocks, block_size, 132), dtype=torch.uint8, device=dev)
            raw.reshape(num_blocks, -1)[:, block_size * 128 :] = (
                torch.full((num_blocks, block_size), 1.5, dtype=torch.float32, device=dev)
                .view(torch.uint8)
                .reshape(num_blocks, block_size * 4)
            )
            caches[name] = raw.clone()
            ref = raw.clone()
            shuffle_and_convert_indexer_fn_to_fnuz_torch(ref, selected_ids)
            ref_idx[name] = ref
            specs[name] = SimpleNamespace(cache_role="INDEXER", head_size=132)

        for l_idx in range(79):
            name = f"layer.{l_idx}.mla.kv_cache"
            raw = torch.randint(0, 256, (num_blocks, block_size, 576), dtype=torch.uint8, device=dev)
            caches[name] = raw.clone()
            lut_t = torch.tensor(FN_TO_FNUZ_LUT, dtype=torch.uint8, device=dev)
            ref = raw.clone()
            idx_t = torch.tensor(selected_ids, dtype=torch.long, device=dev)
            ref[idx_t] = lut_t[ref[idx_t].long()]
            ref_mla[name] = ref
            specs[name] = SimpleNamespace(cache_role="MLA", cache_dtype_str="fp8_e4m3")

        worker = SimpleNamespace(device_kv_caches=caches, _layer_specs=specs)
        handle = rev_v2.launch_async_reverse_conversion(
            worker, "req-gate0", [selected_ids], convert_mla_fp8=True
        )
        self.assertIsNotNone(handle)
        assert handle is not None
        self.assertLessEqual(handle.kernel_launches, 2)

        # Wait non-blockingly via query()
        t_start = time.monotonic()
        while not handle.poll():
            if time.monotonic() - t_start > 10.0:
                self.fail("Async conversion timed out")
            time.sleep(0.0005)

        for name, ref in ref_idx.items():
            self.assertTrue(torch.equal(caches[name].cpu(), ref.cpu()), msg=f"Bit mismatch on {name}")
            dec_actual = _decode_indexer_fnuz(caches[name][selected_ids], block_size)
            dec_ref = _decode_indexer_fnuz(ref[selected_ids], block_size)
            self.assertEqual(float((dec_actual - dec_ref).abs().max()), 0.0)
            self.assertAlmostEqual(_cos_sim(dec_actual, dec_ref), 1.0, places=6)
        for name, ref in ref_mla.items():
            self.assertTrue(torch.equal(caches[name].cpu(), ref.cpu()), msg=f"Bit mismatch on {name}")

    def test_05_reverse_overlay_v2_mode_b_producer_staging(self) -> None:
        if not HAS_TORCH:
            self.skipTest("PyTorch not installed")
        from indexer_fnuz_to_fn_v2 import (
            FN_TO_FNUZ_LUT,
            shuffle_and_convert_indexer_fn_to_fnuz_torch,
        )

        dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        torch.manual_seed(7)
        idx_orig = torch.randint(0, 256, (6, 64, 132), dtype=torch.uint8, device=dev)
        idx_orig.reshape(6, -1)[:, 64 * 128 :] = (
            torch.full((6, 64), 0.75, dtype=torch.float32, device=dev)
            .view(torch.uint8)
            .reshape(6, 64 * 4)
        )
        mla_orig = torch.randint(0, 256, (6, 64, 576), dtype=torch.uint8, device=dev)
        idx_snapshot = idx_orig.clone()
        mla_snapshot = mla_orig.clone()

        caches = {"l0.indexer": idx_orig, "l0.mla": mla_orig}
        specs = {
            "l0.indexer": SimpleNamespace(cache_role="INDEXER", head_size=132),
            "l0.mla": SimpleNamespace(cache_role="MLA", cache_dtype_str="fp8_e4m3"),
        }
        converter = rev_v2.ProducerStagingConverter(convert_mla_fp8=True)
        selected = [1, 4]
        res = converter.preconvert_blocks_to_copy(
            caches, selected, layer_specs=specs, sync_for_rdma=True
        )
        self.assertLessEqual(res.kernel_launches, 2)
        # Producer's original prefix-cache KV blocks MUST remain untouched!
        self.assertTrue(torch.equal(idx_orig, idx_snapshot))
        self.assertTrue(torch.equal(mla_orig, mla_snapshot))

        # Verify staging copy matches reference bit-for-bit
        idx_ref = idx_snapshot.clone()
        shuffle_and_convert_indexer_fn_to_fnuz_torch(idx_ref, selected)
        self.assertTrue(torch.equal(res.staging_caches[0].cpu(), idx_ref[selected].cpu()))

        lut_t = torch.tensor(FN_TO_FNUZ_LUT, dtype=torch.uint8, device=dev)
        mla_ref = lut_t[mla_snapshot[selected].long()]
        self.assertTrue(torch.equal(res.staging_caches[1].cpu(), mla_ref.cpu()))

        # Consumer Mode B skip -> 0.0 ms convert
        rev_v2.reset_conversion_stats_v2()

        class _FakeConsumer:
            is_kv_consumer = True

            def __init__(self) -> None:
                self._finished = []

            def process_pulling_result(self, response, pull_metas) -> None:
                for rid in response.ok_reqs:
                    pull_metas[rid].pull_tasks_count -= 1
                    self._finished.append({pull_metas[rid].d_req_id})

            def get_finished(self):
                return set(), self._finished.pop(0) if self._finished else set()

        rev_v2.install_mooncake_cross_vendor_reverse_overlay_v2(_FakeConsumer)
        c = _FakeConsumer()
        rev_v2.mark_req_preconverted_on_producer(c, ["req-mode-b"])
        pm = SimpleNamespace(
            d_req_id="req-mode-b", pull_tasks_count=1, failed=False, local_block_ids=[[0, 1]]
        )
        c.process_pulling_result(SimpleNamespace(ok_reqs=["req-mode-b"]), {"req-mode-b": pm})
        _, fin = c.get_finished()
        self.assertEqual(fin, {"req-mode-b"})
        st = rev_v2.get_conversion_stats_v2()
        self.assertEqual(st["converted_requests"], 0)
        self.assertEqual(st["preconverted_requests"], 1)

    def test_06_independent_a_group_control_mux_zero_hol_and_f0_arbitration(self) -> None:
        # Test G=4 independent A-group leaders + F=4 FFN ranks over real TCP loopback sockets
        num_g = 4
        num_f = 4
        group_servers: list[XMeshAFDControlPlaneV2] = []
        muxes: list[IndependentAGroupControlMux] = []
        endpoints: list[tuple[str, int]] = []

        class _FakeConn:
            def __init__(self, role: str, role_rank: int, group_id: int, gl_rank: int) -> None:
                self.afd_config = AFDConfig(role=role, num_attention_ranks=32, num_ffn_ranks=num_f)
                self.role_rank = role_rank
                self.attn_group_id = group_id
                self.num_attn_groups = num_g
                self.group_local_rank = gl_rank
                self.active_groups: list[int] = []

            def set_active_attn_group(self, g: int) -> None:
                self.active_groups.append(g)

        for g in range(num_g):
            cp = XMeshAFDControlPlaneV2(_FakeConn("attention", g * 8, g, 0))  # type: ignore[arg-type]
            group_servers.append(cp)

        for f in range(num_f):
            muxes.append(
                IndependentAGroupControlMux(
                    _FakeConn("ffn", f, 0, f),  # type: ignore[arg-type]
                    ffn_rank=f,
                    ffn_size=num_f,
                    arb_host="127.0.0.1",
                    arb_port=0,
                )
            )

        try:
            # Start group servers on ephemeral ports first
            server_threads: list[threading.Thread] = []
            ports_lock = threading.Lock()
            assigned_ports: dict[int, int] = {}

            def _run_srv(g_idx: int, srv: XMeshAFDControlPlaneV2) -> None:
                srv.start_endpoint(
                    host="127.0.0.1",
                    port=0,
                    ffn_size=num_f,
                    timeout_s=10.0,
                    attn_size=1,
                    local_expert_ids=None,
                    num_experts=16,
                )

            for g_idx, srv in enumerate(group_servers):
                t = threading.Thread(target=_run_srv, args=(g_idx, srv), daemon=True)
                t.start()
                server_threads.append(t)
                deadline = time.monotonic() + 5.0
                while srv.bound_port == 0 and t.is_alive() and time.monotonic() < deadline:
                    time.sleep(0.005)
                if srv.bound_port == 0:
                    raise RuntimeError("Group server failed to bind ephemeral loopback port")
                with ports_lock:
                    assigned_ports[g_idx] = srv.bound_port

            endpoints = [("127.0.0.1", assigned_ports[g]) for g in range(num_g)]
            for mux in muxes:
                mux._explicit_endpoints = list(endpoints)

            # Start F0 first so it binds arb_port, then F1..F3
            f_threads: list[threading.Thread] = []
            f0_t = threading.Thread(
                target=muxes[0].start_endpoint,
                kwargs={"host": "127.0.0.1", "port": 0, "ffn_size": num_f, "timeout_s": 10.0},
                daemon=True,
            )
            f0_t.start()
            f_threads.append(f0_t)
            deadline = time.monotonic() + 5.0
            while muxes[0].bound_arb_port == 0 and f0_t.is_alive() and time.monotonic() < deadline:
                time.sleep(0.005)
            if muxes[0].bound_arb_port == 0:
                raise RuntimeError("ControlMux F0 failed to bind ephemeral arb port")
            arb_port = muxes[0].bound_arb_port
            for f in range(1, num_f):
                muxes[f]._arb_port = arb_port
                muxes[f]._bound_arb_port = arb_port
                ft = threading.Thread(
                    target=muxes[f].start_endpoint,
                    kwargs={"host": "127.0.0.1", "port": 0, "ffn_size": num_f, "timeout_s": 10.0},
                    daemon=True,
                )
                ft.start()
                f_threads.append(ft)

            for t in server_threads + f_threads:
                t.join(timeout=10.0)
                self.assertFalse(t.is_alive())

            # Group 0 sends 4 steps while Groups 1..3 are completely silent -> ZERO HOL blocking!
            for s_id in range(4):
                pl = AFDControlPayload(
                    dp_metadata_list={0: AFDDPMetadata(num_tokens_across_dp_cpu=[8] * 8)}
                )
                group_servers[0].send_envelope(
                    LookaheadControlEnvelope(step_id=s_id, route_epoch=1, payload=pl, group_id=0)
                )

            f_traces: list[list[tuple[int, int]]] = [[] for _ in range(num_f)]

            def _recv_n(f_idx: int, count: int) -> None:
                for _ in range(count):
                    env = muxes[f_idx].recv_envelope()
                    f_traces[f_idx].append((env.group_id, env.step_id))

            rx_threads = [
                threading.Thread(target=_recv_n, args=(f, 4), daemon=True) for f in range(num_f)
            ]
            for rt in rx_threads:
                rt.start()
            for rt in rx_threads:
                rt.join(timeout=5.0)
                self.assertFalse(rt.is_alive())

            for f in range(num_f):
                self.assertEqual(f_traces[f], [(0, 0), (0, 1), (0, 2), (0, 3)])
            self.assertGreaterEqual(muxes[0].zero_hol_skips, 4)

            # Now Groups 2 and 3 send concurrently -> F0..F3 must agree on identical order
            for g in (2, 3):
                for s_id in range(3):
                    pl = AFDControlPayload(
                        dp_metadata_list={0: AFDDPMetadata(num_tokens_across_dp_cpu=[16] * 8)}
                    )
                    group_servers[g].send_envelope(
                        LookaheadControlEnvelope(step_id=s_id, route_epoch=1, payload=pl, group_id=g)
                    )

            rx_threads2 = [
                threading.Thread(target=_recv_n, args=(f, 6), daemon=True) for f in range(num_f)
            ]
            for rt in rx_threads2:
                rt.start()
            for rt in rx_threads2:
                rt.join(timeout=5.0)
                self.assertFalse(rt.is_alive())

            for f in range(1, num_f):
                self.assertEqual(f_traces[f], f_traces[0])
            self.assertEqual(len(f_traces[0]), 10)
            self.assertEqual(getattr(IndependentAGroupControlMux, "__abstractmethods__", frozenset()), frozenset())
            self.assertIsNone(muxes[0].send_dp_metadata_list(AFDControlPayload(dp_metadata_list={})))
        finally:
            for m in muxes:
                m.close()
            for s in group_servers:
                s.close()

    def test_07_connector_v2_2x_dp8_mock_bus_independent_step(self) -> None:
        if not HAS_TORCH:
            self.skipTest("PyTorch not installed")
        bus = MockMeshBus()
        h, e, k, inter = 256, 8, 2, 64
        num_g, g_size, num_f = 2, 8, 2

        def _make_cfg(role: str, g_id: int, ctrl_port: int, eps: list[str], arb_port: int):
            extra = {
                "coord_host": "127.0.0.1",
                "coord_port": 0,
                "control_host": "127.0.0.1",
                "control_port": ctrl_port,
                "backend": "mock",
                "device": "cpu",
                "graph_mode": False,
                "wire_dtype": "fp8_blk128",
                "hidden_size": h,
                "num_experts": e,
                "top_k": k,
                "max_tokens_per_peer": 32,
                "max_microbatches": 1,
                "enable_dynamic_eplb": False,
                "attn_group_id": g_id,
                "num_attn_groups": num_g,
                "attn_group_size": g_size,
                "attn_group_endpoints": eps,
                "ffn_arb_host": "127.0.0.1",
                "ffn_arb_port": arb_port,
            }
            afd_cfg = AFDConfig(
                connector="XMeshAFDConnectorV2",
                role=role,
                port=0,
                host="127.0.0.1",
                num_attention_ranks=num_g * g_size,
                num_ffn_ranks=num_f,
                connector_extra_config=extra,
            )
            vc = SimpleNamespace(
                model_config=SimpleNamespace(
                    hf_text_config=SimpleNamespace(
                        hidden_size=h,
                        n_routed_experts=e,
                        num_experts_per_tok=k,
                        routed_scaling_factor=2.5,
                    )
                ),
                scheduler_config=SimpleNamespace(max_num_batched_tokens=64),
                additional_config={"afd": {**afd_cfg.__dict__, "connector_extra_config": extra}},
            )
            return vc, afd_cfg

        # Pick free loopback ports cleanly
        import socket

        def _free_port() -> int:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", 0))
                return int(s.getsockname()[1])

        cp0, cp1, arb_p = _free_port(), _free_port(), _free_port()
        eps = [f"127.0.0.1:{cp0}", f"127.0.0.1:{cp1}"]

        a_conns: list[XMeshAFDConnectorV2] = []
        for g_id, cp in ((0, cp0), (1, cp1)):
            for lr in range(g_size):
                vc, afd_cfg = _make_cfg("attention", g_id, cp, eps, arb_p)
                a_conns.append(XMeshAFDConnectorV2(lr, lr, vc, afd_cfg, lr, mock_bus=bus))

        f_conns: list[XMeshAFDConnectorV2] = []
        local_experts: list[dict[int, FFNLocalExperts]] = []
        torch.manual_seed(11)
        for f in range(num_f):
            vc, afd_cfg = _make_cfg("ffn", 0, cp0, eps, arb_p)
            f_conns.append(XMeshAFDConnectorV2(f, f, vc, afd_cfg, f, mock_bus=bus))
            eids = tuple(range(f * (e // num_f), (f + 1) * (e // num_f)))
            w13 = torch.randn(len(eids), 2 * inter, h, dtype=torch.bfloat16) * 0.02
            w2 = torch.randn(len(eids), h, inter, dtype=torch.bfloat16) * 0.02
            local_experts.append({0: FFNLocalExperts(expert_ids=eids, weights=LocalExpertWeights(w13=w13, w2=w2))})

        try:
            init_threads = []
            for a_c in a_conns:
                init_threads.append(threading.Thread(target=a_c.init_afd_connector, daemon=True))
            # Start F0 slightly before F1 so arb server binds first
            t_f0 = threading.Thread(
                target=f_conns[0].init_afd_connector,
                kwargs={"moe_layer_indices": (0,), "local_experts": local_experts[0]},
                daemon=True,
            )
            t_f0.start()
            time.sleep(0.05)
            t_f1 = threading.Thread(
                target=f_conns[1].init_afd_connector,
                kwargs={"moe_layer_indices": (0,), "local_experts": local_experts[1]},
                daemon=True,
            )
            t_f1.start()
            for t in init_threads:
                t.start()
            for t in [t_f0, t_f1, *init_threads]:
                t.join(timeout=15.0)
                self.assertFalse(t.is_alive())

            # Verify global A ranks: group 0 -> 0..7, group 1 -> 8..15
            self.assertEqual([c.role_rank for c in a_conns[:8]], list(range(0, 8)))
            self.assertEqual([c.role_rank for c in a_conns[8:]], list(range(8, 16)))

            # Group 1 executes a step completely independently (Group 0 idle)
            pl_g1 = AFDControlPayload(dp_metadata_list={0: AFDDPMetadata(num_tokens_across_dp_cpu=[2] * 8)})
            a_conns[8].send_dp_metadata_list(pl_g1)

            def _run_f_step(f_idx: int) -> None:
                fc = f_conns[f_idx]
                payload = fc.recv_dp_metadata_list()
                fc._apply_control_payload(payload)
                a2f = fc.recv_attn_output(ubatch_idx=0, layer_idx=0)
                out_f = fc.run_experts(a2f, local_experts[f_idx][0].weights)
                fc.send_ffn_output(out_f, a2f.context)

            f_step_threads = [threading.Thread(target=_run_f_step, args=(f,), daemon=True) for f in range(num_f)]
            for ft in f_step_threads:
                ft.start()

            a_outputs: list[torch.Tensor | None] = [None] * g_size
            a_errors: list[BaseException] = []

            def _run_a_rank(lr_idx: int) -> None:
                try:
                    ac = a_conns[8 + lr_idx]
                    x = torch.randn(2, h, dtype=torch.bfloat16)
                    topk_ids = torch.tensor([[0, 4], [1, 5]], dtype=torch.int32)
                    topk_w = torch.tensor([[0.6, 0.4], [0.5, 0.5]], dtype=torch.float32)
                    md = AFDTransferMetadata.create_attention_metadata(layer_idx=0, stage_idx=0, seq_len=2)
                    ctx = AFDTransferContext(metadata=md)
                    ac.send_attn_output(x, ctx, topk_ids=topk_ids, topk_weights=topk_w)
                    a_outputs[lr_idx] = ac.recv_ffn_output(torch.zeros_like(x), ubatch_idx=0, layer_idx=0)
                except BaseException as exc:  # pragma: no cover
                    a_errors.append(exc)

            a_threads = [threading.Thread(target=_run_a_rank, args=(lr,), daemon=True) for lr in range(g_size)]
            for at in a_threads:
                at.start()
            for at in a_threads:
                at.join(timeout=10.0)
                self.assertFalse(at.is_alive())
            self.assertEqual(a_errors, [])

            for ft in f_step_threads:
                ft.join(timeout=10.0)
                self.assertFalse(ft.is_alive())

            for fc in f_conns:
                self.assertEqual(fc.active_attn_group_id, 1)
            self.assertEqual(len(a_outputs), 8)
            for out in a_outputs:
                assert out is not None
                self.assertEqual(tuple(out.shape), (2, h))
                self.assertGreater(float(out.abs().sum()), 0.0)
        finally:
            for c in [*a_conns, *f_conns]:
                c.close()

    def test_08_pd_proxy_prefix_affinity_and_skew_spill(self) -> None:
        cfg = pd_proxy.SchemeBProxyConfig(
            prefill_url="http://127.0.0.1:8100",
            bootstrap_url="http://127.0.0.1:8998",
            decode_urls=(
                "http://127.0.0.1:8200",
                "http://127.0.0.1:8201",
                "http://127.0.0.1:8202",
                "http://127.0.0.1:8203",
            ),
            decode_policy="prefix_least_inflight",
            prefix_chars=256,
            decode_max_skew_reqs=2,
            static_bootstrap_map={"0": {"engine_id": "e0"}, "1": {"engine_id": "e1"}},
        )
        proxy = pd_proxy.SchemeBDP7PDProxy(cfg)

        async def _run() -> None:
            k1 = pd_proxy.extract_prefix_key({"prompt": "SYS_PREFIX_A " * 40 + "q1"}, prefix_chars=256)
            k2 = pd_proxy.extract_prefix_key({"prompt": "SYS_PREFIX_A " * 40 + "q2"}, prefix_chars=256)
            self.assertEqual(k1, k2)

            l1 = await proxy.acquire_lease(100, prefix_key=k1)
            l2 = await proxy.acquire_lease(100, prefix_key=k2)
            # Same prefix maps to the exact same DP8 pool within skew threshold
            self.assertEqual(l1.decode_url, l2.decode_url)

            # Force preferred pool inflight beyond skew=2 -> spills to least-inflight pool
            l3 = await proxy.acquire_lease(100, prefix_key=k1)
            self.assertEqual(l3.decode_url, l1.decode_url)
            l4 = await proxy.acquire_lease(100, prefix_key=k1)
            self.assertNotEqual(l4.decode_url, l1.decode_url)
            st = await proxy.snapshot_stats()
            self.assertEqual(st["prefix_affinity_hits"], 3)
            self.assertEqual(st["prefix_affinity_spills"], 1)

        asyncio.run(_run())

    def test_09_sitecustomize_r9_hooks_and_multigroup_cudagraph_reuse(self) -> None:
        saved = {k: sys.modules.get(k) for k in list(sys.modules) if k.startswith("afd_plugin")}
        for k in list(saved):
            sys.modules.pop(k, None)
        try:
            afd_pkg = types.ModuleType("afd_plugin")
            afd_cfg = types.ModuleType("afd_plugin.config")
            afd_cfg.SUPPORTED_AFD_CONNECTORS = ()
            afd_cfg.DEEPEP_M2N_CONNECTORS = ()
            afd_val = types.ModuleType("afd_plugin.validation")
            afd_val.DEEPEP_M2N_CONNECTORS = ()
            afd_val.GPU_MRV2_CONNECTORS = ()
            afd_val.ATTENTION_ROUTING_MODEL_ARCHITECTURES = ()
            afd_val.validate_gpu_model_runner_v2_config = lambda *a, **kw: "ok"

            def _strict_validate_afd_world_size(vllm_config, afd_config):
                parallel = vllm_config.parallel_config
                configured = (
                    afd_config.num_attention_ranks
                    if afd_config.is_attention_server
                    else afd_config.num_ffn_ranks
                )
                distributed = parallel.data_parallel_size * parallel.tensor_parallel_size
                if configured != distributed:
                    raise RuntimeError(
                        f"AFD ModelRunnerV2 {afd_config.role} ranks must match DP * TP: "
                        f"configured={configured}, distributed={distributed}"
                    )

            afd_val.validate_afd_world_size = _strict_validate_afd_world_size

            afd_conn_pkg = types.ModuleType("afd_plugin.connectors")
            afd_factory = types.ModuleType("afd_plugin.connectors.factory")

            class _FakeFactory:
                @classmethod
                def register_connector(cls, *a, **kw):
                    pass

            afd_factory.AFDConnectorFactory = _FakeFactory

            ffn_mr_mod = types.ModuleType("afd_plugin.v1.worker.ffn_model_runner")

            class _FakeGPUFFNModelRunner:
                def __init__(self) -> None:
                    self.use_cuda_graph = True
                    self._cuda_graphs = {}
                    self.captured_calls = 0
                    self.replayed_calls = 0

                def capture_model(self, dp_metadata_list=None, is_warmup=False, is_attn_graph_capturing=True):
                    self.captured_calls += 1
                    gkey = ffn_mr_mod.make_ffn_graph_key(dp_metadata_list)
                    self._cuda_graphs[gkey] = {"graph": "captured"}
                    return 1024

                def execute_model(self, *, dp_metadata_list=None, **kwargs):
                    self.replayed_calls += 1

            ffn_mr_mod.GPUFFNModelRunner = _FakeGPUFFNModelRunner
            ffn_mr_mod.make_ffn_graph_key = lambda dp_meta: tuple(
                (int(k), tuple(int(x) for x in v.num_tokens_across_dp_cpu))
                for k, v in sorted(dp_meta.items())
            )

            sys.modules["afd_plugin"] = afd_pkg
            sys.modules["afd_plugin.config"] = afd_cfg
            sys.modules["afd_plugin.validation"] = afd_val
            sys.modules["afd_plugin.connectors"] = afd_conn_pkg
            sys.modules["afd_plugin.connectors.factory"] = afd_factory
            sys.modules["afd_plugin.v1"] = types.ModuleType("afd_plugin.v1")
            sys.modules["afd_plugin.v1.worker"] = types.ModuleType("afd_plugin.v1.worker")
            sys.modules["afd_plugin.v1.worker.ffn_model_runner"] = ffn_mr_mod

            self.assertTrue(sitecustomize.install_xmesh_afd_plugin())
            runner = _FakeGPUFFNModelRunner()
            dp_meta = {0: AFDDPMetadata(num_tokens_across_dp_cpu=[8] * 8)}
            # Group 0 captures [8]*8
            self.assertEqual(runner.capture_model(dp_metadata_list=dp_meta, is_warmup=False, is_attn_graph_capturing=True), 1024)
            # Group 1 sends same [8]*8 capture -> reuses Group 0 graph cleanly (no-op, zero replay!)
            self.assertEqual(runner.capture_model(dp_metadata_list=dp_meta, is_warmup=False, is_attn_graph_capturing=True), 0)
            self.assertEqual(runner.captured_calls, 1)
            self.assertEqual(runner.replayed_calls, 0)
            # Eager warmup (is_warmup=True) must STILL execute forward even if gkey exists
            self.assertEqual(runner.capture_model(dp_metadata_list=dp_meta, is_warmup=True, is_attn_graph_capturing=False), 1024)
            self.assertEqual(runner.captured_calls, 2)
            self.assertEqual(runner.replayed_calls, 0)

            # Verify 2x Independent DP8 passes validate_afd_world_size (configured=16, DP*TP=8)
            vc_dp8 = SimpleNamespace(
                parallel_config=SimpleNamespace(data_parallel_size=8, tensor_parallel_size=1)
            )
            ac_2x = SimpleNamespace(
                role="attention",
                is_attention_server=True,
                num_attention_ranks=16,
                num_ffn_ranks=8,
                connector_extra_config={"num_attn_groups": 2, "attn_group_size": 8},
            )
            afd_val.validate_afd_world_size(vc_dp8, ac_2x)
            # Wrong DP size or single-group mismatch must still fail loudly
            vc_dp4 = SimpleNamespace(
                parallel_config=SimpleNamespace(data_parallel_size=4, tensor_parallel_size=1)
            )
            with self.assertRaises(RuntimeError):
                afd_val.validate_afd_world_size(vc_dp4, ac_2x)
            ac_1x = SimpleNamespace(
                role="attention",
                is_attention_server=True,
                num_attention_ranks=16,
                num_ffn_ranks=8,
                connector_extra_config={"num_attn_groups": 1},
            )
            with self.assertRaises(RuntimeError):
                afd_val.validate_afd_world_size(vc_dp8, ac_1x)
        finally:
            for k in [m for m in list(sys.modules) if m.startswith("afd_plugin")]:
                sys.modules.pop(k, None)
            for k, v in saved.items():
                if v is not None:
                    sys.modules[k] = v

    def test_10_cell_40_56gpu_templates_sanitized_and_valid(self) -> None:
        cell_dir = E2E_ROOT / "manifests" / "cell_40_56gpu"
        if not cell_dir.is_dir():
            self.skipTest("cell_40_56gpu sibling directory not present")
        required = [
            cell_dir / "README.md",
            cell_dir / "unified_engine_mooncake_parity.yaml",
            cell_dir / "cell_40gpu_4xA_1xF" / "cell_topology.yaml",
            cell_dir / "cell_40gpu_4xA_1xF" / "dingo_router_cell.yaml",
            cell_dir / "cell_40gpu_4xA_1xF" / "launch_cell_40gpu.sh",
            cell_dir / "cell_56gpu_6xA_1xF" / "cell_topology.yaml",
            cell_dir / "cell_56gpu_6xA_1xF" / "dingo_router_cell.yaml",
            cell_dir / "cell_56gpu_6xA_1xF" / "launch_cell_56gpu.sh",
        ]
        forbidden = re.compile(
            "|".join([
                "MI" + "300X", "MI" + "308X", "B" + "200", "B" + "300",
                "H" + "100", "H" + "200", "P" + "800", "BW" + "1100",
                "bj" + "09", "10" + r"\.202\.", "192" + r"\.168\.",
                "00" + "19", "00" + "25", "00" + "91", "00" + "92",
                "elm-" + "test", "token-" + "factory", "wu" + "long", "ts" + "h-go",
            ]),
            re.IGNORECASE,
        )
        for path in required:
            self.assertTrue(path.is_file(), msg=f"Missing template file: {path}")
            txt = path.read_text(encoding="utf-8")
            self.assertIsNone(forbidden.search(txt), msg=f"Forbidden token in {path}")
        for shf in cell_dir.rglob("*.sh"):
            res = subprocess.run(["bash", "-n", str(shf)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, msg=f"{shf}: {res.stderr}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
