#!/usr/bin/env python3
"""Unit tests for vllm_e2e bridge_v2 (sitecustomize dual-ABI + XMeshAFDConnectorV2 vLLM serve path)."""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import py_compile
import subprocess
import sys
import threading
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

E2E_ROOT = Path(__file__).resolve().parent.parent
BRIDGE_V2_DIR = str(E2E_ROOT / "bridge")
XMESH_V2_DIR = str(E2E_ROOT / "xmesh")
KERNELS_DIR = str(E2E_ROOT / "kernels")
for _p in (BRIDGE_V2_DIR, XMESH_V2_DIR, KERNELS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_sc_spec = importlib.util.spec_from_file_location(
    "xmesh_sitecustomize", str(Path(BRIDGE_V2_DIR) / "sitecustomize.py")
)
assert _sc_spec is not None and _sc_spec.loader is not None
sitecustomize = importlib.util.module_from_spec(_sc_spec)
_sc_spec.loader.exec_module(sitecustomize)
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
    XMeshAFDConnectorV2,
    XMeshAFDControlPlaneV2,
    XMeshAFDExtraInfoV2,
)
from xmesh_py import MockMeshBus  # noqa: E402


class TestVllmE2EBridge(unittest.TestCase):
    def test_01_compile_all_python_and_shell_syntax(self) -> None:
        for pyf in sorted((E2E_ROOT / "bridge").rglob("*.py")) + sorted((E2E_ROOT / "xmesh").rglob("*.py")) + sorted((E2E_ROOT / "kernels").rglob("*.py")):
            if pyf.name.startswith("._"):
                continue
            py_compile.compile(str(pyf), doraise=True)
        for shf in sorted((E2E_ROOT / "bridge" / "e2e").glob("*.sh")):
            res = subprocess.run(["bash", "-n", str(shf)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, msg=f"{shf}: {res.stderr}")

    def test_02_sitecustomize_dual_abi_registration(self) -> None:
        # Build fake dual-ABI afd_plugin modules (both 2-tuple v0.32 & 3-tuple v0.34 factory)
        for is_v034 in (False, True):
            saved = {k: sys.modules.get(k) for k in list(sys.modules) if k.startswith("afd_plugin")}
            for k in list(saved):
                sys.modules.pop(k, None)
            try:
                afd_pkg = types.ModuleType("afd_plugin")
                afd_cfg = types.ModuleType("afd_plugin.config")
                afd_cfg.SUPPORTED_AFD_CONNECTORS = ("P2pNcclAFDConnector", "DeepEPM2NAFDConnector")
                afd_cfg.DEEPEP_M2N_CONNECTORS = ("DeepEPM2NAFDConnector",)

                afd_val = types.ModuleType("afd_plugin.validation")
                afd_val.DEEPEP_M2N_CONNECTORS = afd_cfg.DEEPEP_M2N_CONNECTORS
                afd_val.GPU_MRV2_CONNECTORS = ("P2pNcclAFDConnector", "DeepEPM2NAFDConnector")
                afd_val.ATTENTION_ROUTING_MODEL_ARCHITECTURES = ("Qwen3MoeForCausalLM",)

                def orig_val(vllm_config, *, expected_role, device_type):
                    if vllm_config.parallel_config.enable_eplb:
                        raise RuntimeError("eplb rejected")
                    return "ok"

                afd_val.validate_gpu_model_runner_v2_config = orig_val

                afd_conn_pkg = types.ModuleType("afd_plugin.connectors")
                afd_factory = types.ModuleType("afd_plugin.connectors.factory")

                class FakeFactory:
                    _registry = {}

                    @classmethod
                    def register_connector(
                        cls,
                        name,
                        module_path,
                        class_name,
                        *,
                        attention_moe_runner=None,
                        **kwargs,
                    ):
                        if is_v034:
                            cls._registry[name] = (module_path, class_name, attention_moe_runner, kwargs.get("attention_moe_device", "cuda"))
                        else:
                            if "attention_moe_device" in kwargs:
                                raise TypeError("unexpected attention_moe_device in v0.32")
                            cls._registry[name] = (module_path, class_name, attention_moe_runner)

                if not is_v034:
                    # Keep 2-tuple signature without attention_moe_device
                    def reg_v32(name, module_path, class_name, *, attention_moe_runner=None, replace=False):
                        FakeFactory._registry[name] = (module_path, class_name, attention_moe_runner)

                    FakeFactory.register_connector = classmethod(lambda cls, *a, **kw: reg_v32(*a, **kw))

                afd_factory.AFDConnectorFactory = FakeFactory

                ds2_mod = types.ModuleType("afd_plugin.model_executor.models.deepseek_v2")
                ds2_mod.DEEPEP_M2N_CONNECTORS = afd_cfg.DEEPEP_M2N_CONNECTORS
                ds2_mod._ATTENTION_SHARED_EXPERTS_CONNECTORS = ("DeepEPM2NAFDConnector",)

                def reject_fn(vc, model_name, *unsupported):
                    if unsupported:
                        raise RuntimeError(f"rejected: {unsupported}")

                ds2_mod.reject_unsupported_features = reject_fn
                native_mod = types.SimpleNamespace(
                    SparseMLAIndexGroupBuilder=lambda topk_buf, max_rows: ("builder", topk_buf, max_rows)
                )
                ds2_mod.native = native_mod

                class FakeDS2Model:
                    def __init__(self, *args, **kwargs):
                        buf = "FAKE_TOPK_BUF"
                        native_mod.SparseMLAIndexGroupBuilder(buf, 128)
                        self.layers = []

                ds2_mod.AFDDeepseekV2Model = FakeDS2Model

                attn_md_mod = types.ModuleType("afd_plugin.v1.worker.attention_metadata")

                class FakeMixin:
                    def __init__(self):
                        self._afd_suppress_metadata_send = False
                        self._afd_pending_metadata = "pending"
                        self.connector = SimpleNamespace(control_plane="cp")
                        self.send_count = 0

                    def install_afd_metadata_on_forward_context(self, fc):
                        if self._afd_suppress_metadata_send:
                            return
                        self.send_count += 1

                attn_md_mod.AFDMetadataProviderMixin = FakeMixin

                sys.modules["afd_plugin"] = afd_pkg
                sys.modules["afd_plugin.config"] = afd_cfg
                sys.modules["afd_plugin.validation"] = afd_val
                sys.modules["afd_plugin.connectors"] = afd_conn_pkg
                sys.modules["afd_plugin.connectors.factory"] = afd_factory
                sys.modules["afd_plugin.model_executor"] = types.ModuleType("afd_plugin.model_executor")
                sys.modules["afd_plugin.model_executor.models"] = types.ModuleType("afd_plugin.model_executor.models")
                sys.modules["afd_plugin.model_executor.models.deepseek_v2"] = ds2_mod
                sys.modules["afd_plugin.v1"] = types.ModuleType("afd_plugin.v1")
                sys.modules["afd_plugin.v1.worker"] = types.ModuleType("afd_plugin.v1.worker")
                sys.modules["afd_plugin.v1.worker.attention_metadata"] = attn_md_mod

                par_mod = types.ModuleType("vllm.config.parallel")

                class _StubParallelConfig:
                    @property
                    def use_sequence_parallel_moe(self) -> bool:
                        return True

                par_mod.ParallelConfig = _StubParallelConfig  # type: ignore[attr-defined]
                saved_par = sys.modules.get("vllm.config.parallel")
                sys.modules["vllm.config.parallel"] = par_mod

                old_mtp = os.environ.get("ENABLE_MTP")
                old_eplb = os.environ.get("AFD_ALLOW_FFN_EPLB")
                old_sp_moe = os.environ.get("AFD_DISABLE_SP_MOE")
                os.environ["ENABLE_MTP"] = "1"
                os.environ["AFD_ALLOW_FFN_EPLB"] = "1"
                os.environ["AFD_DISABLE_SP_MOE"] = "1"
                try:
                    self.assertTrue(sitecustomize.install_xmesh_afd_plugin())
                    self.assertFalse(_StubParallelConfig().use_sequence_parallel_moe)
                    self.assertTrue(getattr(_StubParallelConfig, "_xmesh_sp_moe_patched", False))
                finally:
                    if saved_par is None:
                        sys.modules.pop("vllm.config.parallel", None)
                    else:
                        sys.modules["vllm.config.parallel"] = saved_par
                    if old_mtp is None:
                        os.environ.pop("ENABLE_MTP", None)
                    else:
                        os.environ["ENABLE_MTP"] = old_mtp
                    if old_eplb is None:
                        os.environ.pop("AFD_ALLOW_FFN_EPLB", None)
                    else:
                        os.environ["AFD_ALLOW_FFN_EPLB"] = old_eplb
                    if old_sp_moe is None:
                        os.environ.pop("AFD_DISABLE_SP_MOE", None)
                    else:
                        os.environ["AFD_DISABLE_SP_MOE"] = old_sp_moe

                for cname in ("XMeshAFDConnector", "XMeshAFDConnectorV2"):
                    self.assertIn(cname, afd_cfg.SUPPORTED_AFD_CONNECTORS)
                    self.assertIn(cname, afd_cfg.DEEPEP_M2N_CONNECTORS)
                    self.assertIn(cname, afd_val.GPU_MRV2_CONNECTORS)
                    self.assertIn(cname, ds2_mod.DEEPEP_M2N_CONNECTORS)
                    self.assertIn(cname, ds2_mod._ATTENTION_SHARED_EXPERTS_CONNECTORS)
                    self.assertIn(cname, FakeFactory._registry)
                self.assertIn("GlmMoeDsaForCausalLM", afd_val.ATTENTION_ROUTING_MODEL_ARCHITECTURES)

                # MTP bypass + topk_indices_buffer + Eager propose suppression work
                vc_eplb = SimpleNamespace(parallel_config=SimpleNamespace(enable_eplb=True))
                ds2_mod.reject_unsupported_features(vc_eplb, "DeepSeek", "speculative decoding")
                with self.assertRaises(RuntimeError):
                    ds2_mod.reject_unsupported_features(vc_eplb, "DeepSeek", "LoRA")
                m_obj = ds2_mod.AFDDeepseekV2Model()
                self.assertEqual(m_obj.topk_indices_buffer, "FAKE_TOPK_BUF")
                mx = attn_md_mod.AFDMetadataProviderMixin()
                mx.install_afd_metadata_on_forward_context(SimpleNamespace())
                mx.install_afd_metadata_on_forward_context(SimpleNamespace())
                self.assertEqual(mx.send_count, 1)
                self.assertTrue(mx._afd_suppress_metadata_send)

                # FFN EPLB bypass works for ffn role, still rejects attention role
                self.assertEqual(
                    afd_val.validate_gpu_model_runner_v2_config(vc_eplb, expected_role="ffn", device_type="cuda"),
                    "ok",
                )
                self.assertTrue(vc_eplb.parallel_config.enable_eplb)
                with self.assertRaises(RuntimeError):
                    afd_val.validate_gpu_model_runner_v2_config(vc_eplb, expected_role="attention", device_type="cuda")
            finally:
                for k in [m for m in list(sys.modules) if m.startswith("afd_plugin")]:
                    sys.modules.pop(k, None)
                for k, v in saved.items():
                    if v is not None:
                        sys.modules[k] = v

    def test_03_vllm_serve_mode_disables_lookahead_and_roundtrips_fp8(self) -> None:
        if not HAS_TORCH:
            self.skipTest("PyTorch not installed locally")
        bus = MockMeshBus()
        h, e, k, inter = 256, 8, 2, 128

        def make_cfg(role: str, num_a: int, num_f: int, ctrl_port: int) -> SimpleNamespace:
            extra = {
                "coord_host": "127.0.0.1",
                "coord_port": 29555,
                "control_port": ctrl_port,
                "backend": "mock",
                "device": "cpu",
                "graph_mode": False,
                "wire_dtype": "fp8_blk128",
                "hidden_size": h,
                "num_experts": e,
                "top_k": k,
                "max_tokens_per_peer": 64,
                "max_microbatches": 2,
                "enable_dynamic_eplb": False,
            }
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
                model_config=SimpleNamespace(
                    hf_text_config=SimpleNamespace(
                        hidden_size=h,
                        n_routed_experts=e,
                        num_experts_per_tok=k,
                        routed_scaling_factor=2.5,
                    )
                ),
                scheduler_config=SimpleNamespace(max_num_batched_tokens=64),
                additional_config={"afd": afd_raw},
            )

        vc_a = make_cfg("attention", 1, 2, 0)
        vc_f = make_cfg("ffn", 1, 2, 0)
        afd_a = AFDConfig(**{k: v for k, v in vc_a.additional_config["afd"].items() if k != "connector_extra_config"}, connector_extra_config=vc_a.additional_config["afd"]["connector_extra_config"])
        afd_f = AFDConfig(**{k: v for k, v in vc_f.additional_config["afd"].items() if k != "connector_extra_config"}, connector_extra_config=vc_f.additional_config["afd"]["connector_extra_config"])

        a0 = XMeshAFDConnectorV2(0, 0, vc_a, afd_a, 0, mock_bus=bus)
        self.assertFalse(a0.enable_lookahead_t1)
        f0 = XMeshAFDConnectorV2(1, 0, vc_f, afd_f, 0, mock_bus=bus)
        f1 = XMeshAFDConnectorV2(2, 1, vc_f, afd_f, 1, mock_bus=bus)
        self.assertFalse(f0.enable_lookahead_t1)

        # Verify synchronous control plane port allocation + handshake + FP8 roundtrip with unrouted (-1) padding row
        import socket
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        for obj in (a0, f0, f1):
            obj.extra = XMeshAFDExtraInfoV2.from_mapping({**obj.extra_v2.to_mapping(), "control_port": port})
            obj.extra_v2 = obj.extra

        w13 = torch.randn((4, 2 * inter, h), dtype=torch.bfloat16) * 0.05
        w2 = torch.randn((4, h, inter), dtype=torch.bfloat16) * 0.05
        le0 = {3: FFNLocalExperts(expert_ids=(0, 1, 2, 3), weights=LocalExpertWeights(w13=w13, w2=w2))}
        le1 = {3: FFNLocalExperts(expert_ids=(4, 5, 6, 7), weights=LocalExpertWeights(w13=w13, w2=w2))}

        errs: list[Exception] = []
        t_a = threading.Thread(target=lambda: _run_capture(errs, lambda: a0.init_afd_connector(moe_layer_indices=(3,))))
        t_f0 = threading.Thread(target=lambda: _run_capture(errs, lambda: f0.init_afd_connector(moe_layer_indices=(3,), local_experts=le0)))
        t_f1 = threading.Thread(target=lambda: _run_capture(errs, lambda: f1.init_afd_connector(moe_layer_indices=(3,), local_experts=le1)))
        for t in (t_a, t_f0, t_f1):
            t.start()
        for t in (t_a, t_f0, t_f1):
            t.join(timeout=10.0)
        self.assertEqual(errs, [])
        self.assertIsNone(a0.lookahead_coord)
        self.assertIsNone(f0.lookahead_coord)

        # Control plane synchronous send/recv without LookaheadT1 interference
        dp_payload = AFDControlPayload(dp_metadata_list={0: AFDDPMetadata(num_tokens_across_dp_cpu=[3])})
        a0.control_plane.send_dp_metadata_list(dp_payload)
        got0 = f0.control_plane.recv_dp_metadata_list()
        got1 = f1.control_plane.recv_dp_metadata_list()
        self.assertEqual(int(got0.dp_metadata_list[0].max_tokens_across_dp_cpu), 3)
        self.assertEqual(int(got1.dp_metadata_list[0].max_tokens_across_dp_cpu), 3)

        # Data roundtrip including an unrouted padding row (-1, -1)
        x = torch.randn((3, h), dtype=torch.bfloat16)
        topk_ids = torch.tensor([[0, 5], [2, 6], [-1, -1]], dtype=torch.int32)
        topk_w = torch.tensor([[0.6, 0.4], [0.7, 0.3], [0.0, 0.0]], dtype=torch.float32)
        ctx = AFDTransferContext(metadata=AFDTransferMetadata.create_attention_metadata(layer_idx=3, stage_idx=0, seq_len=3))
        a0.send_attn_output(x, ctx, topk_ids=topk_ids, topk_weights=topk_w)

        p0 = f0.recv_attn_output(ubatch_idx=0)
        p1 = f1.recv_attn_output(ubatch_idx=0)
        y0 = f0.run_experts(p0, le0[3].weights)
        y1 = f1.run_experts(p1, le1[3].weights)
        f0.send_ffn_output(y0, p0.context)
        f1.send_ffn_output(y1, p1.context)

        out = a0.recv_ffn_output(ref_tensor=torch.empty_like(x), ubatch_idx=0)
        self.assertEqual(out.shape, x.shape)
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.allclose(out[2], torch.zeros(h, dtype=out.dtype)))
        self.assertGreater(float(out[:2].abs().sum()), 0.0)

        for obj in (a0, f0, f1):
            obj.close()

    def test_04_plan_b_continuous_batching_sse(self) -> None:
        try:
            import asyncio
            import aiohttp
            from aiohttp import web
        except ImportError:
            self.skipTest("aiohttp not installed locally")

        sys.path.insert(0, str(E2E_ROOT / "bridge" / "e2e"))
        import plan_b_pd_afd_server as pb  # noqa: E402

        class FakeDecodeBackend:
            def __init__(self) -> None:
                self.calls: list[int] = []

            async def step(self, active_count: int) -> tuple[float, int]:
                self.calls.append(active_count)
                await asyncio.sleep(0.001)
                return 1.0, active_count

            async def close(self) -> None:
                return None

        async def _run() -> None:
            async def handle_p0_comp(request: web.Request) -> web.Response:
                body = await request.json()
                self.assertEqual(body["max_tokens"], 1)
                return web.json_response({
                    "choices": [{"text": "Hello", "index": 0, "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 128, "completion_tokens": 1, "total_tokens": 129},
                })

            async def handle_p0_metrics(_request: web.Request) -> web.Response:
                return web.Response(text="vllm:prefix_cache_hits_total 90\n")

            p0_app = web.Application()
            p0_app.router.add_post("/v1/completions", handle_p0_comp)
            p0_app.router.add_get("/metrics", handle_p0_metrics)
            p0_runner = web.AppRunner(p0_app)
            await p0_runner.setup()
            p0_site = web.TCPSite(p0_runner, "127.0.0.1", 0)
            await p0_site.start()
            p0_port = p0_site._server.sockets[0].getsockname()[1]

            dec_backend = FakeDecodeBackend()
            with self.assertRaises(ValueError):
                pb.PlanBPDAFDServer(
                    prefill_url=f"http://127.0.0.1:{p0_port}",
                    decode_backend=dec_backend,
                    model_name="glm-5.3",
                    tokens_per_step=2,
                )
            srv = pb.PlanBPDAFDServer(
                prefill_url=f"http://127.0.0.1:{p0_port}",
                decode_backend=dec_backend,
                model_name="glm-5.3",
                tokens_per_step=1,
            )
            await srv.start()
            app = pb.create_app(srv)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            srv_port = site._server.sockets[0].getsockname()[1]

            try:
                async with aiohttp.ClientSession() as sess:
                    async def send_one() -> tuple[int, dict]:
                        async with sess.post(
                            f"http://127.0.0.1:{srv_port}/v1/completions",
                            json={
                                "model": "glm-5.3",
                                "prompt": "Test prompt",
                                "max_tokens": 5,
                                "stream": True,
                                "stream_options": {"include_usage": True},
                            },
                        ) as resp:
                            self.assertEqual(resp.status, 200)
                            chunks = []
                            final_usage = None
                            async for raw_line in resp.content:
                                line = raw_line.decode("utf-8").strip()
                                if not line.startswith("data:"):
                                    continue
                                b = line[5:].strip()
                                if b == "[DONE]":
                                    break
                                obj = json.loads(b)
                                if obj.get("usage"):
                                    final_usage = obj["usage"]
                                chunks.append(obj["choices"][0]["text"])
                            return len(chunks), final_usage or {}

                    res = await asyncio.gather(send_one(), send_one())
                    for n_chunks, usage in res:
                        self.assertEqual(n_chunks, 5)
                        self.assertEqual(usage["prompt_tokens"], 128)
                        self.assertEqual(usage["completion_tokens"], 5)
                    self.assertGreaterEqual(len(dec_backend.calls), 4)
                    async with sess.get(f"http://127.0.0.1:{srv_port}/health") as hr:
                        self.assertEqual(hr.status, 200)
                        hdata = await hr.json()
                        self.assertEqual(
                            hdata["serving_mode"],
                            "plan_b_real_p0_prefill_plus_v3_single_graph_decode",
                        )
                        self.assertEqual(hdata["tokens_per_step"], 1)
                    async with sess.get(f"http://127.0.0.1:{srv_port}/stats") as sr:
                        self.assertEqual(sr.status, 200)
                        sdata = await sr.json()
                        self.assertEqual(
                            sdata["serving_mode"],
                            "plan_b_real_p0_prefill_plus_v3_single_graph_decode",
                        )
                        self.assertEqual(sdata["tokens_per_step"], 1)
            finally:
                await runner.cleanup()
                await srv.close()
                await p0_runner.cleanup()

        asyncio.run(_run())

    def test_05_campaign2_scripts_and_plan_b_invariants(self) -> None:
        """Verify Plan B bucket selection and all launch script safety invariants."""
        worker_path = E2E_ROOT / "bridge" / "e2e" / "plan_b_decode_worker.py"
        worker_src = worker_path.read_text(encoding="utf-8")
        # Extract pick_bucket purely via compile/exec on function AST without importing torch
        mod = ast.parse(worker_src, filename=str(worker_path))
        fn_nodes = [n for n in mod.body if isinstance(n, ast.FunctionDef) and n.name == "pick_bucket"]
        self.assertEqual(len(fn_nodes), 1)
        ns: dict[str, object] = {}
        exec(compile(ast.Module(body=fn_nodes, type_ignores=[]), str(worker_path), "exec"), ns)
        pick_bucket = ns["pick_bucket"]
        self.assertEqual(pick_bucket(1, [64, 128, 256, 384]), 64)
        self.assertEqual(pick_bucket(64, [64, 128, 256, 384]), 64)
        self.assertEqual(pick_bucket(65, [64, 128, 256, 384]), 128)
        self.assertEqual(pick_bucket(320, [64, 128, 256, 384]), 384)
        self.assertEqual(pick_bucket(999, [64, 128, 256, 384]), 384)

        scripts_dir = E2E_ROOT / "bridge" / "e2e"
        for name in ("start_a_vllm.sh", "start_f_vllm.sh", "start_p0_rocm.sh", "start_plan_b_decode_node.sh", "run_campaign2_e2e.sh"):
            text = (scripts_dir / name).read_text(encoding="utf-8")
            self.assertIn("ENABLE_DFKV", text, msg=name)
            self.assertIn("OMP_NUM_THREADS=1", text, msg=name)
            if name != "start_p0_rocm.sh":
                self.assertIn("pcie_1to1", text, msg=name)
            self.assertNotIn('xmesh_v2/"* ', text, msg=name)

        start_f = (scripts_dir / "start_f_vllm.sh").read_text(encoding="utf-8")
        self.assertIn("XUMW3o8V8ysmhjC6", start_f)
        self.assertIn("T1V7F9RIjSgpZe5O/flashinfer_jit_cache-0.7.0.post1+cu130.data/purelib", start_f)
        self.assertIn("wkh7InoyWjCJ8rkQ/flashinfer_jit_cache_sm100a-0.7.0.post1+cu130.data/purelib", start_f)
        self.assertIn("vllm.entrypoints.cli.main serve", start_f)
        self.assertNotIn("pkill -9 -f 'vllm'", start_f)

        start_plan_b = (scripts_dir / "start_plan_b_decode_node.sh").read_text(encoding="utf-8")
        self.assertIn("XUMW3o8V8ysmhjC6", start_plan_b)
        self.assertIn("VLLM32_PATH", start_plan_b)

        # Verify pd_proxy & run_campaign2_e2e.sh have no ffn-0 forbidden defaults or plural CLI mismatch
        pd_proxy_mod_path = scripts_dir / "pd_proxy.py"
        spec = importlib.util.spec_from_file_location("vllm_e2e_pd_proxy_test", pd_proxy_mod_path)
        assert spec and spec.loader
        pd_proxy_mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = pd_proxy_mod
        spec.loader.exec_module(pd_proxy_mod)
        cfg_default = pd_proxy_mod.SchemeBProxyConfig()
        self.assertNotIn("10.202." + "8.19", cfg_default.prefill_url)
        self.assertNotIn("10.202." + "8.19", cfg_default.bootstrap_url)
        ns_default = pd_proxy_mod.parse_args([])
        self.assertNotIn("10.202." + "8.19", ns_default.prefill_url)
        self.assertNotIn("10.202." + "8.19", ns_default.bootstrap_url)

        camp2 = (scripts_dir / "run_campaign2_e2e.sh").read_text(encoding="utf-8")
        self.assertNotIn("--prefill-urls", camp2)
        self.assertNotIn("--decode-urls", camp2)
        self.assertIn("--prefill-url", camp2)
        self.assertIn("--bootstrap-url", camp2)
        self.assertIn("--decode-url", camp2)

        stop_all = (scripts_dir / "stop_all.sh").read_text(encoding="utf-8")
        for pat in ("plan_b_pd_afd_server", "plan_b_decode_worker", "pd_proxy", "c23_collab_proxy", "afd_v2_fused_bench"):
            self.assertIn(pat, stop_all)

        # Verify R7 launch scripts enforce S=1 default, ENABLE_DFKV=0, pcie_1to1, and MTP-4 capture sizes up to 1024
        for name in ("start_a_vllm.sh", "start_f_vllm.sh"):
            txt = (scripts_dir / name).read_text(encoding="utf-8")
            self.assertIn('NUM_AFD_STAGES="${NUM_AFD_STAGES:-1}"', txt, msg=name)
            self.assertIn('GRAPH_MODE="${GRAPH_MODE:-true}"', txt, msg=name)
            self.assertIn('ENFORCE_EAGER="${ENFORCE_EAGER:-0}"', txt, msg=name)
            self.assertIn(",1024]", txt, msg=name)
            self.assertIn("4096", txt, msg=name)
        for name in ("start_ffn_p0_cuda.sh", "start_ffn_dp7_direct.sh", "run_e2e.sh"):
            txt = (scripts_dir / name).read_text(encoding="utf-8")
            self.assertIn("ENABLE_DFKV", txt, msg=name)
            self.assertIn("OMP_NUM_THREADS=1", txt, msg=name)
            self.assertNotIn("pkill -9 -f 'vllm'", txt, msg=name)

        # Verify multi-DP bucket calculation formula matches b_dp = ceil(bucket / dp_size)
        self.assertIn("b_dp = max(1, (bucket + dp_size - 1) // dp_size)", worker_src)
        self.assertIn("b_dp * dp_size", worker_src)

        # Verify zero-silent-BF16-fallback guard exists in both v1 and v2 connectors
        for cname in ("xmesh_afd_connector.py", "xmesh_afd_connector_v2.py"):
            ctext = (Path(BRIDGE_V2_DIR) / cname).read_text(encoding="utf-8")
            self.assertIn("XMESH_ALLOW_PORTABLE_BF16_FALLBACK", ctext, msg=cname)

        # Verify xmesh_gpu_wait_ready receives layer_id in graph_mode paths
        v2_text = (Path(BRIDGE_V2_DIR) / "xmesh_afd_connector_v2.py").read_text(encoding="utf-8")
        self.assertIn("layer_id=layer_idx", v2_text)
        self.assertIn("layer_id=wait_layer_id", v2_text)
        self.assertIn("slots_per_mb=XMESH_DEFAULT_RING_SLOTS", v2_text)

    def test_06_r7_graph_mode_128slots_zero_tensor_and_mtp4(self) -> None:
        from xmesh_py import GraphProxyHandle, XMESH_DEFAULT_RING_SLOTS

        self.assertEqual(XMESH_DEFAULT_RING_SLOTS, 128)
        proxy = GraphProxyHandle(
            num_peers=2,
            max_microbatches=2,
            backend="py_mock",
            register_gpu_mapped=False,
            slots_per_mb=XMESH_DEFAULT_RING_SLOTS,
        )
        try:
            self.assertEqual(proxy.slots_per_mb, 128)
            self.assertEqual(proxy.arrays.slots_per_mb, 128)
            self.assertEqual(proxy.arrays.num_slots, 2 * 2 * 128)
        finally:
            proxy.close()

        # Static AST / source audit of XMeshAFDConnectorV2 GPU graph-capture fast paths
        v2_path = Path(BRIDGE_V2_DIR) / "xmesh_afd_connector_v2.py"
        v2_src = v2_path.read_text(encoding="utf-8")
        self.assertIn("xmesh_prewarm_proxy_slot_tensors", v2_src)
        self.assertIn("xmesh_prewarm_triton_kernels", v2_src)
        self.assertIn("out_peer_tokens=pt_recv", v2_src)
        self.assertIn("out_error_code=err_t", v2_src)
        self.assertIn("out_matched_layer=ml_t", v2_src)
        self.assertIn("def synchronize_lanes(self)", v2_src)

        tree = ast.parse(v2_src, filename=str(v2_path))
        v2_cls = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "XMeshAFDConnectorV2"
        )
        methods = {
            n.name: n for n in v2_cls.body if isinstance(n, ast.FunctionDef)
        }
        # Verify recv_ffn_output, run_experts, send_ffn_output, send_attn_output contain zero .item() calls (AST check)
        def _has_call(node: ast.AST, *, attr: str | None = None, obj_attr: tuple[str, str] | None = None) -> bool:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                    if attr is not None and sub.func.attr == attr:
                        return True
                    if (
                        obj_attr is not None
                        and isinstance(sub.func.value, ast.Name)
                        and sub.func.value.id == obj_attr[0]
                        and sub.func.attr == obj_attr[1]
                    ):
                        return True
            return False

        for mname in ("send_attn_output", "recv_ffn_output", "recv_attn_output", "run_experts", "send_ffn_output"):
            self.assertFalse(_has_call(methods[mname], attr="item"), msg=f"{mname} must not call .item()")
        # In recv_ffn_output, run_experts, send_ffn_output: zero torch.tensor(...) calls
        for mname in ("recv_ffn_output", "run_experts", "send_ffn_output"):
            self.assertFalse(
                _has_call(methods[mname], obj_attr=("torch", "tensor")),
                msg=f"{mname} must not call torch.tensor()",
            )
        # In recv_attn_output, torch.tensor(toks, ...) may only exist in the non-proxy MockMeshBus branch
        recv_a_src = ast.get_source_segment(v2_src, methods["recv_attn_output"]) or ""
        proxy_branch = recv_a_src.split("else:", 1)[0]
        self.assertNotIn("torch.tensor(", proxy_branch, msg="graph_proxy branch in recv_attn_output must not call torch.tensor()")

        # Verify sitecustomize MTP-4 hooks (metadata suppression + topk_indices_buffer)
        sc_src = (Path(BRIDGE_V2_DIR) / "sitecustomize.py").read_text(encoding="utf-8")
        self.assertIn("_xmesh_mtp_suppress_patched", sc_src)
        self.assertIn("_xmesh_topk_buf_patched", sc_src)

    def test_06b_r7_graph_mode_mtp4_torch_roundtrip(self) -> None:
        if not HAS_TORCH:
            self.skipTest("PyTorch not installed locally for full MTP-4 tensor roundtrip")

        # Full PyTorch graph_mode=True + MTP-4 batch (16 tokens = 4 reqs x 4 tokens, incl. padding) roundtrip
        bus = MockMeshBus()
        h, e, k, inter = 256, 8, 2, 128

        def make_cfg(role: str, num_a: int, num_f: int, ctrl_port: int) -> SimpleNamespace:
            extra = {
                "coord_host": "127.0.0.1",
                "coord_port": 29555,
                "control_port": ctrl_port,
                "backend": "mock",
                "device": "cpu",
                "graph_mode": True,
                "wire_dtype": "fp8_blk128",
                "hidden_size": h,
                "num_experts": e,
                "top_k": k,
                "max_tokens_per_peer": 1024,
                "max_padded_rows": 4096,
                "max_microbatches": 2,
                "enable_dynamic_eplb": False,
            }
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
                model_config=SimpleNamespace(
                    hf_text_config=SimpleNamespace(
                        hidden_size=h,
                        n_routed_experts=e,
                        num_experts_per_tok=k,
                        routed_scaling_factor=2.5,
                    )
                ),
                scheduler_config=SimpleNamespace(max_num_batched_tokens=1024),
                additional_config={"afd": afd_raw},
            )

        import socket
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()

        vc_a = make_cfg("attention", 1, 2, port)
        vc_f = make_cfg("ffn", 1, 2, port)
        afd_a = AFDConfig(**{kk: vv for kk, vv in vc_a.additional_config["afd"].items() if kk != "connector_extra_config"}, connector_extra_config=vc_a.additional_config["afd"]["connector_extra_config"])
        afd_f = AFDConfig(**{kk: vv for kk, vv in vc_f.additional_config["afd"].items() if kk != "connector_extra_config"}, connector_extra_config=vc_f.additional_config["afd"]["connector_extra_config"])
        a0 = XMeshAFDConnectorV2(0, 0, vc_a, afd_a, 0, mock_bus=bus, graph_mode=True)
        f0 = XMeshAFDConnectorV2(1, 0, vc_f, afd_f, 0, mock_bus=bus, graph_mode=True)
        f1 = XMeshAFDConnectorV2(2, 1, vc_f, afd_f, 1, mock_bus=bus, graph_mode=True)

        w13 = torch.randn((4, 2 * inter, h), dtype=torch.bfloat16) * 0.05
        w2 = torch.randn((4, h, inter), dtype=torch.bfloat16) * 0.05
        le0 = {3: FFNLocalExperts(expert_ids=(0, 1, 2, 3), weights=LocalExpertWeights(w13=w13, w2=w2))}
        le1 = {3: FFNLocalExperts(expert_ids=(4, 5, 6, 7), weights=LocalExpertWeights(w13=w13, w2=w2))}
        errs: list[Exception] = []
        t_a = threading.Thread(target=lambda: _run_capture(errs, lambda: a0.init_afd_connector(moe_layer_indices=(3,))))
        t_f0 = threading.Thread(target=lambda: _run_capture(errs, lambda: f0.init_afd_connector(moe_layer_indices=(3,), local_experts=le0)))
        t_f1 = threading.Thread(target=lambda: _run_capture(errs, lambda: f1.init_afd_connector(moe_layer_indices=(3,), local_experts=le1)))
        for t in (t_a, t_f0, t_f1):
            t.start()
        for t in (t_a, t_f0, t_f1):
            t.join(timeout=10.0)
        self.assertEqual(errs, [])

        # Verify _resolve_ffn_static_caps for MTP-4 batch (16 tokens = 4 reqs x 4 tokens) and 1024-token DP=2 batch
        dp_mtp4 = AFDControlPayload(dp_metadata_list={0: AFDDPMetadata(num_tokens_across_dp_cpu=[16])}, is_graph_capturing=True)
        f0.control_plane.update_state_from_dp_metadata(dp_mtp4)
        u_cap, m_cap = f0._resolve_ffn_static_caps(0)
        self.assertEqual(u_cap, 16)
        self.assertEqual(m_cap, 32)

        # Simulate MTP-4 16-token verification batch (last 2 tokens unrouted padding)
        x = torch.randn((16, h), dtype=torch.bfloat16)
        topk_ids = torch.tensor([[i % e, (i + 3) % e] if i < 14 else [-1, -1] for i in range(16)], dtype=torch.int32)
        topk_w = torch.tensor([[0.6, 0.4] if i < 14 else [0.0, 0.0] for i in range(16)], dtype=torch.float32)
        ctx = AFDTransferContext(metadata=AFDTransferMetadata.create_attention_metadata(layer_idx=3, stage_idx=0, seq_len=16))
        a0.send_attn_output(x, ctx, topk_ids=topk_ids, topk_weights=topk_w)

        p0 = f0.recv_attn_output(ubatch_idx=0)
        p1 = f1.recv_attn_output(ubatch_idx=0)
        y0 = f0.run_experts(p0, le0[3].weights)
        y1 = f1.run_experts(p1, le1[3].weights)
        f0.send_ffn_output(y0, p0.context)
        f1.send_ffn_output(y1, p1.context)

        out = a0.recv_ffn_output(ref_tensor=torch.empty_like(x), ubatch_idx=0)
        self.assertEqual(out.shape, (16, h))
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.allclose(out[14:], torch.zeros((2, h), dtype=out.dtype)))
        self.assertGreater(float(out[:14].abs().sum()), 0.0)
        for obj in (a0, f0, f1):
            obj.close()

    def test_07_c23_collab_proxy_dynamic_routing(self) -> None:
        import asyncio
        collab_path = E2E_ROOT / "bridge" / "e2e" / "c23_collab_proxy.py"
        spec = importlib.util.spec_from_file_location("vllm_e2e_c23_collab_proxy_test", collab_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)

        cfg = mod.CollabProxyConfig(
            afd_url="http://127.0.0.1:8200",
            collab_url="http://127.0.0.1:8201",
            afd_capacity=256,
            collab_capacity=128,
            collab_max_inflight=2,
            collab_kv_watermark=0.85,
            collab_spill_threshold=0.10,
        )
        async def _run() -> None:
            proxy = mod.C23CollabProxy(cfg)
            # First request at low load stays on primary AFD pool
            l0 = await proxy.acquire_route({"prompt": "hello " * 1000, "max_tokens": 128})
            self.assertEqual(l0.pool, "afd")
            # Increase AFD inflight past spill threshold -> routes to collab pool
            proxy.afd_inflight = 64
            l1 = await proxy.acquire_route({"prompt": "hello " * 1000, "max_tokens": 128})
            self.assertEqual(l1.pool, "collab")
            # When collab hits collab_max_inflight -> falls back to AFD
            l2 = await proxy.acquire_route({"prompt": "hello " * 1000, "max_tokens": 128})
            self.assertEqual(l2.pool, "collab")
            l3 = await proxy.acquire_route({"prompt": "hello " * 1000, "max_tokens": 128})
            self.assertEqual(l3.pool, "afd")
            self.assertEqual(l3.route_reason, "collab_capped_to_afd")
            await proxy.release_all(l0)
            await proxy.release_all(l1)
            await proxy.release_all(l2)
            await proxy.release_all(l3)

        asyncio.run(_run())

    def test_08_watchdog_default_and_fault_latch(self) -> None:
        from types import SimpleNamespace
        from cell_health_watchdog import CellHealthWatchdog
        from xmesh_afd_connector_v2 import XMeshAFDConnectorV2, XMeshAFDExtraInfoV2

        info_default = XMeshAFDExtraInfoV2.from_mapping({})
        self.assertGreaterEqual(info_default.watchdog_timeout_ms, 60000.0)

        fake_conn = SimpleNamespace(
            graph_proxy=SimpleNamespace(
                arrays=SimpleNamespace(
                    recv_flags=[SimpleNamespace(error_code=0), SimpleNamespace(error_code=-110)]
                )
            ),
            cell_watchdog=CellHealthWatchdog(
                cell_id="cell-test",
                watchdog_timeout_ms=info_default.watchdog_timeout_ms,
                standby_f_hosts=(),
            ),
            is_attn=True,
            role_rank=0,
            extra_v2=info_default,
        )
        with self.assertRaises(RuntimeError) as ctx:
            XMeshAFDConnectorV2._check_graph_proxy_fault(fake_conn)
        self.assertIn("-110", str(ctx.exception))

    def test_09_multinode_dp_sp_moe_and_ifname_invariants(self) -> None:
        start_a = (E2E_ROOT / "bridge" / "e2e" / "start_a_vllm.sh").read_text(encoding="utf-8")
        self.assertIn("export AFD_DISABLE_SP_MOE=1", start_a)
        self.assertIn('NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-ib6s200p0}"', start_a)
        self.assertIn('GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-ib6s200p0}"', start_a)
        self.assertIn('NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-=lo}"', start_a)
        self.assertIn(
            'if [ "${HEADLESS}" = "1" ] || [ "${ATTN_DP_START_RANK}" != "0" ]; then\n'
            '    EXTRA_ARGS+=(--data-parallel-start-rank "${ATTN_DP_START_RANK}" --headless)',
            start_a,
        )

        site_src = (E2E_ROOT / "bridge" / "sitecustomize.py").read_text(encoding="utf-8")
        self.assertIn("AFD_DISABLE_SP_MOE", site_src)
        self.assertIn("use_sequence_parallel_moe", site_src)

    def test_10_dp8_dp16_tp1_contracts_and_ffn_caps(self) -> None:
        from xmesh_afd_connector import _resolve_connector_local_gpu_id
        from xmesh_py import XMeshConfig, resolve_pcie_affinity_devices

        start_a = (E2E_ROOT / "bridge" / "e2e" / "start_a_vllm.sh").read_text(encoding="utf-8")
        self.assertIn('ATTN_DP="${ATTN_DP:-8}"', start_a)
        self.assertIn('ATTN_DP_LOCAL="${ATTN_DP_LOCAL:-8}"', start_a)
        self.assertIn('ATTN_TP="${ATTN_TP:-1}"', start_a)
        self.assertIn('if [ "${ATTN_TP}" -gt 1 ]; then\n  EXTRA_ARGS+=(--disable-custom-all-reduce)', start_a)
        self.assertIn("[1,2,4,8,12,16,20,24,28,32,40,48,56,64,80,96,112,128,160,192,224,256,320,384,512]", start_a)
        self.assertIn("MAX_NUM_SEQS=128", start_a)
        self.assertIn('MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"', start_a)

        run_r8 = (E2E_ROOT / "bridge" / "e2e" / "run_r8_e2e.sh").read_text(encoding="utf-8")
        for tok in ("ENABLE_DFKV", "OMP_NUM_THREADS=1", "pcie_1to1", "c24a-da)", "c25-a0)", "c25-a1)", "c25b-proxy)"):
            self.assertIn(tok, run_r8)
        self.assertNotIn("pkill -9 -f 'vllm'", run_r8)

        # Verify role_rank 0..15 with local_gpu_id 0..7 binds 1:1 PIX ib7s400p0..7
        ib_devs = [f"ib7s400p{i}" for i in range(8)]
        old_rocr = os.environ.get("ROCR_VISIBLE_DEVICES")
        old_hip = os.environ.get("HIP_VISIBLE_DEVICES")
        old_cuda = os.environ.get("CUDA_VISIBLE_DEVICES")
        try:
            os.environ.pop("HIP_VISIBLE_DEVICES", None)
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            os.environ["ROCR_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,7"
            for role_rank in range(16):
                local_rank = role_rank % 8
                gpu_id = _resolve_connector_local_gpu_id(local_rank)
                self.assertEqual(gpu_id, local_rank)
                cfg = XMeshConfig(
                    role="A",
                    role_rank=role_rank,
                    num_a=16,
                    num_f=8,
                    local_gpu_id=gpu_id,
                    rail_affinity="pcie_1to1",
                    backend="mock",
                    device="cpu",
                )
                devs, mode, resolved_gpu = resolve_pcie_affinity_devices(cfg, ib_devs)
                self.assertEqual(mode, "pcie_1to1")
                self.assertEqual(resolved_gpu, local_rank)
                self.assertEqual(devs, [f"ib7s400p{local_rank}"])
        finally:
            for k, v in (("ROCR_VISIBLE_DEVICES", old_rocr), ("HIP_VISIBLE_DEVICES", old_hip), ("CUDA_VISIBLE_DEVICES", old_cuda)):
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

        # Verify _resolve_ffn_static_caps under DP=8, TP=1 and DP=16, TP=1
        for num_a in (8, 16):
            extra = XMeshAFDExtraInfoV2.from_mapping({
                "backend": "mock",
                "device": "cpu",
                "max_tokens_per_peer": 4096,
                "max_padded_rows": 32768,
                "top_k": 8,
            })
            max_tok = extra.max_tokens_per_peer
            u_cap = max(max_tok, min(max_tok * num_a, max(65536, max_tok)))
            fake_f = SimpleNamespace(
                extra_v2=extra,
                attn_size=num_a,
                top_k=8,
                _static_f_u_cap=u_cap,
                _static_f_m_cap=max(max_tok * 8, extra.max_padded_rows),
                _stage_dp_metadata={},
            )
            for b in (1, 64, 128, 512):
                fake_f._stage_dp_metadata[0] = AFDDPMetadata(num_tokens_across_dp_cpu=[b] * num_a)
                u_max, m_max = XMeshAFDConnectorV2._resolve_ffn_static_caps(fake_f, 0)
                self.assertEqual(u_max, b * num_a)
                self.assertEqual(m_max, min(32768, b * num_a * 8))
            # Multi-rank eager prefill (e.g. 4096 tokens across all DP ranks) must not truncate u_max below u_cap
            fake_f._stage_dp_metadata[0] = AFDDPMetadata(num_tokens_across_dp_cpu=[4096] * num_a)
            u_prefill, _ = XMeshAFDConnectorV2._resolve_ffn_static_caps(fake_f, 0)
            self.assertEqual(u_prefill, 4096 * num_a)

    def test_10b_dp8_tp1_torch_roundtrip(self) -> None:
        if not HAS_TORCH:
            self.skipTest("PyTorch not installed locally")
        bus = MockMeshBus()
        h, e, k, inter = 256, 8, 2, 128
        num_a, num_f = 8, 2

        def make_cfg(role: str, ctrl_port: int) -> SimpleNamespace:
            extra = {
                "coord_host": "127.0.0.1",
                "coord_port": 29555,
                "control_port": ctrl_port,
                "backend": "mock",
                "device": "cpu",
                "graph_mode": True,
                "wire_dtype": "fp8_blk128",
                "hidden_size": h,
                "num_experts": e,
                "top_k": k,
                "max_tokens_per_peer": 128,
                "max_padded_rows": 2048,
                "max_microbatches": 2,
                "enable_dynamic_eplb": False,
            }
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
                model_config=SimpleNamespace(
                    hf_text_config=SimpleNamespace(
                        hidden_size=h,
                        n_routed_experts=e,
                        num_experts_per_tok=k,
                        routed_scaling_factor=2.5,
                    )
                ),
                scheduler_config=SimpleNamespace(max_num_batched_tokens=128),
                additional_config={"afd": afd_raw},
            )

        import socket
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()

        vc_a = make_cfg("attention", port)
        vc_f = make_cfg("ffn", port)
        afd_a = AFDConfig(**{kk: vv for kk, vv in vc_a.additional_config["afd"].items() if kk != "connector_extra_config"}, connector_extra_config=vc_a.additional_config["afd"]["connector_extra_config"])
        afd_f = AFDConfig(**{kk: vv for kk, vv in vc_f.additional_config["afd"].items() if kk != "connector_extra_config"}, connector_extra_config=vc_f.additional_config["afd"]["connector_extra_config"])

        a_ranks = [XMeshAFDConnectorV2(r, r, vc_a, afd_a, r, mock_bus=bus, graph_mode=True) for r in range(num_a)]
        f0 = XMeshAFDConnectorV2(num_a, 0, vc_f, afd_f, 0, mock_bus=bus, graph_mode=True)
        f1 = XMeshAFDConnectorV2(num_a + 1, 1, vc_f, afd_f, 1, mock_bus=bus, graph_mode=True)

        w13 = torch.randn((4, 2 * inter, h), dtype=torch.bfloat16) * 0.05
        w2 = torch.randn((4, h, inter), dtype=torch.bfloat16) * 0.05
        le0 = {3: FFNLocalExperts(expert_ids=(0, 1, 2, 3), weights=LocalExpertWeights(w13=w13, w2=w2))}
        le1 = {3: FFNLocalExperts(expert_ids=(4, 5, 6, 7), weights=LocalExpertWeights(w13=w13, w2=w2))}

        errs: list[Exception] = []
        threads = [
            threading.Thread(target=lambda r=ar: _run_capture(errs, lambda: r.init_afd_connector(moe_layer_indices=(3,))))
            for ar in a_ranks
        ]
        threads.append(threading.Thread(target=lambda: _run_capture(errs, lambda: f0.init_afd_connector(moe_layer_indices=(3,), local_experts=le0))))
        threads.append(threading.Thread(target=lambda: _run_capture(errs, lambda: f1.init_afd_connector(moe_layer_indices=(3,), local_experts=le1))))
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)
        self.assertEqual(errs, [])

        dp_payload = AFDControlPayload(
            dp_metadata_list={0: AFDDPMetadata(num_tokens_across_dp_cpu=[4] * num_a)},
            is_graph_replaying=True,
        )
        a_ranks[0].control_plane.send_dp_metadata_list(dp_payload)
        p_f0 = f0.control_plane.recv_dp_metadata_list()
        p_f1 = f1.control_plane.recv_dp_metadata_list()
        f0.control_plane.update_state_from_dp_metadata(p_f0)
        f1.control_plane.update_state_from_dp_metadata(p_f1)
        self.assertEqual(f0._resolve_ffn_static_caps(0), (32, 64))

        xs = [torch.randn((4, h), dtype=torch.bfloat16) for _ in range(num_a)]
        for r, ar in enumerate(a_ranks):
            topk_ids = torch.tensor([[0, 5], [2, 6], [1, 4], [-1, -1]], dtype=torch.int32)
            topk_w = torch.tensor([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5], [0.0, 0.0]], dtype=torch.float32)
            ctx = AFDTransferContext(metadata=AFDTransferMetadata.create_attention_metadata(layer_idx=3, stage_idx=0, seq_len=4))
            ar.send_attn_output(xs[r], ctx, topk_ids=topk_ids, topk_weights=topk_w)

        pay0 = f0.recv_attn_output(ubatch_idx=0)
        pay1 = f1.recv_attn_output(ubatch_idx=0)
        y0 = f0.run_experts(pay0, le0[3].weights)
        y1 = f1.run_experts(pay1, le1[3].weights)
        f0.send_ffn_output(y0, pay0.context)
        f1.send_ffn_output(y1, pay1.context)

        for r, ar in enumerate(a_ranks):
            out = ar.recv_ffn_output(ref_tensor=torch.empty_like(xs[r]), ubatch_idx=0)
            self.assertEqual(out.shape, (4, h))
            self.assertTrue(torch.isfinite(out).all())
            self.assertTrue(torch.allclose(out[3], torch.zeros(h, dtype=out.dtype)))
            self.assertGreater(float(out[:3].abs().sum()), 0.0)

        for obj in (*a_ranks, f0, f1):
            obj.close()


    def test_11_mooncake_cross_version_compat(self) -> None:
        """Verify P1 Mooncake v0.32<->v0.34 compat shim, sitecustomize isolation, and R8 script flags."""
        import asyncio
        import importlib.util
        import subprocess
        import types

        overlays_dir = Path(__file__).resolve().parents[1] / "overlay"
        scripts_dir = Path(__file__).resolve().parents[1] / "bridge" / "e2e"
        if str(overlays_dir) not in sys.path:
            sys.path.insert(0, str(overlays_dir))
        import mooncake_cross_version_compat as mc_compat

        assert mc_compat.is_lease_heartbeat_payload(b"\xff\xfe") is False
        has_msgspec = importlib.util.find_spec("msgspec") is not None
        if has_msgspec:
            import msgspec

            hb_bytes = msgspec.msgpack.encode({"lease_transfer_ids": ["xfer-1"]})
            req_bytes = msgspec.msgpack.encode({"req_blocks": {"r1": [1]}})
            assert mc_compat.is_lease_heartbeat_payload(hb_bytes) is True
            assert mc_compat.is_lease_heartbeat_payload(req_bytes) is False

        # Fake minimal vllm mooncake_connector module (simulating v0.32 producer without _decode_heartbeat)
        saved_modules = {
            k: sys.modules[k]
            for k in list(sys.modules)
            if k == "vllm" or k.startswith("vllm.")
        }
        try:
            for k in list(saved_modules):
                del sys.modules[k]

            vllm_mod = types.ModuleType("vllm")
            dist_mod = types.ModuleType("vllm.distributed")
            kvt_mod = types.ModuleType("vllm.distributed.kv_transfer")
            kvc_mod = types.ModuleType("vllm.distributed.kv_transfer.kv_connector")
            v1_mod = types.ModuleType("vllm.distributed.kv_transfer.kv_connector.v1")
            mc_pkg = types.ModuleType("vllm.distributed.kv_transfer.kv_connector.v1.mooncake")
            mc_mod = types.ModuleType(
                "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector"
            )

            class FakeQueue:
                def __init__(self) -> None:
                    self.items = []

                async def put(self, item):
                    self.items.append(item)

            class FakeWorkerV032:
                def __init__(self) -> None:
                    self.kv_recv_reqs = {}
                    self.kv_send_reqs = {}
                    self.sender_worker_queue = FakeQueue()

                def send_kv_caches(self, metadata):  # pragma: no cover - stub
                    return None

                def start_load_kv(self, metadata):  # pragma: no cover - stub
                    return None

                def _read_sender_metadata(self, *args, **kwargs):
                    return None

                async def _mooncake_sender_listener(self, ready_event):
                    return ready_event

                async def send_kv_to_decode(self, identity, sock, meta):
                    return None

                async def receive_kv_from_single_worker(self, *args, **kwargs):
                    return None

            mc_mod.MooncakeConnectorWorker = FakeWorkerV032
            mc_mod.MooncakeXferResponse = object
            mc_mod.MooncakeXferResponseStatus = object
            mc_mod.SendBlockMeta = object
            mc_mod.envs = types.SimpleNamespace(
                VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=30.0,
            )
            mc_mod.make_zmq_socket = lambda *args, **kwargs: None
            mc_mod.zmq = types.SimpleNamespace(DEALER=5, IDENTITY=5)
            sys.modules.update(
                {
                    "vllm": vllm_mod,
                    "vllm.distributed": dist_mod,
                    "vllm.distributed.kv_transfer": kvt_mod,
                    "vllm.distributed.kv_transfer.kv_connector": kvc_mod,
                    "vllm.distributed.kv_transfer.kv_connector.v1": v1_mod,
                    "vllm.distributed.kv_transfer.kv_connector.v1.mooncake": mc_pkg,
                    "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector": mc_mod,
                }
            )

            ok_hb = mc_compat.install_heartbeat_compat_guard(FakeWorkerV032, mc_module=mc_mod)
            assert ok_hb is True
            assert getattr(FakeWorkerV032._mooncake_sender_listener, "_compat_hb_wrapped", False) is True

            if has_msgspec:
                import msgspec

                w = FakeWorkerV032()
                asyncio.run(w._mooncake_sender_listener("ready"))
                hb_bytes = msgspec.msgpack.encode({"lease_transfer_ids": ["xfer-1"]})
                req_bytes = msgspec.msgpack.encode({"req_blocks": {"r1": [1]}})
                asyncio.run(w.sender_worker_queue.put(("peer", hb_bytes)))
                asyncio.run(w.sender_worker_queue.put(("peer", req_bytes)))
                assert len(w.sender_worker_queue.items) == 1
                assert w.sender_worker_queue.items[0][1] == req_bytes

            # Test install_cross_version_compat in producer & consumer modes (pull adapter requires torch)
            if importlib.util.find_spec("torch") is not None:
                ok_full = mc_compat.install_cross_version_compat(
                    FakeWorkerV032,
                    mc_module=mc_mod,
                    pull_mode="producer",
                    enable_reverse_overlay=False,
                    fail_fast=True,
                )
                assert ok_full is True

                class FakeWorkerV034:
                    def _decode_heartbeat(self, raw):
                        return True

                    async def receive_kv_from_single_worker(self, *args, **kwargs):
                        return None

                ok_cons = mc_compat.install_cross_version_compat(
                    FakeWorkerV034,
                    mc_module=mc_mod,
                    pull_mode="consumer",
                    enable_reverse_overlay=False,
                    fail_fast=True,
                )
                assert ok_cons is True

            # Verify sitecustomize runs Mooncake compat even when afd_plugin is absent
            bridge_dir = Path(__file__).resolve().parents[1] / "bridge"
            env = dict(os.environ)
            env.pop("MOONCAKE_CROSS_VERSION_COMPAT", None)
            env.pop("MOONCAKE_PULL_READ_MODE", None)
            env.pop("MOONCAKE_CROSS_VENDOR_SRC", None)
            env["XMESH_FORCE_BRIDGE"] = "0"
            env["PYTHONPATH"] = f"{overlays_dir}{os.pathsep}{bridge_dir}"
            script = (
                "import os, sys, types\n"
                "m = types.ModuleType('vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector')\n"
                "class W:\n"
                "    pass\n"
                "m.MooncakeConnectorWorker = W\n"
                "m.MooncakeXferResponse = object\n"
                "m.MooncakeXferResponseStatus = object\n"
                "W._mooncake_sender_listener = (lambda self, e: None)\n"
                "for n in ['vllm','vllm.distributed','vllm.distributed.kv_transfer','vllm.distributed.kv_transfer.kv_connector','vllm.distributed.kv_transfer.kv_connector.v1','vllm.distributed.kv_transfer.kv_connector.v1.mooncake']:\n"
                "    sys.modules.setdefault(n, types.ModuleType(n))\n"
                "sys.modules['vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector'] = m\n"
                "import sitecustomize\n"
                "os.environ['MOONCAKE_CROSS_VERSION_COMPAT'] = '1'\n"
                "os.environ['MOONCAKE_PULL_READ_MODE'] = 'off'\n"
                "res = sitecustomize.install_xmesh_afd_plugin()\n"
                "assert res is False\n"
                "assert getattr(W, '_mooncake_cross_version_compat_installed', False) is True\n"
                "print('SITECUSTOMIZE_OK')\n"
            )
            proc = subprocess.run(
                [sys.executable, "-c", script],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"sitecustomize subprocess failed: {proc.stderr}\n{proc.stdout}"
            assert "SITECUSTOMIZE_OK" in proc.stdout
        finally:
            for k in list(sys.modules):
                if k == "vllm" or k.startswith("vllm."):
                    del sys.modules[k]
            sys.modules.update(saved_modules)

        # Verify R8 P1 & P2 script invariants
        p0_cuda_sh = (scripts_dir / "start_ffn_p0_cuda.sh").read_text(encoding="utf-8")
        assert "MOONCAKE_CROSS_VERSION_COMPAT" in p0_cuda_sh
        assert "MOONCAKE_PULL_READ_MODE" in p0_cuda_sh
        assert "mooncake_cross_version_compat" in p0_cuda_sh

        r8_sh = (scripts_dir / "run_r8_e2e.sh").read_text(encoding="utf-8")
        assert "MOONCAKE_CROSS_VERSION_COMPAT" in r8_sh
        assert "MOONCAKE_PULL_READ_MODE" in r8_sh

        start_a_sh = (scripts_dir / "start_a_vllm.sh").read_text(encoding="utf-8")
        assert "640" in start_a_sh
        assert "MTP_TOKENS" in start_a_sh


def _run_capture(errs: list[Exception], fn) -> None:
    try:
        fn()
    except Exception as exc:
        errs.append(exc)


if __name__ == "__main__":
    unittest.main(verbosity=2)
