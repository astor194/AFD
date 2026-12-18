#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit and Gate 0 numerical equivalence tests for R9 AITER safe tuner & ROCm MLA sparse in-place MTP update."""
from __future__ import annotations

import ast
import importlib.util
import inspect
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import torch
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False

E2E_ROOT = Path(__file__).resolve().parent.parent
BRIDGE_V2_DIR = E2E_ROOT / "bridge"
SCRIPTS_DIR = E2E_ROOT / "bridge" / "e2e"
for _p in (str(BRIDGE_V2_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rocm_mla_sparse_inplace_update as mla_inplace  # noqa: E402
import tune_aiter_a8w8_dp_tp1_safe as safe_tuner  # noqa: E402


def _has_rocm_vllm_aiter() -> bool:
    if not HAS_TORCH or not torch.cuda.is_available():
        return False
    for mod_name in (
        "aiter",
        "vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse",
    ):
        if importlib.util.find_spec(mod_name) is None:
            return False
    return True


class TestSafeAiterTuner(unittest.TestCase):
    def test_01_helpers_filtering_and_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            csv_path = td_path / "base.csv"
            csv_path.write_text(
                "gfx,cu_num,M,N,K,libtype,kernelId,splitK,us,kernelName,tflops,bw,errRatio\n"
                "gfx942,304,1,6144,6144,cktile,2,0,19.5,k_tile,3.8,1928,0.0\n"
                "gfx942,304,2,6144,6144,ck,8,0,25.0,k_ck16x16,6.9,1746,0.0\n"
                "gfx942,304,2,6144,6144,ck,8,0,21.6,k_ck16x16,6.9,1746,0.0\n"
                "gfx942,304,4,6144,6144,ck,8,0,21.6,,6.9,1746,0.0\n"
                "gfx942,304,8,6144,6144,ck,8,0,21.6,nan,6.9,1746,0.0\n"
                "gfx950,256,1,2048,3072,ck,8,2,4.8,k_950,2.6,1304,0.0\n",
                encoding="utf-8",
            )
            cands = safe_tuner.load_candidate_kernels(csv_path, gfx_filter="gfx942")
            self.assertEqual(
                cands,
                [("ck", 8, "k_ck16x16"), ("cktile", 2, "k_tile")],
            )
            cands_no_tile = safe_tuner.load_candidate_kernels(
                csv_path, gfx_filter="gfx942", include_cktile=False
            )
            self.assertEqual(cands_no_tile, [("ck", 8, "k_ck16x16")])

            merged = safe_tuner.load_merged_csv(csv_path)
            # Duplicate M=2 kept lowest us=21.6; invalid empty/nan kernelNames dropped
            self.assertIn(("gfx942", 304, 2, 6144, 6144), merged)
            self.assertEqual(merged[("gfx942", 304, 2, 6144, 6144)]["us"], "21.6")
            self.assertNotIn(("gfx942", 304, 4, 6144, 6144), merged)
            self.assertNotIn(("gfx942", 304, 8, 6144, 6144), merged)

            warn_log = td_path / "warn.log"
            warn_log.write_text(
                "[aiter] shape is M:1, N:16384, K:2048, not found tuned config\n"
                "[aiter] shape is M:512, N:6144, K:16384, not found tuned config\n",
                encoding="utf-8",
            )
            self.assertEqual(
                safe_tuner.parse_warnings_file(warn_log),
                {(1, 16384, 2048), (512, 6144, 16384)},
            )

    def test_02_cktile_dynamic_signature_and_accuracy_gate(self) -> None:
        def cktile_cpp_override(XQ, WQ, x_scale, w_scale, Out, preshuffleB=False, splitK=0, kernelName=""):
            return Out

        def cktile_stub(XQ, WQ, x_scale, w_scale, Out, isBpreshuffled=False, splitK=0, kernelName=""):
            return Out

        kw1 = safe_tuner._build_kernel_kwargs(cktile_cpp_override, split_k=2, kernel_name="k1", is_cktile=True)
        self.assertEqual(kw1, {"preshuffleB": False, "splitK": 2, "kernelName": "k1"})
        kw2 = safe_tuner._build_kernel_kwargs(cktile_stub, split_k=1, kernel_name="k2", is_cktile=True)
        self.assertEqual(kw2, {"isBpreshuffled": False, "splitK": 1, "kernelName": "k2"})

        def compile_ops_wrapper(*args, **kwargs):
            return None

        kw3 = safe_tuner._build_kernel_kwargs(compile_ops_wrapper, split_k=3, kernel_name="k_ck", is_cktile=False)
        self.assertEqual(kw3, {"splitK": 3, "kernelName": "k_ck"})
        kw4 = safe_tuner._build_kernel_kwargs(compile_ops_wrapper, split_k=1, kernel_name="k_tile", is_cktile=True)
        self.assertEqual(kw4, {"splitK": 1, "kernelName": "k_tile"})

        if HAS_TORCH:
            ref = torch.ones((4, 8), dtype=torch.float32) * 2.0
            good = (ref + 0.001).to(torch.bfloat16)
            cos_sim, err_ratio, finite = safe_tuner.compute_accuracy_metrics(good, ref)
            self.assertTrue(safe_tuner.is_accuracy_acceptable(cos_sim, err_ratio, finite))

            bad_nan = torch.tensor([[float("nan")] * 8] * 4, dtype=torch.float32)
            self.assertFalse(safe_tuner.is_accuracy_acceptable(*safe_tuner.compute_accuracy_metrics(bad_nan, ref)))

            bad_acc = torch.zeros((4, 8), dtype=torch.float32)
            bad_acc[:, 0] = 1.0
            self.assertFalse(safe_tuner.is_accuracy_acceptable(*safe_tuner.compute_accuracy_metrics(bad_acc, ref)))

            # Verify non-128-multiple N/K (e.g. N=2624, K=192) repeat_interleave dequant math
            m_t, n_t, k_t = 3, 2624, 192
            xs_mk = torch.ones((m_t, 2), dtype=torch.float32)
            ws_nk = torch.ones((21, 2), dtype=torch.float32)
            xq = torch.ones((m_t, k_t), dtype=torch.float32)
            wq = torch.ones((n_t, k_t), dtype=torch.float32)
            ref_non128 = torch.matmul(
                xq * xs_mk.repeat_interleave(128, dim=1)[:, :k_t],
                (wq * ws_nk.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)[:n_t, :k_t]).t(),
            )
            self.assertEqual(tuple(ref_non128.shape), (m_t, n_t))

    def test_03_subprocess_crash_isolation_and_quarantine(self) -> None:
        # Simulate a worker that aborts (SIGABRT, like HSA_STATUS_ERROR_MEMORY_FAULT) on cktile
        with tempfile.TemporaryDirectory() as td:
            mock_worker = Path(td) / "mock_worker.py"
            mock_worker.write_text(
                "import json, os, sys\n"
                "from pathlib import Path\n"
                "args = sys.argv[1:]\n"
                "tf = Path(args[args.index('--worker-tasks') + 1])\n"
                "for line in tf.read_text().splitlines():\n"
                "    if not line.strip(): continue\n"
                "    t = json.loads(line)\n"
                "    sys.stdout.write(json.dumps({'event':'STARTED','task_id':t['task_id']})+'\\n')\n"
                "    sys.stdout.flush()\n"
                "    if t['libtype'] == 'cktile' and t['n'] == 28672:\n"
                "        if sys.platform == 'darwin':\n"
                "            os._exit(134)\n"
                "        os.abort()\n"
                "    sys.stdout.write(json.dumps({'event':'RESULT','task_id':t['task_id'],'status':'OK','us':12.5,'cos_sim':0.9999,'err_ratio':0.001})+'\\n')\n"
                "    sys.stdout.flush()\n",
                encoding="utf-8",
            )
            tasks = [
                {"task_id": 1, "m": 1, "n": 28672, "k": 512, "libtype": "cktile", "kernel_id": 2, "kernel_name": "bad_tile", "split_k": 0, "xs_layout": "km"},
                {"task_id": 2, "m": 2, "n": 28672, "k": 512, "libtype": "cktile", "kernel_id": 2, "kernel_name": "bad_tile", "split_k": 0, "xs_layout": "km"},
                {"task_id": 3, "m": 1, "n": 28672, "k": 512, "libtype": "ck", "kernel_id": 8, "kernel_name": "good_ck", "split_k": 0, "xs_layout": "km"},
                {"task_id": 4, "m": 2, "n": 28672, "k": 512, "libtype": "ck", "kernel_id": 8, "kernel_name": "good_ck", "split_k": 0, "xs_layout": "km"},
            ]
            results, faults = safe_tuner.run_tasks_isolated(
                tasks,
                warmup=1,
                iters=2,
                min_cos_sim=0.999,
                max_err_ratio=0.05,
                isolation_mode="adaptive",
                worker_cmd_prefix=[sys.executable, str(mock_worker)],
            )
            self.assertEqual(len(faults), 1)
            self.assertEqual(faults[0]["kernel_name"], "bad_tile")
            self.assertEqual(results[1]["status"], "FAULT")
            self.assertEqual(results[3]["status"], "OK")
            self.assertEqual(results[4]["status"], "OK")


class TestRocmMlaSparseInplaceUpdate(unittest.TestCase):
    def test_04_patch_idempotent_and_zero_cpu_sync_ast(self) -> None:
        # Static AST verification: update_rocm_mla_sparse_draft_decode_metadata must contain
        # zero .item(), .cpu(), .numpy(), .tolist(), synchronize() calls.
        src = (BRIDGE_V2_DIR / "rocm_mla_sparse_inplace_update.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn_node = next(
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef)
            and n.name == "update_rocm_mla_sparse_draft_decode_metadata"
        )
        forbidden = {"item", "cpu", "numpy", "tolist", "synchronize"}
        found = []
        for node in ast.walk(fn_node):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in forbidden:
                    found.append(node.func.attr)
        self.assertEqual(found, [], msg=f"Forbidden CPU sync calls in GPU updater: {found}")

        # Mock module patching & env gating
        class FakeBackend:
            @staticmethod
            def get_name() -> str:
                return "ROCM_AITER_MLA_SPARSE"

        class FakeBuilder:
            def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
                self.layer_names = layer_names
                self.device = device
                self.topk_tokens = 2048
                self._use_persistent_metadata = False
                self._prev_metadata_key = "cached"
                self.paged_kv_indptr = torch.zeros(16, dtype=torch.int32) if HAS_TORCH else None

            def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
                return SimpleNamespace(
                    num_prefills=0,
                    max_query_len=1,
                    topk_tokens=self.topk_tokens,
                    seq_lens=common_attn_metadata.seq_lens,
                    paged_kv_indptr=self.paged_kv_indptr[: common_attn_metadata.seq_lens.shape[0] + 1],
                    remapped_buf="buf",
                    remapped_epoch=1,
                )

        fake_mod = types.ModuleType("fake_rocm_mla")
        fake_mod.ROCMAiterMLASparseBackend = FakeBackend
        fake_mod.ROCMAiterMLASparseMetadataBuilder = FakeBuilder

        saved_env = os.environ.get("ROCM_MLA_SPARSE_INPLACE_DRAFT")
        try:
            os.environ["ROCM_MLA_SPARSE_INPLACE_DRAFT"] = "0"
            self.assertFalse(mla_inplace.install_if_enabled())

            self.assertTrue(mla_inplace.patch_rocm_aiter_mla_sparse_module(fake_mod))
            self.assertTrue(mla_inplace.patch_rocm_aiter_mla_sparse_module(fake_mod))  # idempotent
            self.assertTrue(FakeBackend.supports_draft_decode_metadata_update)
            self.assertTrue(FakeBuilder.supports_draft_decode_metadata_update)

            if HAS_TORCH:
                vcfg = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_batched_tokens=16))
                b = FakeBuilder(None, ["layer.0"], vcfg, torch.device("cpu"))
                self.assertTrue(b.supports_draft_decode_metadata_update)
                self.assertTrue(hasattr(b, "update_draft_decode_metadata"))
                self.assertTrue(hasattr(b, "update_decode_metadata"))
                self.assertTrue(hasattr(b, "build_for_drafting"))
        finally:
            if saved_env is None:
                os.environ.pop("ROCM_MLA_SPARSE_INPLACE_DRAFT", None)
            else:
                os.environ["ROCM_MLA_SPARSE_INPLACE_DRAFT"] = saved_env

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_05_multistep_draft_decode_equivalence_cpu(self) -> None:
        topk = 2048
        num_reqs = 6
        max_tokens = 32

        class MockBuilder:
            def __init__(self):
                self.layer_names = ["layer.0"]
                self.device = torch.device("cpu")
                self.topk_tokens = topk
                self._inplace_sparse_seqlen_buf = torch.zeros(max_tokens, dtype=torch.int32)
                self._inplace_persistent_mode = "none"
                self._prev_metadata_key = "k"
                self.paged_kv_indptr = torch.zeros(max_tokens + 1, dtype=torch.int32)

        builder = MockBuilder()
        # Includes padded row (0), short (127), straddling topk (2046, 2048, 2050), long (64000)
        seq_lens = torch.tensor([0, 127, 2046, 2048, 2050, 64000], dtype=torch.int32)
        decode_sub = SimpleNamespace(seq_lens=torch.zeros_like(seq_lens))
        attn_md = SimpleNamespace(
            num_prefills=0,
            max_query_len=1,
            topk_tokens=topk,
            seq_lens=seq_lens,
            paged_kv_indptr=builder.paged_kv_indptr[: num_reqs + 1],
            remapped_buf="stale_buf",
            remapped_epoch=3,
            decode=decode_sub,
            work_meta_data=None,
        )

        for step in range(1, 5):
            if step > 1:
                # Active requests advance +1; padded row (index 0) stays 0
                seq_lens[1:] += 1
            mla_inplace.update_rocm_mla_sparse_draft_decode_metadata(builder, attn_md)

            # Reference: generate_sparse_seqlen_kernel for query_len==1 + cumsum
            ref_sparse = torch.where(seq_lens <= 0, torch.zeros_like(seq_lens), torch.clamp(seq_lens, max=topk))
            ref_indptr = torch.cat([torch.zeros(1, dtype=torch.int32), torch.cumsum(ref_sparse, dim=0, dtype=torch.int32)])
            max_err = int((attn_md.paged_kv_indptr - ref_indptr).abs().max().item())
            self.assertEqual(max_err, 0, msg=f"step={step} paged_kv_indptr mismatch")
            self.assertIsNone(attn_md.remapped_buf)
            self.assertEqual(attn_md.remapped_epoch, -1)
            self.assertEqual(int((decode_sub.seq_lens - seq_lens).abs().max().item()), 0)
            # Underlying buffer tail stays equal to last indptr
            tail = builder.paged_kv_indptr[num_reqs + 1 :]
            self.assertTrue(torch.equal(tail, ref_indptr[-1].expand_as(tail)))

    def test_05b_speculator_reuse_2k_routing_guard(self) -> None:
        if not HAS_TORCH:
            self.skipTest("requires torch")
        from dataclasses import dataclass

        @dataclass
        class FakeDesc:
            cg_mode: str
            num_reqs: int
            num_tokens: int

        class FakeCGMode:
            FULL = "FULL"
            NONE = "NONE"

        calls: list[tuple[str, int, int, str]] = []

        class FakeBuilder:
            _inplace_persistent_mode = "persistent_reuse_2k"
            topk_tokens = 2048

            def prepare_persistent_2k_work_metadata(self, n_reqs: int, n_pad: int) -> None:
                calls.append(("prep_2k", n_reqs, n_pad, ""))

        class FakeSpec:
            def __init__(self):
                self.attn_groups = [[SimpleNamespace(metadata_builders=[FakeBuilder()])]]
                self.input_buffers = SimpleNamespace(seq_lens=torch.tensor([3000, 4000, 5000, 99999], dtype=torch.int32))

            def _multi_step_decode(self, num_reqs, skip_attn, batch_desc, *rest):
                calls.append(("eager_fallback", num_reqs, batch_desc.num_tokens, batch_desc.cg_mode))

            def _run_fused_multi_step_decode(self, num_reqs, skip_attn, batch_desc, *rest):
                calls.append(("fused_graph", num_reqs, batch_desc.num_tokens, batch_desc.cg_mode))

        self.assertTrue(mla_inplace.patch_autoregressive_speculator_class(FakeSpec, FakeCGMode))
        self.assertTrue(mla_inplace.patch_autoregressive_speculator_class(FakeSpec, FakeCGMode))  # idempotent
        self.assertTrue(getattr(FakeSpec, "_rocm_mla_sparse_speculator_patched", False))
        spec = FakeSpec()

        # Case 1: >= 2048 + 4 + 16 = 2068 -> zeros padded seq_lens, calls prep_2k + fused_graph
        spec._run_fused_multi_step_decode(
            3, False, FakeDesc("FULL", 4, 4), None, torch.tensor([3000, 4000, 5000, 0]), 4
        )
        self.assertEqual(calls, [("prep_2k", 3, 4, ""), ("fused_graph", 3, 4, "FULL")])
        self.assertEqual(int(spec.input_buffers.seq_lens[3].item()), 0)

        # Also verify get_metadata_builder(0) extraction when metadata_builders attr is absent
        calls.clear()
        spec.attn_groups = [[SimpleNamespace(get_metadata_builder=lambda idx: FakeBuilder())]]
        spec._run_fused_multi_step_decode(
            3, False, FakeDesc("FULL", 4, 4), None, torch.tensor([3000, 4000, 5000, 0]), 4
        )
        self.assertEqual(calls, [("prep_2k", 3, 4, ""), ("fused_graph", 3, 4, "FULL")])

        # Case 2: < 2068 -> safe eager fallback preserving DP-padded num_tokens while zeroing tail seq_lens
        calls.clear()
        spec.parallel_config = SimpleNamespace(data_parallel_rank=0)
        spec.input_buffers.seq_lens = torch.tensor([128, 4000, 5000, 99999], dtype=torch.int32)
        dp_toks = torch.tensor([4, 4, 4, 4, 4, 4, 4, 4], dtype=torch.int32)
        spec._run_fused_multi_step_decode(
            3, False, FakeDesc("FULL", 4, 4), dp_toks, torch.tensor([128, 4000, 5000, 0]), 4
        )
        self.assertEqual(calls, [("eager_fallback", 3, 4, "NONE")])
        self.assertEqual(int(spec.input_buffers.seq_lens[3].item()), 0)

        # Case 3: DP=8 C=256 edge case (num_reqs=7, batch_desc.num_tokens=8, num_tokens_across_dp[r]=8)
        calls.clear()
        spec.parallel_config = SimpleNamespace(data_parallel_rank=2)
        spec.input_buffers.seq_lens = torch.tensor([100, 200, 300, 400, 500, 600, 700, 88888], dtype=torch.int32)
        dp8_toks = torch.tensor([8, 8, 8, 8, 8, 8, 8, 8], dtype=torch.int32)

        def _check_dp_eager(n_reqs, skip_attn, bdesc, n_across_dp, *rest):
            self.assertEqual(int(bdesc.num_tokens), int(n_across_dp[2].item()))
            calls.append(("eager_dp8", n_reqs, int(bdesc.num_tokens), bdesc.cg_mode))

        orig_msd = spec._multi_step_decode
        spec._multi_step_decode = _check_dp_eager
        try:
            spec._run_fused_multi_step_decode(
                7, False, FakeDesc("FULL", 8, 8), dp8_toks, torch.tensor([100, 200, 300, 400, 500, 600, 700, 0]), 4
            )
            self.assertEqual(calls, [("eager_dp8", 7, 8, "NONE")])
            self.assertEqual(int(spec.input_buffers.seq_lens[7].item()), 0)
        finally:
            spec._multi_step_decode = orig_msd


@unittest.skipUnless(_has_rocm_vllm_aiter(), "requires ROCm ROCm-Accelerator GPU + vllm + aiter")
class TestRocmGpuGate0(unittest.TestCase):
    def test_06_gpu_aiter_layout_probe(self) -> None:
        from aiter.jit.core import AITER_CONFIGS

        base_csv = Path(AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_FILE)
        cands = safe_tuner.load_candidate_kernels(base_csv, gfx_filter="gfx942", include_cktile=False)
        self.assertGreater(len(cands), 0, msg=f"No gfx942 ck candidates in {base_csv}")
        layout = safe_tuner.probe_x_scale_layout_isolated(
            "ck",
            cands[0][2],
            worker_cmd_prefix=[sys.executable, str(SCRIPTS_DIR / "tune_aiter_a8w8_dp_tp1_safe.py")],
        )
        self.assertIn(layout, ("km", "mk"))

    def test_07_gpu_rocm_mla_sparse_inplace_vs_eager_and_hipgraph(self) -> None:
        import vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse as mla_mod
        from vllm.v1.worker.gpu.spec_decode.autoregressive.speculator import (
            AutoRegressiveSpeculator,
        )
        from vllm.config import (
            CacheConfig,
            CompilationConfig,
            ModelConfig,
            ParallelConfig,
            SchedulerConfig,
            VllmConfig,
        )
        from vllm.v1.attention.backend import CommonAttentionMetadata
        from vllm.v1.kv_cache_interface import MLAAttentionSpec

        self.assertTrue(mla_inplace.install_rocm_mla_sparse_inplace_update(fail_fast=True))
        self.assertTrue(getattr(mla_mod.ROCMAiterMLASparseMetadataBuilder, "_rocm_mla_sparse_inplace_update_installed", False))
        self.assertTrue(getattr(AutoRegressiveSpeculator, "_rocm_mla_sparse_speculator_patched", False))
        dev = torch.device("cuda:0")
        torch.cuda.set_device(dev)

        # Build minimal VllmConfig for GLM-5.3 FP8 MLA (DPxTP1: num_heads=64, kv_lora_rank=512, rope=64)
        model_dir = os.environ.get("MODEL_PATH", "/models/GLM-5.3")
        if not Path(model_dir).exists():
            self.skipTest(f"Model dir {model_dir} not found on host")

        model_cfg = ModelConfig(
            model=model_dir,
            trust_remote_code=True,
            dtype="bfloat16",
            max_model_len=8192,
        )
        cache_cfg = CacheConfig(block_size=64, cache_dtype="fp8", gpu_memory_utilization=0.9)
        sched_cfg = SchedulerConfig(
            max_num_batched_tokens=256,
            max_num_seqs=16,
            max_model_len=8192,
            is_encoder_decoder=False,
        )
        par_cfg = ParallelConfig(tensor_parallel_size=1, data_parallel_size=1)
        comp_cfg = CompilationConfig()
        vllm_cfg = VllmConfig(
            model_config=model_cfg,
            cache_config=cache_cfg,
            scheduler_config=sched_cfg,
            parallel_config=par_cfg,
            compilation_config=comp_cfg,
        )

        # Minimal dummy draft layer for static_forward_context
        dummy_impl = SimpleNamespace(sinks=None, use_aiter_sparse_mla=False)
        comp_cfg.static_forward_context["model.layers.0.self_attn.attn"] = SimpleNamespace(
            impl=dummy_impl, prefill_backend=None, is_draft_layer=True
        )

        import dataclasses

        kv_spec_fields = {f.name for f in dataclasses.fields(MLAAttentionSpec)}
        kv_spec_kw: dict[str, object] = {
            "block_size": 64,
            "num_kv_heads": 1,
            "head_size": 576,
            "dtype": torch.uint8,
        }
        if "use_mla" in kv_spec_fields:
            kv_spec_kw["use_mla"] = True
        kv_spec = MLAAttentionSpec(**kv_spec_kw)  # type: ignore[arg-type]

        builder_inplace = mla_mod.ROCMAiterMLASparseMetadataBuilder(
            kv_spec, ["model.layers.0.self_attn.attn"], vllm_cfg, dev
        )
        builder_eager = mla_mod.ROCMAiterMLASparseMetadataBuilder(
            kv_spec, ["model.layers.0.self_attn.attn"], vllm_cfg, dev
        )
        for _b in (builder_inplace, builder_eager):
            for _attr in (
                "_mla_work_meta_data",
                "_mla_work_indptr",
                "_mla_work_info_set",
                "_mla_reduce_indptr",
                "_mla_reduce_final_map",
                "_mla_reduce_partial_map",
            ):
                _t = getattr(_b, _attr, None)
                if _t is not None:
                    _t.zero_()
        self.assertTrue(mla_mod.ROCMAiterMLASparseBackend.supports_draft_decode_metadata_update)
        self.assertTrue(
            builder_inplace.supports_draft_decode_metadata_update,
            msg=f"Builder disabled inplace update: mode={getattr(builder_inplace, '_inplace_persistent_mode', None)}",
        )

        num_reqs = 4
        topk = int(builder_inplace.topk_tokens)
        max_blocks = 128
        block_table = torch.arange(num_reqs * max_blocks, dtype=torch.int32, device=dev).view(num_reqs, max_blocks)
        q_start = torch.arange(0, num_reqs + 1, dtype=torch.int32, device=dev)
        q_start_cpu = q_start.cpu()
        slot_mapping = torch.arange(num_reqs, dtype=torch.int64, device=dev)

        def _make_common(sl_gpu: torch.Tensor, max_sl: int) -> CommonAttentionMetadata:
            sig = inspect.signature(CommonAttentionMetadata)
            kw: dict[str, object] = {}
            cand = {
                "query_start_loc": q_start,
                "query_start_loc_cpu": q_start_cpu,
                "seq_lens": sl_gpu,
                "seq_lens_cpu": sl_gpu.cpu(),
                "seq_lens_cpu_upper_bound": sl_gpu.cpu(),
                "num_reqs": num_reqs,
                "num_actual_tokens": num_reqs,
                "max_query_len": 1,
                "max_seq_len": max_sl,
                "block_table_tensor": block_table,
                "slot_mapping": slot_mapping,
                "causal": True,
                "logits_indices_padded": None,
                "num_logits_indices": None,
            }
            for pname in sig.parameters:
                if pname in cand:
                    kw[pname] = cand[pname]
            return CommonAttentionMetadata(**kw)  # type: ignore[arg-type]

        # 1. Step 1..4 metadata numerical equivalence for >= topk_tokens (64K regime)
        seq_lens_2k = torch.tensor([4096, 8192, 32768, 64000], dtype=torch.int32, device=dev)
        md_inplace = builder_inplace.build_for_drafting(_make_common(seq_lens_2k, 65536), 0)
        mode = getattr(builder_inplace, "_inplace_persistent_mode", "none")
        for step in range(1, 5):
            if step > 1:
                seq_lens_2k += 1
            if mode == "persistent_reuse_2k":
                builder_inplace.prepare_persistent_2k_work_metadata(num_reqs, num_reqs)
            builder_inplace.update_draft_decode_metadata(md_inplace)
            md_eager = builder_eager.build(0, _make_common(seq_lens_2k, 65536))

            self.assertEqual(
                int((md_inplace.paged_kv_indptr - md_eager.paged_kv_indptr).abs().max().item()),
                0,
                msg=f"step={step} paged_kv_indptr max_abs_err != 0",
            )
            if mode in ("graph_kernel", "persistent_reuse_2k"):
                for fname in (
                    "work_indptr",
                    "work_info_set",
                    "reduce_indptr",
                    "reduce_final_map",
                    "reduce_partial_map",
                ):
                    t_in = getattr(md_inplace, fname)
                    t_eg = getattr(md_eager, fname)
                    if t_in is not None and t_eg is not None and t_in.numel() > 0:
                        self.assertTrue(
                            torch.equal(t_in, t_eg),
                            msg=f"step={step} persistent {fname} mismatch",
                        )
                # work_meta_data holds device pointers to this builder's own buffers
                wmd_in = getattr(md_inplace, "work_meta_data", None)
                if wmd_in is not None and wmd_in.numel() > 0:
                    wmd_saved = wmd_in.clone()
                    md_inplace_eager = builder_inplace.build(0, _make_common(seq_lens_2k, 65536))
                    self.assertTrue(
                        torch.equal(wmd_saved, md_inplace_eager.work_meta_data),
                        msg=f"step={step} work_meta_data pointer mismatch within same builder",
                    )

        # 2. HIPGraph capture & multi-batch replay for >=2048 AND safe eager fallback for <2048
        num_heads = int(model_cfg.get_num_attention_heads(par_cfg))
        kv_cache = torch.randn((num_reqs * max_blocks * 64, 1, 576), dtype=torch.bfloat16, device=dev) * 0.1
        kv_cache_fp8 = kv_cache.to(builder_inplace._mla_kv_dtype)
        q_fp8 = (torch.randn((num_reqs, num_heads, 576), dtype=torch.bfloat16, device=dev) * 0.1).to(
            builder_inplace._mla_q_dtype
        )
        topk_buf = (
            (torch.arange(topk, dtype=torch.int32, device=dev) % 64)
            .unsqueeze(0)
            .expand(num_reqs, topk)
            .contiguous()
        )

        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.v1.attention.backends.mla.rocm_aiter_mla import AiterMLAHelper

        seq_lens_cg = torch.tensor([4096, 8192, 32768, 64000], dtype=torch.int32, device=dev)
        md_cg = builder_inplace.build_for_drafting(_make_common(seq_lens_cg, 65536), 0)
        q_padded = AiterMLAHelper.get_mla_padded_q(num_heads, q_fp8)
        out_cg_asm = torch.empty((num_reqs, q_padded.shape[1], 512), dtype=torch.bfloat16, device=dev)
        q_scale = torch.tensor([1.0], dtype=torch.float32, device=dev)
        kv_scale = torch.tensor([1.0], dtype=torch.float32, device=dev)

        def _graph_step():
            builder_inplace.update_draft_decode_metadata(md_cg)
            mla_mod.triton_convert_req_index_to_global_index(
                md_cg.req_id_per_token[:num_reqs],
                md_cg.block_table,
                topk_buf,
                md_cg.paged_kv_indptr,
                md_cg.paged_kv_indices,
                BLOCK_SIZE=64,
                BLOCK_STRIDE_ROWS=64,
                NUM_TOPK_TOKENS=topk,
            )
            kw = {"q_scale": q_scale, "kv_scale": kv_scale}
            if md_cg.work_meta_data is not None:
                kw.update(
                    work_meta_data=md_cg.work_meta_data,
                    work_indptr=md_cg.work_indptr,
                    work_info_set=md_cg.work_info_set,
                    reduce_indptr=md_cg.reduce_indptr,
                    reduce_final_map=md_cg.reduce_final_map,
                    reduce_partial_map=md_cg.reduce_partial_map,
                )
            rocm_aiter_ops.mla_decode_fwd(
                q_padded,
                kv_cache_fp8.view(-1, 1, 1, 576),
                out_cg_asm,
                1.0 / (576 ** 0.5),
                md_cg.qo_indptr,
                1,
                md_cg.paged_kv_indptr,
                md_cg.paged_kv_indices,
                md_cg.paged_kv_last_page_len,
                **kw,
            )

        # Warmup + capture HIPGraph
        if mode == "persistent_reuse_2k":
            builder_inplace.prepare_persistent_2k_work_metadata(num_reqs, num_reqs)
        _graph_step()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _graph_step()

        def _run_eager_ref(sl_t: torch.Tensor) -> tuple[Any, torch.Tensor]:
            md_ref = builder_eager.build(0, _make_common(sl_t, 65536))
            mla_mod.triton_convert_req_index_to_global_index(
                md_ref.req_id_per_token[:num_reqs],
                md_ref.block_table,
                topk_buf,
                md_ref.paged_kv_indptr,
                md_ref.paged_kv_indices,
                BLOCK_SIZE=64,
                BLOCK_STRIDE_ROWS=64,
                NUM_TOPK_TOKENS=topk,
            )
            out_ref = torch.empty_like(out_cg_asm)
            kw_ref = {"q_scale": q_scale, "kv_scale": kv_scale}
            if md_ref.work_meta_data is not None:
                kw_ref.update(
                    work_meta_data=md_ref.work_meta_data,
                    work_indptr=md_ref.work_indptr,
                    work_info_set=md_ref.work_info_set,
                    reduce_indptr=md_ref.reduce_indptr,
                    reduce_final_map=md_ref.reduce_final_map,
                    reduce_partial_map=md_ref.reduce_partial_map,
                )
            rocm_aiter_ops.mla_decode_fwd(
                q_padded,
                kv_cache_fp8.view(-1, 1, 1, 576),
                out_ref,
                1.0 / (576 ** 0.5),
                md_ref.qo_indptr,
                1,
                md_ref.paged_kv_indptr,
                md_ref.paged_kv_indices,
                md_ref.paged_kv_last_page_len,
                **kw_ref,
            )
            torch.cuda.synchronize()
            return md_ref, out_ref

        # Regime A: >= 2048 HIPGraph replay (after short prompt eager interleaving too!)
        # First test short prompt (< 2048) safe eager fallback, then switch back to >= 2048 HIPGraph replay
        short_lens = torch.tensor([96, 300, 1500, 2046], dtype=torch.int32, device=dev)
        for step in range(1, 5):
            if step > 1:
                short_lens += 1
            md_short = builder_inplace.build(0, _make_common(short_lens, 65536))
            mla_mod.triton_convert_req_index_to_global_index(
                md_short.req_id_per_token[:num_reqs],
                md_short.block_table,
                topk_buf,
                md_short.paged_kv_indptr,
                md_short.paged_kv_indices,
                BLOCK_SIZE=64,
                BLOCK_STRIDE_ROWS=64,
                NUM_TOPK_TOKENS=topk,
            )
            out_short = torch.empty_like(out_cg_asm)
            kw_s = {"q_scale": q_scale, "kv_scale": kv_scale}
            if md_short.work_meta_data is not None:
                kw_s.update(
                    work_meta_data=md_short.work_meta_data,
                    work_indptr=md_short.work_indptr,
                    work_info_set=md_short.work_info_set,
                    reduce_indptr=md_short.reduce_indptr,
                    reduce_final_map=md_short.reduce_final_map,
                    reduce_partial_map=md_short.reduce_partial_map,
                )
            rocm_aiter_ops.mla_decode_fwd(
                q_padded,
                kv_cache_fp8.view(-1, 1, 1, 576),
                out_short,
                1.0 / (576 ** 0.5),
                md_short.qo_indptr,
                1,
                md_short.paged_kv_indptr,
                md_short.paged_kv_indices,
                md_short.paged_kv_last_page_len,
                **kw_s,
            )
            torch.cuda.synchronize()
            md_ref, out_ref = _run_eager_ref(short_lens)
            self.assertEqual(int((md_short.paged_kv_indptr - md_ref.paged_kv_indptr).abs().max().item()), 0)
            cos_sim = float(
                F.cosine_similarity(
                    AiterMLAHelper.get_mla_unpadded_o(num_heads, out_short).float().reshape(-1),
                    AiterMLAHelper.get_mla_unpadded_o(num_heads, out_ref).float().reshape(-1),
                    dim=0,
                ).item()
            )
            self.assertGreaterEqual(cos_sim, 0.999)

        # Now switch back to >= 2048 and replay the ALREADY CAPTURED HIPGraph without recapturing!
        seq_lens_cg.copy_(torch.tensor([2050, 8192, 32768, 64000], dtype=torch.int32, device=dev))
        if mode == "persistent_reuse_2k":
            builder_inplace.prepare_persistent_2k_work_metadata(num_reqs, num_reqs)
        for step in range(1, 5):
            if step > 1:
                seq_lens_cg += 1
            graph.replay()
            torch.cuda.synchronize()

            md_ref, out_ref = _run_eager_ref(seq_lens_cg)
            self.assertEqual(
                int((md_cg.paged_kv_indptr - md_ref.paged_kv_indptr).abs().max().item()),
                0,
                msg=f"long_ge_2048 step={step} paged_kv_indptr max_abs_err != 0",
            )
            out_actual = AiterMLAHelper.get_mla_unpadded_o(num_heads, out_cg_asm)
            out_expected = AiterMLAHelper.get_mla_unpadded_o(num_heads, out_ref)
            self.assertTrue(torch.isfinite(out_actual).all().item())
            cos_sim = float(
                F.cosine_similarity(
                    out_actual.float().reshape(-1),
                    out_expected.float().reshape(-1),
                    dim=0,
                ).item()
            )
            print(
                f"[test_07] mode={mode} regime=long_ge_2048_hipgraph step={step} "
                f"indptr_max_abs_err=0 cos_sim={cos_sim:.6f}"
            )
            self.assertGreaterEqual(cos_sim, 0.999, msg=f"long_ge_2048 step={step} cos_sim={cos_sim}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
