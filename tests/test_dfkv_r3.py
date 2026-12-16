# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Phase B (`dfkv_r3/`) MultiConnector overlay, Suite 5b dataset, and runners."""
from __future__ import annotations
import os as _os, sys as _sys
_REPO_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..'))
for _sub in ('overlay', 'routing', 'xmesh', 'bridge', 'kernels', 'tests'):
    _p = _os.path.join(_REPO_ROOT, _sub)
    if _os.path.isdir(_p) and _p not in _sys.path:
        _sys.path.insert(0, _p)

import json
import os
import subprocess
import sys
import types
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

DFKV_DIR = Path(__file__).resolve().parent.parent / "routing" / "scripts"
if str(DFKV_DIR) not in sys.path:
    sys.path.insert(0, str(DFKV_DIR))

import gen_dfkv_l3_dataset as ds_gen  # noqa: E402
import indexer_fnuz_to_fn_v2 as v2_conv  # noqa: E402
import mooncake_cross_vendor_overlay_v2 as v2_overlay  # noqa: E402
import summarize_dfkv_telemetry as tel  # noqa: E402


def _install_fake_torch_and_triton(monkeypatch):
    """Minimal fake torch + triton for testing MultiConnector overlay hooks without GPU."""
    v2_overlay.reset_conversion_stats()
    v2_conv._LUT_CACHE.clear()
    v2_conv._LAYER_META_CACHE.clear()
    v2_conv._STREAM_PAIR_CACHE.clear()

    launches: list[tuple[str, tuple[int, ...], int]] = []

    class FakeCudaDevice:
        type = "cuda"

        def __eq__(self, other):
            return getattr(other, "type", None) == "cuda"

        def __hash__(self):
            return hash("cuda:0")

    cuda_dev = FakeCudaDevice()

    class FakeStream:
        def __init__(self, name="caller"):
            self.name = name

        def wait_stream(self, other):
            return None

    caller_stream = FakeStream("caller")

    @contextmanager
    def stream_ctx(st):
        yield

    class FakeTensor:
        def __init__(self, shape, dtype="uint8", ptr=None, stride0=None):
            self.shape = tuple(shape)
            self.dtype = dtype
            self.device = cuda_dev
            self.ndim = len(self.shape)
            self.is_cuda = True
            self._ptr = ptr if ptr is not None else (0x100000 + (id(self) % 0x100000))
            self._stride0 = (
                stride0
                if stride0 is not None
                else (int(self.shape[1] * self.shape[2] * self.shape[3]) if len(self.shape) == 4 else (int(self.shape[1] * self.shape[2]) if len(self.shape) == 3 else (int(self.shape[1]) if len(self.shape) == 2 else 1)))
            )

        def element_size(self):
            return 1

        def is_contiguous(self):
            return True

        def data_ptr(self):
            return self._ptr

        def stride(self, dim=None):
            if dim is not None:
                if dim == 0:
                    return self._stride0
                raise IndexError(dim)
            s = []
            acc = 1
            for d in reversed(self.shape):
                s.append(acc)
                acc *= max(1, d)
            return tuple(reversed(s))

        def squeeze(self, dim):
            assert dim == 1 and self.shape[1] == 1
            return FakeTensor(
                (self.shape[0], self.shape[2], self.shape[3]),
                dtype=self.dtype,
                ptr=self._ptr,
                stride0=self._stride0,
            )

        def view(self, *args):
            if len(args) == 1 and not isinstance(args[0], int):
                return FakeTensor(self.shape, args[0], ptr=self._ptr, stride0=self._stride0)
            if len(args) == 2 and args[1] == -1:
                rest = 1
                for d in self.shape[1:]:
                    rest *= d
                return FakeTensor((args[0], rest), self.dtype, ptr=self._ptr, stride0=self._stride0)
            return FakeTensor(args, self.dtype, ptr=self._ptr, stride0=self._stride0)

        def to(self, dtype):
            return FakeTensor(self.shape, dtype, ptr=self._ptr, stride0=self._stride0)

        def record_stream(self, st):
            return None

        def size(self, idx):
            return self.shape[idx]

    def fake_tensor(data, dtype=None, device=None):
        if isinstance(data, (list, tuple)):
            if data and isinstance(data[0], (list, tuple)):
                return FakeTensor((len(data), len(data[0])), dtype or "int64")
            return FakeTensor((len(data),), dtype or "int64")
        return FakeTensor((1,), dtype or "int64")

    fake_torch = types.ModuleType("torch")
    fake_torch.uint8 = "torch.uint8"
    fake_torch.int64 = "torch.int64"
    fake_torch.int32 = "torch.int32"
    fake_torch.float8_e4m3fn = "torch.float8_e4m3fn"
    fake_torch.float8_e4m3fnuz = "torch.float8_e4m3fnuz"
    fake_torch.Tensor = FakeTensor
    fake_torch.tensor = fake_tensor
    fake_torch.cuda = SimpleNamespace(
        current_stream=lambda device=None: caller_stream,
        Stream=lambda device=None: FakeStream("async"),
        stream=stream_ctx,
    )

    class FakeKernel:
        def __init__(self, name: str):
            self.name = name

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launches.append((self.name, tuple(grid), int(grid[0])))

            return launch

    fake_triton = types.ModuleType("triton")
    fake_triton.cdiv = lambda a, b: (a + b - 1) // b
    fake_triton.jit = lambda fn: fn

    monkeypatch.setattr(v2_conv, "torch", fake_torch)
    monkeypatch.setattr(v2_overlay, "torch", fake_torch)
    monkeypatch.setattr(v2_conv, "_HAS_TRITON", True)
    monkeypatch.setattr(v2_conv, "triton", fake_triton)
    monkeypatch.setattr(
        v2_conv,
        "_batched_unshuffle_fnuz_to_fn_indexer_kernel",
        FakeKernel("idx_batched"),
        raising=False,
    )
    monkeypatch.setattr(
        v2_conv,
        "_batched_lut_convert_u8_kernel",
        FakeKernel("mla_batched"),
        raising=False,
    )
    return fake_torch, launches


def _build_101_caches(fake_torch):
    caches = {}
    layer_specs = {}
    group_map = {}
    for i in range(79):
        lname = f"model.layers.{i}.self_attn"
        caches[lname] = fake_torch.Tensor((64, 1, 64, 576), fake_torch.float8_e4m3fn)
        layer_specs[lname] = SimpleNamespace(
            dtype=fake_torch.float8_e4m3fn, cache_dtype_str="fp8"
        )
        group_map[lname] = 0
    for i in range(22):
        lname = f"model.layers.{i}.self_attn.indexer.k_cache"
        caches[lname] = fake_torch.Tensor((64, 1, 64, 132), fake_torch.uint8)
        layer_specs[lname] = SimpleNamespace(
            dtype=fake_torch.uint8, cache_role="INDEXER", head_size=132
        )
        group_map[lname] = 1
    kv_cache_config = SimpleNamespace(
        transfer_group_index_by_layer=group_map,
        kv_cache_groups=[
            SimpleNamespace(
                layer_names=[f"model.layers.{i}.self_attn" for i in range(79)],
                kv_cache_spec=SimpleNamespace(dtype=fake_torch.float8_e4m3fn),
            ),
            SimpleNamespace(
                layer_names=[
                    f"model.layers.{i}.self_attn.indexer.k_cache" for i in range(22)
                ],
                kv_cache_spec=SimpleNamespace(cache_role="INDEXER", head_size=132),
            ),
        ],
    )
    return caches, layer_specs, kv_cache_config


def test_multiconnector_get_transfer_results_and_l3_isolation(monkeypatch):
    """MultiConnector wrapping Mooncake + Dfkv must convert RDMA reqs once and skip L3-only reqs."""
    fake_torch, launches = _install_fake_torch_and_triton(monkeypatch)
    caches, layer_specs, kv_cache_config = _build_101_caches(fake_torch)
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    monkeypatch.setenv("MOONCAKE_CONVERT_MLA_FP8", "1")
    monkeypatch.setenv("MOONCAKE_OVERLAY_ASYNC_STREAMS", "1")

    @dataclass
    class TransferResult:
        finished_sending: set[str]
        finished_recving: set[str]
        failed_recving: set[str]

    class FakeMooncakeWorker:
        def __init__(self):
            self.is_kv_consumer = True
            self.device_kv_caches = caches
            self._layer_specs = layer_specs
            self.kv_cache_config = kv_cache_config
            self._done_recvs: set[str] = set()

        def process_pulling_result(self, response, pull_metas):
            for req_id in response.ok_reqs:
                meta = pull_metas[req_id]
                meta.pull_tasks_count = 0
                self._done_recvs.add(meta.d_req_id)

        def get_finished(self):
            recvd = set(self._done_recvs)
            self._done_recvs.clear()
            return None, recvd or None

        def get_transfer_results(self):
            # Case A: mirrors vLLM 0.32.0 MooncakeConnectorWorker.get_transfer_results -> get_finished
            _, recvd = self.get_finished()
            return TransferResult(set(), set(recvd or ()), set())

    class FakeStandaloneTransferResultsWorker(FakeMooncakeWorker):
        def get_transfer_results(self):
            # Case B: standalone implementation that does NOT call self.get_finished()
            recvd = set(self._done_recvs)
            self._done_recvs.clear()
            return TransferResult(set(), recvd, set())

    class FakeMooncakeConnector:
        def __init__(self, worker):
            self.connector_worker = worker

        def get_transfer_results(self, finished_req_ids):
            return self.connector_worker.get_transfer_results()

    class FakeDfkvConnector:
        def __init__(self):
            self.l3_loaded: set[str] = set()

        def get_transfer_results(self, finished_req_ids):
            recvd = set(self.l3_loaded)
            self.l3_loaded.clear()
            return TransferResult(set(), recvd, set())

    class FakeMultiConnector:
        def __init__(self, connectors):
            self._connectors = list(connectors)

        @property
        def sub_connectors(self):
            return list(self._connectors)

        def get_finished(self, finished_req_ids):
            out = set()
            for c in self._connectors:
                out.update(c.get_transfer_results(finished_req_ids).finished_recving)
            return None, (out or None)

    # 1. Wrong ordering on consumer must raise in verify_multiconnector_compatibility
    w1 = FakeMooncakeWorker()
    mc1 = FakeMooncakeConnector(w1)
    dfkv1 = FakeDfkvConnector()
    bad_multi = FakeMultiConnector([dfkv1, mc1])
    v2_overlay.install_mooncake_cross_vendor_overlay(
        worker_cls=FakeMooncakeWorker, convert_mla_fp8=True
    )
    with pytest.raises(ValueError, match="must list MooncakeConnector first"):
        v2_overlay.verify_multiconnector_compatibility(bad_multi, is_kv_consumer=True)

    # 2. Correct ordering [Mooncake, Dfkv]: PD req converts once (79:22); L3-only req converts 0
    good_multi = FakeMultiConnector([mc1, dfkv1])
    report = v2_overlay.install_on_connector(
        good_multi, convert_mla_fp8=True, is_kv_consumer=True
    )
    assert report["ok"] is True
    assert report["pythonhashseed_ok"] is True

    # Simulate PD request (Mooncake RDMA) + Direct/L3 request (Dfkv only)
    pull_metas = {
        "req-pd-1": SimpleNamespace(
            d_req_id="req-pd-1",
            failed=False,
            pull_tasks_count=1,
            local_block_ids=[[1, 2], [1, 2]],
        )
    }
    w1.process_pulling_result(SimpleNamespace(ok_reqs=["req-pd-1"]), pull_metas)
    dfkv1.l3_loaded.add("req-direct-l3-only")

    _, finished_recving = good_multi.get_finished(set())
    assert finished_recving == {"req-pd-1", "req-direct-l3-only"}

    stats = v2_overlay.get_conversion_stats()
    assert stats["converted_requests"] == 1
    assert stats["converted_indexer_blocks"] == 22 * 2
    assert stats["converted_mla_blocks"] == 79 * 2
    assert stats["total_kernel_launches"] == 2
    assert len(launches) == 2

    # 3. Standalone get_transfer_results worker (without calling get_finished) also converts once
    w2 = FakeStandaloneTransferResultsWorker()
    mc2 = FakeMooncakeConnector(w2)
    dfkv2 = FakeDfkvConnector()
    multi2 = FakeMultiConnector([mc2, dfkv2])
    v2_overlay.install_on_connector(multi2, convert_mla_fp8=True, is_kv_consumer=True)
    pull_metas2 = {
        "req-pd-2": SimpleNamespace(
            d_req_id="req-pd-2",
            failed=False,
            pull_tasks_count=1,
            local_block_ids=[[3, 4, 5], [3, 4, 5]],
        )
    }
    w2.process_pulling_result(SimpleNamespace(ok_reqs=["req-pd-2"]), pull_metas2)
    _, recvd2 = multi2.get_finished(set())
    assert recvd2 == {"req-pd-2"}
    stats2 = v2_overlay.get_conversion_stats()
    assert stats2["converted_requests"] == 2
    assert stats2["converted_indexer_blocks"] == 22 * 5
    assert stats2["converted_mla_blocks"] == 79 * 5


def test_pythonhashseed_check(monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    assert v2_overlay.check_deterministic_hash_env(strict=True) is True

    monkeypatch.setenv("PYTHONHASHSEED", "random")
    assert v2_overlay.check_deterministic_hash_env(strict=False) is False
    with pytest.raises(RuntimeError, match="PYTHONHASHSEED"):
        v2_overlay.check_deterministic_hash_env(strict=True)


def test_suite5b_dataset_generator_out_of_hbm_and_zero_collisions(tmp_path):
    """Verify K=60 multi-prefix dataset exceeds combined P0+P1 HBM (2.43M) with 0 collisions."""
    tok = ds_gen.WhitespaceFallbackTokenizer()
    corpus_text, corpus_src = ds_gen.resolve_corpus(None)
    paragraphs = ds_gen.split_paragraphs(corpus_text)

    # Full 60x56K validation using fast WhitespaceFallbackTokenizer
    out_dir = tmp_path / "suite5b"
    manifest = ds_gen.generate_suite5b(
        out_dir=out_dir,
        tok=tok,
        tok_source="whitespace-fallback",
        corpus_source=corpus_src,
        paragraphs=paragraphs,
        num_prefixes=60,
        prefix_tokens=56704,
        tail_tokens=6336,
        cold_rounds=1,
        hot_rounds=2,
        cold_output_len=128,
        hot_output_len=2048,
        max_model_len=65536,
        seed=42,
        tag="unit",
    )
    assert manifest["num_prefixes"] == 60
    assert manifest["unique_prefix_hashes"] == 60
    assert manifest["unique_block0_hashes"] == 60
    assert manifest["zero_cross_prefix_collisions"] is True
    assert manifest["disjoint_cold_hot_tails"] is True
    assert manifest["total_unique_prefix_tokens"] > ds_gen.COMBINED_P_HBM_TOKENS
    assert manifest["working_set_vs_single_p_ratio"] > 2.5
    assert manifest["working_set_vs_combined_p_ratio"] > 1.3
    assert manifest["cold"]["num_prompts"] == 60
    assert manifest["hot"]["num_prompts"] == 120
    assert manifest["hot"]["prompt_tokens_max"] <= 65536 - 2048

    cold_lines = (out_dir / "suite5b_cold.jsonl").read_text(encoding="utf-8").splitlines()
    hot_lines = (out_dir / "suite5b_hot.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(cold_lines) == 60
    assert len(hot_lines) == 120
    assert "prompt" in json.loads(cold_lines[0])
    assert "prompt" in json.loads(hot_lines[0])


def test_telemetry_summarizer_and_runner_dry_runs(tmp_path):
    """Verify Prometheus external L3 telemetry diffing and bash --dry-run scripts."""
    base_dir = tmp_path / "hbm"
    dfkv_dir = tmp_path / "dfkv"
    base_dir.mkdir()
    dfkv_dir.mkdir()

    (base_dir / "hot_result.json").write_text(
        json.dumps(
            {
                "completed": 180,
                "failed": 0,
                "duration": 100.0,
                "output_throughput": 3000.0,
                "p50_ttft_ms": 15000.0,
                "p95_ttft_ms": 28000.0,
                "p95_tpot_ms": 18.5,
                "p99_tpot_ms": 20.1,
            }
        )
    )
    (dfkv_dir / "hot_result.json").write_text(
        json.dumps(
            {
                "completed": 180,
                "failed": 0,
                "duration": 60.0,
                "output_throughput": 5000.0,
                "p50_ttft_ms": 3000.0,
                "p95_ttft_ms": 7000.0,
                "p95_tpot_ms": 18.2,
                "p99_tpot_ms": 19.9,
            }
        )
    )
    (base_dir / "metrics_hot_before_p0.txt").write_text(
        "vllm:prefix_cache_queries_total 100\nvllm:prefix_cache_hits_total 0\n"
        "vllm:external_prefix_cache_queries_total 0\nvllm:external_prefix_cache_hits_total 0\n"
    )
    (base_dir / "metrics_hot_after_p0.txt").write_text(
        "vllm:prefix_cache_queries_total 1100\nvllm:prefix_cache_hits_total 300\n"
        "vllm:external_prefix_cache_queries_total 800\nvllm:external_prefix_cache_hits_total 0\n"
    )
    (dfkv_dir / "metrics_hot_before_p0.txt").write_text(
        "vllm:prefix_cache_queries_total 100\nvllm:prefix_cache_hits_total 0\n"
        "vllm:external_prefix_cache_queries_total 0\nvllm:external_prefix_cache_hits_total 0\n"
    )
    (dfkv_dir / "metrics_hot_after_p0.txt").write_text(
        "vllm:prefix_cache_queries_total 1100\nvllm:prefix_cache_hits_total 300\n"
        "vllm:external_prefix_cache_queries_total 800\nvllm:external_prefix_cache_hits_total 600\n"
    )

    b_sum = tel.summarize_run_dir(base_dir, phase_prefix="hot")
    d_sum = tel.summarize_run_dir(dfkv_dir, phase_prefix="hot")
    ab = tel.compare_ab(b_sum, d_sum)
    assert d_sum["external_hit_rate_p"] == 0.6
    assert d_sum["combined_hit_rate_p"] == 0.9
    assert ab["output_tpm_speedup"] == 1.6667
    assert ab["p95_ttft_reduction_pct"] == 75.0
    assert ab["external_hit_rate_gain"] == 0.6

    # Check bash syntax and --dry-run execution for Suite 5a & Suite 5b runners
    for script_name in ("run_exp9_suite5a.sh", "run_exp9_suite5b_ab.sh"):
        res_n = subprocess.run(
            ["bash", "-n", str(DFKV_DIR / script_name)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_n.returncode == 0, res_n.stderr

    res_5a = subprocess.run(
        [
            "bash",
            str(DFKV_DIR / "run_exp9_suite5a.sh"),
            "--dry-run",
            "--results-root",
            str(tmp_path / "out_5a"),
            "--concurrencies",
            "64,96",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_5a.returncode == 0, res_5a.stderr + res_5a.stdout
    assert "PYTHONHASHSEED=0" in res_5a.stdout

    res_5b = subprocess.run(
        [
            "bash",
            str(DFKV_DIR / "run_exp9_suite5b_ab.sh"),
            "--dry-run",
            "--allow-whitespace-fallback",
            "--num-prefixes",
            "4",
            "--prefix-tokens",
            "256",
            "--tail-tokens",
            "128",
            "--dataset-dir",
            str(tmp_path / "ds_5b_dry"),
            "--results-root",
            str(tmp_path / "out_5b"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_5b.returncode == 0, res_5b.stderr + res_5b.stdout
    assert "cold_result.json" in res_5b.stdout
    assert "hot_result.json" in res_5b.stdout
