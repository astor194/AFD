# SPDX-License-Identifier: Apache-2.0
"""Unit tests for P2 reverse overlay (`mooncake_cross_vendor_reverse_overlay.py` & `verify_reverse_indexer_block.py`)."""
from __future__ import annotations
import os as _os, sys as _sys
_REPO_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..'))
for _sub in ('overlay', 'routing', 'xmesh', 'bridge', 'kernels', 'tests'):
    _p = _os.path.join(_REPO_ROOT, _sub)
    if _os.path.isdir(_p) and _p not in _sys.path:
        _sys.path.insert(0, _p)

import json
import logging
import math
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

CODE_DIR = Path(__file__).resolve().parent.parent / "overlay"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import indexer_fnuz_to_fn_v2 as v2_conv  # noqa: E402
import mooncake_cross_vendor_reverse_overlay as rev_overlay  # noqa: E402
import verify_reverse_indexer_block as vrev  # noqa: E402


def test_reverse_fn_to_fnuz_lut_and_byte_math():
    assert len(v2_conv.FN_TO_FNUZ_LUT) == 256
    for b in (0x00, 0x80, 0x7F, 0xFF):
        assert v2_conv.FN_TO_FNUZ_LUT[b] == 0x00
    for byte in range(256):
        assert v2_conv.FN_TO_FNUZ_LUT[byte] != 0x80
        san = v2_conv.sanitize_fn_byte_for_fnuz_double_scale(byte)
        assert san != 0x80
        if byte not in (0x80, 0x7F, 0xFF):
            assert v2_conv.fnuz_byte_to_float(san) * 2.0 == v2_conv.fn_byte_to_float(byte)


def test_reverse_101_layers_batched_into_2_launches_with_async_streams_and_79_22_stats(
    tmp_path, monkeypatch, caplog
):
    rev_overlay.reset_conversion_stats()
    v2_conv._LUT_CACHE.clear()
    v2_conv._LAYER_META_CACHE.clear()
    v2_conv._STREAM_PAIR_CACHE.clear()

    stream_events: list[str] = []
    kernel_launches: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []
    recorded_streams: list[str] = []
    created_tensors: list[tuple[int, str]] = []
    active_stream_name = "caller"

    class FakeCudaDevice:
        type = "cuda"

        def __eq__(self, other):
            return getattr(other, "type", None) == "cuda"

        def __hash__(self):
            return hash("cuda:0")

    cuda_dev = FakeCudaDevice()

    class FakeStream:
        def __init__(self, name: str):
            self.name = name

        def wait_stream(self, other):
            stream_events.append(f"{self.name}.wait({other.name})")

    caller_stream = FakeStream("caller")
    created_streams: list[FakeStream] = []

    def make_stream(device=None):
        name = "idx_stream" if len(created_streams) == 0 else "mla_stream"
        st = FakeStream(name)
        created_streams.append(st)
        return st

    @contextmanager
    def stream_ctx(st):
        nonlocal active_stream_name
        prev = active_stream_name
        active_stream_name = st.name
        stream_events.append(f"enter({st.name})")
        try:
            yield
        finally:
            active_stream_name = prev
            stream_events.append(f"exit({st.name})")

    class FakeTensor:
        def __init__(self, shape, dtype="uint8", ptr=0x1000, stride0=None):
            self.shape = tuple(shape)
            self.ndim = len(shape)
            self.dtype = dtype
            self.device = cuda_dev
            self._ptr = ptr
            self._stride0 = stride0 if stride0 is not None else math.prod(shape[1:])

        def record_stream(self, st):
            recorded_streams.append(st.name)

        def is_contiguous(self):
            return True

        def element_size(self):
            return 1

        def data_ptr(self):
            return self._ptr

        def stride(self, dim):
            assert dim == 0
            return self._stride0

        def squeeze(self, dim):
            assert dim == 1 and self.shape[1] == 1
            return FakeTensor(
                (self.shape[0], self.shape[2], self.shape[3]),
                dtype=self.dtype,
                ptr=self._ptr,
                stride0=self._stride0,
            )

        def view(self, *target):
            if len(target) == 1 and target[0] == "uint8":
                return self
            return FakeTensor(
                (self.shape[0], math.prod(self.shape[1:])),
                dtype=self.dtype,
                ptr=self._ptr,
                stride0=self._stride0,
            )

    def fake_tensor_ctor(data, dtype=None, device=None):
        t = FakeTensor((len(data),), dtype=dtype, ptr=0x90000)
        created_tensors.append((len(data), active_stream_name))
        return t

    fake_torch = SimpleNamespace(
        Tensor=FakeTensor,
        uint8="uint8",
        int64="int64",
        float8_e4m3fn="float8_e4m3fn",
        float8_e4m3fnuz="float8_e4m3fnuz",
        cuda=SimpleNamespace(
            Stream=make_stream,
            current_stream=lambda dev=None: caller_stream,
            stream=stream_ctx,
        ),
        tensor=fake_tensor_ctor,
    )

    used_lut_tuples: list[tuple[int, ...]] = []

    class FakeKernelWrapper:
        def __init__(self, name: str):
            self.name = name

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                kernel_launches.append((self.name, tuple(grid), tuple(grid[:2])))
            return _launch

    fake_triton = SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b)

    monkeypatch.setattr(v2_conv, "torch", fake_torch)
    monkeypatch.setattr(v2_conv, "triton", fake_triton)
    monkeypatch.setattr(v2_conv, "_HAS_TRITON", True)
    monkeypatch.setattr(
        v2_conv,
        "_batched_lut_convert_u8_kernel",
        FakeKernelWrapper("batched_mla_reverse"),
        raising=False,
    )
    monkeypatch.setattr(rev_overlay, "torch", fake_torch)
    monkeypatch.setattr(rev_overlay, "_HAS_TRITON", True)
    monkeypatch.setattr(
        rev_overlay,
        "_batched_shuffle_fn_to_fnuz_indexer_kernel",
        FakeKernelWrapper("batched_indexer_reverse"),
        raising=False,
    )

    orig_mla_batched = rev_overlay.batched_convert_mla_fp8_blocks

    def spy_mla(caches, ids, **kw):
        used_lut_tuples.append(kw["lut_tuple"])
        return orig_mla_batched(caches, ids, **kw)

    monkeypatch.setattr(rev_overlay, "batched_convert_mla_fp8_blocks", spy_mla)

    # Full GLM-5.3 101 layers in 4D [N, 1, 64, D]
    device_kv_caches = {}
    ptr = 0x200000
    for i in range(79):
        device_kv_caches[f"model.layers.{i}.self_attn.mla_kv"] = FakeTensor(
            (10000, 1, 64, 576), dtype="uint8", ptr=ptr
        )
        ptr += 0x1000
    for i in range(22):
        device_kv_caches[f"model.layers.{i}.self_attn.indexer.k_cache"] = FakeTensor(
            (10000, 1, 64, 132), dtype="uint8", ptr=ptr
        )
        ptr += 0x1000

    worker = SimpleNamespace(device_kv_caches=device_kv_caches)
    stats_file = tmp_path / "rev_stats.json"
    monkeypatch.setenv("MOONCAKE_OVERLAY_STATS_FILE", str(stats_file))

    with caplog.at_level(logging.INFO, logger=rev_overlay.logger.name):
        res = rev_overlay.convert_pulled_blocks_for_worker(
            worker, [list(range(101)) + [0, -1]], convert_mla_fp8=True, null_block_id=-1
        )

    assert res["indexer_blocks"] == 22 * 101
    assert res["mla_blocks"] == 79 * 101
    assert res["kernel_launches"] == 2
    assert len(kernel_launches) == 2
    assert kernel_launches[0] == ("batched_indexer_reverse", (22, 101), (22, 101))
    assert kernel_launches[1][0] == "batched_mla_reverse"
    assert kernel_launches[1][2] == (79, 101)
    assert used_lut_tuples == [v2_conv.FN_TO_FNUZ_LUT]

    # Stream & memory safety
    assert (101, "caller") in created_tensors
    assert (256, "caller") in created_tensors
    assert "idx_stream" in recorded_streams and "mla_stream" in recorded_streams
    assert stream_events.index("idx_stream.wait(caller)") < stream_events.index("enter(idx_stream)")
    assert stream_events.index("exit(mla_stream)") < stream_events.index("caller.wait(mla_stream)")

    rev_src = (CODE_DIR / "mooncake_cross_vendor_reverse_overlay.py").read_text(encoding="utf-8")
    assert "tl.debug_barrier()" in rev_src
    assert rev_src.index("tl.debug_barrier()") < rev_src.index("tl.store(blk_ptr + dst_offs")

    written = json.loads(stats_file.read_text(encoding="utf-8"))
    assert written["direction"] == "cuda_fn_to_rocm_fnuz"
    assert written["converted_indexer_blocks"] == 2222
    assert written["converted_mla_blocks"] == 7979
    assert not list(tmp_path.glob("*.tmp"))


def test_reverse_fail_fast_hook_and_offline_1block_verify(monkeypatch):
    rev_overlay.reset_conversion_stats()
    monkeypatch.delenv("MOONCAKE_CROSS_VENDOR_SRC", raising=False)
    assert rev_overlay.install_if_enabled() is False

    monkeypatch.setenv("MOONCAKE_CROSS_VENDOR_SRC", "rocm_fnuz")
    with pytest.raises(ValueError, match="Unsupported"):
        rev_overlay.install_if_enabled(fail_fast=True)

    monkeypatch.setenv("MOONCAKE_CROSS_VENDOR_SRC", "cuda_fn")
    for mod_name in list(sys.modules):
        if mod_name == "vllm" or mod_name.startswith("vllm."):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
    with pytest.raises(ImportError):
        rev_overlay.install_if_enabled(fail_fast=True)

    class FakeWorker034:
        def __init__(self):
            self.is_kv_consumer = True
            self.finished_recving_reqs = set()

        def process_pulling_result(self, response, pull_metas):
            for req_id in response.ok_reqs or ():
                meta = pull_metas[req_id]
                meta.pull_tasks_count -= 1
                if meta.pull_tasks_count == 0 and any(meta.local_block_ids):
                    self.finished_recving_reqs.add(meta.d_req_id)

        def get_finished(self):
            done = set(self.finished_recving_reqs)
            self.finished_recving_reqs.clear()
            return None, done or None

    fake_mc = types.ModuleType("vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector")
    fake_mc.MooncakeConnectorWorker = FakeWorker034
    fake_mc.NULL_BLOCK_ID = -1
    for pkg in (
        "vllm",
        "vllm.distributed",
        "vllm.distributed.kv_transfer",
        "vllm.distributed.kv_transfer.kv_connector",
        "vllm.distributed.kv_transfer.kv_connector.v1",
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake",
    ):
        monkeypatch.setitem(sys.modules, pkg, types.ModuleType(pkg))
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector",
        fake_mc,
    )
    assert rev_overlay.install_if_enabled(fail_fast=True) is True
    assert rev_overlay.install_if_enabled(fail_fast=True) is True

    captured = []
    monkeypatch.setattr(rev_overlay, "convert_pulled_blocks_for_worker", lambda w, b, **kw: captured.append(b))
    w = FakeWorker034()
    meta = SimpleNamespace(d_req_id="d-rev-1", local_block_ids=[[9, -1]], pull_tasks_count=1, failed=False)
    w.process_pulling_result(SimpleNamespace(ok_reqs=["p-rev-1"]), {"p-rev-1": meta})
    assert captured == []
    assert w.get_finished() == (None, {"d-rev-1"})
    assert captured == [[[9, -1]]]

    # Offline 1-block reverse verification passes converted and rejects unconverted
    assert vrev.run_self_test() == 0
    k_rows = vrev.generate_deterministic_k_f32(seed=7, block_size=64, head_dim=128)
    cuda_dump = vrev._simulate_kernel_dump(k_rows, is_rocm=False)
    rocm_dump = vrev._simulate_kernel_dump(k_rows, is_rocm=True)
    ok, rep = vrev.compare_dumps_reverse(cuda_dump, rocm_dump, min_cos_sim=0.999)
    assert ok is True
    assert rep["cos_sim_converted_cuda_vs_rocm"] > 0.999
    assert rep["unconverted_cos_sim"] < 0.8

    bad_dump = dict(cuda_dump)
    bad_dump["block_hex"] = rocm_dump["block_hex"]
    bad_ok, bad_rep = vrev.compare_dumps_reverse(bad_dump, rocm_dump, min_cos_sim=0.999)
    assert bad_ok is False
    assert bad_rep["cos_sim_converted_cuda_vs_rocm"] < 0.9
