# SPDX-License-Identifier: Apache-2.0
"""Unit tests for v2 batched async Triton overlay (`indexer_fnuz_to_fn_v2` & `mooncake_cross_vendor_overlay_v2`)."""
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
import mooncake_cross_vendor_overlay_v2 as v2_overlay  # noqa: E402


def test_v2_fnuz_to_fn_math_and_lut_preserved():
    assert len(v2_conv.FNUZ_TO_FN_LUT) == 256
    assert v2_conv.FNUZ_TO_FN_LUT[0x80] == 0x00
    for byte in range(256):
        san = v2_conv.sanitize_fnuz_byte_for_fn_half_scale(byte)
        assert san not in (0x7F, 0xFF)
        fn_v = v2_conv.fn_byte_to_float(san)
        assert not math.isnan(fn_v)
        if byte not in (0x80, 0x7F, 0xFF):
            assert fn_v * 0.5 == v2_conv.fnuz_byte_to_float(byte)


def test_v2_101_layers_batched_into_2_launches_with_async_streams_and_79_22_stats(
    tmp_path, monkeypatch, caplog
):
    """Verify 79 MLA + 22 Indexer 4D [N,1,64,D] layers convert in <=2 batched launches on async streams."""
    v2_overlay.reset_conversion_stats()
    v2_conv._LUT_CACHE.clear()
    v2_conv._LAYER_META_CACHE.clear()
    v2_conv._STREAM_PAIR_CACHE.clear()

    stream_events: list[str] = []
    kernel_launches: list[tuple[str, tuple[int, ...], int]] = []
    recorded_streams: list[str] = []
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
        def __init__(self, shape, dtype="uint8", ptr=0x1000, stride0=None, created_on="caller"):
            self.shape = tuple(shape)
            self.ndim = len(shape)
            self.dtype = dtype
            self.device = cuda_dev
            self._ptr = ptr
            self._stride0 = stride0 if stride0 is not None else math.prod(shape[1:])
            self.created_on = created_on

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

    created_tensors: list[tuple[int, str]] = []

    def fake_tensor_ctor(data, dtype=None, device=None):
        t = FakeTensor((len(data),), dtype=dtype, ptr=0x90000, created_on=active_stream_name)
        created_tensors.append((len(data), active_stream_name))
        return t

    fake_cuda_ns = SimpleNamespace(
        Stream=make_stream,
        current_stream=lambda dev=None: caller_stream,
        stream=stream_ctx,
    )
    fake_torch = SimpleNamespace(
        Tensor=FakeTensor,
        uint8="uint8",
        int64="int64",
        float8_e4m3fn="float8_e4m3fn",
        float8_e4m3fnuz="float8_e4m3fnuz",
        cuda=fake_cuda_ns,
        tensor=fake_tensor_ctor,
    )

    class FakeKernelWrapper:
        def __init__(self, name: str):
            self.name = name

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                kernel_launches.append((self.name, tuple(grid), int(grid[0])))
            return _launch

    fake_triton = SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b)

    monkeypatch.setattr(v2_conv, "torch", fake_torch)
    monkeypatch.setattr(v2_conv, "triton", fake_triton)
    monkeypatch.setattr(v2_conv, "_HAS_TRITON", True)
    monkeypatch.setattr(
        v2_conv,
        "_batched_unshuffle_fnuz_to_fn_indexer_kernel",
        FakeKernelWrapper("batched_indexer"),
        raising=False,
    )
    monkeypatch.setattr(
        v2_conv,
        "_batched_lut_convert_u8_kernel",
        FakeKernelWrapper("batched_mla"),
        raising=False,
    )
    monkeypatch.setattr(v2_overlay, "torch", fake_torch)

    # Construct full GLM-5.3 101 layers in 4D [N, 1, 64, D] format: 79 MLA + 22 Indexer
    device_kv_caches = {}
    ptr = 0x100000
    for i in range(79):
        device_kv_caches[f"model.layers.{i}.self_attn.mla_kv"] = FakeTensor(
            (20442, 1, 64, 576), dtype="uint8", ptr=ptr
        )
        ptr += 0x1000
    for i in range(22):
        device_kv_caches[f"model.layers.{i}.self_attn.indexer.k_cache"] = FakeTensor(
            (20442, 1, 64, 132), dtype="uint8", ptr=ptr
        )
        ptr += 0x1000

    worker = SimpleNamespace(device_kv_caches=device_kv_caches)
    stats_file = tmp_path / "v2_stats.json"
    monkeypatch.setenv("MOONCAKE_OVERLAY_STATS_FILE", str(stats_file))

    # Simulate 101 pulled blocks (+ duplicate + null -1)
    pulled_ids = list(range(101)) + [0, -1, 5]
    with caplog.at_level(logging.INFO, logger=v2_overlay.logger.name):
        res = v2_overlay.convert_pulled_blocks_for_worker(
            worker, [pulled_ids], convert_mla_fp8=True, null_block_id=-1
        )

    # Exact 79:22 block counts: 22*101=2222, 79*101=7979
    assert res["indexer_blocks"] == 22 * 101
    assert res["mla_blocks"] == 79 * 101
    assert res["kernel_launches"] == 2

    # Exactly 2 batched kernel launches (1 for all 22 Indexer layers, 1 for all 79 MLA layers)
    assert len(kernel_launches) == 2
    assert kernel_launches[0] == ("batched_indexer", (22, 101), 22)
    assert kernel_launches[1][0] == "batched_mla"
    assert kernel_launches[1][1][:2] == (79, 101)
    assert kernel_launches[1][2] == 79

    # Async CUDA stream ordering: wait caller -> launch on idx & mla streams -> caller waits both
    assert "idx_stream.wait(caller)" in stream_events
    assert "mla_stream.wait(caller)" in stream_events
    assert "caller.wait(idx_stream)" in stream_events
    assert "caller.wait(mla_stream)" in stream_events
    assert stream_events.index("idx_stream.wait(caller)") < stream_events.index("enter(idx_stream)")
    assert stream_events.index("exit(idx_stream)") < stream_events.index("caller.wait(idx_stream)")
    assert stream_events.index("exit(mla_stream)") < stream_events.index("caller.wait(mla_stream)")

    # Verify shared block_ids (101) & LUT (256) tensors were materialized on caller_stream
    # BEFORE async streams, and record_stream was called for both idx_stream & mla_stream.
    assert (101, "caller") in created_tensors
    assert (256, "caller") in created_tensors
    assert "idx_stream" in recorded_streams
    assert "mla_stream" in recorded_streams

    # Verify intra-CTA tl.debug_barrier() exists in kernel source between load and store
    v2_src = (CODE_DIR / "indexer_fnuz_to_fn_v2.py").read_text(encoding="utf-8")
    assert "tl.debug_barrier()" in v2_src
    assert v2_src.index("tl.debug_barrier()") < v2_src.index("tl.store(blk_ptr + dst_offs")

    # Stats persisted accurately and temp file cleaned up (per-PID tmp naming)
    snap = v2_overlay.get_conversion_stats()
    assert snap["overlay_version"].startswith("v2_batched_async")
    assert snap["converted_requests"] == 1
    assert snap["converted_indexer_blocks"] == 2222
    assert snap["converted_mla_blocks"] == 7979
    assert snap["total_kernel_launches"] == 2
    written = json.loads(stats_file.read_text(encoding="utf-8"))
    assert written["converted_indexer_blocks"] == 2222
    assert written["converted_mla_blocks"] == 7979
    assert written["total_kernel_launches"] == 2
    assert not list(tmp_path.glob("*.tmp"))


def test_v2_fail_fast_656b_zero_match_and_worker_hook(monkeypatch):
    v2_overlay.reset_conversion_stats()

    monkeypatch.delenv("MOONCAKE_CROSS_VENDOR_SRC", raising=False)
    assert v2_overlay.install_if_enabled() is False

    monkeypatch.setenv("MOONCAKE_CROSS_VENDOR_SRC", "invalid")
    with pytest.raises(ValueError, match="Unsupported"):
        v2_overlay.install_if_enabled(fail_fast=True)

    monkeypatch.setenv("MOONCAKE_CROSS_VENDOR_SRC", "rocm_fnuz")
    for mod_name in list(sys.modules):
        if mod_name == "vllm" or mod_name.startswith("vllm."):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
    with pytest.raises(ImportError):
        v2_overlay.install_if_enabled(fail_fast=True)

    # 656B fp8_ds_mla and zero-match fail-fast
    class FakeArr:
        def __init__(self, shape, dtype):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype

        def element_size(self):
            return 1 if self.dtype == "uint8" else 2

    fake_torch = SimpleNamespace(uint8="uint8", float8_e4m3fn="float8_e4m3fn", float8_e4m3fnuz="float8_e4m3fnuz")
    monkeypatch.setattr(v2_overlay, "torch", fake_torch)

    w_ds = SimpleNamespace(
        device_kv_caches={
            "model.layers.0.self_attn.indexer.k_cache": FakeArr((2, 1, 64, 132), "uint8"),
            "model.layers.0.self_attn.mla_kv": FakeArr((2, 1, 64, 656), "uint8"),
        }
    )
    with pytest.raises(RuntimeError, match="fp8_ds_mla"):
        v2_overlay.convert_pulled_blocks_for_worker(w_ds, [[0]], convert_mla_fp8=True)

    w_zero = SimpleNamespace(
        device_kv_caches={"model.layers.0.self_attn.mla_kv": FakeArr((2, 64, 576), "bfloat16")}
    )
    with pytest.raises(RuntimeError, match="matched zero target caches"):
        v2_overlay.convert_pulled_blocks_for_worker(w_zero, [[0]], convert_mla_fp8=False)

    # Hook install & pull_tasks_count lifecycle
    class FakeConnectorWorker:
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
    fake_mc.MooncakeConnectorWorker = FakeConnectorWorker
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
    assert v2_overlay.install_if_enabled(fail_fast=True) is True
    assert v2_overlay.install_if_enabled(fail_fast=True) is True

    captured = []
    monkeypatch.setattr(v2_overlay, "convert_pulled_blocks_for_worker", lambda w, b, **kw: captured.append(b))
    w = FakeConnectorWorker()
    meta = SimpleNamespace(d_req_id="d-1", local_block_ids=[[4, -1]], pull_tasks_count=2, failed=False)
    w.process_pulling_result(SimpleNamespace(ok_reqs=["p-1"]), {"p-1": meta})
    assert captured == []
    w.process_pulling_result(SimpleNamespace(ok_reqs=["p-1"]), {"p-1": meta})
    assert captured == []
    assert w.get_finished() == (None, {"d-1"})
    assert captured == [[[4, -1]]]
