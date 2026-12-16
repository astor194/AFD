# SPDX-License-Identifier: Apache-2.0
"""Unit tests for ROCm FNUZ+SHUFFLE -> CUDA FN+NORMAL conversion & Mooncake overlay."""

from __future__ import annotations
import os as _os, sys as _sys
_REPO_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..'))
for _sub in ('overlay', 'routing', 'xmesh', 'bridge', 'kernels', 'tests'):
    _p = _os.path.join(_REPO_ROOT, _sub)
    if _os.path.isdir(_p) and _p not in _sys.path:
        _sys.path.insert(0, _p)

import math
import random
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

CODE_DIR = Path(__file__).resolve().parent.parent / "overlay"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from indexer_fnuz_to_fn import (  # noqa: E402
    BLOCK_TILE_SIZE,
    FN_TO_FNUZ_LUT,
    FNUZ_TO_FN_LUT,
    HEAD_TILE_SIZE,
    INDEXER_ENTRY_BYTES,
    INDEXER_HEAD_DIM,
    fn_byte_to_float,
    fnuz_byte_to_float,
    sanitize_fn_byte_for_fnuz_double_scale,
    sanitize_fnuz_byte_for_fn_half_scale,
    shuffle_and_convert_indexer_fn_to_fnuz_bytes,
    unshuffle_and_convert_indexer_k_bytes,
)
from mooncake_cross_vendor_overlay import (  # noqa: E402
    convert_pulled_blocks_for_worker,
    get_conversion_stats,
    install_if_enabled,
    install_mooncake_cross_vendor_overlay,
    reset_conversion_stats,
)

try:
    import torch

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False


def _rocm_shuffle_index(row: int, col: int, head_dim: int = INDEXER_HEAD_DIM) -> int:
    tiles_h = head_dim // HEAD_TILE_SIZE
    tb = row // BLOCK_TILE_SIZE
    rb = row % BLOCK_TILE_SIZE
    th = col // HEAD_TILE_SIZE
    ch = col % HEAD_TILE_SIZE
    return (
        tb * (tiles_h * BLOCK_TILE_SIZE * HEAD_TILE_SIZE)
        + th * (BLOCK_TILE_SIZE * HEAD_TILE_SIZE)
        + rb * HEAD_TILE_SIZE
        + ch
    )


def _quantize_fnuz_ue8m0(vals: list[float]) -> tuple[list[int], float]:
    """Simulate ROCm `_fp8_ue8m0_quantize(..., FP8_MAX=224.0, USE_FNUZ=True)`."""
    amax = max(abs(v) for v in vals)
    raw_scale = max(amax, 1e-4) / 224.0
    exp_pow = math.ceil(math.log2(raw_scale))
    scale = math.ldexp(1.0, exp_pow)

    finite_fnuz = [(b, fnuz_byte_to_float(b)) for b in range(256) if b != 0x80]
    q_bytes: list[int] = []
    for v in vals:
        target = v / scale
        best_b = min(finite_fnuz, key=lambda pair: abs(pair[1] - target))[0]
        q_bytes.append(best_b)
    return q_bytes, scale


def test_all_256_fnuz_bytes_exact_equivalence_with_half_scale():
    """Every normal & subnormal FNUZ byte matches FN at 0.5x scale with 0.0 ULP error."""
    test_scales = [1.0, 0.25, 4.0, 2.0**-10, 2.0**8]
    for byte in range(256):
        sanitized = sanitize_fnuz_byte_for_fn_half_scale(byte)
        assert sanitized not in (0x7F, 0xFF), f"Sanitized byte {sanitized:#x} is FN NaN"
        fn_val = fn_byte_to_float(sanitized)
        assert not math.isnan(fn_val)

        if byte == 0x80:
            assert sanitized == 0x00 and fn_val == 0.0
            continue
        if byte == 0x7F:
            assert sanitized == 0x7E
            assert fn_val * 0.5 == 224.0
            continue
        if byte == 0xFF:
            assert sanitized == 0xFE
            assert fn_val * 0.5 == -224.0
            continue

        fnuz_val = fnuz_byte_to_float(byte)
        for s in test_scales:
            assert fn_val * (0.5 * s) == fnuz_val * s, (
                f"Mismatch at byte={byte:#x}, scale={s}: "
                f"fn={fn_val * 0.5 * s} vs fnuz={fnuz_val * s}"
            )


def test_mla_fnuz_to_fn_lut_all_256_bytes():
    """256-entry MLA LUT maps every FNUZ byte to finite FN without NaN."""
    assert len(FNUZ_TO_FN_LUT) == 256
    assert FNUZ_TO_FN_LUT[0x80] == 0x00
    for byte in range(256):
        fn_b = FNUZ_TO_FN_LUT[byte]
        assert fn_b not in (0x7F, 0xFF)
        if byte == 0x80:
            assert fn_b == 0x00
            continue
        fnuz_v = fnuz_byte_to_float(byte)
        fn_v = fn_byte_to_float(fn_b)
        if abs(fnuz_v) >= 2.0**-6 or fnuz_v == 0.0:
            # All FNUZ values >= 2^-6 exist in FN (some normal FNUZ map to FN subnormals).
            if abs(fnuz_v) >= 2.0**-6:
                rel = abs(fn_v - fnuz_v) / abs(fnuz_v)
                assert rel <= 0.125, f"byte={byte:#x} fnuz={fnuz_v} fn={fn_v}"
        else:
            # Tiny FNUZ subnormals (< 2^-6): nearest FN subnormal or 0.0.
            assert abs(fn_v - fnuz_v) <= 2.0**-9


def test_indexer_block_unshuffle_and_quant_end_to_end():
    """Simulate ROCm SHUFFLE+FNUZ write -> convert -> verify 0.0 diff against FNUZ decode."""
    rng = random.Random(42)
    block_size = 64
    head_dim = INDEXER_HEAD_DIM

    # Build one ROCm-shuffled block with realistic normal rows + injected edge bytes on row 63.
    shuffled_block = bytearray(block_size * INDEXER_ENTRY_BYTES)
    expected_decoded: list[list[float]] = []
    scales: list[float] = []

    for row in range(block_size):
        if row < block_size - 1:
            raw_floats = [rng.uniform(-15.0, 15.0) for _ in range(head_dim)]
            q_bytes, scale = _quantize_fnuz_ue8m0(raw_floats)
        else:
            # Edge-case row: NaN (0x80), max (0x7F/0xFF), subnormals (0x01, 0x81).
            q_bytes = [0x80, 0x7F, 0xFF, 0x01, 0x81] + [
                (i * 17) & 0xFF for i in range(head_dim - 5)
            ]
            q_bytes = [0x80 if i == 0 else b for i, b in enumerate(q_bytes)]
            scale = 2.0
        scales.append(scale)

        row_decoded = []
        for col, b in enumerate(q_bytes):
            shuffled_block[_rocm_shuffle_index(row, col, head_dim)] = b
            if b == 0x80:
                row_decoded.append(0.0)
            elif b == 0x7F:
                row_decoded.append(224.0 * scale)
            elif b == 0xFF:
                row_decoded.append(-224.0 * scale)
            else:
                row_decoded.append(fnuz_byte_to_float(b) * scale)
        expected_decoded.append(row_decoded)

    val_len = block_size * head_dim
    shuffled_block[val_len:] = struct.pack(f"<{block_size}f", *scales)

    converted = unshuffle_and_convert_indexer_k_bytes(
        shuffled_block, block_size=block_size, head_dim=head_dim
    )
    conv_scales = struct.unpack(f"<{block_size}f", converted[val_len:])

    for row in range(block_size):
        assert conv_scales[row] == scales[row] * 0.5
        for col in range(head_dim):
            fn_byte = converted[row * head_dim + col]
            actual = fn_byte_to_float(fn_byte) * conv_scales[row]
            assert actual == expected_decoded[row][col]


def test_mooncake_overlay_hook_respects_pull_tasks_count():
    """Overlay stashes CPU-only in process_pulling_result and converts on main thread in get_finished."""
    block_size = 64
    head_dim = INDEXER_HEAD_DIM
    val_len = block_size * head_dim

    # Build 2 blocks: block 0 (unpulled sentinel) and block 2 (pulled from ROCm P).
    src_block = bytearray(block_size * INDEXER_ENTRY_BYTES)
    for row in range(block_size):
        for col in range(head_dim):
            src_block[_rocm_shuffle_index(row, col, head_dim)] = ((row + col) % 126) + 1
    src_block[val_len:] = struct.pack(f"<{block_size}f", *([4.0] * block_size))

    class FakeCache:
        dtype = "fake_u8"
        device = SimpleNamespace(type="cpu")

    class FakeMooncakeWorker:
        def __init__(self) -> None:
            self.is_kv_consumer = True
            self.finished_recving_reqs: set[str] = set()
            self.device_kv_caches = {"model.layers.0.self_attn.indexer.k_cache": FakeCache()}

        def process_pulling_result(self, response, pull_metas) -> None:
            for req_id in response.ok_reqs or ():
                meta = pull_metas[req_id]
                meta.pull_tasks_count -= 1
                if meta.pull_tasks_count == 0 and any(meta.local_block_ids):
                    self.finished_recving_reqs.add(meta.d_req_id)

        def get_finished(self):
            done = set(self.finished_recving_reqs)
            self.finished_recving_reqs.clear()
            return None, done or None

    import mooncake_cross_vendor_overlay as overlay_mod

    orig_conv = overlay_mod.convert_pulled_blocks_for_worker
    captured: list[list[list[int]]] = []
    overlay_mod.convert_pulled_blocks_for_worker = (
        lambda worker, blocks, **kw: captured.append(blocks)
    )
    try:
        assert install_mooncake_cross_vendor_overlay(
            FakeMooncakeWorker, convert_mla_fp8=False, null_block_id=-1
        )
        # Re-install is idempotent.
        assert not install_mooncake_cross_vendor_overlay(FakeMooncakeWorker)

        worker = FakeMooncakeWorker()
        meta = SimpleNamespace(
            d_req_id="d-req-1",
            local_block_ids=[[2], [-1, 2]],
            pull_tasks_count=2,
            failed=False,
        )
        pull_metas = {"p-req-1": meta}
        # Rank 0 finishes (count 2 -> 1): must NOT stash or convert yet.
        worker.process_pulling_result(SimpleNamespace(ok_reqs=["p-req-1"]), pull_metas)
        assert captured == []
        assert getattr(worker, "_pending_cross_vendor_blocks", {}) == {}
        assert worker.get_finished() == (None, None)

        # Rank 1 finishes (count 1 -> 0): stashes on receiver thread, NO GPU convert yet.
        worker.process_pulling_result(SimpleNamespace(ok_reqs=["p-req-1"]), pull_metas)
        assert captured == []
        assert worker._pending_cross_vendor_blocks == {"d-req-1": [[2], [-1, 2]]}
        assert worker.finished_recving_reqs == {"d-req-1"}

        # Main GPU worker thread polls get_finished(): converts once & clears pending entry.
        assert worker.get_finished() == (None, {"d-req-1"})
        assert captured == [[[2], [-1, 2]]]
        assert worker._pending_cross_vendor_blocks == {}
    finally:
        overlay_mod.convert_pulled_blocks_for_worker = orig_conv


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in local environment")
def test_torch_indexer_and_mla_fp8_conversion():
    """Verify PyTorch tensor converters against native `torch.float8_e4m3fn` / `fnuz`."""
    from indexer_fnuz_to_fn import (
        convert_mla_fp8_blocks,
        unshuffle_and_convert_indexer_k_torch,
    )

    block_size = 64
    head_dim = INDEXER_HEAD_DIM
    num_blocks = 4

    rng = torch.Generator().manual_seed(7)
    raw = torch.randn((block_size, head_dim), generator=rng, dtype=torch.float32) * 10.0
    amax = raw.abs().amax(dim=-1)
    scale = torch.pow(2.0, torch.ceil(torch.log2(torch.clamp(amax, min=1e-4) / 224.0)))
    q_fnuz = (raw / scale[:, None]).to(torch.float8_e4m3fnuz)
    q_u8 = q_fnuz.view(torch.uint8)

    # Shuffle into block 2, leave block 0/1/3 as sentinel 0xAA.
    kv_cache = torch.full(
        (num_blocks, block_size, INDEXER_ENTRY_BYTES), 0xAA, dtype=torch.uint8
    )
    shuffled = (
        q_u8.reshape(
            block_size // BLOCK_TILE_SIZE,
            BLOCK_TILE_SIZE,
            head_dim // HEAD_TILE_SIZE,
            HEAD_TILE_SIZE,
        )
        .transpose(1, 2)
        .reshape(block_size * head_dim)
    )
    flat_cache = kv_cache.view(num_blocks, -1)
    flat_cache[2, : block_size * head_dim] = shuffled
    flat_cache[2, block_size * head_dim :] = scale.to(torch.float32).view(torch.uint8)

    # Duplicate block_ids ([2, 2, -1]) must deduplicate so scale *= 0.5 applies only ONCE.
    unshuffle_and_convert_indexer_k_torch(kv_cache, [2, 2, -1])

    # Sentinel blocks must remain untouched.
    assert torch.equal(
        kv_cache[0], torch.full((block_size, INDEXER_ENTRY_BYTES), 0xAA, dtype=torch.uint8)
    )
    assert torch.equal(
        kv_cache[3], torch.full((block_size, INDEXER_ENTRY_BYTES), 0xAA, dtype=torch.uint8)
    )

    # Block 2 decoded via torch.float8_e4m3fn must equal original float8_e4m3fnuz decode.
    conv_vals = flat_cache[2, : block_size * head_dim].view(block_size, head_dim).view(
        torch.float8_e4m3fn
    )
    conv_scales = flat_cache[2, block_size * head_dim :].view(torch.float32)
    decoded_fn = conv_vals.to(torch.float32) * conv_scales[:, None]
    decoded_fnuz = q_fnuz.to(torch.float32) * scale[:, None]
    assert torch.equal(decoded_fn, decoded_fnuz)

    # Also check optional MLA FP8 LUT on all 256 byte patterns (with duplicate block_ids).
    mla_cache = torch.arange(256, dtype=torch.uint8).reshape(1, 256).repeat(2, 1)
    convert_mla_fp8_blocks(mla_cache, [1, 1])
    assert torch.equal(mla_cache[0], torch.arange(256, dtype=torch.uint8))
    converted_vals = mla_cache[1].view(torch.float8_e4m3fn)
    assert not torch.isnan(converted_vals.to(torch.float32)).any()

    # Reverse direction: CUDA NORMAL+FN -> ROCm SHUFFLE+FNUZ.
    from indexer_fnuz_to_fn import shuffle_and_convert_indexer_fn_to_fnuz_torch

    rev_cache = kv_cache.clone()
    shuffle_and_convert_indexer_fn_to_fnuz_torch(rev_cache, [2, 2, -1])
    rev_scales = rev_cache.view(num_blocks, -1)[2, block_size * head_dim :].view(torch.float32)
    assert torch.equal(rev_scales, scale)

    # Also verify 4D [num_blocks, 1, block_size, entry_bytes] in-place conversion (vLLM v0.32.0 layout).
    kv_4d = kv_cache.clone().unsqueeze(1)
    shuffle_and_convert_indexer_fn_to_fnuz_torch(kv_4d, [2])
    unshuffle_and_convert_indexer_k_torch(kv_4d, [2])
    assert torch.equal(kv_4d.squeeze(1), kv_cache)

    mla_4d = torch.arange(256, dtype=torch.uint8).reshape(1, 1, 1, 256).repeat(2, 1, 1, 1)
    convert_mla_fp8_blocks(mla_4d, [1])
    assert torch.equal(mla_4d[1].squeeze(), mla_cache[1])


def test_all_256_fn_bytes_reverse_equivalence_with_double_scale():
    """Every finite FN byte matches FNUZ at 2.0x scale with 0.0 ULP error (no 0x80 NaN emitted)."""
    test_scales = [1.0, 0.25, 4.0, 2.0**-10, 2.0**8]
    for byte in range(256):
        sanitized = sanitize_fn_byte_for_fnuz_double_scale(byte)
        assert sanitized != 0x80, "Reverse sanitizer must never emit FNUZ NaN 0x80"
        fnuz_val = fnuz_byte_to_float(sanitized)
        assert not math.isnan(fnuz_val)
        if byte in (0x80, 0x7F, 0xFF):
            assert sanitized == 0x00 and fnuz_val == 0.0
            continue
        fn_val = fn_byte_to_float(byte)
        for s in test_scales:
            assert fnuz_val * (2.0 * s) == fn_val * s


def test_mla_fn_to_fnuz_lut_all_256_bytes():
    """256-entry reverse MLA LUT maps every FN byte to finite FNUZ without 0x80 NaN."""
    assert len(FN_TO_FNUZ_LUT) == 256
    for b in (0x00, 0x80, 0x7F, 0xFF):
        assert FN_TO_FNUZ_LUT[b] == 0x00
    for byte in range(256):
        fnuz_b = FN_TO_FNUZ_LUT[byte]
        assert fnuz_b != 0x80
        if byte in (0x00, 0x80, 0x7F, 0xFF):
            continue
        fn_v = fn_byte_to_float(byte)
        fnuz_v = fnuz_byte_to_float(fnuz_b)
        if abs(fn_v) <= 240.0:
            if abs(fn_v) >= 2.0**-7:
                rel = abs(fnuz_v - fn_v) / abs(fn_v)
                assert rel <= 0.125
        else:
            assert abs(fnuz_v) == 240.0


def test_indexer_roundtrip_rocm_cuda_rocm_bytes():
    """Realistic ROCm FNUZ+SHUFFLE block survives ROCm -> CUDA -> ROCm roundtrip bit-for-bit."""
    rng = random.Random(123)
    block_size = 64
    head_dim = INDEXER_HEAD_DIM
    val_len = block_size * head_dim
    rocm_block = bytearray(block_size * INDEXER_ENTRY_BYTES)
    scales: list[float] = []
    for row in range(block_size):
        q_bytes, scale = _quantize_fnuz_ue8m0(
            [rng.uniform(-12.0, 12.0) for _ in range(head_dim)]
        )
        scales.append(scale)
        for col, b in enumerate(q_bytes):
            rocm_block[_rocm_shuffle_index(row, col, head_dim)] = b
    rocm_block[val_len:] = struct.pack(f"<{block_size}f", *scales)

    cuda_block = unshuffle_and_convert_indexer_k_bytes(rocm_block, block_size=block_size)
    roundtrip = shuffle_and_convert_indexer_fn_to_fnuz_bytes(cuda_block, block_size=block_size)
    assert roundtrip == rocm_block


def test_overlay_install_if_enabled_fail_fast_and_stats(tmp_path, monkeypatch, caplog):
    """C-1: install_if_enabled fails fast on error, tracks thread-safe stats, logs & writes file."""
    import json
    import logging
    import types

    reset_conversion_stats()
    monkeypatch.delenv("MOONCAKE_CROSS_VENDOR_SRC", raising=False)
    assert install_if_enabled() is False

    monkeypatch.setenv("MOONCAKE_CROSS_VENDOR_SRC", "bad_vendor")
    with pytest.raises(ValueError, match="Unsupported"):
        install_if_enabled(fail_fast=True)
    assert install_if_enabled(fail_fast=False) is False

    # Missing vLLM module with fail_fast=True must raise instead of silently continuing.
    monkeypatch.setenv("MOONCAKE_CROSS_VENDOR_SRC", "rocm_fnuz")
    for mod_name in list(sys.modules):
        if mod_name == "vllm" or mod_name.startswith("vllm."):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
    with pytest.raises(ImportError):
        install_if_enabled(fail_fast=True)

    # Inject a fake vllm MooncakeConnectorWorker module and verify idempotent True return.
    class FakeConnectorWorker:
        def process_pulling_result(self, response, pull_metas):
            return None

        def get_finished(self):
            return None, None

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
    assert install_if_enabled(fail_fast=True) is True
    # Second call in same process (e.g. sitecustomize + pre-flight assert) must still return True.
    assert install_if_enabled(fail_fast=True) is True

    # Verify stats tracking, file output, and INFO logging in convert_pulled_blocks_for_worker.
    import mooncake_cross_vendor_overlay as overlay_mod

    stats_file = tmp_path / "overlay_stats.json"
    monkeypatch.setenv("MOONCAKE_OVERLAY_STATS_FILE", str(stats_file))
    monkeypatch.setenv("MOONCAKE_OVERLAY_LOG_EVERY", "2")
    called_idx: list[list[int]] = []
    called_mla: list[list[int]] = []
    monkeypatch.setattr(overlay_mod, "_is_indexer_k_layer", lambda n, s, c: n.endswith(".indexer.k_cache"))
    monkeypatch.setattr(overlay_mod, "_is_mla_fp8_layer", lambda s, c, **kw: s == "mla_fp8")
    monkeypatch.setattr(overlay_mod, "convert_indexer_k_blocks", lambda c, ids: called_idx.append(list(ids)))
    monkeypatch.setattr(overlay_mod, "convert_mla_fp8_blocks", lambda c, ids: called_mla.append(list(ids)))

    worker = SimpleNamespace(
        device_kv_caches={
            "model.layers.0.self_attn.indexer.k_cache": object(),
            "model.layers.0.self_attn.mla": object(),
        },
        _layer_specs={"model.layers.0.self_attn.mla": "mla_fp8"},
        kv_cache_config=SimpleNamespace(
            transfer_group_index_by_layer={
                "model.layers.0.self_attn.indexer.k_cache": 0,
                "model.layers.0.self_attn.mla": 0,
            }
        ),
    )

    with caplog.at_level(logging.INFO, logger=overlay_mod.logger.name):
        res = convert_pulled_blocks_for_worker(
            worker, [[2, 5, 2, -1]], convert_mla_fp8=True, null_block_id=-1
        )
    assert res == {"indexer_blocks": 2, "mla_blocks": 2}
    assert called_idx == [[2, 5, 2]]
    assert called_mla == [[2, 5, 2]]

    snap = get_conversion_stats()
    assert snap["converted_requests"] == 1
    assert snap["converted_indexer_blocks"] == 2
    assert snap["converted_mla_blocks"] == 2
    assert stats_file.exists()
    written = json.loads(stats_file.read_text(encoding="utf-8"))
    assert written["converted_indexer_blocks"] == 2
    assert written["converted_mla_blocks"] == 2
    assert any("converted_indexer_blocks=2" in rec.message and "elapsed_ms=" in rec.message for rec in caplog.records)


def test_verify_real_indexer_block_offline():
    """C-2: real-layout block comparison passes after conversion and fails if unconverted."""
    import verify_real_indexer_block as vrib

    k_rows = vrib.generate_deterministic_k_f32(seed=42, block_size=64, head_dim=128)
    rocm_dump = vrib._simulate_kernel_dump(k_rows, is_rocm=True)
    cuda_dump = vrib._simulate_kernel_dump(k_rows, is_rocm=False)
    passed, report = vrib.compare_dumps(rocm_dump, cuda_dump, min_cos_sim=0.999)
    assert passed is True
    assert report["non_finite_count"] == 0
    assert report["cos_sim_converted_vs_cuda"] > 0.999
    assert report["unconverted_cos_sim"] < 0.8

    # Corrupting ROCm dump with unconverted CUDA bytes (wrong unshuffle) must fail.
    bad_dump = dict(rocm_dump)
    bad_dump["block_hex"] = cuda_dump["block_hex"]
    bad_passed, bad_report = vrib.compare_dumps(bad_dump, cuda_dump, min_cos_sim=0.999)
    assert bad_passed is False
    assert bad_report["cos_sim_converted_vs_cuda"] < 0.9


def test_gate0_ref_vs_ref_noise_floor_and_mtp_default(monkeypatch):
    """C-5: noise-floor threshold max(0.05, 1.25 * ref_vs_ref_kl) & MTP default 2.4."""
    import gate0_cross_vendor_verify as g0

    assert abs(g0.compute_effective_kl_threshold(0.05, 0.02) - 0.05) < 1e-12
    assert abs(g0.compute_effective_kl_threshold(0.05, 0.08) - 0.10) < 1e-12

    def _make_resp(tok_a_lp: float, tok_b_lp: float):
        return {
            "choices": [
                {
                    "message": {"content": "ok"},
                    "logprobs": {
                        "content": [
                            {
                                "top_logprobs": [
                                    {"token": "A", "logprob": tok_a_lp},
                                    {"token": "B", "logprob": tok_b_lp},
                                ]
                            }
                        ]
                    },
                }
            ]
        }

    # Construct distributions with controlled KL:
    # ref: A=-0.05, B=-3.0; ref_b: A=-0.50, B=-0.95 (ref_vs_ref_kl > 0.10)
    # cand_pass: A=-0.30, B=-1.35 (cand_kl < 1.25 * ref_vs_ref_kl)
    # cand_fail: A=-2.50, B=-0.09 (cand_kl > 1.25 * ref_vs_ref_kl)
    def fake_chat(base_url, model, prompt, **kw):
        if base_url == "http://ref-a":
            return _make_resp(-0.05, -3.0)
        if base_url == "http://ref-b":
            return _make_resp(-0.50, -0.95)
        if base_url == "http://cand-pass":
            return _make_resp(-0.30, -1.35)
        return _make_resp(-2.50, -0.09)

    monkeypatch.setattr(g0, "chat_completion", fake_chat)

    ok_pass, res_pass = g0.run_parity_check(
        "http://ref-a",
        "m",
        "http://cand-pass",
        "m",
        ["p0"],
        max_tokens=8,
        kl_threshold=0.05,
        timeout_s=5.0,
        api_key=None,
        ref_b_url="http://ref-b",
        ref_b_model="m",
    )
    assert ok_pass is True
    assert res_pass["ref_vs_ref_kl"] > 0.05
    assert res_pass["cand_kl"] <= res_pass["effective_kl_threshold"]

    ok_fail, res_fail = g0.run_parity_check(
        "http://ref-a",
        "m",
        "http://cand-fail",
        "m",
        ["p0"],
        max_tokens=8,
        kl_threshold=0.05,
        timeout_s=5.0,
        api_key=None,
        ref_b_url="http://ref-b",
        ref_b_model="m",
    )
    assert ok_fail is False
    assert res_fail["cand_kl"] > res_fail["effective_kl_threshold"]

    # Verify default --mtp-min-tokens-per-step is 2.4.
    monkeypatch.setattr(g0, "resolve_model_id", lambda *a, **kw: "m")
    monkeypatch.setattr(g0, "run_smoke_check", lambda *a, **kw: (True, {"passed": True}))
    monkeypatch.setattr(
        g0,
        "sample_mtp_metrics_baseline",
        lambda urls, timeout_s=30.0: {
            u: {"num_drafts": 10.0, "num_draft_tokens": 30.0, "num_accepted_tokens": 15.0}
            for u in urls
        },
    )
    captured_mtp_min: list[float] = []

    def fake_mtp(urls, min_tps, timeout_s, **kw):
        captured_mtp_min.append(min_tps)
        return True, {"passed": True, "min_tokens_per_step": min_tps}

    monkeypatch.setattr(g0, "run_mtp_metrics_check", fake_mtp)
    rc = g0.main(["--cand-url", "http://cand", "--skip-niah", "--decode-metrics-url", "http://d/metrics"])
    assert rc == 0
    assert captured_mtp_min == [2.4]


def test_gate0_incremental_mtp_metrics_after_minus_before(monkeypatch):
    """Verify Gate 0 MTP check uses after - before delta when baseline is provided."""
    import gate0_cross_vendor_verify as g0

    before_text = (
        "vllm:spec_decode_num_drafts_total 1000\n"
        "vllm:spec_decode_num_draft_tokens_total 3000\n"
        "vllm:spec_decode_num_accepted_tokens_total 2000\n"
    )
    after_text = (
        "vllm:spec_decode_num_drafts_total 1100\n"
        "vllm:spec_decode_num_draft_tokens_total 3300\n"
        "vllm:spec_decode_num_accepted_tokens_total 2100\n"
    )
    responses = iter([before_text, after_text])
    monkeypatch.setattr(g0, "_http_text", lambda url, timeout_s=30.0: next(responses))

    baseline = g0.sample_mtp_metrics_baseline(["http://d/metrics"])
    ok, res = g0.run_mtp_metrics_check(
        ["http://d/metrics"],
        min_tokens_per_step=2.4,
        timeout_s=5.0,
        baseline_by_url=baseline,
    )
    assert ok is False
    assert res["measurement_mode"] == "incremental"
    assert res["combined_num_drafts"] == 100.0
    assert res["combined_num_accepted_tokens"] == 100.0
    assert abs(res["combined_avg_tokens_per_step"] - 2.0) < 1e-9


def test_convert_mla_fp8_blocks_prefers_triton_on_cuda(monkeypatch):
    """Verify convert_mla_fp8_blocks prefers convert_mla_fp8_triton on contiguous CUDA tensors."""
    import indexer_fnuz_to_fn as mod

    called: list[str] = []
    fake_torch = SimpleNamespace(name="fake_torch")
    fake_cuda_tensor = SimpleNamespace(
        device=SimpleNamespace(type="cuda"),
        is_contiguous=lambda: True,
    )
    fake_cpu_tensor = SimpleNamespace(
        device=SimpleNamespace(type="cpu"),
        is_contiguous=lambda: True,
    )
    monkeypatch.setattr(mod, "torch", fake_torch)
    monkeypatch.setattr(mod, "_HAS_TRITON", True)
    monkeypatch.setattr(mod, "convert_mla_fp8_triton", lambda cache, ids, **kw: called.append("triton"))
    monkeypatch.setattr(mod, "convert_mla_fp8_torch", lambda cache, ids, **kw: called.append("torch"))

    mod.convert_mla_fp8_blocks(fake_cuda_tensor, [1, 2])
    mod.convert_mla_fp8_blocks(fake_cuda_tensor, [1, 2], prefer_triton=False)
    mod.convert_mla_fp8_blocks(fake_cpu_tensor, [1, 2])
    assert called == ["triton", "torch", "torch"]


def test_overlay_kv_cache_groups_fallback_uint8_576_and_zero_match_fail_fast(monkeypatch):
    """Audit C-1 fixes: kv_cache_groups fallback, uint8 576B MLA, 656B guard, and zero-match fail-fast."""
    import mooncake_cross_vendor_overlay as overlay_mod

    reset_conversion_stats()

    class FakeTensor:
        def __init__(self, shape, dtype):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype

        def element_size(self):
            return 1 if self.dtype in ("uint8", "float8_e4m3fn") else 2

    fake_torch = SimpleNamespace(
        uint8="uint8",
        float8_e4m3fn="float8_e4m3fn",
        float8_e4m3fnuz="float8_e4m3fnuz",
    )
    monkeypatch.setattr(overlay_mod, "torch", fake_torch)

    idx_calls: list[tuple[str, list[int]]] = []
    mla_calls: list[tuple[str, list[int]]] = []
    monkeypatch.setattr(overlay_mod, "convert_indexer_k_blocks", lambda c, ids: idx_calls.append((str(c.shape), list(ids))))
    monkeypatch.setattr(overlay_mod, "convert_mla_fp8_blocks", lambda c, ids: mla_calls.append((str(c.shape), list(ids))))

    # 1. Worker WITHOUT _layer_specs: specs come only from kv_cache_config.kv_cache_groups.
    worker = SimpleNamespace(
        device_kv_caches={
            "model.layers.0.self_attn.indexer": FakeTensor((2, 64, 132), "uint8"),
            "model.layers.0.self_attn.mla_kv": FakeTensor((2, 64, 576), "uint8"),
        },
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(
                    kv_cache_spec=SimpleNamespace(dtype="uint8", head_size=132, cache_role="SparseCacheRole.INDEXER"),
                    layer_names=["model.layers.0.self_attn.indexer"],
                ),
                SimpleNamespace(
                    kv_cache_spec=SimpleNamespace(dtype="torch.float8_e4m3fn", head_size=576),
                    layer_names=["model.layers.0.self_attn.mla_kv"],
                ),
            ]
        ),
    )
    res = convert_pulled_blocks_for_worker(worker, [[1], [1]], convert_mla_fp8=True)
    assert res == {"indexer_blocks": 1, "mla_blocks": 1}
    assert len(idx_calls) == 1 and len(mla_calls) == 1

    # 2. uint8 576B detection works even without layer_spec when convert_mla_fp8=True.
    worker_no_spec = SimpleNamespace(
        device_kv_caches={
            "model.layers.0.self_attn.indexer": FakeTensor((2, 64, 132), "uint8"),
            "model.layers.0.self_attn.mla_kv": FakeTensor((2, 64, 576), "uint8"),
        },
    )
    res2 = convert_pulled_blocks_for_worker(worker_no_spec, [[0]], convert_mla_fp8=True)
    assert res2 == {"indexer_blocks": 1, "mla_blocks": 1}

    # 3. 656B fp8_ds_mla layout must fail-fast instead of corrupting scales/BF16 RoPE.
    worker_ds_mla = SimpleNamespace(
        device_kv_caches={
            "model.layers.0.self_attn.indexer": FakeTensor((2, 64, 132), "uint8"),
            "model.layers.0.self_attn.mla_kv": FakeTensor((2, 64, 656), "uint8"),
        },
    )
    with pytest.raises(RuntimeError, match="fp8_ds_mla"):
        convert_pulled_blocks_for_worker(worker_ds_mla, [[0]], convert_mla_fp8=True)

    # 4. Zero indexer blocks matched when pulled blocks & device_kv_caches are non-empty must fail-fast.
    worker_no_indexer = SimpleNamespace(
        device_kv_caches={
            "model.layers.0.self_attn.mla_kv": FakeTensor((2, 64, 576), "bfloat16"),
        },
    )
    with pytest.raises(RuntimeError, match="matched zero target caches"):
        convert_pulled_blocks_for_worker(worker_no_indexer, [[0]], convert_mla_fp8=False)

    # 5. convert_mla_fp8=True with zero MLA FP8 layers matched must fail-fast.
    worker_no_mla_fp8 = SimpleNamespace(
        device_kv_caches={
            "model.layers.0.self_attn.indexer": FakeTensor((2, 64, 132), "uint8"),
            "model.layers.0.self_attn.mla_kv": FakeTensor((2, 64, 576), "bfloat16"),
        },
    )
    with pytest.raises(RuntimeError, match="matched zero target caches"):
        convert_pulled_blocks_for_worker(worker_no_mla_fp8, [[0]], convert_mla_fp8=True)

    # 6. 4D [num_blocks, 1, block_size, D] layout (vLLM v0.32.0 V2 runner / FlashInferMLABackend).
    idx_calls.clear()
    mla_calls.clear()
    worker_4d = SimpleNamespace(
        device_kv_caches={
            "model.layers.0.self_attn.indexer.k_cache": FakeTensor((20442, 1, 64, 132), "uint8"),
            "model.layers.0.self_attn.mla_kv": FakeTensor((20442, 1, 64, 576), "uint8"),
        },
    )
    res_4d = convert_pulled_blocks_for_worker(worker_4d, [[3, 7]], convert_mla_fp8=True)
    assert res_4d == {"indexer_blocks": 2, "mla_blocks": 2}
    assert idx_calls == [("(20442, 1, 64, 132)", [3, 7])]
    assert mla_calls == [("(20442, 1, 64, 576)", [3, 7])]

    # 4D 656B fp8_ds_mla layout must still fail-fast.
    worker_4d_ds = SimpleNamespace(
        device_kv_caches={
            "model.layers.0.self_attn.indexer.k_cache": FakeTensor((2, 1, 64, 132), "uint8"),
            "model.layers.0.self_attn.mla_kv": FakeTensor((2, 1, 64, 656), "uint8"),
        },
    )
    with pytest.raises(RuntimeError, match="fp8_ds_mla"):
        convert_pulled_blocks_for_worker(worker_4d_ds, [[0]], convert_mla_fp8=True)


def test_as_3d_indexer_view_4d_normalization(monkeypatch):
    """Verify _as_3d_indexer_view normalizes 4D [N, 1, B, D] to 3D [N, B, D] zero-copy."""
    import indexer_fnuz_to_fn as mod

    monkeypatch.setattr(mod, "torch", SimpleNamespace(uint8="uint8"))

    class FakeArr:
        def __init__(self, shape, dtype="uint8"):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype

        def squeeze(self, dim):
            new_shape = tuple(s for i, s in enumerate(self.shape) if i != dim)
            return FakeArr(new_shape, self.dtype)

    v3 = mod._as_3d_indexer_view(FakeArr((4, 1, 64, 132)))
    assert v3.shape == (4, 64, 132)

    with pytest.raises(ValueError, match="Expected uint8"):
        mod._as_3d_indexer_view(FakeArr((4, 2, 64, 132)))
