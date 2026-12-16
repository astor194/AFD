#!/usr/bin/env python3
"""Real-kernel single-block verification for reverse CUDA (ffn-0) -> ROCm (attn-0/attn-1) Indexer K cache.

Invokes the actual vLLM CUDA (`vllm._custom_ops.indexer_k_quant_and_cache`) and
ROCm (`indexer_k_quant_and_cache_triton`) kernels on identical deterministic input,
converts the CUDA NORMAL+FN block via `shuffle_and_convert_indexer_fn_to_fnuz_bytes`
(and `shuffle_and_convert_indexer_fn_to_fnuz_torch`), and verifies element-wise
accuracy & cosine similarity (`cos_sim > 0.999`, `non_finite_count == 0`) while
confirming unconverted CUDA bytes fail when read as ROCm SHUFFLE+FNUZ.

Modes:
  dump-cuda   Run on CUDA-Accelerator (ffn-0) to dump real CUDA NORMAL+FN block_size=64 block.
  dump-rocm   Run on ROCm-Accelerator (attn-0/attn-1) to dump real ROCm SHUFFLE+FNUZ block_size=64 block.
  compare     Convert CUDA dump -> ROCm SHUFFLE+FNUZ and compare against ROCm dump.
  self-test   Offline CPU verification without GPUs.
"""

from __future__ import annotations
import os as _os, sys as _sys
_REPO_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..'))
for _sub in ('overlay', 'routing', 'xmesh', 'bridge', 'kernels', 'tests'):
    _p = _os.path.join(_REPO_ROOT, _sub)
    if _os.path.isdir(_p) and _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
import hashlib
import json
import math
import random
import struct
import sys
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent.parent / "overlay"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from indexer_fnuz_to_fn_v2 import (  # noqa: E402
    BLOCK_TILE_SIZE,
    HEAD_TILE_SIZE,
    INDEXER_ENTRY_BYTES,
    INDEXER_HEAD_DIM,
    fn_byte_to_float,
    fnuz_byte_to_float,
    shuffle_and_convert_indexer_fn_to_fnuz_bytes,
    shuffle_and_convert_indexer_fn_to_fnuz_torch,
)

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


DEFAULT_PROMPT = (
    "Verify reverse cross-vendor DeepSeek-V3.2 / GLM-5.3 DSA Indexer K cache equivalence "
    "from CUDA-Accelerator (float8_e4m3fn + NORMAL) to ROCm-Accelerator (float8_e4m3fnuz + 16x16 SHUFFLE)."
)


def derive_seed(seed: int, prompt: str | None) -> int:
    if not prompt:
        return seed
    digest = hashlib.sha256(f"{seed}:{prompt}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFFFFFF


def generate_deterministic_k_f32(
    *,
    seed: int = 42,
    prompt: str | None = DEFAULT_PROMPT,
    block_size: int = 64,
    head_dim: int = INDEXER_HEAD_DIM,
) -> list[list[float]]:
    eff_seed = derive_seed(seed, prompt)
    rng = random.Random(eff_seed)
    rows: list[list[float]] = []
    for row_idx in range(block_size):
        row_scale = 0.5 + 4.0 * ((row_idx % 7) + 1) / 7.0
        rows.append([round(rng.gauss(0.0, row_scale), 4) for _ in range(head_dim)])
    return rows


def _input_sha256(k_rows: list[list[float]]) -> str:
    h = hashlib.sha256()
    for row in k_rows:
        h.update(struct.pack(f"<{len(row)}f", *row))
    return h.hexdigest()


def _save_dump(path: str | Path, payload: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix == ".pt":
        if torch is None:
            raise RuntimeError("PyTorch is required to save .pt dump files")
        pt_payload = dict(payload)
        pt_payload["block_tensor"] = torch.tensor(
            list(bytes.fromhex(payload["block_hex"])), dtype=torch.uint8
        ).reshape(payload["shape"])
        torch.save(pt_payload, p)
    else:
        p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _load_dump(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if p.suffix == ".pt":
        if torch is None:
            raise RuntimeError("PyTorch is required to load .pt dump files")
        data = torch.load(p, map_location="cpu", weights_only=False)
        if "block_hex" not in data and "block_tensor" in data:
            t = data["block_tensor"].to(torch.uint8).contiguous().view(-1)
            data["block_hex"] = bytes(t.tolist()).hex()
            data["shape"] = list(data["block_tensor"].shape)
        return data
    return json.loads(p.read_text(encoding="utf-8"))


def _resolve_input_k_rows(args: argparse.Namespace) -> list[list[float]]:
    if getattr(args, "input_json", None):
        raw = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
        return raw["k_input_f32"]
    return generate_deterministic_k_f32(
        seed=args.seed,
        prompt=args.prompt,
        block_size=args.block_size,
        head_dim=args.head_dim,
    )


def dump_cuda_block(
    *,
    k_rows: list[list[float]],
    block_size: int = 64,
    head_dim: int = INDEXER_HEAD_DIM,
    quant_block_size: int = 128,
    scale_fmt: str = "ue8m0",
) -> dict[str, Any]:
    if torch is None or not torch.cuda.is_available():
        raise RuntimeError("PyTorch with CUDA GPU support is required for dump-cuda")

    from vllm import _custom_ops as ops

    k_gpu = torch.tensor(k_rows, dtype=torch.bfloat16, device="cuda")
    kv_cache = torch.zeros((1, block_size, head_dim + 4), dtype=torch.uint8, device="cuda")
    slot_mapping = torch.arange(block_size, dtype=torch.int64, device="cuda")

    ops.indexer_k_quant_and_cache(
        k_gpu,
        kv_cache,
        slot_mapping,
        quant_block_size,
        scale_fmt,
    )
    torch.cuda.synchronize()

    raw_bytes = bytes(kv_cache.cpu().contiguous().view(-1).tolist())
    return {
        "vendor": "nvidia_cuda",
        "kernel": "vllm._custom_ops.indexer_k_quant_and_cache",
        "layout": "NORMAL",
        "fp8_format": "float8_e4m3fn",
        "torch_version": torch.__version__,
        "cuda_version": getattr(torch.version, "cuda", None),
        "device_name": torch.cuda.get_device_name(0),
        "shape": [1, block_size, head_dim + 4],
        "block_size": block_size,
        "head_dim": head_dim,
        "quant_block_size": quant_block_size,
        "scale_fmt": scale_fmt,
        "input_sha256": _input_sha256(k_rows),
        "k_input_f32": k_rows,
        "block_hex": raw_bytes.hex(),
    }


def dump_rocm_block(
    *,
    k_rows: list[list[float]],
    block_size: int = 64,
    head_dim: int = INDEXER_HEAD_DIM,
    quant_block_size: int = 128,
    scale_fmt: str = "ue8m0",
) -> dict[str, Any]:
    if torch is None or not torch.cuda.is_available():
        raise RuntimeError("PyTorch with ROCm/HIP GPU support is required for dump-rocm")

    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
        indexer_k_quant_and_cache_triton,
    )

    k_gpu = torch.tensor(k_rows, dtype=torch.bfloat16, device="cuda")
    kv_cache = torch.zeros((1, block_size, head_dim + 4), dtype=torch.uint8, device="cuda")
    slot_mapping = torch.arange(block_size, dtype=torch.int64, device="cuda")

    indexer_k_quant_and_cache_triton(
        k_gpu,
        kv_cache,
        slot_mapping,
        quant_block_size,
        scale_fmt,
    )
    torch.cuda.synchronize()

    raw_bytes = bytes(kv_cache.cpu().contiguous().view(-1).tolist())
    return {
        "vendor": "amd_rocm",
        "kernel": "vllm.v1.attention.ops.rocm_aiter_mla_sparse.indexer_k_quant_and_cache_triton",
        "layout": "SHUFFLE" if block_size > 1 else "NORMAL",
        "fp8_format": "float8_e4m3fnuz",
        "torch_version": torch.__version__,
        "hip_version": getattr(torch.version, "hip", None),
        "device_name": torch.cuda.get_device_name(0),
        "shape": [1, block_size, head_dim + 4],
        "block_size": block_size,
        "head_dim": head_dim,
        "quant_block_size": quant_block_size,
        "scale_fmt": scale_fmt,
        "input_sha256": _input_sha256(k_rows),
        "k_input_f32": k_rows,
        "block_hex": raw_bytes.hex(),
    }


def _decode_shuffle_fnuz_block(
    block_bytes: bytes | bytearray,
    block_size: int,
    head_dim: int,
) -> tuple[list[float], list[float]]:
    val_len = block_size * head_dim
    scales = list(struct.unpack(f"<{block_size}f", block_bytes[val_len:]))
    tiles_h = head_dim // HEAD_TILE_SIZE
    vals: list[float] = []
    for row in range(block_size):
        s = scales[row]
        tb = row // BLOCK_TILE_SIZE
        rb = row % BLOCK_TILE_SIZE
        for col in range(head_dim):
            th = col // HEAD_TILE_SIZE
            ch = col % HEAD_TILE_SIZE
            idx = (
                tb * (tiles_h * BLOCK_TILE_SIZE * HEAD_TILE_SIZE)
                + th * (BLOCK_TILE_SIZE * HEAD_TILE_SIZE)
                + rb * HEAD_TILE_SIZE
                + ch
            )
            vals.append(fnuz_byte_to_float(block_bytes[idx]) * s)
    return vals, scales


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        if not (math.isfinite(x) and math.isfinite(y)):
            return float("nan")
        dot += x * y
        na += x * x
        nb += y * y
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (math.sqrt(na) * math.sqrt(nb))


def compare_dumps_reverse(
    cuda_dump: dict[str, Any],
    rocm_dump: dict[str, Any],
    *,
    min_cos_sim: float = 0.999,
) -> tuple[bool, dict[str, Any]]:
    """Convert CUDA NORMAL+FN dump -> ROCm SHUFFLE+FNUZ and compare against ROCm dump."""
    cuda_shape = list(cuda_dump["shape"])
    rocm_shape = list(rocm_dump["shape"])
    if cuda_shape != rocm_shape or len(cuda_shape) != 3 or cuda_shape[0] != 1:
        raise ValueError(f"Incompatible shapes: cuda={cuda_shape}, rocm={rocm_shape}")

    block_size = int(cuda_shape[1])
    entry_bytes = int(cuda_shape[2])
    head_dim = entry_bytes - 4
    if head_dim <= 0:
        raise ValueError(f"Invalid entry_bytes={entry_bytes}")

    cuda_sha = cuda_dump.get("input_sha256")
    rocm_sha = rocm_dump.get("input_sha256")
    if cuda_sha and rocm_sha and cuda_sha != rocm_sha:
        raise ValueError(
            f"Input tensor mismatch between dumps: cuda={cuda_sha} vs rocm={rocm_sha}"
        )

    cuda_raw = bytes.fromhex(cuda_dump["block_hex"])
    rocm_raw = bytes.fromhex(rocm_dump["block_hex"])
    expected_len = block_size * entry_bytes
    if len(cuda_raw) != expected_len or len(rocm_raw) != expected_len:
        raise ValueError(
            f"Unexpected byte lengths: cuda={len(cuda_raw)}, rocm={len(rocm_raw)}, expected={expected_len}"
        )

    converted_cuda = bytes(
        shuffle_and_convert_indexer_fn_to_fnuz_bytes(
            cuda_raw,
            block_size=block_size,
            head_dim=head_dim,
        )
    )

    torch_converter_exact = None
    if torch is not None:
        t = torch.tensor(list(cuda_raw), dtype=torch.uint8).reshape(1, block_size, entry_bytes)
        shuffle_and_convert_indexer_fn_to_fnuz_torch(t, [0])
        torch_bytes = bytes(t.view(-1).tolist())
        torch_converter_exact = torch_bytes == converted_cuda

    conv_vals, conv_scales = _decode_shuffle_fnuz_block(converted_cuda, block_size, head_dim)
    rocm_vals, rocm_scales = _decode_shuffle_fnuz_block(rocm_raw, block_size, head_dim)
    raw_as_rocm_vals, _ = _decode_shuffle_fnuz_block(cuda_raw, block_size, head_dim)

    non_finite_conv = sum(1 for v in conv_vals if not math.isfinite(v))
    non_finite_rocm = sum(1 for v in rocm_vals if not math.isfinite(v))
    non_finite_total = non_finite_conv + non_finite_rocm

    abs_errs = [abs(a - b) for a, b in zip(conv_vals, rocm_vals) if math.isfinite(a) and math.isfinite(b)]
    max_abs_err = max(abs_errs) if abs_errs else float("inf")
    mean_abs_err = sum(abs_errs) / len(abs_errs) if abs_errs else float("inf")
    rmse = math.sqrt(sum(e * e for e in abs_errs) / len(abs_errs)) if abs_errs else float("inf")
    cos_sim = _cosine_similarity(conv_vals, rocm_vals)
    unconverted_cos_sim = _cosine_similarity(raw_as_rocm_vals, rocm_vals)

    val_len = block_size * head_dim
    byte_matches = sum(1 for a, b in zip(converted_cuda[:val_len], rocm_raw[:val_len]) if a == b)
    scale_matches = sum(1 for a, b in zip(conv_scales, rocm_scales) if a == b)

    cos_vs_input_conv = None
    cos_vs_input_rocm = None
    k_rows = cuda_dump.get("k_input_f32") or rocm_dump.get("k_input_f32")
    if k_rows:
        flat_k = [float(x) for row in k_rows for x in row]
        cos_vs_input_conv = _cosine_similarity(conv_vals, flat_k)
        cos_vs_input_rocm = _cosine_similarity(rocm_vals, flat_k)

    passed = (
        non_finite_total == 0
        and math.isfinite(cos_sim)
        and cos_sim > min_cos_sim
        and (torch_converter_exact in (None, True))
    )

    report: dict[str, Any] = {
        "direction": "cuda_fn_to_rocm_fnuz",
        "passed": passed,
        "shape": [1, block_size, entry_bytes],
        "min_cos_sim": min_cos_sim,
        "cos_sim_converted_cuda_vs_rocm": round(cos_sim, 8) if math.isfinite(cos_sim) else None,
        "unconverted_cos_sim": round(unconverted_cos_sim, 8) if math.isfinite(unconverted_cos_sim) else None,
        "cos_sim_converted_cuda_vs_input": round(cos_vs_input_conv, 8) if cos_vs_input_conv is not None else None,
        "cos_sim_rocm_vs_input": round(cos_vs_input_rocm, 8) if cos_vs_input_rocm is not None else None,
        "max_abs_err": round(max_abs_err, 6) if math.isfinite(max_abs_err) else None,
        "mean_abs_err": round(mean_abs_err, 6) if math.isfinite(mean_abs_err) else None,
        "rmse": round(rmse, 6) if math.isfinite(rmse) else None,
        "value_byte_exact_match_rate": round(byte_matches / val_len, 6),
        "scale_exact_match_rate": round(scale_matches / block_size, 6),
        "non_finite_count": non_finite_total,
        "torch_converter_byte_exact": torch_converter_exact,
        "cuda_meta": {
            "vendor": cuda_dump.get("vendor"),
            "kernel": cuda_dump.get("kernel"),
            "device_name": cuda_dump.get("device_name"),
        },
        "rocm_meta": {
            "vendor": rocm_dump.get("vendor"),
            "kernel": rocm_dump.get("kernel"),
            "device_name": rocm_dump.get("device_name"),
        },
    }
    return passed, report


def _simulate_kernel_dump(
    k_rows: list[list[float]],
    *,
    is_rocm: bool,
    block_size: int = 64,
    head_dim: int = INDEXER_HEAD_DIM,
) -> dict[str, Any]:
    val_len = block_size * head_dim
    buf = bytearray(block_size * (head_dim + 4))
    scales: list[float] = []
    if is_rocm:
        finite_pairs = [(b, fnuz_byte_to_float(b)) for b in range(256) if b != 0x80]
        fp8_max = 224.0
    else:
        finite_pairs = [(b, fn_byte_to_float(b)) for b in range(256) if b not in (0x7F, 0xFF)]
        fp8_max = 448.0

    tiles_h = head_dim // HEAD_TILE_SIZE
    for row in range(block_size):
        amax = max(abs(v) for v in k_rows[row])
        raw_scale = max(1e-4, amax) / fp8_max
        scale = math.ldexp(1.0, math.ceil(math.log2(raw_scale)))
        scales.append(scale)
        tb = row // BLOCK_TILE_SIZE
        rb = row % BLOCK_TILE_SIZE
        for col, v in enumerate(k_rows[row]):
            target = v / scale
            q_b = min(finite_pairs, key=lambda pair: abs(pair[1] - target))[0]
            if is_rocm:
                th = col // HEAD_TILE_SIZE
                ch = col % HEAD_TILE_SIZE
                dst_idx = (
                    tb * (tiles_h * BLOCK_TILE_SIZE * HEAD_TILE_SIZE)
                    + th * (BLOCK_TILE_SIZE * HEAD_TILE_SIZE)
                    + rb * HEAD_TILE_SIZE
                    + ch
                )
            else:
                dst_idx = row * head_dim + col
            buf[dst_idx] = q_b
    buf[val_len:] = struct.pack(f"<{block_size}f", *scales)
    return {
        "vendor": "sim_rocm" if is_rocm else "sim_cuda",
        "kernel": "offline_self_test_sim",
        "shape": [1, block_size, head_dim + 4],
        "block_size": block_size,
        "head_dim": head_dim,
        "input_sha256": _input_sha256(k_rows),
        "k_input_f32": k_rows,
        "block_hex": bytes(buf).hex(),
    }


def run_self_test() -> int:
    k_rows = generate_deterministic_k_f32(seed=42, prompt=DEFAULT_PROMPT, block_size=64, head_dim=128)
    cuda_dump = _simulate_kernel_dump(k_rows, is_rocm=False)
    rocm_dump = _simulate_kernel_dump(k_rows, is_rocm=True)
    passed, report = compare_dumps_reverse(cuda_dump, rocm_dump, min_cos_sim=0.999)
    assert passed, f"Reverse self-test failed: {report}"
    assert report["unconverted_cos_sim"] is None or report["unconverted_cos_sim"] < 0.8
    print(json.dumps({"self_test": "ok", **report}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Dump and compare reverse CUDA -> ROCm DSA Indexer K cache blocks"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name in ("dump-cuda", "dump-rocm"):
        p = sub.add_parser(name, help=f"Dump one real uint8[1,64,132] block on {name.split('-')[1].upper()}")
        p.add_argument("--output", required=True, help="Output dump path (.json or .pt)")
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--prompt", default=DEFAULT_PROMPT)
        p.add_argument("--input-json", default=None)
        p.add_argument("--block-size", type=int, default=64)
        p.add_argument("--head-dim", type=int, default=INDEXER_HEAD_DIM)

    cmp_p = sub.add_parser("compare", help="Compare CUDA and ROCm dumps after reverse conversion")
    cmp_p.add_argument("--cuda-dump", required=True, help="CUDA dump file (.json or .pt)")
    cmp_p.add_argument("--rocm-dump", required=True, help="ROCm dump file (.json or .pt)")
    cmp_p.add_argument("--min-cos-sim", type=float, default=0.999)
    cmp_p.add_argument("--output-json", default=None)

    sub.add_parser("self-test", help="Run offline CPU self-test")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.cmd == "self-test":
        return run_self_test()

    if args.cmd == "dump-cuda":
        k_rows = _resolve_input_k_rows(args)
        payload = dump_cuda_block(k_rows=k_rows, block_size=args.block_size, head_dim=args.head_dim)
        _save_dump(args.output, payload)
        print(json.dumps({"saved": args.output, "shape": payload["shape"], "input_sha256": payload["input_sha256"]}))
        return 0

    if args.cmd == "dump-rocm":
        k_rows = _resolve_input_k_rows(args)
        payload = dump_rocm_block(k_rows=k_rows, block_size=args.block_size, head_dim=args.head_dim)
        _save_dump(args.output, payload)
        print(json.dumps({"saved": args.output, "shape": payload["shape"], "input_sha256": payload["input_sha256"]}))
        return 0

    if args.cmd == "compare":
        cuda_dump = _load_dump(args.cuda_dump)
        rocm_dump = _load_dump(args.rocm_dump)
        passed, report = compare_dumps_reverse(cuda_dump, rocm_dump, min_cos_sim=args.min_cos_sim)
        rendered = json.dumps(report, indent=2, ensure_ascii=False)
        if args.output_json:
            Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output_json).write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0 if passed else 1

    parser.error(f"Unknown command: {args.cmd}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
