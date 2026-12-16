#!/usr/bin/env python3
"""Real-kernel single-block verification for ROCm (attn-0) <-> CUDA (ffn-0) Indexer K cache.

Fixes audit finding C-2 by invoking the actual vLLM ROCm / CUDA indexer K-cache write
kernels (`indexer_k_quant_and_cache_triton` on ROCm-Accelerator ROCm v0.34.0 and
`vllm._custom_ops.indexer_k_quant_and_cache` on CUDA-Accelerator CUDA v0.32.0+) on the exact same
input tensor/prompt, dumping one `uint8[1, 64, 132]` block from each vendor, converting
the ROCm SHUFFLE+FNUZ block via `indexer_fnuz_to_fn`, and verifying element-wise error
and cosine similarity (`cos_sim > 0.999`).

Modes:
  dump-rocm   Run on ROCm-Accelerator (attn-0) to dump real ROCm SHUFFLE+FNUZ block_size=64 block.
  dump-cuda   Run on CUDA-Accelerator (ffn-0) to dump real CUDA NORMAL+FN block_size=64 block.
  compare     Compare dumped ROCm and CUDA blocks after conversion (stdlib-only capable).
  self-test   Offline CPU verification of dump/compare math without GPUs.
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

from indexer_fnuz_to_fn import (  # noqa: E402
    BLOCK_TILE_SIZE,
    HEAD_TILE_SIZE,
    INDEXER_ENTRY_BYTES,
    INDEXER_HEAD_DIM,
    fn_byte_to_float,
    fnuz_byte_to_float,
    unshuffle_and_convert_indexer_k_bytes,
    unshuffle_and_convert_indexer_k_torch,
)

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


DEFAULT_PROMPT = (
    "Verify cross-vendor DeepSeek-V3.2 / GLM-5.3 DSA Indexer K cache equivalence "
    "between ROCm-Accelerator (float8_e4m3fnuz + 16x16 SHUFFLE) and CUDA-Accelerator (float8_e4m3fn + NORMAL)."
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
    """Generate deterministic [block_size, head_dim] float values (stdlib-only, cross-vendor identical)."""
    eff_seed = derive_seed(seed, prompt)
    rng = random.Random(eff_seed)
    rows: list[list[float]] = []
    for row_idx in range(block_size):
        # Mix realistic normalized activations across multiple magnitude scales per token.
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


def dump_rocm_block(
    *,
    k_rows: list[list[float]],
    block_size: int = 64,
    head_dim: int = INDEXER_HEAD_DIM,
    quant_block_size: int = 128,
    scale_fmt: str = "ue8m0",
) -> dict[str, Any]:
    """Invoke vLLM ROCm `indexer_k_quant_and_cache_triton` and return dumped block payload."""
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


def dump_cuda_block(
    *,
    k_rows: list[list[float]],
    block_size: int = 64,
    head_dim: int = INDEXER_HEAD_DIM,
    quant_block_size: int = 128,
    scale_fmt: str = "ue8m0",
) -> dict[str, Any]:
    """Invoke vLLM CUDA `indexer_k_quant_and_cache` and return dumped block payload."""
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


def _decode_normal_fn_block(
    block_bytes: bytes | bytearray,
    block_size: int,
    head_dim: int,
) -> tuple[list[float], list[float]]:
    val_len = block_size * head_dim
    scales = list(struct.unpack(f"<{block_size}f", block_bytes[val_len:]))
    vals: list[float] = []
    for r in range(block_size):
        s = scales[r]
        base = r * head_dim
        for c in range(head_dim):
            vals.append(fn_byte_to_float(block_bytes[base + c]) * s)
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


def compare_dumps(
    rocm_dump: dict[str, Any],
    cuda_dump: dict[str, Any],
    *,
    min_cos_sim: float = 0.999,
) -> tuple[bool, dict[str, Any]]:
    """Convert ROCm dump -> CUDA FN+NORMAL and compare element-wise against CUDA dump."""
    rocm_shape = list(rocm_dump["shape"])
    cuda_shape = list(cuda_dump["shape"])
    if rocm_shape != cuda_shape or len(rocm_shape) != 3 or rocm_shape[0] != 1:
        raise ValueError(f"Incompatible shapes: rocm={rocm_shape}, cuda={cuda_shape}")

    block_size = int(rocm_shape[1])
    entry_bytes = int(rocm_shape[2])
    head_dim = entry_bytes - 4
    if head_dim <= 0:
        raise ValueError(f"Invalid entry_bytes={entry_bytes}")

    rocm_sha = rocm_dump.get("input_sha256")
    cuda_sha = cuda_dump.get("input_sha256")
    if rocm_sha and cuda_sha and rocm_sha != cuda_sha:
        raise ValueError(
            f"Input tensor mismatch between dumps: rocm={rocm_sha} vs cuda={cuda_sha}"
        )

    rocm_raw = bytes.fromhex(rocm_dump["block_hex"])
    cuda_raw = bytes.fromhex(cuda_dump["block_hex"])
    expected_len = block_size * entry_bytes
    if len(rocm_raw) != expected_len or len(cuda_raw) != expected_len:
        raise ValueError(
            f"Unexpected byte lengths: rocm={len(rocm_raw)}, cuda={len(cuda_raw)}, expected={expected_len}"
        )

    converted_rocm = bytes(
        unshuffle_and_convert_indexer_k_bytes(
            rocm_raw,
            block_size=block_size,
            head_dim=head_dim,
        )
    )

    torch_converter_exact = None
    if torch is not None:
        t = torch.tensor(list(rocm_raw), dtype=torch.uint8).reshape(1, block_size, entry_bytes)
        unshuffle_and_convert_indexer_k_torch(t, [0])
        torch_bytes = bytes(t.view(-1).tolist())
        torch_converter_exact = torch_bytes == converted_rocm

    conv_vals, conv_scales = _decode_normal_fn_block(converted_rocm, block_size, head_dim)
    cuda_vals, cuda_scales = _decode_normal_fn_block(cuda_raw, block_size, head_dim)
    raw_as_cuda_vals, _ = _decode_normal_fn_block(rocm_raw, block_size, head_dim)

    non_finite_conv = sum(1 for v in conv_vals if not math.isfinite(v))
    non_finite_cuda = sum(1 for v in cuda_vals if not math.isfinite(v))
    non_finite_total = non_finite_conv + non_finite_cuda

    abs_errs = [abs(a - b) for a, b in zip(conv_vals, cuda_vals) if math.isfinite(a) and math.isfinite(b)]
    max_abs_err = max(abs_errs) if abs_errs else float("inf")
    mean_abs_err = sum(abs_errs) / len(abs_errs) if abs_errs else float("inf")
    rmse = math.sqrt(sum(e * e for e in abs_errs) / len(abs_errs)) if abs_errs else float("inf")
    cos_sim = _cosine_similarity(conv_vals, cuda_vals)
    unconverted_cos_sim = _cosine_similarity(raw_as_cuda_vals, cuda_vals)

    val_len = block_size * head_dim
    byte_matches = sum(1 for a, b in zip(converted_rocm[:val_len], cuda_raw[:val_len]) if a == b)
    scale_matches = sum(1 for a, b in zip(conv_scales, cuda_scales) if a == b)

    cos_vs_input_rocm = None
    cos_vs_input_cuda = None
    k_rows = rocm_dump.get("k_input_f32") or cuda_dump.get("k_input_f32")
    if k_rows:
        flat_k = [float(x) for row in k_rows for x in row]
        cos_vs_input_rocm = _cosine_similarity(conv_vals, flat_k)
        cos_vs_input_cuda = _cosine_similarity(cuda_vals, flat_k)

    passed = (
        non_finite_total == 0
        and math.isfinite(cos_sim)
        and cos_sim > min_cos_sim
        and (torch_converter_exact in (None, True))
    )

    report: dict[str, Any] = {
        "passed": passed,
        "shape": [1, block_size, entry_bytes],
        "min_cos_sim": min_cos_sim,
        "cos_sim_converted_vs_cuda": round(cos_sim, 8) if math.isfinite(cos_sim) else None,
        "unconverted_cos_sim": round(unconverted_cos_sim, 8) if math.isfinite(unconverted_cos_sim) else None,
        "cos_sim_converted_rocm_vs_input": round(cos_vs_input_rocm, 8) if cos_vs_input_rocm is not None else None,
        "cos_sim_cuda_vs_input": round(cos_vs_input_cuda, 8) if cos_vs_input_cuda is not None else None,
        "max_abs_err": round(max_abs_err, 6) if math.isfinite(max_abs_err) else None,
        "mean_abs_err": round(mean_abs_err, 6) if math.isfinite(mean_abs_err) else None,
        "rmse": round(rmse, 6) if math.isfinite(rmse) else None,
        "value_byte_exact_match_rate": round(byte_matches / val_len, 6),
        "scale_exact_match_rate": round(scale_matches / block_size, 6),
        "non_finite_count": non_finite_total,
        "torch_converter_byte_exact": torch_converter_exact,
        "rocm_meta": {
            "vendor": rocm_dump.get("vendor"),
            "kernel": rocm_dump.get("kernel"),
            "device_name": rocm_dump.get("device_name"),
        },
        "cuda_meta": {
            "vendor": cuda_dump.get("vendor"),
            "kernel": cuda_dump.get("kernel"),
            "device_name": cuda_dump.get("device_name"),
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
    """Pure-Python simulation of vLLM ROCm / CUDA indexer insert kernels for offline self-test."""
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
    rocm_dump = _simulate_kernel_dump(k_rows, is_rocm=True)
    cuda_dump = _simulate_kernel_dump(k_rows, is_rocm=False)
    passed, report = compare_dumps(rocm_dump, cuda_dump, min_cos_sim=0.999)
    assert passed, f"Self-test failed: {report}"
    assert report["unconverted_cos_sim"] is None or report["unconverted_cos_sim"] < 0.8
    print(json.dumps({"self_test": "ok", **report}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Dump and compare real ROCm vs CUDA DSA Indexer K cache blocks"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name in ("dump-rocm", "dump-cuda"):
        p = sub.add_parser(name, help=f"Dump one real uint8[1,64,132] block on {name.split('-')[1].upper()}")
        p.add_argument("--output", required=True, help="Output dump path (.json or .pt)")
        p.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42)")
        p.add_argument("--prompt", default=DEFAULT_PROMPT, help="Prompt string hashed into input seed")
        p.add_argument("--input-json", default=None, help="Optional JSON file containing k_input_f32")
        p.add_argument("--block-size", type=int, default=64)
        p.add_argument("--head-dim", type=int, default=INDEXER_HEAD_DIM)

    cmp_p = sub.add_parser("compare", help="Compare dumped ROCm and CUDA blocks after conversion")
    cmp_p.add_argument("--rocm-dump", required=True, help="ROCm dump file (.json or .pt)")
    cmp_p.add_argument("--cuda-dump", required=True, help="CUDA dump file (.json or .pt)")
    cmp_p.add_argument("--min-cos-sim", type=float, default=0.999, help="Minimum cosine similarity (default: 0.999)")
    cmp_p.add_argument("--output-json", default=None, help="Optional output JSON report path")

    sub.add_parser("self-test", help="Run offline CPU self-test")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.cmd == "self-test":
        return run_self_test()

    if args.cmd == "dump-rocm":
        k_rows = _resolve_input_k_rows(args)
        payload = dump_rocm_block(k_rows=k_rows, block_size=args.block_size, head_dim=args.head_dim)
        _save_dump(args.output, payload)
        print(json.dumps({"saved": args.output, "shape": payload["shape"], "input_sha256": payload["input_sha256"]}))
        return 0

    if args.cmd == "dump-cuda":
        k_rows = _resolve_input_k_rows(args)
        payload = dump_cuda_block(k_rows=k_rows, block_size=args.block_size, head_dim=args.head_dim)
        _save_dump(args.output, payload)
        print(json.dumps({"saved": args.output, "shape": payload["shape"], "input_sha256": payload["input_sha256"]}))
        return 0

    if args.cmd == "compare":
        rocm_dump = _load_dump(args.rocm_dump)
        cuda_dump = _load_dump(args.cuda_dump)
        passed, report = compare_dumps(rocm_dump, cuda_dump, min_cos_sim=args.min_cos_sim)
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
