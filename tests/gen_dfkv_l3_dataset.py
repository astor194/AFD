#!/usr/bin/env python3
"""Generate Suite 5b multi-prefix out-of-HBM working-set dataset for Campaign 5 (Exp-9).

Constructs `K` distinct ~56K-token prefixes (default K=60, 56,704 tokens/prefix)
whose aggregate unique prefix working set (`60 * 56,704 = 3,402,240` tokens)
strictly exceeds BOTH a single ROCm-Accelerator Prefill node's HBM KV cache (`1,217,088`
tokens = 19,017 blocks @ mem=0.90) AND the combined `P0 + P1` HBM KV cache
(`2,434,176` tokens), while keeping total per-request length (`~63,040 + 2,048`)
within `max_model_len = 65,536`.

Two JSONL files are generated using real natural-language technical prose
(`builtin_corpus.txt`, preserving realistic MTP-4 speculative acceptance):
1. `suite5b_cold.jsonl`: Cold populate pass (`K * cold_rounds` prompts) that
   writes all `K` prefixes into `dfkv` L3 while forcing earlier prefixes out of
   P0/P1 HBM via LRU eviction.
2. `suite5b_hot.jsonl`: Interleaved hot pass (`K * hot_rounds` prompts) revisiting
   the exact same `K` prefixes with fresh unique 6.3K-token tails:
   - Pure HBM (`ENABLE_DFKV=0`) suffers heavy LRU misses and re-prefills 56K.
   - Champion + `dfkv` L3 (`ENABLE_DFKV=1`) hits `dfkv` L3 for evicted prefixes.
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
import random
import re
import sys
from pathlib import Path
from typing import Protocol

DEFAULT_TOKENIZER = "${MODEL_DIR_ATTN}"
DEFAULT_CORPUS_CANDIDATES = (
    "${MODEL_DIR}/deployments/afd-eval/bench/builtin_corpus.txt",
    "/userdata/deployments/afd-eval/bench/builtin_corpus.txt",
)
BLOCK_SIZE = 64
MAX_MODEL_LEN = 65536
SINGLE_P_HBM_TOKENS = 1_217_088  # Observed on afd-cluster attn-0/attn-1 TP8 mem=0.90 (19017*64)
COMBINED_P_HBM_TOKENS = SINGLE_P_HBM_TOKENS * 2


class TokenizerLike(Protocol):
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...
    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str: ...


class WhitespaceFallbackTokenizer:
    """Deterministic local fallback tokenizer ONLY for offline unit tests."""

    _PATTERN = re.compile(r"\S+\s*|\n+")

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._rev: list[str] = []

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        ids: list[int] = []
        for tok in self._PATTERN.findall(text):
            idx = self._vocab.get(tok)
            if idx is None:
                idx = len(self._rev)
                self._vocab[tok] = idx
                self._rev.append(tok)
            ids.append(idx)
        return ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return "".join(self._rev[i] for i in token_ids)


def load_tokenizer(path: str, allow_fallback: bool) -> tuple[TokenizerLike, str]:
    try:
        from transformers import AutoTokenizer  # type: ignore

        tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        return tok, f"transformers:{path}"
    except Exception as exc:
        if not allow_fallback:
            raise RuntimeError(
                f"Failed to load tokenizer '{path}': {exc}. "
                "On cluster pass --tokenizer ${MODEL_DIR_ATTN} (or ${MODEL_DIR_ATTN}); "
                "for offline tests pass --allow-whitespace-fallback."
            ) from exc
        return WhitespaceFallbackTokenizer(), "whitespace-fallback"


def resolve_corpus(corpus_arg: str | None) -> tuple[str, str]:
    if corpus_arg:
        p = Path(corpus_arg)
        if not p.is_file():
            raise FileNotFoundError(f"Requested corpus file not found: {p}")
        return p.read_text(encoding="utf-8", errors="ignore"), str(p)

    local_builtin = Path(__file__).with_name("builtin_corpus.txt")
    if local_builtin.is_file():
        return local_builtin.read_text(encoding="utf-8", errors="ignore"), str(local_builtin)

    for candidate in DEFAULT_CORPUS_CANDIDATES:
        p = Path(candidate)
        if p.is_file():
            return p.read_text(encoding="utf-8", errors="ignore"), str(p)

    raise FileNotFoundError("Could not locate builtin_corpus.txt")


def split_paragraphs(text: str) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if len(p.strip()) >= 80]
    if not paras:
        raise ValueError("Corpus has insufficient paragraphs (>= 80 chars)")
    return paras


def fit_token_length(
    tok: TokenizerLike,
    raw_text: str,
    target_tokens: int,
    max_tokens: int,
) -> tuple[str, int]:
    ids = tok.encode(raw_text, add_special_tokens=False)
    if len(ids) > target_tokens:
        ids = ids[:target_tokens]
    text = tok.decode(ids, skip_special_tokens=True)
    actual_ids = tok.encode(text, add_special_tokens=False)
    while len(actual_ids) > max_tokens and len(ids) > 16:
        trim = max(1, len(actual_ids) - max_tokens)
        ids = ids[:-trim]
        text = tok.decode(ids, skip_special_tokens=True)
        actual_ids = tok.encode(text, add_special_tokens=False)
    return text, len(actual_ids)


def build_distinct_prefix(
    tok: TokenizerLike,
    paragraphs: list[str],
    prefix_tokens: int,
    *,
    prefix_idx: int,
    seed: int,
    tag: str,
) -> tuple[str, int]:
    """Build a unique ~56K prefix starting with a unique block-0 namespace header."""
    rng = random.Random(seed * 1_000_003 + prefix_idx * 7919 + 31)
    header = (
        f"=== Suite5b Tenant Prefix {tag}:{prefix_idx:04d} | Seed {seed} | "
        f"Nonce {rng.randint(100000, 999999)} ===\n"
    )
    order = list(range(len(paragraphs)))
    rng.shuffle(order)

    chunks = [header]
    acc = len(tok.encode(header, add_special_tokens=False))
    step = 0
    while acc < prefix_tokens + 128:
        if step > 0 and step % len(order) == 0:
            rng.shuffle(order)
        p_idx = order[step % len(order)]
        piece = f"\n\n## Prefix {prefix_idx:03d} Section {step + 1:03d}\n" + paragraphs[p_idx]
        chunks.append(piece)
        acc += len(tok.encode(piece, add_special_tokens=False))
        step += 1

    return fit_token_length(tok, "".join(chunks), prefix_tokens, prefix_tokens)


def build_unique_tail(
    tok: TokenizerLike,
    paragraphs: list[str],
    tail_tokens: int,
    max_tail_tokens: int,
    *,
    prefix_idx: int,
    round_idx: int,
    phase: str,
    seed: int,
    tag: str,
    output_len: int,
) -> tuple[str, int]:
    rng = random.Random(
        seed * 1_000_003 + (1 if phase == "hot" else 0) * 500_009 + round_idx * 10007 + prefix_idx * 313
    )
    header = (
        f"\n\n=== Suite5b {phase.upper()} Case {tag}:{prefix_idx:04d}:R{round_idx:02d} | "
        f"Nonce {rng.randint(100000, 999999)} ===\n"
    )
    instruction = (
        f"\n\nInstruction: Write a structured technical analysis (target ~{output_len} tokens) "
        "covering systems architecture, KV cache tiering, and tail-latency trade-offs."
    )
    inst_tokens = len(tok.encode(instruction, add_special_tokens=False))
    head_tokens = len(tok.encode(header, add_special_tokens=False))
    body_budget = max(64, tail_tokens - inst_tokens - head_tokens)

    order = list(range(len(paragraphs)))
    rng.shuffle(order)
    chunks: list[str] = []
    acc = 0
    step = 0
    while acc < body_budget + 128:
        if step > 0 and step % len(order) == 0:
            rng.shuffle(order)
        p_idx = order[step % len(order)]
        piece = f"\n\n[Segment {prefix_idx:03d}.{round_idx:02d}.{step:02d}] " + paragraphs[p_idx]
        chunks.append(piece)
        acc += len(tok.encode(piece, add_special_tokens=False))
        step += 1

    body_text, _ = fit_token_length(
        tok,
        "".join(chunks),
        body_budget,
        max(64, max_tail_tokens - inst_tokens - head_tokens),
    )
    full_tail = header + body_text + instruction
    actual = len(tok.encode(full_tail, add_special_tokens=False))
    if actual > max_tail_tokens:
        overflow = actual - max_tail_tokens
        body_text, _ = fit_token_length(
            tok,
            body_text,
            max(32, body_budget - overflow - 8),
            max(32, max_tail_tokens - inst_tokens - head_tokens - 8),
        )
        full_tail = header + body_text + instruction
        actual = len(tok.encode(full_tail, add_special_tokens=False))
    return full_tail, actual


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_suite5b(
    *,
    out_dir: Path,
    tok: TokenizerLike,
    tok_source: str,
    corpus_source: str,
    paragraphs: list[str],
    num_prefixes: int,
    prefix_tokens: int,
    tail_tokens: int,
    cold_rounds: int,
    hot_rounds: int,
    cold_output_len: int,
    hot_output_len: int,
    max_model_len: int,
    seed: int,
    tag: str,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    max_prompt_cold = max_model_len - cold_output_len
    max_prompt_hot = max_model_len - hot_output_len
    max_prompt_strict = min(max_prompt_cold, max_prompt_hot)
    if prefix_tokens + tail_tokens > max_prompt_strict:
        raise ValueError(
            f"prefix_tokens ({prefix_tokens}) + tail_tokens ({tail_tokens}) "
            f"exceeds max_prompt_strict ({max_prompt_strict})"
        )

    prefixes: list[tuple[str, int, str]] = []
    block0_hashes: set[str] = set()
    prefix_hashes: set[str] = set()
    for p_idx in range(num_prefixes):
        p_text, p_toks = build_distinct_prefix(
            tok,
            paragraphs,
            prefix_tokens,
            prefix_idx=p_idx,
            seed=seed,
            tag=tag,
        )
        p_ids = tok.encode(p_text, add_special_tokens=False)
        b0 = hashlib.sha256(",".join(str(x) for x in p_ids[: min(BLOCK_SIZE, len(p_ids))]).encode()).hexdigest()
        ph = hashlib.sha256(p_text.encode("utf-8")).hexdigest()
        block0_hashes.add(b0)
        prefix_hashes.add(ph)
        prefixes.append((p_text, p_toks, ph))

    cold_path = out_dir / "suite5b_cold.jsonl"
    hot_path = out_dir / "suite5b_hot.jsonl"

    cold_prompts_toks: list[int] = []
    hot_prompts_toks: list[int] = []
    cold_tail_hashes: set[str] = set()
    hot_tail_hashes: set[str] = set()

    with cold_path.open("w", encoding="utf-8") as cf:
        for r_idx in range(cold_rounds):
            for p_idx in range(num_prefixes):
                p_text, p_toks, _ = prefixes[p_idx]
                tail_text, _ = build_unique_tail(
                    tok,
                    paragraphs,
                    tail_tokens,
                    max(64, max_prompt_cold - p_toks),
                    prefix_idx=p_idx,
                    round_idx=r_idx,
                    phase="cold",
                    seed=seed,
                    tag=tag,
                    output_len=cold_output_len,
                )
                prompt = p_text + tail_text
                tok_count = len(tok.encode(prompt, add_special_tokens=False))
                if tok_count > max_prompt_cold:
                    raise RuntimeError(f"Cold prompt exceeded max_prompt_cold: {tok_count}")
                cold_prompts_toks.append(tok_count)
                cold_tail_hashes.add(hashlib.sha256(tail_text.encode("utf-8")).hexdigest())
                cf.write(json.dumps({"prompt": prompt}, ensure_ascii=False) + "\n")

    # Interleaved round-robin order ensures maximum LRU pressure across HBM
    with hot_path.open("w", encoding="utf-8") as hf:
        for r_idx in range(hot_rounds):
            for p_idx in range(num_prefixes):
                p_text, p_toks, _ = prefixes[p_idx]
                tail_text, _ = build_unique_tail(
                    tok,
                    paragraphs,
                    tail_tokens,
                    max(64, max_prompt_hot - p_toks),
                    prefix_idx=p_idx,
                    round_idx=r_idx,
                    phase="hot",
                    seed=seed,
                    tag=tag,
                    output_len=hot_output_len,
                )
                prompt = p_text + tail_text
                tok_count = len(tok.encode(prompt, add_special_tokens=False))
                if tok_count > max_prompt_hot:
                    raise RuntimeError(f"Hot prompt exceeded max_prompt_hot: {tok_count}")
                hot_prompts_toks.append(tok_count)
                hot_tail_hashes.add(hashlib.sha256(tail_text.encode("utf-8")).hexdigest())
                hf.write(json.dumps({"prompt": prompt}, ensure_ascii=False) + "\n")

    total_unique_prefix_tokens = sum(p[1] for p in prefixes)
    avg_prefix_tokens = total_unique_prefix_tokens / max(1, len(prefixes))
    avg_hot_tokens = sum(hot_prompts_toks) / max(1, len(hot_prompts_toks))

    manifest = {
        "suite": "campaign5_exp9_suite5b_l3_out_of_hbm",
        "seed": seed,
        "tag": tag,
        "tokenizer": tok_source,
        "corpus": corpus_source,
        "block_size": BLOCK_SIZE,
        "max_model_len": max_model_len,
        "num_prefixes": num_prefixes,
        "unique_prefix_hashes": len(prefix_hashes),
        "unique_block0_hashes": len(block0_hashes),
        "zero_cross_prefix_collisions": len(block0_hashes) == num_prefixes and len(prefix_hashes) == num_prefixes,
        "disjoint_cold_hot_tails": len(cold_tail_hashes & hot_tail_hashes) == 0,
        "prefix_tokens_per_group_avg": round(avg_prefix_tokens, 2),
        "total_unique_prefix_tokens": total_unique_prefix_tokens,
        "p_node_hbm_tokens_baseline": SINGLE_P_HBM_TOKENS,
        "p_combined_hbm_tokens_baseline": COMBINED_P_HBM_TOKENS,
        "working_set_vs_single_p_ratio": round(total_unique_prefix_tokens / SINGLE_P_HBM_TOKENS, 3),
        "working_set_vs_combined_p_ratio": round(total_unique_prefix_tokens / COMBINED_P_HBM_TOKENS, 3),
        "expected_hot_prefix_hit_rate": round(avg_prefix_tokens / max(1.0, avg_hot_tokens), 4),
        "cold": {
            "path": str(cold_path),
            "sha256": sha256_file(cold_path),
            "num_prompts": len(cold_prompts_toks),
            "rounds": cold_rounds,
            "output_len": cold_output_len,
            "prompt_tokens_min": min(cold_prompts_toks),
            "prompt_tokens_max": max(cold_prompts_toks),
        },
        "hot": {
            "path": str(hot_path),
            "sha256": sha256_file(hot_path),
            "num_prompts": len(hot_prompts_toks),
            "rounds": hot_rounds,
            "output_len": hot_output_len,
            "prompt_tokens_min": min(hot_prompts_toks),
            "prompt_tokens_max": max(hot_prompts_toks),
        },
    }
    manifest_path = out_dir / "suite5b_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate Campaign 5 Suite 5b multi-prefix L3 A/B dataset")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    p.add_argument("--tokenizer", default=DEFAULT_TOKENIZER, help=f"Tokenizer path (default: {DEFAULT_TOKENIZER})")
    p.add_argument("--corpus", default=None, help="Optional corpus file path")
    p.add_argument("--num-prefixes", type=int, default=60, help="Number of distinct ~56K prefixes (default: 60)")
    p.add_argument("--prefix-tokens", type=int, default=56704, help="Tokens per shared prefix (default: 56704)")
    p.add_argument("--tail-tokens", type=int, default=6336, help="Unique tail tokens per request (default: 6336)")
    p.add_argument("--cold-rounds", type=int, default=1, help="Cold populate rounds across all prefixes (default: 1)")
    p.add_argument("--hot-rounds", type=int, default=3, help="Interleaved hot rounds across all prefixes (default: 3)")
    p.add_argument("--cold-output-len", type=int, default=128, help="Output length for cold populate pass (default: 128)")
    p.add_argument("--hot-output-len", type=int, default=2048, help="Output length for hot eval pass (default: 2048)")
    p.add_argument("--max-model-len", type=int, default=MAX_MODEL_LEN, help="Max model len (default: 65536)")
    p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    p.add_argument("--tag", default="exp9", help="Namespace salt to isolate L3 keys across cold runs")
    p.add_argument(
        "--allow-whitespace-fallback",
        action="store_true",
        help="Allow deterministic whitespace tokenizer fallback for offline unit tests",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.num_prefixes < 2:
        raise ValueError("--num-prefixes must be >= 2")
    tok, tok_source = load_tokenizer(args.tokenizer, args.allow_whitespace_fallback)
    corpus_text, corpus_source = resolve_corpus(args.corpus)
    paragraphs = split_paragraphs(corpus_text)

    manifest = generate_suite5b(
        out_dir=args.out_dir,
        tok=tok,
        tok_source=tok_source,
        corpus_source=corpus_source,
        paragraphs=paragraphs,
        num_prefixes=args.num_prefixes,
        prefix_tokens=args.prefix_tokens,
        tail_tokens=args.tail_tokens,
        cold_rounds=args.cold_rounds,
        hot_rounds=args.hot_rounds,
        cold_output_len=args.cold_output_len,
        hot_output_len=args.hot_output_len,
        max_model_len=args.max_model_len,
        seed=args.seed,
        tag=args.tag,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
