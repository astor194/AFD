#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Non-invasive GPU in-place draft decode metadata update for ROCMAiterMLASparse.

Enables `supports_draft_decode_metadata_update = True` on
`ROCMAiterMLASparseBackend` / `ROCMAiterMLASparseMetadataBuilder` so
`AutoRegressiveSpeculator` can capture and replay the full multi-step MTP draft
decode loop inside a single HIPGraph without falling back to eager CPU metadata
rebuilds (`cannot update draft decode metadata in place`).

Hardware / AITER contract on ROCm-Accelerator (`gfx942`):
  - `get_mla_metadata_v1` computes persistent split-KV work tables on host and
    H2D-copies them (not dynamically updatable inside a captured HIPGraph).
  - Non-persistent `mla_decode_fwd(work_meta_data=None)` is blocked by AITER
    (`asm_mla.cu:1506`: fp8/fp8 gqa_ratio=64 requires gfx950 in non-persistent mode).
  - `triton_sparse_mla_fwd` FP8 path requires OCP e4m3 (gfx950), not e4m3fnuz (gfx942).
  - For sparse DSA (`topk_tokens=2048`), whenever all active requests have
    `seq_len >= topk_tokens` (100% of 64K long-context decode!), `clamped_seq_lens`
    is identically `[topk_tokens] * num_reqs + [0] * pad` across EVERY draft step
    `1..k`. Thus the persistent `work_meta_data` depends ONLY on `(num_reqs,
    padded_num_tokens)` and can be cached per `(num_reqs, padded)` before
    `run_fullgraph()`, while `update_draft_decode_metadata` refreshes
    `paged_kv_indptr` purely in-place on GPU inside the captured HIPGraph!
  - For short prompts (`min_upper_bound < topk_tokens + num_spec_steps + 16`),
    `_run_fused_multi_step_decode` safely routes to eager `_multi_step_decode`
    (`CUDAGraphMode.NONE`) so `work_meta_data` is never stale across `<2048` steps.

Activation:
  Set `ROCM_MLA_SPARSE_INPLACE_DRAFT=1` and call
  `rocm_mla_sparse_inplace_update.install_if_enabled(fail_fast=True)` from
  `sitecustomize.py`.
"""

from __future__ import annotations

import dataclasses
import logging
import os
from typing import Any

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

_ENV_ENABLE_KEY = "ROCM_MLA_SPARSE_INPLACE_DRAFT"
_ENV_FORCE_REUSE_2K_KEY = "ROCM_MLA_SPARSE_FORCE_REUSE_2K"
_PATCH_MARKER = "_rocm_mla_sparse_inplace_update_installed"
_SPECULATOR_PATCH_MARKER = "_rocm_mla_sparse_speculator_patched"

logger = logging.getLogger(__name__)


def _is_truthy(val: str | None) -> bool:
    if not val:
        return False
    return val.strip().lower() in ("1", "true", "yes", "on")


def _clear_persistent_fields(attn_metadata: Any) -> None:
    for field in (
        "work_meta_data",
        "work_indptr",
        "work_info_set",
        "reduce_indptr",
        "reduce_final_map",
        "reduce_partial_map",
    ):
        if hasattr(attn_metadata, field):
            setattr(attn_metadata, field, None)


def _probe_nonpersistent_mla_decode(builder: Any) -> bool:
    """Check whether `rocm_aiter_ops.mla_decode_fwd` succeeds and is graph-capturable without work_meta_data."""
    device = getattr(builder, "device", None)
    if device is None or torch is None:
        return False
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    try:
        from vllm._aiter_ops import rocm_aiter_ops

        num_heads = int(builder._num_attention_heads)
        q_dtype = builder._mla_q_dtype
        kv_dtype = builder._mla_kv_dtype
        out_dtype = getattr(builder, "model_dtype", torch.bfloat16)
        head_dim = int(builder.mla_dims.kv_lora_rank + builder.mla_dims.qk_rope_head_dim)
        kv_lora_rank = int(builder.mla_dims.kv_lora_rank)

        with torch.cuda.device(dev):
            q = torch.zeros((1, num_heads, head_dim), dtype=q_dtype, device=dev)
            kv_cache = torch.zeros((16, 1, 1, head_dim), dtype=kv_dtype, device=dev)
            out = torch.zeros((1, num_heads, kv_lora_rank), dtype=out_dtype, device=dev)
            qo_indptr = torch.tensor([0, 1], dtype=torch.int32, device=dev)
            kv_indptr = torch.tensor([0, 8], dtype=torch.int32, device=dev)
            kv_indices = torch.arange(8, dtype=torch.int32, device=dev)
            kv_last = torch.tensor([1], dtype=torch.int32, device=dev)
            q_scale = torch.tensor([1.0], dtype=torch.float32, device=dev)
            kv_scale = torch.tensor([1.0], dtype=torch.float32, device=dev)

            def _launch():
                rocm_aiter_ops.mla_decode_fwd(
                    q,
                    kv_cache,
                    out,
                    1.0 / (head_dim ** 0.5),
                    qo_indptr,
                    1,
                    kv_indptr,
                    kv_indices,
                    kv_last,
                    q_scale=q_scale,
                    kv_scale=kv_scale,
                )

            _launch()
            torch.cuda.current_stream(dev).synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                _launch()
            graph.replay()
            torch.cuda.current_stream(dev).synchronize()
            return bool(torch.isfinite(out).all().item())
    except Exception as exc:
        logger.info("Nonpersistent mla_decode_fwd unavailable (%s).", exc)
        return False


def _probe_persistent_graph_support(builder: Any) -> tuple[str, bool]:
    """Select the exact, HIPGraph-safe persistent metadata mode for this hardware/AITER build.

    Returns (mode, supports_inplace_update):
      - "none": builder does not use persistent metadata (sinks or triton sparse)
      - "graph_kernel": get_mla_metadata_v1 is dynamically HIPGraph-capturable
      - "nonpersistent": mla_decode_fwd(work_meta_data=None) is HIPGraph-capturable
      - "persistent_reuse_2k": persistent ASM fast path with GPU-cached 2K work_meta_data
        for `seq_len >= topk_tokens` and safe eager fallback for `seq_len < topk_tokens`
    """
    if not getattr(builder, "_use_persistent_metadata", False):
        return "none", True

    device = getattr(builder, "device", None)
    if device is None or torch is None:
        return "graph_kernel", True
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return "graph_kernel", True

    if _is_truthy(os.environ.get(_ENV_FORCE_REUSE_2K_KEY)):
        return "persistent_reuse_2k", True

    try:
        from aiter import get_mla_metadata_v1, get_mla_metadata_info_v1
    except Exception as exc:
        logger.warning("aiter get_mla_metadata_v1 unavailable (%s); using persistent_reuse_2k.", exc)
        return "persistent_reuse_2k", True

    try:
        num_heads = int(builder._num_attention_heads)
        q_dtype = builder._mla_q_dtype
        kv_dtype = builder._mla_kv_dtype
        info = get_mla_metadata_info_v1(
            1, 1, num_heads, q_dtype, kv_dtype, is_sparse=True, fast_mode=True
        )
        (
            (wmd_sz, wmd_dt),
            (wi_sz, wi_dt),
            (wis_sz, wis_dt),
            (ri_sz, ri_dt),
            (rfm_sz, rfm_dt),
            (rpm_sz, rpm_dt),
        ) = info

        with torch.cuda.device(dev):
            qo = torch.tensor([0, 1], dtype=torch.int32, device=dev)
            kv_indptr = torch.tensor([0, 16], dtype=torch.int32, device=dev)
            kv_last = torch.tensor([1], dtype=torch.int32, device=dev)

            def _alloc_bufs():
                return (
                    torch.zeros(wmd_sz, dtype=wmd_dt, device=dev),
                    torch.zeros(wi_sz, dtype=wi_dt, device=dev),
                    torch.zeros(wis_sz, dtype=wis_dt, device=dev),
                    torch.zeros(ri_sz, dtype=ri_dt, device=dev),
                    torch.zeros(rfm_sz, dtype=rfm_dt, device=dev),
                    torch.zeros(rpm_sz, dtype=rpm_dt, device=dev),
                )

            eager_bufs = _alloc_bufs()
            graph_bufs = _alloc_bufs()

            def _call_meta(bufs):
                wmd, wi, wis, ri, rfm, rpm = bufs
                get_mla_metadata_v1(
                    qo,
                    kv_indptr,
                    kv_last,
                    num_heads,
                    1,
                    True,
                    wmd,
                    wis,
                    wi,
                    ri,
                    rfm,
                    rpm,
                    page_size=1,
                    kv_granularity=16,
                    max_seqlen_qo=1,
                    uni_seqlen_qo=1,
                    fast_mode=True,
                    max_split_per_batch=1,
                    dtype_q=q_dtype,
                    dtype_kv=kv_dtype,
                )

            _call_meta(eager_bufs)
            torch.cuda.current_stream(dev).synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                _call_meta(graph_bufs)

            kv_indptr[1] = 32
            _call_meta(eager_bufs)
            graph.replay()
            torch.cuda.current_stream(dev).synchronize()

            for eb, gb in zip(eager_bufs, graph_bufs):
                if eb.numel() > 0 and not torch.equal(eb, gb):
                    raise RuntimeError("CUDAGraph replay mismatch vs eager get_mla_metadata_v1")

        logger.info(
            "rocm_mla_sparse_inplace_update: get_mla_metadata_v1 verified HIPGraph-capturable "
            "(mode=graph_kernel)."
        )
        return "graph_kernel", True
    except Exception as exc:
        logger.info(
            "rocm_mla_sparse_inplace_update: get_mla_metadata_v1 not dynamically capturable (%s); "
            "probing nonpersistent fallback.",
            exc,
        )
        if _probe_nonpersistent_mla_decode(builder):
            return "nonpersistent", True
        logger.info(
            "rocm_mla_sparse_inplace_update: enabling persistent_reuse_2k mode "
            "(HIPGraph fused MTP for seq_len >= topk_tokens; safe eager fallback for < topk_tokens)."
        )
        return "persistent_reuse_2k", True


def prepare_persistent_2k_work_metadata(
    builder: Any, num_reqs: int, padded_num_tokens: int
) -> None:
    """Ensure `builder._mla_work_*` holds exact persistent metadata for `seq_len >= topk_tokens`.

    Because `clamped_seq_lens` for `seq_len >= topk_tokens` is `[topk_tokens]*num_reqs + [0]*pad`
    on every draft step `1..k`, the work metadata depends solely on `(num_reqs, padded_num_tokens)`
    and is cached in GPU device buffers after the first encounter.
    """
    if getattr(builder, "_inplace_persistent_mode", None) != "persistent_reuse_2k":
        return
    if num_reqs <= 0 or padded_num_tokens < num_reqs:
        return

    key = (int(num_reqs), int(padded_num_tokens))
    if getattr(builder, "_active_2k_key", None) == key and getattr(builder, "_prev_metadata_key", "dirty") is None:
        return

    cache: dict[tuple[int, int], tuple[Any, ...]] | None = getattr(builder, "_cached_2k_work_meta", None)
    if cache is None:
        cache = {}
        builder._cached_2k_work_meta = cache
    live_bufs = (
        builder._mla_work_meta_data,
        builder._mla_work_info_set,
        builder._mla_work_indptr,
        builder._mla_reduce_indptr,
        builder._mla_reduce_final_map,
        builder._mla_reduce_partial_map,
    )

    cached_bufs = cache.get(key)
    if cached_bufs is not None:
        for dst, src in zip(live_bufs, cached_bufs):
            if dst.numel() > 0:
                dst.copy_(src)
        builder._active_2k_key = key
        builder._prev_metadata_key = None
        return

    from aiter import get_mla_metadata_v1

    topk = int(builder.topk_tokens)
    dev = builder.device
    indptr_buf = getattr(builder, "_inplace_2k_indptr_buf", None)
    if indptr_buf is None or indptr_buf.shape[0] < padded_num_tokens + 1:
        indptr_buf = torch.zeros(padded_num_tokens + 1, dtype=torch.int32, device=dev)
        builder._inplace_2k_indptr_buf = indptr_buf
    kv_indptr = indptr_buf[: padded_num_tokens + 1]
    kv_indptr.zero_()
    active_vals = torch.arange(1, num_reqs + 1, dtype=torch.int32, device=dev) * topk
    kv_indptr[1 : num_reqs + 1].copy_(active_vals)
    if padded_num_tokens > num_reqs:
        kv_indptr[num_reqs + 1 :].fill_(num_reqs * topk)

    max_split_per_batch = builder._sparse_decode_max_split(topk)
    get_mla_metadata_v1(
        builder.qo_indptr[: padded_num_tokens + 1],
        kv_indptr,
        builder.paged_kv_last_page_len[:padded_num_tokens],
        builder._num_attention_heads,
        1,
        True,
        builder._mla_work_meta_data,
        builder._mla_work_info_set,
        builder._mla_work_indptr,
        builder._mla_reduce_indptr,
        builder._mla_reduce_final_map,
        builder._mla_reduce_partial_map,
        page_size=1,
        kv_granularity=16,
        max_seqlen_qo=1,
        uni_seqlen_qo=1,
        fast_mode=True,
        max_split_per_batch=max_split_per_batch,
        dtype_q=builder._mla_q_dtype,
        dtype_kv=builder._mla_kv_dtype,
    )
    torch.cuda.current_stream(dev).synchronize()
    cache[key] = tuple(t.clone() for t in live_bufs)
    builder._active_2k_key = key
    builder._prev_metadata_key = None


def update_rocm_mla_sparse_draft_decode_metadata(builder: Any, attn_metadata: Any) -> None:
    """Pure-GPU in-place refresh of ROCMAiterMLASparseMetadata for draft decode step t -> t+1."""
    if isinstance(attn_metadata, dict):
        layer_names = getattr(builder, "layer_names", ())
        picked = None
        for name in layer_names:
            md = attn_metadata.get(name)
            if md is not None:
                picked = md
                break
        if picked is None:
            return
        attn_metadata = picked

    if attn_metadata is None:
        return
    if getattr(attn_metadata, "num_prefills", 0) != 0:
        return
    if getattr(attn_metadata, "max_query_len", 1) != 1:
        return

    paged_kv_indptr = getattr(attn_metadata, "paged_kv_indptr", None)
    seq_lens = getattr(attn_metadata, "seq_lens", None)
    if paged_kv_indptr is None or seq_lens is None:
        return

    num_tokens = int(paged_kv_indptr.shape[0]) - 1
    if num_tokens <= 0:
        return

    topk_tokens = int(getattr(attn_metadata, "topk_tokens", getattr(builder, "topk_tokens", 2048)))
    active_seq_lens = seq_lens[:num_tokens]

    sparse_buf = getattr(builder, "_inplace_sparse_seqlen_buf", None)
    if sparse_buf is None or sparse_buf.shape[0] < num_tokens or sparse_buf.device != seq_lens.device:
        sparse_buf = torch.zeros(num_tokens, dtype=torch.int32, device=seq_lens.device)
        builder._inplace_sparse_seqlen_buf = sparse_buf
    buf = sparse_buf[:num_tokens]

    # Exact algebraic equivalent of `generate_sparse_seqlen_kernel` for query_len == 1:
    # seq_len <= 0 -> 0; seq_len > 0 -> min(seq_len, topk_tokens).
    torch.clamp(active_seq_lens, min=0, max=topk_tokens, out=buf)
    paged_kv_indptr[:1].zero_()
    torch.cumsum(buf, dim=0, out=paged_kv_indptr[1:])

    full_indptr = getattr(builder, "paged_kv_indptr", None)
    if (
        full_indptr is not None
        and full_indptr.data_ptr() == paged_kv_indptr.data_ptr()
        and full_indptr.shape[0] > num_tokens + 1
    ):
        tail = full_indptr[num_tokens + 1 :]
        tail.copy_(paged_kv_indptr[num_tokens].expand_as(tail))

    # Invalidate remap cache so forward_mqa() re-runs triton_convert_req_index_to_global_index
    # even for shared-indexer draft layers with owns_indexer=False.
    if hasattr(attn_metadata, "remapped_buf"):
        attn_metadata.remapped_buf = None
    if hasattr(attn_metadata, "remapped_epoch"):
        attn_metadata.remapped_epoch = -1

    # Keep decode sub-metadata seq_lens synced if it does not alias attn_metadata.seq_lens.
    decode_md = getattr(attn_metadata, "decode", None)
    if decode_md is not None and hasattr(decode_md, "seq_lens"):
        d_sl = decode_md.seq_lens
        if d_sl is not None and d_sl.data_ptr() != active_seq_lens.data_ptr():
            n_d = min(int(d_sl.shape[0]), num_tokens)
            d_sl[:n_d].copy_(active_seq_lens[:n_d])

    # Handle persistent MLA work metadata on GPU.
    mode = getattr(builder, "_inplace_persistent_mode", "none")
    if mode == "graph_kernel" and getattr(attn_metadata, "work_meta_data", None) is not None:
        from aiter import get_mla_metadata_v1

        max_seq_len = int(getattr(attn_metadata, "max_seq_len", topk_tokens))
        max_split_per_batch = builder._sparse_decode_max_split(max_seq_len)
        get_mla_metadata_v1(
            attn_metadata.qo_indptr,
            paged_kv_indptr,
            attn_metadata.paged_kv_last_page_len,
            builder._num_attention_heads,
            1,
            True,
            builder._mla_work_meta_data,
            builder._mla_work_info_set,
            builder._mla_work_indptr,
            builder._mla_reduce_indptr,
            builder._mla_reduce_final_map,
            builder._mla_reduce_partial_map,
            page_size=1,
            kv_granularity=16,
            max_seqlen_qo=1,
            uni_seqlen_qo=1,
            fast_mode=True,
            max_split_per_batch=max_split_per_batch,
            dtype_q=builder._mla_q_dtype,
            dtype_kv=builder._mla_kv_dtype,
        )
        builder._prev_metadata_key = None
    elif mode == "nonpersistent":
        _clear_persistent_fields(attn_metadata)
        builder._prev_metadata_key = None
    # Note: in "persistent_reuse_2k" mode, builder._mla_work_* was populated for
    # seq_len >= topk_tokens before run_fullgraph(), so inside the graph it stays intact.


def _extract_reuse_2k_builders(spec_self: Any) -> list[Any]:
    """Collect unique metadata builders configured with `persistent_reuse_2k` from AttentionGroups."""
    out: list[Any] = []
    seen_ids: set[int] = set()
    for groups in getattr(spec_self, "attn_groups", ()):
        for g in groups:
            candidates: list[Any] = []
            mbs = getattr(g, "metadata_builders", None)
            if mbs is not None:
                candidates.extend(mbs)
            get_mb = getattr(g, "get_metadata_builder", None)
            if callable(get_mb):
                try:
                    candidates.append(get_mb(0))
                except Exception:
                    pass
            mb_single = getattr(g, "metadata_builder", None)
            if mb_single is not None:
                candidates.append(mb_single)
            for b in candidates:
                if b is not None and id(b) not in seen_ids:
                    seen_ids.add(id(b))
                    if getattr(b, "_inplace_persistent_mode", None) == "persistent_reuse_2k":
                        out.append(b)
    return out


def patch_autoregressive_speculator_class(spec_cls: Any, cg_mode_enum: Any) -> bool:
    """Guard `AutoRegressiveSpeculator._run_fused_multi_step_decode` for `persistent_reuse_2k`."""
    if spec_cls is None:
        return False
    if getattr(spec_cls, _SPECULATOR_PATCH_MARKER, False):
        return True

    orig_run_fused = getattr(spec_cls, "_run_fused_multi_step_decode", None)
    if not callable(orig_run_fused):
        return False

    def _patched_run_fused_multi_step_decode(
        self,
        num_reqs: int,
        skip_attn: bool,
        batch_desc: Any,
        num_tokens_across_dp: Any,
        seq_lens_cpu_upper_bound: Any,
        num_speculative_steps: int,
    ) -> None:
        if batch_desc.cg_mode == cg_mode_enum.FULL and not skip_attn:
            reuse_2k_builders = _extract_reuse_2k_builders(self)
            if reuse_2k_builders:
                max_topk = max(int(getattr(b, "topk_tokens", 2048)) for b in reuse_2k_builders)
                guard_len = max_topk + int(num_speculative_steps) + 16
                min_ub = int(seq_lens_cpu_upper_bound[:num_reqs].min().item()) if num_reqs > 0 else 0
                if num_reqs > 0 and min_ub >= guard_len:
                    padded_tokens = int(batch_desc.num_tokens)
                    if (
                        padded_tokens > num_reqs
                        and hasattr(self, "input_buffers")
                        and hasattr(self.input_buffers, "seq_lens")
                    ):
                        self.input_buffers.seq_lens[num_reqs:padded_tokens].zero_()
                    for b in reuse_2k_builders:
                        prep_fn = getattr(b, "prepare_persistent_2k_work_metadata", None)
                        if callable(prep_fn):
                            prep_fn(num_reqs, padded_tokens)
                        else:
                            prepare_persistent_2k_work_metadata(b, num_reqs, padded_tokens)
                else:
                    padded_tokens = int(batch_desc.num_tokens)
                    if (
                        padded_tokens > num_reqs
                        and hasattr(self, "input_buffers")
                        and hasattr(self.input_buffers, "seq_lens")
                    ):
                        self.input_buffers.seq_lens[num_reqs:padded_tokens].zero_()
                    if num_tokens_across_dp is not None:
                        dp_rank = int(
                            getattr(
                                getattr(self, "parallel_config", None),
                                "data_parallel_rank",
                                0,
                            )
                        )
                        if 0 <= dp_rank < int(num_tokens_across_dp.numel()):
                            dp_tok = int(num_tokens_across_dp[dp_rank].item())
                            if dp_tok > 0 and dp_tok != padded_tokens:
                                num_tokens_across_dp = num_tokens_across_dp.clone()
                                num_tokens_across_dp[dp_rank] = padded_tokens
                    eager_desc = dataclasses.replace(
                        batch_desc,
                        cg_mode=cg_mode_enum.NONE,
                        num_reqs=num_reqs,
                        num_tokens=padded_tokens,
                    )
                    self._multi_step_decode(
                        num_reqs,
                        skip_attn,
                        eager_desc,
                        num_tokens_across_dp,
                        seq_lens_cpu_upper_bound,
                        num_speculative_steps,
                    )
                    return

        return orig_run_fused(
            self,
            num_reqs,
            skip_attn,
            batch_desc,
            num_tokens_across_dp,
            seq_lens_cpu_upper_bound,
            num_speculative_steps,
        )

    spec_cls._run_fused_multi_step_decode = _patched_run_fused_multi_step_decode
    setattr(spec_cls, _SPECULATOR_PATCH_MARKER, True)
    logger.info("Patched AutoRegressiveSpeculator._run_fused_multi_step_decode for persistent_reuse_2k.")
    return True


def patch_rocm_aiter_mla_sparse_module(mla_mod: Any) -> bool:
    """Apply in-place draft decode metadata update patch to `mla_mod` idempotently."""
    backend_cls = getattr(mla_mod, "ROCMAiterMLASparseBackend", None)
    builder_cls = getattr(mla_mod, "ROCMAiterMLASparseMetadataBuilder", None)
    if backend_cls is None or builder_cls is None:
        return False

    if getattr(builder_cls, _PATCH_MARKER, False):
        return True

    backend_cls.supports_draft_decode_metadata_update = True
    builder_cls.supports_draft_decode_metadata_update = True

    orig_init = builder_cls.__init__
    orig_build = builder_cls.build
    orig_build_for_drafting = getattr(builder_cls, "build_for_drafting", None)

    def _patched_init(self, kv_cache_spec, layer_names, vllm_config, device, *args, **kwargs):
        orig_init(self, kv_cache_spec, layer_names, vllm_config, device, *args, **kwargs)
        max_tokens = int(vllm_config.scheduler_config.max_num_batched_tokens)
        self._inplace_sparse_seqlen_buf = torch.zeros(
            (max_tokens,), dtype=torch.int32, device=device
        )
        self._inplace_2k_indptr_buf = torch.zeros(
            (max_tokens + 1,), dtype=torch.int32, device=device
        )
        self._cached_2k_work_meta = {}
        self._active_2k_key = None
        for _w_attr in (
            "_mla_work_meta_data",
            "_mla_work_indptr",
            "_mla_work_info_set",
            "_mla_reduce_indptr",
            "_mla_reduce_final_map",
            "_mla_reduce_partial_map",
        ):
            _wt = getattr(self, _w_attr, None)
            if _wt is not None and hasattr(_wt, "zero_"):
                _wt.zero_()
        mode, supported = _probe_persistent_graph_support(self)
        self._inplace_persistent_mode = mode
        self.supports_draft_decode_metadata_update = supported

    def _patched_build(self, common_prefix_len, common_attn_metadata, fast_build: bool = False):
        self._active_2k_key = None
        return orig_build(self, common_prefix_len, common_attn_metadata, fast_build=fast_build)

    def _patched_build_for_drafting(self, common_attn_metadata, draft_index: int = 0):
        self._active_2k_key = None
        if callable(orig_build_for_drafting):
            md = orig_build_for_drafting(self, common_attn_metadata, draft_index)
        else:
            md = orig_build(self, 0, common_attn_metadata, fast_build=True)
        if getattr(self, "_inplace_persistent_mode", "none") == "nonpersistent":
            _clear_persistent_fields(md)
        return md

    def _update_draft_decode_metadata(self, attn_metadata: Any) -> None:
        update_rocm_mla_sparse_draft_decode_metadata(self, attn_metadata)

    def _prepare_persistent_2k_work_metadata(self, num_reqs: int, padded_num_tokens: int) -> None:
        prepare_persistent_2k_work_metadata(self, num_reqs, padded_num_tokens)

    builder_cls.__init__ = _patched_init
    builder_cls.build = _patched_build
    builder_cls.build_for_drafting = _patched_build_for_drafting
    builder_cls.update_draft_decode_metadata = _update_draft_decode_metadata
    builder_cls.update_decode_metadata = _update_draft_decode_metadata
    builder_cls.prepare_persistent_2k_work_metadata = _prepare_persistent_2k_work_metadata
    setattr(builder_cls, _PATCH_MARKER, True)
    logger.info("Installed GPU in-place draft decode metadata update on ROCMAiterMLASparse.")
    return True


def install_rocm_mla_sparse_inplace_update(*, fail_fast: bool = False) -> bool:
    """Import `rocm_aiter_mla_sparse` and `AutoRegressiveSpeculator` and patch both."""
    try:
        import importlib

        mla_mod = importlib.import_module("vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse")
        ok = patch_rocm_aiter_mla_sparse_module(mla_mod)
        if not ok:
            raise RuntimeError("patch_rocm_aiter_mla_sparse_module returned False")

        ar_mod = None
        last_exc: Exception | None = None
        for mod_path in (
            "vllm.v1.worker.gpu.spec_decode.autoregressive.speculator",
            "vllm.v1.worker.gpu.spec_decode.autoregressive.autoregressive_speculator",
        ):
            try:
                ar_mod = importlib.import_module(mod_path)
                break
            except ImportError as exc:
                last_exc = exc
        if ar_mod is None:
            raise RuntimeError(f"Cannot import AutoRegressiveSpeculator module: {last_exc}")

        comp_mod = importlib.import_module("vllm.config.compilation")
        spec_cls = getattr(ar_mod, "AutoRegressiveSpeculator", None)
        cg_enum = getattr(comp_mod, "CUDAGraphMode", None)
        if not patch_autoregressive_speculator_class(spec_cls, cg_enum):
            raise RuntimeError("Failed to patch AutoRegressiveSpeculator._run_fused_multi_step_decode")
        return True
    except Exception as exc:
        logger.error("rocm_mla_sparse_inplace_update install failed: %s", exc)
        if fail_fast:
            raise
        return False


def install_if_enabled(*, fail_fast: bool = False) -> bool:
    """Install only when ROCM_MLA_SPARSE_INPLACE_DRAFT is enabled (1/true/yes/on)."""
    if not _is_truthy(os.environ.get(_ENV_ENABLE_KEY)):
        return False
    return install_rocm_mla_sparse_inplace_update(fail_fast=fail_fast)
