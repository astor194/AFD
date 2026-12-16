#!/usr/bin/env python3
"""
Model-Agnostic Architecture Abstraction Layer for Cross-Vendor AFD v2.

Provides:
  - AFDModelSpec: Explicit architectural, routing, KV cache, and recurrent state
    specification supporting MLA+DSA, pure MLA, standard GQA, alternating Dense/MoE
    GQA, and Hybrid Linear/KDA + GQA MoE architectures.
  - AFDModelAdapterRegistry: Built-in presets for 5 representative architectures
    (glm53_mla_dsa, deepseek_v3_mla, qwen3_235b_gqa, mixtral_llama4_gqa,
    hybrid_kda_moe) plus automatic HuggingFace config.json detection.
  - Analytical HBM Memory Ledger & Wire Protocol calculator (explicitly separating
    KV Cache from fixed-size per-sequence Recurrent/KDA State on A-pool GPUs).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

VALID_ATTN_TYPES = ("mla_dsa", "mla", "gqa", "hybrid_linear_gqa")
VALID_ROUTER_TYPES = ("sigmoid_noaux", "softmax_topk")
GIB = 1024 ** 3


@dataclass(frozen=True)
class AFDModelSpec:
    """Unified architectural specification for model-agnostic AFD execution."""

    arch_name: str
    attn_type: str
    num_layers: int
    moe_layer_indices: tuple[int, ...]
    hidden_size: int
    moe_intermediate_size: int
    num_routed_experts: int
    top_k: int
    has_shared_experts: bool
    shared_intermediate_size: int
    router_type: str
    kv_bytes_per_token_per_layer: int
    recurrent_state_bytes_per_seq: int
    supports_mtp: bool
    default_mtp_accept_len: float

    # Extended attention, MLP, and topology parameters
    hf_architectures: tuple[str, ...] = ()
    dense_intermediate_size: int = 0
    routed_scaling_factor: float = 1.0
    num_attention_heads: int = 64
    num_key_value_heads: int = 4
    head_dim: int = 128
    q_lora_rank: int = 0
    kv_lora_rank: int = 0
    qk_nope_head_dim: int = 0
    qk_rope_head_dim: int = 0
    v_head_dim: int = 0
    indexer_bytes_per_token: int = 0
    indexer_num_layers: int = 0
    indexer_topk: int = 2048
    linear_layer_indices: tuple[int, ...] = ()
    full_attn_layer_indices: tuple[int, ...] = ()
    kv_dtype: str = "fp8"
    norm_eps: float = 1e-5
    moe_layer_stride: int = 1
    num_mtp_layers: int = 0
    notes: str = ""

    def __post_init__(self) -> None:
        if self.attn_type not in VALID_ATTN_TYPES:
            raise ValueError(
                f"Invalid attn_type={self.attn_type!r}; expected one of {VALID_ATTN_TYPES}"
            )
        if self.router_type not in VALID_ROUTER_TYPES:
            raise ValueError(
                f"Invalid router_type={self.router_type!r}; expected one of {VALID_ROUTER_TYPES}"
            )
        if self.num_layers <= 0:
            raise ValueError(f"num_layers must be > 0, got {self.num_layers}")
        if self.hidden_size <= 0:
            raise ValueError(f"hidden_size must be > 0, got {self.hidden_size}")
        if self.num_routed_experts <= 0 or self.top_k <= 0:
            raise ValueError(
                f"num_routed_experts ({self.num_routed_experts}) and top_k ({self.top_k}) must be > 0"
            )
        if not self.moe_layer_indices:
            raise ValueError("moe_layer_indices cannot be empty")

    @property
    def num_moe_layers(self) -> int:
        return len(self.moe_layer_indices)

    @property
    def dense_layer_indices(self) -> tuple[int, ...]:
        moe_set = set(self.moe_layer_indices)
        return tuple(i for i in range(self.num_layers) if i not in moe_set)

    @property
    def num_dense_layers(self) -> int:
        return len(self.dense_layer_indices)

    @property
    def num_full_attn_layers(self) -> int:
        if self.full_attn_layer_indices:
            return len(self.full_attn_layer_indices)
        return self.num_layers

    @property
    def num_linear_layers(self) -> int:
        return len(self.linear_layer_indices)

    @property
    def is_mla(self) -> bool:
        return self.attn_type in ("mla_dsa", "mla")

    @property
    def is_hybrid(self) -> bool:
        return self.attn_type == "hybrid_linear_gqa"

    @property
    def meta_ints_per_token(self) -> int:
        """[local_tok_idx (1), topk_ids (top_k), topk_weights_as_i32 (top_k)]."""
        return 1 + 2 * self.top_k

    @property
    def meta_bytes_per_token(self) -> int:
        return self.meta_ints_per_token * 4

    def is_moe_layer(self, layer_idx: int) -> bool:
        return layer_idx in set(self.moe_layer_indices)

    def is_full_attn_layer(self, layer_idx: int) -> bool:
        if not self.full_attn_layer_indices:
            return True
        return layer_idx in set(self.full_attn_layer_indices)

    def effective_kv_bytes_per_token(self, kv_dtype: str | None = None) -> int:
        """
        Exact total KV bytes per token across all full-attention/MLA layers
        (including MTP layers and DSA Indexer layers when present).
        """
        dtype = kv_dtype or self.kv_dtype
        elem_scale = 1 if dtype == "fp8" else 2
        base_scale = 1 if self.kv_dtype == "fp8" else 2

        if self.attn_type == "mla_dsa":
            latent_dim = self.kv_lora_rank + self.qk_rope_head_dim
            mla_layers = self.num_layers + self.num_mtp_layers
            idx_layers = self.indexer_num_layers
            return mla_layers * latent_dim * elem_scale + idx_layers * self.indexer_bytes_per_token
        if self.attn_type == "mla":
            latent_dim = self.kv_lora_rank + self.qk_rope_head_dim
            mla_layers = self.num_layers + self.num_mtp_layers
            return mla_layers * latent_dim * elem_scale
        if self.attn_type == "hybrid_linear_gqa":
            per_full = self.kv_bytes_per_token_per_layer * elem_scale // base_scale
            return self.num_full_attn_layers * per_full
        # Standard GQA
        per_layer = self.kv_bytes_per_token_per_layer * elem_scale // base_scale
        return self.num_layers * per_layer

    def wire_bytes_per_token(self, wire_dtype: str = "fp8_blk128") -> tuple[int, int]:
        """Return (dispatch_bytes_per_tok, combine_bytes_per_tok)."""
        meta_b = self.meta_bytes_per_token
        if wire_dtype == "bf16":
            act_b = self.hidden_size * 2
            return act_b + meta_b, act_b
        if wire_dtype in ("fp8_blk128", "fp8"):
            num_blocks = (self.hidden_size + 127) // 128
            act_b = self.hidden_size + num_blocks * 4
            return act_b + meta_b, act_b
        raise ValueError(f"Unsupported wire_dtype={wire_dtype!r}")

    def estimate_a_side_weight_bytes(self, tp_size: int = 8) -> int:
        """Estimate per-GPU BF16 weight footprint on A-pool (Attention + Dense + Shared + Gate)."""
        tp = max(1, tp_size)
        hl = max(1, self.num_attention_heads // tp)
        kvl = max(1, self.num_key_value_heads // tp)
        total_params = 0

        for l_idx in range(self.num_layers):
            # Norms
            total_params += 2 * self.hidden_size
            if self.is_mla:
                if self.q_lora_rank > 0:
                    total_params += self.q_lora_rank * self.hidden_size
                    total_params += self.q_lora_rank * hl * (self.qk_nope_head_dim + self.qk_rope_head_dim)
                else:
                    total_params += self.hidden_size * hl * (self.qk_nope_head_dim + self.qk_rope_head_dim)
                total_params += self.hidden_size * (self.kv_lora_rank + self.qk_rope_head_dim)
                total_params += hl * (self.qk_nope_head_dim + self.v_head_dim) * self.kv_lora_rank
                total_params += hl * self.v_head_dim * self.hidden_size
            elif self.is_hybrid and not self.is_full_attn_layer(l_idx):
                # Linear/KDA/SSM block: QKV + decay/gate + O proj (~4 * H * H // tp)
                total_params += 4 * self.hidden_size * (self.hidden_size // tp)
            else:
                # Standard GQA
                total_params += self.hidden_size * hl * self.head_dim
                total_params += 2 * self.hidden_size * kvl * self.head_dim
                total_params += hl * self.head_dim * self.hidden_size

            if not self.is_moe_layer(l_idx):
                inter = max(1, self.dense_intermediate_size // tp)
                total_params += 3 * self.hidden_size * inter
            else:
                # Router gate is replicated on A
                total_params += self.num_routed_experts * self.hidden_size
                if self.has_shared_experts and self.shared_intermediate_size > 0:
                    s_inter = max(1, self.shared_intermediate_size // tp)
                    total_params += 3 * self.hidden_size * s_inter

        return total_params * 2  # BF16

    def estimate_f_side_routed_weight_bytes(
        self,
        ep_size: int = 8,
        num_redundant_experts: int = 0,
        weight_dtype: str = "nvfp4",
    ) -> int:
        """Estimate per-GPU routed expert weight footprint on F-pool (0 KV)."""
        total_slots = self.num_routed_experts + max(0, num_redundant_experts)
        experts_per_gpu = math.ceil(total_slots / max(1, ep_size))
        params_per_expert = 3 * self.hidden_size * self.moe_intermediate_size
        total_params = self.num_moe_layers * experts_per_gpu * params_per_expert
        if weight_dtype == "nvfp4":
            # 0.5 B/param packed E2M1 + group-16 FP8 scale (1/16 B/param) = 0.5625 B/param
            return int(total_params * 9 // 16)
        if weight_dtype == "fp8":
            return int(total_params * 1.01)
        return total_params * 2  # bf16

    def compute_hbm_memory_ledger(
        self,
        *,
        num_a: int = 16,
        attn_tp: int = 8,
        num_f: int = 8,
        a_hbm_gib: float = 192.0,
        f_hbm_gib: float = 179.06,
        kv_hbm_fraction: float = 0.87,
        reserve_gib: float = 6.0,
        ctx_len: int = 65536,
        active_seqs_per_a_dp: int = 512,
        kv_dtype: str | None = None,
        f_weight_dtype: str = "nvfp4",
    ) -> dict[str, Any]:
        """
        Compute explicit A-pool and F-pool HBM memory ledger.
        For hybrid_linear_gqa, explicitly separates KV Cache (scales with ctx_len)
        from fixed-size per-sequence Recurrent/KDA State.
        """
        dtype = kv_dtype or self.kv_dtype
        attn_dp = max(1, num_a // max(1, attn_tp))
        a_total_bytes = a_hbm_gib * GIB
        a_weight_bytes = self.estimate_a_side_weight_bytes(tp_size=attn_tp)
        # TP-sharded attention replicas share recurrent state across TP ranks
        recurrent_bytes_per_a_gpu = (
            active_seqs_per_a_dp * self.recurrent_state_bytes_per_seq
        ) // max(1, attn_tp)

        usable_bytes = max(
            0.0,
            min(
                a_total_bytes * kv_hbm_fraction,
                a_total_bytes - a_weight_bytes - reserve_gib * GIB,
            )
            - recurrent_bytes_per_a_gpu,
        )

        kv_bytes_per_tok = self.effective_kv_bytes_per_token(dtype)
        # Under TP>1, GQA KV heads are sharded across TP; MLA latent KV is replicated per TP rank
        kv_bytes_per_tok_per_gpu = (
            kv_bytes_per_tok if self.is_mla else max(1, kv_bytes_per_tok // min(attn_tp, max(1, self.num_key_value_heads)))
        )
        # Note: if attn_tp > num_kv_heads, KV heads replicate or GQA heads divide by min(attn_tp, num_kv_heads)
        # For analytical pool total tokens, use model-level kv_bytes_per_tok * num_dp_replicas if replicated,
        # or pool-wide HBM / kv_bytes_per_tok.
        kv_tokens_per_dp_group = int((usable_bytes * min(attn_tp, max(1, self.num_key_value_heads if not self.is_mla else 1))) // kv_bytes_per_tok)
        unique_kv_tokens_pool = kv_tokens_per_dp_group * attn_dp

        # Compare against homogeneous AGG on the same A-node (holding both Attn + Routed MoE on num_a GPUs)
        agg_routed_bytes_per_gpu = self.estimate_f_side_routed_weight_bytes(
            ep_size=num_a, num_redundant_experts=0, weight_dtype="fp8"
        )
        agg_usable_bytes = max(
            0.0,
            a_total_bytes - a_weight_bytes - agg_routed_bytes_per_gpu - reserve_gib * GIB - recurrent_bytes_per_a_gpu,
        )
        agg_kv_tokens_per_dp = int(
            (agg_usable_bytes * min(attn_tp, max(1, self.num_key_value_heads if not self.is_mla else 1)))
            // kv_bytes_per_tok
        )
        agg_unique_kv_tokens_pool = agg_kv_tokens_per_dp * attn_dp
        amp_vs_agg = (
            unique_kv_tokens_pool / agg_unique_kv_tokens_pool
            if agg_unique_kv_tokens_pool > 0
            else float("inf")
        )

        rem = self.num_routed_experts % max(1, num_f)
        redundant = 0 if rem == 0 else (num_f - rem)
        f_weight_bytes = self.estimate_f_side_routed_weight_bytes(
            ep_size=num_f, num_redundant_experts=redundant, weight_dtype=f_weight_dtype
        )

        disp_bf16, comb_bf16 = self.wire_bytes_per_token("bf16")
        disp_fp8, comb_fp8 = self.wire_bytes_per_token("fp8_blk128")

        return {
            "arch_name": self.arch_name,
            "attn_type": self.attn_type,
            "kv_dtype": dtype,
            "num_a": num_a,
            "attn_dp": attn_dp,
            "attn_tp": attn_tp,
            "num_f": num_f,
            "num_redundant_experts": redundant,
            "a_hbm_gib_per_gpu": round(a_hbm_gib, 2),
            "a_weight_gib_per_gpu": round(a_weight_bytes / GIB, 3),
            "a_recurrent_state_gib_per_gpu": round(recurrent_bytes_per_a_gpu / GIB, 3),
            "a_kv_cache_gib_per_gpu": round(usable_bytes / GIB, 2),
            "a_kv_cache_pct_hbm": round(100.0 * usable_bytes / a_total_bytes, 2),
            "kv_bytes_per_token_model": kv_bytes_per_tok,
            "kv_kib_per_token_model": round(kv_bytes_per_tok / 1024.0, 2),
            "recurrent_mib_per_seq": round(self.recurrent_state_bytes_per_seq / (1024 ** 2), 2),
            "unique_kv_tokens_pool": unique_kv_tokens_pool,
            "max_seqs_at_ctx_pool": round(unique_kv_tokens_pool / max(1, ctx_len), 2),
            "agg_routed_weight_gib_per_gpu": round(agg_routed_bytes_per_gpu / GIB, 2),
            "agg_unique_kv_tokens_pool": agg_unique_kv_tokens_pool,
            "kv_capacity_amplification_vs_agg": round(amp_vs_agg, 2) if math.isfinite(amp_vs_agg) else "inf",
            "f_hbm_gib_per_gpu": round(f_hbm_gib, 2),
            "f_routed_weight_gib_per_gpu": round(f_weight_bytes / GIB, 2),
            "f_kv_cache_gib_per_gpu": 0.0,
            "wire_bf16_dispatch_bytes": disp_bf16,
            "wire_bf16_combine_bytes": comb_bf16,
            "wire_fp8_dispatch_bytes": disp_fp8,
            "wire_fp8_combine_bytes": comb_fp8,
            "wire_reduction_pct": round(100.0 * (1.0 - (disp_fp8 + comb_fp8) / (disp_bf16 + comb_bf16)), 2),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "arch_name": self.arch_name,
            "attn_type": self.attn_type,
            "num_layers": self.num_layers,
            "moe_layer_indices": list(self.moe_layer_indices),
            "hidden_size": self.hidden_size,
            "moe_intermediate_size": self.moe_intermediate_size,
            "num_routed_experts": self.num_routed_experts,
            "top_k": self.top_k,
            "has_shared_experts": self.has_shared_experts,
            "shared_intermediate_size": self.shared_intermediate_size,
            "router_type": self.router_type,
            "kv_bytes_per_token_per_layer": self.kv_bytes_per_token_per_layer,
            "recurrent_state_bytes_per_seq": self.recurrent_state_bytes_per_seq,
            "supports_mtp": self.supports_mtp,
            "default_mtp_accept_len": self.default_mtp_accept_len,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "kv_kib_per_token_model": round(self.effective_kv_bytes_per_token() / 1024.0, 2),
        }


# ---------------------------------------------------------------------------
# Built-in 5 Representative Architecture Presets
# ---------------------------------------------------------------------------
GLM53_MLA_DSA_SPEC = AFDModelSpec(
    arch_name="glm53_mla_dsa",
    attn_type="mla_dsa",
    num_layers=78,
    moe_layer_indices=tuple(range(3, 78)),  # 3 Dense (0..2) + 75 MoE (3..77)
    hidden_size=6144,
    dense_intermediate_size=12288,
    moe_intermediate_size=2048,
    num_routed_experts=256,
    top_k=8,
    has_shared_experts=True,
    shared_intermediate_size=2048,
    router_type="sigmoid_noaux",
    routed_scaling_factor=2.5,
    kv_bytes_per_token_per_layer=621,  # (79*576 + 22*132)/78 = 48,408 B / 78 -> 47.27 KiB/tok total
    recurrent_state_bytes_per_seq=0,
    supports_mtp=True,
    default_mtp_accept_len=2.6,
    hf_architectures=("GlmMoeDsaForCausalLM",),
    num_attention_heads=64,
    num_key_value_heads=1,
    head_dim=192,
    q_lora_rank=2048,
    kv_lora_rank=512,
    qk_nope_head_dim=192,
    qk_rope_head_dim=64,
    v_head_dim=256,
    indexer_bytes_per_token=132,
    indexer_num_layers=22,
    indexer_topk=2048,
    num_mtp_layers=1,
    notes="GLM-5.3: MLA + 22L DSA Indexer + 3 Dense + 75 MoE (256E/Top8) + Shared Expert, 47.27 KiB/tok FP8 KV",
)

DEEPSEEK_V3_MLA_SPEC = AFDModelSpec(
    arch_name="deepseek_v3_mla",
    attn_type="mla",
    num_layers=61,
    moe_layer_indices=tuple(range(3, 61)),  # 3 Dense (0..2) + 58 MoE (3..60)
    hidden_size=7168,
    dense_intermediate_size=18432,
    moe_intermediate_size=2048,
    num_routed_experts=256,
    top_k=8,
    has_shared_experts=True,
    shared_intermediate_size=2048,
    router_type="sigmoid_noaux",
    routed_scaling_factor=2.5,
    kv_bytes_per_token_per_layer=576,  # FP8 MLA latent (512 + 64)
    recurrent_state_bytes_per_seq=0,
    supports_mtp=True,
    default_mtp_accept_len=1.8,
    hf_architectures=("DeepseekV3ForCausalLM", "DeepseekV32ForCausalLM", "DeepseekV2ForCausalLM"),
    num_attention_heads=128,
    num_key_value_heads=1,
    head_dim=128,
    q_lora_rank=1536,
    kv_lora_rank=512,
    qk_nope_head_dim=128,
    qk_rope_head_dim=64,
    v_head_dim=128,
    indexer_bytes_per_token=0,
    indexer_num_layers=0,
    indexer_topk=2048,
    num_mtp_layers=1,
    notes="DeepSeek-V3/V3.2/R1: Pure MLA (no Indexer) + 3 Dense + 58 MoE (256E/Top8) + Shared Expert, H=7168",
)

QWEN3_235B_GQA_SPEC = AFDModelSpec(
    arch_name="qwen3_235b_gqa",
    attn_type="gqa",
    num_layers=94,
    moe_layer_indices=tuple(range(0, 94)),  # 0 Dense prefix, all 94 MoE
    hidden_size=4096,
    dense_intermediate_size=0,
    moe_intermediate_size=1536,
    num_routed_experts=128,
    top_k=8,
    has_shared_experts=False,
    shared_intermediate_size=0,
    router_type="softmax_topk",
    routed_scaling_factor=1.0,
    kv_bytes_per_token_per_layer=1024,  # 2 * 4 kv_heads * 128 head_dim * 1B FP8 = 1024 B/tok/L (94 KiB/tok total)
    recurrent_state_bytes_per_seq=0,
    supports_mtp=False,
    default_mtp_accept_len=1.0,
    hf_architectures=("Qwen3MoeForCausalLM", "Qwen2MoeForCausalLM"),
    num_attention_heads=64,
    num_key_value_heads=4,
    head_dim=128,
    notes="Qwen3-235B-A22B: Standard GQA (4 KV heads, dim=128), 94L all-MoE (128E/Top8), 0 Dense, 0 Shared, softmax",
)

MIXTRAL_LLAMA4_GQA_SPEC = AFDModelSpec(
    arch_name="mixtral_llama4_gqa",
    attn_type="gqa",
    num_layers=48,
    moe_layer_indices=tuple(range(1, 48, 2)),  # Alternating Dense / MoE (stride=2, 24 MoE + 24 Dense)
    hidden_size=5120,
    dense_intermediate_size=16384,
    moe_intermediate_size=8192,
    num_routed_experts=128,
    top_k=1,
    has_shared_experts=True,
    shared_intermediate_size=8192,
    router_type="softmax_topk",
    routed_scaling_factor=1.0,
    kv_bytes_per_token_per_layer=2048,  # 2 * 8 kv_heads * 128 head_dim * 1B FP8 = 2048 B/tok/L (96 KiB/tok total)
    recurrent_state_bytes_per_seq=0,
    supports_mtp=False,
    default_mtp_accept_len=1.0,
    hf_architectures=("Llama4ForConditionalGeneration", "Llama4ForCausalLM", "MixtralForCausalLM"),
    num_attention_heads=40,
    num_key_value_heads=8,
    head_dim=128,
    moe_layer_stride=2,
    notes="Mixtral/Llama-4-Maverick style: GQA + alternating Dense/MoE (stride=2) + 128E/Top1 + Shared Expert",
)

_HYBRID_FULL_INDICES = tuple(range(3, 64, 4))  # 16 full GQA layers (1:3 hybrid ratio)
_HYBRID_LINEAR_INDICES = tuple(i for i in range(64) if i not in set(_HYBRID_FULL_INDICES))  # 48 KDA/SSM layers

HYBRID_KDA_MOE_SPEC = AFDModelSpec(
    arch_name="hybrid_kda_moe",
    attn_type="hybrid_linear_gqa",
    num_layers=64,
    moe_layer_indices=tuple(range(2, 64)),  # 2 Dense + 62 MoE
    hidden_size=4096,
    dense_intermediate_size=12288,
    moe_intermediate_size=2048,
    num_routed_experts=128,
    top_k=8,
    has_shared_experts=True,
    shared_intermediate_size=2048,
    router_type="sigmoid_noaux",
    routed_scaling_factor=1.0,
    kv_bytes_per_token_per_layer=1024,  # 2 * 4 kv_heads * 128 * 1B FP8 on full-attn layers (16 KiB/tok total)
    recurrent_state_bytes_per_seq=48 * 32 * 128 * 128 * 2,  # 48 linear layers * 32 heads * 128x128 BF16 = 48 MiB/seq
    supports_mtp=True,
    default_mtp_accept_len=1.5,
    hf_architectures=("KimiK3ForCausalLM", "MiniMaxM2ForCausalLM", "JambaForCausalLM"),
    num_attention_heads=32,
    num_key_value_heads=4,
    head_dim=128,
    linear_layer_indices=_HYBRID_LINEAR_INDICES,
    full_attn_layer_indices=_HYBRID_FULL_INDICES,
    notes="Kimi-K3 KDA / MiniMax-M2.5 / Jamba style: 48 Linear/KDA + 16 Full GQA + 62 MoE; separates KV & Recurrent State",
)


# ---------------------------------------------------------------------------
# Registry & HuggingFace config.json Auto-Detection
# ---------------------------------------------------------------------------
class AFDModelAdapterRegistry:
    """Registry of AFDModelSpec presets with HuggingFace config.json auto-recognition."""

    def __init__(self) -> None:
        self._specs: dict[str, AFDModelSpec] = {}
        for spec in (
            GLM53_MLA_DSA_SPEC,
            DEEPSEEK_V3_MLA_SPEC,
            QWEN3_235B_GQA_SPEC,
            MIXTRAL_LLAMA4_GQA_SPEC,
            HYBRID_KDA_MOE_SPEC,
        ):
            self.register(spec)

    def register(self, spec: AFDModelSpec, *, overwrite: bool = True) -> None:
        if not overwrite and spec.arch_name in self._specs:
            raise ValueError(f"Model spec {spec.arch_name!r} already registered")
        self._specs[spec.arch_name] = spec

    def get(self, arch_name: str) -> AFDModelSpec:
        if arch_name not in self._specs:
            avail = ", ".join(sorted(self._specs))
            raise KeyError(f"Unknown AFD model arch {arch_name!r}; available: [{avail}]")
        return self._specs[arch_name]

    def list_models(self) -> list[str]:
        return list(self._specs.keys())

    def from_hf_config(
        self,
        config_or_path: str | Path | Mapping[str, Any],
        *,
        kv_dtype: str = "fp8",
        arch_override: str | None = None,
    ) -> AFDModelSpec:
        """
        Auto-detect and construct an AFDModelSpec from a HuggingFace config.json
        path or loaded config dict.
        """
        if arch_override:
            spec = self.get(arch_override)
            return replace(spec, kv_dtype=kv_dtype) if kv_dtype != spec.kv_dtype else spec

        if isinstance(config_or_path, (str, Path)):
            p = Path(config_or_path)
            cfg_path = p / "config.json" if p.is_dir() else p
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg: Mapping[str, Any] = json.load(f)
        else:
            cfg = config_or_path

        # Unwrap multimodal wrapper if text_config is nested (e.g. Llama4)
        text_cfg: Mapping[str, Any] = cfg.get("text_config", cfg) if isinstance(cfg, Mapping) else cfg
        archs = tuple(str(a) for a in (cfg.get("architectures") or text_cfg.get("architectures") or ()))
        model_type = str(text_cfg.get("model_type", cfg.get("model_type", ""))).lower()

        num_layers = int(text_cfg.get("num_hidden_layers", 32))
        hidden_size = int(text_cfg.get("hidden_size", 4096))
        num_heads = int(text_cfg.get("num_attention_heads", 32))
        num_kv_heads = int(text_cfg.get("num_key_value_heads", num_heads))
        head_dim = int(text_cfg.get("head_dim", max(64, hidden_size // max(1, num_heads))))

        # Detect MoE layer indices
        first_k_dense = int(text_cfg.get("first_k_dense_replace", 0))
        sparse_step = int(text_cfg.get("decoder_sparse_step", text_cfg.get("interleave_moe_layer_step", 1)))
        explicit_moe_layers = text_cfg.get("moe_layers") or text_cfg.get("moe_layer_indices")
        if explicit_moe_layers is not None:
            moe_indices = tuple(int(i) for i in explicit_moe_layers)
        elif sparse_step > 1:
            start_i = 1 if first_k_dense == 0 and sparse_step == 2 else first_k_dense
            moe_indices = tuple(range(start_i, num_layers, sparse_step))
        else:
            moe_indices = tuple(range(first_k_dense, num_layers))

        num_experts = int(
            text_cfg.get(
                "n_routed_experts",
                text_cfg.get("num_local_experts", text_cfg.get("num_experts", 8)),
            )
        )
        top_k = int(text_cfg.get("num_experts_per_tok", text_cfg.get("top_k", 2)))
        moe_inter = int(
            text_cfg.get(
                "moe_intermediate_size",
                text_cfg.get("intermediate_size_moe", text_cfg.get("intermediate_size", 2048)),
            )
        )
        dense_inter = int(text_cfg.get("intermediate_size", moe_inter * 4))

        n_shared = int(text_cfg.get("n_shared_experts", 0))
        shared_inter_explicit = int(text_cfg.get("shared_expert_intermediate_size", 0))
        has_shared = n_shared > 0 or shared_inter_explicit > 0 or bool(text_cfg.get("has_shared_experts", False))
        shared_inter = shared_inter_explicit if shared_inter_explicit > 0 else (n_shared * moe_inter if has_shared else 0)

        scoring_func = str(text_cfg.get("scoring_func", "")).lower()
        topk_method = str(text_cfg.get("topk_method", "")).lower()
        router_type = (
            "sigmoid_noaux"
            if (scoring_func == "sigmoid" or topk_method == "noaux_tc")
            else "softmax_topk"
        )
        routed_scale = float(text_cfg.get("routed_scaling_factor", 1.0))

        num_mtp = int(text_cfg.get("num_nextn_predict_layers", 0))
        supports_mtp = num_mtp > 0
        elem_b = 1 if kv_dtype == "fp8" else 2

        # Detect attention family
        kv_lora_rank = int(text_cfg.get("kv_lora_rank", 0))
        qk_nope = int(text_cfg.get("qk_nope_head_dim", 0))
        qk_rope = int(text_cfg.get("qk_rope_head_dim", 0))
        v_head_dim = int(text_cfg.get("v_head_dim", 0))
        q_lora_rank = int(text_cfg.get("q_lora_rank", 0))
        index_n_heads = int(text_cfg.get("index_n_heads", 0))
        index_head_dim = int(text_cfg.get("index_head_dim", 0))
        index_topk = int(text_cfg.get("index_topk", 2048))

        has_linear_hybrid = (
            "ssm_cfg" in text_cfg
            or "attn_layer_period" in text_cfg
            or "hybrid_layer_pattern" in text_cfg
            or "linear_attn_layers" in text_cfg
            or any(k in model_type for k in ("jamba", "minimax", "kimi", "kda", "hybrid"))
            or any(any(k in a.lower() for k in ("jamba", "minimax", "kimi", "kda")) for a in archs)
        )

        if has_linear_hybrid:
            period = int(text_cfg.get("attn_layer_period", 4))
            offset = int(text_cfg.get("attn_layer_offset", period - 1))
            full_idx = tuple(
                int(x) for x in text_cfg.get("full_attn_layer_indices", range(offset, num_layers, period))
            )
            full_set = set(full_idx)
            lin_idx = tuple(i for i in range(num_layers) if i not in full_set)
            kv_per_layer = 2 * num_kv_heads * head_dim * elem_b
            state_dim = int(text_cfg.get("ssm_state_size", head_dim))
            rec_per_seq = int(
                text_cfg.get(
                    "recurrent_state_bytes_per_seq",
                    len(lin_idx) * num_heads * head_dim * state_dim * 2,
                )
            )
            return AFDModelSpec(
                arch_name="hybrid_kda_moe",
                attn_type="hybrid_linear_gqa",
                num_layers=num_layers,
                moe_layer_indices=moe_indices or tuple(range(num_layers)),
                hidden_size=hidden_size,
                moe_intermediate_size=moe_inter,
                num_routed_experts=num_experts,
                top_k=top_k,
                has_shared_experts=has_shared,
                shared_intermediate_size=shared_inter,
                router_type=router_type,
                kv_bytes_per_token_per_layer=kv_per_layer,
                recurrent_state_bytes_per_seq=rec_per_seq,
                supports_mtp=supports_mtp,
                default_mtp_accept_len=1.5 if supports_mtp else 1.0,
                hf_architectures=archs,
                dense_intermediate_size=dense_inter,
                routed_scaling_factor=routed_scale,
                num_attention_heads=num_heads,
                num_key_value_heads=num_kv_heads,
                head_dim=head_dim,
                linear_layer_indices=lin_idx,
                full_attn_layer_indices=full_idx,
                kv_dtype=kv_dtype,
            )

        if kv_lora_rank > 0:
            has_dsa = index_n_heads > 0 or index_head_dim > 0 or any("GlmMoeDsa" in a for a in archs)
            latent_dim = kv_lora_rank + qk_rope
            if has_dsa:
                idx_bytes = index_head_dim + 4 if index_head_dim > 0 else 132
                idx_layers = int(text_cfg.get("index_num_layers", 22 if num_layers >= 70 else num_layers))
                total_kv = (num_layers + num_mtp) * latent_dim * elem_b + idx_layers * idx_bytes
                return AFDModelSpec(
                    arch_name="glm53_mla_dsa",
                    attn_type="mla_dsa",
                    num_layers=num_layers,
                    moe_layer_indices=moe_indices,
                    hidden_size=hidden_size,
                    moe_intermediate_size=moe_inter,
                    num_routed_experts=num_experts,
                    top_k=top_k,
                    has_shared_experts=has_shared,
                    shared_intermediate_size=shared_inter,
                    router_type=router_type,
                    kv_bytes_per_token_per_layer=round(total_kv / num_layers),
                    recurrent_state_bytes_per_seq=0,
                    supports_mtp=supports_mtp,
                    default_mtp_accept_len=2.6 if supports_mtp else 1.0,
                    hf_architectures=archs,
                    dense_intermediate_size=dense_inter,
                    routed_scaling_factor=routed_scale,
                    num_attention_heads=num_heads,
                    num_key_value_heads=1,
                    head_dim=head_dim,
                    q_lora_rank=q_lora_rank,
                    kv_lora_rank=kv_lora_rank,
                    qk_nope_head_dim=qk_nope,
                    qk_rope_head_dim=qk_rope,
                    v_head_dim=v_head_dim,
                    indexer_bytes_per_token=idx_bytes,
                    indexer_num_layers=idx_layers,
                    indexer_topk=index_topk,
                    num_mtp_layers=num_mtp,
                    kv_dtype=kv_dtype,
                )
            return AFDModelSpec(
                arch_name="deepseek_v3_mla",
                attn_type="mla",
                num_layers=num_layers,
                moe_layer_indices=moe_indices,
                hidden_size=hidden_size,
                moe_intermediate_size=moe_inter,
                num_routed_experts=num_experts,
                top_k=top_k,
                has_shared_experts=has_shared,
                shared_intermediate_size=shared_inter,
                router_type=router_type,
                kv_bytes_per_token_per_layer=latent_dim * elem_b,
                recurrent_state_bytes_per_seq=0,
                supports_mtp=supports_mtp,
                default_mtp_accept_len=1.8 if supports_mtp else 1.0,
                hf_architectures=archs,
                dense_intermediate_size=dense_inter,
                routed_scaling_factor=routed_scale,
                num_attention_heads=num_heads,
                num_key_value_heads=1,
                head_dim=head_dim,
                q_lora_rank=q_lora_rank,
                kv_lora_rank=kv_lora_rank,
                qk_nope_head_dim=qk_nope,
                qk_rope_head_dim=qk_rope,
                v_head_dim=v_head_dim,
                num_mtp_layers=num_mtp,
                kv_dtype=kv_dtype,
            )

        # Standard GQA MoE (Qwen3-235B vs Mixtral/Llama-4 alternating)
        kv_per_layer = 2 * num_kv_heads * head_dim * elem_b
        is_alternating = sparse_step > 1 or any(
            k in model_type for k in ("llama4", "mixtral")
        ) or any(any(k in a.lower() for k in ("llama4", "mixtral")) for a in archs)
        arch_name = "mixtral_llama4_gqa" if is_alternating else "qwen3_235b_gqa"
        return AFDModelSpec(
            arch_name=arch_name,
            attn_type="gqa",
            num_layers=num_layers,
            moe_layer_indices=moe_indices,
            hidden_size=hidden_size,
            moe_intermediate_size=moe_inter,
            num_routed_experts=num_experts,
            top_k=top_k,
            has_shared_experts=has_shared,
            shared_intermediate_size=shared_inter,
            router_type=router_type,
            kv_bytes_per_token_per_layer=kv_per_layer,
            recurrent_state_bytes_per_seq=0,
            supports_mtp=supports_mtp,
            default_mtp_accept_len=1.5 if supports_mtp else 1.0,
            hf_architectures=archs,
            dense_intermediate_size=dense_inter,
            routed_scaling_factor=routed_scale,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            moe_layer_stride=sparse_step,
            kv_dtype=kv_dtype,
        )


DEFAULT_MODEL_REGISTRY = AFDModelAdapterRegistry()


def get_model_spec(
    arch_name_or_config: str | Path | Mapping[str, Any],
    *,
    kv_dtype: str = "fp8",
) -> AFDModelSpec:
    """Convenience helper to fetch a preset by name or parse a HuggingFace config."""
    if isinstance(arch_name_or_config, str) and arch_name_or_config in DEFAULT_MODEL_REGISTRY.list_models():
        spec = DEFAULT_MODEL_REGISTRY.get(arch_name_or_config)
        return replace(spec, kv_dtype=kv_dtype) if kv_dtype != spec.kv_dtype else spec
    return DEFAULT_MODEL_REGISTRY.from_hf_config(arch_name_or_config, kv_dtype=kv_dtype)


__all__ = [
    "AFDModelAdapterRegistry",
    "AFDModelSpec",
    "DEEPSEEK_V3_MLA_SPEC",
    "DEFAULT_MODEL_REGISTRY",
    "GLM53_MLA_DSA_SPEC",
    "HYBRID_KDA_MOE_SPEC",
    "MIXTRAL_LLAMA4_GQA_SPEC",
    "QWEN3_235B_GQA_SPEC",
    "VALID_ATTN_TYPES",
    "VALID_ROUTER_TYPES",
    "get_model_spec",
]
