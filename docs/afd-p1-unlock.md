# Non-Invasive FP8 Payload & Speculative Decoding Unlock (`overlay/afd_p1_patches.py`)

This note documents three runtime bottlenecks observed in heterogeneous Attention-FFN Disaggregation (AFD) between ROCm-Accelerator (Attention pool) and CUDA-Accelerator (FP4-Engine FFN pool), and how `overlay/afd_p1_patches.py` unlocks them non-invasively via `sitecustomize.py`.

## 1. Unlocking `fp8_block128_fp32` Payload for NVFP4 FFN Weights

- **Constraint**: Certain AFD plugin versions restrict `payload_format` to `"bf16"` in `GPUFFNConfig` and reject NVFP4 weight formats when `payload_format="fp8_block128_fp32"` is selected.
- **Patch (`AFD_UNLOCK_FP8_NVFP4=1`)**:
  - Whitelists `"fp8_block128_fp32"` alongside `"bf16"` and allows `nvfp4_*` weight formats in `PAYLOAD_ALLOWED_WEIGHT_FORMATS`.
  - Wraps `DeepEPM2NExperts.__call__` to dequantize `(recv_x, recv_scale)` via `dequantize_fp8_rows(...)` into `bfloat16` before dispatching into NVFP4 MoE kernels.
  - Cuts Attention <-> FFN wire activation bytes from `2.0 B/elem` (BF16) to `~1.03 B/elem` (FP8 + block-128 FP32 scales).

## 2. NVFP4 MoE Backend Selection (`flashinfer_cutedsl` vs `flashinfer_cutlass`)

- `flashinfer_cutedsl` natively supports pre-routed local expert tables (`num_experts=num_local_experts+1, local_expert_offset=0, top_k=1`) via `--moe-backend flashinfer_cutedsl`.
- For `flashinfer_cutlass` where `ep_size` / `ep_rank` were hardcoded for a fixed 2-rank group, `AFD_FIX_FI_CUTLASS_EP=1` patches `ep_size=1, ep_rank=0` on pre-sliced local expert buffers.

## 3. Speculative Decoding (MTP) Alignment (`AFD_MTP_FIX=1`)

- When `generation_config.json` enables stochastic sampling (`temperature > 0`, `top_p < 1`), greedy one-hot drafting causes acceptance rate degradation in rejection sampling.
- Setting `AFD_MTP_FIX=1` with `AFD_MTP_DRAFT_METHOD=probabilistic` (and optional `AFD_MTP_REJECTION_METHOD=block` / `AFD_MTP_EAGER_DRAFT_DECODE=1`) aligns draft token generation with target sampling parameters.
