# AFD-AutoKernel Autonomous Optimization Loop (`program.md`)

> Inspired by `RightNow-AI/autokernel`: Amdahl-ranked standalone kernel extraction + 5-Stage Correctness Harness + keep-or-revert single-factor search across both `CUDA-Accelerator` (FFN pool) and `ROCm-Accelerator` (Attention pool).

## 1. Optimization Rules (Hard Constraints)

1. **Amdahl-First Target Selection**: Only optimize kernels accounting for `>= 2%` of total decode step time in `[XMESH_PROF]` 6-bucket profiling (`xmesh_f_unpack_direct`, `xmesh_f_unpack_direct_to_nvfp4`, `xmesh_f_pack_combine_direct`, `xmesh_a_pack_dispatch_fp8`, `xmesh_a_combine_add_residual`).
2. **Five-Stage Correctness Veto**: Every candidate MUST pass all 5 stages in `autokernel/harness_5stage.py`:
   - `1_smoke`: clean compile & shape/dtype match
   - `2_shape_sweep`: all 13 shapes (`U = 1..1536`)
   - `3_numerical_stability`: `near_zero`, `high_dynamic`, `all_dead`, `sparse_outliers`
   - `4_determinism`: 5/5 bitwise-identical replays
   - `5_graph_and_edge_cases`: zero host sync under `CUDAGraph`/`HIPGraph` capture + `empty_peers`, `single_peer_only`, `tail_padded`
3. **Keep / Revert Gate**:
   - Accept candidate ONLY if `all_passed == True` AND geometric-mean CUDAGraph speedup across `U ∈ {128, 256, 512, 1024}` is `>= 1.05x` with zero regression on any individual shape (`speedup >= 0.98x`).
   - Otherwise revert immediately and append negative result with `revisit_when` to the experiment ledger.

## 2. Search Axes (Triton / CUDA / HIP)

- **Fusion**: Fuse FP8 block-128 wire unpack directly into block-16 FP4 activation + scale output (`xmesh_f_unpack_direct_to_nvfp4`) to eliminate intermediate BF16 HBM round-trips and extra quantization kernel launches.
- **Launch Geometry**: Replace sparse `(A, max_pos)` grids (90%+ idle CTAs) with dense `(U_max, H_tiles)` grids and in-kernel peer-offset lookup + tail-row zeroing (eliminating `fill_`/`zero_`/`cumsum`/`copy_` pre-launch bubbles).
- **Micro-architecture Knobs**: Sweep `BLOCK_H ∈ {128, 256, 512, 1024}`, `num_warps ∈ {2, 4, 8}`, `num_stages ∈ {1, 2, 3}`, and ROCm `waves_per_eu ∈ {1, 2, 4}`.
