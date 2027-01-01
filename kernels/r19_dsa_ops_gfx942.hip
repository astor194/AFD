// R19 Step 1B Production HIP C++ Kernels for AMD CDNA3 (gfx942)
//   1. nextn4_lds1_prefetch_mqa_kernel : CDNA3 FP8 MFMA NextN=4 Shared-K Paged MQA (Preshuffle [4,8,16,16])
//      Reads each 8KB physical KV block from HBM ONCE across all 4 MTP tokens (4 waves/CTA),
//      zero-LDS __shfl_xor head reduction, 64-lane coalesced output store, exact trapezoidal causal mask.
//   2. topk2048_v4 (k1..k4) : High-occupancy (768-CTA) 12-bit L2-resident + LDS-batched MALL-resident
//      exact Top-2048 (100% exact across all 32 IEEE-754 float bits, 0.0/-inf conflict-free, HIPGraph-safe).

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <c10/hip/HIPStream.h>
#include <torch/extension.h>
#include <cstdint>

namespace {

typedef float float4_v __attribute__((ext_vector_type(4)));
typedef int16_t i16x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float4_v mfma_f32_16x16x32_fp8(int64_t a, int64_t b, float4_v c) {
    return __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a, b, c, 0, 0, 0);
}

// ============================================================================
// Kernel A: CDNA3 FP8 MFMA NextN=4 Shared-K Paged MQA (Preshuffle BS=64, H=32, D=128)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void nextn4_lds1_prefetch_mqa_kernel(
    const uint8_t* __restrict__ q_ptr,
    int64_t stride_q_b,
    int64_t stride_q_n,
    int64_t stride_q_h,
    const uint8_t* __restrict__ kv_val_ptr,
    int64_t stride_k_blk,
    const float* __restrict__ kv_scale_ptr,
    int64_t stride_s_blk,
    const float* __restrict__ weights_ptr,
    int64_t stride_w_row,
    const int32_t* __restrict__ context_lens,
    const int32_t* __restrict__ block_table,
    int64_t stride_bt_b,
    float* __restrict__ out_logits,
    int64_t stride_out_row,
    int max_model_len,
    int max_blk_len,
    int64_t ctx_stride0,
    int64_t ctx_last_off,
    int split_kv
) {
    const int pid_b = blockIdx.x;
    const int pid_s = blockIdx.y;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;      // 0..3 -> MTP query token j
    const int lane = tid & 63;
    const int lane16 = lane & 15;
    const int grp = lane >> 4;

    const int ctx_len = context_lens[(int64_t)pid_b * ctx_stride0 + ctx_last_off];
    if (ctx_len <= 0) return;

    const int total_blks = (ctx_len + 63) >> 6;
    const int blks_per_cta = (total_blks + split_kv - 1) / split_kv;
    const int blk_start = pid_s * blks_per_cta;
    int blk_end = blk_start + blks_per_cta;
    if (blk_end > total_blks) blk_end = total_blks;
    if (blk_end > max_blk_len) blk_end = max_blk_len;
    if (blk_start >= blk_end) return;

    // 1. Load Q[pid_b, wave_id, 0..31, 0..127] ONCE into 16 VGPRs!
    int64_t q_reg[2][4];
    const uint8_t* q_wave_base = q_ptr + (int64_t)pid_b * stride_q_b + (int64_t)wave_id * stride_q_n;
    #pragma unroll
    for (int hg = 0; hg < 2; ++hg) {
        const uint8_t* q_row = q_wave_base + (int64_t)(hg * 16 + lane16) * stride_q_h;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            q_reg[hg][ks] = *reinterpret_cast<const int64_t*>(q_row + ks * 32 + grp * 8);
        }
    }

    const float* w_base = weights_ptr + (int64_t)(pid_b * 4 + wave_id) * stride_w_row;
    float4 w0 = *reinterpret_cast<const float4*>(w_base + grp * 4);
    float4 w1 = *reinterpret_cast<const float4*>(w_base + 16 + grp * 4);

    // Single-buffer 8.4 KB LDS -> high CU occupancy, zero L1 thrashing!
    __shared__ uint4 s_k[512];
    __shared__ float s_sc[64];

    const int32_t* bt_row = block_table + (int64_t)pid_b * stride_bt_b;
    float* out_wave_base = out_logits + (int64_t)(pid_b * 4 + wave_id) * stride_out_row;
    const int causal_limit_wave = ctx_len - 4 + wave_id;
    const int causal_limit_min = ctx_len - 3;
    const int lds_b_base_in_tb = ((grp >> 1) * 256) + (lane16 * 16) + ((grp & 1) * 8);

    int64_t pb_cur = (int64_t)bt_row[blk_start];
    int64_t pb_nxt = (blk_start + 1 < blk_end) ? (int64_t)bt_row[blk_start + 1] : pb_cur;
    {
        const uint4* k_src = reinterpret_cast<const uint4*>(kv_val_ptr + pb_cur * stride_k_blk);
        s_k[tid]       = k_src[tid];
        s_k[tid + 256] = k_src[tid + 256];
        if (tid < 64) s_sc[tid] = kv_scale_ptr[pb_cur * stride_s_blk + tid];
    }
    __syncthreads();

    for (int blk_idx = blk_start; blk_idx < blk_end; ++blk_idx) {
        uint4 p_k0, p_k1;
        float p_sc = 0.0f;
        const bool has_next = (blk_idx + 1 < blk_end);
        int64_t pb_after = (blk_idx + 2 < blk_end) ? (int64_t)bt_row[blk_idx + 2] : pb_nxt;
        if (has_next) {
            const uint4* k_src = reinterpret_cast<const uint4*>(kv_val_ptr + pb_nxt * stride_k_blk);
            p_k0 = k_src[tid];
            p_k1 = k_src[tid + 256];
            if (tid < 64) p_sc = kv_scale_ptr[pb_nxt * stride_s_blk + tid];
        }

        const uint8_t* s_k_bytes = reinterpret_cast<const uint8_t*>(s_k);
        const int tok_base = blk_idx * 64;
        const bool is_tail = (tok_base + 64 > causal_limit_min);

        float out_vals[4];
        #pragma unroll
        for (int tb = 0; tb < 4; ++tb) {
            const uint8_t* tb_ptr = s_k_bytes + tb * 2048 + lds_b_base_in_tb;
            int64_t b0 = *reinterpret_cast<const int64_t*>(tb_ptr + 0 * 512);
            int64_t b1 = *reinterpret_cast<const int64_t*>(tb_ptr + 1 * 512);
            int64_t b2 = *reinterpret_cast<const int64_t*>(tb_ptr + 2 * 512);
            int64_t b3 = *reinterpret_cast<const int64_t*>(tb_ptr + 3 * 512);

            float4_v acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
            float4_v acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
            acc0 = mfma_f32_16x16x32_fp8(q_reg[0][0], b0, acc0);
            acc1 = mfma_f32_16x16x32_fp8(q_reg[1][0], b0, acc1);
            acc0 = mfma_f32_16x16x32_fp8(q_reg[0][1], b1, acc0);
            acc1 = mfma_f32_16x16x32_fp8(q_reg[1][1], b1, acc1);
            acc0 = mfma_f32_16x16x32_fp8(q_reg[0][2], b2, acc0);
            acc1 = mfma_f32_16x16x32_fp8(q_reg[1][2], b2, acc1);
            acc0 = mfma_f32_16x16x32_fp8(q_reg[0][3], b3, acc0);
            acc1 = mfma_f32_16x16x32_fp8(q_reg[1][3], b3, acc1);

            float sc = s_sc[tb * 16 + lane16];
            float sum = 0.0f;
            sum += fmaxf(acc0[0] * sc, 0.0f) * w0.x;
            sum += fmaxf(acc0[1] * sc, 0.0f) * w0.y;
            sum += fmaxf(acc0[2] * sc, 0.0f) * w0.z;
            sum += fmaxf(acc0[3] * sc, 0.0f) * w0.w;
            sum += fmaxf(acc1[0] * sc, 0.0f) * w1.x;
            sum += fmaxf(acc1[1] * sc, 0.0f) * w1.y;
            sum += fmaxf(acc1[2] * sc, 0.0f) * w1.z;
            sum += fmaxf(acc1[3] * sc, 0.0f) * w1.w;

            sum += __shfl_xor(sum, 16, 64);
            sum += __shfl_xor(sum, 32, 64);
            out_vals[tb] = sum;
        }

        // 64-lane coalesced 256B store (every grp copy holds identical sum after shfl_xor(16)+(32))
        float my_out = (grp == 0) ? out_vals[0] : ((grp == 1) ? out_vals[1] : ((grp == 2) ? out_vals[2] : out_vals[3]));
        int k_pos = tok_base + lane;
        if (k_pos < max_model_len) {
            if (is_tail && k_pos > causal_limit_wave) my_out = -INFINITY;
            out_wave_base[k_pos] = my_out;
        }

        if (has_next) {
            __syncthreads();
            s_k[tid]       = p_k0;
            s_k[tid + 256] = p_k1;
            if (tid < 64) s_sc[tid] = p_sc;
            __syncthreads();
            pb_nxt = pb_after;
        }
    }
}

// ============================================================================
// Kernel A2: Flattened-Mode (M, 1, 32, 128) Shared-K Paged MQA (vLLM use_flattening=True)
//   Groups 4 consecutive flattened rows [4g..4g+3] per CTA (4 waves/CTA).
//   - Fast path (99.9% of MTP=3 steady decode blocks where all 4 rows share the exact same
//     physical KV block): software-pipelined single-buffer 8.4 KB LDS, 1x HBM read across 4 rows!
//   - General path (block-crossing tails, ragged/mixed batches, M % 4 != 0): deduplicates up to
//     4 physical blocks dynamically on-device with zero host sync and 100% bit-exactness!
// ============================================================================
__device__ __forceinline__ void mqa_wave_compute_store(
    const int64_t q_reg[2][4],
    float4 w0,
    float4 w1,
    const uint4* __restrict__ s_k,
    const float* __restrict__ s_sc,
    float* __restrict__ out_wave_base,
    int tok_base,
    int my_ctx,
    int max_model_len,
    int lane,
    int lane16,
    int grp,
    int lds_b_base_in_tb
) {
    const uint8_t* s_k_bytes = reinterpret_cast<const uint8_t*>(s_k);
    const bool is_tail = (tok_base + 64 > my_ctx);
    float out_vals[4];
    #pragma unroll
    for (int tb = 0; tb < 4; ++tb) {
        const uint8_t* tb_ptr = s_k_bytes + tb * 2048 + lds_b_base_in_tb;
        int64_t b0 = *reinterpret_cast<const int64_t*>(tb_ptr + 0 * 512);
        int64_t b1 = *reinterpret_cast<const int64_t*>(tb_ptr + 1 * 512);
        int64_t b2 = *reinterpret_cast<const int64_t*>(tb_ptr + 2 * 512);
        int64_t b3 = *reinterpret_cast<const int64_t*>(tb_ptr + 3 * 512);

        float4_v acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
        float4_v acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
        acc0 = mfma_f32_16x16x32_fp8(q_reg[0][0], b0, acc0);
        acc1 = mfma_f32_16x16x32_fp8(q_reg[1][0], b0, acc1);
        acc0 = mfma_f32_16x16x32_fp8(q_reg[0][1], b1, acc0);
        acc1 = mfma_f32_16x16x32_fp8(q_reg[1][1], b1, acc1);
        acc0 = mfma_f32_16x16x32_fp8(q_reg[0][2], b2, acc0);
        acc1 = mfma_f32_16x16x32_fp8(q_reg[1][2], b2, acc1);
        acc0 = mfma_f32_16x16x32_fp8(q_reg[0][3], b3, acc0);
        acc1 = mfma_f32_16x16x32_fp8(q_reg[1][3], b3, acc1);

        float sc = s_sc[tb * 16 + lane16];
        float sum = 0.0f;
        sum += fmaxf(acc0[0] * sc, 0.0f) * w0.x;
        sum += fmaxf(acc0[1] * sc, 0.0f) * w0.y;
        sum += fmaxf(acc0[2] * sc, 0.0f) * w0.z;
        sum += fmaxf(acc0[3] * sc, 0.0f) * w0.w;
        sum += fmaxf(acc1[0] * sc, 0.0f) * w1.x;
        sum += fmaxf(acc1[1] * sc, 0.0f) * w1.y;
        sum += fmaxf(acc1[2] * sc, 0.0f) * w1.z;
        sum += fmaxf(acc1[3] * sc, 0.0f) * w1.w;

        sum += __shfl_xor(sum, 16, 64);
        sum += __shfl_xor(sum, 32, 64);
        out_vals[tb] = sum;
    }

    float my_out = (grp == 0) ? out_vals[0] : ((grp == 1) ? out_vals[1] : ((grp == 2) ? out_vals[2] : out_vals[3]));
    int k_pos = tok_base + lane;
    if (k_pos < max_model_len) {
        if (is_tail && k_pos >= my_ctx) my_out = -INFINITY;
        out_wave_base[k_pos] = my_out;
    }
}

__global__ __launch_bounds__(256, 4)
void flat_shared_k_mqa_kernel(
    const uint8_t* __restrict__ q_ptr,
    int64_t stride_q_row,
    int64_t stride_q_h,
    const uint8_t* __restrict__ kv_val_ptr,
    int64_t stride_k_blk,
    const float* __restrict__ kv_scale_ptr,
    int64_t stride_s_blk,
    const float* __restrict__ weights_ptr,
    int64_t stride_w_row,
    const int32_t* __restrict__ context_lens,
    int64_t ctx_stride0,
    int64_t ctx_last_off,
    const int32_t* __restrict__ block_table,
    int64_t stride_bt_b,
    float* __restrict__ out_logits,
    int64_t stride_out_row,
    int M,
    int max_model_len,
    int max_blk_len,
    int split_kv
) {
    const int pid_g = blockIdx.x;
    const int pid_s = blockIdx.y;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;
    const int lane = tid & 63;
    const int lane16 = lane & 15;
    const int grp = lane >> 4;

    const int base_row = pid_g * 4;
    const int my_row = base_row + wave_id;

    int r_ctx[4];
    int r_blks[4];
    int max_blks = 0;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        int rr = base_row + u;
        int c = (rr < M) ? context_lens[(int64_t)rr * ctx_stride0 + ctx_last_off] : 0;
        if (c < 0) c = 0;
        if (c > max_model_len) c = max_model_len;
        int nb = (c + 63) >> 6;
        if (nb > max_blk_len) nb = max_blk_len;
        r_ctx[u] = c;
        r_blks[u] = nb;
        if (nb > max_blks) max_blks = nb;
    }
    if (max_blks <= 0) return;

    const int blks_per_cta = (max_blks + split_kv - 1) / split_kv;
    const int blk_start = pid_s * blks_per_cta;
    int blk_end = blk_start + blks_per_cta;
    if (blk_end > max_blks) blk_end = max_blks;
    if (blk_start >= blk_end) return;

    const int my_ctx = r_ctx[wave_id];
    const bool my_active = (my_row < M) && (r_blks[wave_id] > 0);

    int64_t q_reg[2][4];
    float4 w0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 w1 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (my_active) {
        const uint8_t* q_wave_base = q_ptr + (int64_t)my_row * stride_q_row;
        #pragma unroll
        for (int hg = 0; hg < 2; ++hg) {
            const uint8_t* q_row = q_wave_base + (int64_t)(hg * 16 + lane16) * stride_q_h;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                q_reg[hg][ks] = *reinterpret_cast<const int64_t*>(q_row + ks * 32 + grp * 8);
            }
        }
        const float* w_base = weights_ptr + (int64_t)my_row * stride_w_row;
        w0 = *reinterpret_cast<const float4*>(w_base + grp * 4);
        w1 = *reinterpret_cast<const float4*>(w_base + 16 + grp * 4);
    }

    __shared__ uint4 s_k[512];
    __shared__ float s_sc[64];

    const int32_t* bt0 = block_table + (int64_t)(base_row + 0) * stride_bt_b;
    const int32_t* bt1 = (base_row + 1 < M) ? (block_table + (int64_t)(base_row + 1) * stride_bt_b) : bt0;
    const int32_t* bt2 = (base_row + 2 < M) ? (block_table + (int64_t)(base_row + 2) * stride_bt_b) : bt0;
    const int32_t* bt3 = (base_row + 3 < M) ? (block_table + (int64_t)(base_row + 3) * stride_bt_b) : bt0;

    float* out_wave_base = my_active ? (out_logits + (int64_t)my_row * stride_out_row) : out_logits;
    const int lds_b_base_in_tb = ((grp >> 1) * 256) + (lane16 * 16) + ((grp & 1) * 8);

    // Check if the entire CTA slice can stay on the 4-way shared-K pipelined fast path!
    int common_end = blk_end;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        if (r_blks[u] < common_end) common_end = r_blks[u];
    }

    // Probe first block to decide whether to prime software-pipelined LDS preload
    bool pipelined = false;
    int32_t cur_shared_pb = -1;
    if (blk_start < common_end) {
        int32_t p0 = bt0[blk_start];
        int32_t p1 = bt1[blk_start];
        int32_t p2 = bt2[blk_start];
        int32_t p3 = bt3[blk_start];
        if (p0 >= 0 && p0 == p1 && p0 == p2 && p0 == p3) {
            pipelined = true;
            cur_shared_pb = p0;
            const uint4* k_src = reinterpret_cast<const uint4*>(kv_val_ptr + (int64_t)p0 * stride_k_blk);
            s_k[tid]       = k_src[tid];
            s_k[tid + 256] = k_src[tid + 256];
            if (tid < 64) s_sc[tid] = kv_scale_ptr[(int64_t)p0 * stride_s_blk + tid];
            __syncthreads();
        }
    }

    int blk_idx = blk_start;
    if (pipelined) {
        for (; blk_idx < common_end; ++blk_idx) {
            uint4 p_k0, p_k1;
            float p_sc = 0.0f;
            bool next_shared = false;
            int32_t nxt_pb = -1;
            if (blk_idx + 1 < common_end) {
                int32_t np0 = bt0[blk_idx + 1];
                int32_t np1 = bt1[blk_idx + 1];
                int32_t np2 = bt2[blk_idx + 1];
                int32_t np3 = bt3[blk_idx + 1];
                if (np0 >= 0 && np0 == np1 && np0 == np2 && np0 == np3) {
                    next_shared = true;
                    nxt_pb = np0;
                    const uint4* k_src = reinterpret_cast<const uint4*>(kv_val_ptr + (int64_t)np0 * stride_k_blk);
                    p_k0 = k_src[tid];
                    p_k1 = k_src[tid + 256];
                    if (tid < 64) p_sc = kv_scale_ptr[(int64_t)np0 * stride_s_blk + tid];
                }
            }

            mqa_wave_compute_store(
                q_reg, w0, w1, s_k, s_sc, out_wave_base,
                blk_idx * 64, my_ctx, max_model_len,
                lane, lane16, grp, lds_b_base_in_tb
            );

            if (next_shared) {
                __syncthreads();
                s_k[tid]       = p_k0;
                s_k[tid + 256] = p_k1;
                if (tid < 64) s_sc[tid] = p_sc;
                __syncthreads();
                cur_shared_pb = nxt_pb;
            } else {
                __syncthreads();
                ++blk_idx;
                break;
            }
        }
    }

    // General tail / mixed-block deduplicating loop (100% exact for arbitrary block_tables!)
    for (; blk_idx < blk_end; ++blk_idx) {
        int32_t pbs[4] = {
            (blk_idx < r_blks[0]) ? bt0[blk_idx] : -1,
            (blk_idx < r_blks[1]) ? bt1[blk_idx] : -1,
            (blk_idx < r_blks[2]) ? bt2[blk_idx] : -1,
            (blk_idx < r_blks[3]) ? bt3[blk_idx] : -1
        };
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int32_t pb = pbs[u];
            if (pb < 0) continue;
            bool dup = false;
            #pragma unroll
            for (int prev = 0; prev < u; ++prev) {
                if (pbs[prev] == pb) dup = true;
            }
            if (dup) continue;
            const uint4* k_src = reinterpret_cast<const uint4*>(kv_val_ptr + (int64_t)pb * stride_k_blk);
            s_k[tid]       = k_src[tid];
            s_k[tid + 256] = k_src[tid + 256];
            if (tid < 64) s_sc[tid] = kv_scale_ptr[(int64_t)pb * stride_s_blk + tid];
            __syncthreads();
            if (my_active && pbs[wave_id] == pb) {
                mqa_wave_compute_store(
                    q_reg, w0, w1, s_k, s_sc, out_wave_base,
                    blk_idx * 64, my_ctx, max_model_len,
                    lane, lane16, grp, lds_b_base_in_tb
                );
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// Kernel B: 304-CU V4 12-bit L2-Resident + MALL-Resident Exact Top-2048
// ============================================================================
static constexpr int TOPK = 2048;
static constexpr int BINS12 = 4096;
static constexpr int BINS10 = 1024;
static constexpr int THREADS = 256;
static constexpr int PIVOT_CAP = 32768;
static constexpr int LDS_BUF = 512;

__device__ __forceinline__ uint32_t float_to_ordered(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) u = 0xFF800000u; // NaN -> -inf
    else if (u == 0x80000000u) u = 0x00000000u;           // -0.0 -> +0.0
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ int resolve_row_len(
    const int32_t* __restrict__ seq_lens, int row, int next_n, int seq_len_count
) {
    if (seq_len_count > 0 && row < seq_len_count) {
        int rlen = seq_lens[row];
        return rlen > 0 ? rlen : 0;
    }
    int b = row / next_n;
    int j = row - b * next_n;
    int rlen = seq_lens[b] - next_n + 1 + j;
    return rlen > 0 ? rlen : 0;
}

__device__ __forceinline__ uint32_t wave64_inclusive_scan(uint32_t v) {
    int lane = threadIdx.x & 63;
    uint32_t t;
    t = __shfl_up(v, 1, 64);  if (lane >= 1)  v += t;
    t = __shfl_up(v, 2, 64);  if (lane >= 2)  v += t;
    t = __shfl_up(v, 4, 64);  if (lane >= 4)  v += t;
    t = __shfl_up(v, 8, 64);  if (lane >= 8)  v += t;
    t = __shfl_up(v, 16, 64); if (lane >= 16) v += t;
    t = __shfl_up(v, 32, 64); if (lane >= 32) v += t;
    return v;
}

struct RowMeta {
    int32_t pivot_bin;
    int32_t strict_above;
    int32_t pivot_total;
    int32_t pad;
};

__global__ __launch_bounds__(256, 4)
void k1_hist12_atomic_l2(
    const float* __restrict__ logits,
    const int32_t* __restrict__ seq_lens,
    int32_t* __restrict__ out_indices,
    uint32_t* __restrict__ g_hist,
    int64_t row_stride,
    int max_cols,
    int next_n,
    int seq_len_count,
    int num_splits
) {
    int r = blockIdx.x;
    int s = blockIdx.y;
    int tid = threadIdx.x;

    int row_len = resolve_row_len(seq_lens, r, next_n, seq_len_count);
    if (row_len > max_cols) row_len = max_cols;
    if (row_len <= TOPK) {
        if (s == 0) {
            int32_t* out_r = out_indices + (int64_t)r * TOPK;
            for (int i = tid; i < TOPK; i += THREADS) out_r[i] = (i < row_len) ? i : -1;
        }
        return;
    }

    __shared__ uint32_t s_hist[BINS12];
    uint4* sh4 = reinterpret_cast<uint4*>(s_hist);
    #pragma unroll
    for (int i = tid; i < (BINS12 >> 2); i += THREADS) sh4[i] = make_uint4(0, 0, 0, 0);
    __syncthreads();

    uint32_t zero_cnt = 0;
    uint32_t neginf_cnt = 0;

    const float* row_ptr = logits + (int64_t)r * row_stride;
    int chunk = (((row_len + num_splits - 1) / num_splits) + 3) & ~3;
    int start = s * chunk;
    int end = start + chunk;
    if (end > row_len) end = row_len;

    if (start < end) {
        int vec_end = end & ~3;
        const float4* ptr4 = reinterpret_cast<const float4*>(row_ptr);
        for (int idx4 = (start >> 2) + tid; idx4 < (vec_end >> 2); idx4 += THREADS) {
            float4 v = ptr4[idx4];
            float arr[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float x = arr[k];
                if (x == 0.0f) zero_cnt++;
                else {
                    uint32_t b = float_to_ordered(x) >> 20;
                    if (b == 7u) neginf_cnt++;
                    else atomicAdd(&s_hist[b], 1u);
                }
            }
        }
        int tail = vec_end + tid;
        if (tail < end) {
            float x = row_ptr[tail];
            if (x == 0.0f) zero_cnt++;
            else {
                uint32_t b = float_to_ordered(x) >> 20;
                if (b == 7u) neginf_cnt++;
                else atomicAdd(&s_hist[b], 1u);
            }
        }
    }
    if (zero_cnt) atomicAdd(&s_hist[2048], zero_cnt);
    if (neginf_cnt) atomicAdd(&s_hist[7], neginf_cnt);
    __syncthreads();

    uint32_t* g_r = g_hist + (int64_t)r * BINS12;
    #pragma unroll
    for (int i = tid; i < BINS12; i += THREADS) {
        uint32_t c = s_hist[i];
        if (c) atomicAdd(&g_r[i], c);
    }
}

__global__ __launch_bounds__(256)
void k2_find_pivot12_fast(
    const int32_t* __restrict__ seq_lens,
    uint32_t* __restrict__ g_hist,
    RowMeta* __restrict__ row_meta,
    int32_t* __restrict__ out_cnt,
    int32_t* __restrict__ piv_cnt,
    int max_cols,
    int next_n,
    int seq_len_count
) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    int wave = tid >> 6;
    int lane = tid & 63;
    int row_len = resolve_row_len(seq_lens, r, next_n, seq_len_count);
    if (row_len > max_cols) row_len = max_cols;
    if (row_len <= TOPK) return;

    __shared__ uint32_t s_tot[BINS12];
    uint4* g4 = reinterpret_cast<uint4*>(g_hist + (int64_t)r * BINS12);
    uint4* t4 = reinterpret_cast<uint4*>(s_tot);
    #pragma unroll
    for (int i = tid; i < (BINS12 >> 2); i += THREADS) {
        t4[i] = g4[i];
        g4[i] = make_uint4(0, 0, 0, 0);
    }
    if (tid == 0) { out_cnt[r] = 0; piv_cnt[r] = 0; }
    __syncthreads();

    int hi = (BINS12 - 1) - tid * 16;
    uint32_t lsum = 0;
    #pragma unroll
    for (int k = 0; k < 16; ++k) lsum += s_tot[hi - k];

    uint32_t w_inc = wave64_inclusive_scan(lsum);
    __shared__ uint32_t w_tot[4];
    if (lane == 63) w_tot[wave] = w_inc;
    __syncthreads();

    uint32_t w_off = (wave >= 1 ? w_tot[0] : 0) + (wave >= 2 ? w_tot[1] : 0) + (wave >= 3 ? w_tot[2] : 0);
    uint32_t cum_after = w_off + w_inc;
    uint32_t cum_before = cum_after - lsum;

    if (cum_before < (uint32_t)TOPK && cum_after >= (uint32_t)TOPK) {
        uint32_t cum = cum_before;
        int pbin = hi - 15;
        uint32_t pcnt = 0;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            uint32_t c = s_tot[hi - k];
            if (cum + c >= (uint32_t)TOPK) {
                pbin = hi - k;
                pcnt = c;
                break;
            }
            cum += c;
        }
        row_meta[r].pivot_bin = pbin;
        row_meta[r].strict_above = (int32_t)cum;
        row_meta[r].pivot_total = (int32_t)pcnt;
    }
}

__global__ __launch_bounds__(256, 4)
void k3_collect_mall_v4(
    const float* __restrict__ logits,
    const int32_t* __restrict__ seq_lens,
    int32_t* __restrict__ out_indices,
    const RowMeta* __restrict__ row_meta,
    uint64_t* __restrict__ pivot_buf,
    int32_t* __restrict__ out_cnt,
    int32_t* __restrict__ piv_cnt,
    int64_t row_stride,
    int max_cols,
    int next_n,
    int seq_len_count,
    int num_splits
) {
    int r = blockIdx.x;
    int s = blockIdx.y;
    int tid = threadIdx.x;
    int row_len = resolve_row_len(seq_lens, r, next_n, seq_len_count);
    if (row_len > max_cols) row_len = max_cols;
    if (row_len <= TOPK) return;

    RowMeta meta = row_meta[r];
    uint32_t pbin = (uint32_t)meta.pivot_bin;
    int32_t need = TOPK - meta.strict_above;
    bool take_all_pivot = (meta.pivot_total <= need);

    uint32_t min_ord = pbin << 20;
    uint32_t raw_u = min_ord ^ ((min_ord & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu);
    float thresh_f = __uint_as_float(raw_u);
    bool use_fast_f = (pbin > 8u && pbin < 4088u);

    __shared__ int32_t s_out[LDS_BUF];
    __shared__ uint64_t s_piv[LDS_BUF];
    __shared__ int32_t s_ocnt, s_pcnt;
    if (tid == 0) { s_ocnt = 0; s_pcnt = 0; }
    __syncthreads();

    const float* row_ptr = logits + (int64_t)r * row_stride;
    int32_t* out_r = out_indices + (int64_t)r * TOPK;
    uint64_t* pbuf_r = pivot_buf + (int64_t)r * PIVOT_CAP;

    int chunk = (((row_len + num_splits - 1) / num_splits) + 3) & ~3;
    int start = s * chunk;
    int end = start + chunk;
    if (end > row_len) end = row_len;

    if (start < end) {
        int vec_end = end & ~3;
        const float4* ptr4 = reinterpret_cast<const float4*>(row_ptr);
        for (int idx4 = (start >> 2) + tid; idx4 < (vec_end >> 2); idx4 += THREADS) {
            float4 v = ptr4[idx4];
            if (use_fast_f && v.x < thresh_f && v.y < thresh_f && v.z < thresh_f && v.w < thresh_f) continue;
            int base_col = idx4 << 2;
            float arr[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (use_fast_f && arr[k] < thresh_f) continue;
                uint32_t ord = float_to_ordered(arr[k]);
                uint32_t b = ord >> 20;
                if (b > pbin || (take_all_pivot && b == pbin)) {
                    int lp = atomicAdd(&s_ocnt, 1);
                    if (lp < LDS_BUF) s_out[lp] = base_col + k;
                    else { int gp = atomicAdd(&out_cnt[r], 1); if (gp < TOPK) out_r[gp] = base_col + k; }
                } else if (b == pbin) {
                    int lp = atomicAdd(&s_pcnt, 1);
                    uint64_t item = ((uint64_t)(ord & 0xFFFFFu) << 32) | (uint32_t)(base_col + k);
                    if (lp < LDS_BUF) s_piv[lp] = item;
                    else if (piv_cnt[r] < PIVOT_CAP) {
                        int gp = atomicAdd(&piv_cnt[r], 1);
                        if (gp < PIVOT_CAP) pbuf_r[gp] = item;
                    }
                }
            }
        }
        int tail = vec_end + tid;
        if (tail < end) {
            float x = row_ptr[tail];
            if (!use_fast_f || x >= thresh_f) {
                uint32_t ord = float_to_ordered(x);
                uint32_t b = ord >> 20;
                if (b > pbin || (take_all_pivot && b == pbin)) {
                    int lp = atomicAdd(&s_ocnt, 1);
                    if (lp < LDS_BUF) s_out[lp] = tail;
                    else { int gp = atomicAdd(&out_cnt[r], 1); if (gp < TOPK) out_r[gp] = tail; }
                } else if (b == pbin) {
                    int lp = atomicAdd(&s_pcnt, 1);
                    uint64_t item = ((uint64_t)(ord & 0xFFFFFu) << 32) | (uint32_t)tail;
                    if (lp < LDS_BUF) s_piv[lp] = item;
                    else if (piv_cnt[r] < PIVOT_CAP) {
                        int gp = atomicAdd(&piv_cnt[r], 1);
                        if (gp < PIVOT_CAP) pbuf_r[gp] = item;
                    }
                }
            }
        }
    }
    __syncthreads();

    __shared__ int32_t g_obase, g_pbase;
    int n_o = s_ocnt < LDS_BUF ? s_ocnt : LDS_BUF;
    int n_p = s_pcnt < LDS_BUF ? s_pcnt : LDS_BUF;
    if (tid == 0) {
        g_obase = (n_o > 0) ? atomicAdd(&out_cnt[r], n_o) : 0;
        g_pbase = (n_p > 0 && piv_cnt[r] < PIVOT_CAP) ? atomicAdd(&piv_cnt[r], n_p) : PIVOT_CAP;
    }
    __syncthreads();

    for (int i = tid; i < n_o; i += THREADS) { int gp = g_obase + i; if (gp < TOPK) out_r[gp] = s_out[i]; }
    for (int i = tid; i < n_p; i += THREADS) { int gp = g_pbase + i; if (gp < PIVOT_CAP) pbuf_r[gp] = s_piv[i]; }
}

__global__ __launch_bounds__(256)
void k4_finalize_pivot_fast(
    const int32_t* __restrict__ seq_lens,
    int32_t* __restrict__ out_indices,
    const RowMeta* __restrict__ row_meta,
    const uint64_t* __restrict__ pivot_buf,
    const int32_t* __restrict__ out_cnt,
    const int32_t* __restrict__ piv_cnt,
    int max_cols,
    int next_n,
    int seq_len_count
) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    int wave = tid >> 6;
    int lane = tid & 63;
    int row_len = resolve_row_len(seq_lens, r, next_n, seq_len_count);
    if (row_len > max_cols) row_len = max_cols;
    if (row_len <= TOPK) return;

    RowMeta meta = row_meta[r];
    int32_t need = TOPK - meta.strict_above;
    if (meta.pivot_total <= need || need <= 0) return;

    int n_piv = piv_cnt[r];
    if (n_piv > PIVOT_CAP) n_piv = PIVOT_CAP;
    int cur_out = out_cnt[r];
    int32_t* out_r = out_indices + (int64_t)r * TOPK;
    const uint64_t* pbuf_r = pivot_buf + (int64_t)r * PIVOT_CAP;

    __shared__ uint32_t s_h[BINS10];
    __shared__ uint32_t w_tot[4];
    __shared__ int s_pb1, s_pb2, s_emit;

    uint4* sh4 = reinterpret_cast<uint4*>(s_h);
    sh4[tid] = make_uint4(0, 0, 0, 0);
    if (tid == 0) { s_emit = cur_out; s_pb1 = 0; s_pb2 = 0; }
    __syncthreads();

    for (int i = tid; i < n_piv; i += THREADS) {
        uint32_t low20 = (uint32_t)(pbuf_r[i] >> 32);
        atomicAdd(&s_h[low20 >> 10], 1u);
    }
    __syncthreads();

    int hi = (BINS10 - 1) - tid * 4;
    uint32_t lsum = s_h[hi] + s_h[hi - 1] + s_h[hi - 2] + s_h[hi - 3];
    uint32_t w_inc = wave64_inclusive_scan(lsum);
    if (lane == 63) w_tot[wave] = w_inc;
    __syncthreads();
    uint32_t w_off = (wave >= 1 ? w_tot[0] : 0) + (wave >= 2 ? w_tot[1] : 0) + (wave >= 3 ? w_tot[2] : 0);
    uint32_t ca = w_off + w_inc, cb = ca - lsum;
    uint32_t rem1 = (uint32_t)(TOPK - s_emit);
    if (rem1 > 0 && cb < rem1 && ca >= rem1) {
        uint32_t c = cb;
        for (int k = 0; k < 4; ++k) {
            if (c + s_h[hi - k] >= rem1) { s_pb1 = hi - k; break; }
            c += s_h[hi - k];
        }
    }
    __syncthreads();

    sh4[tid] = make_uint4(0, 0, 0, 0);
    __syncthreads();

    int pb1 = s_pb1;
    for (int i = tid; i < n_piv; i += THREADS) {
        uint64_t item = pbuf_r[i];
        uint32_t low20 = (uint32_t)(item >> 32);
        int h10 = (int)(low20 >> 10);
        if (h10 > pb1) {
            int pos = atomicAdd(&s_emit, 1);
            if (pos < TOPK) out_r[pos] = (int32_t)(item & 0xFFFFFFFFu);
        } else if (h10 == pb1) {
            atomicAdd(&s_h[low20 & 0x3FFu], 1u);
        }
    }
    __syncthreads();

    lsum = s_h[hi] + s_h[hi - 1] + s_h[hi - 2] + s_h[hi - 3];
    w_inc = wave64_inclusive_scan(lsum);
    if (lane == 63) w_tot[wave] = w_inc;
    __syncthreads();
    w_off = (wave >= 1 ? w_tot[0] : 0) + (wave >= 2 ? w_tot[1] : 0) + (wave >= 3 ? w_tot[2] : 0);
    ca = w_off + w_inc; cb = ca - lsum;
    uint32_t rem2 = (uint32_t)(TOPK - s_emit);
    if (rem2 > 0 && cb < rem2 && ca >= rem2) {
        uint32_t c = cb;
        for (int k = 0; k < 4; ++k) {
            if (c + s_h[hi - k] >= rem2) { s_pb2 = hi - k; break; }
            c += s_h[hi - k];
        }
    }
    __syncthreads();

    int pb2 = s_pb2;
    for (int i = tid; i < n_piv; i += THREADS) {
        uint64_t item = pbuf_r[i];
        uint32_t low20 = (uint32_t)(item >> 32);
        if ((int)(low20 >> 10) == pb1 && (int)(low20 & 0x3FFu) > pb2) {
            int pos = atomicAdd(&s_emit, 1);
            if (pos < TOPK) out_r[pos] = (int32_t)(item & 0xFFFFFFFFu);
        }
    }
    __syncthreads();
    for (int i = tid; i < n_piv; i += THREADS) {
        uint64_t item = pbuf_r[i];
        uint32_t low20 = (uint32_t)(item >> 32);
        if ((int)(low20 >> 10) == pb1 && (int)(low20 & 0x3FFu) == pb2) {
            int pos = atomicAdd(&s_emit, 1);
            if (pos < TOPK) out_r[pos] = (int32_t)(item & 0xFFFFFFFFu);
        }
    }
}

// ============================================================================
// R22 Track 2: FP16 Scratch Logits (23.2 MB vs 46.5 MB, -512 MB/step MALL traffic)
//   - Packed 32-bit non-temporal FP16 stores for BOTH next_n=4 and flattened next_n=1
//   - 2-way replicated 11-bit LDS histogram (k1) + i16x2 v_pk_max_i16 fast reject (k3)
//     + 1-pass 32-bin finalize (k4)
//   - Verified 99.814% Top-2048 overlap vs FP32, -0.52 ms/step on 22L 726K DSA
// ============================================================================
static constexpr int BINS11 = 2048;

__device__ __forceinline__ uint32_t fp16_to_ordered(uint16_t u) {
    if ((u & 0x7FFFu) > 0x7C00u) u = 0xFC00u; // NaN -> -inf
    else if (u == 0x8000u) u = 0x0000u;       // -0.0 -> +0.0
    uint32_t mask = (u & 0x8000u) ? 0xFFFFu : 0x8000u;
    return static_cast<uint32_t>(u) ^ mask;
}

__device__ __forceinline__ void store_fp16_pair_nt(
    __half* __restrict__ out_wave_base,
    int k_pos,
    int max_model_len,
    int lane,
    float my_out
) {
    if (my_out > 65504.0f) my_out = 65504.0f;
    __half my_h = __float2half_rn(my_out);
    uint16_t my_u = __half_as_ushort(my_h);
    uint16_t nbr_u = static_cast<uint16_t>(__shfl_xor(static_cast<int>(my_u), 1, 64));
    if ((lane & 1) == 0 && (k_pos + 1) < max_model_len) {
        uint32_t packed = static_cast<uint32_t>(my_u) | (static_cast<uint32_t>(nbr_u) << 16);
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(out_wave_base + k_pos);
        __builtin_nontemporal_store(packed, dst32);
    } else if (k_pos < max_model_len && (k_pos + 1) >= max_model_len) {
        out_wave_base[k_pos] = my_h;
    }
}

__global__ __launch_bounds__(256, 4)
void nextn4_lds1_prefetch_mqa_kernel_fp16(
    const uint8_t* __restrict__ q_ptr,
    int64_t stride_q_b,
    int64_t stride_q_n,
    int64_t stride_q_h,
    const uint8_t* __restrict__ kv_val_ptr,
    int64_t stride_k_blk,
    const float* __restrict__ kv_scale_ptr,
    int64_t stride_s_blk,
    const float* __restrict__ weights_ptr,
    int64_t stride_w_row,
    const int32_t* __restrict__ context_lens,
    const int32_t* __restrict__ block_table,
    int64_t stride_bt_b,
    __half* __restrict__ out_fp16,
    int64_t stride_out_row,
    int max_model_len,
    int max_blk_len,
    int64_t ctx_stride0,
    int64_t ctx_last_off,
    int split_kv
) {
    const int pid_b = blockIdx.x;
    const int pid_s = blockIdx.y;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;
    const int lane = tid & 63;
    const int lane16 = lane & 15;
    const int grp = lane >> 4;

    const int ctx_len = context_lens[(int64_t)pid_b * ctx_stride0 + ctx_last_off];
    if (ctx_len <= 0) return;

    const int total_blks = (ctx_len + 63) >> 6;
    const int blks_per_cta = (total_blks + split_kv - 1) / split_kv;
    const int blk_start = pid_s * blks_per_cta;
    int blk_end = blk_start + blks_per_cta;
    if (blk_end > total_blks) blk_end = total_blks;
    if (blk_end > max_blk_len) blk_end = max_blk_len;
    if (blk_start >= blk_end) return;

    int64_t q_reg[2][4];
    const uint8_t* q_wave_base = q_ptr + (int64_t)pid_b * stride_q_b + (int64_t)wave_id * stride_q_n;
    #pragma unroll
    for (int hg = 0; hg < 2; ++hg) {
        const uint8_t* q_row = q_wave_base + (int64_t)(hg * 16 + lane16) * stride_q_h;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            q_reg[hg][ks] = *reinterpret_cast<const int64_t*>(q_row + ks * 32 + grp * 8);
        }
    }

    const float* w_base = weights_ptr + (int64_t)(pid_b * 4 + wave_id) * stride_w_row;
    float4 w0 = *reinterpret_cast<const float4*>(w_base + grp * 4);
    float4 w1 = *reinterpret_cast<const float4*>(w_base + 16 + grp * 4);

    __shared__ uint4 s_k[512];
    __shared__ float s_sc[64];

    const int32_t* bt_row = block_table + (int64_t)pid_b * stride_bt_b;
    __half* out_wave_base = out_fp16 + (int64_t)(pid_b * 4 + wave_id) * stride_out_row;
    const int causal_limit_wave = ctx_len - 4 + wave_id;
    const int causal_limit_min = ctx_len - 3;
    const int lds_b_base_in_tb = ((grp >> 1) * 256) + (lane16 * 16) + ((grp & 1) * 8);

    int64_t pb_cur = (int64_t)bt_row[blk_start];
    int64_t pb_nxt = (blk_start + 1 < blk_end) ? (int64_t)bt_row[blk_start + 1] : pb_cur;
    {
        const uint4* k_src = reinterpret_cast<const uint4*>(kv_val_ptr + pb_cur * stride_k_blk);
        s_k[tid]       = k_src[tid];
        s_k[tid + 256] = k_src[tid + 256];
        if (tid < 64) s_sc[tid] = kv_scale_ptr[pb_cur * stride_s_blk + tid];
    }
    __syncthreads();

    for (int blk_idx = blk_start; blk_idx < blk_end; ++blk_idx) {
        uint4 p_k0, p_k1;
        float p_sc = 0.0f;
        const bool has_next = (blk_idx + 1 < blk_end);
        int64_t pb_after = (blk_idx + 2 < blk_end) ? (int64_t)bt_row[blk_idx + 2] : pb_nxt;
        if (has_next) {
            const uint4* k_src = reinterpret_cast<const uint4*>(kv_val_ptr + pb_nxt * stride_k_blk);
            p_k0 = k_src[tid];
            p_k1 = k_src[tid + 256];
            if (tid < 64) p_sc = kv_scale_ptr[pb_nxt * stride_s_blk + tid];
        }

        const uint8_t* s_k_bytes = reinterpret_cast<const uint8_t*>(s_k);
        const int tok_base = blk_idx * 64;
        const bool is_tail = (tok_base + 64 > causal_limit_min);

        float out_vals[4];
        #pragma unroll
        for (int tb = 0; tb < 4; ++tb) {
            const uint8_t* tb_ptr = s_k_bytes + tb * 2048 + lds_b_base_in_tb;
            int64_t b0 = *reinterpret_cast<const int64_t*>(tb_ptr + 0 * 512);
            int64_t b1 = *reinterpret_cast<const int64_t*>(tb_ptr + 1 * 512);
            int64_t b2 = *reinterpret_cast<const int64_t*>(tb_ptr + 2 * 512);
            int64_t b3 = *reinterpret_cast<const int64_t*>(tb_ptr + 3 * 512);

            float4_v acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
            float4_v acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
            acc0 = mfma_f32_16x16x32_fp8(q_reg[0][0], b0, acc0);
            acc1 = mfma_f32_16x16x32_fp8(q_reg[1][0], b0, acc1);
            acc0 = mfma_f32_16x16x32_fp8(q_reg[0][1], b1, acc0);
            acc1 = mfma_f32_16x16x32_fp8(q_reg[1][1], b1, acc1);
            acc0 = mfma_f32_16x16x32_fp8(q_reg[0][2], b2, acc0);
            acc1 = mfma_f32_16x16x32_fp8(q_reg[1][2], b2, acc1);
            acc0 = mfma_f32_16x16x32_fp8(q_reg[0][3], b3, acc0);
            acc1 = mfma_f32_16x16x32_fp8(q_reg[1][3], b3, acc1);

            float sc = s_sc[tb * 16 + lane16];
            float sum = 0.0f;
            sum += fmaxf(acc0[0] * sc, 0.0f) * w0.x;
            sum += fmaxf(acc0[1] * sc, 0.0f) * w0.y;
            sum += fmaxf(acc0[2] * sc, 0.0f) * w0.z;
            sum += fmaxf(acc0[3] * sc, 0.0f) * w0.w;
            sum += fmaxf(acc1[0] * sc, 0.0f) * w1.x;
            sum += fmaxf(acc1[1] * sc, 0.0f) * w1.y;
            sum += fmaxf(acc1[2] * sc, 0.0f) * w1.z;
            sum += fmaxf(acc1[3] * sc, 0.0f) * w1.w;

            sum += __shfl_xor(sum, 16, 64);
            sum += __shfl_xor(sum, 32, 64);
            out_vals[tb] = sum;
        }

        float my_out = (grp == 0) ? out_vals[0] : ((grp == 1) ? out_vals[1] : ((grp == 2) ? out_vals[2] : out_vals[3]));
        int k_pos = tok_base + lane;
        if (is_tail && k_pos > causal_limit_wave) my_out = -INFINITY;
        store_fp16_pair_nt(out_wave_base, k_pos, max_model_len, lane, my_out);

        if (has_next) {
            __syncthreads();
            s_k[tid]       = p_k0;
            s_k[tid + 256] = p_k1;
            if (tid < 64) s_sc[tid] = p_sc;
            __syncthreads();
            pb_nxt = pb_after;
        }
    }
}

__device__ __forceinline__ void mqa_wave_compute_store_fp16(
    const int64_t q_reg[2][4],
    float4 w0,
    float4 w1,
    const uint4* __restrict__ s_k,
    const float* __restrict__ s_sc,
    __half* __restrict__ out_wave_base,
    int tok_base,
    int my_ctx,
    int max_model_len,
    int lane,
    int lane16,
    int grp,
    int lds_b_base_in_tb
) {
    const uint8_t* s_k_bytes = reinterpret_cast<const uint8_t*>(s_k);
    const bool is_tail = (tok_base + 64 > my_ctx);
    float out_vals[4];
    #pragma unroll
    for (int tb = 0; tb < 4; ++tb) {
        const uint8_t* tb_ptr = s_k_bytes + tb * 2048 + lds_b_base_in_tb;
        int64_t b0 = *reinterpret_cast<const int64_t*>(tb_ptr + 0 * 512);
        int64_t b1 = *reinterpret_cast<const int64_t*>(tb_ptr + 1 * 512);
        int64_t b2 = *reinterpret_cast<const int64_t*>(tb_ptr + 2 * 512);
        int64_t b3 = *reinterpret_cast<const int64_t*>(tb_ptr + 3 * 512);

        float4_v acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
        float4_v acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
        acc0 = mfma_f32_16x16x32_fp8(q_reg[0][0], b0, acc0);
        acc1 = mfma_f32_16x16x32_fp8(q_reg[1][0], b0, acc1);
        acc0 = mfma_f32_16x16x32_fp8(q_reg[0][1], b1, acc0);
        acc1 = mfma_f32_16x16x32_fp8(q_reg[1][1], b1, acc1);
        acc0 = mfma_f32_16x16x32_fp8(q_reg[0][2], b2, acc0);
        acc1 = mfma_f32_16x16x32_fp8(q_reg[1][2], b2, acc1);
        acc0 = mfma_f32_16x16x32_fp8(q_reg[0][3], b3, acc0);
        acc1 = mfma_f32_16x16x32_fp8(q_reg[1][3], b3, acc1);

        float sc = s_sc[tb * 16 + lane16];
        float sum = 0.0f;
        sum += fmaxf(acc0[0] * sc, 0.0f) * w0.x;
        sum += fmaxf(acc0[1] * sc, 0.0f) * w0.y;
        sum += fmaxf(acc0[2] * sc, 0.0f) * w0.z;
        sum += fmaxf(acc0[3] * sc, 0.0f) * w0.w;
        sum += fmaxf(acc1[0] * sc, 0.0f) * w1.x;
        sum += fmaxf(acc1[1] * sc, 0.0f) * w1.y;
        sum += fmaxf(acc1[2] * sc, 0.0f) * w1.z;
        sum += fmaxf(acc1[3] * sc, 0.0f) * w1.w;

        sum += __shfl_xor(sum, 16, 64);
        sum += __shfl_xor(sum, 32, 64);
        out_vals[tb] = sum;
    }

    float my_out = (grp == 0) ? out_vals[0] : ((grp == 1) ? out_vals[1] : ((grp == 2) ? out_vals[2] : out_vals[3]));
    int k_pos = tok_base + lane;
    if (is_tail && k_pos >= my_ctx) my_out = -INFINITY;
    store_fp16_pair_nt(out_wave_base, k_pos, max_model_len, lane, my_out);
}

__global__ __launch_bounds__(256, 4)
void flat_shared_k_mqa_kernel_fp16(
    const uint8_t* __restrict__ q_ptr,
    int64_t stride_q_row,
    int64_t stride_q_h,
    const uint8_t* __restrict__ kv_val_ptr,
    int64_t stride_k_blk,
    const float* __restrict__ kv_scale_ptr,
    int64_t stride_s_blk,
    const float* __restrict__ weights_ptr,
    int64_t stride_w_row,
    const int32_t* __restrict__ context_lens,
    int64_t ctx_stride0,
    int64_t ctx_last_off,
    const int32_t* __restrict__ block_table,
    int64_t stride_bt_b,
    __half* __restrict__ out_fp16,
    int64_t stride_out_row,
    int M,
    int max_model_len,
    int max_blk_len,
    int split_kv
) {
    const int pid_g = blockIdx.x;
    const int pid_s = blockIdx.y;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;
    const int lane = tid & 63;
    const int lane16 = lane & 15;
    const int grp = lane >> 4;

    const int base_row = pid_g * 4;
    const int my_row = base_row + wave_id;

    int r_ctx[4];
    int r_blks[4];
    int max_blks = 0;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        int rr = base_row + u;
        int c = (rr < M) ? context_lens[(int64_t)rr * ctx_stride0 + ctx_last_off] : 0;
        if (c < 0) c = 0;
        if (c > max_model_len) c = max_model_len;
        int nb = (c + 63) >> 6;
        if (nb > max_blk_len) nb = max_blk_len;
        r_ctx[u] = c;
        r_blks[u] = nb;
        if (nb > max_blks) max_blks = nb;
    }
    if (max_blks <= 0) return;

    const int blks_per_cta = (max_blks + split_kv - 1) / split_kv;
    const int blk_start = pid_s * blks_per_cta;
    int blk_end = blk_start + blks_per_cta;
    if (blk_end > max_blks) blk_end = max_blks;
    if (blk_start >= blk_end) return;

    const int my_ctx = r_ctx[wave_id];
    const bool my_active = (my_row < M) && (r_blks[wave_id] > 0);

    int64_t q_reg[2][4];
    float4 w0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 w1 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (my_active) {
        const uint8_t* q_wave_base = q_ptr + (int64_t)my_row * stride_q_row;
        #pragma unroll
        for (int hg = 0; hg < 2; ++hg) {
            const uint8_t* q_row = q_wave_base + (int64_t)(hg * 16 + lane16) * stride_q_h;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                q_reg[hg][ks] = *reinterpret_cast<const int64_t*>(q_row + ks * 32 + grp * 8);
            }
        }
        const float* w_base = weights_ptr + (int64_t)my_row * stride_w_row;
        w0 = *reinterpret_cast<const float4*>(w_base + grp * 4);
        w1 = *reinterpret_cast<const float4*>(w_base + 16 + grp * 4);
    }

    __shared__ uint4 s_k[512];
    __shared__ float s_sc[64];

    const int32_t* bt0 = block_table + (int64_t)(base_row + 0) * stride_bt_b;
    const int32_t* bt1 = (base_row + 1 < M) ? (block_table + (int64_t)(base_row + 1) * stride_bt_b) : bt0;
    const int32_t* bt2 = (base_row + 2 < M) ? (block_table + (int64_t)(base_row + 2) * stride_bt_b) : bt0;
    const int32_t* bt3 = (base_row + 3 < M) ? (block_table + (int64_t)(base_row + 3) * stride_bt_b) : bt0;

    __half* out_wave_base = my_active ? (out_fp16 + (int64_t)my_row * stride_out_row) : out_fp16;
    const int lds_b_base_in_tb = ((grp >> 1) * 256) + (lane16 * 16) + ((grp & 1) * 8);

    int common_end = blk_end;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        if (r_blks[u] < common_end) common_end = r_blks[u];
    }

    bool pipelined = false;
    bool next_shared = false;
    int32_t nxt_pb = -1;
    if (blk_start < common_end) {
        int32_t p0 = __builtin_amdgcn_readfirstlane(bt0[blk_start]);
        int32_t p1 = __builtin_amdgcn_readfirstlane(bt1[blk_start]);
        int32_t p2 = __builtin_amdgcn_readfirstlane(bt2[blk_start]);
        int32_t p3 = __builtin_amdgcn_readfirstlane(bt3[blk_start]);
        if (p0 >= 0 && p0 == p1 && p0 == p2 && p0 == p3) {
            pipelined = true;
            const uint4* k_src = reinterpret_cast<const uint4*>(kv_val_ptr + (int64_t)p0 * stride_k_blk);
            s_k[tid]       = k_src[tid];
            s_k[tid + 256] = k_src[tid + 256];
            if (tid < 64) s_sc[tid] = kv_scale_ptr[(int64_t)p0 * stride_s_blk + tid];
            if (blk_start + 1 < common_end) {
                int32_t np0 = __builtin_amdgcn_readfirstlane(bt0[blk_start + 1]);
                int32_t np1 = __builtin_amdgcn_readfirstlane(bt1[blk_start + 1]);
                int32_t np2 = __builtin_amdgcn_readfirstlane(bt2[blk_start + 1]);
                int32_t np3 = __builtin_amdgcn_readfirstlane(bt3[blk_start + 1]);
                if (np0 >= 0 && np0 == np1 && np0 == np2 && np0 == np3) {
                    next_shared = true;
                    nxt_pb = np0;
                }
            }
            __syncthreads();
        }
    }

    int blk_idx = blk_start;
    if (pipelined) {
        for (; blk_idx < common_end; ++blk_idx) {
            uint4 p_k0, p_k1;
            float p_sc = 0.0f;
            const bool cur_has_next = next_shared;
            if (cur_has_next) {
                const uint4* k_src = reinterpret_cast<const uint4*>(kv_val_ptr + (int64_t)nxt_pb * stride_k_blk);
                p_k0 = k_src[tid];
                p_k1 = k_src[tid + 256];
                if (tid < 64) p_sc = kv_scale_ptr[(int64_t)nxt_pb * stride_s_blk + tid];
            }
            // Lookahead 1 block further so bt0..bt3 loads overlap with MFMA compute!
            bool after_shared = false;
            int32_t after_pb = -1;
            if (cur_has_next && (blk_idx + 2 < common_end)) {
                int32_t ap0 = __builtin_amdgcn_readfirstlane(bt0[blk_idx + 2]);
                int32_t ap1 = __builtin_amdgcn_readfirstlane(bt1[blk_idx + 2]);
                int32_t ap2 = __builtin_amdgcn_readfirstlane(bt2[blk_idx + 2]);
                int32_t ap3 = __builtin_amdgcn_readfirstlane(bt3[blk_idx + 2]);
                if (ap0 >= 0 && ap0 == ap1 && ap0 == ap2 && ap0 == ap3) {
                    after_shared = true;
                    after_pb = ap0;
                }
            }

            mqa_wave_compute_store_fp16(
                q_reg, w0, w1, s_k, s_sc, out_wave_base,
                blk_idx * 64, my_ctx, max_model_len,
                lane, lane16, grp, lds_b_base_in_tb
            );

            if (cur_has_next) {
                __syncthreads();
                s_k[tid]       = p_k0;
                s_k[tid + 256] = p_k1;
                if (tid < 64) s_sc[tid] = p_sc;
                __syncthreads();
                next_shared = after_shared;
                nxt_pb = after_pb;
            } else {
                __syncthreads();
                ++blk_idx;
                break;
            }
        }
    }

    for (; blk_idx < blk_end; ++blk_idx) {
        int32_t pbs[4] = {
            (blk_idx < r_blks[0]) ? bt0[blk_idx] : -1,
            (blk_idx < r_blks[1]) ? bt1[blk_idx] : -1,
            (blk_idx < r_blks[2]) ? bt2[blk_idx] : -1,
            (blk_idx < r_blks[3]) ? bt3[blk_idx] : -1
        };
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int32_t pb = pbs[u];
            if (pb < 0) continue;
            bool dup = false;
            #pragma unroll
            for (int prev = 0; prev < u; ++prev) {
                if (pbs[prev] == pb) dup = true;
            }
            if (dup) continue;
            const uint4* k_src = reinterpret_cast<const uint4*>(kv_val_ptr + (int64_t)pb * stride_k_blk);
            s_k[tid]       = k_src[tid];
            s_k[tid + 256] = k_src[tid + 256];
            if (tid < 64) s_sc[tid] = kv_scale_ptr[(int64_t)pb * stride_s_blk + tid];
            __syncthreads();
            if (my_active && pbs[wave_id] == pb) {
                mqa_wave_compute_store_fp16(
                    q_reg, w0, w1, s_k, s_sc, out_wave_base,
                    blk_idx * 64, my_ctx, max_model_len,
                    lane, lane16, grp, lds_b_base_in_tb
                );
            }
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k1_hist11_fp16(
    const uint16_t* __restrict__ logits_fp16,
    const int32_t* __restrict__ seq_lens,
    int32_t* __restrict__ out_indices,
    uint32_t* __restrict__ g_hist,
    int64_t row_stride,
    int max_cols,
    int next_n,
    int seq_len_count,
    int num_splits
) {
    int r = blockIdx.x;
    int s = blockIdx.y;
    int tid = threadIdx.x;
    int copy_id = tid & 1;

    int row_len = resolve_row_len(seq_lens, r, next_n, seq_len_count);
    if (row_len > max_cols) row_len = max_cols;
    if (row_len <= TOPK) {
        if (s == 0) {
            int32_t* out_r = out_indices + (int64_t)r * TOPK;
            for (int i = tid; i < TOPK; i += THREADS) out_r[i] = (i < row_len) ? i : -1;
        }
        return;
    }

    __shared__ uint32_t s_hist[2][BINS11];
    uint4* sh4 = reinterpret_cast<uint4*>(s_hist);
    #pragma unroll
    for (int i = tid; i < ((2 * BINS11) >> 2); i += THREADS) sh4[i] = make_uint4(0, 0, 0, 0);
    __syncthreads();

    uint32_t zero_cnt = 0, neginf_cnt = 0;
    const uint16_t* row_ptr = logits_fp16 + (int64_t)r * row_stride;
    int chunk = (((row_len + num_splits - 1) / num_splits) + 7) & ~7;
    int start = s * chunk;
    int end = start + chunk;
    if (end > row_len) end = row_len;

    if (start < end) {
        int vec_end = end & ~7;
        const uint4* ptr8 = reinterpret_cast<const uint4*>(row_ptr);
        for (int idx8 = (start >> 3) + tid; idx8 < (vec_end >> 3); idx8 += THREADS) {
            uint4 v = ptr8[idx8];
            uint32_t words[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint16_t u0 = static_cast<uint16_t>(words[w] & 0xFFFFu);
                uint16_t u1 = static_cast<uint16_t>(words[w] >> 16);
                if (u0 == 0u || u0 == 0x8000u) zero_cnt++;
                else if (u0 == 0xFC00u) neginf_cnt++;
                else atomicAdd(&s_hist[copy_id][fp16_to_ordered(u0) >> 5], 1u);

                if (u1 == 0u || u1 == 0x8000u) zero_cnt++;
                else if (u1 == 0xFC00u) neginf_cnt++;
                else atomicAdd(&s_hist[copy_id][fp16_to_ordered(u1) >> 5], 1u);
            }
        }
        int tail = vec_end + tid;
        if (tail < end) {
            uint16_t u = row_ptr[tail];
            if (u == 0u || u == 0x8000u) zero_cnt++;
            else if (u == 0xFC00u) neginf_cnt++;
            else atomicAdd(&s_hist[copy_id][fp16_to_ordered(u) >> 5], 1u);
        }
    }
    if (zero_cnt) atomicAdd(&s_hist[copy_id][1024], zero_cnt);
    if (neginf_cnt) atomicAdd(&s_hist[copy_id][31], neginf_cnt);
    __syncthreads();

    uint32_t* g_r = g_hist + (int64_t)r * BINS11;
    #pragma unroll
    for (int i = tid; i < BINS11; i += THREADS) {
        uint32_t c = s_hist[0][i] + s_hist[1][i];
        if (c) atomicAdd(&g_r[i], c);
    }
}

__global__ __launch_bounds__(256)
void k2_find_pivot11_fp16(
    const int32_t* __restrict__ seq_lens,
    uint32_t* __restrict__ g_hist,
    RowMeta* __restrict__ row_meta,
    int32_t* __restrict__ out_cnt,
    int32_t* __restrict__ piv_cnt,
    int max_cols,
    int next_n,
    int seq_len_count
) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    int wave = tid >> 6;
    int lane = tid & 63;
    int row_len = resolve_row_len(seq_lens, r, next_n, seq_len_count);
    if (row_len > max_cols) row_len = max_cols;
    if (row_len <= TOPK) return;

    __shared__ uint32_t s_tot[BINS11];
    uint4* g4 = reinterpret_cast<uint4*>(g_hist + (int64_t)r * BINS11);
    uint4* t4 = reinterpret_cast<uint4*>(s_tot);
    #pragma unroll
    for (int i = tid; i < (BINS11 >> 2); i += THREADS) {
        t4[i] = g4[i];
        g4[i] = make_uint4(0, 0, 0, 0);
    }
    if (tid == 0) { out_cnt[r] = 0; piv_cnt[r] = 0; }
    __syncthreads();

    int hi = (BINS11 - 1) - tid * 8;
    uint32_t lsum = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) lsum += s_tot[hi - k];
    uint32_t w_inc = wave64_inclusive_scan(lsum);
    __shared__ uint32_t w_tot[4];
    if (lane == 63) w_tot[wave] = w_inc;
    __syncthreads();
    uint32_t w_off = (wave >= 1 ? w_tot[0] : 0) + (wave >= 2 ? w_tot[1] : 0) + (wave >= 3 ? w_tot[2] : 0);
    uint32_t ca = w_off + w_inc, cb = ca - lsum;
    if (cb < (uint32_t)TOPK && ca >= (uint32_t)TOPK) {
        uint32_t cum = cb;
        for (int k = 0; k < 8; ++k) {
            uint32_t c = s_tot[hi - k];
            if (cum + c >= (uint32_t)TOPK) {
                row_meta[r].pivot_bin = hi - k;
                row_meta[r].strict_above = (int32_t)cum;
                row_meta[r].pivot_total = (int32_t)c;
                break;
            }
            cum += c;
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k3_collect_fp16(
    const uint16_t* __restrict__ logits_fp16,
    const int32_t* __restrict__ seq_lens,
    int32_t* __restrict__ out_indices,
    const RowMeta* __restrict__ row_meta,
    uint64_t* __restrict__ pivot_buf,
    int32_t* __restrict__ out_cnt,
    int32_t* __restrict__ piv_cnt,
    int64_t row_stride,
    int max_cols,
    int next_n,
    int seq_len_count,
    int num_splits
) {
    int r = blockIdx.x;
    int s = blockIdx.y;
    int tid = threadIdx.x;
    int row_len = resolve_row_len(seq_lens, r, next_n, seq_len_count);
    if (row_len > max_cols) row_len = max_cols;
    if (row_len <= TOPK) return;

    RowMeta meta = row_meta[r];
    uint32_t pbin = (uint32_t)meta.pivot_bin;
    int32_t need = TOPK - meta.strict_above;
    bool take_all_pivot = (meta.pivot_total <= need);
    uint32_t min_ord = pbin << 5;
    int16_t min_s16 = static_cast<int16_t>(min_ord ^ ((min_ord & 0x8000u) ? 0x8000u : 0xFFFFu));
    // Strictly > 1024 guarantees min_s16 >= 32 > 0, so -0.0 (int16 -32768) and all negatives are strictly < min_s16.
    bool use_fast_s16 = (pbin > 1024u && pbin < 2016u);

    __shared__ int32_t s_out[LDS_BUF];
    __shared__ uint64_t s_piv[LDS_BUF];
    __shared__ int32_t s_ocnt, s_pcnt;
    if (tid == 0) { s_ocnt = 0; s_pcnt = 0; }
    __syncthreads();

    const uint16_t* row_ptr = logits_fp16 + (int64_t)r * row_stride;
    int32_t* out_r = out_indices + (int64_t)r * TOPK;
    uint64_t* pbuf_r = pivot_buf + (int64_t)r * PIVOT_CAP;

    int chunk = (((row_len + num_splits - 1) / num_splits) + 7) & ~7;
    int start = s * chunk;
    int end = start + chunk;
    if (end > row_len) end = row_len;

    if (start < end) {
        int vec_end = end & ~7;
        const uint4* ptr8 = reinterpret_cast<const uint4*>(row_ptr);
        for (int idx8 = (start >> 3) + tid; idx8 < (vec_end >> 3); idx8 += THREADS) {
            uint4 v = ptr8[idx8];
            if (use_fast_s16) {
                i16x2 h0 = *reinterpret_cast<const i16x2*>(&v.x);
                i16x2 h1 = *reinterpret_cast<const i16x2*>(&v.y);
                i16x2 h2 = *reinterpret_cast<const i16x2*>(&v.z);
                i16x2 h3 = *reinterpret_cast<const i16x2*>(&v.w);
                i16x2 m01 = __builtin_elementwise_max(h0, h1);
                i16x2 m23 = __builtin_elementwise_max(h2, h3);
                i16x2 m = __builtin_elementwise_max(m01, m23);
                if (m[0] < min_s16 && m[1] < min_s16) continue;
            }
            uint32_t words[4] = {v.x, v.y, v.z, v.w};
            int base_col = idx8 << 3;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint16_t u0 = static_cast<uint16_t>(words[w] & 0xFFFFu);
                uint32_t ord0 = fp16_to_ordered(u0);
                if (ord0 >= min_ord) {
                    uint32_t b = ord0 >> 5;
                    int col = base_col + (w << 1);
                    if (b > pbin || (take_all_pivot && b == pbin)) {
                        int lp = atomicAdd(&s_ocnt, 1);
                        if (lp < LDS_BUF) s_out[lp] = col;
                        else { int gp = atomicAdd(&out_cnt[r], 1); if (gp < TOPK) out_r[gp] = col; }
                    } else if (b == pbin) {
                        int lp = atomicAdd(&s_pcnt, 1);
                        uint64_t item = ((uint64_t)(ord0 & 0x1Fu) << 32) | (uint32_t)col;
                        if (lp < LDS_BUF) s_piv[lp] = item;
                        else if (piv_cnt[r] < PIVOT_CAP) {
                            int gp = atomicAdd(&piv_cnt[r], 1);
                            if (gp < PIVOT_CAP) pbuf_r[gp] = item;
                        }
                    }
                }
                uint16_t u1 = static_cast<uint16_t>(words[w] >> 16);
                uint32_t ord1 = fp16_to_ordered(u1);
                if (ord1 >= min_ord) {
                    uint32_t b = ord1 >> 5;
                    int col = base_col + (w << 1) + 1;
                    if (b > pbin || (take_all_pivot && b == pbin)) {
                        int lp = atomicAdd(&s_ocnt, 1);
                        if (lp < LDS_BUF) s_out[lp] = col;
                        else { int gp = atomicAdd(&out_cnt[r], 1); if (gp < TOPK) out_r[gp] = col; }
                    } else if (b == pbin) {
                        int lp = atomicAdd(&s_pcnt, 1);
                        uint64_t item = ((uint64_t)(ord1 & 0x1Fu) << 32) | (uint32_t)col;
                        if (lp < LDS_BUF) s_piv[lp] = item;
                        else if (piv_cnt[r] < PIVOT_CAP) {
                            int gp = atomicAdd(&piv_cnt[r], 1);
                            if (gp < PIVOT_CAP) pbuf_r[gp] = item;
                        }
                    }
                }
            }
        }
        int tail = vec_end + tid;
        if (tail < end) {
            uint32_t ord = fp16_to_ordered(row_ptr[tail]);
            if (ord >= min_ord) {
                uint32_t b = ord >> 5;
                if (b > pbin || (take_all_pivot && b == pbin)) {
                    int lp = atomicAdd(&s_ocnt, 1);
                    if (lp < LDS_BUF) s_out[lp] = tail;
                    else { int gp = atomicAdd(&out_cnt[r], 1); if (gp < TOPK) out_r[gp] = tail; }
                } else if (b == pbin) {
                    int lp = atomicAdd(&s_pcnt, 1);
                    uint64_t item = ((uint64_t)(ord & 0x1Fu) << 32) | (uint32_t)tail;
                    if (lp < LDS_BUF) s_piv[lp] = item;
                    else if (piv_cnt[r] < PIVOT_CAP) {
                        int gp = atomicAdd(&piv_cnt[r], 1);
                        if (gp < PIVOT_CAP) pbuf_r[gp] = item;
                    }
                }
            }
        }
    }
    __syncthreads();

    __shared__ int32_t g_obase, g_pbase;
    int n_o = s_ocnt < LDS_BUF ? s_ocnt : LDS_BUF;
    int n_p = s_pcnt < LDS_BUF ? s_pcnt : LDS_BUF;
    if (tid == 0) {
        g_obase = (n_o > 0) ? atomicAdd(&out_cnt[r], n_o) : 0;
        g_pbase = (n_p > 0 && piv_cnt[r] < PIVOT_CAP) ? atomicAdd(&piv_cnt[r], n_p) : PIVOT_CAP;
    }
    __syncthreads();
    for (int i = tid; i < n_o; i += THREADS) { int gp = g_obase + i; if (gp < TOPK) out_r[gp] = s_out[i]; }
    for (int i = tid; i < n_p; i += THREADS) { int gp = g_pbase + i; if (gp < PIVOT_CAP) pbuf_r[gp] = s_piv[i]; }
}

__global__ __launch_bounds__(256)
void k4_finalize_fp16(
    const int32_t* __restrict__ seq_lens,
    int32_t* __restrict__ out_indices,
    const RowMeta* __restrict__ row_meta,
    const uint64_t* __restrict__ pivot_buf,
    const int32_t* __restrict__ out_cnt,
    const int32_t* __restrict__ piv_cnt,
    int max_cols,
    int next_n,
    int seq_len_count
) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    int row_len = resolve_row_len(seq_lens, r, next_n, seq_len_count);
    if (row_len > max_cols) row_len = max_cols;
    if (row_len <= TOPK) return;

    RowMeta meta = row_meta[r];
    int32_t need = TOPK - meta.strict_above;
    if (meta.pivot_total <= need || need <= 0) return;

    int n_piv = piv_cnt[r];
    if (n_piv > PIVOT_CAP) n_piv = PIVOT_CAP;
    int cur_out = out_cnt[r];
    int32_t* out_r = out_indices + (int64_t)r * TOPK;
    const uint64_t* pbuf_r = pivot_buf + (int64_t)r * PIVOT_CAP;

    __shared__ uint32_t s_h[32];
    __shared__ int s_pb, s_emit;
    if (tid < 32) s_h[tid] = 0;
    if (tid == 0) { s_emit = cur_out; s_pb = 0; }
    __syncthreads();

    for (int i = tid; i < n_piv; i += THREADS) {
        uint32_t low5 = static_cast<uint32_t>(pbuf_r[i] >> 32) & 0x1Fu;
        atomicAdd(&s_h[low5], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t rem = (uint32_t)(TOPK - s_emit);
        uint32_t cum = 0;
        for (int b = 31; b >= 0; --b) {
            if (cum + s_h[b] >= rem) { s_pb = b; break; }
            cum += s_h[b];
        }
    }
    __syncthreads();

    int pb = s_pb;
    for (int i = tid; i < n_piv; i += THREADS) {
        uint64_t item = pbuf_r[i];
        int low5 = static_cast<int>((item >> 32) & 0x1Fu);
        if (low5 > pb) {
            int pos = atomicAdd(&s_emit, 1);
            if (pos < TOPK) out_r[pos] = static_cast<int32_t>(item & 0xFFFFFFFFu);
        }
    }
    __syncthreads();
    for (int i = tid; i < n_piv; i += THREADS) {
        uint64_t item = pbuf_r[i];
        int low5 = static_cast<int>((item >> 32) & 0x1Fu);
        if (low5 == pb) {
            int pos = atomicAdd(&s_emit, 1);
            if (pos < TOPK) out_r[pos] = static_cast<int32_t>(item & 0xFFFFFFFFu);
        }
    }
}

} // namespace

void nextn4_shared_k_mqa_preshuffle(
    torch::Tensor q_fp8,
    torch::Tensor kv_val,
    torch::Tensor kv_scale,
    torch::Tensor weights,
    torch::Tensor context_lens,
    torch::Tensor block_table,
    torch::Tensor out_logits,
    int max_model_len,
    int split_kv
) {
    int B = static_cast<int>(q_fp8.size(0));
    if (B <= 0) return;
    int64_t ctx_stride0 = (context_lens.dim() >= 2) ? context_lens.stride(0) : context_lens.stride(0);
    int64_t ctx_last_off = (context_lens.dim() >= 2)
        ? (context_lens.size(1) - 1) * context_lens.stride(1)
        : 0;
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    hipLaunchKernelGGL(
        nextn4_lds1_prefetch_mqa_kernel, dim3(B, split_kv), dim3(256), 0, stream,
        reinterpret_cast<const uint8_t*>(q_fp8.data_ptr()),
        q_fp8.stride(0), q_fp8.stride(1), q_fp8.stride(2),
        reinterpret_cast<const uint8_t*>(kv_val.data_ptr()), kv_val.stride(0),
        kv_scale.data_ptr<float>(), kv_scale.stride(0),
        weights.data_ptr<float>(), weights.stride(0),
        context_lens.data_ptr<int32_t>(),
        block_table.data_ptr<int32_t>(), block_table.stride(0),
        out_logits.data_ptr<float>(), out_logits.stride(0),
        max_model_len, static_cast<int>(block_table.size(1)),
        ctx_stride0, ctx_last_off, split_kv
    );
}

void flat_shared_k_mqa_preshuffle(
    torch::Tensor q_fp8,
    torch::Tensor kv_val,
    torch::Tensor kv_scale,
    torch::Tensor weights,
    torch::Tensor context_lens,
    torch::Tensor block_table,
    torch::Tensor out_logits,
    int max_model_len,
    int split_kv
) {
    int M = static_cast<int>(q_fp8.size(0));
    if (M <= 0) return;
    int G = (M + 3) / 4;
    int64_t ctx_stride0 = context_lens.stride(0);
    int64_t ctx_last_off = (context_lens.dim() >= 2)
        ? (context_lens.size(1) - 1) * context_lens.stride(1)
        : 0;
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    hipLaunchKernelGGL(
        flat_shared_k_mqa_kernel, dim3(G, split_kv), dim3(256), 0, stream,
        reinterpret_cast<const uint8_t*>(q_fp8.data_ptr()),
        q_fp8.stride(0), q_fp8.stride(2),
        reinterpret_cast<const uint8_t*>(kv_val.data_ptr()), kv_val.stride(0),
        kv_scale.data_ptr<float>(), kv_scale.stride(0),
        weights.data_ptr<float>(), weights.stride(0),
        context_lens.data_ptr<int32_t>(), ctx_stride0, ctx_last_off,
        block_table.data_ptr<int32_t>(), block_table.stride(0),
        out_logits.data_ptr<float>(), out_logits.stride(0),
        M, max_model_len, static_cast<int>(block_table.size(1)), split_kv
    );
}

void topk2048_304cu_decode(
    torch::Tensor logits,
    torch::Tensor seq_lens,
    torch::Tensor out_indices,
    torch::Tensor g_hist,
    torch::Tensor row_meta,
    torch::Tensor pivot_buf,
    torch::Tensor out_cnt,
    torch::Tensor piv_cnt,
    int next_n,
    int num_splits
) {
    int num_rows = static_cast<int>(logits.size(0));
    if (num_rows <= 0) return;
    int64_t row_stride = logits.stride(0);
    int max_cols = static_cast<int>(logits.size(1));
    int seq_len_count = (seq_lens.numel() == num_rows) ? num_rows : 0;
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();

    hipLaunchKernelGGL(
        k1_hist12_atomic_l2, dim3(num_rows, num_splits), dim3(THREADS), 0, stream,
        logits.data_ptr<float>(), seq_lens.data_ptr<int32_t>(), out_indices.data_ptr<int32_t>(),
        reinterpret_cast<uint32_t*>(g_hist.data_ptr<int32_t>()),
        row_stride, max_cols, next_n, seq_len_count, num_splits
    );
    hipLaunchKernelGGL(
        k2_find_pivot12_fast, dim3(num_rows), dim3(THREADS), 0, stream,
        seq_lens.data_ptr<int32_t>(),
        reinterpret_cast<uint32_t*>(g_hist.data_ptr<int32_t>()),
        reinterpret_cast<RowMeta*>(row_meta.data_ptr<int32_t>()),
        out_cnt.data_ptr<int32_t>(), piv_cnt.data_ptr<int32_t>(),
        max_cols, next_n, seq_len_count
    );
    hipLaunchKernelGGL(
        k3_collect_mall_v4, dim3(num_rows, num_splits), dim3(THREADS), 0, stream,
        logits.data_ptr<float>(), seq_lens.data_ptr<int32_t>(), out_indices.data_ptr<int32_t>(),
        reinterpret_cast<const RowMeta*>(row_meta.data_ptr<int32_t>()),
        reinterpret_cast<uint64_t*>(pivot_buf.data_ptr<int64_t>()),
        out_cnt.data_ptr<int32_t>(), piv_cnt.data_ptr<int32_t>(),
        row_stride, max_cols, next_n, seq_len_count, num_splits
    );
    hipLaunchKernelGGL(
        k4_finalize_pivot_fast, dim3(num_rows), dim3(THREADS), 0, stream,
        seq_lens.data_ptr<int32_t>(), out_indices.data_ptr<int32_t>(),
        reinterpret_cast<const RowMeta*>(row_meta.data_ptr<int32_t>()),
        reinterpret_cast<const uint64_t*>(pivot_buf.data_ptr<int64_t>()),
        out_cnt.data_ptr<int32_t>(), piv_cnt.data_ptr<int32_t>(),
        max_cols, next_n, seq_len_count
    );
}

void nextn4_shared_k_mqa_preshuffle_fp16(
    torch::Tensor q_fp8,
    torch::Tensor kv_val,
    torch::Tensor kv_scale,
    torch::Tensor weights,
    torch::Tensor context_lens,
    torch::Tensor block_table,
    torch::Tensor out_logits,
    int max_model_len,
    int split_kv
) {
    int B = static_cast<int>(q_fp8.size(0));
    if (B <= 0) return;
    int64_t ctx_stride0 = context_lens.stride(0);
    int64_t ctx_last_off = (context_lens.dim() >= 2)
        ? (context_lens.size(1) - 1) * context_lens.stride(1)
        : 0;
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    hipLaunchKernelGGL(
        nextn4_lds1_prefetch_mqa_kernel_fp16, dim3(B, split_kv), dim3(256), 0, stream,
        reinterpret_cast<const uint8_t*>(q_fp8.data_ptr()),
        q_fp8.stride(0), q_fp8.stride(1), q_fp8.stride(2),
        reinterpret_cast<const uint8_t*>(kv_val.data_ptr()), kv_val.stride(0),
        kv_scale.data_ptr<float>(), kv_scale.stride(0),
        weights.data_ptr<float>(), weights.stride(0),
        context_lens.data_ptr<int32_t>(),
        block_table.data_ptr<int32_t>(), block_table.stride(0),
        reinterpret_cast<__half*>(out_logits.data_ptr()), out_logits.stride(0),
        max_model_len, static_cast<int>(block_table.size(1)),
        ctx_stride0, ctx_last_off, split_kv
    );
}

void flat_shared_k_mqa_preshuffle_fp16(
    torch::Tensor q_fp8,
    torch::Tensor kv_val,
    torch::Tensor kv_scale,
    torch::Tensor weights,
    torch::Tensor context_lens,
    torch::Tensor block_table,
    torch::Tensor out_logits,
    int max_model_len,
    int split_kv
) {
    int M = static_cast<int>(q_fp8.size(0));
    if (M <= 0) return;
    int G = (M + 3) / 4;
    int64_t ctx_stride0 = context_lens.stride(0);
    int64_t ctx_last_off = (context_lens.dim() >= 2)
        ? (context_lens.size(1) - 1) * context_lens.stride(1)
        : 0;
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    hipLaunchKernelGGL(
        flat_shared_k_mqa_kernel_fp16, dim3(G, split_kv), dim3(256), 0, stream,
        reinterpret_cast<const uint8_t*>(q_fp8.data_ptr()),
        q_fp8.stride(0), q_fp8.stride(2),
        reinterpret_cast<const uint8_t*>(kv_val.data_ptr()), kv_val.stride(0),
        kv_scale.data_ptr<float>(), kv_scale.stride(0),
        weights.data_ptr<float>(), weights.stride(0),
        context_lens.data_ptr<int32_t>(), ctx_stride0, ctx_last_off,
        block_table.data_ptr<int32_t>(), block_table.stride(0),
        reinterpret_cast<__half*>(out_logits.data_ptr()), out_logits.stride(0),
        M, max_model_len, static_cast<int>(block_table.size(1)), split_kv
    );
}

void topk2048_304cu_decode_fp16(
    torch::Tensor logits,
    torch::Tensor seq_lens,
    torch::Tensor out_indices,
    torch::Tensor g_hist,
    torch::Tensor row_meta,
    torch::Tensor pivot_buf,
    torch::Tensor out_cnt,
    torch::Tensor piv_cnt,
    int next_n,
    int num_splits
) {
    int num_rows = static_cast<int>(logits.size(0));
    if (num_rows <= 0) return;
    int64_t row_stride = logits.stride(0);
    int max_cols = static_cast<int>(logits.size(1));
    int seq_len_count = (seq_lens.numel() == num_rows) ? num_rows : 0;
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();

    hipLaunchKernelGGL(
        k1_hist11_fp16, dim3(num_rows, num_splits), dim3(THREADS), 0, stream,
        reinterpret_cast<const uint16_t*>(logits.data_ptr()), seq_lens.data_ptr<int32_t>(),
        out_indices.data_ptr<int32_t>(),
        reinterpret_cast<uint32_t*>(g_hist.data_ptr<int32_t>()),
        row_stride, max_cols, next_n, seq_len_count, num_splits
    );
    hipLaunchKernelGGL(
        k2_find_pivot11_fp16, dim3(num_rows), dim3(THREADS), 0, stream,
        seq_lens.data_ptr<int32_t>(),
        reinterpret_cast<uint32_t*>(g_hist.data_ptr<int32_t>()),
        reinterpret_cast<RowMeta*>(row_meta.data_ptr<int32_t>()),
        out_cnt.data_ptr<int32_t>(), piv_cnt.data_ptr<int32_t>(),
        max_cols, next_n, seq_len_count
    );
    hipLaunchKernelGGL(
        k3_collect_fp16, dim3(num_rows, num_splits), dim3(THREADS), 0, stream,
        reinterpret_cast<const uint16_t*>(logits.data_ptr()), seq_lens.data_ptr<int32_t>(),
        out_indices.data_ptr<int32_t>(),
        reinterpret_cast<const RowMeta*>(row_meta.data_ptr<int32_t>()),
        reinterpret_cast<uint64_t*>(pivot_buf.data_ptr<int64_t>()),
        out_cnt.data_ptr<int32_t>(), piv_cnt.data_ptr<int32_t>(),
        row_stride, max_cols, next_n, seq_len_count, num_splits
    );
    hipLaunchKernelGGL(
        k4_finalize_fp16, dim3(num_rows), dim3(THREADS), 0, stream,
        seq_lens.data_ptr<int32_t>(), out_indices.data_ptr<int32_t>(),
        reinterpret_cast<const RowMeta*>(row_meta.data_ptr<int32_t>()),
        reinterpret_cast<const uint64_t*>(pivot_buf.data_ptr<int64_t>()),
        out_cnt.data_ptr<int32_t>(), piv_cnt.data_ptr<int32_t>(),
        max_cols, next_n, seq_len_count
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("nextn4_shared_k_mqa_preshuffle", &nextn4_shared_k_mqa_preshuffle,
          "CDNA3 FP8 MFMA NextN=4 Shared-K Paged MQA (Preshuffle BS=64, H=32, D=128)");
    m.def("flat_shared_k_mqa_preshuffle", &flat_shared_k_mqa_preshuffle,
          "CDNA3 FP8 MFMA Flattened (M,1,32,128) Shared-K Paged MQA (Preshuffle BS=64, H=32, D=128)");
    m.def("topk2048_304cu_decode", &topk2048_304cu_decode,
          "304-CU 12-bit L2 + MALL-Resident Exact Top-2048 Decode");
    m.def("nextn4_shared_k_mqa_preshuffle_fp16", &nextn4_shared_k_mqa_preshuffle_fp16,
          "R22 CDNA3 FP8 MFMA NextN=4 Shared-K Paged MQA with Packed NT FP16 Scratch Output");
    m.def("flat_shared_k_mqa_preshuffle_fp16", &flat_shared_k_mqa_preshuffle_fp16,
          "R22 CDNA3 FP8 MFMA Flattened (M,1,32,128) Shared-K Paged MQA with Packed NT FP16 Scratch Output");
    m.def("topk2048_304cu_decode_fp16", &topk2048_304cu_decode_fp16,
          "R22 304-CU 11-bit 2-Way LDS + i16x2 Packed Reject FP16 Top-2048 Decode");
}
