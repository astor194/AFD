// R19 Step 2 Production HIP C++ Kernels for AMD CDNA3 (gfx942)
//   1. fused_decode_concat_quant_fp8_kernel :
//      Replaces _DecodeConcatQuantFP8 (torch.cat(nope, pe) + static per-tensor scaled_fp8_quant)
//      with 1 vectorized kernel using CDNA3 hardware __builtin_amdgcn_cvt_pk_fp8_f32 (78L).
//   2. fused_indexer_q_rope_quant_weights_kernel :
//      Fuses Indexer Q RoPE (rope_dim=64, NeoX/GPT-J) + per-head-128 e4m3fnuz quant (ue8m0/fp32)
//      + weights * q_scale * softmax_scale * n_head_scale into 1 wave64-per-head kernel (22L).
//   3. fused_indexer_k_norm_rope_kernel :
//      Fuses Indexer K FP32 LayerNorm(128, eps=1e-6) directly on strided kw[:, :128] + K RoPE (22L).
//   4. fused_dual_rms_norm_kernel :
//      Fuses MLA q_a_layernorm (D_q=2048) + kv_a_layernorm (D_kv=512) in parallel 2D grid (78L).

#include <hip/hip_runtime.h>
#include <c10/hip/HIPStream.h>
#include <torch/extension.h>
#include <cstdint>
#include <cmath>

namespace {

static constexpr float FP8_E4M3FNUZ_MAX = 240.0f;
static constexpr float FP8_E4M3FNUZ_GROUP_MAX = 224.0f;

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ uint32_t pack4_f32_to_e4m3fnuz(float v0, float v1, float v2, float v3) {
    v0 = fminf(fmaxf(v0, -FP8_E4M3FNUZ_MAX), FP8_E4M3FNUZ_MAX);
    v1 = fminf(fmaxf(v1, -FP8_E4M3FNUZ_MAX), FP8_E4M3FNUZ_MAX);
    v2 = fminf(fmaxf(v2, -FP8_E4M3FNUZ_MAX), FP8_E4M3FNUZ_MAX);
    v3 = fminf(fmaxf(v3, -FP8_E4M3FNUZ_MAX), FP8_E4M3FNUZ_MAX);
    int32_t p = __builtin_amdgcn_cvt_pk_fp8_f32(v0, v1, 0, false);
    p = __builtin_amdgcn_cvt_pk_fp8_f32(v2, v3, p, true);
    return static_cast<uint32_t>(p);
}

__device__ __forceinline__ uint16_t pack2_f32_to_e4m3fnuz(float v0, float v1) {
    v0 = fminf(fmaxf(v0, -FP8_E4M3FNUZ_MAX), FP8_E4M3FNUZ_MAX);
    v1 = fminf(fmaxf(v1, -FP8_E4M3FNUZ_MAX), FP8_E4M3FNUZ_MAX);
    int32_t p = __builtin_amdgcn_cvt_pk_fp8_f32(v0, v1, 0, false);
    return static_cast<uint16_t>(p & 0xFFFF);
}

__device__ __forceinline__ float wave64_reduce_sum(float v) {
    v += __shfl_xor(v, 32, 64);
    v += __shfl_xor(v, 16, 64);
    v += __shfl_xor(v, 8, 64);
    v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 2, 64);
    v += __shfl_xor(v, 1, 64);
    return v;
}

__device__ __forceinline__ float wave64_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 32, 64));
    v = fmaxf(v, __shfl_xor(v, 16, 64));
    v = fmaxf(v, __shfl_xor(v, 8, 64));
    v = fmaxf(v, __shfl_xor(v, 4, 64));
    v = fmaxf(v, __shfl_xor(v, 2, 64));
    v = fmaxf(v, __shfl_xor(v, 1, 64));
    return v;
}

__device__ __forceinline__ float ceil_to_pow2_f32(float s) {
    uint32_t bits = __float_as_uint(s);
    if ((bits & 0x7FFFFFu) != 0u) {
        bits = (bits & 0xFF800000u) + 0x00800000u;
    }
    return __uint_as_float(bits);
}

__device__ __forceinline__ float load_cs_val(const void* cs_ptr, int64_t idx, bool cs_is_bf16) {
    if (cs_is_bf16) {
        return bf16_to_f32(reinterpret_cast<const uint16_t*>(cs_ptr)[idx]);
    }
    return reinterpret_cast<const float*>(cs_ptr)[idx];
}

// ============================================================================
// Kernel 1 (Step 2A): Fused MLA Decode Concat + Static Per-Tensor FP8 Quant
//   nope: [M, H, D_nope] BF16 (D_nope % 4 == 0, stride(-1) == 1)
//   pe:   [M, H, D_pe]   BF16 (D_pe % 4 == 0, stride(-1) == 1)
//   scale:[1] FP32 (dequant scale -> multiplies by 1.0f / scale[0])
//   out:  [M, H, D_nope + D_pe] e4m3fnuz contiguous
// ============================================================================
__global__ __launch_bounds__(256)
void fused_decode_concat_quant_fp8_kernel(
    const uint16_t* __restrict__ nope_ptr,
    int64_t sn0,
    int64_t sn1,
    const uint16_t* __restrict__ pe_ptr,
    int64_t sp0,
    int64_t sp1,
    const float* __restrict__ scale_ptr,
    uint8_t* __restrict__ out_ptr,
    int H,
    int d_nope4,
    int d_pe4
) {
    const int row = blockIdx.x;
    const int m = row / H;
    const int h = row - m * H;
    const int tid = threadIdx.x;
    const int d_tot4 = d_nope4 + d_pe4;

    const float inv_scale = 1.0f / scale_ptr[0];
    const ushort4* nope_row = reinterpret_cast<const ushort4*>(nope_ptr + (int64_t)m * sn0 + (int64_t)h * sn1);
    const ushort4* pe_row   = reinterpret_cast<const ushort4*>(pe_ptr   + (int64_t)m * sp0 + (int64_t)h * sp1);
    uint32_t* out_row = reinterpret_cast<uint32_t*>(out_ptr + (int64_t)row * (d_tot4 * 4));

    for (int i = tid; i < d_tot4; i += blockDim.x) {
        ushort4 v = (i < d_nope4) ? nope_row[i] : pe_row[i - d_nope4];
        float f0 = bf16_to_f32(v.x) * inv_scale;
        float f1 = bf16_to_f32(v.y) * inv_scale;
        float f2 = bf16_to_f32(v.z) * inv_scale;
        float f3 = bf16_to_f32(v.w) * inv_scale;
        out_row[i] = pack4_f32_to_e4m3fnuz(f0, f1, f2, f3);
    }
}

// ============================================================================
// Kernel 2 (Step 2B-1): Fused Indexer Q-RoPE + Per-Head-128 FP8 Quant + Weights Scale
//   q:          [M, H, 128] BF16 (rope_dim = 64, head_dim = 128)
//   kw:         [M, 128 + H] BF16 (weights at kw[m, 128 + h])
//   positions:  [M] int64 (or int32 if pos_is_i32)
//   cos_sin:    [max_pos, 64] fp32 or bf16 ([cos(32), sin(32)])
//   q_fp8_out:  [M, H, 128] e4m3fnuz contiguous
//   w_out:      [M, H] fp32 contiguous (= kw[m, 128+h] * q_scale * combined_scale)
//   Grid: (M, H), Block: (64) = 1 wave64 per (token, head)
// ============================================================================
__global__ __launch_bounds__(64, 8)
void fused_indexer_q_rope_quant_weights_kernel(
    const uint16_t* __restrict__ q_ptr,
    int64_t sq0,
    int64_t sq1,
    const uint16_t* __restrict__ kw_ptr,
    int64_t skw0,
    const void* __restrict__ pos_ptr,
    bool pos_is_i32,
    const void* __restrict__ cs_ptr,
    int64_t cs_stride0,
    bool cs_is_bf16,
    uint8_t* __restrict__ q_fp8_out,
    float* __restrict__ w_out,
    int H,
    float combined_scale,
    bool is_neox,
    bool use_ue8m0
) {
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    const int lane = threadIdx.x;  // 0..63

    const int64_t pos = pos_is_i32
        ? static_cast<int64_t>(reinterpret_cast<const int32_t*>(pos_ptr)[m])
        : reinterpret_cast<const int64_t*>(pos_ptr)[m];
    const uint16_t* q_row = q_ptr + (int64_t)m * sq0 + (int64_t)h * sq1;

    float v0, v1;
    int idx0, idx1;
    if (lane < 32) {
        if (is_neox) {
            idx0 = lane;
            idx1 = lane + 32;
        } else {
            idx0 = lane * 2;
            idx1 = lane * 2 + 1;
        }
        float x0 = bf16_to_f32(q_row[idx0]);
        float x1 = bf16_to_f32(q_row[idx1]);
        float c = load_cs_val(cs_ptr, pos * cs_stride0 + lane, cs_is_bf16);
        float s = load_cs_val(cs_ptr, pos * cs_stride0 + 32 + lane, cs_is_bf16);
        v0 = x0 * c - x1 * s;
        v1 = x1 * c + x0 * s;
    } else {
        int j = lane - 32;
        if (is_neox) {
            idx0 = 64 + j;
            idx1 = 96 + j;
        } else {
            idx0 = 64 + j * 2;
            idx1 = 64 + j * 2 + 1;
        }
        v0 = bf16_to_f32(q_row[idx0]);
        v1 = bf16_to_f32(q_row[idx1]);
    }

    float amax = wave64_reduce_max(fmaxf(fabsf(v0), fabsf(v1)));
    float raw_scale = fmaxf(amax, 1e-10f) / FP8_E4M3FNUZ_GROUP_MAX;
    float scale = use_ue8m0 ? ceil_to_pow2_f32(raw_scale) : raw_scale;
    float inv_scale = 1.0f / scale;

    uint16_t packed = pack2_f32_to_e4m3fnuz(v0 * inv_scale, v1 * inv_scale);
    uint8_t* out_row = q_fp8_out + ((int64_t)m * H + h) * 128;
    if (is_neox) {
        out_row[idx0] = static_cast<uint8_t>(packed & 0xFFu);
        out_row[idx1] = static_cast<uint8_t>((packed >> 8) & 0xFFu);
    } else {
        *reinterpret_cast<uint16_t*>(out_row + idx0) = packed;
    }

    if (lane == 0) {
        float w_raw = bf16_to_f32(kw_ptr[(int64_t)m * skw0 + 128 + h]);
        w_out[(int64_t)m * H + h] = w_raw * scale * combined_scale;
    }
}

// ============================================================================
// Kernel 3 (Step 2B-2): Fused Indexer K FP32 LayerNorm(128) + K RoPE(64)
//   kw:        [M, >=128] BF16 (reads kw[m, 0..127] directly, zero slice copy)
//   ln_weight: [128] FP32
//   ln_bias:   [128] FP32 (optional, may be nullptr)
//   k_out:     [M, 128] BF16 contiguous
//   Grid: (M), Block: (64) = 1 wave64 per token
// ============================================================================
__global__ __launch_bounds__(64, 8)
void fused_indexer_k_norm_rope_kernel(
    const uint16_t* __restrict__ kw_ptr,
    int64_t skw0,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    const void* __restrict__ pos_ptr,
    bool pos_is_i32,
    const void* __restrict__ cs_ptr,
    int64_t cs_stride0,
    bool cs_is_bf16,
    uint16_t* __restrict__ k_out,
    float eps,
    bool is_neox
) {
    const int m = blockIdx.x;
    const int lane = threadIdx.x;  // 0..63

    int idx0, idx1;
    if (lane < 32) {
        idx0 = is_neox ? lane : (lane * 2);
        idx1 = is_neox ? (lane + 32) : (lane * 2 + 1);
    } else {
        int j = lane - 32;
        idx0 = is_neox ? (64 + j) : (64 + j * 2);
        idx1 = is_neox ? (96 + j) : (64 + j * 2 + 1);
    }

    const uint16_t* k_in = kw_ptr + (int64_t)m * skw0;
    float x0 = bf16_to_f32(k_in[idx0]);
    float x1 = bf16_to_f32(k_in[idx1]);

    float mean = wave64_reduce_sum(x0 + x1) * (1.0f / 128.0f);
    float d0 = x0 - mean;
    float d1 = x1 - mean;
    float var = wave64_reduce_sum(d0 * d0 + d1 * d1) * (1.0f / 128.0f);
    float rstd = rsqrtf(var + eps);

    float y0 = d0 * rstd * ln_w[idx0] + (ln_b ? ln_b[idx0] : 0.0f);
    float y1 = d1 * rstd * ln_w[idx1] + (ln_b ? ln_b[idx1] : 0.0f);

    if (lane < 32) {
        const int64_t pos = pos_is_i32
            ? static_cast<int64_t>(reinterpret_cast<const int32_t*>(pos_ptr)[m])
            : reinterpret_cast<const int64_t*>(pos_ptr)[m];
        float c = load_cs_val(cs_ptr, pos * cs_stride0 + lane, cs_is_bf16);
        float s = load_cs_val(cs_ptr, pos * cs_stride0 + 32 + lane, cs_is_bf16);
        float r0 = y0 * c - y1 * s;
        float r1 = y1 * c + y0 * s;
        y0 = r0;
        y1 = r1;
    }

    uint16_t* out_row = k_out + (int64_t)m * 128;
    out_row[idx0] = f32_to_bf16(y0);
    out_row[idx1] = f32_to_bf16(y1);
}

// ============================================================================
// Kernel 4 (Step 2D-1 + B2): Fused Dual MLA RMSNorm (+ Optional Group-128 FP8 Quant on Q)
//   Grid: (M, 2), Block: (512) = 8 waves/CTA -> only 2 groups/wave for D_q=2048 (0 scratch spill!).
// ============================================================================
template <int Q_GPW>
__global__ __launch_bounds__(512)
void fused_dual_rms_norm_kernel(
    const uint16_t* __restrict__ q_in,
    int64_t sq_in,
    const uint16_t* __restrict__ q_w,
    uint16_t* __restrict__ q_out,
    int D_q,
    float eps_q,
    const uint16_t* __restrict__ kv_in,
    int64_t skv_in,
    const uint16_t* __restrict__ kv_w,
    uint16_t* __restrict__ kv_out,
    int D_kv,
    float eps_kv,
    uint8_t* __restrict__ q_fp8_out,
    float* __restrict__ q_scale_out,
    float fp8_max
) {
    const int m = blockIdx.x;
    const bool is_kv = (blockIdx.y == 1);
    const int tid = threadIdx.x;
    const int wave = tid >> 6;  // 0..7
    const int lane = tid & 63;

    if constexpr (Q_GPW > 0) {
        if (!is_kv && q_fp8_out != nullptr) {
            const uint32_t* x2_row = reinterpret_cast<const uint32_t*>(q_in + (int64_t)m * sq_in);
            const uint32_t* w2_ptr = reinterpret_cast<const uint32_t*>(q_w);
            uint32_t* y2_row = reinterpret_cast<uint32_t*>(q_out + (int64_t)m * D_q);
            uint16_t* fp8_2_row = reinterpret_cast<uint16_t*>(q_fp8_out + (int64_t)m * D_q);
            constexpr int NUM_G = Q_GPW * 8;
            float* sc_row = q_scale_out + (int64_t)m * NUM_G;
            const float inv_fp8_max = 1.0f / fp8_max;

            float x0_reg[Q_GPW];
            float x1_reg[Q_GPW];
            float sum_sq = 0.0f;
            #pragma unroll
            for (int k = 0; k < Q_GPW; ++k) {
                int g = wave + (k << 3);
                int idx2 = (g << 6) + lane;
                uint32_t packed = x2_row[idx2];
                float a = bf16_to_f32(static_cast<uint16_t>(packed & 0xFFFFu));
                float b = bf16_to_f32(static_cast<uint16_t>(packed >> 16));
                x0_reg[k] = a;
                x1_reg[k] = b;
                sum_sq += a * a + b * b;
            }
            float w_sum = wave64_reduce_sum(sum_sq);
            __shared__ float s_wave[8];
            if (lane == 0) s_wave[wave] = w_sum;
            __syncthreads();
            float tot_sq = (s_wave[0] + s_wave[1]) + (s_wave[2] + s_wave[3])
                         + (s_wave[4] + s_wave[5]) + (s_wave[6] + s_wave[7]);
            float rstd = rsqrtf(tot_sq / static_cast<float>(NUM_G * 128) + eps_q);

            #pragma unroll
            for (int k = 0; k < Q_GPW; ++k) {
                int g = wave + (k << 3);
                int idx2 = (g << 6) + lane;
                uint32_t wp = w2_ptr[idx2];
                float y0 = x0_reg[k] * rstd * bf16_to_f32(static_cast<uint16_t>(wp & 0xFFFFu));
                float y1 = x1_reg[k] * rstd * bf16_to_f32(static_cast<uint16_t>(wp >> 16));
                uint32_t yp = static_cast<uint32_t>(f32_to_bf16(y0)) | (static_cast<uint32_t>(f32_to_bf16(y1)) << 16);
                y2_row[idx2] = yp;

                float amax = wave64_reduce_max(fmaxf(fabsf(y0), fabsf(y1)));
                float scale = fmaxf(amax * inv_fp8_max, 1e-10f);
                float inv_scale = 1.0f / scale;
                fp8_2_row[idx2] = pack2_f32_to_e4m3fnuz(y0 * inv_scale, y1 * inv_scale);
                if (lane == 0) sc_row[g] = scale;
            }
            return;
        }
    }

    const uint16_t* x_row = is_kv ? (kv_in + (int64_t)m * skv_in) : (q_in + (int64_t)m * sq_in);
    const uint16_t* w_ptr = is_kv ? kv_w : q_w;
    const int D = is_kv ? D_kv : D_q;
    const float eps = is_kv ? eps_kv : eps_q;
    uint16_t* y_row = is_kv ? (kv_out + (int64_t)m * D_kv) : (q_out + (int64_t)m * D_q);

    float sum_sq = 0.0f;
    for (int i = tid; i < D; i += 512) {
        float v = bf16_to_f32(x_row[i]);
        sum_sq += v * v;
    }
    float w_sum = wave64_reduce_sum(sum_sq);
    __shared__ float s_wave[8];
    if (lane == 0) s_wave[wave] = w_sum;
    __syncthreads();
    float tot_sq = (s_wave[0] + s_wave[1]) + (s_wave[2] + s_wave[3])
                 + (s_wave[4] + s_wave[5]) + (s_wave[6] + s_wave[7]);
    float rstd = rsqrtf(tot_sq / static_cast<float>(D) + eps);

    for (int i = tid; i < D; i += 512) {
        float v = bf16_to_f32(x_row[i]) * rstd * bf16_to_f32(w_ptr[i]);
        y_row[i] = f32_to_bf16(v);
    }
}

// ============================================================================
// Kernel 5 (Option B2): Fused Residual-Add + RMSNorm + Group-128 FP8 Quant
//   Block: (1024) = 16 waves/CTA -> only GPW=3 groups/wave for D=6144 (48 groups / 16 waves)!
//   4x higher intra-token parallelism, 6 VGPRs for cached residual, ZERO scratch spill!
// ============================================================================
template <int GPW>
__global__ __launch_bounds__(1024)
void fused_add_rmsnorm_group128_fp8_kernel(
    const uint16_t* __restrict__ x_ptr,
    int64_t sx0,
    uint16_t* __restrict__ res_ptr,
    int64_t sr0,
    const uint16_t* __restrict__ w_ptr,
    uint16_t* __restrict__ y_bf16_ptr,
    uint8_t* __restrict__ y_fp8_ptr,
    float* __restrict__ y_scale_ptr,
    int D,
    float eps,
    float fp8_max
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid >> 6;  // 0..15
    const int lane = tid & 63;
    const int num_groups = (GPW > 0) ? (GPW * 16) : (D >> 7);
    const float inv_fp8_max = 1.0f / fp8_max;

    const uint32_t* x2_row = reinterpret_cast<const uint32_t*>(x_ptr + (int64_t)m * sx0);
    uint32_t* r2_row = reinterpret_cast<uint32_t*>(res_ptr + (int64_t)m * sr0);
    const uint32_t* w2_ptr = reinterpret_cast<const uint32_t*>(w_ptr);
    uint32_t* y2_row = reinterpret_cast<uint32_t*>(y_bf16_ptr + (int64_t)m * D);
    uint16_t* fp8_2_row = reinterpret_cast<uint16_t*>(y_fp8_ptr + (int64_t)m * D);
    float* sc_row = y_scale_ptr + (int64_t)m * num_groups;

    if constexpr (GPW > 0) {
        float r0_reg[GPW];
        float r1_reg[GPW];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < GPW; ++k) {
            int g = wave + (k << 4);
            int idx2 = (g << 6) + lane;
            uint32_t xp = x2_row[idx2];
            uint32_t rp = r2_row[idx2];
            float rn0 = bf16_to_f32(static_cast<uint16_t>(xp & 0xFFFFu)) + bf16_to_f32(static_cast<uint16_t>(rp & 0xFFFFu));
            float rn1 = bf16_to_f32(static_cast<uint16_t>(xp >> 16)) + bf16_to_f32(static_cast<uint16_t>(rp >> 16));
            uint16_t b0 = f32_to_bf16(rn0);
            uint16_t b1 = f32_to_bf16(rn1);
            r2_row[idx2] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
            float v0 = bf16_to_f32(b0);
            float v1 = bf16_to_f32(b1);
            r0_reg[k] = v0;
            r1_reg[k] = v1;
            sum_sq += v0 * v0 + v1 * v1;
        }

        float w_sum = wave64_reduce_sum(sum_sq);
        __shared__ float s_wave[16];
        if (lane == 0) s_wave[wave] = w_sum;
        __syncthreads();
        float tot_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) tot_sq += s_wave[w];
        float rstd = rsqrtf(tot_sq / static_cast<float>(GPW * 16 * 128) + eps);

        #pragma unroll
        for (int k = 0; k < GPW; ++k) {
            int g = wave + (k << 4);
            int idx2 = (g << 6) + lane;
            uint32_t wp = w2_ptr[idx2];
            float y0 = r0_reg[k] * rstd * bf16_to_f32(static_cast<uint16_t>(wp & 0xFFFFu));
            float y1 = r1_reg[k] * rstd * bf16_to_f32(static_cast<uint16_t>(wp >> 16));
            y2_row[idx2] = static_cast<uint32_t>(f32_to_bf16(y0)) | (static_cast<uint32_t>(f32_to_bf16(y1)) << 16);

            float amax = wave64_reduce_max(fmaxf(fabsf(y0), fabsf(y1)));
            float scale = fmaxf(amax * inv_fp8_max, 1e-10f);
            float inv_scale = 1.0f / scale;
            fp8_2_row[idx2] = pack2_f32_to_e4m3fnuz(y0 * inv_scale, y1 * inv_scale);
            if (lane == 0) sc_row[g] = scale;
        }
    } else {
        float sum_sq = 0.0f;
        for (int g = wave; g < num_groups; g += 16) {
            int idx2 = (g << 6) + lane;
            uint32_t xp = x2_row[idx2];
            uint32_t rp = r2_row[idx2];
            float rn0 = bf16_to_f32(static_cast<uint16_t>(xp & 0xFFFFu)) + bf16_to_f32(static_cast<uint16_t>(rp & 0xFFFFu));
            float rn1 = bf16_to_f32(static_cast<uint16_t>(xp >> 16)) + bf16_to_f32(static_cast<uint16_t>(rp >> 16));
            uint16_t b0 = f32_to_bf16(rn0);
            uint16_t b1 = f32_to_bf16(rn1);
            r2_row[idx2] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
            float v0 = bf16_to_f32(b0);
            float v1 = bf16_to_f32(b1);
            sum_sq += v0 * v0 + v1 * v1;
        }
        float w_sum = wave64_reduce_sum(sum_sq);
        __shared__ float s_wave[16];
        if (lane == 0) s_wave[wave] = w_sum;
        __syncthreads();
        float tot_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) tot_sq += s_wave[w];
        float rstd = rsqrtf(tot_sq / static_cast<float>(D) + eps);
        for (int g = wave; g < num_groups; g += 16) {
            int idx2 = (g << 6) + lane;
            uint32_t rp = r2_row[idx2];
            uint32_t wp = w2_ptr[idx2];
            float y0 = bf16_to_f32(static_cast<uint16_t>(rp & 0xFFFFu)) * rstd * bf16_to_f32(static_cast<uint16_t>(wp & 0xFFFFu));
            float y1 = bf16_to_f32(static_cast<uint16_t>(rp >> 16)) * rstd * bf16_to_f32(static_cast<uint16_t>(wp >> 16));
            y2_row[idx2] = static_cast<uint32_t>(f32_to_bf16(y0)) | (static_cast<uint32_t>(f32_to_bf16(y1)) << 16);
            float amax = wave64_reduce_max(fmaxf(fabsf(y0), fabsf(y1)));
            float scale = fmaxf(amax * inv_fp8_max, 1e-10f);
            float inv_scale = 1.0f / scale;
            fp8_2_row[idx2] = pack2_f32_to_e4m3fnuz(y0 * inv_scale, y1 * inv_scale);
            if (lane == 0) sc_row[g] = scale;
        }
    }
}

} // namespace

void fused_decode_concat_quant_fp8(
    torch::Tensor nope,
    torch::Tensor pe,
    torch::Tensor scale,
    torch::Tensor out
) {
    int M = static_cast<int>(nope.size(0));
    int H = static_cast<int>(nope.size(1));
    if (M <= 0 || H <= 0) return;
    int d_nope4 = static_cast<int>(nope.size(2)) / 4;
    int d_pe4 = static_cast<int>(pe.size(2)) / 4;
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    hipLaunchKernelGGL(
        fused_decode_concat_quant_fp8_kernel, dim3(M * H), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(nope.data_ptr()), nope.stride(0), nope.stride(1),
        reinterpret_cast<const uint16_t*>(pe.data_ptr()), pe.stride(0), pe.stride(1),
        scale.data_ptr<float>(),
        reinterpret_cast<uint8_t*>(out.data_ptr()),
        H, d_nope4, d_pe4
    );
}

void fused_indexer_qk_prep(
    torch::Tensor q,
    torch::Tensor kw,
    torch::Tensor positions,
    torch::Tensor cos_sin_cache,
    torch::Tensor ln_weight,
    c10::optional<torch::Tensor> ln_bias,
    torch::Tensor q_fp8_out,
    torch::Tensor w_out,
    torch::Tensor k_out,
    double combined_scale,
    double ln_eps,
    bool is_neox,
    bool use_ue8m0
) {
    int M = static_cast<int>(q.size(0));
    int H = static_cast<int>(q.size(1));
    if (M <= 0 || H <= 0) return;
    bool pos_is_i32 = (positions.scalar_type() == torch::kInt32);
    bool cs_is_bf16 = (cos_sin_cache.scalar_type() == torch::kBFloat16);
    const float* bias_ptr = (ln_bias.has_value() && ln_bias.value().defined())
        ? ln_bias.value().data_ptr<float>()
        : nullptr;
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();

    hipLaunchKernelGGL(
        fused_indexer_q_rope_quant_weights_kernel, dim3(M, H), dim3(64), 0, stream,
        reinterpret_cast<const uint16_t*>(q.data_ptr()), q.stride(0), q.stride(1),
        reinterpret_cast<const uint16_t*>(kw.data_ptr()), kw.stride(0),
        positions.data_ptr(), pos_is_i32,
        cos_sin_cache.data_ptr(), cos_sin_cache.stride(0), cs_is_bf16,
        reinterpret_cast<uint8_t*>(q_fp8_out.data_ptr()),
        w_out.data_ptr<float>(),
        H, static_cast<float>(combined_scale), is_neox, use_ue8m0
    );

    hipLaunchKernelGGL(
        fused_indexer_k_norm_rope_kernel, dim3(M), dim3(64), 0, stream,
        reinterpret_cast<const uint16_t*>(kw.data_ptr()), kw.stride(0),
        ln_weight.data_ptr<float>(), bias_ptr,
        positions.data_ptr(), pos_is_i32,
        cos_sin_cache.data_ptr(), cos_sin_cache.stride(0), cs_is_bf16,
        reinterpret_cast<uint16_t*>(k_out.data_ptr()),
        static_cast<float>(ln_eps), is_neox
    );
}

void fused_dual_rms_norm(
    torch::Tensor q_in,
    torch::Tensor q_w,
    torch::Tensor q_out,
    double eps_q,
    torch::Tensor kv_in,
    torch::Tensor kv_w,
    torch::Tensor kv_out,
    double eps_kv
) {
    int M = static_cast<int>(q_in.size(0));
    if (M <= 0) return;
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    hipLaunchKernelGGL(
        fused_dual_rms_norm_kernel<0>, dim3(M, 2), dim3(512), 0, stream,
        reinterpret_cast<const uint16_t*>(q_in.data_ptr()), q_in.stride(0),
        reinterpret_cast<const uint16_t*>(q_w.data_ptr()),
        reinterpret_cast<uint16_t*>(q_out.data_ptr()),
        static_cast<int>(q_in.size(1)), static_cast<float>(eps_q),
        reinterpret_cast<const uint16_t*>(kv_in.data_ptr()), kv_in.stride(0),
        reinterpret_cast<const uint16_t*>(kv_w.data_ptr()),
        reinterpret_cast<uint16_t*>(kv_out.data_ptr()),
        static_cast<int>(kv_in.size(1)), static_cast<float>(eps_kv),
        nullptr, nullptr, FP8_E4M3FNUZ_MAX
    );
}

void fused_dual_rms_norm_quant_fp8(
    torch::Tensor q_in,
    torch::Tensor q_w,
    torch::Tensor q_out,
    torch::Tensor q_fp8_out,
    torch::Tensor q_scale_out,
    double eps_q,
    torch::Tensor kv_in,
    torch::Tensor kv_w,
    torch::Tensor kv_out,
    double eps_kv,
    double fp8_max
) {
    int M = static_cast<int>(q_in.size(0));
    int D_q = static_cast<int>(q_in.size(1));
    if (M <= 0) return;
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    if (D_q == 2048) {
        hipLaunchKernelGGL(
            fused_dual_rms_norm_kernel<2>, dim3(M, 2), dim3(512), 0, stream,
            reinterpret_cast<const uint16_t*>(q_in.data_ptr()), q_in.stride(0),
            reinterpret_cast<const uint16_t*>(q_w.data_ptr()),
            reinterpret_cast<uint16_t*>(q_out.data_ptr()),
            D_q, static_cast<float>(eps_q),
            reinterpret_cast<const uint16_t*>(kv_in.data_ptr()), kv_in.stride(0),
            reinterpret_cast<const uint16_t*>(kv_w.data_ptr()),
            reinterpret_cast<uint16_t*>(kv_out.data_ptr()),
            static_cast<int>(kv_in.size(1)), static_cast<float>(eps_kv),
            reinterpret_cast<uint8_t*>(q_fp8_out.data_ptr()),
            q_scale_out.data_ptr<float>(),
            static_cast<float>(fp8_max)
        );
    } else {
        fused_dual_rms_norm(q_in, q_w, q_out, eps_q, kv_in, kv_w, kv_out, eps_kv);
    }
}

void fused_add_rmsnorm_group128_fp8(
    torch::Tensor x,
    torch::Tensor residual,
    torch::Tensor weight,
    torch::Tensor y_bf16,
    torch::Tensor y_fp8,
    torch::Tensor y_scale,
    double eps,
    double fp8_max
) {
    int M = static_cast<int>(x.size(0));
    int D = static_cast<int>(x.size(1));
    if (M <= 0) return;
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    if (D == 6144) {
        hipLaunchKernelGGL(
            fused_add_rmsnorm_group128_fp8_kernel<3>, dim3(M), dim3(1024), 0, stream,
            reinterpret_cast<const uint16_t*>(x.data_ptr()), x.stride(0),
            reinterpret_cast<uint16_t*>(residual.data_ptr()), residual.stride(0),
            reinterpret_cast<const uint16_t*>(weight.data_ptr()),
            reinterpret_cast<uint16_t*>(y_bf16.data_ptr()),
            reinterpret_cast<uint8_t*>(y_fp8.data_ptr()),
            y_scale.data_ptr<float>(),
            D, static_cast<float>(eps), static_cast<float>(fp8_max)
        );
    } else {
        hipLaunchKernelGGL(
            fused_add_rmsnorm_group128_fp8_kernel<0>, dim3(M), dim3(1024), 0, stream,
            reinterpret_cast<const uint16_t*>(x.data_ptr()), x.stride(0),
            reinterpret_cast<uint16_t*>(residual.data_ptr()), residual.stride(0),
            reinterpret_cast<const uint16_t*>(weight.data_ptr()),
            reinterpret_cast<uint16_t*>(y_bf16.data_ptr()),
            reinterpret_cast<uint8_t*>(y_fp8.data_ptr()),
            y_scale.data_ptr<float>(),
            D, static_cast<float>(eps), static_cast<float>(fp8_max)
        );
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_decode_concat_quant_fp8", &fused_decode_concat_quant_fp8,
          "CDNA3 Fused MLA Decode Concat + Static Per-Tensor e4m3fnuz Quant");
    m.def("fused_indexer_qk_prep", &fused_indexer_qk_prep,
          "CDNA3 Fused Indexer Q-RoPE+Quant+Weights & K-LayerNorm+RoPE");
    m.def("fused_dual_rms_norm", &fused_dual_rms_norm,
          "CDNA3 Fused Parallel Dual RMSNorm (q_a_layernorm + kv_a_layernorm)");
    m.def("fused_dual_rms_norm_quant_fp8", &fused_dual_rms_norm_quant_fp8,
          "CDNA3 Fused Parallel Dual RMSNorm + Q Group-128 e4m3fnuz Quant");
    m.def("fused_add_rmsnorm_group128_fp8", &fused_add_rmsnorm_group128_fp8,
          "CDNA3 Fused Residual-Add + RMSNorm + Group-128 e4m3fnuz Quant");
}
