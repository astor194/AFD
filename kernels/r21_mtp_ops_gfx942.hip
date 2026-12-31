// R21-Opt 3 Production HIP C++ Kernel for AMD CDNA3 (gfx942)
//   fused_mtp_eh_norm_cat_fp8_kernel:
//     Replaces 5 separate MTP pre-projection kernels:
//       1) positions.unsqueeze(-1) == 0
//       2) torch.where(..., 0, inputs_embeds)
//       3) enorm(inputs_embeds)
//       4) hnorm(previous_hidden_states)
//       5) torch.cat([e, h], dim=-1) + per-token dynamic FP8 quant
//     with a single register-resident CDNA3 HIP kernel using hardware
//     __builtin_amdgcn_cvt_pk_fp8_f32, feeding directly into
//     aiter.gemm_a8w8_bpreshuffle for FP8 eh_proj.

#include <hip/hip_runtime.h>
#include <c10/hip/HIPStream.h>
#include <torch/extension.h>
#include <cstdint>
#include <cmath>

namespace {

static constexpr float FP8_E4M3FNUZ_MAX = 240.0f;

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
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

// Fast register-resident specialization for H = 6144 (h4 = 1536 = 512 * 3).
// Each thread holds 12 e-values and 12 h-values in registers: single HBM read, single HBM write.
__global__ __launch_bounds__(512)
void fused_mtp_eh_norm_cat_fp8_6144_kernel(
    const uint16_t* __restrict__ e_ptr,
    int64_t se0,
    const uint16_t* __restrict__ h_ptr,
    int64_t sh0,
    const void* __restrict__ pos_ptr,
    bool pos_is_i32,
    const uint16_t* __restrict__ we_ptr,
    const uint16_t* __restrict__ wh_ptr,
    uint8_t* __restrict__ out_fp8_ptr,
    float* __restrict__ out_scale_ptr,
    float eps_e,
    float eps_h
) {
    constexpr int H = 6144;
    constexpr int H4 = H / 4;  // 1536
    constexpr int WAVES = 8;   // 512 / 64

    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lane = tid & 63;

    const bool is_pos0 = pos_is_i32
        ? (reinterpret_cast<const int32_t*>(pos_ptr)[m] == 0)
        : (reinterpret_cast<const int64_t*>(pos_ptr)[m] == 0);

    const ushort4* e_row = reinterpret_cast<const ushort4*>(e_ptr + (int64_t)m * se0);
    const ushort4* h_row = reinterpret_cast<const ushort4*>(h_ptr + (int64_t)m * sh0);
    const ushort4* we_vec = reinterpret_cast<const ushort4*>(we_ptr);
    const ushort4* wh_vec = reinterpret_cast<const ushort4*>(wh_ptr);
    uint32_t* out_row = reinterpret_cast<uint32_t*>(out_fp8_ptr + (int64_t)m * (2 * H));

    float ev[3][4];
    float hv[3][4];
    float sum_e = 0.0f;
    float sum_h = 0.0f;

    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int idx = tid + k * 512;
        if (is_pos0) {
            ev[k][0] = 0.0f; ev[k][1] = 0.0f; ev[k][2] = 0.0f; ev[k][3] = 0.0f;
        } else {
            ushort4 ve = e_row[idx];
            ev[k][0] = bf16_to_f32(ve.x);
            ev[k][1] = bf16_to_f32(ve.y);
            ev[k][2] = bf16_to_f32(ve.z);
            ev[k][3] = bf16_to_f32(ve.w);
            sum_e += ev[k][0] * ev[k][0] + ev[k][1] * ev[k][1]
                   + ev[k][2] * ev[k][2] + ev[k][3] * ev[k][3];
        }
        ushort4 vh = h_row[idx];
        hv[k][0] = bf16_to_f32(vh.x);
        hv[k][1] = bf16_to_f32(vh.y);
        hv[k][2] = bf16_to_f32(vh.z);
        hv[k][3] = bf16_to_f32(vh.w);
        sum_h += hv[k][0] * hv[k][0] + hv[k][1] * hv[k][1]
               + hv[k][2] * hv[k][2] + hv[k][3] * hv[k][3];
    }

    sum_e = wave64_reduce_sum(sum_e);
    sum_h = wave64_reduce_sum(sum_h);

    __shared__ float smem_e[WAVES];
    __shared__ float smem_h[WAVES];
    __shared__ float smem_max[WAVES];

    if (lane == 0) {
        smem_e[wid] = sum_e;
        smem_h[wid] = sum_h;
    }
    __syncthreads();

    float tot_e = 0.0f;
    float tot_h = 0.0f;
    #pragma unroll
    for (int w = 0; w < WAVES; ++w) {
        tot_e += smem_e[w];
        tot_h += smem_h[w];
    }

    const float inv_rms_e = is_pos0 ? 0.0f : rsqrtf(tot_e * (1.0f / static_cast<float>(H)) + eps_e);
    const float inv_rms_h = rsqrtf(tot_h * (1.0f / static_cast<float>(H)) + eps_h);

    float local_max = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int idx = tid + k * 512;
        if (!is_pos0) {
            ushort4 we = we_vec[idx];
            ev[k][0] *= inv_rms_e * bf16_to_f32(we.x);
            ev[k][1] *= inv_rms_e * bf16_to_f32(we.y);
            ev[k][2] *= inv_rms_e * bf16_to_f32(we.z);
            ev[k][3] *= inv_rms_e * bf16_to_f32(we.w);
            local_max = fmaxf(local_max, fabsf(ev[k][0]));
            local_max = fmaxf(local_max, fabsf(ev[k][1]));
            local_max = fmaxf(local_max, fabsf(ev[k][2]));
            local_max = fmaxf(local_max, fabsf(ev[k][3]));
        }
        ushort4 wh = wh_vec[idx];
        hv[k][0] *= inv_rms_h * bf16_to_f32(wh.x);
        hv[k][1] *= inv_rms_h * bf16_to_f32(wh.y);
        hv[k][2] *= inv_rms_h * bf16_to_f32(wh.z);
        hv[k][3] *= inv_rms_h * bf16_to_f32(wh.w);
        local_max = fmaxf(local_max, fabsf(hv[k][0]));
        local_max = fmaxf(local_max, fabsf(hv[k][1]));
        local_max = fmaxf(local_max, fabsf(hv[k][2]));
        local_max = fmaxf(local_max, fabsf(hv[k][3]));
    }

    local_max = wave64_reduce_max(local_max);
    if (lane == 0) {
        smem_max[wid] = local_max;
    }
    __syncthreads();

    float row_max = 0.0f;
    #pragma unroll
    for (int w = 0; w < WAVES; ++w) {
        row_max = fmaxf(row_max, smem_max[w]);
    }

    const float scale = fmaxf(row_max, 1e-12f) / FP8_E4M3FNUZ_MAX;
    const float inv_scale = 1.0f / scale;
    if (tid == 0) {
        out_scale_ptr[m] = scale;
    }

    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int idx = tid + k * 512;
        out_row[idx] = is_pos0
            ? 0u
            : pack4_f32_to_e4m3fnuz(
                ev[k][0] * inv_scale,
                ev[k][1] * inv_scale,
                ev[k][2] * inv_scale,
                ev[k][3] * inv_scale
            );
        out_row[H4 + idx] = pack4_f32_to_e4m3fnuz(
            hv[k][0] * inv_scale,
            hv[k][1] * inv_scale,
            hv[k][2] * inv_scale,
            hv[k][3] * inv_scale
        );
    }
}

// Generic fallback for any H % 4 == 0
__global__ __launch_bounds__(512)
void fused_mtp_eh_norm_cat_fp8_generic_kernel(
    const uint16_t* __restrict__ e_ptr,
    int64_t se0,
    const uint16_t* __restrict__ h_ptr,
    int64_t sh0,
    const void* __restrict__ pos_ptr,
    bool pos_is_i32,
    const uint16_t* __restrict__ we_ptr,
    const uint16_t* __restrict__ wh_ptr,
    uint8_t* __restrict__ out_fp8_ptr,
    float* __restrict__ out_scale_ptr,
    int H,
    float eps_e,
    float eps_h
) {
    constexpr int WAVES = 8;
    const int H4 = H >> 2;
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lane = tid & 63;

    const bool is_pos0 = pos_is_i32
        ? (reinterpret_cast<const int32_t*>(pos_ptr)[m] == 0)
        : (reinterpret_cast<const int64_t*>(pos_ptr)[m] == 0);

    const ushort4* e_row = reinterpret_cast<const ushort4*>(e_ptr + (int64_t)m * se0);
    const ushort4* h_row = reinterpret_cast<const ushort4*>(h_ptr + (int64_t)m * sh0);
    const ushort4* we_vec = reinterpret_cast<const ushort4*>(we_ptr);
    const ushort4* wh_vec = reinterpret_cast<const ushort4*>(wh_ptr);
    uint32_t* out_row = reinterpret_cast<uint32_t*>(out_fp8_ptr + (int64_t)m * (2 * H));

    float sum_e = 0.0f;
    float sum_h = 0.0f;
    for (int idx = tid; idx < H4; idx += 512) {
        if (!is_pos0) {
            ushort4 ve = e_row[idx];
            float f0 = bf16_to_f32(ve.x), f1 = bf16_to_f32(ve.y);
            float f2 = bf16_to_f32(ve.z), f3 = bf16_to_f32(ve.w);
            sum_e += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
        }
        ushort4 vh = h_row[idx];
        float g0 = bf16_to_f32(vh.x), g1 = bf16_to_f32(vh.y);
        float g2 = bf16_to_f32(vh.z), g3 = bf16_to_f32(vh.w);
        sum_h += g0 * g0 + g1 * g1 + g2 * g2 + g3 * g3;
    }

    sum_e = wave64_reduce_sum(sum_e);
    sum_h = wave64_reduce_sum(sum_h);

    __shared__ float smem_e[WAVES];
    __shared__ float smem_h[WAVES];
    __shared__ float smem_max[WAVES];
    if (lane == 0) {
        smem_e[wid] = sum_e;
        smem_h[wid] = sum_h;
    }
    __syncthreads();

    float tot_e = 0.0f, tot_h = 0.0f;
    #pragma unroll
    for (int w = 0; w < WAVES; ++w) {
        tot_e += smem_e[w];
        tot_h += smem_h[w];
    }

    const float inv_rms_e = is_pos0 ? 0.0f : rsqrtf(tot_e / static_cast<float>(H) + eps_e);
    const float inv_rms_h = rsqrtf(tot_h / static_cast<float>(H) + eps_h);

    float local_max = 0.0f;
    for (int idx = tid; idx < H4; idx += 512) {
        if (!is_pos0) {
            ushort4 ve = e_row[idx];
            ushort4 we = we_vec[idx];
            local_max = fmaxf(local_max, fabsf(bf16_to_f32(ve.x) * inv_rms_e * bf16_to_f32(we.x)));
            local_max = fmaxf(local_max, fabsf(bf16_to_f32(ve.y) * inv_rms_e * bf16_to_f32(we.y)));
            local_max = fmaxf(local_max, fabsf(bf16_to_f32(ve.z) * inv_rms_e * bf16_to_f32(we.z)));
            local_max = fmaxf(local_max, fabsf(bf16_to_f32(ve.w) * inv_rms_e * bf16_to_f32(we.w)));
        }
        ushort4 vh = h_row[idx];
        ushort4 wh = wh_vec[idx];
        local_max = fmaxf(local_max, fabsf(bf16_to_f32(vh.x) * inv_rms_h * bf16_to_f32(wh.x)));
        local_max = fmaxf(local_max, fabsf(bf16_to_f32(vh.y) * inv_rms_h * bf16_to_f32(wh.y)));
        local_max = fmaxf(local_max, fabsf(bf16_to_f32(vh.z) * inv_rms_h * bf16_to_f32(wh.z)));
        local_max = fmaxf(local_max, fabsf(bf16_to_f32(vh.w) * inv_rms_h * bf16_to_f32(wh.w)));
    }

    local_max = wave64_reduce_max(local_max);
    if (lane == 0) {
        smem_max[wid] = local_max;
    }
    __syncthreads();

    float row_max = 0.0f;
    #pragma unroll
    for (int w = 0; w < WAVES; ++w) {
        row_max = fmaxf(row_max, smem_max[w]);
    }
    const float scale = fmaxf(row_max, 1e-12f) / FP8_E4M3FNUZ_MAX;
    const float inv_scale = 1.0f / scale;
    if (tid == 0) {
        out_scale_ptr[m] = scale;
    }

    for (int idx = tid; idx < H4; idx += 512) {
        if (is_pos0) {
            out_row[idx] = 0u;
        } else {
            ushort4 ve = e_row[idx];
            ushort4 we = we_vec[idx];
            out_row[idx] = pack4_f32_to_e4m3fnuz(
                bf16_to_f32(ve.x) * inv_rms_e * bf16_to_f32(we.x) * inv_scale,
                bf16_to_f32(ve.y) * inv_rms_e * bf16_to_f32(we.y) * inv_scale,
                bf16_to_f32(ve.z) * inv_rms_e * bf16_to_f32(we.z) * inv_scale,
                bf16_to_f32(ve.w) * inv_rms_e * bf16_to_f32(we.w) * inv_scale
            );
        }
        ushort4 vh = h_row[idx];
        ushort4 wh = wh_vec[idx];
        out_row[H4 + idx] = pack4_f32_to_e4m3fnuz(
            bf16_to_f32(vh.x) * inv_rms_h * bf16_to_f32(wh.x) * inv_scale,
            bf16_to_f32(vh.y) * inv_rms_h * bf16_to_f32(wh.y) * inv_scale,
            bf16_to_f32(vh.z) * inv_rms_h * bf16_to_f32(wh.z) * inv_scale,
            bf16_to_f32(vh.w) * inv_rms_h * bf16_to_f32(wh.w) * inv_scale
        );
    }
}

}  // namespace

void fused_mtp_eh_norm_cat_fp8(
    torch::Tensor inputs_embeds,
    torch::Tensor prev_hidden,
    torch::Tensor positions,
    torch::Tensor enorm_w,
    torch::Tensor hnorm_w,
    torch::Tensor out_fp8,
    torch::Tensor out_scale,
    double eps_e,
    double eps_h
) {
    int M = static_cast<int>(inputs_embeds.size(0));
    int H = static_cast<int>(inputs_embeds.size(1));
    if (M <= 0 || H <= 0) return;
    bool pos_is_i32 = (positions.scalar_type() == torch::kInt32);
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();

    if (H == 6144) {
        hipLaunchKernelGGL(
            fused_mtp_eh_norm_cat_fp8_6144_kernel, dim3(M), dim3(512), 0, stream,
            reinterpret_cast<const uint16_t*>(inputs_embeds.data_ptr()), inputs_embeds.stride(0),
            reinterpret_cast<const uint16_t*>(prev_hidden.data_ptr()), prev_hidden.stride(0),
            positions.data_ptr(), pos_is_i32,
            reinterpret_cast<const uint16_t*>(enorm_w.data_ptr()),
            reinterpret_cast<const uint16_t*>(hnorm_w.data_ptr()),
            reinterpret_cast<uint8_t*>(out_fp8.data_ptr()),
            out_scale.data_ptr<float>(),
            static_cast<float>(eps_e), static_cast<float>(eps_h)
        );
    } else {
        hipLaunchKernelGGL(
            fused_mtp_eh_norm_cat_fp8_generic_kernel, dim3(M), dim3(512), 0, stream,
            reinterpret_cast<const uint16_t*>(inputs_embeds.data_ptr()), inputs_embeds.stride(0),
            reinterpret_cast<const uint16_t*>(prev_hidden.data_ptr()), prev_hidden.stride(0),
            positions.data_ptr(), pos_is_i32,
            reinterpret_cast<const uint16_t*>(enorm_w.data_ptr()),
            reinterpret_cast<const uint16_t*>(hnorm_w.data_ptr()),
            reinterpret_cast<uint8_t*>(out_fp8.data_ptr()),
            out_scale.data_ptr<float>(),
            H, static_cast<float>(eps_e), static_cast<float>(eps_h)
        );
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_mtp_eh_norm_cat_fp8", &fused_mtp_eh_norm_cat_fp8,
          "CDNA3 Fused MTP where(pos==0) + enorm + hnorm + cat + per-token e4m3fnuz quant");
}
