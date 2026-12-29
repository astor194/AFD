/*
 * R20-Opt C: Native Blackwell (sm_100a+) / Hopper CUDA kernels for FFN-side wire glue:
 *   1. `launch_unpack_nvfp4`: FP8_BLK128 wire recv -> NVFP4 E2M1 + UE4M3 block-16 scales +
 *      Top-K routing metadata using hardware `__nv_fp8_e4m3` + sm_100a PTX `cvt.rn.satfinite.e2m1x2.f32`.
 *   2. `launch_pack_combine_fp8`: BF16 reduced_u -> FP8_BLK128 wire send using coalesced uint4
 *      loads/stores, 8-lane sub-warp butterfly amax reduction, and PTX `cvt.rn.satfinite.e4m3x2.f32`.
 */
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

__device__ __forceinline__ uint8_t r20_f32_to_e4m3_hw(float v) {
    float c = fminf(fmaxf(v, -448.0f), 448.0f);
    uint16_t packed;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(packed) : "f"(c), "f"(0.0f));
    return static_cast<uint8_t>(packed & 0xFFu);
}

__device__ __forceinline__ uint16_t r20_f32x2_to_e4m3x2_hw(float v0, float v1) {
    uint16_t packed;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(packed) : "f"(v0), "f"(v1));
    return packed;
}

__device__ __forceinline__ float r20_e4m3_to_f32_hw(uint8_t u) {
    __nv_fp8_e4m3 f8;
    *reinterpret_cast<uint8_t*>(&f8) = u;
    return static_cast<float>(f8);
}

__device__ __forceinline__ uint8_t r20_f32x2_to_e2m1x2_hw(float v0, float v1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint32_t out32 = 0;
    asm("{\n"
        "  .reg .b8 b0;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "  mov.b32 %0, {b0, b0, b0, b0};\n"
        "}\n"
        : "=r"(out32) : "f"(v0), "f"(v1));
    return static_cast<uint8_t>(out32 & 0xFFu);
#else
    auto nib = [](float v) -> uint8_t {
        uint8_t s = (v < 0.0f) ? 8u : 0u;
        float a = fabsf(v);
        uint8_t c = 0u;
        if (a > 0.25f) c = 1u;
        if (a >= 0.75f) c = 2u;
        if (a > 1.25f) c = 3u;
        if (a >= 1.75f) c = 4u;
        if (a > 2.5f) c = 5u;
        if (a >= 3.5f) c = 6u;
        if (a >= 5.0f) c = 7u;
        return s | c;
    };
    return static_cast<uint8_t>(nib(v0) | (nib(v1) << 4));
#endif
}

__global__ void r20_f_unpack_nvfp4_cuda_kernel(
    const uint8_t* __restrict__ recv_buf,
    const int32_t* __restrict__ peer_tokens,
    const int32_t* __restrict__ g2l,
    const float* __restrict__ a1_gscale_ptr,
    uint8_t* __restrict__ out_x_fp4,
    uint8_t* __restrict__ out_x_sf,
    int32_t* __restrict__ out_unique_e,
    float* __restrict__ out_unique_w,
    int32_t* __restrict__ out_peer_off,
    int32_t* __restrict__ out_num_unique,
    int64_t slot_bytes,
    int64_t tok_wire_stride,
    int32_t hidden_size,
    int32_t num_experts,
    int32_t sentinel_slot,
    int32_t A_max,
    int32_t K
) {
    const int u = blockIdx.x;
    const int tid = threadIdx.x;

    __shared__ int32_t s_peer_a;
    __shared__ int32_t s_pos;
    __shared__ int32_t s_found;
    __shared__ float s_gscale;

    if (tid == 0) {
        int32_t acc = 0;
        int32_t found = 0;
        int32_t pa = 0;
        int32_t pos = 0;
        for (int a = 0; a < A_max; ++a) {
            int32_t cnt = peer_tokens[a];
            if (u == 0) out_peer_off[a] = acc;
            if (!found && u >= acc && u < acc + cnt) {
                pa = a;
                pos = u - acc;
                found = 1;
            }
            acc += cnt;
        }
        if (u == 0) out_num_unique[0] = acc;
        s_peer_a = pa;
        s_pos = pos;
        s_found = found;
        s_gscale = a1_gscale_ptr[0];
    }
    __syncthreads();

    if (!s_found) {
        if (tid < K) {
            out_unique_e[static_cast<int64_t>(u) * K + tid] = sentinel_slot;
            out_unique_w[static_cast<int64_t>(u) * K + tid] = 0.0f;
        }
        reinterpret_cast<uint64_t*>(out_x_fp4 + static_cast<int64_t>(u) * (hidden_size >> 1))[tid] = 0ULL;
        out_x_sf[static_cast<int64_t>(u) * (hidden_size >> 4) + tid] = 0u;
        return;
    }

    const uint8_t* src_base = recv_buf + static_cast<int64_t>(s_peer_a) * slot_bytes +
                              static_cast<int64_t>(s_pos) * tok_wire_stride;
    const int num_blk128 = hidden_size >> 7;

    if (tid < K) {
        const int32_t* meta = reinterpret_cast<const int32_t*>(src_base + hidden_size + num_blk128 * 4);
        int32_t eid = meta[1 + tid];
        float w = *reinterpret_cast<const float*>(meta + 1 + K + tid);
        int32_t ls = sentinel_slot;
        if (eid >= 0 && eid < num_experts) {
            int32_t mapped = g2l[eid];
            if (mapped >= 0) ls = mapped;
        }
        out_unique_e[static_cast<int64_t>(u) * K + tid] = ls;
        out_unique_w[static_cast<int64_t>(u) * K + tid] = (ls != sentinel_slot) ? w : 0.0f;
    }

    // 4x uint32_t load handles 4-byte-aligned disp_stride (e.g., 6404 B) safely
    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(src_base + tid * 16);
    uint32_t words[4] = {q32[0], q32[1], q32[2], q32[3]};
    const uint8_t* qb = reinterpret_cast<const uint8_t*>(words);
    float scale_128 = *reinterpret_cast<const float*>(src_base + hidden_size + (tid >> 3) * 4);

    float vals[16];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float v = r20_e4m3_to_f32_hw(qb[i]) * scale_128;
        vals[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }

    float gscale = s_gscale;
    float sf_raw = fmaxf((amax * gscale) * (1.0f / 6.0f), 0.0f);
    uint8_t sf_u8 = r20_f32_to_e4m3_hw(sf_raw);
    float sf_f32 = r20_e4m3_to_f32_hw(sf_u8);
    float inv_q = (sf_f32 > 0.0f) ? (gscale / sf_f32) : 0.0f;

    uint8_t packed[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        packed[i] = r20_f32x2_to_e2m1x2_hw(vals[2 * i] * inv_q, vals[2 * i + 1] * inv_q);
    }
    reinterpret_cast<uint64_t*>(out_x_fp4 + static_cast<int64_t>(u) * (hidden_size >> 1))[tid] =
        *reinterpret_cast<const uint64_t*>(packed);
    out_x_sf[static_cast<int64_t>(u) * (hidden_size >> 4) + tid] = sf_u8;
}

__global__ void r20_f_pack_combine_fp8_cuda_kernel(
    const __nv_bfloat16* __restrict__ reduced_u,
    uint8_t* __restrict__ send_buf,
    const int32_t* __restrict__ peer_tokens,
    int64_t stride_u_row,
    int64_t slot_bytes,
    int64_t tok_wire_stride,
    int32_t hidden_size,
    int32_t A_max
) {
    const int u = blockIdx.x;
    const int tid = threadIdx.x;

    __shared__ int32_t s_peer_a;
    __shared__ int32_t s_pos;
    __shared__ int32_t s_found;

    if (tid == 0) {
        int32_t acc = 0;
        int32_t found = 0;
        int32_t pa = 0;
        int32_t pos = 0;
        for (int a = 0; a < A_max; ++a) {
            int32_t cnt = peer_tokens[a];
            if (!found && u >= acc && u < acc + cnt) {
                pa = a;
                pos = u - acc;
                found = 1;
            }
            acc += cnt;
        }
        s_peer_a = pa;
        s_pos = pos;
        s_found = found;
    }
    __syncthreads();
    if (!s_found) return;

    const __nv_bfloat16* src_row = reduced_u + static_cast<int64_t>(u) * stride_u_row + tid * 16;
    uint4 raw0 = *reinterpret_cast<const uint4*>(src_row);
    uint4 raw1 = *reinterpret_cast<const uint4*>(src_row + 8);
    const __nv_bfloat162* b2_0 = reinterpret_cast<const __nv_bfloat162*>(&raw0);
    const __nv_bfloat162* b2_1 = reinterpret_cast<const __nv_bfloat162*>(&raw1);

    float vals[16];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(b2_0[i]);
        vals[2 * i] = f0.x;
        vals[2 * i + 1] = f0.y;
        amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f1 = __bfloat1622float2(b2_1[i]);
        vals[8 + 2 * i] = f1.x;
        vals[8 + 2 * i + 1] = f1.y;
        amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
    }

    // 8-lane sub-warp butterfly reduction across 128 elements (8 threads * 16 elems)
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));

    float scale = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
    float inv_scale = 1.0f / scale;

    uint16_t out_pairs[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out_pairs[i] = r20_f32x2_to_e4m3x2_hw(vals[2 * i] * inv_scale, vals[2 * i + 1] * inv_scale);
    }

    uint8_t* dst_base = send_buf + static_cast<int64_t>(s_peer_a) * slot_bytes +
                        static_cast<int64_t>(s_pos) * tok_wire_stride;
    *reinterpret_cast<uint4*>(dst_base + tid * 16) = *reinterpret_cast<const uint4*>(out_pairs);
    if ((tid & 7) == 0) {
        *reinterpret_cast<float*>(dst_base + hidden_size + (tid >> 3) * 4) = scale;
    }
}

void launch_unpack_nvfp4(
    torch::Tensor recv_mb, torch::Tensor peer_tokens, torch::Tensor g2l, torch::Tensor a1_gscale,
    torch::Tensor out_x_fp4, torch::Tensor out_x_sf, torch::Tensor out_unique_e, torch::Tensor out_unique_w,
    torch::Tensor out_peer_off, torch::Tensor out_num_unique,
    int64_t slot_bytes, int64_t tok_wire_stride, int64_t hidden_size, int64_t num_experts,
    int64_t sentinel_slot, int64_t U_max, int64_t K
) {
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    int threads = static_cast<int>(hidden_size / 16);
    r20_f_unpack_nvfp4_cuda_kernel<<<static_cast<int>(U_max), threads, 0, stream>>>(
        recv_mb.data_ptr<uint8_t>(), peer_tokens.data_ptr<int32_t>(), g2l.data_ptr<int32_t>(),
        a1_gscale.data_ptr<float>(), out_x_fp4.data_ptr<uint8_t>(), out_x_sf.data_ptr<uint8_t>(),
        out_unique_e.data_ptr<int32_t>(), out_unique_w.data_ptr<float>(),
        out_peer_off.data_ptr<int32_t>(), out_num_unique.data_ptr<int32_t>(),
        slot_bytes, tok_wire_stride, static_cast<int32_t>(hidden_size), static_cast<int32_t>(num_experts),
        static_cast<int32_t>(sentinel_slot), static_cast<int32_t>(peer_tokens.size(0)), static_cast<int32_t>(K)
    );
}

void launch_pack_combine_fp8(
    torch::Tensor reduced_u, torch::Tensor send_mb, torch::Tensor peer_tokens,
    int64_t slot_bytes, int64_t tok_wire_stride, int64_t hidden_size
) {
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    int threads = static_cast<int>(hidden_size / 16);
    r20_f_pack_combine_fp8_cuda_kernel<<<static_cast<int>(reduced_u.size(0)), threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(reduced_u.data_ptr()),
        send_mb.data_ptr<uint8_t>(), peer_tokens.data_ptr<int32_t>(),
        reduced_u.stride(0), slot_bytes, tok_wire_stride,
        static_cast<int32_t>(hidden_size), static_cast<int32_t>(peer_tokens.size(0))
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_unpack_nvfp4", &launch_unpack_nvfp4, "R20-Opt C Blackwell CUDA FP8->NVFP4 unpack");
    m.def("launch_pack_combine_fp8", &launch_pack_combine_fp8, "R20-Opt C Blackwell CUDA BF16->FP8 pack_combine");
}
