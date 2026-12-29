/*
 * R20-Opt A: Native CUDA (sm_80+/sm_100a) & ROCm HIP (gfx942+) lockless PCIe handshake kernels
 * for XMesh mapped-host doorbell (`xmesh_doorbell_slot_t`) and recv-ready (`xmesh_recv_ready_slot_t`).
 *
 * Replaces Triton's 1-thread serial loop of `1 + 1 + NUM_PEERS` PCIe system-scope atomics with:
 *   - Wait spin: single-lane system-scope acquire load (`ld.acquire.sys` / `__hip_atomic_load`)
 *     without PCIe AtomicOp RMW cache-line thrashing.
 *   - Wait exit: warp/wavefront-coalesced parallel system-scope read of `matched_layer_id` +
 *     `peer_tokens[0..num_peers-1]`.
 *   - Doorbell: warp/wavefront-coalesced parallel writes + all-lane `__threadfence_system()` +
 *     `__syncthreads()` + posted system-scope release store (`st.release.sys` / `__hip_atomic_store`).
 */
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>

#ifdef __HIP_PLATFORM_AMD__
#include <hip/hip_runtime.h>
__device__ __forceinline__ uint32_t xmesh_ld_acq_sys_u32(const uint32_t* p) {
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ uint32_t xmesh_ld_rlx_sys_u32(const uint32_t* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void xmesh_st_rel_sys_u32(uint32_t* p, uint32_t v) {
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void xmesh_spin_pause() {
    __builtin_amdgcn_s_sleep(1);
}
#else
#include <cuda_runtime.h>
__device__ __forceinline__ uint32_t xmesh_ld_acq_sys_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint32_t xmesh_ld_rlx_sys_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void xmesh_st_rel_sys_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void xmesh_spin_pause() {
#if __CUDA_ARCH__ >= 700
    __nanosleep(64);
#endif
}
#endif

__global__ void xmesh_wait_ready_native_kernel(
    const int64_t* __restrict__ rf_addr_ptr,
    int32_t* __restrict__ expected_seq_ptr,
    int32_t* __restrict__ out_peer_tokens_ptr,
    int32_t* __restrict__ out_error_ptr,
    int32_t* __restrict__ out_layer_ptr,
    int32_t num_peers
) {
    const int tid = threadIdx.x;
    uint32_t* rf_u32 = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(*rf_addr_ptr));
    __shared__ uint32_t s_cur;
    __shared__ uint32_t s_exp;

    if (tid == 0) {
        uint32_t exp = static_cast<uint32_t>(*expected_seq_ptr);
        uint32_t cur = xmesh_ld_acq_sys_u32(rf_u32);
        while (cur < exp) {
            xmesh_spin_pause();
            cur = xmesh_ld_acq_sys_u32(rf_u32);
        }
        s_cur = cur;
        s_exp = exp;
    }
    __syncthreads();

    uint32_t cur = s_cur;
    if (cur >= 0x3FFFFFFFu) {
        if (tid == 0) {
            int32_t err = static_cast<int32_t>(xmesh_ld_rlx_sys_u32(rf_u32 + 66));
            *out_layer_ptr = 0;
            *out_error_ptr = err;
        }
        if (tid < num_peers) {
            out_peer_tokens_ptr[tid] = 0;
        }
    } else {
        if (tid < num_peers) {
            uint32_t tok = xmesh_ld_rlx_sys_u32(rf_u32 + 2 + tid);
            out_peer_tokens_ptr[tid] = static_cast<int32_t>(tok);
        } else if (tid == num_peers) {
            uint32_t ml = xmesh_ld_rlx_sys_u32(rf_u32 + 1);
            *out_layer_ptr = static_cast<int32_t>(ml);
            *out_error_ptr = 0;
            *expected_seq_ptr = static_cast<int32_t>(s_exp + 1u);
        }
    }
}

__global__ void xmesh_ring_doorbell_native_kernel(
    const int64_t* __restrict__ db_addr_ptr,
    int32_t* __restrict__ peer_tokens_ptr,
    const int64_t* __restrict__ peer_nbytes_ptr,
    int32_t* __restrict__ seq_counter_ptr,
    uint32_t op_type,
    uint32_t mb_id,
    uint32_t layer_id,
    uint32_t wire_dtype,
    int32_t num_peers,
    uint64_t tok_wire_stride,
    int32_t zero_peer_tokens
) {
    const int tid = threadIdx.x;
    uint32_t* db_u32 = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(*db_addr_ptr));

    if (tid == 0) {
        db_u32[1] = op_type;
        db_u32[2] = mb_id;
        db_u32[3] = layer_id;
        db_u32[4] = wire_dtype;
    }
    if (tid < num_peers) {
        uint32_t tok = static_cast<uint32_t>(peer_tokens_ptr[tid]);
        db_u32[5 + tid] = tok;
        uint64_t nb = (tok_wire_stride > 0)
            ? (static_cast<uint64_t>(tok) * tok_wire_stride)
            : static_cast<uint64_t>(peer_nbytes_ptr[tid]);
        uint64_t* nb_ptr = reinterpret_cast<uint64_t*>(db_u32 + 70);
        nb_ptr[tid] = nb;
        if (zero_peer_tokens) {
            peer_tokens_ptr[tid] = 0;
        }
    }
    // Every lane flushes its mapped-host PCIe writes to system scope before CTA barrier + release store
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        uint32_t next_seq = static_cast<uint32_t>(*seq_counter_ptr) + 1u;
        *seq_counter_ptr = static_cast<int32_t>(next_seq);
        xmesh_st_rel_sys_u32(db_u32, next_seq);
    }
}

void launch_wait_ready(
    torch::Tensor rf_addr,
    torch::Tensor expected_seq,
    torch::Tensor out_peer_tokens,
    torch::Tensor out_error,
    torch::Tensor out_layer,
    int64_t num_peers
) {
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    // Need num_peers + 1 threads (lane num_peers reads matched_layer_id)
    int threads = (num_peers < 32) ? 32 : ((num_peers < 64) ? 64 : 128);
    xmesh_wait_ready_native_kernel<<<1, threads, 0, stream>>>(
        rf_addr.data_ptr<int64_t>(),
        expected_seq.data_ptr<int32_t>(),
        out_peer_tokens.data_ptr<int32_t>(),
        out_error.data_ptr<int32_t>(),
        out_layer.data_ptr<int32_t>(),
        static_cast<int32_t>(num_peers)
    );
}

void launch_ring_doorbell(
    torch::Tensor db_addr,
    torch::Tensor peer_tokens,
    torch::Tensor peer_nbytes,
    torch::Tensor seq_counter,
    int64_t op_type,
    int64_t mb_id,
    int64_t layer_id,
    int64_t wire_dtype,
    int64_t num_peers,
    int64_t tok_wire_stride,
    bool zero_peer_tokens
) {
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    int threads = (num_peers <= 32) ? 32 : 64;
    xmesh_ring_doorbell_native_kernel<<<1, threads, 0, stream>>>(
        db_addr.data_ptr<int64_t>(),
        peer_tokens.data_ptr<int32_t>(),
        peer_nbytes.data_ptr<int64_t>(),
        seq_counter.data_ptr<int32_t>(),
        static_cast<uint32_t>(op_type),
        static_cast<uint32_t>(mb_id),
        static_cast<uint32_t>(layer_id),
        static_cast<uint32_t>(wire_dtype),
        static_cast<int32_t>(num_peers),
        static_cast<uint64_t>(tok_wire_stride),
        zero_peer_tokens ? 1 : 0
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_wait_ready", &launch_wait_ready, "Native CUDA/HIP lockless PCIe wait_ready");
    m.def("launch_ring_doorbell", &launch_ring_doorbell, "Native CUDA/HIP lockless PCIe ring_doorbell");
}
