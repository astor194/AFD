#ifndef XMESH_IBVERBS_H
#define XMESH_IBVERBS_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* MR registration modes */
#define XMESH_MR_AUTO         0
#define XMESH_MR_GPUDIRECT    1
#define XMESH_MR_PINNED_HOST  2

/* Operation phases encoded into 32-bit immediate data */
#define XMESH_OP_DISPATCH     0
#define XMESH_OP_COMBINE      1

/* Rail selection policies */
#define XMESH_RAIL_HASH       0
#define XMESH_RAIL_STRIPE     1
#define XMESH_RAIL_AUTO       2

/* Wire protocol dtype modes (v2) */
#define XMESH_WIRE_BF16       0
#define XMESH_WIRE_FP8_BLK128 1
#define XMESH_FP8_BLOCK_SIZE  128

/* Error codes */
#define XMESH_OK              0
#define XMESH_ERR_INVAL      -22
#define XMESH_ERR_NOMEM      -12
#define XMESH_ERR_IO         -5
#define XMESH_ERR_TIMEOUT    -110
#define XMESH_ERR_NODEV      -19

/* Limits */
#define XMESH_MAX_RAILS          16
#define XMESH_MAX_MB             8
#define XMESH_MAX_LAYER_ID       511
#define XMESH_MAX_TOKEN_CNT      ((1u << 18) - 1u) /* 262143 */
#define XMESH_DEV_NAME_LEN       64
#define XMESH_MAX_DOORBELL_PEERS 64
#define XMESH_DEFAULT_RING_SLOTS 128
#define XMESH_MAX_RING_SLOTS     512
#define XMESH_DEFAULT_WATCHDOG_MS 50
#define XMESH_INLINE_THRESHOLD   256
#define XMESH_FAULT_READY_SEQ    0x3FFFFFFFu

/*
 * 32-bit Immediate Data layout (wire: network byte order via htonl/ntohl):
 *   [31]    op_type     : 1 bit  (0=DISPATCH, 1=COMBINE)
 *   [30]    is_striped  : 1 bit  (0=single rail / 1 CQE, 1=all rails / R CQEs)
 *   [29:27] mb_id       : 3 bits (0..7)
 *   [26:18] layer_id    : 9 bits (0..511)
 *   [17:0]  token_count : 18 bits (0..262143)
 */
static inline uint32_t xmesh_pack_imm(
    uint32_t op_type,
    uint32_t is_striped,
    uint32_t mb_id,
    uint32_t layer_id,
    uint32_t token_count) {
    return ((op_type & 0x1u) << 31) |
           ((is_striped & 0x1u) << 30) |
           ((mb_id & 0x7u) << 27) |
           ((layer_id & 0x1FFu) << 18) |
           (token_count & 0x3FFFFu);
}

static inline void xmesh_unpack_imm(
    uint32_t imm,
    uint32_t* op_type,
    uint32_t* is_striped,
    uint32_t* mb_id,
    uint32_t* layer_id,
    uint32_t* token_count) {
    if (op_type)     *op_type     = (imm >> 31) & 0x1u;
    if (is_striped)  *is_striped  = (imm >> 30) & 0x1u;
    if (mb_id)       *mb_id       = (imm >> 27) & 0x7u;
    if (layer_id)    *layer_id    = (imm >> 18) & 0x1FFu;
    if (token_count) *token_count = imm & 0x3FFFFu;
}

/*
 * Exact wire bytes per token for a given wire_dtype, hidden_size, and metadata bytes/token:
 *   - XMESH_WIRE_BF16:       hidden_size * 2 + meta_bytes_per_token
 *   - XMESH_WIRE_FP8_BLK128: hidden_size * 1 + ceil(hidden_size / 128) * 4 + meta_bytes_per_token
 * Example (GLM-5.3 hidden_size=6144, dispatch meta=68B, combine meta=0B):
 *   - Dispatch BF16: 12,356 B/tok -> FP8_BLK128: 6,404 B/tok (-48.2%)
 *   - Combine  BF16: 12,288 B/tok -> FP8_BLK128: 6,336 B/tok (-48.4%)
 */
static inline uint64_t xmesh_wire_bytes_per_token(
    uint32_t wire_dtype,
    uint32_t hidden_size,
    uint32_t meta_bytes_per_token) {
    uint64_t act_bytes = 0;
    if (wire_dtype == XMESH_WIRE_FP8_BLK128) {
        uint64_t num_blocks = ((uint64_t)hidden_size + XMESH_FP8_BLOCK_SIZE - 1u) / XMESH_FP8_BLOCK_SIZE;
        act_bytes = (uint64_t)hidden_size + num_blocks * 4ULL;
    } else {
        act_bytes = (uint64_t)hidden_size * 2ULL;
    }
    return act_bytes + (uint64_t)meta_bytes_per_token;
}

typedef struct xmesh_rail_endpoint {
    char     dev_name[XMESH_DEV_NAME_LEN];
    uint16_t lid;
    uint8_t  gid[16];
    uint32_t qpn;
    uint32_t psn;
    uint32_t recv_rkey;
    uint64_t recv_addr;
    uint64_t slot_bytes;       /* remote node's slot_bytes for asymmetric M-to-N offset */
    uint32_t num_peers;        /* remote node's num_peers for asymmetric M-to-N offset */
    uint32_t max_microbatches; /* remote node's max_microbatches */
    uint8_t  port_num;
    uint8_t  link_layer;       /* 1=IB, 2=Ethernet/RoCE */
    uint8_t  active_mtu;       /* enum ibv_mtu */
    uint8_t  reserved[5];
} xmesh_rail_endpoint_t;

typedef struct xmesh_config {
    int32_t  local_global_rank;
    int32_t  num_peers;
    int32_t  num_rails;
    int32_t  max_microbatches;   /* 1..8 */
    uint64_t slot_bytes;         /* bytes per (op, mb, peer) slot */
    int32_t  rail_mode;          /* XMESH_RAIL_{HASH,STRIPE,AUTO} */
    uint64_t stripe_threshold;   /* bytes threshold for XMESH_RAIL_AUTO */
    int32_t  port_num;           /* default 1 */
    int32_t  gid_index;          /* default 0 for IB */
    int32_t  use_grh;            /* 0 for IB LID, 1 for GRH/RoCE */
    int32_t  cq_depth;           /* default 4096 */
    int32_t  sq_depth;           /* default 512 */
    int32_t  rx_depth;           /* default 512 */
    const char* dev_names_csv;   /* e.g. "ib7s400p0,ib7s400p1,..." */
} xmesh_config_t;

typedef struct xmesh_stats {
    uint64_t dispatch_posts;
    uint64_t combine_posts;
    uint64_t dispatch_bytes;
    uint64_t combine_bytes;
    uint64_t cq_polls;
    uint64_t cq_completions_recv;
    uint64_t cq_completions_send;
    uint64_t rx_reposts;
} xmesh_stats_t;

/*
 * Graph-capturable doorbell descriptor placed in pinned, GPU-mapped host memory (64B aligned).
 */
typedef struct __attribute__((aligned(64))) xmesh_doorbell_slot {
    volatile uint32_t go_seq;            /* GPU writes monotonic seq after writing send_buf */
    uint32_t          op_type;           /* 0=DISPATCH, 1=COMBINE */
    uint32_t          mb_id;             /* 0..XMESH_MAX_MB-1 */
    uint32_t          layer_id;          /* 0..511 */
    uint32_t          wire_dtype;        /* 0=BF16, 1=FP8_E4M3FN_BLK128 */
    uint32_t          peer_tokens[XMESH_MAX_DOORBELL_PEERS]; /* filled by GPU pack kernel, zero host sync */
    uint32_t          _pad0;             /* explicit 8-byte alignment padding */
    uint64_t          peer_nbytes[XMESH_MAX_DOORBELL_PEERS]; /* payload byte count per peer */
} xmesh_doorbell_slot_t;

/*
 * Graph-capturable receive readiness descriptor placed in pinned, GPU-mapped host memory (64B aligned).
 */
typedef struct __attribute__((aligned(64))) xmesh_recv_ready_slot {
    volatile uint32_t ready_seq;         /* C++ proxy thread writes monotonic seq after all peer CQEs */
    uint32_t          matched_layer_id;
    uint32_t          peer_tokens[XMESH_MAX_DOORBELL_PEERS]; /* read directly by GPU unpack kernel */
    volatile int32_t  error_code;        /* non-zero triggers fast-fail circuit breaker (M4) */
} xmesh_recv_ready_slot_t;

/*
 * Extended v2 proxy telemetry (optional query via xmesh_get_v2_stats).
 */
typedef struct xmesh_v2_stats {
    uint64_t proxy_doorbell_ops;
    uint64_t proxy_inline_posts;
    uint64_t proxy_chained_batches;
    uint64_t proxy_ready_wakeups;
    uint64_t proxy_watchdog_trips;
    uint64_t proxy_async_faults;
} xmesh_v2_stats_t;

typedef struct xmesh_ctx xmesh_ctx_t;

/*
 * Discover available active IB/RDMA devices.
 * Writes comma-separated active device names into out_buf.
 * Returns number of active devices found (>=0), or negative error code.
 */
int xmesh_list_devices(char* out_buf, size_t buf_len, int active_only);

/*
 * Create xmesh context, open IB devices, allocate PDs and CQs.
 * Does NOT allocate or register ring buffers yet.
 */
int xmesh_create(const xmesh_config_t* cfg, xmesh_ctx_t** out_ctx);

/*
 * Create an in-memory mock xmesh context (no IB hardware required; works on macOS & Linux).
 * Supports xmesh_start_graph_proxy, million-op loopback stress, and watchdog fault injection.
 */
int xmesh_create_mock(const xmesh_config_t* cfg, xmesh_ctx_t** out_ctx);

/*
 * Probe whether ibv_reg_mr succeeds on a GPU device pointer across all open rails.
 * Returns 1 if GPUDirect MR succeeds on all rails, 0 if fallback to pinned host is needed,
 * or negative error code on invalid arguments.
 */
int xmesh_probe_gpu_mr(xmesh_ctx_t* ctx, void* gpu_ptr, size_t size_bytes);

/*
 * Register pre-allocated Send and Recv ring buffers across all open rails.
 * send_ptr / recv_ptr can be GPU HBM pointers (GPUDirect) or pinned host pointers.
 * Required size:
 *   send_bytes >= max_microbatches * num_peers * slot_bytes
 *   recv_bytes >= 2 * max_microbatches * num_peers * slot_bytes
 */
int xmesh_register_buffers(
    xmesh_ctx_t* ctx,
    void* send_ptr,
    uint64_t send_bytes,
    void* recv_ptr,
    uint64_t recv_bytes,
    int32_t mr_mode);

/*
 * Allocate and register page-aligned mlock'd host buffers internally (for pinned host mode).
 * Out pointers let Python wrap them or copy to/from GPU tensors.
 */
int xmesh_alloc_pinned_buffers(
    xmesh_ctx_t* ctx,
    void** out_send_ptr,
    uint64_t* out_send_bytes,
    void** out_recv_ptr,
    uint64_t* out_recv_bytes);

/*
 * Create QPs for all (peer_idx, rail_idx) pairs (RESET -> INIT) and fill local endpoint info
 * for handshake exchange.
 * local_eps must have size >= num_peers * num_rails (indexed as peer_idx * num_rails + rail_idx).
 */
int xmesh_init_endpoints(
    xmesh_ctx_t* ctx,
    const int32_t* peer_global_ranks,
    const int32_t* my_index_on_peers,
    xmesh_rail_endpoint_t* local_eps);

/*
 * Connect all QPs using remote endpoint info from handshake (INIT -> RTR -> pre-post RX -> RTS).
 * remote_eps must have size >= num_peers * num_rails (indexed as peer_idx * num_rails + rail_idx).
 */
int xmesh_connect_endpoints(
    xmesh_ctx_t* ctx,
    const xmesh_rail_endpoint_t* remote_eps);

/*
 * Compute byte offset inside Send Ring Buffer for (mb_id, peer_idx).
 */
static inline uint64_t xmesh_send_slot_offset(
    int32_t num_peers,
    uint64_t slot_bytes,
    int32_t mb_id,
    int32_t peer_idx) {
    return ((uint64_t)mb_id * (uint64_t)num_peers + (uint64_t)peer_idx) * slot_bytes;
}

/*
 * Compute byte offset inside Recv Ring Buffer for (op_type, mb_id, sender_peer_idx).
 */
static inline uint64_t xmesh_recv_slot_offset(
    int32_t max_microbatches,
    int32_t num_peers,
    uint64_t slot_bytes,
    int32_t op_type,
    int32_t mb_id,
    int32_t sender_peer_idx) {
    return (((uint64_t)op_type * (uint64_t)max_microbatches + (uint64_t)mb_id) *
            (uint64_t)num_peers + (uint64_t)sender_peer_idx) * slot_bytes;
}

/*
 * Post async RDMA_WRITE_WITH_IMM to a single peer from send_buf + send_slot_offset(mb_id, peer_idx).
 * Before reusing send_slot(mb_id, peer_idx), ensures any prior in-flight send on that slot completed.
 */
int xmesh_post_send_peer(
    xmesh_ctx_t* ctx,
    int32_t op_type,
    int32_t mb_id,
    int32_t layer_id,
    int32_t peer_idx,
    uint64_t nbytes,
    uint32_t token_count);

/*
 * Post async RDMA_WRITE_WITH_IMM to all peers in a single call.
 * peer_nbytes[p] and peer_token_counts[p] have length num_peers.
 */
int xmesh_post_send_all(
    xmesh_ctx_t* ctx,
    int32_t op_type,
    int32_t mb_id,
    int32_t layer_id,
    const uint64_t* peer_nbytes,
    const uint32_t* peer_token_counts);

/*
 * Busy-poll recv CQ until all peers (0..num_peers-1) have delivered (op_type, mb_id, layer_id).
 * If layer_id < 0, matches the earliest ready common layer_id present across all peers.
 * Fills out_token_counts[num_peers] (optional, may be NULL) and out_layer_id (optional, may be NULL).
 * timeout_ms > 0: timeout in milliseconds; timeout_ms == 0: single poll attempt (returns -EAGAIN/-11 if not ready).
 */
int xmesh_wait_op(
    xmesh_ctx_t* ctx,
    int32_t op_type,
    int32_t mb_id,
    int32_t layer_id,
    int32_t timeout_ms,
    uint32_t* out_token_counts,
    int32_t* out_layer_id);

/*
 * Wait for all outstanding local send completions on (mb_id) (or all if mb_id < 0).
 */
int xmesh_flush_sends(xmesh_ctx_t* ctx, int32_t mb_id, int32_t timeout_ms);

/*
 * v2 Graph-Safe Lockless Proxy Thread API (M1 / M2 / M4):
 * Starts a dedicated NUMA-pinned C++ busy-poll proxy thread servicing
 * send_doorbells[2 * max_microbatches] and recv_flags[2 * max_microbatches].
 *   - cpu_core_id >= 0 pins thread via pthread_setaffinity_np on Linux.
 *   - watchdog_timeout_ms <= 0 defaults to XMESH_DEFAULT_WATCHDOG_MS (50ms).
 */
int xmesh_start_graph_proxy(
    xmesh_ctx_t* ctx,
    int32_t cpu_core_id,
    xmesh_doorbell_slot_t* send_doorbells,
    xmesh_recv_ready_slot_t* recv_flags,
    int32_t watchdog_timeout_ms);

int xmesh_start_graph_proxy_ex(
    xmesh_ctx_t* ctx,
    int32_t cpu_core_id,
    xmesh_doorbell_slot_t* send_doorbells,
    xmesh_recv_ready_slot_t* recv_flags,
    int32_t slots_per_mb,
    int32_t watchdog_timeout_ms);

int xmesh_stop_graph_proxy(xmesh_ctx_t* ctx);

/*
 * Allocate / free 64B-aligned mlock'd doorbell & recv-ready arrays.
 */
int xmesh_alloc_doorbell_arrays(
    int32_t max_microbatches,
    xmesh_doorbell_slot_t** out_send_doorbells,
    xmesh_recv_ready_slot_t** out_recv_flags);

int xmesh_alloc_doorbell_arrays_ex(
    int32_t max_microbatches,
    int32_t slots_per_mb,
    xmesh_doorbell_slot_t** out_send_doorbells,
    xmesh_recv_ready_slot_t** out_recv_flags);

void xmesh_free_doorbell_arrays(
    xmesh_doorbell_slot_t* send_doorbells,
    xmesh_recv_ready_slot_t* recv_flags);

/*
 * Mock & Fault-Injection controls for Graph Proxy testing (M1/M4).
 */
int xmesh_graph_proxy_set_mock_loopback(xmesh_ctx_t* ctx, int32_t enable);
int xmesh_graph_proxy_inject_fault(xmesh_ctx_t* ctx, int32_t error_code);
int xmesh_graph_proxy_arm_watchdog(xmesh_ctx_t* ctx, int32_t op_type, int32_t mb_id);
int xmesh_graph_proxy_reset_fault(xmesh_ctx_t* ctx);

/*
 * Acquire/Release host doorbell & poll helpers (C11/GCC atomic memory barriers).
 */
int xmesh_ring_doorbell_host(
    xmesh_doorbell_slot_t* send_doorbells,
    int32_t max_microbatches,
    int32_t op_type,
    int32_t mb_id,
    uint32_t layer_id,
    uint32_t wire_dtype,
    int32_t num_peers,
    const uint32_t* peer_tokens,
    const uint64_t* peer_nbytes,
    uint32_t* out_go_seq);

int xmesh_ring_doorbell_host_ex(
    xmesh_doorbell_slot_t* send_doorbells,
    int32_t max_microbatches,
    int32_t slots_per_mb,
    int32_t op_type,
    int32_t mb_id,
    uint32_t layer_id,
    uint32_t wire_dtype,
    int32_t num_peers,
    const uint32_t* peer_tokens,
    const uint64_t* peer_nbytes,
    uint32_t* out_go_seq);

int xmesh_poll_ready_host(
    const xmesh_recv_ready_slot_t* recv_flags,
    int32_t max_microbatches,
    int32_t op_type,
    int32_t mb_id,
    uint32_t min_seq,
    int32_t num_peers,
    uint32_t* out_ready_seq,
    uint32_t* out_matched_layer_id,
    uint32_t* out_peer_tokens,
    int32_t* out_error_code);

int xmesh_poll_ready_host_ex(
    const xmesh_recv_ready_slot_t* recv_flags,
    int32_t max_microbatches,
    int32_t slots_per_mb,
    int32_t op_type,
    int32_t mb_id,
    uint32_t layer_id,
    uint32_t min_seq,
    int32_t num_peers,
    uint32_t* out_ready_seq,
    uint32_t* out_matched_layer_id,
    uint32_t* out_peer_tokens,
    int32_t* out_error_code);

int xmesh_wait_ready_host(
    const xmesh_recv_ready_slot_t* recv_flags,
    int32_t max_microbatches,
    int32_t op_type,
    int32_t mb_id,
    uint32_t min_seq,
    int32_t num_peers,
    int32_t timeout_ms,
    int32_t spin_us,
    uint32_t* out_ready_seq,
    uint32_t* out_matched_layer_id,
    uint32_t* out_peer_tokens,
    int32_t* out_error_code);

int xmesh_wait_ready_host_ex(
    const xmesh_recv_ready_slot_t* recv_flags,
    int32_t max_microbatches,
    int32_t slots_per_mb,
    int32_t op_type,
    int32_t mb_id,
    uint32_t layer_id,
    uint32_t min_seq,
    int32_t num_peers,
    int32_t timeout_ms,
    int32_t spin_us,
    uint32_t* out_ready_seq,
    uint32_t* out_matched_layer_id,
    uint32_t* out_peer_tokens,
    int32_t* out_error_code);

/*
 * Retrieve runtime statistics and last error message.
 */
void xmesh_get_stats(const xmesh_ctx_t* ctx, xmesh_stats_t* out_stats);
void xmesh_get_v2_stats(const xmesh_ctx_t* ctx, xmesh_v2_stats_t* out_stats);
const char* xmesh_last_error(const xmesh_ctx_t* ctx);
int32_t xmesh_get_mr_mode(const xmesh_ctx_t* ctx);
int32_t xmesh_get_num_rails(const xmesh_ctx_t* ctx);

/*
 * Independent Attention-Group isolation for multi-DP8 F-side ControlMux (M-to-N).
 */
int xmesh_set_attn_group_topology(
    xmesh_ctx_t* ctx,
    int32_t num_groups,
    int32_t group_size);

int xmesh_set_active_attn_group(
    xmesh_ctx_t* ctx,
    int32_t group_id);

int xmesh_set_active_attn_group_mask(
    xmesh_ctx_t* ctx,
    uint64_t group_mask);

uint64_t xmesh_get_active_attn_group_mask(
    const xmesh_ctx_t* ctx);

int xmesh_set_mb_attn_group_mask(
    xmesh_ctx_t* ctx,
    int32_t mb_id,
    uint64_t group_mask);

uint64_t xmesh_get_mb_attn_group_mask(
    const xmesh_ctx_t* ctx,
    int32_t mb_id);

int xmesh_set_dispatch_hold(
    xmesh_ctx_t* ctx,
    int32_t hold);

/*
 * Mock-only arrival injection for cross-platform (macOS & Linux) unit testing.
 */
int xmesh_mock_inject_arrival(
    xmesh_ctx_t* ctx,
    int32_t op_type,
    int32_t mb_id,
    int32_t layer_id,
    int32_t peer_idx,
    uint32_t token_count);

/*
 * Destroy context and release all IB/memory resources cleanly (zero leak).
 */
void xmesh_destroy(xmesh_ctx_t* ctx);

#ifdef __cplusplus
}
#endif

#endif /* XMESH_IBVERBS_H */
