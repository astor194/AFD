#include "xmesh_ibverbs.h"

#ifdef __linux__
#include <infiniband/verbs.h>
#include <arpa/inet.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#endif

#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#define XMESH_CPU_PAUSE() __builtin_ia32_pause()
#elif defined(__aarch64__) || defined(__arm64__)
#define XMESH_CPU_PAUSE() __asm__ __volatile__("yield" ::: "memory")
#else
#define XMESH_CPU_PAUSE() do {} while (0)
#endif

namespace {

constexpr int kArrivalSlotsPerPeer = 8;
#ifdef __linux__
constexpr int kMaxCqPollBatch = 32;
#endif

struct ArrivalEntry {
    bool     active = false;
    uint32_t layer_id = 0;
    uint32_t expected_cqes = 1;
    uint32_t arrived_cqes = 0;
    uint32_t token_count = 0;
    uint64_t first_arrival_seq = 0;
    uint64_t first_arrival_ns = 0;
};

#ifdef __linux__
struct RailState {
    std::string   dev_name;
    ibv_context*  ctx = nullptr;
    ibv_pd*       pd = nullptr;
    ibv_cq*       send_cq = nullptr;
    ibv_cq*       recv_cq = nullptr;
    ibv_mr*       send_mr = nullptr;
    ibv_mr*       recv_mr = nullptr;
    uint8_t       port_num = 1;
    uint8_t       gid_index = 0;
    uint8_t       link_layer = IBV_LINK_LAYER_INFINIBAND;
    uint8_t       active_mtu = IBV_MTU_4096;
    uint16_t      lid = 0;
    ibv_gid       gid{};
};

struct QpState {
    ibv_qp*  qp = nullptr;
    uint32_t local_psn = 0;
    uint32_t remote_recv_rkey = 0;
    uint64_t remote_recv_addr = 0;
    uint64_t remote_slot_bytes = 0;
    uint32_t remote_num_peers = 0;
    uint32_t remote_max_microbatches = 0;
    uint32_t max_inline_data = 0;
    int32_t  inflight_sends = 0;
    int32_t  rx_deficit = 0;
};
#else
struct RailState {
    std::string dev_name;
};
struct QpState {
    uint32_t max_inline_data = XMESH_INLINE_THRESHOLD;
    int32_t  inflight_sends = 0;
    int32_t  rx_deficit = 0;
};
#endif

static inline uint64_t monotonic_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

#ifdef __linux__
static inline uint64_t pack_send_wr_id(int32_t mb_id, int32_t peer_idx, int32_t rail_idx, uint16_t seq) {
    return (((uint64_t)(mb_id & 0xFF)) << 48) |
           (((uint64_t)(peer_idx & 0xFFFF)) << 32) |
           (((uint64_t)(rail_idx & 0xFFFF)) << 16) |
           ((uint64_t)seq);
}

static inline void unpack_send_wr_id(uint64_t wr_id, int32_t* mb_id, int32_t* peer_idx, int32_t* rail_idx) {
    *mb_id    = (int32_t)((wr_id >> 48) & 0xFF);
    *peer_idx = (int32_t)((wr_id >> 32) & 0xFFFF);
    *rail_idx = (int32_t)((wr_id >> 16) & 0xFFFF);
}

static inline uint64_t pack_recv_wr_id(int32_t peer_idx, int32_t rail_idx) {
    return (((uint64_t)(peer_idx & 0xFFFF)) << 16) | ((uint64_t)(rail_idx & 0xFFFF));
}

static inline void unpack_recv_wr_id(uint64_t wr_id, int32_t* peer_idx, int32_t* rail_idx) {
    *peer_idx = (int32_t)((wr_id >> 16) & 0xFFFF);
    *rail_idx = (int32_t)(wr_id & 0xFFFF);
}

static std::vector<std::string> split_csv(const char* csv) {
    std::vector<std::string> out;
    if (!csv || !csv[0]) return out;
    const char* p = csv;
    while (*p) {
        const char* comma = strchr(p, ',');
        std::string item = comma ? std::string(p, comma - p) : std::string(p);
        size_t s = item.find_first_not_of(" \t\r\n");
        size_t e = item.find_last_not_of(" \t\r\n");
        if (s != std::string::npos && e != std::string::npos) {
            out.push_back(item.substr(s, e - s + 1));
        }
        if (!comma) break;
        p = comma + 1;
    }
    return out;
}

static int find_rocev2_gid_index(ibv_context* ctx, uint8_t port_num, int gid_tbl_len) {
    for (int idx = 0; idx < gid_tbl_len; ++idx) {
        ibv_gid g{};
        if (ibv_query_gid(ctx, port_num, idx, &g) == 0) {
            bool nonzero = false;
            for (int b = 0; b < 16; ++b) {
                if (g.raw[b] != 0) { nonzero = true; break; }
            }
            if (!nonzero) continue;
            if (g.raw[10] == 0xff && g.raw[11] == 0xff) {
                return idx;
            }
        }
    }
    return 0;
}
#endif

} // namespace

struct xmesh_ctx {
    xmesh_config_t cfg{};
    int32_t        mr_mode = XMESH_MR_AUTO;
    bool           is_mock = false;
    bool           owns_pinned_buffers = false;
    void*          send_buf = nullptr;
    uint64_t       send_bytes = 0;
    void*          recv_buf = nullptr;
    uint64_t       recv_bytes = 0;

    std::vector<RailState> rails;
    std::vector<QpState>   qps;
    std::vector<int32_t>   peer_global_ranks;
    std::vector<int32_t>   my_index_on_peers;
    std::vector<int32_t>   slot_inflight;
    std::vector<ArrivalEntry> arrivals;

    uint16_t         send_seq = 0;
    uint64_t         arrival_seq_counter = 0;
    xmesh_stats_t    stats{};
    xmesh_v2_stats_t v2_stats{};
    std::string      last_error;

    // v2 Graph Proxy state
    std::atomic<bool>       proxy_running{false};
    std::atomic<bool>       proxy_ready{false};
    std::atomic<bool>       proxy_stop{false};
    std::atomic<bool>       proxy_mock_loopback{false};
    std::atomic<int32_t>    proxy_injected_fault{0};
    std::atomic<int32_t>    proxy_latched_error{0};
    std::atomic<bool>       proxy_reset_req{false};
    std::atomic<uint32_t>   proxy_arm_mask{0};
    std::atomic<uint64_t>   proxy_loop_tick{0};
    std::atomic<int32_t>    active_attn_group{-1};
    std::atomic<uint64_t>   active_attn_group_mask{0ULL};
    std::atomic<uint64_t>   active_attn_group_mask_per_mb[XMESH_MAX_MB]{};
    std::atomic<bool>       use_per_mb_group_mask{false};
    std::atomic<bool>       dispatch_hold{false};
    int32_t                 num_attn_groups = 1;
    int32_t                 attn_group_size = 0;
    std::mutex              mock_arrival_mu;
    int32_t                 proxy_cpu_core_id = -1;
    int32_t                 proxy_slots_per_mb = 1;
    int32_t                 proxy_watchdog_ms = XMESH_DEFAULT_WATCHDOG_MS;
    xmesh_doorbell_slot_t*  proxy_send_doorbells = nullptr;
    xmesh_recv_ready_slot_t* proxy_recv_flags = nullptr;
    std::thread             proxy_thread;

    inline QpState& qp_at(int32_t peer_idx, int32_t rail_idx) {
        return qps[(size_t)peer_idx * (size_t)cfg.num_rails + (size_t)rail_idx];
    }

    inline ArrivalEntry* arrival_bucket(int32_t op_type, int32_t mb_id, int32_t peer_idx) {
        size_t base = (((size_t)op_type * (size_t)cfg.max_microbatches + (size_t)mb_id) *
                       (size_t)cfg.num_peers + (size_t)peer_idx) * (size_t)kArrivalSlotsPerPeer;
        return &arrivals[base];
    }
};

static int set_error(xmesh_ctx* ctx, int code, const char* fmt, ...) {
    if (ctx) {
        char buf[512];
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(buf, sizeof(buf), fmt, ap);
        va_end(ap);
        ctx->last_error = buf;
    }
    return code;
}

#ifdef __linux__

static int post_recv_batch(xmesh_ctx* ctx, int32_t peer_idx, int32_t rail_idx, int count) {
    if (count <= 0) return XMESH_OK;
    QpState& qs = ctx->qp_at(peer_idx, rail_idx);
    if (!qs.qp) return XMESH_ERR_INVAL;

    uint64_t wr_id = pack_recv_wr_id(peer_idx, rail_idx);
    ibv_recv_wr wrs[32];
    int remaining = count;
    while (remaining > 0) {
        int batch = std::min(remaining, 32);
        for (int i = 0; i < batch; ++i) {
            memset(&wrs[i], 0, sizeof(ibv_recv_wr));
            wrs[i].wr_id = wr_id;
            wrs[i].sg_list = nullptr;
            wrs[i].num_sge = 0;
            wrs[i].next = (i + 1 < batch) ? &wrs[i + 1] : nullptr;
        }
        ibv_recv_wr* bad_wr = nullptr;
        int rc = ibv_post_recv(qs.qp, &wrs[0], &bad_wr);
        if (rc != 0) {
            return set_error(ctx, XMESH_ERR_IO,
                             "ibv_post_recv failed peer=%d rail=%d rc=%d (%s)",
                             peer_idx, rail_idx, rc, strerror(rc));
        }
        ctx->stats.rx_reposts += (uint64_t)batch;
        remaining -= batch;
    }
    return XMESH_OK;
}

static int drain_send_cq_rail(xmesh_ctx* ctx, int32_t rail_idx) {
    RailState& rs = ctx->rails[(size_t)rail_idx];
    if (!rs.send_cq) return XMESH_OK;

    ibv_wc wcs[kMaxCqPollBatch];
    int n = ibv_poll_cq(rs.send_cq, kMaxCqPollBatch, wcs);
    if (n < 0) {
        return set_error(ctx, XMESH_ERR_IO, "ibv_poll_cq(send_cq, rail=%d) failed", rail_idx);
    }
    for (int i = 0; i < n; ++i) {
        const ibv_wc& wc = wcs[i];
        ctx->stats.cq_completions_send++;
        if (wc.status != IBV_WC_SUCCESS) {
            return set_error(ctx, XMESH_ERR_IO,
                             "send CQE error rail=%d status=%s (%d) vendor_err=0x%x wr_id=0x%llx",
                             rail_idx, ibv_wc_status_str(wc.status), (int)wc.status,
                             wc.vendor_err, (unsigned long long)wc.wr_id);
        }
        int32_t mb_id = 0, peer_idx = 0, wr_rail = 0;
        unpack_send_wr_id(wc.wr_id, &mb_id, &peer_idx, &wr_rail);
        if (mb_id >= 0 && mb_id < ctx->cfg.max_microbatches &&
            peer_idx >= 0 && peer_idx < ctx->cfg.num_peers &&
            wr_rail >= 0 && wr_rail < ctx->cfg.num_rails) {
            int32_t& slot_cnt = ctx->slot_inflight[(size_t)mb_id * (size_t)ctx->cfg.num_peers + (size_t)peer_idx];
            if (slot_cnt > 0) slot_cnt--;
            QpState& qs = ctx->qp_at(peer_idx, wr_rail);
            if (qs.inflight_sends > 0) qs.inflight_sends--;
        }
    }
    return n;
}

static int drain_all_send_cqs(xmesh_ctx* ctx) {
    for (int32_t r = 0; r < ctx->cfg.num_rails; ++r) {
        int rc = drain_send_cq_rail(ctx, r);
        if (rc < 0) return rc;
    }
    return XMESH_OK;
}

static int poll_recv_cqs_once(xmesh_ctx* ctx) {
    ibv_wc wcs[kMaxCqPollBatch];
    int total_cqe = 0;
    const int repost_batch = std::max(1, std::min(16, ctx->cfg.rx_depth / 4));

    for (int32_t r = 0; r < ctx->cfg.num_rails; ++r) {
        RailState& rs = ctx->rails[(size_t)r];
        if (!rs.recv_cq) continue;
        ctx->stats.cq_polls++;
        int n = ibv_poll_cq(rs.recv_cq, kMaxCqPollBatch, wcs);
        if (n < 0) {
            return set_error(ctx, XMESH_ERR_IO, "ibv_poll_cq(recv_cq, rail=%d) failed", r);
        }
        for (int i = 0; i < n; ++i) {
            const ibv_wc& wc = wcs[i];
            total_cqe++;
            ctx->stats.cq_completions_recv++;
            if (wc.status != IBV_WC_SUCCESS) {
                return set_error(ctx, XMESH_ERR_IO,
                                 "recv CQE error rail=%d status=%s (%d) vendor_err=0x%x wr_id=0x%llx",
                                 r, ibv_wc_status_str(wc.status), (int)wc.status,
                                 wc.vendor_err, (unsigned long long)wc.wr_id);
            }
            if (!(wc.wc_flags & IBV_WC_WITH_IMM)) {
                return set_error(ctx, XMESH_ERR_IO, "recv CQE missing immediate data on rail=%d", r);
            }

            int32_t peer_idx = 0, wr_rail = 0;
            unpack_recv_wr_id(wc.wr_id, &peer_idx, &wr_rail);
            if (peer_idx < 0 || peer_idx >= ctx->cfg.num_peers ||
                wr_rail < 0 || wr_rail >= ctx->cfg.num_rails) {
                return set_error(ctx, XMESH_ERR_IO, "invalid recv wr_id=0x%llx", (unsigned long long)wc.wr_id);
            }

            QpState& qs = ctx->qp_at(peer_idx, wr_rail);
            qs.rx_deficit++;
            if (qs.rx_deficit >= repost_batch) {
                int rc = post_recv_batch(ctx, peer_idx, wr_rail, qs.rx_deficit);
                if (rc != XMESH_OK) return rc;
                qs.rx_deficit = 0;
            }

            uint32_t imm = ntohl(wc.imm_data);
            uint32_t op_type = 0, is_striped = 0, mb_id = 0, layer_id = 0, token_count = 0;
            xmesh_unpack_imm(imm, &op_type, &is_striped, &mb_id, &layer_id, &token_count);
            if ((int32_t)mb_id >= ctx->cfg.max_microbatches) {
                return set_error(ctx, XMESH_ERR_IO,
                                 "received mb_id=%u >= max_microbatches=%d",
                                 mb_id, ctx->cfg.max_microbatches);
            }

            ArrivalEntry* bucket = ctx->arrival_bucket((int32_t)op_type, (int32_t)mb_id, peer_idx);
            ArrivalEntry* target = nullptr;
            ArrivalEntry* free_slot = nullptr;
            for (int s = 0; s < kArrivalSlotsPerPeer; ++s) {
                if (bucket[s].active && bucket[s].layer_id == layer_id) {
                    target = &bucket[s];
                    break;
                }
                if (!bucket[s].active && !free_slot) {
                    free_slot = &bucket[s];
                }
            }
            if (!target) {
                if (!free_slot) {
                    return set_error(ctx, XMESH_ERR_NOMEM,
                                     "arrival bucket overflow op=%u mb=%u peer=%d layer=%u",
                                     op_type, mb_id, peer_idx, layer_id);
                }
                target = free_slot;
                target->active = true;
                target->layer_id = layer_id;
                target->expected_cqes = is_striped ? (uint32_t)ctx->cfg.num_rails : 1u;
                target->arrived_cqes = 0;
                target->token_count = token_count;
                target->first_arrival_seq = ++ctx->arrival_seq_counter;
                target->first_arrival_ns = monotonic_ns();
            }
            target->arrived_cqes++;
            target->token_count = token_count;
        }
    }
    return total_cqe;
}

struct PendingWrDesc {
    int32_t  mb_id;
    int32_t  peer_idx;
    int32_t  rail_idx;
    uint64_t local_off;
    uint64_t remote_off;
    uint64_t len;
    uint32_t imm_host_order;
};

static int post_chained_rdma_writes(
    xmesh_ctx* ctx,
    int32_t peer_idx,
    int32_t rail_idx,
    const PendingWrDesc* descs,
    int count) {
    if (count <= 0) return XMESH_OK;
    RailState& rs = ctx->rails[(size_t)rail_idx];
    QpState& qs = ctx->qp_at(peer_idx, rail_idx);

    if (qs.inflight_sends + count >= ctx->cfg.sq_depth - 2) {
        uint64_t start_ns = monotonic_ns();
        while (qs.inflight_sends + count >= ctx->cfg.sq_depth - 2) {
            int rc = drain_send_cq_rail(ctx, rail_idx);
            if (rc < 0) return rc;
            if (qs.inflight_sends + count < ctx->cfg.sq_depth - 2) break;
            if ((monotonic_ns() - start_ns) > 30000000000ULL) {
                return set_error(ctx, XMESH_ERR_TIMEOUT,
                                 "timeout draining send_cq peer=%d rail=%d", peer_idx, rail_idx);
            }
            XMESH_CPU_PAUSE();
        }
    }

    constexpr int kMaxChain = 16;
    int offset = 0;
    while (offset < count) {
        int batch = std::min(count - offset, kMaxChain);
        ibv_sge sges[kMaxChain]{};
        ibv_send_wr wrs[kMaxChain]{};

        for (int i = 0; i < batch; ++i) {
            const PendingWrDesc& d = descs[offset + i];
            if (d.len > 0x40000000ULL) {
                return set_error(ctx, XMESH_ERR_INVAL,
                                 "RDMA chunk len=%llu exceeds 1GiB IB max_msg_sz",
                                 (unsigned long long)d.len);
            }
            if (d.len > 0) {
                sges[i].addr = (uint64_t)(uintptr_t)ctx->send_buf + d.local_off;
                sges[i].length = (uint32_t)d.len;
                sges[i].lkey = rs.send_mr->lkey;
            }
            wrs[i].wr_id = pack_send_wr_id(d.mb_id, peer_idx, rail_idx, ctx->send_seq++);
            wrs[i].sg_list = (d.len > 0) ? &sges[i] : nullptr;
            wrs[i].num_sge = (d.len > 0) ? 1 : 0;
            wrs[i].opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
            wrs[i].send_flags = IBV_SEND_SIGNALED;
            if (d.len > 0 && d.len <= qs.max_inline_data && d.len <= XMESH_INLINE_THRESHOLD &&
                ctx->mr_mode != XMESH_MR_GPUDIRECT) {
                wrs[i].send_flags |= IBV_SEND_INLINE;
                ctx->v2_stats.proxy_inline_posts++;
            }
            wrs[i].imm_data = htonl(d.imm_host_order);
            wrs[i].wr.rdma.remote_addr = qs.remote_recv_addr + d.remote_off;
            wrs[i].wr.rdma.rkey = qs.remote_recv_rkey;
            wrs[i].next = (i + 1 < batch) ? &wrs[i + 1] : nullptr;
        }

        ibv_send_wr* bad_wr = nullptr;
        int rc = ibv_post_send(qs.qp, &wrs[0], &bad_wr);
        if (rc != 0) {
            return set_error(ctx, XMESH_ERR_IO,
                             "ibv_post_send(chain=%d) failed peer=%d rail=%d rc=%d (%s)",
                             batch, peer_idx, rail_idx, rc, strerror(rc));
        }
        if (batch > 1) {
            ctx->v2_stats.proxy_chained_batches++;
        }
        qs.inflight_sends += batch;
        for (int i = 0; i < batch; ++i) {
            int32_t mb = descs[offset + i].mb_id;
            ctx->slot_inflight[(size_t)mb * (size_t)ctx->cfg.num_peers + (size_t)peer_idx]++;
        }
        offset += batch;
    }
    return XMESH_OK;
}

static int post_single_rdma_write(
    xmesh_ctx* ctx,
    int32_t peer_idx,
    int32_t rail_idx,
    int32_t mb_id,
    uint64_t local_off,
    uint64_t remote_off,
    uint64_t len,
    uint32_t imm_host_order) {
    PendingWrDesc desc{mb_id, peer_idx, rail_idx, local_off, remote_off, len, imm_host_order};
    return post_chained_rdma_writes(ctx, peer_idx, rail_idx, &desc, 1);
}

static int check_async_ib_events(xmesh_ctx* ctx) {
    int num_rails = (int)ctx->rails.size();
    if (num_rails <= 0) return XMESH_OK;
    pollfd pfds[XMESH_MAX_RAILS]{};
    for (int r = 0; r < num_rails; ++r) {
        pfds[r].fd = ctx->rails[(size_t)r].ctx ? ctx->rails[(size_t)r].ctx->async_fd : -1;
        pfds[r].events = POLLIN;
        pfds[r].revents = 0;
    }
    int prc = poll(pfds, (nfds_t)num_rails, 0);
    if (prc <= 0) return XMESH_OK;

    for (int r = 0; r < num_rails; ++r) {
        if (!(pfds[r].revents & POLLIN) || !ctx->rails[(size_t)r].ctx) continue;
        ibv_async_event ev{};
        if (ibv_get_async_event(ctx->rails[(size_t)r].ctx, &ev) == 0) {
            ibv_event_type et = ev.event_type;
            ibv_ack_async_event(&ev);
            if (et == IBV_EVENT_PORT_ERR ||
                et == IBV_EVENT_QP_FATAL ||
                et == IBV_EVENT_QP_REQ_ERR ||
                et == IBV_EVENT_QP_ACCESS_ERR ||
                et == IBV_EVENT_CQ_ERR ||
                et == IBV_EVENT_DEVICE_FATAL) {
                return set_error(ctx, XMESH_ERR_IO,
                                 "IB async fatal event=%d on rail=%d (%s)",
                                 (int)et, r, ctx->rails[(size_t)r].dev_name.c_str());
            }
        }
    }
    return XMESH_OK;
}

#endif // __linux__

namespace {

static inline uint64_t resolve_mb_group_mask(const xmesh_ctx* ctx, int32_t mb_id) {
    if (ctx->use_per_mb_group_mask.load(std::memory_order_acquire) &&
        mb_id >= 0 && mb_id < XMESH_MAX_MB) {
        return ctx->active_attn_group_mask_per_mb[mb_id].load(std::memory_order_acquire);
    }
    return ctx->active_attn_group_mask.load(std::memory_order_acquire);
}

static inline bool is_peer_active_in_mask(
    int32_t peer_idx,
    uint64_t group_mask,
    int32_t num_groups,
    int32_t group_size) {
    if (num_groups <= 1 || group_size <= 0) {
        return true;
    }
    if (group_mask == 0ULL) {
        return false;
    }
    int32_t g = peer_idx / group_size;
    if (g < 0 || g >= num_groups || g >= 64) {
        return false;
    }
    return ((group_mask >> (uint32_t)g) & 1ULL) != 0ULL;
}

static bool try_pop_ready_layer(
    xmesh_ctx* ctx,
    int32_t op_type,
    int32_t mb_id,
    int32_t layer_id,
    uint32_t* out_token_counts,
    int32_t* out_layer_id,
    bool* out_partial_active,
    uint64_t* out_oldest_partial_ns,
    uint32_t* out_partial_layer = nullptr,
    uint64_t group_mask = 0ULL,
    int32_t group_size = 0) {
    bool all_ready = false;
    uint32_t matched_layer = 0;
    bool partial_active = false;
    uint64_t oldest_partial = UINT64_MAX;
    uint32_t oldest_partial_layer = 0;

    const int32_t num_peers = ctx->cfg.num_peers;
    const bool mask_filter = (op_type == XMESH_OP_DISPATCH && ctx->num_attn_groups > 1 && group_size > 0);
    if (mask_filter && group_mask == 0ULL) {
        if (out_partial_active) *out_partial_active = false;
        if (out_oldest_partial_ns) *out_oldest_partial_ns = UINT64_MAX;
        if (out_partial_layer) *out_partial_layer = 0;
        return false;
    }

    int32_t first_active_peer = -1;
    for (int32_t p = 0; p < num_peers; ++p) {
        if (!mask_filter || is_peer_active_in_mask(p, group_mask, ctx->num_attn_groups, group_size)) {
            first_active_peer = p;
            break;
        }
    }
    if (first_active_peer < 0) {
        if (out_partial_active) *out_partial_active = false;
        if (out_oldest_partial_ns) *out_oldest_partial_ns = UINT64_MAX;
        if (out_partial_layer) *out_partial_layer = 0;
        return false;
    }

    if (layer_id >= 0) {
        all_ready = true;
        matched_layer = (uint32_t)layer_id;
        for (int32_t p = first_active_peer; p < num_peers; ++p) {
            if (mask_filter && !is_peer_active_in_mask(p, group_mask, ctx->num_attn_groups, group_size)) {
                continue;
            }
            ArrivalEntry* bucket = ctx->arrival_bucket(op_type, mb_id, p);
            bool found = false;
            for (int s = 0; s < kArrivalSlotsPerPeer; ++s) {
                if (bucket[s].active && bucket[s].layer_id == matched_layer) {
                    if (bucket[s].arrived_cqes >= bucket[s].expected_cqes) {
                        found = true;
                        break;
                    } else if (bucket[s].arrived_cqes > 0) {
                        partial_active = true;
                        if (bucket[s].first_arrival_ns < oldest_partial) {
                            oldest_partial = bucket[s].first_arrival_ns;
                            oldest_partial_layer = bucket[s].layer_id;
                        }
                    }
                }
            }
            if (!found) {
                all_ready = false;
            }
        }
    } else {
        // [X1] Scan ALL active peers for partial_active so peer death is never missed!
        for (int32_t p = first_active_peer; p < num_peers; ++p) {
            if (mask_filter && !is_peer_active_in_mask(p, group_mask, ctx->num_attn_groups, group_size)) {
                continue;
            }
            ArrivalEntry* bp = ctx->arrival_bucket(op_type, mb_id, p);
            for (int sp = 0; sp < kArrivalSlotsPerPeer; ++sp) {
                if (bp[sp].active && bp[sp].arrived_cqes > 0) {
                    partial_active = true;
                    if (bp[sp].first_arrival_ns < oldest_partial) {
                        oldest_partial = bp[sp].first_arrival_ns;
                        oldest_partial_layer = bp[sp].layer_id;
                    }
                }
            }
        }

        uint64_t best_seq = UINT64_MAX;
        ArrivalEntry* bucket0 = ctx->arrival_bucket(op_type, mb_id, first_active_peer);
        for (int s0 = 0; s0 < kArrivalSlotsPerPeer; ++s0) {
            if (!bucket0[s0].active) continue;
            if (bucket0[s0].arrived_cqes < bucket0[s0].expected_cqes) continue;
            uint32_t cand_layer = bucket0[s0].layer_id;
            bool common = true;
            for (int32_t p = first_active_peer + 1; p < num_peers; ++p) {
                if (mask_filter && !is_peer_active_in_mask(p, group_mask, ctx->num_attn_groups, group_size)) {
                    continue;
                }
                ArrivalEntry* bp = ctx->arrival_bucket(op_type, mb_id, p);
                bool found = false;
                for (int sp = 0; sp < kArrivalSlotsPerPeer; ++sp) {
                    if (bp[sp].active &&
                        bp[sp].layer_id == cand_layer &&
                        bp[sp].arrived_cqes >= bp[sp].expected_cqes) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    common = false;
                    break;
                }
            }
            if (common && bucket0[s0].first_arrival_seq < best_seq) {
                best_seq = bucket0[s0].first_arrival_seq;
                matched_layer = cand_layer;
                all_ready = true;
            }
        }
    }

    if (out_partial_active) *out_partial_active = partial_active;
    if (out_oldest_partial_ns) *out_oldest_partial_ns = oldest_partial;
    if (out_partial_layer) *out_partial_layer = oldest_partial_layer;

    if (!all_ready) return false;

    if (out_token_counts) {
        std::fill_n(out_token_counts, (size_t)num_peers, 0u);
    }
    for (int32_t p = first_active_peer; p < num_peers; ++p) {
        if (mask_filter && !is_peer_active_in_mask(p, group_mask, ctx->num_attn_groups, group_size)) {
            continue;
        }
        ArrivalEntry* bucket = ctx->arrival_bucket(op_type, mb_id, p);
        for (int s = 0; s < kArrivalSlotsPerPeer; ++s) {
            if (bucket[s].active &&
                bucket[s].layer_id == matched_layer &&
                bucket[s].arrived_cqes >= bucket[s].expected_cqes) {
                if (out_token_counts) out_token_counts[p] = bucket[s].token_count;
                bucket[s].active = false;
                break;
            }
        }
    }
    if (out_layer_id) *out_layer_id = (int32_t)matched_layer;
    return true;
}

static void wakeup_recv_slot(
    xmesh_recv_ready_slot_t* slot,
    uint32_t& next_seq,
    uint32_t matched_layer_id,
    int32_t num_peers,
    const uint32_t* peer_tokens,
    int32_t error_code,
    xmesh_v2_stats_t& v2_stats) {
    slot->matched_layer_id = matched_layer_id;
    int32_t lim = std::min(num_peers, (int32_t)XMESH_MAX_DOORBELL_PEERS);
    for (int32_t p = 0; p < lim; ++p) {
        slot->peer_tokens[p] = peer_tokens ? peer_tokens[p] : 0u;
    }
    __atomic_store_n(&slot->error_code, error_code, __ATOMIC_RELEASE);
    next_seq++;
    __atomic_store_n(&slot->ready_seq, next_seq, __ATOMIC_RELEASE);
    v2_stats.proxy_ready_wakeups++;
}

static void wakeup_all_slots_fault(
    xmesh_ctx* ctx,
    int32_t num_slots,
    std::vector<uint32_t>& next_ready_seq,
    int32_t error_code) {
    // [X2] Latch sticky error across all slots and push ready_seq to XMESH_FAULT_READY_SEQ
    // so residual layers 11..74 in a replaying CUDAGraph/HIPGraph fast-fail with zero deadlock.
    ctx->proxy_latched_error.store(error_code, std::memory_order_release);
    int32_t lim = std::min(ctx->cfg.num_peers, (int32_t)XMESH_MAX_DOORBELL_PEERS);
    for (int32_t s = 0; s < num_slots; ++s) {
        xmesh_recv_ready_slot_t* slot = &ctx->proxy_recv_flags[s];
        slot->matched_layer_id = 0u;
        for (int32_t p = 0; p < lim; ++p) {
            slot->peer_tokens[p] = 0u;
        }
        __atomic_store_n(&slot->error_code, error_code, __ATOMIC_RELEASE);
        next_ready_seq[(size_t)s] = XMESH_FAULT_READY_SEQ;
        __atomic_store_n(&slot->ready_seq, XMESH_FAULT_READY_SEQ, __ATOMIC_RELEASE);
        ctx->v2_stats.proxy_ready_wakeups++;
    }
}

static void graph_proxy_loop(xmesh_ctx* ctx) {
#ifdef __linux__
    if (ctx->proxy_cpu_core_id >= 0) {
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(ctx->proxy_cpu_core_id, &cpuset);
        (void)pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
    }
#endif

    const int32_t max_mb = ctx->cfg.max_microbatches;
    const int32_t slots_per_mb = std::max(1, ctx->proxy_slots_per_mb);
    const int32_t num_slots = 2 * max_mb * slots_per_mb;
    const uint64_t watchdog_ns = (uint64_t)std::max(1, ctx->proxy_watchdog_ms) * 1000000ULL;

    std::vector<uint32_t> last_go_seq((size_t)num_slots, 0);
    std::vector<uint32_t> next_ready_seq((size_t)num_slots, 0);
    std::vector<uint8_t>  wd_active((size_t)num_slots, 0);
    std::vector<uint64_t> wd_start_ns((size_t)num_slots, 0);
    int32_t wd_active_count = 0;

    auto set_wd = [&](int32_t idx, uint64_t ts) {
        if (!wd_active[(size_t)idx]) {
            wd_active[(size_t)idx] = 1;
            wd_active_count++;
        }
        wd_start_ns[(size_t)idx] = ts;
    };
    auto clear_wd = [&](int32_t idx) {
        if (wd_active[(size_t)idx]) {
            wd_active[(size_t)idx] = 0;
            wd_active_count--;
        }
    };
    auto clear_all_wd = [&]() {
        if (wd_active_count > 0) {
            std::fill(wd_active.begin(), wd_active.end(), 0);
            wd_active_count = 0;
        }
    };

    for (int32_t s = 0; s < num_slots; ++s) {
        last_go_seq[(size_t)s] = __atomic_load_n(&ctx->proxy_send_doorbells[s].go_seq, __ATOMIC_ACQUIRE);
        next_ready_seq[(size_t)s] = __atomic_load_n(&ctx->proxy_recv_flags[s].ready_seq, __ATOMIC_ACQUIRE);
    }
    ctx->proxy_ready.store(true, std::memory_order_release);

    const char* prof_env = std::getenv("XMESH_PROFILE_BREAKDOWN");
    const bool prof_on = (prof_env != nullptr && std::atoi(prof_env) != 0);
    const char* fp_env = std::getenv("XMESH_PROXY_FAST_POLL");
    const bool fast_poll = (fp_env != nullptr && std::atoi(fp_env) != 0);
    std::fprintf(
        stderr,
        "[XMESH_PROXY_INIT] rank=%d peers=%d rails=%d mr_mode=%d slots=%d slots_per_mb=%d core=%d prof=%d fast_poll=%d\n",
        ctx->cfg.local_global_rank, ctx->cfg.num_peers, ctx->cfg.num_rails,
        ctx->mr_mode, num_slots, slots_per_mb, ctx->proxy_cpu_core_id,
        prof_on ? 1 : 0, fast_poll ? 1 : 0);
    std::fflush(stderr);

    // Lightweight per-thread breakdown accumulators (zero-lock, active only when prof_on)
    uint64_t prof_last_disp_db_ns = 0, prof_last_comb_db_ns = 0;
    uint64_t prof_last_disp_ready_ns = 0, prof_last_comb_ready_ns = 0;
    int32_t  prof_last_disp_layer = -1, prof_last_comb_layer = -1;
    uint64_t prof_a_attn_ns = 0, prof_a_rtt_ns = 0, prof_a_interstep_ns = 0, prof_a_comb_skew_ns = 0;
    uint64_t prof_f_comp_ns = 0, prof_f_wait_ns = 0, prof_f_interstep_ns = 0, prof_f_disp_skew_ns = 0;
    uint64_t prof_cnt_a_attn = 0, prof_cnt_a_rtt = 0, prof_cnt_a_inter = 0;
    uint64_t prof_cnt_f_comp = 0, prof_cnt_f_wait = 0, prof_cnt_f_inter = 0;
    uint64_t prof_post_ns = 0, prof_cnt_post = 0;
    int32_t  prof_active_op = -1; // learned on first doorbell for fast_poll
    int32_t  prof_scan_cursor = 0;
    uint64_t prof_last_dump_ns = monotonic_ns();
    auto maybe_dump_prof = [&](uint64_t now_ns) {
        if (!prof_on) return;
        uint64_t total_ev = prof_cnt_a_rtt + prof_cnt_f_comp;
        if (total_ev < 1500 && (now_ns - prof_last_dump_ns) < 5000000000ULL) return;
        if (total_ev == 0) { prof_last_dump_ns = now_ns; return; }
        double a_attn_us = prof_cnt_a_attn ? (double)prof_a_attn_ns / (1000.0 * prof_cnt_a_attn) : 0.0;
        double a_rtt_us  = prof_cnt_a_rtt  ? (double)prof_a_rtt_ns  / (1000.0 * prof_cnt_a_rtt)  : 0.0;
        double a_cskew_us = prof_cnt_a_rtt ? (double)prof_a_comb_skew_ns / (1000.0 * prof_cnt_a_rtt) : 0.0;
        double a_inter_ms = prof_cnt_a_inter ? (double)prof_a_interstep_ns / (1e6 * prof_cnt_a_inter) : 0.0;
        double f_comp_us = prof_cnt_f_comp ? (double)prof_f_comp_ns / (1000.0 * prof_cnt_f_comp) : 0.0;
        double f_wait_us = prof_cnt_f_wait ? (double)prof_f_wait_ns / (1000.0 * prof_cnt_f_wait) : 0.0;
        double f_dskew_us = prof_cnt_f_comp ? (double)prof_f_disp_skew_ns / (1000.0 * prof_cnt_f_comp) : 0.0;
        double f_inter_ms = prof_cnt_f_inter ? (double)prof_f_interstep_ns / (1e6 * prof_cnt_f_inter) : 0.0;
        double post_us = prof_cnt_post ? (double)prof_post_ns / (1000.0 * prof_cnt_post) : 0.0;
        std::fprintf(
            stderr,
            "[XMESH_PROF] rank=%d n_a=%llu n_f=%llu | "
            "A_attn=%.1fus(75L=%.2fms) A_rtt=%.1fus(75L=%.2fms) A_comb_skew=%.1fus(75L=%.2fms) A_interstep=%.2fms(n=%llu) | "
            "F_comp=%.1fus(75L=%.2fms) F_wait=%.1fus(75L=%.2fms) F_disp_skew=%.1fus(75L=%.2fms) F_interstep=%.2fms(n=%llu) | "
            "ib_post=%.1fus\n",
            ctx->cfg.local_global_rank,
            (unsigned long long)prof_cnt_a_rtt, (unsigned long long)prof_cnt_f_comp,
            a_attn_us, a_attn_us * 0.075, a_rtt_us, a_rtt_us * 0.075,
            a_cskew_us, a_cskew_us * 0.075, a_inter_ms, (unsigned long long)prof_cnt_a_inter,
            f_comp_us, f_comp_us * 0.075, f_wait_us, f_wait_us * 0.075,
            f_dskew_us, f_dskew_us * 0.075, f_inter_ms, (unsigned long long)prof_cnt_f_inter,
            post_us);
        std::fflush(stderr);
        prof_a_attn_ns = prof_a_rtt_ns = prof_a_interstep_ns = prof_a_comb_skew_ns = 0;
        prof_f_comp_ns = prof_f_wait_ns = prof_f_interstep_ns = prof_f_disp_skew_ns = 0;
        prof_cnt_a_attn = prof_cnt_a_rtt = prof_cnt_a_inter = 0;
        prof_cnt_f_comp = prof_cnt_f_wait = prof_cnt_f_inter = 0;
        prof_post_ns = prof_cnt_post = 0;
        prof_last_dump_ns = now_ns;
    };

#ifdef __linux__
    std::vector<std::vector<PendingWrDesc>> qp_wr_batches;
    if (!ctx->is_mock) {
        qp_wr_batches.resize((size_t)ctx->cfg.num_peers * (size_t)ctx->cfg.num_rails);
        for (auto& v : qp_wr_batches) v.reserve(16);
    }
#endif

    uint32_t idle_spins = 0;
    uint64_t loop_tick = 0;

    while (!ctx->proxy_stop.load(std::memory_order_acquire)) {
        bool did_work = false;
        loop_tick++;

        // 0. Check explicit fault reset request (for recovery / hot-standby failover)
        if (ctx->proxy_reset_req.load(std::memory_order_acquire)) {
            ctx->proxy_latched_error.store(0, std::memory_order_release);
            clear_all_wd();
            for (int32_t s = 0; s < num_slots; ++s) {
                last_go_seq[(size_t)s] = __atomic_load_n(&ctx->proxy_send_doorbells[s].go_seq, __ATOMIC_ACQUIRE);
                next_ready_seq[(size_t)s] = 0u;
                __atomic_store_n(&ctx->proxy_recv_flags[s].error_code, 0, __ATOMIC_RELEASE);
                __atomic_store_n(&ctx->proxy_recv_flags[s].ready_seq, 0u, __ATOMIC_RELEASE);
            }
            ctx->proxy_reset_req.store(false, std::memory_order_release);
            did_work = true;
        }

        // 1. Check explicit fault injection (M4)
        int32_t inj = ctx->proxy_injected_fault.exchange(0, std::memory_order_acq_rel);
        if (inj != 0) {
            ctx->v2_stats.proxy_async_faults++;
            wakeup_all_slots_fault(ctx, num_slots, next_ready_seq, inj);
            clear_all_wd();
            did_work = true;
        }

        // [X2] If fault is latched, drain/consume residual graph doorbells without posting to dead QPs
        if (ctx->proxy_latched_error.load(std::memory_order_acquire) != 0) {
            for (int32_t s = 0; s < num_slots; ++s) {
                uint32_t cur_go = __atomic_load_n(&ctx->proxy_send_doorbells[s].go_seq, __ATOMIC_ACQUIRE);
                if (cur_go != last_go_seq[(size_t)s]) {
                    last_go_seq[(size_t)s] = cur_go;
                    did_work = true;
                }
            }
            if (did_work) {
                idle_spins = 0;
            } else {
                idle_spins++;
                if (idle_spins < 65536u) XMESH_CPU_PAUSE();
                else if (idle_spins < 131072u) std::this_thread::yield();
                else usleep(100);
            }
            continue;
        }

        // 2. Check explicit watchdog arming requests (useful for F-side wait tests)
        uint32_t arm_mask = ctx->proxy_arm_mask.exchange(0, std::memory_order_acq_rel);
        if (arm_mask != 0) {
            uint64_t now = monotonic_ns();
            const int32_t num_om = 2 * max_mb;
            for (int32_t om = 0; om < num_om && om < 32; ++om) {
                if (arm_mask & (1u << om)) {
                    set_wd(om * slots_per_mb, now);
                }
            }
        }

        // 3. Scan send_doorbells[0 .. 2*max_mb*slots_per_mb - 1]
        bool any_new_doorbell = false;
        int32_t scan_begin = 0;
        int32_t scan_end = num_slots;
        if (fast_poll && prof_active_op >= 0 && (loop_tick & 255u) != 0) {
            int32_t op_span = max_mb * slots_per_mb;
            scan_begin = prof_active_op * op_span;
            scan_end = scan_begin + op_span;
        }
        for (int32_t s = scan_begin; s < scan_end; ++s) {
            xmesh_doorbell_slot_t& db = ctx->proxy_send_doorbells[s];
            uint32_t cur_go = __atomic_load_n(&db.go_seq, __ATOMIC_ACQUIRE);
            if (cur_go == last_go_seq[(size_t)s]) continue;

            last_go_seq[(size_t)s] = cur_go;
            any_new_doorbell = true;
            did_work = true;
            ctx->v2_stats.proxy_doorbell_ops++;

            int32_t op_mb = s / slots_per_mb;
            int32_t op_type = (int32_t)db.op_type;
            int32_t mb_id = (int32_t)db.mb_id;
            int32_t layer_id = (int32_t)db.layer_id;
            if (op_type != XMESH_OP_DISPATCH && op_type != XMESH_OP_COMBINE) {
                op_type = op_mb / max_mb;
            }
            if (mb_id < 0 || mb_id >= max_mb) {
                mb_id = op_mb % max_mb;
            }
            int32_t layer_slot = (slots_per_mb > 1)
                ? (((layer_id >= 0) ? layer_id : (s % slots_per_mb)) % slots_per_mb)
                : 0;

            const int32_t num_peers = std::min(ctx->cfg.num_peers, (int32_t)XMESH_MAX_DOORBELL_PEERS);
            if (prof_active_op < 0) prof_active_op = op_type;
            prof_scan_cursor = s;
            if (prof_on) {
                uint64_t db_now = monotonic_ns();
                if (op_type == XMESH_OP_DISPATCH) {
                    if (prof_last_comb_ready_ns > 0 && db_now > prof_last_comb_ready_ns) {
                        uint64_t dt = db_now - prof_last_comb_ready_ns;
                        if (layer_id > prof_last_comb_layer && dt < 200000000ULL) {
                            prof_a_attn_ns += dt;
                            prof_cnt_a_attn++;
                        } else if (layer_id <= prof_last_comb_layer && dt < 500000000ULL) {
                            prof_a_interstep_ns += dt;
                            prof_cnt_a_inter++;
                        }
                    }
                    prof_last_disp_db_ns = db_now;
                    prof_last_disp_layer = layer_id;
                } else {
                    if (prof_last_disp_ready_ns > 0 && layer_id == prof_last_disp_layer && db_now > prof_last_disp_ready_ns) {
                        uint64_t dt = db_now - prof_last_disp_ready_ns;
                        if (dt < 200000000ULL) {
                            prof_f_comp_ns += dt;
                            prof_cnt_f_comp++;
                        }
                    }
                    prof_last_comb_db_ns = db_now;
                    prof_last_comb_layer = layer_id;
                }
            }

            if (ctx->is_mock) {
                const bool filter_combine =
                    (op_type == XMESH_OP_COMBINE && ctx->num_attn_groups > 1 && ctx->attn_group_size > 0);
                const uint64_t comb_mask = filter_combine
                    ? resolve_mb_group_mask(ctx, mb_id)
                    : 0ULL;
                uint64_t total_bytes = 0;
                int32_t sent_peers = 0;
                uint32_t masked_toks[XMESH_MAX_DOORBELL_PEERS]{};
                for (int32_t p = 0; p < num_peers; ++p) {
                    if (filter_combine && comb_mask != 0ULL &&
                        !is_peer_active_in_mask(p, comb_mask, ctx->num_attn_groups, ctx->attn_group_size)) {
                        masked_toks[p] = 0u;
                        continue;
                    }
                    sent_peers++;
                    uint64_t nb = db.peer_nbytes[p];
                    masked_toks[p] = db.peer_tokens[p];
                    total_bytes += nb;
                    if (nb > 0 && nb <= XMESH_INLINE_THRESHOLD) {
                        ctx->v2_stats.proxy_inline_posts++;
                    }
                }
                if (op_type == XMESH_OP_DISPATCH) {
                    ctx->stats.dispatch_posts += (uint64_t)sent_peers;
                    ctx->stats.dispatch_bytes += total_bytes;
                } else {
                    ctx->stats.combine_posts += (uint64_t)sent_peers;
                    ctx->stats.combine_bytes += total_bytes;
                }
                if (sent_peers > 1) {
                    ctx->v2_stats.proxy_chained_batches++;
                }

                if (ctx->proxy_mock_loopback.load(std::memory_order_acquire)) {
                    // Loopback fast completion: deliver directly to recv_flags[s]
                    wakeup_recv_slot(
                        &ctx->proxy_recv_flags[s],
                        next_ready_seq[(size_t)s],
                        (uint32_t)layer_id,
                        num_peers,
                        masked_toks,
                        XMESH_OK,
                        ctx->v2_stats);
                    clear_wd(s);
                    if (op_type == XMESH_OP_DISPATCH) {
                        clear_wd((XMESH_OP_COMBINE * max_mb + mb_id) * slots_per_mb + layer_slot);
                    }
                } else if (op_type == XMESH_OP_DISPATCH) {
                    // Arm roundtrip watchdog on partner COMBINE slot and self slot
                    uint64_t now = monotonic_ns();
                    int32_t partner = (XMESH_OP_COMBINE * max_mb + mb_id) * slots_per_mb + layer_slot;
                    set_wd(partner, now);
                    set_wd(s, now);
                }
            }
#ifdef __linux__
            else {
                const int32_t R = ctx->cfg.num_rails;
                const bool filter_combine =
                    (op_type == XMESH_OP_COMBINE && ctx->num_attn_groups > 1 && ctx->attn_group_size > 0);
                const uint64_t comb_mask = filter_combine
                    ? resolve_mb_group_mask(ctx, mb_id)
                    : 0ULL;
                for (int32_t p = 0; p < num_peers; ++p) {
                    if (filter_combine && comb_mask != 0ULL &&
                        !is_peer_active_in_mask(p, comb_mask, ctx->num_attn_groups, ctx->attn_group_size)) {
                        continue;
                    }
                    uint64_t nbytes = db.peer_nbytes[p];
                    uint32_t tok_cnt = db.peer_tokens[p];
                    const QpState& qs0 = ctx->qp_at(p, 0);
                    if (!qs0.qp || qs0.remote_num_peers == 0 || qs0.remote_slot_bytes == 0) {
                        ctx->v2_stats.proxy_async_faults++;
                        wakeup_all_slots_fault(ctx, num_slots, next_ready_seq, XMESH_ERR_INVAL);
                        clear_all_wd();
                        continue;
                    }
                    bool use_stripe = false;
                    if (R > 1 && nbytes > 0) {
                        if (ctx->cfg.rail_mode == XMESH_RAIL_STRIPE) {
                            use_stripe = true;
                        } else if (ctx->cfg.rail_mode == XMESH_RAIL_AUTO) {
                            use_stripe = (nbytes >= ctx->cfg.stripe_threshold);
                        }
                    }

                    uint64_t local_slot_off = xmesh_send_slot_offset(
                        ctx->cfg.num_peers, ctx->cfg.slot_bytes, mb_id, p);
                    uint64_t remote_slot_off = xmesh_recv_slot_offset(
                        (int32_t)qs0.remote_max_microbatches,
                        (int32_t)qs0.remote_num_peers,
                        qs0.remote_slot_bytes,
                        op_type,
                        mb_id,
                        ctx->my_index_on_peers[(size_t)p]);
                    uint32_t imm = xmesh_pack_imm(
                        (uint32_t)op_type,
                        use_stripe ? 1u : 0u,
                        (uint32_t)mb_id,
                        (uint32_t)layer_id,
                        tok_cnt);

                    if (!use_stripe) {
                        int32_t rail_idx = (ctx->cfg.local_global_rank + p + mb_id) % R;
                        if (rail_idx < 0) rail_idx += R;
                        qp_wr_batches[(size_t)p * (size_t)R + (size_t)rail_idx].push_back(
                            PendingWrDesc{mb_id, p, rail_idx, local_slot_off, remote_slot_off, nbytes, imm});
                    } else {
                        uint64_t base_chunk = (nbytes / (uint64_t)R) & ~63ULL;
                        uint64_t cursor = 0;
                        for (int32_t r = 0; r < R; ++r) {
                            uint64_t chunk_len = (r == R - 1) ? (nbytes - cursor) : base_chunk;
                            qp_wr_batches[(size_t)p * (size_t)R + (size_t)r].push_back(
                                PendingWrDesc{mb_id, p, r, local_slot_off + cursor,
                                              remote_slot_off + cursor, chunk_len, imm});
                            cursor += chunk_len;
                        }
                    }

                    if (op_type == XMESH_OP_DISPATCH) {
                        ctx->stats.dispatch_posts++;
                        ctx->stats.dispatch_bytes += nbytes;
                    } else {
                        ctx->stats.combine_posts++;
                        ctx->stats.combine_bytes += nbytes;
                    }
                }
                if (op_type == XMESH_OP_DISPATCH) {
                    uint64_t now = monotonic_ns();
                    int32_t partner = (XMESH_OP_COMBINE * max_mb + mb_id) * slots_per_mb + layer_slot;
                    set_wd(partner, now);
                }
            }
#endif
        }

#ifdef __linux__
        if (!ctx->is_mock && any_new_doorbell) {
            const int32_t R = ctx->cfg.num_rails;
            for (int32_t p = 0; p < ctx->cfg.num_peers; ++p) {
                for (int32_t r = 0; r < R; ++r) {
                    auto& batch = qp_wr_batches[(size_t)p * (size_t)R + (size_t)r];
                    if (!batch.empty()) {
                        uint64_t _tp0 = prof_on ? monotonic_ns() : 0ULL;
                        int rc = post_chained_rdma_writes(ctx, p, r, batch.data(), (int)batch.size());
                        if (prof_on) { prof_post_ns += (monotonic_ns() - _tp0); prof_cnt_post++; }
                        batch.clear();
                        if (rc != XMESH_OK) {
                            ctx->v2_stats.proxy_async_faults++;
                            wakeup_all_slots_fault(ctx, num_slots, next_ready_seq, rc);
                            clear_all_wd();
                        }
                    }
                }
            }
        }

        // 4. Real IB CQ polling + async event monitoring
        if (!ctx->is_mock) {
            if (prof_on && any_new_doorbell) {
                uint64_t t_post1 = monotonic_ns();
                // t_post0 was scoped above; approximate via post call below if needed
                (void)t_post1;
            }
            const uint64_t async_ev_mask = fast_poll ? 4095u : 63u;
            if ((loop_tick & async_ev_mask) == 0) {
                int ev_rc = check_async_ib_events(ctx);
                if (ev_rc != XMESH_OK) {
                    ctx->v2_stats.proxy_async_faults++;
                    wakeup_all_slots_fault(ctx, num_slots, next_ready_seq, ev_rc);
                    clear_all_wd();
                }
            }

            int r_cqe = poll_recv_cqs_once(ctx);
            if (r_cqe < 0) {
                ctx->v2_stats.proxy_async_faults++;
                wakeup_all_slots_fault(ctx, num_slots, next_ready_seq, r_cqe);
                clear_all_wd();
            } else if (r_cqe > 0) {
                did_work = true;
            }

            if ((loop_tick & 31u) == 0 || r_cqe > 0) {
                int s_rc = drain_all_send_cqs(ctx);
                if (s_rc < 0) {
                    ctx->v2_stats.proxy_async_faults++;
                    wakeup_all_slots_fault(ctx, num_slots, next_ready_seq, s_rc);
                    clear_all_wd();
                }
            }

            // Check arrival readiness per (op_type, mb_id)
            uint32_t out_toks[XMESH_MAX_DOORBELL_PEERS]{};
            for (int32_t op = 0; op < 2; ++op) {
                const bool filter_disp =
                    (op == XMESH_OP_DISPATCH && ctx->num_attn_groups > 1 && ctx->attn_group_size > 0);
                if (filter_disp && ctx->dispatch_hold.load(std::memory_order_acquire)) {
                    continue;
                }
                const int32_t op_gsize = filter_disp ? ctx->attn_group_size : 0;
                for (int32_t mb = 0; mb < max_mb; ++mb) {
                    uint64_t op_mask = 0ULL;
                    if (filter_disp) {
                        op_mask = resolve_mb_group_mask(ctx, mb);
                        if (op_mask == 0ULL) {
                            continue;
                        }
                    }
                    int32_t matched_layer = -1;
                    bool partial = false;
                    uint64_t partial_ns = UINT64_MAX;
                    uint32_t partial_layer = 0;
                    if (try_pop_ready_layer(
                            ctx, op, mb, -1, out_toks, &matched_layer, &partial, &partial_ns, &partial_layer,
                            op_mask, op_gsize)) {
                        int32_t layer_slot = (slots_per_mb > 1) ? (matched_layer % slots_per_mb) : 0;
                        int32_t s = (op * max_mb + mb) * slots_per_mb + layer_slot;
                        wakeup_recv_slot(
                            &ctx->proxy_recv_flags[s],
                            next_ready_seq[(size_t)s],
                            (uint32_t)matched_layer,
                            ctx->cfg.num_peers,
                            out_toks,
                            XMESH_OK,
                            ctx->v2_stats);
                        clear_wd(s);
                        if (op == XMESH_OP_COMBINE) {
                            clear_wd((XMESH_OP_DISPATCH * max_mb + mb) * slots_per_mb + layer_slot);
                        }
                        if (prof_on) {
                            uint64_t wk_now = monotonic_ns();
                            if (op == XMESH_OP_COMBINE) {
                                if (prof_last_disp_db_ns > 0 && matched_layer == prof_last_disp_layer && wk_now > prof_last_disp_db_ns) {
                                    uint64_t dt = wk_now - prof_last_disp_db_ns;
                                    if (dt < 200000000ULL) {
                                        prof_a_rtt_ns += dt;
                                        prof_cnt_a_rtt++;
                                        if (partial_ns < wk_now && (wk_now - partial_ns) < 200000000ULL) {
                                            prof_a_comb_skew_ns += (wk_now - partial_ns);
                                        }
                                    }
                                }
                                prof_last_comb_ready_ns = wk_now;
                                prof_last_comb_layer = matched_layer;
                            } else {
                                if (prof_last_comb_db_ns > 0 && wk_now > prof_last_comb_db_ns) {
                                    uint64_t dt = wk_now - prof_last_comb_db_ns;
                                    if (matched_layer > prof_last_comb_layer && dt < 200000000ULL) {
                                        prof_f_wait_ns += dt;
                                        prof_cnt_f_wait++;
                                    } else if (matched_layer <= prof_last_comb_layer && dt < 500000000ULL) {
                                        prof_f_interstep_ns += dt;
                                        prof_cnt_f_inter++;
                                    }
                                }
                                if (partial_ns < wk_now && (wk_now - partial_ns) < 200000000ULL) {
                                    prof_f_disp_skew_ns += (wk_now - partial_ns);
                                }
                                prof_last_disp_ready_ns = wk_now;
                                prof_last_disp_layer = matched_layer;
                            }
                            maybe_dump_prof(wk_now);
                        }
                        did_work = true;
                    } else if (partial) {
                        int32_t p_slot = (slots_per_mb > 1) ? (int32_t)(partial_layer % (uint32_t)slots_per_mb) : 0;
                        int32_t s_wd = (op * max_mb + mb) * slots_per_mb + p_slot;
                        if (!wd_active[(size_t)s_wd]) {
                            set_wd(s_wd, partial_ns);
                        }
                    }
                }
            }
        }
#else
        (void)any_new_doorbell;
        (void)loop_tick;
#endif
        if (ctx->is_mock && !ctx->proxy_mock_loopback.load(std::memory_order_acquire)) {
            uint32_t out_toks[XMESH_MAX_DOORBELL_PEERS]{};
            std::lock_guard<std::mutex> lk(ctx->mock_arrival_mu);
            for (int32_t op = 0; op < 2; ++op) {
                const bool filter_disp =
                    (op == XMESH_OP_DISPATCH && ctx->num_attn_groups > 1 && ctx->attn_group_size > 0);
                if (filter_disp && ctx->dispatch_hold.load(std::memory_order_acquire)) {
                    continue;
                }
                const int32_t op_gsize = filter_disp ? ctx->attn_group_size : 0;
                for (int32_t mb = 0; mb < max_mb; ++mb) {
                    uint64_t op_mask = 0ULL;
                    if (filter_disp) {
                        op_mask = resolve_mb_group_mask(ctx, mb);
                        if (op_mask == 0ULL) {
                            continue;
                        }
                    }
                    int32_t matched_layer = -1;
                    bool partial = false;
                    uint64_t partial_ns = UINT64_MAX;
                    uint32_t partial_layer = 0;
                    if (try_pop_ready_layer(
                            ctx, op, mb, -1, out_toks, &matched_layer, &partial, &partial_ns, &partial_layer,
                            op_mask, op_gsize)) {
                        int32_t layer_slot = (slots_per_mb > 1) ? (matched_layer % slots_per_mb) : 0;
                        int32_t s = (op * max_mb + mb) * slots_per_mb + layer_slot;
                        wakeup_recv_slot(
                            &ctx->proxy_recv_flags[s],
                            next_ready_seq[(size_t)s],
                            (uint32_t)matched_layer,
                            ctx->cfg.num_peers,
                            out_toks,
                            XMESH_OK,
                            ctx->v2_stats);
                        clear_wd(s);
                        if (op == XMESH_OP_COMBINE) {
                            clear_wd((XMESH_OP_DISPATCH * max_mb + mb) * slots_per_mb + layer_slot);
                        }
                        did_work = true;
                    } else if (partial) {
                        int32_t p_slot = (slots_per_mb > 1) ? (int32_t)(partial_layer % (uint32_t)slots_per_mb) : 0;
                        int32_t s_wd = (op * max_mb + mb) * slots_per_mb + p_slot;
                        if (!wd_active[(size_t)s_wd]) {
                            set_wd(s_wd, partial_ns);
                        }
                    }
                }
            }
        }

        // 5. Watchdog timeout check (O(1) skip if wd_active_count == 0!)
        if (wd_active_count > 0) {
            uint64_t now = monotonic_ns();
            for (int32_t s = 0; s < num_slots; ++s) {
                if (wd_active[(size_t)s] && (now - wd_start_ns[(size_t)s]) >= watchdog_ns) {
                    ctx->v2_stats.proxy_watchdog_trips++;
                    // [X2] Latch timeout across all slots so residual Graph layers fast-fail cleanly
                    wakeup_all_slots_fault(ctx, num_slots, next_ready_seq, XMESH_ERR_TIMEOUT);
                    clear_all_wd();
                    did_work = true;
                    break;
                }
            }
        }

        if (did_work) {
            idle_spins = 0;
        } else {
            idle_spins++;
            if (idle_spins < 65536u) {
                XMESH_CPU_PAUSE();
            } else if (idle_spins < 131072u) {
                std::this_thread::yield();
            } else {
                usleep((wd_active_count > 0) ? 50 : 100);
            }
        }
        ctx->proxy_loop_tick.fetch_add(1, std::memory_order_release);
    }
}

} // namespace

extern "C" {

int xmesh_list_devices(char* out_buf, size_t buf_len, int active_only) {
#ifdef __linux__
    int num_devs = 0;
    ibv_device** dev_list = ibv_get_device_list(&num_devs);
    if (!dev_list) {
        if (out_buf && buf_len > 0) out_buf[0] = '\0';
        return 0;
    }

    std::vector<std::string> names;
    for (int i = 0; i < num_devs; ++i) {
        const char* name = ibv_get_device_name(dev_list[i]);
        if (!name) continue;
        if (active_only) {
            ibv_context* ctx = ibv_open_device(dev_list[i]);
            if (!ctx) continue;
            ibv_port_attr pattr{};
            bool ok = (ibv_query_port(ctx, 1, &pattr) == 0 && pattr.state == IBV_PORT_ACTIVE);
            ibv_close_device(ctx);
            if (!ok) continue;
        }
        names.emplace_back(name);
    }
    ibv_free_device_list(dev_list);
    std::sort(names.begin(), names.end());

    if (out_buf && buf_len > 0) {
        out_buf[0] = '\0';
        size_t pos = 0;
        for (size_t i = 0; i < names.size(); ++i) {
            size_t need = names[i].size() + (i > 0 ? 1 : 0);
            if (pos + need + 1 > buf_len) break;
            if (i > 0) out_buf[pos++] = ',';
            memcpy(out_buf + pos, names[i].data(), names[i].size());
            pos += names[i].size();
            out_buf[pos] = '\0';
        }
    }
    return (int)names.size();
#else
    (void)active_only;
    if (out_buf && buf_len > 0) out_buf[0] = '\0';
    return 0;
#endif
}

int xmesh_create_mock(const xmesh_config_t* cfg, xmesh_ctx_t** out_ctx) {
    if (!cfg || !out_ctx) return XMESH_ERR_INVAL;
    if (cfg->num_peers <= 0 || cfg->num_peers > XMESH_MAX_DOORBELL_PEERS ||
        cfg->max_microbatches <= 0 || cfg->max_microbatches > XMESH_MAX_MB ||
        cfg->slot_bytes == 0) {
        return XMESH_ERR_INVAL;
    }
    xmesh_ctx* ctx = new xmesh_ctx();
    ctx->cfg = *cfg;
    if (ctx->cfg.num_rails <= 0) ctx->cfg.num_rails = 1;
    if (ctx->cfg.port_num <= 0) ctx->cfg.port_num = 1;
    if (ctx->cfg.cq_depth <= 0) ctx->cfg.cq_depth = 4096;
    if (ctx->cfg.sq_depth <= 0) ctx->cfg.sq_depth = 512;
    if (ctx->cfg.rx_depth <= 0) ctx->cfg.rx_depth = 512;
    if (ctx->cfg.stripe_threshold == 0) ctx->cfg.stripe_threshold = 65536;
    ctx->cfg.dev_names_csv = nullptr;
    ctx->is_mock = true;
    ctx->mr_mode = XMESH_MR_PINNED_HOST;
    ctx->rails.resize((size_t)ctx->cfg.num_rails);
    ctx->qps.resize((size_t)ctx->cfg.num_peers * (size_t)ctx->cfg.num_rails);
    ctx->slot_inflight.assign((size_t)ctx->cfg.max_microbatches * (size_t)ctx->cfg.num_peers, 0);
    ctx->arrivals.resize(2ULL * (size_t)ctx->cfg.max_microbatches *
                         (size_t)ctx->cfg.num_peers * (size_t)kArrivalSlotsPerPeer);
    *out_ctx = ctx;
    return XMESH_OK;
}

int xmesh_create(const xmesh_config_t* cfg, xmesh_ctx_t** out_ctx) {
#ifdef __linux__
    if (!cfg || !out_ctx) return XMESH_ERR_INVAL;
    if (cfg->num_peers <= 0 || cfg->max_microbatches <= 0 ||
        cfg->max_microbatches > XMESH_MAX_MB || cfg->slot_bytes == 0) {
        return XMESH_ERR_INVAL;
    }

    xmesh_ctx* ctx = new xmesh_ctx();
    ctx->cfg = *cfg;
    if (ctx->cfg.port_num <= 0) ctx->cfg.port_num = 1;
    if (ctx->cfg.cq_depth <= 0) ctx->cfg.cq_depth = 4096;
    if (ctx->cfg.sq_depth <= 0) ctx->cfg.sq_depth = 512;
    if (ctx->cfg.rx_depth <= 0) ctx->cfg.rx_depth = 512;
    if (ctx->cfg.stripe_threshold == 0) ctx->cfg.stripe_threshold = 65536;
    ctx->cfg.dev_names_csv = nullptr;

    int num_devs = 0;
    ibv_device** dev_list = ibv_get_device_list(&num_devs);
    if (!dev_list || num_devs <= 0) {
        if (dev_list) ibv_free_device_list(dev_list);
        delete ctx;
        return XMESH_ERR_NODEV;
    }

    std::vector<std::string> requested = split_csv(cfg->dev_names_csv);
    if (requested.empty() || (requested.size() == 1 && requested[0] == "auto")) {
        requested.clear();
        std::vector<std::string> preferred;
        std::vector<std::string> fallback;
        for (int i = 0; i < num_devs; ++i) {
            const char* nm = ibv_get_device_name(dev_list[i]);
            if (!nm) continue;
            ibv_context* tmp = ibv_open_device(dev_list[i]);
            if (!tmp) continue;
            ibv_port_attr pattr{};
            bool active = (ibv_query_port(tmp, (uint8_t)ctx->cfg.port_num, &pattr) == 0 &&
                           pattr.state == IBV_PORT_ACTIVE);
            ibv_close_device(tmp);
            if (!active) continue;
            if (strncmp(nm, "ib7s400", 7) == 0) {
                preferred.emplace_back(nm);
            } else {
                fallback.emplace_back(nm);
            }
        }
        std::sort(preferred.begin(), preferred.end());
        std::sort(fallback.begin(), fallback.end());
        requested = !preferred.empty() ? std::move(preferred) : std::move(fallback);
    }

    if (requested.empty()) {
        ibv_free_device_list(dev_list);
        delete ctx;
        return XMESH_ERR_NODEV;
    }

    if (ctx->cfg.num_rails <= 0) {
        ctx->cfg.num_rails = (int32_t)requested.size();
    }
    if (ctx->cfg.num_rails > XMESH_MAX_RAILS) {
        ibv_free_device_list(dev_list);
        delete ctx;
        return XMESH_ERR_INVAL;
    }

    ctx->rails.resize((size_t)ctx->cfg.num_rails);
    for (int32_t r = 0; r < ctx->cfg.num_rails; ++r) {
        const std::string& target_name = requested[(size_t)r % requested.size()];
        ibv_device* found = nullptr;
        for (int i = 0; i < num_devs; ++i) {
            const char* nm = ibv_get_device_name(dev_list[i]);
            if (nm && target_name == nm) {
                found = dev_list[i];
                break;
            }
        }
        if (!found) {
            ibv_free_device_list(dev_list);
            xmesh_destroy(ctx);
            return XMESH_ERR_NODEV;
        }
        RailState& rs = ctx->rails[(size_t)r];
        rs.dev_name = target_name;
        rs.port_num = (uint8_t)ctx->cfg.port_num;
        rs.ctx = ibv_open_device(found);
        if (!rs.ctx) {
            ibv_free_device_list(dev_list);
            xmesh_destroy(ctx);
            return XMESH_ERR_IO;
        }

        ibv_port_attr pattr{};
        if (ibv_query_port(rs.ctx, rs.port_num, &pattr) != 0 || pattr.state != IBV_PORT_ACTIVE) {
            ibv_free_device_list(dev_list);
            xmesh_destroy(ctx);
            return XMESH_ERR_NODEV;
        }
        rs.lid = pattr.lid;
        rs.link_layer = pattr.link_layer;
        rs.active_mtu = pattr.active_mtu;

        int gidx = ctx->cfg.gid_index;
        if (rs.link_layer == IBV_LINK_LAYER_ETHERNET && gidx == 0) {
            gidx = find_rocev2_gid_index(rs.ctx, rs.port_num, pattr.gid_tbl_len);
        }
        rs.gid_index = (uint8_t)gidx;
        if (ibv_query_gid(rs.ctx, rs.port_num, rs.gid_index, &rs.gid) != 0) {
            ibv_free_device_list(dev_list);
            xmesh_destroy(ctx);
            return XMESH_ERR_IO;
        }

        rs.pd = ibv_alloc_pd(rs.ctx);
        if (!rs.pd) {
            ibv_free_device_list(dev_list);
            xmesh_destroy(ctx);
            return XMESH_ERR_NOMEM;
        }
        rs.send_cq = ibv_create_cq(rs.ctx, ctx->cfg.cq_depth, nullptr, nullptr, 0);
        rs.recv_cq = ibv_create_cq(rs.ctx, ctx->cfg.cq_depth, nullptr, nullptr, 0);
        if (!rs.send_cq || !rs.recv_cq) {
            ibv_free_device_list(dev_list);
            xmesh_destroy(ctx);
            return XMESH_ERR_NOMEM;
        }
    }

    ibv_free_device_list(dev_list);

    ctx->qps.resize((size_t)ctx->cfg.num_peers * (size_t)ctx->cfg.num_rails);
    ctx->slot_inflight.assign((size_t)ctx->cfg.max_microbatches * (size_t)ctx->cfg.num_peers, 0);
    ctx->arrivals.resize(2ULL * (size_t)ctx->cfg.max_microbatches *
                         (size_t)ctx->cfg.num_peers * (size_t)kArrivalSlotsPerPeer);

    *out_ctx = ctx;
    return XMESH_OK;
#else
    (void)cfg;
    (void)out_ctx;
    return XMESH_ERR_NODEV;
#endif
}

int xmesh_probe_gpu_mr(xmesh_ctx_t* ctx, void* gpu_ptr, size_t size_bytes) {
#ifdef __linux__
    if (!ctx || !gpu_ptr || size_bytes == 0) return XMESH_ERR_INVAL;
    if (ctx->is_mock) return 0;
    const int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
    for (size_t r = 0; r < ctx->rails.size(); ++r) {
        ibv_mr* mr = ibv_reg_mr(ctx->rails[r].pd, gpu_ptr, size_bytes, access);
        if (!mr) {
            set_error(ctx, 0,
                      "GPU MR probe failed on rail %zu (%s): errno=%d (%s); falling back to pinned host",
                      r, ctx->rails[r].dev_name.c_str(), errno, strerror(errno));
            return 0;
        }
        ibv_dereg_mr(mr);
    }
    return 1;
#else
    (void)ctx;
    (void)gpu_ptr;
    (void)size_bytes;
    return 0;
#endif
}

int xmesh_register_buffers(
    xmesh_ctx_t* ctx,
    void* send_ptr,
    uint64_t send_bytes,
    void* recv_ptr,
    uint64_t recv_bytes,
    int32_t mr_mode) {
    if (!ctx || !send_ptr || !recv_ptr) return XMESH_ERR_INVAL;
    uint64_t min_send = (uint64_t)ctx->cfg.max_microbatches * (uint64_t)ctx->cfg.num_peers * ctx->cfg.slot_bytes;
    uint64_t min_recv = 2ULL * min_send;
    if (send_bytes < min_send || recv_bytes < min_recv) {
        return set_error(ctx, XMESH_ERR_INVAL,
                         "buffer too small: send=%llu (need %llu) recv=%llu (need %llu)",
                         (unsigned long long)send_bytes, (unsigned long long)min_send,
                         (unsigned long long)recv_bytes, (unsigned long long)min_recv);
    }

#ifdef __linux__
    if (!ctx->is_mock) {
        for (auto& rs : ctx->rails) {
            if (rs.send_mr) { ibv_dereg_mr(rs.send_mr); rs.send_mr = nullptr; }
            if (rs.recv_mr) { ibv_dereg_mr(rs.recv_mr); rs.recv_mr = nullptr; }
        }

        const int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
        for (size_t r = 0; r < ctx->rails.size(); ++r) {
            RailState& rs = ctx->rails[r];
            rs.send_mr = ibv_reg_mr(rs.pd, send_ptr, (size_t)send_bytes, access);
            if (!rs.send_mr) {
                int err = errno;
                for (auto& cleanup : ctx->rails) {
                    if (cleanup.send_mr) { ibv_dereg_mr(cleanup.send_mr); cleanup.send_mr = nullptr; }
                    if (cleanup.recv_mr) { ibv_dereg_mr(cleanup.recv_mr); cleanup.recv_mr = nullptr; }
                }
                return set_error(ctx, XMESH_ERR_IO,
                                 "ibv_reg_mr(send_buf) failed rail=%zu (%s): errno=%d (%s)",
                                 r, rs.dev_name.c_str(), err, strerror(err));
            }
            rs.recv_mr = ibv_reg_mr(rs.pd, recv_ptr, (size_t)recv_bytes, access);
            if (!rs.recv_mr) {
                int err = errno;
                for (auto& cleanup : ctx->rails) {
                    if (cleanup.send_mr) { ibv_dereg_mr(cleanup.send_mr); cleanup.send_mr = nullptr; }
                    if (cleanup.recv_mr) { ibv_dereg_mr(cleanup.recv_mr); cleanup.recv_mr = nullptr; }
                }
                return set_error(ctx, XMESH_ERR_IO,
                                 "ibv_reg_mr(recv_buf) failed rail=%zu (%s): errno=%d (%s)",
                                 r, rs.dev_name.c_str(), err, strerror(err));
            }
        }
    }
#endif

    ctx->send_buf = send_ptr;
    ctx->send_bytes = send_bytes;
    ctx->recv_buf = recv_ptr;
    ctx->recv_bytes = recv_bytes;
    ctx->mr_mode = mr_mode;
    return XMESH_OK;
}

int xmesh_alloc_pinned_buffers(
    xmesh_ctx_t* ctx,
    void** out_send_ptr,
    uint64_t* out_send_bytes,
    void** out_recv_ptr,
    uint64_t* out_recv_bytes) {
    if (!ctx) return XMESH_ERR_INVAL;
    uint64_t send_bytes = (uint64_t)ctx->cfg.max_microbatches * (uint64_t)ctx->cfg.num_peers * ctx->cfg.slot_bytes;
    uint64_t recv_bytes = 2ULL * send_bytes;

    void* s_ptr = nullptr;
    void* r_ptr = nullptr;
    if (posix_memalign(&s_ptr, 4096, (size_t)send_bytes) != 0 || !s_ptr) {
        return set_error(ctx, XMESH_ERR_NOMEM, "posix_memalign(send) failed");
    }
    if (posix_memalign(&r_ptr, 4096, (size_t)recv_bytes) != 0 || !r_ptr) {
        free(s_ptr);
        return set_error(ctx, XMESH_ERR_NOMEM, "posix_memalign(recv) failed");
    }
    memset(s_ptr, 0, (size_t)send_bytes);
    memset(r_ptr, 0, (size_t)recv_bytes);
    (void)mlock(s_ptr, (size_t)send_bytes);
    (void)mlock(r_ptr, (size_t)recv_bytes);

    int rc = xmesh_register_buffers(ctx, s_ptr, send_bytes, r_ptr, recv_bytes, XMESH_MR_PINNED_HOST);
    if (rc != XMESH_OK) {
        (void)munlock(s_ptr, (size_t)send_bytes);
        (void)munlock(r_ptr, (size_t)recv_bytes);
        free(s_ptr);
        free(r_ptr);
        return rc;
    }

    ctx->owns_pinned_buffers = true;
    if (out_send_ptr)   *out_send_ptr   = s_ptr;
    if (out_send_bytes) *out_send_bytes = send_bytes;
    if (out_recv_ptr)   *out_recv_ptr   = r_ptr;
    if (out_recv_bytes) *out_recv_bytes = recv_bytes;
    return XMESH_OK;
}

int xmesh_init_endpoints(
    xmesh_ctx_t* ctx,
    const int32_t* peer_global_ranks,
    const int32_t* my_index_on_peers,
    xmesh_rail_endpoint_t* local_eps) {
#ifdef __linux__
    if (!ctx || !peer_global_ranks || !my_index_on_peers || !local_eps) {
        return XMESH_ERR_INVAL;
    }
    if (ctx->is_mock) return XMESH_OK;
    if (!ctx->send_buf || !ctx->recv_buf) {
        return set_error(ctx, XMESH_ERR_INVAL, "must register buffers before init_endpoints");
    }

    ctx->peer_global_ranks.assign(peer_global_ranks, peer_global_ranks + ctx->cfg.num_peers);
    ctx->my_index_on_peers.assign(my_index_on_peers, my_index_on_peers + ctx->cfg.num_peers);

    uint32_t pid_mix = (uint32_t)getpid() ^ ((uint32_t)ctx->cfg.local_global_rank * 2654435761u);

    for (int32_t p = 0; p < ctx->cfg.num_peers; ++p) {
        for (int32_t r = 0; r < ctx->cfg.num_rails; ++r) {
            RailState& rs = ctx->rails[(size_t)r];
            QpState& qs = ctx->qp_at(p, r);
            if (qs.qp) {
                ibv_destroy_qp(qs.qp);
                qs.qp = nullptr;
            }

            ibv_qp_init_attr init_attr{};
            init_attr.qp_type = IBV_QPT_RC;
            init_attr.send_cq = rs.send_cq;
            init_attr.recv_cq = rs.recv_cq;
            init_attr.sq_sig_all = 0;
            init_attr.cap.max_send_wr = (uint32_t)ctx->cfg.sq_depth;
            init_attr.cap.max_recv_wr = (uint32_t)ctx->cfg.rx_depth;
            init_attr.cap.max_send_sge = 4;
            init_attr.cap.max_recv_sge = 1;
            init_attr.cap.max_inline_data = XMESH_INLINE_THRESHOLD;

            qs.qp = ibv_create_qp(rs.pd, &init_attr);
            if (!qs.qp) {
                init_attr.cap.max_inline_data = 64;
                qs.qp = ibv_create_qp(rs.pd, &init_attr);
            }
            if (!qs.qp) {
                init_attr.cap.max_inline_data = 0;
                qs.qp = ibv_create_qp(rs.pd, &init_attr);
            }
            if (!qs.qp) {
                return set_error(ctx, XMESH_ERR_IO,
                                 "ibv_create_qp failed peer=%d rail=%d errno=%d (%s)",
                                 p, r, errno, strerror(errno));
            }
            qs.max_inline_data = init_attr.cap.max_inline_data;

            ibv_qp_attr attr{};
            attr.qp_state = IBV_QPS_INIT;
            attr.pkey_index = 0;
            attr.port_num = rs.port_num;
            attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
            int mask = IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS;
            int rc = ibv_modify_qp(qs.qp, &attr, mask);
            if (rc != 0) {
                return set_error(ctx, XMESH_ERR_IO,
                                 "ibv_modify_qp(INIT) failed peer=%d rail=%d rc=%d (%s)",
                                 p, r, rc, strerror(rc));
            }

            qs.local_psn = (pid_mix + (uint32_t)p * 7919u + (uint32_t)r * 1013u) & 0xFFFFFFu;
            qs.inflight_sends = 0;
            qs.rx_deficit = 0;

            xmesh_rail_endpoint_t& ep = local_eps[(size_t)p * (size_t)ctx->cfg.num_rails + (size_t)r];
            memset(&ep, 0, sizeof(ep));
            snprintf(ep.dev_name, sizeof(ep.dev_name), "%s", rs.dev_name.c_str());
            ep.lid = rs.lid;
            memcpy(ep.gid, rs.gid.raw, 16);
            ep.qpn = qs.qp->qp_num;
            ep.psn = qs.local_psn;
            ep.recv_rkey = rs.recv_mr->rkey;
            ep.recv_addr = (uint64_t)(uintptr_t)ctx->recv_buf;
            ep.slot_bytes = ctx->cfg.slot_bytes;
            ep.num_peers = (uint32_t)ctx->cfg.num_peers;
            ep.max_microbatches = (uint32_t)ctx->cfg.max_microbatches;
            ep.port_num = rs.port_num;
            ep.link_layer = rs.link_layer;
            ep.active_mtu = rs.active_mtu;
        }
    }
    return XMESH_OK;
#else
    (void)ctx;
    (void)peer_global_ranks;
    (void)my_index_on_peers;
    (void)local_eps;
    return XMESH_ERR_NODEV;
#endif
}

int xmesh_connect_endpoints(
    xmesh_ctx_t* ctx,
    const xmesh_rail_endpoint_t* remote_eps) {
#ifdef __linux__
    if (!ctx || !remote_eps) return XMESH_ERR_INVAL;
    if (ctx->is_mock) return XMESH_OK;

    for (int32_t p = 0; p < ctx->cfg.num_peers; ++p) {
        for (int32_t r = 0; r < ctx->cfg.num_rails; ++r) {
            const RailState& rs = ctx->rails[(size_t)r];
            QpState& qs = ctx->qp_at(p, r);
            if (!qs.qp) {
                return set_error(ctx, XMESH_ERR_INVAL, "QP not initialized peer=%d rail=%d", p, r);
            }
            const xmesh_rail_endpoint_t& rep = remote_eps[(size_t)p * (size_t)ctx->cfg.num_rails + (size_t)r];
            if (rep.num_peers == 0 || rep.slot_bytes == 0 || rep.max_microbatches == 0) {
                return set_error(ctx, XMESH_ERR_INVAL,
                                 "invalid remote endpoint metadata peer=%d rail=%d (num_peers=%u slot_bytes=%llu max_mb=%u)",
                                 p, r, rep.num_peers, (unsigned long long)rep.slot_bytes, rep.max_microbatches);
            }
            qs.remote_recv_rkey = rep.recv_rkey;
            qs.remote_recv_addr = rep.recv_addr;
            qs.remote_slot_bytes = rep.slot_bytes;
            qs.remote_num_peers = rep.num_peers;
            qs.remote_max_microbatches = rep.max_microbatches;

            ibv_qp_attr rtr_attr{};
            rtr_attr.qp_state = IBV_QPS_RTR;
            uint8_t min_mtu = std::min(rs.active_mtu, rep.active_mtu);
            if (min_mtu < IBV_MTU_256 || min_mtu > IBV_MTU_4096) min_mtu = IBV_MTU_4096;
            rtr_attr.path_mtu = (enum ibv_mtu)min_mtu;
            rtr_attr.dest_qp_num = rep.qpn;
            rtr_attr.rq_psn = rep.psn & 0xFFFFFFu;
            rtr_attr.max_dest_rd_atomic = 1;
            rtr_attr.min_rnr_timer = 12;

            rtr_attr.ah_attr.port_num = rs.port_num;
            rtr_attr.ah_attr.dlid = rep.lid;
            rtr_attr.ah_attr.sl = 0;
            rtr_attr.ah_attr.src_path_bits = 0;

            bool need_grh = (ctx->cfg.use_grh != 0) ||
                            (rs.link_layer == IBV_LINK_LAYER_ETHERNET) ||
                            (rep.link_layer == IBV_LINK_LAYER_ETHERNET);
            if (need_grh) {
                rtr_attr.ah_attr.is_global = 1;
                memcpy(rtr_attr.ah_attr.grh.dgid.raw, rep.gid, 16);
                rtr_attr.ah_attr.grh.sgid_index = rs.gid_index;
                rtr_attr.ah_attr.grh.hop_limit = 64;
                rtr_attr.ah_attr.grh.traffic_class = 0;
            } else {
                rtr_attr.ah_attr.is_global = 0;
            }

            int rtr_mask = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                           IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                           IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
            int rc = ibv_modify_qp(qs.qp, &rtr_attr, rtr_mask);
            if (rc != 0) {
                return set_error(ctx, XMESH_ERR_IO,
                                 "ibv_modify_qp(RTR) failed peer=%d rail=%d rc=%d (%s) dlid=%u dqpn=%u",
                                 p, r, rc, strerror(rc), rep.lid, rep.qpn);
            }

            rc = post_recv_batch(ctx, p, r, ctx->cfg.rx_depth);
            if (rc != XMESH_OK) return rc;

            ibv_qp_attr rts_attr{};
            rts_attr.qp_state = IBV_QPS_RTS;
            rts_attr.timeout = 14;
            rts_attr.retry_cnt = 7;
            rts_attr.rnr_retry = 7;
            rts_attr.sq_psn = qs.local_psn & 0xFFFFFFu;
            rts_attr.max_rd_atomic = 1;

            int rts_mask = IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                           IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC;
            rc = ibv_modify_qp(qs.qp, &rts_attr, rts_mask);
            if (rc != 0) {
                return set_error(ctx, XMESH_ERR_IO,
                                 "ibv_modify_qp(RTS) failed peer=%d rail=%d rc=%d (%s)",
                                 p, r, rc, strerror(rc));
            }
        }
    }
    return XMESH_OK;
#else
    (void)ctx;
    (void)remote_eps;
    return XMESH_ERR_NODEV;
#endif
}

int xmesh_post_send_peer(
    xmesh_ctx_t* ctx,
    int32_t op_type,
    int32_t mb_id,
    int32_t layer_id,
    int32_t peer_idx,
    uint64_t nbytes,
    uint32_t token_count) {
#ifdef __linux__
    if (!ctx) return XMESH_ERR_INVAL;
    if ((op_type != XMESH_OP_DISPATCH && op_type != XMESH_OP_COMBINE) ||
        mb_id < 0 || mb_id >= ctx->cfg.max_microbatches ||
        layer_id < 0 || layer_id > XMESH_MAX_LAYER_ID ||
        peer_idx < 0 || peer_idx >= ctx->cfg.num_peers ||
        nbytes > ctx->cfg.slot_bytes ||
        token_count > XMESH_MAX_TOKEN_CNT) {
        return set_error(ctx, XMESH_ERR_INVAL,
                         "invalid send args op=%d mb=%d layer=%d peer=%d nbytes=%llu tok=%u",
                         op_type, mb_id, layer_id, peer_idx,
                         (unsigned long long)nbytes, token_count);
    }

    int32_t& slot_cnt = ctx->slot_inflight[(size_t)mb_id * (size_t)ctx->cfg.num_peers + (size_t)peer_idx];
    if (slot_cnt > 0) {
        uint64_t start_ns = monotonic_ns();
        while (slot_cnt > 0) {
            int rc = drain_all_send_cqs(ctx);
            if (rc < 0) return rc;
            if (slot_cnt == 0) break;
            if ((monotonic_ns() - start_ns) > 30000000000ULL) {
                return set_error(ctx, XMESH_ERR_TIMEOUT,
                                 "timeout waiting for send slot reuse mb=%d peer=%d", mb_id, peer_idx);
            }
            XMESH_CPU_PAUSE();
        }
    }

    const int32_t R = ctx->cfg.num_rails;
    bool use_stripe = false;
    if (R > 1 && nbytes > 0) {
        if (ctx->cfg.rail_mode == XMESH_RAIL_STRIPE) {
            use_stripe = true;
        } else if (ctx->cfg.rail_mode == XMESH_RAIL_AUTO) {
            use_stripe = (nbytes >= ctx->cfg.stripe_threshold);
        }
    }

    const QpState& qs0 = ctx->qp_at(peer_idx, 0);
    if (!qs0.qp || qs0.remote_num_peers == 0 || qs0.remote_slot_bytes == 0 || qs0.remote_max_microbatches == 0) {
        return set_error(ctx, XMESH_ERR_INVAL, "peer=%d not connected", peer_idx);
    }
    if ((uint32_t)mb_id >= qs0.remote_max_microbatches) {
        return set_error(ctx, XMESH_ERR_INVAL,
                         "mb_id=%d >= remote_max_microbatches=%u on peer=%d",
                         mb_id, qs0.remote_max_microbatches, peer_idx);
    }
    if (nbytes > qs0.remote_slot_bytes) {
        return set_error(ctx, XMESH_ERR_INVAL,
                         "nbytes=%llu exceeds remote_slot_bytes=%llu on peer=%d",
                         (unsigned long long)nbytes, (unsigned long long)qs0.remote_slot_bytes, peer_idx);
    }

    uint64_t local_slot_off = xmesh_send_slot_offset(ctx->cfg.num_peers, ctx->cfg.slot_bytes, mb_id, peer_idx);
    uint64_t remote_slot_off = xmesh_recv_slot_offset(
        (int32_t)qs0.remote_max_microbatches,
        (int32_t)qs0.remote_num_peers,
        qs0.remote_slot_bytes,
        op_type,
        mb_id,
        ctx->my_index_on_peers[(size_t)peer_idx]);

    uint32_t imm = xmesh_pack_imm(
        (uint32_t)op_type,
        use_stripe ? 1u : 0u,
        (uint32_t)mb_id,
        (uint32_t)layer_id,
        token_count);

    if (!use_stripe) {
        int32_t rail_idx = (ctx->cfg.local_global_rank + peer_idx + mb_id) % R;
        if (rail_idx < 0) rail_idx += R;
        int rc = post_single_rdma_write(
            ctx, peer_idx, rail_idx, mb_id,
            local_slot_off, remote_slot_off, nbytes, imm);
        if (rc != XMESH_OK) return rc;
    } else {
        uint64_t base_chunk = (nbytes / (uint64_t)R) & ~63ULL;
        uint64_t cursor = 0;
        for (int32_t r = 0; r < R; ++r) {
            uint64_t chunk_len = (r == R - 1) ? (nbytes - cursor) : base_chunk;
            int rc = post_single_rdma_write(
                ctx, peer_idx, r, mb_id,
                local_slot_off + cursor,
                remote_slot_off + cursor,
                chunk_len, imm);
            if (rc != XMESH_OK) return rc;
            cursor += chunk_len;
        }
    }

    if (op_type == XMESH_OP_DISPATCH) {
        ctx->stats.dispatch_posts++;
        ctx->stats.dispatch_bytes += nbytes;
    } else {
        ctx->stats.combine_posts++;
        ctx->stats.combine_bytes += nbytes;
    }
    return XMESH_OK;
#else
    (void)ctx; (void)op_type; (void)mb_id; (void)layer_id;
    (void)peer_idx; (void)nbytes; (void)token_count;
    return XMESH_ERR_NODEV;
#endif
}

int xmesh_post_send_all(
    xmesh_ctx_t* ctx,
    int32_t op_type,
    int32_t mb_id,
    int32_t layer_id,
    const uint64_t* peer_nbytes,
    const uint32_t* peer_token_counts) {
    if (!ctx || !peer_nbytes || !peer_token_counts) return XMESH_ERR_INVAL;
    if ((op_type != XMESH_OP_DISPATCH && op_type != XMESH_OP_COMBINE) ||
        mb_id < 0 || mb_id >= ctx->cfg.max_microbatches ||
        layer_id < 0 || layer_id > XMESH_MAX_LAYER_ID) {
        return XMESH_ERR_INVAL;
    }
    const bool filter_combine =
        (op_type == XMESH_OP_COMBINE && ctx->num_attn_groups > 1 && ctx->attn_group_size > 0);
    const uint64_t comb_mask = filter_combine
        ? resolve_mb_group_mask(ctx, mb_id)
        : 0ULL;

    if (ctx->is_mock) {
        for (int32_t p = 0; p < ctx->cfg.num_peers; ++p) {
            if (filter_combine && comb_mask != 0ULL &&
                !is_peer_active_in_mask(p, comb_mask, ctx->num_attn_groups, ctx->attn_group_size)) {
                continue;
            }
            if (op_type == XMESH_OP_DISPATCH) {
                ctx->stats.dispatch_posts++;
                ctx->stats.dispatch_bytes += peer_nbytes[p];
            } else {
                ctx->stats.combine_posts++;
                ctx->stats.combine_bytes += peer_nbytes[p];
            }
        }
        return XMESH_OK;
    }

    for (int32_t p = 0; p < ctx->cfg.num_peers; ++p) {
        if (filter_combine && comb_mask != 0ULL &&
            !is_peer_active_in_mask(p, comb_mask, ctx->num_attn_groups, ctx->attn_group_size)) {
            continue;
        }
        int rc = xmesh_post_send_peer(
            ctx, op_type, mb_id, layer_id, p, peer_nbytes[p], peer_token_counts[p]);
        if (rc != XMESH_OK) return rc;
    }
    return XMESH_OK;
}

int xmesh_wait_op(
    xmesh_ctx_t* ctx,
    int32_t op_type,
    int32_t mb_id,
    int32_t layer_id,
    int32_t timeout_ms,
    uint32_t* out_token_counts,
    int32_t* out_layer_id) {
    if (!ctx) return XMESH_ERR_INVAL;
    if ((op_type != XMESH_OP_DISPATCH && op_type != XMESH_OP_COMBINE) ||
        mb_id < 0 || mb_id >= ctx->cfg.max_microbatches ||
        layer_id > XMESH_MAX_LAYER_ID) {
        return XMESH_ERR_INVAL;
    }

    const bool filter_dispatch =
        (op_type == XMESH_OP_DISPATCH && ctx->num_attn_groups > 1 && ctx->attn_group_size > 0);
    uint64_t active_mask = 0ULL;
    int32_t active_gsize = 0;
    if (filter_dispatch) {
        active_mask = resolve_mb_group_mask(ctx, mb_id);
        if (active_mask == 0ULL) {
            return set_error(ctx, XMESH_ERR_INVAL,
                             "active_attn_group_mask=0 unset for num_attn_groups=%d (mb=%d)",
                             ctx->num_attn_groups, mb_id);
        }
        active_gsize = ctx->attn_group_size;
    }

    if (ctx->is_mock) {
        uint64_t start_ns = monotonic_ns();
        uint64_t deadline_ns = (timeout_ms > 0) ? (start_ns + (uint64_t)timeout_ms * 1000000ULL) : 0ULL;
        while (true) {
            {
                std::lock_guard<std::mutex> lk(ctx->mock_arrival_mu);
                if (try_pop_ready_layer(
                        ctx, op_type, mb_id, layer_id, out_token_counts, out_layer_id,
                        nullptr, nullptr, nullptr, active_mask, active_gsize)) {
                    return XMESH_OK;
                }
            }
            if (timeout_ms == 0) {
                return -EAGAIN;
            }
            if (timeout_ms > 0 && monotonic_ns() >= deadline_ns) {
                return set_error(ctx, XMESH_ERR_TIMEOUT,
                                 "wait_op(mock) timeout (%d ms) op=%d mb=%d layer=%d",
                                 timeout_ms, op_type, mb_id, layer_id);
            }
            usleep(50);
        }
    }

#ifdef __linux__
    uint64_t start_ns = monotonic_ns();
    uint64_t deadline_ns = (timeout_ms > 0) ? (start_ns + (uint64_t)timeout_ms * 1000000ULL) : 0ULL;
    uint32_t spin = 0;

    while (true) {
        if (try_pop_ready_layer(
                ctx, op_type, mb_id, layer_id, out_token_counts, out_layer_id,
                nullptr, nullptr, nullptr, active_mask, active_gsize)) {
            return XMESH_OK;
        }

        int rc = poll_recv_cqs_once(ctx);
        if (rc < 0) return rc;

        if ((spin & 255u) == 0) {
            int s_rc = drain_all_send_cqs(ctx);
            if (s_rc < 0) return s_rc;
        }

        if (timeout_ms == 0) {
            return -EAGAIN;
        }

        if ((spin & 1023u) == 0 && timeout_ms > 0) {
            if (monotonic_ns() >= deadline_ns) {
                std::string missing;
                for (int32_t p = 0; p < ctx->cfg.num_peers; ++p) {
                    if (filter_dispatch &&
                        !is_peer_active_in_mask(p, active_mask, ctx->num_attn_groups, active_gsize)) {
                        continue;
                    }
                    ArrivalEntry* bucket = ctx->arrival_bucket(op_type, mb_id, p);
                    bool found = false;
                    for (int s = 0; s < kArrivalSlotsPerPeer; ++s) {
                        if (bucket[s].active &&
                            (layer_id < 0 || bucket[s].layer_id == (uint32_t)layer_id) &&
                            bucket[s].arrived_cqes >= bucket[s].expected_cqes) {
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        if (!missing.empty()) missing += ",";
                        missing += std::to_string(p);
                    }
                }
                return set_error(ctx, XMESH_ERR_TIMEOUT,
                                 "wait_op timeout (%d ms) op=%d mb=%d layer=%d missing_peers=[%s]",
                                 timeout_ms, op_type, mb_id, layer_id, missing.c_str());
            }
        }

        spin++;
        XMESH_CPU_PAUSE();
    }
#else
    return XMESH_ERR_NODEV;
#endif
}

int xmesh_flush_sends(xmesh_ctx_t* ctx, int32_t mb_id, int32_t timeout_ms) {
    if (!ctx) return XMESH_ERR_INVAL;
    if (mb_id >= ctx->cfg.max_microbatches) return XMESH_ERR_INVAL;
    if (ctx->is_mock) return XMESH_OK;

#ifdef __linux__
    uint64_t start_ns = monotonic_ns();
    uint64_t deadline_ns = (timeout_ms > 0) ? (start_ns + (uint64_t)timeout_ms * 1000000ULL) : 0ULL;

    while (true) {
        int rc = drain_all_send_cqs(ctx);
        if (rc < 0) return rc;

        int32_t rem = 0;
        if (mb_id < 0) {
            for (int32_t v : ctx->slot_inflight) rem += v;
        } else {
            for (int32_t p = 0; p < ctx->cfg.num_peers; ++p) {
                rem += ctx->slot_inflight[(size_t)mb_id * (size_t)ctx->cfg.num_peers + (size_t)p];
            }
        }
        if (rem == 0) return XMESH_OK;
        if (timeout_ms == 0) return -EAGAIN;
        if (timeout_ms > 0 && monotonic_ns() >= deadline_ns) {
            return set_error(ctx, XMESH_ERR_TIMEOUT,
                             "flush_sends timeout mb=%d remaining=%d", mb_id, rem);
        }
        XMESH_CPU_PAUSE();
    }
#else
    (void)timeout_ms;
    return XMESH_ERR_NODEV;
#endif
}

int xmesh_start_graph_proxy_ex(
    xmesh_ctx_t* ctx,
    int32_t cpu_core_id,
    xmesh_doorbell_slot_t* send_doorbells,
    xmesh_recv_ready_slot_t* recv_flags,
    int32_t slots_per_mb,
    int32_t watchdog_timeout_ms) {
    if (!ctx || !send_doorbells || !recv_flags ||
        slots_per_mb <= 0 || slots_per_mb > XMESH_MAX_RING_SLOTS) {
        return XMESH_ERR_INVAL;
    }
    if (ctx->cfg.num_peers > XMESH_MAX_DOORBELL_PEERS) {
        return set_error(ctx, XMESH_ERR_INVAL,
                         "num_peers=%d exceeds XMESH_MAX_DOORBELL_PEERS=%d",
                         ctx->cfg.num_peers, XMESH_MAX_DOORBELL_PEERS);
    }
    if (ctx->proxy_running.load(std::memory_order_acquire)) {
        return set_error(ctx, XMESH_ERR_INVAL, "graph proxy already running");
    }

    ctx->proxy_cpu_core_id = cpu_core_id;
    ctx->proxy_slots_per_mb = slots_per_mb;
    ctx->proxy_send_doorbells = send_doorbells;
    ctx->proxy_recv_flags = recv_flags;
    ctx->proxy_watchdog_ms = (watchdog_timeout_ms > 0) ? watchdog_timeout_ms : XMESH_DEFAULT_WATCHDOG_MS;
    ctx->proxy_injected_fault.store(0, std::memory_order_release);
    ctx->proxy_latched_error.store(0, std::memory_order_release);
    ctx->proxy_reset_req.store(false, std::memory_order_release);
    ctx->proxy_arm_mask.store(0, std::memory_order_release);
    ctx->proxy_ready.store(false, std::memory_order_release);
    ctx->proxy_stop.store(false, std::memory_order_release);
    ctx->proxy_running.store(true, std::memory_order_release);
    ctx->proxy_thread = std::thread(graph_proxy_loop, ctx);
    while (!ctx->proxy_ready.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    return XMESH_OK;
}

int xmesh_start_graph_proxy(
    xmesh_ctx_t* ctx,
    int32_t cpu_core_id,
    xmesh_doorbell_slot_t* send_doorbells,
    xmesh_recv_ready_slot_t* recv_flags,
    int32_t watchdog_timeout_ms) {
    return xmesh_start_graph_proxy_ex(
        ctx, cpu_core_id, send_doorbells, recv_flags, 1, watchdog_timeout_ms);
}

int xmesh_stop_graph_proxy(xmesh_ctx_t* ctx) {
    if (!ctx) return XMESH_ERR_INVAL;
    if (!ctx->proxy_running.load(std::memory_order_acquire)) {
        return XMESH_OK;
    }
    ctx->proxy_stop.store(true, std::memory_order_release);
    if (ctx->proxy_thread.joinable()) {
        ctx->proxy_thread.join();
    }
    ctx->proxy_running.store(false, std::memory_order_release);
    ctx->proxy_send_doorbells = nullptr;
    ctx->proxy_recv_flags = nullptr;
    return XMESH_OK;
}

int xmesh_alloc_doorbell_arrays_ex(
    int32_t max_microbatches,
    int32_t slots_per_mb,
    xmesh_doorbell_slot_t** out_send_doorbells,
    xmesh_recv_ready_slot_t** out_recv_flags) {
    if (max_microbatches <= 0 || max_microbatches > XMESH_MAX_MB ||
        slots_per_mb <= 0 || slots_per_mb > XMESH_MAX_RING_SLOTS ||
        !out_send_doorbells || !out_recv_flags) {
        return XMESH_ERR_INVAL;
    }
    size_t count = (size_t)(2 * max_microbatches) * (size_t)slots_per_mb;
    size_t db_bytes = count * sizeof(xmesh_doorbell_slot_t);
    size_t rf_bytes = count * sizeof(xmesh_recv_ready_slot_t);
    db_bytes = ((db_bytes + 4095u) / 4096u) * 4096u;
    rf_bytes = ((rf_bytes + 4095u) / 4096u) * 4096u;

    void* db_ptr = nullptr;
    void* rf_ptr = nullptr;
    if (posix_memalign(&db_ptr, 4096, db_bytes) != 0 || !db_ptr) {
        return XMESH_ERR_NOMEM;
    }
    if (posix_memalign(&rf_ptr, 4096, rf_bytes) != 0 || !rf_ptr) {
        free(db_ptr);
        return XMESH_ERR_NOMEM;
    }
    memset(db_ptr, 0, db_bytes);
    memset(rf_ptr, 0, rf_bytes);
    (void)mlock(db_ptr, db_bytes);
    (void)mlock(rf_ptr, rf_bytes);

    *out_send_doorbells = reinterpret_cast<xmesh_doorbell_slot_t*>(db_ptr);
    *out_recv_flags = reinterpret_cast<xmesh_recv_ready_slot_t*>(rf_ptr);
    return XMESH_OK;
}

int xmesh_alloc_doorbell_arrays(
    int32_t max_microbatches,
    xmesh_doorbell_slot_t** out_send_doorbells,
    xmesh_recv_ready_slot_t** out_recv_flags) {
    return xmesh_alloc_doorbell_arrays_ex(
        max_microbatches, 1, out_send_doorbells, out_recv_flags);
}

void xmesh_free_doorbell_arrays(
    xmesh_doorbell_slot_t* send_doorbells,
    xmesh_recv_ready_slot_t* recv_flags) {
    if (send_doorbells) {
        free(send_doorbells);
    }
    if (recv_flags) {
        free(recv_flags);
    }
}

int xmesh_graph_proxy_set_mock_loopback(xmesh_ctx_t* ctx, int32_t enable) {
    if (!ctx) return XMESH_ERR_INVAL;
    ctx->proxy_mock_loopback.store(enable != 0, std::memory_order_release);
    return XMESH_OK;
}

int xmesh_graph_proxy_inject_fault(xmesh_ctx_t* ctx, int32_t error_code) {
    if (!ctx || error_code == 0) return XMESH_ERR_INVAL;
    ctx->proxy_injected_fault.store(error_code, std::memory_order_release);
    return XMESH_OK;
}

int xmesh_graph_proxy_arm_watchdog(xmesh_ctx_t* ctx, int32_t op_type, int32_t mb_id) {
    if (!ctx || (op_type != XMESH_OP_DISPATCH && op_type != XMESH_OP_COMBINE) ||
        mb_id < 0 || mb_id >= ctx->cfg.max_microbatches) {
        return XMESH_ERR_INVAL;
    }
    int32_t slot = op_type * ctx->cfg.max_microbatches + mb_id;
    if (slot >= 32) return XMESH_ERR_INVAL;
    ctx->proxy_arm_mask.fetch_or(1u << slot, std::memory_order_acq_rel);
    return XMESH_OK;
}

int xmesh_graph_proxy_reset_fault(xmesh_ctx_t* ctx) {
    if (!ctx) return XMESH_ERR_INVAL;
    if (!ctx->proxy_running.load(std::memory_order_acquire)) {
        ctx->proxy_latched_error.store(0, std::memory_order_release);
        ctx->proxy_injected_fault.store(0, std::memory_order_release);
        return XMESH_OK;
    }
    ctx->proxy_reset_req.store(true, std::memory_order_release);
    uint64_t t0 = monotonic_ns();
    while (ctx->proxy_reset_req.load(std::memory_order_acquire)) {
        if ((monotonic_ns() - t0) > 1000000000ULL) {
            return XMESH_ERR_TIMEOUT;
        }
        std::this_thread::yield();
    }
    return XMESH_OK;
}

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
    uint32_t* out_go_seq) {
    if (!send_doorbells || max_microbatches <= 0 || max_microbatches > XMESH_MAX_MB ||
        slots_per_mb <= 0 || slots_per_mb > XMESH_MAX_RING_SLOTS ||
        (op_type != XMESH_OP_DISPATCH && op_type != XMESH_OP_COMBINE) ||
        mb_id < 0 || mb_id >= max_microbatches ||
        num_peers < 0 || num_peers > XMESH_MAX_DOORBELL_PEERS) {
        return XMESH_ERR_INVAL;
    }
    int32_t layer_slot = (slots_per_mb > 1) ? (int32_t)(layer_id % (uint32_t)slots_per_mb) : 0;
    int32_t idx = (op_type * max_microbatches + mb_id) * slots_per_mb + layer_slot;
    xmesh_doorbell_slot_t& db = send_doorbells[idx];
    db.op_type = (uint32_t)op_type;
    db.mb_id = (uint32_t)mb_id;
    db.layer_id = layer_id;
    db.wire_dtype = wire_dtype;
    for (int32_t p = 0; p < num_peers; ++p) {
        db.peer_tokens[p] = peer_tokens ? peer_tokens[p] : 0u;
        db.peer_nbytes[p] = peer_nbytes ? peer_nbytes[p] : 0ULL;
    }
    __atomic_thread_fence(__ATOMIC_RELEASE);
    uint32_t seq = __atomic_add_fetch(&db.go_seq, 1u, __ATOMIC_RELEASE);
    if (out_go_seq) *out_go_seq = seq;
    return XMESH_OK;
}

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
    uint32_t* out_go_seq) {
    return xmesh_ring_doorbell_host_ex(
        send_doorbells, max_microbatches, 1, op_type, mb_id, layer_id,
        wire_dtype, num_peers, peer_tokens, peer_nbytes, out_go_seq);
}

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
    int32_t* out_error_code) {
    if (!recv_flags || max_microbatches <= 0 || max_microbatches > XMESH_MAX_MB ||
        slots_per_mb <= 0 || slots_per_mb > XMESH_MAX_RING_SLOTS ||
        (op_type != XMESH_OP_DISPATCH && op_type != XMESH_OP_COMBINE) ||
        mb_id < 0 || mb_id >= max_microbatches ||
        num_peers < 0 || num_peers > XMESH_MAX_DOORBELL_PEERS) {
        return XMESH_ERR_INVAL;
    }
    int32_t layer_slot = (slots_per_mb > 1) ? (int32_t)(layer_id % (uint32_t)slots_per_mb) : 0;
    int32_t idx = (op_type * max_microbatches + mb_id) * slots_per_mb + layer_slot;
    const xmesh_recv_ready_slot_t& rf = recv_flags[idx];
    uint32_t cur = __atomic_load_n(&rf.ready_seq, __ATOMIC_ACQUIRE);
    int32_t err = __atomic_load_n(&rf.error_code, __ATOMIC_ACQUIRE);
    if (cur < min_seq && err == 0) {
        return -EAGAIN;
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    if (out_ready_seq) *out_ready_seq = cur;
    if (out_matched_layer_id) *out_matched_layer_id = rf.matched_layer_id;
    if (out_error_code) *out_error_code = err;
    if (out_peer_tokens) {
        for (int32_t p = 0; p < num_peers; ++p) {
            out_peer_tokens[p] = rf.peer_tokens[p];
        }
    }
    return XMESH_OK;
}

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
    int32_t* out_error_code) {
    return xmesh_poll_ready_host_ex(
        recv_flags, max_microbatches, 1, op_type, mb_id, 0u, min_seq, num_peers,
        out_ready_seq, out_matched_layer_id, out_peer_tokens, out_error_code);
}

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
    int32_t* out_error_code) {
    if (!recv_flags || max_microbatches <= 0 || max_microbatches > XMESH_MAX_MB ||
        slots_per_mb <= 0 || slots_per_mb > XMESH_MAX_RING_SLOTS ||
        (op_type != XMESH_OP_DISPATCH && op_type != XMESH_OP_COMBINE) ||
        mb_id < 0 || mb_id >= max_microbatches ||
        num_peers < 0 || num_peers > XMESH_MAX_DOORBELL_PEERS) {
        return XMESH_ERR_INVAL;
    }

    int32_t layer_slot = (slots_per_mb > 1) ? (int32_t)(layer_id % (uint32_t)slots_per_mb) : 0;
    int32_t idx = (op_type * max_microbatches + mb_id) * slots_per_mb + layer_slot;
    const xmesh_recv_ready_slot_t& rf = recv_flags[idx];
    uint64_t start_ns = monotonic_ns();
    uint64_t spin_ns = (spin_us > 0) ? ((uint64_t)spin_us * 1000ULL) : 2000000ULL;
    uint64_t deadline_ns = (timeout_ms >= 0) ? (start_ns + (uint64_t)timeout_ms * 1000000ULL) : UINT64_MAX;
    uint32_t iter = 0;

    while (true) {
        uint32_t cur = __atomic_load_n(&rf.ready_seq, __ATOMIC_ACQUIRE);
        int32_t err = __atomic_load_n(&rf.error_code, __ATOMIC_ACQUIRE);
        if (cur >= min_seq || err != 0) {
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            if (out_ready_seq) *out_ready_seq = cur;
            if (out_matched_layer_id) *out_matched_layer_id = rf.matched_layer_id;
            if (out_error_code) *out_error_code = err;
            if (out_peer_tokens) {
                for (int32_t p = 0; p < num_peers; ++p) {
                    out_peer_tokens[p] = rf.peer_tokens[p];
                }
            }
            return XMESH_OK;
        }

        if ((iter & 255u) == 0u) {
            uint64_t now = monotonic_ns();
            if (now >= deadline_ns) {
                return XMESH_ERR_TIMEOUT;
            }
            if ((now - start_ns) < spin_ns) {
                XMESH_CPU_PAUSE();
            } else {
                usleep(20);
            }
        } else {
            XMESH_CPU_PAUSE();
        }
        iter++;
    }
}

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
    int32_t* out_error_code) {
    return xmesh_wait_ready_host_ex(
        recv_flags, max_microbatches, 1, op_type, mb_id, 0u, min_seq, num_peers,
        timeout_ms, spin_us, out_ready_seq, out_matched_layer_id, out_peer_tokens, out_error_code);
}

void xmesh_get_stats(const xmesh_ctx_t* ctx, xmesh_stats_t* out_stats) {
    if (ctx && out_stats) {
        *out_stats = ctx->stats;
    }
}

void xmesh_get_v2_stats(const xmesh_ctx_t* ctx, xmesh_v2_stats_t* out_stats) {
    if (ctx && out_stats) {
        *out_stats = ctx->v2_stats;
    }
}

const char* xmesh_last_error(const xmesh_ctx_t* ctx) {
    return ctx ? ctx->last_error.c_str() : "null ctx";
}

int32_t xmesh_get_mr_mode(const xmesh_ctx_t* ctx) {
    return ctx ? ctx->mr_mode : XMESH_MR_AUTO;
}

int32_t xmesh_get_num_rails(const xmesh_ctx_t* ctx) {
    return ctx ? ctx->cfg.num_rails : 0;
}

int xmesh_set_attn_group_topology(
    xmesh_ctx_t* ctx,
    int32_t num_groups,
    int32_t group_size) {
    if (!ctx || num_groups <= 0 || group_size < 0) {
        return XMESH_ERR_INVAL;
    }
    ctx->num_attn_groups = num_groups;
    ctx->attn_group_size = group_size;
    if (num_groups <= 1) {
        ctx->active_attn_group.store(-1, std::memory_order_release);
        ctx->active_attn_group_mask.store(0ULL, std::memory_order_release);
        ctx->use_per_mb_group_mask.store(false, std::memory_order_release);
        for (int32_t mb = 0; mb < XMESH_MAX_MB; ++mb) {
            ctx->active_attn_group_mask_per_mb[mb].store(0ULL, std::memory_order_release);
        }
    }
    return XMESH_OK;
}

int xmesh_set_active_attn_group_mask(
    xmesh_ctx_t* ctx,
    uint64_t group_mask) {
    if (!ctx) return XMESH_ERR_INVAL;
    if (ctx->num_attn_groups > 1 && ctx->num_attn_groups < 64 && group_mask != 0ULL) {
        uint64_t allowed = (1ULL << (uint32_t)ctx->num_attn_groups) - 1ULL;
        if ((group_mask & ~allowed) != 0ULL) {
            return XMESH_ERR_INVAL;
        }
    }
    uint64_t prev = ctx->active_attn_group_mask.load(std::memory_order_acquire);
    bool was_per_mb = ctx->use_per_mb_group_mask.load(std::memory_order_acquire);
    if ((prev != group_mask || was_per_mb) && ctx->proxy_running.load(std::memory_order_acquire)) {
        uint64_t t0 = ctx->proxy_loop_tick.load(std::memory_order_acquire);
        uint64_t deadline_ns = monotonic_ns() + 100000000ULL;
        while ((ctx->proxy_loop_tick.load(std::memory_order_acquire) - t0) < 2ULL) {
            if (!ctx->proxy_running.load(std::memory_order_acquire) ||
                ctx->proxy_latched_error.load(std::memory_order_acquire) != 0 ||
                monotonic_ns() >= deadline_ns) {
                break;
            }
            XMESH_CPU_PAUSE();
        }
    }
    ctx->active_attn_group_mask.store(group_mask, std::memory_order_release);
    ctx->use_per_mb_group_mask.store(false, std::memory_order_release);
    if (group_mask == 0ULL) {
        ctx->active_attn_group.store(-1, std::memory_order_release);
    } else if ((group_mask & (group_mask - 1ULL)) == 0ULL) {
        ctx->active_attn_group.store((int32_t)__builtin_ctzll(group_mask), std::memory_order_release);
    } else {
        ctx->active_attn_group.store(-1, std::memory_order_release);
    }
    return XMESH_OK;
}

uint64_t xmesh_get_active_attn_group_mask(const xmesh_ctx_t* ctx) {
    if (!ctx) return 0ULL;
    return ctx->active_attn_group_mask.load(std::memory_order_acquire);
}

int xmesh_set_mb_attn_group_mask(
    xmesh_ctx_t* ctx,
    int32_t mb_id,
    uint64_t group_mask) {
    if (!ctx || mb_id < 0 || mb_id >= ctx->cfg.max_microbatches || mb_id >= XMESH_MAX_MB) {
        return XMESH_ERR_INVAL;
    }
    if (ctx->num_attn_groups > 1 && ctx->num_attn_groups < 64 && group_mask != 0ULL) {
        uint64_t allowed = (1ULL << (uint32_t)ctx->num_attn_groups) - 1ULL;
        if ((group_mask & ~allowed) != 0ULL) {
            return XMESH_ERR_INVAL;
        }
    }
    uint64_t prev = ctx->active_attn_group_mask_per_mb[mb_id].load(std::memory_order_acquire);
    bool was_per_mb = ctx->use_per_mb_group_mask.load(std::memory_order_acquire);
    if ((prev != group_mask || !was_per_mb) && ctx->proxy_running.load(std::memory_order_acquire)) {
        uint64_t t0 = ctx->proxy_loop_tick.load(std::memory_order_acquire);
        uint64_t deadline_ns = monotonic_ns() + 100000000ULL;
        while ((ctx->proxy_loop_tick.load(std::memory_order_acquire) - t0) < 2ULL) {
            if (!ctx->proxy_running.load(std::memory_order_acquire) ||
                ctx->proxy_latched_error.load(std::memory_order_acquire) != 0 ||
                monotonic_ns() >= deadline_ns) {
                break;
            }
            XMESH_CPU_PAUSE();
        }
    }
    ctx->active_attn_group_mask_per_mb[mb_id].store(group_mask, std::memory_order_release);
    if (!was_per_mb) {
        ctx->use_per_mb_group_mask.store(true, std::memory_order_release);
    }
    return XMESH_OK;
}

uint64_t xmesh_get_mb_attn_group_mask(const xmesh_ctx_t* ctx, int32_t mb_id) {
    if (!ctx || mb_id < 0 || mb_id >= XMESH_MAX_MB) {
        return 0ULL;
    }
    return resolve_mb_group_mask(ctx, mb_id);
}

int xmesh_set_dispatch_hold(xmesh_ctx_t* ctx, int32_t hold) {
    if (!ctx) return XMESH_ERR_INVAL;
    bool new_val = (hold != 0);
    bool prev = ctx->dispatch_hold.load(std::memory_order_acquire);
    ctx->dispatch_hold.store(new_val, std::memory_order_release);
    if (!prev && new_val && ctx->proxy_running.load(std::memory_order_acquire)) {
        uint64_t t0 = ctx->proxy_loop_tick.load(std::memory_order_acquire);
        uint64_t deadline_ns = monotonic_ns() + 100000000ULL;
        while ((ctx->proxy_loop_tick.load(std::memory_order_acquire) - t0) < 2ULL) {
            if (!ctx->proxy_running.load(std::memory_order_acquire) ||
                ctx->proxy_latched_error.load(std::memory_order_acquire) != 0 ||
                monotonic_ns() >= deadline_ns) {
                break;
            }
            XMESH_CPU_PAUSE();
        }
    }
    return XMESH_OK;
}

int xmesh_set_active_attn_group(
    xmesh_ctx_t* ctx,
    int32_t group_id) {
    if (!ctx) return XMESH_ERR_INVAL;
    if (ctx->num_attn_groups > 1 && (group_id < 0 || group_id >= ctx->num_attn_groups)) {
        return XMESH_ERR_INVAL;
    }
    uint64_t mask = (group_id < 0) ? 0ULL : (1ULL << (uint32_t)group_id);
    int rc = xmesh_set_active_attn_group_mask(ctx, mask);
    if (rc != XMESH_OK) return rc;
    ctx->active_attn_group.store(group_id, std::memory_order_release);
    return XMESH_OK;
}

int xmesh_mock_inject_arrival(
    xmesh_ctx_t* ctx,
    int32_t op_type,
    int32_t mb_id,
    int32_t layer_id,
    int32_t peer_idx,
    uint32_t token_count) {
    if (!ctx || !ctx->is_mock) return XMESH_ERR_INVAL;
    if ((op_type != XMESH_OP_DISPATCH && op_type != XMESH_OP_COMBINE) ||
        mb_id < 0 || mb_id >= ctx->cfg.max_microbatches ||
        layer_id < 0 || layer_id > XMESH_MAX_LAYER_ID ||
        peer_idx < 0 || peer_idx >= ctx->cfg.num_peers ||
        token_count > XMESH_MAX_TOKEN_CNT) {
        return XMESH_ERR_INVAL;
    }
    std::lock_guard<std::mutex> lk(ctx->mock_arrival_mu);
    ArrivalEntry* bucket = ctx->arrival_bucket(op_type, mb_id, peer_idx);
    ArrivalEntry* target = nullptr;
    ArrivalEntry* free_slot = nullptr;
    for (int s = 0; s < kArrivalSlotsPerPeer; ++s) {
        if (bucket[s].active && bucket[s].layer_id == (uint32_t)layer_id) {
            target = &bucket[s];
            break;
        }
        if (!bucket[s].active && !free_slot) {
            free_slot = &bucket[s];
        }
    }
    if (!target) {
        if (!free_slot) {
            return XMESH_ERR_NOMEM;
        }
        target = free_slot;
        target->active = true;
        target->layer_id = (uint32_t)layer_id;
        target->expected_cqes = 1u;
        target->arrived_cqes = 0u;
        target->token_count = token_count;
        target->first_arrival_seq = ++ctx->arrival_seq_counter;
        target->first_arrival_ns = monotonic_ns();
    }
    target->arrived_cqes++;
    target->token_count = token_count;
    return XMESH_OK;
}

void xmesh_destroy(xmesh_ctx_t* ctx) {
    if (!ctx) return;

    (void)xmesh_stop_graph_proxy(ctx);

#ifdef __linux__
    for (auto& qs : ctx->qps) {
        if (qs.qp) {
            ibv_destroy_qp(qs.qp);
            qs.qp = nullptr;
        }
    }
    for (auto& rs : ctx->rails) {
        if (rs.send_mr) { ibv_dereg_mr(rs.send_mr); rs.send_mr = nullptr; }
        if (rs.recv_mr) { ibv_dereg_mr(rs.recv_mr); rs.recv_mr = nullptr; }
        if (rs.send_cq) { ibv_destroy_cq(rs.send_cq); rs.send_cq = nullptr; }
        if (rs.recv_cq) { ibv_destroy_cq(rs.recv_cq); rs.recv_cq = nullptr; }
        if (rs.pd)      { ibv_dealloc_pd(rs.pd); rs.pd = nullptr; }
        if (rs.ctx)     { ibv_close_device(rs.ctx); rs.ctx = nullptr; }
    }
#endif
    if (ctx->owns_pinned_buffers) {
        if (ctx->send_buf) {
            (void)munlock(ctx->send_buf, (size_t)ctx->send_bytes);
            free(ctx->send_buf);
            ctx->send_buf = nullptr;
        }
        if (ctx->recv_buf) {
            (void)munlock(ctx->recv_buf, (size_t)ctx->recv_bytes);
            free(ctx->recv_buf);
            ctx->recv_buf = nullptr;
        }
    }
    delete ctx;
}

} // extern "C"
