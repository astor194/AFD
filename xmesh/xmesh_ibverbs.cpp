#include "xmesh_ibverbs.h"

#include <infiniband/verbs.h>
#include <arpa/inet.h>
#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <string>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#define XMESH_CPU_PAUSE() __builtin_ia32_pause()
#else
#define XMESH_CPU_PAUSE() do {} while (0)
#endif

namespace {

constexpr int kArrivalSlotsPerPeer = 8;
constexpr int kMaxCqPollBatch = 32;

struct ArrivalEntry {
    bool     active = false;
    uint32_t layer_id = 0;
    uint32_t expected_cqes = 1;
    uint32_t arrived_cqes = 0;
    uint32_t token_count = 0;
    uint64_t first_arrival_seq = 0;
};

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
    int32_t  inflight_sends = 0;
    int32_t  rx_deficit = 0;
};

static inline uint64_t monotonic_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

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

} // namespace

struct xmesh_ctx {
    xmesh_config_t cfg{};
    int32_t        mr_mode = XMESH_MR_AUTO;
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

    uint16_t      send_seq = 0;
    uint64_t      arrival_seq_counter = 0;
    xmesh_stats_t stats{};
    std::string   last_error;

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
            }
            target->arrived_cqes++;
            target->token_count = token_count;
        }
    }
    return total_cqe;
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
    RailState& rs = ctx->rails[(size_t)rail_idx];
    QpState& qs = ctx->qp_at(peer_idx, rail_idx);
    if (len > 0x40000000ULL) {
        return set_error(ctx, XMESH_ERR_INVAL, "RDMA chunk len=%llu exceeds 1GiB IB max_msg_sz", (unsigned long long)len);
    }

    if (qs.inflight_sends >= ctx->cfg.sq_depth - 4) {
        uint64_t start_ns = monotonic_ns();
        while (qs.inflight_sends >= ctx->cfg.sq_depth - 4) {
            int rc = drain_send_cq_rail(ctx, rail_idx);
            if (rc < 0) return rc;
            if (qs.inflight_sends < ctx->cfg.sq_depth - 4) break;
            if ((monotonic_ns() - start_ns) > 30000000000ULL) {
                return set_error(ctx, XMESH_ERR_TIMEOUT,
                                 "timeout draining send_cq peer=%d rail=%d", peer_idx, rail_idx);
            }
            XMESH_CPU_PAUSE();
        }
    }

    ibv_sge sge{};
    if (len > 0) {
        sge.addr = (uint64_t)(uintptr_t)ctx->send_buf + local_off;
        sge.length = (uint32_t)len;
        sge.lkey = rs.send_mr->lkey;
    }

    ibv_send_wr wr{};
    wr.wr_id = pack_send_wr_id(mb_id, peer_idx, rail_idx, ctx->send_seq++);
    wr.sg_list = (len > 0) ? &sge : nullptr;
    wr.num_sge = (len > 0) ? 1 : 0;
    wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
    wr.send_flags = IBV_SEND_SIGNALED;
    wr.imm_data = htonl(imm_host_order);
    wr.wr.rdma.remote_addr = qs.remote_recv_addr + remote_off;
    wr.wr.rdma.rkey = qs.remote_recv_rkey;

    ibv_send_wr* bad_wr = nullptr;
    int rc = ibv_post_send(qs.qp, &wr, &bad_wr);
    if (rc != 0) {
        return set_error(ctx, XMESH_ERR_IO,
                         "ibv_post_send failed peer=%d rail=%d len=%llu rc=%d (%s)",
                         peer_idx, rail_idx, (unsigned long long)len, rc, strerror(rc));
    }

    qs.inflight_sends++;
    ctx->slot_inflight[(size_t)mb_id * (size_t)ctx->cfg.num_peers + (size_t)peer_idx]++;
    return XMESH_OK;
}

extern "C" {

int xmesh_list_devices(char* out_buf, size_t buf_len, int active_only) {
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
}

int xmesh_create(const xmesh_config_t* cfg, xmesh_ctx_t** out_ctx) {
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
}

int xmesh_probe_gpu_mr(xmesh_ctx_t* ctx, void* gpu_ptr, size_t size_bytes) {
    if (!ctx || !gpu_ptr || size_bytes == 0) return XMESH_ERR_INVAL;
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
    if (!ctx || !peer_global_ranks || !my_index_on_peers || !local_eps) {
        return XMESH_ERR_INVAL;
    }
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
            init_attr.cap.max_inline_data = 64;

            qs.qp = ibv_create_qp(rs.pd, &init_attr);
            if (!qs.qp) {
                return set_error(ctx, XMESH_ERR_IO,
                                 "ibv_create_qp failed peer=%d rail=%d errno=%d (%s)",
                                 p, r, errno, strerror(errno));
            }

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
}

int xmesh_connect_endpoints(
    xmesh_ctx* ctx,
    const xmesh_rail_endpoint_t* remote_eps) {
    if (!ctx || !remote_eps) return XMESH_ERR_INVAL;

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
}

int xmesh_post_send_peer(
    xmesh_ctx_t* ctx,
    int32_t op_type,
    int32_t mb_id,
    int32_t layer_id,
    int32_t peer_idx,
    uint64_t nbytes,
    uint32_t token_count) {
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
}

int xmesh_post_send_all(
    xmesh_ctx_t* ctx,
    int32_t op_type,
    int32_t mb_id,
    int32_t layer_id,
    const uint64_t* peer_nbytes,
    const uint32_t* peer_token_counts) {
    if (!ctx || !peer_nbytes || !peer_token_counts) return XMESH_ERR_INVAL;
    for (int32_t p = 0; p < ctx->cfg.num_peers; ++p) {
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

    uint64_t start_ns = monotonic_ns();
    uint64_t deadline_ns = (timeout_ms > 0) ? (start_ns + (uint64_t)timeout_ms * 1000000ULL) : 0ULL;
    uint32_t spin = 0;

    while (true) {
        bool all_ready = false;
        uint32_t matched_layer = 0;

        if (layer_id >= 0) {
            all_ready = true;
            matched_layer = (uint32_t)layer_id;
            for (int32_t p = 0; p < ctx->cfg.num_peers; ++p) {
                ArrivalEntry* bucket = ctx->arrival_bucket(op_type, mb_id, p);
                bool found = false;
                for (int s = 0; s < kArrivalSlotsPerPeer; ++s) {
                    if (bucket[s].active &&
                        bucket[s].layer_id == matched_layer &&
                        bucket[s].arrived_cqes >= bucket[s].expected_cqes) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    all_ready = false;
                    break;
                }
            }
        } else {
            // Wildcard layer match: pick earliest arrived common layer across all peers
            uint64_t best_seq = UINT64_MAX;
            ArrivalEntry* bucket0 = ctx->arrival_bucket(op_type, mb_id, 0);
            for (int s0 = 0; s0 < kArrivalSlotsPerPeer; ++s0) {
                if (!bucket0[s0].active || bucket0[s0].arrived_cqes < bucket0[s0].expected_cqes) {
                    continue;
                }
                uint32_t cand_layer = bucket0[s0].layer_id;
                bool common = true;
                for (int32_t p = 1; p < ctx->cfg.num_peers; ++p) {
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

        if (all_ready) {
            for (int32_t p = 0; p < ctx->cfg.num_peers; ++p) {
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
}

int xmesh_flush_sends(xmesh_ctx_t* ctx, int32_t mb_id, int32_t timeout_ms) {
    if (!ctx) return XMESH_ERR_INVAL;
    if (mb_id >= ctx->cfg.max_microbatches) return XMESH_ERR_INVAL;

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
}

void xmesh_get_stats(const xmesh_ctx_t* ctx, xmesh_stats_t* out_stats) {
    if (ctx && out_stats) {
        *out_stats = ctx->stats;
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

void xmesh_destroy(xmesh_ctx_t* ctx) {
    if (!ctx) return;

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
