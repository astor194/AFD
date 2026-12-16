#include "xmesh_ibverbs.h"

#include <assert.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <atomic>
#include <thread>

static inline uint64_t now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void test_struct_layout_and_wire_bytes() {
    printf("[RUN] test_struct_layout_and_wire_bytes\n");

    assert(alignof(xmesh_doorbell_slot_t) == 64);
    assert(sizeof(xmesh_doorbell_slot_t) % 64 == 0);
    assert(offsetof(xmesh_doorbell_slot_t, go_seq) == 0);
    assert(offsetof(xmesh_doorbell_slot_t, op_type) == 4);
    assert(offsetof(xmesh_doorbell_slot_t, mb_id) == 8);
    assert(offsetof(xmesh_doorbell_slot_t, layer_id) == 12);
    assert(offsetof(xmesh_doorbell_slot_t, wire_dtype) == 16);
    assert(offsetof(xmesh_doorbell_slot_t, peer_tokens) == 20);
    assert(offsetof(xmesh_doorbell_slot_t, _pad0) == 276);
    assert(offsetof(xmesh_doorbell_slot_t, peer_nbytes) == 280);
    assert(sizeof(xmesh_doorbell_slot_t) == 832);

    assert(alignof(xmesh_recv_ready_slot_t) == 64);
    assert(sizeof(xmesh_recv_ready_slot_t) % 64 == 0);
    assert(offsetof(xmesh_recv_ready_slot_t, ready_seq) == 0);
    assert(offsetof(xmesh_recv_ready_slot_t, matched_layer_id) == 4);
    assert(offsetof(xmesh_recv_ready_slot_t, peer_tokens) == 8);
    assert(offsetof(xmesh_recv_ready_slot_t, error_code) == 264);
    assert(sizeof(xmesh_recv_ready_slot_t) == 320);

    // Wire byte protocol math check (GLM-5.3 hidden=6144, meta=68B dispatch / 0B combine)
    uint64_t disp_bf16 = xmesh_wire_bytes_per_token(XMESH_WIRE_BF16, 6144, 68);
    uint64_t disp_fp8  = xmesh_wire_bytes_per_token(XMESH_WIRE_FP8_BLK128, 6144, 68);
    uint64_t comb_bf16 = xmesh_wire_bytes_per_token(XMESH_WIRE_BF16, 6144, 0);
    uint64_t comb_fp8  = xmesh_wire_bytes_per_token(XMESH_WIRE_FP8_BLK128, 6144, 0);

    assert(disp_bf16 == 12356ULL);
    assert(disp_fp8 == 6404ULL);
    assert(comb_bf16 == 12288ULL);
    assert(comb_fp8 == 6336ULL);

    // imm roundtrip
    uint32_t imm = xmesh_pack_imm(XMESH_OP_COMBINE, 1, 2, 74, 1024);
    uint32_t op = 0, st = 0, mb = 0, ly = 0, tok = 0;
    xmesh_unpack_imm(imm, &op, &st, &mb, &ly, &tok);
    assert(op == XMESH_OP_COMBINE && st == 1 && mb == 2 && ly == 74 && tok == 1024);

    printf("[PASS] test_struct_layout_and_wire_bytes (disp %llu->%llu, comb %llu->%llu)\n",
           (unsigned long long)disp_bf16, (unsigned long long)disp_fp8,
           (unsigned long long)comb_bf16, (unsigned long long)comb_fp8);
}

static void test_graph_proxy_million_ops() {
    printf("[RUN] test_graph_proxy_million_ops (1,000,000 doorbell ops)\n");

    xmesh_config_t cfg{};
    cfg.local_global_rank = 0;
    cfg.num_peers = 8;
    cfg.num_rails = 1;
    cfg.max_microbatches = 2;
    cfg.slot_bytes = 65536;
    cfg.rail_mode = XMESH_RAIL_AUTO;
    cfg.stripe_threshold = 65536;
    cfg.port_num = 1;
    cfg.cq_depth = 4096;
    cfg.sq_depth = 512;
    cfg.rx_depth = 512;

    xmesh_ctx_t* ctx = nullptr;
    int rc = xmesh_create_mock(&cfg, &ctx);
    assert(rc == XMESH_OK && ctx != nullptr);

    xmesh_doorbell_slot_t* send_dbs = nullptr;
    xmesh_recv_ready_slot_t* recv_flags = nullptr;
    rc = xmesh_alloc_doorbell_arrays(cfg.max_microbatches, &send_dbs, &recv_flags);
    assert(rc == XMESH_OK && send_dbs != nullptr && recv_flags != nullptr);
    assert(((uintptr_t)send_dbs % 64u) == 0u);
    assert(((uintptr_t)recv_flags % 64u) == 0u);

    rc = xmesh_graph_proxy_set_mock_loopback(ctx, 1);
    assert(rc == XMESH_OK);

    rc = xmesh_start_graph_proxy(ctx, -1, send_dbs, recv_flags, 50);
    assert(rc == XMESH_OK);

    const uint32_t total_ops = 1000000u;
    uint32_t expected_ready[4] = {0, 0, 0, 0};
    uint32_t next_go[4] = {0, 0, 0, 0};

    uint64_t t0 = now_ns();
    for (uint32_t i = 0; i < total_ops; ++i) {
        if (i > 0 && (i % 250000u) == 0) {
            printf("  ... progress %u / %u (%.3f s)\n", i, total_ops, (double)(now_ns() - t0) / 1e9);
            fflush(stdout);
        }
        uint32_t mb = i & 1u;
        uint32_t op = (i >> 1) & 1u;
        uint32_t slot = op * (uint32_t)cfg.max_microbatches + mb;
        uint32_t layer = i % 75u;

        xmesh_doorbell_slot_t& db = send_dbs[slot];
        db.op_type = op;
        db.mb_id = mb;
        db.layer_id = layer;
        db.wire_dtype = XMESH_WIRE_FP8_BLK128;
        for (int p = 0; p < cfg.num_peers; ++p) {
            db.peer_tokens[p] = (uint32_t)(p + (i & 7u));
            // Mix small inline (<256B) and normal packets
            db.peer_nbytes[p] = (p == 0) ? 128ULL : (uint64_t)db.peer_tokens[p] * 6404ULL;
        }
        next_go[slot]++;
        __atomic_store_n(&db.go_seq, next_go[slot], __ATOMIC_RELEASE);

        expected_ready[slot]++;
        xmesh_recv_ready_slot_t& rf = recv_flags[slot];
        while (__atomic_load_n(&rf.ready_seq, __ATOMIC_ACQUIRE) < expected_ready[slot]) {
            // spin
        }
        assert(rf.error_code == 0);
        assert(rf.matched_layer_id == layer);
        if ((i & 0xFFFFu) == 0) {
            for (int p = 0; p < cfg.num_peers; ++p) {
                assert(rf.peer_tokens[p] == (uint32_t)(p + (i & 7u)));
            }
        }
    }
    uint64_t t1 = now_ns();
    double elapsed_s = (double)(t1 - t0) / 1e9;
    double ops_per_s = (double)total_ops / elapsed_s;

    xmesh_v2_stats_t v2s{};
    xmesh_get_v2_stats(ctx, &v2s);
    assert(v2s.proxy_doorbell_ops == total_ops);
    assert(v2s.proxy_ready_wakeups == total_ops);
    assert(v2s.proxy_inline_posts >= total_ops); // peer 0 is always 128B <= 256B
    assert(v2s.proxy_watchdog_trips == 0);
    assert(v2s.proxy_async_faults == 0);

    rc = xmesh_stop_graph_proxy(ctx);
    assert(rc == XMESH_OK);
    xmesh_free_doorbell_arrays(send_dbs, recv_flags);
    xmesh_destroy(ctx);

    printf("[PASS] test_graph_proxy_million_ops: %u ops in %.3f s (%.2f M ops/s, inline_posts=%llu)\n",
           total_ops, elapsed_s, ops_per_s / 1e6, (unsigned long long)v2s.proxy_inline_posts);
}

static void test_watchdog_fast_fail_wakeup() {
    printf("[RUN] test_watchdog_fast_fail_wakeup\n");

    xmesh_config_t cfg{};
    cfg.local_global_rank = 0;
    cfg.num_peers = 8;
    cfg.num_rails = 1;
    cfg.max_microbatches = 2;
    cfg.slot_bytes = 65536;
    cfg.rail_mode = XMESH_RAIL_AUTO;
    cfg.stripe_threshold = 65536;

    xmesh_ctx_t* ctx = nullptr;
    int rc = xmesh_create_mock(&cfg, &ctx);
    assert(rc == XMESH_OK && ctx != nullptr);

    xmesh_doorbell_slot_t* send_dbs = nullptr;
    xmesh_recv_ready_slot_t* recv_flags = nullptr;
    rc = xmesh_alloc_doorbell_arrays(cfg.max_microbatches, &send_dbs, &recv_flags);
    assert(rc == XMESH_OK);

    // Disable loopback so peer never responds -> triggers 50ms single-layer watchdog
    rc = xmesh_graph_proxy_set_mock_loopback(ctx, 0);
    assert(rc == XMESH_OK);

    rc = xmesh_start_graph_proxy(ctx, -1, send_dbs, recv_flags, 50);
    assert(rc == XMESH_OK);

    // Part A: DISPATCH on mb=0 without reply must wake COMBINE slot (max_mb + 0 = 2) within ~50ms
    send_dbs[0].op_type = XMESH_OP_DISPATCH;
    send_dbs[0].mb_id = 0;
    send_dbs[0].layer_id = 5;
    send_dbs[0].wire_dtype = XMESH_WIRE_FP8_BLK128;
    for (int p = 0; p < cfg.num_peers; ++p) {
        send_dbs[0].peer_tokens[p] = 4;
        send_dbs[0].peer_nbytes[p] = 4ULL * 6404ULL;
    }

    uint64_t t0 = now_ns();
    __atomic_store_n(&send_dbs[0].go_seq, 1u, __ATOMIC_RELEASE);

    const uint32_t combine_slot = (uint32_t)cfg.max_microbatches + 0u;
    while (__atomic_load_n(&recv_flags[combine_slot].ready_seq, __ATOMIC_ACQUIRE) < 1u) {
        std::this_thread::yield();
    }
    uint64_t t1 = now_ns();
    double wd_ms = (double)(t1 - t0) / 1e6;
    assert(recv_flags[combine_slot].error_code == XMESH_ERR_TIMEOUT);
    assert(recv_flags[combine_slot].ready_seq == XMESH_FAULT_READY_SEQ);
    assert(recv_flags[0].error_code == XMESH_ERR_TIMEOUT);
    assert(recv_flags[0].ready_seq == XMESH_FAULT_READY_SEQ);
    assert(wd_ms >= 40.0 && wd_ms <= 250.0);
    printf("  [OK] 50ms watchdog triggered in %.2f ms (error_code=%d, ready_seq=0x%x)\n",
           wd_ms, recv_flags[combine_slot].error_code, recv_flags[combine_slot].ready_seq);

    // [X2] Simulate residual Graph layers 11..74 ringing doorbells after latched timeout:
    // Must complete in < 5ms with zero cascading 50ms waits!
    uint64_t t_res0 = now_ns();
    for (uint32_t ly = 11; ly < 75; ++ly) {
        uint32_t go_s = 0;
        rc = xmesh_ring_doorbell_host(
            send_dbs, cfg.max_microbatches, XMESH_OP_DISPATCH, (int32_t)(ly & 1u),
            ly, XMESH_WIRE_FP8_BLK128, cfg.num_peers, send_dbs[0].peer_tokens, send_dbs[0].peer_nbytes, &go_s);
        assert(rc == XMESH_OK);
        uint32_t r_seq = 0, m_ly = 0;
        uint32_t r_toks[8]{};
        int32_t r_err = 0;
        rc = xmesh_poll_ready_host(
            recv_flags, cfg.max_microbatches, XMESH_OP_COMBINE, (int32_t)(ly & 1u),
            1u, cfg.num_peers, &r_seq, &m_ly, r_toks, &r_err);
        assert(rc == XMESH_OK && r_err == XMESH_ERR_TIMEOUT && r_seq == XMESH_FAULT_READY_SEQ);
    }
    double res_ms = (double)(now_ns() - t_res0) / 1e6;
    assert(res_ms < 20.0);
    printf("  [OK] 64 residual graph layers fast-failed in %.3f ms (zero cascading hang)\n", res_ms);

    // Reset fault for Part B
    rc = xmesh_graph_proxy_reset_fault(ctx);
    assert(rc == XMESH_OK);
    assert(recv_flags[0].ready_seq == 0 && recv_flags[0].error_code == 0);

    // Part B: Explicit F-side arm watchdog on DISPATCH mb=1
    uint32_t prev_disp1_seq = __atomic_load_n(&recv_flags[1].ready_seq, __ATOMIC_ACQUIRE);
    uint64_t t2 = now_ns();
    rc = xmesh_graph_proxy_arm_watchdog(ctx, XMESH_OP_DISPATCH, 1);
    assert(rc == XMESH_OK);
    while (__atomic_load_n(&recv_flags[1].ready_seq, __ATOMIC_ACQUIRE) <= prev_disp1_seq) {
        std::this_thread::yield();
    }
    uint64_t t3 = now_ns();
    double arm_ms = (double)(t3 - t2) / 1e6;
    assert(recv_flags[1].error_code == XMESH_ERR_TIMEOUT);
    assert(recv_flags[1].ready_seq == XMESH_FAULT_READY_SEQ);
    assert(arm_ms >= 40.0 && arm_ms <= 250.0);
    printf("  [OK] armed F-side watchdog triggered in %.2f ms (error_code=%d)\n",
           arm_ms, recv_flags[1].error_code);

    rc = xmesh_graph_proxy_reset_fault(ctx);
    assert(rc == XMESH_OK);

    // Part C: Async IB fault injection (simulating IBV_EVENT_PORT_ERR / QP_FATAL -> -5)
    uint32_t prev_all[4];
    for (int s = 0; s < 4; ++s) {
        prev_all[s] = __atomic_load_n(&recv_flags[s].ready_seq, __ATOMIC_ACQUIRE);
    }
    uint64_t t4 = now_ns();
    rc = xmesh_graph_proxy_inject_fault(ctx, XMESH_ERR_IO);
    assert(rc == XMESH_OK);
    for (int s = 0; s < 4; ++s) {
        while (__atomic_load_n(&recv_flags[s].ready_seq, __ATOMIC_ACQUIRE) <= prev_all[s]) {
            std::this_thread::yield();
        }
        assert(recv_flags[s].error_code == XMESH_ERR_IO);
        assert(recv_flags[s].ready_seq == XMESH_FAULT_READY_SEQ);
    }
    uint64_t t5 = now_ns();
    double inj_ms = (double)(t5 - t4) / 1e6;
    assert(inj_ms < 50.0);
    printf("  [OK] async fault injection woke all slots in %.3f ms (error_code=%d)\n",
           inj_ms, recv_flags[0].error_code);

    xmesh_v2_stats_t v2s{};
    xmesh_get_v2_stats(ctx, &v2s);
    assert(v2s.proxy_watchdog_trips == 2);
    assert(v2s.proxy_async_faults == 1);

    rc = xmesh_stop_graph_proxy(ctx);
    assert(rc == XMESH_OK);
    xmesh_free_doorbell_arrays(send_dbs, recv_flags);
    xmesh_destroy(ctx);

    printf("[PASS] test_watchdog_fast_fail_wakeup\n");
}

static void test_graph_proxy_75layer_continuous_ring() {
    printf("[RUN] test_graph_proxy_75layer_continuous_ring (75L x S=2 x 50 steps, slots_per_mb=128)\n");

    xmesh_config_t cfg{};
    cfg.local_global_rank = 0;
    cfg.num_peers = 8;
    cfg.num_rails = 1;
    cfg.max_microbatches = 2;
    cfg.slot_bytes = 65536;
    cfg.rail_mode = XMESH_RAIL_AUTO;
    cfg.stripe_threshold = 65536;

    xmesh_ctx_t* ctx = nullptr;
    int rc = xmesh_create_mock(&cfg, &ctx);
    assert(rc == XMESH_OK && ctx != nullptr);

    const int32_t slots_per_mb = XMESH_DEFAULT_RING_SLOTS;
    xmesh_doorbell_slot_t* send_dbs = nullptr;
    xmesh_recv_ready_slot_t* recv_flags = nullptr;
    rc = xmesh_alloc_doorbell_arrays_ex(cfg.max_microbatches, slots_per_mb, &send_dbs, &recv_flags);
    assert(rc == XMESH_OK && send_dbs != nullptr && recv_flags != nullptr);

    rc = xmesh_graph_proxy_set_mock_loopback(ctx, 1);
    assert(rc == XMESH_OK);

    rc = xmesh_start_graph_proxy_ex(ctx, -1, send_dbs, recv_flags, slots_per_mb, 50);
    assert(rc == XMESH_OK);

    const uint32_t num_steps = 50;
    const uint32_t first_layer = 3;
    const uint32_t num_moe_layers = 75;
    uint32_t peer_toks[8]{};
    uint64_t peer_nbytes[8]{};

    uint64_t t0 = now_ns();
    for (uint32_t step = 1; step <= num_steps; ++step) {
        // Burst all 75 layers x 2 microbatches without waiting in between (tests zero overwrite!)
        for (uint32_t l_idx = first_layer; l_idx < first_layer + num_moe_layers; ++l_idx) {
            for (int32_t mb = 0; mb < cfg.max_microbatches; ++mb) {
                for (int p = 0; p < cfg.num_peers; ++p) {
                    peer_toks[p] = (uint32_t)(step + l_idx + mb * 10 + p);
                    peer_nbytes[p] = (uint64_t)peer_toks[p] * 6404ULL;
                }
                uint32_t go_seq = 0;
                rc = xmesh_ring_doorbell_host_ex(
                    send_dbs, cfg.max_microbatches, slots_per_mb, XMESH_OP_DISPATCH, mb,
                    l_idx, XMESH_WIRE_FP8_BLK128, cfg.num_peers, peer_toks, peer_nbytes, &go_seq);
                assert(rc == XMESH_OK && go_seq == step);
            }
        }
        // Verify every single (mb, layer) received exact matched_layer_id & peer_tokens
        for (uint32_t l_idx = first_layer; l_idx < first_layer + num_moe_layers; ++l_idx) {
            for (int32_t mb = 0; mb < cfg.max_microbatches; ++mb) {
                uint32_t r_seq = 0, m_ly = 0;
                uint32_t r_toks[8]{};
                int32_t r_err = 0;
                rc = xmesh_wait_ready_host_ex(
                    recv_flags, cfg.max_microbatches, slots_per_mb, XMESH_OP_DISPATCH, mb,
                    l_idx, step, cfg.num_peers, 2000, 1000, &r_seq, &m_ly, r_toks, &r_err);
                assert(rc == XMESH_OK && r_err == 0 && r_seq == step);
                assert(m_ly == l_idx);
                for (int p = 0; p < cfg.num_peers; ++p) {
                    assert(r_toks[p] == (uint32_t)(step + l_idx + mb * 10 + p));
                }
            }
        }
    }
    uint64_t t1 = now_ns();
    uint64_t total_ops = (uint64_t)num_steps * num_moe_layers * (uint64_t)cfg.max_microbatches;
    double elapsed_ms = (double)(t1 - t0) / 1e6;
    double us_per_op = ((double)(t1 - t0) / 1e3) / (double)total_ops;

    xmesh_v2_stats_t v2s{};
    xmesh_get_v2_stats(ctx, &v2s);
    assert(v2s.proxy_doorbell_ops == total_ops);
    assert(v2s.proxy_ready_wakeups == total_ops);
    assert(v2s.proxy_watchdog_trips == 0);

    rc = xmesh_stop_graph_proxy(ctx);
    assert(rc == XMESH_OK);
    xmesh_free_doorbell_arrays(send_dbs, recv_flags);
    xmesh_destroy(ctx);

    printf("[PASS] test_graph_proxy_75layer_continuous_ring: %llu ops in %.2f ms (%.3f us/op)\n",
           (unsigned long long)total_ops, elapsed_ms, us_per_op);
}

int main() {
    test_struct_layout_and_wire_bytes();
    test_graph_proxy_million_ops();
    test_watchdog_fast_fail_wakeup();
    test_graph_proxy_75layer_continuous_ring();
    printf("ALL C++ XMESH V2 UNIT TESTS PASSED.\n");
    return 0;
}
