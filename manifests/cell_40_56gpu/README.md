# 40–56 GPU Independent AFD Cell Architecture Pack

Production-ready, sanitized reference templates for scaling Cross-Vendor AFD (`1P + G×DP8 A + 8F EP8`) from dual-node `2×DP8` (`16A+8F`) to large `40–56` GPU Decode Cells (`32A+8F` and `48A+8F`) with zero cross-node GLOO barriers and sub-millisecond Decode-thread KV conversion overhead.

## Directory Layout

- `cell_40gpu_4xA_1xF/` — `4` independent `DP8×TP1` A-nodes (`32A`) + `1×8F EP8` F-node + `1×P` pool + `DingoRouter` Cell config (`50 ms` `CellHealthWatchdog`).
- `cell_56gpu_6xA_1xF/` — `6` independent `DP8×TP1` A-nodes (`48A`) + `1×8F EP8` high-compute F-node + `1×P` pool + `DingoRouter` Cell config.
- `unified_engine_mooncake_parity.yaml` — Unified dual-vendor `vLLM >= 0.34.0` + `mooncake-transfer-engine >= 0.3.14` parity baseline and rolling-upgrade mixed-version fallback toggles.

## Key Architectural Guarantees

1. **Zero Cross-Node GLOO Barrier (`G × Independent DP8`)**:
   - Each A-node runs an independent `DP=8, TP=1` vLLM engine with `dp_address=127.0.0.1` (`gloo_scope: intra_node_only`).
   - `IndependentAGroupControlMux` on the F-pool monitors all `G` A-group control sockets via `selectors` and serves whichever group arrives first without head-of-line blocking.
   - `F0` arbitrates `active_group_id` via a 12-byte intra-node broadcast to `F1..F7` (`zero deadlock`), while `xmesh` isolates `a_ranks` (`[g*8 .. g*8+7]`) inside the `128`-slot ring doorbell and keeps a single unified `[B]*8` CUDAGraph key on F.
2. **Non-Blocking Cross-Vendor KV Conversion (`reverse_overlay_v2`)**:
   - Mode A (default): `<= 2` pre-warmed batched Triton kernels execute on a dedicated high-priority HIP stream (`priority=-1`); `get_finished()` polls `Event.query()` non-blockingly (`< 0.5 ms` on Decode main thread, zero `stream.synchronize()`).
   - Mode B (`MOONCAKE_REVERSE_CONVERT_ON_PRODUCER=1`): Pre-converts into an independent Producer staging buffer prior to RDMA transfer, reducing Decode-side conversion to `0.0 ms`.
3. **Sub-Second Fault Isolation (`50 ms` Watchdog + `DingoRouter`)**:
   - `XMesh` `50 ms` hardware/IB watchdog trips immediately on peer/link failure; `DingoRouter` quarantines unhealthy A-groups or fails over the entire Cell to a standby Cell pool.
