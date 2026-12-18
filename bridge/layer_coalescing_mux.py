#!/usr/bin/env python3
"""Layer-Level Multi-Group Coalescing ControlMux for F-side AFD (`P0-1`).

Upgrades Round 9 `IndependentAGroupControlMux` (strict single-group TDM) to
adaptive zero-HOL micro-window multi-group coalescing:
  - Steady-state decode frames from multiple active DP8 Attention groups are
    coalesced into a single F-side `_ffn_forward` step (`active_attn_group_mask`
    with multiple bits set), eliminating `+40ms` TDM serialization delay and
    cutting F-side expert weight HBM reads by up to `G`x.
  - Safety gate: any `is_graph_capturing`, `is_warmup`, or `is_profile` frame is
    NEVER coalesced and is dispatched immediately with single-group mask `1 << g`.
  - Adaptive zero-HOL micro-window: if all recently active groups (seen within
    `active_group_ttl_ms`) already have compatible frames queued, pops in `0 us`;
    otherwise waits up to `coalesce_window_us` on `_rx_cond` for active peers,
    while skipping idle/expired groups immediately (zero HOL blocking).
  - `F0 -> F1..F{N-1}` broadcasts 16B `struct.pack("!QQ", arb_seq, chosen_mask)`
    so all F ranks pop the exact same group set and configure the same
    `connector.set_active_attn_group_mask(chosen_mask)`.
"""

from __future__ import annotations

import bisect
import collections
import json
import os
import selectors
import socket
import struct
import threading
import time
from typing import Any, Sequence

try:
    import torch

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

from xmesh_afd_connector import (  # noqa: E402
    AFDControlPlaneClosedError,
    AFDControlPayload,
    AFDDPMetadata,
    _sock_recv_exact,
)
from xmesh_afd_connector_v2 import (  # noqa: E402
    IndependentAGroupControlMux,
    LookaheadControlEnvelope,
    _NonBlockingFrameAccumulator,
)

# Default F-side CUDAGraph capture sizes (per DP rank) used to align merged
# control payloads when explicit capture_sizes are not supplied.
DEFAULT_FFN_CAPTURE_SIZES: tuple[int, ...] = (
    1,
    2,
    4,
    8,
    12,
    16,
    20,
    24,
    28,
    32,
    40,
    48,
    56,
    64,
    80,
    96,
    112,
    128,
    160,
    192,
    224,
    256,
    320,
    384,
    448,
    512,
    640,
    768,
    896,
    1024,
)


def _popcount64(x: int) -> int:
    return bin(int(x) & 0xFFFFFFFFFFFFFFFF).count("1")


def _mask_to_groups(mask: int) -> list[int]:
    groups: list[int] = []
    m = int(mask) & 0xFFFFFFFFFFFFFFFF
    bit = 0
    while m:
        if m & 1:
            groups.append(bit)
        m >>= 1
        bit += 1
    return groups


def _extract_dp_counts(dp_meta: AFDDPMetadata) -> list[int]:
    vals = getattr(dp_meta, "num_tokens_across_dp_cpu", None)
    if vals is None:
        return []
    if hasattr(vals, "tolist"):
        return [int(v) for v in vals.tolist()]
    return [int(v) for v in vals]


def _make_dp_metadata(counts: Sequence[int], max_tokens: int) -> AFDDPMetadata:
    cnt_list = [int(x) for x in counts]
    max_val = int(max_tokens)
    if HAS_TORCH:
        return AFDDPMetadata(
            num_tokens_across_dp_cpu=torch.tensor(cnt_list, dtype=torch.int32),
            max_tokens_across_dp_cpu=torch.tensor(max_val, dtype=torch.int32),
        )
    return AFDDPMetadata(
        num_tokens_across_dp_cpu=cnt_list,
        max_tokens_across_dp_cpu=max_val,
    )


def _snap_to_capture_size(val: int, capture_sizes: Sequence[int] | None) -> int:
    v = max(1, int(val))
    if not capture_sizes:
        return v
    sizes = sorted({int(s) for s in capture_sizes if int(s) > 0})
    if not sizes:
        return v
    idx = bisect.bisect_left(sizes, v)
    if idx < len(sizes):
        return sizes[idx]
    return v


def merge_afd_control_payloads(
    payloads: Sequence[AFDControlPayload],
    *,
    capture_sizes: Sequence[int] | None = None,
    observed_capture_shapes: Sequence[dict[int, int | tuple[int, ...]]] | None = None,
) -> AFDControlPayload:
    """Merge `k` compatible group `AFDControlPayload`s into one unified payload.

    Invariants preserved for F-side `GPUFFNModelRunner` & `XMeshAFDConnectorV2`:
      - If `len(payloads) == 1`, returns `payloads[0]` unchanged.
      - Keeps `len(num_tokens_across_dp_cpu) == dp_size` (e.g., 8 for DP8) so
        `make_ffn_graph_key` (`tuple((stage_idx, tuple(num_tokens_across_dp_cpu)), ...)`)
        matches F's captured CUDAGraphs.
      - If `observed_capture_shapes` (recorded during `is_graph_capturing=True`)
        is provided, selects the tightest captured `(stage_idx -> tuple_or_B)`
        covering `per_rank_sum[r]` for every stage & DP rank (guaranteeing 100%
        CUDAGraph hit even for `S=2` asymmetric odd-req keys like `(4, 8)`);
        otherwise snaps `max(per_rank_sum)` to `capture_sizes`.
    """
    if not payloads:
        raise ValueError("merge_afd_control_payloads requires at least 1 payload")
    if len(payloads) == 1:
        return payloads[0]

    ref = payloads[0]
    stage_ids = sorted(int(k) for k in ref.dp_metadata_list.keys())
    stage_per_rank_sums: dict[int, list[int]] = {}
    stage_targets: dict[int, int] = {}
    stage_dp_sizes: dict[int, int] = {}

    for s_id in stage_ids:
        group_counts = [_extract_dp_counts(p.dp_metadata_list[s_id]) for p in payloads]
        dp_size = max((len(c) for c in group_counts), default=1)
        per_rank_sum = [
            sum((max(0, c[r]) if r < len(c) else 0) for c in group_counts)
            for r in range(dp_size)
        ]
        stage_per_rank_sums[s_id] = per_rank_sum
        stage_targets[s_id] = max(1, max(per_rank_sum, default=0))
        stage_dp_sizes[s_id] = dp_size

    def _expand_shape_counts(val: int | tuple[int, ...] | Sequence[int], dp_size: int) -> tuple[int, ...]:
        if isinstance(val, int):
            return (int(val),) * dp_size
        tup = tuple(int(x) for x in val)
        if len(tup) == dp_size:
            return tup
        m = max(tup, default=0)
        return (m,) * dp_size

    chosen_counts_by_stage: dict[int, tuple[int, ...]] | None = None
    if observed_capture_shapes:
        candidates: list[dict[int, tuple[int, ...]]] = []
        for shape in observed_capture_shapes:
            if not all(s_id in shape for s_id in stage_ids):
                continue
            expanded = {
                s_id: _expand_shape_counts(shape[s_id], stage_dp_sizes[s_id])
                for s_id in stage_ids
            }
            if all(
                expanded[s_id][r] >= stage_per_rank_sums[s_id][r]
                for s_id in stage_ids
                for r in range(stage_dp_sizes[s_id])
            ):
                candidates.append(expanded)
        if candidates:
            chosen_counts_by_stage = min(
                candidates,
                key=lambda sh: (
                    sum(sum(sh[s_id]) for s_id in stage_ids),
                    tuple(sh[s_id] for s_id in stage_ids),
                ),
            )

    merged_dp_list: dict[int, AFDDPMetadata] = {}
    for s_id in stage_ids:
        dp_size = stage_dp_sizes[s_id]
        if chosen_counts_by_stage is not None:
            merged_counts = list(chosen_counts_by_stage[s_id])
            max_tok = max(merged_counts, default=1)
        else:
            snapped = _snap_to_capture_size(stage_targets[s_id], capture_sizes)
            merged_counts = [snapped] * dp_size
            max_tok = snapped
        merged_dp_list[s_id] = _make_dp_metadata(merged_counts, max_tok)

    return AFDControlPayload(
        dp_metadata_list=merged_dp_list,
        is_graph_capturing=any(bool(p.is_graph_capturing) for p in payloads),
        is_warmup=any(bool(p.is_warmup) for p in payloads),
        is_graph_replaying=all(bool(p.is_graph_replaying) for p in payloads),
        is_profile=any(bool(p.is_profile) for p in payloads),
    )


class CoalescedSupergroupScheduler:
    """Partition `G >= 4` DP8 Attention groups into 2 coalesced supergroups for Ping-Pong.

    - Dual-supergroup mode (`enable_supergroup=True` and `num_groups >= 4`):
        * `G=4`: `SG0={0,1}` -> `mb=0`, `SG1={2,3}` -> `mb=1`
        * `G=6`: `SG0={0,1,2}` -> `mb=0`, `SG1={3,4,5}` -> `mb=1`
    - Single-supergroup mode (`enable_supergroup=False` or `num_groups < 4`):
        * `SG0={0..G-1}` -> `mb=0`, `SG1={}` (`sg1_mask=0`)
    """

    def __init__(
        self,
        num_groups: int,
        *,
        enable_supergroup: bool = True,
        min_groups_for_split: int = 4,
        sg0_mb_id: int = 0,
        sg1_mb_id: int = 1,
    ) -> None:
        self.num_groups: int = max(1, int(num_groups))
        self.min_groups_for_split: int = max(2, int(min_groups_for_split))
        self.sg0_mb_id: int = int(sg0_mb_id)
        self.sg1_mb_id: int = int(sg1_mb_id)
        self.enable_supergroup: bool = bool(enable_supergroup)

        self.sg0_groups: tuple[int, ...] = ()
        self.sg1_groups: tuple[int, ...] = ()
        self.sg0_mask: int = 0
        self.sg1_mask: int = 0

        self.supergroup_pingpong_steps: int = 0
        self.sg0_steps: int = 0
        self.sg1_steps: int = 0
        self.supergroup_alternations: int = 0
        self._last_mb_id: int | None = None
        self._turn_cursor: int = 0

        self._recompute_partition()

    def _recompute_partition(self) -> None:
        if self.enable_supergroup and self.num_groups >= self.min_groups_for_split:
            mid = self.num_groups // 2
            self.sg0_groups = tuple(range(0, mid))
            self.sg1_groups = tuple(range(mid, self.num_groups))
        else:
            self.sg0_groups = tuple(range(self.num_groups))
            self.sg1_groups = ()
        self.sg0_mask = sum(1 << g for g in self.sg0_groups)
        self.sg1_mask = sum(1 << g for g in self.sg1_groups)

    @property
    def is_dual_supergroup(self) -> bool:
        return bool(self.enable_supergroup and len(self.sg1_groups) > 0)

    def set_supergroup_mode(self, enabled: bool) -> None:
        self.enable_supergroup = bool(enabled)
        self._recompute_partition()

    def allowed_mask_for_mb(self, mb_id: int) -> int:
        if not self.is_dual_supergroup:
            return self.sg0_mask
        if int(mb_id) == self.sg1_mb_id:
            return self.sg1_mask
        return self.sg0_mask

    def supergroup_for_group(self, group_id: int) -> int:
        g = int(group_id)
        if self.is_dual_supergroup and g in self.sg1_groups:
            return 1
        return 0

    def mb_for_supergroup(self, sg_idx: int) -> int:
        if self.is_dual_supergroup and int(sg_idx) == 1:
            return self.sg1_mb_id
        return self.sg0_mb_id

    def mb_for_group(self, group_id: int) -> int:
        return self.mb_for_supergroup(self.supergroup_for_group(group_id))

    def mb_for_mask(self, chosen_mask: int) -> int:
        if self.is_dual_supergroup and (int(chosen_mask) & self.sg1_mask) != 0 and (int(chosen_mask) & self.sg0_mask) == 0:
            return self.sg1_mb_id
        return self.sg0_mb_id

    def next_pingpong_schedule(self, ready_group_mask: int) -> list[tuple[int, int]]:
        """Given ready group bitmask, return ordered `(mb_id, sg_ready_mask)` pairs."""
        ready = int(ready_group_mask) & 0xFFFFFFFFFFFFFFFF
        if not self.is_dual_supergroup:
            m0 = ready & self.sg0_mask
            return [(self.sg0_mb_id, m0)] if m0 else []

        m0 = ready & self.sg0_mask
        m1 = ready & self.sg1_mask
        out: list[tuple[int, int]] = []
        if self._turn_cursor == 0:
            if m0:
                out.append((self.sg0_mb_id, m0))
            if m1:
                out.append((self.sg1_mb_id, m1))
        else:
            if m1:
                out.append((self.sg1_mb_id, m1))
            if m0:
                out.append((self.sg0_mb_id, m0))
        if len(out) == 1:
            self._turn_cursor = 1 if out[0][0] == self.sg0_mb_id else 0
        elif len(out) == 2:
            self._turn_cursor ^= 1
        return out

    def record_step(self, mb_id: int, chosen_mask: int) -> None:
        if int(chosen_mask) == 0:
            return
        mb = int(mb_id)
        if self.is_dual_supergroup:
            self.supergroup_pingpong_steps += 1
            if mb == self.sg1_mb_id:
                self.sg1_steps += 1
            else:
                self.sg0_steps += 1
            if self._last_mb_id is not None and self._last_mb_id != mb:
                self.supergroup_alternations += 1
            self._last_mb_id = mb
        else:
            self.sg0_steps += 1
            self._last_mb_id = self.sg0_mb_id

    def get_telemetry(self) -> dict[str, Any]:
        return {
            "enable_supergroup": self.enable_supergroup,
            "is_dual_supergroup": self.is_dual_supergroup,
            "num_groups": self.num_groups,
            "sg0_groups": list(self.sg0_groups),
            "sg1_groups": list(self.sg1_groups),
            "sg0_mask": self.sg0_mask,
            "sg1_mask": self.sg1_mask,
            "sg0_mb_id": self.sg0_mb_id,
            "sg1_mb_id": self.sg1_mb_id,
            "supergroup_pingpong_steps": self.supergroup_pingpong_steps,
            "sg0_steps": self.sg0_steps,
            "sg1_steps": self.sg1_steps,
            "supergroup_alternations": self.supergroup_alternations,
        }


class LayerCoalescingControlMux(IndependentAGroupControlMux):
    """Adaptive micro-window multi-group ControlMux for F-side layer coalescing."""

    def __init__(
        self,
        connector: Any = None,
        *,
        endpoints: Sequence[tuple[str, int]] | None = None,
        ffn_rank: int | None = None,
        ffn_size: int | None = None,
        arb_host: str = "127.0.0.1",
        arb_port: int = 29580,
        enable_layer_coalescing: bool = True,
        coalesce_window_us: int = 4000,
        acquire_window_us: int | None = None,
        acquire_fail_cooldown_steps: int | None = None,
        active_group_ttl_ms: float = 250.0,
        capture_sizes: Sequence[int] | None = None,
        enable_supergroup_pingpong: bool | None = None,
        disable_dispatch_hold: bool = False,
    ) -> None:
        super().__init__(
            connector,
            endpoints=endpoints,
            ffn_rank=ffn_rank,
            ffn_size=ffn_size,
            arb_host=arb_host,
            arb_port=arb_port,
        )
        self.enable_layer_coalescing: bool = bool(enable_layer_coalescing)
        self.coalesce_window_us: int = max(0, int(coalesce_window_us))
        if acquire_window_us is None:
            acquire_window_us = int(os.environ.get("COALESCE_ACQUIRE_WINDOW_US", "35000"))
        if acquire_fail_cooldown_steps is None:
            acquire_fail_cooldown_steps = int(
                os.environ.get("COALESCE_ACQUIRE_FAIL_COOLDOWN_STEPS", "8")
            )
        self.acquire_window_us: int = max(0, int(acquire_window_us))
        self.acquire_fail_cooldown_steps: int = max(0, int(acquire_fail_cooldown_steps))
        self.active_group_ttl_ms: float = max(0.0, float(active_group_ttl_ms))
        resolved_caps = capture_sizes
        if resolved_caps is None and connector is not None:
            vc = getattr(connector, "vllm_config", None)
            cc = getattr(vc, "compilation_config", None) if vc is not None else None
            vc_caps = getattr(cc, "cudagraph_capture_sizes", None) if cc is not None else None
            if vc_caps:
                resolved_caps = vc_caps
        self.capture_sizes: tuple[int, ...] = (
            tuple(sorted({int(x) for x in resolved_caps if int(x) > 0}))
            if resolved_caps is not None
            else DEFAULT_FFN_CAPTURE_SIZES
        )
        self.max_capture_size: int = max(self.capture_sizes) if self.capture_sizes else 0
        self._last_seen_ns: list[int] = []
        self.last_active_group_mask: int = 0
        self._acquire_cooldown_remaining: int = 0
        self._observed_capture_shapes: dict[tuple[int, ...], list[dict[int, int | tuple[int, ...]]]] = {}
        if enable_supergroup_pingpong is None:
            env_sg = os.environ.get("XMESH_SUPERGROUP_PINGPONG", "0").strip().lower()
            enable_supergroup_pingpong = env_sg in ("1", "true", "yes", "on")
        self.enable_supergroup_pingpong: bool = bool(enable_supergroup_pingpong)
        self.disable_dispatch_hold: bool = bool(disable_dispatch_hold)
        self.supergroup_scheduler: CoalescedSupergroupScheduler | None = None
        self._sg_cursor: int = 0
        self._last_mask_by_mb: dict[int, int] = {}
        self.last_supergroup_mb_id: int = 0

        # Coalescing & PLL observability telemetry
        self.coalesced_steps: int = 0
        self.single_group_steps: int = 0
        self.total_groups_coalesced: int = 0
        self.pll_acquisitions: int = 0
        self.pll_acquire_failures: int = 0
        self.lookahead_frames_received: int = 0
        self.lookahead_reordered_frames: int = 0
        self.mask_histogram: dict[int, int] = {}
        self._wait_us_samples: collections.deque[float] = collections.deque(maxlen=4096)

    @property
    def avg_coalesce_factor(self) -> float:
        total_steps = self.coalesced_steps + self.single_group_steps
        if total_steps <= 0:
            return 0.0
        return float(self.total_groups_coalesced) / float(total_steps)

    def _percentile_wait_us(self, pct: float) -> float:
        if not self._wait_us_samples:
            return 0.0
        vals = sorted(self._wait_us_samples)
        idx = min(len(vals) - 1, max(0, int(round((pct / 100.0) * (len(vals) - 1)))))
        return float(vals[idx])

    @property
    def coalesce_wait_us_p50(self) -> float:
        return self._percentile_wait_us(50.0)

    @property
    def coalesce_wait_us_p95(self) -> float:
        return self._percentile_wait_us(95.0)

    def _ensure_supergroup_scheduler(self, num_groups: int | None = None) -> CoalescedSupergroupScheduler:
        n_g = max(1, int(num_groups if num_groups is not None else len(self._group_queues)))
        if self.supergroup_scheduler is None or self.supergroup_scheduler.num_groups != n_g:
            self.supergroup_scheduler = CoalescedSupergroupScheduler(
                n_g,
                enable_supergroup=self.enable_supergroup_pingpong,
            )
        return self.supergroup_scheduler

    def set_supergroup_pingpong(self, enabled: bool) -> None:
        self.enable_supergroup_pingpong = bool(enabled)
        if self.supergroup_scheduler is not None:
            self.supergroup_scheduler.set_supergroup_mode(self.enable_supergroup_pingpong)
        elif len(self._group_queues) > 0:
            self._ensure_supergroup_scheduler(len(self._group_queues))
        if not self.enable_supergroup_pingpong and self._connector is not None:
            if hasattr(self._connector, "set_active_attn_group_mask") and self.last_active_group_mask > 0:
                self._connector.set_active_attn_group_mask(self.last_active_group_mask)

    def get_telemetry(self) -> dict[str, Any]:
        sg_telem = self.supergroup_scheduler.get_telemetry() if self.supergroup_scheduler is not None else None
        return {
            "enable_layer_coalescing": self.enable_layer_coalescing,
            "enable_supergroup_pingpong": self.enable_supergroup_pingpong,
            "coalesce_window_us": self.coalesce_window_us,
            "acquire_window_us": self.acquire_window_us,
            "acquire_fail_cooldown_steps": self.acquire_fail_cooldown_steps,
            "active_group_ttl_ms": self.active_group_ttl_ms,
            "coalesced_steps": self.coalesced_steps,
            "single_group_steps": self.single_group_steps,
            "total_groups_coalesced": self.total_groups_coalesced,
            "avg_coalesce_factor": self.avg_coalesce_factor,
            "pll_acquisitions": self.pll_acquisitions,
            "pll_acquire_failures": self.pll_acquire_failures,
            "coalesce_wait_us_p50": self.coalesce_wait_us_p50,
            "coalesce_wait_us_p95": self.coalesce_wait_us_p95,
            "mask_histogram": {f"0x{m:x}": c for m, c in sorted(self.mask_histogram.items())},
            "arbitration_decisions": self.arbitration_decisions,
            "zero_hol_skips": self.zero_hol_skips,
            "group_dispatch_counts": dict(self.group_dispatch_counts),
            "last_active_group_mask": self.last_active_group_mask,
            "lookahead_frames_received": self.lookahead_frames_received,
            "lookahead_reordered_frames": self.lookahead_reordered_frames,
            "supergroup_pingpong_steps": sg_telem["supergroup_pingpong_steps"] if sg_telem else 0,
            "sg0_mask": sg_telem["sg0_mask"] if sg_telem else ((1 << max(1, len(self._group_queues))) - 1),
            "sg1_mask": sg_telem["sg1_mask"] if sg_telem else 0,
            "supergroup_scheduler": sg_telem,
        }

    def start_endpoint(
        self,
        host: str,
        port: int,
        ffn_size: int,
        timeout_s: float = 300.0,
        *,
        attn_size: int = 1,
        local_expert_ids: Sequence[int] | None = None,
        num_experts: int = 256,
    ) -> list[int] | None:
        endpoints = self._resolve_endpoints(host, port)
        self._last_seen_ns = [0] * len(endpoints)
        self._ensure_supergroup_scheduler(len(endpoints))
        return super().start_endpoint(
            host=host,
            port=port,
            ffn_size=ffn_size,
            timeout_s=timeout_s,
            attn_size=attn_size,
            local_expert_ids=local_expert_ids,
            num_experts=num_experts,
        )

    def _rx_selector_loop(self) -> None:
        sel = selectors.DefaultSelector()
        accumulators: dict[int, _NonBlockingFrameAccumulator] = {}
        for g_id, sock in enumerate(self._group_socks):
            accumulators[g_id] = _NonBlockingFrameAccumulator(sock)
            sel.register(sock, selectors.EVENT_READ, data=g_id)

        try:
            while not self._closed:
                events = sel.select(timeout=0.05)
                if not events:
                    continue
                for key, _ in events:
                    g_id = int(key.data)
                    acc = accumulators[g_id]
                    try:
                        frames = acc.read_available_frames()
                    except (ConnectionError, OSError, ValueError) as exc:
                        if self._closed:
                            return
                        with self._rx_cond:
                            self._rx_error = AFDControlPlaneClosedError(
                                f"A-group {g_id} control socket closed: {exc}"
                            )
                            self._rx_cond.notify_all()
                        return
                    if frames:
                        decoded = [LookaheadControlEnvelope.decode(raw) for raw in frames]
                        now_ns = time.monotonic_ns()
                        with self._rx_cond:
                            if g_id < len(self._last_seen_ns):
                                self._last_seen_ns[g_id] = now_ns
                            if self._acquire_cooldown_remaining > 0 and (
                                self.last_active_group_mask == 0
                                or ((self.last_active_group_mask >> g_id) & 1) == 0
                            ):
                                self._acquire_cooldown_remaining = 0
                            q = self._group_queues[g_id]
                            for env in decoded:
                                if env.group_id == 0 and g_id != 0:
                                    env.group_id = g_id
                                self._enqueue_group_envelope_locked(q, env)
                            self._rx_cond.notify_all()
                        if self._connector is not None and hasattr(self._connector, "_handle_remote_epoch_update"):
                            for env in decoded:
                                if env.expert_to_f_rank is not None:
                                    self._connector._handle_remote_epoch_update(
                                        env.route_epoch, env.expert_to_f_rank
                                    )
        finally:
            sel.close()

    @staticmethod
    def _is_non_coalesceable(env: LookaheadControlEnvelope) -> bool:
        p = env.payload
        return bool(p.is_graph_capturing or p.is_warmup or p.is_profile)

    @staticmethod
    def _stage_signature(env: LookaheadControlEnvelope) -> tuple[int, ...]:
        return tuple(sorted(int(k) for k in env.payload.dp_metadata_list.keys()))

    @classmethod
    def _are_compatible(
        cls, a: LookaheadControlEnvelope, b: LookaheadControlEnvelope
    ) -> bool:
        if cls._is_non_coalesceable(a) or cls._is_non_coalesceable(b):
            return False
        if bool(a.payload.is_graph_replaying) != bool(b.payload.is_graph_replaying):
            return False
        if cls._stage_signature(a) != cls._stage_signature(b):
            return False
        if int(a.route_epoch) != int(b.route_epoch):
            return False
        if str(a.wire_dtype) != str(b.wire_dtype):
            return False
        return True

    def _within_capture_budget(self, envs: Sequence[LookaheadControlEnvelope]) -> bool:
        """Check whether coalescing `envs` stays within captured CUDAGraph sizes."""
        if len(envs) <= 1:
            return True
        stage_sig = self._stage_signature(envs[0])
        observed = self._observed_capture_shapes.get(stage_sig)
        stage_per_rank_sums: dict[int, list[int]] = {}
        stage_dp_sizes: dict[int, int] = {}
        for s_id in stage_sig:
            group_counts = [_extract_dp_counts(e.payload.dp_metadata_list[s_id]) for e in envs]
            dp_size = max((len(c) for c in group_counts), default=1)
            per_rank_sum = [
                sum((max(0, c[r]) if r < len(c) else 0) for c in group_counts)
                for r in range(dp_size)
            ]
            max_per_rank = max(per_rank_sum, default=0)
            if self.max_capture_size > 0 and max_per_rank > self.max_capture_size:
                return False
            stage_per_rank_sums[s_id] = per_rank_sum
            stage_dp_sizes[s_id] = dp_size
        if observed:
            for shape in observed:
                if not all(s_id in shape for s_id in stage_sig):
                    continue
                ok = True
                for s_id in stage_sig:
                    val = shape[s_id]
                    dp_sz = stage_dp_sizes[s_id]
                    tup = (int(val),) * dp_sz if isinstance(val, int) else tuple(int(x) for x in val)
                    if len(tup) != dp_sz:
                        tup = (max(tup, default=0),) * dp_sz
                    if any(tup[r] < stage_per_rank_sums[s_id][r] for r in range(dp_sz)):
                        ok = False
                        break
                if ok:
                    return True
            return False
        return True

    def _enqueue_group_envelope_locked(
        self,
        q: collections.deque[LookaheadControlEnvelope],
        env: LookaheadControlEnvelope,
    ) -> None:
        """Append envelope while preserving capture barriers and ascending positive step_id."""
        if self._is_non_coalesceable(env) or env.step_id <= 0:
            q.append(env)
            return
        self.lookahead_frames_received += 1
        if q and not self._is_non_coalesceable(q[-1]) and q[-1].step_id > 0 and q[-1].step_id > env.step_id:
            idx = len(q)
            while idx > 0:
                prev = q[idx - 1]
                if self._is_non_coalesceable(prev) or prev.step_id <= 0 or prev.step_id <= env.step_id:
                    break
                idx -= 1
            q.insert(idx, env)
            self.lookahead_reordered_frames += 1
            return
        q.append(env)

    def _arbitrate_mask_locked(
        self,
        *,
        allowed_mask: int | None = None,
        prev_mask: int | None = None,
    ) -> tuple[int, int, float]:
        """Must be called with `self._rx_cond` held and at least one allowed non-empty queue.

        Returns `(chosen_mask, anchor_g, wait_us)`.
        """
        num_g = len(self._group_queues)
        cand_groups = [
            g for g in range(num_g) if allowed_mask is None or ((allowed_mask >> g) & 1) != 0
        ]
        if not cand_groups:
            cand_groups = list(range(num_g))

        anchor_g: int | None = None
        for off in range(num_g):
            g = (self._rr_cursor + off) % num_g
            if (allowed_mask is None or ((allowed_mask >> g) & 1) != 0) and self._group_queues[g]:
                anchor_g = g
                break
        assert anchor_g is not None

        anchor_env = self._group_queues[anchor_g][0]
        if (not self.enable_layer_coalescing) or self._is_non_coalesceable(anchor_env):
            if any(not self._group_queues[g] for g in cand_groups if g != anchor_g):
                self.zero_hol_skips += 1
            self._rr_cursor = (anchor_g + 1) % num_g
            return (1 << anchor_g), anchor_g, 0.0

        ttl_ns = int(self.active_group_ttl_ms * 1_000_000.0)
        track_window_ns = self.coalesce_window_us * 1_000
        acquire_window_ns = max(track_window_ns, self.acquire_window_us * 1_000)

        # Two-State PLL window selection:
        #   - State A (Phase-Lock Acquisition): when previous step was single-group
        #     (popcount == 1) and not in cooldown, use acquire_window_us if a peer
        #     group is active within TTL (bridges 15-25ms MTP+dense anti-phase gap).
        #   - Cooldown backoff: after an acquisition timeout, skip waiting (0 us)
        #     for acquire_fail_cooldown_steps until a peer group sends a new frame.
        #   - State B (Phase-Locked Tracking): once coalesced (popcount >= 2), use
        #     short track_window_us (coalesce_window_us).
        in_acquisition = False
        window_ns = track_window_ns
        eff_prev_mask = self.last_active_group_mask if prev_mask is None else prev_mask
        prev_pop = _popcount64(eff_prev_mask)
        if prev_pop == 1:
            if self._acquire_cooldown_remaining > 0:
                window_ns = 0
            else:
                now_probe_ns = time.monotonic_ns()
                has_active_peer = any(
                    g != anchor_g
                    and (
                        self._group_queues[g]
                        or (
                            g < len(self._last_seen_ns)
                            and self._last_seen_ns[g] > 0
                            and (now_probe_ns - self._last_seen_ns[g]) <= ttl_ns
                        )
                    )
                    for g in cand_groups
                )
                if has_active_peer and acquire_window_ns > 0:
                    in_acquisition = True
                    window_ns = acquire_window_ns

        start_ns = time.monotonic_ns()
        deadline_ns = start_ns + window_ns
        acquisition_counted = False

        while not self._closed:
            if self._rx_error is not None:
                raise self._rx_error
            now_ns = time.monotonic_ns()
            ready_mask = 1 << anchor_g
            selected_envs: list[LookaheadControlEnvelope] = [anchor_env]
            pending_active = False

            for g in cand_groups:
                if g == anchor_g:
                    continue
                q = self._group_queues[g]
                if q:
                    cand = q[0]
                    if self._are_compatible(anchor_env, cand) and self._within_capture_budget(
                        [*selected_envs, cand]
                    ):
                        ready_mask |= 1 << g
                        selected_envs.append(cand)
                    # Incompatible ready queue or exceeding max_capture_size cannot
                    # join this batch; leave queued for independent dispatch.
                else:
                    last_ns = self._last_seen_ns[g] if g < len(self._last_seen_ns) else 0
                    if last_ns > 0 and (now_ns - last_ns) <= ttl_ns:
                        pending_active = True

            if (not pending_active) or window_ns <= 0 or now_ns >= deadline_ns:
                wait_us = max(0.0, (now_ns - start_ns) / 1000.0)
                if prev_pop == 1 and self._acquire_cooldown_remaining > 0 and pending_active:
                    self._acquire_cooldown_remaining -= 1
                if acquisition_counted and _popcount64(ready_mask) < 2 and pending_active:
                    self.pll_acquire_failures += 1
                    self._acquire_cooldown_remaining = self.acquire_fail_cooldown_steps
                if any(
                    ((ready_mask >> g) & 1) == 0 and not self._group_queues[g]
                    for g in cand_groups
                ):
                    self.zero_hol_skips += 1
                self._rr_cursor = (anchor_g + 1) % num_g
                return ready_mask, anchor_g, wait_us

            if in_acquisition and not acquisition_counted:
                self.pll_acquisitions += 1
                acquisition_counted = True

            rem_s = (deadline_ns - now_ns) / 1_000_000_000.0
            self._rx_cond.wait(timeout=rem_s)

        raise AFDControlPlaneClosedError("ControlMux is closed")

    def _record_capture_shape(self, payload: AFDControlPayload) -> None:
        if not payload.is_graph_capturing or payload.is_warmup:
            return
        stage_sig = tuple(sorted(int(k) for k in payload.dp_metadata_list.keys()))
        if not stage_sig:
            return
        shape: dict[int, int | tuple[int, ...]] = {}
        for s_id in stage_sig:
            cnts = tuple(max(0, int(x)) for x in _extract_dp_counts(payload.dp_metadata_list[s_id]))
            shape[s_id] = cnts
        lst = self._observed_capture_shapes.setdefault(stage_sig, [])
        if shape not in lst:
            lst.append(shape)

    def _build_merged_envelope(
        self,
        envs: Sequence[LookaheadControlEnvelope],
        chosen_mask: int,
    ) -> LookaheadControlEnvelope:
        if len(envs) == 1:
            if envs[0].payload.is_graph_capturing:
                self._record_capture_shape(envs[0].payload)
            return envs[0]
        stage_sig = self._stage_signature(envs[0])
        merged_payload = merge_afd_control_payloads(
            [e.payload for e in envs],
            capture_sizes=self.capture_sizes,
            observed_capture_shapes=self._observed_capture_shapes.get(stage_sig),
        )
        lead = envs[0]
        return LookaheadControlEnvelope(
            step_id=lead.step_id,
            route_epoch=lead.route_epoch,
            payload=merged_payload,
            wire_dtype=lead.wire_dtype,
            expert_to_f_rank=lead.expert_to_f_rank,
            sent_at_monotonic=min(e.sent_at_monotonic for e in envs),
            group_id=-1 if _popcount64(chosen_mask) > 1 else lead.group_id,
        )

    def recv_supergroup_envelope(self, *, mb_id: int | None = None) -> tuple[int, LookaheadControlEnvelope]:
        num_g = len(self._group_queues)
        if num_g == 0:
            if self._closed:
                raise AFDControlPlaneClosedError("ControlMux is closed")
            raise RuntimeError("LayerCoalescingControlMux not started")

        sched = self._ensure_supergroup_scheduler(num_g)
        is_dual = sched.is_dual_supergroup
        wait_us = 0.0
        comm = getattr(self._connector, "_comm", None) if self._connector is not None else None
        use_hold = (
            (not is_dual)
            and (not self.disable_dispatch_hold)
            and (comm is not None and hasattr(comm, "set_dispatch_hold"))
        )
        hold_engaged = False
        target_mb = 0 if mb_id is None else int(mb_id)

        try:
            if use_hold:
                comm.set_dispatch_hold(True)
                hold_engaged = True

            if self._ffn_rank == 0 or self._ffn_size <= 1:
                allowed_groups = (
                    [g for g in range(num_g) if ((sched.allowed_mask_for_mb(target_mb) >> g) & 1) != 0]
                    if (is_dual and mb_id is not None)
                    else list(range(num_g))
                )
                with self._rx_cond:
                    while not self._closed:
                        if self._rx_error is not None:
                            raise self._rx_error
                        if any(self._group_queues[g] for g in allowed_groups):
                            if is_dual:
                                if mb_id is None:
                                    sg0_ready = any(self._group_queues[g] for g in sched.sg0_groups)
                                    sg1_ready = any(self._group_queues[g] for g in sched.sg1_groups)
                                    if sg0_ready and sg1_ready:
                                        chosen_sg = self._sg_cursor
                                        self._sg_cursor ^= 1
                                    elif sg0_ready:
                                        chosen_sg = 0
                                        self._sg_cursor = 1
                                    else:
                                        chosen_sg = 1
                                        self._sg_cursor = 0
                                    target_mb = sched.mb_for_supergroup(chosen_sg)
                                allowed_mask = sched.allowed_mask_for_mb(target_mb)
                                prev_m = self._last_mask_by_mb.get(target_mb, 0)
                            else:
                                target_mb = 0
                                allowed_mask = None
                                prev_m = self.last_active_group_mask

                            chosen_mask, _anchor_g, wait_us = self._arbitrate_mask_locked(
                                allowed_mask=allowed_mask,
                                prev_mask=prev_m,
                            )
                            chosen_groups = _mask_to_groups(chosen_mask)
                            envs = [self._group_queues[g].popleft() for g in chosen_groups]
                            break
                        self._rx_cond.wait(timeout=0.05)
                    else:
                        raise AFDControlPlaneClosedError("ControlMux is closed")

                self._arb_seq += 1
                if self._arb_follower_socks:
                    msg = struct.pack("!QQ", self._arb_seq, chosen_mask)
                    for fsock in self._arb_follower_socks:
                        fsock.sendall(msg)
            else:
                assert self._arb_client_sock is not None
                while not self._closed:
                    try:
                        hdr = _sock_recv_exact(self._arb_client_sock, 16)
                        _seq, chosen_mask = struct.unpack("!QQ", hdr)
                        break
                    except socket.timeout:
                        continue
                    except (ConnectionError, OSError) as exc:
                        if self._closed:
                            raise AFDControlPlaneClosedError("ControlMux closed") from exc
                        raise AFDControlPlaneClosedError(f"ControlMux arb lost: {exc}") from exc
                else:
                    raise AFDControlPlaneClosedError("ControlMux is closed")

                chosen_groups = _mask_to_groups(chosen_mask)
                if not chosen_groups:
                    raise RuntimeError(f"LayerCoalescingControlMux received empty chosen_mask={chosen_mask}")
                target_mb = sched.mb_for_mask(chosen_mask) if is_dual else 0

                with self._rx_cond:
                    while not self._closed:
                        if self._rx_error is not None:
                            raise self._rx_error
                        if all(self._group_queues[g] for g in chosen_groups):
                            envs = [self._group_queues[g].popleft() for g in chosen_groups]
                            break
                        self._rx_cond.wait(timeout=0.05)
                    else:
                        raise AFDControlPlaneClosedError("ControlMux is closed")

            merged_env = self._build_merged_envelope(envs, chosen_mask)
            k = len(chosen_groups)
            self.last_active_group_mask = int(chosen_mask)
            self._last_mask_by_mb[target_mb] = int(chosen_mask)
            self.last_supergroup_mb_id = target_mb
            self.last_active_group_id = chosen_groups[0] if k == 1 else -1
            self.arbitration_decisions += 1
            if k >= 2:
                self.coalesced_steps += 1
            else:
                self.single_group_steps += 1
            self.total_groups_coalesced += k
            self.mask_histogram[chosen_mask] = self.mask_histogram.get(chosen_mask, 0) + 1
            self._wait_us_samples.append(wait_us)
            for g in chosen_groups:
                self.group_dispatch_counts[g] = self.group_dispatch_counts.get(g, 0) + 1
            self.last_payload = merged_env.payload
            sched.record_step(target_mb, chosen_mask)

            if self._connector is not None:
                if is_dual and hasattr(self._connector, "set_mb_attn_group_mask"):
                    self._connector.set_mb_attn_group_mask(target_mb, chosen_mask)
                elif hasattr(self._connector, "set_active_attn_group_mask"):
                    self._connector.set_active_attn_group_mask(chosen_mask)
                elif k == 1 and hasattr(self._connector, "set_active_attn_group"):
                    self._connector.set_active_attn_group(chosen_groups[0])
        finally:
            if hold_engaged and comm is not None and hasattr(comm, "set_dispatch_hold"):
                comm.set_dispatch_hold(False)

        if self._ffn_rank == 0 and (self.arbitration_decisions % 2000 == 0):
            print(
                f"[LayerCoalescingControlMux] periodic telemetry={json.dumps(self.get_telemetry(), sort_keys=True)}",
                flush=True,
            )
        return target_mb, merged_env

    def recv_envelope(self, *, mb_id: int | None = None) -> LookaheadControlEnvelope:
        _, env = self.recv_supergroup_envelope(mb_id=mb_id)
        return env


__all__ = [
    "CoalescedSupergroupScheduler",
    "DEFAULT_FFN_CAPTURE_SIZES",
    "LayerCoalescingControlMux",
    "merge_afd_control_payloads",
]
