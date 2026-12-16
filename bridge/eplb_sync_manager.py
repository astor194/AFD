#!/usr/bin/env python3
"""
M3 Dynamic EPLB Sync Manager & A-Side KV Receive Stream Isolation.

Implements:
  1. EPLBSyncManager:
     - Sliding-window per-expert hit histogram (default N=500 steps).
     - Periodic / threshold-triggered hot-expert replication into F-pool
       redundant slots (e.g., 256+8=264 on EP8 or 256+3=259 on EP7).
     - Epoch-versioned (route_epoch) atomic LUT staging and step-boundary
       commit into pre-allocated GPU constant buffers so CUDAGraph / HIPGraph
       replay addresses never change.
  2. AKVReceiveStreamIsolator:
     - Isolates Mooncake / dfkv P->D-A KV Cache push traffic onto a dedicated
       low-priority CUDA/HIP stream and separate IB Traffic Class, with
       step-boundary atomic enqueue so KV push jitter on one A-rank never
       stalls the synchronous AFD Cell step.
"""

from __future__ import annotations

import collections
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

try:
    import torch
    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False


@dataclass(frozen=True)
class EPLBUpdatePlan:
    """Immutable route table update produced by EPLBSyncManager."""

    route_epoch: int
    expert_to_f_rank: tuple[int, ...]
    f_rank_slots: tuple[tuple[int, ...], ...]
    hot_experts: tuple[int, ...]
    load_skew_before: float
    load_skew_after: float
    replicated_map: dict[int, tuple[int, ...]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "route_epoch": self.route_epoch,
            "num_experts": len(self.expert_to_f_rank),
            "num_f_ranks": len(self.f_rank_slots),
            "hot_experts": list(self.hot_experts),
            "load_skew_before": round(self.load_skew_before, 4),
            "load_skew_after": round(self.load_skew_after, 4),
            "replicated_map": {str(k): list(v) for k, v in self.replicated_map.items()},
        }


class EPLBSyncManager:
    """
    Cross-vendor zero-pause Dynamic Expert Parallelism Load Balancer.

    Maintains a sliding window of expert hit histograms, computes hot-expert
    replica placement into redundant F-pool slots, and atomically swaps GPU
    routing LUTs at Decode step boundaries using monotonic route_epoch.
    """

    def __init__(
        self,
        *,
        num_experts: int = 256,
        num_f_ranks: int = 8,
        num_redundant_experts: int = 8,
        window_steps: int = 500,
        rebalance_interval_s: float = 60.0,
        imbalance_threshold: float = 1.20,
        initial_expert_to_f_rank: Sequence[int] | None = None,
    ) -> None:
        if num_experts <= 0 or num_f_ranks <= 0:
            raise ValueError("num_experts and num_f_ranks must be > 0")
        self.num_experts = int(num_experts)
        self.num_f_ranks = int(num_f_ranks)
        self.num_redundant_experts = max(0, int(num_redundant_experts))
        self.window_steps = max(1, int(window_steps))
        self.rebalance_interval_s = max(0.0, float(rebalance_interval_s))
        self.imbalance_threshold = max(1.0, float(imbalance_threshold))

        self._lock = threading.Lock()
        self._route_epoch: int = 1
        self._step_count: int = 0
        self._last_rebalance_ts: float = time.monotonic()
        self._history: collections.deque[list[int]] = collections.deque(maxlen=self.window_steps)
        self._total_counts: list[int] = [0] * self.num_experts

        # Build initial slot layout & primary routing LUT
        self._f_rank_slots: list[list[int]] = self._build_initial_slots()
        if initial_expert_to_f_rank is not None and len(initial_expert_to_f_rank) == self.num_experts:
            self._expert_to_f_rank = [int(x) for x in initial_expert_to_f_rank]
        else:
            self._expert_to_f_rank = self._derive_primary_map(self._f_rank_slots)

        self._pending_plan: EPLBUpdatePlan | None = None
        self._last_plan: EPLBUpdatePlan | None = None

    def _build_initial_slots(self) -> list[list[int]]:
        total_slots = self.num_experts + self.num_redundant_experts
        base = total_slots // self.num_f_ranks
        rem = total_slots % self.num_f_ranks
        slots: list[list[int]] = []
        cursor = 0
        for r in range(self.num_f_ranks):
            cnt = base + (1 if r < rem else 0)
            rank_eids: list[int] = []
            for _ in range(cnt):
                if cursor < self.num_experts:
                    rank_eids.append(cursor)
                else:
                    # Redundant slot initially mirrors hot candidates 0, 1, ...
                    rank_eids.append((cursor - self.num_experts) % self.num_experts)
                cursor += 1
            slots.append(rank_eids)
        return slots

    def _derive_primary_map(self, f_rank_slots: Sequence[Sequence[int]]) -> list[int]:
        e2f = [-1] * self.num_experts
        for r, rank_slots in enumerate(f_rank_slots):
            for eid in rank_slots:
                if 0 <= eid < self.num_experts and e2f[eid] == -1:
                    e2f[eid] = r
        for eid in range(self.num_experts):
            if e2f[eid] < 0:
                e2f[eid] = eid % self.num_f_ranks
        return e2f

    @property
    def route_epoch(self) -> int:
        with self._lock:
            return self._route_epoch

    @property
    def step_count(self) -> int:
        with self._lock:
            return self._step_count

    @property
    def expert_to_f_rank(self) -> list[int]:
        with self._lock:
            return list(self._expert_to_f_rank)

    @property
    def f_rank_slots(self) -> list[list[int]]:
        with self._lock:
            return [list(s) for s in self._f_rank_slots]

    def get_local_global_to_slot(self, f_rank: int) -> dict[int, int]:
        """Return {global_expert_id: local_slot_idx} for f_rank."""
        with self._lock:
            slots = self._f_rank_slots[f_rank]
            mapping: dict[int, int] = {}
            for idx, eid in enumerate(slots):
                if eid >= 0 and eid not in mapping:
                    mapping[eid] = idx
            return mapping

    def record_step_hits(self, hits: Any) -> None:
        """
        Record expert hits for one Decode step.
        `hits` can be:
          - 1D per-expert hit counts [num_experts] (list, numpy array, or Tensor), OR
          - 2D topk_ids [B, top_k] (PyTorch Tensor or nested sequence)
        """
        step_counts = [0] * self.num_experts
        if HAS_TORCH and isinstance(hits, torch.Tensor):
            t = hits.detach()
            if t.ndim == 2 or (t.ndim == 1 and t.numel() != self.num_experts):
                flat = t.reshape(-1)
                valid = flat[(flat >= 0) & (flat < self.num_experts)].to(torch.int64)
                if valid.numel() > 0:
                    bc = torch.bincount(valid, minlength=self.num_experts).tolist()
                    step_counts = [int(x) for x in bc[: self.num_experts]]
            else:
                vals = t.reshape(-1).tolist()
                for i in range(min(self.num_experts, len(vals))):
                    step_counts[i] = max(0, int(vals[i]))
        elif isinstance(hits, Sequence) and hits and isinstance(hits[0], Sequence):
            for row in hits:
                for eid in row:
                    ei = int(eid)
                    if 0 <= ei < self.num_experts:
                        step_counts[ei] += 1
        else:
            vals = list(hits)
            if len(vals) == self.num_experts:
                step_counts = [max(0, int(x)) for x in vals]
            else:
                for eid in vals:
                    ei = int(eid)
                    if 0 <= ei < self.num_experts:
                        step_counts[ei] += 1

        with self._lock:
            if len(self._history) == self.window_steps:
                evicted = self._history.popleft()
                for i, v in enumerate(evicted):
                    self._total_counts[i] -= v
            self._history.append(step_counts)
            for i, v in enumerate(step_counts):
                self._total_counts[i] += v
            self._step_count += 1

    def compute_rank_loads(self, expert_to_f: Sequence[int] | None = None) -> list[int]:
        """Compute current sliding-window token load per F-rank."""
        with self._lock:
            e2f = list(expert_to_f) if expert_to_f is not None else self._expert_to_f_rank
            counts = list(self._total_counts)
        loads = [0] * self.num_f_ranks
        for eid, cnt in enumerate(counts):
            r = e2f[eid]
            if 0 <= r < self.num_f_ranks:
                loads[r] += cnt
        return loads

    @staticmethod
    def _skew_ratio(loads: Sequence[int]) -> float:
        total = sum(loads)
        if total <= 0 or not loads:
            return 1.0
        mean_l = total / len(loads)
        return max(loads) / max(1e-9, mean_l)

    def should_rebalance(self, *, now: float | None = None, force: bool = False) -> bool:
        with self._lock:
            if force:
                return sum(self._total_counts) > 0
            cur = time.monotonic() if now is None else now
            if (cur - self._last_rebalance_ts) < self.rebalance_interval_s:
                return False
            if sum(self._total_counts) <= 0:
                return False
            loads = [0] * self.num_f_ranks
            for eid, cnt in enumerate(self._total_counts):
                loads[self._expert_to_f_rank[eid]] += cnt
            return self._skew_ratio(loads) >= self.imbalance_threshold

    def plan_rebalance(self, *, force: bool = False) -> EPLBUpdatePlan | None:
        """
        Compute a hot-expert replication + route rebalance plan and stage it.
        Does NOT mutate active routing tables until commit_at_step_boundary() is called.
        """
        with self._lock:
            total = sum(self._total_counts)
            if total <= 0:
                return None
            counts = list(self._total_counts)
            cur_loads = [0] * self.num_f_ranks
            for eid, cnt in enumerate(counts):
                cur_loads[self._expert_to_f_rank[eid]] += cnt
            skew_before = self._skew_ratio(cur_loads)
            if not force and skew_before < self.imbalance_threshold:
                return None

            # Identify base slot capacity vs redundant slots per rank
            total_slots = self.num_experts + self.num_redundant_experts
            base = total_slots // self.num_f_ranks
            rem = total_slots % self.num_f_ranks

            # Keep base primary slots deterministic; assign redundant slots to hottest experts
            # and place them on the least-loaded F-ranks.
            new_slots: list[list[int]] = [[] for _ in range(self.num_f_ranks)]
            primary_owner = list(self._expert_to_f_rank)
            # First preserve primary ownership up to base non-redundant experts
            # Re-pack primary slots stably from current non-redundant prefix
            seen_primary: set[int] = set()
            for r in range(self.num_f_ranks):
                for eid in self._f_rank_slots[r]:
                    if eid not in seen_primary and len(seen_primary) < self.num_experts:
                        new_slots[r].append(eid)
                        primary_owner[eid] = r
                        seen_primary.add(eid)
            for eid in range(self.num_experts):
                if eid not in seen_primary:
                    r = eid % self.num_f_ranks
                    new_slots[r].append(eid)
                    primary_owner[eid] = r

            # Calculate how many total slots each F-rank holds
            target_len = [base + (1 if r < rem else 0) for r in range(self.num_f_ranks)]
            # Rank experts by descending hit count for replication into free redundant slots
            ranked_experts = sorted(range(self.num_experts), key=lambda e: counts[e], reverse=True)
            replicated_map: dict[int, list[int]] = {}
            hot_experts: list[int] = []

            rank_loads = [0] * self.num_f_ranks
            for eid, cnt in enumerate(counts):
                rank_loads[primary_owner[eid]] += cnt

            # Fill redundant slots on lowest-loaded F-ranks with replicas of hottest experts
            hot_cursor = 0
            while any(len(new_slots[r]) < target_len[r] for r in range(self.num_f_ranks)):
                # Pick rank with free slot and lowest load
                avail_ranks = [r for r in range(self.num_f_ranks) if len(new_slots[r]) < target_len[r]]
                dst_r = min(avail_ranks, key=lambda r: rank_loads[r])
                # Pick next hottest expert not already on dst_r
                chosen_eid = ranked_experts[hot_cursor % len(ranked_experts)]
                for offset in range(len(ranked_experts)):
                    cand = ranked_experts[(hot_cursor + offset) % len(ranked_experts)]
                    if cand not in new_slots[dst_r]:
                        chosen_eid = cand
                        hot_cursor = (hot_cursor + offset + 1) % len(ranked_experts)
                        break
                new_slots[dst_r].append(chosen_eid)
                hot_experts.append(chosen_eid)
                owners = replicated_map.setdefault(chosen_eid, [primary_owner[chosen_eid]])
                if dst_r not in owners:
                    owners.append(dst_r)

            # Re-route secondary/overflow experts on overloaded ranks or shift hot experts
            # that have replicas onto the less-loaded replica F-rank, and balance primary
            # routes across ranks when redundant slots allow swapping.
            new_e2f = list(primary_owner)
            for eid, owners in replicated_map.items():
                if len(owners) > 1:
                    best_r = min(owners, key=lambda r: rank_loads[r])
                    old_r = new_e2f[eid]
                    if best_r != old_r and rank_loads[old_r] > rank_loads[best_r] + counts[eid] * 0.25:
                        rank_loads[old_r] -= counts[eid]
                        rank_loads[best_r] += counts[eid]
                        new_e2f[eid] = best_r

            # Also allow greedy single-step swaps between overloaded rank and underloaded rank
            # when redundant slots aren't enough (or num_redundant_experts == 0 in test)
            if self.num_redundant_experts > 0:
                for _ in range(min(8, self.num_experts)):
                    hi_r = max(range(self.num_f_ranks), key=lambda r: rank_loads[r])
                    lo_r = min(range(self.num_f_ranks), key=lambda r: rank_loads[r])
                    if self._skew_ratio(rank_loads) < self.imbalance_threshold or hi_r == lo_r:
                        break
                    # Check if any replicated expert on hi_r can move to lo_r
                    moved = False
                    for eid in list(new_slots[hi_r]):
                        if eid in new_slots[lo_r] and new_e2f[eid] == hi_r:
                            rank_loads[hi_r] -= counts[eid]
                            rank_loads[lo_r] += counts[eid]
                            new_e2f[eid] = lo_r
                            moved = True
                            break
                    if not moved:
                        break

            skew_after = self._skew_ratio(rank_loads)
            next_epoch = self._route_epoch + 1
            plan = EPLBUpdatePlan(
                route_epoch=next_epoch,
                expert_to_f_rank=tuple(new_e2f),
                f_rank_slots=tuple(tuple(s) for s in new_slots),
                hot_experts=tuple(dict.fromkeys(hot_experts)),
                load_skew_before=skew_before,
                load_skew_after=skew_after,
                replicated_map={k: tuple(v) for k, v in replicated_map.items()},
            )
            self._pending_plan = plan
            self._last_rebalance_ts = time.monotonic()
            return plan

    def has_pending_update(self) -> bool:
        with self._lock:
            return self._pending_plan is not None

    def commit_at_step_boundary(
        self,
        gpu_expert_to_f_rank: Any | None = None,
        gpu_global_to_local_slot: Any | None = None,
        f_rank: int | None = None,
    ) -> EPLBUpdatePlan | None:
        """
        Atomically apply staged EPLB plan between Decode steps (zero CUDAGraph break).
        Updates pre-allocated GPU constant tensors in-place via .copy_().
        """
        with self._lock:
            plan = self._pending_plan
            if plan is None:
                return None
            self._pending_plan = None
            self._expert_to_f_rank = list(plan.expert_to_f_rank)
            self._f_rank_slots = [list(s) for s in plan.f_rank_slots]
            self._route_epoch = plan.route_epoch
            self._last_plan = plan

        if HAS_TORCH and gpu_expert_to_f_rank is not None:
            new_t = torch.tensor(
                plan.expert_to_f_rank,
                dtype=gpu_expert_to_f_rank.dtype,
                device=gpu_expert_to_f_rank.device,
            )
            gpu_expert_to_f_rank.copy_(new_t)

        if HAS_TORCH and gpu_global_to_local_slot is not None and f_rank is not None:
            lut = [-1] * self.num_experts
            for slot_idx, eid in enumerate(plan.f_rank_slots[f_rank]):
                if 0 <= eid < self.num_experts and lut[eid] == -1:
                    lut[eid] = slot_idx
            lut_t = torch.tensor(
                lut,
                dtype=gpu_global_to_local_slot.dtype,
                device=gpu_global_to_local_slot.device,
            )
            gpu_global_to_local_slot.copy_(lut_t)

        return plan

    def apply_remote_epoch_update(
        self,
        route_epoch: int,
        expert_to_f_rank: Sequence[int],
        *,
        gpu_expert_to_f_rank: Any | None = None,
    ) -> bool:
        """
        Called by F-ranks or non-master A-ranks when receiving a newer route_epoch
        over Lookahead t+1 control payload. Returns True if applied.
        """
        if len(expert_to_f_rank) != self.num_experts:
            raise ValueError(
                f"Expected expert_to_f_rank len={self.num_experts}, got {len(expert_to_f_rank)}"
            )
        with self._lock:
            if route_epoch <= self._route_epoch:
                return False
            self._route_epoch = int(route_epoch)
            self._expert_to_f_rank = [int(x) for x in expert_to_f_rank]
        if HAS_TORCH and gpu_expert_to_f_rank is not None:
            gpu_expert_to_f_rank.copy_(
                torch.tensor(
                    self._expert_to_f_rank,
                    dtype=gpu_expert_to_f_rank.dtype,
                    device=gpu_expert_to_f_rank.device,
                )
            )
        return True


# ---------------------------------------------------------------------------
# M3 #3: A-Side KV Receive Stream Isolation (P -> D-A dfkv/Mooncake Protection)
# ---------------------------------------------------------------------------
@dataclass
class PendingKVTransfer:
    request_id: str
    num_tokens: int
    layer_range: tuple[int, int]
    kv_bytes: int
    enqueued_at: float
    ready: bool = False


class AKVReceiveStreamIsolator:
    """
    Isolates P -> D-A KV Cache transfers (dfkv / Mooncake RDMA) onto a dedicated
    low-priority GPU stream & separate IB Traffic Class / QP queue so a 2ms KV
    push jitter on 1 of 16/32 A GPUs never stalls the synchronous AFD Decode step.
    """

    def __init__(
        self,
        *,
        device: Any = None,
        ib_traffic_class: int = 2,
        stream_priority: int = 1,
    ) -> None:
        self.device = device
        self.ib_traffic_class = int(ib_traffic_class)
        self.stream_priority = int(stream_priority)
        self._lock = threading.Lock()
        self._staged: list[PendingKVTransfer] = []
        self._active_kv_tokens: int = 0
        self._commits: int = 0
        self._kv_stream: Any = None
        if HAS_TORCH and device is not None:
            dev_obj = torch.device(device) if not isinstance(device, torch.device) else device
            if dev_obj.type == "cuda" and torch.cuda.is_available():
                self._kv_stream = torch.cuda.Stream(device=dev_obj, priority=self.stream_priority)

    @property
    def kv_stream(self) -> Any:
        return self._kv_stream

    @property
    def active_kv_tokens(self) -> int:
        with self._lock:
            return self._active_kv_tokens

    def assert_stream_isolated(self, compute_stream: Any, afd_sync_stream: Any) -> bool:
        """Verify KV receive stream is distinct from compute & AFD sync streams."""
        if self._kv_stream is None:
            return True
        if self._kv_stream == compute_stream or self._kv_stream == afd_sync_stream:
            raise RuntimeError(
                "KV receive stream must be isolated from Decode compute and AFD sync streams"
            )
        return True

    def stage_async_kv_push(
        self,
        request_id: str,
        num_tokens: int,
        layer_range: tuple[int, int],
        kv_bytes: int,
    ) -> PendingKVTransfer:
        """Stage incoming layer-wise KV push without blocking active Decode step."""
        item = PendingKVTransfer(
            request_id=request_id,
            num_tokens=int(num_tokens),
            layer_range=layer_range,
            kv_bytes=int(kv_bytes),
            enqueued_at=time.monotonic(),
            ready=False,
        )
        with self._lock:
            self._staged.append(item)
        return item

    def mark_transfer_ready(self, request_id: str) -> bool:
        with self._lock:
            for item in self._staged:
                if item.request_id == request_id:
                    item.ready = True
                    return True
        return False

    def commit_ready_at_step_boundary(self) -> list[PendingKVTransfer]:
        """Atomically admit completed P->D-A KV transfers into active Decode batch."""
        committed: list[PendingKVTransfer] = []
        remaining: list[PendingKVTransfer] = []
        with self._lock:
            for item in self._staged:
                if item.ready:
                    committed.append(item)
                    self._active_kv_tokens += item.num_tokens
                else:
                    remaining.append(item)
            self._staged = remaining
            if committed:
                self._commits += 1
        return committed

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "ib_traffic_class": self.ib_traffic_class,
                "stream_priority": self.stream_priority,
                "has_dedicated_gpu_stream": self._kv_stream is not None,
                "staged_pending": len(self._staged),
                "active_kv_tokens": self._active_kv_tokens,
                "step_boundary_commits": self._commits,
            }


__all__ = [
    "AKVReceiveStreamIsolator",
    "EPLBUpdatePlan",
    "EPLBSyncManager",
    "PendingKVTransfer",
]
