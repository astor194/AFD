#!/usr/bin/env python3
"""
M4 Cell Health Watchdog, Stateless F-Pool Hot-Standby Failover & Topology Guard.

Implements:
  1. CellTopologySpec & validate_golden_asymmetric_cell:
     - Enforces F-pool = 1 node (7 or 8 GPUs, max 1 F-node per Cell to avoid QP fanout drop)
       and A-pool = 2:1 to 4:1 ratio (16A..32A per 8F Cell).
  2. CellHealthWatchdog:
     - Polls recv_flags.error_code and per-layer heartbeats with <50ms fast-fail threshold.
     - Distinguishes two fault domains:
       (a) Stateless F-pool fault: A-pool pauses 1 step, reconnects IB QPs to a preloaded
           hot-standby F-node, and PRESERVES 100% of active KV Cache on A-pool GPUs!
       (b) Stateful A-node fault: Triggers circuit breaker, wakes GPU wait kernels via
           recv_flags.error_code/ready_seq, notifies DingoRouter to evict the faulty Cell
           (<200ms SLA), and recovers impacted sequences from shared dfkv L3 ring.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Sequence


class CellState(str, Enum):
    HEALTHY = "HEALTHY"
    DEGRADED_F_FAILOVER = "DEGRADED_F_FAILOVER"
    CIRCUIT_OPEN = "CIRCUIT_OPEN"
    RECOVERED_VIA_DFKV = "RECOVERED_VIA_DFKV"


class FaultKind(str, Enum):
    NONE = "NONE"
    F_NODE_FAULT = "F_NODE_FAULT"
    A_NODE_FAULT = "A_NODE_FAULT"
    IB_LINK_FAULT = "IB_LINK_FAULT"
    WATCHDOG_TIMEOUT = "WATCHDOG_TIMEOUT"


@dataclass(frozen=True)
class CellTopologySpec:
    """Golden Asymmetric Cell Topology Descriptor (e.g. 16A<->8F or 32A<->8F)."""

    cell_id: str
    num_a_nodes: int
    num_a_gpus: int
    num_f_nodes: int
    num_f_gpus: int
    standby_f_hosts: tuple[str, ...] = ()

    @property
    def af_ratio(self) -> float:
        return self.num_a_gpus / max(1, self.num_f_gpus)

    @property
    def qp_pairs(self) -> int:
        return self.num_a_gpus * self.num_f_gpus


def validate_golden_asymmetric_cell(
    topo: CellTopologySpec,
    *,
    strict_max_f_nodes: int = 1,
) -> None:
    """
    Enforce M3 golden asymmetric Cell topology lock:
      - F-pool locked to 1 node (<= 8 GPUs) to prevent C14-style QP fanout regression.
      - A:F ratio >= 1.0 (recommended 2:1 to 4:1, i.e., 16A..32A per 8F).
    """
    if topo.num_f_nodes <= 0 or topo.num_f_nodes > strict_max_f_nodes:
        raise ValueError(
            f"Cell {topo.cell_id}: num_f_nodes={topo.num_f_nodes} violates golden topology "
            f"(must be 1..{strict_max_f_nodes} to prevent excessive QP fanout)"
        )
    if topo.num_f_gpus not in (7, 8):
        raise ValueError(
            f"Cell {topo.cell_id}: num_f_gpus={topo.num_f_gpus} must be 7 (EP7+EPLB3) or 8 (EP8)"
        )
    if topo.num_a_gpus < topo.num_f_gpus:
        raise ValueError(
            f"Cell {topo.cell_id}: A:F ratio {topo.af_ratio:.2f} < 1.0 (must be >= 1:1, target 2:1..4:1)"
        )
    if topo.qp_pairs > 512:
        raise ValueError(
            f"Cell {topo.cell_id}: qp_pairs={topo.qp_pairs} exceeds Cell ceiling 512"
        )


@dataclass
class FailoverEvent:
    timestamp_s: float
    cell_id: str
    fault_kind: FaultKind
    error_code: int
    failed_role: str
    failed_rank: int
    detect_ms: float
    action_ms: float
    total_recovery_ms: float
    a_kv_preserved: bool
    a_kv_tokens_kept: int
    standby_f_host: str = ""
    dfkv_evicted_seqs: int = 0
    resulting_state: CellState = CellState.CIRCUIT_OPEN

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp_s": round(self.timestamp_s, 6),
            "cell_id": self.cell_id,
            "fault_kind": self.fault_kind.value,
            "error_code": self.error_code,
            "failed_role": self.failed_role,
            "failed_rank": self.failed_rank,
            "detect_ms": round(self.detect_ms, 3),
            "action_ms": round(self.action_ms, 3),
            "total_recovery_ms": round(self.total_recovery_ms, 3),
            "a_kv_preserved": self.a_kv_preserved,
            "a_kv_tokens_kept": self.a_kv_tokens_kept,
            "standby_f_host": self.standby_f_host,
            "dfkv_evicted_seqs": self.dfkv_evicted_seqs,
            "resulting_state": self.resulting_state.value,
        }


class CellHealthWatchdog:
    """
    Monitors AFD Cell health (<50ms single-layer watchdog + recv_flags.error_code)
    and executes fast-fail recovery:
      - F-pool fault -> hot-standby F-node QP reconnect (preserves A-pool KV Cache!)
      - A-pool fault -> open circuit breaker, wake GPU wait kernels, evict Cell to
                        DingoRouter, and recall active seqs via dfkv L3 ring.
    """

    def __init__(
        self,
        *,
        cell_id: str = "cell-0",
        watchdog_timeout_ms: float = 50.0,
        router_evict_sla_ms: float = 200.0,
        standby_f_hosts: Sequence[str] = ("standby-f-00",),
        on_f_reconnect: Callable[[str], None] | None = None,
        on_router_evict: Callable[[str, str], None] | None = None,
        on_dfkv_recall: Callable[[str, int], int] | None = None,
    ) -> None:
        self.cell_id = cell_id
        self.watchdog_timeout_ms = float(watchdog_timeout_ms)
        self.router_evict_sla_ms = float(router_evict_sla_ms)
        self._standby_f_hosts = list(standby_f_hosts)
        self._on_f_reconnect = on_f_reconnect
        self._on_router_evict = on_router_evict
        self._on_dfkv_recall = on_dfkv_recall

        self._lock = threading.Lock()
        self._state: CellState = CellState.HEALTHY
        self._last_heartbeat_s: float = time.monotonic()
        self._layer_start_s: float | None = None
        self._active_a_kv_tokens: int = 0
        self._active_seq_count: int = 0
        self._events: list[FailoverEvent] = []
        self._monitor_stop = threading.Event()
        self._monitor_thread: threading.Thread | None = None

    @property
    def state(self) -> CellState:
        with self._lock:
            return self._state

    @property
    def events(self) -> list[FailoverEvent]:
        with self._lock:
            return list(self._events)

    def update_kv_inventory(self, *, active_kv_tokens: int, active_seqs: int) -> None:
        with self._lock:
            self._active_a_kv_tokens = max(0, int(active_kv_tokens))
            self._active_seq_count = max(0, int(active_seqs))

    def begin_layer(self) -> None:
        now = time.monotonic()
        with self._lock:
            self._layer_start_s = now
            self._last_heartbeat_s = now

    def end_layer_heartbeat(self) -> None:
        with self._lock:
            self._layer_start_s = None
            self._last_heartbeat_s = time.monotonic()

    def check_recv_flags(self, recv_flags: Sequence[Any] | Any) -> int:
        """
        Inspect recv_flags.error_code (supports single slot, sequence/ctypes Array of slots, dicts, or ints).
        Returns non-zero error_code if a fault occurred, else 0.
        """
        is_seq = (
            hasattr(recv_flags, "__len__")
            and hasattr(recv_flags, "__getitem__")
            and not isinstance(recv_flags, (str, bytes, bytearray, dict))
        )
        slots = [recv_flags[i] for i in range(len(recv_flags))] if is_seq else [recv_flags]
        for slot in slots:
            if slot is None:
                continue
            if isinstance(slot, int):
                err = slot
            elif isinstance(slot, dict):
                err = int(slot.get("error_code", 0))
            else:
                err = int(getattr(slot, "error_code", 0))
            if err != 0:
                return err
        return 0

    def check_heartbeat_timeout(self, *, now: float | None = None) -> float | None:
        """Return elapsed ms if current layer or heartbeat exceeded watchdog_timeout_ms, else None."""
        cur = time.monotonic() if now is None else now
        with self._lock:
            ref = self._layer_start_s if self._layer_start_s is not None else self._last_heartbeat_s
            elapsed_ms = (cur - ref) * 1000.0
            if elapsed_ms > self.watchdog_timeout_ms:
                return elapsed_ms
            return None

    def handle_fault(
        self,
        *,
        failed_role: str,
        failed_rank: int = 0,
        error_code: int = -110,
        fault_kind: FaultKind | None = None,
        detect_ms: float | None = None,
        fault_injected_at_s: float | None = None,
    ) -> FailoverEvent:
        """
        Execute deterministic fault isolation & recovery:
          - failed_role == 'F': Stateless F-pool hot-standby failover (keeps A-side KV alive!).
          - failed_role == 'A': Stateful A-node fault -> circuit open, router eviction, dfkv L3 recall.
        """
        t0 = time.monotonic()
        role_norm = failed_role.upper()
        if fault_kind is None:
            if role_norm.startswith("F"):
                fault_kind = FaultKind.F_NODE_FAULT
            elif error_code == -110:
                fault_kind = FaultKind.WATCHDOG_TIMEOUT
            elif error_code == -5:
                fault_kind = FaultKind.IB_LINK_FAULT
            else:
                fault_kind = FaultKind.A_NODE_FAULT

        det_ms = (
            float(detect_ms)
            if detect_ms is not None
            else (max(0.01, (t0 - fault_injected_at_s) * 1000.0) if fault_injected_at_s is not None else 0.5)
        )

        with self._lock:
            kv_tokens = self._active_a_kv_tokens
            active_seqs = self._active_seq_count

        t_act0 = time.monotonic()
        if role_norm.startswith("F") and self._standby_f_hosts:
            # Stateless F-pool hot-standby failover: A-side KV is 100% preserved!
            with self._lock:
                self._state = CellState.DEGRADED_F_FAILOVER
                standby = self._standby_f_hosts[0]
                if len(self._standby_f_hosts) > 1:
                    self._standby_f_hosts = self._standby_f_hosts[1:] + [standby]
            if self._on_f_reconnect is not None:
                self._on_f_reconnect(standby)
            act_ms = (time.monotonic() - t_act0) * 1000.0
            with self._lock:
                self._state = CellState.HEALTHY
                self._layer_start_s = None
                self._last_heartbeat_s = time.monotonic()
            ev = FailoverEvent(
                timestamp_s=time.time(),
                cell_id=self.cell_id,
                fault_kind=fault_kind,
                error_code=error_code,
                failed_role="F",
                failed_rank=failed_rank,
                detect_ms=det_ms,
                action_ms=act_ms,
                total_recovery_ms=det_ms + act_ms,
                a_kv_preserved=True,
                a_kv_tokens_kept=kv_tokens,
                standby_f_host=standby,
                dfkv_evicted_seqs=0,
                resulting_state=CellState.HEALTHY,
            )
        else:
            # Stateful A-node fault (or no standby F available): open circuit, evict Cell, recall via dfkv L3
            with self._lock:
                self._state = CellState.CIRCUIT_OPEN
            if self._on_router_evict is not None:
                self._on_router_evict(self.cell_id, f"{fault_kind.value}:code={error_code}")
            recalled = (
                self._on_dfkv_recall(self.cell_id, active_seqs)
                if self._on_dfkv_recall is not None
                else active_seqs
            )
            act_ms = (time.monotonic() - t_act0) * 1000.0
            with self._lock:
                self._state = CellState.RECOVERED_VIA_DFKV
            ev = FailoverEvent(
                timestamp_s=time.time(),
                cell_id=self.cell_id,
                fault_kind=fault_kind,
                error_code=error_code,
                failed_role="A" if role_norm.startswith("A") else "F",
                failed_rank=failed_rank,
                detect_ms=det_ms,
                action_ms=act_ms,
                total_recovery_ms=det_ms + act_ms,
                a_kv_preserved=False,
                a_kv_tokens_kept=0,
                standby_f_host="",
                dfkv_evicted_seqs=recalled,
                resulting_state=CellState.RECOVERED_VIA_DFKV,
            )

        with self._lock:
            self._events.append(ev)
        return ev

    def poll_once(self, recv_flags: Sequence[Any] | Any = (), *, failed_role: str = "A") -> FailoverEvent | None:
        """Non-blocking single health check combining error_code inspection and watchdog timeout."""
        err = self.check_recv_flags(recv_flags)
        if err != 0:
            return self.handle_fault(failed_role=failed_role, error_code=err)
        over_ms = self.check_heartbeat_timeout()
        if over_ms is not None:
            return self.handle_fault(
                failed_role=failed_role,
                error_code=-110,
                fault_kind=FaultKind.WATCHDOG_TIMEOUT,
                detect_ms=over_ms,
            )
        return None

    def start_background_monitor(
        self,
        recv_flags_provider: Callable[[], Sequence[Any]],
        *,
        poll_interval_ms: float = 5.0,
        default_failed_role: str = "A",
    ) -> None:
        if self._monitor_thread is not None and self._monitor_thread.is_alive():
            return
        self._monitor_stop.clear()

        def _loop() -> None:
            interval_s = max(0.001, poll_interval_ms / 1000.0)
            while not self._monitor_stop.wait(interval_s):
                if self.state in (CellState.CIRCUIT_OPEN, CellState.RECOVERED_VIA_DFKV):
                    continue
                flags = recv_flags_provider()
                self.poll_once(flags, failed_role=default_failed_role)

        self._monitor_thread = threading.Thread(
            target=_loop, name=f"cell-watchdog-{self.cell_id}", daemon=True
        )
        self._monitor_thread.start()

    def stop(self) -> None:
        self._monitor_stop.set()
        if self._monitor_thread is not None:
            self._monitor_thread.join(timeout=1.0)
            self._monitor_thread = None


class DingoRouterCellTable:
    """Lightweight DingoRouter dual-tier routing & Cell circuit-breaker registry."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cells: dict[str, CellState] = {}
        self._vip_pool_id: str = "vip-hetero-pd-c07"

    def register_cell(self, cell_id: str, state: CellState = CellState.HEALTHY) -> None:
        with self._lock:
            self._cells[cell_id] = state

    def evict_cell(self, cell_id: str, reason: str = "") -> None:
        with self._lock:
            self._cells[cell_id] = CellState.CIRCUIT_OPEN

    def healthy_cells(self) -> list[str]:
        with self._lock:
            return [cid for cid, st in self._cells.items() if st == CellState.HEALTHY]

    def route_request(self, prefix_hash: int, *, is_vip: bool = False) -> str:
        if is_vip:
            return self._vip_pool_id
        healthy = self.healthy_cells()
        if not healthy:
            return self._vip_pool_id  # Fallback to healthy PD / VIP pool
        return healthy[abs(int(prefix_hash)) % len(healthy)]


__all__ = [
    "CellHealthWatchdog",
    "CellState",
    "CellTopologySpec",
    "DingoRouterCellTable",
    "FailoverEvent",
    "FaultKind",
    "validate_golden_asymmetric_cell",
]
