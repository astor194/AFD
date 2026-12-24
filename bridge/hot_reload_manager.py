#!/usr/bin/env python3
"""RSInfer-Inspired Rungs 0-3 Hot-Reload Transaction Manager for AFD.

Separates long-lived, expensive **State Units** (resident model weights, KV cache
allocations, InfiniBand/RDMA QP & MR handles) from swappable **Logic Units**
(hot tuning parameters, C++ proxy policies, Triton/Python kernel modules, and
targeted local execution graph buckets).

Key properties:
  1. State Units are pinned for the lifetime of the serving process and are NEVER
     freed, re-allocated, or re-registered during any Rung 0-3 hot reload.
  2. Minimal Rung Derivation (`derive_minimal_rung`) inspects the set of changed
     keys against an explicit dependency contract and selects the lowest reload
     rung needed to apply the patch safely.
  3. Multi-Rank Epoch-Aligned Two-Phase Commit:
       prepare -> drain -> apply -> verify -> commit
     If ANY rank fails during prepare, drain, apply, or post-reload smoke verify,
     ALL ranks are atomically rolled back to their exact previous epoch snapshot
     with zero residual state.
  4. Fine-grained timing telemetry (`reload_ms`, `epoch`, `rung`, `reverted`,
     `reason`, and per-phase durations) enables benchmarking sub-5s live reloads
     versus multi-minute cold restarts.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import inspect
import sys
import threading
import time
import types
import uuid
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence, runtime_checkable


# ---------------------------------------------------------------------------
# Reload Rungs & Dependency Contract
# ---------------------------------------------------------------------------


class ReloadRung(IntEnum):
    """Escalating reload scopes ordered by disruption cost (0 = zero-pause)."""

    RUNG_0_PARAM = 0
    RUNG_1_PROXY_POLICY = 1
    RUNG_2_KERNEL_MODULE = 2
    RUNG_3_LOCAL_GRAPH_RECAPTURE = 3


class TransactionState(str, Enum):
    """Lifecycle states of a multi-rank hot-reload transaction."""

    INIT = "INIT"
    PREPARED = "PREPARED"
    DRAINED = "DRAINED"
    APPLIED = "APPLIED"
    VERIFIED = "VERIFIED"
    COMMITTED = "COMMITTED"
    ROLLED_BACK = "ROLLED_BACK"


# Dependency contract mapping mutable logic keys -> minimal safe ReloadRung.
RUNG_0_PARAM_KEYS: frozenset[str] = frozenset(
    {
        "direct_kway_max_u",
        "direct_kway_moe",
        "ep_skew_factor",
        "ep_tight_m_cap",
        "coalesce_window_us",
        "coalesce_acquire_window_us",
        "adaptive_mtp_thresholds",
        "active_group_ttl_ms",
        "stripe_threshold",
        "watchdog_timeout_ms",
    }
)

RUNG_1_PROXY_POLICY_KEYS: frozenset[str] = frozenset(
    {
        "async_ev_mask",
        "wd_interval",
        "spin_mode",
        "cpu_core_id",
        "fast_poll",
        "dispatch_hold",
    }
)

RUNG_2_KERNEL_MODULE_KEYS: frozenset[str] = frozenset(
    {
        "kernel_module",
        "kernel_module_name",
        "kernel_modules",
        "triton_kernel_module",
        "epilogue_kernel_module",
        "pack_unpack_kernel_module",
        "fused_unpack_nvfp4",
        "pack_combine_v2",
    }
)

RUNG_3_GRAPH_RECAPTURE_KEYS: frozenset[str] = frozenset(
    {
        "graph_buckets",
        "capture_sizes",
        "graph_mode",
        "wire_dtype",
        "max_padded_rows",
        "enable_layer_coalescing",
        "enable_supergroup_pingpong",
        "enable_lookahead_t1",
    }
)

# Protected state-unit identifiers that must NEVER be mutated or freed by hot reload.
PROTECTED_STATE_UNIT_KEYS: frozenset[str] = frozenset(
    {
        "resident_weights",
        "model_weights",
        "kv_cache",
        "kv_cache_blocks",
        "ib_qp_handles",
        "ib_mr_handles",
        "rdma_mr_handles",
        "rdma_qp_handles",
    }
)

_KEY_TO_RUNG: dict[str, ReloadRung] = {}
for _k in RUNG_0_PARAM_KEYS:
    _KEY_TO_RUNG[_k] = ReloadRung.RUNG_0_PARAM
for _k in RUNG_1_PROXY_POLICY_KEYS:
    _KEY_TO_RUNG[_k] = ReloadRung.RUNG_1_PROXY_POLICY
for _k in RUNG_2_KERNEL_MODULE_KEYS:
    _KEY_TO_RUNG[_k] = ReloadRung.RUNG_2_KERNEL_MODULE
for _k in RUNG_3_GRAPH_RECAPTURE_KEYS:
    _KEY_TO_RUNG[_k] = ReloadRung.RUNG_3_LOCAL_GRAPH_RECAPTURE


def derive_minimal_rung(changed_keys: Iterable[str]) -> ReloadRung:
    """Derive the minimal ReloadRung required to safely apply `changed_keys`.

    Follows RSInfer's dependency contract:
      - Empty change set -> `RUNG_0_PARAM`
      - Any attempt to touch a protected State Unit key -> raises `ValueError`
      - Known keys map to their exact contract rung; the maximum across all
        changed keys is returned.
      - Unknown keys conservatively escalate to `RUNG_3_LOCAL_GRAPH_RECAPTURE`
        unless prefixed with a known namespace (`param.`, `proxy.`, `kernel.`,
        `graph.`).
    """
    keys = {str(k).strip() for k in changed_keys if str(k).strip()}
    if not keys:
        return ReloadRung.RUNG_0_PARAM

    protected_hits = sorted(keys.intersection(PROTECTED_STATE_UNIT_KEYS))
    if protected_hits:
        raise ValueError(
            f"Protected State Units cannot be modified via hot reload: {protected_hits}"
        )

    max_rung = ReloadRung.RUNG_0_PARAM
    for key in keys:
        if key in _KEY_TO_RUNG:
            rung = _KEY_TO_RUNG[key]
        elif key.startswith("param."):
            rung = ReloadRung.RUNG_0_PARAM
        elif key.startswith("proxy."):
            rung = ReloadRung.RUNG_1_PROXY_POLICY
        elif key.startswith("kernel."):
            rung = ReloadRung.RUNG_2_KERNEL_MODULE
        elif key.startswith("graph."):
            rung = ReloadRung.RUNG_3_LOCAL_GRAPH_RECAPTURE
        else:
            rung = ReloadRung.RUNG_3_LOCAL_GRAPH_RECAPTURE
        if rung > max_rung:
            max_rung = rung
    return max_rung


def compute_file_sha256(path: str | Path) -> str:
    """Compute hex SHA-256 digest of a file on disk."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_module_sha256(module: types.ModuleType) -> str:
    """Compute SHA-256 of a Python module's backing source file."""
    src_path = inspect.getsourcefile(module) or getattr(module, "__file__", None)
    if not src_path:
        raise ValueError(f"Module {module.__name__!r} has no backing source file for SHA-256 verification")
    p = Path(src_path)
    if p.suffix == ".pyc":
        py_candidate = p.with_suffix(".py")
        if py_candidate.exists():
            p = py_candidate
    if not p.exists():
        raise FileNotFoundError(f"Backing file for module {module.__name__!r} does not exist: {p}")
    return compute_file_sha256(p)


# ---------------------------------------------------------------------------
# State Units (Immutable Across Reloads) vs Logic Units (Hot-Swappable)
# ---------------------------------------------------------------------------


class StateUnitKind(str, Enum):
    """Categories of resident process state preserved across all reload rungs."""

    RESIDENT_WEIGHTS = "resident_weights"
    KV_CACHE = "kv_cache"
    IB_QP_HANDLES = "ib_qp_handles"
    IB_MR_HANDLES = "ib_mr_handles"


@dataclass(frozen=True)
class StateUnitHandle:
    """Immutable descriptor of a resident State Unit (never freed on hot reload)."""

    name: str
    kind: StateUnitKind
    resource_id: int
    nbytes: int = 0
    metadata: tuple[tuple[str, Any], ...] = ()

    @classmethod
    def from_object(
        cls,
        name: str,
        kind: StateUnitKind,
        obj: Any,
        *,
        nbytes: int = 0,
        metadata: Mapping[str, Any] | None = None,
    ) -> "StateUnitHandle":
        meta_items = tuple(sorted((str(k), v) for k, v in (metadata or {}).items()))
        return cls(
            name=name,
            kind=kind,
            resource_id=id(obj),
            nbytes=int(nbytes),
            metadata=meta_items,
        )


@dataclass
class StateUnitRegistry:
    """Tracks pinned State Units on a rank and verifies zero-mutation invariants."""

    _units: dict[str, StateUnitHandle] = field(default_factory=dict)

    def register(self, handle: StateUnitHandle) -> None:
        if handle.name in self._units and self._units[handle.name] != handle:
            raise RuntimeError(
                f"StateUnit {handle.name!r} is already pinned with a different resource handle"
            )
        self._units[handle.name] = handle

    def fingerprint(self) -> dict[str, tuple[str, int, int]]:
        return {
            name: (u.kind.value, u.resource_id, u.nbytes)
            for name, u in sorted(self._units.items())
        }

    def verify_preserved(self, expected_fp: Mapping[str, tuple[str, int, int]]) -> bool:
        return self.fingerprint() == dict(expected_fp)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._units.keys()))


@dataclass(frozen=True)
class ProxyPolicy:
    """Rung 1 atomic C++ RDMA/doorbell proxy policy parameters."""

    async_ev_mask: int = 63
    wd_interval: int = 256
    spin_mode: str = "adaptive"
    cpu_core_id: int = -1

    def __post_init__(self) -> None:
        if self.async_ev_mask < 0 or (self.async_ev_mask & (self.async_ev_mask + 1)) != 0:
            raise ValueError(
                f"async_ev_mask must be a non-negative (2^k - 1) bitmask, got {self.async_ev_mask}"
            )
        if self.wd_interval <= 0:
            raise ValueError(f"wd_interval must be > 0, got {self.wd_interval}")
        if self.spin_mode not in ("busy", "adaptive", "yield", "hybrid"):
            raise ValueError(
                f"spin_mode must be one of ('busy', 'adaptive', 'yield', 'hybrid'), got {self.spin_mode!r}"
            )
        if self.cpu_core_id < -1:
            raise ValueError(f"cpu_core_id must be >= -1, got {self.cpu_core_id}")

    def with_updates(self, updates: Mapping[str, Any]) -> "ProxyPolicy":
        return ProxyPolicy(
            async_ev_mask=int(updates.get("async_ev_mask", self.async_ev_mask)),
            wd_interval=int(updates.get("wd_interval", self.wd_interval)),
            spin_mode=str(updates.get("spin_mode", self.spin_mode)),
            cpu_core_id=int(updates.get("cpu_core_id", self.cpu_core_id)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "async_ev_mask": self.async_ev_mask,
            "wd_interval": self.wd_interval,
            "spin_mode": self.spin_mode,
            "cpu_core_id": self.cpu_core_id,
        }


@dataclass(frozen=True)
class KernelModuleSpec:
    """Rung 2 kernel module reload target with optional SHA-256 verification."""

    module_name: str
    expected_sha256: str | None = None
    prewarm_fn_name: str | None = None


@dataclass(frozen=True)
class GraphBucketHandle:
    """Rung 3 captured execution graph handle for a specific batch/token bucket."""

    bucket_key: str
    version: int
    signature: str
    captured_at_monotonic: float = 0.0


@dataclass
class LogicUnitState:
    """Mutable Logic Units owned by a rank (snapshotted & restored atomically)."""

    params: dict[str, Any] = field(default_factory=dict)
    proxy_policy: ProxyPolicy = field(default_factory=ProxyPolicy)
    kernel_modules: dict[str, types.ModuleType] = field(default_factory=dict)
    kernel_sha256: dict[str, str] = field(default_factory=dict)
    graph_buckets: dict[str, GraphBucketHandle] = field(default_factory=dict)


@dataclass
class RankSnapshot:
    """Point-in-time snapshot of a rank's Logic Units and State Unit fingerprint."""

    rank_id: int
    epoch: int
    params: dict[str, Any]
    proxy_policy: ProxyPolicy
    kernel_module_dicts: dict[str, tuple[types.ModuleType, dict[str, Any], str]]
    graph_buckets: dict[str, GraphBucketHandle]
    state_unit_fp: dict[str, tuple[str, int, int]]


# ---------------------------------------------------------------------------
# Patch & Telemetry Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HotReloadPatch:
    """Declarative patch describing Logic Unit updates across Rungs 0-3."""

    params: Mapping[str, Any] = field(default_factory=dict)
    proxy_policy: Mapping[str, Any] = field(default_factory=dict)
    kernel_modules: tuple[KernelModuleSpec, ...] = ()
    graph_buckets: tuple[str, ...] = ()
    graph_config: Mapping[str, Any] = field(default_factory=dict)
    reason: str = ""

    def changed_keys(self) -> set[str]:
        keys: set[str] = set()
        keys.update(str(k) for k in self.params.keys())
        keys.update(str(k) for k in self.proxy_policy.keys())
        if self.kernel_modules:
            keys.add("kernel_modules")
        if self.graph_buckets:
            keys.add("graph_buckets")
        keys.update(str(k) for k in self.graph_config.keys())
        return keys

    def minimal_rung(self) -> ReloadRung:
        return derive_minimal_rung(self.changed_keys())


@dataclass(frozen=True)
class ReloadTelemetry:
    """Structured telemetry emitted for every hot-reload transaction."""

    tx_id: str
    epoch: int
    previous_epoch: int
    rung: ReloadRung
    committed: bool
    reverted: bool
    reason: str
    reload_ms: float
    phase_ms: Mapping[str, float]
    changed_keys: tuple[str, ...]
    failed_rank: int | None = None
    state_units_preserved: bool = True


# ---------------------------------------------------------------------------
# Rank Participant Protocol & Reference Implementation
# ---------------------------------------------------------------------------


@runtime_checkable
class ReloadRankParticipant(Protocol):
    """Interface implemented by each rank participating in 2PC hot reload."""

    rank_id: int
    epoch: int
    state_units: StateUnitRegistry
    logic_units: LogicUnitState

    def prepare_reload(self, tx: "HotReloadTransaction") -> RankSnapshot: ...

    def drain_step_boundary(self, tx: "HotReloadTransaction") -> None: ...

    def apply_reload(self, tx: "HotReloadTransaction") -> None: ...

    def verify_reload(self, tx: "HotReloadTransaction") -> bool: ...

    def commit_reload(self, tx: "HotReloadTransaction", new_epoch: int) -> None: ...

    def rollback_reload(self, tx: "HotReloadTransaction", snapshot: RankSnapshot) -> None: ...


class LocalRankParticipant:
    """In-process rank participant with full Rungs 0-3 semantics and callbacks.

    Suitable for both local unit/fault-injection testing and embedding inside
    `XMeshAFDControlPlaneV2` worker ranks via lightweight hooks:
      - `on_proxy_policy_update(policy: ProxyPolicy) -> None`
      - `on_kernel_prewarm(module_name: str, module: ModuleType) -> None`
      - `on_graph_recapture(bucket_key: str, graph_cfg: Mapping[str, Any], logic: LogicUnitState) -> GraphBucketHandle`
      - `on_smoke_verify(rank: LocalRankParticipant, tx: HotReloadTransaction) -> bool`
    """

    def __init__(
        self,
        rank_id: int,
        *,
        initial_epoch: int = 0,
        initial_params: Mapping[str, Any] | None = None,
        initial_proxy_policy: ProxyPolicy | None = None,
        initial_graph_buckets: Mapping[str, GraphBucketHandle] | None = None,
        state_units: StateUnitRegistry | None = None,
        on_proxy_policy_update: Callable[[ProxyPolicy], None] | None = None,
        on_kernel_prewarm: Callable[[str, types.ModuleType], None] | None = None,
        on_graph_recapture: Callable[[str, Mapping[str, Any], LogicUnitState], GraphBucketHandle] | None = None,
        on_smoke_verify: Callable[["LocalRankParticipant", "HotReloadTransaction"], bool] | None = None,
        on_drain_boundary: Callable[["LocalRankParticipant", "HotReloadTransaction"], None] | None = None,
    ) -> None:
        self.rank_id = int(rank_id)
        self.epoch = int(initial_epoch)
        self.state_units = state_units if state_units is not None else StateUnitRegistry()
        self.logic_units = LogicUnitState(
            params=dict(initial_params or {}),
            proxy_policy=initial_proxy_policy or ProxyPolicy(),
            graph_buckets=dict(initial_graph_buckets or {}),
        )
        self._on_proxy_policy_update = on_proxy_policy_update
        self._on_kernel_prewarm = on_kernel_prewarm
        self._on_graph_recapture = on_graph_recapture
        self._on_smoke_verify = on_smoke_verify
        self._on_drain_boundary = on_drain_boundary

        self._lock = threading.RLock()
        self.is_drained: bool = False
        self.drain_count: int = 0
        self.prewarm_calls: list[str] = []
        self.recaptured_buckets: list[str] = []
        self.proxy_policy_updates: list[ProxyPolicy] = []

    def register_kernel_module(self, module: types.ModuleType) -> str:
        """Bind a loaded Python/Triton kernel module into this rank's Logic Units."""
        digest = compute_module_sha256(module)
        with self._lock:
            self.logic_units.kernel_modules[module.__name__] = module
            self.logic_units.kernel_sha256[module.__name__] = digest
        return digest

    def prepare_reload(self, tx: "HotReloadTransaction") -> RankSnapshot:
        with self._lock:
            # Validate Rung 1 policy patch eagerly before mutating anything.
            if tx.patch.proxy_policy:
                _ = self.logic_units.proxy_policy.with_updates(tx.patch.proxy_policy)

            # Validate Rung 2 kernel modules & expected SHA-256 digests eagerly.
            kernel_snapshots: dict[str, tuple[types.ModuleType, dict[str, Any], str]] = {}
            for spec in tx.patch.kernel_modules:
                mod = self.logic_units.kernel_modules.get(spec.module_name)
                if mod is None:
                    mod = sys.modules.get(spec.module_name)
                if mod is None:
                    mod = importlib.import_module(spec.module_name)
                    self.logic_units.kernel_modules[spec.module_name] = mod
                    self.logic_units.kernel_sha256[spec.module_name] = compute_module_sha256(mod)
                disk_sha = compute_module_sha256(mod)
                if spec.expected_sha256 is not None and disk_sha != spec.expected_sha256:
                    raise ValueError(
                        f"Rank {self.rank_id}: SHA-256 mismatch for module {spec.module_name!r}: "
                        f"expected={spec.expected_sha256}, actual={disk_sha}"
                    )
                prev_sha = self.logic_units.kernel_sha256.get(spec.module_name, disk_sha)
                kernel_snapshots[spec.module_name] = (mod, dict(mod.__dict__), prev_sha)

            # Also snapshot any other registered modules for completeness.
            for mod_name, mod in self.logic_units.kernel_modules.items():
                if mod_name not in kernel_snapshots:
                    kernel_snapshots[mod_name] = (
                        mod,
                        dict(mod.__dict__),
                        self.logic_units.kernel_sha256.get(mod_name, ""),
                    )

            return RankSnapshot(
                rank_id=self.rank_id,
                epoch=self.epoch,
                params=copy.deepcopy(self.logic_units.params),
                proxy_policy=self.logic_units.proxy_policy,
                kernel_module_dicts=kernel_snapshots,
                graph_buckets=dict(self.logic_units.graph_buckets),
                state_unit_fp=self.state_units.fingerprint(),
            )

    def drain_step_boundary(self, tx: "HotReloadTransaction") -> None:
        with self._lock:
            if tx.rung >= ReloadRung.RUNG_2_KERNEL_MODULE:
                self.is_drained = True
                self.drain_count += 1
                if self._on_drain_boundary is not None:
                    self._on_drain_boundary(self, tx)

    def apply_reload(self, tx: "HotReloadTransaction") -> None:
        with self._lock:
            # Rung 0: zero-pause hot parameter update
            if tx.patch.params:
                for key, value in tx.patch.params.items():
                    self.logic_units.params[key] = copy.deepcopy(value)

            # Rung 1: atomic C++ proxy policy update
            if tx.patch.proxy_policy:
                new_policy = self.logic_units.proxy_policy.with_updates(tx.patch.proxy_policy)
                if self._on_proxy_policy_update is not None:
                    self._on_proxy_policy_update(new_policy)
                self.logic_units.proxy_policy = new_policy
                self.proxy_policy_updates.append(new_policy)

            # Rung 2: step-boundary drained importlib.reload + SHA-256 verification + prewarm
            if tx.patch.kernel_modules:
                importlib.invalidate_caches()
                for spec in tx.patch.kernel_modules:
                    mod = self.logic_units.kernel_modules.get(spec.module_name) or sys.modules.get(
                        spec.module_name
                    )
                    if mod is None:
                        raise RuntimeError(
                            f"Rank {self.rank_id}: module {spec.module_name!r} missing during apply"
                        )
                    reloaded = importlib.reload(mod)
                    actual_sha = compute_module_sha256(reloaded)
                    if spec.expected_sha256 is not None and actual_sha != spec.expected_sha256:
                        raise ValueError(
                            f"Rank {self.rank_id}: post-reload SHA-256 mismatch for "
                            f"{spec.module_name!r}: expected={spec.expected_sha256}, actual={actual_sha}"
                        )
                    self.logic_units.kernel_modules[spec.module_name] = reloaded
                    self.logic_units.kernel_sha256[spec.module_name] = actual_sha

                    if spec.prewarm_fn_name:
                        prewarm_fn = getattr(reloaded, spec.prewarm_fn_name, None)
                        if not callable(prewarm_fn):
                            raise AttributeError(
                                f"Rank {self.rank_id}: prewarm function {spec.prewarm_fn_name!r} "
                                f"not found on module {spec.module_name!r}"
                            )
                        prewarm_fn()
                    if self._on_kernel_prewarm is not None:
                        self._on_kernel_prewarm(spec.module_name, reloaded)
                    self.prewarm_calls.append(spec.module_name)

            # Rung 3: targeted local graph bucket recapture (no weight reload)
            if tx.patch.graph_config:
                for key, value in tx.patch.graph_config.items():
                    self.logic_units.params[key] = copy.deepcopy(value)

            if tx.patch.graph_buckets:
                for bucket_key in tx.patch.graph_buckets:
                    if self._on_graph_recapture is not None:
                        handle = self._on_graph_recapture(
                            bucket_key, tx.patch.graph_config, self.logic_units
                        )
                    else:
                        prev = self.logic_units.graph_buckets.get(bucket_key)
                        next_ver = (prev.version + 1) if prev is not None else 1
                        sig_src = f"{bucket_key}:{next_ver}:{sorted(tx.patch.graph_config.items())}"
                        handle = GraphBucketHandle(
                            bucket_key=bucket_key,
                            version=next_ver,
                            signature=hashlib.sha256(sig_src.encode("utf-8")).hexdigest()[:16],
                            captured_at_monotonic=time.monotonic(),
                        )
                    self.logic_units.graph_buckets[bucket_key] = handle
                    self.recaptured_buckets.append(bucket_key)

    def verify_reload(self, tx: "HotReloadTransaction") -> bool:
        with self._lock:
            snap = tx.snapshots.get(self.rank_id)
            if snap is not None and not self.state_units.verify_preserved(snap.state_unit_fp):
                return False
            if self._on_smoke_verify is not None:
                return bool(self._on_smoke_verify(self, tx))
            return True

    def commit_reload(self, tx: "HotReloadTransaction", new_epoch: int) -> None:
        with self._lock:
            self.epoch = int(new_epoch)
            self.is_drained = False

    def rollback_reload(self, tx: "HotReloadTransaction", snapshot: RankSnapshot) -> None:
        with self._lock:
            self.epoch = snapshot.epoch
            self.logic_units.params = copy.deepcopy(snapshot.params)

            # Restore proxy policy and notify C++ proxy hook if policy changed.
            if self.logic_units.proxy_policy != snapshot.proxy_policy:
                if self._on_proxy_policy_update is not None:
                    self._on_proxy_policy_update(snapshot.proxy_policy)
                self.logic_units.proxy_policy = snapshot.proxy_policy

            # Restore module __dict__ in place so any importlib.reload side effects vanish.
            restored_mods: dict[str, types.ModuleType] = {}
            restored_shas: dict[str, str] = {}
            for mod_name, (mod_obj, saved_dict, saved_sha) in snapshot.kernel_module_dicts.items():
                mod_obj.__dict__.clear()
                mod_obj.__dict__.update(saved_dict)
                sys.modules[mod_name] = mod_obj
                restored_mods[mod_name] = mod_obj
                if saved_sha:
                    restored_shas[mod_name] = saved_sha
            self.logic_units.kernel_modules = restored_mods
            self.logic_units.kernel_sha256 = restored_shas

            # Restore targeted graph bucket handles.
            self.logic_units.graph_buckets = dict(snapshot.graph_buckets)
            self.is_drained = False


# ---------------------------------------------------------------------------
# HotReloadTransaction & Multi-Rank 2PC Coordinator
# ---------------------------------------------------------------------------


@dataclass
class HotReloadTransaction:
    """Single epoch-aligned multi-rank hot-reload transaction."""

    tx_id: str
    patch: HotReloadPatch
    rung: ReloadRung
    previous_epoch: int
    target_epoch: int
    state: TransactionState = TransactionState.INIT
    snapshots: dict[int, RankSnapshot] = field(default_factory=dict)
    applied_ranks: list[int] = field(default_factory=list)
    failed_rank: int | None = None
    failure_reason: str = ""
    phase_ms: dict[str, float] = field(default_factory=dict)


class HotReloadManager:
    """Coordinates RSInfer-style Rungs 0-3 atomic 2PC hot reloads across ranks."""

    def __init__(
        self,
        participants: Sequence[ReloadRankParticipant],
        *,
        global_smoke_verifier: Callable[[Sequence[ReloadRankParticipant], HotReloadTransaction], bool] | None = None,
    ) -> None:
        if not participants:
            raise ValueError("HotReloadManager requires at least one rank participant")
        rank_ids = [p.rank_id for p in participants]
        if len(set(rank_ids)) != len(rank_ids):
            raise ValueError(f"Duplicate rank_id in participants: {rank_ids}")
        epochs = {p.epoch for p in participants}
        if len(epochs) != 1:
            raise ValueError(f"Participants must start on an aligned epoch, got {sorted(epochs)}")

        self._participants: list[ReloadRankParticipant] = list(participants)
        self._global_smoke_verifier = global_smoke_verifier
        self._lock = threading.Lock()
        self._history: list[ReloadTelemetry] = []

    @property
    def participants(self) -> tuple[ReloadRankParticipant, ...]:
        return tuple(self._participants)

    @property
    def current_epoch(self) -> int:
        epochs = {p.epoch for p in self._participants}
        if len(epochs) != 1:
            raise RuntimeError(f"Rank epoch divergence detected: {sorted(epochs)}")
        return next(iter(epochs))

    @property
    def history(self) -> tuple[ReloadTelemetry, ...]:
        return tuple(self._history)

    def execute_reload(
        self,
        patch: HotReloadPatch,
        *,
        requested_rung: ReloadRung | None = None,
        tx_id: str | None = None,
    ) -> ReloadTelemetry:
        """Execute a full epoch-aligned 2PC reload across all participating ranks.

        Phases:
          1. prepare  — validate patch, verify expected SHA-256s, capture snapshots
          2. drain    — step-boundary drain (zero-pause no-op for Rung 0)
          3. apply    — apply logic-unit updates on every rank
          4. verify   — verify state-unit preservation + per-rank & global smoke checks
          5. commit   — atomically advance epoch across all ranks
          (or rollback — restore every rank to its exact pre-transaction snapshot)
        """
        t_start = time.monotonic()
        with self._lock:
            changed_keys = tuple(sorted(patch.changed_keys()))
            minimal_rung = derive_minimal_rung(changed_keys)
            if requested_rung is not None:
                if requested_rung < minimal_rung:
                    raise ValueError(
                        f"requested_rung ({requested_rung.name}) is below derived minimal rung "
                        f"({minimal_rung.name}) for keys {changed_keys}"
                    )
                rung = requested_rung
            else:
                rung = minimal_rung

            prev_epoch = self.current_epoch
            tx = HotReloadTransaction(
                tx_id=tx_id or f"hr-{uuid.uuid4().hex[:12]}",
                patch=patch,
                rung=rung,
                previous_epoch=prev_epoch,
                target_epoch=prev_epoch + 1,
            )

            # Phase 1: PREPARE
            t0 = time.monotonic()
            for rank in self._participants:
                try:
                    if rank.epoch != prev_epoch:
                        raise RuntimeError(
                            f"Rank {rank.rank_id} epoch mismatch: expected {prev_epoch}, got {rank.epoch}"
                        )
                    tx.snapshots[rank.rank_id] = rank.prepare_reload(tx)
                except Exception as exc:
                    tx.phase_ms["prepare_ms"] = (time.monotonic() - t0) * 1000.0
                    return self._abort_and_rollback(
                        tx,
                        t_start=t_start,
                        changed_keys=changed_keys,
                        failed_rank=rank.rank_id,
                        reason=f"prepare_failed(rank={rank.rank_id}): {exc}",
                    )
            tx.phase_ms["prepare_ms"] = (time.monotonic() - t0) * 1000.0
            tx.state = TransactionState.PREPARED

            # Phase 2: DRAIN (zero-pause for Rung 0)
            t0 = time.monotonic()
            if rung >= ReloadRung.RUNG_2_KERNEL_MODULE:
                for rank in self._participants:
                    try:
                        rank.drain_step_boundary(tx)
                    except Exception as exc:
                        tx.phase_ms["drain_ms"] = (time.monotonic() - t0) * 1000.0
                        return self._abort_and_rollback(
                            tx,
                            t_start=t_start,
                            changed_keys=changed_keys,
                            failed_rank=rank.rank_id,
                            reason=f"drain_failed(rank={rank.rank_id}): {exc}",
                        )
            tx.phase_ms["drain_ms"] = (time.monotonic() - t0) * 1000.0
            tx.state = TransactionState.DRAINED

            # Phase 3: APPLY
            t0 = time.monotonic()
            for rank in self._participants:
                try:
                    rank.apply_reload(tx)
                    tx.applied_ranks.append(rank.rank_id)
                except Exception as exc:
                    tx.phase_ms["apply_ms"] = (time.monotonic() - t0) * 1000.0
                    return self._abort_and_rollback(
                        tx,
                        t_start=t_start,
                        changed_keys=changed_keys,
                        failed_rank=rank.rank_id,
                        reason=f"apply_failed(rank={rank.rank_id}): {exc}",
                    )
            tx.phase_ms["apply_ms"] = (time.monotonic() - t0) * 1000.0
            tx.state = TransactionState.APPLIED

            # Phase 4: VERIFY (State-unit preservation + smoke oracle)
            t0 = time.monotonic()
            for rank in self._participants:
                try:
                    snap = tx.snapshots[rank.rank_id]
                    if not rank.state_units.verify_preserved(snap.state_unit_fp):
                        raise RuntimeError(
                            f"State unit integrity violated on rank {rank.rank_id}"
                        )
                    ok = rank.verify_reload(tx)
                    if not ok:
                        raise RuntimeError(
                            f"Post-reload smoke verification returned False on rank {rank.rank_id}"
                        )
                except Exception as exc:
                    tx.phase_ms["verify_ms"] = (time.monotonic() - t0) * 1000.0
                    return self._abort_and_rollback(
                        tx,
                        t_start=t_start,
                        changed_keys=changed_keys,
                        failed_rank=rank.rank_id,
                        reason=f"verify_failed(rank={rank.rank_id}): {exc}",
                    )

            if self._global_smoke_verifier is not None:
                try:
                    if not self._global_smoke_verifier(self._participants, tx):
                        raise RuntimeError("Global post-reload smoke verifier returned False")
                except Exception as exc:
                    tx.phase_ms["verify_ms"] = (time.monotonic() - t0) * 1000.0
                    return self._abort_and_rollback(
                        tx,
                        t_start=t_start,
                        changed_keys=changed_keys,
                        failed_rank=None,
                        reason=f"global_verify_failed: {exc}",
                    )
            tx.phase_ms["verify_ms"] = (time.monotonic() - t0) * 1000.0
            tx.state = TransactionState.VERIFIED

            # Phase 5: COMMIT (atomic epoch advance across all ranks)
            t0 = time.monotonic()
            for rank in self._participants:
                rank.commit_reload(tx, tx.target_epoch)
            tx.phase_ms["commit_ms"] = (time.monotonic() - t0) * 1000.0
            tx.state = TransactionState.COMMITTED

            reload_ms = (time.monotonic() - t_start) * 1000.0
            telemetry = ReloadTelemetry(
                tx_id=tx.tx_id,
                epoch=tx.target_epoch,
                previous_epoch=tx.previous_epoch,
                rung=tx.rung,
                committed=True,
                reverted=False,
                reason=patch.reason or "committed",
                reload_ms=reload_ms,
                phase_ms=dict(tx.phase_ms),
                changed_keys=changed_keys,
                failed_rank=None,
                state_units_preserved=True,
            )
            self._history.append(telemetry)
            return telemetry

    def _abort_and_rollback(
        self,
        tx: HotReloadTransaction,
        *,
        t_start: float,
        changed_keys: tuple[str, ...],
        failed_rank: int | None,
        reason: str,
    ) -> ReloadTelemetry:
        t_rb = time.monotonic()
        rollback_errors: list[str] = []
        state_preserved = True

        for rank in reversed(self._participants):
            snap = tx.snapshots.get(rank.rank_id)
            if snap is None:
                continue
            try:
                rank.rollback_reload(tx, snap)
                if not rank.state_units.verify_preserved(snap.state_unit_fp):
                    state_preserved = False
            except Exception as exc:
                rollback_errors.append(f"rank={rank.rank_id}: {exc}")

        tx.phase_ms["rollback_ms"] = (time.monotonic() - t_rb) * 1000.0
        tx.state = TransactionState.ROLLED_BACK
        tx.failed_rank = failed_rank
        if rollback_errors:
            reason = f"{reason}; rollback_errors={rollback_errors}"
        tx.failure_reason = reason

        reload_ms = (time.monotonic() - t_start) * 1000.0
        telemetry = ReloadTelemetry(
            tx_id=tx.tx_id,
            epoch=tx.previous_epoch,
            previous_epoch=tx.previous_epoch,
            rung=tx.rung,
            committed=False,
            reverted=True,
            reason=reason,
            reload_ms=reload_ms,
            phase_ms=dict(tx.phase_ms),
            changed_keys=changed_keys,
            failed_rank=failed_rank,
            state_units_preserved=state_preserved,
        )
        self._history.append(telemetry)
        return telemetry


__all__ = [
    "GraphBucketHandle",
    "HotReloadManager",
    "HotReloadPatch",
    "HotReloadTransaction",
    "KernelModuleSpec",
    "LocalRankParticipant",
    "LogicUnitState",
    "PROTECTED_STATE_UNIT_KEYS",
    "ProxyPolicy",
    "RUNG_0_PARAM_KEYS",
    "RUNG_1_PROXY_POLICY_KEYS",
    "RUNG_2_KERNEL_MODULE_KEYS",
    "RUNG_3_GRAPH_RECAPTURE_KEYS",
    "RankSnapshot",
    "ReloadRankParticipant",
    "ReloadRung",
    "ReloadTelemetry",
    "StateUnitHandle",
    "StateUnitKind",
    "StateUnitRegistry",
    "TransactionState",
    "compute_file_sha256",
    "compute_module_sha256",
    "derive_minimal_rung",
]
