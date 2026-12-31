#!/usr/bin/env python3
"""
XMeshAFDConnector v2 — Graph Mode, Lookahead t+1 Coordinator, FP8 Wire Protocol,
Dynamic EPLB Route Epoch Sync, and <50ms CellHealthWatchdog Integration.

Upgrades R3 XMeshAFDConnector with:
  1. Model-agnostic AFDModelSpec support (GLM-5.3, DeepSeek-V3, Qwen3-235B GQA,
     Mixtral/Llama-4 GQA, Hybrid KDA/SSM MoE).
  2. graph_mode=True static-shape zero-nonzero GPU Pack/Unpack/Scatter + mapped
     host doorbells (xmesh_doorbell_slot_t / xmesh_recv_ready_slot_t).
  3. wire_dtype="fp8_blk128" | "bf16" (-48.2% Dispatch / -48.4% Combine).
  4. Lookahead t+1 zero-overhead control plane coordinator (pre-sends step t+1
     AFDControlPayload + route_epoch on a background thread during step t Graph replay).
  5. M3 EPLBSyncManager step-boundary atomic LUT swap (zero CUDAGraph break).
  6. M4 CellHealthWatchdog fast-fail error_code inspection & F-hot-standby failover.
"""

from __future__ import annotations

import collections
import inspect
import json
import math
import os
import queue
import selectors
import socket
import struct
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import torch
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

_THIS_DIR = Path(__file__).resolve().parent
_R5_ROOT = _THIS_DIR.parent
_XMESH_V2_DIR = os.environ.get("XMESH_V2_DIR", str(_R5_ROOT / "xmesh_v2"))
_KERNELS_DIR = os.environ.get("XMESH_KERNELS_DIR", str(_R5_ROOT / "kernels"))
for _p in (str(_THIS_DIR), _XMESH_V2_DIR, _KERNELS_DIR):
    if _p and os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from cell_health_watchdog import (  # noqa: E402
    CellHealthWatchdog,
    CellState,
    FailoverEvent,
)
from eplb_sync_manager import (  # noqa: E402
    AKVReceiveStreamIsolator,
    EPLBSyncManager,
)
from model_adapters import (  # noqa: E402
    AFDModelSpec,
    DEFAULT_MODEL_REGISTRY,
    GLM53_MLA_DSA_SPEC,
    get_model_spec,
)
from xmesh_afd_connector import (  # noqa: E402
    AFDConfig,
    AFDControlPlane,
    AFDControlPlaneClosedError,
    AFDControlPayload,
    AFDA2FTransferPayload,
    AFDDPMetadata,
    AFDTransferContext,
    AFDTransferMetadata,
    AFDTransferState,
    FFNLocalExperts,
    HAS_NVFP4_EXPERTS,
    LocalExpertWeights,
    NvFp4ExpertWeights,
    XMeshAFDConnector,
    XMeshAFDControlPlane,
    XMeshAFDExtraInfo,
    XMeshTransferState,
    _sock_recv_exact,
    _sock_recv_frame,
    _sock_send_frame,
    decode_control_payload,
    encode_control_payload,
    run_nvfp4_experts,
)
from xmesh_py import (  # noqa: E402
    GraphProxyHandle,
    MockMeshBus,
    XMeshCommunicator,
    XMeshConfig,
    XMeshWatchdogError,
)

# Optional static graph kernels produced by @xmesh-v2-dev
try:
    import xmesh_graph_kernels as _xgk  # type: ignore[import-not-found]
    HAS_GRAPH_KERNELS = True
except ImportError:
    _xgk = None
    HAS_GRAPH_KERNELS = False


# ---------------------------------------------------------------------------
# Wire Dtype Constants (aligned with xmesh_ibverbs.h)
# ---------------------------------------------------------------------------
WIRE_BF16 = 0
WIRE_FP8_BLK128 = 1


def normalize_wire_dtype(wire_dtype: str | int) -> str:
    if isinstance(wire_dtype, int):
        return "fp8_blk128" if wire_dtype == WIRE_FP8_BLK128 else "bf16"
    norm = str(wire_dtype).strip().lower()
    if norm in ("fp8_blk128", "fp8", "fp8_e4m3fn", "fp8_e4m3fn_blk128"):
        return "fp8_blk128"
    if norm in ("bf16", "bfloat16"):
        return "bf16"
    raise ValueError(f"Unsupported wire_dtype={wire_dtype!r}; expected 'fp8_blk128' or 'bf16'")


# ---------------------------------------------------------------------------
# Extended ExtraInfo & Control Payload v2 (Lookahead t+1 + route_epoch)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class XMeshAFDExtraInfoV2(XMeshAFDExtraInfo):
    """Extended connector configuration for AFD v2."""

    graph_mode: bool = True
    wire_dtype: str = "fp8_blk128"
    enable_lookahead_t1: bool = True
    arch_name: str = "glm53_mla_dsa"
    watchdog_timeout_ms: float = 60000.0
    cpu_core_id: int = -1
    max_padded_rows: int = 8192
    enable_dynamic_eplb: bool = True
    attn_group_id: int = 0
    num_attn_groups: int = 1
    attn_group_size: int = 0
    control_host: str = ""
    attn_group_endpoints: tuple[str, ...] = ()
    ffn_arb_host: str = "127.0.0.1"
    ffn_arb_port: int = 29580
    enable_layer_coalescing: bool = False
    coalesce_window_us: int = 1500
    active_group_ttl_ms: float = 250.0
    ep_tight_m_cap: bool = True
    ep_skew_factor: float = 2.5
    enable_supergroup_pingpong: bool = False
    direct_kway_moe: bool = False
    direct_kway_max_u: int = 1536
    fused_unpack_nvfp4: bool = False
    pack_combine_v2: bool = False

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "XMeshAFDExtraInfoV2":
        base = XMeshAFDExtraInfo.from_mapping(raw)
        r = raw or {}
        raw_eps = r.get("attn_group_endpoints", ())
        if isinstance(raw_eps, str):
            eps_tuple = tuple(x.strip() for x in raw_eps.split(",") if x.strip())
        elif isinstance(raw_eps, (list, tuple)):
            eps_tuple = tuple(str(x).strip() for x in raw_eps if str(x).strip())
        else:
            eps_tuple = ()

        env_tight = os.environ.get("XMESH_F_EP_TIGHT_M_CAP", "").strip()
        default_tight = (env_tight.lower() in ("1", "true", "yes", "on")) if env_tight else True
        env_skew = os.environ.get("XMESH_F_EP_SKEW_FACTOR", "").strip()
        default_skew = float(env_skew) if env_skew else 2.5
        env_sg = os.environ.get("XMESH_SUPERGROUP_PINGPONG", "").strip()
        default_sg = (env_sg.lower() in ("1", "true", "yes", "on")) if env_sg else False
        env_dk = os.environ.get("XMESH_F_DIRECT_KWAY_MOE", "").strip()
        default_dk = (env_dk.lower() in ("1", "true", "yes", "on")) if env_dk else False
        env_dk_max_u = os.environ.get("XMESH_F_DIRECT_KWAY_MAX_U", "").strip()
        default_dk_max_u = int(env_dk_max_u) if env_dk_max_u else 1536
        env_fused_nvfp4 = os.environ.get("XMESH_F_FUSED_UNPACK_NVFP4", "").strip()
        default_fused_nvfp4 = (env_fused_nvfp4.lower() in ("1", "true", "yes", "on")) if env_fused_nvfp4 else False
        env_pack_v2 = os.environ.get("XMESH_F_PACK_COMBINE_V2", "").strip()
        default_pack_v2 = (env_pack_v2.lower() in ("1", "true", "yes", "on")) if env_pack_v2 else False

        env_rail_aff = os.environ.get("XMESH_RAIL_AFFINITY", "").strip()
        eff_rail_affinity = str(r.get("rail_affinity", env_rail_aff or base.rail_affinity))
        env_stripe = os.environ.get("XMESH_STRIPE_THRESHOLD", "").strip()
        if "stripe_threshold" in r:
            eff_stripe_threshold = int(r["stripe_threshold"])
        elif env_stripe:
            eff_stripe_threshold = int(env_stripe)
        elif eff_rail_affinity == "pcie_numa_2rail":
            eff_stripe_threshold = 262144
        else:
            eff_stripe_threshold = base.stripe_threshold

        return cls(
            coord_host=base.coord_host,
            coord_port=base.coord_port,
            control_port=base.control_port,
            devices=base.devices,
            rail_affinity=eff_rail_affinity,
            local_gpu_id=base.local_gpu_id,
            rail_mode=base.rail_mode,
            mr_mode=base.mr_mode,
            stripe_threshold=eff_stripe_threshold,
            max_tokens_per_peer=base.max_tokens_per_peer,
            max_microbatches=base.max_microbatches,
            num_experts=base.num_experts,
            num_redundant_experts=base.num_redundant_experts,
            top_k=base.top_k,
            hidden_size=base.hidden_size,
            use_grh=base.use_grh,
            gid_index=base.gid_index,
            timeout_s=base.timeout_s,
            backend=base.backend,
            device=base.device,
            lib_path=base.lib_path,
            routed_scaling_factor=base.routed_scaling_factor,
            graph_mode=bool(r.get("graph_mode", True)),
            wire_dtype=normalize_wire_dtype(r.get("wire_dtype", "fp8_blk128")),
            enable_lookahead_t1=bool(r.get("enable_lookahead_t1", True)),
            arch_name=str(r.get("arch_name", "glm53_mla_dsa")),
            watchdog_timeout_ms=float(r.get("watchdog_timeout_ms", 60000.0)),
            cpu_core_id=int(r.get("cpu_core_id", -1)),
            max_padded_rows=int(r.get("max_padded_rows", 8192)),
            enable_dynamic_eplb=bool(r.get("enable_dynamic_eplb", True)),
            attn_group_id=int(r.get("attn_group_id", 0)),
            num_attn_groups=max(1, int(r.get("num_attn_groups", 1))),
            attn_group_size=int(r.get("attn_group_size", 0)),
            control_host=str(r.get("control_host", "")),
            attn_group_endpoints=eps_tuple,
            ffn_arb_host=str(r.get("ffn_arb_host", "127.0.0.1")),
            ffn_arb_port=int(r.get("ffn_arb_port", 29580)),
            enable_layer_coalescing=bool(r.get("enable_layer_coalescing", False)),
            coalesce_window_us=int(r.get("coalesce_window_us", 1500)),
            active_group_ttl_ms=float(r.get("active_group_ttl_ms", 250.0)),
            ep_tight_m_cap=bool(r.get("ep_tight_m_cap", default_tight)),
            ep_skew_factor=max(0.05, float(r.get("ep_skew_factor", default_skew))),
            enable_supergroup_pingpong=bool(r.get("enable_supergroup_pingpong", default_sg)),
            direct_kway_moe=bool(r.get("direct_kway_moe", default_dk)),
            direct_kway_max_u=max(1, int(r.get("direct_kway_max_u", default_dk_max_u))),
            fused_unpack_nvfp4=bool(r.get("fused_unpack_nvfp4", default_fused_nvfp4)),
            pack_combine_v2=bool(r.get("pack_combine_v2", default_pack_v2)),
        )

    def to_mapping(self) -> dict[str, Any]:
        out = super().to_mapping()
        out.update(
            {
                "graph_mode": self.graph_mode,
                "wire_dtype": self.wire_dtype,
                "enable_lookahead_t1": self.enable_lookahead_t1,
                "arch_name": self.arch_name,
                "watchdog_timeout_ms": self.watchdog_timeout_ms,
                "cpu_core_id": self.cpu_core_id,
                "max_padded_rows": self.max_padded_rows,
                "enable_dynamic_eplb": self.enable_dynamic_eplb,
                "attn_group_id": self.attn_group_id,
                "num_attn_groups": self.num_attn_groups,
                "attn_group_size": self.attn_group_size,
                "control_host": self.control_host,
                "attn_group_endpoints": list(self.attn_group_endpoints),
                "ffn_arb_host": self.ffn_arb_host,
                "ffn_arb_port": self.ffn_arb_port,
                "enable_layer_coalescing": self.enable_layer_coalescing,
                "coalesce_window_us": self.coalesce_window_us,
                "active_group_ttl_ms": self.active_group_ttl_ms,
                "ep_tight_m_cap": self.ep_tight_m_cap,
                "ep_skew_factor": self.ep_skew_factor,
                "enable_supergroup_pingpong": self.enable_supergroup_pingpong,
                "direct_kway_moe": self.direct_kway_moe,
                "direct_kway_max_u": self.direct_kway_max_u,
                "fused_unpack_nvfp4": self.fused_unpack_nvfp4,
                "pack_combine_v2": self.pack_combine_v2,
            }
        )
        return out


@dataclass
class LookaheadControlEnvelope:
    """Envelope wrapping AFDControlPayload with step_id, route_epoch, and optional EPLB LUT."""

    step_id: int
    route_epoch: int
    payload: AFDControlPayload
    wire_dtype: str = "fp8_blk128"
    expert_to_f_rank: list[int] | None = None
    sent_at_monotonic: float = 0.0
    group_id: int = 0

    def encode(self) -> bytes:
        base_dict = json.loads(encode_control_payload(self.payload).decode("utf-8"))
        base_dict["v2_step_id"] = int(self.step_id)
        base_dict["v2_route_epoch"] = int(self.route_epoch)
        base_dict["v2_wire_dtype"] = self.wire_dtype
        base_dict["v2_group_id"] = int(self.group_id)
        if self.expert_to_f_rank is not None:
            base_dict["v2_expert_to_f_rank"] = [int(x) for x in self.expert_to_f_rank]
        return json.dumps(base_dict, separators=(",", ":"), sort_keys=True).encode("utf-8")

    @classmethod
    def decode(cls, raw_bytes: bytes) -> "LookaheadControlEnvelope":
        raw = json.loads(raw_bytes.decode("utf-8"))
        payload = decode_control_payload(raw_bytes)
        e2f_raw = raw.get("v2_expert_to_f_rank")
        return cls(
            step_id=int(raw.get("v2_step_id", 0)),
            route_epoch=int(raw.get("v2_route_epoch", 1)),
            payload=payload,
            wire_dtype=normalize_wire_dtype(raw.get("v2_wire_dtype", "fp8_blk128")),
            expert_to_f_rank=[int(x) for x in e2f_raw] if e2f_raw is not None else None,
            group_id=int(raw.get("v2_group_id", 0)),
        )


# ---------------------------------------------------------------------------
# Lookahead t+1 Zero-Overhead Control Plane Coordinator
# ---------------------------------------------------------------------------
class LookaheadT1Coordinator:
    """
    Overlap control-plane metadata exchange for step t+1 with GPU Graph replay of step t.

    On A0 (sender):
      - prefetch_next_step(step_id, payload, route_epoch, e2f) enqueues step t+1 onto a
        dedicated background sender thread so step t GPU launch/replay never stalls on TCP.
    On F ranks (receiver):
      - A dedicated background listener thread receives incoming LookaheadControlEnvelope
        frames into a per-step map; consume_step(step_id) returns immediately when already
        prefetched during step t-1.
    """

    def __init__(
        self,
        control_plane: AFDControlPlane,
        *,
        is_sender: bool,
        is_receiver: bool,
        on_epoch_update: Any = None,
    ) -> None:
        self._cp = control_plane
        self._is_sender = is_sender
        self._is_receiver = is_receiver
        self._on_epoch_update = on_epoch_update

        self._send_q: queue.Queue[LookaheadControlEnvelope | None] = queue.Queue()
        self._recv_lock = threading.Lock()
        self._recv_cond = threading.Condition(self._recv_lock)
        self._recv_buf: dict[int, LookaheadControlEnvelope] = {}
        self._recv_fifo: collections.deque[LookaheadControlEnvelope] = collections.deque()
        self._closed = False
        self._last_error: Exception | None = None

        self.sent_count: int = 0
        self.prefetched_hits: int = 0
        self.recv_count: int = 0
        self.sender_thread: threading.Thread | None = None
        self.receiver_thread: threading.Thread | None = None

    def start(self) -> None:
        if self._is_sender and self.sender_thread is None:
            self.sender_thread = threading.Thread(
                target=self._sender_loop, name="xmesh-lookahead-t1-tx", daemon=True
            )
            self.sender_thread.start()
        if self._is_receiver and self.receiver_thread is None:
            self.receiver_thread = threading.Thread(
                target=self._receiver_loop, name="xmesh-lookahead-t1-rx", daemon=True
            )
            self.receiver_thread.start()

    def _sender_loop(self) -> None:
        while not self._closed:
            env = self._send_q.get()
            if env is None:
                break
            try:
                if hasattr(self._cp, "send_envelope"):
                    self._cp.send_envelope(env)
                else:
                    self._cp.send_dp_metadata_list(env.payload)  # type: ignore[attr-defined]
                self.sent_count += 1
            except Exception as exc:
                self._last_error = exc
                if self._closed:
                    break

    def _receiver_loop(self) -> None:
        while not self._closed:
            try:
                if hasattr(self._cp, "recv_envelope"):
                    env = self._cp.recv_envelope()
                else:
                    payload = self._cp.recv_dp_metadata_list()  # type: ignore[attr-defined]
                    env = LookaheadControlEnvelope(step_id=-1, route_epoch=1, payload=payload)
            except AFDControlPlaneClosedError:
                break
            except Exception as exc:
                self._last_error = exc
                break

            with self._recv_cond:
                self.recv_count += 1
                self._recv_fifo.append(env)
                self._recv_cond.notify_all()

            if self._on_epoch_update is not None and env.expert_to_f_rank is not None:
                self._on_epoch_update(env.route_epoch, env.expert_to_f_rank)

    def prefetch_next_step(
        self,
        step_id: int,
        payload: AFDControlPayload,
        *,
        route_epoch: int = 1,
        wire_dtype: str = "fp8_blk128",
        expert_to_f_rank: Sequence[int] | None = None,
        group_id: int = 0,
    ) -> None:
        """Non-blocking enqueue of step t+1 control metadata while step t runs on GPU."""
        if not self._is_sender or self._closed:
            return
        env = LookaheadControlEnvelope(
            step_id=int(step_id),
            route_epoch=int(route_epoch),
            payload=payload,
            wire_dtype=wire_dtype,
            expert_to_f_rank=list(expert_to_f_rank) if expert_to_f_rank is not None else None,
            sent_at_monotonic=time.monotonic(),
            group_id=int(group_id),
        )
        self._send_q.put(env)

    def flush_sender(self, timeout_s: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while not self._send_q.empty() and time.monotonic() < deadline:
            time.sleep(0.001)
        return self._send_q.empty()

    def consume_step(self, step_id: int | None = None, *, timeout_s: float = 10.0) -> LookaheadControlEnvelope:
        """Consume pre-fetched control envelope for `step_id` (0-wait if already arrived)."""
        deadline = time.monotonic() + timeout_s
        with self._recv_cond:
            while not self._closed:
                if step_id is None and self._recv_fifo:
                    self.prefetched_hits += 1
                    return self._recv_fifo.popleft()
                if step_id is not None and self._recv_fifo:
                    target_sid = int(step_id)
                    for idx, env in enumerate(self._recv_fifo):
                        if env.step_id == target_sid:
                            del self._recv_fifo[idx]
                            self.prefetched_hits += 1
                            return env
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError(f"LookaheadT1Coordinator timed out waiting for step_id={step_id}")
                self._recv_cond.wait(timeout=min(0.05, rem))
        raise AFDControlPlaneClosedError("LookaheadT1Coordinator closed")

    def close(self) -> None:
        self._closed = True
        self._send_q.put(None)
        with self._recv_cond:
            self._recv_cond.notify_all()
        if self.sender_thread is not None:
            self.sender_thread.join(timeout=1.0)
            self.sender_thread = None
        if self.receiver_thread is not None:
            self.receiver_thread.join(timeout=1.0)
            self.receiver_thread = None


class XMeshAFDControlPlaneV2(XMeshAFDControlPlane):
    """Extended TCP Control Plane carrying LookaheadControlEnvelope & independent A group_id."""

    @property
    def is_sender(self) -> bool:
        if self._connector.afd_config.role != "attention":
            return False
        return int(getattr(self._connector, "group_local_rank", self._connector.role_rank)) == 0

    def send_dp_metadata_list(self, payload: AFDControlPayload) -> None:
        if not self.is_sender:
            return
        if self._closed:
            raise AFDControlPlaneClosedError("control plane is closed")
        # Route non-sync frames through LookaheadT1Coordinator sender thread when active
        # so GPU step t never stalls on TCP send, while preserving strict ordering on sync frames.
        coord = getattr(self._connector, "lookahead_coord", None)
        is_sync_frame = bool(
            getattr(payload, "is_graph_capturing", False)
            or getattr(payload, "is_warmup", False)
            or getattr(payload, "is_profile", False)
        )
        if coord is not None and getattr(coord, "_is_sender", False):
            if getattr(coord, "_last_error", None) is not None:
                raise coord._last_error
            if is_sync_frame:
                coord.flush_sender(timeout_s=max(1.0, float(getattr(self._connector.extra, "timeout_s", 30.0))))
            else:
                self._connector._tx_step_seq = int(getattr(self._connector, "_tx_step_seq", 0)) + 1
                self._connector.schedule_lookahead_next_step(self._connector._tx_step_seq, payload)
                return
        group_id = int(getattr(self._connector, "attn_group_id", 0))
        if group_id != 0 or int(getattr(self._connector, "num_attn_groups", 1)) > 1:
            raw_dict = json.loads(encode_control_payload(payload).decode("utf-8"))
            raw_dict["v2_group_id"] = group_id
            raw = json.dumps(raw_dict, separators=(",", ":"), sort_keys=True).encode("utf-8")
            with self._lock:
                for sock in self._client_socks:
                    _sock_send_frame(sock, raw)
            return
        super().send_dp_metadata_list(payload)

    def recv_dp_metadata_list(self) -> AFDControlPayload:
        # When LookaheadT1Coordinator receiver thread is running, IT is the sole reader
        # of self._ffn_sock; consume pre-fetched envelopes from its queue to eliminate
        # dual-reader TCP framing corruption AND gain zero-wait Lookahead t+1 prefetch.
        coord = getattr(self._connector, "lookahead_coord", None)
        if coord is not None and getattr(coord, "_is_receiver", False):
            if getattr(coord, "_last_error", None) is not None:
                raise coord._last_error
            timeout_s = max(1.0, float(getattr(self._connector.extra, "timeout_s", 60.0)))
            env = coord.consume_step(step_id=None, timeout_s=timeout_s)
            self.last_payload = env.payload
            return env.payload
        return super().recv_dp_metadata_list()

    def send_envelope(self, env: LookaheadControlEnvelope) -> None:
        if not self.is_sender:
            return
        if self._closed:
            raise AFDControlPlaneClosedError("control plane is closed")
        raw = env.encode()
        with self._lock:
            for sock in self._client_socks:
                _sock_send_frame(sock, raw)

    def recv_envelope(self) -> LookaheadControlEnvelope:
        if self._ffn_sock is None:
            if self._closed:
                raise AFDControlPlaneClosedError("control plane is closed")
            raise RuntimeError("XMeshAFDControlPlaneV2 FFN socket is not connected")
        while not self._closed:
            try:
                raw = _sock_recv_frame(self._ffn_sock)
                env = LookaheadControlEnvelope.decode(raw)
                self.last_payload = env.payload
                return env
            except OSError as exc:
                if "timed out" in str(exc).lower():
                    continue
                if self._closed:
                    raise AFDControlPlaneClosedError("control plane closed") from exc
                raise AFDControlPlaneClosedError(f"control plane disconnected: {exc}") from exc
        raise AFDControlPlaneClosedError("control plane is closed")


def _parse_endpoint_spec(spec: str, default_host: str) -> tuple[str, int]:
    s = spec.strip()
    if ":" in s:
        h, p_str = s.rsplit(":", 1)
        return (h.strip() or default_host), int(p_str)
    return default_host, int(s)


class _NonBlockingFrameAccumulator:
    """Accumulate length-prefixed TCP frames from a non-blocking selector socket."""

    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self._buf = bytearray()

    def read_available_frames(self) -> list[bytes]:
        frames: list[bytes] = []
        while True:
            try:
                chunk = self.sock.recv(65536)
            except BlockingIOError:
                break
            if not chunk:
                raise ConnectionError("peer closed control socket")
            self._buf.extend(chunk)

        offset = 0
        buf_len = len(self._buf)
        while buf_len - offset >= 4:
            (frame_len,) = struct.unpack_from("!I", self._buf, offset)
            if frame_len > 64 * 1024 * 1024:
                raise ValueError(f"control frame too large: {frame_len}")
            if buf_len - offset - 4 < frame_len:
                break
            start = offset + 4
            end = start + frame_len
            frames.append(bytes(self._buf[start:end]))
            offset = end
        if offset > 0:
            del self._buf[:offset]
        return frames


class IndependentAGroupControlMux(AFDControlPlane):
    """Multi-group AFD control-plane multiplexer for F-side (`ffn-1` / Cell F-pool).

    Connects F ranks to `G` independent DP8 Attention group leaders (`G=2` in
    dual-node `2x DP8`, `G=4..6` in 40-56 GPU Cells), eliminates cross-node GLOO
    step barriers and head-of-line blocking:
      - A single `selectors` event loop ingests frames from all `G` groups into
        per-group FIFOs (`self._group_queues[g]`).
      - `F0` (control leader) arbitrates the next ready `active_group_id` using
        fair round-robin across non-empty queues (never waiting on a slow/idle group)
        and broadcasts `(step_seq, active_group_id)` (12B) over a lightweight
        intra-node TCP_NODELAY socket to `F1..F{ffn_size-1}`.
      - All F ranks pop from the exact same `active_group_id` queue and switch
        `XMeshCommunicator.set_active_attn_group(g)` before executing `_ffn_forward`,
        keeping F-side CUDAGraph keys unified as `[B]*8`.
    """

    def __init__(
        self,
        connector: "XMeshAFDConnectorV2 | None" = None,
        *,
        endpoints: Sequence[tuple[str, int]] | None = None,
        ffn_rank: int | None = None,
        ffn_size: int | None = None,
        arb_host: str = "127.0.0.1",
        arb_port: int = 29580,
    ) -> None:
        self._connector = connector
        self._explicit_endpoints = list(endpoints) if endpoints is not None else []
        self._ffn_rank = int(
            ffn_rank if ffn_rank is not None else (connector.role_rank if connector else 0)
        )
        self._ffn_size = int(
            ffn_size if ffn_size is not None else (connector.ffn_size if connector else 1)
        )
        self._arb_host = arb_host
        self._arb_port = int(arb_port)
        self._bound_arb_port: int = self._arb_port

        self._closed = False
        self._rx_lock = threading.Lock()
        self._rx_cond = threading.Condition(self._rx_lock)
        self._rx_error: Exception | None = None
        self._rx_thread: threading.Thread | None = None

        self._group_socks: list[socket.socket] = []
        self._group_queues: list[collections.deque[LookaheadControlEnvelope]] = []
        self._arb_server_sock: socket.socket | None = None
        self._arb_follower_socks: list[socket.socket] = []
        self._arb_client_sock: socket.socket | None = None

        self._rr_cursor: int = 0
        self._arb_seq: int = 0
        self.last_payload: AFDControlPayload | None = None
        self.last_active_group_id: int = -1
        self.group_dispatch_counts: dict[int, int] = {}
        self.arbitration_decisions: int = 0
        self.zero_hol_skips: int = 0

    @property
    def is_sender(self) -> bool:
        return False

    @property
    def bound_arb_port(self) -> int:
        return self._bound_arb_port

    def _resolve_endpoints(self, default_host: str, base_port: int) -> list[tuple[str, int]]:
        if self._explicit_endpoints:
            return list(self._explicit_endpoints)
        if self._connector is not None:
            raw_eps = self._connector.extra_v2.attn_group_endpoints
            if raw_eps:
                return [_parse_endpoint_spec(ep, default_host) for ep in raw_eps]
            num_groups = max(1, int(self._connector.extra_v2.num_attn_groups))
        else:
            num_groups = 1
        return [(default_host, base_port + g) for g in range(num_groups)]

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
        _ = attn_size
        self._ffn_size = int(ffn_size)
        endpoints = self._resolve_endpoints(host, port)
        num_groups = len(endpoints)
        self._group_queues = [collections.deque() for _ in range(num_groups)]
        self.group_dispatch_counts = {g: 0 for g in range(num_groups)}

        # 1. Start intra-node F0 -> F1..F{N-1} arbitration channel (zero cross-node traffic)
        if self._ffn_size > 1:
            if self._ffn_rank == 0:
                srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                bind_host = self._arb_host if self._arb_host in ("127.0.0.1", "localhost") else "0.0.0.0"
                srv.bind((bind_host, self._arb_port))
                srv.listen(max(16, self._ffn_size * 2))
                srv.settimeout(0.5)
                self._arb_server_sock = srv
                self._bound_arb_port = int(srv.getsockname()[1])

        # 2. Connect to all G A-group control leaders in parallel / retry loop
        e2f_result: list[int] | None = None
        reg_payload = json.dumps(
            {
                "role": "ffn",
                "role_rank": self._ffn_rank,
                "expert_ids": list(local_expert_ids) if local_expert_ids is not None else [],
            },
            separators=(",", ":"),
        ).encode("utf-8")

        deadline = time.monotonic() + timeout_s
        connect_cap_s = float(getattr(self, "_connect_timeout_s", 5.0))
        for g_host, g_port in endpoints:
            last_err: Exception | None = None
            connected_sock: socket.socket | None = None
            while not self._closed and time.monotonic() < deadline:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.settimeout(min(connect_cap_s, max(0.5, deadline - time.monotonic())))
                try:
                    s.connect((g_host, int(g_port)))
                    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    s.settimeout(max(1.0, deadline - time.monotonic()))
                    _sock_send_frame(s, reg_payload)
                    ack = json.loads(_sock_recv_frame(s).decode("utf-8"))
                    e2f = [int(x) for x in (ack.get("expert_to_f_rank") or [])]
                    if e2f and e2f_result is None:
                        e2f_result = e2f
                    s.setblocking(False)
                    connected_sock = s
                    break
                except OSError as exc:
                    last_err = exc
                    s.close()
                    time.sleep(0.05)
            if self._closed:
                for gs in self._group_socks:
                    try:
                        gs.close()
                    except OSError:
                        pass
                self._group_socks.clear()
                raise AFDControlPlaneClosedError("ControlMux closed during handshake")
            if connected_sock is None:
                for gs in self._group_socks:
                    try:
                        gs.close()
                    except OSError:
                        pass
                self._group_socks.clear()
                raise TimeoutError(
                    f"IndependentAGroupControlMux failed to connect to {g_host}:{g_port}: {last_err}"
                )
            self._group_socks.append(connected_sock)

        # 3. Complete intra-node F0 <-> F1..F{N-1} arbitration connections
        if self._ffn_size > 1:
            if self._ffn_rank == 0:
                assert self._arb_server_sock is not None
                followers: dict[int, socket.socket] = {}
                while not self._closed and len(followers) < (self._ffn_size - 1):
                    if time.monotonic() > deadline:
                        raise TimeoutError(
                            f"ControlMux F0 timed out waiting for local F1..F{self._ffn_size-1}: "
                            f"{len(followers)}/{self._ffn_size-1}"
                        )
                    try:
                        conn, _ = self._arb_server_sock.accept()
                        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        conn.settimeout(min(5.0, max(1.0, deadline - time.monotonic())))
                        (f_r,) = struct.unpack("!I", _sock_recv_exact(conn, 4))
                        prev_follower = followers.get(int(f_r))
                        if prev_follower is not None:
                            try:
                                prev_follower.close()
                            except OSError:
                                pass
                        followers[int(f_r)] = conn
                    except socket.timeout:
                        continue
                self._arb_follower_socks = [followers[r] for r in sorted(followers)]
                if self._arb_server_sock is not None:
                    try:
                        self._arb_server_sock.close()
                    except OSError:
                        pass
                    self._arb_server_sock = None
            else:
                arb_host = self._arb_host or "127.0.0.1"
                while not self._closed and time.monotonic() < deadline:
                    cs = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    cs.settimeout(min(connect_cap_s, max(0.5, deadline - time.monotonic())))
                    try:
                        cs.connect((arb_host, self._bound_arb_port))
                        cs.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        cs.settimeout(max(1.0, deadline - time.monotonic()))
                        cs.sendall(struct.pack("!I", self._ffn_rank))
                        cs.settimeout(1.0)
                        self._arb_client_sock = cs
                        break
                    except OSError:
                        cs.close()
                        time.sleep(0.02)
                if self._arb_client_sock is None:
                    raise TimeoutError(
                        f"ControlMux F{self._ffn_rank} failed to connect to F0 arb {arb_host}:{self._bound_arb_port}"
                    )

        # 4. Start selector-driven non-blocking receiver across all G A-group sockets
        self._rx_thread = threading.Thread(
            target=self._rx_selector_loop,
            name=f"xmesh-mux-rx-f{self._ffn_rank}",
            daemon=True,
        )
        self._rx_thread.start()
        return e2f_result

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
                        with self._rx_cond:
                            q = self._group_queues[g_id]
                            for env in decoded:
                                if env.group_id == 0 and g_id != 0:
                                    env.group_id = g_id
                                q.append(env)
                            self._rx_cond.notify_all()
        finally:
            sel.close()

    def _select_next_group_locked(self) -> int | None:
        num_g = len(self._group_queues)
        if num_g == 0:
            return None
        for off in range(num_g):
            g = (self._rr_cursor + off) % num_g
            if self._group_queues[g]:
                self._rr_cursor = (g + 1) % num_g
                if any(not self._group_queues[other] for other in range(num_g) if other != g):
                    self.zero_hol_skips += 1
                return g
        return None

    def recv_envelope(self) -> LookaheadControlEnvelope:
        num_g = len(self._group_queues)
        if num_g == 0:
            if self._closed:
                raise AFDControlPlaneClosedError("ControlMux is closed")
            raise RuntimeError("IndependentAGroupControlMux not started")

        if self._ffn_rank == 0 or self._ffn_size <= 1:
            with self._rx_cond:
                while not self._closed:
                    if self._rx_error is not None:
                        raise self._rx_error
                    chosen_g = self._select_next_group_locked()
                    if chosen_g is not None:
                        env = self._group_queues[chosen_g].popleft()
                        break
                    self._rx_cond.wait(timeout=0.05)
                else:
                    raise AFDControlPlaneClosedError("ControlMux is closed")

            self._arb_seq += 1
            if self._arb_follower_socks:
                msg = struct.pack("!QI", self._arb_seq, chosen_g)
                for fsock in self._arb_follower_socks:
                    fsock.sendall(msg)
        else:
            assert self._arb_client_sock is not None
            while not self._closed:
                try:
                    hdr = _sock_recv_exact(self._arb_client_sock, 12)
                    _seq, chosen_g = struct.unpack("!QI", hdr)
                    break
                except socket.timeout:
                    continue
                except (ConnectionError, OSError) as exc:
                    if self._closed:
                        raise AFDControlPlaneClosedError("ControlMux closed") from exc
                    raise AFDControlPlaneClosedError(f"ControlMux arb lost: {exc}") from exc
            else:
                raise AFDControlPlaneClosedError("ControlMux is closed")

            with self._rx_cond:
                while not self._closed:
                    if self._rx_error is not None:
                        raise self._rx_error
                    if self._group_queues[chosen_g]:
                        env = self._group_queues[chosen_g].popleft()
                        break
                    self._rx_cond.wait(timeout=0.05)
                else:
                    raise AFDControlPlaneClosedError("ControlMux is closed")

        self.last_active_group_id = int(chosen_g)
        self.arbitration_decisions += 1
        self.group_dispatch_counts[chosen_g] = self.group_dispatch_counts.get(chosen_g, 0) + 1
        self.last_payload = env.payload
        if self._connector is not None and hasattr(self._connector, "set_active_attn_group"):
            self._connector.set_active_attn_group(chosen_g)
        return env

    def send_dp_metadata_list(self, payload: AFDControlPayload) -> None:
        """FFN-side control mux never originates DP metadata (satisfies AFDControlPlane ABC)."""
        return None

    def recv_dp_metadata_list(self) -> AFDControlPayload:
        return self.recv_envelope().payload

    def update_state_from_dp_metadata(self, payload: AFDControlPayload) -> None:
        self.last_payload = payload
        if self._connector is not None:
            self._connector._apply_control_payload(payload)

    def close(self) -> None:
        self._closed = True
        with self._rx_cond:
            self._rx_cond.notify_all()
        for s in self._group_socks:
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                s.close()
            except OSError:
                pass
        self._group_socks.clear()
        for fs in self._arb_follower_socks:
            try:
                fs.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                fs.close()
            except OSError:
                pass
        self._arb_follower_socks.clear()
        if self._arb_client_sock is not None:
            try:
                self._arb_client_sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                self._arb_client_sock.close()
            except OSError:
                pass
            self._arb_client_sock = None
        if self._arb_server_sock is not None:
            try:
                self._arb_server_sock.close()
            except OSError:
                pass
            self._arb_server_sock = None
        if self._rx_thread is not None:
            self._rx_thread.join(timeout=2.0)
            self._rx_thread = None


# ---------------------------------------------------------------------------
# Portable Blockwise-128 FP8 Wire Codec (exact match with xmesh_graph_kernels & xmesh_ibverbs.h)
# ---------------------------------------------------------------------------
def fp8_blk128_quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Quantize [M, H] BF16/FP32 tensor into IEEE float8_e4m3fn [M, H] (stored as uint8)
    and float32 block-128 scales [M, ceil(H/128)].
    Delegates to xmesh_graph_kernels.quantize_fp8_e4m3fn_blk128 when available so
    CPU/CUDA/ROCm produce identical OCP e4m3fn bits.
    """
    if HAS_GRAPH_KERNELS and hasattr(_xgk, "quantize_fp8_e4m3fn_blk128"):
        return _xgk.quantize_fp8_e4m3fn_blk128(x)
    m, h = x.shape
    num_blocks = (h + 127) // 128
    pad_h = num_blocks * 128 - h
    xf = x.float()
    if pad_h > 0:
        xf = torch.nn.functional.pad(xf, (0, pad_h))
    blocks = xf.view(m, num_blocks, 128)
    amax = blocks.abs().amax(dim=-1).clamp(min=1e-12)
    scales = amax / 448.0
    normed = (blocks / scales.unsqueeze(-1)).clamp(-448.0, 448.0).reshape(m, num_blocks * 128)[:, :h]
    if hasattr(torch, "float8_e4m3fn"):
        try:
            q_fp8 = normed.to(torch.float8_e4m3fn)
            return q_fp8.view(torch.uint8), scales.to(torch.float32)
        except Exception:
            pass
    q_i8 = torch.round((normed / 448.0) * 127.0).clamp(-127, 127).to(torch.int8)
    return q_i8.view(torch.uint8), (amax / 127.0).to(torch.float32)


def fp8_blk128_dequantize(
    q_u8: torch.Tensor,
    scales: torch.Tensor,
    out_dtype: Any = None,
) -> torch.Tensor:
    """Dequantize [M, H] uint8 + [M, ceil(H/128)] fp32 scales back to BF16/FP32."""
    if out_dtype is None:
        out_dtype = torch.bfloat16
    if HAS_GRAPH_KERNELS and hasattr(_xgk, "dequantize_fp8_e4m3fn_blk128"):
        return _xgk.dequantize_fp8_e4m3fn_blk128(q_u8, scales).to(out_dtype)
    m, h = q_u8.shape
    num_blocks = scales.shape[1]
    if hasattr(torch, "float8_e4m3fn"):
        try:
            qf = q_u8.view(torch.float8_e4m3fn).float()
        except Exception:
            qf = q_u8.view(torch.int8).float()
    else:
        qf = q_u8.view(torch.int8).float()
    pad_h = num_blocks * 128 - h
    if pad_h > 0:
        qf = torch.nn.functional.pad(qf, (0, pad_h))
    deq = (qf.view(m, num_blocks, 128) * scales.float().unsqueeze(-1)).reshape(m, num_blocks * 128)[:, :h]
    return deq.to(out_dtype)


def pack_fp8_blk128_wire(x: torch.Tensor) -> torch.Tensor:
    """Pack [M, H] into contiguous uint8 wire buffer [M, H + ceil(H/128)*4]."""
    m, h = x.shape
    if m == 0:
        num_blocks = (h + 127) // 128
        return torch.empty((0, h + num_blocks * 4), dtype=torch.uint8, device=x.device)
    q_u8, scales = fp8_blk128_quantize(x)
    scales_u8 = scales.contiguous().view(torch.uint8).reshape(m, -1)
    return torch.cat([q_u8, scales_u8], dim=1).contiguous()


def unpack_fp8_blk128_wire(
    packed: torch.Tensor,
    hidden_size: int,
    out_dtype: Any = None,
) -> torch.Tensor:
    """Unpack [M, H + ceil(H/128)*4] uint8 wire buffer back to [M, H] out_dtype."""
    if out_dtype is None:
        out_dtype = torch.bfloat16
    m = packed.shape[0]
    num_blocks = (hidden_size + 127) // 128
    if m == 0:
        return torch.empty((0, hidden_size), dtype=out_dtype, device=packed.device)
    q_u8 = packed[:, :hidden_size]
    scales = packed[:, hidden_size : hidden_size + num_blocks * 4].contiguous().view(torch.float32)
    return fp8_blk128_dequantize(q_u8, scales, out_dtype=out_dtype)


# ---------------------------------------------------------------------------
# Graph-Mode Static Ring Buffers & Doorbell State
# ---------------------------------------------------------------------------
@dataclass
class XMeshTransferStateV2(XMeshTransferState):
    """Extended transfer state carrying static padded row slots & peer offsets for Graph Mode."""

    row_expert_slot: Any = None
    peer_offsets: Any = None
    peer_tokens_tensor: Any = None
    max_unique_tokens: int = 0
    token_row_map: Any = None
    _deferred_out_rows: Any = None
    is_direct_kway: bool = False
    unique_e: Any = None
    unique_w: Any = None
    deferred_recv_ring: Any = None
    deferred_wire_id: int = 0
    deferred_num_local_e: int = 0


def static_grouped_swiglu_moe(
    x_padded: Any,
    row_expert_slot: Any,
    row_topk_weights: Any,
    recv_count_psum: Any,
    w13: Any,
    w2: Any,
    out_rows: Any | None = None,
    *,
    zero_init: bool = True,
) -> Any:
    """
    Zero-sync static Grouped SwiGLU MoE execution on [M_max, H] with sentinel row_expert_slot == -1.
    ZERO Python loop over experts, ZERO .item(), ZERO .tolist(), ZERO torch.nonzero(),
    100% CUDAGraph / HIPGraph capturable.
    """
    m_max, h = x_padded.shape
    e_local = int(w13.shape[0])
    inter = int(w2.shape[2])
    if out_rows is None:
        out_rows = torch.empty_like(x_padded)
    elif zero_init:
        out_rows.zero_()

    valid = row_expert_slot >= 0
    safe_slot = row_expert_slot.clamp(0, max(0, e_local - 1)).to(torch.int64)

    # Static bucketed batched GEMM via one-hot expert routing without Python expert loop:
    # For small/medium M_max (<= 4096) or CPU fallback, compute fixed-capacity [E_local, C_cap, H]
    # or vectorized masked projection when memory is bounded.
    # On GPU with large M_max, scatter into [E_local, C_cap, H] using per-expert local offset
    # derived purely from recv_count_psum (ZERO .item() / .tolist()).
    prev_psum = torch.cat(
        [torch.zeros((1,), dtype=recv_count_psum.dtype, device=recv_count_psum.device), recv_count_psum[:-1]]
    )
    row_idx = torch.arange(m_max, dtype=torch.int64, device=x_padded.device)
    # Local offset within expert bucket: row_idx - prev_psum[safe_slot]
    local_pos = (row_idx - prev_psum[safe_slot].to(torch.int64)).clamp(min=0)

    # Estimate static bucket cap from M_max: full M_max if <= 256 MiB, else bounded cap
    if e_local * m_max * h * 2 <= 256 * 1024 * 1024:
        bucket_cap = m_max
    else:
        bucket_cap = min(m_max, max(256, (m_max // max(1, e_local // 4)) + 128))
    in_bucket = valid & (local_pos < bucket_cap)
    safe_pos = torch.where(in_bucket, local_pos, torch.zeros_like(local_pos))

    x_buckets = torch.zeros((e_local, bucket_cap, h), dtype=x_padded.dtype, device=x_padded.device)
    # Only scatter valid rows (mask invalid rows to zero before scatter)
    x_masked = torch.where(in_bucket.unsqueeze(-1), x_padded, torch.zeros_like(x_padded))
    x_buckets.index_put_((safe_slot, safe_pos), x_masked, accumulate=True)

    # Single batched GEMM for all E_local experts!
    gu = torch.bmm(x_buckets, w13.to(x_padded.dtype).transpose(1, 2))  # [E_local, bucket_cap, 2*I]
    act = F.silu(gu[:, :, :inter]) * gu[:, :, inter:]
    y_buckets = torch.bmm(act, w2.to(x_padded.dtype).transpose(1, 2))  # [E_local, bucket_cap, H]

    gathered_y = y_buckets[safe_slot, safe_pos]  # [M_max, H]
    scaled_y = gathered_y * (row_topk_weights.to(gathered_y.dtype) * in_bucket.to(gathered_y.dtype)).unsqueeze(-1)
    out_rows.copy_(scaled_y)
    return out_rows


@dataclass
class _GraphAttentionBuffers:
    max_tokens: int
    send_ring: torch.Tensor         # [max_mb, num_f, slot_bytes_or_elems]
    recv_ring: torch.Tensor         # [max_mb, num_f, slot_bytes_or_elems]
    peer_token_mask: torch.Tensor   # [max_mb, num_f, max_tokens] bool/int32 static mask
    peer_counts: torch.Tensor       # [max_mb, num_f] int32


@dataclass
class _GraphFFNBuffers:
    max_padded_rows: int
    x_padded: torch.Tensor          # [max_padded_rows, H] bf16
    row_tok_map: torch.Tensor       # [max_padded_rows] int64
    row_weights: torch.Tensor       # [max_padded_rows] float32
    topk_ids_padded: torch.Tensor   # [max_padded_rows, 1] int32 (-1 sentinel on tail)
    recv_count_psum: torch.Tensor   # [E_local] int32
    global_to_local_slot: torch.Tensor  # [num_experts] int32 (-1 for non-local)


# ---------------------------------------------------------------------------
# XMeshAFDConnectorV2
# ---------------------------------------------------------------------------
class XMeshAFDConnectorV2(XMeshAFDConnector):
    """
    Round 5 Production AFD Connector:
      - Model-agnostic via AFDModelSpec (5+ architectures)
      - graph_mode=True (zero torch.nonzero, zero .item(), CUDAGraph-capturable)
      - wire_dtype="fp8_blk128" (-48.4% wire traffic) or "bf16"
      - Lookahead t+1 coordinator (0-wait step metadata overlap)
      - M3 EPLBSyncManager (atomic route_epoch LUT swap)
      - M4 CellHealthWatchdog (<50ms fault detection & F-hot-standby failover)
    """

    @classmethod
    def parse_extra_config(cls, raw: Mapping[str, Any] | None) -> XMeshAFDExtraInfoV2:
        return XMeshAFDExtraInfoV2.from_mapping(raw)

    def __init__(
        self,
        rank: int,
        local_rank: int,
        vllm_config: Any,
        afd_config: AFDConfig,
        role_rank: int,
        *,
        mock_bus: MockMeshBus | None = None,
        control_plane_override: AFDControlPlane | None = None,
        graph_mode: bool | None = None,
        wire_dtype: str | None = None,
        enable_lookahead_t1: bool | None = None,
        model_spec: AFDModelSpec | None = None,
        eplb_sync_manager: EPLBSyncManager | None = None,
        cell_watchdog: CellHealthWatchdog | None = None,
    ) -> None:
        super().__init__(
            rank,
            local_rank,
            vllm_config,
            afd_config,
            role_rank,
            mock_bus=mock_bus,
            control_plane_override=control_plane_override,
        )
        self.extra_v2: XMeshAFDExtraInfoV2 = (
            self.extra_info
            if isinstance(self.extra_info, XMeshAFDExtraInfoV2)
            else XMeshAFDExtraInfoV2.from_mapping(self.extra_info.to_mapping())
        )
        self.num_attn_groups: int = max(1, int(self.extra_v2.num_attn_groups))
        self.attn_group_id: int = int(self.extra_v2.attn_group_id)
        self.group_local_rank: int = int(role_rank)
        self.effective_attn_group_size: int = (
            int(self.extra_v2.attn_group_size)
            if self.extra_v2.attn_group_size > 0
            else max(1, self.attn_size // self.num_attn_groups)
        )
        if self.is_attn and self.num_attn_groups > 1:
            self.role_rank = self.attn_group_id * self.effective_attn_group_size + self.group_local_rank
        self._active_attn_group_id: int = 0 if self.num_attn_groups <= 1 else -1
        self._active_attn_group_mask: int = 1 if self.num_attn_groups <= 1 else 0
        self._active_attn_group_mask_per_mb: list[int] = [0] * 8
        self._use_per_mb_group_mask: bool = False
        self._tx_step_seq: int = 0
        self._cached_overflow_events: int = 0

        if control_plane_override is None:
            if self.is_ffn and self.num_attn_groups > 1:
                if self.extra_v2.enable_layer_coalescing:
                    from layer_coalescing_mux import LayerCoalescingControlMux

                    self.control_plane = LayerCoalescingControlMux(
                        self,
                        arb_host=self.extra_v2.ffn_arb_host,
                        arb_port=self.extra_v2.ffn_arb_port,
                        enable_layer_coalescing=True,
                        coalesce_window_us=self.extra_v2.coalesce_window_us,
                        active_group_ttl_ms=self.extra_v2.active_group_ttl_ms,
                        enable_supergroup_pingpong=self.extra_v2.enable_supergroup_pingpong,
                    )
                else:
                    self.control_plane = IndependentAGroupControlMux(
                        self,
                        arb_host=self.extra_v2.ffn_arb_host,
                        arb_port=self.extra_v2.ffn_arb_port,
                    )
            else:
                self.control_plane = XMeshAFDControlPlaneV2(self)

        # Resolve AFDModelSpec (explicit -> hf_text_config -> arch_name preset -> GLM-5.3 default)
        if model_spec is not None:
            self.model_spec = model_spec
        else:
            hf_text = getattr(getattr(vllm_config, "model_config", None), "hf_text_config", None)
            if hf_text is not None and hasattr(hf_text, "__dict__"):
                try:
                    self.model_spec = DEFAULT_MODEL_REGISTRY.from_hf_config(
                        vars(hf_text), arch_override=self.extra_v2.arch_name
                    )
                except Exception:
                    self.model_spec = get_model_spec(self.extra_v2.arch_name)
            else:
                self.model_spec = get_model_spec(self.extra_v2.arch_name)

        # Override model dims authoritatively from model_spec when vllm_config lacks them
        hf_text = getattr(getattr(vllm_config, "model_config", None), "hf_text_config", None)
        if hf_text is None or not hasattr(hf_text, "hidden_size"):
            self.hidden_size = self.model_spec.hidden_size
        if hf_text is None or not hasattr(hf_text, "n_routed_experts"):
            self.num_experts = self.model_spec.num_routed_experts
        if hf_text is None or not hasattr(hf_text, "num_experts_per_tok"):
            self.top_k = self.model_spec.top_k
        if hf_text is None or not hasattr(hf_text, "routed_scaling_factor"):
            self.routed_scaling_factor = self.model_spec.routed_scaling_factor
        self.meta_ints_per_token = 1 + 2 * self.top_k

        self.graph_mode: bool = (
            bool(graph_mode) if graph_mode is not None else self.extra_v2.graph_mode
        )
        self.wire_dtype: str = normalize_wire_dtype(
            wire_dtype if wire_dtype is not None else self.extra_v2.wire_dtype
        )
        # In live vLLM serve workers, GPUFFNModelRunner synchronously calls
        # control_plane.recv_dp_metadata_list() on _ffn_sock, so do not start
        # a competing LookaheadT1Coordinator receiver thread unless explicitly requested.
        raw_extra = getattr(afd_config, "connector_extra_config", None) or {}
        env_la = os.environ.get("ENABLE_LOOKAHEAD_T1", "").strip().lower()
        if enable_lookahead_t1 is not None:
            self.enable_lookahead_t1 = bool(enable_lookahead_t1)
        elif "enable_lookahead_t1" in raw_extra:
            self.enable_lookahead_t1 = bool(raw_extra["enable_lookahead_t1"])
        elif env_la in ("1", "true", "yes", "on"):
            self.enable_lookahead_t1 = True
        elif env_la in ("0", "false", "no", "off"):
            self.enable_lookahead_t1 = False
        elif hasattr(vllm_config, "scheduler_config") and os.environ.get("XMESH_FORCE_LOOKAHEAD_T1") != "1":
            self.enable_lookahead_t1 = False
        else:
            self.enable_lookahead_t1 = self.extra_v2.enable_lookahead_t1

        self.eplb_manager: EPLBSyncManager | None = eplb_sync_manager
        self.cell_watchdog: CellHealthWatchdog = cell_watchdog or CellHealthWatchdog(
            cell_id=f"cell-{self.extra_v2.arch_name}",
            watchdog_timeout_ms=self.extra_v2.watchdog_timeout_ms,
        )
        self.kv_isolator: AKVReceiveStreamIsolator = AKVReceiveStreamIsolator(
            device=self.device if HAS_TORCH else None
        )
        self.lookahead_coord: LookaheadT1Coordinator | None = None
        self.graph_proxy: GraphProxyHandle | None = None

        self._gpu_global_to_local_slot: torch.Tensor | None = None
        self._graph_attn_bufs: _GraphAttentionBuffers | None = None
        self._graph_ffn_bufs: _GraphFFNBuffers | None = None
        self._current_step_id: int = 0
        self._wire_bytes_sent: int = 0
        self._wire_bytes_recv: int = 0
        # Static zero-sync ring buffers (used on graph_mode=True even under MockMeshBus)
        self._static_a_send_ring: torch.Tensor | None = None
        self._static_a_recv_ring: torch.Tensor | None = None
        self._static_f_recv_ring: torch.Tensor | None = None
        self._static_f_send_ring: torch.Tensor | None = None
        self._static_slot_bytes: int = 0
        self._static_t2p_pending: dict[tuple[int, int], Any] = {}
        self._static_pt_pending: dict[tuple[int, int], Any] = {}
        self._static_a_pt_send: list[torch.Tensor] = []
        self._static_a_pnb_send: list[torch.Tensor] = []
        self._static_a_pt_recv: list[torch.Tensor] = []
        self._static_a_err: list[torch.Tensor] = []
        self._static_a_ml: list[torch.Tensor] = []
        self._static_a_t2p: list[torch.Tensor] = []
        self._static_f_pt_recv: list[torch.Tensor] = []
        self._static_f_pnb_send: list[torch.Tensor] = []
        self._static_f_err: list[torch.Tensor] = []
        self._static_f_ml: list[torch.Tensor] = []
        self._static_f_scratch_per_stage: list[dict[str, Any]] = []
        if self.is_attn and HAS_TORCH and str(self.device) != "cpu":
            try:
                import r19_dsa_ops  # type: ignore[import-not-found]

                r19_dsa_ops.install_runtime_hooks(device=self.device)
            except Exception as exc:
                print(
                    f"[XMeshAFDConnectorV2] WARNING: r19_dsa_ops hook install skipped: {exc}",
                    file=sys.stderr,
                )
            try:
                import r19_attn_ops  # type: ignore[import-not-found]

                r19_attn_ops.install_runtime_hooks(device=self.device)
            except Exception as exc:
                print(
                    f"[XMeshAFDConnectorV2] WARNING: r19_attn_ops hook install skipped: {exc}",
                    file=sys.stderr,
                )
            try:
                import r20_lmhead_ops  # type: ignore[import-not-found]

                r20_lmhead_ops.install_runtime_hooks()
            except Exception as exc:
                print(
                    f"[XMeshAFDConnectorV2] WARNING: r20_lmhead_ops hook install skipped: {exc}",
                    file=sys.stderr,
                )
            try:
                import r21_mtp_ops  # type: ignore[import-not-found]

                r21_mtp_ops.install_runtime_hooks()
            except Exception as exc:
                print(
                    f"[XMeshAFDConnectorV2] WARNING: r21_mtp_ops hook install skipped: {exc}",
                    file=sys.stderr,
                )
        self._static_f_expert_map: torch.Tensor | None = None
        self._static_f_u_cap: int = 0
        self._static_f_m_cap: int = 0
        self._doorbell_slots: list[dict[str, Any]] = [
            {"go_seq": 0, "op_type": 0, "mb_id": mb, "layer_id": 0, "wire_dtype": WIRE_FP8_BLK128}
            for mb in range(max(1, self.extra_v2.max_microbatches) * 2)
        ]
        self._recv_flags: list[dict[str, Any]] = [
            {"ready_seq": 0, "matched_layer_id": 0, "error_code": 0}
            for _ in range(max(1, self.extra_v2.max_microbatches) * 2)
        ]
        self._hot_reload_epoch: int = 0
        self._hot_reload_tx_snapshots: dict[str, dict[str, Any]] = {}
        self._hot_reload_server: Any = None
        self._hot_reload_thread: Any = None
        self._hot_reload_applied_count: int = 0
        self._hot_reload_fused_calls: int = 0
        self._hot_reload_pack_v2_calls: int = 0
        if self.is_ffn:
            hr_base = int(os.environ.get("XMESH_HOT_RELOAD_PORT_BASE", "0") or "0")
            if hr_base > 0:
                self._start_hot_reload_agent(hr_base + int(self.role_rank))

    @property
    def route_epoch(self) -> int:
        return self.eplb_manager.route_epoch if self.eplb_manager is not None else 1

    @property
    def active_attn_group_id(self) -> int:
        return self._active_attn_group_id

    @property
    def active_attn_group_mask(self) -> int:
        return self._active_attn_group_mask

    def set_active_attn_group(self, group_id: int) -> None:
        gid = int(group_id)
        self._active_attn_group_id = gid
        self._active_attn_group_mask = 0 if gid < 0 else (1 << gid)
        self._use_per_mb_group_mask = False
        if self._comm is not None and hasattr(self._comm, "set_active_attn_group"):
            self._comm.set_active_attn_group(gid)

    def set_active_attn_group_mask(self, group_mask: int) -> None:
        mask = int(group_mask)
        self._active_attn_group_mask = mask
        self._use_per_mb_group_mask = False
        if mask > 0 and (mask & (mask - 1)) == 0:
            self._active_attn_group_id = mask.bit_length() - 1
        elif mask == 0:
            self._active_attn_group_id = -1
        else:
            self._active_attn_group_id = -1
        if self._comm is not None:
            if hasattr(self._comm, "set_active_attn_group_mask"):
                self._comm.set_active_attn_group_mask(mask)
            elif self._active_attn_group_id >= 0 and hasattr(self._comm, "set_active_attn_group"):
                self._comm.set_active_attn_group(self._active_attn_group_id)

    def set_mb_attn_group_mask(self, mb_id: int, group_mask: int) -> None:
        mb = int(mb_id)
        mask = int(group_mask)
        if 0 <= mb < len(self._active_attn_group_mask_per_mb):
            self._active_attn_group_mask_per_mb[mb] = mask
        self._use_per_mb_group_mask = True
        if self._comm is not None and hasattr(self._comm, "set_mb_attn_group_mask"):
            self._comm.set_mb_attn_group_mask(mb, mask)

    def get_mb_attn_group_mask(self, mb_id: int) -> int:
        mb = int(mb_id)
        if self._comm is not None and hasattr(self._comm, "get_mb_attn_group_mask"):
            return int(self._comm.get_mb_attn_group_mask(mb))
        if self._use_per_mb_group_mask and 0 <= mb < len(self._active_attn_group_mask_per_mb):
            return int(self._active_attn_group_mask_per_mb[mb])
        return int(self._active_attn_group_mask)

    def init_afd_connector(
        self,
        *,
        moe_layer_indices: Sequence[int] | None = None,
        local_experts: Mapping[int, FFNLocalExperts] | None = None,
    ) -> None:
        if moe_layer_indices is None and self.model_spec is not None:
            moe_layer_indices = self.model_spec.moe_layer_indices

        if self._initialized:
            return

        if moe_layer_indices is not None:
            self._moe_layer_indices = tuple(int(x) for x in moe_layer_indices)
        if local_experts is not None:
            self._local_experts = dict(local_experts)

        coord_host = self.extra.coord_host or self.afd_config.host
        coord_port = int(self.extra.coord_port or self.afd_config.port)
        ctrl_port = int(self.extra.control_port)
        ctrl_host = self.extra_v2.control_host or (
            "127.0.0.1" if (self.is_attn and self.num_attn_groups > 1) else coord_host
        )

        exchanged_e2f: list[int] | None = None
        if isinstance(self.control_plane, (XMeshAFDControlPlane, IndependentAGroupControlMux)):
            local_eids: list[int] | None = None
            if self.is_ffn and self._moe_layer_indices and self._moe_layer_indices[0] in self._local_experts:
                local_eids = [int(x) for x in self._local_experts[self._moe_layer_indices[0]].expert_ids]
            cp_attn_size = (
                self.effective_attn_group_size
                if (self.is_attn and self.num_attn_groups > 1)
                else self.attn_size
            )
            exchanged_e2f = self.control_plane.start_endpoint(
                host=ctrl_host,
                port=ctrl_port,
                ffn_size=self.ffn_size,
                timeout_s=self.extra.timeout_s,
                attn_size=cp_attn_size,
                local_expert_ids=local_eids,
                num_experts=self.num_experts,
            )

        start_coord = (
            self.extra.backend == "ibverbs"
            and self.is_attn
            and self.role_rank == 0
        )
        xmesh_cfg = XMeshConfig(
            role="F" if self.is_ffn else "A",
            role_rank=self.role_rank,
            num_a=self.attn_size,
            num_f=self.ffn_size,
            coord_host=coord_host,
            coord_port=coord_port,
            hidden_size=self.hidden_size,
            meta_ints_per_token=self.meta_ints_per_token,
            max_tokens_per_peer=self.extra.max_tokens_per_peer,
            max_microbatches=self.extra.max_microbatches,
            devices=self.extra.devices,
            rail_affinity=self.extra_v2.rail_affinity,
            local_gpu_id=self.resolved_local_gpu_id,
            rail_mode=self.extra_v2.rail_mode,
            stripe_threshold=self.extra_v2.stripe_threshold,
            mr_mode=self.extra.mr_mode,
            device=str(self.device),
            use_grh=self.extra.use_grh,
            gid_index=self.extra.gid_index,
            backend=self.extra.backend,
            lib_path=self.extra.lib_path,
            start_embedded_coord=start_coord,
            wire_dtype=self.wire_dtype,
            watchdog_timeout_ms=int(self.extra_v2.watchdog_timeout_ms),
            proxy_cpu_core_id=self.extra_v2.cpu_core_id,
            num_attn_groups=self.num_attn_groups,
            attn_group_size=self.effective_attn_group_size,
        )
        self._comm = XMeshCommunicator(xmesh_cfg, mock_bus=self._mock_bus)
        if self.is_ffn and self.num_attn_groups > 1:
            self._comm.set_attn_group_topology(
                self.num_attn_groups, self.effective_attn_group_size
            )
        self._build_expert_placement(exchanged_e2f=exchanged_e2f)
        self._initialized = True

        # Start GraphProxyHandle when graph_mode is active on ibverbs backend (or explicitly requested)
        if self.graph_mode and self.extra.backend == "ibverbs":
            from xmesh_py import XMESH_DEFAULT_RING_SLOTS
            self.graph_proxy = self._comm.start_graph_proxy(
                cpu_core_id=self.extra_v2.cpu_core_id,
                watchdog_timeout_ms=int(self.extra_v2.watchdog_timeout_ms),
                register_gpu_mapped=(str(self.device) != "cpu"),
                slots_per_mb=XMESH_DEFAULT_RING_SLOTS,
            )
            if self.graph_proxy is not None and str(self.device) != "cpu":
                arrays = getattr(self.graph_proxy, "arrays", None)
                db_gpu = int(getattr(arrays, "send_doorbells_gpu_ptr", 0)) if arrays is not None else 0
                rf_gpu = int(getattr(arrays, "recv_flags_gpu_ptr", 0)) if arrays is not None else 0
                if db_gpu == 0 or rf_gpu == 0:
                    raise RuntimeError(
                        f"graph_mode=True requires GPU-mapped doorbell/recv_flags on {self.device}, "
                        f"got send_doorbells_gpu_ptr={db_gpu}, recv_flags_gpu_ptr={rf_gpu}"
                    )
                if HAS_GRAPH_KERNELS and hasattr(_xgk, "xmesh_prewarm_proxy_slot_tensors"):
                    _xgk.xmesh_prewarm_proxy_slot_tensors(self.graph_proxy, self.device)
                if HAS_GRAPH_KERNELS and hasattr(_xgk, "xmesh_prewarm_triton_kernels"):
                    wire_id = WIRE_FP8_BLK128 if self.wire_dtype == "fp8_blk128" else WIRE_BF16
                    num_local_e = max(1, len(self._local_global_to_slot)) if self.is_ffn else 1
                    _xgk.xmesh_prewarm_triton_kernels(
                        role="F" if self.is_ffn else "A",
                        device=self.device,
                        num_peers=self.attn_size if self.is_ffn else self.ffn_size,
                        hidden_size=self.hidden_size,
                        top_k=self.top_k,
                        num_experts=self.num_experts,
                        num_local_experts=num_local_e,
                        wire_dtype=wire_id,
                    )

        # Initialize EPLBSyncManager if enabled and not injected
        if self.eplb_manager is None and self.extra_v2.enable_dynamic_eplb:
            init_e2f = (
                self._expert_to_f_rank.detach().cpu().tolist()
                if HAS_TORCH and self._expert_to_f_rank is not None
                else None
            )
            self.eplb_manager = EPLBSyncManager(
                num_experts=self.num_experts,
                num_f_ranks=self.ffn_size,
                num_redundant_experts=self.extra_v2.num_redundant_experts,
                initial_expert_to_f_rank=init_e2f,
            )

        if HAS_TORCH:
            self._init_static_graph_buffers()

        # Initialize Lookahead t+1 coordinator
        if self.enable_lookahead_t1 and self.control_plane is not None:
            is_sender = self.is_attn and self.group_local_rank == 0 and hasattr(self.control_plane, "send_dp_metadata_list")
            is_receiver = (
                self.is_ffn
                and hasattr(self.control_plane, "recv_dp_metadata_list")
                and not isinstance(self.control_plane, IndependentAGroupControlMux)
            )
            if is_sender or is_receiver:
                self.lookahead_coord = LookaheadT1Coordinator(
                    self.control_plane,
                    is_sender=is_sender,
                    is_receiver=is_receiver,
                    on_epoch_update=self._handle_remote_epoch_update,
                )
                self.lookahead_coord.start()

    def _init_static_graph_buffers(self) -> None:
        dev = self.device
        max_mb = max(1, self.extra_v2.max_microbatches)
        max_tok = max(1, self.extra_v2.max_tokens_per_peer)
        stride_disp = (self.hidden_size * 2) + self.meta_ints_per_token * 4
        slot_b = self._comm.slot_bytes if self._comm is not None else max(4096, ((max_tok * stride_disp + 4095) // 4096) * 4096)
        self._static_slot_bytes = slot_b
        if self.is_attn:
            num_f = max(1, self.ffn_size)
            self._static_a_send_ring = torch.zeros(
                (max_mb, num_f, slot_b), dtype=torch.uint8, device=dev
            )
            self._static_a_recv_ring = torch.zeros(
                (2, max_mb, num_f, slot_b), dtype=torch.uint8, device=dev
            )
            self._static_a_pt_send = [torch.zeros((num_f,), dtype=torch.int32, device=dev) for _ in range(max_mb)]
            self._static_a_pnb_send = [torch.zeros((num_f,), dtype=torch.int64, device=dev) for _ in range(max_mb)]
            self._static_a_pt_recv = [torch.zeros((num_f,), dtype=torch.int32, device=dev) for _ in range(max_mb)]
            self._static_a_err = [torch.zeros((1,), dtype=torch.int32, device=dev) for _ in range(max_mb)]
            self._static_a_ml = [torch.zeros((1,), dtype=torch.int32, device=dev) for _ in range(max_mb)]
            self._static_a_t2p = [torch.full((max_tok, num_f), -1, dtype=torch.int32, device=dev) for _ in range(max_mb)]
        if self.is_ffn:
            num_a = max(1, self.attn_size)
            self._static_f_recv_ring = torch.zeros(
                (2, max_mb, num_a, slot_b), dtype=torch.uint8, device=dev
            )
            self._static_f_send_ring = torch.zeros(
                (max_mb, num_a, slot_b), dtype=torch.uint8, device=dev
            )
            self._static_f_pt_recv = [torch.zeros((num_a,), dtype=torch.int32, device=dev) for _ in range(max_mb)]
            self._static_f_pnb_send = [torch.zeros((num_a,), dtype=torch.int64, device=dev) for _ in range(max_mb)]
            self._static_f_err = [torch.zeros((1,), dtype=torch.int32, device=dev) for _ in range(max_mb)]
            self._static_f_ml = [torch.zeros((1,), dtype=torch.int32, device=dev) for _ in range(max_mb)]
            lut = torch.full((self.num_experts,), -1, dtype=torch.int32, device=dev)
            for gid, slot_idx in self._local_global_to_slot.items():
                if 0 <= gid < self.num_experts:
                    lut[gid] = int(slot_idx)
            self._gpu_global_to_local_slot = lut

            m_max = max(max_tok * self.top_k, self.extra_v2.max_padded_rows)
            u_cap = max(max_tok, min(max_tok * num_a, max(65536, max_tok)))
            num_local_e = max(1, len(self._local_global_to_slot))
            self._static_f_u_cap = u_cap
            self._static_f_m_cap = m_max
            expert_map = torch.arange(num_local_e + 1, dtype=torch.int32, device=dev)
            expert_map[-1] = -1
            self._static_f_expert_map = expert_map
            self._static_f_scratch_per_stage = [
                {
                    "x_padded": torch.zeros((m_max, self.hidden_size), dtype=torch.bfloat16, device=dev),
                    "out_rows": torch.zeros((m_max, self.hidden_size), dtype=torch.bfloat16, device=dev),
                    "row_weights": torch.zeros((m_max,), dtype=torch.float32, device=dev),
                    "row_expert_slot": torch.full((m_max,), -1, dtype=torch.int32, device=dev),
                    "row_token_map": torch.full((m_max,), -1, dtype=torch.int32, device=dev),
                    "recv_count_psum": torch.zeros((num_local_e,), dtype=torch.int32, device=dev),
                    "peer_offsets": torch.zeros((num_a,), dtype=torch.int32, device=dev),
                    "num_unique": torch.zeros((1,), dtype=torch.int32, device=dev),
                    "scratch_unique_x": torch.zeros((u_cap, self.hidden_size), dtype=torch.bfloat16, device=dev),
                    "scratch_unique_e": torch.full((u_cap, self.top_k), -1, dtype=torch.int32, device=dev),
                    "scratch_unique_w": torch.zeros((u_cap, self.top_k), dtype=torch.float32, device=dev),
                    "scratch_expert_counts": torch.zeros((num_local_e,), dtype=torch.int32, device=dev),
                    "scratch_expert_offsets": torch.zeros((num_local_e,), dtype=torch.int32, device=dev),
                    "scratch_expert_cursors": torch.zeros((num_local_e,), dtype=torch.int32, device=dev),
                    "reduce_sink": torch.zeros((u_cap + 1, self.hidden_size), dtype=torch.bfloat16, device=dev),
                    "direct_out_u": torch.zeros((u_cap, self.hidden_size), dtype=torch.bfloat16, device=dev),
                    "direct_x_fp4": torch.zeros((u_cap, self.hidden_size // 2), dtype=torch.uint8, device=dev),
                    "direct_x_sf": torch.zeros((u_cap, self.hidden_size // 16), dtype=torch.uint8, device=dev),
                    "direct_ws13": None,
                    "direct_ws2": None,
                    "token_row_map": torch.full((u_cap, self.top_k), -1, dtype=torch.int32, device=dev),
                    "overflow_count": torch.zeros((1,), dtype=torch.int32, device=dev),
                }
                for _ in range(max_mb)
            ]
            s0 = self._static_f_scratch_per_stage[0]
            self._graph_ffn_bufs = _GraphFFNBuffers(
                max_padded_rows=m_max,
                x_padded=s0["x_padded"],
                row_tok_map=s0["row_token_map"].to(torch.int64),
                row_weights=s0["row_weights"],
                topk_ids_padded=torch.full((m_max, 1), -1, dtype=torch.int32, device=dev),
                recv_count_psum=s0["recv_count_psum"],
                global_to_local_slot=lut,
            )

    def _compute_tight_m_max(self, u_max: int, max_cap_m: int) -> int:
        top_k = int(getattr(self, "top_k", 8))
        ffn_size = int(getattr(self, "ffn_size", 1))
        full_m = max(1, int(u_max) * top_k)
        extra_v2 = getattr(self, "extra_v2", None)
        ep_tight = bool(getattr(extra_v2, "ep_tight_m_cap", False)) if extra_v2 is not None else False
        if ep_tight and ffn_size >= 4:
            skew = max(0.05, float(getattr(extra_v2, "ep_skew_factor", 2.5)))
            tight_raw = math.ceil((float(u_max) * float(top_k) / float(ffn_size)) * skew)
            tight_aligned = ((max(1, tight_raw) + 63) // 64) * 64
            m_max = max(64, min(full_m, tight_aligned))
            return max(1, min(max_cap_m, m_max))
        return max(1, min(max_cap_m, full_m))

    def get_ep_tight_m_overflow_events(self) -> int:
        if not HAS_TORCH or not self._static_f_scratch_per_stage:
            return int(self._cached_overflow_events)
        if hasattr(torch, "cuda"):
            is_cap = getattr(torch.cuda, "is_current_stream_capturing", None)
            if callable(is_cap) and is_cap():
                return int(self._cached_overflow_events)
        total = 0
        for st in self._static_f_scratch_per_stage:
            oc = st.get("overflow_count")
            if oc is not None:
                total += int(oc.detach().cpu().reshape(-1)[0].item())
        self._cached_overflow_events = total
        return total

    def _resolve_ffn_static_caps(self, stage_idx: int) -> tuple[int, int]:
        max_cap_u = self._static_f_u_cap or max(1, self.extra_v2.max_tokens_per_peer * max(1, self.attn_size))
        max_cap_m = self._static_f_m_cap or max(1, self.extra_v2.max_padded_rows)
        dp_meta = self._stage_dp_metadata.get(stage_idx)
        if dp_meta is not None:
            vals = getattr(dp_meta, "num_tokens_across_dp_cpu", None)
            if vals is not None:
                dp_counts = [int(v) for v in (vals.tolist() if hasattr(vals, "tolist") else vals)]
                dp_size = max(1, len(dp_counts))
                group_sz = getattr(self, "effective_attn_group_size", self.attn_size)
                eff_a = (
                    group_sz
                    if (getattr(self, "num_attn_groups", 1) > 1 and dp_size <= group_sz)
                    else self.attn_size
                )
                tp_size = max(1, eff_a // dp_size) if eff_a >= dp_size else 1
                total_dp = sum(((max(0, c) + tp_size - 1) // tp_size) * tp_size for c in dp_counts)
                u_max = max(1, min(max_cap_u, total_dp))
                m_max = XMeshAFDConnectorV2._compute_tight_m_max(self, u_max, max_cap_m)
                return u_max, m_max
        active_groups = (
            max(1, bin(int(self._active_attn_group_mask) & 0xFFFFFFFFFFFFFFFF).count("1"))
            if getattr(self, "_active_attn_group_mask", 0) > 0
            else 1
        )
        u_max = max(1, min(max_cap_u, self.extra_v2.max_tokens_per_peer * active_groups))
        m_max = XMeshAFDConnectorV2._compute_tight_m_max(self, u_max, max_cap_m)
        return u_max, m_max

    def _handle_remote_epoch_update(self, route_epoch: int, e2f: list[int]) -> None:
        if self.eplb_manager is not None:
            self.eplb_manager.apply_remote_epoch_update(
                route_epoch,
                e2f,
                gpu_expert_to_f_rank=self._expert_to_f_rank,
            )

    def begin_decode_step(self, step_id: int) -> int:
        """
        Step boundary hook (called before Graph replay of `step_id`):
          - Checks CellHealthWatchdog for any pending hardware/IB error.
          - Atomically commits staged EPLB route table updates in-place (preserves
            GPU tensor addresses for CUDAGraph / HIPGraph).
          - Commits any ready P->D-A KV transfers from AKVReceiveStreamIsolator.
        Returns active route_epoch.
        """
        self._current_step_id = int(step_id)
        flags_to_check = (
            self.graph_proxy.arrays.recv_flags
            if self.graph_proxy is not None
            else self._recv_flags
        )
        err = self.cell_watchdog.check_recv_flags(flags_to_check)
        if err != 0:
            ev = self.cell_watchdog.handle_fault(
                failed_role="F" if self.is_attn else "A",
                error_code=err,
            )
            raise RuntimeError(
                f"CellHealthWatchdog fast-fail triggered: cell={ev.cell_id} "
                f"kind={ev.fault_kind.value} err={ev.error_code} state={ev.resulting_state.value}"
            )

        self.kv_isolator.commit_ready_at_step_boundary()
        if self.eplb_manager is not None and self.eplb_manager.has_pending_update():
            self.eplb_manager.commit_at_step_boundary(
                gpu_expert_to_f_rank=self._expert_to_f_rank,
                gpu_global_to_local_slot=self._gpu_global_to_local_slot,
                f_rank=self.role_rank if self.is_ffn else None,
            )
        return self.route_epoch

    def _check_graph_proxy_fault(self) -> None:
        """Fail fast on latched graph_proxy watchdog/IB errors outside Graph capture."""
        if self.graph_proxy is None:
            return
        if HAS_TORCH and hasattr(torch, "cuda"):
            is_cap = getattr(torch.cuda, "is_current_stream_capturing", None)
            if callable(is_cap) and is_cap():
                return
        arrays = getattr(self.graph_proxy, "arrays", None)
        recv_flags = getattr(arrays, "recv_flags", None)
        if recv_flags is None:
            return
        err = self.cell_watchdog.check_recv_flags(recv_flags)
        if err != 0:
            ev = self.cell_watchdog.handle_fault(
                failed_role="F" if self.is_attn else "A",
                error_code=err,
            )
            raise RuntimeError(
                f"XMesh graph_proxy fault latched (role={'A' if self.is_attn else 'F'} "
                f"rank={self.role_rank}): cell={ev.cell_id} err={err} "
                f"watchdog_timeout_ms={self.extra_v2.watchdog_timeout_ms}"
            )

    def send_dp_metadata_list(self, payload: AFDControlPayload) -> None:
        self._check_graph_proxy_fault()
        cp = self.control_plane
        if cp is None or not hasattr(cp, "send_dp_metadata_list"):
            raise RuntimeError("XMeshAFDConnectorV2 control_plane does not support send_dp_metadata_list")
        is_sync_frame = bool(payload.is_graph_capturing or payload.is_warmup or payload.is_profile)
        if self.enable_lookahead_t1 and self.lookahead_coord is not None and self.lookahead_coord._is_sender:
            if self.lookahead_coord._last_error is not None:
                raise self.lookahead_coord._last_error
            if is_sync_frame:
                self.lookahead_coord.flush_sender(timeout_s=max(1.0, float(self.extra.timeout_s)))
                if isinstance(cp, XMeshAFDControlPlaneV2):
                    XMeshAFDControlPlane.send_dp_metadata_list(cp, payload)
                else:
                    cp.send_dp_metadata_list(payload)  # type: ignore[attr-defined]
                return
            self._tx_step_seq += 1
            self.schedule_lookahead_next_step(self._tx_step_seq, payload)
            return
        cp.send_dp_metadata_list(payload)  # type: ignore[attr-defined]

    def flush_lookahead_sender(self, timeout_s: float = 5.0) -> bool:
        if self.lookahead_coord is not None and self.lookahead_coord._is_sender:
            ok = self.lookahead_coord.flush_sender(timeout_s=timeout_s)
            if self.lookahead_coord._last_error is not None:
                raise self.lookahead_coord._last_error
            return ok
        return True

    def recv_dp_metadata_list(self) -> AFDControlPayload:
        self._check_graph_proxy_fault()
        cp = self.control_plane
        if cp is None or not hasattr(cp, "recv_dp_metadata_list"):
            raise RuntimeError("XMeshAFDConnectorV2 control_plane does not support recv_dp_metadata_list")
        if self.lookahead_coord is not None and self.lookahead_coord._is_receiver:
            env = self.lookahead_coord.consume_step(
                step_id=None,
                timeout_s=max(1.0, float(self.extra.timeout_s)),
            )
            if hasattr(cp, "last_payload"):
                cp.last_payload = env.payload
            payload = env.payload
        else:
            payload = cp.recv_dp_metadata_list()  # type: ignore[attr-defined]
        if (
            self.is_ffn
            and self.role_rank == 0
            and self.num_attn_groups > 1
            and hasattr(cp, "arbitration_decisions")
            and (int(cp.arbitration_decisions) % 500 == 0)
        ):
            telem = cp.get_telemetry() if hasattr(cp, "get_telemetry") else {
                "arbitration_decisions": cp.arbitration_decisions,
                "zero_hol_skips": getattr(cp, "zero_hol_skips", 0),
                "group_dispatch_counts": dict(getattr(cp, "group_dispatch_counts", {})),
            }
            telem["ep_tight_m_overflow_events"] = self.get_ep_tight_m_overflow_events()
            print(f"[XMeshAFDConnectorV2] control_mux telemetry={json.dumps(telem, sort_keys=True)}", flush=True)
        return payload

    def update_state_from_dp_metadata(self, payload: AFDControlPayload) -> None:
        cp = self.control_plane
        if cp is not None and hasattr(cp, "update_state_from_dp_metadata"):
            cp.update_state_from_dp_metadata(payload)  # type: ignore[attr-defined]
        else:
            self._apply_control_payload(payload)

    def schedule_lookahead_next_step(
        self,
        next_step_id: int,
        payload: AFDControlPayload,
    ) -> None:
        """Dispatch step t+1 control metadata asynchronously during step t Graph replay."""
        if payload.is_graph_capturing or payload.is_warmup or payload.is_profile:
            self.send_dp_metadata_list(payload)
            return
        if self.lookahead_coord is not None:
            if self.lookahead_coord._last_error is not None:
                raise self.lookahead_coord._last_error
            self._tx_step_seq = max(self._tx_step_seq, int(next_step_id))
            e2f = self.eplb_manager.expert_to_f_rank if self.eplb_manager is not None else None
            self.lookahead_coord.prefetch_next_step(
                next_step_id,
                payload,
                route_epoch=self.route_epoch,
                wire_dtype=self.wire_dtype,
                expert_to_f_rank=e2f,
                group_id=self.attn_group_id,
            )

    def _route_logits_to_topk(self, router_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Model-agnostic routing supporting both sigmoid_noaux (GLM/DeepSeek) and softmax_topk (Qwen3/Mixtral)."""
        if self.model_spec.router_type == "softmax_topk":
            probs = torch.softmax(router_logits.float(), dim=-1)
            topk_weights, topk_ids = torch.topk(probs, k=self.top_k, dim=-1)
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            return topk_weights * self.routed_scaling_factor, topk_ids
        probs = torch.sigmoid(router_logits.float())
        topk_weights, topk_ids = torch.topk(probs, k=self.top_k, dim=-1)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        return topk_weights * self.routed_scaling_factor, topk_ids

    # ==============================
    # Attention-side data path (v2)
    # ==============================
    def send_attn_output(
        self,
        hidden_states: torch.Tensor,
        context: AFDTransferContext,
        *,
        topk_ids: torch.Tensor | None = None,
        topk_weights: torch.Tensor | None = None,
        router_logits: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> None:
        if not self.graph_mode and self.wire_dtype == "bf16" and self.model_spec.router_type == "sigmoid_noaux":
            return super().send_attn_output(
                hidden_states,
                context,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                router_logits=router_logits,
                **kwargs,
            )

        comm = self._check_initialized()
        self.cell_watchdog.begin_layer()
        meta = context.metadata
        stage_idx = int(meta.stage_idx)
        layer_idx = int(meta.layer_idx)

        if topk_ids is None or topk_weights is None:
            if router_logits is None:
                raise ValueError("XMeshAFDConnectorV2 requires topk_ids & topk_weights or router_logits")
            topk_weights, topk_ids = self._route_logits_to_topk(router_logits)

        if self.eplb_manager is not None:
            self.eplb_manager.record_step_hits(topk_ids)

        assert self._expert_to_f_rank is not None
        num_tokens = int(hidden_states.shape[0])
        topk_ids_i32 = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
        topk_w_f32 = topk_weights if topk_weights.dtype == torch.float32 else topk_weights.to(torch.float32)

        use_fp8_wire = self.wire_dtype == "fp8_blk128"
        wire_id = WIRE_FP8_BLK128 if use_fp8_wire else WIRE_BF16
        if self.graph_mode and HAS_GRAPH_KERNELS and hasattr(_xgk, "xmesh_a_pack_dispatch"):
            has_comm_buf = getattr(comm, "_send_gpu_buf", None) is not None or getattr(comm, "_send_host_buf", None) is not None
            if has_comm_buf:
                send_buf = comm._send_gpu_buf if comm._send_gpu_buf is not None else comm._send_host_buf
                assert send_buf is not None
                send_ring = send_buf.view(comm.cfg.max_microbatches, comm.num_peers, comm.slot_bytes)
            else:
                if self._static_a_send_ring is None:
                    self._init_static_graph_buffers()
                assert self._static_a_send_ring is not None
                send_ring = self._static_a_send_ring

            use_gpu_proxy = (
                self.graph_proxy is not None
                and has_comm_buf
                and getattr(getattr(self.graph_proxy, "arrays", None), "send_doorbells_gpu_ptr", 0) != 0
                and str(self.device) != "cpu"
            )
            if use_gpu_proxy and (not self._static_a_pt_send or not self._static_a_t2p):
                self._init_static_graph_buffers()

            hs_c = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
            t2p_buf = (
                self._static_a_t2p[stage_idx][:num_tokens]
                if (
                    self._static_a_t2p
                    and stage_idx < len(self._static_a_t2p)
                    and num_tokens <= int(self._static_a_t2p[stage_idx].shape[0])
                    and not any(s == stage_idx for s, _ in self._static_t2p_pending)
                )
                else None
            )
            pt, pnb, t2p = _xgk.xmesh_a_pack_dispatch(
                hs_c,
                topk_ids_i32,
                topk_w_f32,
                self._expert_to_f_rank,
                send_ring,
                mb_id=stage_idx,
                wire_dtype=wire_id,
                out_peer_tokens=self._static_a_pt_send[stage_idx] if use_gpu_proxy else None,
                out_peer_nbytes=self._static_a_pnb_send[stage_idx] if use_gpu_proxy else None,
                out_tok_to_peer_pos=t2p_buf,
                skip_zero_peer_tokens=use_gpu_proxy,
                skip_nbytes_compute=use_gpu_proxy,
            )
            self._static_t2p_pending[(stage_idx, layer_idx)] = t2p
            self._static_pt_pending[(stage_idx, layer_idx)] = pt
            self._attn_stage_layers[stage_idx].append(layer_idx)

            if self.graph_proxy is not None and has_comm_buf:
                disp_stride = _xgk.get_wire_token_stride(wire_id, self.hidden_size, self.meta_ints_per_token)
                _xgk.xmesh_gpu_ring_doorbell(
                    self.graph_proxy,
                    0,
                    stage_idx,
                    layer_idx,
                    pt,
                    pnb,
                    wire_dtype=wire_id,
                    tok_wire_stride=disp_stride,
                    zero_peer_tokens_after_read=use_gpu_proxy,
                )
                return

            # MockMeshBus / non-proxy transport from packed static send_ring without nonzero/masked_select
            act_b = _xgk.get_wire_act_bytes_per_token(wire_id, self.hidden_size)
            meta_b = self.meta_ints_per_token * 4
            stride_b = act_b + meta_b
            peer_acts: list[torch.Tensor | None] = []
            peer_metas: list[torch.Tensor | None] = []
            pt_cpu = pt.detach().cpu()
            for f in range(self.ffn_size):
                cnt = int(pt_cpu[f])
                if cnt == 0:
                    peer_acts.append(None)
                    peer_metas.append(None)
                    continue
                slot_u8 = send_ring[stage_idx, f, : cnt * stride_b].view(cnt, stride_b)
                act_u8 = slot_u8[:, :act_b].clone()
                act_t = act_u8 if use_fp8_wire else act_u8.view(torch.bfloat16).view(cnt, self.hidden_size)
                meta_t = slot_u8[:, act_b:].clone().view(torch.int32).view(cnt, self.meta_ints_per_token)
                peer_acts.append(act_t)
                peer_metas.append(meta_t)
                self._wire_bytes_sent += cnt * stride_b
            comm.dispatch_async(
                mb_id=stage_idx,
                layer_id=layer_idx,
                peer_activations=peer_acts,
                peer_metadata=peer_metas,
                sync_stream=True,
            )
            return

        if not self.graph_mode:
            # Eager reference path with optional FP8 wire
            valid_mask = (topk_ids_i32 >= 0) & (topk_ids_i32 < self.num_experts)
            clamped_ids = topk_ids_i32.clamp(0, self.num_experts - 1)
            target_f = torch.where(
                valid_mask,
                self._expert_to_f_rank[clamped_ids],
                torch.full_like(topk_ids_i32, -1),
            )
            peer_acts = []
            peer_metas = []
            peer_indices: list[torch.Tensor] = []
            for f in range(self.ffn_size):
                hit_mask = (target_f == f).any(dim=1)
                tok_idx = torch.nonzero(hit_mask, as_tuple=False).squeeze(-1)
                peer_indices.append(tok_idx)
                if tok_idx.numel() == 0:
                    peer_acts.append(None)
                    peer_metas.append(None)
                    continue
                act_bf16 = hidden_states[tok_idx].to(torch.bfloat16).contiguous()
                act_wire = pack_fp8_blk128_wire(act_bf16) if use_fp8_wire else act_bf16
                sel_ids = topk_ids_i32[tok_idx]
                sel_tf = target_f[tok_idx]
                sel_w = topk_w_f32[tok_idx]
                local_mask = sel_tf == f
                masked_ids = torch.where(local_mask, sel_ids, torch.full_like(sel_ids, -1))
                masked_w = torch.where(local_mask, sel_w, torch.zeros_like(sel_w)).contiguous().view(torch.int32)
                meta_f = torch.cat([tok_idx.to(torch.int32).unsqueeze(-1), masked_ids, masked_w], dim=-1).contiguous()
                peer_acts.append(act_wire)
                peer_metas.append(meta_f)
                self._wire_bytes_sent += act_wire.numel() * act_wire.element_size() + meta_f.numel() * 4

            from xmesh_afd_connector import _AttentionStageSaved
            self._attn_pending[(stage_idx, layer_idx)] = _AttentionStageSaved(
                peer_indices=peer_indices,
                num_tokens_in=num_tokens,
                hidden_size=hidden_states.shape[1],
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            self._attn_stage_layers[stage_idx].append(layer_idx)
            comm.dispatch_async(
                mb_id=stage_idx,
                layer_id=layer_idx,
                peer_activations=peer_acts,
                peer_metadata=peer_metas,
                sync_stream=True,
            )
            return

        raise RuntimeError("graph_mode=True requires xmesh_graph_kernels module")

    def recv_ffn_output(
        self,
        ref_tensor: torch.Tensor,
        ubatch_idx: int = 0,
        **kwargs: Any,
    ) -> torch.Tensor:
        comm = self._check_initialized()
        stage_idx = int(ubatch_idx)
        layer_idx = int(kwargs.get("layer_idx", -1))
        if layer_idx < 0:
            if self._attn_stage_layers[stage_idx]:
                layer_idx = self._attn_stage_layers[stage_idx].popleft()
            else:
                raise RuntimeError(f"no pending attention dispatch saved for stage={stage_idx}")
        elif self._attn_stage_layers[stage_idx] and self._attn_stage_layers[stage_idx][0] == layer_idx:
            self._attn_stage_layers[stage_idx].popleft()

        use_fp8_wire = self.wire_dtype == "fp8_blk128"
        wire_id = WIRE_FP8_BLK128 if use_fp8_wire else WIRE_BF16

        if self.graph_mode and HAS_GRAPH_KERNELS and (stage_idx, layer_idx) in self._static_t2p_pending:
            t2p = self._static_t2p_pending.pop((stage_idx, layer_idx))
            pt = self._static_pt_pending.pop((stage_idx, layer_idx))
            has_comm_buf = getattr(comm, "_recv_gpu_buf", None) is not None or getattr(comm, "_recv_host_buf", None) is not None
            if self.graph_proxy is not None and has_comm_buf:
                if not self._static_a_pt_recv:
                    self._init_static_graph_buffers()
                pt_recv = self._static_a_pt_recv[stage_idx]
                err_t = self._static_a_err[stage_idx]
                ml_t = self._static_a_ml[stage_idx]
                _matched_l, toks_out, err_c = _xgk.xmesh_gpu_wait_ready(
                    self.graph_proxy,
                    1,
                    stage_idx,
                    layer_id=layer_idx,
                    out_peer_tokens=pt_recv,
                    out_error_code=err_t,
                    out_matched_layer=ml_t,
                    timeout_ms=int(self.extra.timeout_s * 1000),
                )
                if err_c != 0:
                    ev = self.cell_watchdog.handle_fault(failed_role="F", error_code=err_c)
                    raise RuntimeError(
                        f"XMesh A->F->A combine wait fault on stage={stage_idx} layer={layer_idx}: "
                        f"cell={ev.cell_id} err={err_c} (watchdog_timeout_ms={self.extra_v2.watchdog_timeout_ms})"
                    )
                self.cell_watchdog.end_layer_heartbeat()
                recv_buf = comm._recv_gpu_buf if comm._recv_gpu_buf is not None else comm._recv_host_buf
                assert recv_buf is not None
                recv_ring = recv_buf.view(2, comm.cfg.max_microbatches, comm.num_peers, comm.slot_bytes)
                pt_t = toks_out if isinstance(toks_out, torch.Tensor) else pt_recv
            else:
                acts, _metas, toks = comm.wait_combine(
                    mb_id=stage_idx,
                    layer_id=layer_idx,
                    return_tensors=True,
                    meta_ints_per_token=0,
                )
                self.cell_watchdog.end_layer_heartbeat()
                assert self._static_a_recv_ring is not None
                recv_ring = self._static_a_recv_ring
                act_b = _xgk.get_wire_act_bytes_per_token(wire_id, self.hidden_size)
                for f, act_f in enumerate(acts):
                    cnt = toks[f]
                    if act_f is not None and cnt > 0:
                        raw_u8 = act_f.to(self.device).contiguous().view(torch.uint8).reshape(-1)
                        nbytes = min(raw_u8.numel(), cnt * act_b)
                        recv_ring[1, stage_idx, f, :nbytes].copy_(raw_u8[:nbytes])
                        self._wire_bytes_recv += nbytes
                pt_t = pt

            residual_t = kwargs.get("residual", None)
            combine_scale = float(kwargs.get("combine_scale", 1.0))
            return _xgk.xmesh_a_combine_scatter_add(
                recv_ring,
                pt_t,
                t2p,
                ref_tensor,
                residual=residual_t,
                combine_scale=combine_scale,
                mb_id=stage_idx,
                wire_dtype=wire_id,
                zero_init=True,
            )

        saved = self._attn_pending.pop((stage_idx, layer_idx), None)
        if saved is None:
            raise RuntimeError(f"no pending attention dispatch saved for stage={stage_idx}, layer={layer_idx}")

        acts, _metas, toks = comm.wait_combine(
            mb_id=stage_idx,
            layer_id=layer_idx,
            return_tensors=True,
            meta_ints_per_token=0,
        )
        self.cell_watchdog.end_layer_heartbeat()

        out = ref_tensor
        out.zero_()
        for f, act_f in enumerate(acts):
            if act_f is None or toks[f] == 0:
                continue
            self._wire_bytes_recv += act_f.numel() * act_f.element_size()
            if use_fp8_wire:
                num_blocks = (self.hidden_size + 127) // 128
                row_bytes = self.hidden_size + num_blocks * 4
                raw_u8 = act_f.contiguous().view(torch.uint8).reshape(toks[f], row_bytes)
                deq_f = unpack_fp8_blk128_wire(raw_u8, self.hidden_size, out_dtype=out.dtype)
            else:
                deq_f = act_f.to(dtype=out.dtype, device=out.device)
            idx = saved.peer_indices[f].to(out.device, dtype=torch.long)
            out.index_add_(0, idx, deq_f.to(device=out.device, dtype=out.dtype))
        combine_scale = float(kwargs.get("combine_scale", 1.0))
        if combine_scale != 1.0:
            out.mul_(combine_scale)
        residual_t = kwargs.get("residual", None)
        if residual_t is not None:
            out.add_(residual_t)
        return out

    # ==============================
    # FFN-side data path (v2)
    # ==============================
    def recv_attn_output(
        self,
        ubatch_idx: int = 0,
        **kwargs: Any,
    ) -> AFDA2FTransferPayload:
        if not self.graph_mode and self.wire_dtype == "bf16":
            return super().recv_attn_output(ubatch_idx=ubatch_idx, **kwargs)

        comm = self._check_initialized()
        self.cell_watchdog.begin_layer()
        stage_idx = int(ubatch_idx)
        explicit_layer = int(kwargs["layer_idx"]) if "layer_idx" in kwargs else None
        use_fp8_wire = self.wire_dtype == "fp8_blk128"
        wire_id = WIRE_FP8_BLK128 if use_fp8_wire else WIRE_BF16

        if self.graph_mode and HAS_GRAPH_KERNELS and hasattr(_xgk, "xmesh_f_unpack_permute"):
            if self._graph_ffn_bufs is None or self._gpu_global_to_local_slot is None or not self._static_f_scratch_per_stage:
                self._init_static_graph_buffers()
            assert self._graph_ffn_bufs is not None and self._gpu_global_to_local_slot is not None
            st_bufs = self._static_f_scratch_per_stage[stage_idx % len(self._static_f_scratch_per_stage)]
            num_local_e = max(1, len(self._local_global_to_slot))

            has_comm_buf = getattr(comm, "_recv_gpu_buf", None) is not None or getattr(comm, "_recv_host_buf", None) is not None
            if self.graph_proxy is not None and has_comm_buf:
                if explicit_layer is not None:
                    wait_layer_id = explicit_layer
                elif self._moe_layer_indices:
                    cursor = self._ffn_stage_cursor[stage_idx]
                    wait_layer_id = self._moe_layer_indices[cursor % len(self._moe_layer_indices)]
                    self._ffn_stage_cursor[stage_idx] = cursor + 1
                else:
                    cursor = self._ffn_stage_cursor[stage_idx]
                    wait_layer_id = cursor
                    self._ffn_stage_cursor[stage_idx] = cursor + 1

                pt_recv = self._static_f_pt_recv[stage_idx]
                err_t = self._static_f_err[stage_idx]
                ml_t = self._static_f_ml[stage_idx]
                matched_l, toks_out, err_c = _xgk.xmesh_gpu_wait_ready(
                    self.graph_proxy,
                    0,
                    stage_idx,
                    layer_id=wait_layer_id,
                    out_peer_tokens=pt_recv,
                    out_error_code=err_t,
                    out_matched_layer=ml_t,
                    timeout_ms=int(self.extra.timeout_s * 1000),
                )
                if err_c != 0:
                    ev = self.cell_watchdog.handle_fault(failed_role="A", error_code=err_c)
                    raise RuntimeError(
                        f"XMesh F wait_ready fault on stage={stage_idx} layer={wait_layer_id}: "
                        f"cell={ev.cell_id} err={err_c} (watchdog_timeout_ms={self.extra_v2.watchdog_timeout_ms})"
                    )
                layer_idx = explicit_layer if explicit_layer is not None else wait_layer_id
                recv_buf = comm._recv_gpu_buf if comm._recv_gpu_buf is not None else comm._recv_host_buf
                assert recv_buf is not None
                recv_ring = recv_buf.view(2, comm.cfg.max_microbatches, comm.num_peers, comm.slot_bytes)
                pt_t = toks_out if isinstance(toks_out, torch.Tensor) else pt_recv
                u_max, m_max = self._resolve_ffn_static_caps(stage_idx)
                toks_meta: list[int] = [u_max]
            else:
                acts, metas, toks = comm.wait_dispatch(
                    mb_id=stage_idx,
                    layer_id=explicit_layer,
                    return_tensors=True,
                    meta_ints_per_token=self.meta_ints_per_token,
                )
                if explicit_layer is not None:
                    layer_idx = explicit_layer
                elif hasattr(comm, "last_matched_layer") and comm.last_matched_layer.get(stage_idx) is not None:
                    layer_idx = int(comm.last_matched_layer[stage_idx])
                elif self._moe_layer_indices:
                    cursor = self._ffn_stage_cursor[stage_idx]
                    layer_idx = self._moe_layer_indices[cursor % len(self._moe_layer_indices)]
                    self._ffn_stage_cursor[stage_idx] = cursor + 1
                else:
                    cursor = self._ffn_stage_cursor[stage_idx]
                    layer_idx = cursor
                    self._ffn_stage_cursor[stage_idx] = cursor + 1

                assert self._static_f_recv_ring is not None
                recv_ring = self._static_f_recv_ring
                act_b = _xgk.get_wire_act_bytes_per_token(wire_id, self.hidden_size)
                meta_b = self.meta_ints_per_token * 4
                stride_b = act_b + meta_b
                for a in range(self.attn_size):
                    cnt = toks[a]
                    if cnt > 0 and acts[a] is not None and metas[a] is not None:
                        act_u8 = acts[a].to(self.device).contiguous().view(torch.uint8).view(cnt, act_b)
                        meta_u8 = metas[a].to(self.device).contiguous().view(torch.uint8).view(cnt, meta_b)
                        row_u8 = torch.cat([act_u8, meta_u8], dim=1).reshape(-1)
                        recv_ring[0, stage_idx, a, : row_u8.numel()].copy_(row_u8)
                        self._wire_bytes_recv += cnt * stride_b
                u_max = max(1, min(self._static_f_u_cap, sum(toks)))
                m_max = self._compute_tight_m_max(u_max, self._static_f_m_cap)
                pt_t = torch.tensor(toks, dtype=torch.int32, device=self.device)
                toks_meta = toks

            use_direct_kway = (
                bool(self.extra_v2.direct_kway_moe)
                and u_max <= int(self.extra_v2.direct_kway_max_u)
                and hasattr(_xgk, "xmesh_f_unpack_direct")
            )
            if use_direct_kway:
                use_fused_nvfp4 = (
                    bool(self.extra_v2.fused_unpack_nvfp4)
                    and wire_id == WIRE_FP8_BLK128
                    and self.hidden_size % 128 == 0
                    and hasattr(_xgk, "xmesh_f_unpack_direct_to_nvfp4")
                )
                if use_fused_nvfp4:
                    state = XMeshTransferStateV2(
                        stage_idx=stage_idx,
                        layer_idx=layer_idx,
                        peer_token_counts=toks_meta,
                        peer_local_tok_indices=[],
                        row_token_map=None,
                        row_topk_weights=st_bufs["scratch_unique_w"][:u_max],
                        recv_count_psum=st_bufs["recv_count_psum"],
                        num_unique_tokens=u_max,
                        expanded_x=st_bufs["scratch_unique_x"][:u_max],
                        row_expert_slot=None,
                        peer_offsets=st_bufs["peer_offsets"],
                        peer_tokens_tensor=pt_t,
                        max_unique_tokens=u_max,
                        token_row_map=None,
                        is_direct_kway=True,
                        unique_e=st_bufs["scratch_unique_e"][:u_max],
                        unique_w=st_bufs["scratch_unique_w"][:u_max],
                        deferred_recv_ring=recv_ring,
                        deferred_wire_id=wire_id,
                        deferred_num_local_e=num_local_e,
                    )
                    md = AFDTransferMetadata.create_ffn_metadata(layer_idx=layer_idx, stage_idx=stage_idx, seq_lens=toks_meta)
                    return AFDA2FTransferPayload(
                        hidden_states=st_bufs["scratch_unique_x"][:u_max],
                        context=AFDTransferContext(metadata=md, states=state),
                        topk_weights=st_bufs["scratch_unique_w"][:u_max],
                    )
                unp_direct = _xgk.xmesh_f_unpack_direct(
                    recv_ring,
                    pt_t,
                    self._gpu_global_to_local_slot,
                    mb_id=stage_idx,
                    op_type=0,
                    hidden_size=self.hidden_size,
                    top_k=self.top_k,
                    num_local_experts=num_local_e,
                    max_unique_tokens=u_max,
                    wire_dtype=wire_id,
                    out_unique_x=st_bufs["scratch_unique_x"][:u_max],
                    out_unique_e=st_bufs["scratch_unique_e"][:u_max],
                    out_unique_w=st_bufs["scratch_unique_w"][:u_max],
                    out_peer_offsets=st_bufs["peer_offsets"],
                    out_num_unique=st_bufs["num_unique"],
                )
                state = XMeshTransferStateV2(
                    stage_idx=stage_idx,
                    layer_idx=layer_idx,
                    peer_token_counts=toks_meta,
                    peer_local_tok_indices=[],
                    row_token_map=None,
                    row_topk_weights=unp_direct["unique_w"],
                    recv_count_psum=st_bufs["recv_count_psum"],
                    num_unique_tokens=u_max,
                    expanded_x=unp_direct["unique_x"],
                    row_expert_slot=None,
                    peer_offsets=unp_direct["peer_offsets"],
                    peer_tokens_tensor=pt_t,
                    max_unique_tokens=u_max,
                    token_row_map=None,
                    is_direct_kway=True,
                    unique_e=unp_direct["unique_e"],
                    unique_w=unp_direct["unique_w"],
                )
                md = AFDTransferMetadata.create_ffn_metadata(layer_idx=layer_idx, stage_idx=stage_idx, seq_lens=toks_meta)
                return AFDA2FTransferPayload(
                    hidden_states=unp_direct["unique_x"],
                    context=AFDTransferContext(metadata=md, states=state),
                    topk_weights=unp_direct["unique_w"],
                )

            unpack_kwargs: dict[str, Any] = {}
            if "out_overflow_count" in inspect.signature(_xgk.xmesh_f_unpack_permute).parameters:
                unpack_kwargs["out_overflow_count"] = st_bufs.get("overflow_count")

            unpacked = _xgk.xmesh_f_unpack_permute(
                recv_ring,
                pt_t,
                self._gpu_global_to_local_slot,
                mb_id=stage_idx,
                op_type=0,
                hidden_size=self.hidden_size,
                top_k=self.top_k,
                num_local_experts=num_local_e,
                max_expanded_rows=m_max,
                wire_dtype=wire_id,
                max_unique_tokens=u_max,
                out_x_padded=st_bufs["x_padded"][:m_max],
                out_row_weights=st_bufs["row_weights"][:m_max],
                out_row_expert_slot=st_bufs["row_expert_slot"][:m_max],
                out_row_token_map=st_bufs["row_token_map"][:m_max],
                out_recv_count_psum=st_bufs["recv_count_psum"],
                out_peer_offsets=st_bufs["peer_offsets"],
                out_num_unique=st_bufs["num_unique"],
                out_token_row_map=st_bufs["token_row_map"][:u_max],
                scratch_unique_x=st_bufs["scratch_unique_x"][:u_max],
                scratch_unique_e=st_bufs["scratch_unique_e"][:u_max],
                scratch_unique_w=st_bufs["scratch_unique_w"][:u_max],
                scratch_expert_counts=st_bufs["scratch_expert_counts"],
                scratch_expert_offsets=st_bufs["scratch_expert_offsets"],
                scratch_expert_cursors=st_bufs["scratch_expert_cursors"],
                **unpack_kwargs,
            )
            state = XMeshTransferStateV2(
                stage_idx=stage_idx,
                layer_idx=layer_idx,
                peer_token_counts=toks_meta,
                peer_local_tok_indices=[],
                row_token_map=unpacked["row_token_map"],
                row_topk_weights=unpacked["row_weights"],
                recv_count_psum=unpacked["recv_count_psum"],
                num_unique_tokens=u_max,
                expanded_x=unpacked["x_padded"],
                row_expert_slot=unpacked["row_expert_slot"],
                peer_offsets=unpacked["peer_offsets"],
                peer_tokens_tensor=pt_t,
                max_unique_tokens=u_max,
                token_row_map=unpacked.get("token_row_map"),
            )
            md = AFDTransferMetadata.create_ffn_metadata(layer_idx=layer_idx, stage_idx=stage_idx, seq_lens=toks_meta)
            return AFDA2FTransferPayload(
                hidden_states=unpacked["x_padded"],
                context=AFDTransferContext(metadata=md, states=state),
                topk_weights=unpacked["row_weights"],
            )

        # Eager reference path (BF16 / FP8 with nonzero for Gate 0 baseline)
        acts, metas, toks = comm.wait_dispatch(
            mb_id=stage_idx,
            layer_id=explicit_layer,
            return_tensors=True,
            meta_ints_per_token=self.meta_ints_per_token,
        )
        if explicit_layer is not None:
            layer_idx = explicit_layer
        elif hasattr(comm, "last_matched_layer") and comm.last_matched_layer.get(stage_idx) is not None:
            layer_idx = int(comm.last_matched_layer[stage_idx])
        elif self._moe_layer_indices:
            cursor = self._ffn_stage_cursor[stage_idx]
            layer_idx = self._moe_layer_indices[cursor % len(self._moe_layer_indices)]
            self._ffn_stage_cursor[stage_idx] = cursor + 1
        else:
            cursor = self._ffn_stage_cursor[stage_idx]
            layer_idx = cursor
            self._ffn_stage_cursor[stage_idx] = cursor + 1

        num_blocks = (self.hidden_size + 127) // 128
        fp8_row_bytes = self.hidden_size + num_blocks * 4
        valid_acts: list[torch.Tensor] = []
        valid_ids: list[torch.Tensor] = []
        valid_weights: list[torch.Tensor] = []
        peer_tok_indices: list[torch.Tensor] = []
        for a in range(self.attn_size):
            cnt = int(toks[a])
            if cnt == 0 or acts[a] is None or metas[a] is None:
                peer_tok_indices.append(torch.empty((0,), dtype=torch.int32, device=self.device))
                continue
            self._wire_bytes_recv += acts[a].numel() * acts[a].element_size() + metas[a].numel() * metas[a].element_size()
            if use_fp8_wire:
                raw_u8 = acts[a].to(self.device).contiguous().view(torch.uint8).reshape(cnt, fp8_row_bytes)
                act_a = unpack_fp8_blk128_wire(raw_u8, self.hidden_size, out_dtype=torch.bfloat16)
            else:
                act_a = acts[a].to(self.device, dtype=torch.bfloat16)
            meta_a = metas[a].to(self.device)
            peer_tok_indices.append(meta_a[:, 0])
            e_ids = meta_a[:, 1 : 1 + self.top_k]
            w_bits = meta_a[:, 1 + self.top_k : 1 + 2 * self.top_k]
            valid_acts.append(act_a)
            valid_ids.append(e_ids)
            valid_weights.append(w_bits.contiguous().view(torch.float32))

        num_unique = sum(toks)
        num_local_e = max(1, len(self._local_global_to_slot))
        if num_unique == 0:
            empty_x = torch.empty((0, self.hidden_size), dtype=torch.bfloat16, device=self.device)
            state = XMeshTransferState(
                stage_idx=stage_idx,
                layer_idx=layer_idx,
                peer_token_counts=toks,
                peer_local_tok_indices=peer_tok_indices,
                row_token_map=torch.empty((0,), dtype=torch.int64, device=self.device),
                row_topk_weights=torch.empty((0,), dtype=torch.float32, device=self.device),
                recv_count_psum=torch.zeros((num_local_e,), dtype=torch.int32, device=self.device),
                num_unique_tokens=0,
                expanded_x=empty_x,
            )
            md = AFDTransferMetadata.create_ffn_metadata(layer_idx=layer_idx, stage_idx=stage_idx, seq_lens=toks)
            return AFDA2FTransferPayload(hidden_states=empty_x, context=AFDTransferContext(metadata=md, states=state))

        all_x = torch.cat(valid_acts, dim=0)
        all_e = torch.cat(valid_ids, dim=0)
        all_w = torch.cat(valid_weights, dim=0)
        local_slot_mat = torch.full_like(all_e, -1)
        for gid, slot_idx in self._local_global_to_slot.items():
            local_slot_mat = torch.where(all_e == gid, slot_idx, local_slot_mat)
        tok_coord, k_coord = torch.nonzero(local_slot_mat >= 0, as_tuple=True)
        chosen_slots = local_slot_mat[tok_coord, k_coord]
        chosen_w = all_w[tok_coord, k_coord]
        order = torch.argsort(chosen_slots, stable=True)
        sorted_slots = chosen_slots[order]
        row_tok_map = tok_coord[order]
        row_w = chosen_w[order]
        expanded_x = all_x[row_tok_map].contiguous()
        counts_per_e = torch.bincount(sorted_slots.to(torch.int64), minlength=num_local_e).to(torch.int32)
        recv_count_psum = torch.cumsum(counts_per_e, dim=0).to(torch.int32)
        state = XMeshTransferState(
            stage_idx=stage_idx,
            layer_idx=layer_idx,
            peer_token_counts=toks,
            peer_local_tok_indices=peer_tok_indices,
            row_token_map=row_tok_map,
            row_topk_weights=row_w,
            recv_count_psum=recv_count_psum,
            num_unique_tokens=num_unique,
            expanded_x=expanded_x,
        )
        md = AFDTransferMetadata.create_ffn_metadata(layer_idx=layer_idx, stage_idx=stage_idx, seq_lens=toks)
        return AFDA2FTransferPayload(
            hidden_states=expanded_x,
            context=AFDTransferContext(metadata=md, states=state),
            topk_weights=row_w,
        )

    def run_experts(
        self,
        payload: AFDA2FTransferPayload,
        weights: LocalExpertWeights,
    ) -> torch.Tensor:
        state = payload.context.states
        if not isinstance(state, XMeshTransferStateV2):
            return super().run_experts(payload, weights)

        rows_x = payload.hidden_states
        m_cnt = int(rows_x.shape[0])
        u_max = max(1, int(state.max_unique_tokens))

        # Round 12 FastAFD-inspired Direct K-way NVFP4 MegaMoE path:
        # Operates directly on [U_max, H] + [U_max, K] with static pre-allocated workspaces,
        # eliminating Stage-2 scatter, torch.searchsorted, M_max padding/overflow & scatter-reduce.
        if getattr(state, "is_direct_kway", False):
            st_bufs = (
                self._static_f_scratch_per_stage[state.stage_idx % len(self._static_f_scratch_per_stage)]
                if self._static_f_scratch_per_stage
                else None
            )
            out_u = (
                st_bufs["direct_out_u"][:u_max]
                if (st_bufs is not None and "direct_out_u" in st_bufs)
                else torch.zeros((u_max, self.hidden_size), dtype=rows_x.dtype, device=rows_x.device)
            )
            if HAS_NVFP4_EXPERTS and NvFp4ExpertWeights is not None and isinstance(weights, NvFp4ExpertWeights):
                from vllm.model_executor.layers.fused_moe.activation import MoEActivation
                from vllm.model_executor.layers.fused_moe.experts.cutlass_moe import run_cutlass_moe_fp4
                from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend

                num_local_e = weights.num_experts
                inter_sz = int(weights.w2.shape[2]) * 2
                if self._static_f_expert_map is not None and int(self._static_f_expert_map.shape[0]) == num_local_e + 1:
                    expert_map = self._static_f_expert_map
                else:
                    expert_map = torch.arange(num_local_e + 1, dtype=torch.int32, device=rows_x.device)
                    expert_map[-1] = -1

                if weights.nvfp4_backend == NvFp4MoeBackend.VLLM_CUTLASS:
                    if state.deferred_recv_ring is not None:
                        unp_fb = _xgk.xmesh_f_unpack_direct(
                            state.deferred_recv_ring,
                            state.peer_tokens_tensor,
                            self._gpu_global_to_local_slot,
                            mb_id=state.stage_idx,
                            op_type=0,
                            hidden_size=self.hidden_size,
                            top_k=self.top_k,
                            num_local_experts=state.deferred_num_local_e or num_local_e,
                            max_unique_tokens=u_max,
                            wire_dtype=state.deferred_wire_id,
                            out_unique_x=st_bufs["scratch_unique_x"][:u_max] if st_bufs is not None else None,
                            out_unique_e=st_bufs["scratch_unique_e"][:u_max] if st_bufs is not None else None,
                            out_unique_w=st_bufs["scratch_unique_w"][:u_max] if st_bufs is not None else None,
                            out_peer_offsets=st_bufs["peer_offsets"] if st_bufs is not None else None,
                            out_num_unique=st_bufs["num_unique"] if st_bufs is not None else None,
                        )
                        rows_x = unp_fb["unique_x"]
                        state.unique_e = unp_fb["unique_e"]
                        state.unique_w = unp_fb["unique_w"]
                        state.deferred_recv_ring = None
                    req_rows = u_max * int(self.top_k)
                    ws13_cols = max(2 * inter_sz, self.hidden_size)
                    is_capturing = bool(
                        hasattr(torch, "cuda")
                        and callable(getattr(torch.cuda, "is_current_stream_capturing", None))
                        and torch.cuda.is_current_stream_capturing()
                    )
                    if st_bufs is not None:
                        ws13_full = st_bufs.get("direct_ws13")
                        ws2_full = st_bufs.get("direct_ws2")
                        cap_rows = max(req_rows, int(self.extra_v2.direct_kway_max_u) * int(self.top_k))
                        if ws13_full is None or int(ws13_full.shape[0]) < req_rows or int(ws13_full.shape[1]) < ws13_cols:
                            if is_capturing:
                                ws13 = torch.empty((req_rows, ws13_cols), dtype=rows_x.dtype, device=rows_x.device)
                                ws2 = torch.empty((req_rows, inter_sz), dtype=rows_x.dtype, device=rows_x.device)
                            else:
                                ws13_full = torch.empty((cap_rows, ws13_cols), dtype=rows_x.dtype, device=rows_x.device)
                                ws2_full = torch.empty((cap_rows, inter_sz), dtype=rows_x.dtype, device=rows_x.device)
                                st_bufs["direct_ws13"] = ws13_full
                                st_bufs["direct_ws2"] = ws2_full
                                ws13 = ws13_full[:req_rows, :ws13_cols]
                                ws2 = ws2_full[:req_rows, :inter_sz]
                        else:
                            ws13 = ws13_full[:req_rows, :ws13_cols]
                            ws2 = ws2_full[:req_rows, :inter_sz]
                    else:
                        ws13 = torch.empty((req_rows, ws13_cols), dtype=rows_x.dtype, device=rows_x.device)
                        ws2 = torch.empty((req_rows, inter_sz), dtype=rows_x.dtype, device=rows_x.device)
                    run_cutlass_moe_fp4(
                        output=out_u,
                        a=rows_x,
                        a1_gscale=weights.a1_gscale,
                        w1_fp4=weights.w13,
                        w1_blockscale=weights.w13_scale,
                        w1_alphas=weights.g1_alphas,
                        a2_gscale=weights.a2_gscale,
                        w2_fp4=weights.w2,
                        w2_blockscale=weights.w2_scale,
                        w2_alphas=weights.g2_alphas,
                        topk_weights=state.unique_w,
                        topk_ids=state.unique_e,
                        activation=MoEActivation.SILU,
                        workspace13=ws13,
                        workspace2=ws2,
                        m=u_max,
                        n=inter_sz,
                        k=self.hidden_size,
                        e=num_local_e,
                        device=rows_x.device,
                        apply_router_weight_on_input=False,
                        expert_map=expert_map,
                        activation_config=weights.activation_config,
                    )
                    return out_u
                elif weights.nvfp4_backend == NvFp4MoeBackend.FLASHINFER_CUTEDSL:
                    from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
                        activation_to_flashinfer_int,
                    )
                    from vllm.utils.flashinfer import flashinfer_cute_dsl_fused_moe_nvfp4

                    if state.deferred_recv_ring is not None and hasattr(_xgk, "xmesh_f_unpack_direct_to_nvfp4"):
                        unp_fp4 = _xgk.xmesh_f_unpack_direct_to_nvfp4(
                            state.deferred_recv_ring,
                            state.peer_tokens_tensor,
                            self._gpu_global_to_local_slot,
                            weights.a1_gscale[:1],
                            mb_id=state.stage_idx,
                            op_type=0,
                            hidden_size=self.hidden_size,
                            top_k=self.top_k,
                            num_local_experts=state.deferred_num_local_e or num_local_e,
                            max_unique_tokens=u_max,
                            out_x_fp4=st_bufs["direct_x_fp4"][:u_max] if st_bufs is not None else None,
                            out_x_sf=st_bufs["direct_x_sf"][:u_max] if st_bufs is not None else None,
                            out_unique_e=st_bufs["scratch_unique_e"][:u_max] if st_bufs is not None else None,
                            out_unique_w=st_bufs["scratch_unique_w"][:u_max] if st_bufs is not None else None,
                            out_peer_offsets=st_bufs["peer_offsets"] if st_bufs is not None else None,
                            out_num_unique=st_bufs["num_unique"] if st_bufs is not None else None,
                        )
                        x_fp4 = unp_fp4["x_fp4"]
                        x_sf = unp_fp4["x_sf"]
                        state.unique_e = unp_fp4["unique_e"]
                        state.unique_w = unp_fp4["unique_w"]
                        state.deferred_recv_ring = None
                        self._hot_reload_fused_calls += 1
                    else:
                        from vllm import _custom_ops as ops

                        x_fp4, x_sf = ops.scaled_fp4_quant(
                            rows_x,
                            weights.a1_gscale[:1],
                            is_sf_swizzled_layout=False,
                        )
                    flashinfer_cute_dsl_fused_moe_nvfp4(
                        x=x_fp4,
                        x_sf=x_sf.view(torch.float8_e4m3fn).unsqueeze(-1),
                        token_selected_experts=state.unique_e,
                        token_final_scales=state.unique_w,
                        w1_weight=weights.w13,
                        w1_weight_sf=weights.w13_scale,
                        w1_alpha=weights.g1_alphas,
                        fc2_input_scale=weights.a2_gscale,
                        w2_weight=weights.w2,
                        w2_weight_sf=weights.w2_scale,
                        w2_alpha=weights.g2_alphas,
                        num_experts=num_local_e + 1,
                        top_k=int(self.top_k),
                        num_local_experts=num_local_e,
                        local_expert_offset=0,
                        moe_output=out_u,
                        activation_type=activation_to_flashinfer_int(MoEActivation.SILU),
                    )
                    return out_u
                else:
                    raise RuntimeError(
                        "direct_kway_moe supports VLLM_CUTLASS and FLASHINFER_CUTEDSL "
                        f"NVFP4 backends (got {weights.nvfp4_backend})"
                    )
            else:
                is_nvidia_cuda = bool(rows_x.is_cuda and getattr(torch.version, "hip", None) is None)
                if is_nvidia_cuda and os.environ.get("XMESH_ALLOW_PORTABLE_BF16_FALLBACK", "0") != "1":
                    raise RuntimeError(
                        f"CUDA FFN node requires native NvFp4ExpertWeights (got {type(weights).__name__}); "
                        "silent BF16/FP32 fallback is forbidden"
                    )
                # Portable K-way reference for CPU/unit tests
                out_u.zero_()
                e_local = int(weights.w13.shape[0])
                inter = int(weights.w2.shape[2])
                for kk in range(int(state.unique_e.shape[1])):
                    ek = state.unique_e[:, kk]
                    wk = state.unique_w[:, kk]
                    valid_k = (ek >= 0) & (ek < e_local)
                    safe_ek = ek.clamp(0, max(0, e_local - 1)).to(torch.int64)
                    # Batched gather weights per token for small unit tests
                    w13_k = weights.w13[safe_ek].to(rows_x.dtype)
                    w2_k = weights.w2[safe_ek].to(rows_x.dtype)
                    gu = torch.bmm(rows_x.unsqueeze(1), w13_k.transpose(1, 2)).squeeze(1)
                    act = F.silu(gu[:, :inter]) * gu[:, inter:]
                    yk = torch.bmm(act.unsqueeze(1), w2_k.transpose(1, 2)).squeeze(1)
                    out_u.add_(yk * (wk.to(rows_x.dtype) * valid_k.to(rows_x.dtype)).unsqueeze(-1))
                return out_u

        use_fused_reduce = (
            self.graph_mode
            and HAS_GRAPH_KERNELS
            and hasattr(_xgk, "xmesh_f_reduce_and_pack_combine")
            and bool(self._static_f_scratch_per_stage)
        )
        if self._static_f_scratch_per_stage:
            st_bufs = self._static_f_scratch_per_stage[state.stage_idx % len(self._static_f_scratch_per_stage)]
            out_rows = st_bufs["out_rows"][:m_cnt]
            if not use_fused_reduce:
                out_rows.zero_()
                sink = st_bufs["reduce_sink"][: u_max + 1]
                sink.zero_()
            else:
                sink = st_bufs["reduce_sink"][:u_max]
        else:
            out_rows = torch.zeros_like(rows_x)
            sink = torch.zeros((u_max + 1, self.hidden_size), dtype=out_rows.dtype, device=out_rows.device)

        if HAS_NVFP4_EXPERTS and NvFp4ExpertWeights is not None and isinstance(weights, NvFp4ExpertWeights):
            num_local_e = weights.num_experts
            if self._static_f_expert_map is not None and int(self._static_f_expert_map.shape[0]) == num_local_e + 1:
                expert_map = self._static_f_expert_map
            else:
                expert_map = torch.arange(num_local_e + 1, dtype=torch.int32, device=rows_x.device)
                expert_map[-1] = -1
            run_nvfp4_experts(
                rows_x,
                state.row_topk_weights,
                state.recv_count_psum,
                weights,
                out_rows,
                expert_map=expert_map,
            )
        else:
            is_nvidia_cuda = bool(rows_x.is_cuda and getattr(torch.version, "hip", None) is None)
            if is_nvidia_cuda and os.environ.get("XMESH_ALLOW_PORTABLE_BF16_FALLBACK", "0") != "1":
                raise RuntimeError(
                    f"CUDA FFN node requires native NvFp4ExpertWeights (got {type(weights).__name__}); "
                    "silent BF16/FP32 fallback is forbidden (set XMESH_ALLOW_PORTABLE_BF16_FALLBACK=1 for unit tests only)"
                )
            static_grouped_swiglu_moe(
                rows_x,
                state.row_expert_slot,
                state.row_topk_weights,
                state.recv_count_psum,
                weights.w13,
                weights.w2,
                out_rows=out_rows,
                zero_init=not use_fused_reduce,
            )

        if use_fused_reduce:
            state._deferred_out_rows = out_rows
            return sink

        # Static reduction into [u_max, H] with sentinel tail index = u_max (zero .item())
        valid = (state.row_expert_slot >= 0) & (state.row_token_map >= 0) & (state.row_token_map < u_max)
        safe_tmap = torch.where(valid, state.row_token_map, torch.full_like(state.row_token_map, u_max)).to(torch.int64)
        masked_out = torch.where(valid.unsqueeze(-1), out_rows, torch.zeros_like(out_rows))
        sink.index_add_(0, safe_tmap, masked_out)
        return sink[:u_max]

    def send_ffn_output(
        self,
        ffn_output: torch.Tensor,
        context: AFDTransferContext,
        **kwargs: Any,
    ) -> None:
        if not self.graph_mode and self.wire_dtype == "bf16":
            return super().send_ffn_output(ffn_output, context, **kwargs)

        comm = self._check_initialized()
        state = context.states
        if not isinstance(state, XMeshTransferState):
            raise TypeError(f"expected XMeshTransferState, got {type(state).__name__}")

        use_fp8_wire = self.wire_dtype == "fp8_blk128"
        wire_id = WIRE_FP8_BLK128 if use_fp8_wire else WIRE_BF16
        layer_idx = int(context.metadata.layer_idx)

        if isinstance(state, XMeshTransferStateV2) and HAS_GRAPH_KERNELS and hasattr(_xgk, "xmesh_f_pack_combine"):
            has_comm_buf = getattr(comm, "_send_gpu_buf", None) is not None or getattr(comm, "_send_host_buf", None) is not None
            if has_comm_buf:
                send_buf = comm._send_gpu_buf if comm._send_gpu_buf is not None else comm._send_host_buf
                assert send_buf is not None
                send_ring = send_buf.view(comm.cfg.max_microbatches, comm.num_peers, comm.slot_bytes)
            else:
                if self._static_f_send_ring is None:
                    self._init_static_graph_buffers()
                assert self._static_f_send_ring is not None
                send_ring = self._static_f_send_ring

            deferred_rows = getattr(state, "_deferred_out_rows", None)
            if deferred_rows is not None and hasattr(_xgk, "xmesh_f_reduce_and_pack_combine"):
                state._deferred_out_rows = None
                use_gpu_proxy = (
                    self.graph_proxy is not None
                    and has_comm_buf
                    and getattr(getattr(self.graph_proxy, "arrays", None), "send_doorbells_gpu_ptr", 0) != 0
                    and str(self.device) != "cpu"
                )
                if use_gpu_proxy and not self._static_f_pnb_send:
                    self._init_static_graph_buffers()
                comb_stride = _xgk.get_wire_token_stride(wire_id, self.hidden_size, 0)
                pt, pnb = _xgk.xmesh_f_reduce_and_pack_combine(
                    deferred_rows if deferred_rows.is_contiguous() else deferred_rows.contiguous(),
                    state.row_token_map,
                    state.row_expert_slot,
                    state.peer_tokens_tensor,
                    state.peer_offsets,
                    send_ring,
                    mb_id=state.stage_idx,
                    max_unique_tokens=max(1, int(state.max_unique_tokens)),
                    wire_dtype=wire_id,
                    token_row_map=getattr(state, "token_row_map", None),
                    out_peer_nbytes=self._static_f_pnb_send[state.stage_idx] if use_gpu_proxy else None,
                    skip_nbytes_compute=use_gpu_proxy,
                )
                if self.graph_proxy is not None and has_comm_buf:
                    _xgk.xmesh_gpu_ring_doorbell(
                        self.graph_proxy,
                        1,
                        state.stage_idx,
                        layer_idx,
                        pt,
                        pnb,
                        wire_dtype=wire_id,
                        tok_wire_stride=comb_stride,
                        zero_peer_tokens_after_read=False,
                    )
                    self.cell_watchdog.end_layer_heartbeat()
                    return

                act_b = _xgk.get_wire_act_bytes_per_token(wire_id, self.hidden_size)
                per_peer: list[torch.Tensor | None] = []
                for a in range(self.attn_size):
                    cnt = int(state.peer_token_counts[a])
                    if cnt == 0:
                        per_peer.append(None)
                    else:
                        slot_u8 = send_ring[state.stage_idx, a, : cnt * act_b]
                        wire_t = (
                            slot_u8.view(cnt, act_b).clone()
                            if use_fp8_wire
                            else slot_u8.view(torch.bfloat16).view(cnt, self.hidden_size).clone()
                        )
                        per_peer.append(wire_t)
                        self._wire_bytes_sent += cnt * act_b
                comm.combine_async(
                    mb_id=state.stage_idx,
                    layer_id=layer_idx,
                    peer_activations=per_peer,
                    peer_metadata=None,
                    sync_stream=True,
                )
                self.cell_watchdog.end_layer_heartbeat()
                return

            if self.graph_proxy is not None and has_comm_buf and hasattr(_xgk, "xmesh_f_pack_combine_direct"):
                if not self._static_f_pnb_send:
                    self._init_static_graph_buffers()
                comb_stride = _xgk.get_wire_token_stride(wire_id, self.hidden_size, 0)
                if bool(self.extra_v2.pack_combine_v2) and hasattr(_xgk, "xmesh_f_pack_combine_direct_v2"):
                    pt, pnb = _xgk.xmesh_f_pack_combine_direct_v2(
                        ffn_output if ffn_output.is_contiguous() else ffn_output.contiguous(),
                        state.peer_tokens_tensor,
                        state.peer_offsets,
                        send_ring,
                        mb_id=state.stage_idx,
                        wire_dtype=wire_id,
                        out_peer_nbytes=self._static_f_pnb_send[state.stage_idx],
                        skip_nbytes_compute=True,
                    )
                    self._hot_reload_pack_v2_calls += 1
                else:
                    pt, pnb = _xgk.xmesh_f_pack_combine_direct(
                        ffn_output if ffn_output.is_contiguous() else ffn_output.contiguous(),
                        state.peer_tokens_tensor,
                        state.peer_offsets,
                        send_ring,
                        mb_id=state.stage_idx,
                        wire_dtype=wire_id,
                        out_peer_nbytes=self._static_f_pnb_send[state.stage_idx],
                        skip_nbytes_compute=True,
                    )
                _xgk.xmesh_gpu_ring_doorbell(
                    self.graph_proxy,
                    1,
                    state.stage_idx,
                    layer_idx,
                    pt,
                    pnb,
                    wire_dtype=wire_id,
                    tok_wire_stride=comb_stride,
                    zero_peer_tokens_after_read=False,
                )
                self.cell_watchdog.end_layer_heartbeat()
                return

            # Pack reduced [U, H] directly via xmesh_f_pack_combine using trivial 1:1 row map
            u_cnt = int(ffn_output.shape[0])
            row_tmap = torch.arange(u_cnt, dtype=torch.int32, device=self.device)
            row_eslot = torch.zeros((u_cnt,), dtype=torch.int32, device=self.device)
            pt, pnb = _xgk.xmesh_f_pack_combine(
                ffn_output,
                row_tmap,
                row_eslot,
                state.peer_tokens_tensor,
                state.peer_offsets,
                send_ring,
                mb_id=state.stage_idx,
                max_unique_tokens=max(1, u_cnt),
                wire_dtype=wire_id,
            )
            if self.graph_proxy is not None and has_comm_buf:
                comb_stride = _xgk.get_wire_token_stride(wire_id, self.hidden_size, 0)
                _xgk.xmesh_gpu_ring_doorbell(
                    self.graph_proxy,
                    1,
                    state.stage_idx,
                    layer_idx,
                    pt,
                    pnb,
                    wire_dtype=wire_id,
                    tok_wire_stride=comb_stride,
                    zero_peer_tokens_after_read=False,
                )
                self.cell_watchdog.end_layer_heartbeat()
                return

            act_b = _xgk.get_wire_act_bytes_per_token(wire_id, self.hidden_size)
            per_peer: list[torch.Tensor | None] = []
            for a in range(self.attn_size):
                cnt = int(state.peer_token_counts[a])
                if cnt == 0:
                    per_peer.append(None)
                else:
                    slot_u8 = send_ring[state.stage_idx, a, : cnt * act_b]
                    wire_t = (
                        slot_u8.view(cnt, act_b).clone()
                        if use_fp8_wire
                        else slot_u8.view(torch.bfloat16).view(cnt, self.hidden_size).clone()
                    )
                    per_peer.append(wire_t)
                    self._wire_bytes_sent += cnt * act_b
            comm.combine_async(
                mb_id=state.stage_idx,
                layer_id=layer_idx,
                peer_activations=per_peer,
                peer_metadata=None,
                sync_stream=True,
            )
            self.cell_watchdog.end_layer_heartbeat()
            return

        per_peer = []
        offset = 0
        for a in range(self.attn_size):
            cnt = int(state.peer_token_counts[a])
            if cnt == 0:
                per_peer.append(None)
            else:
                slice_bf16 = ffn_output[offset : offset + cnt].to(torch.bfloat16).contiguous()
                wire_t = pack_fp8_blk128_wire(slice_bf16) if use_fp8_wire else slice_bf16
                per_peer.append(wire_t)
                self._wire_bytes_sent += wire_t.numel() * wire_t.element_size()
                offset += cnt

        comm.combine_async(
            mb_id=state.stage_idx,
            layer_id=layer_idx,
            peer_activations=per_peer,
            peer_metadata=None,
            sync_stream=True,
        )
        self.cell_watchdog.end_layer_heartbeat()

    def get_v2_telemetry(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "arch_name": self.model_spec.arch_name,
            "graph_mode": self.graph_mode,
            "wire_dtype": self.wire_dtype,
            "enable_lookahead_t1": self.enable_lookahead_t1,
            "direct_kway_moe": self.extra_v2.direct_kway_moe,
            "direct_kway_max_u": self.extra_v2.direct_kway_max_u,
            "fused_unpack_nvfp4": self.extra_v2.fused_unpack_nvfp4,
            "pack_combine_v2": self.extra_v2.pack_combine_v2,
            "route_epoch": self.route_epoch,
            "wire_bytes_sent": self._wire_bytes_sent,
            "wire_bytes_recv": self._wire_bytes_recv,
            "lookahead_sent": self.lookahead_coord.sent_count if self.lookahead_coord else 0,
            "lookahead_prefetched_hits": self.lookahead_coord.prefetched_hits if self.lookahead_coord else 0,
            "cell_state": self.cell_watchdog.state.value,
            "watchdog_events": len(self.cell_watchdog.events),
            "kv_isolator": self.kv_isolator.stats(),
            "num_attn_groups": self.num_attn_groups,
            "attn_group_id": self.attn_group_id,
            "active_attn_group_id": self._active_attn_group_id,
            "active_attn_group_mask": self._active_attn_group_mask,
            "use_per_mb_group_mask": self._use_per_mb_group_mask,
            "active_attn_group_mask_per_mb": list(self._active_attn_group_mask_per_mb),
            "enable_layer_coalescing": self.extra_v2.enable_layer_coalescing,
            "enable_supergroup_pingpong": self.extra_v2.enable_supergroup_pingpong,
            "ep_tight_m_cap": self.extra_v2.ep_tight_m_cap,
            "ep_skew_factor": self.extra_v2.ep_skew_factor,
            "ep_tight_m_overflow_events": self.get_ep_tight_m_overflow_events(),
            "rail_affinity": self.extra_v2.rail_affinity,
            "stripe_threshold": self.extra_v2.stripe_threshold,
            "hot_reload_epoch": getattr(self, "_hot_reload_epoch", 0),
        }
        if isinstance(self.control_plane, IndependentAGroupControlMux):
            if hasattr(self.control_plane, "get_telemetry"):
                out["control_mux"] = self.control_plane.get_telemetry()
            else:
                out["control_mux"] = {
                    "arbitration_decisions": self.control_plane.arbitration_decisions,
                    "zero_hol_skips": self.control_plane.zero_hol_skips,
                    "group_dispatch_counts": dict(self.control_plane.group_dispatch_counts),
                }
        return out

    def _get_resident_state_pointers(self) -> dict[str, int]:
        """Return raw GPU memory addresses of long-lived State Units to prove zero reallocation."""
        ptrs: dict[str, int] = {}
        if self._gpu_global_to_local_slot is not None and hasattr(self._gpu_global_to_local_slot, "data_ptr"):
            ptrs["g2l_table_ptr"] = int(self._gpu_global_to_local_slot.data_ptr())
        if self._static_f_scratch_per_stage:
            s0 = self._static_f_scratch_per_stage[0]
            for k in ("direct_out_u", "direct_x_fp4", "direct_x_sf"):
                t = s0.get(k)
                if t is not None and hasattr(t, "data_ptr"):
                    ptrs[f"scratch_{k}_ptr"] = int(t.data_ptr())
        if self._comm is not None:
            for attr in ("_recv_gpu_buf", "_send_gpu_buf"):
                t = getattr(self._comm, attr, None)
                if t is not None and hasattr(t, "data_ptr"):
                    ptrs[f"rdma_mr{attr}_ptr"] = int(t.data_ptr())
        return ptrs

    def apply_hot_reload_rung0(self, updates: Mapping[str, Any]) -> dict[str, Any]:
        """
        RSInfer-inspired Rung 0 zero-pause parameter hot-reload without freeing resident
        GPU State Units (weights, KV cache, RDMA QP/MR handles).
        """
        from hot_reload_manager import ReloadRung, derive_minimal_rung

        rung = derive_minimal_rung(set(updates.keys()))
        if rung != ReloadRung.RUNG_0_PARAM:
            raise ValueError(
                f"apply_hot_reload_rung0 only accepts Rung 0 params (got rung={rung.name} for {sorted(updates)})"
            )
        prev = {
            "direct_kway_max_u": self.extra_v2.direct_kway_max_u,
            "ep_skew_factor": self.extra_v2.ep_skew_factor,
            "coalesce_window_us": self.extra_v2.coalesce_window_us,
            "active_group_ttl_ms": self.extra_v2.active_group_ttl_ms,
        }
        cur_dict = self.extra_v2.to_mapping()
        cur_dict.update(updates)
        self.extra_v2 = XMeshAFDExtraInfoV2.from_mapping(cur_dict)
        self._hot_reload_epoch = int(getattr(self, "_hot_reload_epoch", 0)) + 1
        self._hot_reload_applied_count += 1
        return {
            "epoch": self._hot_reload_epoch,
            "rung": int(rung),
            "previous": prev,
            "applied": dict(updates),
            "state_unit_ptrs": self._get_resident_state_pointers(),
        }

    def apply_hot_reload_updates(self, updates: Mapping[str, Any]) -> dict[str, Any]:
        """Apply Rung 0 (params) or Rung 2 (Triton kernel switch / module reload) without freeing State Units."""
        import importlib
        from hot_reload_manager import ReloadRung, derive_minimal_rung

        rung = derive_minimal_rung(set(updates.keys()))
        if rung > ReloadRung.RUNG_2_KERNEL_MODULE:
            raise ValueError(f"Live connector hot-reload supports Rungs 0-2 (got {rung.name})")
        prev_map = self.extra_v2.to_mapping()
        cur_dict = dict(prev_map)
        reload_mod = False
        for k, v in updates.items():
            if k in ("triton_kernel_module", "kernel_module", "pack_unpack_kernel_module"):
                reload_mod = bool(v)
            elif k in cur_dict:
                cur_dict[k] = v
        if reload_mod and _xgk is not None:
            importlib.reload(_xgk)
        self.extra_v2 = XMeshAFDExtraInfoV2.from_mapping(cur_dict)
        self._hot_reload_epoch = int(getattr(self, "_hot_reload_epoch", 0)) + 1
        self._hot_reload_applied_count += 1
        return {
            "epoch": self._hot_reload_epoch,
            "rung": int(rung),
            "applied": dict(updates),
            "reloaded_kernel_module": reload_mod,
            "state_unit_ptrs": self._get_resident_state_pointers(),
        }

    def _start_hot_reload_agent(self, port: int) -> None:
        """Start lightweight localhost HTTP 2PC control agent for live multi-rank hot-reload."""
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import threading

        conn = self

        class _HRHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _send(self, code: int, obj: dict[str, Any]) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path == "/status":
                    self._send(
                        200,
                        {
                            "ok": True,
                            "rank": conn.role_rank,
                            "epoch": conn._hot_reload_epoch,
                            "direct_kway_max_u": conn.extra_v2.direct_kway_max_u,
                            "fused_unpack_nvfp4": conn.extra_v2.fused_unpack_nvfp4,
                            "pack_combine_v2": conn.extra_v2.pack_combine_v2,
                            "fused_calls": conn._hot_reload_fused_calls,
                            "pack_v2_calls": conn._hot_reload_pack_v2_calls,
                            "applied_count": conn._hot_reload_applied_count,
                            "state_unit_ptrs": conn._get_resident_state_pointers(),
                        },
                    )
                    return
                self._send(404, {"ok": False, "error": "not_found"})

            def do_POST(self) -> None:
                clen = int(self.headers.get("Content-Length", "0") or "0")
                body = json.loads(self.rfile.read(clen).decode("utf-8")) if clen > 0 else {}
                tx_id = str(body.get("tx_id", "default"))
                updates = dict(body.get("updates") or {})
                inject_fail = str(body.get("inject_fail_phase", ""))
                try:
                    if self.path == "/tx/prepare":
                        if inject_fail == "prepare":
                            raise RuntimeError("injected_prepare_failure")
                        from hot_reload_manager import derive_minimal_rung

                        rung = derive_minimal_rung(set(updates.keys()))
                        conn._hot_reload_tx_snapshots[tx_id] = {
                            "epoch": conn._hot_reload_epoch,
                            "extra_map": conn.extra_v2.to_mapping(),
                            "ptrs": conn._get_resident_state_pointers(),
                            "updates": updates,
                        }
                        self._send(200, {"ok": True, "rank": conn.role_rank, "rung": int(rung), "ptrs": conn._hot_reload_tx_snapshots[tx_id]["ptrs"]})
                    elif self.path == "/tx/drain":
                        if inject_fail == "drain":
                            raise RuntimeError("injected_drain_failure")
                        self._send(200, {"ok": True, "rank": conn.role_rank, "drained": True})
                    elif self.path == "/tx/apply":
                        if inject_fail == "apply":
                            raise RuntimeError("injected_apply_failure")
                        snap = conn._hot_reload_tx_snapshots.get(tx_id)
                        eff_updates = updates if updates else (snap["updates"] if snap else {})
                        res = conn.apply_hot_reload_updates(eff_updates)
                        self._send(200, {"ok": True, "rank": conn.role_rank, **res})
                    elif self.path == "/tx/verify":
                        if inject_fail == "verify":
                            raise RuntimeError("injected_verify_failure")
                        snap = conn._hot_reload_tx_snapshots.get(tx_id) or {}
                        cur_ptrs = conn._get_resident_state_pointers()
                        prev_ptrs = snap.get("ptrs") or {}
                        ptrs_intact = all(cur_ptrs.get(k) == v for k, v in prev_ptrs.items())
                        if not ptrs_intact:
                            raise RuntimeError(f"state_unit_pointer_changed: prev={prev_ptrs} cur={cur_ptrs}")
                        self._send(200, {"ok": True, "rank": conn.role_rank, "ptrs_intact": True, "ptrs": cur_ptrs})
                    elif self.path == "/tx/commit":
                        conn._hot_reload_tx_snapshots.pop(tx_id, None)
                        self._send(200, {"ok": True, "rank": conn.role_rank, "epoch": conn._hot_reload_epoch})
                    elif self.path == "/tx/rollback":
                        snap = conn._hot_reload_tx_snapshots.pop(tx_id, None)
                        if snap is not None:
                            conn.extra_v2 = XMeshAFDExtraInfoV2.from_mapping(snap["extra_map"])
                            conn._hot_reload_epoch = int(snap["epoch"])
                        self._send(200, {"ok": True, "rank": conn.role_rank, "epoch": conn._hot_reload_epoch, "rolled_back": snap is not None})
                    else:
                        self._send(404, {"ok": False, "error": "unknown_path"})
                except Exception as exc:
                    self._send(500, {"ok": False, "rank": conn.role_rank, "error": str(exc)})

        try:
            srv = ThreadingHTTPServer(("127.0.0.1", int(port)), _HRHandler)
            t = threading.Thread(target=srv.serve_forever, name=f"xmesh-hr-r{self.role_rank}", daemon=True)
            t.start()
            self._hot_reload_server = srv
            self._hot_reload_thread = t
            print(f"[XMeshAFDConnectorV2] HotReload 2PC HTTP agent listening on 127.0.0.1:{port} (rank={self.role_rank})", flush=True)
        except Exception as exc:
            print(f"[XMeshAFDConnectorV2] WARN: failed to start HotReload agent on port {port}: {exc}", flush=True)

    def synchronize_lanes(self) -> None:
        if self.graph_mode and self.graph_proxy is not None:
            return
        super().synchronize_lanes()

    def close(self) -> None:
        try:
            if (
                self.is_ffn
                and self.role_rank == 0
                and isinstance(self.control_plane, IndependentAGroupControlMux)
            ):
                telem = (
                    self.control_plane.get_telemetry()
                    if hasattr(self.control_plane, "get_telemetry")
                    else {
                        "arbitration_decisions": self.control_plane.arbitration_decisions,
                        "zero_hol_skips": self.control_plane.zero_hol_skips,
                        "group_dispatch_counts": dict(self.control_plane.group_dispatch_counts),
                    }
                )
                telem["ep_tight_m_overflow_events"] = self.get_ep_tight_m_overflow_events()
                print(f"[XMeshAFDConnectorV2] final control_mux telemetry={json.dumps(telem, sort_keys=True)}", flush=True)
            elif self.is_ffn and self.role_rank == 0:
                print(
                    f"[XMeshAFDConnectorV2] final ep_tight_m_overflow_events={self.get_ep_tight_m_overflow_events()}",
                    flush=True,
                )
            if self.lookahead_coord is not None:
                self.lookahead_coord.close()
                self.lookahead_coord = None
            if self.graph_proxy is not None:
                self.graph_proxy.close()
                self.graph_proxy = None
            self.cell_watchdog.stop()
        finally:
            super().close()


__all__ = [
    "IndependentAGroupControlMux",
    "LookaheadControlEnvelope",
    "LookaheadT1Coordinator",
    "WIRE_BF16",
    "WIRE_FP8_BLK128",
    "XMeshAFDConnectorV2",
    "XMeshAFDControlPlaneV2",
    "XMeshAFDExtraInfoV2",
    "XMeshTransferStateV2",
    "fp8_blk128_dequantize",
    "fp8_blk128_quantize",
    "normalize_wire_dtype",
    "pack_fp8_blk128_wire",
    "static_grouped_swiglu_moe",
    "unpack_fp8_blk128_wire",
]
