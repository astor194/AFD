#!/usr/bin/env python3
"""
Non-invasive vLLM AFD Connector (XMeshAFDConnector) bridging:
  - attn-0/attn-1 ROCm vLLM 0.34.0 (Attention pool, e.g. 16x ROCm-Accelerator, 85-90% KV)
  - ffn-0      CUDA vLLM 0.32.0 (FFN pool, e.g. 7x CUDA-Accelerator, NVFP4 EP7, 0 KV)

Transport:
  - Data plane: xmesh_py.XMeshCommunicator (standard libibverbs RDMA_WRITE_WITH_IMM,
    BF16 activations + int32 routing metadata, zero NCCL/RCCL/NVSHMEM dependency)
  - Control plane: XMeshAFDControlPlane over TCP/IPoIB sockets exchanging standard
    AFDControlPayload JSON wire messages.
"""

from __future__ import annotations

import collections
import json
import os
import socket
import struct
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

try:
    import torch
    HAS_TORCH = True
except ImportError:  # pragma: no cover - CPU unit test without PyTorch
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

# Ensure sibling xmesh directory is importable without polluting global site-packages
_THIS_DIR = Path(__file__).resolve().parent
_DEFAULT_XMESH_DIR = os.environ.get("XMESH_DIR", str(_THIS_DIR.parent / "xmesh"))
if _DEFAULT_XMESH_DIR and os.path.isdir(_DEFAULT_XMESH_DIR) and _DEFAULT_XMESH_DIR not in sys.path:
    sys.path.insert(0, _DEFAULT_XMESH_DIR)

from xmesh_py import (  # noqa: E402
    MockMeshBus,
    XMeshCommunicator,
    XMeshConfig,
)

# ---------------------------------------------------------------------------
# Import afd_plugin contracts when available; provide exact duck-typed stubs
# for CPU-only unit tests outside vLLM containers.
# ---------------------------------------------------------------------------
try:
    from afd_plugin.config import AFDConfig, connector_extra_config_from_source
    from afd_plugin.connectors.base import (
        AFDControlPlane,
        AFDControlPlaneClosedError,
        AFDRoutedExpertsConnector,
        ConnectorExtraInfo,
    )
    from afd_plugin.connectors.metadata import (
        AFDA2FTransferPayload,
        AFDControlPayload,
        AFDDPMetadata,
        AFDTransferContext,
        AFDTransferMetadata,
        AFDTransferState,
        FFNLocalExperts,
        LocalExpertWeights,
        decode_control_payload,
        encode_control_payload,
    )

    HAS_AFD_PLUGIN = True
except ImportError:  # pragma: no cover - CPU unit test fallback
    HAS_AFD_PLUGIN = False

    class AFDControlPlaneClosedError(RuntimeError):
        pass

    @dataclass(frozen=True)
    class ConnectorExtraInfo:
        @classmethod
        def from_mapping(cls, raw: Mapping[str, Any] | None) -> "ConnectorExtraInfo":
            return cls()

        def to_mapping(self) -> dict[str, Any]:
            return {}

    @dataclass(frozen=True)
    class AFDConfig:
        connector: str = "XMeshAFDConnector"
        async_dp: bool = False
        role: str = "attention"
        port: int = 29555
        host: str = "127.0.0.1"
        num_attention_ranks: int = 1
        num_ffn_ranks: int = 1
        compute_gate_on_attention: bool = True
        afd_process_group_timeout_s: int = 300
        connector_extra_config: dict[str, Any] = field(default_factory=dict)

    def connector_extra_config_from_source(source: Any) -> dict[str, Any]:
        ac = getattr(source, "additional_config", None) or {}
        return dict(ac.get("afd", {}).get("connector_extra_config", {}))

    @dataclass
    class AFDDPMetadata:
        num_tokens_across_dp_cpu: Any
        max_tokens_across_dp_cpu: Any = None

        def __post_init__(self) -> None:
            if HAS_TORCH:
                self.num_tokens_across_dp_cpu = torch.as_tensor(
                    self.num_tokens_across_dp_cpu, dtype=torch.int32, device="cpu"
                )
                if self.max_tokens_across_dp_cpu is None:
                    self.max_tokens_across_dp_cpu = self.num_tokens_across_dp_cpu.max()
            else:
                vals = [int(x) for x in self.num_tokens_across_dp_cpu]
                self.num_tokens_across_dp_cpu = vals
                if self.max_tokens_across_dp_cpu is None:
                    self.max_tokens_across_dp_cpu = max(vals) if vals else 0

    @dataclass
    class AFDControlPayload:
        dp_metadata_list: dict[int, AFDDPMetadata]
        is_graph_capturing: bool = False
        is_warmup: bool = False
        is_graph_replaying: bool = False
        is_profile: bool = False

    @dataclass
    class AFDTransferState:
        pass

    @dataclass
    class AFDTransferMetadata:
        layer_idx: int
        stage_idx: int
        seq_lens: list[int]

        @property
        def total_tokens(self) -> int:
            return sum(self.seq_lens)

        @classmethod
        def create_attention_metadata(
            cls, *, layer_idx: int, stage_idx: int, seq_len: int
        ) -> "AFDTransferMetadata":
            return cls(layer_idx=layer_idx, stage_idx=stage_idx, seq_lens=[seq_len])

        @classmethod
        def create_ffn_metadata(
            cls, *, layer_idx: int, stage_idx: int, seq_lens: list[int]
        ) -> "AFDTransferMetadata":
            return cls(layer_idx=layer_idx, stage_idx=stage_idx, seq_lens=list(seq_lens))

        def validate_tensor_shape(self, tensor_shape: tuple[int, ...]) -> bool:
            return len(tensor_shape) > 0 and tensor_shape[0] == self.total_tokens

    @dataclass
    class AFDTransferContext:
        metadata: AFDTransferMetadata
        states: AFDTransferState | None = None

    @dataclass
    class AFDA2FTransferPayload:
        hidden_states: torch.Tensor
        context: AFDTransferContext
        router_logits: torch.Tensor | None = None
        input_ids: torch.Tensor | None = None
        topk_ids: torch.Tensor | None = None
        topk_weights: torch.Tensor | None = None

    @dataclass(frozen=True)
    class LocalExpertWeights:
        w13: torch.Tensor
        w2: torch.Tensor
        w13_scale: torch.Tensor | None = None
        w2_scale: torch.Tensor | None = None

        @property
        def num_experts(self) -> int:
            return int(self.w13.shape[0])

    @dataclass(frozen=True)
    class FFNLocalExperts:
        expert_ids: tuple[int, ...]
        weights: LocalExpertWeights

    class AFDControlPlane:
        def close(self) -> None:
            return None

    class AFDRoutedExpertsConnector:
        control_plane: AFDControlPlane | None = None
        attn_size: int = 0
        ffn_size: int = 0

        def __init__(
            self,
            rank: int,
            local_rank: int,
            vllm_config: Any,
            afd_config: AFDConfig,
            role_rank: int,
        ) -> None:
            self.rank = rank
            self.local_rank = local_rank
            self.vllm_config = vllm_config
            self.afd_config = afd_config
            self.role_rank = role_rank
            self.extra_info = self.parse_extra_config(
                connector_extra_config_from_source(vllm_config)
            )

    def encode_control_payload(payload: AFDControlPayload) -> bytes:
        meta_out: dict[str, dict[str, Any]] = {}
        for s_idx, dp_meta in payload.dp_metadata_list.items():
            toks_raw = dp_meta.num_tokens_across_dp_cpu
            toks_list = toks_raw.tolist() if hasattr(toks_raw, "tolist") else list(toks_raw)
            meta_out[str(int(s_idx))] = {
                "num_tokens_across_dp_cpu": toks_list,
                "max_tokens_across_dp_cpu": int(dp_meta.max_tokens_across_dp_cpu),
            }
        return json.dumps(
            {
                "dp_metadata_list": meta_out,
                "is_graph_capturing": bool(payload.is_graph_capturing),
                "is_warmup": bool(payload.is_warmup),
                "is_graph_replaying": bool(payload.is_graph_replaying),
                "is_profile": bool(payload.is_profile),
            },
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")

    def decode_control_payload(payload_bytes: bytes) -> AFDControlPayload:
        raw = json.loads(payload_bytes.decode("utf-8"))
        dp_list: dict[int, AFDDPMetadata] = {}
        for k, v in raw["dp_metadata_list"].items():
            toks_vals = [int(x) for x in v["num_tokens_across_dp_cpu"]]
            max_val = int(v["max_tokens_across_dp_cpu"])
            dp_list[int(k)] = AFDDPMetadata(
                num_tokens_across_dp_cpu=(
                    torch.tensor(toks_vals, dtype=torch.int32) if HAS_TORCH else toks_vals
                ),
                max_tokens_across_dp_cpu=(
                    torch.tensor(max_val, dtype=torch.int32) if HAS_TORCH else max_val
                ),
            )
        return AFDControlPayload(
            dp_metadata_list=dp_list,
            is_graph_capturing=bool(raw.get("is_graph_capturing", False)),
            is_warmup=bool(raw.get("is_warmup", False)),
            is_graph_replaying=bool(raw.get("is_graph_replaying", False)),
            is_profile=bool(raw.get("is_profile", False)),
        )


# ---------------------------------------------------------------------------
# Optional vLLM NVFP4 executor import (ffn-0 CUDA only)
# ---------------------------------------------------------------------------
try:
    from afd_plugin.connectors.gpu.deepep_m2n.nvfp4_experts import (
        NvFp4ExpertWeights,
        run_nvfp4_experts,
    )

    HAS_NVFP4_EXPERTS = True
except ImportError:
    NvFp4ExpertWeights = None  # type: ignore[assignment,misc]
    run_nvfp4_experts = None  # type: ignore[assignment]
    HAS_NVFP4_EXPERTS = False


# ---------------------------------------------------------------------------
# TCP Socket framing helpers for XMeshAFDControlPlane & Expert Map exchange
# ---------------------------------------------------------------------------
def _sock_send_frame(sock: socket.socket, data: bytes) -> None:
    sock.sendall(struct.pack("!I", len(data)) + data)


def _sock_recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("peer closed control socket")
        buf.extend(chunk)
    return bytes(buf)


def _sock_recv_frame(sock: socket.socket) -> bytes:
    hdr = _sock_recv_exact(sock, 4)
    (length,) = struct.unpack("!I", hdr)
    if length > 64 * 1024 * 1024:
        raise ValueError(f"control frame too large: {length}")
    return _sock_recv_exact(sock, length)


# ---------------------------------------------------------------------------
# Connector Extra Config
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class XMeshAFDExtraInfo(ConnectorExtraInfo):
    """Configuration parsed from ``additional_config['afd']['connector_extra_config']``."""

    coord_host: str = ""
    coord_port: int = 29555
    control_port: int = 29556
    devices: str = "auto"
    rail_affinity: str = "pcie_1to1"
    local_gpu_id: int = -1
    rail_mode: str = "auto"
    mr_mode: str = "auto"
    stripe_threshold: int = 65536
    max_tokens_per_peer: int = 1024
    max_microbatches: int = 3
    num_experts: int = 256
    num_redundant_experts: int = 0
    top_k: int = 8
    hidden_size: int = 6144
    use_grh: bool = False
    gid_index: int = 0
    timeout_s: float = 300.0
    backend: str = "ibverbs"
    device: str = ""
    lib_path: str | None = None
    routed_scaling_factor: float = 2.5

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "XMeshAFDExtraInfo":
        if not raw:
            return cls()
        if not isinstance(raw, Mapping):
            raise TypeError("connector_extra_config must be a mapping")
        devices_val = raw.get("devices", cls.devices)
        if isinstance(devices_val, (list, tuple)):
            devices_val = ",".join(str(x) for x in devices_val)
        return cls(
            coord_host=str(raw.get("coord_host", "")),
            coord_port=int(raw.get("coord_port", cls.coord_port)),
            control_port=int(raw.get("control_port", cls.control_port)),
            devices=str(devices_val),
            rail_affinity=str(raw.get("rail_affinity", cls.rail_affinity)),
            local_gpu_id=int(raw.get("local_gpu_id", cls.local_gpu_id)),
            rail_mode=str(raw.get("rail_mode", cls.rail_mode)),
            mr_mode=str(raw.get("mr_mode", cls.mr_mode)),
            stripe_threshold=int(raw.get("stripe_threshold", cls.stripe_threshold)),
            max_tokens_per_peer=int(raw.get("max_tokens_per_peer", cls.max_tokens_per_peer)),
            max_microbatches=int(raw.get("max_microbatches", cls.max_microbatches)),
            num_experts=int(raw.get("num_experts", cls.num_experts)),
            num_redundant_experts=int(raw.get("num_redundant_experts", cls.num_redundant_experts)),
            top_k=int(raw.get("top_k", cls.top_k)),
            hidden_size=int(raw.get("hidden_size", cls.hidden_size)),
            use_grh=bool(raw.get("use_grh", cls.use_grh)),
            gid_index=int(raw.get("gid_index", cls.gid_index)),
            timeout_s=float(raw.get("timeout_s", cls.timeout_s)),
            backend=str(raw.get("backend", cls.backend)),
            device=str(raw.get("device", cls.device)),
            lib_path=raw.get("lib_path", None),
            routed_scaling_factor=float(raw.get("routed_scaling_factor", cls.routed_scaling_factor)),
        )

    def to_mapping(self) -> dict[str, Any]:
        return {
            "coord_host": self.coord_host,
            "coord_port": self.coord_port,
            "control_port": self.control_port,
            "devices": self.devices,
            "rail_affinity": self.rail_affinity,
            "local_gpu_id": self.local_gpu_id,
            "rail_mode": self.rail_mode,
            "mr_mode": self.mr_mode,
            "stripe_threshold": self.stripe_threshold,
            "max_tokens_per_peer": self.max_tokens_per_peer,
            "max_microbatches": self.max_microbatches,
            "num_experts": self.num_experts,
            "num_redundant_experts": self.num_redundant_experts,
            "top_k": self.top_k,
            "hidden_size": self.hidden_size,
            "use_grh": self.use_grh,
            "gid_index": self.gid_index,
            "timeout_s": self.timeout_s,
            "backend": self.backend,
            "device": self.device,
            "lib_path": self.lib_path,
            "routed_scaling_factor": self.routed_scaling_factor,
        }


# ---------------------------------------------------------------------------
# TCP Control Plane (Zero NCCL/RCCL dependency across AMD <-> NVIDIA)
# ---------------------------------------------------------------------------
class XMeshAFDControlPlane(AFDControlPlane):
    """TCP-socket DP metadata control plane for cross-vendor Attention <-> FFN."""

    def __init__(self, connector: "XMeshAFDConnector") -> None:
        self._connector = connector
        self._closed = False
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._server_sock: socket.socket | None = None
        self._client_socks: list[socket.socket] = []
        self._ffn_sock: socket.socket | None = None
        self._accept_thread: threading.Thread | None = None
        self._bound_port: int = 0
        self.last_payload: AFDControlPayload | None = None

    @property
    def is_sender(self) -> bool:
        return self._connector.afd_config.role == "attention" and self._connector.role_rank == 0

    @property
    def bound_port(self) -> int:
        return self._bound_port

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
        """
        Called during init_afd_connector:
          - A0 listens on control_port for F[0..ffn_size-1] and A[1..attn_size-1],
            exchanges F's real local expert_ids -> global expert_to_f_rank map,
            closes A[1..attn_size-1] handshake sockets, and retains F[0..ffn_size-1]
            sockets for send_dp_metadata_list.
          - A[1..attn_size-1] connect, receive expert_to_f_rank, and close.
          - F[0..ffn_size-1] connect, send local_expert_ids, receive expert_to_f_rank,
            and keep socket open for recv_dp_metadata_list.
        """
        role = self._connector.afd_config.role
        role_rank = self._connector.role_rank

        if role == "attention" and self.is_sender:
            total_clients = ffn_size + max(0, attn_size - 1)
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("0.0.0.0", port))
            srv.listen(max(16, total_clients * 2))
            srv.settimeout(0.5)
            self._server_sock = srv
            self._bound_port = int(srv.getsockname()[1])

            ffn_conns: dict[int, tuple[socket.socket, list[int]]] = {}
            attn_conns: dict[int, socket.socket] = {}

            def _accept_all() -> None:
                deadline = time.monotonic() + timeout_s
                while not self._closed and (len(ffn_conns) < ffn_size or len(attn_conns) < max(0, attn_size - 1)):
                    if time.monotonic() > deadline:
                        break
                    conn: socket.socket | None = None
                    try:
                        conn, _ = srv.accept()
                        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        conn.settimeout(min(10.0, max(1.0, deadline - time.monotonic())))
                        reg = json.loads(_sock_recv_frame(conn).decode("utf-8"))
                        c_role = str(reg.get("role", "ffn"))
                        c_rank = int(reg.get("role_rank", 0))
                        c_eids = [int(x) for x in (reg.get("expert_ids") or [])]
                        stale_sock: socket.socket | None = None
                        with self._cond:
                            if c_role == "ffn":
                                prev = ffn_conns.get(c_rank)
                                if prev is not None:
                                    stale_sock = prev[0]
                                ffn_conns[c_rank] = (conn, c_eids)
                            else:
                                stale_sock = attn_conns.get(c_rank)
                                attn_conns[c_rank] = conn
                            self._cond.notify_all()
                        conn = None
                        if stale_sock is not None:
                            try:
                                stale_sock.close()
                            except OSError:
                                pass
                    except socket.timeout:
                        continue
                    except (ConnectionError, OSError, ValueError):
                        if conn is not None:
                            try:
                                conn.close()
                            except OSError:
                                pass
                        if self._closed or self._server_sock is None or srv.fileno() < 0:
                            break
                        continue

            def _cleanup_failed_server() -> None:
                self._closed = True
                if self._server_sock is not None:
                    try:
                        self._server_sock.close()
                    except OSError:
                        pass
                    self._server_sock = None
                if self._accept_thread is not None:
                    self._accept_thread.join(timeout=2.0)
                    self._accept_thread = None
                with self._cond:
                    for c_sock, _eids in ffn_conns.values():
                        try:
                            c_sock.close()
                        except OSError:
                            pass
                    ffn_conns.clear()
                    for a_sock in attn_conns.values():
                        try:
                            a_sock.close()
                        except OSError:
                            pass
                    attn_conns.clear()

            self._accept_thread = threading.Thread(
                target=_accept_all, name="xmesh-afd-ctrl-accept", daemon=True
            )
            self._accept_thread.start()
            with self._cond:
                deadline = time.monotonic() + timeout_s
                while (len(ffn_conns) < ffn_size or len(attn_conns) < max(0, attn_size - 1)) and not self._closed:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        break
                    self._cond.wait(timeout=min(0.5, rem))

            if self._closed:
                _cleanup_failed_server()
                raise AFDControlPlaneClosedError("control plane closed during handshake")
            if len(ffn_conns) < ffn_size or len(attn_conns) < max(0, attn_size - 1):
                got_f, got_a = len(ffn_conns), len(attn_conns)
                _cleanup_failed_server()
                raise TimeoutError(
                    f"XMeshAFDControlPlane timed out waiting for peers: "
                    f"ffn={got_f}/{ffn_size}, attn={got_a}/{max(0, attn_size - 1)}"
                )

            # Build authoritative expert_to_f_rank from F[0..ffn_size-1] real expert_ids
            e2f = [-1] * num_experts
            for f_r in sorted(ffn_conns):
                _c, eids = ffn_conns[f_r]
                for eid in eids:
                    if 0 <= eid < num_experts and e2f[eid] == -1:
                        e2f[eid] = f_r
            has_real_map = all(v >= 0 for v in e2f)
            if not has_real_map:
                e2f = []

            ack_bytes = json.dumps({"expert_to_f_rank": e2f}, separators=(",", ":")).encode("utf-8")
            with self._lock:
                self._client_socks = [ffn_conns[f_r][0] for f_r in sorted(ffn_conns)]
                for sock in self._client_socks:
                    sock.settimeout(max(1.0, min(30.0, timeout_s)))
                    _sock_send_frame(sock, ack_bytes)
                for a_sock in attn_conns.values():
                    try:
                        a_sock.settimeout(max(1.0, min(30.0, timeout_s)))
                        _sock_send_frame(a_sock, ack_bytes)
                    finally:
                        try:
                            a_sock.close()
                        except OSError:
                            pass
            if self._server_sock is not None:
                try:
                    self._server_sock.close()
                except OSError:
                    pass
                self._server_sock = None
            if self._accept_thread is not None:
                self._accept_thread.join(timeout=2.0)
                self._accept_thread = None
            return e2f if e2f else None

        # Client path: F[0..ffn_size-1] or A[1..attn_size-1]
        deadline = time.monotonic() + timeout_s
        connect_cap_s = float(getattr(self, "_connect_timeout_s", 5.0))
        last_err: Exception | None = None
        while not self._closed and time.monotonic() < deadline:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(min(connect_cap_s, max(0.5, deadline - time.monotonic())))
            try:
                s.connect((host, port))
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s.settimeout(max(1.0, deadline - time.monotonic()))
                reg_payload = json.dumps(
                    {
                        "role": role,
                        "role_rank": role_rank,
                        "expert_ids": list(local_expert_ids) if local_expert_ids is not None else [],
                    },
                    separators=(",", ":"),
                ).encode("utf-8")
                _sock_send_frame(s, reg_payload)
                ack = json.loads(_sock_recv_frame(s).decode("utf-8"))
                e2f = [int(x) for x in (ack.get("expert_to_f_rank") or [])]
                if role == "ffn":
                    s.settimeout(1.0)
                    self._ffn_sock = s
                else:
                    s.close()
                return e2f if e2f else None
            except OSError as exc:
                last_err = exc
                s.close()
                time.sleep(0.1)
        if self._closed:
            raise AFDControlPlaneClosedError("control plane closed while connecting")
        raise TimeoutError(
            f"XMeshAFDControlPlane failed to connect to {host}:{port}: {last_err}"
        )

    def close(self) -> None:
        self._closed = True
        with self._cond:
            self._cond.notify_all()
            for s in self._client_socks:
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    s.close()
                except OSError:
                    pass
            self._client_socks.clear()
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except OSError:
                pass
            self._server_sock = None
        if self._ffn_sock is not None:
            try:
                self._ffn_sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                self._ffn_sock.close()
            except OSError:
                pass
            self._ffn_sock = None
        if self._accept_thread is not None:
            self._accept_thread.join(timeout=2.0)
            self._accept_thread = None

    def update_state_from_dp_metadata(self, payload: AFDControlPayload) -> None:
        self.last_payload = payload
        self._connector._apply_control_payload(payload)

    def send_dp_metadata_list(self, payload: AFDControlPayload) -> None:
        if not self.is_sender:
            return
        if self._closed:
            raise AFDControlPlaneClosedError("control plane is closed")
        raw = encode_control_payload(payload)
        with self._lock:
            for sock in self._client_socks:
                _sock_send_frame(sock, raw)

    def recv_dp_metadata_list(self) -> AFDControlPayload:
        if self._ffn_sock is None:
            if self._closed:
                raise AFDControlPlaneClosedError("control plane is closed")
            raise RuntimeError("XMeshAFDControlPlane FFN socket is not connected")
        while not self._closed:
            try:
                raw = _sock_recv_frame(self._ffn_sock)
                payload = decode_control_payload(raw)
                self.last_payload = payload
                return payload
            except socket.timeout:
                continue
            except (ConnectionError, OSError) as exc:
                if self._closed:
                    raise AFDControlPlaneClosedError("control plane closed") from exc
                raise AFDControlPlaneClosedError(f"control plane disconnected: {exc}") from exc
        raise AFDControlPlaneClosedError("control plane is closed")


# ---------------------------------------------------------------------------
# Per-transfer State carried between recv_attn_output -> run_experts -> send_ffn_output
# ---------------------------------------------------------------------------
@dataclass
class XMeshTransferState(AFDTransferState):
    stage_idx: int
    layer_idx: int
    peer_token_counts: list[int]
    peer_local_tok_indices: list[torch.Tensor]  # [T_{a,f}] per A peer
    row_token_map: torch.Tensor               # [R] maps expanded expert row -> token idx in [0, sum(T_{a,f}))
    row_topk_weights: torch.Tensor            # [R] float32 weights per expanded row
    recv_count_psum: torch.Tensor             # [E_local] int32 exclusive/inclusive prefix sum
    num_unique_tokens: int
    # Cached flattened inputs ready for run_nvfp4_experts / fallback executor
    expanded_x: torch.Tensor                  # [R, H] bf16


@dataclass
class _AttentionStageSaved:
    peer_indices: list[torch.Tensor]
    num_tokens_in: int
    hidden_size: int
    dtype: torch.dtype
    device: torch.device


# ---------------------------------------------------------------------------
# XMeshAFDConnector (implements AFDRoutedExpertsConnector for 16A <-> 7F)
# ---------------------------------------------------------------------------
def _resolve_connector_local_gpu_id(local_rank: int) -> int:
    """Map process-local rank to physical node GPU index (never falls back to global role_rank)."""
    for var in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        val = os.environ.get(var, "").strip()
        if val:
            vis = [int(tok.strip()) for tok in val.split(",") if tok.strip().isdigit()]
            if len(vis) == 1:
                return vis[0]
            if 0 <= local_rank < len(vis):
                return vis[local_rank]
    if HAS_TORCH and torch.cuda.is_available():
        try:
            from vllm.platforms import current_platform
            vis_id = int(current_platform.logical_device_id_to_visible_device_id(local_rank))
            if vis_id >= 0:
                return vis_id
        except Exception:
            pass
    return local_rank % 8


class XMeshAFDConnector(AFDRoutedExpertsConnector):
    """Cross-vendor AFD connector built on xmesh_ibverbs (libibverbs RDMA)."""

    @classmethod
    def parse_extra_config(cls, raw: Mapping[str, Any] | None) -> XMeshAFDExtraInfo:
        return XMeshAFDExtraInfo.from_mapping(raw)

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
    ) -> None:
        super().__init__(rank, local_rank, vllm_config, afd_config, role_rank)
        self.extra: XMeshAFDExtraInfo = self.extra_info  # type: ignore[assignment]
        self.attn_size = int(afd_config.num_attention_ranks)
        self.ffn_size = int(afd_config.num_ffn_ranks)
        self.is_ffn = afd_config.role == "ffn"
        self.is_attn = not self.is_ffn

        # Resolve model dims from vllm_config when present
        model_cfg = getattr(vllm_config, "model_config", None)
        hf_text = getattr(model_cfg, "hf_text_config", None)
        self.hidden_size = int(getattr(hf_text, "hidden_size", self.extra.hidden_size))
        self.num_experts = int(getattr(hf_text, "n_routed_experts", self.extra.num_experts))
        self.top_k = int(getattr(hf_text, "num_experts_per_tok", self.extra.top_k))
        self.routed_scaling_factor = float(
            getattr(hf_text, "routed_scaling_factor", self.extra.routed_scaling_factor)
        )

        # Metadata ints per token sent on Dispatch A -> F:
        # [local_tok_idx (1), topk_ids (top_k), topk_weights_as_int32 (top_k)]
        self.meta_ints_per_token = 1 + 2 * self.top_k

        # Resolve physical GPU id (from local_rank + HIP/ROCR/CUDA_VISIBLE_DEVICES, never global role_rank)
        self.resolved_local_gpu_id: int = (
            self.extra.local_gpu_id
            if self.extra.local_gpu_id >= 0
            else _resolve_connector_local_gpu_id(local_rank)
        )

        # Resolve torch device
        if self.extra.device:
            self.device = torch.device(self.extra.device) if HAS_TORCH else self.extra.device  # type: ignore[assignment]
        elif self.extra.backend == "mock":
            self.device = torch.device("cpu") if HAS_TORCH else "cpu"  # type: ignore[assignment]
        elif HAS_TORCH and torch.cuda.is_available():
            try:
                from vllm.platforms import current_platform
                vis_id = current_platform.logical_device_id_to_visible_device_id(local_rank)
            except Exception:
                vis_id = local_rank
            self.device = torch.device(f"cuda:{vis_id}")
        elif HAS_TORCH:
            self.device = torch.device("cpu")
        else:
            self.device = "cpu"  # type: ignore[assignment]

        self.control_plane: AFDControlPlane = (
            control_plane_override if control_plane_override is not None else XMeshAFDControlPlane(self)
        )
        self._mock_bus = mock_bus
        self._comm: XMeshCommunicator | None = None
        self._initialized = False
        self._stage_dp_metadata: dict[int, AFDDPMetadata] = {}
        self._attn_pending: dict[tuple[int, int], _AttentionStageSaved] = {}
        self._attn_stage_layers: dict[int, collections.deque[int]] = collections.defaultdict(
            collections.deque
        )
        self._ffn_stage_cursor: dict[int, int] = collections.defaultdict(int)
        self._moe_layer_indices: tuple[int, ...] = ()
        self._local_experts: dict[int, FFNLocalExperts] = {}
        self._expert_to_f_rank: torch.Tensor | None = None  # [num_experts] -> f_rank (0..F-1)
        self._local_global_to_slot: dict[int, int] = {}

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    def _apply_control_payload(self, payload: AFDControlPayload) -> None:
        for stage_idx, dp_meta in payload.dp_metadata_list.items():
            self._stage_dp_metadata[int(stage_idx)] = dp_meta
            if self.is_ffn:
                self._ffn_stage_cursor[int(stage_idx)] = 0

    def init_afd_connector(
        self,
        *,
        moe_layer_indices: Sequence[int] | None = None,
        local_experts: Mapping[int, FFNLocalExperts] | None = None,
    ) -> None:
        if self._initialized:
            return

        if moe_layer_indices is not None:
            self._moe_layer_indices = tuple(int(x) for x in moe_layer_indices)
        if local_experts is not None:
            self._local_experts = dict(local_experts)

        coord_host = self.extra.coord_host or self.afd_config.host
        coord_port = int(self.extra.coord_port or self.afd_config.port)
        ctrl_port = int(self.extra.control_port)

        # 1. Start or connect TCP control plane (exchanges real FFN expert_ids -> expert_to_f_rank)
        exchanged_e2f: list[int] | None = None
        if isinstance(self.control_plane, XMeshAFDControlPlane):
            local_eids: list[int] | None = None
            if self.is_ffn and self._moe_layer_indices and self._moe_layer_indices[0] in self._local_experts:
                local_eids = [int(x) for x in self._local_experts[self._moe_layer_indices[0]].expert_ids]
            exchanged_e2f = self.control_plane.start_endpoint(
                host=coord_host,
                port=ctrl_port,
                ffn_size=self.ffn_size,
                timeout_s=self.extra.timeout_s,
                attn_size=self.attn_size,
                local_expert_ids=local_eids,
                num_experts=self.num_experts,
            )

        # 2. Build XMeshCommunicator (ibverbs or mock)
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
            rail_affinity=self.extra.rail_affinity,
            local_gpu_id=self.resolved_local_gpu_id,
            rail_mode=self.extra.rail_mode,
            stripe_threshold=self.extra.stripe_threshold,
            mr_mode=self.extra.mr_mode,
            device=str(self.device),
            use_grh=self.extra.use_grh,
            gid_index=self.extra.gid_index,
            backend=self.extra.backend,
            lib_path=self.extra.lib_path,
            start_embedded_coord=start_coord,
        )
        self._comm = XMeshCommunicator(xmesh_cfg, mock_bus=self._mock_bus)

        # 3. Build expert_id -> F-rank mapping (prefer real exchanged map from FFN, fallback deterministic)
        self._build_expert_placement(exchanged_e2f=exchanged_e2f)
        self._initialized = True

    def _build_expert_placement(self, *, exchanged_e2f: list[int] | None = None) -> None:
        """Build logical expert_id -> F-rank table from FFN handshake or vLLM determine_expert_map."""
        if exchanged_e2f is not None and len(exchanged_e2f) == self.num_experts:
            self._expert_to_f_rank = torch.tensor(
                exchanged_e2f, dtype=torch.int32, device=self.device
            )
        else:
            total_physical = self.num_experts + max(0, self.extra.num_redundant_experts)
            base = total_physical // self.ffn_size
            rem = total_physical % self.ffn_size
            mapping = torch.empty((self.num_experts,), dtype=torch.int32, device=self.device)
            for r in range(self.ffn_size):
                r_start = r * base + min(r, rem)
                r_cnt = base + (1 if r < rem else 0)
                r_end = min(self.num_experts, r_start + r_cnt)
                if r_start < self.num_experts and r_end > r_start:
                    mapping[r_start:r_end] = r
            self._expert_to_f_rank = mapping

        if self.is_ffn:
            if self._moe_layer_indices and self._moe_layer_indices[0] in self._local_experts:
                first_ids = self._local_experts[self._moe_layer_indices[0]].expert_ids
                self._local_global_to_slot = {
                    int(eid): idx for idx, eid in enumerate(first_ids) if int(eid) >= 0
                }
            else:
                total_physical = self.num_experts + max(0, self.extra.num_redundant_experts)
                base = total_physical // self.ffn_size
                rem = total_physical % self.ffn_size
                start = self.role_rank * base + min(self.role_rank, rem)
                cnt = base + (1 if self.role_rank < rem else 0)
                end = min(self.num_experts, start + cnt)
                self._local_global_to_slot = {eid: eid - start for eid in range(start, end)}

    def _check_initialized(self) -> XMeshCommunicator:
        if not self._initialized or self._comm is None:
            raise RuntimeError("XMeshAFDConnector is not initialized; call init_afd_connector() first")
        return self._comm

    # ==============================
    # Attention-side data path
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
        comm = self._check_initialized()
        meta = context.metadata
        stage_idx = int(meta.stage_idx)
        layer_idx = int(meta.layer_idx)

        if topk_ids is None or topk_weights is None:
            if router_logits is None:
                raise ValueError(
                    "XMeshAFDConnector requires topk_ids & topk_weights (or router_logits)"
                )
            probs = torch.sigmoid(router_logits.float())
            topk_weights, topk_ids = torch.topk(probs, k=self.top_k, dim=-1)
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            topk_weights = topk_weights * self.routed_scaling_factor

        assert self._expert_to_f_rank is not None
        num_tokens = int(hidden_states.shape[0])
        topk_ids_i32 = topk_ids.to(torch.int32)
        topk_w_f32 = topk_weights.to(torch.float32)

        # Map each selected expert (>= 0) to F rank; unrouted (-1) maps to -1
        valid_mask = (topk_ids_i32 >= 0) & (topk_ids_i32 < self.num_experts)
        clamped_ids = topk_ids_i32.clamp(0, self.num_experts - 1)
        target_f = torch.where(
            valid_mask,
            self._expert_to_f_rank[clamped_ids],
            torch.full_like(topk_ids_i32, -1),
        )

        peer_acts: list[torch.Tensor | None] = []
        peer_metas: list[torch.Tensor | None] = []
        peer_indices: list[torch.Tensor] = []

        for f in range(self.ffn_size):
            hit_mask = (target_f == f).any(dim=1)  # [B]
            tok_idx = torch.nonzero(hit_mask, as_tuple=False).squeeze(-1)
            peer_indices.append(tok_idx)
            cnt = int(tok_idx.numel())
            if cnt == 0:
                peer_acts.append(None)
                peer_metas.append(None)
                continue

            act_f = hidden_states[tok_idx].to(torch.bfloat16).contiguous()
            sel_ids = topk_ids_i32[tok_idx]
            sel_tf = target_f[tok_idx]
            sel_w = topk_w_f32[tok_idx]

            # Mask out experts not owned by F rank f
            local_mask = sel_tf == f
            masked_ids = torch.where(local_mask, sel_ids, torch.full_like(sel_ids, -1))
            masked_w = torch.where(local_mask, sel_w, torch.zeros_like(sel_w))
            w_bits = masked_w.contiguous().view(torch.int32)

            meta_f = torch.cat(
                [tok_idx.to(torch.int32).unsqueeze(-1), masked_ids, w_bits], dim=-1
            ).contiguous()
            peer_acts.append(act_f)
            peer_metas.append(meta_f)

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

        acts, _metas, toks = comm.wait_combine(
            mb_id=stage_idx,
            layer_id=layer_idx,
            return_tensors=True,
            meta_ints_per_token=0,
        )
        saved = self._attn_pending.pop((stage_idx, layer_idx), None)
        if saved is None:
            raise RuntimeError(
                f"no pending attention dispatch saved for stage={stage_idx}, layer={layer_idx}"
            )

        out = ref_tensor
        out.zero_()
        for f, act_f in enumerate(acts):
            if act_f is None or toks[f] == 0:
                continue
            idx = saved.peer_indices[f].to(out.device)
            out.index_add_(0, idx, act_f.to(dtype=out.dtype, device=out.device))
        return out

    # ==============================
    # FFN-side data path
    # ==============================
    def recv_attn_output(
        self,
        ubatch_idx: int = 0,
        **kwargs: Any,
    ) -> AFDA2FTransferPayload:
        comm = self._check_initialized()
        stage_idx = int(ubatch_idx)
        explicit_layer = int(kwargs["layer_idx"]) if "layer_idx" in kwargs else None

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

        # Concatenate all A peers' tokens and expand (token, local_expert) rows
        valid_acts: list[torch.Tensor] = []
        valid_ids: list[torch.Tensor] = []
        valid_weights: list[torch.Tensor] = []
        peer_tok_indices: list[torch.Tensor] = []

        for a in range(self.attn_size):
            cnt = int(toks[a])
            if cnt == 0 or acts[a] is None or metas[a] is None:
                peer_tok_indices.append(torch.empty((0,), dtype=torch.int32, device=self.device))
                continue
            act_a = acts[a].to(self.device)
            meta_a = metas[a].to(self.device)
            peer_tok_indices.append(meta_a[:, 0])
            e_ids = meta_a[:, 1 : 1 + self.top_k]
            w_bits = meta_a[:, 1 + self.top_k : 1 + 2 * self.top_k]
            w_f32 = w_bits.contiguous().view(torch.float32)
            valid_acts.append(act_a)
            valid_ids.append(e_ids)
            valid_weights.append(w_f32)

        num_unique = sum(toks)
        num_local_e = max(1, len(self._local_global_to_slot))

        if num_unique == 0:
            empty_x = torch.empty((0, self.hidden_size), dtype=torch.bfloat16, device=self.device)
            empty_map = torch.empty((0,), dtype=torch.int64, device=self.device)
            empty_w = torch.empty((0,), dtype=torch.float32, device=self.device)
            psum = torch.zeros((num_local_e,), dtype=torch.int32, device=self.device)
            state = XMeshTransferState(
                stage_idx=stage_idx,
                layer_idx=layer_idx,
                peer_token_counts=toks,
                peer_local_tok_indices=peer_tok_indices,
                row_token_map=empty_map,
                row_topk_weights=empty_w,
                recv_count_psum=psum,
                num_unique_tokens=0,
                expanded_x=empty_x,
            )
            md = AFDTransferMetadata.create_ffn_metadata(
                layer_idx=layer_idx, stage_idx=stage_idx, seq_lens=toks
            )
            return AFDA2FTransferPayload(
                hidden_states=empty_x,
                context=AFDTransferContext(metadata=md, states=state),
            )

        all_x = torch.cat(valid_acts, dim=0)        # [U, H]
        all_e = torch.cat(valid_ids, dim=0)         # [U, K]
        all_w = torch.cat(valid_weights, dim=0)     # [U, K]

        # Convert global expert ids to local slot indices [0..E_local-1], non-local -> -1
        local_slot_mat = torch.full_like(all_e, -1)
        for gid, slot_idx in self._local_global_to_slot.items():
            local_slot_mat = torch.where(all_e == gid, slot_idx, local_slot_mat)

        active_mask = local_slot_mat >= 0
        tok_coord, k_coord = torch.nonzero(active_mask, as_tuple=True)
        chosen_slots = local_slot_mat[tok_coord, k_coord]
        chosen_w = all_w[tok_coord, k_coord]

        # Sort rows by local_slot so experts are contiguous (required by run_nvfp4_experts)
        order = torch.argsort(chosen_slots, stable=True)
        sorted_slots = chosen_slots[order]
        row_tok_map = tok_coord[order]
        row_w = chosen_w[order]
        expanded_x = all_x[row_tok_map].contiguous()

        counts_per_e = torch.bincount(sorted_slots.to(torch.int64), minlength=num_local_e).to(
            torch.int32
        )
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
        md = AFDTransferMetadata.create_ffn_metadata(
            layer_idx=layer_idx,
            stage_idx=stage_idx,
            seq_lens=toks,
        )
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
        if not isinstance(state, XMeshTransferState):
            raise TypeError(f"expected XMeshTransferState, got {type(state).__name__}")

        if state.num_unique_tokens == 0 or payload.hidden_states.shape[0] == 0:
            return torch.zeros(
                (state.num_unique_tokens, self.hidden_size),
                dtype=torch.bfloat16,
                device=self.device,
            )

        rows_x = payload.hidden_states
        num_rows = int(rows_x.shape[0])
        out_rows = torch.zeros_like(rows_x)

        if HAS_NVFP4_EXPERTS and NvFp4ExpertWeights is not None and isinstance(weights, NvFp4ExpertWeights):
            num_local_e = weights.num_experts
            # nvfp4_experts.py maps unused tail rows to sentinel index num_local_experts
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
            # Portable BF16/FP16/FP32 reference MoE execution (grouped by recv_count_psum)
            w13 = weights.w13.to(torch.float32)
            w2 = weights.w2.to(torch.float32)
            inter = w2.shape[2]
            prev = 0
            psum_list = state.recv_count_psum.tolist()
            for e_idx, end in enumerate(psum_list):
                end_i = int(end)
                if end_i <= prev:
                    continue
                x_e = rows_x[prev:end_i].to(torch.float32)
                gate_up = x_e @ w13[e_idx].t()
                gate = gate_up[:, :inter]
                up = gate_up[:, inter:]
                act = torch.nn.functional.silu(gate) * up
                y_e = act @ w2[e_idx].t()
                y_e = y_e * state.row_topk_weights[prev:end_i].unsqueeze(-1)
                out_rows[prev:end_i] = y_e.to(out_rows.dtype)
                prev = end_i

        # Reduce expanded rows back to unique tokens [num_unique_tokens, H]
        reduced = torch.zeros(
            (state.num_unique_tokens, self.hidden_size),
            dtype=out_rows.dtype,
            device=out_rows.device,
        )
        reduced.index_add_(0, state.row_token_map, out_rows)
        return reduced

    def send_ffn_output(
        self,
        ffn_output: torch.Tensor,
        context: AFDTransferContext,
        **kwargs: Any,
    ) -> None:
        comm = self._check_initialized()
        state = context.states
        if not isinstance(state, XMeshTransferState):
            raise TypeError(f"expected XMeshTransferState, got {type(state).__name__}")

        layer_idx = int(context.metadata.layer_idx)
        per_peer: list[torch.Tensor | None] = []
        offset = 0
        for a in range(self.attn_size):
            cnt = int(state.peer_token_counts[a])
            if cnt == 0:
                per_peer.append(None)
            else:
                per_peer.append(ffn_output[offset : offset + cnt].to(torch.bfloat16).contiguous())
                offset += cnt

        comm.combine_async(
            mb_id=state.stage_idx,
            layer_id=layer_idx,
            peer_activations=per_peer,
            peer_metadata=None,
            sync_stream=True,
        )

    def synchronize_lanes(self) -> None:
        if self._comm is not None:
            self._comm.flush_sends(-1, 30000)

    def close(self) -> None:
        try:
            if self.control_plane is not None:
                self.control_plane.close()
        finally:
            if self._comm is not None:
                self._comm.close()
                self._comm = None
            self._initialized = False


__all__ = [
    "XMeshAFDConfig",
    "XMeshAFDControlPlane",
    "XMeshAFDConnector",
    "XMeshAFDExtraInfo",
    "XMeshTransferState",
]

XMeshAFDConfig = XMeshAFDExtraInfo
