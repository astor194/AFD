#!/usr/bin/env python3
"""
Python ctypes binding and 1/2/3-Microbatch M-to-N AFD communication API for libxmesh_ibverbs.so.

Supports:
  - Standard Linux libibverbs RDMA_WRITE_WITH_IMM (zero NCCL/RCCL/NVSHMEM dependency)
  - Auto-probed GPUDirect RDMA (CUDA nvidia-peermem & ROCm amdgpu GPU MR) with Pinned Host fallback
  - Multi-rail NIC aggregation (hash / stripe / auto across ib7s400p0..7)
  - BF16 activations (GLM-5.3 hidden_size=6144 = 12 KB/token) + int32 routing metadata
  - Asynchronous 1/2/3-Microbatch Ping-Pong pipeline:
      dispatch_async(mb_id, layer_id, ...) / wait_dispatch(mb_id)
      combine_async(mb_id, layer_id, ...)  / wait_combine(mb_id)
"""

import ctypes
import os
import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    HAS_TORCH = False

import numpy as np

from xmesh_coord import XMeshCoordClient, XMeshCoordinatorServer


# Constants matching xmesh_ibverbs.h
XMESH_MR_AUTO = 0
XMESH_MR_GPUDIRECT = 1
XMESH_MR_PINNED_HOST = 2

XMESH_OP_DISPATCH = 0
XMESH_OP_COMBINE = 1

XMESH_RAIL_HASH = 0
XMESH_RAIL_STRIPE = 1
XMESH_RAIL_AUTO = 2

XMESH_MAX_MB = 8
XMESH_MAX_LAYER_ID = 511
XMESH_MAX_TOKEN_CNT = (1 << 18) - 1
XMESH_DEV_NAME_LEN = 64

RAIL_MODE_MAP = {
    "hash": XMESH_RAIL_HASH,
    "stripe": XMESH_RAIL_STRIPE,
    "auto": XMESH_RAIL_AUTO,
}

MR_MODE_MAP = {
    "auto": XMESH_MR_AUTO,
    "gpudirect": XMESH_MR_GPUDIRECT,
    "pinned": XMESH_MR_PINNED_HOST,
}

MR_MODE_NAMES = {
    XMESH_MR_AUTO: "auto",
    XMESH_MR_GPUDIRECT: "gpudirect",
    XMESH_MR_PINNED_HOST: "pinned_host",
}


def pack_imm(
    op_type: int,
    is_striped: int,
    mb_id: int,
    layer_id: int,
    token_count: int,
) -> int:
    if op_type not in (0, 1):
        raise ValueError(f"op_type must be 0 or 1, got {op_type}")
    if is_striped not in (0, 1):
        raise ValueError(f"is_striped must be 0 or 1, got {is_striped}")
    if not (0 <= mb_id < XMESH_MAX_MB):
        raise ValueError(f"mb_id out of range [0, {XMESH_MAX_MB - 1}]: {mb_id}")
    if not (0 <= layer_id <= XMESH_MAX_LAYER_ID):
        raise ValueError(f"layer_id out of range [0, {XMESH_MAX_LAYER_ID}]: {layer_id}")
    if not (0 <= token_count <= XMESH_MAX_TOKEN_CNT):
        raise ValueError(f"token_count out of range [0, {XMESH_MAX_TOKEN_CNT}]: {token_count}")
    return (
        ((op_type & 0x1) << 31)
        | ((is_striped & 0x1) << 30)
        | ((mb_id & 0x7) << 27)
        | ((layer_id & 0x1FF) << 18)
        | (token_count & 0x3FFFF)
    )


def unpack_imm(imm: int) -> Tuple[int, int, int, int, int]:
    op_type = (imm >> 31) & 0x1
    is_striped = (imm >> 30) & 0x1
    mb_id = (imm >> 27) & 0x7
    layer_id = (imm >> 18) & 0x1FF
    token_count = imm & 0x3FFFF
    return op_type, is_striped, mb_id, layer_id, token_count


class XMeshRailEndpoint(ctypes.Structure):
    _fields_ = [
        ("dev_name", ctypes.c_char * XMESH_DEV_NAME_LEN),
        ("lid", ctypes.c_uint16),
        ("gid", ctypes.c_uint8 * 16),
        ("qpn", ctypes.c_uint32),
        ("psn", ctypes.c_uint32),
        ("recv_rkey", ctypes.c_uint32),
        ("recv_addr", ctypes.c_uint64),
        ("slot_bytes", ctypes.c_uint64),
        ("num_peers", ctypes.c_uint32),
        ("max_microbatches", ctypes.c_uint32),
        ("port_num", ctypes.c_uint8),
        ("link_layer", ctypes.c_uint8),
        ("active_mtu", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8 * 5),
    ]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dev_name": self.dev_name.decode("utf-8", errors="replace"),
            "lid": int(self.lid),
            "gid_hex": bytes(self.gid).hex(),
            "qpn": int(self.qpn),
            "psn": int(self.psn),
            "recv_rkey": int(self.recv_rkey),
            "recv_addr": int(self.recv_addr),
            "slot_bytes": int(self.slot_bytes),
            "num_peers": int(self.num_peers),
            "max_microbatches": int(self.max_microbatches),
            "port_num": int(self.port_num),
            "link_layer": int(self.link_layer),
            "active_mtu": int(self.active_mtu),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "XMeshRailEndpoint":
        ep = cls()
        ep.dev_name = str(d["dev_name"]).encode("utf-8")[: XMESH_DEV_NAME_LEN - 1]
        ep.lid = int(d["lid"])
        gid_bytes = bytes.fromhex(d["gid_hex"])
        if len(gid_bytes) != 16:
            raise ValueError(f"invalid gid_hex length: {len(gid_bytes)}")
        for i in range(16):
            ep.gid[i] = gid_bytes[i]
        ep.qpn = int(d["qpn"])
        ep.psn = int(d["psn"])
        ep.recv_rkey = int(d["recv_rkey"])
        ep.recv_addr = int(d["recv_addr"])
        ep.slot_bytes = int(d["slot_bytes"])
        ep.num_peers = int(d["num_peers"])
        ep.max_microbatches = int(d["max_microbatches"])
        ep.port_num = int(d["port_num"])
        ep.link_layer = int(d["link_layer"])
        ep.active_mtu = int(d["active_mtu"])
        for i in range(5):
            ep.reserved[i] = 0
        return ep


class XMeshCConfig(ctypes.Structure):
    _fields_ = [
        ("local_global_rank", ctypes.c_int32),
        ("num_peers", ctypes.c_int32),
        ("num_rails", ctypes.c_int32),
        ("max_microbatches", ctypes.c_int32),
        ("slot_bytes", ctypes.c_uint64),
        ("rail_mode", ctypes.c_int32),
        ("stripe_threshold", ctypes.c_uint64),
        ("port_num", ctypes.c_int32),
        ("gid_index", ctypes.c_int32),
        ("use_grh", ctypes.c_int32),
        ("cq_depth", ctypes.c_int32),
        ("sq_depth", ctypes.c_int32),
        ("rx_depth", ctypes.c_int32),
        ("dev_names_csv", ctypes.c_char_p),
    ]


class XMeshStats(ctypes.Structure):
    _fields_ = [
        ("dispatch_posts", ctypes.c_uint64),
        ("combine_posts", ctypes.c_uint64),
        ("dispatch_bytes", ctypes.c_uint64),
        ("combine_bytes", ctypes.c_uint64),
        ("cq_polls", ctypes.c_uint64),
        ("cq_completions_recv", ctypes.c_uint64),
        ("cq_completions_send", ctypes.c_uint64),
        ("rx_reposts", ctypes.c_uint64),
    ]


def _load_lib(lib_path: Optional[str] = None) -> ctypes.CDLL:
    if lib_path is None:
        here = os.path.dirname(os.path.abspath(__file__))
        lib_path = os.path.join(here, "libxmesh_ibverbs.so")
    lib = ctypes.CDLL(lib_path)

    lib.xmesh_list_devices.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int]
    lib.xmesh_list_devices.restype = ctypes.c_int

    lib.xmesh_create.argtypes = [ctypes.POINTER(XMeshCConfig), ctypes.POINTER(ctypes.c_void_p)]
    lib.xmesh_create.restype = ctypes.c_int

    lib.xmesh_probe_gpu_mr.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.xmesh_probe_gpu_mr.restype = ctypes.c_int

    lib.xmesh_register_buffers.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int32,
    ]
    lib.xmesh_register_buffers.restype = ctypes.c_int

    lib.xmesh_alloc_pinned_buffers.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.xmesh_alloc_pinned_buffers.restype = ctypes.c_int

    lib.xmesh_init_endpoints.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(XMeshRailEndpoint),
    ]
    lib.xmesh_init_endpoints.restype = ctypes.c_int

    lib.xmesh_connect_endpoints.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(XMeshRailEndpoint),
    ]
    lib.xmesh_connect_endpoints.restype = ctypes.c_int

    lib.xmesh_post_send_peer.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_uint64,
        ctypes.c_uint32,
    ]
    lib.xmesh_post_send_peer.restype = ctypes.c_int

    lib.xmesh_post_send_all.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.xmesh_post_send_all.restype = ctypes.c_int

    lib.xmesh_wait_op.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.xmesh_wait_op.restype = ctypes.c_int

    lib.xmesh_flush_sends.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
    lib.xmesh_flush_sends.restype = ctypes.c_int

    lib.xmesh_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(XMeshStats)]
    lib.xmesh_get_stats.restype = None

    lib.xmesh_last_error.argtypes = [ctypes.c_void_p]
    lib.xmesh_last_error.restype = ctypes.c_char_p

    lib.xmesh_get_mr_mode.argtypes = [ctypes.c_void_p]
    lib.xmesh_get_mr_mode.restype = ctypes.c_int32

    lib.xmesh_get_num_rails.argtypes = [ctypes.c_void_p]
    lib.xmesh_get_num_rails.restype = ctypes.c_int32

    lib.xmesh_destroy.argtypes = [ctypes.c_void_p]
    lib.xmesh_destroy.restype = None

    return lib


def list_ib_devices(active_only: bool = True, lib_path: Optional[str] = None) -> List[str]:
    lib = _load_lib(lib_path)
    buf = ctypes.create_string_buffer(4096)
    rc = lib.xmesh_list_devices(buf, 4096, 1 if active_only else 0)
    if rc <= 0:
        return []
    txt = buf.value.decode("utf-8")
    return [x for x in txt.split(",") if x]


class MockMeshBus:
    """In-process memory-bus backend ONLY for local unit testing without IB hardware."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._seq = 0
        # key: (dst_role, dst_rank, op_type, mb_id, layer_id, src_peer_idx) -> (bytes, token_count, imm, seq)
        self._mailboxes: Dict[Tuple[str, int, int, int, int, int], Tuple[bytes, int, int, int]] = {}

    def post(
        self,
        dst_role: str,
        dst_rank: int,
        op_type: int,
        mb_id: int,
        layer_id: int,
        src_peer_idx: int,
        payload: bytes,
        token_count: int,
        imm: int,
    ) -> None:
        with self._cond:
            self._seq += 1
            self._mailboxes[(dst_role, dst_rank, op_type, mb_id, layer_id, src_peer_idx)] = (
                bytes(payload),
                int(token_count),
                int(imm),
                self._seq,
            )
            self._cond.notify_all()

    def wait_all(
        self,
        dst_role: str,
        dst_rank: int,
        op_type: int,
        mb_id: int,
        layer_id: int,
        num_peers: int,
        timeout_ms: int,
    ) -> Tuple[List[Tuple[bytes, int, int]], int]:
        import time

        deadline = None if timeout_ms < 0 else (time.monotonic() + timeout_ms / 1000.0)
        with self._cond:
            while True:
                matched_layer: Optional[int] = None
                if layer_id >= 0:
                    ready = True
                    for p in range(num_peers):
                        if (dst_role, dst_rank, op_type, mb_id, layer_id, p) not in self._mailboxes:
                            ready = False
                            break
                    if ready:
                        matched_layer = layer_id
                else:
                    best_seq = None
                    for (dr, rk, op, mb, ly, p0), val in self._mailboxes.items():
                        if dr == dst_role and rk == dst_rank and op == op_type and mb == mb_id and p0 == 0:
                            if all((dst_role, dst_rank, op_type, mb_id, ly, p) in self._mailboxes for p in range(1, num_peers)):
                                seq = val[3]
                                if best_seq is None or seq < best_seq:
                                    best_seq = seq
                                    matched_layer = ly

                if matched_layer is not None:
                    res = []
                    for p in range(num_peers):
                        b, tok, imm, _ = self._mailboxes.pop(
                            (dst_role, dst_rank, op_type, mb_id, matched_layer, p)
                        )
                        res.append((b, tok, imm))
                    return res, matched_layer
                if timeout_ms == 0:
                    raise TimeoutError("MockMeshBus non-blocking poll not ready")
                rem = None if deadline is None else max(0.0, deadline - time.monotonic())
                if rem is not None and rem <= 0.0:
                    raise TimeoutError(
                        f"MockMeshBus timeout op={op_type} mb={mb_id} layer={layer_id} {dst_role}{dst_rank}"
                    )
                self._cond.wait(timeout=rem if rem is not None else 0.1)


RAIL_AFFINITY_MODES = ("auto", "pcie_1to1", "numa_local", "all")


def resolve_physical_gpu_id(
    device_str: str,
    role_rank: int,
    local_gpu_id: int = -1,
    env: Optional[Dict[str, str]] = None,
    gpus_per_node: int = 8,
) -> int:
    """Resolve physical GPU index (0..gpus_per_node-1) for PCIe/NUMA NIC affinity."""
    if local_gpu_id >= 0:
        return local_gpu_id % max(1, gpus_per_node)

    e = os.environ if env is None else env
    logical_idx = 0
    if ":" in device_str:
        try:
            logical_idx = int(device_str.split(":", 1)[1])
        except ValueError:
            logical_idx = 0

    for var in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        val = e.get(var, "").strip()
        if val:
            vis = []
            for tok in val.split(","):
                tok = tok.strip()
                if tok.isdigit():
                    vis.append(int(tok))
            if len(vis) == 1:
                return vis[0]
            if logical_idx > 0 and logical_idx < len(vis):
                return vis[logical_idx]
            if "LOCAL_RANK" in e and e["LOCAL_RANK"].strip().isdigit() and vis:
                return vis[int(e["LOCAL_RANK"].strip()) % len(vis)]
            if vis:
                return vis[role_rank % len(vis)]

    if logical_idx > 0:
        return logical_idx % max(1, gpus_per_node)
    if "LOCAL_RANK" in e and e["LOCAL_RANK"].strip().isdigit():
        return int(e["LOCAL_RANK"].strip()) % max(1, gpus_per_node)
    return role_rank % max(1, gpus_per_node)


def _read_int_file(path: str, default: int = -1) -> int:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return int(f.read().strip())
    except Exception:
        return default


def _pci_common_prefix_depth(path_a: str, path_b: str) -> int:
    parts_a = [p for p in path_a.split("/") if p.startswith("0000:") or p.startswith("pci")]
    parts_b = [p for p in path_b.split("/") if p.startswith("0000:") or p.startswith("pci")]
    depth = 0
    for pa, pb in zip(parts_a, parts_b):
        if pa == pb:
            depth += 1
        else:
            break
    return depth


def _detect_gpu_pci_bus_id(device_str: str, phys_gpu: int) -> Optional[str]:
    if HAS_TORCH and device_str.startswith("cuda") and torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(device_str)
            bus_id = getattr(props, "pci_bus_id", None)
            dom_id = getattr(props, "pci_domain_id", 0)
            dev_id = getattr(props, "pci_device_id", 0)
            if isinstance(bus_id, int) and bus_id > 0:
                return f"{dom_id:04x}:{bus_id:02x}:{dev_id:02x}.0"
        except Exception:
            pass
    return None


def resolve_pcie_affinity_devices(
    cfg: "XMeshConfig",
    avail_ib_devs: Sequence[str],
    sysfs_ib_dir: str = "/sys/class/infiniband",
    sysfs_pci_dir: str = "/sys/bus/pci/devices",
    gpu_pci_bus_id: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
) -> Tuple[List[str], str, int]:
    """
    Resolve active IB HCA list according to rail_affinity policy:
      - explicit cfg.devices (!= 'auto'): keep as-is
      - 'all': all active ib7s400p* (8 rails, for 1A<->1F single-GPU striping)
      - 'pcie_1to1': bind single PCIe-switch / NUMA-affined NIC per GPU (eliminates cross-NUMA P2P DMA)
      - 'numa_local': bind all NICs sharing the GPU's NUMA node
      - 'auto': 'pcie_1to1' when num_a > 1 or num_f > 1, else 'all'
    Returns (resolved_devices, effective_affinity_mode, phys_gpu_id).
    """
    phys_gpu = resolve_physical_gpu_id(cfg.device, cfg.role_rank, cfg.local_gpu_id, env=env)
    eff = cfg.rail_affinity
    if eff == "auto":
        eff = "pcie_1to1" if (cfg.num_a > 1 or cfg.num_f > 1) else "all"

    explicit_devs: List[str] = []
    if isinstance(cfg.devices, str):
        if cfg.devices.strip().lower() != "auto":
            explicit_devs = [x.strip() for x in cfg.devices.split(",") if x.strip()]
    else:
        raw_devs = [str(x).strip() for x in cfg.devices if str(x).strip()]
        if raw_devs and raw_devs != ["auto"]:
            explicit_devs = raw_devs

    if explicit_devs:
        if len(explicit_devs) == 1:
            return explicit_devs, "explicit", phys_gpu
        if eff == "all":
            return explicit_devs, "all", phys_gpu
        # Multi-NIC candidate pool under pcie_1to1 / numa_local: intersect with active devices and filter!
        if avail_ib_devs:
            avail_set = set(avail_ib_devs)
            cands = [d for d in explicit_devs if d in avail_set]
            if not cands:
                cands = list(explicit_devs)
        else:
            cands = list(explicit_devs)
    else:
        pref = sorted([d for d in avail_ib_devs if d.startswith("ib7s400")])
        cands = pref if pref else sorted(avail_ib_devs)

    if not cands:
        return [], cfg.rail_affinity, phys_gpu

    if eff == "all":
        return cands, "all", phys_gpu

    # Inspect sysfs PCIe / NUMA topology if available
    gpu_bus = gpu_pci_bus_id or _detect_gpu_pci_bus_id(cfg.device, phys_gpu)
    gpu_pci_path = os.path.realpath(os.path.join(sysfs_pci_dir, gpu_bus)) if (gpu_bus and os.path.exists(os.path.join(sysfs_pci_dir, gpu_bus))) else ""
    gpu_numa = _read_int_file(os.path.join(sysfs_pci_dir, gpu_bus, "numa_node")) if gpu_bus else -1
    if gpu_numa < 0:
        # Fallback NUMA heuristic on dual-socket 8-GPU servers (GPU 0..3 -> NUMA 0, GPU 4..7 -> NUMA 1)
        gpu_numa = 0 if phys_gpu < 4 else 1

    scored: List[Tuple[int, int, str]] = []
    has_any_sysfs_numa = False
    for d in cands:
        dev_sys = os.path.join(sysfs_ib_dir, d, "device")
        ib_numa = _read_int_file(os.path.join(dev_sys, "numa_node"))
        if ib_numa >= 0:
            has_any_sysfs_numa = True
        ib_real = os.path.realpath(dev_sys) if os.path.exists(dev_sys) else ""
        numa_score = 1 if (ib_numa >= 0 and ib_numa == gpu_numa) else 0
        pcie_depth = _pci_common_prefix_depth(gpu_pci_path, ib_real) if (gpu_pci_path and ib_real) else 0
        scored.append((numa_score, pcie_depth, d))

    if has_any_sysfs_numa:
        best_key = max((s[0], s[1]) for s in scored)
        best_group = [d for ns, pd, d in scored if (ns, pd) == best_key]
    else:
        best_group = list(cands)

    if eff == "numa_local":
        return best_group, "numa_local", phys_gpu

    # eff == "pcie_1to1": pick deterministic 1:1 NIC within the best PCIe/NUMA-local group
    preferred_name = f"ib7s400p{phys_gpu}"
    if preferred_name in best_group:
        return [preferred_name], "pcie_1to1", phys_gpu
    # Spread evenly across best_group using local index within NUMA group
    local_slot = phys_gpu if len(best_group) == len(cands) else (phys_gpu % len(best_group))
    return [best_group[local_slot % len(best_group)]], "pcie_1to1", phys_gpu


@dataclass
class XMeshConfig:
    role: str                          # "A" or "F"
    role_rank: int                     # 0..num_a-1 or 0..num_f-1
    num_a: int                         # M
    num_f: int                         # N
    coord_host: str = "127.0.0.1"
    coord_port: int = 29555
    hidden_size: int = 6144            # GLM-5.3 BF16 hidden_size (12 KB/token)
    meta_ints_per_token: int = 0       # int32 elements per token (e.g. top_k + tok_id)
    max_tokens_per_peer: int = 1024    # max tokens per (mb, peer) slot
    max_microbatches: int = 3          # 1 / 2 / 3 Ping-Pong stages
    slot_bytes: int = 0                # 0 = auto from max_tokens_per_peer
    devices: Union[str, Sequence[str]] = "auto"
    rail_affinity: str = "pcie_1to1"   # "pcie_1to1" | "numa_local" | "all" | "auto"
    local_gpu_id: int = -1             # explicit physical GPU id (0..7), -1 = auto
    num_rails: int = 0                 # 0 = auto from resolved devices
    rail_mode: str = "auto"            # "hash" | "stripe" | "auto"
    stripe_threshold: int = 65536      # 64 KB
    mr_mode: str = "auto"              # "auto" | "gpudirect" | "pinned"
    device: str = "cuda:0"             # torch device ("cuda:0" or "cpu")
    use_grh: bool = False              # False for InfiniBand LID routing, True for RoCE/GRH
    gid_index: int = 0
    cq_depth: int = 4096
    sq_depth: int = 512
    rx_depth: int = 512
    backend: str = "ibverbs"           # "ibverbs" (real) | "mock" (unit tests only)
    lib_path: Optional[str] = None
    start_embedded_coord: bool = False # True if this rank hosts TCP coordinator

    @property
    def num_peers(self) -> int:
        return self.num_f if self.role == "A" else self.num_a

    @property
    def peer_role(self) -> str:
        return "F" if self.role == "A" else "A"

    @property
    def global_rank(self) -> int:
        return self.role_rank if self.role == "A" else (self.num_a + self.role_rank)

    def resolved_slot_bytes(self) -> int:
        if self.slot_bytes > 0:
            return ((self.slot_bytes + 4095) // 4096) * 4096
        act_bytes = ((self.max_tokens_per_peer * self.hidden_size * 2 + 63) // 64) * 64
        meta_bytes = ((self.max_tokens_per_peer * self.meta_ints_per_token * 4 + 63) // 64) * 64
        raw = max(4096, act_bytes + meta_bytes)
        return ((raw + 4095) // 4096) * 4096


def _align64(n: int) -> int:
    return (n + 63) & ~63


def build_m_to_n_dispatch_plan(
    topk_ids: Any,
    num_f_ranks: int,
    num_experts: int,
) -> Dict[str, Any]:
    """
    Partition local tokens [B_local, K] across N F-ranks (EP shards).
    A token is sent once to each unique F-rank hosting >=1 of its selected experts.
    Works with torch.Tensor (GPU/CPU) or numpy.ndarray (CPU fallback).
    """
    if num_experts % num_f_ranks != 0:
        raise ValueError(f"num_experts ({num_experts}) must divide evenly by num_f_ranks ({num_f_ranks})")

    experts_per_f = num_experts // num_f_ranks
    if HAS_TORCH and isinstance(topk_ids, torch.Tensor):
        device = topk_ids.device
        B, K = topk_ids.shape
        target_f = torch.div(topk_ids, experts_per_f, rounding_mode="floor")
        peer_indices: List[Any] = []
        peer_counts: List[int] = []
        peer_metas: List[Any] = []
        for f in range(num_f_ranks):
            hit_mask = (target_f == f).any(dim=1)
            tok_idx = torch.nonzero(hit_mask, as_tuple=False).squeeze(-1)
            peer_indices.append(tok_idx)
            cnt = int(tok_idx.numel())
            peer_counts.append(cnt)
            if cnt == 0:
                peer_metas.append(torch.empty((0, K + 1), dtype=torch.int32, device=device))
            else:
                sel_experts = topk_ids[tok_idx].to(torch.int32)
                local_mask = (torch.div(sel_experts, experts_per_f, rounding_mode="floor") == f)
                masked_experts = torch.where(local_mask, sel_experts, torch.full_like(sel_experts, -1))
                meta = torch.cat([tok_idx.to(torch.int32).unsqueeze(-1), masked_experts], dim=-1).contiguous()
                peer_metas.append(meta)
    else:
        arr = np.asarray(topk_ids, dtype=np.int32)
        B, K = arr.shape
        target_f = arr // experts_per_f
        peer_indices = []
        peer_counts = []
        peer_metas = []
        for f in range(num_f_ranks):
            hit_mask = np.any(target_f == f, axis=1)
            tok_idx = np.nonzero(hit_mask)[0].astype(np.int32)
            peer_indices.append(tok_idx)
            cnt = int(tok_idx.shape[0])
            peer_counts.append(cnt)
            if cnt == 0:
                peer_metas.append(np.empty((0, K + 1), dtype=np.int32))
            else:
                sel_experts = arr[tok_idx]
                local_mask = (sel_experts // experts_per_f) == f
                masked_experts = np.where(local_mask, sel_experts, -1).astype(np.int32)
                meta = np.concatenate([tok_idx[:, None], masked_experts], axis=-1)
                peer_metas.append(np.ascontiguousarray(meta))

    return {
        "peer_indices": peer_indices,
        "peer_counts": peer_counts,
        "peer_metas": peer_metas,
        "num_tokens_in": B,
        "meta_ints_per_token": K + 1,
    }


class XMeshCommunicator:
    """
    Cross-vendor M-to-N RDMA communicator supporting 1/2/3-Microbatch Ping-Pong pipelining.
    """

    def __init__(
        self,
        cfg: XMeshConfig,
        mock_bus: Optional[MockMeshBus] = None,
    ) -> None:
        if cfg.role not in ("A", "F"):
            raise ValueError(f"role must be 'A' or 'F', got {cfg.role}")
        if not (1 <= cfg.max_microbatches <= XMESH_MAX_MB):
            raise ValueError(f"max_microbatches must be in [1, {XMESH_MAX_MB}]")
        if cfg.rail_mode not in RAIL_MODE_MAP:
            raise ValueError(f"invalid rail_mode: {cfg.rail_mode}")
        if cfg.mr_mode not in MR_MODE_MAP:
            raise ValueError(f"invalid mr_mode: {cfg.mr_mode}")
        if cfg.rail_affinity not in RAIL_AFFINITY_MODES:
            raise ValueError(f"invalid rail_affinity: {cfg.rail_affinity}")

        self.cfg = cfg
        self.slot_bytes = cfg.resolved_slot_bytes()
        self.num_peers = cfg.num_peers
        self.backend = cfg.backend
        self._closed = False
        self.resolved_devices: List[str] = []
        self.rail_affinity_resolved: str = cfg.rail_affinity
        self.phys_gpu_id: int = resolve_physical_gpu_id(cfg.device, cfg.role_rank, cfg.local_gpu_id)

        # Pipeline state machine trackers per mb_id:
        #   role=="A": dispatch_async(mb, L) sets _active_roundtrip[mb]=L; wait_combine(mb) clears it.
        #   role=="F": wait_dispatch(mb, L/None) sets _active_roundtrip[mb]=matched_L; combine_async(mb, L) clears it.
        self._active_roundtrip: Dict[int, Optional[int]] = {mb: None for mb in range(cfg.max_microbatches)}
        self.last_matched_layer: Dict[int, Optional[int]] = {mb: None for mb in range(cfg.max_microbatches)}

        self._coord_server: Optional[XMeshCoordinatorServer] = None
        self._coord_client: Optional[XMeshCoordClient] = None
        self._lib: Optional[ctypes.CDLL] = None
        self._ctx = ctypes.c_void_p(0)
        self._mr_mode_resolved: int = XMESH_MR_PINNED_HOST

        # Ring buffer storage (either GPU torch tensors or pinned host pointers wrapped as CPU tensors)
        self._send_gpu_buf: Optional["torch.Tensor"] = None
        self._recv_gpu_buf: Optional["torch.Tensor"] = None
        self._send_host_buf: Optional["torch.Tensor"] = None
        self._recv_host_buf: Optional["torch.Tensor"] = None
        self._send_host_np: Optional[np.ndarray] = None
        self._recv_host_np: Optional[np.ndarray] = None

        # Mock state
        self._mock_bus = mock_bus
        self._mock_stats = {
            "dispatch_posts": 0,
            "combine_posts": 0,
            "dispatch_bytes": 0,
            "combine_bytes": 0,
        }

        if self.backend == "mock":
            if self._mock_bus is None:
                raise ValueError("mock_bus required when backend='mock'")
            self._mr_mode_resolved = XMESH_MR_PINNED_HOST
            return

        if self.backend != "ibverbs":
            raise ValueError(f"unknown backend: {self.backend}")

        self._init_ibverbs()

    def _init_ibverbs(self) -> None:
        cfg = self.cfg
        self._lib = _load_lib(cfg.lib_path)

        if cfg.start_embedded_coord:
            self._coord_server = XMeshCoordinatorServer(
                host="0.0.0.0",
                port=cfg.coord_port,
                num_a=cfg.num_a,
                num_f=cfg.num_f,
            )
            bound_port = self._coord_server.start(daemon=True)
            if cfg.coord_port == 0:
                cfg.coord_port = bound_port

        avail_devs = list_ib_devices(active_only=True, lib_path=cfg.lib_path)
        resolved_devs, aff_mode, phys_gpu = resolve_pcie_affinity_devices(cfg, avail_devs)
        self.resolved_devices = resolved_devs
        self.rail_affinity_resolved = aff_mode
        self.phys_gpu_id = phys_gpu
        dev_csv = ",".join(resolved_devs) if resolved_devs else "auto"

        c_cfg = XMeshCConfig()
        c_cfg.local_global_rank = cfg.global_rank
        c_cfg.num_peers = self.num_peers
        c_cfg.num_rails = cfg.num_rails
        c_cfg.max_microbatches = cfg.max_microbatches
        c_cfg.slot_bytes = self.slot_bytes
        c_cfg.rail_mode = RAIL_MODE_MAP[cfg.rail_mode]
        c_cfg.stripe_threshold = cfg.stripe_threshold
        c_cfg.port_num = 1
        c_cfg.gid_index = cfg.gid_index
        c_cfg.use_grh = 1 if cfg.use_grh else 0
        c_cfg.cq_depth = cfg.cq_depth
        c_cfg.sq_depth = cfg.sq_depth
        c_cfg.rx_depth = cfg.rx_depth
        c_cfg.dev_names_csv = dev_csv.encode("utf-8")

        ctx_ptr = ctypes.c_void_p(0)
        rc = self._lib.xmesh_create(ctypes.byref(c_cfg), ctypes.byref(ctx_ptr))
        if rc != 0 or not ctx_ptr.value:
            raise RuntimeError(f"xmesh_create failed with rc={rc}")
        self._ctx = ctx_ptr

        # Query exact rail count resolved by C++ engine
        self._num_rails = int(self._lib.xmesh_get_num_rails(self._ctx))
        if self._num_rails <= 0:
            raise RuntimeError(f"invalid resolved num_rails={self._num_rails}")

        # Decide GPU-Direct vs Pinned Host
        use_gpu = (
            HAS_TORCH
            and cfg.device.startswith("cuda")
            and torch.cuda.is_available()
        )
        want_gpu_mr = use_gpu and (cfg.mr_mode in ("auto", "gpudirect"))

        send_bytes = cfg.max_microbatches * self.num_peers * self.slot_bytes
        recv_bytes = 2 * send_bytes

        if want_gpu_mr:
            probe_tensor = torch.empty(65536, dtype=torch.uint8, device=cfg.device)
            torch.cuda.synchronize(cfg.device)
            probe_rc = self._lib.xmesh_probe_gpu_mr(
                self._ctx, ctypes.c_void_p(probe_tensor.data_ptr()), 65536
            )
            del probe_tensor
            if probe_rc == 1:
                self._send_gpu_buf = torch.zeros(send_bytes, dtype=torch.uint8, device=cfg.device)
                self._recv_gpu_buf = torch.zeros(recv_bytes, dtype=torch.uint8, device=cfg.device)
                torch.cuda.synchronize(cfg.device)
                rc = self._lib.xmesh_register_buffers(
                    self._ctx,
                    ctypes.c_void_p(self._send_gpu_buf.data_ptr()),
                    send_bytes,
                    ctypes.c_void_p(self._recv_gpu_buf.data_ptr()),
                    recv_bytes,
                    XMESH_MR_GPUDIRECT,
                )
                if rc == 0:
                    self._mr_mode_resolved = XMESH_MR_GPUDIRECT
                elif cfg.mr_mode == "gpudirect":
                    err = self._lib.xmesh_last_error(self._ctx).decode("utf-8", errors="replace")
                    raise RuntimeError(f"GPUDirect forced but register_buffers failed: {err}")
                else:
                    self._send_gpu_buf = None
                    self._recv_gpu_buf = None
                    want_gpu_mr = False
            elif cfg.mr_mode == "gpudirect":
                err = self._lib.xmesh_last_error(self._ctx).decode("utf-8", errors="replace")
                raise RuntimeError(f"GPUDirect forced but probe failed: {err}")
            else:
                want_gpu_mr = False

        if self._mr_mode_resolved != XMESH_MR_GPUDIRECT:
            s_ptr = ctypes.c_void_p(0)
            s_len = ctypes.c_uint64(0)
            r_ptr = ctypes.c_void_p(0)
            r_len = ctypes.c_uint64(0)
            rc = self._lib.xmesh_alloc_pinned_buffers(
                self._ctx,
                ctypes.byref(s_ptr),
                ctypes.byref(s_len),
                ctypes.byref(r_ptr),
                ctypes.byref(r_len),
            )
            if rc != 0:
                err = self._lib.xmesh_last_error(self._ctx).decode("utf-8", errors="replace")
                raise RuntimeError(f"xmesh_alloc_pinned_buffers failed rc={rc}: {err}")
            self._mr_mode_resolved = XMESH_MR_PINNED_HOST

            s_arr = (ctypes.c_uint8 * s_len.value).from_address(s_ptr.value)
            r_arr = (ctypes.c_uint8 * r_len.value).from_address(r_ptr.value)
            self._send_host_np = np.ctypeslib.as_array(s_arr)
            self._recv_host_np = np.ctypeslib.as_array(r_arr)
            if HAS_TORCH:
                self._send_host_buf = torch.from_numpy(self._send_host_np)
                self._recv_host_buf = torch.from_numpy(self._recv_host_np)

        # Init QPs (RESET -> INIT)
        peer_global_ranks = (ctypes.c_int32 * self.num_peers)()
        my_idx_on_peers = (ctypes.c_int32 * self.num_peers)()
        for p in range(self.num_peers):
            peer_global_ranks[p] = (cfg.num_a + p) if cfg.role == "A" else p
            my_idx_on_peers[p] = cfg.role_rank

        total_eps = self.num_peers * self._num_rails
        local_eps = (XMeshRailEndpoint * total_eps)()
        rc = self._lib.xmesh_init_endpoints(
            self._ctx, peer_global_ranks, my_idx_on_peers, local_eps
        )
        if rc != 0:
            err = self._lib.xmesh_last_error(self._ctx).decode("utf-8", errors="replace")
            raise RuntimeError(f"xmesh_init_endpoints failed rc={rc}: {err}")

        # TCP Control-Plane Handshake
        self._coord_client = XMeshCoordClient(
            host=cfg.coord_host,
            port=cfg.coord_port,
            role=cfg.role,
            role_rank=cfg.role_rank,
        )
        resp = self._coord_client.register_and_exchange(
            num_a=cfg.num_a,
            num_f=cfg.num_f,
            num_rails=self._num_rails,
            mr_mode=self._mr_mode_resolved,
            local_endpoints=[local_eps[i].to_dict() for i in range(total_eps)],
        )

        remote_dicts = resp["remote_endpoints"]
        if len(remote_dicts) != total_eps:
            raise RuntimeError(f"expected {total_eps} remote endpoints, got {len(remote_dicts)}")
        remote_eps = (XMeshRailEndpoint * total_eps)()
        for i, d in enumerate(remote_dicts):
            remote_eps[i] = XMeshRailEndpoint.from_dict(d)

        # Connect QPs (INIT -> RTR -> pre-post RX -> RTS)
        rc = self._lib.xmesh_connect_endpoints(self._ctx, remote_eps)
        if rc != 0:
            err = self._lib.xmesh_last_error(self._ctx).decode("utf-8", errors="replace")
            raise RuntimeError(f"xmesh_connect_endpoints failed rc={rc}: {err}")

        # Global TCP barrier so all QPs are RTS + RX-armed before first RDMA write
        self._coord_client.barrier("rts_ready")

    @property
    def mr_mode_name(self) -> str:
        return MR_MODE_NAMES.get(self._mr_mode_resolved, "unknown")

    @property
    def is_gpudirect(self) -> bool:
        return self._mr_mode_resolved == XMESH_MR_GPUDIRECT

    def barrier(self, tag: str = "sync") -> None:
        if self.backend == "ibverbs" and self._coord_client is not None:
            self._coord_client.barrier(tag)

    def _send_slot_offset(self, mb_id: int, peer_idx: int) -> int:
        return (mb_id * self.num_peers + peer_idx) * self.slot_bytes

    def _recv_slot_offset(self, op_type: int, mb_id: int, peer_idx: int) -> int:
        return ((op_type * self.cfg.max_microbatches + mb_id) * self.num_peers + peer_idx) * self.slot_bytes

    def get_send_slot_tensor(self, mb_id: int, peer_idx: int, nbytes: Optional[int] = None) -> "torch.Tensor":
        """Direct zero-copy view into pre-registered Send Ring Buffer slot (mb_id, peer_idx)."""
        if not HAS_TORCH:
            raise RuntimeError("PyTorch required")
        base = self._send_slot_offset(mb_id, peer_idx)
        length = self.slot_bytes if nbytes is None else nbytes
        if self._send_gpu_buf is not None:
            return self._send_gpu_buf[base : base + length]
        assert self._send_host_buf is not None
        return self._send_host_buf[base : base + length]

    def get_recv_slot_tensor(
        self, op_type: int, mb_id: int, peer_idx: int, nbytes: Optional[int] = None
    ) -> "torch.Tensor":
        """Direct zero-copy view into pre-registered Recv Ring Buffer slot (op_type, mb_id, peer_idx)."""
        if not HAS_TORCH:
            raise RuntimeError("PyTorch required")
        base = self._recv_slot_offset(op_type, mb_id, peer_idx)
        length = self.slot_bytes if nbytes is None else nbytes
        if self._recv_gpu_buf is not None:
            return self._recv_gpu_buf[base : base + length]
        assert self._recv_host_buf is not None
        return self._recv_host_buf[base : base + length]

    def _pack_peer_payload(
        self,
        mb_id: int,
        peer_idx: int,
        activations: Optional[Any],
        metadata: Optional[Any],
        token_count: int,
    ) -> int:
        """
        Copy activations (BF16) and optional metadata (int32) into send slot (mb_id, peer_idx).
        Returns total payload bytes.
        """
        if token_count == 0:
            return 0
        act_bytes = token_count * self.cfg.hidden_size * 2
        meta_bytes = 0
        if metadata is not None:
            meta_numel = metadata.numel() if (HAS_TORCH and isinstance(metadata, torch.Tensor)) else int(np.asarray(metadata).size)
            if meta_numel > 0:
                if HAS_TORCH and isinstance(metadata, torch.Tensor) and metadata.dtype != torch.int32:
                    metadata = metadata.to(torch.int32)
                meta_bytes = meta_numel * 4

        act_aligned = _align64(act_bytes)
        total_bytes = act_aligned + meta_bytes
        if total_bytes > self.slot_bytes:
            raise ValueError(
                f"payload ({total_bytes} B) exceeds slot_bytes ({self.slot_bytes} B); "
                f"increase max_tokens_per_peer or slot_bytes"
            )

        if self.backend == "mock":
            return total_bytes

        slot = self.get_send_slot_tensor(mb_id, peer_idx, total_bytes)
        nb = self.is_gpudirect  # D2D into GPU slot is batched and synced once after loop
        if activations is not None and act_bytes > 0:
            act_flat = activations.contiguous().view(torch.uint8).view(-1)
            if act_flat.numel() != act_bytes:
                raise ValueError(
                    f"activations byte mismatch: got {act_flat.numel()} expected {act_bytes}"
                )
            slot[:act_bytes].copy_(act_flat, non_blocking=nb)
        if metadata is not None and meta_bytes > 0:
            meta_flat = metadata.contiguous().view(torch.uint8).view(-1)
            slot[act_aligned : act_aligned + meta_bytes].copy_(meta_flat, non_blocking=nb)
        return total_bytes

    def _post_op_async(
        self,
        op_type: int,
        mb_id: int,
        layer_id: int,
        peer_activations: Sequence[Optional["torch.Tensor"]],
        peer_metadata: Optional[Sequence[Optional["torch.Tensor"]]] = None,
        peer_token_counts: Optional[Sequence[int]] = None,
        prepacked_bytes: Optional[Sequence[int]] = None,
        sync_stream: bool = True,
    ) -> None:
        if self._closed:
            raise RuntimeError("communicator is closed")
        if not (0 <= mb_id < self.cfg.max_microbatches):
            raise ValueError(f"invalid mb_id={mb_id}")
        if not (0 <= layer_id <= XMESH_MAX_LAYER_ID):
            raise ValueError(f"invalid layer_id={layer_id}")

        if self.cfg.role == "A" and op_type == XMESH_OP_DISPATCH:
            if self._active_roundtrip[mb_id] is not None:
                raise RuntimeError(
                    f"dispatch_async(mb={mb_id}, layer={layer_id}) called before prior "
                    f"layer={self._active_roundtrip[mb_id]} completed wait_combine"
                )
        if len(peer_activations) != self.num_peers:
            raise ValueError(
                f"expected {self.num_peers} peer entries, got {len(peer_activations)}"
            )

        nbytes_arr = [0] * self.num_peers
        tok_arr = [0] * self.num_peers

        for p in range(self.num_peers):
            act_p = peer_activations[p]
            meta_p = peer_metadata[p] if peer_metadata is not None else None
            if peer_token_counts is not None:
                tok_cnt = int(peer_token_counts[p])
            elif act_p is not None:
                tok_cnt = int(act_p.shape[0])
            else:
                tok_cnt = 0
            tok_arr[p] = tok_cnt

            if prepacked_bytes is not None:
                nbytes_arr[p] = int(prepacked_bytes[p])
            else:
                nbytes_arr[p] = self._pack_peer_payload(mb_id, p, act_p, meta_p, tok_cnt)

        # Synchronize GPU stream AFTER packing into send ring buffer so NIC DMA never races D2D copy
        if sync_stream and HAS_TORCH and self.cfg.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.current_stream(self.cfg.device).synchronize()

        if self.backend == "mock":
            assert self._mock_bus is not None
            for p in range(self.num_peers):
                act_p = peer_activations[p]
                meta_p = peer_metadata[p] if peer_metadata is not None else None
                buf = bytearray(nbytes_arr[p])
                if tok_arr[p] > 0:
                    act_bytes = tok_arr[p] * self.cfg.hidden_size * 2
                    if act_p is not None:
                        if HAS_TORCH and isinstance(act_p, torch.Tensor):
                            raw_a = act_p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
                        else:
                            raw_a = np.ascontiguousarray(act_p).view(np.uint8).tobytes()
                        buf[:act_bytes] = raw_a[:act_bytes]
                    if meta_p is not None:
                        if HAS_TORCH and isinstance(meta_p, torch.Tensor):
                            if meta_p.numel() > 0:
                                raw_m = meta_p.detach().cpu().to(torch.int32).contiguous().view(torch.uint8).numpy().tobytes()
                            else:
                                raw_m = b""
                        else:
                            arr_m = np.ascontiguousarray(meta_p, dtype=np.int32)
                            raw_m = arr_m.view(np.uint8).tobytes() if arr_m.size > 0 else b""
                        if raw_m:
                            act_aligned = _align64(act_bytes)
                            buf[act_aligned : act_aligned + len(raw_m)] = raw_m
                imm = pack_imm(op_type, 0, mb_id, layer_id, tok_arr[p])
                dst_role = self.cfg.peer_role
                self._mock_bus.post(
                    dst_role=dst_role,
                    dst_rank=p,
                    op_type=op_type,
                    mb_id=mb_id,
                    layer_id=layer_id,
                    src_peer_idx=self.cfg.role_rank,
                    payload=bytes(buf),
                    token_count=tok_arr[p],
                    imm=imm,
                )
                if op_type == XMESH_OP_DISPATCH:
                    self._mock_stats["dispatch_posts"] += 1
                    self._mock_stats["dispatch_bytes"] += nbytes_arr[p]
                else:
                    self._mock_stats["combine_posts"] += 1
                    self._mock_stats["combine_bytes"] += nbytes_arr[p]
            if self.cfg.role == "A" and op_type == XMESH_OP_DISPATCH:
                self._active_roundtrip[mb_id] = layer_id
            elif self.cfg.role == "F" and op_type == XMESH_OP_COMBINE:
                self._active_roundtrip[mb_id] = None
            return

        # Real libibverbs path
        assert self._lib is not None
        c_nbytes = (ctypes.c_uint64 * self.num_peers)(*nbytes_arr)
        c_toks = (ctypes.c_uint32 * self.num_peers)(*tok_arr)
        rc = self._lib.xmesh_post_send_all(
            self._ctx, op_type, mb_id, layer_id, c_nbytes, c_toks
        )
        if rc != 0:
            err = self._lib.xmesh_last_error(self._ctx).decode("utf-8", errors="replace")
            raise RuntimeError(f"xmesh_post_send_all failed rc={rc}: {err}")
        if self.cfg.role == "A" and op_type == XMESH_OP_DISPATCH:
            self._active_roundtrip[mb_id] = layer_id
        elif self.cfg.role == "F" and op_type == XMESH_OP_COMBINE:
            self._active_roundtrip[mb_id] = None

    def _wait_op(
        self,
        op_type: int,
        mb_id: int,
        layer_id: Optional[int],
        timeout_ms: int,
        return_tensors: bool,
        meta_ints_per_token: Optional[int],
    ) -> Tuple[List[Optional["torch.Tensor"]], List[Optional["torch.Tensor"]], List[int]]:
        if self._closed:
            raise RuntimeError("communicator is closed")
        if layer_id is None:
            if op_type == XMESH_OP_COMBINE and self.cfg.role == "A":
                layer_id = self._active_roundtrip[mb_id]
                if layer_id is None:
                    raise RuntimeError(f"wait_combine called on idle mb_id={mb_id} without explicit layer_id")
            elif op_type == XMESH_OP_DISPATCH and self.cfg.role == "F":
                layer_id = -1  # Wildcard match across any layer (e.g. GLM-5.3 layers 3..77 & multi-step)
            else:
                raise RuntimeError(f"wait called on mb_id={mb_id} without explicit layer_id")

        m_ints = self.cfg.meta_ints_per_token if meta_ints_per_token is None else meta_ints_per_token
        H = self.cfg.hidden_size

        if self.backend == "mock":
            assert self._mock_bus is not None
            entries, matched_layer = self._mock_bus.wait_all(
                dst_role=self.cfg.role,
                dst_rank=self.cfg.role_rank,
                op_type=op_type,
                mb_id=mb_id,
                layer_id=layer_id,
                num_peers=self.num_peers,
                timeout_ms=timeout_ms,
            )
            self.last_matched_layer[mb_id] = matched_layer
            if self.cfg.role == "A" and op_type == XMESH_OP_COMBINE:
                self._active_roundtrip[mb_id] = None
            elif self.cfg.role == "F" and op_type == XMESH_OP_DISPATCH:
                self._active_roundtrip[mb_id] = matched_layer
            acts_out: List[Optional[Any]] = []
            metas_out: List[Optional[Any]] = []
            toks_out: List[int] = []
            target_dev = self.cfg.device if (HAS_TORCH and self.cfg.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
            for payload, tok_cnt, _imm in entries:
                toks_out.append(tok_cnt)
                if not return_tensors:
                    acts_out.append(None)
                    metas_out.append(None)
                    continue
                if tok_cnt == 0:
                    if HAS_TORCH:
                        acts_out.append(torch.empty((0, H), dtype=torch.bfloat16, device=target_dev))
                        metas_out.append(
                            torch.empty((0, m_ints), dtype=torch.int32, device=target_dev)
                            if m_ints > 0
                            else None
                        )
                    else:
                        acts_out.append(np.empty((0, H), dtype=np.uint16))
                        metas_out.append(np.empty((0, m_ints), dtype=np.int32) if m_ints > 0 else None)
                else:
                    act_bytes = tok_cnt * H * 2
                    arr_a = np.frombuffer(payload[:act_bytes], dtype=np.uint8).copy()
                    if HAS_TORCH:
                        t_a = torch.from_numpy(arr_a).view(torch.bfloat16).view(tok_cnt, H).to(target_dev)
                        acts_out.append(t_a)
                    else:
                        acts_out.append(arr_a.view(np.uint16).reshape(tok_cnt, H))
                    if m_ints > 0:
                        act_aligned = _align64(act_bytes)
                        meta_bytes = tok_cnt * m_ints * 4
                        arr_m = np.frombuffer(
                            payload[act_aligned : act_aligned + meta_bytes], dtype=np.uint8
                        ).copy()
                        if HAS_TORCH:
                            t_m = torch.from_numpy(arr_m).view(torch.int32).view(tok_cnt, m_ints).to(target_dev)
                            metas_out.append(t_m)
                        else:
                            metas_out.append(arr_m.view(np.int32).reshape(tok_cnt, m_ints))
                    else:
                        metas_out.append(None)
            return acts_out, metas_out, toks_out

        # Real libibverbs path
        assert self._lib is not None
        out_toks = (ctypes.c_uint32 * self.num_peers)()
        out_matched_layer = ctypes.c_int32(-1)
        rc = self._lib.xmesh_wait_op(
            self._ctx, op_type, mb_id, layer_id, timeout_ms, out_toks, ctypes.byref(out_matched_layer)
        )
        if rc != 0:
            err = self._lib.xmesh_last_error(self._ctx).decode("utf-8", errors="replace")
            raise RuntimeError(f"xmesh_wait_op failed rc={rc}: {err}")

        matched_layer = int(out_matched_layer.value)
        self.last_matched_layer[mb_id] = matched_layer
        if self.cfg.role == "A" and op_type == XMESH_OP_COMBINE:
            self._active_roundtrip[mb_id] = None
        elif self.cfg.role == "F" and op_type == XMESH_OP_DISPATCH:
            self._active_roundtrip[mb_id] = matched_layer
        toks_out = [int(out_toks[p]) for p in range(self.num_peers)]
        if not return_tensors or not HAS_TORCH:
            return [None] * self.num_peers, [None] * self.num_peers, toks_out

        acts_out = []
        metas_out = []
        target_dev = self.cfg.device if (self.cfg.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"

        for p, tok_cnt in enumerate(toks_out):
            if tok_cnt == 0:
                acts_out.append(torch.empty((0, H), dtype=torch.bfloat16, device=target_dev))
                metas_out.append(
                    torch.empty((0, m_ints), dtype=torch.int32, device=target_dev)
                    if m_ints > 0
                    else None
                )
                continue
            act_bytes = tok_cnt * H * 2
            act_aligned = _align64(act_bytes)
            meta_bytes = tok_cnt * m_ints * 4 if m_ints > 0 else 0
            slot = self.get_recv_slot_tensor(op_type, mb_id, p, act_aligned + meta_bytes)
            t_a = slot[:act_bytes].view(torch.bfloat16).view(tok_cnt, H)
            if not self.is_gpudirect and target_dev != "cpu":
                t_a = t_a.to(target_dev, non_blocking=False)
            acts_out.append(t_a)
            if m_ints > 0:
                t_m = slot[act_aligned : act_aligned + meta_bytes].view(torch.int32).view(tok_cnt, m_ints)
                if not self.is_gpudirect and target_dev != "cpu":
                    t_m = t_m.to(target_dev, non_blocking=False)
                metas_out.append(t_m)
            else:
                metas_out.append(None)

        return acts_out, metas_out, toks_out

    def dispatch_async(
        self,
        mb_id: int,
        layer_id: int,
        peer_activations: Sequence[Optional["torch.Tensor"]],
        peer_metadata: Optional[Sequence[Optional["torch.Tensor"]]] = None,
        peer_token_counts: Optional[Sequence[int]] = None,
        prepacked_bytes: Optional[Sequence[int]] = None,
        sync_stream: bool = True,
    ) -> None:
        self._post_op_async(
            op_type=XMESH_OP_DISPATCH,
            mb_id=mb_id,
            layer_id=layer_id,
            peer_activations=peer_activations,
            peer_metadata=peer_metadata,
            peer_token_counts=peer_token_counts,
            prepacked_bytes=prepacked_bytes,
            sync_stream=sync_stream,
        )

    def wait_dispatch(
        self,
        mb_id: int,
        layer_id: Optional[int] = None,
        timeout_ms: int = 30000,
        return_tensors: bool = True,
        meta_ints_per_token: Optional[int] = None,
    ) -> Tuple[List[Optional["torch.Tensor"]], List[Optional["torch.Tensor"]], List[int]]:
        return self._wait_op(
            op_type=XMESH_OP_DISPATCH,
            mb_id=mb_id,
            layer_id=layer_id,
            timeout_ms=timeout_ms,
            return_tensors=return_tensors,
            meta_ints_per_token=meta_ints_per_token,
        )

    def combine_async(
        self,
        mb_id: int,
        layer_id: int,
        peer_activations: Sequence[Optional["torch.Tensor"]],
        peer_metadata: Optional[Sequence[Optional["torch.Tensor"]]] = None,
        peer_token_counts: Optional[Sequence[int]] = None,
        prepacked_bytes: Optional[Sequence[int]] = None,
        sync_stream: bool = True,
    ) -> None:
        self._post_op_async(
            op_type=XMESH_OP_COMBINE,
            mb_id=mb_id,
            layer_id=layer_id,
            peer_activations=peer_activations,
            peer_metadata=peer_metadata,
            peer_token_counts=peer_token_counts,
            prepacked_bytes=prepacked_bytes,
            sync_stream=sync_stream,
        )

    def wait_combine(
        self,
        mb_id: int,
        layer_id: Optional[int] = None,
        timeout_ms: int = 30000,
        return_tensors: bool = True,
        meta_ints_per_token: Optional[int] = None,
    ) -> Tuple[List[Optional["torch.Tensor"]], List[Optional["torch.Tensor"]], List[int]]:
        return self._wait_op(
            op_type=XMESH_OP_COMBINE,
            mb_id=mb_id,
            layer_id=layer_id,
            timeout_ms=timeout_ms,
            return_tensors=return_tensors,
            meta_ints_per_token=meta_ints_per_token,
        )

    def post_send_prepacked_async(
        self,
        op_type: int,
        mb_id: int,
        layer_id: int,
        peer_nbytes: Sequence[int],
        peer_token_counts: Sequence[int],
        sync_stream: bool = True,
    ) -> None:
        """Zero-copy fast path when caller already wrote into get_send_slot_tensor(mb_id, p)."""
        if self._closed:
            raise RuntimeError("communicator is closed")
        if self.cfg.role == "A" and op_type == XMESH_OP_DISPATCH and self._active_roundtrip[mb_id] is not None:
            raise RuntimeError(f"slot mb={mb_id} already active for layer={self._active_roundtrip[mb_id]}")
        if sync_stream and HAS_TORCH and self.cfg.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.current_stream(self.cfg.device).synchronize()
        if self.backend == "mock":
            raise RuntimeError("post_send_prepacked_async requires ibverbs backend")
        assert self._lib is not None
        c_nbytes = (ctypes.c_uint64 * self.num_peers)(*[int(x) for x in peer_nbytes])
        c_toks = (ctypes.c_uint32 * self.num_peers)(*[int(x) for x in peer_token_counts])
        rc = self._lib.xmesh_post_send_all(
            self._ctx, op_type, mb_id, layer_id, c_nbytes, c_toks
        )
        if rc != 0:
            err = self._lib.xmesh_last_error(self._ctx).decode("utf-8", errors="replace")
            raise RuntimeError(f"xmesh_post_send_all failed rc={rc}: {err}")
        if self.cfg.role == "A" and op_type == XMESH_OP_DISPATCH:
            self._active_roundtrip[mb_id] = layer_id
        elif self.cfg.role == "F" and op_type == XMESH_OP_COMBINE:
            self._active_roundtrip[mb_id] = None

    def flush_sends(self, mb_id: int = -1, timeout_ms: int = 30000) -> None:
        if self.backend != "ibverbs" or not self._ctx.value:
            return
        assert self._lib is not None
        rc = self._lib.xmesh_flush_sends(self._ctx, mb_id, timeout_ms)
        if rc != 0:
            err = self._lib.xmesh_last_error(self._ctx).decode("utf-8", errors="replace")
            raise RuntimeError(f"xmesh_flush_sends failed rc={rc}: {err}")

    def get_stats(self) -> Dict[str, int]:
        if self.backend == "mock":
            return dict(self._mock_stats)
        if not self._ctx.value or self._lib is None:
            return {}
        st = XMeshStats()
        self._lib.xmesh_get_stats(self._ctx, ctypes.byref(st))
        return {
            "dispatch_posts": int(st.dispatch_posts),
            "combine_posts": int(st.combine_posts),
            "dispatch_bytes": int(st.dispatch_bytes),
            "combine_bytes": int(st.combine_bytes),
            "cq_polls": int(st.cq_polls),
            "cq_completions_recv": int(st.cq_completions_recv),
            "cq_completions_send": int(st.cq_completions_send),
            "rx_reposts": int(st.rx_reposts),
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self.backend == "ibverbs" and self._ctx.value and self._lib is not None:
                try:
                    self._lib.xmesh_flush_sends(self._ctx, -1, 2000)
                except Exception:
                    pass
                self._lib.xmesh_destroy(self._ctx)
                self._ctx = ctypes.c_void_p(0)
        finally:
            self._send_gpu_buf = None
            self._recv_gpu_buf = None
            self._send_host_buf = None
            self._recv_host_buf = None
            self._send_host_np = None
            self._recv_host_np = None
            if self._coord_client is not None:
                self._coord_client.close()
                self._coord_client = None
            if self._coord_server is not None:
                self._coord_server.stop()
                self._coord_server = None

    def __enter__(self) -> "XMeshCommunicator":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
