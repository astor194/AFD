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
import time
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

XMESH_WIRE_BF16 = 0
XMESH_WIRE_FP8_BLK128 = 1
XMESH_FP8_BLOCK_SIZE = 128

XMESH_OK = 0
XMESH_ERR_IO = -5
XMESH_ERR_NOMEM = -12
XMESH_ERR_NODEV = -19
XMESH_ERR_INVAL = -22
XMESH_ERR_TIMEOUT = -110

XMESH_MAX_MB = 8
XMESH_MAX_LAYER_ID = 511
XMESH_MAX_TOKEN_CNT = (1 << 18) - 1
XMESH_DEV_NAME_LEN = 64
XMESH_MAX_DOORBELL_PEERS = 64
XMESH_DEFAULT_RING_SLOTS = 128
XMESH_MAX_RING_SLOTS = 512
XMESH_DEFAULT_WATCHDOG_MS = 50
XMESH_INLINE_THRESHOLD = 256
XMESH_FAULT_READY_SEQ = 0x3FFFFFFF

WIRE_DTYPE_MAP = {
    "bf16": XMESH_WIRE_BF16,
    "fp8_blk128": XMESH_WIRE_FP8_BLK128,
    "fp8_e4m3fn_blk128": XMESH_WIRE_FP8_BLK128,
}

WIRE_DTYPE_NAMES = {
    XMESH_WIRE_BF16: "bf16",
    XMESH_WIRE_FP8_BLK128: "fp8_blk128",
}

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


class XMeshDoorbellSlot(ctypes.Structure):
    _align_ = 64
    _fields_ = [
        ("go_seq", ctypes.c_uint32),
        ("op_type", ctypes.c_uint32),
        ("mb_id", ctypes.c_uint32),
        ("layer_id", ctypes.c_uint32),
        ("wire_dtype", ctypes.c_uint32),
        ("peer_tokens", ctypes.c_uint32 * XMESH_MAX_DOORBELL_PEERS),
        ("_pad0", ctypes.c_uint32),
        ("peer_nbytes", ctypes.c_uint64 * XMESH_MAX_DOORBELL_PEERS),
        ("_pad_tail", ctypes.c_uint8 * 40),  # pad 792 -> 832 bytes (multiple of 64)
    ]


class XMeshRecvReadySlot(ctypes.Structure):
    _align_ = 64
    _fields_ = [
        ("ready_seq", ctypes.c_uint32),
        ("matched_layer_id", ctypes.c_uint32),
        ("peer_tokens", ctypes.c_uint32 * XMESH_MAX_DOORBELL_PEERS),
        ("error_code", ctypes.c_int32),
        ("_pad_tail", ctypes.c_uint8 * 52),  # pad 268 -> 320 bytes (multiple of 64)
    ]


class XMeshV2Stats(ctypes.Structure):
    _fields_ = [
        ("proxy_doorbell_ops", ctypes.c_uint64),
        ("proxy_inline_posts", ctypes.c_uint64),
        ("proxy_chained_batches", ctypes.c_uint64),
        ("proxy_ready_wakeups", ctypes.c_uint64),
        ("proxy_watchdog_trips", ctypes.c_uint64),
        ("proxy_async_faults", ctypes.c_uint64),
    ]


def resolve_wire_dtype_id(wire_dtype: Union[int, str]) -> int:
    if isinstance(wire_dtype, int):
        if wire_dtype not in (XMESH_WIRE_BF16, XMESH_WIRE_FP8_BLK128):
            raise ValueError(f"invalid wire_dtype id: {wire_dtype}")
        return wire_dtype
    key = str(wire_dtype).strip().lower()
    if key not in WIRE_DTYPE_MAP:
        raise ValueError(f"unknown wire_dtype: {wire_dtype!r}")
    return WIRE_DTYPE_MAP[key]


def wire_bytes_per_token(
    wire_dtype: Union[int, str],
    hidden_size: int,
    meta_bytes_per_token: int = 0,
) -> int:
    wtype = resolve_wire_dtype_id(wire_dtype)
    if wtype == XMESH_WIRE_FP8_BLK128:
        num_blocks = (hidden_size + XMESH_FP8_BLOCK_SIZE - 1) // XMESH_FP8_BLOCK_SIZE
        act_bytes = hidden_size + num_blocks * 4
    else:
        act_bytes = hidden_size * 2
    return act_bytes + int(meta_bytes_per_token)


class XMeshWatchdogError(RuntimeError):
    """Raised when the Graph Proxy watchdog or async IB fault trips."""

    def __init__(self, error_code: int, message: str = "") -> None:
        self.error_code = int(error_code)
        super().__init__(message or f"XMesh Graph Proxy error_code={self.error_code}")


def _load_lib(lib_path: Optional[str] = None) -> ctypes.CDLL:
    if not lib_path:
        env_lib = os.environ.get("XMESH_LIB_PATH", "").strip()
        if env_lib and os.path.isfile(env_lib):
            lib_path = env_lib
        else:
            for env_dir_key in ("XMESH_DIR", "XMESH_V2_DIR"):
                env_dir = os.environ.get(env_dir_key, "").strip()
                if env_dir:
                    cand = os.path.join(env_dir, "libxmesh_ibverbs.so")
                    if os.path.isfile(cand):
                        lib_path = cand
                        break
        if not lib_path:
            here = os.path.dirname(os.path.abspath(__file__))
            cand_here = os.path.join(here, "libxmesh_ibverbs.so")
            if os.path.isfile(cand_here):
                lib_path = cand_here
            elif os.path.isfile("/tmp/vllm_e2e_xmesh/libxmesh_ibverbs.so"):
                lib_path = "/tmp/vllm_e2e_xmesh/libxmesh_ibverbs.so"
            else:
                lib_path = cand_here
    lib = ctypes.CDLL(lib_path)

    lib.xmesh_list_devices.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int]
    lib.xmesh_list_devices.restype = ctypes.c_int

    lib.xmesh_create.argtypes = [ctypes.POINTER(XMeshCConfig), ctypes.POINTER(ctypes.c_void_p)]
    lib.xmesh_create.restype = ctypes.c_int

    lib.xmesh_create_mock.argtypes = [ctypes.POINTER(XMeshCConfig), ctypes.POINTER(ctypes.c_void_p)]
    lib.xmesh_create_mock.restype = ctypes.c_int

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

    lib.xmesh_get_v2_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(XMeshV2Stats)]
    lib.xmesh_get_v2_stats.restype = None

    lib.xmesh_start_graph_proxy.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(XMeshDoorbellSlot),
        ctypes.POINTER(XMeshRecvReadySlot),
        ctypes.c_int32,
    ]
    lib.xmesh_start_graph_proxy.restype = ctypes.c_int

    if hasattr(lib, "xmesh_start_graph_proxy_ex"):
        lib.xmesh_start_graph_proxy_ex.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(XMeshDoorbellSlot),
            ctypes.POINTER(XMeshRecvReadySlot),
            ctypes.c_int32,
            ctypes.c_int32,
        ]
        lib.xmesh_start_graph_proxy_ex.restype = ctypes.c_int

    lib.xmesh_stop_graph_proxy.argtypes = [ctypes.c_void_p]
    lib.xmesh_stop_graph_proxy.restype = ctypes.c_int

    lib.xmesh_alloc_doorbell_arrays.argtypes = [
        ctypes.c_int32,
        ctypes.POINTER(ctypes.POINTER(XMeshDoorbellSlot)),
        ctypes.POINTER(ctypes.POINTER(XMeshRecvReadySlot)),
    ]
    lib.xmesh_alloc_doorbell_arrays.restype = ctypes.c_int

    if hasattr(lib, "xmesh_alloc_doorbell_arrays_ex"):
        lib.xmesh_alloc_doorbell_arrays_ex.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.POINTER(XMeshDoorbellSlot)),
            ctypes.POINTER(ctypes.POINTER(XMeshRecvReadySlot)),
        ]
        lib.xmesh_alloc_doorbell_arrays_ex.restype = ctypes.c_int

    lib.xmesh_free_doorbell_arrays.argtypes = [
        ctypes.POINTER(XMeshDoorbellSlot),
        ctypes.POINTER(XMeshRecvReadySlot),
    ]
    lib.xmesh_free_doorbell_arrays.restype = None

    lib.xmesh_graph_proxy_set_mock_loopback.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.xmesh_graph_proxy_set_mock_loopback.restype = ctypes.c_int

    lib.xmesh_graph_proxy_inject_fault.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.xmesh_graph_proxy_inject_fault.restype = ctypes.c_int

    lib.xmesh_graph_proxy_arm_watchdog.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
    lib.xmesh_graph_proxy_arm_watchdog.restype = ctypes.c_int

    lib.xmesh_graph_proxy_reset_fault.argtypes = [ctypes.c_void_p]
    lib.xmesh_graph_proxy_reset_fault.restype = ctypes.c_int

    lib.xmesh_ring_doorbell_host.argtypes = [
        ctypes.POINTER(XMeshDoorbellSlot),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.xmesh_ring_doorbell_host.restype = ctypes.c_int

    if hasattr(lib, "xmesh_ring_doorbell_host_ex"):
        lib.xmesh_ring_doorbell_host_ex.argtypes = [
            ctypes.POINTER(XMeshDoorbellSlot),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.xmesh_ring_doorbell_host_ex.restype = ctypes.c_int

    lib.xmesh_poll_ready_host.argtypes = [
        ctypes.POINTER(XMeshRecvReadySlot),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.xmesh_poll_ready_host.restype = ctypes.c_int

    if hasattr(lib, "xmesh_poll_ready_host_ex"):
        lib.xmesh_poll_ready_host_ex.argtypes = [
            ctypes.POINTER(XMeshRecvReadySlot),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.xmesh_poll_ready_host_ex.restype = ctypes.c_int

    lib.xmesh_wait_ready_host.argtypes = [
        ctypes.POINTER(XMeshRecvReadySlot),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.xmesh_wait_ready_host.restype = ctypes.c_int

    if hasattr(lib, "xmesh_wait_ready_host_ex"):
        lib.xmesh_wait_ready_host_ex.argtypes = [
            ctypes.POINTER(XMeshRecvReadySlot),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.xmesh_wait_ready_host_ex.restype = ctypes.c_int

    lib.xmesh_last_error.argtypes = [ctypes.c_void_p]
    lib.xmesh_last_error.restype = ctypes.c_char_p

    lib.xmesh_get_mr_mode.argtypes = [ctypes.c_void_p]
    lib.xmesh_get_mr_mode.restype = ctypes.c_int32

    lib.xmesh_get_num_rails.argtypes = [ctypes.c_void_p]
    lib.xmesh_get_num_rails.restype = ctypes.c_int32

    if hasattr(lib, "xmesh_set_attn_group_topology"):
        lib.xmesh_set_attn_group_topology.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
        lib.xmesh_set_attn_group_topology.restype = ctypes.c_int

    if hasattr(lib, "xmesh_set_active_attn_group"):
        lib.xmesh_set_active_attn_group.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.xmesh_set_active_attn_group.restype = ctypes.c_int

    if hasattr(lib, "xmesh_set_active_attn_group_mask"):
        lib.xmesh_set_active_attn_group_mask.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        lib.xmesh_set_active_attn_group_mask.restype = ctypes.c_int

    if hasattr(lib, "xmesh_get_active_attn_group_mask"):
        lib.xmesh_get_active_attn_group_mask.argtypes = [ctypes.c_void_p]
        lib.xmesh_get_active_attn_group_mask.restype = ctypes.c_uint64

    if hasattr(lib, "xmesh_set_mb_attn_group_mask"):
        lib.xmesh_set_mb_attn_group_mask.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint64]
        lib.xmesh_set_mb_attn_group_mask.restype = ctypes.c_int

    if hasattr(lib, "xmesh_get_mb_attn_group_mask"):
        lib.xmesh_get_mb_attn_group_mask.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.xmesh_get_mb_attn_group_mask.restype = ctypes.c_uint64

    if hasattr(lib, "xmesh_set_dispatch_hold"):
        lib.xmesh_set_dispatch_hold.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.xmesh_set_dispatch_hold.restype = ctypes.c_int

    if hasattr(lib, "xmesh_mock_inject_arrival"):
        lib.xmesh_mock_inject_arrival.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_uint32,
        ]
        lib.xmesh_mock_inject_arrival.restype = ctypes.c_int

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
        peer_begin: int = 0,
        peer_end: Optional[int] = None,
        active_peers: Optional[Sequence[int]] = None,
    ) -> Tuple[List[Tuple[bytes, int, int]], int]:
        import time

        if active_peers is not None:
            peers_list = sorted({int(p) for p in active_peers if 0 <= int(p) < num_peers})
        else:
            p_beg = max(0, int(peer_begin))
            p_end = num_peers if peer_end is None else min(num_peers, int(peer_end))
            peers_list = list(range(p_beg, p_end))
        active_set = set(peers_list)
        deadline = None if timeout_ms < 0 else (time.monotonic() + timeout_ms / 1000.0)
        with self._cond:
            while True:
                matched_layer: Optional[int] = None
                if layer_id >= 0:
                    ready = len(peers_list) > 0
                    for p in peers_list:
                        if (dst_role, dst_rank, op_type, mb_id, layer_id, p) not in self._mailboxes:
                            ready = False
                            break
                    if ready:
                        matched_layer = layer_id
                else:
                    best_seq = None
                    if peers_list:
                        first_p = peers_list[0]
                        for (dr, rk, op, mb, ly, p0), val in self._mailboxes.items():
                            if dr == dst_role and rk == dst_rank and op == op_type and mb == mb_id and p0 == first_p:
                                if all(
                                    (dst_role, dst_rank, op_type, mb_id, ly, p) in self._mailboxes
                                    for p in peers_list[1:]
                                ):
                                    seq = val[3]
                                    if best_seq is None or seq < best_seq:
                                        best_seq = seq
                                        matched_layer = ly

                if matched_layer is not None:
                    res: List[Tuple[bytes, int, int]] = []
                    for p in range(num_peers):
                        if p in active_set:
                            b, tok, imm, _ = self._mailboxes.pop(
                                (dst_role, dst_rank, op_type, mb_id, matched_layer, p)
                            )
                            res.append((b, tok, imm))
                        else:
                            res.append((b"", 0, 0))
                    return res, matched_layer
                if timeout_ms == 0:
                    raise TimeoutError("MockMeshBus non-blocking poll not ready")
                rem = None if deadline is None else max(0.0, deadline - time.monotonic())
                if rem is not None and rem <= 0.0:
                    raise TimeoutError(
                        f"MockMeshBus timeout op={op_type} mb={mb_id} layer={layer_id} {dst_role}{dst_rank}"
                    )
                self._cond.wait(timeout=rem if rem is not None else 0.1)


RAIL_AFFINITY_MODES = ("auto", "pcie_1to1", "pcie_numa_2rail", "numa_local", "all")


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
      - 'pcie_numa_2rail': bind 2 NICs per GPU: rail 0 = local PIX NIC + rail 1 = same-NUMA sibling NIC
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

    if eff == "pcie_numa_2rail":
        preferred_name = f"ib7s400p{phys_gpu}"
        if has_any_sysfs_numa:
            if preferred_name in best_group:
                rail0 = preferred_name
            else:
                local_slot = phys_gpu if len(best_group) == len(cands) else (phys_gpu % len(best_group))
                rail0 = best_group[local_slot % len(best_group)]

            same_numa_siblings = [(pd, d) for ns, pd, d in scored if ns == 1 and d != rail0]
            if not same_numa_siblings:
                return [rail0], "pcie_numa_2rail", phys_gpu

            max_sib_pd = max(pd for pd, _ in same_numa_siblings)
            tied_sibs = sorted(d for pd, d in same_numa_siblings if pd == max_sib_pd)
            sibling_pref = f"ib7s400p{phys_gpu ^ 1}"
            if sibling_pref in tied_sibs:
                rail1 = sibling_pref
            else:
                all_numa = sorted(d for ns, _, d in scored if ns == 1)
                if len(tied_sibs) == len(same_numa_siblings) and rail0 in all_numa and len(all_numa) >= 2:
                    i0 = all_numa.index(rail0)
                    i1 = (i0 ^ 1) if (i0 ^ 1) < len(all_numa) else ((i0 + 1) % len(all_numa))
                    rail1 = all_numa[i1]
                else:
                    rail1 = tied_sibs[phys_gpu % len(tied_sibs)]
            return [rail0, rail1], "pcie_numa_2rail", phys_gpu

        # No sysfs NUMA available: heuristic dual-socket split
        if len(cands) >= 4:
            half = len(cands) // 2
            numa_pool = cands[:half] if phys_gpu < 4 else cands[half:]
        else:
            numa_pool = list(cands)
        if preferred_name in numa_pool:
            rail0 = preferred_name
        else:
            rail0 = numa_pool[phys_gpu % len(numa_pool)]
        if len(numa_pool) >= 2:
            i0 = numa_pool.index(rail0)
            i1 = (i0 ^ 1) if (i0 ^ 1) < len(numa_pool) else ((i0 + 1) % len(numa_pool))
            return [rail0, numa_pool[i1]], "pcie_numa_2rail", phys_gpu
        return [rail0], "pcie_numa_2rail", phys_gpu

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
    rail_affinity: str = "pcie_1to1"   # "pcie_1to1" | "pcie_numa_2rail" | "numa_local" | "all" | "auto"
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
    wire_dtype: str = "bf16"           # "bf16" | "fp8_blk128"
    watchdog_timeout_ms: int = XMESH_DEFAULT_WATCHDOG_MS
    proxy_cpu_core_id: int = -1
    num_attn_groups: int = 1
    attn_group_size: int = 0

    @property
    def num_peers(self) -> int:
        return self.num_f if self.role == "A" else self.num_a

    @property
    def peer_role(self) -> str:
        return "F" if self.role == "A" else "A"

    @property
    def global_rank(self) -> int:
        return self.role_rank if self.role == "A" else (self.num_a + self.role_rank)

    @property
    def resolved_wire_dtype(self) -> int:
        return resolve_wire_dtype_id(self.wire_dtype)

    def resolved_slot_bytes(self) -> int:
        if self.slot_bytes > 0:
            return ((self.slot_bytes + 4095) // 4096) * 4096
        wtype = self.resolved_wire_dtype
        if wtype == XMESH_WIRE_FP8_BLK128:
            n_blk = (self.hidden_size + XMESH_FP8_BLOCK_SIZE - 1) // XMESH_FP8_BLOCK_SIZE
            per_tok_act = self.hidden_size + n_blk * 4
        else:
            per_tok_act = self.hidden_size * 2
        act_bytes = ((self.max_tokens_per_peer * per_tok_act + 63) // 64) * 64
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
        self._graph_proxy: Optional["GraphProxyHandle"] = None
        self._num_attn_groups: int = max(1, int(getattr(cfg, "num_attn_groups", 1)))
        self._attn_group_size: int = int(getattr(cfg, "attn_group_size", 0))
        self._active_attn_group: int = -1
        self._active_attn_group_mask: int = 0
        self._active_attn_group_mask_per_mb: List[int] = [0] * XMESH_MAX_MB
        self._use_per_mb_group_mask: bool = False

        if self.backend == "mock":
            if self._mock_bus is None:
                raise ValueError("mock_bus required when backend='mock'")
            self._mr_mode_resolved = XMESH_MR_PINNED_HOST
            return

        if self.backend != "ibverbs":
            raise ValueError(f"unknown backend: {self.backend}")

        self._init_ibverbs()

    def set_attn_group_topology(self, num_groups: int, group_size: int) -> None:
        self._num_attn_groups = max(1, int(num_groups))
        self._attn_group_size = max(0, int(group_size))
        if self._num_attn_groups <= 1:
            self._active_attn_group = -1
            self._active_attn_group_mask = 0
            self._use_per_mb_group_mask = False
            self._active_attn_group_mask_per_mb = [0] * XMESH_MAX_MB
        if self.backend == "ibverbs" and self._lib is not None and self._ctx.value:
            if hasattr(self._lib, "xmesh_set_attn_group_topology"):
                rc = self._lib.xmesh_set_attn_group_topology(
                    self._ctx, self._num_attn_groups, self._attn_group_size
                )
                if rc != 0:
                    raise RuntimeError(f"xmesh_set_attn_group_topology failed rc={rc}")

    def set_active_attn_group(self, group_id: int) -> None:
        gid = int(group_id)
        if self._num_attn_groups > 1 and (gid < 0 or gid >= self._num_attn_groups):
            raise ValueError(f"invalid group_id={gid} for num_attn_groups={self._num_attn_groups}")
        mask = 0 if gid < 0 else (1 << gid)
        self._active_attn_group = gid
        self._active_attn_group_mask = mask
        self._use_per_mb_group_mask = False
        if self.backend == "ibverbs" and self._lib is not None and self._ctx.value:
            if hasattr(self._lib, "xmesh_set_active_attn_group"):
                rc = self._lib.xmesh_set_active_attn_group(self._ctx, gid)
                if rc != 0:
                    raise RuntimeError(f"xmesh_set_active_attn_group failed rc={rc}")

    def set_active_attn_group_mask(self, group_mask: int) -> None:
        mask = int(group_mask) & 0xFFFFFFFFFFFFFFFF
        if self._num_attn_groups > 1 and self._num_attn_groups < 64 and mask != 0:
            allowed = (1 << self._num_attn_groups) - 1
            if (mask & ~allowed) != 0:
                raise ValueError(
                    f"group_mask=0x{mask:x} has bits outside num_attn_groups={self._num_attn_groups}"
                )
        self._active_attn_group_mask = mask
        self._use_per_mb_group_mask = False
        if mask == 0:
            self._active_attn_group = -1
        elif (mask & (mask - 1)) == 0:
            self._active_attn_group = mask.bit_length() - 1
        else:
            self._active_attn_group = -1
        if self.backend == "ibverbs" and self._lib is not None and self._ctx.value:
            if hasattr(self._lib, "xmesh_set_active_attn_group_mask"):
                rc = self._lib.xmesh_set_active_attn_group_mask(self._ctx, ctypes.c_uint64(mask))
                if rc != 0:
                    raise RuntimeError(f"xmesh_set_active_attn_group_mask failed rc={rc}")
            elif mask != 0 and (mask & (mask - 1)) == 0 and hasattr(self._lib, "xmesh_set_active_attn_group"):
                rc = self._lib.xmesh_set_active_attn_group(self._ctx, mask.bit_length() - 1)
                if rc != 0:
                    raise RuntimeError(f"xmesh_set_active_attn_group failed rc={rc}")

    def get_active_attn_group_mask(self) -> int:
        if self.backend == "ibverbs" and self._lib is not None and self._ctx.value:
            if hasattr(self._lib, "xmesh_get_active_attn_group_mask"):
                return int(self._lib.xmesh_get_active_attn_group_mask(self._ctx))
        return int(self._active_attn_group_mask)

    def set_mb_attn_group_mask(self, mb_id: int, group_mask: int) -> None:
        mb = int(mb_id)
        if not (0 <= mb < min(self.cfg.max_microbatches, XMESH_MAX_MB)):
            raise ValueError(f"invalid mb_id={mb} for max_microbatches={self.cfg.max_microbatches}")
        mask = int(group_mask) & 0xFFFFFFFFFFFFFFFF
        if self._num_attn_groups > 1 and self._num_attn_groups < 64 and mask != 0:
            allowed = (1 << self._num_attn_groups) - 1
            if (mask & ~allowed) != 0:
                raise ValueError(
                    f"group_mask=0x{mask:x} has bits outside num_attn_groups={self._num_attn_groups}"
                )
        self._active_attn_group_mask_per_mb[mb] = mask
        self._use_per_mb_group_mask = True
        if self.backend == "ibverbs" and self._lib is not None and self._ctx.value:
            if hasattr(self._lib, "xmesh_set_mb_attn_group_mask"):
                rc = self._lib.xmesh_set_mb_attn_group_mask(self._ctx, mb, ctypes.c_uint64(mask))
                if rc != 0:
                    raise RuntimeError(f"xmesh_set_mb_attn_group_mask failed rc={rc}")

    def get_mb_attn_group_mask(self, mb_id: int) -> int:
        mb = int(mb_id)
        if not (0 <= mb < XMESH_MAX_MB):
            return 0
        if self.backend == "ibverbs" and self._lib is not None and self._ctx.value:
            if hasattr(self._lib, "xmesh_get_mb_attn_group_mask"):
                return int(self._lib.xmesh_get_mb_attn_group_mask(self._ctx, mb))
        if self._use_per_mb_group_mask:
            return int(self._active_attn_group_mask_per_mb[mb])
        return int(self._active_attn_group_mask)

    def set_dispatch_hold(self, hold: bool) -> None:
        if self.backend == "ibverbs" and self._lib is not None and self._ctx.value:
            if hasattr(self._lib, "xmesh_set_dispatch_hold"):
                rc = self._lib.xmesh_set_dispatch_hold(self._ctx, 1 if hold else 0)
                if rc != 0:
                    raise RuntimeError(f"xmesh_set_dispatch_hold failed rc={rc}")

    def _active_peers_for_op(self, op_type: int, mb_id: int = 0) -> List[int]:
        if (
            self.cfg.role == "F"
            and self._num_attn_groups > 1
            and self._attn_group_size > 0
        ):
            if self._use_per_mb_group_mask and 0 <= mb_id < XMESH_MAX_MB:
                mask = self._active_attn_group_mask_per_mb[mb_id]
            else:
                mask = self._active_attn_group_mask
            if mask != 0:
                return [
                    p
                    for p in range(self.num_peers)
                    if ((mask >> (p // self._attn_group_size)) & 1) != 0
                ]
            if op_type == XMESH_OP_DISPATCH:
                raise RuntimeError(
                    f"active_attn_group_mask=0 unset for num_attn_groups={self._num_attn_groups}"
                )
        return list(range(self.num_peers))

    def _active_peer_range(self, op_type: int) -> Tuple[int, int]:
        if (
            self.cfg.role == "F"
            and self._num_attn_groups > 1
            and self._attn_group_size > 0
            and 0 <= self._active_attn_group < self._num_attn_groups
        ):
            p_beg = self._active_attn_group * self._attn_group_size
            p_end = min(self.num_peers, p_beg + self._attn_group_size)
            return p_beg, p_end
        return 0, self.num_peers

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

        if self._num_attn_groups > 1 and self._attn_group_size > 0 and cfg.role == "F":
            self.set_attn_group_topology(self._num_attn_groups, self._attn_group_size)

    @property
    def mr_mode_name(self) -> str:
        return MR_MODE_NAMES.get(self._mr_mode_resolved, "unknown")

    @property
    def wire_dtype(self) -> int:
        return self.cfg.resolved_wire_dtype

    @property
    def wire_dtype_name(self) -> str:
        return WIRE_DTYPE_NAMES.get(self.wire_dtype, "bf16")

    @property
    def is_gpudirect(self) -> bool:
        return self._mr_mode_resolved == XMESH_MR_GPUDIRECT

    def start_graph_proxy(
        self,
        cpu_core_id: Optional[int] = None,
        watchdog_timeout_ms: Optional[int] = None,
        mock_loopback: bool = False,
        register_gpu_mapped: bool = True,
        slots_per_mb: int = 1,
    ) -> "GraphProxyHandle":
        if self._closed:
            raise RuntimeError("communicator is closed")
        if self._graph_proxy is not None and self._graph_proxy.is_running:
            return self._graph_proxy
        core = self.cfg.proxy_cpu_core_id if cpu_core_id is None else int(cpu_core_id)
        wd_ms = self.cfg.watchdog_timeout_ms if watchdog_timeout_ms is None else int(watchdog_timeout_ms)
        handle = GraphProxyHandle.from_communicator(
            self,
            cpu_core_id=core,
            watchdog_timeout_ms=wd_ms,
            mock_loopback=mock_loopback,
            register_gpu_mapped=register_gpu_mapped,
            slots_per_mb=slots_per_mb,
        )
        handle.start()
        self._graph_proxy = handle
        return handle

    def stop_graph_proxy(self) -> None:
        if self._graph_proxy is not None:
            self._graph_proxy.close()
            self._graph_proxy = None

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

    def _per_tok_act_bytes(self) -> int:
        return wire_bytes_per_token(self.wire_dtype, self.cfg.hidden_size, 0)

    def _encode_wire_activations(self, activations: Any, token_count: int) -> Any:
        """
        Normalize activations to raw wire byte tensor/array matching self.wire_dtype:
          - XMESH_WIRE_BF16:       [token_count, hidden_size * 2] uint8
          - XMESH_WIRE_FP8_BLK128: [token_count, hidden_size + ceil(H/128)*4] uint8
        """
        per_tok = self._per_tok_act_bytes()
        expected = token_count * per_tok
        if HAS_TORCH and isinstance(activations, torch.Tensor):
            if self.wire_dtype == XMESH_WIRE_FP8_BLK128 and activations.dtype != torch.uint8:
                # Auto-quantize BF16/FP16/FP32 -> OCP FP8_BLK128 bytes
                H = self.cfg.hidden_size
                n_blk = (H + XMESH_FP8_BLOCK_SIZE - 1) // XMESH_FP8_BLOCK_SIZE
                pad = n_blk * XMESH_FP8_BLOCK_SIZE - H
                x_f32 = activations.to(torch.float32).reshape(token_count, H)
                if pad > 0:
                    x_f32 = torch.nn.functional.pad(x_f32, (0, pad), value=0.0)
                x_blk = x_f32.view(token_count, n_blk, XMESH_FP8_BLOCK_SIZE)
                scales = (x_blk.abs().amax(dim=-1) / 448.0).clamp(min=1e-12)
                scaled = (x_blk / scales.unsqueeze(-1)).clamp(-448.0, 448.0)
                u32 = scaled.contiguous().view(torch.int32)
                sign = ((u32 >> 24) & 0x80).to(torch.uint8)
                abs_u32 = u32 & 0x7FFFFFFF
                exp = (abs_u32 >> 23) & 0xFF
                mant = abs_u32 & 0x7FFFFF
                new_exp = exp - 120
                mant3 = mant >> 20
                rem = mant & 0xFFFFF
                rnd = (rem > 0x80000) | ((rem == 0x80000) & ((mant3 & 1) != 0))
                mant3 = mant3 + rnd.to(torch.int32)
                carry = mant3 >= 8
                mant3 = torch.where(carry, torch.zeros_like(mant3), mant3)
                new_exp = torch.where(carry, new_exp + 1, new_exp)
                over = (new_exp > 15) | ((new_exp == 15) & (mant3 >= 7))
                new_exp = torch.where(over, torch.full_like(new_exp, 15), new_exp)
                mant3 = torch.where(over, torch.full_like(mant3, 6), mant3)
                norm_b = sign | (((new_exp.clamp(0, 15) << 3) | mant3.clamp(0, 7)).to(torch.uint8))
                sub_i = torch.round(scaled.abs() * 512.0).to(torch.int32)
                sub_b = torch.where(sub_i >= 8, sign | torch.tensor(0x08, dtype=torch.uint8, device=scaled.device), sign | sub_i.clamp(0, 7).to(torch.uint8))
                q_u8 = torch.where(abs_u32 == 0, sign, torch.where(exp >= 121, norm_b, sub_b)).view(token_count, n_blk * XMESH_FP8_BLOCK_SIZE)[:, :H]
                return torch.cat([q_u8, scales.contiguous().view(torch.uint8).view(token_count, n_blk * 4)], dim=1).contiguous().view(-1)
            flat = activations.contiguous().view(torch.uint8).view(-1)
            if flat.numel() != expected:
                raise ValueError(f"activations byte mismatch: got {flat.numel()} expected {expected}")
            return flat

        arr = np.ascontiguousarray(activations)
        if self.wire_dtype == XMESH_WIRE_FP8_BLK128 and arr.dtype != np.uint8:
            H = self.cfg.hidden_size
            n_blk = (H + XMESH_FP8_BLOCK_SIZE - 1) // XMESH_FP8_BLOCK_SIZE
            pad = n_blk * XMESH_FP8_BLOCK_SIZE - H
            f32 = (arr.astype(np.uint32) << np.uint32(16)).view(np.float32) if arr.dtype == np.uint16 else arr.astype(np.float32)
            x2 = f32.reshape(token_count, H)
            if pad > 0:
                x2 = np.pad(x2, ((0, 0), (0, pad)), mode="constant")
            xb = x2.reshape(token_count, n_blk, XMESH_FP8_BLOCK_SIZE)
            sc = np.maximum(np.max(np.abs(xb), axis=-1) / np.float32(448.0), np.float32(1e-12)).astype(np.float32)
            scaled = np.clip(xb / sc[..., None], -448.0, 448.0).astype(np.float32)
            u32 = scaled.view(np.uint32)
            sign = ((u32 >> np.uint32(24)) & np.uint32(0x80)).astype(np.uint8)
            abs_u32 = u32 & np.uint32(0x7FFFFFFF)
            exp = (abs_u32 >> np.uint32(23)) & np.uint32(0xFF)
            mant = abs_u32 & np.uint32(0x7FFFFF)
            ne = exp.astype(np.int32) - 120
            m3 = (mant >> np.uint32(20)).astype(np.int32)
            rem = mant & np.uint32(0xFFFFF)
            m3 = m3 + ((rem > np.uint32(0x80000)) | ((rem == np.uint32(0x80000)) & ((m3 & 1) != 0))).astype(np.int32)
            car = m3 >= 8
            m3 = np.where(car, 0, m3)
            ne = np.where(car, ne + 1, ne)
            ov = (ne > 15) | ((ne == 15) & (m3 >= 7))
            ne = np.where(ov, 15, ne)
            m3 = np.where(ov, 6, m3)
            nb = sign | ((ne.clip(0, 15) << 3) | m3.clip(0, 7)).astype(np.uint8)
            si = np.rint(np.abs(scaled) * np.float32(512.0)).astype(np.int32)
            sb = np.where(si >= 8, sign | np.uint8(0x08), sign | si.clip(0, 7).astype(np.uint8)).astype(np.uint8)
            q_u8 = np.where(abs_u32 == 0, sign, np.where(exp >= 121, nb, sb)).reshape(token_count, n_blk * XMESH_FP8_BLOCK_SIZE)[:, :H]
            return np.ascontiguousarray(np.concatenate([q_u8, sc.view(np.uint8).reshape(token_count, n_blk * 4)], axis=1)).ravel()

        raw = arr.view(np.uint8).ravel()
        if raw.size != expected:
            raise ValueError(f"activations byte mismatch: got {raw.size} expected {expected}")
        return raw

    def _pack_peer_payload(
        self,
        mb_id: int,
        peer_idx: int,
        activations: Optional[Any],
        metadata: Optional[Any],
        token_count: int,
    ) -> int:
        """
        Copy activations (BF16 or FP8_BLK128) and optional metadata (int32) into send slot (mb_id, peer_idx).
        Returns total payload bytes.
        """
        if token_count == 0:
            return 0
        act_bytes = token_count * self._per_tok_act_bytes()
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
            if activations is not None and act_bytes > 0:
                self._encode_wire_activations(activations, token_count)
            return total_bytes

        slot = self.get_send_slot_tensor(mb_id, peer_idx, total_bytes)
        nb = self.is_gpudirect  # D2D into GPU slot is batched and synced once after loop
        if activations is not None and act_bytes > 0:
            act_flat = self._encode_wire_activations(activations, token_count)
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
            active_peers = self._active_peers_for_op(op_type, mb_id=mb_id)
            for p in active_peers:
                act_p = peer_activations[p]
                meta_p = peer_metadata[p] if peer_metadata is not None else None
                buf = bytearray(nbytes_arr[p])
                if tok_arr[p] > 0:
                    act_bytes = tok_arr[p] * self._per_tok_act_bytes()
                    if act_p is not None:
                        enc = self._encode_wire_activations(act_p, tok_arr[p])
                        if HAS_TORCH and isinstance(enc, torch.Tensor):
                            raw_a = enc.detach().cpu().contiguous().numpy().tobytes()
                        else:
                            raw_a = np.ascontiguousarray(enc).tobytes()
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
            active_peers = self._active_peers_for_op(op_type, mb_id=mb_id)
            entries, matched_layer = self._mock_bus.wait_all(
                dst_role=self.cfg.role,
                dst_rank=self.cfg.role_rank,
                op_type=op_type,
                mb_id=mb_id,
                layer_id=layer_id,
                num_peers=self.num_peers,
                timeout_ms=timeout_ms,
                active_peers=active_peers,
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
                    per_tok_act = self._per_tok_act_bytes()
                    if self.wire_dtype == XMESH_WIRE_FP8_BLK128:
                        if HAS_TORCH:
                            acts_out.append(torch.empty((0, per_tok_act), dtype=torch.uint8, device=target_dev))
                        else:
                            acts_out.append(np.empty((0, per_tok_act), dtype=np.uint8))
                    else:
                        if HAS_TORCH:
                            acts_out.append(torch.empty((0, H), dtype=torch.bfloat16, device=target_dev))
                        else:
                            acts_out.append(np.empty((0, H), dtype=np.uint16))
                    if HAS_TORCH:
                        metas_out.append(
                            torch.empty((0, m_ints), dtype=torch.int32, device=target_dev)
                            if m_ints > 0
                            else None
                        )
                    else:
                        metas_out.append(np.empty((0, m_ints), dtype=np.int32) if m_ints > 0 else None)
                else:
                    per_tok_act = self._per_tok_act_bytes()
                    act_bytes = tok_cnt * per_tok_act
                    arr_a = np.frombuffer(payload[:act_bytes], dtype=np.uint8).copy()
                    if self.wire_dtype == XMESH_WIRE_FP8_BLK128:
                        if HAS_TORCH:
                            acts_out.append(torch.from_numpy(arr_a).view(tok_cnt, per_tok_act).to(target_dev))
                        else:
                            acts_out.append(arr_a.reshape(tok_cnt, per_tok_act))
                    else:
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

        per_tok_act = self._per_tok_act_bytes()
        for p, tok_cnt in enumerate(toks_out):
            if tok_cnt == 0:
                if self.wire_dtype == XMESH_WIRE_FP8_BLK128:
                    acts_out.append(torch.empty((0, per_tok_act), dtype=torch.uint8, device=target_dev))
                else:
                    acts_out.append(torch.empty((0, H), dtype=torch.bfloat16, device=target_dev))
                metas_out.append(
                    torch.empty((0, m_ints), dtype=torch.int32, device=target_dev)
                    if m_ints > 0
                    else None
                )
                continue
            act_bytes = tok_cnt * per_tok_act
            act_aligned = _align64(act_bytes)
            meta_bytes = tok_cnt * m_ints * 4 if m_ints > 0 else 0
            slot = self.get_recv_slot_tensor(op_type, mb_id, p, act_aligned + meta_bytes)
            if self.wire_dtype == XMESH_WIRE_FP8_BLK128:
                t_a = slot[:act_bytes].view(tok_cnt, per_tok_act)
            else:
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
            if self._graph_proxy is not None:
                try:
                    self._graph_proxy.close()
                except Exception:
                    pass
                self._graph_proxy = None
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


def _try_register_gpu_mapped_host(host_ptr: int, nbytes: int) -> Tuple[int, Optional[str]]:
    """
    Attempt to register pinned host memory as GPU-mapped (cudaHostRegisterMapped / hipHostRegisterMapped)
    and return (device_ptr, runtime_kind). Returns (0, None) if unavailable or unsupported.
    """
    if not HAS_TORCH or not torch.cuda.is_available() or host_ptr == 0 or nbytes <= 0:
        return 0, None

    is_hip = getattr(torch.version, "hip", None) is not None
    # Try torch.cuda.cudart() first (CUDA), then ctypes libcudart / libamdhip64
    if not is_hip and hasattr(torch.cuda, "cudart"):
        try:
            rt = torch.cuda.cudart()
            # cudaHostRegisterMapped = 0x02, cudaHostRegisterPortable = 0x01
            rc = rt.cudaHostRegister(host_ptr, nbytes, 0x03)
            if rc in (0, 712):  # 0=success, 712=cudaErrorHostMemoryAlreadyRegistered
                dev_ptr = ctypes.c_void_p(0)
                if hasattr(rt, "cudaHostGetDevicePointer"):
                    rc2 = rt.cudaHostGetDevicePointer(ctypes.byref(dev_ptr), host_ptr, 0)
                    if rc2 == 0 and dev_ptr.value:
                        return int(dev_ptr.value), "cuda"
        except Exception:
            pass

    lib_names = ("libamdhip64.so",) if is_hip else ("libcudart.so", "libcudart.so.12", "libcudart.so.11.0")
    for name in lib_names:
        try:
            rt_lib = ctypes.CDLL(name)
            reg_fn = rt_lib.hipHostRegister if is_hip else rt_lib.cudaHostRegister
            get_fn = rt_lib.hipHostGetDevicePointer if is_hip else rt_lib.cudaHostGetDevicePointer
            reg_fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
            reg_fn.restype = ctypes.c_int
            get_fn.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]
            get_fn.restype = ctypes.c_int
            rc = reg_fn(ctypes.c_void_p(host_ptr), ctypes.c_size_t(nbytes), 0x03)
            if rc == 0 or (not is_hip and rc == 712):
                dev_ptr = ctypes.c_void_p(0)
                rc2 = get_fn(ctypes.byref(dev_ptr), ctypes.c_void_p(host_ptr), 0)
                if rc2 == 0 and dev_ptr.value:
                    return int(dev_ptr.value), ("hip" if is_hip else "cuda")
        except Exception:
            continue
    return 0, None


def _try_unregister_gpu_mapped_host(host_ptr: int, runtime_kind: Optional[str]) -> None:
    if host_ptr == 0 or not runtime_kind:
        return
    try:
        if runtime_kind == "cuda" and hasattr(torch, "cuda") and hasattr(torch.cuda, "cudart"):
            rt = torch.cuda.cudart()
            rt.cudaHostUnregister(host_ptr)
            return
    except Exception:
        pass
    lib_names = ("libamdhip64.so",) if runtime_kind == "hip" else ("libcudart.so", "libcudart.so.12")
    for name in lib_names:
        try:
            rt_lib = ctypes.CDLL(name)
            fn = rt_lib.hipHostUnregister if runtime_kind == "hip" else rt_lib.cudaHostUnregister
            fn.argtypes = [ctypes.c_void_p]
            fn.restype = ctypes.c_int
            fn(ctypes.c_void_p(host_ptr))
            return
        except Exception:
            continue


class MappedHostDoorbellArrays:
    """
    64-byte aligned, page-locked (and optionally GPU-mapped) doorbell & recv-ready arrays
    of length `2 * max_microbatches`, indexed by `op_type * max_microbatches + mb_id`.
    """

    def __init__(
        self,
        max_microbatches: int,
        lib: Optional[ctypes.CDLL] = None,
        register_gpu_mapped: bool = True,
        slots_per_mb: int = 1,
    ) -> None:
        if not (1 <= max_microbatches <= XMESH_MAX_MB):
            raise ValueError(f"max_microbatches must be in [1, {XMESH_MAX_MB}]")
        if not (1 <= slots_per_mb <= XMESH_MAX_RING_SLOTS):
            raise ValueError(f"slots_per_mb must be in [1, {XMESH_MAX_RING_SLOTS}]")
        self.max_microbatches = int(max_microbatches)
        self.slots_per_mb = int(slots_per_mb)
        self.num_slots = 2 * self.max_microbatches * self.slots_per_mb
        self._lib = lib
        self._closed = False
        self._owns_c_alloc = False
        self._gpu_runtime_kind: Optional[str] = None

        db_stride = ctypes.sizeof(XMeshDoorbellSlot)
        rf_stride = ctypes.sizeof(XMeshRecvReadySlot)
        self.db_bytes = self.num_slots * db_stride
        self.rf_bytes = self.num_slots * rf_stride

        if lib is not None:
            db_ptr = ctypes.POINTER(XMeshDoorbellSlot)()
            rf_ptr = ctypes.POINTER(XMeshRecvReadySlot)()
            if self.slots_per_mb > 1 and hasattr(lib, "xmesh_alloc_doorbell_arrays_ex"):
                rc = lib.xmesh_alloc_doorbell_arrays_ex(
                    self.max_microbatches, self.slots_per_mb, ctypes.byref(db_ptr), ctypes.byref(rf_ptr)
                )
            else:
                rc = lib.xmesh_alloc_doorbell_arrays(
                    self.max_microbatches, ctypes.byref(db_ptr), ctypes.byref(rf_ptr)
                )
            if rc != 0 or not db_ptr or not rf_ptr:
                raise RuntimeError(f"xmesh_alloc_doorbell_arrays failed rc={rc}")
            self._owns_c_alloc = True
            self._db_c_ptr = db_ptr
            self._rf_c_ptr = rf_ptr
            self.send_doorbells_ptr = ctypes.cast(db_ptr, ctypes.c_void_p).value or 0
            self.recv_flags_ptr = ctypes.cast(rf_ptr, ctypes.c_void_p).value or 0
            self.send_doorbells = (XMeshDoorbellSlot * self.num_slots).from_address(self.send_doorbells_ptr)
            self.recv_flags = (XMeshRecvReadySlot * self.num_slots).from_address(self.recv_flags_ptr)
        else:
            # Pure-Python aligned allocation fallback (64B aligned)
            self._raw_db_buf = np.zeros(self.db_bytes + 64, dtype=np.uint8)
            self._raw_rf_buf = np.zeros(self.rf_bytes + 64, dtype=np.uint8)
            db_base = self._raw_db_buf.ctypes.data
            rf_base = self._raw_rf_buf.ctypes.data
            db_off = (64 - (db_base % 64)) % 64
            rf_off = (64 - (rf_base % 64)) % 64
            self.send_doorbells_ptr = db_base + db_off
            self.recv_flags_ptr = rf_base + rf_off
            self.send_doorbells = (XMeshDoorbellSlot * self.num_slots).from_address(self.send_doorbells_ptr)
            self.recv_flags = (XMeshRecvReadySlot * self.num_slots).from_address(self.recv_flags_ptr)
            self._db_c_ptr = ctypes.cast(self.send_doorbells, ctypes.POINTER(XMeshDoorbellSlot))
            self._rf_c_ptr = ctypes.cast(self.recv_flags, ctypes.POINTER(XMeshRecvReadySlot))

        db_arr = (ctypes.c_uint32 * (self.db_bytes // 4)).from_address(self.send_doorbells_ptr)
        rf_arr = (ctypes.c_uint32 * (self.rf_bytes // 4)).from_address(self.recv_flags_ptr)
        self.send_doorbells_np = np.ctypeslib.as_array(db_arr)
        self.recv_flags_np = np.ctypeslib.as_array(rf_arr)

        self.send_doorbells_tensor: Optional["torch.Tensor"] = None
        self.recv_flags_tensor: Optional["torch.Tensor"] = None
        if HAS_TORCH:
            self.send_doorbells_tensor = torch.from_numpy(self.send_doorbells_np.view(np.int32))
            self.recv_flags_tensor = torch.from_numpy(self.recv_flags_np.view(np.int32))

        self.send_doorbells_gpu_ptr: int = 0
        self.recv_flags_gpu_ptr: int = 0
        if register_gpu_mapped:
            dptr1, kind1 = _try_register_gpu_mapped_host(self.send_doorbells_ptr, self.db_bytes)
            dptr2, _ = _try_register_gpu_mapped_host(self.recv_flags_ptr, self.rf_bytes)
            if dptr1 and dptr2:
                self.send_doorbells_gpu_ptr = dptr1
                self.recv_flags_gpu_ptr = dptr2
                self._gpu_runtime_kind = kind1

    def slot_index(self, op_type: int, mb_id: int, layer_id: int = 0) -> int:
        if op_type not in (XMESH_OP_DISPATCH, XMESH_OP_COMBINE):
            raise ValueError(f"invalid op_type={op_type}")
        if not (0 <= mb_id < self.max_microbatches):
            raise ValueError(f"invalid mb_id={mb_id}")
        layer_slot = (int(layer_id) % self.slots_per_mb) if self.slots_per_mb > 1 else 0
        return (op_type * self.max_microbatches + mb_id) * self.slots_per_mb + layer_slot

    def get_send_slot(self, op_type: int, mb_id: int, layer_id: int = 0) -> XMeshDoorbellSlot:
        return self.send_doorbells[self.slot_index(op_type, mb_id, layer_id)]

    def get_recv_slot(self, op_type: int, mb_id: int, layer_id: int = 0) -> XMeshRecvReadySlot:
        return self.recv_flags[self.slot_index(op_type, mb_id, layer_id)]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._gpu_runtime_kind:
            _try_unregister_gpu_mapped_host(self.send_doorbells_ptr, self._gpu_runtime_kind)
            _try_unregister_gpu_mapped_host(self.recv_flags_ptr, self._gpu_runtime_kind)
            self._gpu_runtime_kind = None
        self.send_doorbells_tensor = None
        self.recv_flags_tensor = None
        if self._owns_c_alloc and self._lib is not None:
            self._lib.xmesh_free_doorbell_arrays(self._db_c_ptr, self._rf_c_ptr)
            self._owns_c_alloc = False

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class GraphProxyHandle:
    """
    Python handle for the M1/M2/M4 Graph-Safe Lockless Proxy Thread (`xmesh_comm_thread`).

    Supports three modes seamlessly:
      1) Real IB (`libxmesh_ibverbs.so` + live `xmesh_ctx_t*`)
      2) C++ Mock (`libxmesh_ibverbs.so` + `xmesh_create_mock`, works on macOS & Linux)
      3) Pure-Python Mock (fallback when C++ lib isn't loaded or paired with `MockMeshBus`)
    """

    def __init__(
        self,
        num_peers: int,
        max_microbatches: int = 2,
        *,
        wire_dtype: Union[int, str] = XMESH_WIRE_FP8_BLK128,
        cpu_core_id: int = -1,
        watchdog_timeout_ms: int = XMESH_DEFAULT_WATCHDOG_MS,
        backend: str = "cpp_mock",
        lib_path: Optional[str] = None,
        mock_loopback: bool = False,
        register_gpu_mapped: bool = True,
        comm: Optional[XMeshCommunicator] = None,
        slots_per_mb: int = 1,
    ) -> None:
        self.num_peers = int(num_peers)
        self.max_microbatches = int(max_microbatches)
        self.slots_per_mb = int(slots_per_mb)
        self.wire_dtype_id = resolve_wire_dtype_id(wire_dtype)
        self.cpu_core_id = int(cpu_core_id)
        self.watchdog_timeout_ms = int(watchdog_timeout_ms) if watchdog_timeout_ms > 0 else XMESH_DEFAULT_WATCHDOG_MS
        self.backend = backend
        self._comm = comm
        self._lib: Optional[ctypes.CDLL] = None
        self._ctx = ctypes.c_void_p(0)
        self._owns_ctx = False
        self._running = False
        self._closed = False

        # Pure-Python mock fallback state
        self._py_thread: Optional[threading.Thread] = None
        self._py_stop = threading.Event()
        self._py_lock = threading.Lock()
        self._py_loopback = bool(mock_loopback)
        self._py_fault = 0
        self._py_latched_error = 0
        self._py_reset_req = False
        self._py_arm_mask = 0
        self._py_active_attn_group_mask = 0
        self._py_active_attn_group_mask_per_mb = [0] * XMESH_MAX_MB
        self._py_use_per_mb_group_mask = False
        self._py_stats = {
            "proxy_doorbell_ops": 0,
            "proxy_inline_posts": 0,
            "proxy_chained_batches": 0,
            "proxy_ready_wakeups": 0,
            "proxy_watchdog_trips": 0,
            "proxy_async_faults": 0,
        }

        if comm is not None and comm.backend == "ibverbs" and comm._ctx.value:
            self._lib = comm._lib
            self._ctx = comm._ctx
            self._owns_ctx = False
            self.backend = "ibverbs"
        elif backend in ("ibverbs", "cpp_mock"):
            try:
                self._lib = _load_lib(lib_path or (comm.cfg.lib_path if comm else None))
            except OSError:
                if backend == "ibverbs":
                    raise
                self._lib = None
                self.backend = "py_mock"

        if self._lib is not None and not self._ctx.value:
            c_cfg = XMeshCConfig()
            c_cfg.local_global_rank = comm.cfg.global_rank if comm else 0
            c_cfg.num_peers = self.num_peers
            c_cfg.num_rails = 1
            c_cfg.max_microbatches = self.max_microbatches
            c_cfg.slot_bytes = comm.slot_bytes if comm else 65536
            c_cfg.rail_mode = XMESH_RAIL_AUTO
            c_cfg.stripe_threshold = 65536
            c_cfg.port_num = 1
            c_cfg.cq_depth = 4096
            c_cfg.sq_depth = 512
            c_cfg.rx_depth = 512
            c_cfg.dev_names_csv = None
            ctx_ptr = ctypes.c_void_p(0)
            rc = self._lib.xmesh_create_mock(ctypes.byref(c_cfg), ctypes.byref(ctx_ptr))
            if rc != 0 or not ctx_ptr.value:
                raise RuntimeError(f"xmesh_create_mock failed rc={rc}")
            self._ctx = ctx_ptr
            self._owns_ctx = True
            self.backend = "cpp_mock"

        self.arrays = MappedHostDoorbellArrays(
            self.max_microbatches,
            lib=self._lib,
            register_gpu_mapped=register_gpu_mapped,
            slots_per_mb=self.slots_per_mb,
        )
        self._last_go_seq = [0] * self.arrays.num_slots
        self._last_seen_ready = [0] * self.arrays.num_slots

        if mock_loopback:
            self.set_mock_loopback(True)

    @classmethod
    def from_communicator(
        cls,
        comm: XMeshCommunicator,
        *,
        cpu_core_id: int = -1,
        watchdog_timeout_ms: int = XMESH_DEFAULT_WATCHDOG_MS,
        mock_loopback: bool = False,
        register_gpu_mapped: bool = True,
        slots_per_mb: int = 1,
    ) -> "GraphProxyHandle":
        backend = "ibverbs" if comm.backend == "ibverbs" else "cpp_mock"
        return cls(
            num_peers=comm.num_peers,
            max_microbatches=comm.cfg.max_microbatches,
            wire_dtype=comm.wire_dtype,
            cpu_core_id=cpu_core_id,
            watchdog_timeout_ms=watchdog_timeout_ms,
            backend=backend,
            lib_path=comm.cfg.lib_path,
            mock_loopback=mock_loopback,
            register_gpu_mapped=register_gpu_mapped,
            comm=comm,
            slots_per_mb=slots_per_mb,
        )

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def send_doorbells_ptr(self) -> int:
        return self.arrays.send_doorbells_ptr

    @property
    def recv_flags_ptr(self) -> int:
        return self.arrays.recv_flags_ptr

    def start(self) -> "GraphProxyHandle":
        if self._closed:
            raise RuntimeError("GraphProxyHandle is closed")
        if self._running:
            return self
        if self._lib is not None and self._ctx.value:
            if self.slots_per_mb > 1 and hasattr(self._lib, "xmesh_start_graph_proxy_ex"):
                rc = self._lib.xmesh_start_graph_proxy_ex(
                    self._ctx,
                    self.cpu_core_id,
                    self.arrays._db_c_ptr,
                    self.arrays._rf_c_ptr,
                    self.slots_per_mb,
                    self.watchdog_timeout_ms,
                )
            else:
                rc = self._lib.xmesh_start_graph_proxy(
                    self._ctx,
                    self.cpu_core_id,
                    self.arrays._db_c_ptr,
                    self.arrays._rf_c_ptr,
                    self.watchdog_timeout_ms,
                )
            if rc != 0:
                err = self._lib.xmesh_last_error(self._ctx).decode("utf-8", errors="replace")
                raise RuntimeError(f"xmesh_start_graph_proxy failed rc={rc}: {err}")
        else:
            self._py_stop.clear()
            ready_evt = threading.Event()
            self._py_thread = threading.Thread(
                target=self._py_proxy_loop,
                args=(ready_evt,),
                name="xmesh-py-proxy",
                daemon=True,
            )
            self._py_thread.start()
            ready_evt.wait(timeout=2.0)
        self._running = True
        return self

    def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        if self._lib is not None and self._ctx.value:
            self._lib.xmesh_stop_graph_proxy(self._ctx)
        elif self._py_thread is not None:
            self._py_stop.set()
            self._py_thread.join(timeout=3.0)
            self._py_thread = None

    def set_mock_loopback(self, enable: bool) -> None:
        if self._lib is not None and self._ctx.value:
            rc = self._lib.xmesh_graph_proxy_set_mock_loopback(self._ctx, 1 if enable else 0)
            if rc != 0:
                raise RuntimeError(f"xmesh_graph_proxy_set_mock_loopback failed rc={rc}")
        else:
            with self._py_lock:
                self._py_loopback = bool(enable)

    def set_attn_group_topology(self, num_groups: int, group_size: int) -> None:
        if self._lib is not None and self._ctx.value and hasattr(self._lib, "xmesh_set_attn_group_topology"):
            rc = self._lib.xmesh_set_attn_group_topology(self._ctx, int(num_groups), int(group_size))
            if rc != 0:
                raise RuntimeError(f"xmesh_set_attn_group_topology failed rc={rc}")

    def set_active_attn_group_mask(self, group_mask: int) -> None:
        mask = int(group_mask) & 0xFFFFFFFFFFFFFFFF
        if self._lib is not None and self._ctx.value and hasattr(self._lib, "xmesh_set_active_attn_group_mask"):
            rc = self._lib.xmesh_set_active_attn_group_mask(self._ctx, ctypes.c_uint64(mask))
            if rc != 0:
                raise RuntimeError(f"xmesh_set_active_attn_group_mask failed rc={rc}")
        else:
            with self._py_lock:
                self._py_active_attn_group_mask = mask
                self._py_use_per_mb_group_mask = False

    def get_active_attn_group_mask(self) -> int:
        if self._lib is not None and self._ctx.value and hasattr(self._lib, "xmesh_get_active_attn_group_mask"):
            return int(self._lib.xmesh_get_active_attn_group_mask(self._ctx))
        with self._py_lock:
            return int(self._py_active_attn_group_mask)

    def set_mb_attn_group_mask(self, mb_id: int, group_mask: int) -> None:
        mb = int(mb_id)
        if not (0 <= mb < min(self.max_microbatches, XMESH_MAX_MB)):
            raise ValueError(f"invalid mb_id={mb} for max_microbatches={self.max_microbatches}")
        mask = int(group_mask) & 0xFFFFFFFFFFFFFFFF
        if self._lib is not None and self._ctx.value and hasattr(self._lib, "xmesh_set_mb_attn_group_mask"):
            rc = self._lib.xmesh_set_mb_attn_group_mask(self._ctx, mb, ctypes.c_uint64(mask))
            if rc != 0:
                raise RuntimeError(f"xmesh_set_mb_attn_group_mask failed rc={rc}")
        else:
            with self._py_lock:
                self._py_active_attn_group_mask_per_mb[mb] = mask
                self._py_use_per_mb_group_mask = True

    def get_mb_attn_group_mask(self, mb_id: int) -> int:
        mb = int(mb_id)
        if not (0 <= mb < XMESH_MAX_MB):
            return 0
        if self._lib is not None and self._ctx.value and hasattr(self._lib, "xmesh_get_mb_attn_group_mask"):
            return int(self._lib.xmesh_get_mb_attn_group_mask(self._ctx, mb))
        with self._py_lock:
            if self._py_use_per_mb_group_mask:
                return int(self._py_active_attn_group_mask_per_mb[mb])
            return int(self._py_active_attn_group_mask)

    def set_dispatch_hold(self, hold: bool) -> None:
        if self._lib is not None and self._ctx.value and hasattr(self._lib, "xmesh_set_dispatch_hold"):
            rc = self._lib.xmesh_set_dispatch_hold(self._ctx, 1 if hold else 0)
            if rc != 0:
                raise RuntimeError(f"xmesh_set_dispatch_hold failed rc={rc}")

    def mock_inject_arrival(
        self,
        op_type: int,
        mb_id: int,
        layer_id: int,
        peer_idx: int,
        token_count: int,
    ) -> None:
        if self._lib is None or not self._ctx.value or not hasattr(self._lib, "xmesh_mock_inject_arrival"):
            raise RuntimeError("xmesh_mock_inject_arrival requires C++ mock context")
        rc = self._lib.xmesh_mock_inject_arrival(
            self._ctx, int(op_type), int(mb_id), int(layer_id), int(peer_idx), int(token_count)
        )
        if rc != 0:
            raise RuntimeError(f"xmesh_mock_inject_arrival failed rc={rc}")

    def get_stats(self) -> Dict[str, int]:
        if self._lib is not None and self._ctx.value:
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
        return {}

    def inject_fault(self, error_code: int = XMESH_ERR_IO) -> None:
        if self._lib is not None and self._ctx.value:
            rc = self._lib.xmesh_graph_proxy_inject_fault(self._ctx, int(error_code))
            if rc != 0:
                raise RuntimeError(f"xmesh_graph_proxy_inject_fault failed rc={rc}")
        else:
            with self._py_lock:
                self._py_fault = int(error_code)

    def arm_watchdog(self, op_type: int, mb_id: int) -> None:
        if self._lib is not None and self._ctx.value:
            rc = self._lib.xmesh_graph_proxy_arm_watchdog(self._ctx, int(op_type), int(mb_id))
            if rc != 0:
                raise RuntimeError(f"xmesh_graph_proxy_arm_watchdog failed rc={rc}")
        else:
            slot = self.arrays.slot_index(op_type, mb_id)
            with self._py_lock:
                self._py_arm_mask |= (1 << slot)

    def reset_fault(self) -> None:
        if self._lib is not None and self._ctx.value:
            rc = self._lib.xmesh_graph_proxy_reset_fault(self._ctx)
            if rc != 0:
                raise RuntimeError(f"xmesh_graph_proxy_reset_fault failed rc={rc}")
        else:
            with self._py_lock:
                self._py_reset_req = True
                self._py_fault = 0
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                with self._py_lock:
                    if not self._py_reset_req:
                        break
                time.sleep(0.0001)
        for s in range(self.arrays.num_slots):
            self._last_seen_ready[s] = int(self.arrays.recv_flags[s].ready_seq)
            self._last_go_seq[s] = int(self.arrays.send_doorbells[s].go_seq)

    def ring_doorbell(
        self,
        op_type: int,
        mb_id: int,
        layer_id: int,
        peer_tokens: Sequence[int],
        peer_nbytes: Sequence[int],
        wire_dtype: Optional[Union[int, str]] = None,
    ) -> int:
        if len(peer_tokens) != self.num_peers or len(peer_nbytes) != self.num_peers:
            raise ValueError(f"expected {self.num_peers} peers")
        slot_idx = self.arrays.slot_index(op_type, mb_id, layer_id)
        wd = self.wire_dtype_id if wire_dtype is None else resolve_wire_dtype_id(wire_dtype)
        if self._lib is not None:
            c_toks = (ctypes.c_uint32 * self.num_peers)(*[int(x) for x in peer_tokens])
            c_nbytes = (ctypes.c_uint64 * self.num_peers)(*[int(x) for x in peer_nbytes])
            out_seq = ctypes.c_uint32(0)
            if self.slots_per_mb > 1 and hasattr(self._lib, "xmesh_ring_doorbell_host_ex"):
                rc = self._lib.xmesh_ring_doorbell_host_ex(
                    self.arrays._db_c_ptr,
                    self.max_microbatches,
                    self.slots_per_mb,
                    int(op_type),
                    int(mb_id),
                    int(layer_id),
                    int(wd),
                    self.num_peers,
                    c_toks,
                    c_nbytes,
                    ctypes.byref(out_seq),
                )
            else:
                rc = self._lib.xmesh_ring_doorbell_host(
                    self.arrays._db_c_ptr,
                    self.max_microbatches,
                    int(op_type),
                    int(mb_id),
                    int(layer_id),
                    int(wd),
                    self.num_peers,
                    c_toks,
                    c_nbytes,
                    ctypes.byref(out_seq),
                )
            if rc != 0:
                raise RuntimeError(f"xmesh_ring_doorbell_host failed rc={rc}")
            self._last_go_seq[slot_idx] = int(out_seq.value)
            return int(out_seq.value)

        db = self.arrays.send_doorbells[slot_idx]
        db.op_type = int(op_type)
        db.mb_id = int(mb_id)
        db.layer_id = int(layer_id)
        db.wire_dtype = wd
        for p in range(self.num_peers):
            db.peer_tokens[p] = int(peer_tokens[p])
            db.peer_nbytes[p] = int(peer_nbytes[p])
        self._last_go_seq[slot_idx] += 1
        db.go_seq = self._last_go_seq[slot_idx]
        return self._last_go_seq[slot_idx]

    def poll_ready(
        self,
        op_type: int,
        mb_id: int,
        expected_seq: Optional[int] = None,
        layer_id: int = 0,
    ) -> Optional[Tuple[int, List[int], int]]:
        slot_idx = self.arrays.slot_index(op_type, mb_id, layer_id)
        target = (self._last_seen_ready[slot_idx] + 1) if expected_seq is None else int(expected_seq)
        if self._lib is not None:
            out_seq = ctypes.c_uint32(0)
            out_layer = ctypes.c_uint32(0)
            out_toks = (ctypes.c_uint32 * self.num_peers)()
            out_err = ctypes.c_int32(0)
            if self.slots_per_mb > 1 and hasattr(self._lib, "xmesh_poll_ready_host_ex"):
                rc = self._lib.xmesh_poll_ready_host_ex(
                    self.arrays._rf_c_ptr,
                    self.max_microbatches,
                    self.slots_per_mb,
                    int(op_type),
                    int(mb_id),
                    int(layer_id),
                    int(target),
                    self.num_peers,
                    ctypes.byref(out_seq),
                    ctypes.byref(out_layer),
                    out_toks,
                    ctypes.byref(out_err),
                )
            else:
                rc = self._lib.xmesh_poll_ready_host(
                    self.arrays._rf_c_ptr,
                    self.max_microbatches,
                    int(op_type),
                    int(mb_id),
                    int(target),
                    self.num_peers,
                    ctypes.byref(out_seq),
                    ctypes.byref(out_layer),
                    out_toks,
                    ctypes.byref(out_err),
                )
            if rc != 0:
                return None
            self._last_seen_ready[slot_idx] = int(out_seq.value)
            toks = [int(out_toks[p]) for p in range(self.num_peers)]
            return int(out_layer.value), toks, int(out_err.value)

        rf = self.arrays.recv_flags[slot_idx]
        cur = int(rf.ready_seq)
        err = int(rf.error_code)
        if cur < target and err == 0:
            return None
        self._last_seen_ready[slot_idx] = cur
        toks = [int(rf.peer_tokens[p]) for p in range(self.num_peers)]
        return int(rf.matched_layer_id), toks, err

    def wait_ready(
        self,
        op_type: int,
        mb_id: int,
        expected_seq: Optional[int] = None,
        timeout_ms: int = 5000,
        raise_on_error: bool = True,
        spin_us: int = 5000,
        layer_id: int = 0,
    ) -> Tuple[int, List[int], int]:
        slot_idx = self.arrays.slot_index(op_type, mb_id, layer_id)
        target = (self._last_seen_ready[slot_idx] + 1) if expected_seq is None else int(expected_seq)
        if self._lib is not None:
            out_seq = ctypes.c_uint32(0)
            out_layer = ctypes.c_uint32(0)
            out_toks = (ctypes.c_uint32 * self.num_peers)()
            out_err = ctypes.c_int32(0)
            if self.slots_per_mb > 1 and hasattr(self._lib, "xmesh_wait_ready_host_ex"):
                rc = self._lib.xmesh_wait_ready_host_ex(
                    self.arrays._rf_c_ptr,
                    self.max_microbatches,
                    self.slots_per_mb,
                    int(op_type),
                    int(mb_id),
                    int(layer_id),
                    int(target),
                    self.num_peers,
                    int(timeout_ms),
                    int(spin_us),
                    ctypes.byref(out_seq),
                    ctypes.byref(out_layer),
                    out_toks,
                    ctypes.byref(out_err),
                )
            else:
                rc = self._lib.xmesh_wait_ready_host(
                    self.arrays._rf_c_ptr,
                    self.max_microbatches,
                    int(op_type),
                    int(mb_id),
                    int(target),
                    self.num_peers,
                    int(timeout_ms),
                    int(spin_us),
                    ctypes.byref(out_seq),
                    ctypes.byref(out_layer),
                    out_toks,
                    ctypes.byref(out_err),
                )
            if rc != 0:
                raise TimeoutError(f"GraphProxyHandle.wait_ready timeout op={op_type} mb={mb_id} rc={rc}")
            self._last_seen_ready[slot_idx] = int(out_seq.value)
            err = int(out_err.value)
            toks = [int(out_toks[p]) for p in range(self.num_peers)]
            if err != 0 and raise_on_error:
                raise XMeshWatchdogError(err)
            return int(out_layer.value), toks, err

        t0 = time.monotonic()
        spin_s = max(0.0, spin_us / 1e6)
        deadline = None if timeout_ms < 0 else (t0 + timeout_ms / 1000.0)
        spin = 0
        while True:
            res = self.poll_ready(op_type, mb_id, expected_seq=target, layer_id=layer_id)
            if res is not None:
                matched_layer, toks, err = res
                if err != 0 and raise_on_error:
                    raise XMeshWatchdogError(err)
                return matched_layer, toks, err
            spin += 1
            if (spin & 63) == 0:
                now = time.monotonic()
                if deadline is not None and now >= deadline:
                    raise TimeoutError(f"GraphProxyHandle.wait_ready timeout op={op_type} mb={mb_id}")
                if (now - t0) >= spin_s:
                    time.sleep(0.0001)

    def get_v2_stats(self) -> Dict[str, int]:
        if self._lib is not None and self._ctx.value:
            st = XMeshV2Stats()
            self._lib.xmesh_get_v2_stats(self._ctx, ctypes.byref(st))
            return {
                "proxy_doorbell_ops": int(st.proxy_doorbell_ops),
                "proxy_inline_posts": int(st.proxy_inline_posts),
                "proxy_chained_batches": int(st.proxy_chained_batches),
                "proxy_ready_wakeups": int(st.proxy_ready_wakeups),
                "proxy_watchdog_trips": int(st.proxy_watchdog_trips),
                "proxy_async_faults": int(st.proxy_async_faults),
            }
        with self._py_lock:
            return dict(self._py_stats)

    def _py_proxy_loop(self, ready_evt: threading.Event) -> None:
        num_slots = self.arrays.num_slots
        last_go = [int(self.arrays.send_doorbells[s].go_seq) for s in range(num_slots)]
        next_ready = [int(self.arrays.recv_flags[s].ready_seq) for s in range(num_slots)]
        wd_active = [False] * num_slots
        wd_start = [0.0] * num_slots
        wd_sec = self.watchdog_timeout_ms / 1000.0
        ready_evt.set()

        def _latch_py_fault(err_code: int) -> None:
            with self._py_lock:
                self._py_latched_error = err_code
                self._py_stats["proxy_ready_wakeups"] += num_slots
            for idx in range(num_slots):
                rf = self.arrays.recv_flags[idx]
                rf.matched_layer_id = 0
                for p in range(self.num_peers):
                    rf.peer_tokens[p] = 0
                rf.error_code = err_code
                next_ready[idx] = XMESH_FAULT_READY_SEQ
                rf.ready_seq = XMESH_FAULT_READY_SEQ
                wd_active[idx] = False

        while not self._py_stop.is_set():
            did_work = False
            with self._py_lock:
                reset_req = self._py_reset_req
                self._py_reset_req = False
                inj = self._py_fault
                self._py_fault = 0
                arm_mask = self._py_arm_mask
                self._py_arm_mask = 0
                loopback = self._py_loopback
                latched = self._py_latched_error

            if reset_req:
                with self._py_lock:
                    self._py_latched_error = 0
                for idx in range(num_slots):
                    last_go[idx] = int(self.arrays.send_doorbells[idx].go_seq)
                    next_ready[idx] = 0
                    self.arrays.recv_flags[idx].error_code = 0
                    self.arrays.recv_flags[idx].ready_seq = 0
                    wd_active[idx] = False
                continue

            if inj != 0:
                with self._py_lock:
                    self._py_stats["proxy_async_faults"] += 1
                _latch_py_fault(inj)
                continue

            if latched != 0:
                for s in range(num_slots):
                    cur_go = int(self.arrays.send_doorbells[s].go_seq)
                    if cur_go != last_go[s]:
                        last_go[s] = cur_go
                time.sleep(0.0002)
                continue

            now = time.monotonic()
            if arm_mask:
                for om in range(2 * self.max_microbatches):
                    if arm_mask & (1 << om):
                        s_arm = om * self.slots_per_mb
                        wd_active[s_arm] = True
                        wd_start[s_arm] = now

            for s in range(num_slots):
                db = self.arrays.send_doorbells[s]
                cur_go = int(db.go_seq)
                if cur_go == last_go[s]:
                    continue
                last_go[s] = cur_go
                did_work = True
                inline_cnt = sum(1 for p in range(self.num_peers) if 0 < int(db.peer_nbytes[p]) <= XMESH_INLINE_THRESHOLD)
                with self._py_lock:
                    self._py_stats["proxy_doorbell_ops"] += 1
                    self._py_stats["proxy_inline_posts"] += inline_cnt
                    if self.num_peers > 1:
                        self._py_stats["proxy_chained_batches"] += 1

                op_mb = s // self.slots_per_mb
                mb_val = int(db.mb_id) if 0 <= int(db.mb_id) < self.max_microbatches else (op_mb % self.max_microbatches)
                l_slot = (int(db.layer_id) % self.slots_per_mb) if self.slots_per_mb > 1 else 0
                partner = (self.max_microbatches + mb_val) * self.slots_per_mb + l_slot

                if loopback:
                    rf = self.arrays.recv_flags[s]
                    rf.matched_layer_id = int(db.layer_id)
                    for p in range(self.num_peers):
                        rf.peer_tokens[p] = int(db.peer_tokens[p])
                    rf.error_code = 0
                    next_ready[s] += 1
                    rf.ready_seq = next_ready[s]
                    wd_active[s] = False
                    if int(db.op_type) == XMESH_OP_DISPATCH:
                        wd_active[partner] = False
                    with self._py_lock:
                        self._py_stats["proxy_ready_wakeups"] += 1
                elif int(db.op_type) == XMESH_OP_DISPATCH:
                    wd_active[partner] = True
                    wd_start[partner] = now
                    wd_active[s] = True
                    wd_start[s] = now

            for s in range(num_slots):
                if wd_active[s] and (now - wd_start[s]) >= wd_sec:
                    with self._py_lock:
                        self._py_stats["proxy_watchdog_trips"] += 1
                    _latch_py_fault(XMESH_ERR_TIMEOUT)
                    did_work = True
                    break

            if not did_work:
                time.sleep(0.0002)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.stop()
        finally:
            if self._owns_ctx and self._lib is not None and self._ctx.value:
                self._lib.xmesh_destroy(self._ctx)
                self._ctx = ctypes.c_void_p(0)
            self.arrays.close()

    def __enter__(self) -> "GraphProxyHandle":
        return self.start()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
