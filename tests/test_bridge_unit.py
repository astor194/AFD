#!/usr/bin/env python3
"""
Unit and integration tests for bridge/ deliverables:
  1. XMeshAFDExtraInfo & config parsing
  2. XMeshAFDControlPlane TCP socket roundtrip & clean close cancellation
  3. sitecustomize dual-ABI (v0.32 2-tuple vs v0.34 3-tuple + MTP + EPLB) registration
  4. EP7 256-expert partitioning & A-node MLA Roofline / ROCm-MemOpt-Accelerator sensitivity math
  5. YAML & Shell & Python syntax integrity across all bridge deliverables
  6. [PyTorch] XMeshAFDConnector 16A<->7F DBO roundtrip accuracy over MockMeshBus
  7. [PyTorch] NVFP4 E2M1 LUT unpack + 75-layer 1/2/3-Microbatch pipeline + Gate 0
"""

from __future__ import annotations
import os as _os, sys as _sys
_REPO_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..'))
for _sub in ('overlay', 'routing', 'xmesh', 'bridge', 'kernels', 'tests'):
    _p = _os.path.join(_REPO_ROOT, _sub)
    if _os.path.isdir(_p) and _p not in _sys.path:
        _sys.path.insert(0, _p)

import glob
import os
import py_compile
import socket
import subprocess
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

BRIDGE_DIR = str(Path(__file__).resolve().parent.parent / "bridge")
MANIFESTS_DIR = str(Path(__file__).resolve().parent.parent / "manifests")
XMESH_DIR = str(Path(__file__).resolve().parent.parent / "xmesh")
for p in (BRIDGE_DIR, XMESH_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from xmesh_py import MockMeshBus, XMeshCommunicator, XMeshConfig  # noqa: E402
from xmesh_afd_connector import (  # noqa: E402
    AFDConfig,
    AFDControlPayload,
    AFDControlPlaneClosedError,
    AFDDPMetadata,
    AFDTransferContext,
    AFDTransferMetadata,
    FFNLocalExperts,
    LocalExpertWeights,
    XMeshAFDConnector,
    XMeshAFDControlPlane,
    XMeshAFDExtraInfo,
)
import real_weight_glm53_cross_afd_bench as harness  # noqa: E402


def _make_vllm_cfg(
    *,
    role: str,
    num_a: int,
    num_f: int,
    coord_port: int = 29555,
    ctrl_port: int = 29556,
    backend: str = "mock",
    hidden_size: int = 64,
    num_experts: int = 14,
    top_k: int = 4,
) -> SimpleNamespace:
    extra = {
        "coord_host": "127.0.0.1",
        "coord_port": coord_port,
        "control_port": ctrl_port,
        "backend": backend,
        "device": "cpu" if backend == "mock" else "",
        "hidden_size": hidden_size,
        "num_experts": num_experts,
        "num_redundant_experts": 0,
        "top_k": top_k,
        "max_tokens_per_peer": 128,
        "max_microbatches": 3,
    }
    hf_text = SimpleNamespace(
        hidden_size=hidden_size,
        n_routed_experts=num_experts,
        num_experts_per_tok=top_k,
        routed_scaling_factor=2.5,
    )
    afd_raw = {
        "role": role,
        "connector": "XMeshAFDConnector",
        "host": "127.0.0.1",
        "port": coord_port,
        "num_attention_ranks": num_a,
        "num_ffn_ranks": num_f,
        "compute_gate_on_attention": True,
        "connector_extra_config": extra,
    }
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=hf_text),
        additional_config={"afd": afd_raw},
    )


def test_extra_info_roundtrip() -> None:
    defaults = XMeshAFDExtraInfo()
    assert defaults.devices == "auto"
    assert defaults.rail_affinity == "pcie_1to1"
    assert defaults.local_gpu_id == -1

    raw = {
        "coord_host": "198.51.100.11",
        "coord_port": 29555,
        "control_port": 29556,
        "devices": ["ib7s400p0", "ib7s400p1"],
        "rail_affinity": "numa_local",
        "local_gpu_id": 3,
        "rail_mode": "stripe",
        "mr_mode": "gpudirect",
        "num_experts": 256,
        "num_redundant_experts": 0,
    }
    info = XMeshAFDExtraInfo.from_mapping(raw)
    assert info.coord_host == "198.51.100.11"
    assert info.devices == "ib7s400p0,ib7s400p1"
    assert info.rail_affinity == "numa_local"
    assert info.local_gpu_id == 3
    assert info.rail_mode == "stripe"
    assert info.to_mapping()["num_experts"] == 256
    assert info.to_mapping()["rail_affinity"] == "numa_local"


def test_rail_affinity_pcie_1to1_defaults_and_harness_args(tmp_path) -> None:
    from xmesh_py import resolve_pcie_affinity_devices

    ns = harness.parse_args(["--role", "A", "--role-rank", "0", "--model-dir", "/tmp/m"])
    assert ns.devices == "auto"
    assert ns.rail_affinity == "pcie_1to1"
    assert ns.local_gpu_id == -1

    # Simulate dual-socket 8-GPU sysfs topology (0..3 NUMA0, 4..7 NUMA1)
    sys_ib = tmp_path / "ib"
    sys_pci = tmp_path / "pci"
    avail = [f"ib7s400p{i}" for i in range(8)]
    gpu_buses: dict[int, str] = {}
    for i in range(8):
        numa = 0 if i < 4 else 1
        ib_pci = sys_pci / f"0000:{10 + i:02x}:00.0"
        ib_pci.mkdir(parents=True)
        (ib_pci / "numa_node").write_text(f"{numa}\n")
        ib_dev_dir = sys_ib / f"ib7s400p{i}"
        ib_dev_dir.mkdir(parents=True)
        (ib_dev_dir / "device").symlink_to(ib_pci)

        gpu_bus = f"0000:{20 + i:02x}:00.0"
        gpu_pci = sys_pci / gpu_bus
        gpu_pci.mkdir(parents=True)
        (gpu_pci / "numa_node").write_text(f"{numa}\n")
        gpu_buses[i] = gpu_bus

    chosen_a: list[str] = []
    for r in range(8):
        cfg = XMeshConfig(
            role="A",
            role_rank=r,
            num_a=16,
            num_f=7,
            devices="auto",
            rail_affinity="pcie_1to1",
            device=f"cuda:{r}",
        )
        devs, mode, phys = resolve_pcie_affinity_devices(
            cfg, avail, sysfs_ib_dir=str(sys_ib), sysfs_pci_dir=str(sys_pci), gpu_pci_bus_id=gpu_buses[r]
        )
        assert mode == "pcie_1to1"
        assert phys == r
        assert devs == [f"ib7s400p{r}"]
        chosen_a.extend(devs)
    assert len(set(chosen_a)) == 8


def test_control_plane_tcp_loopback_and_close() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        ctrl_port = s.getsockname()[1]

    num_a, num_f = 2, 3
    a_cfg = AFDConfig(
        role="attention",
        host="127.0.0.1",
        port=29555,
        num_attention_ranks=num_a,
        num_ffn_ranks=num_f,
        connector_extra_config={"coord_host": "127.0.0.1", "control_port": ctrl_port, "backend": "mock"},
    )
    a0 = XMeshAFDConnector(
        0, 0, _make_vllm_cfg(role="attention", num_a=num_a, num_f=num_f, ctrl_port=ctrl_port), a_cfg, 0
    )

    f_conns = [
        XMeshAFDConnector(
            num_a + f,
            f,
            _make_vllm_cfg(role="ffn", num_a=num_a, num_f=num_f, ctrl_port=ctrl_port),
            AFDConfig(
                role="ffn",
                host="127.0.0.1",
                port=29555,
                num_attention_ranks=num_a,
                num_ffn_ranks=num_f,
                connector_extra_config={"coord_host": "127.0.0.1", "control_port": ctrl_port, "backend": "mock"},
            ),
            f,
        )
        for f in range(num_f)
    ]

    errs: list[BaseException] = []

    def start_a() -> None:
        try:
            assert isinstance(a0.control_plane, XMeshAFDControlPlane)
            a0.control_plane.start_endpoint("127.0.0.1", ctrl_port, num_f, timeout_s=10.0)
        except BaseException as exc:
            errs.append(exc)

    def start_f(fc: XMeshAFDConnector) -> None:
        try:
            assert isinstance(fc.control_plane, XMeshAFDControlPlane)
            fc.control_plane.start_endpoint("127.0.0.1", ctrl_port, num_f, timeout_s=10.0)
        except BaseException as exc:
            errs.append(exc)

    try:
        threads = [threading.Thread(target=start_a)] + [
            threading.Thread(target=start_f, args=(fc,)) for fc in f_conns
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
        assert not errs

        dp0 = torch.tensor([16, 16], dtype=torch.int32) if HAS_TORCH else [16, 16]
        dp1 = torch.tensor([8, 8], dtype=torch.int32) if HAS_TORCH else [8, 8]
        payload = AFDControlPayload(
            dp_metadata_list={
                0: AFDDPMetadata(num_tokens_across_dp_cpu=dp0),
                1: AFDDPMetadata(num_tokens_across_dp_cpu=dp1),
            },
            is_graph_capturing=False,
            is_warmup=False,
            is_graph_replaying=True,
        )
        a0.control_plane.send_dp_metadata_list(payload)
        for fc in f_conns:
            recvd = fc.control_plane.recv_dp_metadata_list()
            assert recvd.is_graph_replaying is True
            v0 = recvd.dp_metadata_list[0].num_tokens_across_dp_cpu
            v1 = recvd.dp_metadata_list[1].num_tokens_across_dp_cpu
            assert (v0.tolist() if hasattr(v0, "tolist") else list(v0)) == [16, 16]
            assert (v1.tolist() if hasattr(v1, "tolist") else list(v1)) == [8, 8]

        fc0 = f_conns[0]
        closed_ok = threading.Event()

        def wait_until_closed() -> None:
            try:
                fc0.control_plane.recv_dp_metadata_list()
            except AFDControlPlaneClosedError:
                closed_ok.set()

        wt = threading.Thread(target=wait_until_closed)
        wt.start()
        fc0.control_plane.close()
        wt.join(timeout=5.0)
        assert closed_ok.is_set()
    finally:
        a0.control_plane.close()
        for fc in f_conns:
            fc.control_plane.close()

    a0.close()
    for fc in f_conns:
        fc.close()


def test_control_plane_eplb_expert_ids_exchange() -> None:
    """Verify A0 gathers real EPLB 259-expert local_expert_ids from F0..F6 and distributes map to A1..A3."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        ctrl_port = s.getsockname()[1]

    num_a, num_f, num_experts = 4, 7, 256
    # Simulate 256 + 3 redundant = 259 experts (37 per F rank; last 3 hold redundant replicas 0,1,2)
    f_expert_ids: list[list[int]] = []
    for f in range(num_f):
        start = f * 37
        ids = [eid if eid < num_experts else (eid - num_experts) for eid in range(start, start + 37)]
        f_expert_ids.append(ids)

    a_cps: list[XMeshAFDControlPlane] = []
    for a in range(num_a):
        c = XMeshAFDConnector(
            a, 0,
            _make_vllm_cfg(role="attention", num_a=num_a, num_f=num_f, ctrl_port=ctrl_port, num_experts=num_experts),
            AFDConfig(role="attention", host="127.0.0.1", port=29555, num_attention_ranks=num_a, num_ffn_ranks=num_f,
                      connector_extra_config={"coord_host": "127.0.0.1", "control_port": ctrl_port, "backend": "mock"}),
            a,
        )
        assert isinstance(c.control_plane, XMeshAFDControlPlane)
        a_cps.append(c.control_plane)

    f_cps: list[XMeshAFDControlPlane] = []
    for f in range(num_f):
        c = XMeshAFDConnector(
            num_a + f, f,
            _make_vllm_cfg(role="ffn", num_a=num_a, num_f=num_f, ctrl_port=ctrl_port, num_experts=num_experts),
            AFDConfig(role="ffn", host="127.0.0.1", port=29555, num_attention_ranks=num_a, num_ffn_ranks=num_f,
                      connector_extra_config={"coord_host": "127.0.0.1", "control_port": ctrl_port, "backend": "mock"}),
            f,
        )
        assert isinstance(c.control_plane, XMeshAFDControlPlane)
        f_cps.append(c.control_plane)

    results: dict[tuple[str, int], list[int] | None] = {}
    errs: list[BaseException] = []

    def run_a(idx: int) -> None:
        try:
            results[("A", idx)] = a_cps[idx].start_endpoint(
                "127.0.0.1", ctrl_port, num_f, timeout_s=10.0, attn_size=num_a, num_experts=num_experts
            )
        except BaseException as exc:
            errs.append(exc)

    def run_f(idx: int) -> None:
        try:
            results[("F", idx)] = f_cps[idx].start_endpoint(
                "127.0.0.1", ctrl_port, num_f, timeout_s=10.0, attn_size=num_a,
                local_expert_ids=f_expert_ids[idx], num_experts=num_experts,
            )
        except BaseException as exc:
            errs.append(exc)

    threads = [threading.Thread(target=run_a, args=(i,)) for i in range(num_a)] + [
        threading.Thread(target=run_f, args=(i,)) for i in range(num_f)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
    assert not errs

    expected_map = results[("A", 0)]
    assert expected_map is not None and len(expected_map) == num_experts
    assert all(0 <= r < num_f for r in expected_map)
    for a in range(1, num_a):
        assert results[("A", a)] == expected_map
    for f in range(num_f):
        assert results[("F", f)] == expected_map

    for cp in a_cps + f_cps:
        cp.close()


@pytest.mark.parametrize("has_device_param", [False, True])
def test_sitecustomize_dual_abi_registration(monkeypatch: pytest.MonkeyPatch, has_device_param: bool) -> None:
    """Verify sitecustomize registers XMeshAFDConnector against both v0.32 (2-tuple) & v0.34 (3-tuple)."""
    def _pkg(name: str) -> types.ModuleType:
        m = types.ModuleType(name)
        m.__path__ = []  # type: ignore[attr-defined]
        return m

    pkg = _pkg("afd_plugin")
    cfg = types.ModuleType("afd_plugin.config")
    cfg.SUPPORTED_AFD_CONNECTORS = ("P2pNcclAFDConnector", "DeepEPM2NAFDConnector")
    cfg.DEEPEP_M2N_CONNECTORS = ("DeepEPM2NAFDConnector",)

    val = types.ModuleType("afd_plugin.validation")
    val.DEEPEP_M2N_CONNECTORS = cfg.DEEPEP_M2N_CONNECTORS
    val.GPU_MRV2_CONNECTORS = ("P2pNcclAFDConnector", "DeepEPM2NAFDConnector")
    val.ATTENTION_ROUTING_MODEL_ARCHITECTURES = ("DeepseekV2ForCausalLM",)

    def orig_val(vllm_config, *, expected_role, device_type):
        if getattr(vllm_config.parallel_config, "enable_eplb", False):
            raise RuntimeError("eplb rejected")
        return "ok"

    val.validate_gpu_model_runner_v2_config = orig_val

    factory_mod = types.ModuleType("afd_plugin.connectors.factory")
    registry: dict[str, object] = {}

    class FakeFactory:
        @classmethod
        def register_connector(
            cls,
            name: str,
            module_path: str,
            class_name: str,
            *,
            attention_moe_runner=None,
            attention_moe_device: str = "cuda",
            replace: bool = False,
        ) -> None:
            registry[name] = (module_path, class_name, attention_moe_runner, attention_moe_device)

    if not has_device_param:
        @classmethod
        def register_v032(cls, name: str, module_path: str, class_name: str, *, attention_moe_runner=None, replace: bool = False) -> None:
            registry[name] = (module_path, class_name, attention_moe_runner)

        FakeFactory.register_connector = register_v032  # type: ignore[method-assign]

    factory_mod.AFDConnectorFactory = FakeFactory

    ds2_mod = types.ModuleType("afd_plugin.model_executor.models.deepseek_v2")
    ds2_mod.DEEPEP_M2N_CONNECTORS = cfg.DEEPEP_M2N_CONNECTORS
    ds2_mod.reject_unsupported_features = lambda vc, name, *u: (_ for _ in ()).throw(RuntimeError(f"rejected {u}"))

    for m_name, m_obj in [
        ("afd_plugin", pkg),
        ("afd_plugin.config", cfg),
        ("afd_plugin.validation", val),
        ("afd_plugin.connectors", _pkg("afd_plugin.connectors")),
        ("afd_plugin.connectors.factory", factory_mod),
        ("afd_plugin.model_executor", _pkg("afd_plugin.model_executor")),
        ("afd_plugin.model_executor.models", _pkg("afd_plugin.model_executor.models")),
        ("afd_plugin.model_executor.models.deepseek_v2", ds2_mod),
    ]:
        monkeypatch.setitem(sys.modules, m_name, m_obj)

    monkeypatch.setenv("ENABLE_MTP", "0")
    monkeypatch.setenv("AFD_ALLOW_FFN_EPLB", "1")
    # Remove deepseek_v2 from sys.modules? Wait: importlib.import_module will find it via meta_path or sys.modules
    # Test both pre-imported AND lazy-imported module resolution via a custom finder
    ds2_lazy = types.ModuleType("afd_plugin.model_executor.models.deepseek_v2")
    ds2_lazy.DEEPEP_M2N_CONNECTORS = cfg.DEEPEP_M2N_CONNECTORS
    ds2_lazy._ATTENTION_SHARED_EXPERTS_CONNECTORS = ("CAMAsyncAFDConnector", "DeepEPM2NAFDConnector")
    ds2_lazy.reject_unsupported_features = lambda vc, name, *u: (_ for _ in ()).throw(RuntimeError(f"rejected {u}"))
    monkeypatch.delitem(sys.modules, "afd_plugin.model_executor.models.deepseek_v2", raising=False)

    class _LazyLoader:
        def find_spec(self, fullname, path, target=None):
            if fullname == "afd_plugin.model_executor.models.deepseek_v2":
                import importlib.machinery
                return importlib.machinery.ModuleSpec(fullname, self)
            return None

        def create_module(self, spec):
            return ds2_lazy

        def exec_module(self, module):
            pass

    loader = _LazyLoader()
    monkeypatch.setattr(sys, "meta_path", [loader] + list(sys.meta_path))

    import sitecustomize
    assert sitecustomize.install_xmesh_afd_plugin() is True
    assert "XMeshAFDConnector" in cfg.SUPPORTED_AFD_CONNECTORS
    assert "XMeshAFDConnector" in cfg.DEEPEP_M2N_CONNECTORS
    assert "XMeshAFDConnector" in val.GPU_MRV2_CONNECTORS
    assert "GlmMoeDsaForCausalLM" in val.ATTENTION_ROUTING_MODEL_ARCHITECTURES
    assert "XMeshAFDConnector" in registry
    assert "XMeshAFDConnector" in ds2_lazy.DEEPEP_M2N_CONNECTORS
    assert "XMeshAFDConnector" in ds2_lazy._ATTENTION_SHARED_EXPERTS_CONNECTORS
    dummy_vc = SimpleNamespace(parallel_config=SimpleNamespace(enable_eplb=True))
    assert val.validate_gpu_model_runner_v2_config(dummy_vc, expected_role="ffn", device_type="cuda") == "ok"

    # Also verify ENABLE_MTP=1 bypass
    monkeypatch.setenv("ENABLE_MTP", "1")
    assert sitecustomize.install_xmesh_afd_plugin() is True
    ds2_lazy.reject_unsupported_features(None, "DeepSeek", "speculative decoding")


def test_ep7_sharding_and_roofline_math() -> None:
    seen: list[int] = []
    for r in range(7):
        s, e, _m = harness.determine_ep_expert_range(256, 7, r)
        expected_cnt = 37 if r < 4 else 36
        assert e - s == expected_cnt
        seen.extend(range(s, e))
    assert seen == list(range(256))

    rf = harness.compute_a_node_roofline(
        batch_per_gpu=64, tp_size=8, num_layers=78, attn_compute_ms=12.0, kv_dtype="fp8"
    )
    assert rf["arithmetic_intensity_flop_per_byte"] > 0
    assert rf["achieved_tflops"] > 0
    assert rf["achieved_hbm_gbps"] > 0
    assert "is_memory_bound_on_rocm_memopt_300t" in rf


def test_yaml_shell_and_python_integrity() -> None:
    for py_file in sorted(glob.glob(f"{BRIDGE_DIR}/*.py")):
        py_compile.compile(py_file, doraise=True)

    for sh_file in sorted(glob.glob(f"{BRIDGE_DIR}/*.sh")):
        res = subprocess.run(["bash", "-n", sh_file], capture_output=True, text=True)
        assert res.returncode == 0, f"bash -n failed on {sh_file}: {res.stderr}"

    yaml_files = sorted(glob.glob(f"{MANIFESTS_DIR}/k8s_xmesh_*.yaml"))
    assert len(yaml_files) == 2
    for yf in yaml_files:
        with open(yf, "r", encoding="utf-8") as f:
            docs = list(yaml.safe_load_all(f))
        assert len(docs) == 1
        pod = docs[0]
        assert pod["kind"] == "Pod"
        envs = {e["name"]: e["value"] for e in pod["spec"]["containers"][0]["env"]}
        assert envs.get("ENABLE_DFKV") == "0"
        assert envs.get("XMESH_DEVICES") == "auto"
        assert envs.get("XMESH_RAIL_AFFINITY") == "pcie_1to1"

    with open(f"{BRIDGE_DIR}/start_xmesh_ffn.sh", "r", encoding="utf-8") as f:
        sh_txt = f.read()
    assert "AFD_ALLOW_FFN_EPLB=1" in sh_txt
    assert "--enable-eplb" in sh_txt
    assert r'\"num_redundant_experts\":${NUM_REDUNDANT_EXPERTS}' in sh_txt
    assert 'AUTO_REDUNDANT=0' in sh_txt
    assert '--data-parallel-size "${NUM_FFN_RANKS}"' in sh_txt
    assert 'XMESH_DEVICES="${XMESH_DEVICES:-auto}"' in sh_txt
    assert 'XMESH_RAIL_AFFINITY="${XMESH_RAIL_AFFINITY:-pcie_1to1}"' in sh_txt

    with open(f"{BRIDGE_DIR}/run_real_weight_cross_afd_node.sh", "r", encoding="utf-8") as f:
        rsh_txt = f.read()
    assert 'DEVICES="${DEVICES:-auto}"' in rsh_txt
    assert 'RAIL_AFFINITY="${RAIL_AFFINITY:-pcie_1to1}"' in rsh_txt
    assert '--f-gpus "${F_GPUS}"' in rsh_txt
    assert '--rail-affinity "${RAIL_AFFINITY}"' in rsh_txt
    assert '--local-gpu-id "${i}"' in rsh_txt


def test_connector_non8_slice_local_gpu_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure 4+4=8A (role_rank=4, local_rank=0) resolves physical GPU 0, not role_rank % 8 == 4."""
    from xmesh_afd_connector import _resolve_connector_local_gpu_id

    for var in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(var, raising=False)

    # Unset env: local_rank=0 -> 0 even when role_rank=4
    conn = XMeshAFDConnector(
        4,
        0,
        _make_vllm_cfg(role="attention", num_a=8, num_f=7),
        AFDConfig(role="attention", host="127.0.0.1", port=29555, num_attention_ranks=8, num_ffn_ranks=7),
        4,
    )
    assert conn.resolved_local_gpu_id == 0

    # Multi-GPU visible subset: CUDA_VISIBLE_DEVICES=4,5,6,7 with local_rank=2 -> 6
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7")
    assert _resolve_connector_local_gpu_id(2) == 6
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    # Single-GPU isolated worker: ROCR_VISIBLE_DEVICES=5 with local_rank=0 -> 5
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "5")
    assert _resolve_connector_local_gpu_id(0) == 5


def test_launch_scale_afd_dry_run_1node_and_2node() -> None:
    """Verify launch_scale_afd.sh supports N-node A (8..32A) & 7/8-GPU F (EP7+3 / EP8+0) with invariants."""
    script = f"{BRIDGE_DIR}/launch_scale_afd.sh"

    # 1. --a-nodes 1 --path both --dry-run (8A<->7F, attn-1 strictly untouched, EPLB redundant=3)
    r1 = subprocess.run(
        ["bash", script, "--a-nodes", "1", "--path", "both", "--dry-run"],
        capture_output=True,
        text=True,
    )
    assert r1.returncode == 0, r1.stderr
    assert "1x8 A (8A) <-> 1x7 F (7F)" in r1.stdout
    assert "num_redundant_experts=3" in r1.stdout
    assert "NUM_ATTENTION_RANKS=8" in r1.stdout
    assert "ATTN_DP=1 ATTN_DP_LOCAL=1 ATTN_DP_START_RANK=0 ATTN_TP=8 NUM_ATTENTION_RANKS=8 NUM_FFN_RANKS=7 F_GPUS=7 NUM_REDUNDANT_EXPERTS=3" in r1.stdout
    assert "attn-node-1 untouched" in r1.stdout
    assert "RAIL_AFFINITY=pcie_1to1" in r1.stdout
    assert "ENABLE_DFKV=0" in r1.stdout
    assert "xmesh-runner-1" not in r1.stdout

    # 2. --a-nodes 2 --path both --dry-run (16A<->7F across attn-0 + attn-1 + ffn-0)
    r2 = subprocess.run(
        ["bash", script, "--a-nodes", "2", "--path", "both", "--dry-run"],
        capture_output=True,
        text=True,
    )
    assert r2.returncode == 0, r2.stderr
    assert "2x8 A (16A) <-> 1x7 F (7F)" in r2.stdout
    assert "ATTN_DP=2 ATTN_DP_LOCAL=1 ATTN_DP_START_RANK=1 ATTN_TP=8 NUM_ATTENTION_RANKS=16" in r2.stdout
    assert "RANK_OFFSET=8" in r2.stdout
    assert "xmesh-runner-1" in r2.stdout

    # 2b. --a-nodes 2 --attn-tp 4 --path path1 --dry-run (ATTN_DP=4, ATTN_DP_LOCAL=2, attn-1 dp_start=2)
    r_tp4 = subprocess.run(
        ["bash", script, "--a-nodes", "2", "--attn-tp", "4", "--path", "path1", "--dry-run"],
        capture_output=True,
        text=True,
    )
    assert r_tp4.returncode == 0, r_tp4.stderr
    assert "ATTN_DP=4 ATTN_DP_LOCAL=2 ATTN_DP_START_RANK=0 ATTN_TP=4 NUM_ATTENTION_RANKS=16" in r_tp4.stdout
    assert "ATTN_DP=4 ATTN_DP_LOCAL=2 ATTN_DP_START_RANK=2 ATTN_TP=4 NUM_ATTENTION_RANKS=16" in r_tp4.stdout

    # 2c. 8A<->8F and 16A<->8F on ffn-node-1 (8x CUDA-Accelerator EP8 -> num_redundant_experts=0, pod mode in afd-eval)
    r_8a8f = subprocess.run(
        [
            "bash", script, "--a-nodes", "1", "--f-gpus", "8",
            "--f-node", "ffn-node-1", "--f-mode", "pod",
            "--path", "both", "--dry-run",
        ],
        capture_output=True,
        text=True,
    )
    assert r_8a8f.returncode == 0, r_8a8f.stderr
    assert "1x8 A (8A) <-> 1x8 F (8F)" in r_8a8f.stdout
    assert "mode=pod, ns=afd-eval, pods=glm53-xmesh-ffn-1" in r_8a8f.stdout
    assert "num_redundant_experts=0" in r_8a8f.stdout
    assert "F_GPUS=8 NUM_FFN_RANKS=8" in r_8a8f.stdout
    assert "NUM_REDUNDANT_EXPERTS=0" in r_8a8f.stdout
    assert "RDMA_RES=none" in r_8a8f.stdout
    assert "FFN_HOST_IP=0.0.0.0" in r_8a8f.stdout
    assert "CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7" in r_8a8f.stdout
    assert "glm53-xmesh-ffn-1" in r_8a8f.stdout
    assert "ffn-node-1" in r_8a8f.stdout

    r_16a8f = subprocess.run(
        [
            "bash", script, "--a-nodes", "2", "--f-gpus", "8",
            "--f-node", "ffn-node-1",
            "--path", "both", "--dry-run",
        ],
        capture_output=True,
        text=True,
    )
    assert r_16a8f.returncode == 0, r_16a8f.stderr
    assert "2x8 A (16A) <-> 1x8 F (8F)" in r_16a8f.stdout
    assert "NUM_ATTENTION_RANKS=16 NUM_FFN_RANKS=8" in r_16a8f.stdout
    assert "NUM_REDUNDANT_EXPERTS=0" in r_16a8f.stdout
    assert "mode=pod, ns=afd-eval, pods=glm53-xmesh-ffn-1" in r_16a8f.stdout

    # 2d. Multi-node 32A (4x8 A) <-> 16F (2x8 F) elasticity
    r_32a16f = subprocess.run(
        [
            "bash", script,
            "--a-nodes", "4", "--a-hosts", "n91,n92,n93,n94",
            "--f-nodes", "2", "--f-gpus", "8", "--f-hosts", "b20,b21", "--f-pods", "fpod0,fpod1",
            "--path", "both", "--dry-run",
        ],
        capture_output=True,
        text=True,
    )
    assert r_32a16f.returncode == 0, r_32a16f.stderr
    assert "4x8 A (32A) <-> 2x8 F (16F)" in r_32a16f.stdout
    assert "NUM_ATTENTION_RANKS=32 NUM_FFN_RANKS=16 F_GPUS=8 NUM_REDUNDANT_EXPERTS=0" in r_32a16f.stdout
    assert "RANK_OFFSET=24" in r_32a16f.stdout
    assert "fpod1" in r_32a16f.stdout

    # 3. Reject unsafe --rail-affinity all and ENABLE_DFKV=1
    bad_rail = subprocess.run(
        ["bash", script, "--a-nodes", "1", "--rail-affinity", "all", "--dry-run"],
        capture_output=True,
        text=True,
    )
    assert bad_rail.returncode != 0
    bad_dfkv = subprocess.run(
        ["bash", script, "--a-nodes", "1", "--dry-run"],
        env={**os.environ, "ENABLE_DFKV": "1"},
        capture_output=True,
        text=True,
    )
    assert bad_dfkv.returncode != 0


def test_8a8f_and_16a8f_ep8_zero_redundant_support(tmp_path) -> None:
    """Verify 8xCUDA-Accelerator EP8 (0 redundant experts, 32 experts/rank) & 8A/16A<->8F across harness, connector & xmesh."""
    from xmesh_py import resolve_pcie_affinity_devices

    assert harness.compute_eplb_redundant_experts(256, 7) == 3
    assert harness.compute_eplb_redundant_experts(256, 8) == 0
    assert harness.compute_eplb_redundant_experts(256, 16) == 0

    seen_ep8: list[int] = []
    for r in range(8):
        s, e, e2f = harness.determine_ep_expert_range(256, 8, r)
        assert (e - s) == 32
        seen_ep8.extend(range(s, e))
        assert int(e2f[s]) == r and int(e2f[e - 1]) == r
    assert seen_ep8 == list(range(256))

    ns = harness.parse_args(
        [
            "--role", "F", "--role-rank", "7", "--num-a", "16", "--f-gpus", "8",
            "--f-host", "ffn-node-2", "--f-pod", "glm53-ffn-2", "--model-dir", "/tmp/m",
        ]
    )
    assert ns.num_f == 8 and ns.f_gpus == 8
    assert ns.f_host == "ffn-node-2" and ns.f_pod == "glm53-ffn-2"

    # Verify 8x F-pool local_gpu_id=0..7 resolves all 8 ib7s400p0..7 1:1
    sys_ib = tmp_path / "ib"
    sys_pci = tmp_path / "pci"
    avail = [f"ib7s400p{i}" for i in range(8)]
    gpu_buses: dict[int, str] = {}
    for i in range(8):
        numa = 0 if i < 4 else 1
        ib_pci = sys_pci / f"0000:{30 + i:02x}:00.0"
        ib_pci.mkdir(parents=True)
        (ib_pci / "numa_node").write_text(f"{numa}\n")
        ib_dev = sys_ib / f"ib7s400p{i}"
        ib_dev.mkdir(parents=True)
        (ib_dev / "device").symlink_to(ib_pci)
        gbus = f"0000:{40 + i:02x}:00.0"
        gpci = sys_pci / gbus
        gpci.mkdir(parents=True)
        (gpci / "numa_node").write_text(f"{numa}\n")
        gpu_buses[i] = gbus

    for num_a in (8, 16):
        chosen_f: list[str] = []
        for f_rank in range(8):
            conn = XMeshAFDConnector(
                num_a + f_rank,
                f_rank,
                _make_vllm_cfg(role="ffn", num_a=num_a, num_f=8),
                AFDConfig(
                    role="ffn",
                    host="127.0.0.1",
                    port=29555,
                    num_attention_ranks=num_a,
                    num_ffn_ranks=8,
                    connector_extra_config={"num_experts": 256, "num_redundant_experts": 0, "backend": "mock"},
                ),
                f_rank,
            )
            assert conn.resolved_local_gpu_id == f_rank
            cfg = XMeshConfig(
                role="F",
                role_rank=f_rank,
                num_a=num_a,
                num_f=8,
                devices="auto",
                rail_affinity="pcie_1to1",
                local_gpu_id=conn.resolved_local_gpu_id,
                device=f"cuda:{f_rank}",
            )
            devs, mode, phys = resolve_pcie_affinity_devices(
                cfg, avail, sysfs_ib_dir=str(sys_ib), sysfs_pci_dir=str(sys_pci), gpu_pci_bus_id=gpu_buses[f_rank]
            )
            assert mode == "pcie_1to1" and phys == f_rank and devs == [f"ib7s400p{f_rank}"]
            chosen_f.extend(devs)
        assert sorted(chosen_f) == avail


@pytest.mark.skipif(not HAS_TORCH, reason="requires PyTorch (run inside Linux GPU container)")
def test_connector_16a7f_dbo_roundtrip_accuracy() -> None:
    """Test 16A <-> 7F AFDRoutedExpertsConnector over MockMeshBus with 2 DBO microbatches x 3 layers."""
    num_a, num_f = 16, 7
    hidden, inter, num_experts, top_k = 64, 32, 256, 8
    bus = MockMeshBus()
    layers = [3, 4, 5]

    torch.manual_seed(7)
    all_w13 = {l: torch.randn(num_experts, 2 * inter, hidden, dtype=torch.bfloat16) * 0.05 for l in layers}
    all_w2 = {l: torch.randn(num_experts, hidden, inter, dtype=torch.bfloat16) * 0.05 for l in layers}

    a_conns: list[XMeshAFDConnector] = []
    f_conns: list[XMeshAFDConnector] = []
    for a in range(num_a):
        vcfg = _make_vllm_cfg(
            role="attention", num_a=num_a, num_f=num_f, hidden_size=hidden, num_experts=num_experts, top_k=top_k
        )
        acfg = AFDConfig(
            role="attention",
            host="127.0.0.1",
            port=29555,
            num_attention_ranks=num_a,
            num_ffn_ranks=num_f,
            compute_gate_on_attention=True,
            connector_extra_config=vcfg.additional_config["afd"]["connector_extra_config"],
        )
        c = XMeshAFDConnector(a, 0, vcfg, acfg, a, mock_bus=bus, control_plane_override=types.SimpleNamespace(close=lambda: None))  # type: ignore[arg-type]
        c.init_afd_connector(moe_layer_indices=layers)
        a_conns.append(c)

    f_local_experts: list[dict[int, FFNLocalExperts]] = []
    for f in range(num_f):
        start, end, _ = harness.determine_ep_expert_range(num_experts, num_f, f)
        e_ids = tuple(range(start, end))
        lexp = {
            l: FFNLocalExperts(
                expert_ids=e_ids,
                weights=LocalExpertWeights(w13=all_w13[l][start:end], w2=all_w2[l][start:end]),
            )
            for l in layers
        }
        f_local_experts.append(lexp)
        vcfg = _make_vllm_cfg(
            role="ffn", num_a=num_a, num_f=num_f, hidden_size=hidden, num_experts=num_experts, top_k=top_k
        )
        acfg = AFDConfig(
            role="ffn",
            host="127.0.0.1",
            port=29555,
            num_attention_ranks=num_a,
            num_ffn_ranks=num_f,
            compute_gate_on_attention=True,
            connector_extra_config=vcfg.additional_config["afd"]["connector_extra_config"],
        )
        c = XMeshAFDConnector(num_a + f, 0, vcfg, acfg, f, mock_bus=bus, control_plane_override=types.SimpleNamespace(close=lambda: None))  # type: ignore[arg-type]
        c.init_afd_connector(moe_layer_indices=layers, local_experts=lexp)
        f_conns.append(c)

    inputs_a: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for l in layers:
        for st in (0, 1):
            for a in range(num_a):
                b = 4 if (a + st) % 3 != 0 else 2
                x = torch.randn(b, hidden, dtype=torch.bfloat16) * 0.2
                ids = torch.stack([torch.randperm(num_experts)[:top_k] for _ in range(b)]).to(torch.int32)
                w = torch.rand(b, top_k, dtype=torch.float32)
                w = (w / w.sum(dim=-1, keepdim=True)) * 2.5
                inputs_a[(l, st, a)] = (x, ids, w)

    errors: list[BaseException] = []
    outputs_a: dict[tuple[int, int, int], torch.Tensor] = {}

    def run_a(a_idx: int) -> None:
        try:
            conn = a_conns[a_idx]
            for l in layers:
                for st in (0, 1):
                    x, ids, w = inputs_a[(l, st, a_idx)]
                    ctx = AFDTransferContext(
                        metadata=AFDTransferMetadata.create_attention_metadata(
                            layer_idx=l, stage_idx=st, seq_len=x.shape[0]
                        )
                    )
                    conn.send_attn_output(x, ctx, topk_ids=ids, topk_weights=w)
                for st in (0, 1):
                    x, _, _ = inputs_a[(l, st, a_idx)]
                    out = conn.recv_ffn_output(torch.empty_like(x), ubatch_idx=st, layer_idx=l)
                    outputs_a[(l, st, a_idx)] = out
        except BaseException as exc:
            errors.append(exc)

    def run_f(f_idx: int) -> None:
        try:
            conn = f_conns[f_idx]
            lexp = f_local_experts[f_idx]
            pending: dict[int, tuple[torch.Tensor, AFDTransferContext]] = {}
            for l in layers:
                w = lexp[l].weights
                for st in (0, 1):
                    if st in pending:
                        conn.send_ffn_output(*pending.pop(st))
                    payload = conn.recv_attn_output(ubatch_idx=st)
                    out = conn.run_experts(payload, w)
                    pending[st] = (out, payload.context)
            for st in (0, 1):
                if st in pending:
                    conn.send_ffn_output(*pending.pop(st))
            conn.synchronize_lanes()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=run_a, args=(a,)) for a in range(num_a)] + [
        threading.Thread(target=run_f, args=(f,)) for f in range(num_f)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30.0)
    assert not errors, f"threads failed: {errors}"

    for l in layers:
        w13_l = all_w13[l].float()
        w2_l = all_w2[l].float()
        for st in (0, 1):
            for a in range(num_a):
                x, ids, w = inputs_a[(l, st, a)]
                ref = torch.zeros_like(x, dtype=torch.float32)
                for ti in range(x.shape[0]):
                    for ki in range(top_k):
                        eid = int(ids[ti, ki].item())
                        gu = x[ti : ti + 1].float() @ w13_l[eid].t()
                        act = torch.nn.functional.silu(gu[:, :inter]) * gu[:, inter:]
                        ye = act @ w2_l[eid].t()
                        ref[ti] += ye.squeeze(0) * float(w[ti, ki].item())
                got = outputs_a[(l, st, a)].float()
                max_diff = float((got - ref).abs().max().item())
                assert max_diff < 5e-2, f"mismatch l={l} st={st} a={a}: max_diff={max_diff}"

    for c in a_conns + f_conns:
        c.close()


@pytest.mark.skipif(not HAS_TORCH, reason="requires PyTorch (run inside Linux GPU container)")
def test_nvfp4_unpack_torch() -> None:
    packed = torch.tensor([[0xB2] * 8], dtype=torch.uint8)
    scale = torch.tensor([[2.0]], dtype=torch.float8_e4m3fn)
    alpha = torch.tensor([0.5], dtype=torch.float32)
    out = harness.unpack_nvfp4_to_bf16(packed, scale, alpha)
    assert out.shape == (1, 16)
    assert float(out[0, 0]) == pytest.approx(1.0, abs=1e-2)
    assert float(out[0, 1]) == pytest.approx(-1.5, abs=1e-2)


@pytest.mark.skipif(not HAS_TORCH, reason="requires PyTorch (run inside Linux GPU container)")
def test_dequant_block128_fp8_nonsquare_torch() -> None:
    """Verify non-square FP8 block-128 weights (e.g. q_b_proj [16384, 2048], kv_a [576, 6144])."""
    for n, k in ((16384, 2048), (576, 6144), (1536, 6144)):
        sn = (n + 127) // 128
        sk = (k + 127) // 128
        w = torch.ones((n, k), dtype=torch.float32)
        s = torch.arange(sn * sk, dtype=torch.float32).reshape(sn, sk) + 1.0
        out = harness.dequant_block128_fp8(w, s)
        assert out.shape == (n, k)
        assert float(out[0, 0]) == pytest.approx(float(s[0, 0]), rel=1e-2)
        assert float(out[127, 127]) == pytest.approx(float(s[0, 0]), rel=1e-2)
        if n > 128 and k > 128:
            assert float(out[128, 128]) == pytest.approx(float(s[1, 1]), rel=1e-2)
        assert float(out[n - 1, k - 1]) == pytest.approx(float(s[sn - 1, sk - 1]), rel=1e-2)


@pytest.mark.skipif(not HAS_TORCH, reason="requires PyTorch (run inside Linux GPU container)")
def test_harness_75layer_1_2_3_microbatch_gate0_and_roofline() -> None:
    num_a, num_f = 2, 7
    num_layers = 78
    first_k_dense = 3
    batch = 6
    bus = MockMeshBus()

    a_runners = [
        harness.AttentionPoolRunner(
            model_dir="",
            device=torch.device("cpu"),
            tp_size=1,
            tp_rank=0,
            num_layers=num_layers,
            first_k_dense=first_k_dense,
            synthetic_weights=True,
            seed=100 + a,
        )
        for a in range(num_a)
    ]
    f_runners = [
        harness.FFNPoolRunner(
            model_dir="",
            device=torch.device("cpu"),
            ep_size=num_f,
            ep_rank=f,
            first_k_dense=first_k_dense,
            num_layers=num_layers,
            synthetic_weights=True,
            seed=200,
        )
        for f in range(num_f)
    ]
    assert f_runners[0].memory_report["num_moe_layers"] == 75
    assert f_runners[0].memory_report["kv_cache_gib"] == 0.0

    _, _, e2f = harness.determine_ep_expert_range(harness.GLM53_NUM_EXPERTS, num_f, 0)

    def _make_comm(role: str, rank: int) -> XMeshCommunicator:
        return XMeshCommunicator(
            XMeshConfig(
                role=role,
                role_rank=rank,
                num_a=num_a,
                num_f=num_f,
                hidden_size=harness.GLM53_HIDDEN_SIZE,
                meta_ints_per_token=1 + 2 * harness.GLM53_TOP_K,
                max_tokens_per_peer=64,
                max_microbatches=3,
                device="cpu",
                backend="mock",
            ),
            mock_bus=bus,
        )

    a_comms = [_make_comm("A", a) for a in range(num_a)]
    f_comms = [_make_comm("F", f) for f in range(num_f)]

    try:
        for stages in (1, 2, 3):
            a_outs: dict[int, torch.Tensor] = {}
            errs: list[BaseException] = []

            def run_a(idx: int) -> None:
                try:
                    out, total_ms, attn_ms = harness.run_step_a(
                        a_comms[idx], a_runners[idx], e2f, num_f, batch, stages, num_layers, first_k_dense, seed=55 + idx
                    )
                    a_outs[idx] = out
                    assert total_ms > 0.0 and attn_ms > 0.0
                except BaseException as exc:
                    errs.append(exc)

            def run_f(idx: int) -> None:
                try:
                    f_ms = harness.run_step_f(f_comms[idx], f_runners[idx], stages, num_layers, first_k_dense)
                    assert f_ms > 0.0
                except BaseException as exc:
                    errs.append(exc)

            threads = [threading.Thread(target=run_a, args=(i,)) for i in range(num_a)] + [
                threading.Thread(target=run_f, args=(i,)) for i in range(num_f)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=60.0)
            assert not errs, f"stages={stages} errors: {errs}"

            if stages == 3:
                ref0 = harness.run_gate0_local_reference(
                    a_runners[0], f_runners, batch, num_layers, first_k_dense, seed=55
                )
                g0 = harness.gate0_compare(a_outs[0], ref0)
                assert g0["gate0_pass"] is True, f"Gate 0 failed: {g0}"
                assert g0["cosine_similarity"] >= 0.999
    finally:
        for c in a_comms + f_comms:
            c.close()
