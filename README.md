# Cross-Vendor Heterogeneous Disaggregated Inference & AFD (`AFD`)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

跨厂商异构分离推理与 Attention-FFN Disaggregation（AFD）全栈开源实现，涵盖 **跨厂 FP8 KV 格式转换 Overlay**、**动态溢出与加权调度路由**、**纯 C++17 `libibverbs` 无锁 Graph Proxy 数据面引擎 (`xmesh`)**、**零同步静态 GPU 融合算子 (`kernels`)** 以及 **多架构 AFD 推理连接器 (`bridge`)**。

> **设计原则**：零专有集合通信库依赖（绕开单厂商 NCCL/RCCL 跨厂不兼容）、无侵入式挂载（无需魔改上游推理镜像）、支持 `ROCm-Accelerator`（Attention / Prefill 池）与 `CUDA-Accelerator`（`FP4-Engine` / `FP8-Engine` FFN / Decode 池）协同推理。

---

## 1. 整体架构（Architecture Overview）

```
+-----------------------------------------------------------------------+
|                       Client / OpenAI API Gateway                     |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|  routing/ : Weighted LB & Dynamic Overflow Proxy (PD / AFD / Direct)  |
+-------------------+-----------------------------------+---------------+
                    |                                   |
        Prefill / Attention Pool                Decode / FFN Pool
   (ROCm-Accelerator, FP8-Engine)         (CUDA-Accelerator, FP4-Engine)
+-------------------+-------------------+   +-----------+---------------+
|  bridge/ : XMeshAFDConnectorV2        |   | bridge/ : XMeshAFDConnectorV2
|            Lookahead t+1 & Watchdog   |   |            EPLBSyncManager |
|  kernels/: Zero-Sync Graph Pack/Attn  |   | kernels/: Static Unpack/Perm
|  xmesh/  : C++17 Lock-Free Graph Proxy|<=>| xmesh/  : FP8 Blk128 Wire |
|            (PCIe 1:1 + 50ms Watchdog) |IB |           (-48.4% Bytes)  |
+-------------------+-------------------+   +---------------------------+
                    |
                    v
+-----------------------------------------------------------------------+
|  L3 KV Cache (MultiConnector: MooncakeConnector + L3 Store / LMCache) |
+-----------------------------------------------------------------------+
```

### 核心技术演进（Milestones）

1. **R1 — Cross-Vendor FP8 KV Overlay (`overlay/`)**
   - 解决 `ROCm-Accelerator`（`fp8_e4m3fnuz` + `16x16 SHUFFLE` 布局）与 `CUDA-Accelerator`（`fp8_e4m3fn` + `NORMAL` 布局）之间 RDMA 传输后的二进制 KV 格式对齐问题。
   - 提供 `gate0_cross_vendor_verify.py` 进行端到端数值一致性（Gate 0）验收。
2. **R2 — Batched Async Overlay v2, Dynamic Overflow Proxy & L3 Cache (`overlay/`, `routing/`)**
   - `mooncake_cross_vendor_overlay_v2.py`：全层批处理异步 Triton Kernel，消除逐层 Launch 与 H2D 索引拷贝开销。
   - `mooncake_cross_vendor_reverse_overlay.py` & `mooncake_cross_vendor_pull_adapter.py`：支持双向异构 PD（`CUDA -> ROCm` 反向 Overlay 与跨版本 Pull 模式）。
   - `exp5_dynamic_proxy.py` & `scheme_b_dp7_pd_proxy.py`：基于排队/在途负载的动态溢出代理与 DP-aware 路由。
   - `MultiConnector` 幂等兼容：支持叠加外部 L3 KV 缓存实现热前缀跨节点复用。
3. **R3 — `xmesh-ibverbs` C++17 RDMA Engine & `XMeshAFDConnector` (`xmesh/`, `bridge/`)**
   - 纯 C++17 `libibverbs` 多轨 RDMA 引擎（`RDMA_WRITE_WITH_IMM` + GPUDirect / Pinned-Host 自动探测回退 + `pcie_1to1` 亲和绑定消除跨 NUMA P2P DMA）。
   - 轻量级 TCP/IPoIB 控制面 `XMeshAFDControlPlane` 与双端 ABI 兼容注入（`bridge/sitecustomize.py`）。
4. **R4 — Multi-Node Scaling & Weighted Least-Inflight LB (`routing/direct_lb.py`, `routing/scripts/`)**
   - 多节点 `pcie_1to1` 扩展启动脚本与按算力权重分配的 `WeightedDecodeLB` 负载均衡器。
5. **R5 — AFD v2 Graph-Native Engine, FP8 Wire Compression & Multi-Arch (`xmesh/`, `kernels/`, `bridge/`)**
   - **M1（无锁 C++ Graph Proxy + 零同步静态融合核）**：`xmesh_start_graph_proxy` 绑核轮询 `xmesh_doorbell_slot_t` / `xmesh_recv_ready_slot_t`，配合 `kernels/xmesh_graph_kernels.py`（Triton + PyTorch + NumPy 三重实现，零 `torch.nonzero` / `.item()` / `argsort`）实现全图 `CUDAGraph` / `HIPGraph` 捕获与零拷贝 Paged Decode Attention。
   - **M2（FP8 Blockwise-128 线协议与微批硬件重叠）**：`XMESH_WIRE_FP8_BLK128` 直接按 IEEE `fp8_e4m3fn` + block-128 scale 传输激活（Dispatch/Combine 线负载分别降低 `48.2%` / `48.4%`），结合 `IBV_SEND_INLINE`、链式 `ibv_post_send`、双流 `S=2` 重叠与 `Lookahead t+1` 后台控制面预发。
   - **M3（动态路由热切换与流隔离）**：`EPLBSyncManager` 基于专家命中直方图通过 `route_epoch` 在步间边界原子切换 GPU LUT，`AKVReceiveStreamIsolator` 隔离 KV 接收流。
   - **M4（亚 50ms 看门狗与故障隔离）**：C++ 侧 `watchdog_timeout_ms` 超时与 `IBV_EVENT_PORT_ERR/QP_FATAL` 异步检测主动写入错误码并唤醒 `ready_seq` 防 GPU 死锁；`CellHealthWatchdog` 支持无状态 FFN 池热备切换保活 Attention KV 缓存。
   - **多架构抽象层（`bridge/model_adapters.py`）**：原生支持 5 类代表性大模型架构及 HF `config.json` 自动识别：
     - `glm53_mla_dsa`（MLA + DSA Indexer + Dense/MoE）
     - `deepseek_v3_mla`（MLA + Dense/MoE）
     - `qwen3_235b_gqa`（标准 GQA + 全 MoE）
     - `mixtral_llama4_gqa`（GQA + 交替 Dense/MoE）
     - `hybrid_kda_moe`（混合线性注意力/SSM + 全注意力 + MoE，显式分离 KV Cache 与固定尺寸 Recurrent State 账本）

6. **R6/R7 — Whole-Step Single-Graph (`S=1`, 128-Slot Ring Doorbell) & End-to-End `vllm serve` + `MTP-4` (`xmesh/`, `kernels/`, `bridge/e2e/`)**
   - **整步单图捕获与 128 槽环形门铃 (`xmesh/`, `kernels/`, `bridge/afd_v2_fused_bench.py`)**：将逐层 75 图收束为单微批整步单张 Graph，配合 `xmesh_prewarm_proxy_slot_tensors` 全槽预建与 `xmesh_prewarm_triton_kernels` 预热、Mapped-Host GPU 门铃及 `scope="sys"` 探测回退，消除异构端图捕获挂起。
   - **端到端 `vllm serve` 双端图捕获 + `MTP-4` (`bridge/xmesh_afd_connector_v2.py`, `bridge/sitecustomize.py`, `bridge/e2e/`)**：移除图捕获内 `torch.tensor()` 同步、扩展静态 GPU 缓冲区与 `60s` 看门狗非零错码硬拦截，支持 `v0.32` / `v0.34` 双端 ABI、`MTP` 投机解码多步步长及 PD+AFD / 动态早溢出协同代理。

7. **R8 — Attention `DP8/16×TP1` & Cross-Version Mooncake Compat (`bridge/`, `overlay/mooncake_cross_version_compat.py`, `bridge/e2e/run_r8_e2e.sh`)**
   - **Attention 侧 `DP8/16×TP1` 并发扩容 (`bridge/e2e/start_a_vllm.sh`, `bridge/xmesh_afd_connector_v2.py`)**：消除 `TP=8` 下 8 份 KV 副本冗余，扩展 `_static_f_u_cap` 上限并统一 `DP=8/16, TP=1` 下 FFN CUDAGraph key (`[B]*8`/`[B]*16`) 与 1:1 PCIe IB 亲和绑定。
   - **跨大版本 Mooncake 协议兼容垫片 (`overlay/mooncake_cross_version_compat.py`, `bridge/sitecustomize.py`)**：独立于 `afd_plugin` 在入口激活，拦截旧版 Producer 缺失 `_decode_heartbeat` 导致的 `MooncakeLeaseHeartbeat` 异常并自动挂载 `pull_adapter` + 反向 FP8 格式转换，打通跨版本跨厂商 `1P -> 16A <-> 8F` 推理链路。

8. **R9 — Software Gap Closure, Non-Blocking `reverse_overlay_v2`, `G×DP8` Mux & 40–56 GPU Cell (`bridge/`, `overlay/`, `xmesh/`, `manifests/cell_40_56gpu/`)**
   - **Safe AITER Blockscale GEMM Tuner (`bridge/e2e/tune_aiter_a8w8_dp_tp1_safe.py`)**：子进程隔离 + `VAR_KEYWORD` 显式参数传递 + 端到端分发校验，零 GPU 故障补齐 `DP×TP1` 调优表。
   - **ROCm GPU 原地 Draft Decode Metadata 更新 (`bridge/rocm_mla_sparse_inplace_update.py`)**：针对长上下文启用 `persistent_reuse_2k` 复用 `work_meta_data` 并纯 GPU `cumsum` 原地更新 `paged_kv_indptr`，消除主机侧重建告警。
   - **异步 `reverse_overlay_v2` (`overlay/mooncake_cross_vendor_reverse_overlay_v2.py`)**：Mode A 高优先级异步流 + 非阻塞 `Event.query()`（Decode 主线程零 `synchronize()`）与 Mode B Producer 预转换。
   - **`G×独立 DP8` Mux 与 `40–56` 卡 Cell 模板 (`xmesh/`, `bridge/xmesh_afd_connector_v2.py`, `manifests/cell_40_56gpu/`)**：`IndependentAGroupControlMux` + `xmesh` 按组 `a_ranks` 隔离消除跨机 GLOO 栅栏，并沉淀 `4×/6× DP8 + 1× 8F` Cell 模板与统一 `vLLM >= 0.34.0 / mooncake >= 0.3.14` 基线。

9. **R10 — Phase 2: Two-State PLL Layer Coalescing, Hot-Path Fusion & ROCm `S=2` DBO Isolation (`xmesh/`, `kernels/`, `bridge/`, `tests/`)**
   - **P0-1 两态 PLL 层内跨组汇聚 (`xmesh/`, `bridge/layer_coalescing_mux.py`)**：C++ `active_attn_group_mask` (64-bit) 与 `xmesh_set_dispatch_hold` 配合 `LayerCoalescingControlMux` 两态锁相环（失相 `35ms` 捕相 + 冷却退避，锁相后回落 `4ms` 短窗跟踪），消除异组 `+39.5ms` TDM 串行惩罚并使峰值翻倍。
   - **P0-2 热路径融合清零 (`kernels/xmesh_graph_kernels.py`, `bridge/xmesh_afd_connector_v2.py`)**：静态 `_static_a_t2p` 消除 Attention 侧每层动态张量分配，F 侧融合 Triton 核 `xmesh_f_reduce_and_pack_combine` 一步完成按槽掩码归约与 BF16/FP8_BLK128 打包直写发送环，清零 750+ 冗余核。
   - **ROCm `S=2` DBO `topk_indices_buffer` 隔离守卫与零死锁握手 (`bridge/sitecustomize.py`, `bridge/xmesh_afd_connector.py`, `bridge/rocm_mla_sparse_inplace_update.py`)**：新增 per-ubatch 影子缓冲隔离与 Fail-Safe 阻断守卫、修复启动握手 5s 超时重连 `CLOSE_WAIT` 泄漏及 DP-aligned eager fallback 越界缺陷。

10. **R11 — Six-Bottleneck Breakthrough: EP-Tight `m_max`, Adaptive `MTP-4/2/1`, `dispatch_hold` Single-Supergroup Fix & `128K` Long-Context Support (`xmesh/`, `kernels/`, `bridge/`, `tests/`)**
    - **EP-Aware Tight `m_max` (`bridge/xmesh_afd_connector_v2.py`, `kernels/xmesh_graph_kernels.py`)**：按 `EP` 感知紧致上界 `m_max = ceil(u_max * top_k / ffn_size * skew_factor)`（默认 `skew=2.5×`）消除 `8×` 过填充与在线量化废流量，实测 `0` 溢出并砍掉 `-10.2~-21.9ms` ITL。
    - **自适应投机调度 (`bridge/adaptive_mtp_controller.py`, `bridge/sitecustomize.py`)**：内置基于并发与置信度门限的 `MTP-4 ↔ MTP-2 ↔ MTP-1` 动态切换与提前截断策略，兼顾低并发 `<30ms` 与高并发峰值。
    - **`dispatch_hold` 单超组原子守卫与 Lookahead `t+1` / Per-MB 掩码 (`bridge/layer_coalescing_mux.py`, `xmesh/xmesh_ibverbs.{h,cpp}`)**：单超组模式无条件强制 `use_hold=True` 彻底根治 `0x1↔0x3`/`0x2↔0x3` 切换窗口 `ready_seq` 失步（含回归单测 `test_08`）；新增 C++ 64-bit Per-MB 分组掩码与 `CoalescedSupergroupScheduler` 双超组 Ping-Pong 调度。
    - **A 侧融合尾核、连接池加固与 `128K` 编排 (`kernels/xmesh_graph_kernels.py`, `bridge/e2e/pd_proxy.py`, `bridge/e2e/run_r11_e2e.sh`)**：新增 A 侧 `shared_experts` + FP8 量化打包与 Combine 融合核、`pd_proxy` keepalive 自动重试与 `128K` 长上下文启动模板。

11. **R12 — FastAFD-Inspired Direct K-way NVFP4 MegaMoE & Single-Group Lookahead `t+1` Fix (`bridge/`, `bridge/e2e/`, `tests/`)**
    - **Direct K-way NVFP4 MegaMoE (`bridge/xmesh_afd_connector_v2.py`, `bridge/e2e/start_f_vllm.sh`)**：通过 `XMESH_F_DIRECT_KWAY_MOE=1` + `XMESH_F_DIRECT_KWAY_MAX_U` 阈值守卫，在 F 侧直接以 `xmesh_f_unpack_direct` 输出 `[U_max, H]` + `[U_max, K]` 喂入融合分组矩阵乘，配合 CUDA Graph 捕获安全静态工作区与 `xmesh_f_pack_combine_direct` 彻底省去 Stage-2 展开、排序与归约开销。
    - **单组 Lookahead `t+1` 控制面双读竞态修复 (`bridge/xmesh_afd_connector_v2.py`, `tests/test_r12_fastafd_direct_kway.py`)**：覆写 `XMeshAFDControlPlaneV2.send_dp_metadata_list()` / `recv_dp_metadata_list()`，在单 Attention 组启用 `LookaheadT1Coordinator` 时确保收发线程为唯一套接字读写者，并在 Warmup / 图捕获同步帧上严格 Flush 保序，消除双读 Framing 破坏。

12. **R13 — `FLASHINFER_CUTEDSL` Direct K-way FP4 Backend, Multi-Group `max_u=1536` Unlock & Zero-Overhead 6-Bucket Profiler (`xmesh/`, `bridge/`, `tests/`)**
    - **Direct K-way `FLASHINFER_CUTEDSL` 融合后端 (`bridge/xmesh_afd_connector_v2.py`)**：在 Direct K-way 路径原生接入 `flashinfer_cute_dsl_fused_moe_nvfp4`（配合 `is_sf_swizzled_layout=False` 与 `num_experts = E_local + 1` 哨兵零输出语义，零额外 workspace 显存分配），显著压缩 F 侧 MoE 算子延迟并将单步总 ITL 与 P95 TPOT 大幅下压。
    - **多组汇聚 `direct_kway_max_u` 默认上限提升 (`512 -> 1536`)**：消除多 Attention 组层内汇聚在大并发下触发 `u_max > 512` 悄悄回退至 `K×` 展开路径的 5× FFN 性能悬崖，在高并发 `2:1` 跨组场景下实现显著全卡扩展收益。
    - **C++17 无锁代理 6 桶微秒级剖析器 (`xmesh/xmesh_ibverbs.cpp`)**：新增按需开关 `XMESH_PROFILE_BREAKDOWN=1`（默认关闭零开销），在代理线程内零锁采样输出 `A_attn / A_rtt / A_comb_skew / A_interstep / F_comp / F_wait / F_disp_skew / ib_post` 全链路耗时闭合数据。

13. **R14 — AFD-RSI v1 Five-Track Self-Evolving Inference Stack (`autokernel/`, `routing/`, `bridge/`, `rsi_harness/`, `bench/afd_rsi_bench/`)**
    - **Track A (`autokernel/`)**：构建 5 阶段正确性校验链（Smoke / 13 档 Shape Sweep / 极端数值稳定 / 5× 比特确定性 / CUDAGraph 零同步边际用例）与 `xmesh_f_unpack_direct_to_nvfp4` 一步融合核（跳过 BF16 中间写回与独立量化核，`U=128..1536` 全尺寸提速）。
    - **Track B (`routing/evolving_pa_planner.py`)**：落地对称 P/A Worker 与在线规划代理 `OnlinePAPlanner`（500ms Prometheus 遥测 + `PREFILL_BURST / BALANCED / DECODE_HEAVY` 三态原地切换 + Agent 前缀亲和与负载溢出），破解固定 P/A 切分下的长输入投喂饥饿墙。
    - **Track C (`rsi_harness/`)**：将 InferRSI 双环方法论工程化为可执行冻结 Harness（零依赖 YAML/JSON 规格、启动前强契约校验 `PreFlightContractChecker`、三态裁决 `PASS/FAIL/INCONCLUSIVE`、配对 AB/BA 精确符号检验置信区间与带 `revisit_when` 的不可变 `ledger.jsonl`）。
    - **Track D (`bridge/hot_reload_manager.py`, `bridge/xmesh_afd_connector_v2.py`)**：借鉴 State/Logic 解耦设计实现 Rungs 0–3 纪元对齐两阶段事务热更新（常驻 HBM 权重/KV/RDMA QP 零释放，参数/代理策略/融合核模块秒级热换与故障零残留原子回滚）。
    - **Track E (`bench/afd_rsi_bench/`)**：提供 12 任务三赛道（Day-0 架构适配 / 算子与调度优化 / 真实生产回归修复）Pier 兼容长程 RSI 评测基准与自动化记分器。

---

## 2. 仓库目录结构（Repository Layout）

```text
AFD/
├── LICENSE                 # Apache-2.0 License
├── README.md               # Project overview & quickstart
├── xmesh/                  # C++17 libibverbs RDMA + lock-free Graph Proxy & Python bindings
├── kernels/                # CUDAGraph/HIPGraph-safe static GPU pack/unpack & FP8 wire kernels
├── bridge/                 # XMeshAFDConnector v1/v2, multi-arch adapters, EPLB, Watchdog, bench & e2e/
├── overlay/                # Cross-vendor FP8 KV layout/dtype overlay & Gate 0 verifier
├── routing/                # Dynamic overflow proxy, DP-aware proxy & weighted LB
├── manifests/              # Parameterized Kubernetes YAML templates
├── docs/                   # Technical deep-dives (Dual-ABI, P1 unlock, L3 isolation)
└── tests/                  # Unit & integration test suite (CPU/Mock & GPU)
```

---

## 3. 快速开始（Quick Start）

### 3.1 编译 `xmesh` 共享库与运行单元测试

```bash
# 1. 编译 C++17 libibverbs 数据面引擎（Linux 环境需安装 libibverbs-dev）
make -C xmesh all

# 2. 运行 C++ v2 Graph Proxy & Watchdog 单测
make -C xmesh test_graph_proxy

# 3. 运行 Python 单元测试（支持 CPU Mock 模式）
python3 -m unittest discover -s tests -p "test_xmesh_unit.py" -v
python3 tests/test_graph_kernels.py -v
python3 tests/test_bridge_v2_unit.py
pytest -q tests/test_bridge_unit.py
```

### 3.2 参数化环境变量配置

部署前请根据实际集群配置导出以下环境变量（模板严禁硬编码内网 IP 或个人路径）：

```bash
export MODEL_DIR="/path/to/models"
export MODEL_DIR_ATTN="${MODEL_DIR}/GLM-5.3"
export MODEL_DIR_FFN="${MODEL_DIR}/GLM-5.3-NVFP4"
export COORD_HOST="<ip-or-hostname-of-coordinator>"
export IB_DEVICES="mlx5_0,mlx5_1,mlx5_2,mlx5_3"
export IMAGE_REGISTRY="<your-container-registry>"
```

### 3.3 多架构融合评测与弹性干跑（Bench & Dry-Run）

```bash
# 预览多节点 Attention <-> FFN 拓扑与 EPLB 配置（不触碰集群）
bash bridge/launch_scale_afd.sh --a-nodes 2 --f-gpus 8 --path both --dry-run

# 查看 v2 多架构融合评测 Harness CLI 参数（支持 glm53_mla_dsa / deepseek_v3_mla / qwen3_235b_gqa / mixtral_llama4_gqa / hybrid_kda_moe）
python3 bridge/afd_v2_fused_bench.py --help
```

---

## 4. 延伸技术文档（Documentation）

- [Dual-ABI 审计与 `XMeshAFDConnector` 桥接架构](docs/dual-abi-audit.md)
- [AFD FP8 Payload 解锁与 Speculative Decoding 对齐指南](docs/afd-p1-unlock.md)
- [L3 KV Cache (`MultiConnector`) 与跨厂商 Keyspace 隔离指南](docs/dfkv-l3-integration.md)

---

## 5. License

本项目采用 [Apache License 2.0](LICENSE) 开源。
