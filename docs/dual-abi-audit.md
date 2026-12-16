# 双端 `afd-plugin` 源码级接口对账与跨厂 ABI 审计报告 (`ffn-0` CUDA v0.32.0 vs `attn-0/attn-1` ROCm v0.34.0)

> **审计时间**：2026-12-15  
> **审计范围（100% 实盘只读源码核验）**：
> - **NVIDIA CUDA-Accelerator 端（`cuda-ffn-0`, `vllm==0.32.0`）**：容器 `afd-ffn/glm53-afd-stage0-ffn-0` 内 `/workspace/afd/afd-plugin/afd_plugin/` 及 `/models/GLM-5.3-NVFP4/config.json`
> - **AMD ROCm-Accelerator 端（`rocm-attn-0/attn-1`, `vllm==0.34.0+rocm100`）**：GPFS Wheel `/opt/afd/vllm_afd_plugin.whl` 及 `/models/GLM-5.3/config.json`

---

## 一、核心结论先行

1. **Connector 底层抽象契约 (`AFDConnectorBase` / `AFDRoutedExpertsConnector` / `AFDControlPayload`) 在两端 100% 同源一致**：`connectors/base.py`（428 行）与 `connectors/metadata.py`（544 行）方法签名、Control Plane JSON 线协议（`encode_control_payload` / `decode_control_payload`）及 `AFDRoutedExpertsConnector` 扩展完全兼容，为跨厂 `XMeshAFDConnector` 提供了统一的插件基类。
2. **存在 5 处必须桥接或绕过的双端 ABI / 模型包装差异**（详见 §三–§五）：
   - **差异 1（最大分叉 — `GlmMoeDsaForCausalLM` 模型包装路由完全不同）**：`ffn-0` (`v0.32.0`) 将其映射到 `deepseek_v32.py`（强制 `DeepEPM2N` + `compute_gate_on_attention=True` + Attention 跑 3 层 Dense + Shared Experts + Gate/TopK + FFN 仅跑 **75 层 `layers.3..77`** 路由专家）；而 `attn-0/attn-1` (`v0.34.0` ROCm) **不存在 `deepseek_v32.py` 与 `nvfp4_experts.py`**，映射到 `deepseek_v2.py`（`sends_routes=False` 时 Attention 不建 `shared_experts` 且会将 Dense `0..2` 也发给 FFN 跑 **78 层**）。
   - **差异 2（`AFDConnectorFactory` 与 `SUPPORTED_AFD_CONNECTORS` 注册表签名不同）**：`ffn-0` 的 `_ConnectorRegistration` 为 2 元组、`get_attention_moe_runner(name)` 1 参；`attn-0/attn-1` 为 3 元组（增加 `attention_moe_device`）、`get_attention_moe_runner(name, device_type="cuda")` 2 参；且两端 `config.py` / `validation.py` 硬编码枚举了允许的 connector 名称。
   - **差异 3（`AFDDeepseekV2Model` 在 ROCm 上硬拦截 MTP）**：ROCm wheel `deepseek_v2.py:448-451` 硬编码 `reject_unsupported_features(vllm_config, "DeepSeek", "speculative decoding", "LoRA")`；`ffn-0` `deepseek_v32.py` 允许 Attention 侧开启 MTP，但禁止 FFN 侧传入 `--speculative-config`。
   - **差异 4（`GLM-5.3` FP8 vs NVFP4 权重与专家整除约束）**：两端模型结构同为 **78 主层（Layers `0..2` Dense + Layers `3..77` 75 层 Sparse MoE）+ 1 MTP 层（Layer `78`）**、`n_routed_experts = 256`、`num_experts_per_tok = 8`、`hidden_size = 6144`、`moe_intermediate_size = 2048`。`ffn-0` 为 **7 卡 CUDA-Accelerator**，因 `256 % 7 = 4 != 0`，**EP7 必须启用 EPLB 冗余专家 `num_redundant_experts = 3`**（`256 + 3 = 259 = 7 × 37` 专家/卡），且 `self_attn` / `layers.0..2` / `mlp.gate` / `mlp.shared_experts` / `layers.78` 在 `GLM-5.3-NVFP4` 中均为 BF16，仅 75 层 MoE 路由专家为 ModelOpt NVFP4 (`W4A4`)。
   - **差异 5（Microbatch `num_afd_stages` 限制）**：两端原生 `GPUModelRunnerV2` + `UBatchRunner` 仅支持 **`num_ubatches = 2`（DBO Ping-Pong）**（`validation.py:MRV2_NUM_UBATCHES = 2`），且 `ffn-0` `deepseek_v32.py:88-98` 禁止预填充阶段开 DBO（`dbo_prefill_token_threshold > max_num_batched_tokens`）。**3-Microbatch 流水线**必须在独立真权重 Harness（路径 2）或扩展级联队列中实测验证。

---

## 二、`AFDConnectorBase` 与 `AFDRoutedExpertsConnector` 接口对账

### 2.1 基类契约（`afd_plugin/connectors/base.py`，双端完全一致）

| 接口类别 | 方法 / 属性签名 | 调用方与语义 | `ffn-0` vs `attn-0/attn-1` |
|---|---|---|---|
| **类属性** | `control_plane: AFDControlPlane \| None`<br>`attn_size: int`, `ffn_size: int` | `AFDAttentionModelRunnerV2` 与 `GPUFFNModelRunner` 均强断言 `control_plane is not None` | 完全一致 |
| **配置解析** | `@classmethod parse_extra_config(cls, raw) -> ConnectorExtraInfo` | 解析 `additional_config["afd"]["connector_extra_config"]` | 完全一致 |
| **构造** | `__init__(self, rank, local_rank, vllm_config, afd_config, role_rank)` | `role_rank` 由 `resolve_role_rank()` 按 `(dp * pcp + pcp_rank) * tp + tp_rank` 计算 | 完全一致 |
| **生命周期** | `init_afd_connector(self) -> None`<br>`close(self) -> None`<br>`is_initialized -> bool`<br>`attention_step()`, `ffn_session()` | Attention 在 `load_model()` 后调用；FFN 在 `initialize_from_config()` 后调用并起后台线程 | 完全一致 |
| **Attention 数据面** | `send_attn_output(hidden_states, context: AFDTransferContext, **kwargs)`<br>`recv_ffn_output(ref_tensor, ubatch_idx=0, **kwargs) -> Tensor` | Per-layer 调用；`kwargs` 可携带 `router_logits`、`topk_ids`、`topk_weights`、`input_ids` | 完全一致 |
| **FFN 数据面** | `recv_attn_output(ubatch_idx=0, **kwargs) -> AFDA2FTransferPayload`<br>`send_ffn_output(ffn_output, context: AFDTransferContext, **kwargs)` | Per-layer 调用；`kwargs` 可携带 `routing_spec`、`recv_routing`、`recv_input_ids` | 完全一致 |
| **Routed Experts 扩展** (`AFDRoutedExpertsConnector`) | `init_afd_connector(*, moe_layer_indices=None, local_experts=None)`<br>`run_experts(payload: AFDA2FTransferPayload, weights: LocalExpertWeights) -> Tensor`<br>`synchronize_lanes()` | 由 `GPUFFNRoutedExpertsModelRunner` 调用；Attention 算 Gate+TopK，FFN 仅执行本地专家计算 | 完全一致 |

### 2.2 控制面协议（`AFDControlPlane` & `AFDControlPayload`，`connectors/metadata.py:122-446`）

- `AFDControlPayload` 包含：`dp_metadata_list: dict[int, AFDDPMetadata]`（按 `stage_idx` 映射每 DP rank 的 `num_tokens_across_dp_cpu` 和 `max_tokens_across_dp_cpu`）、`is_graph_capturing`、`is_warmup`、`is_graph_replaying`、`is_profile`。
- 线格式 `encode_control_payload` / `decode_control_payload` 使用标准 JSON UTF-8 字节流（无 PyTorch/vLLM 私有类序列化依赖），**双端 100% 字节级互通**。
- 原生 `P2pNcclAFDControlPlane` 依赖 PyTorch NCCL `ProcessGroup`，跨 NVIDIA/AMD 不可用；`XMeshAFDConnector` 应以轻量化 **TCP / IPoIB Socket (`198.51.100.{11,12,19}`)** 实现 `XMeshAFDControlPlane`，直接复用 `encode_control_payload` / `decode_control_payload`。

### 2.3 `AFDConnectorFactory` 与校验白名单差异（`sitecustomize` 必补点）

| 文件 | `ffn-0` (`vllm 0.32.0`) | `attn-0/attn-1` (`vllm 0.34.0` ROCm) | `XMeshAFDConnector` 适配要求 |
|---|---|---|---|
| `afd_plugin/config.py` | `SUPPORTED_AFD_CONNECTORS` 含 4 个（无 `CAMAsyncMegaAFDConnector`） | `SUPPORTED_AFD_CONNECTORS` 含 5 个（含 `CAMAsyncMegaAFDConnector`） | `sitecustomize` 动态将 `"XMeshAFDConnector"` 注入 `SUPPORTED_AFD_CONNECTORS`（及 `DEEPEP_M2N_CONNECTORS` 若走 routed 模式） |
| `afd_plugin/validation.py` | `GPU_MRV2_CONNECTORS = ("P2pNcclAFDConnector", "DeepEPM2NAFDConnector")`；`ATTENTION_ROUTING_MODEL_ARCHITECTURES` 含 `"GlmMoeDsaForCausalLM"` | `GPU_MRV2_CONNECTORS` 同左；`ATTENTION_ROUTING_MODEL_ARCHITECTURES` **不含** `"GlmMoeDsaForCausalLM"`（多了 `Qwen3_5`）；`afd_worker_qualname_for_platform_default` 新增 `is_rocm=False` 参数 | `sitecustomize` 将 `"XMeshAFDConnector"` 注入 `validation.GPU_MRV2_CONNECTORS`，并将 `"GlmMoeDsaForCausalLM"` 补入 `ATTENTION_ROUTING_MODEL_ARCHITECTURES` |
| `afd_plugin/connectors/factory.py` | `_ConnectorRegistration(load_connector, attention_moe_runner)`（2 字段）；`get_attention_moe_runner(name)`（1 参） | `_ConnectorRegistration(load_connector, attention_moe_runner, attention_moe_device)`（3 字段）；`get_attention_moe_runner(name, device_type="cuda")`（2 参） | `register_connector` 对 `attention_moe_device` 在两端均有默认值或按参数探测传入；`XMeshAFDConnector` 在 `attn-0/attn-1` 需注册 `attention_moe_runner=("afd_plugin.model_executor.ffn.remote", "AFDRoutedExpertsMoERunner")` |
| `afd_plugin/compat/vllm.py` | `TARGET_VLLM_VERSION = "0.32.0"` | `TARGET_VLLM_VERSION = "0.34.0"` | 各端各自对齐本地 vLLM 版本，不跨越校验 |

---

## 三、Attention / FFN 层级回调与 Microbatch (`num_afd_stages`) 对账

### 3.1 Attention 侧回调链路（`AFDAttentionModelRunnerV2` + `remote.py`）

1. **Context 安装**：`AFDAttentionModelRunnerV2.execute_model()` 开启 `_use_afd_execution_context`：
   - 挂载 `install_afd_metadata_on_forward_context` 回调到 `ForwardContext`；
   - 若开启 DBO（`use_ubatching=True`），`_use_afd_ubatch_preparation` 劫持 `ubatch_runner.prepare`，在子阶段线程启动前通过 `send_dp_metadata(None, prepared.slices)` 发送各 `stage_idx` 的 token 分布；
   - 若命中 `CUDAGraphMode.FULL`，`_use_afd_fullgraph_replay_hook` 劫持 `cudagraph_manager.run_fullgraph` 并在重放前发布 `is_graph_replaying=True` 的控制载荷。
2. **层级数据收发**：
   - **路径 A（`RemoteFFNProxy` / `AFDRemoteMoERunner` — `deepseek_v2.py` 默认 CUDA/ROCm 非 M2N 路径）**：
     - `AFDRemoteMoERunner.forward(hidden_states, router_logits)`：`if self.gate is not None: router_logits, _ = self.gate(hidden_states)` → `send_attn_output(hidden_states, ctx, **send_kwargs)` → `maybe_apply_dbo_yield(hidden_states, role="attention")` → `recv_ffn_output(ref_tensor=hidden_states, ubatch_idx=stage_idx)`。
   - **路径 B（`AFDRoutedExpertsMoERunner` + `AFDRemoteMoEMethod` — `ffn-0` `deepseek_v32.py` 默认路径）**：
     - Attention 本地完成 `gate`、`topk`、`shared_experts`（且 `shared_experts` 在 `SharedExpertsOrder.MK_INTERNAL_OVERLAPPED` 下与远程通信重叠），调用 `send_attn_output(x, ctx, topk_ids=topk_ids, topk_weights=topk_weights)` → `maybe_apply_dbo_yield` → `recv_ffn_output(ref_tensor=torch.empty_like(x), ubatch_idx=stage_idx)`。
     - **TP > 1 处理（`remote.py:277-281` 与 `deepseek_v2.py`）**：Attention 开启 `is_sequence_parallel` 时，每个 TP rank 通过 `sequence_parallel_chunk` 仅发送自己的 token 切片（padding 行标记 `topk_ids = UNROUTED_EXPERT_ID (-1)`），combine 后在外部 `tensor_model_parallel_all_gather`。

### 3.2 FFN 侧回调链路（`GPUFFNModelRunner` vs `GPUFFNRoutedExpertsModelRunner`）

| Runner | 适用 Connector | 驱动循环层范围 | 流水线交错顺序 (`stage_ids = [0, 1]`) | 权重与算子执行 |
|---|---|---|---|---|
| `GPUFFNModelRunner` | `AFDConnectorBase`（如 `P2pNcclAFDConnector`） | `compute_gate_on_attention=False`：全 78 层 `0..77`；`True`：75 层 MoE `3..77` | 串行：`for L: for s: recv(s) -> compute -> send(s)` | 调 `model.compute_ffn_output` 或 `model.compute_experts_output`（需模型实现该方法） |
| `GPUFFNRoutedExpertsModelRunner` | `AFDRoutedExpertsConnector`（如 `DeepEPM2N`、`XMeshAFDConnector`） | 仅 `model.get_experts_layer_indices()`（**75 层 `3..77`**） | **真 Ping-Pong 交错**：<br>`for L: for s: if pending[s]: send(pending[s]); recv(s) -> run_experts -> pending[s]`<br>最后 `flush pending` + `synchronize_lanes()` | `local_experts_from_vllm()` 提取视图；NVFP4 走 `nvfp4_experts.py` (`cutlass` / `flashinfer_cutedsl` / `flashinfer_cutlass`) |

### 3.3 Microbatch (`num_afd_stages`) 差异核查

- **vLLM 引擎上限**：`validation.py:MRV2_NUM_UBATCHES = 2` 与 `gpu_mrv2_ubatching.py` 均将 vLLM 原生微批数固定在 `2`（DBO 双微批）。此外 `ffn-0` `deepseek_v32.py:88-98` 强制 `--dbo-prefill-token-threshold` 必须大于 `--max-num-batched-tokens`（仅在 Decode 阶段启用 DBO）。
- **跨厂 3-Microbatch 需求**：`attn-0/attn-1 ↔ ffn-0` 跨节点 8×400G IB RTT（预期 ~15–30 μs/层）相比同机 NVLink（~3 μs）更长，2-Microbatch 只能掩盖 1 份计算窗口，3-Microbatch 可进一步提高长 RTT 掩盖率。因此在 `XMeshAFDConnector` 底层环形缓冲区按 `max_microbatches=8` 设计，并在路径 2（`real_weight_glm53_cross_afd_bench.py`）原生支持 **1 / 2 / 3-Microbatch 流水线**实测对比。

---

## 四、`GLM-5.3` 75 层 MoE 模型拓扑、层索引与张量契约对账

### 4.1 双端 `config.json` 实盘比对

| 参数 | `attn-0/attn-1` (`/models/GLM-5.3/config.json`) | `ffn-0` (`/models/GLM-5.3-NVFP4/config.json`) | 跨厂影响 |
|---|---|---|---|
| `architectures` | `["GlmMoeDsaForCausalLM"]` | `["GlmMoeDsaForCausalLM"]` | 同源架构 |
| `num_hidden_layers` / `first_k_dense_replace` | `78` / `3`（Dense `0..2`, MoE `3..77` = **75 层**） | `78` / `3`（同左） | **MoE 精确 75 层 (`3..77`)** |
| `num_nextn_predict_layers` | `1`（Layer `78` MTP） | `1`（Layer `78` MTP） | 关闭 MTP 时仅 78 主层；开启时 79 层 |
| `hidden_size` / `moe_intermediate_size` | `6144` / `2048` | `6144` / `2048` | BF16 激活 `12 KiB/token` |
| `n_routed_experts` / `num_experts_per_tok` | `256` / `8` | `256` / `8` | **`256 % 7 != 0`**：7 卡 EP7 必开 `--enable-eplb --eplb-config '{"num_redundant_experts":3}'` → `259` 专家 (`37`/卡) |
| `n_shared_experts` / `routed_scaling_factor` | `1` / `2.5` | `1` / `2.5` | Attention 跑 `shared_experts` 时直接与 FFN routed 加和 |
| `scoring_func` / `topk_method` / `moe_router_dtype` | `"sigmoid"` / `"noaux_tc"` / `"float32"` | `"sigmoid"` / `"noaux_tc"` / `"float32"` | `gate.e_score_correction_bias` (`float32[256]`) 随 `gate` 留在 Attention 端 |
| `head_dim`（配置字段） | `192` (`kv_lora_rank=512`, `qk_nope=192`, `qk_rope=64`, `v=256`, `index_n_heads=32`, `index_head_dim=128`, `index_topk=2048`) | `64` (`kv_lora_rank=512`, `qk_nope=192`, `qk_rope=64`, `v=256`, 同左) | 两者 MLA 实效维度完全一致（`head_dim` 字段在 MLA 中仅作默认占位） |
| 量化方式 | 权重 FP8 (`e4m3fnuz` on ROCm runtime) | ModelOpt `NVFP4` (`group_size=16`)；`ignore` 清单包含全部 `self_attn*`、`layers.0..2`、`mlp.gate`、`mlp.shared_experts*`、`layers.78*`（均保留 BF16） | **重大利好**：`ffn-0` FFN 仅加载 75 层 NVFP4 routed experts（`~51–55 GiB/卡` 含冗余专家），无任何 Attention/KV/Dense 权重 |

### 4.2 双端模型包装类分叉与张量形状对账

| 对比维度 | `attn-0/attn-1` (`afd_plugin/__init__.py` → `deepseek_v2.py`) | `ffn-0` (`afd_plugin/__init__.py` → `deepseek_v32.py`) |
|---|---|---|
| **映射目标类** | `afd_plugin.model_executor.models.deepseek_v2:AFDGlmMoeDsaForCausalLM` | `afd_plugin.model_executor.models.deepseek_v32:AFDGlmMoeDsaForCausalLM` |
| **层索引范围** | `get_experts_layer_indices()` 返回 `(3, 4, ..., 77)`（75 层）；但若 `connector != DeepEPM2N`，`GPUFFNModelRunner` 默认遍历 `range(78)` | `get_experts_layer_indices()` 返回 `(3, 4, ..., 77)`（75 层）；Dense `0..2` 在 Attention 端、FFN 端为 `PPMissingLayer()` |
| **`shared_experts` 归属** | 默认 `sends_routes = connector in DEEPEP_M2N_CONNECTORS`（非 `DeepEPM2N` 时归 FFN！） | 强制 `sends_routes = True`（归 Attention；FFN 端 `n_shared_experts=None`） |
| **路由张量契约** | `compute_gate_on_attention=True` 时通过 `AFDRemoteMoERunner` 发送 `hidden_states` (`[B, 6144]`, `bf16`) + `router_logits` (`[B, 256]`, `fp32`)；无 `topk_ids`/`topk_weights`（除非走 `AFDRoutedExpertsMoERunner`） | 强制通过 `AFDRoutedExpertsMoERunner` + `AFDRemoteMoEMethod.apply` 发送 `hidden_states` (`[B_slice, 6144]`, `bf16`) + `topk_ids` (`[B_slice, 8]`, `int32`) + `topk_weights` (`[B_slice, 8]`, `fp32/bf16`) |
| **FFN 端专家执行** | `compute_ffn_output` / `compute_experts_output`（无 `nvfp4_experts.py`） | 无 `compute_ffn_output`！强制由 `GPUFFNRoutedExpertsModelRunner` 提取 `NvFp4ExpertWeights`（`nvfp4_weights_from_vllm`）并调用 `connector.run_experts(payload, weights)` |
| **Attention `TP > 1` 约束** | `attn-0/attn-1` `16×ROCm-Accelerator` 常用 `TP4` / `TP8` 或 `DP2×TP8` / `DP4×TP4` | `deepseek_v32.py:require_supported_deployment()` 硬拦截 `TP != 1`（仅在 Attention 端检查，FFN 端 `EP7` 本身即为 `DP=7, TP=1` 或 `DP=1, TP=1`? 见下节注！） |

> **关键发现（`ffn-0` FFN 侧并行度与 `nvfp4_experts.py`）**：
> - 在 `ffn-0`（`7×CUDA-Accelerator`）F 侧，若以 `--data-parallel-size 7 --tensor-parallel-size 1 --enable-expert-parallel` 启动，`validation.py:validate_afd_world_size()` 验证 `num_ffn_ranks (7) == DP (7) * TP (1) = 7`，且 `AFDGlmMoeDsaForCausalLM` 在 `ffn` 角色检查 `TP == 1` **合法通过**！每张 CUDA-Accelerator 通过 `expert_map_manager` 仅持有 `259 / 7 = 37` 个本地 NVFP4 专家，通过 `GPUFFNRoutedExpertsModelRunner` 调用 `nvfp4_experts.run_nvfp4_experts()`（或按 `topk_ids` 原地路由 `run_cutlass_moe_fp4` / `flashinfer_cute_dsl_fused_moe_nvfp4`）。
> - 在 `attn-0/attn-1`（`16×ROCm-Accelerator`）A 侧，16 张卡 `num_attention_ranks = 16`（如 `DP2×TP8` 或 `DP4×TP4` 或 `DP16×TP1`？注意：单卡 ROCm-Accelerator `192 GiB` 仅存 MLA `self_attn` + `shared_experts` + `gate` + 3 层 Dense MLP 仅需 **`~13–18 GiB`（DP16×TP1）或 `~5–8 GiB`（DP4×TP4 / DP2×TP8）**！详见 §五测算）。

---

## 五、跨厂融合方案与双路径执行策略

### 5.1 `GLM-5.3` 显存账本核验（`16A ROCm-Accelerator` ↔ `7F CUDA-Accelerator`）

1. **`attn-0/attn-1` (`16×ROCm-Accelerator`, `192 GiB/卡`, 总 `3,072 GiB`) — A 池**：
   - `GLM-5.3` 全量 FP8 权重 ~704 GiB，其中 75 层 routed MoE 专家占 ~`75 × 256 × 3 × 6144 × 2048 × 1 B ≈ 707 GB`（含 scale 约 **~650–670 GiB**）；而 **Attention (`self_attn` 78L) + Dense (`0..2`) + Shared Experts + Gate + Embed/LMHead** 合计仅约 **~30–40 GiB**！
   - 若采用 **`DP4 × TP4`**（4 个独立 Attention 副本，每组 4 卡 TP4，共 16 卡）或 **`DP2 × TP8`**：每卡权重仅 **`~3.5–7 GiB`**，扣除 HIPGraph 与激活工作区（~`8–10 GiB`）后，`--gpu-memory-utilization 0.92` 下每卡可分配 **`~160–165 GiB`（83–86% HBM，若压减 workspace 可达 85–90%）真实 KV Cache**，16 卡总 KV 达 **`~2.55–2.65 TiB`（~48M FP8 tokens ≈ `730+` 条并发 64K 请求！）**。
   - 若采用 **`DP16 × TP1`**（每卡全量存一份 Attention + Shared + Gate，约 `~32–36 GiB/卡`）：优点是 Attention 零 TP AllReduce 且与 `ffn-0` 单 token 粒度直接对齐；缺点是权重占 ~`17–19%`，可用 KV 约 `~72–76%`（仍达 `~2.25 TiB`）。相比之下 **`DP4 × TP4` 或 `DP2 × TP8` 单卡权重仅 `3.5–7 GiB`，可把 KV 比例推满至 85–90%！**
2. **`ffn-0` (`7×CUDA-Accelerator`, `179.06 GiB/卡`, 总 `1,253.4 GiB`) — F 池（`0 KV`）**：
   - `GLM-5.3-NVFP4` 全量约 `433 GiB`；剥离 Attention/Dense/Shared 后，75 层 259 个 NVFP4 routed experts（`EP7`, `37` 专家/卡）每卡权重仅约 **`~51–56 GiB`**，**`0` KV Cache**，显存余量极度充裕。

### 5.2 路径 1：`XMeshAFDConnector` + `sitecustomize.py` 非侵入桥接设计

为使 `vLLM 0.34.0` ROCm (`attn-0/attn-1` A 池) 与 `vLLM 0.32.0` CUDA (`ffn-0` F 池) 在同一套 `XMeshAFDConnector` 协议下对齐：
1. **`XMeshAFDConnector` 继承 `AFDRoutedExpertsConnector`**：
   - **Control Plane (`XMeshAFDControlPlane`)**：基于 IPoIB (`198.51.100.11:29500`) TCP Socket 交换 JSON `AFDControlPayload`（彻底绕开 NCCL/RCCL 跨厂不兼容）；
   - **Data Plane (`xmesh_py.py` / `libxmesh_ibverbs.so`)**：通过标准 `libibverbs`（`ib7s400p0..7` 多轨 RDMA_WRITE_WITH_IMM）在 `A` (`16 ranks`) ↔ `F` (`7 ranks`) 间传输 `BF16` 激活与 `int32 topk_ids + fp32 topk_weights`；
   - **FFN 侧专家执行 (`run_experts`)**：在 `ffn-0` 上直接封装 `nvfp4_experts.run_nvfp4_experts()`（或使用接收后的 per-expert 路由分布调用 `run_cutlass_moe_fp4` / `flashinfer_cute_dsl_fused_moe_nvfp4`）执行 75 层 NVFP4 MoE 计算。
2. **`sitecustomize.py` 运行时非侵入桥接**：
   - 将 `"XMeshAFDConnector"` 注册到 `AFDConnectorFactory`、注入 `afd_plugin.config.SUPPORTED_AFD_CONNECTORS` / `DEEPEP_M2N_CONNECTORS`、以及 `validation.GPU_MRV2_CONNECTORS`；
   - 在 `attn-0/attn-1` (`v0.34.0` ROCm) 侧：
     - 将 `"GlmMoeDsaForCausalLM"` 加入 `validation.ATTENTION_ROUTING_MODEL_ARCHITECTURES`；
     - 允许 `AFDDeepseekV2Model` 解除 `speculative decoding` 拦截（按需开关 `ENABLE_MTP`）；
     - 确保 `AFDDeepseekV2DecoderLayer` 在 `connector == "XMeshAFDConnector"` 时走 `AFDRoutedExpertsMoERunner`（即 `sends_routes=True`、`compute_gate_on_attention=True`，Attention 侧保留 `layers.0..2` Dense MLP 与 `shared_experts`），使两端精确在 **75 层 (`3..77`) routed MoE 边界**对齐！
   - 在 `ffn-0` (`v0.32.0` CUDA) 侧：
     - `deepseek_v32.py` 原生已走 `AFDRoutedExpertsConnector` + `GPUFFNRoutedExpertsModelRunner`，仅需在 `require_supported_deployment` 放行 `"XMeshAFDConnector"`（加入 `DEEPEP_M2N_CONNECTORS`）。

### 5.3 路径 2：真权重 75 层 `GLM-5.3` 跨厂 AFD 实测 Harness（硬核对照与兜底保障）

鉴于两端 vLLM 大版本差异（`0.32.0` CUDA vs `0.34.0` ROCm）及 A 池 `TP > 1` + F 池 `EP7` 跨厂全栈初始化可能面临底层 `EngineCore` / `vllm 0.34` ROCm `AFDRoutedExpertsMoERunner` 未实机验证的风险，路径 2 `real_weight_glm53_cross_afd_bench.py` 直接提供 **100% 真权重 + 真硬件 + 真 `xmesh_ibverbs` RDMA** 的端到端实测与对照：
1. **A 节点（`attn-0+attn-1`, 16×ROCm-Accelerator）**：从 `/models/GLM-5.3` 加载真实 `model.layers.{0..77}.self_attn.*`、`input_layernorm`、`post_attention_layernorm`、`layers.{0..2}.mlp.*`、`layers.{3..77}.mlp.{gate,shared_experts}.*` 真实权重（支持 `TP4` / `TP8` 切分），并在剩余显存中真实预分配 **85–90% HBM KV Cache**（实测精确可用 GiB 与最大 64K 并发槽位数）。
2. **F 节点（`ffn-0`, 7×CUDA-Accelerator）**：从 `/models/GLM-5.3-NVFP4` 加载真实 `model.layers.{3..77}.mlp.experts.*` 75 层 NVFP4 权重（`EP7` + 3 冗余专家 = `37`/卡，**零 KV Cache**），调用真实 CUDA FP4 MoE kernel（`cutlass` / `flashinfer`）或反量化参考核进行 Gate 0 数值对齐。
3. **75 层真实跨厂流水线与 Roofline 标定**：
   - 运行完整 78 层（3 Dense + **75 MoE Dispatch/Compute/Combine**），扫档 `1 / 2 / 3-Microbatch` 流水线与 `C = 32, 64, 128, 256, 512, 768, 1024`（支持 MTP-3/4 等效步长与 64K 上下文 KV 读开销）；
   - 同步输出 Gate 0 数值一致性比对（单层/75 层 FP8/BF16 参考 vs 跨厂 BF16+NVFP4 余弦相似度/MAE/MaxDiff）及 **A 节点算力利用率 vs HBM 带宽利用率 Roofline 采集**（为 ROCm-MemOpt-Accelerator 降规敏感度分析提供实测依据）。
