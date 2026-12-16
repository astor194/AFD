# Cross-Vendor Dual-ABI Audit & `XMeshAFDConnector` Bridge Architecture

`XMeshAFDConnector` bridges heterogeneous vLLM AFD runtimes (e.g., ROCm Attention pool and CUDA FFN pool) without requiring homogeneous NCCL/RCCL process groups.

## 1. Shared `afd-plugin` Base Contract

- Both runtime ends share the same `AFDConnectorBase`, `AFDRoutedExpertsConnector`, `AFDControlPayload`, and JSON wire codec (`encode_control_payload` / `decode_control_payload`).
- `XMeshAFDControlPlane` replaces PyTorch NCCL `ProcessGroup` with a lightweight TCP / IPoIB socket plane carrying `AFDControlPayload` metadata (`dp_metadata_list`, graph capture/replay flags).

## 2. Five ABI & Model-Wrapper Differences Handled by `bridge/sitecustomize.py`

1. **Model Wrapper Divergence (`GlmMoeDsaForCausalLM`)**:
   - One runtime routes through a DeepSeek-V3.2-style `AFDRoutedExpertsMoERunner` (Attention runs Dense prefix layers, Shared Experts, and Gate/TopK; FFN runs routed MoE layers only), while another may default to a V2 wrapper (`AFDRemoteMoERunner`) unless `sends_routes=True` and `DEEPEP_M2N_CONNECTORS` are enabled.
   - `bridge/sitecustomize.py` patches `SUPPORTED_AFD_CONNECTORS`, `DEEPEP_M2N_CONNECTORS`, `GPU_MRV2_CONNECTORS`, and `ATTENTION_ROUTING_MODEL_ARCHITECTURES` idempotently at Python startup.
2. **`AFDConnectorFactory` Signature Compatibility**:
   - Uses `inspect.signature(AFDConnectorFactory.register_connector)` to pass `attention_moe_device="cuda"` only when supported by the host vLLM version.
3. **MTP / Speculative Guard**:
   - Attention-side MTP is enabled only when supported by the Attention runtime, while FFN workers disable `--speculative-config`.
4. **Expert Divisibility & EPLB Redundancy**:
   - When `num_routed_experts % num_ffn_ranks != 0`, EPLB redundant experts (`num_redundant_experts = num_ffn_ranks - (num_routed_experts % num_ffn_ranks)`) ensure uniform local expert counts per FFN rank.
5. **Multi-Microbatch Ring Buffer**:
   - `xmesh` allocates `max_microbatches` slots (`S=1/2/3/...`) so cross-node IB RTT can be overlapped across microbatches even when single-engine DBO defaults to `num_ubatches=2`.
