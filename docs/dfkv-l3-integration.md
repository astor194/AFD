# L3 KV Cache (`MultiConnector`) & Cross-Vendor Isolation Guide

This document summarizes how to integrate an external L3 KV cache connector (e.g., `DfkvStoreConnector` or `LMCacheMPConnector`) alongside `MooncakeConnector` + `mooncake_cross_vendor_overlay_v2.py` on heterogeneous ROCm-Accelerator (Prefill/Attention) and CUDA-Accelerator (Decode/FFN) pools.

## 1. Connector Ordering & Idempotent `MultiConnector` Wrapping

- On the `kv_consumer` (CUDA-Accelerator) side, `MultiConnector` **must** list `MooncakeConnector` before any L3 connector (`[MooncakeConnector, L3Connector]`).
- `mooncake_cross_vendor_overlay_v2.py` wraps both `MooncakeConnectorWorker.get_finished` and `MooncakeConnectorWorker.get_transfer_results` with a lock-protected single-consume `pending.pop(req_id)` guard:
  - RDMA-pulled blocks from ROCm `fp8_e4m3fnuz` + `SHUFFLE` layout are converted once to CUDA `fp8_e4m3fn` + `NORMAL` layout.
  - Blocks loaded directly from the L3 cache never enter `MooncakeConnectorWorker.process_pulling_result`, preventing accidental double-conversion.

## 2. Keyspace Isolation (`tenant_id` & `model_revision`)

- ROCm Prefill nodes (`fp8_e4m3fnuz + SHUFFLE`) and CUDA Decode nodes (`fp8_e4m3fn + NORMAL`) have incompatible binary KV layouts.
- Always enforce separate `tenant_id` and `model_revision` (with `require_model_revision: true`) per vendor/layout domain, and set `PYTHONHASHSEED=0` with `--prefix-caching-hash-algo sha256` on all instances.

## 3. ROCm Runtime Notes & Host-Arena Fallback

- Explicitly set `DFKV_CLIENT_NODE_DEDUP=0` and `DFKV_CLIENT_NODE_DEDUP_GPU=0` on ROCm nodes when the L3 library uses CUDA IPC rendezvous symbols.
- If the L3 client library lacks ROCm `hsa_amd_portable_export_dmabuf` support for GPU-direct MR registration, switch `DFKV_BACKEND=lmcache` to use `LMCacheMPConnector` (`SupportsHMA=True`) with a pinned host-memory arena over RDMA.
