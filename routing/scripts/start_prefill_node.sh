#!/usr/bin/env bash
set -Eeuo pipefail
mkdir -p /tmp/r4_c_logs
PKG_PATH=$(python3 -c "import sysconfig; print(sysconfig.get_path('purelib'))")
export PYTHONHASHSEED=0
export PYTHONUNBUFFERED=1
export VLLM_USE_V1=1
export VLLM_ROCM_USE_AITER=1
export AITER_USE_FLYDSL_MOE_SORTING=1
export AITER_QUICK_REDUCE_QUANTIZATION=INT4
export VLLM_SERVER_DEV_MODE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_MOONCAKE_BOOTSTRAP_PORT=8998
export KV_CACHE_DTYPE=fp8
export ENABLE_DFKV=0
export LD_LIBRARY_PATH="${PKG_PATH}/mooncake:/opt/rocm/lib:${LD_LIBRARY_PATH:-}"

KV_TRANSFER='{"kv_connector":"MooncakeConnector","kv_role":"kv_producer","kv_connector_extra_config":{"device_name":"${IB_DEVICES:-auto}","mooncake_protocol":"rdma"}}'

nohup vllm serve ${MODEL_DIR_ATTN:-/models/GLM-5.3} \
  --served-model-name glm-5.3 \
  --trust-remote-code \
  --host 192.0.2.11 \
  --port 8100 \
  --tensor-parallel-size 8 \
  --data-parallel-size 1 \
  --enable-expert-parallel \
  --gpu-memory-utilization 0.90 \
  --kv-cache-dtype fp8 \
  --block-size 64 \
  --max-model-len 65536 \
  --prefix-caching-hash-algo sha256 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --max-num-batched-tokens 32768 \
  --max-num-seqs 128 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1}' \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm45 \
  --kv-transfer-config "${KV_TRANSFER}" \
  > /tmp/r4_c_logs/p0_attn-0.log 2>&1 < /dev/null &
echo "P0_STARTED PID=$!"
