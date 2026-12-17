#!/usr/bin/env bash
set -Eeuo pipefail

# Native vLLM 0.34.0 ROCm Prefill Node (P0 on attn-0) with Mooncake kv_producer.
# Identical to C05/C07 proven P0 configuration.

export ENABLE_DFKV="${ENABLE_DFKV:-0}"
if [ "${ENABLE_DFKV}" != "0" ]; then
  echo "ERROR: ENABLE_DFKV must be 0 (got ${ENABLE_DFKV})" >&2
  exit 1
fi

pkill -9 -f 'vllm serve|VLLM::|api_server|vllm\.entrypoints' || true
sleep 2

mkdir -p /tmp/vllm_e2e_logs
PKG_PATH=$(python3 -c "import sysconfig; print(sysconfig.get_path('purelib'))")
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL || true
export ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PYTHONHASHSEED=0
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_PLUGINS=none
export VLLM_USE_V1=1
export VLLM_ROCM_USE_AITER=1
export AITER_USE_FLYDSL_MOE_SORTING=1
export AITER_QUICK_REDUCE_QUANTIZATION=INT4
export VLLM_SERVER_DEV_MODE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_MOONCAKE_BOOTSTRAP_PORT="${VLLM_MOONCAKE_BOOTSTRAP_PORT:-8998}"
export LD_LIBRARY_PATH="${PKG_PATH}/mooncake:/opt/rocm/lib:${LD_LIBRARY_PATH:-}"

NODE_IP="${NODE_IP:-192.0.2.11}"
PORT="${PORT:-8100}"
MODEL_PATH="${MODEL_PATH:-${MODEL_DIR:-/models/GLM-5.3}}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-32768}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-128}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
ENABLE_MOONCAKE_KV="${ENABLE_MOONCAKE_KV:-1}"
MTP_TOKENS="${MTP_TOKENS:-3}"
LOG_FILE="${LOG_FILE:-/tmp/vllm_e2e_logs/p0_${PORT}.log}"

EXTRA_ARGS=()
if [ "${ENABLE_MOONCAKE_KV}" = "1" ]; then
  KV_TRANSFER='{"kv_connector":"MooncakeConnector","kv_role":"kv_producer","kv_connector_extra_config":{"device_name":"ib7s400p0,ib7s400p1,ib7s400p2,ib7s400p3,ib7s400p4,ib7s400p5,ib7s400p6,ib7s400p7","mooncake_protocol":"rdma"}}'
  EXTRA_ARGS+=(--kv-transfer-config "${KV_TRANSFER}")
fi
if [ "${MTP_TOKENS}" -gt 0 ]; then
  EXTRA_ARGS+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_TOKENS}}")
fi

nohup vllm serve "${MODEL_PATH}" \
  --served-model-name glm-5.3 \
  --trust-remote-code \
  --host "${NODE_IP}" \
  --port "${PORT}" \
  --tensor-parallel-size 8 \
  --data-parallel-size 1 \
  --enable-expert-parallel \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --kv-cache-dtype fp8 \
  --block-size 64 \
  --max-model-len "${MAX_MODEL_LEN}" \
  --prefix-caching-hash-algo sha256 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  "${EXTRA_ARGS[@]}" \
  > "${LOG_FILE}" 2>&1 < /dev/null &

echo "VLLM_E2E_P0_STARTED PID=$! HOST=${NODE_IP}:${PORT} MOONCAKE=${ENABLE_MOONCAKE_KV} LOG=${LOG_FILE}"
