#!/usr/bin/env bash
set -Eeuo pipefail

# C23a: ffn-0 (7x CUDA-Accelerator) 1P NVFP4 Prefill Launcher (vLLM 0.32.0 + MooncakeConnector kv_producer)
# Pairs with 16A [attn-0+attn-1] <-> 8F [ffn-1] using mooncake_cross_vendor_reverse_overlay (cuda_fn -> rocm_fnuz).

export ENABLE_DFKV="${ENABLE_DFKV:-0}"
if [ "${ENABLE_DFKV}" != "0" ]; then
  echo "ERROR: ENABLE_DFKV must be 0 (got ${ENABLE_DFKV})" >&2
  exit 1
fi

pkill -9 -f 'vllm serve|VLLM::|api_server|vllm\.entrypoints' || true
sleep 2

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
E2E_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
mkdir -p /tmp/vllm_e2e_logs
export PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_PLUGINS=none
unset VLLM_USE_V2_MODEL_RUNNER || true
unset MOONCAKE_CROSS_VENDOR_SRC || true

export MODEL_PATH="${MODEL_PATH:-/models/GLM-5.3-NVFP4}"
export NODE_IP="${NODE_IP:-192.0.2.19}"
export PORT="${PORT:-8100}"
export KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8}"
export GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.92}"
export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16384}"
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
export ENABLE_MTP="${ENABLE_MTP:-1}"
export MTP_TOKENS="${MTP_TOKENS:-3}"
export ENABLE_EPLB="${ENABLE_EPLB:-1}"
export ENFORCE_EAGER="${ENFORCE_EAGER:-0}"
export VLLM_MOONCAKE_BOOTSTRAP_PORT="${VLLM_MOONCAKE_BOOTSTRAP_PORT:-8998}"
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-3600}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_SERVER_DEV_MODE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6}"

export MOONCAKE_CROSS_VERSION_COMPAT="${MOONCAKE_CROSS_VERSION_COMPAT:-0}"
export MOONCAKE_PULL_READ_MODE="${MOONCAKE_PULL_READ_MODE:-}"
export MOONCAKE_REVERSE_OVERLAY_V2="${MOONCAKE_REVERSE_OVERLAY_V2:-1}"
export MOONCAKE_REVERSE_CONVERT_ON_PRODUCER="${MOONCAKE_REVERSE_CONVERT_ON_PRODUCER:-0}"

PKG_PATH=$(python3 -c "import sysconfig; print(sysconfig.get_path('purelib'))")
NCCL_ROOT=$(python3 -c "import nvidia.nccl; print(nvidia.nccl.__path__[0])")
export LD_LIBRARY_PATH="${NCCL_ROOT}/lib:${PKG_PATH}/mooncake:${LD_LIBRARY_PATH:-}"

if [ "${MOONCAKE_CROSS_VERSION_COMPAT}" = "1" ]; then
  export MOONCAKE_PULL_READ_MODE="${MOONCAKE_PULL_READ_MODE:-producer}"
  export PYTHONPATH="${E2E_ROOT}/bridge_v2:${E2E_ROOT}/overlays:${PYTHONPATH:-}"
  python3 -c "import sitecustomize, mooncake_cross_version_compat; assert mooncake_cross_version_compat.install_if_enabled(fail_fast=True)"
fi

EXTRA_ARGS=()
if [ "${ENABLE_EPLB}" = "1" ]; then
  EXTRA_ARGS+=(--enable-eplb --eplb-config '{"num_redundant_experts":3}')
fi
if [ "${ENABLE_MTP}" = "1" ] && [ "${MTP_TOKENS}" -gt 0 ]; then
  EXTRA_ARGS+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_TOKENS}}")
fi
if [ "${ENFORCE_EAGER}" = "1" ]; then
  EXTRA_ARGS+=(--enforce-eager)
else
  EXTRA_ARGS+=(--max-cudagraph-capture-size 64)
fi

LOG_FILE="${LOG_FILE:-/tmp/vllm_e2e_logs/c23a_p0_ffn-0.log}"
KV_TRANSFER='{"kv_connector":"MooncakeConnector","kv_role":"kv_producer","kv_connector_extra_config":{"device_name":"ib7s400p0,ib7s400p1,ib7s400p2,ib7s400p3,ib7s400p4,ib7s400p5,ib7s400p6,ib7s400p7","mooncake_protocol":"rdma"}}'

nohup vllm serve "${MODEL_PATH}" \
  --served-model-name glm-5.3 \
  --host "${NODE_IP}" \
  --port "${PORT}" \
  --data-parallel-size 7 \
  --tensor-parallel-size 1 \
  --enable-expert-parallel \
  --all2all-backend allgather_reducescatter \
  --trust-remote-code \
  --kv-cache-dtype "${KV_CACHE_DTYPE}" \
  --block-size 64 \
  --max-model-len "${MAX_MODEL_LEN}" \
  --prefix-caching-hash-algo sha256 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --kv-transfer-config "${KV_TRANSFER}" \
  "${EXTRA_ARGS[@]}" \
  > "${LOG_FILE}" 2>&1 < /dev/null &

echo "C23A_ffn-0_P0_STARTED PID=$! HOST=${NODE_IP}:${PORT} MTP=${ENABLE_MTP}:${MTP_TOKENS} LOG=${LOG_FILE}"
