#!/usr/bin/env bash
set -Eeuo pipefail

# C23b: ffn-0 (7x CUDA-Accelerator) Standalone DP7+EP7+EPLB3 Collaborative Pool Launcher (vLLM 0.32.0)
# Runs alongside 16A [attn-0+attn-1] <-> 8F [ffn-1] via c23_collab_proxy.py (zero cross-vendor KV copy).

export ENABLE_DFKV="${ENABLE_DFKV:-0}"
if [ "${ENABLE_DFKV}" != "0" ]; then
  echo "ERROR: ENABLE_DFKV must be 0 (got ${ENABLE_DFKV})" >&2
  exit 1
fi

pkill -9 -f 'vllm serve|VLLM::|api_server|vllm\.entrypoints' || true
sleep 2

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
export PORT="${PORT:-8200}"
export KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8}"
export GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.94}"
export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-128}"
export ENABLE_MTP="${ENABLE_MTP:-1}"
export MTP_TOKENS="${MTP_TOKENS:-3}"
export ENABLE_EPLB="${ENABLE_EPLB:-1}"
export ENFORCE_EAGER="${ENFORCE_EAGER:-0}"
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-3600}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_SERVER_DEV_MODE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6}"

PKG_PATH=$(python3 -c "import sysconfig; print(sysconfig.get_path('purelib'))")
NCCL_ROOT=$(python3 -c "import nvidia.nccl; print(nvidia.nccl.__path__[0])")
export LD_LIBRARY_PATH="${NCCL_ROOT}/lib:${PKG_PATH}/mooncake:${LD_LIBRARY_PATH:-}"

EXTRA_ARGS=()
if [ "${ENABLE_EPLB}" = "1" ]; then
  EXTRA_ARGS+=(--enable-eplb --eplb-config '{"num_redundant_experts":3}')
fi
if [ "${ENABLE_MTP}" = "1" ] && [ "${MTP_TOKENS}" -gt 0 ]; then
  EXTRA_ARGS+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_TOKENS}}")
fi
if [ "${ENFORCE_EAGER}" = "1" ]; then
  EXTRA_ARGS+=(--enforce-eager)
fi

LOG_FILE="${LOG_FILE:-/tmp/vllm_e2e_logs/collab_dp7_ffn.log}"
COMP_CFG='{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,12,16,20,24,28,32,40,48,56,64,80,96,112,128,160,192,224,256,320,384,448,512,640,768,896,1024]}'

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
  --max-model-len 65536 \
  --prefix-caching-hash-algo sha256 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --compilation-config "${COMP_CFG}" \
  "${EXTRA_ARGS[@]}" \
  > "${LOG_FILE}" 2>&1 < /dev/null &

echo "COLLAB_FFN_DP7_STARTED PID=$! HOST=${NODE_IP}:${PORT} MTP=${ENABLE_MTP}:${MTP_TOKENS} LOG=${LOG_FILE}"
