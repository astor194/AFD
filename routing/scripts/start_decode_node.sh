#!/usr/bin/env bash
set -Eeuo pipefail
mkdir -p /tmp/r4_c_logs /tmp/cross-vendor-loader
export ENABLE_DFKV=0
if [ "${ENABLE_DFKV}" != "0" ]; then
  echo "ERROR: ENABLE_DFKV must be 0" >&2
  exit 1
fi
export PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export VLLM_PLUGINS=none
unset VLLM_USE_V2_MODEL_RUNNER || true

export MOONCAKE_CROSS_VENDOR_SRC=rocm_fnuz
export MOONCAKE_CONVERT_MLA_FP8=1
export MOONCAKE_OVERLAY_ASYNC_STREAMS=1
export MOONCAKE_OVERLAY_STATS_FILE=/tmp/r4_c_logs/overlay_stats_ffn-1.json
export MOONCAKE_OVERLAY_LOG_EVERY=10
export VLLM_MOONCAKE_BOOTSTRAP_PORT=8999
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_SERVER_DEV_MODE=1
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

OVERLAY_DIR=${OVERLAY_DIR:-./overlay}
PKG_PATH=$(python3 -c "import sysconfig; print(sysconfig.get_path('purelib'))")
export LD_LIBRARY_PATH="${PKG_PATH}/nvidia/nccl/lib:${PKG_PATH}/mooncake:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="/tmp/cross-vendor-loader:${OVERLAY_DIR:-./overlay}:${PYTHONPATH:-}"

python3 -c "import mooncake_cross_vendor_overlay_v2 as m; assert m.install_if_enabled(); from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import mooncake_connector as mc; assert getattr(mc.MooncakeConnectorWorker, '_mooncake_cross_vendor_overlay_version', '') == 'v2_batched_async'"

KV_TRANSFER='{"kv_connector":"MooncakeConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"device_name":"${IB_DEVICES:-auto}","mooncake_protocol":"rdma"}}'

nohup vllm serve ${MODEL_DIR_FFN:-/models/GLM-5.3-NVFP4} \
  --served-model-name glm-5.3 \
  --host 192.0.2.22 \
  --port 8200 \
  --data-parallel-size 8 \
  --tensor-parallel-size 1 \
  --enable-expert-parallel \
  --all2all-backend allgather_reducescatter \
  --trust-remote-code \
  --kv-cache-dtype fp8 \
  --block-size 64 \
  --max-model-len 65536 \
  --prefix-caching-hash-algo sha256 \
  --enable-prefix-caching \
  --max-num-batched-tokens 1024 \
  --max-num-seqs 128 \
  --gpu-memory-utilization 0.95 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":4}' \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm45 \
  --kv-transfer-config "${KV_TRANSFER}" \
  > /tmp/r4_c_logs/d0_ffn-1.log 2>&1 < /dev/null &
echo "D0_STARTED PID=$!"
