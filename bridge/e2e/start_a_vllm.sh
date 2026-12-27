#!/usr/bin/env bash
set -Eeuo pipefail

# Start Attention-side vLLM 0.34.0 (ROCm) with XMeshAFDConnectorV2 on attn-0/attn-1.
# Supports:
#   - 2-node 8A [attn-0] <-> 8F [ffn-1]: ATTN_DP=1 ATTN_DP_LOCAL=1 ATTN_DP_START_RANK=0 ATTN_TP=8 NUM_ATTENTION_RANKS=8 NUM_FFN_RANKS=8
#   - Single-node DP8xTP1 8A [attn-1] <-> 8F [ffn-1] (C24a): ATTN_DP=8 ATTN_DP_LOCAL=8 ATTN_DP_START_RANK=0 ATTN_TP=1 NUM_ATTENTION_RANKS=8 NUM_FFN_RANKS=8
#   - Dual-node DP16xTP1 16A [attn-0+attn-1] <-> 8F [ffn-1] (C25): ATTN_DP=16 ATTN_DP_LOCAL=8 ATTN_DP_START_RANK=0|8 ATTN_TP=1 NUM_ATTENTION_RANKS=16 NUM_FFN_RANKS=8
#   - P/D+AFD mode (ENABLE_MOONCAKE_KV=1): acts as Mooncake kv_consumer receiving KV from P node.

export ENABLE_DFKV="${ENABLE_DFKV:-0}"
if [ "${ENABLE_DFKV}" != "0" ]; then
  echo "ERROR: ENABLE_DFKV must be 0 (got ${ENABLE_DFKV})" >&2
  exit 1
fi

pkill -9 -f 'vllm serve|VLLM::|api_server|vllm\.entrypoints' || true
sleep 2

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
E2E_ROOT="${REPO_ROOT}"
LOCAL_XMESH="/tmp/vllm_e2e_xmesh"
LOCAL_AFD_ROCM="/tmp/afd_rocm_034"
mkdir -p "${LOCAL_XMESH}" "${LOCAL_AFD_ROCM}" /tmp/vllm_e2e_logs

# Copy & build libxmesh_ibverbs.so locally on this container
cp -f "${REPO_ROOT}/xmesh/"*.py "${REPO_ROOT}/xmesh/"*.h "${REPO_ROOT}/xmesh/"*.cpp "${REPO_ROOT}/xmesh/Makefile" "${REPO_ROOT}/xmesh/build.sh" "${LOCAL_XMESH}/"
if [ ! -f "${LOCAL_XMESH}/libxmesh_ibverbs.so" ] || [ "${REBUILD_XMESH:-1}" = "1" ]; then
  make -C "${LOCAL_XMESH}" libxmesh_ibverbs.so
fi

# Extract ROCm afd_plugin wheel locally (non-invasive, zero site-packages mutation)
AFD_WHEEL="${AFD_WHEEL:-${AFD_WHEEL:-/opt/afd/vllm_afd_plugin.whl}}"
if [ ! -f "${LOCAL_AFD_ROCM}/afd_plugin/__init__.py" ]; then
  python3 -m zipfile -e "${AFD_WHEEL}" "${LOCAL_AFD_ROCM}"
fi

unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL || true
export ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_PLUGINS=afd
export VLLM_USE_V1=1
export VLLM_ROCM_USE_AITER="${VLLM_ROCM_USE_AITER:-1}"
export VLLM_SERVER_DEV_MODE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-3600}"
export XMESH_AFD_V2=1
export XMESH_RAIL_AFFINITY="${XMESH_RAIL_AFFINITY:-pcie_1to1}"
if [ "${XMESH_RAIL_AFFINITY}" != "pcie_1to1" ] && [ "${XMESH_RAIL_AFFINITY}" != "pcie_numa_2rail" ]; then
  echo "ERROR: XMESH_RAIL_AFFINITY must be pcie_1to1 or pcie_numa_2rail (got ${XMESH_RAIL_AFFINITY})" >&2
  exit 1
fi
export XMESH_V2_DIR="${LOCAL_XMESH}"
export XMESH_DIR="${LOCAL_XMESH}"
export XMESH_KERNELS_DIR="${REPO_ROOT}/kernels"
export BRIDGE_DIR="${REPO_ROOT}/bridge"
export ENABLE_MTP="${ENABLE_MTP:-0}"
export MTP_TOKENS="${MTP_TOKENS:-3}"
export ENABLE_ADAPTIVE_MTP="${ENABLE_ADAPTIVE_MTP:-0}"
export ADAPTIVE_MTP_THRESHOLDS="${ADAPTIVE_MTP_THRESHOLDS:-48:3,128:1,9999:0}"
export ADAPTIVE_MTP_CONF_THRESHOLD="${ADAPTIVE_MTP_CONF_THRESHOLD:-0.35}"
export ENABLE_ASYNC_SCHEDULING="${ENABLE_ASYNC_SCHEDULING:-0}"
export ROCM_MLA_SPARSE_INPLACE_DRAFT="${ROCM_MLA_SPARSE_INPLACE_DRAFT:-0}"
export MOONCAKE_REVERSE_OVERLAY_V2="${MOONCAKE_REVERSE_OVERLAY_V2:-1}"
export MOONCAKE_REVERSE_CONVERT_ON_PRODUCER="${MOONCAKE_REVERSE_CONVERT_ON_PRODUCER:-0}"

if [ -n "${AITER_CONFIG_GEMM_A8W8_BLOCKSCALE:-}" ]; then
  if [ ! -f "${AITER_CONFIG_GEMM_A8W8_BLOCKSCALE}" ]; then
    echo "ERROR: AITER_CONFIG_GEMM_A8W8_BLOCKSCALE not found: ${AITER_CONFIG_GEMM_A8W8_BLOCKSCALE}" >&2
    exit 1
  fi
  export AITER_CONFIG_GEMM_A8W8_BLOCKSCALE
fi

ATTN_DP="${ATTN_DP:-8}"
ATTN_DP_LOCAL="${ATTN_DP_LOCAL:-8}"
ATTN_DP_START_RANK="${ATTN_DP_START_RANK:-0}"
ATTN_TP="${ATTN_TP:-1}"
ATTN_GROUP_ID="${ATTN_GROUP_ID:-0}"
NUM_ATTN_GROUPS="${NUM_ATTN_GROUPS:-1}"
ATTN_GROUP_SIZE="${ATTN_GROUP_SIZE:-8}"

export NCCL_IB_DISABLE=1
export NCCL_SHM_DISABLE=0
export RCCL_DDA_THRESHOLD="${RCCL_DDA_THRESHOLD:-4194304}"
export RCCL_DIRECT_REDUCE_SCATTER_THRESHOLD="${RCCL_DIRECT_REDUCE_SCATTER_THRESHOLD:-4194304}"
export RCCL_DIRECT_ALLGATHER_THRESHOLD="${RCCL_DIRECT_ALLGATHER_THRESHOLD:-4194304}"
if [ "${NUM_ATTN_GROUPS}" -gt 1 ]; then
  # Independent local DP8 group: keep GLOO & NCCL strictly intra-node (zero cross-node GLOO barrier)
  export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-lo}"
  export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
elif [ "${ATTN_DP}" -gt 1 ]; then
  export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-ib6s200p0}"
  export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-ib6s200p0}"
else
  export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-=lo}"
fi

export PYTHONPATH="${BRIDGE_DIR}:${LOCAL_XMESH}:${REPO_ROOT}/kernels:${REPO_ROOT}/overlay:${LOCAL_AFD_ROCM}:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="${LOCAL_XMESH}:/opt/rocm/lib:${LD_LIBRARY_PATH:-}"

python3 -c "import sitecustomize, xmesh_afd_connector_v2; assert sitecustomize.install_xmesh_afd_plugin()"

MODEL_PATH="${MODEL_PATH:-${MODEL_DIR:-/models/GLM-5.3}}"
NODE_IP="${NODE_IP:-192.0.2.11}"
PORT="${PORT:-8200}"
NUM_ATTENTION_RANKS="${NUM_ATTENTION_RANKS:-8}"
NUM_FFN_RANKS="${NUM_FFN_RANKS:-8}"
NUM_EXPERTS="${NUM_EXPERTS:-256}"
REM=$((NUM_EXPERTS % NUM_FFN_RANKS))
if [ "${REM}" -eq 0 ]; then AUTO_RED=0; else AUTO_RED=$((NUM_FFN_RANKS - REM)); fi
NUM_REDUNDANT_EXPERTS="${NUM_REDUNDANT_EXPERTS:-${AUTO_RED}}"

XMESH_COORD_HOST="${XMESH_COORD_HOST:-198.51.100.11}"
XMESH_COORD_PORT="${XMESH_COORD_PORT:-29555}"
XMESH_CTRL_PORT="${XMESH_CTRL_PORT:-29556}"
if [ "${NUM_ATTN_GROUPS}" -gt 1 ]; then
  DP_ADDRESS="${DP_ADDRESS:-127.0.0.1}"
  XMESH_CTRL_HOST="${XMESH_CTRL_HOST:-127.0.0.1}"
else
  DP_ADDRESS="${DP_ADDRESS:-${XMESH_COORD_HOST}}"
  XMESH_CTRL_HOST="${XMESH_CTRL_HOST:-${XMESH_COORD_HOST}}"
fi
XMESH_DEVICES="${XMESH_DEVICES:-auto}"
WIRE_DTYPE="${WIRE_DTYPE:-fp8_blk128}"
GRAPH_MODE="${GRAPH_MODE:-true}"
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"
MAX_TOKENS_PER_PEER="${MAX_TOKENS_PER_PEER:-4096}"
MAX_PADDED_ROWS="${MAX_PADDED_ROWS:-32768}"
if [ -z "${MAX_NUM_SEQS:-}" ]; then
  if [ "${ATTN_TP}" -eq 1 ]; then
    MAX_NUM_SEQS=128
  else
    MAX_NUM_SEQS=256
  fi
fi
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8}"
NUM_AFD_STAGES="${NUM_AFD_STAGES:-1}"
DBO_DECODE_THRESHOLD="${DBO_DECODE_THRESHOLD:-32}"
DBO_PREFILL_THRESHOLD="${DBO_PREFILL_THRESHOLD:-999999}"
ENABLE_LAYER_COALESCING="${ENABLE_LAYER_COALESCING:-0}"
COALESCE_WINDOW_US="${COALESCE_WINDOW_US:-1500}"
ENABLE_LOOKAHEAD_T1="${ENABLE_LOOKAHEAD_T1:-true}"
case "${ENABLE_LOOKAHEAD_T1,,}" in
  1|true|yes|on) LOOKAHEAD_T1_JSON=true ;;
  *) LOOKAHEAD_T1_JSON=false ;;
esac
STRIPE_THRESHOLD="${STRIPE_THRESHOLD:-262144}"
WATCHDOG_TIMEOUT_MS="${WATCHDOG_TIMEOUT_MS:-60000.0}"
HEADLESS="${HEADLESS:-0}"
ENABLE_MOONCAKE_KV="${ENABLE_MOONCAKE_KV:-0}"
LOG_FILE="${LOG_FILE:-/tmp/vllm_e2e_logs/attn_${PORT}.log}"

if [ "${ATTN_TP}" -eq 1 ]; then
  if [ "${ENABLE_MTP}" = "1" ] && [ "${MTP_TOKENS}" -ge 3 ]; then
    DEFAULT_CAPTURE_SIZES='[1,2,4,8,12,16,20,24,28,32,40,48,56,64,80,96,112,128,160,192,224,256,320,384,512,640]'
  else
    DEFAULT_CAPTURE_SIZES='[1,2,4,8,12,16,20,24,28,32,40,48,56,64,80,96,112,128,160,192,224,256,320,384,512]'
  fi
else
  DEFAULT_CAPTURE_SIZES='[1,2,4,8,12,16,20,24,28,32,40,48,56,64,80,96,112,128,160,192,224,256,320,384,448,512,640,768,896,1024]'
fi
CUDAGRAPH_CAPTURE_SIZES="${CUDAGRAPH_CAPTURE_SIZES:-${DEFAULT_CAPTURE_SIZES}}"

AFD_EXTRA="{\"coord_host\":\"${XMESH_COORD_HOST}\",\"coord_port\":${XMESH_COORD_PORT},\"control_host\":\"${XMESH_CTRL_HOST}\",\"control_port\":${XMESH_CTRL_PORT},\"devices\":\"${XMESH_DEVICES}\",\"rail_affinity\":\"${XMESH_RAIL_AFFINITY}\",\"rail_mode\":\"auto\",\"mr_mode\":\"auto\",\"stripe_threshold\":${STRIPE_THRESHOLD},\"max_tokens_per_peer\":${MAX_TOKENS_PER_PEER},\"max_padded_rows\":${MAX_PADDED_ROWS},\"max_microbatches\":3,\"num_experts\":${NUM_EXPERTS},\"num_redundant_experts\":${NUM_REDUNDANT_EXPERTS},\"top_k\":8,\"hidden_size\":6144,\"timeout_s\":900,\"watchdog_timeout_ms\":${WATCHDOG_TIMEOUT_MS},\"graph_mode\":${GRAPH_MODE},\"wire_dtype\":\"${WIRE_DTYPE}\",\"enable_lookahead_t1\":${LOOKAHEAD_T1_JSON},\"enable_dynamic_eplb\":false,\"arch_name\":\"glm53_mla_dsa\",\"attn_group_id\":${ATTN_GROUP_ID},\"num_attn_groups\":${NUM_ATTN_GROUPS},\"attn_group_size\":${ATTN_GROUP_SIZE}}"
AFD_CONFIG="{\"afd\":{\"role\":\"attention\",\"connector\":\"XMeshAFDConnectorV2\",\"host\":\"${XMESH_COORD_HOST}\",\"port\":${XMESH_COORD_PORT},\"num_attention_ranks\":${NUM_ATTENTION_RANKS},\"num_ffn_ranks\":${NUM_FFN_RANKS},\"compute_gate_on_attention\":true,\"afd_process_group_timeout_s\":900,\"connector_extra_config\":${AFD_EXTRA}}}"
COMP_CFG="{\"mode\":0,\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":${CUDAGRAPH_CAPTURE_SIZES}}"

EXTRA_ARGS=()
if [ "${ATTN_TP}" -gt 1 ]; then
  EXTRA_ARGS+=(--disable-custom-all-reduce)
fi
if [ "${ENFORCE_EAGER}" = "1" ]; then
  EXTRA_ARGS+=(--enforce-eager)
fi
if [ "${NUM_AFD_STAGES}" = "2" ]; then
  EXTRA_ARGS+=(--enable-dbo --ubatch-size 2 --dbo-decode-token-threshold "${DBO_DECODE_THRESHOLD}" --dbo-prefill-token-threshold "${DBO_PREFILL_THRESHOLD}")
fi
if [ "${ATTN_DP}" -gt 1 ]; then
  export AFD_DISABLE_SP_MOE=1
  EXTRA_ARGS+=(--data-parallel-size-local "${ATTN_DP_LOCAL}" --data-parallel-address "${DP_ADDRESS}" --data-parallel-rpc-port "${DP_RPC_PORT:-29560}")
  if [ "${HEADLESS}" = "1" ] || [ "${ATTN_DP_START_RANK}" != "0" ]; then
    EXTRA_ARGS+=(--data-parallel-start-rank "${ATTN_DP_START_RANK}" --headless)
  fi
fi
if [ "${ENABLE_MTP}" = "1" ] && [ "${MTP_TOKENS}" -gt 0 ]; then
  EXTRA_ARGS+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_TOKENS}}")
fi
if [ "${ENABLE_ASYNC_SCHEDULING}" = "1" ]; then
  EXTRA_ARGS+=(--async-scheduling)
fi
if [ "${ENABLE_MOONCAKE_KV}" = "1" ]; then
  PKG_PATH=$(python3 -c "import sysconfig; print(sysconfig.get_path('purelib'))")
  export LD_LIBRARY_PATH="${PKG_PATH}/mooncake:${LD_LIBRARY_PATH}"
  export VLLM_MOONCAKE_BOOTSTRAP_PORT="${VLLM_MOONCAKE_BOOTSTRAP_PORT:-8999}"
  KV_TRANSFER='{"kv_connector":"MooncakeConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"device_name":"ib7s400p0,ib7s400p1,ib7s400p2,ib7s400p3,ib7s400p4,ib7s400p5,ib7s400p6,ib7s400p7","mooncake_protocol":"rdma"}}'
  EXTRA_ARGS+=(--kv-transfer-config "${KV_TRANSFER}")
fi

nohup vllm serve "${MODEL_PATH}" \
  --served-model-name glm-5.3 \
  --trust-remote-code \
  --dtype auto \
  --host "${NODE_IP}" \
  --port "${PORT}" \
  --distributed-executor-backend mp \
  --data-parallel-size "${ATTN_DP}" \
  --tensor-parallel-size "${ATTN_TP}" \
  --enable-expert-parallel \
  --moe-backend auto \
  --compilation-config "${COMP_CFG}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --kv-cache-dtype "${KV_CACHE_DTYPE}" \
  --block-size 64 \
  --max-model-len "${MAX_MODEL_LEN}" \
  --enable-prefix-caching \
  --prefix-caching-hash-algo sha256 \
  --enable-chunked-prefill \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --additional-config "${AFD_CONFIG}" \
  "${EXTRA_ARGS[@]}" \
  > "${LOG_FILE}" 2>&1 < /dev/null &

echo "VLLM_E2E_ATTN_STARTED PID=$! HOST=${NODE_IP}:${PORT} DP=${ATTN_DP} TP=${ATTN_TP} NUM_A=${NUM_ATTENTION_RANKS} NUM_F=${NUM_FFN_RANKS} WIRE=${WIRE_DTYPE} GRAPH=${GRAPH_MODE} EAGER=${ENFORCE_EAGER} STAGES=${NUM_AFD_STAGES} DBO_THRESH=${DBO_DECODE_THRESHOLD} MTP=${ENABLE_MTP}:${MTP_TOKENS} ADAPTIVE_MTP=${ENABLE_ADAPTIVE_MTP} ASYNC=${ENABLE_ASYNC_SCHEDULING} LOOKAHEAD=${LOOKAHEAD_T1_JSON} RAIL=${XMESH_RAIL_AFFINITY} MAX_LEN=${MAX_MODEL_LEN} LOG=${LOG_FILE}"
