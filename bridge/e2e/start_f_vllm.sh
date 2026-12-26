#!/usr/bin/env bash
set -Eeuo pipefail

# Start FFN-side vLLM 0.32.0 (CUDA NVFP4 EP8/EP7) with XMeshAFDConnectorV2 on ffn-1.
# Injects GPFS VLLM32 + FlashInfer 0.7.0.post1 + humming_kernels + afd_plugin without
# modifying container site-packages.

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
mkdir -p "${LOCAL_XMESH}" /tmp/vllm_e2e_logs

# Copy & build libxmesh_ibverbs.so locally on this container
cp -f "${REPO_ROOT}/xmesh/"*.py "${REPO_ROOT}/xmesh/"*.h "${REPO_ROOT}/xmesh/"*.cpp "${REPO_ROOT}/xmesh/Makefile" "${REPO_ROOT}/xmesh/build.sh" "${LOCAL_XMESH}/"
if [ ! -f "${LOCAL_XMESH}/libxmesh_ibverbs.so" ] || [ "${REBUILD_XMESH:-1}" = "1" ]; then
  make -C "${LOCAL_XMESH}" libxmesh_ibverbs.so
fi

UV_ARCH="${UV_ARCHIVE_DIR:-/opt/uv/archive-v0}"
VLLM32="${VLLM32:-${UV_ARCH}/XUMW3o8V8ysmhjC6}"
FI32="${FI32:-${UV_ARCH}/Cyw40qO7KHh9LxIo}"
FI_CUBIN="${FI_CUBIN:-${UV_ARCH}/qpSdtc_XnJW4nXnD}"
FI_JIT="${FI_JIT:-${UV_ARCH}/T1V7F9RIjSgpZe5O/flashinfer_jit_cache-0.7.0.post1+cu130.data/purelib}"
FI_SM100="${FI_SM100:-${UV_ARCH}/wkh7InoyWjCJ8rkQ/flashinfer_jit_cache_sm100a-0.7.0.post1+cu130.data/purelib}"
HUMMING="${HUMMING:-${UV_ARCH}/xafaEFme3yS4iDtP}"
AFD32="${AFD32:-${AFD_PLUGIN_DIR:-/opt/afd/afd-plugin}}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
# Use 8B doorbell writes instead of 64B BlueFlame WC to reduce HCA post_send latency
export MLX5_SHUT_UP_BF="${MLX5_SHUT_UP_BF:-1}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export FLASHINFER_DISABLE_VERSION_CHECK=1
export VLLM_PLUGINS=afd
export VLLM_USE_V1=1
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_SERVER_DEV_MODE=1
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
export XMESH_F_EP_TIGHT_M_CAP="${XMESH_F_EP_TIGHT_M_CAP:-1}"
export XMESH_F_EP_SKEW_FACTOR="${XMESH_F_EP_SKEW_FACTOR:-2.5}"
export XMESH_F_DIRECT_KWAY_MOE="${XMESH_F_DIRECT_KWAY_MOE:-0}"
export XMESH_F_DIRECT_KWAY_MAX_U="${XMESH_F_DIRECT_KWAY_MAX_U:-512}"

export NUM_FFN_RANKS="${NUM_FFN_RANKS:-8}"
export NUM_ATTENTION_RANKS="${NUM_ATTENTION_RANKS:-8}"
export NUM_EXPERTS="${NUM_EXPERTS:-256}"
REM=$((NUM_EXPERTS % NUM_FFN_RANKS))
if [ "${REM}" -eq 0 ]; then AUTO_RED=0; else AUTO_RED=$((NUM_FFN_RANKS - REM)); fi
export NUM_REDUNDANT_EXPERTS="${NUM_REDUNDANT_EXPERTS:-${AUTO_RED}}"
if [ "${NUM_REDUNDANT_EXPERTS}" -gt 0 ]; then
  export AFD_ALLOW_FFN_EPLB=1
else
  export AFD_ALLOW_FFN_EPLB=0
fi

export PYTHONPATH="${BRIDGE_DIR}:${LOCAL_XMESH}:${REPO_ROOT}/kernels:${REPO_ROOT}/overlay:${VLLM32}:${FI32}:${FI_CUBIN}:${FI_JIT}:${FI_SM100}:${HUMMING}:${AFD32}:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="${LOCAL_XMESH}:${LD_LIBRARY_PATH:-}"

python3 -c "import sitecustomize, xmesh_afd_connector_v2, flashinfer, flashinfer.comm, flashinfer_jit_cache; assert hasattr(flashinfer_jit_cache, 'get_jit_cache_providers'); assert sitecustomize.install_xmesh_afd_plugin(); from afd_plugin.connectors.gpu.deepep_m2n.nvfp4_experts import NvFp4ExpertWeights"

MODEL_PATH="${MODEL_PATH:-/models/GLM-5.3-NVFP4}"
FFN_HOST_IP="${FFN_HOST_IP:-192.0.2.25}"
FFN_PORT="${FFN_PORT:-8210}"
XMESH_COORD_HOST="${XMESH_COORD_HOST:-198.51.100.11}"
XMESH_COORD_PORT="${XMESH_COORD_PORT:-29555}"
XMESH_CTRL_PORT="${XMESH_CTRL_PORT:-29556}"
XMESH_DEVICES="${XMESH_DEVICES:-auto}"
MOE_BACKEND="${MOE_BACKEND:-cutlass}"
WIRE_DTYPE="${WIRE_DTYPE:-fp8_blk128}"
GRAPH_MODE="${GRAPH_MODE:-true}"
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"
MAX_TOKENS_PER_PEER="${MAX_TOKENS_PER_PEER:-4096}"
MAX_PADDED_ROWS="${MAX_PADDED_ROWS:-65536}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-256}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
NUM_AFD_STAGES="${NUM_AFD_STAGES:-1}"
DBO_DECODE_THRESHOLD="${DBO_DECODE_THRESHOLD:-32}"
DBO_PREFILL_THRESHOLD="${DBO_PREFILL_THRESHOLD:-999999}"
ENABLE_F_DBO="${ENABLE_F_DBO:-0}"
WATCHDOG_TIMEOUT_MS="${WATCHDOG_TIMEOUT_MS:-60000.0}"
NUM_ATTN_GROUPS="${NUM_ATTN_GROUPS:-1}"
ATTN_GROUP_SIZE="${ATTN_GROUP_SIZE:-8}"
ATTN_GROUP_ENDPOINTS="${ATTN_GROUP_ENDPOINTS:-}"
FFN_ARB_HOST="${FFN_ARB_HOST:-127.0.0.1}"
FFN_ARB_PORT="${FFN_ARB_PORT:-29580}"
ENABLE_LAYER_COALESCING="${ENABLE_LAYER_COALESCING:-0}"
export COALESCE_WINDOW_US="${COALESCE_WINDOW_US:-4000}"
export COALESCE_ACQUIRE_WINDOW_US="${COALESCE_ACQUIRE_WINDOW_US:-35000}"
ACTIVE_GROUP_TTL_MS="${ACTIVE_GROUP_TTL_MS:-250.0}"
case "${ENABLE_LAYER_COALESCING,,}" in
  1|true|yes|on) COALESCING_JSON=true ;;
  *) COALESCING_JSON=false ;;
esac
ENABLE_LOOKAHEAD_T1="${ENABLE_LOOKAHEAD_T1:-true}"
case "${ENABLE_LOOKAHEAD_T1,,}" in
  1|true|yes|on) LOOKAHEAD_T1_JSON=true ;;
  *) LOOKAHEAD_T1_JSON=false ;;
esac
case "${XMESH_F_EP_TIGHT_M_CAP,,}" in
  1|true|yes|on) EP_TIGHT_M_CAP_JSON=true ;;
  *) EP_TIGHT_M_CAP_JSON=false ;;
esac
case "${XMESH_F_DIRECT_KWAY_MOE,,}" in
  1|true|yes|on) DIRECT_KWAY_MOE_JSON=true ;;
  *) DIRECT_KWAY_MOE_JSON=false ;;
esac
STRIPE_THRESHOLD="${STRIPE_THRESHOLD:-262144}"
LOG_FILE="${LOG_FILE:-/tmp/vllm_e2e_logs/ffn_ep${NUM_FFN_RANKS}.log}"

AFD_EXTRA="{\"coord_host\":\"${XMESH_COORD_HOST}\",\"coord_port\":${XMESH_COORD_PORT},\"control_port\":${XMESH_CTRL_PORT},\"devices\":\"${XMESH_DEVICES}\",\"rail_affinity\":\"${XMESH_RAIL_AFFINITY}\",\"rail_mode\":\"auto\",\"mr_mode\":\"auto\",\"stripe_threshold\":${STRIPE_THRESHOLD},\"max_tokens_per_peer\":${MAX_TOKENS_PER_PEER},\"max_padded_rows\":${MAX_PADDED_ROWS},\"max_microbatches\":3,\"num_experts\":${NUM_EXPERTS},\"num_redundant_experts\":${NUM_REDUNDANT_EXPERTS},\"top_k\":8,\"hidden_size\":6144,\"timeout_s\":900,\"watchdog_timeout_ms\":${WATCHDOG_TIMEOUT_MS},\"graph_mode\":${GRAPH_MODE},\"wire_dtype\":\"${WIRE_DTYPE}\",\"enable_lookahead_t1\":${LOOKAHEAD_T1_JSON},\"enable_dynamic_eplb\":false,\"arch_name\":\"glm53_mla_dsa\",\"ep_tight_m_cap\":${EP_TIGHT_M_CAP_JSON},\"ep_skew_factor\":${XMESH_F_EP_SKEW_FACTOR},\"direct_kway_moe\":${DIRECT_KWAY_MOE_JSON},\"direct_kway_max_u\":${XMESH_F_DIRECT_KWAY_MAX_U},\"num_attn_groups\":${NUM_ATTN_GROUPS},\"attn_group_size\":${ATTN_GROUP_SIZE},\"attn_group_endpoints\":\"${ATTN_GROUP_ENDPOINTS}\",\"ffn_arb_host\":\"${FFN_ARB_HOST}\",\"ffn_arb_port\":${FFN_ARB_PORT},\"enable_layer_coalescing\":${COALESCING_JSON},\"coalesce_window_us\":${COALESCE_WINDOW_US},\"active_group_ttl_ms\":${ACTIVE_GROUP_TTL_MS}}"
AFD_CONFIG="{\"afd\":{\"role\":\"ffn\",\"connector\":\"XMeshAFDConnectorV2\",\"host\":\"${XMESH_COORD_HOST}\",\"port\":${XMESH_COORD_PORT},\"num_attention_ranks\":${NUM_ATTENTION_RANKS},\"num_ffn_ranks\":${NUM_FFN_RANKS},\"compute_gate_on_attention\":true,\"afd_process_group_timeout_s\":900,\"connector_extra_config\":${AFD_EXTRA}}}"
COMP_CFG='{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,12,16,20,24,28,32,40,48,56,64,80,96,112,128,160,192,224,256,320,384,448,512,640,768,896,1024]}'

EXTRA_ARGS=()
if [ "${ENFORCE_EAGER}" = "1" ]; then
  EXTRA_ARGS+=(--enforce-eager)
fi
if [ "${NUM_REDUNDANT_EXPERTS}" -gt 0 ]; then
  EXTRA_ARGS+=(--enable-eplb --eplb-config "{\"num_redundant_experts\":${NUM_REDUNDANT_EXPERTS}}")
fi
if [ "${ENABLE_F_DBO}" = "1" ] && [ "${NUM_AFD_STAGES}" = "2" ]; then
  EXTRA_ARGS+=(--enable-dbo --ubatch-size 2 --dbo-decode-token-threshold "${DBO_DECODE_THRESHOLD}" --dbo-prefill-token-threshold "${DBO_PREFILL_THRESHOLD}")
fi

nohup python3 -m vllm.entrypoints.cli.main serve "${MODEL_PATH}" \
  --served-model-name glm-5.3 \
  --host "${FFN_HOST_IP}" \
  --port "${FFN_PORT}" \
  --trust-remote-code \
  --distributed-executor-backend mp \
  --data-parallel-size "${NUM_FFN_RANKS}" \
  --tensor-parallel-size 1 \
  --enable-expert-parallel \
  --all2all-backend allgather_reducescatter \
  --moe-backend "${MOE_BACKEND}" \
  --compilation-config "${COMP_CFG}" \
  --gpu-memory-utilization 0.90 \
  --kv-cache-dtype fp8 \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --additional-config "${AFD_CONFIG}" \
  "${EXTRA_ARGS[@]}" \
  > "${LOG_FILE}" 2>&1 < /dev/null &

echo "VLLM_E2E_FFN_STARTED PID=$! HOST=${FFN_HOST_IP}:${FFN_PORT} EP=${NUM_FFN_RANKS} NUM_A=${NUM_ATTENTION_RANKS} WIRE=${WIRE_DTYPE} GRAPH=${GRAPH_MODE} EAGER=${ENFORCE_EAGER} MOE=${MOE_BACKEND} COALESCE=${COALESCING_JSON}(track=${COALESCE_WINDOW_US}us,acquire=${COALESCE_ACQUIRE_WINDOW_US}us) STAGES=${NUM_AFD_STAGES} TIGHT_M=${EP_TIGHT_M_CAP_JSON}(skew=${XMESH_F_EP_SKEW_FACTOR}) LOOKAHEAD=${LOOKAHEAD_T1_JSON} RAIL=${XMESH_RAIL_AFFINITY} MAX_LEN=${MAX_MODEL_LEN} LOG=${LOG_FILE}"
