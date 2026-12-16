#!/usr/bin/env bash
set -Eeuo pipefail

# Cross-Vendor AFD FFN Pool Launcher (supports 7x CUDA-Accelerator EP7, 8x CUDA-Accelerator EP8, and multi-node 8xK FFN pools)
# Auto-derives EPLB redundancy:
#   - 256 % NUM_FFN_RANKS == 0 (e.g. 8x CUDA-Accelerator EP8 -> 32/GPU): num_redundant_experts=0, no --enable-eplb
#   - 256 % NUM_FFN_RANKS != 0 (e.g. 7x CUDA-Accelerator EP7 -> 37/GPU): num_redundant_experts=NUM_FFN_RANKS-(256%NUM_FFN_RANKS)=3

while [ "$#" -gt 0 ]; do
  case "$1" in
    --f-gpus)
      export F_GPUS="${2:?missing --f-gpus value}"
      shift 2
      ;;
    --f-host)
      export FFN_HOST_IP="${2:?missing --f-host value}"
      shift 2
      ;;
    --f-pod)
      export F_POD="${2:?missing --f-pod value}"
      shift 2
      ;;
    *)
      echo "ERROR: unknown argument for start_ffn-0_xmesh_ffn.sh: $1" >&2
      exit 1
      ;;
  esac
done

export ENABLE_DFKV="${ENABLE_DFKV:-0}"
if [ "${ENABLE_DFKV}" != "0" ]; then
  echo "ERROR: ENABLE_DFKV must be 0 (got ${ENABLE_DFKV})" >&2
  exit 1
fi

export F_GPUS="${F_GPUS:-${NUM_FFN_RANKS:-7}}"
if [ "${F_GPUS}" -le 0 ]; then
  echo "ERROR: F_GPUS must be > 0 (got ${F_GPUS})" >&2
  exit 1
fi
export NUM_FFN_RANKS="${NUM_FFN_RANKS:-${F_GPUS}}"
export FFN_DP_LOCAL="${FFN_DP_LOCAL:-${F_GPUS}}"
export FFN_DP_START_RANK="${FFN_DP_START_RANK:-0}"
export NUM_ATTENTION_RANKS="${NUM_ATTENTION_RANKS:-16}"
export NUM_EXPERTS="${NUM_EXPERTS:-256}"

REM=$((NUM_EXPERTS % NUM_FFN_RANKS))
if [ "${REM}" -eq 0 ]; then
  AUTO_REDUNDANT=0
else
  AUTO_REDUNDANT=$((NUM_FFN_RANKS - REM))
fi
export NUM_REDUNDANT_EXPERTS="${NUM_REDUNDANT_EXPERTS:-${AUTO_REDUNDANT}}"

if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
  CUDA_VISIBLE_DEVICES="$(seq -s, 0 $((F_GPUS - 1)))"
fi
export CUDA_VISIBLE_DEVICES

pkill -9 -f 'vllm|VLLM::|multiprocessing' || true
sleep 2

export PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_PLUGINS=afd
export VLLM_USE_V1=1
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_SERVER_DEV_MODE=1
export VLLM_ENGINE_READY_TIMEOUT_S=3600

if [ "${NUM_REDUNDANT_EXPERTS}" -gt 0 ]; then
  export AFD_ALLOW_FFN_EPLB=1
else
  export AFD_ALLOW_FFN_EPLB=0
fi

export MODEL_PATH="${MODEL_PATH:-${MODEL_DIR_FFN:-/models/GLM-5.3-NVFP4}}"
export FFN_HOST_IP="${FFN_HOST_IP:-192.0.2.21}"
export FFN_PORT="${FFN_PORT:-8210}"
export XMESH_COORD_HOST="${XMESH_COORD_HOST:-198.51.100.11}"
export XMESH_COORD_PORT="${XMESH_COORD_PORT:-29555}"
export XMESH_CTRL_PORT="${XMESH_CTRL_PORT:-29556}"
export XMESH_DEVICES="${XMESH_DEVICES:-auto}"
export XMESH_RAIL_AFFINITY="${XMESH_RAIL_AFFINITY:-pcie_1to1}"
if [ "${XMESH_RAIL_AFFINITY}" != "pcie_1to1" ]; then
  echo "ERROR: Multi-GPU mode requires XMESH_RAIL_AFFINITY=pcie_1to1 (got ${XMESH_RAIL_AFFINITY})" >&2
  exit 1
fi
export XMESH_DIR="${XMESH_DIR:-${DEPLOY_DIR:-/workspace/afd}/xmesh}"
export BRIDGE_DIR="${BRIDGE_DIR:-${DEPLOY_DIR:-/workspace/afd}/bridge}"
export MOE_BACKEND="${MOE_BACKEND:-cutlass}"
export NUM_AFD_STAGES="${NUM_AFD_STAGES:-2}"
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-256}"
export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"

export PYTHONPATH="${BRIDGE_DIR}:${XMESH_DIR}:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="${XMESH_DIR}:${LD_LIBRARY_PATH:-}"

python3 -c "import sitecustomize, xmesh_afd_connector; assert sitecustomize.install_xmesh_afd_plugin()"

AFD_EXTRA="{\"coord_host\":\"${XMESH_COORD_HOST}\",\"coord_port\":${XMESH_COORD_PORT},\"control_port\":${XMESH_CTRL_PORT},\"devices\":\"${XMESH_DEVICES}\",\"rail_affinity\":\"${XMESH_RAIL_AFFINITY}\",\"rail_mode\":\"auto\",\"mr_mode\":\"auto\",\"max_tokens_per_peer\":1024,\"max_microbatches\":3,\"num_experts\":${NUM_EXPERTS},\"num_redundant_experts\":${NUM_REDUNDANT_EXPERTS},\"top_k\":8,\"hidden_size\":6144}"
AFD_CONFIG="{\"afd\":{\"role\":\"ffn\",\"connector\":\"XMeshAFDConnector\",\"host\":\"${XMESH_COORD_HOST}\",\"port\":${XMESH_COORD_PORT},\"num_attention_ranks\":${NUM_ATTENTION_RANKS},\"num_ffn_ranks\":${NUM_FFN_RANKS},\"compute_gate_on_attention\":true,\"afd_process_group_timeout_s\":600,\"connector_extra_config\":${AFD_EXTRA}}}"
COMP_CFG='{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16,24,32,48,64,96,128,256]}'

EXTRA_ARGS=()
if [ "${NUM_REDUNDANT_EXPERTS}" -gt 0 ]; then
  EXTRA_ARGS+=(--enable-eplb --eplb-config "{\"num_redundant_experts\":${NUM_REDUNDANT_EXPERTS}}")
fi
if [ "${FFN_DP_LOCAL}" -ne "${NUM_FFN_RANKS}" ]; then
  EXTRA_ARGS+=(--data-parallel-size-local "${FFN_DP_LOCAL}" --data-parallel-start-rank "${FFN_DP_START_RANK}")
  if [ "${FFN_DP_START_RANK}" != "0" ]; then
    EXTRA_ARGS+=(--headless)
  fi
fi
if [ "${NUM_AFD_STAGES}" = "2" ]; then
  EXTRA_ARGS+=(--enable-dbo --ubatch-size 2 --dbo-decode-token-threshold 32 --dbo-prefill-token-threshold 999999)
fi

mkdir -p /workspace/logs
LOG_FILE="${LOG_FILE:-/workspace/logs/xmesh_ffn_ep${NUM_FFN_RANKS}.log}"

nohup vllm serve "${MODEL_PATH}" \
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
  --max-model-len 65536 \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --additional-config "${AFD_CONFIG}" \
  "${EXTRA_ARGS[@]}" \
  > "${LOG_FILE}" 2>&1 < /dev/null &

echo "XMESH_FFN_EP${NUM_FFN_RANKS}_STARTED PID=$! LOG=${LOG_FILE} REDUNDANT=${NUM_REDUNDANT_EXPERTS}"
