#!/usr/bin/env bash
set -Eeuo pipefail

# Start Plan B Decode Pool node (D-A on attn-1 or D-F on ffn-1) backed by v3_single_graph.
# Zero modifications to v3_single_graph; enforces ENABLE_DFKV=0, pcie_1to1, OMP_NUM_THREADS=1,
# and VLLM32_PATH on ffn-1.

export ENABLE_DFKV="${ENABLE_DFKV:-0}"
if [ "${ENABLE_DFKV}" != "0" ]; then
  echo "ERROR: ENABLE_DFKV must be 0 (got ${ENABLE_DFKV})" >&2
  exit 1
fi

NODE_ROLE="${NODE_ROLE:?NODE_ROLE must be A or F}"
LOCAL_GPUS="${LOCAL_GPUS:-8}"
NUM_A="${NUM_A:-8}"
NUM_F="${NUM_F:-8}"
ATTN_TP="${ATTN_TP:-8}"
COORD_HOST="${COORD_HOST:-198.51.100.12}"
COORD_PORT="${COORD_PORT:-29575}"
STEP_HOST="${STEP_HOST:-127.0.0.1}"
STEP_PORT="${STEP_PORT:-29600}"
BCAST_PORT="${BCAST_PORT:-29601}"
MODEL_DIR="${MODEL_DIR:-${MODEL_DIR:-/models/GLM-5.3}}"
F_MODEL_DIR="${F_MODEL_DIR:-/models/GLM-5.3-NVFP4}"
KV_HBM_FRAC="${KV_HBM_FRAC:-0.80}"
STAGES="${STAGES:-2}"
BUCKETS="${BUCKETS:-64,128,256,384}"
NVFP4_KERNEL="${NVFP4_KERNEL:-cutlass}"
WATCHDOG_MS="${WATCHDOG_MS:-5000}"
LOG_DIR="${LOG_DIR:-/tmp/vllm_e2e_logs/plan_b_${NODE_ROLE}}"
export XMESH_RAIL_AFFINITY="${XMESH_RAIL_AFFINITY:-pcie_1to1}"
if [ "${XMESH_RAIL_AFFINITY}" != "pcie_1to1" ]; then
  echo "ERROR: XMESH_RAIL_AFFINITY must be pcie_1to1 (got ${XMESH_RAIL_AFFINITY})" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
E2E_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
V3_ROOT="${V3_SINGLE_GRAPH_DIR:-${DEPLOY_DIR:-/workspace/afd}/v3_single_graph}"
if [ ! -d "${V3_ROOT}" ]; then
  V3_ROOT="$(cd "${E2E_ROOT}/.." && pwd)/v3_single_graph"
fi

LOCAL_XMESH="/tmp/plan_b_xmesh"
mkdir -p "${LOCAL_XMESH}" "${LOG_DIR}"
cp -f "${V3_ROOT}/xmesh_v2/"*.py "${V3_ROOT}/xmesh_v2/"*.h "${V3_ROOT}/xmesh_v2/"*.cpp "${V3_ROOT}/xmesh_v2/Makefile" "${V3_ROOT}/xmesh_v2/build.sh" "${LOCAL_XMESH}/"
make -C "${LOCAL_XMESH}" libxmesh_ibverbs.so

UV_ARCH="${UV_ARCHIVE_DIR:-/opt/uv/archive-v0}"
VLLM32_PATH="${VLLM32_PATH:-${UV_ARCH}/XUMW3o8V8ysmhjC6}"
if [ "${NODE_ROLE}" = "F" ]; then
  export PYTHONPATH="${VLLM32_PATH}:${V3_ROOT}/bridge_v2:${LOCAL_XMESH}:${V3_ROOT}/kernels:${PYTHONPATH:-}"
else
  export PYTHONPATH="${V3_ROOT}/bridge_v2:${LOCAL_XMESH}:${V3_ROOT}/kernels:${PYTHONPATH:-}"
fi
export LD_LIBRARY_PATH="${LOCAL_XMESH}:${LD_LIBRARY_PATH:-}"
export V3_SINGLE_GRAPH_DIR="${V3_ROOT}"
export XMESH_V2_DIR="${LOCAL_XMESH}"
export XMESH_KERNELS_DIR="${V3_ROOT}/kernels"
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

for ((i=0; i<LOCAL_GPUS; i++)); do
  nohup python3 "${SCRIPT_DIR}/plan_b_decode_worker.py" \
    --role "${NODE_ROLE}" \
    --role-rank "${i}" \
    --num-a "${NUM_A}" \
    --num-f "${NUM_F}" \
    --attn-tp "${ATTN_TP}" \
    --coord-host "${COORD_HOST}" \
    --coord-port "${COORD_PORT}" \
    --step-host "${STEP_HOST}" \
    --step-port "${STEP_PORT}" \
    --bcast-port "${BCAST_PORT}" \
    --model-dir "${MODEL_DIR}" \
    --f-model-dir "${F_MODEL_DIR}" \
    --device "cuda:${i}" \
    --local-gpu-id "${i}" \
    --kv-hbm-fraction "${KV_HBM_FRAC}" \
    --stages "${STAGES}" \
    --buckets "${BUCKETS}" \
    --nvfp4-kernel "${NVFP4_KERNEL}" \
    --watchdog-timeout-ms "${WATCHDOG_MS}" \
    > "${LOG_DIR}/rank_${NODE_ROLE}_${i}.log" 2>&1 < /dev/null &
done

echo "PLAN_B_DECODE_${NODE_ROLE}_STARTED LOCAL_GPUS=${LOCAL_GPUS} COORD=${COORD_HOST}:${COORD_PORT} LOG_DIR=${LOG_DIR}"
