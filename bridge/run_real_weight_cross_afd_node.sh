#!/usr/bin/env bash
set -Eeuo pipefail

# Per-node multi-GPU launcher for Path 2: real_weight_glm53_cross_afd_bench.py
# Usage:
#   attn-0 (8x ROCm-Accelerator, A ranks 0..7):  NODE_ROLE=A RANK_OFFSET=0  LOCAL_GPUS=8 MODEL_DIR=${MODEL_DIR_ATTN:-/models/GLM-5.3} bash run_real_weight_cross_afd_node.sh
#   attn-1 (8x ROCm-Accelerator, A ranks 8..15): NODE_ROLE=A RANK_OFFSET=8  LOCAL_GPUS=8 MODEL_DIR=${MODEL_DIR_ATTN:-/models/GLM-5.3} bash run_real_weight_cross_afd_node.sh
#   ffn-0 (7x CUDA-Accelerator,   F ranks 0..6):  NODE_ROLE=F RANK_OFFSET=0  LOCAL_GPUS=7 MODEL_DIR=${MODEL_DIR_FFN:-/models/GLM-5.3-NVFP4} bash run_real_weight_cross_afd_node.sh

export ENABLE_DFKV="${ENABLE_DFKV:-0}"
if [ "${ENABLE_DFKV}" != "0" ]; then
  echo "ERROR: ENABLE_DFKV must be 0 (got ${ENABLE_DFKV})" >&2
  exit 1
fi

NODE_ROLE="${NODE_ROLE:?NODE_ROLE must be A or F}"
RANK_OFFSET="${RANK_OFFSET:-0}"
LOCAL_GPUS="${LOCAL_GPUS:-8}"
NUM_A="${NUM_A:-16}"
NUM_F="${NUM_F:-7}"
F_GPUS="${F_GPUS:-${LOCAL_GPUS}}"
F_HOST="${F_HOST:-}"
F_POD="${F_POD:-}"
ATTN_TP="${ATTN_TP:-8}"
COORD_HOST="${COORD_HOST:-198.51.100.11}"
COORD_PORT="${COORD_PORT:-29555}"
MODEL_DIR="${MODEL_DIR:?MODEL_DIR must be set}"
XMESH_DIR="${XMESH_DIR:-${DEPLOY_DIR:-/workspace/afd}/xmesh}"
BRIDGE_DIR="${BRIDGE_DIR:-${DEPLOY_DIR:-/workspace/afd}/bridge}"
OUT_DIR="${OUT_DIR:-/tmp/xmesh-afd-results}"
DEVICES="${DEVICES:-auto}"
RAIL_AFFINITY="${RAIL_AFFINITY:-pcie_1to1}"
KV_HBM_FRAC="${KV_HBM_FRAC:-0.87}"
KV_DTYPE="${KV_DTYPE:-fp8}"
STAGES="${STAGES:-1 2 3}"
CONCURRENCIES="${CONCURRENCIES:-32 64 128 256 512 768 1024}"

export PYTHONPATH="${BRIDGE_DIR}:${XMESH_DIR}:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="${XMESH_DIR}:${LD_LIBRARY_PATH:-}"
export XMESH_COORD_TIMEOUT_S="${XMESH_COORD_TIMEOUT_S:-600}"

mkdir -p "${OUT_DIR}"

PIDS=()
for ((i=0; i<LOCAL_GPUS; i++)); do
  ROLE_RANK=$((RANK_OFFSET + i))
  OUT_JSON="${OUT_DIR}/rank_${NODE_ROLE}_${ROLE_RANK}.json"
  LOG_FILE="${OUT_DIR}/rank_${NODE_ROLE}_${ROLE_RANK}.log"
  # shellcheck disable=SC2086
  python3 "${BRIDGE_DIR}/real_weight_glm53_cross_afd_bench.py" \
    --role "${NODE_ROLE}" \
    --role-rank "${ROLE_RANK}" \
    --num-a "${NUM_A}" \
    --num-f "${NUM_F}" \
    --f-gpus "${F_GPUS}" \
    --f-host "${F_HOST}" \
    --f-pod "${F_POD}" \
    --attn-tp "${ATTN_TP}" \
    --coord-host "${COORD_HOST:-127.0.0.1}" \
    --coord-port "${COORD_PORT}" \
    --model-dir "${MODEL_DIR:-/models}" \
    --device "cuda:${i}" \
    --devices "${DEVICES}" \
    --rail-affinity "${RAIL_AFFINITY}" \
    --local-gpu-id "${i}" \
    --kv-hbm-fraction "${KV_HBM_FRAC}" \
    --kv-dtype "${KV_DTYPE}" \
    --stages ${STAGES} \
    --concurrencies ${CONCURRENCIES} \
    --output-json "${OUT_JSON}" \
    > "${LOG_FILE}" 2>&1 &
  PIDS+=($!)
done

FAILED=0
for pid in "${PIDS[@]}"; do
  if ! wait "${pid}"; then
    FAILED=1
  fi
done

if [ "${FAILED}" != "0" ]; then
  echo "ERROR: One or more ${NODE_ROLE} worker ranks failed; check ${OUT_DIR}" >&2
  exit 1
fi

echo "SUCCESS: ${NODE_ROLE} ranks [${RANK_OFFSET}..$((RANK_OFFSET + LOCAL_GPUS - 1))] completed -> ${OUT_DIR}"
