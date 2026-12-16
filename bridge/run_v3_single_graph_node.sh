#!/usr/bin/env bash
set -Eeuo pipefail

# Per-node multi-GPU launcher for AFD v3 Single-Graph (s5_single_graph)
# Hard invariants:
#   - ENABLE_DFKV=0 strictly enforced
#   - OMP_NUM_THREADS=1 strictly enforced
#   - --rail-affinity pcie_1to1 and --local-gpu-id per rank strictly enforced
#   - Optional VLLM32_PATH injected on F nodes (ffn-1) for native vllm_cutlass_nvfp4

export ENABLE_DFKV="${ENABLE_DFKV:-0}"
if [ "${ENABLE_DFKV}" != "0" ]; then
  echo "ERROR: ENABLE_DFKV must be 0 (got ${ENABLE_DFKV})" >&2
  exit 1
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

NODE_ROLE="${NODE_ROLE:?NODE_ROLE must be A or F}"
RANK_OFFSET="${RANK_OFFSET:-0}"
LOCAL_GPUS="${LOCAL_GPUS:-8}"
NUM_A="${NUM_A:-16}"
NUM_F="${NUM_F:-8}"
ATTN_TP="${ATTN_TP:-8}"
COORD_HOST="${COORD_HOST:-198.51.100.11}"
COORD_PORT="${COORD_PORT:-29555}"
ARCH="${ARCH:-glm53_mla_dsa}"
ABLATION_STAGE="${ABLATION_STAGE:-s5_single_graph}"
MODEL_DIR="${MODEL_DIR:-}"
F_MODEL_DIR="${F_MODEL_DIR:-${MODEL_DIR}}"
XMESH_V2_DIR="${XMESH_V2_DIR:-${DEPLOY_DIR:-/workspace/afd}/xmesh}"
KERNELS_DIR="${XMESH_KERNELS_DIR:-${DEPLOY_DIR:-/workspace/afd}/kernels}"
BRIDGE_V2_DIR="${BRIDGE_V2_DIR:-${DEPLOY_DIR:-/workspace/afd}/bridge}"
OUT_DIR="${OUT_DIR:-${OUT_DIR:-/tmp/afd_results}}"
DEVICES="${DEVICES:-auto}"
RAIL_AFFINITY="${RAIL_AFFINITY:-pcie_1to1}"
KV_HBM_FRAC="${KV_HBM_FRAC:-0.80}"
KV_DTYPE="${KV_DTYPE:-fp8}"
STAGES="${STAGES:-1 2}"
CONCURRENCIES="${CONCURRENCIES:-128 256 512 1024 2048}"
MAX_BATCH="${MAX_BATCH:-2048}"
WARMUP_ITERS="${WARMUP_ITERS:-2}"
MEASURE_ITERS="${MEASURE_ITERS:-10}"
NVFP4_KERNEL="${NVFP4_KERNEL:-cutlass}"
WATCHDOG_MS="${WATCHDOG_MS:-50}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

if [ "${RAIL_AFFINITY}" != "pcie_1to1" ]; then
  echo "ERROR: RAIL_AFFINITY must be pcie_1to1 (got ${RAIL_AFFINITY})" >&2
  exit 1
fi

export XMESH_V2_DIR
export XMESH_KERNELS_DIR="${KERNELS_DIR}"
EXTRA_PY_PATHS=""
if [ -n "${VLLM32_PATH:-}" ]; then
  EXTRA_PY_PATHS="${EXTRA_PY_PATHS}:${VLLM32_PATH}"
fi
if [ -n "${HUMMING_PATH:-}" ]; then
  EXTRA_PY_PATHS="${EXTRA_PY_PATHS}:${HUMMING_PATH}"
fi
if [ -n "${AFD_PLUGIN_PATH:-}" ]; then
  EXTRA_PY_PATHS="${EXTRA_PY_PATHS}:${AFD_PLUGIN_PATH}"
fi
export PYTHONPATH="${BRIDGE_V2_DIR}:${XMESH_V2_DIR}:${KERNELS_DIR}${EXTRA_PY_PATHS}:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="${XMESH_V2_DIR}:${LD_LIBRARY_PATH:-}"
export XMESH_COORD_TIMEOUT_S="${XMESH_COORD_TIMEOUT_S:-600}"

mkdir -p "${OUT_DIR}"

PIDS=()
for ((i=0; i<LOCAL_GPUS; i++)); do
  ROLE_RANK=$((RANK_OFFSET + i))
  OUT_JSON="${OUT_DIR}/rank_${NODE_ROLE}_${ROLE_RANK}.json"
  LOG_FILE="${OUT_DIR}/rank_${NODE_ROLE}_${ROLE_RANK}.log"
  # shellcheck disable=SC2086
  python3 "${BRIDGE_V2_DIR}/afd_v2_fused_bench.py" \
    --arch "${ARCH}" \
    --ablation-stage "${ABLATION_STAGE}" \
    --role "${NODE_ROLE}" \
    --role-rank "${ROLE_RANK}" \
    --num-a "${NUM_A}" \
    --num-f "${NUM_F}" \
    --attn-tp "${ATTN_TP}" \
    --coord-host "${COORD_HOST}" \
    --coord-port "${COORD_PORT}" \
    --model-dir "${MODEL_DIR}" \
    --f-model-dir "${F_MODEL_DIR}" \
    --device "cuda:${i}" \
    --devices "${DEVICES}" \
    --rail-affinity "${RAIL_AFFINITY}" \
    --local-gpu-id "${i}" \
    --kv-hbm-fraction "${KV_HBM_FRAC}" \
    --kv-dtype "${KV_DTYPE}" \
    --stages ${STAGES} \
    --concurrencies ${CONCURRENCIES} \
    --max-batch "${MAX_BATCH}" \
    --warmup-iters "${WARMUP_ITERS}" \
    --measure-iters "${MEASURE_ITERS}" \
    --nvfp4-kernel "${NVFP4_KERNEL}" \
    --watchdog-timeout-ms "${WATCHDOG_MS}" \
    --enable-graph-proxy \
    --output-json "${OUT_JSON}" \
    ${EXTRA_ARGS} \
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

echo "SUCCESS: ${NODE_ROLE} ranks [${RANK_OFFSET}..$((RANK_OFFSET + LOCAL_GPUS - 1))] (${ABLATION_STAGE}) -> ${OUT_DIR}"
