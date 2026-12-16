#!/usr/bin/env bash
set -Eeuo pipefail

# Run official 64k_hit90_out2048 benchmark suite against live AFD endpoint.
# Reuses ${DEPLOY_DIR:-/workspace/afd}/bench/run_suite.sh
# with 100% identical dataset & metric definitions as C01/C05/C07.

BASE_URL="${BASE_URL:-http://127.0.0.1:8001}"
EXP_ID="${EXP_ID:-c21_vllm_e2e_afd}"
CONFIG_NAME="${CONFIG_NAME:-r6_vllm_e2e_cross_afd}"
CONCURRENCIES="${CONCURRENCIES:-64,128,192,256,320}"
MULT="${MULT:-2}"
MIN_PROMPTS="${MIN_PROMPTS:-16}"
WARMUP_PROMPTS="${WARMUP_PROMPTS:-16}"
WARMUP_CONC="${WARMUP_CONC:-8}"
METRICS_URLS="${METRICS_URLS:-main=${BASE_URL}/metrics}"
RESULTS_ROOT="${RESULTS_ROOT:-${DEPLOY_DIR:-/workspace/afd}/results/vllm_e2e}"
DATASET_DIR="${DATASET_DIR:-${DEPLOY_DIR:-/workspace/afd}/data}"
BENCH_SH="${BENCH_SH:-${DEPLOY_DIR:-/workspace/afd}/bench/run_suite.sh}"
TOKENIZER="${TOKENIZER:-${MODEL_DIR:-/models/GLM-5.3}}"
STOP_TPOT_MS="${STOP_TPOT_MS:-0}"

mkdir -p "${RESULTS_ROOT}"

bash "${BENCH_SH}" \
  --base-url "${BASE_URL}" \
  --model glm-5.3 \
  --tokenizer "${TOKENIZER}" \
  --exp-id "${EXP_ID}" \
  --config-name "${CONFIG_NAME}" \
  --preset 64k_hit90_out2048 \
  --dataset-dir "${DATASET_DIR}" \
  --concurrencies "${CONCURRENCIES}" \
  --mult "${MULT}" \
  --min-prompts "${MIN_PROMPTS}" \
  --warmup-prompts "${WARMUP_PROMPTS}" \
  --warmup-conc "${WARMUP_CONC}" \
  --metrics-urls "${METRICS_URLS}" \
  --results-root "${RESULTS_ROOT}" \
  --stop-tpot-ms "${STOP_TPOT_MS}"
