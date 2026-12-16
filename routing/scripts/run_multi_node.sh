#!/usr/bin/env bash
set -Eeuo pipefail
EXP_ID="camp_c_4node_multi-node_2p2d_dyn"
CONFIG_NAME="r4_2p_amd_bt32k_2d_cuda_accel_dp8_dp7_mtp4_v2overlay_dyn"
RESULTS_ROOT="/tmp/r4_res/camp_c"
EXP_DIR="${RESULTS_ROOT}/${EXP_ID}"
mkdir -p "${EXP_DIR}"

cp ${ROUTING_DIR:-./routing}/exp5_dynamic_proxy.py "${EXP_DIR}/exp5_dynamic_proxy.py"
curl -fsS -X POST http://127.0.0.1:8001/reset_stats > "${EXP_DIR}/proxy_reset.json"

bash ${BENCH_DIR:-./bench}/run_suite.sh \
  --base-url http://127.0.0.1:8001 \
  --model glm-5.3 \
  --tokenizer ${MODEL_DIR_ATTN:-/models/GLM-5.3} \
  --exp-id "${EXP_ID}" \
  --config-name "${CONFIG_NAME}" \
  --preset 64k_hit90_out2048 \
  --dataset-dir ${DATASET_DIR:-./data} \
  --concurrencies "128,192,256,320,384" \
  --mult 2 \
  --min-prompts 16 \
  --warmup-prompts 16 \
  --warmup-conc 8 \
  --metrics-urls "p0=http://192.0.2.11:8100/metrics,p1=http://192.0.2.12:8100/metrics,d0=http://192.0.2.22:8200/metrics,d1=http://192.0.2.21:8200/metrics" \
  --results-root "${RESULTS_ROOT}"

curl -fsS http://127.0.0.1:8001/stats > "${EXP_DIR}/proxy_stats.json"
curl -fsS http://127.0.0.1:8002/health > "${EXP_DIR}/direct_lb_stats.json" || true
cat "${EXP_DIR}/proxy_stats.json"
