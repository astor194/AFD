#!/usr/bin/env bash
set -Eeuo pipefail

# Campaign 2 Orchestrator & Command Guide for afd-cluster Cross-Vendor End-to-End AFD.
# Supports:
#   - Path 1 (2-node): 8A [attn-0] <-> 8F [ffn-1] real vllm serve (XMeshAFDConnectorV2)
#   - Path 1 (3-node P/D+AFD): 1P [attn-0] + 8A [attn-1] <-> 8F [ffn-1] + pd_proxy.py
#   - Plan B (3-node P/D+SingleGraph): 1P [attn-0] + D-A [attn-1] <-> D-F [ffn-1] + plan_b_pd_afd_server.py
#   - bench: run official 64k_hit90_out2048 suite against active endpoint.

export ENABLE_DFKV="${ENABLE_DFKV:-0}"
if [ "${ENABLE_DFKV}" != "0" ]; then
  echo "ERROR: ENABLE_DFKV must be 0 (got ${ENABLE_DFKV})" >&2
  exit 1
fi

export OMP_NUM_THREADS=1
export XMESH_RAIL_AFFINITY="${XMESH_RAIL_AFFINITY:-pcie_1to1}"
if [ "${XMESH_RAIL_AFFINITY}" != "pcie_1to1" ]; then
  echo "ERROR: XMESH_RAIL_AFFINITY must be pcie_1to1 (got ${XMESH_RAIL_AFFINITY})" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="${1:-help}"
shift || true

NODE_ATTN0_IP="${NODE_ATTN0_IP:-192.0.2.11}"
NODE_ATTN1_IP="${NODE_ATTN1_IP:-192.0.2.12}"
NODE_FFN1_IP="${NODE_FFN1_IP:-192.0.2.25}"
IPOIB_ATTN0="${IPOIB_ATTN0:-198.51.100.11}"
IPOIB_ATTN1="${IPOIB_ATTN1:-198.51.100.12}"

case "${MODE}" in
  local-2node-a)
    exec env \
      ENABLE_DFKV=0 XMESH_RAIL_AFFINITY=pcie_1to1 OMP_NUM_THREADS=1 \
      NODE_IP="${NODE_ATTN0_IP}" PORT="${PORT:-8200}" \
      ATTN_DP=1 ATTN_DP_LOCAL=1 ATTN_DP_START_RANK=0 ATTN_TP=8 \
      NUM_ATTENTION_RANKS=8 NUM_FFN_RANKS=8 \
      XMESH_COORD_HOST="${IPOIB_ATTN0}" \
      bash "${SCRIPT_DIR}/start_a_vllm.sh" "$@"
    ;;
  local-2node-f)
    exec env \
      ENABLE_DFKV=0 XMESH_RAIL_AFFINITY=pcie_1to1 OMP_NUM_THREADS=1 \
      FFN_HOST_IP="${NODE_FFN1_IP}" FFN_PORT="${FFN_PORT:-8210}" \
      NUM_ATTENTION_RANKS=8 NUM_FFN_RANKS=8 \
      XMESH_COORD_HOST="${IPOIB_ATTN0}" \
      bash "${SCRIPT_DIR}/start_f_vllm.sh" "$@"
    ;;
  local-3node-p0)
    exec env \
      ENABLE_DFKV=0 OMP_NUM_THREADS=1 \
      NODE_IP="${NODE_ATTN0_IP}" PORT="${PORT:-8100}" \
      ENABLE_MOONCAKE_KV="${ENABLE_MOONCAKE_KV:-1}" \
      bash "${SCRIPT_DIR}/start_p0_rocm.sh" "$@"
    ;;
  local-3node-d-a)
    exec env \
      ENABLE_DFKV=0 XMESH_RAIL_AFFINITY=pcie_1to1 OMP_NUM_THREADS=1 \
      NODE_IP="${NODE_ATTN1_IP}" PORT="${PORT:-8200}" \
      ATTN_DP=1 ATTN_DP_LOCAL=1 ATTN_DP_START_RANK=0 ATTN_TP=8 \
      NUM_ATTENTION_RANKS=8 NUM_FFN_RANKS=8 \
      XMESH_COORD_HOST="${IPOIB_ATTN1}" \
      ENABLE_MOONCAKE_KV="${ENABLE_MOONCAKE_KV:-1}" \
      bash "${SCRIPT_DIR}/start_a_vllm.sh" "$@"
    ;;
  local-3node-d-f)
    exec env \
      ENABLE_DFKV=0 XMESH_RAIL_AFFINITY=pcie_1to1 OMP_NUM_THREADS=1 \
      FFN_HOST_IP="${NODE_FFN1_IP}" FFN_PORT="${FFN_PORT:-8210}" \
      NUM_ATTENTION_RANKS=8 NUM_FFN_RANKS=8 \
      XMESH_COORD_HOST="${IPOIB_ATTN1}" \
      bash "${SCRIPT_DIR}/start_f_vllm.sh" "$@"
    ;;
  local-3node-proxy)
    mkdir -p /tmp/vllm_e2e_logs
    nohup python3 "${SCRIPT_DIR}/pd_proxy.py" \
      --host 127.0.0.1 \
      --port "${PROXY_PORT:-8001}" \
      --prefill-url "http://${NODE_ATTN0_IP}:${P0_PORT:-8100}" \
      --bootstrap-url "http://${NODE_ATTN0_IP}:${P0_BOOTSTRAP_PORT:-8998}" \
      --decode-url "http://${NODE_ATTN1_IP}:${DA_PORT:-8200}" \
      > /tmp/vllm_e2e_logs/pd_proxy.log 2>&1 < /dev/null &
    echo "VLLM_E2E_PD_PROXY_STARTED PID=$! PORT=${PROXY_PORT:-8001}"
    ;;
  local-planb-p0)
    exec env \
      ENABLE_DFKV=0 OMP_NUM_THREADS=1 \
      NODE_IP="${NODE_ATTN0_IP}" PORT="${PORT:-8100}" \
      ENABLE_MOONCAKE_KV=0 MTP_TOKENS=0 \
      bash "${SCRIPT_DIR}/start_p0_rocm.sh" "$@"
    ;;
  local-planb-d-a)
    exec env \
      ENABLE_DFKV=0 XMESH_RAIL_AFFINITY=pcie_1to1 OMP_NUM_THREADS=1 \
      NODE_ROLE=A LOCAL_GPUS=8 NUM_A=8 NUM_F=8 ATTN_TP=8 \
      COORD_HOST="${IPOIB_ATTN1}" COORD_PORT="${COORD_PORT:-29575}" \
      STEP_HOST="${NODE_ATTN1_IP}" STEP_PORT="${STEP_PORT:-29600}" BCAST_PORT="${BCAST_PORT:-29601}" \
      bash "${SCRIPT_DIR}/start_plan_b_decode_node.sh" "$@"
    ;;
  local-planb-d-f)
    exec env \
      ENABLE_DFKV=0 XMESH_RAIL_AFFINITY=pcie_1to1 OMP_NUM_THREADS=1 \
      NODE_ROLE=F LOCAL_GPUS=8 NUM_A=8 NUM_F=8 ATTN_TP=8 \
      COORD_HOST="${IPOIB_ATTN1}" COORD_PORT="${COORD_PORT:-29575}" \
      STEP_HOST="${NODE_ATTN1_IP}" STEP_PORT="${STEP_PORT:-29600}" BCAST_PORT="${BCAST_PORT:-29601}" \
      bash "${SCRIPT_DIR}/start_plan_b_decode_node.sh" "$@"
    ;;
  local-planb-server)
    mkdir -p /tmp/vllm_e2e_logs
    nohup python3 "${SCRIPT_DIR}/plan_b_pd_afd_server.py" \
      --host 127.0.0.1 \
      --port "${PROXY_PORT:-8001}" \
      --prefill-url "http://${NODE_ATTN0_IP}:${P0_PORT:-8100}" \
      --step-host "${NODE_ATTN1_IP}" \
      --step-port "${STEP_PORT:-29600}" \
      --model glm-5.3 \
      --tokens-per-step "${TOKENS_PER_STEP:-1}" \
      > /tmp/vllm_e2e_logs/plan_b_server.log 2>&1 < /dev/null &
    echo "PLAN_B_SERVER_STARTED PID=$! PORT=${PROXY_PORT:-8001}"
    ;;
  smoke)
    exec python3 "${SCRIPT_DIR}/smoke_e2e_vllm.py" "$@"
    ;;
  bench)
    BASE_URL="${BASE_URL:-http://127.0.0.1:8001}"
    curl -fsS "${BASE_URL}/health" >/dev/null
    exec bash "${SCRIPT_DIR}/run_vllm_e2e_bench.sh" "$@"
    ;;
  show-commands|help|*)
    cat <<'EOF'
Usage: run_campaign2_e2e.sh <subcommand> [args...]

Subcommands (run inside target pods; all enforce ENABLE_DFKV=0, pcie_1to1, OMP_NUM_THREADS=1):
  Path 1 (2-node real vllm serve: 8A [attn-0] <-> 8F [ffn-1]):
    Pod attn-0: bash ${DEPLOY_DIR:-/workspace/afd}/scripts/run_campaign2_e2e.sh local-2node-a
    Pod ffn-1: bash ${DEPLOY_DIR:-/workspace/afd}/scripts/run_campaign2_e2e.sh local-2node-f
    Smoke:    python3 ${DEPLOY_DIR:-/workspace/afd}/scripts/smoke_e2e_vllm.py --base-url http://192.0.2.11:8200 --ffn-url http://192.0.2.25:8210

  Path 1 (3-node P/D+AFD real vllm serve: 1P [attn-0] + 8A [attn-1] <-> 8F [ffn-1]):
    Pod attn-0: bash ${DEPLOY_DIR:-/workspace/afd}/scripts/run_campaign2_e2e.sh local-3node-p0
    Pod attn-1: bash ${DEPLOY_DIR:-/workspace/afd}/scripts/run_campaign2_e2e.sh local-3node-d-a
    Pod ffn-1: bash ${DEPLOY_DIR:-/workspace/afd}/scripts/run_campaign2_e2e.sh local-3node-d-f
    Pod attn-0: bash ${DEPLOY_DIR:-/workspace/afd}/scripts/run_campaign2_e2e.sh local-3node-proxy
    Bench:    BASE_URL=http://127.0.0.1:8001 bash ${DEPLOY_DIR:-/workspace/afd}/scripts/run_campaign2_e2e.sh bench

  Plan B (fallback if ROCm v0.34 AFDAttentionModelRunnerV2 blocks):
    Pod attn-0: bash ${DEPLOY_DIR:-/workspace/afd}/scripts/run_campaign2_e2e.sh local-planb-p0
    Pod attn-1: bash ${DEPLOY_DIR:-/workspace/afd}/scripts/run_campaign2_e2e.sh local-planb-d-a
    Pod ffn-1: bash ${DEPLOY_DIR:-/workspace/afd}/scripts/run_campaign2_e2e.sh local-planb-d-f
    Pod attn-0: bash ${DEPLOY_DIR:-/workspace/afd}/scripts/run_campaign2_e2e.sh local-planb-server
    Bench:    BASE_URL=http://127.0.0.1:8001 EXP_ID=c21_planb_e2e_afd bash ${DEPLOY_DIR:-/workspace/afd}/scripts/run_campaign2_e2e.sh bench
EOF
    ;;
esac
