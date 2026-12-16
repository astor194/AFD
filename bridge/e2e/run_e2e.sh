#!/usr/bin/env bash
set -Eeuo pipefail

# Round 7 End-to-End Cross-Vendor AFD Orchestrator for afd-cluster:
#   - Path 1 (2-node): 8A [attn-0] <-> 8F [ffn-1]
#   - C22b (3-node unified AFD): 16A [attn-0+attn-1 DP2xTP8] <-> 8F [ffn-1 EP8]
#   - C22a (3-node PD+AFD): 1P [attn-0] + (8A [attn-1] <-> 8F [ffn-1]) + pd_proxy.py
#   - C23a (4-node PD+AFD): 1P [ffn-0 DP7] + (16A [attn-0+attn-1 DP2xTP8] <-> 8F [ffn-1 EP8]) + pd_proxy.py
#   - C23b (4-node Collab): (16A [attn-0+attn-1 DP2xTP8] <-> 8F [ffn-1 EP8]) + ffn-0 DP7 + c23_collab_proxy.py
#   - bench: official 64k_hit90_out2048 suite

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
NODE_FFN0_IP="${NODE_FFN0_IP:-192.0.2.19}"
IPOIB_ATTN0="${IPOIB_ATTN0:-198.51.100.11}"
IPOIB_ATTN1="${IPOIB_ATTN1:-198.51.100.12}"

case "${MODE}" in
  path1-2node-a)
    exec env \
      ENABLE_DFKV=0 XMESH_RAIL_AFFINITY=pcie_1to1 OMP_NUM_THREADS=1 \
      NODE_IP="${NODE_ATTN0_IP}" PORT="${PORT:-8200}" \
      ATTN_DP=1 ATTN_DP_LOCAL=1 ATTN_DP_START_RANK=0 ATTN_TP=8 \
      NUM_ATTENTION_RANKS=8 NUM_FFN_RANKS=8 \
      XMESH_COORD_HOST="${IPOIB_ATTN0}" \
      GRAPH_MODE="${GRAPH_MODE:-true}" ENFORCE_EAGER="${ENFORCE_EAGER:-0}" \
      ENABLE_MTP="${ENABLE_MTP:-1}" MTP_TOKENS="${MTP_TOKENS:-3}" \
      NUM_AFD_STAGES="${NUM_AFD_STAGES:-1}" \
      bash "${SCRIPT_DIR}/start_a_vllm.sh" "$@"
    ;;
  path1-2node-f)
    exec env \
      ENABLE_DFKV=0 XMESH_RAIL_AFFINITY=pcie_1to1 OMP_NUM_THREADS=1 \
      FFN_HOST_IP="${NODE_FFN1_IP}" FFN_PORT="${FFN_PORT:-8210}" \
      NUM_ATTENTION_RANKS=8 NUM_FFN_RANKS=8 \
      XMESH_COORD_HOST="${IPOIB_ATTN0}" \
      GRAPH_MODE="${GRAPH_MODE:-true}" ENFORCE_EAGER="${ENFORCE_EAGER:-0}" \
      NUM_AFD_STAGES="${NUM_AFD_STAGES:-1}" \
      bash "${SCRIPT_DIR}/start_f_vllm.sh" "$@"
    ;;
  c22b-a0)
    exec env \
      ENABLE_DFKV=0 XMESH_RAIL_AFFINITY=pcie_1to1 OMP_NUM_THREADS=1 \
      NODE_IP="${NODE_ATTN0_IP}" PORT="${PORT:-8200}" \
      ATTN_DP=2 ATTN_DP_LOCAL=1 ATTN_DP_START_RANK=0 ATTN_TP=8 \
      NUM_ATTENTION_RANKS=16 NUM_FFN_RANKS=8 \
      XMESH_COORD_HOST="${IPOIB_ATTN0}" \
      GRAPH_MODE="${GRAPH_MODE:-true}" ENFORCE_EAGER="${ENFORCE_EAGER:-0}" \
      ENABLE_MTP="${ENABLE_MTP:-1}" MTP_TOKENS="${MTP_TOKENS:-3}" \
      NUM_AFD_STAGES="${NUM_AFD_STAGES:-1}" \
      bash "${SCRIPT_DIR}/start_a_vllm.sh" "$@"
    ;;
  c22b-a1)
    exec env \
      ENABLE_DFKV=0 XMESH_RAIL_AFFINITY=pcie_1to1 OMP_NUM_THREADS=1 \
      NODE_IP="${NODE_ATTN1_IP}" PORT="${PORT:-8200}" \
      ATTN_DP=2 ATTN_DP_LOCAL=1 ATTN_DP_START_RANK=1 ATTN_TP=8 HEADLESS=1 \
      NUM_ATTENTION_RANKS=16 NUM_FFN_RANKS=8 \
      XMESH_COORD_HOST="${IPOIB_ATTN0}" \
      GRAPH_MODE="${GRAPH_MODE:-true}" ENFORCE_EAGER="${ENFORCE_EAGER:-0}" \
      ENABLE_MTP="${ENABLE_MTP:-1}" MTP_TOKENS="${MTP_TOKENS:-3}" \
      NUM_AFD_STAGES="${NUM_AFD_STAGES:-1}" \
      bash "${SCRIPT_DIR}/start_a_vllm.sh" "$@"
    ;;
  c22b-f)
    exec env \
      ENABLE_DFKV=0 XMESH_RAIL_AFFINITY=pcie_1to1 OMP_NUM_THREADS=1 \
      FFN_HOST_IP="${NODE_FFN1_IP}" FFN_PORT="${FFN_PORT:-8210}" \
      NUM_ATTENTION_RANKS=16 NUM_FFN_RANKS=8 \
      XMESH_COORD_HOST="${IPOIB_ATTN0}" \
      GRAPH_MODE="${GRAPH_MODE:-true}" ENFORCE_EAGER="${ENFORCE_EAGER:-0}" \
      NUM_AFD_STAGES="${NUM_AFD_STAGES:-1}" \
      bash "${SCRIPT_DIR}/start_f_vllm.sh" "$@"
    ;;
  c22a-p0)
    exec env \
      ENABLE_DFKV=0 OMP_NUM_THREADS=1 \
      NODE_IP="${NODE_ATTN0_IP}" PORT="${PORT:-8100}" \
      ENABLE_MOONCAKE_KV=1 MTP_TOKENS="${MTP_TOKENS:-3}" \
      bash "${SCRIPT_DIR}/start_p0_rocm.sh" "$@"
    ;;
  c22a-da)
    exec env \
      ENABLE_DFKV=0 XMESH_RAIL_AFFINITY=pcie_1to1 OMP_NUM_THREADS=1 \
      NODE_IP="${NODE_ATTN1_IP}" PORT="${PORT:-8200}" \
      ATTN_DP=1 ATTN_DP_LOCAL=1 ATTN_DP_START_RANK=0 ATTN_TP=8 \
      NUM_ATTENTION_RANKS=8 NUM_FFN_RANKS=8 \
      XMESH_COORD_HOST="${IPOIB_ATTN1}" \
      ENABLE_MOONCAKE_KV=1 \
      GRAPH_MODE="${GRAPH_MODE:-true}" ENFORCE_EAGER="${ENFORCE_EAGER:-0}" \
      ENABLE_MTP="${ENABLE_MTP:-1}" MTP_TOKENS="${MTP_TOKENS:-3}" \
      NUM_AFD_STAGES="${NUM_AFD_STAGES:-1}" \
      bash "${SCRIPT_DIR}/start_a_vllm.sh" "$@"
    ;;
  c22a-df)
    exec env \
      ENABLE_DFKV=0 XMESH_RAIL_AFFINITY=pcie_1to1 OMP_NUM_THREADS=1 \
      FFN_HOST_IP="${NODE_FFN1_IP}" FFN_PORT="${FFN_PORT:-8210}" \
      NUM_ATTENTION_RANKS=8 NUM_FFN_RANKS=8 \
      XMESH_COORD_HOST="${IPOIB_ATTN1}" \
      GRAPH_MODE="${GRAPH_MODE:-true}" ENFORCE_EAGER="${ENFORCE_EAGER:-0}" \
      NUM_AFD_STAGES="${NUM_AFD_STAGES:-1}" \
      bash "${SCRIPT_DIR}/start_f_vllm.sh" "$@"
    ;;
  c22a-proxy)
    mkdir -p /tmp/vllm_e2e_logs
    nohup python3 "${SCRIPT_DIR}/pd_proxy.py" \
      --host 0.0.0.0 \
      --port "${PROXY_PORT:-8001}" \
      --prefill-url "http://${NODE_ATTN0_IP}:${P0_PORT:-8100}" \
      --bootstrap-url "http://${NODE_ATTN0_IP}:${P0_BOOTSTRAP_PORT:-8998}" \
      --decode-url "http://${NODE_ATTN1_IP}:${DA_PORT:-8200}" \
      > /tmp/vllm_e2e_logs/c22a_pd_proxy.log 2>&1 < /dev/null &
    echo "C22A_PD_PROXY_STARTED PID=$! PORT=${PROXY_PORT:-8001}"
    ;;
  c23a-p0)
    exec env \
      ENABLE_DFKV=0 OMP_NUM_THREADS=1 \
      NODE_IP="${NODE_FFN0_IP}" PORT="${PORT:-8100}" \
      ENABLE_MTP="${ENABLE_MTP:-1}" MTP_TOKENS="${MTP_TOKENS:-3}" \
      bash "${SCRIPT_DIR}/start_ffn_p0_cuda.sh" "$@"
    ;;
  c23a-a0)
    exec env \
      ENABLE_DFKV=0 XMESH_RAIL_AFFINITY=pcie_1to1 OMP_NUM_THREADS=1 \
      NODE_IP="${NODE_ATTN0_IP}" PORT="${PORT:-8200}" \
      ATTN_DP=2 ATTN_DP_LOCAL=1 ATTN_DP_START_RANK=0 ATTN_TP=8 \
      NUM_ATTENTION_RANKS=16 NUM_FFN_RANKS=8 \
      XMESH_COORD_HOST="${IPOIB_ATTN0}" \
      ENABLE_MOONCAKE_KV=1 \
      MOONCAKE_CROSS_VENDOR_SRC=cuda_fn MOONCAKE_CONVERT_MLA_FP8=1 \
      GRAPH_MODE="${GRAPH_MODE:-true}" ENFORCE_EAGER="${ENFORCE_EAGER:-0}" \
      ENABLE_MTP="${ENABLE_MTP:-1}" MTP_TOKENS="${MTP_TOKENS:-3}" \
      NUM_AFD_STAGES="${NUM_AFD_STAGES:-1}" \
      bash "${SCRIPT_DIR}/start_a_vllm.sh" "$@"
    ;;
  c23a-a1)
    exec env \
      ENABLE_DFKV=0 XMESH_RAIL_AFFINITY=pcie_1to1 OMP_NUM_THREADS=1 \
      NODE_IP="${NODE_ATTN1_IP}" PORT="${PORT:-8200}" \
      ATTN_DP=2 ATTN_DP_LOCAL=1 ATTN_DP_START_RANK=1 ATTN_TP=8 HEADLESS=1 \
      NUM_ATTENTION_RANKS=16 NUM_FFN_RANKS=8 \
      XMESH_COORD_HOST="${IPOIB_ATTN0}" \
      ENABLE_MOONCAKE_KV=1 \
      MOONCAKE_CROSS_VENDOR_SRC=cuda_fn MOONCAKE_CONVERT_MLA_FP8=1 \
      GRAPH_MODE="${GRAPH_MODE:-true}" ENFORCE_EAGER="${ENFORCE_EAGER:-0}" \
      ENABLE_MTP="${ENABLE_MTP:-1}" MTP_TOKENS="${MTP_TOKENS:-3}" \
      NUM_AFD_STAGES="${NUM_AFD_STAGES:-1}" \
      bash "${SCRIPT_DIR}/start_a_vllm.sh" "$@"
    ;;
  c23a-f)
    exec env \
      ENABLE_DFKV=0 XMESH_RAIL_AFFINITY=pcie_1to1 OMP_NUM_THREADS=1 \
      FFN_HOST_IP="${NODE_FFN1_IP}" FFN_PORT="${FFN_PORT:-8210}" \
      NUM_ATTENTION_RANKS=16 NUM_FFN_RANKS=8 \
      XMESH_COORD_HOST="${IPOIB_ATTN0}" \
      GRAPH_MODE="${GRAPH_MODE:-true}" ENFORCE_EAGER="${ENFORCE_EAGER:-0}" \
      NUM_AFD_STAGES="${NUM_AFD_STAGES:-1}" \
      bash "${SCRIPT_DIR}/start_f_vllm.sh" "$@"
    ;;
  c23a-proxy)
    mkdir -p /tmp/vllm_e2e_logs
    nohup python3 "${SCRIPT_DIR}/pd_proxy.py" \
      --host 0.0.0.0 \
      --port "${PROXY_PORT:-8001}" \
      --prefill-url "http://${NODE_FFN0_IP}:${P0_PORT:-8100}" \
      --bootstrap-url "http://${NODE_FFN0_IP}:${P0_BOOTSTRAP_PORT:-8998}" \
      --decode-url "http://${NODE_ATTN0_IP}:${DA_PORT:-8200}" \
      > /tmp/vllm_e2e_logs/c23a_pd_proxy.log 2>&1 < /dev/null &
    echo "C23A_PD_PROXY_STARTED PID=$! PORT=${PROXY_PORT:-8001}"
    ;;
  c23b-a0)
    exec env \
      ENABLE_DFKV=0 XMESH_RAIL_AFFINITY=pcie_1to1 OMP_NUM_THREADS=1 \
      NODE_IP="${NODE_ATTN0_IP}" PORT="${PORT:-8200}" \
      ATTN_DP=2 ATTN_DP_LOCAL=1 ATTN_DP_START_RANK=0 ATTN_TP=8 \
      NUM_ATTENTION_RANKS=16 NUM_FFN_RANKS=8 \
      XMESH_COORD_HOST="${IPOIB_ATTN0}" \
      GRAPH_MODE="${GRAPH_MODE:-true}" ENFORCE_EAGER="${ENFORCE_EAGER:-0}" \
      ENABLE_MTP="${ENABLE_MTP:-1}" MTP_TOKENS="${MTP_TOKENS:-3}" \
      NUM_AFD_STAGES="${NUM_AFD_STAGES:-1}" \
      bash "${SCRIPT_DIR}/start_a_vllm.sh" "$@"
    ;;
  c23b-a1)
    exec env \
      ENABLE_DFKV=0 XMESH_RAIL_AFFINITY=pcie_1to1 OMP_NUM_THREADS=1 \
      NODE_IP="${NODE_ATTN1_IP}" PORT="${PORT:-8200}" \
      ATTN_DP=2 ATTN_DP_LOCAL=1 ATTN_DP_START_RANK=1 ATTN_TP=8 HEADLESS=1 \
      NUM_ATTENTION_RANKS=16 NUM_FFN_RANKS=8 \
      XMESH_COORD_HOST="${IPOIB_ATTN0}" \
      GRAPH_MODE="${GRAPH_MODE:-true}" ENFORCE_EAGER="${ENFORCE_EAGER:-0}" \
      ENABLE_MTP="${ENABLE_MTP:-1}" MTP_TOKENS="${MTP_TOKENS:-3}" \
      NUM_AFD_STAGES="${NUM_AFD_STAGES:-1}" \
      bash "${SCRIPT_DIR}/start_a_vllm.sh" "$@"
    ;;
  c23b-f)
    exec env \
      ENABLE_DFKV=0 XMESH_RAIL_AFFINITY=pcie_1to1 OMP_NUM_THREADS=1 \
      FFN_HOST_IP="${NODE_FFN1_IP}" FFN_PORT="${FFN_PORT:-8210}" \
      NUM_ATTENTION_RANKS=16 NUM_FFN_RANKS=8 \
      XMESH_COORD_HOST="${IPOIB_ATTN0}" \
      GRAPH_MODE="${GRAPH_MODE:-true}" ENFORCE_EAGER="${ENFORCE_EAGER:-0}" \
      NUM_AFD_STAGES="${NUM_AFD_STAGES:-1}" \
      bash "${SCRIPT_DIR}/start_f_vllm.sh" "$@"
    ;;
  c23b-collab)
    exec env \
      ENABLE_DFKV=0 OMP_NUM_THREADS=1 \
      NODE_IP="${NODE_FFN0_IP}" PORT="${PORT:-8200}" \
      ENABLE_MTP="${ENABLE_MTP:-1}" MTP_TOKENS="${MTP_TOKENS:-3}" \
      bash "${SCRIPT_DIR}/start_ffn_dp7_direct.sh" "$@"
    ;;
  c23b-proxy)
    mkdir -p /tmp/vllm_e2e_logs
    nohup python3 "${SCRIPT_DIR}/c23_collab_proxy.py" \
      --host 0.0.0.0 \
      --port "${PROXY_PORT:-8001}" \
      --afd-url "http://${NODE_ATTN0_IP}:${AFD_PORT:-8200}" \
      --collab-url "http://${NODE_FFN0_IP}:${COLLAB_PORT:-8200}" \
      --afd-metrics-url "http://${NODE_ATTN0_IP}:${AFD_PORT:-8200}/metrics" \
      --collab-metrics-url "http://${NODE_FFN0_IP}:${COLLAB_PORT:-8200}/metrics" \
      > /tmp/vllm_e2e_logs/c23b_collab_proxy.log 2>&1 < /dev/null &
    echo "C23B_COLLAB_PROXY_STARTED PID=$! PORT=${PROXY_PORT:-8001}"
    ;;
  bench)
    exec bash "${SCRIPT_DIR}/run_vllm_e2e_bench.sh" "$@"
    ;;
  *)
    cat <<EOF
Usage: bash run_e2e.sh <mode>
Modes:
  path1-2node-{a,f}
  c22b-{a0,a1,f}
  c22a-{p0,da,df,proxy}
  c23a-{p0,a0,a1,f,proxy}
  c23b-{a0,a1,f,collab,proxy}
  bench
EOF
    ;;
esac
