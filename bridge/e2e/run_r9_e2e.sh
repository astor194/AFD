#!/usr/bin/env bash
set -Eeuo pipefail

# Round 9 End-to-End Cross-Vendor AFD Orchestrator (Software Gap Closure):
#   - C26a (3-node single-factor AITER CSV + GPU inplace MTP):
#       1P [attn-0 TP8] -> 8A [attn-1 DP8xTP1] <-> 8F [ffn-1 EP8] + pd_proxy.py
#   - C27  (4-node 31-GPU full-stack: AITER CSV + GPU inplace MTP + reverse_overlay_v2 + 2x Independent DP8):
#       1P [ffn-0 DP7] -> 2x Independent DP8 [attn-0:8200, attn-1:8201] <-> 8F [ffn-1 EP8] + pd_proxy.py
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
AITER_DP_TP1_CSV="${AITER_DP_TP1_CSV:-${DEPLOY_DIR:-/workspace/afd}/aiter_configs/a8w8_blockscale_tuned_gemm_dp_tp1.csv}"

case "${MODE}" in
  c26a-p0)
    exec env \
      ENABLE_DFKV=0 OMP_NUM_THREADS=1 \
      NODE_IP="${NODE_ATTN0_IP}" PORT="${PORT:-8100}" \
      ENABLE_MOONCAKE_KV=1 MTP_TOKENS="${MTP_TOKENS:-3}" \
      MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}" \
      bash "${SCRIPT_DIR}/start_p0_rocm.sh" "$@"
    ;;
  c26a-da)
    exec env \
      ENABLE_DFKV=0 XMESH_RAIL_AFFINITY=pcie_1to1 OMP_NUM_THREADS=1 \
      NODE_IP="${NODE_ATTN1_IP}" PORT="${PORT:-8200}" \
      ATTN_DP=8 ATTN_DP_LOCAL=8 ATTN_DP_START_RANK=0 ATTN_TP=1 HEADLESS=0 \
      ATTN_GROUP_ID=0 NUM_ATTN_GROUPS=1 ATTN_GROUP_SIZE=8 \
      NUM_ATTENTION_RANKS=8 NUM_FFN_RANKS=8 \
      XMESH_COORD_HOST="${IPOIB_ATTN1}" \
      MAX_NUM_SEQS="${MAX_NUM_SEQS:-128}" \
      MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}" \
      ENABLE_MOONCAKE_KV=1 \
      GRAPH_MODE="${GRAPH_MODE:-true}" ENFORCE_EAGER="${ENFORCE_EAGER:-0}" \
      ENABLE_MTP="${ENABLE_MTP:-1}" MTP_TOKENS="${MTP_TOKENS:-3}" \
      ROCM_MLA_SPARSE_INPLACE_DRAFT="${ROCM_MLA_SPARSE_INPLACE_DRAFT:-1}" \
      AITER_CONFIG_GEMM_A8W8_BLOCKSCALE="${AITER_CONFIG_GEMM_A8W8_BLOCKSCALE:-${AITER_DP_TP1_CSV}}" \
      NUM_AFD_STAGES="${NUM_AFD_STAGES:-1}" \
      bash "${SCRIPT_DIR}/start_a_vllm.sh" "$@"
    ;;
  c26a-df)
    exec env \
      ENABLE_DFKV=0 XMESH_RAIL_AFFINITY=pcie_1to1 OMP_NUM_THREADS=1 \
      FFN_HOST_IP="${NODE_FFN1_IP}" FFN_PORT="${FFN_PORT:-8210}" \
      NUM_ATTENTION_RANKS=8 NUM_FFN_RANKS=8 \
      NUM_ATTN_GROUPS=1 ATTN_GROUP_SIZE=8 \
      XMESH_COORD_HOST="${IPOIB_ATTN1}" \
      MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}" \
      GRAPH_MODE="${GRAPH_MODE:-true}" ENFORCE_EAGER="${ENFORCE_EAGER:-0}" \
      NUM_AFD_STAGES="${NUM_AFD_STAGES:-1}" \
      bash "${SCRIPT_DIR}/start_f_vllm.sh" "$@"
    ;;
  c26a-proxy)
    mkdir -p /tmp/vllm_e2e_logs
    nohup python3 "${SCRIPT_DIR}/pd_proxy.py" \
      --host 0.0.0.0 \
      --port "${PROXY_PORT:-8001}" \
      --prefill-url "http://${NODE_ATTN0_IP}:${P0_PORT:-8100}" \
      --bootstrap-url "http://${NODE_ATTN0_IP}:${P0_BOOTSTRAP_PORT:-8998}" \
      --decode-url "http://${NODE_ATTN1_IP}:${DA_PORT:-8200}" \
      --decode-policy "${DECODE_POLICY:-prefix_least_inflight}" \
      > /tmp/vllm_e2e_logs/c26a_pd_proxy.log 2>&1 < /dev/null &
    echo "C26A_PD_PROXY_STARTED PID=$! PORT=${PROXY_PORT:-8001}"
    ;;
  c27-p0)
    exec env \
      ENABLE_DFKV=0 OMP_NUM_THREADS=1 \
      NODE_IP="${NODE_FFN0_IP}" PORT="${PORT:-8100}" \
      MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}" \
      ENABLE_MTP="${ENABLE_MTP:-1}" MTP_TOKENS="${MTP_TOKENS:-3}" \
      MOONCAKE_CROSS_VERSION_COMPAT="${MOONCAKE_CROSS_VERSION_COMPAT:-1}" \
      MOONCAKE_PULL_READ_MODE="${MOONCAKE_PULL_READ_MODE:-producer}" \
      MOONCAKE_REVERSE_OVERLAY_V2="${MOONCAKE_REVERSE_OVERLAY_V2:-1}" \
      MOONCAKE_REVERSE_CONVERT_ON_PRODUCER="${MOONCAKE_REVERSE_CONVERT_ON_PRODUCER:-0}" \
      bash "${SCRIPT_DIR}/start_ffn_p0_cuda.sh" "$@"
    ;;
  c27-a0)
    exec env \
      ENABLE_DFKV=0 XMESH_RAIL_AFFINITY=pcie_1to1 OMP_NUM_THREADS=1 \
      NODE_IP="${NODE_ATTN0_IP}" PORT="${PORT:-8200}" \
      ATTN_DP=8 ATTN_DP_LOCAL=8 ATTN_DP_START_RANK=0 ATTN_TP=1 HEADLESS=0 \
      ATTN_GROUP_ID=0 NUM_ATTN_GROUPS=2 ATTN_GROUP_SIZE=8 \
      NUM_ATTENTION_RANKS=16 NUM_FFN_RANKS=8 \
      XMESH_COORD_HOST="${IPOIB_ATTN0}" XMESH_CTRL_HOST="${IPOIB_ATTN0}" XMESH_CTRL_PORT="${XMESH_CTRL_PORT_0:-29556}" \
      DP_ADDRESS=127.0.0.1 DP_RPC_PORT="${DP_RPC_PORT_0:-29560}" \
      MAX_NUM_SEQS="${MAX_NUM_SEQS:-128}" \
      MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}" \
      ENABLE_MOONCAKE_KV=1 \
      MOONCAKE_CROSS_VENDOR_SRC=cuda_fn MOONCAKE_CONVERT_MLA_FP8=1 \
      MOONCAKE_CROSS_VERSION_COMPAT="${MOONCAKE_CROSS_VERSION_COMPAT:-1}" \
      MOONCAKE_PULL_READ_MODE="${MOONCAKE_PULL_READ_MODE:-consumer}" \
      MOONCAKE_REVERSE_OVERLAY_V2="${MOONCAKE_REVERSE_OVERLAY_V2:-1}" \
      MOONCAKE_REVERSE_CONVERT_ON_PRODUCER="${MOONCAKE_REVERSE_CONVERT_ON_PRODUCER:-0}" \
      GRAPH_MODE="${GRAPH_MODE:-true}" ENFORCE_EAGER="${ENFORCE_EAGER:-0}" \
      ENABLE_MTP="${ENABLE_MTP:-1}" MTP_TOKENS="${MTP_TOKENS:-3}" \
      ROCM_MLA_SPARSE_INPLACE_DRAFT="${ROCM_MLA_SPARSE_INPLACE_DRAFT:-1}" \
      AITER_CONFIG_GEMM_A8W8_BLOCKSCALE="${AITER_CONFIG_GEMM_A8W8_BLOCKSCALE:-${AITER_DP_TP1_CSV}}" \
      NUM_AFD_STAGES="${NUM_AFD_STAGES:-1}" \
      bash "${SCRIPT_DIR}/start_a_vllm.sh" "$@"
    ;;
  c27-a1)
    exec env \
      ENABLE_DFKV=0 XMESH_RAIL_AFFINITY=pcie_1to1 OMP_NUM_THREADS=1 \
      NODE_IP="${NODE_ATTN1_IP}" PORT="${PORT:-8201}" \
      ATTN_DP=8 ATTN_DP_LOCAL=8 ATTN_DP_START_RANK=0 ATTN_TP=1 HEADLESS=0 \
      ATTN_GROUP_ID=1 NUM_ATTN_GROUPS=2 ATTN_GROUP_SIZE=8 \
      NUM_ATTENTION_RANKS=16 NUM_FFN_RANKS=8 \
      XMESH_COORD_HOST="${IPOIB_ATTN0}" XMESH_CTRL_HOST="${IPOIB_ATTN1}" XMESH_CTRL_PORT="${XMESH_CTRL_PORT_1:-29557}" \
      DP_ADDRESS=127.0.0.1 DP_RPC_PORT="${DP_RPC_PORT_1:-29561}" \
      MAX_NUM_SEQS="${MAX_NUM_SEQS:-128}" \
      MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}" \
      ENABLE_MOONCAKE_KV=1 \
      MOONCAKE_CROSS_VENDOR_SRC=cuda_fn MOONCAKE_CONVERT_MLA_FP8=1 \
      MOONCAKE_CROSS_VERSION_COMPAT="${MOONCAKE_CROSS_VERSION_COMPAT:-1}" \
      MOONCAKE_PULL_READ_MODE="${MOONCAKE_PULL_READ_MODE:-consumer}" \
      MOONCAKE_REVERSE_OVERLAY_V2="${MOONCAKE_REVERSE_OVERLAY_V2:-1}" \
      MOONCAKE_REVERSE_CONVERT_ON_PRODUCER="${MOONCAKE_REVERSE_CONVERT_ON_PRODUCER:-0}" \
      GRAPH_MODE="${GRAPH_MODE:-true}" ENFORCE_EAGER="${ENFORCE_EAGER:-0}" \
      ENABLE_MTP="${ENABLE_MTP:-1}" MTP_TOKENS="${MTP_TOKENS:-3}" \
      ROCM_MLA_SPARSE_INPLACE_DRAFT="${ROCM_MLA_SPARSE_INPLACE_DRAFT:-1}" \
      AITER_CONFIG_GEMM_A8W8_BLOCKSCALE="${AITER_CONFIG_GEMM_A8W8_BLOCKSCALE:-${AITER_DP_TP1_CSV}}" \
      NUM_AFD_STAGES="${NUM_AFD_STAGES:-1}" \
      bash "${SCRIPT_DIR}/start_a_vllm.sh" "$@"
    ;;
  c27-f)
    exec env \
      ENABLE_DFKV=0 XMESH_RAIL_AFFINITY=pcie_1to1 OMP_NUM_THREADS=1 \
      FFN_HOST_IP="${NODE_FFN1_IP}" FFN_PORT="${FFN_PORT:-8210}" \
      NUM_ATTENTION_RANKS=16 NUM_FFN_RANKS=8 \
      NUM_ATTN_GROUPS=2 ATTN_GROUP_SIZE=8 \
      ATTN_GROUP_ENDPOINTS="${IPOIB_ATTN0}:${XMESH_CTRL_PORT_0:-29556},${IPOIB_ATTN1}:${XMESH_CTRL_PORT_1:-29557}" \
      FFN_ARB_HOST=127.0.0.1 FFN_ARB_PORT="${FFN_ARB_PORT:-29580}" \
      XMESH_COORD_HOST="${IPOIB_ATTN0}" \
      MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}" \
      GRAPH_MODE="${GRAPH_MODE:-true}" ENFORCE_EAGER="${ENFORCE_EAGER:-0}" \
      NUM_AFD_STAGES="${NUM_AFD_STAGES:-1}" \
      bash "${SCRIPT_DIR}/start_f_vllm.sh" "$@"
    ;;
  c27-proxy)
    mkdir -p /tmp/vllm_e2e_logs
    nohup python3 "${SCRIPT_DIR}/pd_proxy.py" \
      --host 0.0.0.0 \
      --port "${PROXY_PORT:-8001}" \
      --prefill-url "http://${NODE_FFN0_IP}:${P0_PORT:-8100}" \
      --bootstrap-url "http://${NODE_FFN0_IP}:${P0_BOOTSTRAP_PORT:-8998}" \
      --decode-url "http://${NODE_ATTN0_IP}:${DA0_PORT:-8200}" \
      --decode-url "http://${NODE_ATTN1_IP}:${DA1_PORT:-8201}" \
      --decode-policy "${DECODE_POLICY:-prefix_least_inflight}" \
      > /tmp/vllm_e2e_logs/c27_pd_proxy.log 2>&1 < /dev/null &
    echo "C27_PD_PROXY_STARTED PID=$! PORT=${PROXY_PORT:-8001}"
    ;;
  bench)
    exec bash "${SCRIPT_DIR}/run_vllm_e2e_bench.sh" "$@"
    ;;
  *)
    cat <<EOF
Usage: bash run_r9_e2e.sh <mode>
Modes:
  c26a-{p0,da,df,proxy}   1P[attn-0] -> 8A[attn-1 DP8xTP1] <-> 8F[ffn-1] (AITER CSV + GPU inplace MTP)
  c27-{p0,a0,a1,f,proxy}  1P[ffn-0] -> 2x Independent DP8 [attn-0:8200, attn-1:8201] <-> 8F[ffn-1]
  bench                   Run official vllm benchmark suite
EOF
    ;;
esac
