#!/usr/bin/env bash
set -Eeuo pipefail

# Round 8 End-to-End Cross-Vendor AFD Orchestrator (DP8/DP16 x TP1 + Cross-Version Mooncake):
#   - C24a (3-node P0 single-factor): 1P [attn-0 TP8] -> 8A [attn-1 DP8xTP1] <-> 8F [ffn-1 EP8] + pd_proxy.py
#   - C25  (4-node 31-GPU showdown):  1P [ffn-0 DP7] -> 16A [attn-0+attn-1 DP16xTP1] <-> 8F [ffn-1 EP8] + pd_proxy.py
#   - C25b (4-node collab fallback):  (1P [attn-0] -> 8A [attn-1 DP8xTP1] <-> 8F [ffn-1]) + ffn-0 DP7 + c23_collab_proxy.py
#   - bench: official 64k_hit90_out2048 / 128k_hit90_out2048 suite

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
  c24a-p0)
    exec env \
      ENABLE_DFKV=0 OMP_NUM_THREADS=1 \
      NODE_IP="${NODE_ATTN0_IP}" PORT="${PORT:-8100}" \
      ENABLE_MOONCAKE_KV=1 MTP_TOKENS="${MTP_TOKENS:-3}" \
      MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}" \
      bash "${SCRIPT_DIR}/start_p0_rocm.sh" "$@"
    ;;
  c24a-da)
    exec env \
      ENABLE_DFKV=0 XMESH_RAIL_AFFINITY=pcie_1to1 OMP_NUM_THREADS=1 \
      NODE_IP="${NODE_ATTN1_IP}" PORT="${PORT:-8200}" \
      ATTN_DP=8 ATTN_DP_LOCAL=8 ATTN_DP_START_RANK=0 ATTN_TP=1 HEADLESS=0 \
      NUM_ATTENTION_RANKS=8 NUM_FFN_RANKS=8 \
      XMESH_COORD_HOST="${IPOIB_ATTN1}" \
      MAX_NUM_SEQS="${MAX_NUM_SEQS:-128}" \
      MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}" \
      ENABLE_MOONCAKE_KV=1 \
      GRAPH_MODE="${GRAPH_MODE:-true}" ENFORCE_EAGER="${ENFORCE_EAGER:-0}" \
      ENABLE_MTP="${ENABLE_MTP:-1}" MTP_TOKENS="${MTP_TOKENS:-3}" \
      NUM_AFD_STAGES="${NUM_AFD_STAGES:-1}" \
      bash "${SCRIPT_DIR}/start_a_vllm.sh" "$@"
    ;;
  c24a-df)
    exec env \
      ENABLE_DFKV=0 XMESH_RAIL_AFFINITY=pcie_1to1 OMP_NUM_THREADS=1 \
      FFN_HOST_IP="${NODE_FFN1_IP}" FFN_PORT="${FFN_PORT:-8210}" \
      NUM_ATTENTION_RANKS=8 NUM_FFN_RANKS=8 \
      XMESH_COORD_HOST="${IPOIB_ATTN1}" \
      MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}" \
      GRAPH_MODE="${GRAPH_MODE:-true}" ENFORCE_EAGER="${ENFORCE_EAGER:-0}" \
      NUM_AFD_STAGES="${NUM_AFD_STAGES:-1}" \
      bash "${SCRIPT_DIR}/start_f_vllm.sh" "$@"
    ;;
  c24a-proxy)
    mkdir -p /tmp/vllm_e2e_logs
    nohup python3 "${SCRIPT_DIR}/pd_proxy.py" \
      --host 0.0.0.0 \
      --port "${PROXY_PORT:-8001}" \
      --prefill-url "http://${NODE_ATTN0_IP}:${P0_PORT:-8100}" \
      --bootstrap-url "http://${NODE_ATTN0_IP}:${P0_BOOTSTRAP_PORT:-8998}" \
      --decode-url "http://${NODE_ATTN1_IP}:${DA_PORT:-8200}" \
      > /tmp/vllm_e2e_logs/c24a_pd_proxy.log 2>&1 < /dev/null &
    echo "C24A_PD_PROXY_STARTED PID=$! PORT=${PROXY_PORT:-8001}"
    ;;
  c25-p0)
    exec env \
      ENABLE_DFKV=0 OMP_NUM_THREADS=1 \
      NODE_IP="${NODE_FFN0_IP}" PORT="${PORT:-8100}" \
      MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}" \
      ENABLE_MTP="${ENABLE_MTP:-1}" MTP_TOKENS="${MTP_TOKENS:-3}" \
      MOONCAKE_CROSS_VERSION_COMPAT="${MOONCAKE_CROSS_VERSION_COMPAT:-1}" \
      MOONCAKE_PULL_READ_MODE="${MOONCAKE_PULL_READ_MODE:-producer}" \
      bash "${SCRIPT_DIR}/start_ffn_p0_cuda.sh" "$@"
    ;;
  c25-a0)
    exec env \
      ENABLE_DFKV=0 XMESH_RAIL_AFFINITY=pcie_1to1 OMP_NUM_THREADS=1 \
      NODE_IP="${NODE_ATTN0_IP}" PORT="${PORT:-8200}" \
      ATTN_DP=16 ATTN_DP_LOCAL=8 ATTN_DP_START_RANK=0 ATTN_TP=1 HEADLESS=0 \
      NUM_ATTENTION_RANKS=16 NUM_FFN_RANKS=8 \
      XMESH_COORD_HOST="${IPOIB_ATTN0}" \
      MAX_NUM_SEQS="${MAX_NUM_SEQS:-128}" \
      MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}" \
      ENABLE_MOONCAKE_KV=1 \
      MOONCAKE_CROSS_VENDOR_SRC=cuda_fn MOONCAKE_CONVERT_MLA_FP8=1 \
      MOONCAKE_CROSS_VERSION_COMPAT="${MOONCAKE_CROSS_VERSION_COMPAT:-1}" \
      MOONCAKE_PULL_READ_MODE="${MOONCAKE_PULL_READ_MODE:-consumer}" \
      GRAPH_MODE="${GRAPH_MODE:-true}" ENFORCE_EAGER="${ENFORCE_EAGER:-0}" \
      ENABLE_MTP="${ENABLE_MTP:-1}" MTP_TOKENS="${MTP_TOKENS:-3}" \
      NUM_AFD_STAGES="${NUM_AFD_STAGES:-1}" \
      bash "${SCRIPT_DIR}/start_a_vllm.sh" "$@"
    ;;
  c25-a1)
    exec env \
      ENABLE_DFKV=0 XMESH_RAIL_AFFINITY=pcie_1to1 OMP_NUM_THREADS=1 \
      NODE_IP="${NODE_ATTN1_IP}" PORT="${PORT:-8200}" \
      ATTN_DP=16 ATTN_DP_LOCAL=8 ATTN_DP_START_RANK=8 ATTN_TP=1 HEADLESS=1 \
      NUM_ATTENTION_RANKS=16 NUM_FFN_RANKS=8 \
      XMESH_COORD_HOST="${IPOIB_ATTN0}" \
      MAX_NUM_SEQS="${MAX_NUM_SEQS:-128}" \
      MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}" \
      ENABLE_MOONCAKE_KV=1 \
      MOONCAKE_CROSS_VENDOR_SRC=cuda_fn MOONCAKE_CONVERT_MLA_FP8=1 \
      MOONCAKE_CROSS_VERSION_COMPAT="${MOONCAKE_CROSS_VERSION_COMPAT:-1}" \
      MOONCAKE_PULL_READ_MODE="${MOONCAKE_PULL_READ_MODE:-consumer}" \
      GRAPH_MODE="${GRAPH_MODE:-true}" ENFORCE_EAGER="${ENFORCE_EAGER:-0}" \
      ENABLE_MTP="${ENABLE_MTP:-1}" MTP_TOKENS="${MTP_TOKENS:-3}" \
      NUM_AFD_STAGES="${NUM_AFD_STAGES:-1}" \
      bash "${SCRIPT_DIR}/start_a_vllm.sh" "$@"
    ;;
  c25-f)
    exec env \
      ENABLE_DFKV=0 XMESH_RAIL_AFFINITY=pcie_1to1 OMP_NUM_THREADS=1 \
      FFN_HOST_IP="${NODE_FFN1_IP}" FFN_PORT="${FFN_PORT:-8210}" \
      NUM_ATTENTION_RANKS=16 NUM_FFN_RANKS=8 \
      XMESH_COORD_HOST="${IPOIB_ATTN0}" \
      MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}" \
      GRAPH_MODE="${GRAPH_MODE:-true}" ENFORCE_EAGER="${ENFORCE_EAGER:-0}" \
      NUM_AFD_STAGES="${NUM_AFD_STAGES:-1}" \
      bash "${SCRIPT_DIR}/start_f_vllm.sh" "$@"
    ;;
  c25-proxy)
    mkdir -p /tmp/vllm_e2e_logs
    nohup python3 "${SCRIPT_DIR}/pd_proxy.py" \
      --host 0.0.0.0 \
      --port "${PROXY_PORT:-8001}" \
      --prefill-url "http://${NODE_FFN0_IP}:${P0_PORT:-8100}" \
      --bootstrap-url "http://${NODE_FFN0_IP}:${P0_BOOTSTRAP_PORT:-8998}" \
      --decode-url "http://${NODE_ATTN0_IP}:${DA_PORT:-8200}" \
      > /tmp/vllm_e2e_logs/c25_pd_proxy.log 2>&1 < /dev/null &
    echo "C25_PD_PROXY_STARTED PID=$! PORT=${PROXY_PORT:-8001}"
    ;;
  c25b-pd-proxy)
    mkdir -p /tmp/vllm_e2e_logs
    nohup python3 "${SCRIPT_DIR}/pd_proxy.py" \
      --host 0.0.0.0 \
      --port "${PD_PROXY_PORT:-8002}" \
      --prefill-url "http://${NODE_ATTN0_IP}:${P0_PORT:-8100}" \
      --bootstrap-url "http://${NODE_ATTN0_IP}:${P0_BOOTSTRAP_PORT:-8998}" \
      --decode-url "http://${NODE_ATTN1_IP}:${DA_PORT:-8200}" \
      > /tmp/vllm_e2e_logs/c25b_pd_proxy.log 2>&1 < /dev/null &
    echo "C25B_PD_PROXY_STARTED PID=$! PORT=${PD_PROXY_PORT:-8002}"
    ;;
  c25b-collab)
    exec env \
      ENABLE_DFKV=0 OMP_NUM_THREADS=1 \
      NODE_IP="${NODE_FFN0_IP}" PORT="${PORT:-8200}" \
      ENABLE_MTP="${ENABLE_MTP:-1}" MTP_TOKENS="${MTP_TOKENS:-3}" \
      bash "${SCRIPT_DIR}/start_ffn_dp7_direct.sh" "$@"
    ;;
  c25b-proxy)
    mkdir -p /tmp/vllm_e2e_logs
    nohup python3 "${SCRIPT_DIR}/c23_collab_proxy.py" \
      --host 0.0.0.0 \
      --port "${PROXY_PORT:-8001}" \
      --afd-url "http://127.0.0.1:${PD_PROXY_PORT:-8002}" \
      --collab-url "http://${NODE_FFN0_IP}:${COLLAB_PORT:-8200}" \
      --afd-capacity "${AFD_CAPACITY:-512}" \
      --collab-capacity "${COLLAB_CAPACITY:-128}" \
      --collab-max-inflight "${COLLAB_MAX_INFLIGHT:-160}" \
      --afd-metrics-url "http://${NODE_ATTN1_IP}:${DA_PORT:-8200}/metrics" \
      --collab-metrics-url "http://${NODE_FFN0_IP}:${COLLAB_PORT:-8200}/metrics" \
      > /tmp/vllm_e2e_logs/c25b_collab_proxy.log 2>&1 < /dev/null &
    echo "C25B_COLLAB_PROXY_STARTED PID=$! PORT=${PROXY_PORT:-8001}"
    ;;
  bench)
    exec bash "${SCRIPT_DIR}/run_vllm_e2e_bench.sh" "$@"
    ;;
  *)
    cat <<EOF
Usage: bash run_r8_e2e.sh <mode>
Modes:
  c24a-{p0,da,df,proxy}
  c25-{p0,a0,a1,f,proxy}
  c25b-{pd-proxy,collab,proxy}
  bench
EOF
    ;;
esac
