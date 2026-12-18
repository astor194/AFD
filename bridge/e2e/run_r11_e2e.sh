#!/usr/bin/env bash
set -Eeuo pipefail

# Round 11 End-to-End Cross-Vendor AFD Orchestrator (6 Bottlenecks Breakthrough):
#   - C30a (64K MTP-4 + R11 Full Stack):
#       EP tight m_max (2.5x) + Lookahead t+1 + A-side fused epilogue/combine + hardened pd_proxy
#   - C30b (64K Adaptive MTP / Breakeven Sweep: MTP-4 -> MTP-2 -> MTP-1 -> Adaptive MTP):
#       ENABLE_MTP=1 MTP_TOKENS=3 | ENABLE_MTP=1 MTP_TOKENS=1 | ENABLE_MTP=0 | ENABLE_ADAPTIVE_MTP=1
#   - C30c (128K Long-Context Memory Wall Verification):
#       MAX_MODEL_LEN=131072, preset=128k_hit90_out2048
#   - Optional P-side dfkv L3 path: ENABLE_P0_DFKV=1 (default ENABLE_DFKV=0 for fair baseline)
#   - Optional dual-rail IB: XMESH_RAIL_AFFINITY=pcie_numa_2rail (default pcie_1to1)

export ENABLE_DFKV="${ENABLE_DFKV:-0}"
if [ "${ENABLE_DFKV}" != "0" ]; then
  echo "ERROR: ENABLE_DFKV must be 0 for official fair baseline (got ${ENABLE_DFKV}; use ENABLE_P0_DFKV=1 for optional P0 dfkv L3)" >&2
  exit 1
fi
export ENABLE_P0_DFKV="${ENABLE_P0_DFKV:-0}"
export OMP_NUM_THREADS=1
export XMESH_RAIL_AFFINITY="${XMESH_RAIL_AFFINITY:-pcie_1to1}"
if [ "${XMESH_RAIL_AFFINITY}" != "pcie_1to1" ] && [ "${XMESH_RAIL_AFFINITY}" != "pcie_numa_2rail" ]; then
  echo "ERROR: XMESH_RAIL_AFFINITY must be pcie_1to1 or pcie_numa_2rail (got ${XMESH_RAIL_AFFINITY})" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
E2E_ROOT="${REPO_ROOT}"
MODE="${1:-help}"
shift || true

NODE_ATTN0_IP="${NODE_ATTN0_IP:-192.0.2.11}"
NODE_ATTN1_IP="${NODE_ATTN1_IP:-192.0.2.12}"
NODE_FFN1_IP="${NODE_FFN1_IP:-192.0.2.25}"
NODE_FFN0_IP="${NODE_FFN0_IP:-192.0.2.19}"
IPOIB_ATTN0="${IPOIB_ATTN0:-198.51.100.11}"
IPOIB_ATTN1="${IPOIB_ATTN1:-198.51.100.12}"
AITER_DP_TP1_CSV="${AITER_DP_TP1_CSV:-/tmp/aiter_configs/a8w8_blockscale_tuned_gemm_dp_tp1.csv}"

# Context length & MTP mode helpers
CTX_LEN="${CTX_LEN:-64k}"
case "${CTX_LEN,,}" in
  128k|131072)
    DEFAULT_MAX_MODEL_LEN=131072
    DEFAULT_BENCH_PRESET="128k_hit90_out2048"
    ;;
  *)
    DEFAULT_MAX_MODEL_LEN=65536
    DEFAULT_BENCH_PRESET="64k_hit90_out2048"
    ;;
esac
MAX_MODEL_LEN="${MAX_MODEL_LEN:-${DEFAULT_MAX_MODEL_LEN}}"

MTP_MODE="${MTP_MODE:-}"
if [ -n "${MTP_MODE}" ]; then
  case "${MTP_MODE,,}" in
    mtp4|4)
      ENABLE_MTP=1
      MTP_TOKENS=3
      ENABLE_ADAPTIVE_MTP="${ENABLE_ADAPTIVE_MTP:-0}"
      ;;
    mtp2|2)
      ENABLE_MTP=1
      MTP_TOKENS=1
      ENABLE_ADAPTIVE_MTP="${ENABLE_ADAPTIVE_MTP:-0}"
      ;;
    mtp1|1|off|none)
      ENABLE_MTP=0
      MTP_TOKENS=0
      ENABLE_ADAPTIVE_MTP=0
      ;;
    adaptive)
      ENABLE_MTP=1
      MTP_TOKENS=3
      ENABLE_ADAPTIVE_MTP=1
      ;;
    *)
      echo "ERROR: Unknown MTP_MODE=${MTP_MODE} (expected mtp4|mtp2|mtp1|adaptive)" >&2
      exit 1
      ;;
  esac
fi

ENABLE_MTP="${ENABLE_MTP:-1}"
MTP_TOKENS="${MTP_TOKENS:-3}"
if [ "${ENABLE_MTP}" = "0" ]; then
  MTP_TOKENS=0
  ROCM_MLA_SPARSE_INPLACE_DRAFT="${ROCM_MLA_SPARSE_INPLACE_DRAFT:-0}"
else
  ROCM_MLA_SPARSE_INPLACE_DRAFT="${ROCM_MLA_SPARSE_INPLACE_DRAFT:-1}"
fi
ENABLE_ADAPTIVE_MTP="${ENABLE_ADAPTIVE_MTP:-0}"
ENABLE_ASYNC_SCHEDULING="${ENABLE_ASYNC_SCHEDULING:-0}"
ENABLE_LOOKAHEAD_T1="${ENABLE_LOOKAHEAD_T1:-true}"
XMESH_F_EP_TIGHT_M_CAP="${XMESH_F_EP_TIGHT_M_CAP:-1}"
XMESH_F_EP_SKEW_FACTOR="${XMESH_F_EP_SKEW_FACTOR:-2.5}"
STRIPE_THRESHOLD="${STRIPE_THRESHOLD:-262144}"
NUM_AFD_STAGES="${NUM_AFD_STAGES:-1}"
DBO_DECODE_THRESHOLD="${DBO_DECODE_THRESHOLD:-16}"
ENABLE_LAYER_COALESCING="${ENABLE_LAYER_COALESCING:-1}"
COALESCE_WINDOW_US="${COALESCE_WINDOW_US:-4000}"
COALESCE_ACQUIRE_WINDOW_US="${COALESCE_ACQUIRE_WINDOW_US:-35000}"
ACTIVE_GROUP_TTL_MS="${ACTIVE_GROUP_TTL_MS:-250.0}"

_launch_p0() {
  local max_len="${1:-${MAX_MODEL_LEN}}"
  if [ "${ENABLE_P0_DFKV}" = "1" ]; then
    pkill -9 -f 'vllm serve|VLLM::|api_server|vllm\.entrypoints' || true
    sleep 2
    mkdir -p /tmp/vllm_e2e_logs
    export PYTHONHASHSEED=0
    export PYTHONDONTWRITEBYTECODE=1
    export PYTHONUNBUFFERED=1
    export OMP_NUM_THREADS=1
    export HF_HUB_OFFLINE=1
    export TRANSFORMERS_OFFLINE=1
    export VLLM_PLUGINS=none
    unset VLLM_USE_V2_MODEL_RUNNER || true
    unset MOONCAKE_CROSS_VENDOR_SRC || true
    export DFKV_RDMA="${DFKV_RDMA:-1}"
    export DFKV_RDMA_DEV="${DFKV_RDMA_DEV:-ib7s400p0}"
    export DFKV_LIB="${P0_DFKV_LIB:-/dfkvbin/libdfkv.so}"
    export VLLM_MOONCAKE_BOOTSTRAP_PORT="${VLLM_MOONCAKE_BOOTSTRAP_PORT:-8998}"
    export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-3600}"
    export VLLM_WORKER_MULTIPROC_METHOD=spawn
    export VLLM_SERVER_DEV_MODE=1
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6}"
    export MOONCAKE_CROSS_VERSION_COMPAT="${MOONCAKE_CROSS_VERSION_COMPAT:-1}"
    export MOONCAKE_PULL_READ_MODE="${MOONCAKE_PULL_READ_MODE:-producer}"
    export MOONCAKE_REVERSE_OVERLAY_V2="${MOONCAKE_REVERSE_OVERLAY_V2:-1}"
    export MOONCAKE_REVERSE_CONVERT_ON_PRODUCER="${MOONCAKE_REVERSE_CONVERT_ON_PRODUCER:-0}"

    local pkg_path nccl_root
    pkg_path=$(python3 -c "import sysconfig; print(sysconfig.get_path('purelib'))")
    nccl_root=$(python3 -c "import nvidia.nccl; print(nvidia.nccl.__path__[0])")
    export LD_LIBRARY_PATH="${nccl_root}/lib:${pkg_path}/mooncake:$(dirname "${DFKV_LIB}"):${LD_LIBRARY_PATH:-}"
    if [ "${MOONCAKE_CROSS_VERSION_COMPAT}" = "1" ]; then
      export PYTHONPATH="${REPO_ROOT}/bridge:${REPO_ROOT}/overlay:${PYTHONPATH:-}"
      python3 -c "import sitecustomize, mooncake_cross_version_compat; assert mooncake_cross_version_compat.install_if_enabled(fail_fast=True)"
    fi

    local p0_members="${P0_DFKV_MEMBERS:-c1=127.0.0.1:18901}"
    local p0_model_hash="${P0_DFKV_MODEL_HASH:-glm53_nvfp4}"
    local p0_dfkv_mod="${P0_DFKV_CONNECTOR_MODULE:-dfkv_vllm.connector}"
    local kv_transfer="${P0_DFKV_KV_TRANSFER_CONFIG:-{\"kv_connector\":\"MultiConnector\",\"kv_role\":\"kv_producer\",\"kv_connector_extra_config\":{\"connectors\":[{\"kv_connector\":\"DfkvStoreConnector\",\"kv_connector_module_path\":\"${p0_dfkv_mod}\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"members\":\"${p0_members}\",\"model_hash\":\"${p0_model_hash}\",\"lib\":\"${DFKV_LIB}\"}},{\"kv_connector\":\"MooncakeConnector\",\"kv_role\":\"kv_producer\",\"kv_connector_extra_config\":{\"device_name\":\"ib7s400p0,ib7s400p1,ib7s400p2,ib7s400p3,ib7s400p4,ib7s400p5,ib7s400p6,ib7s400p7\",\"mooncake_protocol\":\"rdma\"}}]}}}"

    local extra_args=()
    if [ "${ENABLE_EPLB:-1}" = "1" ]; then
      extra_args+=(--enable-eplb --eplb-config '{"num_redundant_experts":3}')
    fi
    if [ "${ENABLE_MTP}" = "1" ] && [ "${MTP_TOKENS}" -gt 0 ]; then
      extra_args+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_TOKENS}}")
    fi
    if [ "${ENFORCE_EAGER:-0}" = "1" ]; then
      extra_args+=(--enforce-eager)
    else
      extra_args+=(--max-cudagraph-capture-size 64)
    fi

    local log_file="${LOG_FILE:-/tmp/vllm_e2e_logs/c30_p0_ffn-0_dfkv.log}"
    nohup vllm serve "${MODEL_PATH:-/models/GLM-5.3-NVFP4}" \
      --served-model-name glm-5.3 \
      --host "${NODE_FFN0_IP}" \
      --port "${PORT:-8100}" \
      --data-parallel-size 7 \
      --tensor-parallel-size 1 \
      --enable-expert-parallel \
      --all2all-backend allgather_reducescatter \
      --trust-remote-code \
      --kv-cache-dtype "${KV_CACHE_DTYPE:-fp8}" \
      --block-size 64 \
      --max-model-len "${max_len}" \
      --prefix-caching-hash-algo sha256 \
      --enable-prefix-caching \
      --enable-chunked-prefill \
      --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-16384}" \
      --max-num-seqs "${MAX_NUM_SEQS:-64}" \
      --gpu-memory-utilization "${GPU_MEM_UTIL:-0.92}" \
      --kv-transfer-config "${kv_transfer}" \
      "${extra_args[@]}" \
      > "${log_file}" 2>&1 < /dev/null &

    echo "C30_ffn-0_P0_DFKV_STARTED PID=$! HOST=${NODE_FFN0_IP}:${PORT:-8100} MAX_LEN=${max_len} MTP=${ENABLE_MTP}:${MTP_TOKENS} LOG=${log_file}"
    return 0
  fi

  exec env \
    ENABLE_DFKV=0 OMP_NUM_THREADS=1 \
    NODE_IP="${NODE_FFN0_IP}" PORT="${PORT:-8100}" \
    MAX_MODEL_LEN="${max_len}" \
    ENABLE_MTP="${ENABLE_MTP}" MTP_TOKENS="${MTP_TOKENS}" \
    MOONCAKE_CROSS_VERSION_COMPAT="${MOONCAKE_CROSS_VERSION_COMPAT:-1}" \
    MOONCAKE_PULL_READ_MODE="${MOONCAKE_PULL_READ_MODE:-producer}" \
    MOONCAKE_REVERSE_OVERLAY_V2="${MOONCAKE_REVERSE_OVERLAY_V2:-1}" \
    MOONCAKE_REVERSE_CONVERT_ON_PRODUCER="${MOONCAKE_REVERSE_CONVERT_ON_PRODUCER:-0}" \
    bash "${SCRIPT_DIR}/start_ffn_p0_cuda.sh" "$@"
}

_launch_a0() {
  local max_len="${1:-${MAX_MODEL_LEN}}"
  exec env \
    ENABLE_DFKV=0 XMESH_RAIL_AFFINITY="${XMESH_RAIL_AFFINITY}" OMP_NUM_THREADS=1 \
    STRIPE_THRESHOLD="${STRIPE_THRESHOLD}" \
    NODE_IP="${NODE_ATTN0_IP}" PORT="${PORT:-8200}" \
    ATTN_DP=8 ATTN_DP_LOCAL=8 ATTN_DP_START_RANK=0 ATTN_TP=1 HEADLESS=0 \
    ATTN_GROUP_ID=0 NUM_ATTN_GROUPS=2 ATTN_GROUP_SIZE=8 \
    NUM_ATTENTION_RANKS=16 NUM_FFN_RANKS=8 \
    XMESH_COORD_HOST="${IPOIB_ATTN0}" XMESH_CTRL_HOST="${IPOIB_ATTN0}" XMESH_CTRL_PORT="${XMESH_CTRL_PORT_0:-29556}" \
    DP_ADDRESS=127.0.0.1 DP_RPC_PORT="${DP_RPC_PORT_0:-29560}" \
    MAX_NUM_SEQS="${MAX_NUM_SEQS:-256}" \
    MAX_MODEL_LEN="${max_len}" \
    ENABLE_MOONCAKE_KV=1 \
    MOONCAKE_CROSS_VENDOR_SRC=cuda_fn MOONCAKE_CONVERT_MLA_FP8=1 \
    MOONCAKE_CROSS_VERSION_COMPAT="${MOONCAKE_CROSS_VERSION_COMPAT:-1}" \
    MOONCAKE_PULL_READ_MODE="${MOONCAKE_PULL_READ_MODE:-consumer}" \
    MOONCAKE_REVERSE_OVERLAY_V2="${MOONCAKE_REVERSE_OVERLAY_V2:-1}" \
    MOONCAKE_REVERSE_CONVERT_ON_PRODUCER="${MOONCAKE_REVERSE_CONVERT_ON_PRODUCER:-0}" \
    GRAPH_MODE="${GRAPH_MODE:-true}" ENFORCE_EAGER="${ENFORCE_EAGER:-0}" \
    ENABLE_MTP="${ENABLE_MTP}" MTP_TOKENS="${MTP_TOKENS}" \
    ENABLE_ADAPTIVE_MTP="${ENABLE_ADAPTIVE_MTP}" \
    ADAPTIVE_MTP_THRESHOLDS="${ADAPTIVE_MTP_THRESHOLDS:-48:3,128:1,9999:0}" \
    ADAPTIVE_MTP_CONF_THRESHOLD="${ADAPTIVE_MTP_CONF_THRESHOLD:-0.35}" \
    ENABLE_ASYNC_SCHEDULING="${ENABLE_ASYNC_SCHEDULING}" \
    ENABLE_LOOKAHEAD_T1="${ENABLE_LOOKAHEAD_T1}" \
    ROCM_MLA_SPARSE_INPLACE_DRAFT="${ROCM_MLA_SPARSE_INPLACE_DRAFT}" \
    AITER_CONFIG_GEMM_A8W8_BLOCKSCALE="${AITER_CONFIG_GEMM_A8W8_BLOCKSCALE:-${AITER_DP_TP1_CSV}}" \
    NUM_AFD_STAGES="${NUM_AFD_STAGES}" \
    DBO_DECODE_THRESHOLD="${DBO_DECODE_THRESHOLD}" \
    ENABLE_LAYER_COALESCING="${ENABLE_LAYER_COALESCING}" \
    COALESCE_WINDOW_US="${COALESCE_WINDOW_US}" \
    COALESCE_ACQUIRE_WINDOW_US="${COALESCE_ACQUIRE_WINDOW_US}" \
    bash "${SCRIPT_DIR}/start_a_vllm.sh" "$@"
}

_launch_a1() {
  local max_len="${1:-${MAX_MODEL_LEN}}"
  exec env \
    ENABLE_DFKV=0 XMESH_RAIL_AFFINITY="${XMESH_RAIL_AFFINITY}" OMP_NUM_THREADS=1 \
    STRIPE_THRESHOLD="${STRIPE_THRESHOLD}" \
    NODE_IP="${NODE_ATTN1_IP}" PORT="${PORT:-8201}" \
    ATTN_DP=8 ATTN_DP_LOCAL=8 ATTN_DP_START_RANK=0 ATTN_TP=1 HEADLESS=0 \
    ATTN_GROUP_ID=1 NUM_ATTN_GROUPS=2 ATTN_GROUP_SIZE=8 \
    NUM_ATTENTION_RANKS=16 NUM_FFN_RANKS=8 \
    XMESH_COORD_HOST="${IPOIB_ATTN0}" XMESH_CTRL_HOST="${IPOIB_ATTN1}" XMESH_CTRL_PORT="${XMESH_CTRL_PORT_1:-29557}" \
    DP_ADDRESS=127.0.0.1 DP_RPC_PORT="${DP_RPC_PORT_1:-29561}" \
    MAX_NUM_SEQS="${MAX_NUM_SEQS:-256}" \
    MAX_MODEL_LEN="${max_len}" \
    ENABLE_MOONCAKE_KV=1 \
    MOONCAKE_CROSS_VENDOR_SRC=cuda_fn MOONCAKE_CONVERT_MLA_FP8=1 \
    MOONCAKE_CROSS_VERSION_COMPAT="${MOONCAKE_CROSS_VERSION_COMPAT:-1}" \
    MOONCAKE_PULL_READ_MODE="${MOONCAKE_PULL_READ_MODE:-consumer}" \
    MOONCAKE_REVERSE_OVERLAY_V2="${MOONCAKE_REVERSE_OVERLAY_V2:-1}" \
    MOONCAKE_REVERSE_CONVERT_ON_PRODUCER="${MOONCAKE_REVERSE_CONVERT_ON_PRODUCER:-0}" \
    GRAPH_MODE="${GRAPH_MODE:-true}" ENFORCE_EAGER="${ENFORCE_EAGER:-0}" \
    ENABLE_MTP="${ENABLE_MTP}" MTP_TOKENS="${MTP_TOKENS}" \
    ENABLE_ADAPTIVE_MTP="${ENABLE_ADAPTIVE_MTP}" \
    ADAPTIVE_MTP_THRESHOLDS="${ADAPTIVE_MTP_THRESHOLDS:-48:3,128:1,9999:0}" \
    ADAPTIVE_MTP_CONF_THRESHOLD="${ADAPTIVE_MTP_CONF_THRESHOLD:-0.35}" \
    ENABLE_ASYNC_SCHEDULING="${ENABLE_ASYNC_SCHEDULING}" \
    ENABLE_LOOKAHEAD_T1="${ENABLE_LOOKAHEAD_T1}" \
    ROCM_MLA_SPARSE_INPLACE_DRAFT="${ROCM_MLA_SPARSE_INPLACE_DRAFT}" \
    AITER_CONFIG_GEMM_A8W8_BLOCKSCALE="${AITER_CONFIG_GEMM_A8W8_BLOCKSCALE:-${AITER_DP_TP1_CSV}}" \
    NUM_AFD_STAGES="${NUM_AFD_STAGES}" \
    DBO_DECODE_THRESHOLD="${DBO_DECODE_THRESHOLD}" \
    ENABLE_LAYER_COALESCING="${ENABLE_LAYER_COALESCING}" \
    COALESCE_WINDOW_US="${COALESCE_WINDOW_US}" \
    COALESCE_ACQUIRE_WINDOW_US="${COALESCE_ACQUIRE_WINDOW_US}" \
    bash "${SCRIPT_DIR}/start_a_vllm.sh" "$@"
}

_launch_f() {
  local max_len="${1:-${MAX_MODEL_LEN}}"
  exec env \
    ENABLE_DFKV=0 XMESH_RAIL_AFFINITY="${XMESH_RAIL_AFFINITY}" OMP_NUM_THREADS=1 \
    STRIPE_THRESHOLD="${STRIPE_THRESHOLD}" \
    XMESH_F_EP_TIGHT_M_CAP="${XMESH_F_EP_TIGHT_M_CAP}" \
    XMESH_F_EP_SKEW_FACTOR="${XMESH_F_EP_SKEW_FACTOR}" \
    ENABLE_LOOKAHEAD_T1="${ENABLE_LOOKAHEAD_T1}" \
    FFN_HOST_IP="${NODE_FFN1_IP}" FFN_PORT="${FFN_PORT:-8210}" \
    NUM_ATTENTION_RANKS=16 NUM_FFN_RANKS=8 \
    NUM_ATTN_GROUPS=2 ATTN_GROUP_SIZE=8 \
    ATTN_GROUP_ENDPOINTS="${IPOIB_ATTN0}:${XMESH_CTRL_PORT_0:-29556},${IPOIB_ATTN1}:${XMESH_CTRL_PORT_1:-29557}" \
    FFN_ARB_HOST=127.0.0.1 FFN_ARB_PORT="${FFN_ARB_PORT:-29580}" \
    XMESH_COORD_HOST="${IPOIB_ATTN0}" \
    MAX_MODEL_LEN="${max_len}" \
    MAX_NUM_SEQS="${MAX_NUM_SEQS:-512}" \
    GRAPH_MODE="${GRAPH_MODE:-true}" ENFORCE_EAGER="${ENFORCE_EAGER:-0}" \
    NUM_AFD_STAGES="${NUM_AFD_STAGES}" \
    DBO_DECODE_THRESHOLD="${DBO_DECODE_THRESHOLD}" \
    ENABLE_LAYER_COALESCING="${ENABLE_LAYER_COALESCING}" \
    COALESCE_WINDOW_US="${COALESCE_WINDOW_US}" \
    COALESCE_ACQUIRE_WINDOW_US="${COALESCE_ACQUIRE_WINDOW_US}" \
    ACTIVE_GROUP_TTL_MS="${ACTIVE_GROUP_TTL_MS}" \
    bash "${SCRIPT_DIR}/start_f_vllm.sh" "$@"
}

_launch_proxy() {
  local tag="${1:-c30}"
  mkdir -p /tmp/vllm_e2e_logs
  nohup python3 "${SCRIPT_DIR}/pd_proxy.py" \
    --host 0.0.0.0 \
    --port "${PROXY_PORT:-8001}" \
    --prefill-url "http://${NODE_FFN0_IP}:${P0_PORT:-8100}" \
    --bootstrap-url "http://${NODE_FFN0_IP}:${P0_BOOTSTRAP_PORT:-8998}" \
    --decode-url "http://${NODE_ATTN0_IP}:${DA0_PORT:-8200}" \
    --decode-url "http://${NODE_ATTN1_IP}:${DA1_PORT:-8201}" \
    --decode-policy "${DECODE_POLICY:-prefix_least_inflight}" \
    > "/tmp/vllm_e2e_logs/${tag}_pd_proxy.log" 2>&1 < /dev/null &
  echo "${tag^^}_PD_PROXY_STARTED PID=$! PORT=${PROXY_PORT:-8001}"
}

case "${MODE}" in
  c30-p0)   _launch_p0 "${MAX_MODEL_LEN}" "$@" ;;
  c30-a0)   _launch_a0 "${MAX_MODEL_LEN}" "$@" ;;
  c30-a1)   _launch_a1 "${MAX_MODEL_LEN}" "$@" ;;
  c30-f)    _launch_f  "${MAX_MODEL_LEN}" "$@" ;;
  c30-proxy) _launch_proxy "c30" ;;

  # Convenience presets for C30a (64K MTP-4), C30b (64K MTP-2 / MTP-1), C30c (128K)
  c30a-p0)    ENABLE_MTP=1 MTP_TOKENS=3 _launch_p0 65536 "$@" ;;
  c30a-a0)    ENABLE_MTP=1 MTP_TOKENS=3 ROCM_MLA_SPARSE_INPLACE_DRAFT=1 _launch_a0 65536 "$@" ;;
  c30a-a1)    ENABLE_MTP=1 MTP_TOKENS=3 ROCM_MLA_SPARSE_INPLACE_DRAFT=1 _launch_a1 65536 "$@" ;;
  c30a-f)     _launch_f 65536 "$@" ;;
  c30a-proxy) _launch_proxy "c30a" ;;

  c30b-mtp2-p0) ENABLE_MTP=1 MTP_TOKENS=1 _launch_p0 65536 "$@" ;;
  c30b-mtp2-a0) ENABLE_MTP=1 MTP_TOKENS=1 ROCM_MLA_SPARSE_INPLACE_DRAFT=1 _launch_a0 65536 "$@" ;;
  c30b-mtp2-a1) ENABLE_MTP=1 MTP_TOKENS=1 ROCM_MLA_SPARSE_INPLACE_DRAFT=1 _launch_a1 65536 "$@" ;;

  c30b-mtp1-p0) ENABLE_MTP=0 MTP_TOKENS=0 _launch_p0 65536 "$@" ;;
  c30b-mtp1-a0) ENABLE_MTP=0 MTP_TOKENS=0 ROCM_MLA_SPARSE_INPLACE_DRAFT=0 _launch_a0 65536 "$@" ;;
  c30b-mtp1-a1) ENABLE_MTP=0 MTP_TOKENS=0 ROCM_MLA_SPARSE_INPLACE_DRAFT=0 _launch_a1 65536 "$@" ;;

  c30c-p0)    _launch_p0 131072 "$@" ;;
  c30c-a0)    _launch_a0 131072 "$@" ;;
  c30c-a1)    _launch_a1 131072 "$@" ;;
  c30c-f)     _launch_f  131072 "$@" ;;
  c30c-proxy) _launch_proxy "c30c" ;;

  bench)
    PRESET="${PRESET:-${DEFAULT_BENCH_PRESET}}"
    CONCURRENCIES="${CONCURRENCIES:-32,64,128,192,256}"
    EXP_ID="${EXP_ID:-c30_r11_afd}"
    CONFIG_NAME="${CONFIG_NAME:-r11_vllm_e2e_cross_afd}"
    exec bash "${BENCH_SH:-${BENCH_DIR:-/opt/afd/bench}/run_suite.sh}" \
      --base-url "${BASE_URL:-http://127.0.0.1:8001}" \
      --model glm-5.3 \
      --tokenizer "${TOKENIZER:-${MODEL_DIR:-/models/GLM-5.3}}" \
      --exp-id "${EXP_ID}" \
      --config-name "${CONFIG_NAME}" \
      --preset "${PRESET}" \
      --dataset-dir "${DATASET_DIR:-${DATA_DIR:-/opt/afd/data}}" \
      --concurrencies "${CONCURRENCIES}" \
      --mult "${MULT:-2}" \
      --min-prompts "${MIN_PROMPTS:-16}" \
      --warmup-prompts "${WARMUP_PROMPTS:-16}" \
      --warmup-conc "${WARMUP_CONC:-8}" \
      --metrics-urls "${METRICS_URLS:-main=${BASE_URL:-http://127.0.0.1:8001}/metrics}" \
      --results-root "${RESULTS_ROOT:-${DEPLOY_DIR:-/workspace/afd}/results/vllm_e2e}" \
      --stop-tpot-ms "${STOP_TPOT_MS:-0}"
    ;;
  *)
    cat <<EOF
Usage: bash run_r11_e2e.sh <mode>
Modes:
  c30-{p0,a0,a1,f,proxy}          Configurable R11 full-stack (MAX_MODEL_LEN=65536|131072, MTP_MODE=mtp4|mtp2|mtp1|adaptive)
  c30a-{p0,a0,a1,f,proxy}         64K MTP-4 (EP tight m_max=2.5x + Lookahead t+1 + fused A epilogue/combine)
  c30b-mtp2-{p0,a0,a1}            64K MTP-2 (num_speculative_tokens=1)
  c30b-mtp1-{p0,a0,a1}            64K MTP-1 (ENABLE_MTP=0, zero --speculative-config)
  c30c-{p0,a0,a1,f,proxy}         128K long-context (MAX_MODEL_LEN=131072)
  bench                           Run benchmark suite (64k_hit90_out2048 or CTX_LEN=128k -> 128k_hit90_out2048)

Key R11 Environment Knobs:
  XMESH_F_EP_TIGHT_M_CAP=1        Enable tight m_max cap (default 1)
  XMESH_F_EP_SKEW_FACTOR=2.5      EP skew safety factor (default 2.5)
  ENABLE_LOOKAHEAD_T1=true        Enable async Lookahead t+1 control plane (default true)
  ENABLE_ADAPTIVE_MTP=0           Enable AdaptiveMTPController hook (default 0)
  ENABLE_ASYNC_SCHEDULING=0       Pass --async-scheduling on A side (default 0)
  XMESH_RAIL_AFFINITY=pcie_1to1   pcie_1to1 | pcie_numa_2rail
  ENABLE_P0_DFKV=0                Optional P-side dfkv L3 MultiConnector (default 0; ENABLE_DFKV=0 enforced)
EOF
    ;;
esac
