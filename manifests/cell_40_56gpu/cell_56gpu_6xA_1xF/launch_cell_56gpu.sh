#!/usr/bin/env bash
set -Eeuo pipefail

# Parameterized Launcher Template for 56-GPU Decode Cell (6x Independent DP8 A + 1x 8F EP8 + 1x P)
# Set PREFILL_HOST, ATTN_HOSTS_CSV (6 entries), ATTN_IPOIB_CSV (6 entries), FFN_HOST before running.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
E2E_ROOT="${E2E_ROOT:-$(cd "${SCRIPT_DIR}/../../vllm_e2e" && pwd)}"

PREFILL_HOST="${PREFILL_HOST:-127.0.0.1}"
FFN_HOST="${FFN_HOST:-127.0.0.1}"
ATTN_HOSTS_CSV="${ATTN_HOSTS_CSV:-127.0.0.1,127.0.0.1,127.0.0.1,127.0.0.1,127.0.0.1,127.0.0.1}"
ATTN_IPOIB_CSV="${ATTN_IPOIB_CSV:-127.0.0.1,127.0.0.1,127.0.0.1,127.0.0.1,127.0.0.1,127.0.0.1}"

IFS=',' read -r -a A_HOSTS <<< "${ATTN_HOSTS_CSV}"
IFS=',' read -r -a A_IPOIB <<< "${ATTN_IPOIB_CSV}"

if [ "${#A_HOSTS[@]}" -ne 6 ] || [ "${#A_IPOIB[@]}" -ne 6 ]; then
  echo "ERROR: Expected 6 entries in ATTN_HOSTS_CSV and ATTN_IPOIB_CSV" >&2
  exit 1
fi

export ENABLE_DFKV=0
export XMESH_RAIL_AFFINITY=pcie_1to1
export MOONCAKE_REVERSE_OVERLAY_V2=1
export ROCM_MLA_SPARSE_INPLACE_DRAFT=1

CTRL_PORTS=(29556 29557 29558 29559 29564 29565)
RPC_PORTS=(29560 29561 29562 29563 29568 29569)
ENDPOINTS="${A_IPOIB[0]}:29556,${A_IPOIB[1]}:29557,${A_IPOIB[2]}:29558,${A_IPOIB[3]}:29559,${A_IPOIB[4]}:29564,${A_IPOIB[5]}:29565"

echo "[56-GPU Cell] FFN EP8 mux endpoints: ${ENDPOINTS}"
echo "[56-GPU Cell] Invoke per-node:"
for g in 0 1 2 3 4 5; do
  port=$((8200 + g))
  echo "  A-group ${g} (${A_HOSTS[$g]}): ATTN_GROUP_ID=${g} NUM_ATTN_GROUPS=6 ATTN_GROUP_SIZE=8 NUM_ATTENTION_RANKS=48 NUM_FFN_RANKS=8 PORT=${port} XMESH_COORD_HOST=${A_IPOIB[0]} XMESH_CTRL_HOST=${A_IPOIB[$g]} XMESH_CTRL_PORT=${CTRL_PORTS[$g]} DP_ADDRESS=127.0.0.1 DP_RPC_PORT=${RPC_PORTS[$g]} MAX_TOKENS_PER_PEER=2048 bash ${E2E_ROOT}/scripts/start_a_vllm.sh"
done
echo "  F-pool (${FFN_HOST}): NUM_ATTN_GROUPS=6 ATTN_GROUP_SIZE=8 NUM_ATTENTION_RANKS=48 NUM_FFN_RANKS=8 ATTN_GROUP_ENDPOINTS=${ENDPOINTS} XMESH_COORD_HOST=${A_IPOIB[0]} MAX_TOKENS_PER_PEER=2048 WATCHDOG_TIMEOUT_MS=50.0 bash ${E2E_ROOT}/scripts/start_f_vllm.sh"
echo "  Router: python3 ${E2E_ROOT}/scripts/pd_proxy.py --prefill-url http://${PREFILL_HOST}:8100 --bootstrap-url http://${PREFILL_HOST}:8998 --decode-url http://${A_HOSTS[0]}:8200 --decode-url http://${A_HOSTS[1]}:8201 --decode-url http://${A_HOSTS[2]}:8202 --decode-url http://${A_HOSTS[3]}:8203 --decode-url http://${A_HOSTS[4]}:8204 --decode-url http://${A_HOSTS[5]}:8205 --decode-policy prefix_least_inflight"
