#!/usr/bin/env bash
set -Eeuo pipefail

# Orchestrate Multi-Node Cross-Vendor AFD (16x ROCm-Accelerator A [85-90% KV] <-> 7x CUDA-Accelerator F [NVFP4 EP7, 0 KV])
# Safety invariants:
#   - ENABLE_DFKV=0 strictly enforced
#   - afd-eval/reserved-workload-0 strictly untouched

if [ "${ENABLE_DFKV:-0}" != "0" ]; then
  echo "ERROR: ENABLE_DFKV must be 0" >&2
  exit 1
fi

NS="${K8S_NAMESPACE:-afd-eval}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "[1/4] Verifying afd-eval/reserved-workload-0 safety invariant..."
kubectl get pod -n "${NS}" reserved-workload-0 -o wide

echo "[2/4] Launching ffn-0 (7x CUDA-Accelerator FFN EP7, 0 KV) inside afd-ffn/glm53-afd-ffn-0..."
kubectl exec -n afd-ffn glm53-afd-ffn-0 -- bash -lc "ENABLE_DFKV=0 bash ${DEPLOY_DIR:-/workspace/afd}/bridge/start_ffn-0_xmesh_ffn.sh"

echo "[3/4] Deploying attn-0 and attn-1 (16x ROCm-Accelerator Attention, 85-90% KV)..."
kubectl apply -f "${SCRIPT_DIR}/k8s_attn-0_xmesh_attn.yaml"
kubectl apply -f "${SCRIPT_DIR}/k8s_attn-1_xmesh_attn.yaml"

echo "[4/4] Waiting for Attention pods to schedule and start..."
kubectl get pods -n "${NS}" -l app=glm53-xmesh-afd -o wide
