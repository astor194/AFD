#!/usr/bin/env bash
set -euo pipefail
pkill -9 -f 'vllm\.entrypoints|vllm serve|VLLM::|api_server|plan_b_pd_afd_server|plan_b_decode_worker|pd_proxy|c23_collab_proxy|afd_v2_fused_bench' || true
echo "STOPPED_VLLM_E2E_PROCESSES"
