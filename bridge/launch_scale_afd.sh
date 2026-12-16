#!/usr/bin/env bash
set -Eeuo pipefail

# One-click elastic launcher for Cross-Vendor GLM-5.3 AFD:
#   - Supports arbitrary N x 8-GPU A-nodes (--a-nodes 1|2|3|4..., --a-hosts ...)
#   - Supports 7-GPU EP7 and 8-GPU EP8 (and future 8xK) F-nodes (--f-gpus 7|8, --f-nodes K, --f-host, --f-pod)
#   - Auto-derives EPLB redundant experts:
#       256 % NUM_FFN_RANKS == 0 (e.g. 8x CUDA-Accelerator EP8) -> num_redundant_experts=0 (no EPLB)
#       256 % NUM_FFN_RANKS != 0 (e.g. 7x CUDA-Accelerator EP7) -> num_redundant_experts=NUM_FFN_RANKS-(256%NUM_FFN_RANKS)=3
#   - Supports both Path 1 (vLLM XMeshAFDConnector) and Path 2 (real_weight_glm53_cross_afd_bench.py)
# Hard invariants:
#   - ENABLE_DFKV=0 strictly enforced
#   - --rail-affinity=pcie_1to1 strictly enforced (with --local-gpu-id per rank)
#   - afd-eval/reserved-workload-0 strictly untouched

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

A_NODES="${A_NODES:-1}"
A_HOSTS="${A_HOSTS:-}"
A_PODS="${A_PODS:-}"
A_NODE_IPS="${A_NODE_IPS:-}"
A_IPOIB_IPS="${A_IPOIB_IPS:-}"
F_NODES="${F_NODES:-1}"
F_GPUS="${F_GPUS:-7}"
F_HOST="${F_HOST:-ffn-node-0}"
F_HOSTS="${F_HOSTS:-}"
F_POD="${F_POD:-}"
F_PODS="${F_PODS:-}"
F_HOST_IP="${F_HOST_IP:-}"
F_MODE="${F_MODE:-auto}"
F_NAMESPACE="${F_NAMESPACE:-}"
F_GPU_RESOURCE="${F_GPU_RESOURCE:-auto}"
F_RDMA_RES="${F_RDMA_RES:-auto}"
F_MODELS_HOST_PATH="${F_MODELS_HOST_PATH:-${MODEL_DIR:-/models}}"
RUN_PATH="${RUN_PATH:-path2}"
RAIL_AFFINITY="pcie_1to1"
ATTN_TP="${ATTN_TP:-8}"
NUM_EXPERTS="${NUM_EXPERTS:-256}"
NS_ATTN="${K8S_NAMESPACE:-afd-eval}"
NS_FFN="${FFN_NAMESPACE:-afd-ffn}"
MODEL_DIR_A="${MODEL_DIR_A:-${MODEL_DIR_ATTN:-/models/GLM-5.3}}"
MODEL_DIR_F="${MODEL_DIR_F:-${MODEL_DIR_FFN:-/models/GLM-5.3-NVFP4}}"
OUT_DIR_BASE="${OUT_DIR_BASE:-/tmp/xmesh-afd-results}"
KV_HBM_FRAC="${KV_HBM_FRAC:-0.87}"
KV_DTYPE="${KV_DTYPE:-fp8}"
STAGES="${STAGES:-1 2 3}"
CONCURRENCIES="${CONCURRENCIES:-32 64 128 256 512 768 1024}"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: launch_scale_afd.sh [options]
  --a-nodes <N>              Number of 8-GPU A-pool nodes (e.g. 1|2|3|4 -> 8A/16A/24A/32A)
  --a-hosts <csv>            Comma-separated A-pool K8s node hostnames
  --a-pods <csv>             Comma-separated A-pool Path-2 runner pod names
  --a-node-ips <csv>         Comma-separated A-pool management IPs (Path 1 vLLM --host)
  --a-ipoib-ips <csv>        Comma-separated A-pool IPoIB IPs (first becomes XMESH_COORD_HOST)
  --f-gpus <7|8>             GPUs per F-pool node (7=EP7 w/ EPLB +3; 8=EP8 w/ 0 redundant)
  --f-nodes <K>              Number of F-pool nodes (default: 1; NUM_F = f-nodes * f-gpus)
  --f-node, --f-host <name>  F-pool K8s node hostname (e.g. ffn-node-0|ffn-node-1)
  --f-hosts <csv>            Comma-separated F-pool K8s node hostnames (for multi-node F)
  --f-mode <pod|exec>        F-pool deployment mode (exec=existing Pod; pod=dedicated K8s Pod)
  --f-namespace <ns>         F-pool K8s namespace (default: afd-ffn for exec, afd-eval for pod)
  --f-pod <pod>              Single F-pool executor/target pod name
  --f-pods <csv>             Comma-separated F-pool executor pods
  --f-host-ip <ip>           F-pool head management IP (default: 192.0.2.21)
  --f-gpu-resource <res>     K8s GPU resource name for F pod (default: nvidia.com/gpu)
  --f-rdma-res <auto|shared|none>  K8s RDMA resource requests (none on ffn-1; hostNetwork+privileged)
  --f-models-host-path <p>   HostPath mounted at /models on F pod (default: ${MODEL_DIR:-/models})
  --path <path1|path2|both>  path1 = vLLM XMeshAFDConnector; path2 = real-weight 75L harness
  --rail-affinity <mode>     Must be pcie_1to1 (enforced for multi-GPU safety)
  --attn-tp <1|2|4|8>        Attention TP degree (default: 8)
  --kv-hbm-fraction <float>  A-side KV HBM fraction (default: 0.87)
  --kv-dtype <fp8|bf16>      A-side KV dtype (default: fp8)
  --stages "<s1 s2 ...>"     Pipeline microbatch stages (default: "1 2 3")
  --concurrencies "<c ...>"  Sweep concurrencies (default: "32 64 128 256 512 768 1024")
  --out-dir <dir>            Results directory inside containers
  --dry-run                  Print rendered manifests and launch commands without touching cluster
  -h, --help                 Show this help message
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --a-nodes)       A_NODES="${2:?missing --a-nodes value}"; shift 2 ;;
    --a-hosts)       A_HOSTS="${2:?missing --a-hosts value}"; shift 2 ;;
    --a-pods)        A_PODS="${2:?missing --a-pods value}"; shift 2 ;;
    --a-node-ips)    A_NODE_IPS="${2:?missing --a-node-ips value}"; shift 2 ;;
    --a-ipoib-ips)   A_IPOIB_IPS="${2:?missing --a-ipoib-ips value}"; shift 2 ;;
    --f-gpus)        F_GPUS="${2:?missing --f-gpus value}"; shift 2 ;;
    --f-nodes)       F_NODES="${2:?missing --f-nodes value}"; shift 2 ;;
    --f-node|--f-host) F_HOST="${2:?missing --f-node/--f-host value}"; shift 2 ;;
    --f-hosts)       F_HOSTS="${2:?missing --f-hosts value}"; shift 2 ;;
    --f-mode)        F_MODE="${2:?missing --f-mode value}"; shift 2 ;;
    --f-namespace)   F_NAMESPACE="${2:?missing --f-namespace value}"; shift 2 ;;
    --f-pod)         F_POD="${2:?missing --f-pod value}"; shift 2 ;;
    --f-pods)        F_PODS="${2:?missing --f-pods value}"; shift 2 ;;
    --f-host-ip)     F_HOST_IP="${2:?missing --f-host-ip value}"; shift 2 ;;
    --f-gpu-resource) F_GPU_RESOURCE="${2:?missing --f-gpu-resource value}"; shift 2 ;;
    --f-rdma-res)    F_RDMA_RES="${2:?missing --f-rdma-res value}"; shift 2 ;;
    --f-models-host-path) F_MODELS_HOST_PATH="${2:?missing --f-models-host-path value}"; shift 2 ;;
    --path)          RUN_PATH="${2:?missing --path value}"; shift 2 ;;
    --rail-affinity) RAIL_AFFINITY="${2:?missing --rail-affinity value}"; shift 2 ;;
    --attn-tp)       ATTN_TP="${2:?missing --attn-tp value}"; shift 2 ;;
    --kv-hbm-fraction) KV_HBM_FRAC="${2:?missing --kv-hbm-fraction value}"; shift 2 ;;
    --kv-dtype)      KV_DTYPE="${2:?missing --kv-dtype value}"; shift 2 ;;
    --stages)        STAGES="${2:?missing --stages value}"; shift 2 ;;
    --concurrencies) CONCURRENCIES="${2:?missing --concurrencies value}"; shift 2 ;;
    --out-dir)       OUT_DIR_BASE="${2:?missing --out-dir value}"; shift 2 ;;
    --dry-run)       DRY_RUN=1; shift ;;
    -h|--help)       usage; exit 0 ;;
    *)
      echo "ERROR: unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

export ENABLE_DFKV="${ENABLE_DFKV:-0}"
if [ "${ENABLE_DFKV}" != "0" ]; then
  echo "ERROR: ENABLE_DFKV must be 0 (got ${ENABLE_DFKV})" >&2
  exit 1
fi

if [ "${RAIL_AFFINITY}" != "pcie_1to1" ]; then
  echo "ERROR: --rail-affinity must be pcie_1to1 in multi-GPU mode (got ${RAIL_AFFINITY})" >&2
  exit 1
fi

if [ "${A_NODES}" -le 0 ] || [ "${F_NODES}" -le 0 ] || [ "${F_GPUS}" -le 0 ]; then
  echo "ERROR: --a-nodes (${A_NODES}), --f-nodes (${F_NODES}), --f-gpus (${F_GPUS}) must be > 0" >&2
  exit 1
fi

if [ "${ATTN_TP}" -le 0 ] || [ "$((8 % ATTN_TP))" -ne 0 ]; then
  echo "ERROR: ATTN_TP (${ATTN_TP}) must divide 8 (valid: 1, 2, 4, 8)" >&2
  exit 1
fi

case "${RUN_PATH}" in
  path1|path2|both) ;;
  *)
    echo "ERROR: --path must be path1, path2, or both (got ${RUN_PATH})" >&2
    exit 1
    ;;
esac

NUM_A=$((A_NODES * 8))
NUM_F=$((F_NODES * F_GPUS))
ATTN_DP=$((NUM_A / ATTN_TP))
ATTN_DP_LOCAL=$((8 / ATTN_TP))

REM=$((NUM_EXPERTS % NUM_F))
if [ "${REM}" -eq 0 ]; then
  NUM_REDUNDANT_EXPERTS=0
else
  NUM_REDUNDANT_EXPERTS=$((NUM_F - REM))
fi

A_HOST_LIST=()
if [ -n "${A_HOSTS}" ]; then
  IFS=',' read -r -a A_HOST_LIST <<< "${A_HOSTS}"
else
  for ((idx=1; idx<=A_NODES; idx++)); do
    A_HOST_LIST+=("$(printf 'attn-node-%d' "$((idx - 1))")")
  done
fi

A_POD_LIST=()
if [ -n "${A_PODS}" ]; then
  IFS=',' read -r -a A_POD_LIST <<< "${A_PODS}"
else
  for h in "${A_HOST_LIST[@]}"; do
    suffix="${h##*-}"
    A_POD_LIST+=("xmesh-runner-${suffix}")
  done
fi

A_NODE_IP_LIST=()
if [ -n "${A_NODE_IPS}" ]; then
  IFS=',' read -r -a A_NODE_IP_LIST <<< "${A_NODE_IPS}"
else
  for ((idx=1; idx<=A_NODES; idx++)); do
    A_NODE_IP_LIST+=("192.0.2.$((10 + idx))")
  done
fi

A_IPOIB_IP_LIST=()
if [ -n "${A_IPOIB_IPS}" ]; then
  IFS=',' read -r -a A_IPOIB_IP_LIST <<< "${A_IPOIB_IPS}"
else
  for ((idx=1; idx<=A_NODES; idx++)); do
    A_IPOIB_IP_LIST+=("198.51.100.$((10 + idx))")
  done
fi

if [ "${#A_HOST_LIST[@]}" -ne "${A_NODES}" ] || [ "${#A_POD_LIST[@]}" -ne "${A_NODES}" ]; then
  echo "ERROR: A_HOSTS (${#A_HOST_LIST[@]}) and A_PODS (${#A_POD_LIST[@]}) must match --a-nodes (${A_NODES})" >&2
  exit 1
fi

F_HOST_LIST=()
if [ -n "${F_HOSTS}" ]; then
  IFS=',' read -r -a F_HOST_LIST <<< "${F_HOSTS}"
else
  F_HOST_LIST+=("${F_HOST}")
  for ((idx=2; idx<=F_NODES; idx++)); do
    F_HOST_LIST+=("${F_HOST}-n${idx}")
  done
fi

if [ "${F_MODE}" = "auto" ]; then
  if [ "${F_HOST_LIST[0]}" = "ffn-node-0" ] && [ "${F_NODES}" -eq 1 ]; then
    F_MODE="exec"
  else
    F_MODE="pod"
  fi
fi

case "${F_MODE}" in
  pod|exec) ;;
  *)
    echo "ERROR: --f-mode must be pod or exec (got ${F_MODE})" >&2
    exit 1
    ;;
esac

if [ -n "${F_NAMESPACE}" ]; then
  NS_FFN="${F_NAMESPACE}"
elif [ "${F_MODE}" = "pod" ]; then
  NS_FFN="${NS_ATTN}"
fi

if [ "${F_RDMA_RES}" = "auto" ]; then
  if [ "${F_HOST_LIST[0]}" = "ffn-node-0" ]; then
    F_RDMA_RES="shared"
  else
    F_RDMA_RES="none"
  fi
fi

if [ "${F_GPU_RESOURCE}" = "auto" ]; then
  if [ "${F_HOST_LIST[0]}" = "ffn-node-1" ]; then
    F_GPU_RESOURCE="nvidia.com/gpu"
  else
    F_GPU_RESOURCE="nvidia.com/gpu"
  fi
fi

if [ -z "${F_HOST_IP}" ]; then
  if [ "${F_HOST_LIST[0]}" = "ffn-node-0" ]; then
    F_HOST_IP="192.0.2.21"
  else
    F_HOST_IP="0.0.0.0"
  fi
fi

F_POD_LIST=()
if [ -n "${F_PODS}" ]; then
  IFS=',' read -r -a F_POD_LIST <<< "${F_PODS}"
elif [ -n "${F_POD}" ]; then
  F_POD_LIST+=("${F_POD}")
  for ((idx=2; idx<=F_NODES; idx++)); do
    F_POD_LIST+=("${F_POD}-n${idx}")
  done
else
  for h in "${F_HOST_LIST[@]}"; do
    suffix="${h##*-}"
    if [ "${F_MODE}" = "exec" ] && [ "${suffix}" = "0" ]; then
      F_POD_LIST+=("glm53-afd-ffn-0")
    else
      F_POD_LIST+=("glm53-xmesh-ffn-${suffix}")
    fi
  done
fi

if [ "${#F_HOST_LIST[@]}" -ne "${F_NODES}" ] || [ "${#F_POD_LIST[@]}" -ne "${F_NODES}" ]; then
  echo "ERROR: F_HOSTS (${#F_HOST_LIST[@]}) and F_PODS (${#F_POD_LIST[@]}) must match --f-nodes (${F_NODES})" >&2
  exit 1
fi

COORD_HOST="${XMESH_COORD_HOST:-${A_IPOIB_IP_LIST[0]}}"
CUDA_VIS_F="$(seq -s, 0 $((F_GPUS - 1)))"

run_cmd() {
  if [ "${DRY_RUN}" = "1" ]; then
    printf '[DRY-RUN] %s\n' "$*"
  else
    "$@"
  fi
}

render_attn_yaml() {
  local src_yaml="$1"
  local dst_yaml="$2"
  local node_host="$3"
  local node_ip="$4"
  local ipoib_ip="$5"
  local dp_start="$6"
  local node_tag="$7"
  local port="$8"
  python3 - "$src_yaml" "$dst_yaml" "$node_host" "$node_ip" "$ipoib_ip" "$ATTN_DP" "$ATTN_DP_LOCAL" "$dp_start" "$ATTN_TP" "$NUM_A" "$NUM_F" "$F_GPUS" "$NUM_REDUNDANT_EXPERTS" "$COORD_HOST" "$node_tag" "$port" <<'PYEOF'
import sys, yaml
(
    src, dst, node_host, node_ip, ipoib_ip, dp_total, dp_local, dp_start,
    tp, num_a, num_f, f_gpus, num_red, coord_host, node_tag, port
) = sys.argv[1:]
with open(src, "r", encoding="utf-8") as f:
    pod = yaml.safe_load(f)
pod["metadata"]["name"] = f"glm53-xmesh-attn-{node_tag}"
pod["metadata"]["labels"]["node"] = str(node_tag)
pod["spec"]["nodeSelector"]["kubernetes.io/hostname"] = node_host
overrides = {
    "ENABLE_DFKV": "0",
    "NODE_IP": str(node_ip),
    "IPOIB_IP": str(ipoib_ip),
    "XMESH_COORD_HOST": str(coord_host),
    "ATTN_DP": str(dp_total),
    "ATTN_DP_LOCAL": str(dp_local),
    "ATTN_DP_START_RANK": str(dp_start),
    "ATTN_TP": str(tp),
    "NUM_ATTENTION_RANKS": str(num_a),
    "NUM_FFN_RANKS": str(num_f),
    "F_GPUS": str(f_gpus),
    "NUM_REDUNDANT_EXPERTS": str(num_red),
    "XMESH_DEVICES": "auto",
    "XMESH_RAIL_AFFINITY": "pcie_1to1",
}
envs = pod["spec"]["containers"][0]["env"]
seen = set()
for item in envs:
    if item["name"] in overrides:
        item["value"] = overrides[item["name"]]
        seen.add(item["name"])
for k, v in overrides.items():
    if k not in seen:
        envs.append({"name": k, "value": v})
args = pod["spec"]["containers"][0]["args"]
args[0] = args[0].replace("--port 8200", f"--port {port}").replace("--port 8201", f"--port {port}")
if str(dp_start) == "0":
    args[0] = args[0].replace("EXTRA_ARGS=(--headless)", "EXTRA_ARGS=()")
else:
    args[0] = args[0].replace("EXTRA_ARGS=()", "EXTRA_ARGS=(--headless)")
with open(dst, "w", encoding="utf-8") as f:
    yaml.safe_dump(pod, f, sort_keys=False)
PYEOF
}

render_ffn_yaml() {
  local src_yaml="$1"
  local dst_yaml="$2"
  local f_host="$3"
  local f_pod="$4"
  local f_dp_start="$5"
  local mode_cmd="$6"
  python3 - "$src_yaml" "$dst_yaml" "$f_host" "$f_pod" "$NS_FFN" "$F_GPUS" "$NUM_F" "$f_dp_start" "$NUM_A" "$NUM_REDUNDANT_EXPERTS" "$F_HOST_IP" "$CUDA_VIS_F" "$COORD_HOST" "$F_GPU_RESOURCE" "$F_RDMA_RES" "$F_MODELS_HOST_PATH" "$mode_cmd" <<'PYEOF'
import sys, yaml
(
    src, dst, f_host, f_pod, ns_ffn, f_gpus, num_f, f_dp_start, num_a, num_red,
    f_host_ip, cuda_vis, coord_host, gpu_res, rdma_res, models_host_path, mode_cmd
) = sys.argv[1:]
with open(src, "r", encoding="utf-8") as f:
    pod = yaml.safe_load(f)
tag = f_host.split("-")[-1]
pod["metadata"]["name"] = f_pod
pod["metadata"]["namespace"] = ns_ffn
pod["metadata"]["labels"]["node"] = str(tag)
pod["spec"]["nodeSelector"]["kubernetes.io/hostname"] = f_host
pod["spec"]["tolerations"] = [
    {"key": "example.com/gpu-pool", "operator": "Exists", "effect": "NoSchedule"},
    {"key": "example.com/node-fault", "operator": "Exists", "effect": "NoSchedule"},
    {"key": "backup", "operator": "Exists", "effect": "NoSchedule"},
]
c = pod["spec"]["containers"][0]
overrides = {
    "ENABLE_DFKV": "0",
    "F_GPUS": str(f_gpus),
    "NUM_FFN_RANKS": str(num_f),
    "FFN_DP_LOCAL": str(f_gpus),
    "FFN_DP_START_RANK": str(f_dp_start),
    "NUM_ATTENTION_RANKS": str(num_a),
    "NUM_REDUNDANT_EXPERTS": str(num_red),
    "FFN_HOST_IP": str(f_host_ip),
    "CUDA_VISIBLE_DEVICES": str(cuda_vis),
    "XMESH_COORD_HOST": str(coord_host),
    "XMESH_DEVICES": "auto",
    "XMESH_RAIL_AFFINITY": "pcie_1to1",
}
seen = set()
for item in c["env"]:
    if item["name"] in overrides:
        item["value"] = overrides[item["name"]]
        seen.add(item["name"])
for k, v in overrides.items():
    if k not in seen:
        c["env"].append({"name": k, "value": v})
for sec in ("limits", "requests"):
    res = c["resources"][sec]
    res.pop("nvidia.com/gpu", None)
    res[gpu_res] = str(f_gpus)
    if rdma_res == "none":
        for rk in [k for k in list(res) if k.startswith("rdma/")]:
            res.pop(rk, None)
for v in pod["spec"]["volumes"]:
    if v["name"] == "models":
        v["hostPath"] = {"path": models_host_path, "type": "DirectoryOrCreate"}
if mode_cmd == "sleep":
    c["args"] = ["set -Eeuo pipefail\n[ \"${ENABLE_DFKV:-0}\" = \"0\" ] || exit 1\nexec sleep infinity\n"]
with open(dst, "w", encoding="utf-8") as f:
    yaml.safe_dump(pod, f, sort_keys=False)
PYEOF
}

echo "=== GLM-5.3 Cross-Vendor AFD Elastic Launcher ==="
echo "  topology: ${A_NODES}x8 A (${NUM_A}A) <-> ${F_NODES}x${F_GPUS} F (${NUM_F}F), path=${RUN_PATH}, attn_tp=${ATTN_TP}"
echo "  a_hosts=${A_HOST_LIST[*]} | f_hosts=${F_HOST_LIST[*]} (mode=${F_MODE}, ns=${NS_FFN}, pods=${F_POD_LIST[*]})"
echo "  eplb: num_experts=${NUM_EXPERTS}, num_ffn_ranks=${NUM_F} -> num_redundant_experts=${NUM_REDUNDANT_EXPERTS}"
echo "  invariants: ENABLE_DFKV=${ENABLE_DFKV}, rail_affinity=${RAIL_AFFINITY}, local_gpu_id=per-rank"


launch_path1() {
  local tmp_dir
  tmp_dir="$(mktemp -d)"
  trap 'rm -rf "'"${tmp_dir}"'"' RETURN

  for ((f_idx=0; f_idx<F_NODES; f_idx++)); do
    local f_pod="${F_POD_LIST[$f_idx]}"
    local f_host="${F_HOST_LIST[$f_idx]}"
    local f_dp_start=$((f_idx * F_GPUS))
    if [ "${F_MODE}" = "pod" ]; then
      local dst_f_yaml="${tmp_dir}/k8s_ffn_${f_idx}_${f_pod}.yaml"
      render_ffn_yaml "${SCRIPT_DIR}/../manifests/k8s_xmesh_ffn.yaml" "${dst_f_yaml}" "${f_host}" "${f_pod}" "${f_dp_start}" "serve"
      echo "[Path 1] Applying F node ${f_idx} Pod manifest (host=${f_host}, ns=${NS_FFN}, pod=${f_pod}, F_GPUS=${F_GPUS}, NUM_REDUNDANT_EXPERTS=${NUM_REDUNDANT_EXPERTS})..."
      if [ "${DRY_RUN}" = "1" ]; then
        echo "[DRY-RUN] rendered F[${f_idx}] pod: NS=${NS_FFN} POD=${f_pod} HOST=${f_host} FFN_HOST_IP=${F_HOST_IP} F_GPUS=${F_GPUS} NUM_FFN_RANKS=${NUM_F} NUM_REDUNDANT_EXPERTS=${NUM_REDUNDANT_EXPERTS} GPU_RES=${F_GPU_RESOURCE} RDMA_RES=${F_RDMA_RES} ENABLE_DFKV=0"
      fi
      run_cmd kubectl apply -f "${dst_f_yaml}"
    else
      echo "[Path 1] Starting F node ${f_idx} via exec (host=${f_host}, ns=${NS_FFN}, pod=${f_pod}, F_GPUS=${F_GPUS}, NUM_FFN_RANKS=${NUM_F}, NUM_REDUNDANT_EXPERTS=${NUM_REDUNDANT_EXPERTS})..."
      run_cmd kubectl exec -n "${NS_FFN}" "${f_pod}" -- bash -lc \
        "ENABLE_DFKV=0 F_GPUS=${F_GPUS} NUM_FFN_RANKS=${NUM_F} FFN_DP_LOCAL=${F_GPUS} FFN_DP_START_RANK=${f_dp_start} NUM_ATTENTION_RANKS=${NUM_A} NUM_REDUNDANT_EXPERTS=${NUM_REDUNDANT_EXPERTS} FFN_HOST_IP=${F_HOST_IP} CUDA_VISIBLE_DEVICES=${CUDA_VIS_F} XMESH_COORD_HOST=${COORD_HOST:-127.0.0.1} XMESH_DEVICES=auto XMESH_RAIL_AFFINITY=pcie_1to1 bash ${DEPLOY_DIR:-/workspace/afd}/bridge/start_xmesh_ffn.sh"
    fi
  done

  for ((a_idx=0; a_idx<A_NODES; a_idx++)); do
    local a_host="${A_HOST_LIST[$a_idx]}"
    local a_tag="${a_host##*-}"
    local a_ip="${A_NODE_IP_LIST[$a_idx]}"
    local a_ipoib="${A_IPOIB_IP_LIST[$a_idx]}"
    local dp_start=$((a_idx * ATTN_DP_LOCAL))
    local a_port=$((8200 + a_idx))
    local src_yaml="${SCRIPT_DIR}/../manifests/k8s_xmesh_attn.yaml"
    if [ "${a_idx}" -eq 1 ] && [ -f "${SCRIPT_DIR}/../manifests/k8s_xmesh_attn.yaml" ]; then
      src_yaml="${SCRIPT_DIR}/../manifests/k8s_xmesh_attn.yaml"
    fi
    local dst_yaml="${tmp_dir}/k8s_attn_${a_idx}_${a_tag}.yaml"
    render_attn_yaml "${src_yaml}" "${dst_yaml}" "${a_host}" "${a_ip}" "${a_ipoib}" "${dp_start}" "${a_tag}" "${a_port}"
    echo "[Path 1] Applying A node ${a_idx} manifest (host=${a_host}, pod=glm53-xmesh-attn-${a_tag})..."
    if [ "${DRY_RUN}" = "1" ]; then
      echo "[DRY-RUN] rendered A[${a_idx}] env: HOST=${a_host} ATTN_DP=${ATTN_DP} ATTN_DP_LOCAL=${ATTN_DP_LOCAL} ATTN_DP_START_RANK=${dp_start} ATTN_TP=${ATTN_TP} NUM_ATTENTION_RANKS=${NUM_A} NUM_FFN_RANKS=${NUM_F} F_GPUS=${F_GPUS} NUM_REDUNDANT_EXPERTS=${NUM_REDUNDANT_EXPERTS} XMESH_DEVICES=auto XMESH_RAIL_AFFINITY=pcie_1to1 ENABLE_DFKV=0"
    fi
    run_cmd kubectl apply -f "${dst_yaml}"
  done

  if [ "${A_NODES}" -eq 1 ] && [[ " ${A_HOST_LIST[*]} " != *"attn-node-1"* ]]; then
    echo "[Path 1] --a-nodes 1: attn-node-1 untouched."
  fi
}

launch_path2() {
  local common_env="ENABLE_DFKV=0 DEVICES=auto RAIL_AFFINITY=pcie_1to1 NUM_A=${NUM_A} NUM_F=${NUM_F} F_GPUS=${F_GPUS} ATTN_TP=${ATTN_TP} COORD_HOST=${COORD_HOST:-127.0.0.1} KV_HBM_FRAC=${KV_HBM_FRAC} KV_DTYPE=${KV_DTYPE} OUT_DIR=${OUT_DIR_BASE} STAGES='${STAGES}' CONCURRENCIES='${CONCURRENCIES}'"
  local pids=()

  for ((a_idx=0; a_idx<A_NODES; a_idx++)); do
    local a_pod="${A_POD_LIST[$a_idx]}"
    local a_host="${A_HOST_LIST[$a_idx]}"
    local r_off=$((a_idx * 8))
    echo "[Path 2] Launching A node ${a_idx} (${a_host}, pod=${a_pod}, ranks=${r_off}..$((r_off + 7)), ${NUM_A}A<->${NUM_F}F, rail-affinity=pcie_1to1, --local-gpu-id per rank)..."
    run_cmd kubectl exec -n "${NS_ATTN}" "${a_pod}" -- bash -lc \
      "${common_env} NODE_ROLE=A RANK_OFFSET=${r_off} LOCAL_GPUS=8 MODEL_DIR=${MODEL_DIR_A} bash ${DEPLOY_DIR:-/workspace/afd}/bridge/run_real_weight_cross_afd_node.sh" &
    pids+=($!)
  done

  if [ "${A_NODES}" -eq 1 ] && [[ " ${A_HOST_LIST[*]} " != *"attn-node-1"* ]]; then
    echo "[Path 2] --a-nodes 1: attn-node-1 untouched."
  fi

  for ((f_idx=0; f_idx<F_NODES; f_idx++)); do
    local f_pod="${F_POD_LIST[$f_idx]}"
    local f_host="${F_HOST_LIST[$f_idx]}"
    local f_off=$((f_idx * F_GPUS))
    if [ "${F_MODE}" = "pod" ]; then
      local tmp_f_dir
      tmp_f_dir="$(mktemp -d)"
      local dst_f_yaml="${tmp_f_dir}/k8s_ffn_runner_${f_idx}_${f_pod}.yaml"
      render_ffn_yaml "${SCRIPT_DIR}/../manifests/k8s_xmesh_ffn.yaml" "${dst_f_yaml}" "${f_host}" "${f_pod}" "${f_off}" "sleep"
      echo "[Path 2] Ensuring F runner Pod ${f_pod} (ns=${NS_FFN}, host=${f_host}, F_GPUS=${F_GPUS}, RDMA_RES=${F_RDMA_RES})..."
      if [ "${DRY_RUN}" = "1" ]; then
        echo "[DRY-RUN] rendered F[${f_idx}] runner pod: NS=${NS_FFN} POD=${f_pod} HOST=${f_host} F_GPUS=${F_GPUS} NUM_FFN_RANKS=${NUM_F} NUM_REDUNDANT_EXPERTS=${NUM_REDUNDANT_EXPERTS} GPU_RES=${F_GPU_RESOURCE} RDMA_RES=${F_RDMA_RES} ENABLE_DFKV=0"
      fi
      run_cmd kubectl apply -f "${dst_f_yaml}"
      run_cmd kubectl wait -n "${NS_FFN}" --for=condition=Ready "pod/${f_pod}" --timeout=180s
      rm -rf "${tmp_f_dir}"
    fi
    echo "[Path 2] Launching F node ${f_idx} (${f_host}, ns=${NS_FFN}, pod=${f_pod}, ranks=${f_off}..$((f_off + F_GPUS - 1)), F_GPUS=${F_GPUS}, NUM_REDUNDANT_EXPERTS=${NUM_REDUNDANT_EXPERTS}, rail-affinity=pcie_1to1, --local-gpu-id per rank)..."
    run_cmd kubectl exec -n "${NS_FFN}" "${f_pod}" -- bash -lc \
      "${common_env} NODE_ROLE=F RANK_OFFSET=${f_off} LOCAL_GPUS=${F_GPUS} F_HOST=${f_host} F_POD=${f_pod} CUDA_VISIBLE_DEVICES=${CUDA_VIS_F} MODEL_DIR=${MODEL_DIR_F} XMESH_DIR=${DEPLOY_DIR:-/workspace/afd}/xmesh BRIDGE_DIR=${DEPLOY_DIR:-/workspace/afd}/bridge bash ${DEPLOY_DIR:-/workspace/afd}/bridge/run_real_weight_cross_afd_node.sh" &
    pids+=($!)
  done

  for pid in "${pids[@]}"; do
    wait "${pid}"
  done
  echo "[Path 2] Completed (${NUM_A}A <-> ${NUM_F}F, num_redundant_experts=${NUM_REDUNDANT_EXPERTS})."
}

if [ "${RUN_PATH}" = "path1" ] || [ "${RUN_PATH}" = "both" ]; then
  launch_path1
fi
if [ "${RUN_PATH}" = "path2" ] || [ "${RUN_PATH}" = "both" ]; then
  launch_path2
fi
