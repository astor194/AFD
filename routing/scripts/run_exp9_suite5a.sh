#!/usr/bin/env bash
# Campaign 5 (Exp-9) Suite 5a: Same-Protocol Zero-Regression Benchmark (Champion + dfkv L3).
# Runs unified 64k_hit90_out2048_1250.jsonl at C=64,96,128,136,160,192 and snapshots
# dfkv external cache telemetry + exp5_dynamic_proxy /stats + overlay 79:22 stats.
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R2_SCRIPTS_DIR="${R2_SCRIPTS_DIR:-/tmp/afd-cluster-23gpu-eval-r2/scripts}"
RUN_SUITE_BIN="${RUN_SUITE_BIN:-${R2_SCRIPTS_DIR}/run_suite_r2.sh}"

BASE_URL="${BASE_URL:-http://127.0.0.1:8001}"
PROXY_STATS_URL="${PROXY_STATS_URL:-${BASE_URL%/}/stats}"
MODEL="${MODEL:-glm53-afd-cluster-champ-dfkv-r3}"
TOKENIZER="${TOKENIZER:-${MODEL_DIR_ATTN:-/models/GLM-5.3}}"
EXP_ID="${EXP_ID:-exp9_suite5a_champ_dfkv}"
CONFIG_NAME="${CONFIG_NAME:-champ_2p_amd_bt32k_1d_cuda_accel_dp7_mtp4_dfkv}"
PRESET="${PRESET:-64k_hit90_out2048}"
DATASET_DIR="${DATASET_DIR:-${DATASET_DIR:-./data}}"
CONCURRENCIES="${CONCURRENCIES:-64,96,128,136,160,192}"
METRICS_URLS="${METRICS_URLS:-p0=http://192.0.2.11:8100/metrics,p1=http://192.0.2.12:8100/metrics,d=http://192.0.2.21:8200/metrics}"
RESULTS_ROOT="${RESULTS_ROOT:-/tmp/afd-cluster-23gpu-eval-r2/experiments}"
DRY_RUN=0

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]
  --base-url URL           Proxy URL (default: $BASE_URL)
  --proxy-stats-url URL    Proxy /stats URL (default: $PROXY_STATS_URL)
  --model NAME             Isolated served-model-name (default: $MODEL)
  --tokenizer PATH         Tokenizer path (default: $TOKENIZER)
  --exp-id ID              Experiment ID (default: $EXP_ID)
  --config-name NAME       Config label (default: $CONFIG_NAME)
  --dataset-dir DIR        Dataset dir containing 64k_hit90_out2048_1250.jsonl
  --concurrencies CSV      Concurrency ladder (default: $CONCURRENCIES)
  --metrics-urls CSV       Prometheus URLs (default: $METRICS_URLS)
  --results-root DIR       Output root (default: $RESULTS_ROOT)
  --run-suite-bin PATH     Path to run_suite_r2.sh (default: $RUN_SUITE_BIN)
  --dry-run                Validate and print command plan without calling live endpoints
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base-url) BASE_URL="$2"; shift 2 ;;
    --proxy-stats-url) PROXY_STATS_URL="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --tokenizer) TOKENIZER="$2"; shift 2 ;;
    --exp-id) EXP_ID="$2"; shift 2 ;;
    --config-name) CONFIG_NAME="$2"; shift 2 ;;
    --dataset-dir) DATASET_DIR="$2"; shift 2 ;;
    --concurrencies) CONCURRENCIES="$2"; shift 2 ;;
    --metrics-urls) METRICS_URLS="$2"; shift 2 ;;
    --results-root) RESULTS_ROOT="$2"; shift 2 ;;
    --run-suite-bin) RUN_SUITE_BIN="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

export PYTHONHASHSEED=0

if [[ "$DRY_RUN" -eq 0 && ! -f "$RUN_SUITE_BIN" ]]; then
  echo "[suite5a] ERROR: run_suite_r2.sh not found at $RUN_SUITE_BIN" >&2
  exit 1
fi

EXP_DIR="${RESULTS_ROOT}/${EXP_ID}"
mkdir -p "$EXP_DIR"

CMD=(
  bash "$RUN_SUITE_BIN"
  --base-url "$BASE_URL"
  --model "$MODEL"
  --tokenizer "$TOKENIZER"
  --exp-id "$EXP_ID"
  --config-name "$CONFIG_NAME"
  --preset "$PRESET"
  --dataset-dir "$DATASET_DIR"
  --concurrencies "$CONCURRENCIES"
  --metrics-urls "$METRICS_URLS"
  --results-root "$RESULTS_ROOT"
)

if [[ "$DRY_RUN" -eq 1 ]]; then
  CMD+=(--dry-run)
  echo "[suite5a][DRY_RUN] PYTHONHASHSEED=${PYTHONHASHSEED}"
  printf '[suite5a][DRY_RUN] CMD:'
  printf ' %q' "${CMD[@]}"
  printf '\n'
  if [[ -f "$RUN_SUITE_BIN" ]]; then "${CMD[@]}"; fi
  echo "[suite5a][DRY_RUN] Would also snapshot proxy stats from ${PROXY_STATS_URL} -> ${EXP_DIR}/proxy_stats.json"
  exit 0
fi

"${CMD[@]}"

curl -fsS --max-time 10 "$PROXY_STATS_URL" > "${EXP_DIR}/proxy_stats.json" 2>/dev/null || true

IFS=',' read -r -a C_LIST <<< "$CONCURRENCIES"
for C in "${C_LIST[@]}"; do
  C="$(echo "$C" | tr -d ' ')"
  [[ -z "$C" ]] && continue
  RUN_DIR="${EXP_DIR}/${PRESET}_c${C}"
  if [[ -d "$RUN_DIR" ]]; then
    python3 "${SCRIPT_DIR}/summarize_dfkv_telemetry.py" \
      --run-dir "$RUN_DIR" \
      --out-file "${RUN_DIR}/dfkv_telemetry.json" || true
  fi
done

echo "[suite5a] Completed ${EXP_ID} -> ${EXP_DIR}"
