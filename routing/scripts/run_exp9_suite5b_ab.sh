#!/usr/bin/env bash
# Campaign 5 (Exp-9) Suite 5b: Multi-Prefix Out-of-HBM Working-Set A/B Evaluation.
# Compares Pure HBM Champion (ENABLE_DFKV=0) vs Champion + dfkv L3 (ENABLE_DFKV=1)
# on an identical K=60 x 56K-token (~3.40M prefix tokens > 2.43M P0+P1 HBM) workload:
#   Step 1: /reset_prefix_cache on P0/P1/D (clean HBM L1)
#   Step 2: Cold Pass (suite5b_cold.jsonl, populating L3 & overflowing HBM LRU)
#   Step 3: Hot Pass WITHOUT resetting HBM (suite5b_hot.jsonl, out=2048)
#   Step 4: Telemetry & A/B comparison JSON (Output TPM, TTFT, TPOT, L3 hit rate)
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PHASE="dfkv_l3" # hbm_baseline | dfkv_l3
BASE_URL="${BASE_URL:-http://127.0.0.1:8001}"
PROXY_STATS_URL="${PROXY_STATS_URL:-${BASE_URL%/}/stats}"
MODEL="${MODEL:-glm53-afd-cluster-champ-dfkv-r3}"
TOKENIZER="${TOKENIZER:-${MODEL_DIR_ATTN:-/models/GLM-5.3}}"
DATASET_DIR="${DATASET_DIR:-/tmp/afd-cluster-23gpu-eval-r2/dfkv_r3/data_suite5b}"
NUM_PREFIXES="${NUM_PREFIXES:-60}"
PREFIX_TOKENS="${PREFIX_TOKENS:-56704}"
TAIL_TOKENS="${TAIL_TOKENS:-6336}"
COLD_ROUNDS="${COLD_ROUNDS:-1}"
HOT_ROUNDS="${HOT_ROUNDS:-3}"
COLD_OUTPUT_LEN="${COLD_OUTPUT_LEN:-128}"
HOT_OUTPUT_LEN="${HOT_OUTPUT_LEN:-2048}"
COLD_CONC="${COLD_CONC:-32}"
HOT_CONC="${HOT_CONC:-64}"
SEED="${SEED:-42}"
TAG="${TAG:-exp9}"
METRICS_URLS="${METRICS_URLS:-p0=http://192.0.2.11:8100/metrics,p1=http://192.0.2.12:8100/metrics,d=http://192.0.2.21:8200/metrics}"
RESULTS_ROOT="${RESULTS_ROOT:-/tmp/afd-cluster-23gpu-eval-r2/experiments}"
EXP_ID=""
BASELINE_DIR=""
ALLOW_FALLBACK=0
DRY_RUN=0

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]
  --phase NAME             hbm_baseline | dfkv_l3 (default: $PHASE)
  --base-url URL           Proxy URL (default: $BASE_URL)
  --model NAME             Isolated served-model-name (default: $MODEL)
  --tokenizer PATH         Tokenizer path (default: $TOKENIZER)
  --dataset-dir DIR        Suite 5b dataset directory (default: $DATASET_DIR)
  --num-prefixes N         Distinct 56K prefixes (default: $NUM_PREFIXES)
  --prefix-tokens N        Tokens per shared prefix (default: $PREFIX_TOKENS)
  --tail-tokens N          Unique tail tokens per prompt (default: $TAIL_TOKENS)
  --hot-rounds N           Hot rounds per prefix (default: $HOT_ROUNDS)
  --cold-conc N            Cold populate max-concurrency (default: $COLD_CONC)
  --hot-conc N             Hot eval max-concurrency (default: $HOT_CONC)
  --tag STR                Dataset namespace salt (default: $TAG)
  --metrics-urls CSV       Prometheus URLs (default: $METRICS_URLS)
  --results-root DIR       Output root (default: $RESULTS_ROOT)
  --exp-id ID              Override experiment directory ID
  --baseline-dir DIR       Optional hbm_baseline run dir for A/B diff report
  --allow-whitespace-fallback  Allow offline tokenizer fallback (for dry-run/CI)
  --dry-run                Generate/validate plan and print commands without calling server
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --phase) PHASE="$2"; shift 2 ;;
    --base-url) BASE_URL="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --tokenizer) TOKENIZER="$2"; shift 2 ;;
    --dataset-dir) DATASET_DIR="$2"; shift 2 ;;
    --num-prefixes) NUM_PREFIXES="$2"; shift 2 ;;
    --prefix-tokens) PREFIX_TOKENS="$2"; shift 2 ;;
    --tail-tokens) TAIL_TOKENS="$2"; shift 2 ;;
    --hot-rounds) HOT_ROUNDS="$2"; shift 2 ;;
    --cold-conc) COLD_CONC="$2"; shift 2 ;;
    --hot-conc) HOT_CONC="$2"; shift 2 ;;
    --tag) TAG="$2"; shift 2 ;;
    --metrics-urls) METRICS_URLS="$2"; shift 2 ;;
    --results-root) RESULTS_ROOT="$2"; shift 2 ;;
    --exp-id) EXP_ID="$2"; shift 2 ;;
    --baseline-dir) BASELINE_DIR="$2"; shift 2 ;;
    --allow-whitespace-fallback) ALLOW_FALLBACK=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

export PYTHONHASHSEED=0

if [[ "$PHASE" != "hbm_baseline" && "$PHASE" != "dfkv_l3" ]]; then
  echo "[suite5b] ERROR: --phase must be hbm_baseline or dfkv_l3 (got $PHASE)" >&2
  exit 2
fi

if [[ -z "$EXP_ID" ]]; then
  EXP_ID="exp9_suite5b_${PHASE}_c${HOT_CONC}"
fi

BASE_URL="${BASE_URL%/}"
RUN_DIR="${RESULTS_ROOT}/${EXP_ID}"
mkdir -p "$RUN_DIR" "$DATASET_DIR"

GEN_ARGS=(
  python3 "${GEN_DATASET_BIN:-${SCRIPT_DIR}/../../tests/gen_dfkv_l3_dataset.py}"
  --out-dir "$DATASET_DIR"
  --tokenizer "$TOKENIZER"
  --num-prefixes "$NUM_PREFIXES"
  --prefix-tokens "$PREFIX_TOKENS"
  --tail-tokens "$TAIL_TOKENS"
  --cold-rounds "$COLD_ROUNDS"
  --hot-rounds "$HOT_ROUNDS"
  --cold-output-len "$COLD_OUTPUT_LEN"
  --hot-output-len "$HOT_OUTPUT_LEN"
  --seed "$SEED"
  --tag "$TAG"
)
if [[ "$ALLOW_FALLBACK" -eq 1 ]]; then
  GEN_ARGS+=(--allow-whitespace-fallback)
fi

COLD_JSONL="${DATASET_DIR:-./data}/suite5b_cold.jsonl"
HOT_JSONL="${DATASET_DIR:-./data}/suite5b_hot.jsonl"
if [[ ! -f "$COLD_JSONL" || ! -f "$HOT_JSONL" ]]; then
  if [[ "$DRY_RUN" -eq 0 || "$ALLOW_FALLBACK" -eq 1 ]]; then
    "${GEN_ARGS[@]}" > "${RUN_DIR}/dataset_gen.json"
  else
    echo "[suite5b][DRY_RUN] Would generate dataset via: ${GEN_ARGS[*]}"
  fi
fi

COLD_NP=$((NUM_PREFIXES * COLD_ROUNDS))
HOT_NP=$((NUM_PREFIXES * HOT_ROUNDS))

COLD_CMD=(
  vllm bench serve
  --backend vllm
  --endpoint /v1/completions
  --base-url "$BASE_URL"
  --model "$MODEL"
  --tokenizer "$TOKENIZER"
  --trust-remote-code
  --dataset-name custom
  --dataset-path "$COLD_JSONL"
  --custom-output-len "$COLD_OUTPUT_LEN"
  --num-prompts "$COLD_NP"
  --max-concurrency "$COLD_CONC"
  --ignore-eos
  --seed "$SEED"
  --percentile-metrics ttft,tpot,itl,e2el
  --metric-percentiles 50,90,95,99
  --save-result
  --result-dir "$RUN_DIR"
  --result-filename cold_result.json
)

HOT_CMD=(
  vllm bench serve
  --backend vllm
  --endpoint /v1/completions
  --base-url "$BASE_URL"
  --model "$MODEL"
  --tokenizer "$TOKENIZER"
  --trust-remote-code
  --dataset-name custom
  --dataset-path "$HOT_JSONL"
  --custom-output-len "$HOT_OUTPUT_LEN"
  --num-prompts "$HOT_NP"
  --max-concurrency "$HOT_CONC"
  --ignore-eos
  --seed "$SEED"
  --percentile-metrics ttft,tpot,itl,e2el
  --metric-percentiles 50,90,95,99
  --save-result
  --save-detailed
  --result-dir "$RUN_DIR"
  --result-filename hot_result.json
)

{
  echo "PHASE=${PHASE}"
  echo "MODEL=${MODEL}"
  echo "BASE_URL=${BASE_URL}"
  echo "COLD_NP=${COLD_NP} COLD_CONC=${COLD_CONC} COLD_OUT=${COLD_OUTPUT_LEN}"
  echo "HOT_NP=${HOT_NP} HOT_CONC=${HOT_CONC} HOT_OUT=${HOT_OUTPUT_LEN}"
  printf 'COLD_CMD:'
  printf ' %q' "${COLD_CMD[@]}"
  printf '\nHOT_CMD:'
  printf ' %q' "${HOT_CMD[@]}"
  printf '\n'
} > "${RUN_DIR}/commands.log"

snapshot_metrics() {
  local tag_phase="$1"
  local IFS=','
  for item in $METRICS_URLS; do
    local role="main"
    local url="$item"
    if [[ "$item" == *=* ]]; then
      role="${item%%=*}"
      url="${item#*=}"
    fi
    local dest="${RUN_DIR}/metrics_${tag_phase}_${role}.txt"
    if [[ "$DRY_RUN" -eq 1 ]]; then
      echo "DRY_RUN curl -fsS '$url' > '$dest'" >> "${RUN_DIR}/commands.log"
    else
      curl -fsS --max-time 15 "$url" > "$dest" 2>>"${RUN_DIR}/metrics_curl.err" || true
    fi
  done
}

reset_prefix_caches() {
  local IFS=','
  for item in $METRICS_URLS; do
    local role="main"
    local url="$item"
    if [[ "$item" == *=* ]]; then
      role="${item%%=*}"
      url="${item#*=}"
    fi
    local reset_url="${url%/metrics}/reset_prefix_cache"
    if [[ "$DRY_RUN" -eq 1 ]]; then
      echo "DRY_RUN curl -fsS -X POST '$reset_url'" >> "${RUN_DIR}/commands.log"
    else
      curl -fsS --max-time 15 -X POST "$reset_url" >> "${RUN_DIR}/reset_cache.log" 2>&1 || true
    fi
  done
}

if [[ "$DRY_RUN" -eq 1 ]]; then
  snapshot_metrics "cold_before"
  snapshot_metrics "cold_after"
  snapshot_metrics "hot_before"
  snapshot_metrics "hot_after"
  echo "[suite5b][DRY_RUN] Planned ${EXP_ID} -> ${RUN_DIR}/commands.log"
  cat "${RUN_DIR}/commands.log"
  exit 0
fi

reset_prefix_caches
snapshot_metrics "cold_before"
"${COLD_CMD[@]}" > "${RUN_DIR}/cold_bench.log" 2>&1
snapshot_metrics "cold_after"

# Intentional: NO reset between Cold and Hot passes so HBM holds recent subset & L3 holds evicted working set.
snapshot_metrics "hot_before"
"${HOT_CMD[@]}" > "${RUN_DIR}/hot_bench.log" 2>&1
snapshot_metrics "hot_after"

curl -fsS --max-time 10 "$PROXY_STATS_URL" > "${RUN_DIR}/proxy_stats.json" 2>/dev/null || true

python3 "${SCRIPT_DIR}/summarize_dfkv_telemetry.py" \
  --run-dir "$RUN_DIR" \
  --phase cold \
  --out-file "${RUN_DIR}/cold_summary.json" || true

SUM_ARGS=(
  python3 "${SCRIPT_DIR}/summarize_dfkv_telemetry.py"
  --run-dir "$RUN_DIR"
  --phase hot
  --out-file "${RUN_DIR}/hot_summary.json"
)
if [[ -n "$BASELINE_DIR" ]]; then
  SUM_ARGS+=(--baseline-dir "$BASELINE_DIR")
fi
"${SUM_ARGS[@]}" || true

echo "[suite5b] Completed ${EXP_ID} -> ${RUN_DIR}"
