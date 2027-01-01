#!/usr/bin/env bash
set -euo pipefail

cd /app

JAR="target/ddqn-agent-0.0.1-SNAPSHOT-jar-with-dependencies.jar"
DATA_DIR="data"
LOG_DIR="logs"

BASE_WEIGHTS="${DATA_DIR}/nq_rainbow_iqn_289.bin"
CALIBRATED_BEST="${DATA_DIR}/nq_rainbow_iqn_289_best.bin"
FINAL_WEIGHTS="${DATA_DIR}/nq_rainbow_iqn_289_deep_final.bin"

mkdir -p "${DATA_DIR}/stateDim19" "${LOG_DIR}"

# 0. Archive legacy 19-feature checkpoints to avoid sharedFc1 shape mismatch
for f in "${DATA_DIR}"/*weights*.bin; do
  if [[ -f "$f" && "$f" != *"289"* ]]; then
    echo "[Setup] Archiving legacy checkpoint: $f -> ${DATA_DIR}/stateDim19/"
    mv "$f" "${DATA_DIR}/stateDim19/"
  fi
done

# Trap SIGTERM/SIGINT so `docker compose down` / `stop` flushes cleanly within 60s
CHILD_PID=""
cleanup() {
  echo "[Signal] Caught shutdown signal at $(date -Iseconds). Forwarding to Java (PID: ${CHILD_PID})..."
  if [[ -n "${CHILD_PID}" ]] && kill -0 "${CHILD_PID}" 2>/dev/null; then
    kill -TERM "${CHILD_PID}"
    wait "${CHILD_PID}" || true
  fi
  exit 0
}
trap cleanup SIGTERM SIGINT

# Shared Model & Environment Configuration (stateDim=289)
# Note: JVM heap (-Xms4g -Xmx16g -XX:+UseG1GC) is inherited from JAVA_TOOL_OPTIONS in compose.yaml
COMMON_ARGS=(
  --arch rainbow_iqn
  --n-step 6
  --num-quantiles 32
  --symbol NQ=F
  --contracts 2
  --multiplier 2.0
  --timeframe 5
  --lookback-5m 48
  --lookback-30m 16
  --stop-loss-atr 2.0
  --take-profit-atr 3.0
  --slippage 0.25
  --profit-target 4000
  --max-drawdown 1000
  --append-history false
)

run_step() {
  local log_file="$1"
  shift
  # Run in background + wait so bash traps SIGTERM immediately
  java -jar "${JAR}" "$@" > >(tee -a "${log_file}") 2>&1 &
  CHILD_PID=$!
  wait "${CHILD_PID}"
  CHILD_PID=""
}

echo "============================================================"
echo "[Stage 1/3] Deep Walk-Forward Calibration (3 Folds x 150k updates)"
echo "Started: $(date -Iseconds)"
echo "============================================================"

run_step "${LOG_DIR}/stage1_calibrate_289.log" \
  "${COMMON_ARGS[@]}" \
  --mode calibrate \
  --folds 3 \
  --max-updates 150000 \
  --milestone-step 2500 \
  --cvar-alpha 0.25 \
  --weights "${BASE_WEIGHTS}"

if [[ ! -f "${CALIBRATED_BEST}" ]]; then
  echo "[Error] Calibrated checkpoint ${CALIBRATED_BEST} not found. Aborting."
  exit 1
fi

# Preserve an immutable copy of Stage 1 best weights before Stage 2 refit updates them
cp -f "${CALIBRATED_BEST}" "${FINAL_WEIGHTS}"

echo "============================================================"
echo "[Stage 2/3] Full-Dataset Continuous Refit (35d Rolling / 7d Recent / 5d Shadow)"
echo "Started: $(date -Iseconds)"
echo "============================================================"

run_step "${LOG_DIR}/stage2_refit_289.log" \
  "${COMMON_ARGS[@]}" \
  --mode refit \
  --cvar-alpha 0.50 \
  --weights "${FINAL_WEIGHTS}" \
  --rolling-days 35 \
  --recent-days 7 \
  --shadow-days 5 \
  --refit-updates 15000 \
  --lr-scale 0.25 \
  --auto-promote true

echo "============================================================"
echo "[Stage 3/3] Read-Only Out-of-Sample Evaluation (25 Episodes)"
echo "Started: $(date -Iseconds)"
echo "============================================================"

# Rotate previous eval TSV so results from this deep run stay isolated
if [[ -f "${LOG_DIR}/eval_best_trades.tsv" ]]; then
  mv "${LOG_DIR}/eval_best_trades.tsv" "${LOG_DIR}/eval_best_trades_prev_$(date +%Y%m%d_%H%M%S).tsv"
fi

run_step "${LOG_DIR}/stage3_eval_289.log" \
  "${COMMON_ARGS[@]}" \
  --mode eval \
  --cvar-alpha 0.25 \
  --eval-episodes 25 \
  --weights "${FINAL_WEIGHTS}"

echo "============================================================"
echo "[Complete] All 3 stages finished cleanly at $(date -Iseconds)"
echo "Final weights saved to: ${FINAL_WEIGHTS}"
echo "============================================================"

