#!/usr/bin/env bash
set -euo pipefail

cd /app

JAR="target/ddqn-agent-0.0.1-SNAPSHOT-jar-with-dependencies.jar"
DATA_DIR="data"
CKPT_DIR="${DATA_DIR}/checkpoints_289"
LOG_DIR="logs"

BASE_WEIGHTS="${DATA_DIR}/nq_rainbow_iqn_289.bin"
CALIBRATED_BEST="${DATA_DIR}/nq_rainbow_iqn_289_best.bin"
ACTIVE_WEIGHTS="${DATA_DIR}/nq_rainbow_iqn_289_active.bin"

LIVE_SOURCE="yfinance"
LIVE_SYMBOL="NQ=F"

# Daily refit cutoff in America/New_York (17:05 ET = CME Globex maintenance break)
REFIT_HOUR_ET="17"
REFIT_MIN_ET="05"

mkdir -p "${DATA_DIR}/stateDim19" "${CKPT_DIR}" "${LOG_DIR}" "${LOG_DIR}/live_history"

# 0. Archive legacy 19-feature checkpoints to avoid sharedFc1 shape mismatch
for f in "${DATA_DIR}"/*weights*.bin; do
  if [[ -f "$f" && "$f" != *"289"* ]]; then
    echo "[Setup] Archiving legacy checkpoint: $f -> ${DATA_DIR}/stateDim19/"
    mv "$f" "${DATA_DIR}/stateDim19/"
  fi
done

archive_live_ledger() {
  local tag="${1:-session}"
  local live_tsv="${LOG_DIR}/live_trades.tsv"
  if [[ -f "${live_tsv}" ]]; then
    local line_count
    line_count=$(wc -l < "${live_tsv}" | tr -d ' ')
    if [[ "${line_count}" -gt 1 ]]; then
      local ts dest
      ts=$(TZ="America/New_York" date +%Y%m%d_%H%M%S)
      dest="${LOG_DIR}/live_history/live_trades_${ts}_${tag}.tsv"
      mv -f "${live_tsv}" "${dest}"
      echo "[Ledger] Archived ${live_tsv} ($((line_count - 1)) trades) -> ${dest}"
    fi
  fi
}

# Trap SIGTERM/SIGINT so `docker compose stop` exits cleanly within 60s
CHILD_PID=""
STOP_REQUESTED=0
cleanup() {
  STOP_REQUESTED=1
  echo "[Signal] Caught shutdown signal at $(date -Iseconds). Forwarding to Java (PID: ${CHILD_PID})..."
  if [[ -n "${CHILD_PID}" ]] && kill -0 "${CHILD_PID}" 2>/dev/null; then
    kill -TERM "${CHILD_PID}"
    wait "${CHILD_PID}" || true
  fi
  archive_live_ledger "shutdown"
  exit 0
}
trap cleanup SIGTERM SIGINT

COMMON_ARGS=(
  --arch rainbow_iqn
  --n-step 6
  --num-quantiles 32
  --symbol "${LIVE_SYMBOL}"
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
)

run_step() {
  local log_file="$1"
  shift
  java -jar "${JAR}" "$@" > >(tee -a "${log_file}") 2>&1 &
  CHILD_PID=$!
  wait "${CHILD_PID}"
  CHILD_PID=""
}

seconds_until_refit() {
  local now_epoch target_epoch
  now_epoch=$(TZ="America/New_York" date +%s)
  target_epoch=$(TZ="America/New_York" date -d "today ${REFIT_HOUR_ET}:${REFIT_MIN_ET}:00" +%s)
  if [[ "${target_epoch}" -le "${now_epoch}" ]]; then
    target_epoch=$(TZ="America/New_York" date -d "tomorrow ${REFIT_HOUR_ET}:${REFIT_MIN_ET}:00" +%s)
  fi
  echo $(( target_epoch - now_epoch ))
}

# ============================================================
# Stage 1 & 2: One-Time Calibration & Initial Full Refit
# (Skipped automatically if ACTIVE_WEIGHTS already exists)
# ============================================================
if [[ ! -f "${ACTIVE_WEIGHTS}" ]]; then
  echo "============================================================"
  echo "[Stage 1] Deep Walk-Forward Calibration (3 Folds x 150k updates)"
  echo "Started: $(date -Iseconds)"
  echo "============================================================"

  run_step "${LOG_DIR}/stage1_calibrate_289.log" \
    "${COMMON_ARGS[@]}" \
    --mode calibrate \
    --folds 3 \
    --max-updates 150000 \
    --milestone-step 2500 \
    --cvar-alpha 0.25 \
    --append-history false \
    --weights "${BASE_WEIGHTS}" \
    --best-weights "${CALIBRATED_BEST}"

  if [[ ! -f "${CALIBRATED_BEST}" ]]; then
    echo "[Error] Calibrated checkpoint ${CALIBRATED_BEST} not found. Aborting."
    exit 1
  fi

  cp -f "${CALIBRATED_BEST}" "${ACTIVE_WEIGHTS}"
  cp -f "${CALIBRATED_BEST}" "${CKPT_DIR}/nq_289_c000_calibrated_best_$(TZ="America/New_York" date +%Y%m%d_%H%M).bin"

  echo "============================================================"
  echo "[Stage 2] Initial Full-Dataset Refit (35d Rolling / 7d Recent / 5d Shadow)"
  echo "Started: $(date -Iseconds)"
  echo "============================================================"

  run_step "${LOG_DIR}/stage2_refit_initial_289.log" \
    "${COMMON_ARGS[@]}" \
    --mode refit \
    --cvar-alpha 0.50 \
    --append-history true \
    --weights "${ACTIVE_WEIGHTS}" \
    --archive-dir "${CKPT_DIR}" \
    --rolling-days 35 \
    --recent-days 7 \
    --shadow-days 5 \
    --refit-updates 15000 \
    --lr-scale 0.25 \
    --auto-promote true

  cp -f "${ACTIVE_WEIGHTS}" "${CKPT_DIR}/nq_289_c000_initial_refit_$(TZ="America/New_York" date +%Y%m%d_%H%M).bin"
fi

# ============================================================
# Stage 3+: Continuous Live Walk-Forward (yfinance) -> Daily 17:05 ET Refit
# ============================================================
CYCLE=0
while [[ "${STOP_REQUESTED}" -eq 0 ]]; do
  CYCLE=$((CYCLE + 1))
  CYCLE_TAG=$(printf "c%03d" "${CYCLE}")
  WAIT_SEC=$(seconds_until_refit)

  archive_live_ledger "pre_${CYCLE_TAG}"

  echo "============================================================"
  echo "[Cycle ${CYCLE_TAG}] Live Walk-Forward Streaming (--source ${LIVE_SOURCE} --poll 30)"
  echo "Active Weights: ${ACTIVE_WEIGHTS}"
  echo "Streaming until 17:05 ET daily refit window (${WAIT_SEC}s)..."
  echo "============================================================"

  java -jar "${JAR}" \
    "${COMMON_ARGS[@]}" \
    --mode live \
    --source "${LIVE_SOURCE}" \
    --poll 30 \
    --cvar-alpha 0.25 \
    --append-history true \
    --weights "${ACTIVE_WEIGHTS}" \
    > >(tee -a "${LOG_DIR}/live_wf_${CYCLE_TAG}.log") 2>&1 &
  CHILD_PID=$!

  SLEEP_END=$(( $(date +%s) + WAIT_SEC ))
  while [[ "${STOP_REQUESTED}" -eq 0 ]] && [[ $(date +%s) -lt "${SLEEP_END}" ]]; do
    if ! kill -0 "${CHILD_PID}" 2>/dev/null; then
      echo "[Warning] Live process exited early; waiting 60s before checking..."
      sleep 60
      break
    fi
    sleep 30
  done

  if [[ -n "${CHILD_PID}" ]] && kill -0 "${CHILD_PID}" 2>/dev/null; then
    echo "[Cycle ${CYCLE_TAG}] Pausing live stream for daily refit at $(date -Iseconds)..."
    kill -TERM "${CHILD_PID}"
    wait "${CHILD_PID}" || true
    CHILD_PID=""
  fi

  [[ "${STOP_REQUESTED}" -eq 1 ]] && break

  echo "============================================================"
  echo "[Cycle ${CYCLE_TAG}] Daily Rolling Refit (8d Rolling / 3d Recent / 2d Shadow)"
  echo "Started: $(date -Iseconds)"
  echo "============================================================"

  run_step "${LOG_DIR}/daily_refit_289.log" \
    "${COMMON_ARGS[@]}" \
    --mode refit \
    --cvar-alpha 0.50 \
    --append-history true \
    --weights "${ACTIVE_WEIGHTS}" \
    --archive-dir "${CKPT_DIR}" \
    --rolling-days 8 \
    --recent-days 3 \
    --shadow-days 2 \
    --refit-updates 5000 \
    --lr-scale 0.25 \
    --auto-promote true

  TS=$(TZ="America/New_York" date +%Y%m%d_%H%M)
  SNAPSHOT="${CKPT_DIR}/nq_289_${CYCLE_TAG}_best_${TS}.bin"
  cp -f "${ACTIVE_WEIGHTS}" "${SNAPSHOT}"
  echo "[Cycle ${CYCLE_TAG}] Archived cycle checkpoint -> ${SNAPSHOT}"
done
