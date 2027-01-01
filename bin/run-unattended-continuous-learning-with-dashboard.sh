#!/usr/bin/env bash
set -euo pipefail

JAR="target/ddqn-agent-0.0.1-SNAPSHOT-jar-with-dependencies.jar"
DATA_DIR="data"
LOG_DIR="logs"
ARCHIVE_DIR="${DATA_DIR}/checkpoints_289"
LEGACY_DIR="${DATA_DIR}/stateDim19"

BASE_WEIGHTS="${DATA_DIR}/nq_rainbow_iqn_289.bin"
BEST_WEIGHTS="${DATA_DIR}/nq_rainbow_iqn_289_best.bin"
ACTIVE_WEIGHTS="${DATA_DIR}/nq_rainbow_iqn_289_active.bin"

mkdir -p "${DATA_DIR}" "${LOG_DIR}" "${LOG_DIR}/live_history" "${ARCHIVE_DIR}" "${LEGACY_DIR}"

# 1. Safeguard: Archive legacy 19-feature checkpoints if still in data/
for f in "${DATA_DIR}"/*weights*.bin; do
  if [[ -f "$f" && "$f" != *"289"* ]]; then
    echo "[Setup] Archiving legacy checkpoint: $f -> ${LEGACY_DIR}/"
    mv "$f" "${LEGACY_DIR}/"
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

# Trap SIGTERM/SIGINT so `docker compose stop` exits cleanly and archives live trades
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

# JVM Tuning for 4 OCPU / 24 GB Ampere A1 (ARM64)
JVM_OPTS=(
  -Xms8g
  -Xmx16g
  -XX:+UseG1GC
  -XX:MaxGCPauseMillis=50
  -XX:+AlwaysPreTouch
  -Djava.awt.headless=true
)

# Shared Model & Environment Configuration (stateDim=289)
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
)

run_step() {
  local log_file="$1"
  shift
  java "${JVM_OPTS[@]}" -jar "${JAR}" "$@" > >(tee -a "${log_file}") 2>&1 &
  CHILD_PID=$!
  wait "${CHILD_PID}"
  CHILD_PID=""
}

run_dashboard_hook() {
  echo "[Dashboard] Updating ${LOG_DIR}/dashboard_289.html..."
  if [[ -x "./bin/generate-dashboard.sh" ]]; then
    ./bin/generate-dashboard.sh "${LOG_DIR}" "${DATA_DIR}" "${LOG_DIR}/dashboard_289.html" || \
      echo "[Dashboard] Warning: generate-dashboard.sh failed; continuing pipeline."
  else
    java -cp "${JAR}" net.daveray.ddqn.util.SummaryDashboardUtil "${LOG_DIR}" "${DATA_DIR}" "${LOG_DIR}/dashboard_289.html" || \
      echo "[Dashboard] Warning: SummaryDashboardUtil failed; continuing pipeline."
  fi
}

# ==============================================================================
# STAGE 1: Initial Deep Calibration (Runs only if active weights do not yet exist)
# ==============================================================================
if [[ ! -f "${ACTIVE_WEIGHTS}" ]]; then
  echo "============================================================"
  echo "[Stage 1/2] Deep Walk-Forward Calibration (3 Folds x 150k updates)"
  echo "Started: $(date -Iseconds)"
  echo "============================================================"

  run_step "${LOG_DIR}/stage1_calibrate_289.log" \
    "${COMMON_ARGS[@]}" \
    --mode calibrate \
    --folds 3 \
    --max-updates 150000 \
    --milestone-step 2500 \
    --cvar-alpha 0.25 \
    --weights "${BASE_WEIGHTS}" \
    --append-history false

  if [[ ! -f "${BEST_WEIGHTS}" ]]; then
    echo "[Error] Expected calibrated checkpoint ${BEST_WEIGHTS} not found. Aborting." >&2
    exit 1
  fi

  cp -f "${BEST_WEIGHTS}" "${ARCHIVE_DIR}/nq_289_c000_calibrated_best_$(TZ="America/New_York" date +%Y%m%d_%H%M).bin"

  echo "============================================================"
  echo "[Stage 2/2] Initial Full-Dataset Refit (35d Rolling / 7d Recent / 5d Shadow)"
  echo "Started: $(date -Iseconds)"
  echo "============================================================"

  run_step "${LOG_DIR}/stage2_refit_initial_289.log" \
    "${COMMON_ARGS[@]}" \
    --mode refit \
    --cvar-alpha 0.50 \
    --weights "${BEST_WEIGHTS}" \
    --rolling-days 35 \
    --recent-days 7 \
    --shadow-days 5 \
    --refit-updates 15000 \
    --lr-scale 0.25 \
    --auto-promote true \
    --append-history false

  cp -f "${BEST_WEIGHTS}" "${ACTIVE_WEIGHTS}"
  cp -f "${ACTIVE_WEIGHTS}" "${ARCHIVE_DIR}/nq_289_c000_initial_refit_$(TZ="America/New_York" date +%Y%m%d_%H%M).bin"
  run_dashboard_hook
else
  echo "[Resume] Found existing ${ACTIVE_WEIGHTS}. Skipping initial calibration."
  run_dashboard_hook
fi

# ==============================================================================
# STAGE 3: Continuous Live Walk-Forward Loop + Daily 17:05 ET Refit & Dashboard
# ==============================================================================
cycle=1
while [[ "${STOP_REQUESTED}" -eq 0 ]]; do
  cycle_tag=$(printf "c%03d" "${cycle}")
  archive_live_ledger "pre_${cycle_tag}"

  echo "============================================================"
  echo "[Live Loop ${cycle_tag}] Starting yfinance streaming until 17:05 ET..."
  echo "Started: $(date -Iseconds)"
  echo "============================================================"

  # Compute seconds until next 17:05 America/New_York (ET)
  now_epoch=$(date +%s)
  target_epoch=$(TZ="America/New_York" date -d "today 17:05:00" +%s)
  if [[ "${now_epoch}" -ge "${target_epoch}" ]]; then
    target_epoch=$(TZ="America/New_York" date -d "tomorrow 17:05:00" +%s)
  fi
  live_duration=$(( target_epoch - now_epoch ))

  java "${JVM_OPTS[@]}" -jar "${JAR}" \
    "${COMMON_ARGS[@]}" \
    --mode live \
    --poll 30 \
    --cvar-alpha 0.50 \
    --weights "${ACTIVE_WEIGHTS}" \
    --append-history true \
    > >(tee -a "${LOG_DIR}/live_wf_${cycle_tag}.log") 2>&1 &
  CHILD_PID=$!

  sleep_end=$(( $(date +%s) + live_duration ))
  while [[ "${STOP_REQUESTED}" -eq 0 ]] && [[ $(date +%s) -lt "${sleep_end}" ]]; do
    if ! kill -0 "${CHILD_PID}" 2>/dev/null; then
      echo "[Warning] Live process exited early; waiting 60s before checking..."
      sleep 60
      break
    fi
    sleep 30
  done

  if [[ -n "${CHILD_PID}" ]] && kill -0 "${CHILD_PID}" 2>/dev/null; then
    echo "[Live Loop ${cycle_tag}] Pausing live stream for daily refit at $(date -Iseconds)..."
    kill -TERM "${CHILD_PID}"
    wait "${CHILD_PID}" || true
    CHILD_PID=""
  fi

  [[ "${STOP_REQUESTED}" -eq 1 ]] && break

  cp -f "${ACTIVE_WEIGHTS}" "${ARCHIVE_DIR}/nq_rainbow_iqn_289_active_$(TZ="America/New_York" date +%Y%m%d_%H%M%S).bin"

  echo "============================================================"
  echo "[Daily Refit ${cycle_tag}] Running 17:05 ET Walk-Forward Refit & Shadow A/B"
  echo "Started: $(date -Iseconds)"
  echo "============================================================"

  run_step "${LOG_DIR}/daily_refit_289.log" \
    "${COMMON_ARGS[@]}" \
    --mode refit \
    --cvar-alpha 0.50 \
    --weights "${ACTIVE_WEIGHTS}" \
    --rolling-days 14 \
    --recent-days 4 \
    --shadow-days 3 \
    --refit-updates 10000 \
    --lr-scale 0.25 \
    --auto-promote true \
    --append-history false

  cp -f "${ACTIVE_WEIGHTS}" "${ARCHIVE_DIR}/nq_289_${cycle_tag}_best_$(TZ="America/New_York" date +%Y%m%d_%H%M).bin"

  # Regenerate HTML telemetry dashboard after every daily refit & shadow A/B evaluation
  run_dashboard_hook

  cycle=$(( cycle + 1 ))
  sleep 5
done
