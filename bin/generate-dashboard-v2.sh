#!/usr/bin/env bash
set -euo pipefail

cd /app

JAR="target/ddqn-agent-0.0.1-SNAPSHOT-jar-with-dependencies.jar"
LOGS_DIR="${1:-logs}"
DATA_DIR="${2:-data}"
OUT_HTML="${3:-logs/dashboard_289.html}"

java -Djava.awt.headless=true \
  -cp "${JAR}" \
  net.daveray.ddqn.util.SummaryDashboardUtil "${LOGS_DIR}" "${DATA_DIR}" "${OUT_HTML}"

