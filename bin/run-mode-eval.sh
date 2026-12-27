#!/usr/bin/env bash
set -euo pipefail

mkdir -p /app/logs
exec >> /app/logs/rainbow_iqn-eval.log 2>&1

echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] Starting Rainbow IQN eval..."

echo "java -jar ./target/ddqn-agent-0.0.1-SNAPSHOT-jar-with-dependencies.jar --arch rainbow_iqn --mode eval --n-step 6 --num-quantiles 32 --cvar-alpha 0.25 --symbol NQ=F --contracts 2 --multiplier 2.0 --timeframe 5 --stop-loss 25.0 --take-profit 50.0 --slippage 0.25 --profit-target 4000 --max-drawdown 1000 --weights data/nq_rainbow_iqn_weights_best.bin --append-history true"


java -jar ./target/ddqn-agent-0.0.1-SNAPSHOT-jar-with-dependencies.jar --arch rainbow_iqn --mode eval --n-step 6 --num-quantiles 32 --cvar-alpha 0.25 --symbol NQ=F --contracts 2 --multiplier 2.0 --timeframe 5 --stop-loss 25.0 --take-profit 50.0 --slippage 0.25 --profit-target 4000 --max-drawdown 1000 --weights data/nq_rainbow_iqn_weights_best.bin --append-history true
