#!/usr/bin/env bash
set -euo pipefail

mkdir -p /app/logs
exec >> /app/logs/rainbow_iqn-walkforward-test.log 2>&1

echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] Starting Rainbow IQN walkfoward testing..."

echo "java -jar ./target/ddqn-agent-0.0.1-SNAPSHOT-jar-with-dependencies.jar --arch rainbow_iqn --mode live --n-step 6 --num-quantiles 32 --cvar-alpha 1.00 --source yfinance --symbol NQ=F --contracts 1 --multiplier 2.0 --timeframe 5 --poll 30 --stop-loss 25.0 --take-profit 50.0 --slippage 0.25 --profit-target 4000 --max-drawdown 1000 --weights data/walkforward-weights.bin --append-history true"

##### WALKFORWARD TESTING
java -jar ./target/ddqn-agent-0.0.1-SNAPSHOT-jar-with-dependencies.jar --arch rainbow_iqn --mode live --n-step 6 --num-quantiles 32 --cvar-alpha 1.00 --source yfinance --symbol NQ=F --contracts 1 --multiplier 2.0 --timeframe 5 --poll 30 --stop-loss 25.0 --take-profit 50.0 --slippage 0.25 --profit-target 4000 --max-drawdown 1000 --weights data/walkforward-weights.bin --append-history true 
