#!/usr/bin/env bash
set -euo pipefail

ITERATIONS=5
JAR="target/ddqn-agent-0.0.1-SNAPSHOT-jar-with-dependencies.jar"
ARGS=" --symbol NQ=F --multiplier 2.0 --timeframe 5 --stop-loss 25.0 --take-profit 50.0 --slippage 0.25 --profit-target 4000 --max-drawdown 1000 --append-history true"

for i in $(seq 1 "$ITERATIONS"); do
  echo "=== Starting Dueling Training Loop Iteration $i / $ITERATIONS ==="
    java -jar "$JAR" --arch rainbow_iqn --mode backtest --n-step 6 --num-quantiles 32 --cvar-alpha 1.00 --weights data/nq_rainbow_iqn_weights.bin "$ARGS" 2>&1 | tee -a logs/ddqn-rainbow-train.log

  cp -f data/nq_rainbow_iqn_weights.bin "data/nq_rainbow_iqn_weights_iter${i}.bin"
  if [ -f data/nq_rainbow_iqn_weights_best.bin ]; then
    cp -f data/nq_rainbow_iqn_weights_best.bin "data/nq_rainbow_iqn_weights_best_iter${i}.bin"
  fi
  if [ -f logs/backtest_trades.tsv ]; then
    cp -f logs/backtest_trades.tsv "logs/backtest_trades_iter${i}.tsv"
  fi
done
