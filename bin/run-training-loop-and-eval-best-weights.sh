#!/usr/bin/env bash
set -euo pipefail

LOOPS=5
JAR="target/ddqn-agent-0.0.1-SNAPSHOT-jar-with-dependencies.jar"
mkdir -p data logs

COMMON_ARGS=(
  --symbol NQ=F
  --multiplier 2.0
  --timeframe 5
  --stop-loss 25.0
  --take-profit 50.0
  --slippage 0.25
  --profit-target 4000
  --max-drawdown 1000
  --append-history true
)

for i in $(seq 1 "$LOOPS"); do
  echo "=== Training Loop $i / $LOOPS (100 episodes) ==="
  java -jar "$JAR" --mode backtest --arch dueling "${COMMON_ARGS[@]}" 2>&1 | tee -a logs/ddqn-dueling-train.log

  cp -f data/nq_dueling_weights.bin "data/nq_dueling_weights_iter${i}.bin"

  if [ -f data/nq_dueling_weights_best.bin ]; then
    cp -f data/nq_dueling_weights_best.bin "data/nq_dueling_weights_best_iter${i}.bin"
    echo "=== Evaluating Best Checkpoint (Loop $i / $LOOPS) ===" | tee -a logs/ddqn-dueling-evalbest.log
    java -jar "$JAR" --mode eval --arch dueling \
      --weights data/nq_dueling_weights_best.bin \
      --eval-episodes 25 \
      "${COMMON_ARGS[@]}" 2>&1 | tee -a logs/ddqn-dueling-evalbest.log
  fi

  if [ -f logs/backtest_trades.tsv ]; then
    cp -f logs/backtest_trades.tsv "logs/backtest_trades_iter${i}.tsv"
  fi
done
