#!/usr/bin/bash
DATE=$(date +%m-%d-%Y)
cd /home/rainbow/logs
pwd
cp rainbow_iqn-walkforward-test.log rainbow_iqn-walkforward-test_${DATE}.log
cp live_trades.tsv live_trades_${DATE}.tsv
grep -B 3 -A 9 -ie 'STRATEGY[A-Za-z ]*Report' rainbow_iqn-walkforward-test.log | grep -B 12  -E 'Ratio: ([2-9]|[1-9][0-9]+|1\.[0-9]*[1-9])' > best-sharpe_${DATE}.log
grep -B 2 -A 4 -E "[[]EXECUTION]" rainbow_iqn-walkforward-test.log > trade-executions_${DATE}.log
ls -lart
