#!/usr/bin/bash
## update strategy lifecycle reports...
#
echo "update strategy lifecycle reports..."
rm -vf {strategy-report.log,lifecycle-report.log}
grep -B 3 -A 9 -ie 'STRATEGY[A-Za-z ]*Report' ddqn-baktest.log >> strategy-report.log
ls strategy-report.log
grep -c -ie 'STRATEGY[A-Za-z ]*Report' strategy-report.log
grep -B 16 -A 25 -ie 'BACKTEST[A-Za-z ]*Report' ddqn-baktest.log >> lifecycle-report.log
ls lifecycle-report.log
grep -c -ie 'BACKTEST[A-Za-z ]*Report' lifecycle-report.log
echo "Done!"
