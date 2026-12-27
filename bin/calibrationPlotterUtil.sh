## CalibrationPlotterUtil
# java -cp target/ddqn-agent-0.0.1-SNAPSHOT-jar-with-dependencies.jar \
# net.daveray.ddqn.util.CalibrationPlotterUtil \
# logs/rainbow_iqn-train.log \
# logs/calibrated_refit_trades.tsv \
# logs/calibration_report.html

docker compose run --rm --entrypoint java iqn-cvar \
  -cp target/ddqn-agent-0.0.1-SNAPSHOT-jar-with-dependencies.jar \
  net.daveray.ddqn.util.CalibrationPlotterUtil \
  logs/rainbow-iqn-eval.log logs/eval_best_trades.tsv logs/report.html



