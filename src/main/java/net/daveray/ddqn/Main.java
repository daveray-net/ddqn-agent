package net.daveray.ddqn;

import net.daveray.ddqn.calib.WalkForwardCalibrator;
import net.daveray.ddqn.calib.WalkForwardRefitRunner;
import net.daveray.ddqn.data.LiveMarketFeed;
import net.daveray.ddqn.data.LiveStreamingEngine;
import net.daveray.ddqn.data.TopstepXFeedAdapter;
import net.daveray.ddqn.data.YFinanceFeedAdapter;
import net.daveray.ddqn.net.NetworkArchitecture;
import net.daveray.ddqn.net.NetworkConfig;

/**
 * Entry point for the DDQN / Rainbow NQ Futures Engine.
 *
 * # Run the historical training/backtest framework with Noisy Dueling + 3-step returns
 * java -jar target/ddqn-agent-0.0.1-SNAPSHOT-jar-with-dependencies.jar --mode backtest --arch noisy_dueling --n-step 3
 *
 * # Run the historical training/backtest framework with Rainbow IQN + CVaR
 * java -jar target/ddqn-agent-0.0.1-SNAPSHOT-jar-with-dependencies.jar --mode backtest --arch rainbow_iqn --n-step 3 --num-quantiles 32 --cvar-alpha 0.25
 *
 * # Run Two-Stage Walk-Forward Calibration + Full-Dataset Refit (Recommended for limited intraday sets)
 * java -jar target/ddqn-agent-0.0.1-SNAPSHOT-jar-with-dependencies.jar --mode calibrate --arch rainbow_iqn --n-step 6 --num-quantiles 32 --cvar-alpha 0.25 --contracts 2 --multiplier 2.0 --stop-loss 25.0 --take-profit 50.0 --slippage 0.25
 *
 * # Dynamically evaluate a saved checkpoint across random windows without training
 * java -jar target/ddqn-agent-0.0.1-SNAPSHOT-jar-with-dependencies.jar --mode eval --arch rainbow_iqn --cvar-alpha 0.25 --weights data/nq_rainbow_iqn_weights_best.bin --eval-episodes 25
 *
 * # Run the live stream model
 * java -jar target/ddqn-agent-0.0.1-SNAPSHOT-jar-with-dependencies.jar --mode live --source projectx --arch rainbow_iqn --cvar-alpha 0.25 --symbol CON.F.US.MNQ.Z26 --timeframe 5 --poll 10
 */
public class Main {
    public static void main(String[] args) {
        // Parse execution variables or gracefully drop into defaults
        String mode      = getArgValue(args, "--mode", "live").toLowerCase();
        String source    = getArgValue(args, "--source", "projectx").toLowerCase();
        String symbol    = getArgValue(args, "--symbol", "CON.F.US.MNQ.Z26");
        int timeframe    = Integer.parseInt(getArgValue(args, "--timeframe", "5"));
        int pollInterval = Integer.parseInt(getArgValue(args, "--poll", "10"));
        int contracts    = Math.max(1, Integer.parseInt(getArgValue(args, "--contracts",
                                System.getenv("CONTRACTS") != null ? System.getenv("CONTRACTS") : "1")));

        double stopLoss   = Double.parseDouble(getArgValue(args, "--stop-loss",
                                System.getenv("STOP_LOSS") != null ? System.getenv("STOP_LOSS") : "15.0"));
        double takeProfit = Double.parseDouble(getArgValue(args, "--take-profit",
                                System.getenv("TAKE_PROFIT") != null ? System.getenv("TAKE_PROFIT") : "45.0"));
        double slippage   = Double.parseDouble(getArgValue(args, "--slippage",
                                System.getenv("SLIPPAGE") != null ? System.getenv("SLIPPAGE") : "0.50"));

        // Game-Over & Prop Firm Targets
        double contractMult   = Double.parseDouble(getArgValue(args, "--multiplier",
                                    System.getenv("CONTRACT_MULTIPLIER") != null ? System.getenv("CONTRACT_MULTIPLIER") : "20.0"));
        double profitTarget   = Double.parseDouble(getArgValue(args, "--profit-target",
                                    System.getenv("PROFIT_TARGET") != null ? System.getenv("PROFIT_TARGET") : "4000.0"));
        double maxDrawdown    = Double.parseDouble(getArgValue(args, "--max-drawdown",
                                    System.getenv("MAX_DRAWDOWN") != null ? System.getenv("MAX_DRAWDOWN") : "1000.0"));
        boolean appendHistory = Boolean.parseBoolean(getArgValue(args, "--append-history", "false"));

        // Network architecture & checkpoint configuration
        NetworkArchitecture arch = NetworkArchitecture.fromString(
                getArgValue(args, "--arch", System.getenv("NETWORK_ARCH") != null ? System.getenv("NETWORK_ARCH") : "single"));
        NetworkConfig netConfig = NetworkConfig.forArchitecture(arch);

        if (getArgValue(args, "--hidden-dim", null) != null) {
            netConfig = netConfig.withHiddenDim(Integer.parseInt(getArgValue(args, "--hidden-dim", "64")));
        }
        if (getArgValue(args, "--lr", null) != null) {
            netConfig = netConfig.withLearningRate(Double.parseDouble(getArgValue(args, "--lr", "0.001")));
        }
        if (getArgValue(args, "--n-step", null) != null) {
            netConfig = netConfig.withNStep(Integer.parseInt(getArgValue(args, "--n-step", "3")));
        }
        if (getArgValue(args, "--num-quantiles", null) != null) {
            netConfig = netConfig.withNumQuantiles(Integer.parseInt(getArgValue(args, "--num-quantiles", "32")));
        }
        if (getArgValue(args, "--cvar-alpha", null) != null) {
            netConfig = netConfig.withCvarAlpha(Double.parseDouble(getArgValue(args, "--cvar-alpha", "0.25")));
        }

        String weightsArg = getArgValue(args, "--weights", null);
        String bestWeightsArg = getArgValue(args, "--best-weights", null);
        if (weightsArg != null || bestWeightsArg != null) {
            netConfig = netConfig.withWeightsPaths(weightsArg, bestWeightsArg);
        }

        int evalEpisodes = Math.max(1, Integer.parseInt(getArgValue(args, "--eval-episodes", "25")));

        // Step 1: Switch over global strategy execution mode (Calibrate, Refit, Backtest, Eval, or Live)
        switch (mode) {
            case "calibrate", "walkforward" -> {
                int folds = Math.max(2, Integer.parseInt(getArgValue(args, "--folds", "2")));
                int maxUpdates = Math.max(2500, Integer.parseInt(getArgValue(args, "--max-updates", "40000")));
                int milestoneStep = Math.max(500, Integer.parseInt(getArgValue(args, "--milestone-step", "2500")));
                int maxEpSteps = Math.max(50, Integer.parseInt(getArgValue(args, "--max-ep-steps", "400")));
                int minValTrades = Math.max(1, Integer.parseInt(getArgValue(args, "--min-val-trades", "5")));

                System.out.printf("[BOOT] Starting Two-Stage Walk-Forward Calibration Mode (Arch: %s | N-Step: %d | Quantiles: %d | CVaR: %.2f | Folds: %d | MaxUpdates: %d | Milestone: %d)...%n",
                        netConfig.architecture(), netConfig.nStep(), netConfig.numQuantiles(),
                        netConfig.cvarAlpha(), folds, maxUpdates, milestoneStep);

                WalkForwardCalibrator.CalibrationConfig calibConfig =
                        new WalkForwardCalibrator.CalibrationConfig(folds, maxUpdates, milestoneStep, maxEpSteps, minValTrades);

                HistoricalBacktestHarness.runWalkForwardCalibration(
                        symbol, slippage, stopLoss, takeProfit,
                        contractMult, profitTarget, maxDrawdown, contracts, appendHistory, netConfig, calibConfig
                );
                return;
            }
            case "refit", "weekend-refit" -> {
                int rollingDays = Math.max(7, Integer.parseInt(getArgValue(args, "--rolling-days", "35")));
                int recentDays = Math.max(1, Integer.parseInt(getArgValue(args, "--recent-days", "7")));
                double recentBoostProb = Double.parseDouble(getArgValue(args, "--recent-boost-prob", "0.45"));
                int shadowDays = Math.max(1, Integer.parseInt(getArgValue(args, "--shadow-days", "5")));
                int refitUpdates = Math.max(500, Integer.parseInt(getArgValue(args, "--refit-updates", "5000")));
                double lrScale = Double.parseDouble(getArgValue(args, "--lr-scale", "0.25"));
                int maxEpSteps = Math.max(50, Integer.parseInt(getArgValue(args, "--max-ep-steps", "400")));
                int minValTrades = Math.max(1, Integer.parseInt(getArgValue(args, "--min-val-trades", "5")));
                boolean autoPromote = Boolean.parseBoolean(getArgValue(args, "--auto-promote", "true"));
                String archiveDir = getArgValue(args, "--archive-dir", "data/archive");

                System.out.printf("[BOOT] Starting Weekend Rolling Walk-Forward Refit Mode (Arch: %s | Weights: %s | Rolling: %dd | Recent: %dd @ %.0f%% | Shadow: %dd | Updates: %d | LR Scale: %.2fx)...%n",
                        netConfig.architecture(), netConfig.weightsPath(), rollingDays, recentDays,
                        recentBoostProb * 100.0, shadowDays, refitUpdates, lrScale);

                WalkForwardRefitRunner.RefitConfig refitConfig = new WalkForwardRefitRunner.RefitConfig(
                        rollingDays, recentDays, recentBoostProb, shadowDays,
                        refitUpdates, lrScale, maxEpSteps, minValTrades, autoPromote, archiveDir
                );

                HistoricalBacktestHarness.runWeekendRefit(
                        symbol, slippage, stopLoss, takeProfit,
                        contractMult, profitTarget, maxDrawdown, contracts, appendHistory, netConfig, refitConfig
                );
                return;
            }
            case "backtest" -> {
                System.out.printf("[BOOT] Starting Static CSV Historical Processing Backtest Mode (Arch: %s | N-Step: %d | Quantiles: %d | CVaR: %.2f | Weights: %s)...%n",
                        netConfig.architecture(), netConfig.nStep(), netConfig.numQuantiles(), netConfig.cvarAlpha(), netConfig.weightsPath());
                HistoricalBacktestHarness.runBacktest(
                        symbol, slippage, stopLoss, takeProfit,
                        contractMult, profitTarget, maxDrawdown, contracts, appendHistory, netConfig
                );
                return;
            }
            case "eval", "evaluate" -> {
                System.out.printf("[BOOT] Starting Checkpoint Evaluation Mode (Arch: %s | N-Step: %d | Quantiles: %d | CVaR: %.2f | Weights: %s | Episodes: %d)...%n",
                        netConfig.architecture(), netConfig.nStep(), netConfig.numQuantiles(), netConfig.cvarAlpha(), netConfig.weightsPath(), evalEpisodes);
                HistoricalBacktestHarness.runEvaluation(
                        symbol, slippage, stopLoss, takeProfit,
                        contractMult, profitTarget, maxDrawdown, contracts, appendHistory, netConfig, evalEpisodes
                );
                return;
            }
            case "live" -> System.out.println("[BOOT] Initializing Live Trading Architecture Pipeline...");
            default -> {
                System.err.printf("Error: Unknown execution mode '%s'%n", mode);
                printUsage();
                System.exit(1);
            }
        }

        // Step 2: Switch over structural live data feed source variants
        LiveMarketFeed selectedFeed = switch (source) {
            case "projectx" -> {
                System.out.println("[BOOT] Initializing Production Access: TopstepX Client Library Context...");
                yield new TopstepXFeedAdapter();
            }
            case "yfinance" -> {
                System.out.println("[BOOT] Initializing Sandbox Access: Yahoo Finance Training Core Adapter...");
                yield new YFinanceFeedAdapter();
            }
            default -> {
                System.err.printf("Error: Unknown market source provider '%s'. Defaulting to yfinance sandbox.%n", source);
                yield new YFinanceFeedAdapter();
            }
        };

        // Step 3: Spin up the core strategy execution thread harness
        try {
            selectedFeed.connect();
            LiveStreamingEngine.startEngine(
                    selectedFeed, symbol, timeframe, pollInterval,
                    slippage, stopLoss, takeProfit, contractMult, profitTarget, maxDrawdown, contracts, netConfig
            );
        } catch (Exception e) {
            System.err.println("[CRITICAL] Live Strategy Engine Initialization Failure: " + e.getMessage());
            e.printStackTrace();
            System.exit(1);
        }
    }

    private static String getArgValue(String[] args, String flag, String defaultValue) {
        for (int i = 0; i < args.length - 1; i++) {
            if (args[i].equalsIgnoreCase(flag)) return args[i + 1];
        }
        return defaultValue;
    }

    private static void printUsage() {
        System.out.println("\n========================================================");
        System.out.println("DDQN / Rainbow NQ Futures Engine - Executable Interface Usage");
        System.out.println("========================================================");
        System.out.println("Mode 1: Two-Stage Walk-Forward Calibration + Full Refit");
        System.out.println("  java -jar ddqn-engine.jar --mode calibrate --arch rainbow_iqn --n-step 6 --num-quantiles 32 --cvar-alpha 0.25 --contracts 2 --multiplier 2.0");
        System.out.println("\nMode 2: Weekend Rolling Walk-Forward Refit + Shadow Gate");
        System.out.println("  java -jar ddqn-engine.jar --mode refit --arch rainbow_iqn --n-step 6 --num-quantiles 32 --cvar-alpha 0.25 --weights data/walkforward-weights.bin --contracts 1 --multiplier 2.0");
        System.out.println("\nMode 3: Historical Data Processing Backtest (Training)");
        System.out.println("  java -jar ddqn-engine.jar --mode backtest --arch noisy_dueling --n-step 3 --contracts 2 --multiplier 2.0");
        System.out.println("  java -jar ddqn-engine.jar --mode backtest --arch rainbow_iqn --n-step 3 --num-quantiles 32 --cvar-alpha 0.25");
        System.out.println("\nMode 4: Checkpoint Evaluation (Read-Only Multi-Window Test)");
        System.out.println("  java -jar ddqn-engine.jar --mode eval --arch noisy_dueling --weights data/nq_noisy_dueling_weights_best.bin --eval-episodes 25");
        System.out.println("  java -jar ddqn-engine.jar --mode eval --arch rainbow_iqn --cvar-alpha 0.25 --weights data/nq_rainbow_iqn_weights_best.bin --eval-episodes 25");
        System.out.println("\nMode 5: Tunable Live Production REST Streaming");
        System.out.println("  java -jar ddqn-engine.jar --mode live --source projectx --arch noisy_dueling --symbol CON.F.US.MNQ.Z26 --contracts 2 --timeframe 5 --poll 10");
        System.out.println("  java -jar ddqn-engine.jar --mode live --source projectx --arch rainbow_iqn --cvar-alpha 0.25 --symbol CON.F.US.MNQ.Z26 --contracts 2 --timeframe 5 --poll 10");
        System.out.println("\nMode 6: Yahoo Finance Training Mode");
        System.out.println("  java -jar ddqn-engine.jar --mode live --source yfinance --arch noisy_dueling --symbol NQ=F --contracts 2 --timeframe 5 --poll 15");
        System.out.println("========================================================\n");
    }
}
