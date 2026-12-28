package net.daveray.ddqn;

import net.daveray.ddqn.agent.DDQNAgent;
import net.daveray.ddqn.calib.WalkForwardCalibrator;
import net.daveray.ddqn.calib.WalkForwardCalibrator.CalibrationConfig;
import net.daveray.ddqn.calib.WalkForwardRefitRunner;
import net.daveray.ddqn.calib.WalkForwardRefitRunner.RefitConfig;
import net.daveray.ddqn.chart.ChartSet;
import net.daveray.ddqn.data.CsvFileFeedAdapter;
import net.daveray.ddqn.env.BracketConfig;
import net.daveray.ddqn.env.RiskManagedMultiTimeframeMarketEnv;
import net.daveray.ddqn.env.RiskManagedMultiTimeframeMarketEnv.Bar1M;
import net.daveray.ddqn.eps.EpsilonPolicy;
import net.daveray.ddqn.eps.EpsilonPolicy.RunMode;
import net.daveray.ddqn.net.NetworkConfig;
import net.daveray.ddqn.stats.TradingStatsTracker;
import net.daveray.ddqn.stats.TradingStatsTracker.AccountRules;
import net.daveray.ddqn.stats.TradingStatsTracker.PerformanceSnapshot;
import net.daveray.ddqn.stats.TrainingStatsTracker;
import net.daveray.ddqn.stats.TrainingStatsTracker.EpisodeMetrics;
import net.daveray.ddqn.util.ModelCheckpointUtil;

/**
 * Updated Training Harness Execution Flow Notice how clean the high-level
 * execution script remains. The internal timing differences are completely
 * encapsulated within the environment wrapper, meaning your training pipeline
 * can treat it as a standardized step engine:
 *
 * Reward Dynamics with Bracket Liquidations
 * Adding risk brackets drastically alters how the neural network updates
 * its layers during backpropagation:
 *   • Punishing Greed: If the agent tries to hold a losing position over multiple
 * bars, the environment hits it with a immediate localized reward drop of -15.5
 * points (15-point loss + 0.5 slippage) instead of letting a catastrophic
 * trailing loss propagate.
 *   • Positive Reinforcement: Reaching the
 * takeProfitPoints boundary delivers a strong, immediate positive reward
 * gradient, teaching the Adam optimizer to favor action paths that
 * systematically hitting your targets.
 *
 * Enhanced Array-Backed Training Harness.
 * Keeps your original environment layout and adds a final verification audit on exit.
 * Tracks episodic and lifecycle tracking metrics for deep reinforcement learning.
 * Separates financial accounting (TradingStatsTracker) from RL telemetry (TrainingStatsTracker).
 * Uses randomized episode start offsets during training to prevent memorization
 * of the opening bars and ensure broad regime exploration across the CSV dataset.
 * Runs a continuous 50-episode training loop with randomized episode start offsets,
 * rolling 10-episode progress diagnostics, and best-checkpoint preservation.
 * and delegates exploration rate lifecycle and checkpoint persistence to EpsilonPolicy.
 * Uses EpsilonPolicy for mode-aware exploration lifecycle and checkpoint persistence.
 * Protects nq_ddqn_weights_best.bin from ever being overwritten by losing or low-quality runs.
 * and NetworkConfig for pluggable Single-Stream vs. Dueling Q-Network architectures.
 * Historical Backtest & Read-Only Checkpoint Evaluation Harness.
 * Delegates all financial accounting to TradingStatsTracker, RL/evaluation telemetry
 * to TrainingStatsTracker, and checkpoint persistence checks to ModelCheckpointUtil.
 * 
 * Historical Backtest, Read-Only Checkpoint Evaluation, and Two-Stage Walk-Forward Calibration Harness.
 * Delegates financial accounting to TradingStatsTracker, RL telemetry to TrainingStatsTracker,
 * checkpoint persistence checks to ModelCheckpointUtil, and two-stage calibration/refit to WalkForwardCalibrator.
 * Historical Backtest, Read-Only Checkpoint Evaluation, Two-Stage Walk-Forward Calibration,
 * and Weekend Rolling Walk-Forward Refit Harness.
 * Delegates financial accounting to TradingStatsTracker, RL telemetry to TrainingStatsTracker
 * (with explicit NetworkArchitecture wiring for NoisyNet-aware reporting), checkpoint persistence
 * checks to ModelCheckpointUtil, calibration to WalkForwardCalibrator, and rolling refits to WalkForwardRefitRunner.
 * Supports multi-timeframe ChartSet lookbacks (--lookback-5m, --lookback-30m) and
 * hybrid Fixed-vs-ATR BracketConfig rules.

 */
public class HistoricalBacktestHarness {
    static final String csvPath = "data/NQ_1M_Historical.csv";
    static final String tradeLedgerPath = "logs/backtest_trades.tsv";
    static final String evalTradeLedgerPath = "logs/eval_best_trades.tsv";

    private static final int MINUTES_PER_MACRO_BAR = 5;
    private static final int MIN_FORWARD_BARS = 1500; // ~25 hours of forward data per randomized episode

    public static void runBacktest(String symbol, double slippage, double stopLoss, double takeProfit,
                                   double contractMult, double profitTarget, double maxDrawdown,
                                   int contracts, boolean appendHistory) {
        runBacktest(symbol, slippage, stopLoss, takeProfit, contractMult, profitTarget, maxDrawdown,
                contracts, appendHistory, NetworkConfig.singleDefault());
    }

    public static void runBacktest(String symbol, double slippage, double stopLoss, double takeProfit,
                                   double contractMult, double profitTarget, double maxDrawdown,
                                   int contracts, boolean appendHistory, NetworkConfig netConfig) {
        runBacktest(symbol, ChartSet.DEFAULT_LOOKBACK_5M, ChartSet.DEFAULT_LOOKBACK_30M,
                slippage, BracketConfig.fixed(stopLoss, takeProfit),
                contractMult, profitTarget, maxDrawdown, contracts, appendHistory, netConfig);
    }

    public static void runBacktest(String symbol, int lookback5m, int lookback30m,
                                   double slippage, BracketConfig bracketConfig,
                                   double contractMult, double profitTarget, double maxDrawdown,
                                   int contracts, boolean appendHistory, NetworkConfig netConfig) {

        NetworkConfig activeConfig = (netConfig != null) ? netConfig : NetworkConfig.singleDefault();
        BracketConfig activeBrackets = (bracketConfig != null) ? bracketConfig : BracketConfig.fixed(15.0, 45.0);
        String activeWeightsFile = activeConfig.weightsPath();
        String activeBestWeightsFile = activeConfig.bestWeightsPath();

        CsvFileFeedAdapter feed = initializeFeed(symbol, appendHistory, "[BACKTEST]",
                String.format("Arch: %s | N-Step: %d | Lookback: %dx5m/%dx30m | Brackets: %s | Contracts: %d | Mult: $%.2f/pt",
                        activeConfig.architecture(), activeConfig.nStep(), lookback5m, lookback30m,
                        activeBrackets.describe(), contracts, contractMult));
        if (feed == null) {
            return;
        }

        RiskManagedMultiTimeframeMarketEnv env = createEnvironment(
                feed, symbol, lookback5m, lookback30m, slippage, activeBrackets,
                contractMult, profitTarget, maxDrawdown, contracts);

        int trainingEpisodes = 100;

        EpsilonPolicy epsilonPolicy = EpsilonPolicy.forMode(RunMode.BACKTEST);
        DDQNAgent agent = new DDQNAgent(env.getStateDim(), 3, epsilonPolicy, activeConfig);

        // Pre-load prior intelligence checkpoints if they exist (restores/bounds epsilonPolicy state)
        agent.loadWeights(activeWeightsFile);

        // Configure financial accounting rules (slippage + commissions/fees) and trade ledger file
        AccountRules rules = new AccountRules(slippage, contractMult, profitTarget, maxDrawdown, 0.50, 0.72);
        TradingStatsTracker tradingStats = new TradingStatsTracker(10_000, rules, tradeLedgerPath);
        TrainingStatsTracker trainingStats = new TrainingStatsTracker(
                activeWeightsFile, activeBestWeightsFile, epsilonPolicy, activeConfig.architecture());
        env.setStatsTracker(tradingStats);

        for (int ep = 1; ep <= trainingEpisodes; ep++) {
            feed.resetStream();
            double[] state = env.resetRandom(MIN_FORWARD_BARS);
            tradingStats.reset();
            tradingStats.setEpisode(ep);

            System.out.printf("%n[EPISODE %2d START] Bar Index: %d | Timestamp: %s%n",
                    ep, env.getCurrentBarIndex(), env.getCurrentBarTimestamp());

            boolean done = false;
            int decisionsExecuted = 0;

            while (!done) {
                int action = agent.selectAction(state);
                RiskManagedMultiTimeframeMarketEnv.StepResult result = env.step5M(action);

                agent.storeTransition(state, action, result.reward, result.nextState, result.done);
                agent.train();

                state = result.nextState;
                done = result.done;
                decisionsExecuted++;
            }

            // Force-close any open trade at the end of the episode so all PnL is realized & logged
            env.flattenOpenPosition();
            agent.flushEpisode();

            String endCandleTs = env.getCurrentBarTimestamp();
            tradingStats.updateLastCandleTimestamp(endCandleTs);
            trainingStats.updateLastCandleTimestamp(endCandleTs);

            // Capture reconciled snapshot and record episode telemetry
            PerformanceSnapshot finSnapshot = tradingStats.snapshot();
            EpisodeMetrics epMetrics = trainingStats.recordEpisode(ep, decisionsExecuted, finSnapshot);

            trainingStats.printEpisodeBanner(epMetrics);
            tradingStats.printSummary();

            // Always persist latest weights + policy state
            ModelCheckpointUtil.saveWeightsSafely(agent, activeWeightsFile);

            // Preserve highest-performing checkpoint only when genuinely profitable with solid sample size
            if (trainingStats.checkAndUpdateBestCheckpoint(finSnapshot)) {
                ModelCheckpointUtil.saveWeightsSafely(agent, activeBestWeightsFile);
                System.out.printf("[CHECKPOINT] New Best Model Saved -> %s (Episode %d Net PnL: $%+.2f | PF: %s)%n",
                        activeBestWeightsFile, ep, trainingStats.getBestEpisodeDollars(),
                        TradingStatsTracker.formatProfitFactor(finSnapshot.profitFactor()));
            }

            // Track 10-episode rolling progress
            trainingStats.printRollingSummaryIfDue(ep);
        }

        trainingStats.printLifecycleReport();
        System.out.println("Trade ledger saved to: " + tradeLedgerPath);
        System.out.println("tradingStats.getLedger saved to: " + tradingStats.getLedgerFilePath());
        System.out.println("Historical backtest pipeline cycle exited cleanly.");
    }

    /**
     * Evaluates a saved checkpoint across multiple randomized market windows without mutating
     * weights, replay buffer, epsilon decay state, or training trade ledgers.
     */
    public static void runEvaluation(String symbol, double slippage, double stopLoss, double takeProfit,
                                     double contractMult, double profitTarget, double maxDrawdown,
                                     int contracts, boolean appendHistory, NetworkConfig netConfig,
                                     int evalEpisodes) {
        runEvaluation(symbol, ChartSet.DEFAULT_LOOKBACK_5M, ChartSet.DEFAULT_LOOKBACK_30M,
                slippage, BracketConfig.fixed(stopLoss, takeProfit),
                contractMult, profitTarget, maxDrawdown, contracts, appendHistory, netConfig, evalEpisodes);
    }

    public static void runEvaluation(String symbol, int lookback5m, int lookback30m,
                                     double slippage, BracketConfig bracketConfig,
                                     double contractMult, double profitTarget, double maxDrawdown,
                                     int contracts, boolean appendHistory, NetworkConfig netConfig,
                                     int evalEpisodes) {

        NetworkConfig activeConfig = (netConfig != null) ? netConfig : NetworkConfig.singleDefault();
        BracketConfig activeBrackets = (bracketConfig != null) ? bracketConfig : BracketConfig.fixed(15.0, 45.0);
        String targetWeightsFile = activeConfig.weightsPath();
        int episodes = Math.max(1, evalEpisodes);

        if (!ModelCheckpointUtil.checkpointExists(targetWeightsFile)) {
            System.err.printf("[EVAL] Aborting: Checkpoint file not found at %s%n", targetWeightsFile);
            return;
        }

        CsvFileFeedAdapter feed = initializeFeed(symbol, appendHistory, "[EVAL]",
                String.format("Arch: %s | Checkpoint: %s | Lookback: %dx5m/%dx30m | Brackets: %s | Episodes: %d",
                        activeConfig.architecture(), targetWeightsFile, lookback5m, lookback30m,
                        activeBrackets.describe(), episodes));
        if (feed == null) {
            return;
        }

        RiskManagedMultiTimeframeMarketEnv env = createEnvironment(
                feed, symbol, lookback5m, lookback30m, slippage, activeBrackets,
                contractMult, profitTarget, maxDrawdown, contracts);

        // RunMode.EVAL enforces zero epsilon and deterministic zero-noise inference for NoisyNets
        EpsilonPolicy evalPolicy = EpsilonPolicy.forMode(RunMode.EVAL);
        DDQNAgent agent = new DDQNAgent(env.getStateDim(), 3, evalPolicy, activeConfig);

        if (!agent.loadWeights(targetWeightsFile)) {
            System.err.printf("[EVAL] Aborting: Could not load checkpoint at %s%n", targetWeightsFile);
            return;
        }

        AccountRules rules = new AccountRules(slippage, contractMult, profitTarget, maxDrawdown, 0.50, 0.72);
        TradingStatsTracker tradingStats = new TradingStatsTracker(10_000, rules, evalTradeLedgerPath);
        TrainingStatsTracker evalStats = new TrainingStatsTracker(
                targetWeightsFile, evalPolicy, activeConfig.architecture());
        env.setStatsTracker(tradingStats);

        for (int ep = 1; ep <= episodes; ep++) {
            feed.resetStream();
            double[] state = env.resetRandom(MIN_FORWARD_BARS);
            tradingStats.reset();
            tradingStats.setEpisode(ep);

            boolean done = false;
            int decisionsExecuted = 0;
            while (!done) {
                int action = agent.selectAction(state);
                RiskManagedMultiTimeframeMarketEnv.StepResult result = env.step5M(action);
                state = result.nextState;
                done = result.done;
                decisionsExecuted++;
            }

            env.flattenOpenPosition();

            String endCandleTs = env.getCurrentBarTimestamp();
            tradingStats.updateLastCandleTimestamp(endCandleTs);
            evalStats.updateLastCandleTimestamp(endCandleTs);

            PerformanceSnapshot snap = tradingStats.snapshot();
            EpisodeMetrics epMetrics = evalStats.recordEpisode(ep, decisionsExecuted, snap);
            evalStats.printEvaluationEpisodeLine(episodes, epMetrics);
        }

        evalStats.printEvaluationReport(activeConfig.architecture(), tradingStats.getLedgerFilePath());
    }

    /**
     * Runs Stage 1 expanding walk-forward calibration to determine the optimal gradient-update
     * stopping budget S*, followed by Stage 2 fresh full-dataset refit halted strictly at S*.
     */
    public static void runWalkForwardCalibration(String symbol, double slippage, double stopLoss, double takeProfit,
                                                 double contractMult, double profitTarget, double maxDrawdown,
                                                 int contracts, boolean appendHistory, NetworkConfig netConfig,
                                                 CalibrationConfig calibConfig) {
        runWalkForwardCalibration(symbol, ChartSet.DEFAULT_LOOKBACK_5M, ChartSet.DEFAULT_LOOKBACK_30M,
                slippage, BracketConfig.fixed(stopLoss, takeProfit),
                contractMult, profitTarget, maxDrawdown, contracts, appendHistory, netConfig, calibConfig);
    }

    public static void runWalkForwardCalibration(String symbol, int lookback5m, int lookback30m,
                                                 double slippage, BracketConfig bracketConfig,
                                                 double contractMult, double profitTarget, double maxDrawdown,
                                                 int contracts, boolean appendHistory, NetworkConfig netConfig,
                                                 CalibrationConfig calibConfig) {
        NetworkConfig activeConfig = (netConfig != null) ? netConfig : NetworkConfig.rainbowIqnDefault();
        BracketConfig activeBrackets = (bracketConfig != null) ? bracketConfig : BracketConfig.fixed(15.0, 45.0);
        CsvFileFeedAdapter feed = initializeFeed(symbol, appendHistory, "[CALIBRATE]",
                String.format("Arch: %s | N-Step: %d | Quantiles: %d | CVaR: %.2f | Lookback: %dx5m/%dx30m | Brackets: %s | Contracts: %d | Mult: $%.2f/pt",
                        activeConfig.architecture(), activeConfig.nStep(),
                        activeConfig.numQuantiles(), activeConfig.cvarAlpha(),
                        lookback5m, lookback30m, activeBrackets.describe(), contracts, contractMult));
        if (feed == null) {
            return;
        }

        Bar1M[] bar1mArray = feed.getAllCachedBars().toArray(new Bar1M[0]);
        WalkForwardCalibrator calibrator = new WalkForwardCalibrator(
                bar1mArray, symbol, lookback5m, lookback30m,
                slippage, activeBrackets,
                contractMult, profitTarget, maxDrawdown,
                contracts, activeConfig, calibConfig
        );
        calibrator.execute();
    }

    /**
     * Runs a Weekend Rolling Walk-Forward Refit from an existing production checkpoint
     * with scaled-down learning rate, recency-boosted episode sampling, and a Shadow Gate.
     */
    public static void runWeekendRefit(String symbol, double slippage, double stopLoss, double takeProfit,
                                       double contractMult, double profitTarget, double maxDrawdown,
                                       int contracts, boolean appendHistory, NetworkConfig netConfig,
                                       RefitConfig refitConfig) {
        runWeekendRefit(symbol, ChartSet.DEFAULT_LOOKBACK_5M, ChartSet.DEFAULT_LOOKBACK_30M,
                slippage, BracketConfig.fixed(stopLoss, takeProfit),
                contractMult, profitTarget, maxDrawdown, contracts, appendHistory, netConfig, refitConfig);
    }

    public static void runWeekendRefit(String symbol, int lookback5m, int lookback30m,
                                       double slippage, BracketConfig bracketConfig,
                                       double contractMult, double profitTarget, double maxDrawdown,
                                       int contracts, boolean appendHistory, NetworkConfig netConfig,
                                       RefitConfig refitConfig) {
        NetworkConfig activeConfig = (netConfig != null) ? netConfig : NetworkConfig.rainbowIqnDefault();
        BracketConfig activeBrackets = (bracketConfig != null) ? bracketConfig : BracketConfig.fixed(15.0, 45.0);
        CsvFileFeedAdapter feed = initializeFeed(symbol, appendHistory, "[REFIT]",
                String.format("Arch: %s | Weights: %s | Lookback: %dx5m/%dx30m | Brackets: %s | LR Scale: %.2fx | Updates: %d",
                        activeConfig.architecture(), activeConfig.weightsPath(),
                        lookback5m, lookback30m, activeBrackets.describe(),
                        refitConfig.lrScale(), refitConfig.refitGradientUpdates()));
        if (feed == null) {
            return;
        }

        Bar1M[] bar1mArray = feed.getAllCachedBars().toArray(new Bar1M[0]);
        WalkForwardRefitRunner runner = new WalkForwardRefitRunner(
                bar1mArray, symbol, lookback5m, lookback30m,
                slippage, activeBrackets,
                contractMult, profitTarget, maxDrawdown,
                contracts, activeConfig, refitConfig
        );
        runner.execute();
    }

    private static CsvFileFeedAdapter initializeFeed(String symbol, boolean appendHistory, String tag, String details) {
        CsvFileFeedAdapter feed = new CsvFileFeedAdapter(csvPath, symbol, appendHistory);
        System.out.printf("%s Initializing feed adapter for %s (%s)...%n", tag, symbol, details);
        try {
            feed.connect();
            feed.fetchHistoricalLookback(symbol, ChartSet.DEFAULT_LOOKBACK_5M * MINUTES_PER_MACRO_BAR);
            return feed;
        } catch (Exception e) {
            System.err.println("Fatal: Failed to initialize historical feed adapter: " + e.getMessage());
            e.printStackTrace();
            return null;
        }
    }

    private static RiskManagedMultiTimeframeMarketEnv createEnvironment(
            CsvFileFeedAdapter feed, String symbol, int lookback5m, int lookback30m,
            double slippage, BracketConfig bracketConfig,
            double contractMult, double profitTarget, double maxDrawdown, int contracts) {
        Bar1M[] bar1mArray = feed.getAllCachedBars().toArray(new Bar1M[0]);
        return new RiskManagedMultiTimeframeMarketEnv(
                bar1mArray,
                symbol,
                lookback5m,
                lookback30m,
                slippage,
                bracketConfig,
                contractMult,
                profitTarget,
                maxDrawdown,
                contracts
        );
    }
}
