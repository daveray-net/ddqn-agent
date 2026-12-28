package net.daveray.ddqn.calib;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import net.daveray.ddqn.agent.DDQNAgent;
import net.daveray.ddqn.chart.ChartSet;
import net.daveray.ddqn.env.BracketConfig;
import net.daveray.ddqn.env.RiskManagedMultiTimeframeMarketEnv;
import net.daveray.ddqn.env.RiskManagedMultiTimeframeMarketEnv.Bar1M;
import net.daveray.ddqn.env.WindowSpec;
import net.daveray.ddqn.env.WindowSpec.CalibrationFold;
import net.daveray.ddqn.eps.EpsilonPolicy;
import net.daveray.ddqn.eps.EpsilonPolicy.RunMode;
import net.daveray.ddqn.net.NetworkConfig;
import net.daveray.ddqn.stats.TradingStatsTracker;
import net.daveray.ddqn.stats.TradingStatsTracker.AccountRules;
import net.daveray.ddqn.stats.TradingStatsTracker.PerformanceSnapshot;
import net.daveray.ddqn.stats.TrainingStatsTracker;
import net.daveray.ddqn.stats.TrainingStatsTracker.CalibrationMilestoneMetrics;
import net.daveray.ddqn.stats.TrainingStatsTracker.EpisodeMetrics;
import net.daveray.ddqn.util.ModelCheckpointUtil;

/**
 * Two-Stage Walk-Forward Calibration & Full-Dataset Refit Engine.
 * Stage 1: Evaluates expanding real-data folds at fixed gradient-update milestones
 *          to identify the peak generalization budget S* before overfitting decay.
 * Stage 2: Discards Stage 1 weights, initializes a fresh agent on 100% of real bars,
 *          and halts training strictly at S* gradient updates for live deployment.
 * 
 * 2. --max-updates 40000 (The Overfitting Ceiling)
 * • What it is: The total number of Adam optimizer backpropagation steps 
 * (agent.train() calls) each fold will run before stopping.
 * • Why it's measured in updates instead of episodes: Because your random-start 
 * episodes vary in length whenever --max-drawdown 1000 or --profit-target 4000 
 * triggers early, counting gradient updates guarantees every fold receives the 
 * exact same amount of neural network optimization.
 * • Data exposure: With batchSize = 32 across ~4,000–4,800 5-minute bars per fold, 
 * 40,000 updates is roughly 250–300 minibatch draws per bar—more than enough to 
 * capture the initial learning peak and reveal where overfitting decay starts.
 * 
 * 3. --milestone-step 2500 (The Checkpoint Evaluation Interval)
 * • What it is: How often Stage 1 pauses training to test the current weights on 
 * the untouched validation slice.
 * • How it plays out: With --max-updates 40000 and --milestone-step 2500, each 
 * fold runs 16 validation checkpoints (at 2,500, 5,000, 7,500, ..., 40,000 
 * updates).
 * • How S* is chosen: At each of those 16 milestones, WalkForwardCalibrator 
 * averages the validation score across Fold 1 and Fold 2, picks the update count 
 * S* with the highest mean validation score, and uses S* as the 
 * exact stopping point for Stage 2's full-dataset refit.
 * 
 * Orchestrates Stage 1 expanding folds and Stage 2 full-dataset refits while delegating
 * all financial accounting to TradingStatsTracker and all RL/calibration reporting to TrainingStatsTracker.
 */
public class WalkForwardCalibrator {

    private static final int HEARTBEAT_UPDATE_INTERVAL = 250;
    private static final String REFIT_LEDGER_PATH = "logs/calibrated_refit_trades.tsv";

    public record CalibrationConfig(
            int numFolds,
            int maxUpdatesPerFold,
            int milestoneInterval,
            int maxEpisode5mSteps,
            int minValidationTrades
    ) {
        public static CalibrationConfig defaults() {
            return new CalibrationConfig(
                    2,      // 2 expanding folds (~67% and ~83.5% train)
                    40_000, // Max gradient updates scanned per fold (--max-updates)
                    2_500,  // Validation evaluation interval (--milestone-step)
                    400,    // Cap random-start episodes at 400 x 5m bars (~1.5 trading days)
                    5       // Minimum trades required on validation fold to prevent policy collapse
            );
        }
    }

    public record CalibrationOutcome(
            int optimalGradientUpdates,
            String productionWeightsPath
    ) {}

    private final Bar1M[] masterBars;
    private final String symbol;
    private final int lookback5mBars;
    private final int lookback30mBars;
    private final double slippage;
    private final BracketConfig bracketConfig;
    private final double contractMult;
    private final double profitTarget;
    private final double maxDrawdown;
    private final int contracts;
    private final NetworkConfig netConfig;
    private final CalibrationConfig calibConfig;

    public WalkForwardCalibrator(Bar1M[] masterBars, String symbol, int lookback5mBars,
                                 double slippage, double stopLoss, double takeProfit,
                                 double contractMult, double profitTarget, double maxDrawdown,
                                 int contracts, NetworkConfig netConfig, CalibrationConfig calibConfig) {
        this(masterBars, symbol, lookback5mBars, ChartSet.DEFAULT_LOOKBACK_30M,
                slippage, BracketConfig.fixed(stopLoss, takeProfit),
                contractMult, profitTarget, maxDrawdown, contracts, netConfig, calibConfig);
    }

    public WalkForwardCalibrator(Bar1M[] masterBars, String symbol,
                                 int lookback5mBars, int lookback30mBars,
                                 double slippage, BracketConfig bracketConfig,
                                 double contractMult, double profitTarget, double maxDrawdown,
                                 int contracts, NetworkConfig netConfig, CalibrationConfig calibConfig) {
        this.masterBars = masterBars;
        this.symbol = symbol;
        this.lookback5mBars = Math.max(4, lookback5mBars);
        this.lookback30mBars = Math.max(2, lookback30mBars);
        this.slippage = slippage;
        this.bracketConfig = (bracketConfig != null) ? bracketConfig : BracketConfig.fixed(15.0, 45.0);
        this.contractMult = contractMult;
        this.profitTarget = profitTarget;
        this.maxDrawdown = maxDrawdown;
        this.contracts = contracts;
        this.netConfig = netConfig;
        this.calibConfig = (calibConfig != null) ? calibConfig : CalibrationConfig.defaults();
    }

    public CalibrationOutcome execute() {
        int warmup1mBars = Math.max(100, Math.max(lookback5mBars * 5, lookback30mBars * 30));
        List<CalibrationFold> folds = WindowSpec.buildExpandingFolds(
                warmup1mBars, masterBars.length, calibConfig.numFolds(), calibConfig.maxEpisode5mSteps());

        TrainingStatsTracker.printCalibrationStage1Header(
                masterBars.length,
                warmup1mBars,
                folds.size(),
                calibConfig.maxUpdatesPerFold(),
                calibConfig.milestoneInterval()
        );

        Map<Integer, List<CalibrationMilestoneMetrics>> resultsByUpdate = new LinkedHashMap<>();

        for (CalibrationFold fold : folds) {
            TrainingStatsTracker.printCalibrationFoldHeader(
                    fold.foldNumber(),
                    fold.trainWindow().start1mIdx(),
                    fold.trainWindow().end1mIdx(),
                    WindowSpec.DEFAULT_EMBARGO_1M_BARS,
                    fold.valWindow().start1mIdx(),
                    fold.valWindow().end1mIdx()
            );

            List<CalibrationMilestoneMetrics> foldResults = runSingleCalibrationFold(fold);
            for (CalibrationMilestoneMetrics res : foldResults) {
                resultsByUpdate.computeIfAbsent(res.gradientUpdates(), k -> new ArrayList<>()).add(res);
            }
        }

        // Select S* = argmax mean composite validation score across folds
        int optimalUpdates = TrainingStatsTracker.selectAndPrintOptimalUpdateBudget(
                resultsByUpdate, calibConfig.milestoneInterval());

        WindowSpec fullWindow = WindowSpec.fullTrainWindow(
                warmup1mBars, masterBars.length, calibConfig.maxEpisode5mSteps());
        TrainingStatsTracker.printCalibrationStage2Header(
                optimalUpdates, fullWindow.start1mIdx(), fullWindow.end1mIdx());

        String productionPath = netConfig.bestWeightsPath();
        runFullProductionRefit(fullWindow, optimalUpdates, productionPath);

        return new CalibrationOutcome(optimalUpdates, productionPath);
    }

    private List<CalibrationMilestoneMetrics> runSingleCalibrationFold(CalibrationFold fold) {
        RiskManagedMultiTimeframeMarketEnv env = buildEnv();

        EpsilonPolicy trainPolicy = EpsilonPolicy.forMode(RunMode.BACKTEST);
        DDQNAgent agent = new DDQNAgent(env.getStateDim(), 3, trainPolicy, netConfig);

        AccountRules propRules = new AccountRules(slippage, contractMult, profitTarget, maxDrawdown, 0.50, 0.72);
        TradingStatsTracker trainTracker = new TradingStatsTracker(10_000, propRules, null);

        // Instantiate valTracker once per fold so all milestone evaluations append into the same .tsv ledger
        String valLedger = String.format("logs/calib_fold_%d_val_trades.tsv", fold.foldNumber());
        TradingStatsTracker valTracker = new TradingStatsTracker(10_000, propRules, valLedger);

        TrainingStatsTracker foldStats = new TrainingStatsTracker(
                netConfig.weightsPath(), trainPolicy, netConfig.architecture());
        env.setStatsTracker(trainTracker);

        int nextMilestone = calibConfig.milestoneInterval();
        int nextHeartbeat = HEARTBEAT_UPDATE_INTERVAL;
        int episode = 0;
        long foldStartNanos = System.nanoTime();

        while (agent.getGradientUpdateCount() < calibConfig.maxUpdatesPerFold()) {
            episode++;
            double[] state = env.reset(fold.trainWindow());
            trainTracker.reset();
            trainTracker.setEpisode(episode);

            boolean done = false;
            int stepsExecuted = 0;
            while (!done && agent.getGradientUpdateCount() < calibConfig.maxUpdatesPerFold()) {
                int action = agent.selectAction(state);
                RiskManagedMultiTimeframeMarketEnv.StepResult step = env.step5M(action);

                agent.storeTransition(state, action, step.reward, step.nextState, step.done);
                agent.train();

                state = step.nextState;
                done = step.done;
                stepsExecuted++;

                int currentUpdates = agent.getGradientUpdateCount();
                if (currentUpdates >= nextHeartbeat) {
                    double elapsedSec = (System.nanoTime() - foldStartNanos) / 1_000_000_000.0;
                    TrainingStatsTracker.printCalibrationHeartbeat(
                            "Fold " + fold.foldNumber(),
                            currentUpdates,
                            calibConfig.maxUpdatesPerFold(),
                            episode,
                            elapsedSec
                    );
                    nextHeartbeat += HEARTBEAT_UPDATE_INTERVAL;
                }

                if (currentUpdates >= nextMilestone) {
                    PerformanceSnapshot valSnap = evaluateDeterministicValidation(
                            agent, nextMilestone, fold.valWindow(), valTracker);
                    double score = computeCompositeValidationScore(valSnap);

                    CalibrationMilestoneMetrics milestoneMetric = foldStats.recordCalibrationMilestone(
                            fold.foldNumber(), nextMilestone, valSnap, score);
                    TrainingStatsTracker.printCalibrationMilestoneRow(milestoneMetric);

                    env.setStatsTracker(trainTracker);
                    nextMilestone += calibConfig.milestoneInterval();
                }
            }

            env.flattenOpenPosition();
            agent.flushEpisode();
            String endCandleTs = env.getCurrentBarTimestamp();
            trainTracker.updateLastCandleTimestamp(endCandleTs);
            foldStats.updateLastCandleTimestamp(endCandleTs);
            foldStats.recordEpisode(episode, stepsExecuted, trainTracker.snapshot());
        }

        return foldStats.getCalibrationHistory();
    }

    private PerformanceSnapshot evaluateDeterministicValidation(DDQNAgent agent,
                                                              int milestoneUpdates,
                                                              WindowSpec valWindow,
                                                              TradingStatsTracker valTracker) {
        RiskManagedMultiTimeframeMarketEnv valEnv = buildEnv();
        valTracker.reset();
        valTracker.setEpisode(milestoneUpdates);
        valEnv.setStatsTracker(valTracker);

        // Switch network to deterministic CVaR eval mode for validation rollout, then restore training mode
        agent.getOnlineNetwork().setEvalMode(true);
        try {
            double[] state = valEnv.reset(valWindow);
            boolean done = false;
            while (!done) {
                double[] qVals = agent.getOnlineNetwork().predict(state);
                int greedyAction = 0;
                for (int a = 1; a < qVals.length; a++) {
                    if (qVals[a] > qVals[greedyAction]) {
                        greedyAction = a;
                    }
                }
                RiskManagedMultiTimeframeMarketEnv.StepResult step = valEnv.step5M(greedyAction);
                state = step.nextState;
                done = step.done;
            }
            valEnv.flattenOpenPosition();
            valTracker.updateLastCandleTimestamp(valEnv.getCurrentBarTimestamp());
        } finally {
            agent.getOnlineNetwork().setEvalMode(false);
        }

        return valTracker.snapshot();
    }

    /**
     * Penalizes policy collapse (< minValidationTrades), account drawdown breaches, and drawdown spikes
     * while rewarding risk-adjusted net validation PnL and profit target hits.
     */
    private double computeCompositeValidationScore(PerformanceSnapshot snap) {
        if (snap.totalTrades() < calibConfig.minValidationTrades()) {
            return -10_000.0 + (snap.totalTrades() * 100.0);
        }
        double breachPenalty = snap.drawdownBreached() ? -2_500.0 : 0.0;
        double targetBonus = snap.profitTargetHit() ? 1_000.0 : 0.0;
        return snap.netDollars() - (0.50 * snap.maxDrawdownDollars()) + breachPenalty + targetBonus;
    }

    private void runFullProductionRefit(WindowSpec fullWindow, int targetUpdates, String outputWeightsPath) {
        RiskManagedMultiTimeframeMarketEnv env = buildEnv();

        // Fresh random weights and fresh optimizer state for Stage 2
        EpsilonPolicy freshPolicy = EpsilonPolicy.forMode(RunMode.BACKTEST);
        DDQNAgent productionAgent = new DDQNAgent(env.getStateDim(), 3, freshPolicy, netConfig);

        AccountRules rules = new AccountRules(slippage, contractMult, profitTarget, maxDrawdown, 0.50, 0.72);
        TradingStatsTracker tradingStats = new TradingStatsTracker(10_000, rules, REFIT_LEDGER_PATH);
        TrainingStatsTracker refitStats = new TrainingStatsTracker(
                netConfig.weightsPath(), outputWeightsPath, freshPolicy, netConfig.architecture());
        env.setStatsTracker(tradingStats);

        int episode = 0;
        int nextHeartbeat = HEARTBEAT_UPDATE_INTERVAL;
        long refitStartNanos = System.nanoTime();

        while (productionAgent.getGradientUpdateCount() < targetUpdates) {
            episode++;
            double[] state = env.reset(fullWindow);
            tradingStats.reset();
            tradingStats.setEpisode(episode);

            boolean done = false;
            int stepsExecuted = 0;
            while (!done && productionAgent.getGradientUpdateCount() < targetUpdates) {
                int action = productionAgent.selectAction(state);
                RiskManagedMultiTimeframeMarketEnv.StepResult step = env.step5M(action);

                productionAgent.storeTransition(state, action, step.reward, step.nextState, step.done);
                productionAgent.train();

                state = step.nextState;
                done = step.done;
                stepsExecuted++;

                int currentUpdates = productionAgent.getGradientUpdateCount();
                if (currentUpdates >= nextHeartbeat) {
                    double elapsedSec = (System.nanoTime() - refitStartNanos) / 1_000_000_000.0;
                    TrainingStatsTracker.printCalibrationHeartbeat(
                            "Stage 2 Refit",
                            currentUpdates,
                            targetUpdates,
                            episode,
                            elapsedSec
                    );
                    nextHeartbeat += HEARTBEAT_UPDATE_INTERVAL;
                }
            }

            env.flattenOpenPosition();
            productionAgent.flushEpisode();

            String endCandleTs = env.getCurrentBarTimestamp();
            tradingStats.updateLastCandleTimestamp(endCandleTs);
            refitStats.updateLastCandleTimestamp(endCandleTs);

            PerformanceSnapshot snap = tradingStats.snapshot();
            EpisodeMetrics epMetrics = refitStats.recordEpisode(episode, stepsExecuted, snap);
            refitStats.printEpisodeBanner(epMetrics);
            refitStats.printRollingSummaryIfDue(episode);
        }

        // Anchor final Stage 2 refit report to the upper boundary candle of the dataset window
        int finalBarIdx = Math.min(masterBars.length - 1, Math.max(0, fullWindow.end1mIdx() - 1));
        if (masterBars.length > 0 && masterBars[finalBarIdx] != null) {
            String datasetEndTs = masterBars[finalBarIdx].timestamp;
            tradingStats.updateLastCandleTimestamp(datasetEndTs);
            refitStats.updateLastCandleTimestamp(datasetEndTs);
        }

        ModelCheckpointUtil.saveWeightsSafely(productionAgent, outputWeightsPath);
        ModelCheckpointUtil.saveWeightsSafely(productionAgent, netConfig.weightsPath());

        TrainingStatsTracker.printCalibrationStage2Complete(
                episode,
                productionAgent.getGradientUpdateCount(),
                fullWindow.start1mIdx(),
                fullWindow.end1mIdx(),
                outputWeightsPath
        );
        tradingStats.printSummary();
        refitStats.printLifecycleReport();
    }

    private RiskManagedMultiTimeframeMarketEnv buildEnv() {
        return new RiskManagedMultiTimeframeMarketEnv(
                masterBars,
                symbol,
                lookback5mBars,
                lookback30mBars,
                slippage,
                bracketConfig,
                contractMult,
                profitTarget,
                maxDrawdown,
                contracts
        );
    }
}
