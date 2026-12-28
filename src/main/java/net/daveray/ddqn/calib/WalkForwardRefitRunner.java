package net.daveray.ddqn.calib;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.time.Instant;
import java.time.ZoneId;
import java.time.format.DateTimeFormatter;
import java.time.temporal.ChronoUnit;
import java.util.Locale;
import java.util.concurrent.ThreadLocalRandom;

import net.daveray.ddqn.agent.DDQNAgent;
import net.daveray.ddqn.chart.ChartSet;
import net.daveray.ddqn.env.BracketConfig;
import net.daveray.ddqn.env.RiskManagedMultiTimeframeMarketEnv;
import net.daveray.ddqn.env.RiskManagedMultiTimeframeMarketEnv.Bar1M;
import net.daveray.ddqn.env.WindowSpec;
import net.daveray.ddqn.eps.EpsilonPolicy;
import net.daveray.ddqn.eps.EpsilonPolicy.RunMode;
import net.daveray.ddqn.net.NetworkConfig;
import net.daveray.ddqn.stats.TradingStatsTracker;
import net.daveray.ddqn.stats.TradingStatsTracker.AccountRules;
import net.daveray.ddqn.stats.TradingStatsTracker.PerformanceSnapshot;
import net.daveray.ddqn.stats.TrainingStatsTracker;
import net.daveray.ddqn.stats.TrainingStatsTracker.EpisodeMetrics;
import net.daveray.ddqn.util.ModelCheckpointUtil;
import net.daveray.ddqn.util.TimeUtil;

/**
 * Weekend Rolling Walk-Forward Refit & Shadow Validation Gate.
 * 1. Archives the active production checkpoint to data/archive/.
 * 2. Slices a rolling N-day window and audits 1m bars for rollover price jumps.
 * 3. Warm-starts from incumbent weights at a scaled-down learning rate with recency-boosted episode sampling.
 * 4. Benchmarks candidate vs. incumbent deterministically on the trailing out-of-sample shadow window
 *    and promotes only if risk-adjusted performance clears the gate.
 */
public class WalkForwardRefitRunner {

    private static final int HEARTBEAT_UPDATE_INTERVAL = 250;
    private static final double ROLLOVER_JUMP_ALERT_POINTS = 250.0;
    private static final String REFIT_TRAIN_LEDGER = "logs/weekend_refit_train_trades.tsv";
    private static final String SHADOW_INCUMBENT_LEDGER = "logs/shadow_incumbent_trades.tsv";
    private static final String SHADOW_CANDIDATE_LEDGER = "logs/shadow_candidate_trades.tsv";

    public record RefitConfig(
            int rollingDays,
            int recentBoostDays,
            double recentBoostProb,
            int shadowValDays,
            int refitGradientUpdates,
            double lrScale,
            int maxEpisode5mSteps,
            int minValidationTrades,
            boolean autoPromote,
            String archiveDir
    ) {
        public static RefitConfig defaults() {
            return new RefitConfig(
                    35,     // 5-week rolling window
                    7,      // Boost sampling on trailing 7 days
                    0.45,   // 45% of episodes start inside the trailing 7-day window
                    5,      // Trailing 5 calendar/trading days held out for Shadow Gate
                    5_000,  // Controlled warm-start update budget (~15-20 episodes)
                    0.25,   // 0.25x base Adam learning rate to prevent catastrophic forgetting
                    400,    // ~1.5 trading days per training episode
                    5,      // Minimum trades required on shadow validation slice
                    true,   // Automatically promote candidate -> active weights if gate passes
                    "data/archive"
            );
        }
    }

    public record RefitOutcome(
            boolean promoted,
            String archivePath,
            String candidatePath,
            String activeWeightsPath,
            double incumbentShadowScore,
            double candidateShadowScore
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
    private final RefitConfig refitConfig;

    public WalkForwardRefitRunner(Bar1M[] masterBars, String symbol, int lookback5mBars,
                                  double slippage, double stopLoss, double takeProfit,
                                  double contractMult, double profitTarget, double maxDrawdown,
                                  int contracts, NetworkConfig netConfig, RefitConfig refitConfig) {
        this(masterBars, symbol, lookback5mBars, ChartSet.DEFAULT_LOOKBACK_30M,
                slippage, BracketConfig.fixed(stopLoss, takeProfit),
                contractMult, profitTarget, maxDrawdown, contracts, netConfig, refitConfig);
    }

    public WalkForwardRefitRunner(Bar1M[] masterBars, String symbol,
                                  int lookback5mBars, int lookback30mBars,
                                  double slippage, BracketConfig bracketConfig,
                                  double contractMult, double profitTarget, double maxDrawdown,
                                  int contracts, NetworkConfig netConfig, RefitConfig refitConfig) {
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
        this.refitConfig = (refitConfig != null) ? refitConfig : RefitConfig.defaults();
    }

    public RefitOutcome execute() {
        String activeWeightsPath = netConfig.weightsPath();
        if (!ModelCheckpointUtil.checkpointExists(activeWeightsPath)) {
            throw new IllegalStateException("Cannot run warm-start refit: active checkpoint not found at " + activeWeightsPath);
        }

        String candidateWeightsPath = deriveCandidatePath(activeWeightsPath);
        String archivePath = archiveActiveWeights(activeWeightsPath);

        int warmup1mBars = Math.max(100, Math.max(lookback5mBars * 5, lookback30mBars * 30));
        Bar1M[] rollingBars = sliceRollingBars(masterBars, refitConfig.rollingDays(), warmup1mBars);
        auditDataHygiene(rollingBars);

        int totalBars = rollingBars.length;
        int shadowStartIdx = findCutoffIndexByDays(rollingBars, refitConfig.shadowValDays(), warmup1mBars + 500);
        int trainEndIdx = Math.max(warmup1mBars + 500, shadowStartIdx - WindowSpec.DEFAULT_EMBARGO_1M_BARS);
        int recentTrainStartIdx = findCutoffIndexByDays(rollingBars,
                refitConfig.shadowValDays() + refitConfig.recentBoostDays(), warmup1mBars);
        recentTrainStartIdx = Math.min(recentTrainStartIdx, Math.max(warmup1mBars, trainEndIdx - 300));

        WindowSpec fullTrainWindow = new WindowSpec(
                "Rolling-Train", warmup1mBars, trainEndIdx, refitConfig.maxEpisode5mSteps(), false);
        WindowSpec recentTrainWindow = new WindowSpec(
                "Recent-Boost-Train", recentTrainStartIdx, trainEndIdx, refitConfig.maxEpisode5mSteps(), false);
        WindowSpec shadowValWindow = new WindowSpec(
                "Shadow-Holdout-Val", shadowStartIdx, totalBars, -1, true);

        printRefitHeader(activeWeightsPath, archivePath, candidateWeightsPath,
                totalBars, fullTrainWindow, recentTrainWindow, shadowValWindow);

        // 1. Evaluate Incumbent Baseline deterministically on Shadow Holdout
        PerformanceSnapshot incumbentSnap = evaluateCheckpointOnWindow(
                rollingBars, activeWeightsPath, shadowValWindow, SHADOW_INCUMBENT_LEDGER);
        double incumbentScore = computeShadowScore(incumbentSnap);

        // 2. Warm-Start Fine-Tune Candidate with Scaled-Down LR & Recency-Weighted Sampling
        double scaledLr = netConfig.learningRate() * refitConfig.lrScale();
        NetworkConfig fineTuneConfig = netConfig
                .withLearningRate(scaledLr)
                .withWeightsPaths(candidateWeightsPath, candidateWeightsPath);

        RiskManagedMultiTimeframeMarketEnv trainEnv = buildEnv(rollingBars);
        EpsilonPolicy trainPolicy = EpsilonPolicy.forMode(RunMode.BACKTEST);
        DDQNAgent candidateAgent = new DDQNAgent(trainEnv.getStateDim(), 3, trainPolicy, fineTuneConfig);

        if (!candidateAgent.loadWeights(activeWeightsPath)) {
            throw new IllegalStateException("Failed to warm-start candidate agent from " + activeWeightsPath);
        }

        AccountRules rules = new AccountRules(slippage, contractMult, profitTarget, maxDrawdown, 0.50, 0.72);
        TradingStatsTracker trainTracker = new TradingStatsTracker(10_000, rules, REFIT_TRAIN_LEDGER);
        TrainingStatsTracker refitStats = new TrainingStatsTracker(
                candidateWeightsPath, candidateWeightsPath, trainPolicy, fineTuneConfig.architecture());
        trainEnv.setStatsTracker(trainTracker);

        int baseUpdates = candidateAgent.getGradientUpdateCount();
        int targetUpdates = baseUpdates + refitConfig.refitGradientUpdates();
        int nextHeartbeat = baseUpdates + HEARTBEAT_UPDATE_INTERVAL;
        int episode = 0;
        long startNanos = System.nanoTime();

        while (candidateAgent.getGradientUpdateCount() < targetUpdates) {
            episode++;
            boolean useRecentBoost = ThreadLocalRandom.current().nextDouble() < refitConfig.recentBoostProb();
            WindowSpec chosenSpec = useRecentBoost ? recentTrainWindow : fullTrainWindow;

            double[] state = trainEnv.reset(chosenSpec);
            trainTracker.reset();
            trainTracker.setEpisode(episode);

            boolean done = false;
            int stepsExecuted = 0;
            while (!done && candidateAgent.getGradientUpdateCount() < targetUpdates) {
                int action = candidateAgent.selectAction(state);
                RiskManagedMultiTimeframeMarketEnv.StepResult step = trainEnv.step5M(action);

                candidateAgent.storeTransition(state, action, step.reward, step.nextState, step.done);
                candidateAgent.train();

                state = step.nextState;
                done = step.done;
                stepsExecuted++;

                int currentUpdates = candidateAgent.getGradientUpdateCount();
                if (currentUpdates >= nextHeartbeat) {
                    double elapsedSec = (System.nanoTime() - startNanos) / 1_000_000_000.0;
                    TrainingStatsTracker.printCalibrationHeartbeat(
                            "Weekend Refit",
                            currentUpdates - baseUpdates,
                            refitConfig.refitGradientUpdates(),
                            episode,
                            elapsedSec
                    );
                    nextHeartbeat += HEARTBEAT_UPDATE_INTERVAL;
                }
            }

            trainEnv.flattenOpenPosition();
            candidateAgent.flushEpisode();
            String endTs = trainEnv.getCurrentBarTimestamp();
            trainTracker.updateLastCandleTimestamp(endTs);
            refitStats.updateLastCandleTimestamp(endTs);

            EpisodeMetrics epMetrics = refitStats.recordEpisode(episode, stepsExecuted, trainTracker.snapshot());
            refitStats.printEpisodeBanner(epMetrics);
        }

        ModelCheckpointUtil.saveWeightsSafely(candidateAgent, candidateWeightsPath);
        refitStats.printLifecycleReport();

        // 3. Evaluate Fine-Tuned Candidate deterministically on the identical Shadow Holdout
        PerformanceSnapshot candidateSnap = evaluateCheckpointOnWindow(
                rollingBars, candidateWeightsPath, shadowValWindow, SHADOW_CANDIDATE_LEDGER);
        double candidateScore = computeShadowScore(candidateSnap);

        // 4. Shadow Promotion Gate
        boolean passesMinTrades = candidateSnap.totalTrades() >= refitConfig.minValidationTrades();
        boolean passesDrawdown = !candidateSnap.drawdownBreached();
        boolean beatsIncumbent = candidateScore >= incumbentScore;
        boolean promoted = false;

        printShadowGateComparison(incumbentSnap, incumbentScore, candidateSnap, candidateScore,
                passesMinTrades, passesDrawdown, beatsIncumbent);

        if (passesMinTrades && passesDrawdown && beatsIncumbent) {
            if (refitConfig.autoPromote()) {
                try {
                    Files.copy(Path.of(candidateWeightsPath), Path.of(activeWeightsPath),
                            StandardCopyOption.REPLACE_EXISTING);
                    promoted = true;
                    System.out.printf("[SHADOW GATE: PROMOTED] Copied %s -> %s%n",
                            candidateWeightsPath, activeWeightsPath);
                } catch (IOException e) {
                    System.err.println("[ERROR] Failed to promote candidate weights: " + e.getMessage());
                }
            } else {
                System.out.printf("[SHADOW GATE: PASSED] Auto-promote disabled; candidate ready at %s%n",
                        candidateWeightsPath);
            }
        } else {
            System.out.printf("[SHADOW GATE: REJECTED] Retaining incumbent weights at %s%n", activeWeightsPath);
        }

        return new RefitOutcome(promoted, archivePath, candidateWeightsPath, activeWeightsPath,
                incumbentScore, candidateScore);
    }

    private PerformanceSnapshot evaluateCheckpointOnWindow(Bar1M[] bars, String weightsPath,
                                                           WindowSpec valWindow, String ledgerPath) {
        RiskManagedMultiTimeframeMarketEnv evalEnv = buildEnv(bars);
        EpsilonPolicy evalPolicy = EpsilonPolicy.forMode(RunMode.EVAL);
        DDQNAgent evalAgent = new DDQNAgent(evalEnv.getStateDim(), 3, evalPolicy, netConfig);

        if (!evalAgent.loadWeights(weightsPath)) {
            throw new IllegalStateException("Failed to load weights for shadow evaluation: " + weightsPath);
        }

        AccountRules rules = new AccountRules(slippage, contractMult, profitTarget, maxDrawdown, 0.50, 0.72);
        TradingStatsTracker tracker = new TradingStatsTracker(10_000, rules, ledgerPath);
        tracker.setEpisode(1);
        evalEnv.setStatsTracker(tracker);

        evalAgent.getOnlineNetwork().setEvalMode(true);
        double[] state = evalEnv.reset(valWindow);
        boolean done = false;
        while (!done) {
            int action = evalAgent.selectAction(state);
            RiskManagedMultiTimeframeMarketEnv.StepResult step = evalEnv.step5M(action);
            state = step.nextState;
            done = step.done;
        }
        evalEnv.flattenOpenPosition();
        tracker.updateLastCandleTimestamp(evalEnv.getCurrentBarTimestamp());
        return tracker.snapshot();
    }

    private double computeShadowScore(PerformanceSnapshot snap) {
        if (snap.totalTrades() < refitConfig.minValidationTrades()) {
            return -10_000.0 + (snap.totalTrades() * 100.0);
        }
        double breachPenalty = snap.drawdownBreached() ? -2_500.0 : 0.0;
        double targetBonus = snap.profitTargetHit() ? 1_000.0 : 0.0;
        double sharpeBonus = Math.max(-2.0, Math.min(5.0, snap.sharpeRatio())) * 50.0;
        return snap.netDollars() - (0.50 * snap.maxDrawdownDollars()) + sharpeBonus + breachPenalty + targetBonus;
    }

    private String archiveActiveWeights(String activeWeightsPath) {
        try {
            Path src = Path.of(activeWeightsPath);
            Path archiveDir = Path.of(refitConfig.archiveDir());
            Files.createDirectories(archiveDir);

            String stamp = DateTimeFormatter.ofPattern("yyyyMMdd_HHmmss")
                    .withZone(ZoneId.of("America/New_York"))
                    .format(Instant.now());
            String baseName = src.getFileName().toString().replace(".bin", "");
            Path dst = archiveDir.resolve(baseName + "_" + stamp + ".bin");

            Files.copy(src, dst, StandardCopyOption.REPLACE_EXISTING);
            System.out.printf("[ARCHIVE] Preserved baseline checkpoint -> %s%n", dst);
            return dst.toString();
        } catch (IOException e) {
            throw new RuntimeException("Failed to archive active checkpoint before refit: " + e.getMessage(), e);
        }
    }

    private static String deriveCandidatePath(String activeWeightsPath) {
        if (activeWeightsPath.endsWith(".bin")) {
            return activeWeightsPath.substring(0, activeWeightsPath.length() - 4) + "_candidate.bin";
        }
        return activeWeightsPath + "_candidate.bin";
    }

    private static Bar1M[] sliceRollingBars(Bar1M[] allBars, int rollingDays, int minRequiredBars) {
        if (allBars == null || allBars.length <= minRequiredBars || rollingDays <= 0) {
            return allBars;
        }
        int startIdx = findCutoffIndexByDays(allBars, rollingDays, 0);
        if (allBars.length - startIdx < minRequiredBars) {
            startIdx = Math.max(0, allBars.length - minRequiredBars);
        }
        if (startIdx == 0) {
            return allBars;
        }
        Bar1M[] sliced = new Bar1M[allBars.length - startIdx];
        System.arraycopy(allBars, startIdx, sliced, 0, sliced.length);
        return sliced;
    }

    private static int findCutoffIndexByDays(Bar1M[] bars, int trailingDays, int floorIdx) {
        if (bars == null || bars.length == 0 || trailingDays <= 0) {
            return floorIdx;
        }
        try {
            Instant endInstant = TimeUtil.parseInstant(bars[bars.length - 1].timestamp);
            Instant cutoff = endInstant.minus(trailingDays, ChronoUnit.DAYS);
            for (int i = floorIdx; i < bars.length; i++) {
                if (bars[i] != null && bars[i].timestamp != null) {
                    Instant t = TimeUtil.parseInstant(bars[i].timestamp);
                    if (!t.isBefore(cutoff)) {
                        return i;
                    }
                }
            }
        } catch (Exception ignored) {
            // Fall back to approximate bar count (~1,380 1m Globex bars per trading day)
        }
        int approxBars = trailingDays * 1_380;
        return Math.max(floorIdx, bars.length - approxBars);
    }

    private static void auditDataHygiene(Bar1M[] bars) {
        int rolloverJumps = 0;
        int outOfOrder = 0;
        Instant prevTime = null;
        double prevClose = Double.NaN;

        for (int i = 0; i < bars.length; i++) {
            Bar1M b = bars[i];
            if (b == null) continue;
            if (!Double.isNaN(prevClose) && Math.abs(b.open - prevClose) >= ROLLOVER_JUMP_ALERT_POINTS) {
                rolloverJumps++;
                System.out.printf("[DATA AUDIT WARN] Large 1m gap (%.2f -> %.2f) at %s (possible contract rollover)%n",
                        prevClose, b.open, b.timestamp);
            }
            try {
                Instant t = TimeUtil.parseInstant(b.timestamp);
                if (prevTime != null && !t.isAfter(prevTime)) {
                    outOfOrder++;
                }
                prevTime = t;
            } catch (Exception ignored) {}
            prevClose = b.close;
        }
        System.out.printf("[DATA AUDIT] Rolling slice verified: %,d bars | Rollover Jumps (>=%.0f pts): %d | Non-monotonic Timestamps: %d%n",
                bars.length, ROLLOVER_JUMP_ALERT_POINTS, rolloverJumps, outOfOrder);
    }

    private void printRefitHeader(String activePath, String archivePath, String candidatePath,
                                  int totalBars, WindowSpec fullTrain, WindowSpec recentTrain, WindowSpec shadowVal) {
        System.out.println("\n========================================================");
        System.out.println("     WEEKEND WALK-FORWARD REFIT & SHADOW GATE RUNNER    ");
        System.out.println("========================================================");
        System.out.printf("Incumbent Weights : %s (Archived: %s)%n", activePath, archivePath);
        System.out.printf("Candidate Output  : %s%n", candidatePath);
        System.out.printf("Rolling Bars      : %,d | Fine-Tune Updates: %,d | LR Scale: %.2fx (%.6f)%n",
                totalBars, refitConfig.refitGradientUpdates(), refitConfig.lrScale(),
                netConfig.learningRate() * refitConfig.lrScale());
        System.out.printf("Full Train Window : [%d, %d) | Recent Boost [%d, %d) @ %.0f%% prob%n",
                fullTrain.start1mIdx(), fullTrain.end1mIdx(),
                recentTrain.start1mIdx(), recentTrain.end1mIdx(), refitConfig.recentBoostProb() * 100.0);
        System.out.printf("Shadow Holdout    : [%d, %d) (Embargo: %d bars)%n",
                shadowVal.start1mIdx(), shadowVal.end1mIdx(), WindowSpec.DEFAULT_EMBARGO_1M_BARS);
        System.out.println("========================================================\n");
    }

    private void printShadowGateComparison(PerformanceSnapshot inc, double incScore,
                                           PerformanceSnapshot cand, double candScore,
                                           boolean minTradesOk, boolean ddOk, boolean scoreOk) {
        System.out.println("\n========================================================");
        System.out.println("          SHADOW VALIDATION GATE COMPARISON             ");
        System.out.println("========================================================");
        System.out.printf(Locale.US,
                "Incumbent | Trades: %3d | Net PnL: $%+8.2f | MaxDD: $%6.2f | PF: %s | Sharpe: %5.2f | Score: %+8.2f%n",
                inc.totalTrades(), inc.netDollars(), inc.maxDrawdownDollars(),
                TradingStatsTracker.formatProfitFactor(inc.profitFactor()), inc.sharpeRatio(), incScore);
        System.out.printf(Locale.US,
                "Candidate | Trades: %3d | Net PnL: $%+8.2f | MaxDD: $%6.2f | PF: %s | Sharpe: %5.2f | Score: %+8.2f%n",
                cand.totalTrades(), cand.netDollars(), cand.maxDrawdownDollars(),
                TradingStatsTracker.formatProfitFactor(cand.profitFactor()), cand.sharpeRatio(), candScore);
        System.out.printf("Gate Checks -> MinTrades(>=%d): %s | NoBust: %s | Score(Cand>=Inc): %s%n",
                refitConfig.minValidationTrades(), minTradesOk, ddOk, scoreOk);
        System.out.println("========================================================");
    }

    private RiskManagedMultiTimeframeMarketEnv buildEnv(Bar1M[] bars) {
        return new RiskManagedMultiTimeframeMarketEnv(
                bars, symbol, lookback5mBars, lookback30mBars,
                slippage, bracketConfig,
                contractMult, profitTarget, maxDrawdown, contracts
        );
    }
}
