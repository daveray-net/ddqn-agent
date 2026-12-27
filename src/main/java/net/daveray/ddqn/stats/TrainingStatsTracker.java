package net.daveray.ddqn.stats;

import java.io.File;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;

import net.daveray.ddqn.eps.EpsilonPolicy;
import net.daveray.ddqn.net.NetworkArchitecture;

/**
 * Isolated Reinforcement Learning & Neural Network training/evaluation telemetry tracker.
 * Tracks episode outcomes, optimization curves, rolling window summaries, checkpoint health,
 * Top-K Sharpe x ProfitFactor checkpoint promotion, NoisyNet-aware epsilon exploration reporting,
 * 3-way episode outcome classification (TargetWin / DrawdownBust / WindowTimeout),
 * walk-forward calibration peak-and-decay curves, read-only evaluation aggregates, and latest data candle timestamp.
 */
public class TrainingStatsTracker {

    /**
     * Immutable record capturing the complete telemetry of a single training or evaluation episode.
     */
    public record EpisodeMetrics(
            int episodeNumber,
            int stepsExecuted,
            double endEpsilon,
            TradingStatsTracker.PerformanceSnapshot financialSnapshot
    ) {}

    /**
     * Immutable record capturing a Stage 1 walk-forward validation milestone at a specific gradient update count.
     */
    public record CalibrationMilestoneMetrics(
            int foldNumber,
            int gradientUpdates,
            double compositeScore,
            TradingStatsTracker.PerformanceSnapshot financialSnapshot
    ) {}

    /**
     * Immutable record representing a Top-K ranked checkpoint ordered by Sharpe * min(ProfitFactor, 5.0).
     */
    public record RankedCheckpoint(
            int episodeNumber,
            double qualityScore,
            double netDollars,
            double sharpeRatio,
            double profitFactor,
            int totalTrades
    ) {}

    /**
     * Immutable summary of a read-only multi-window checkpoint evaluation pass.
     */
    public record EvaluationSummary(
            String checkpointPath,
            NetworkArchitecture architecture,
            int episodesEvaluated,
            int totalTradesExecuted,
            int positiveEpisodes,
            int profitTargetHits,
            double cumulativeNetDollars,
            double averageEpisodeDollars,
            double bestEpisodeDollars,
            double worstEpisodeDollars,
            double tradeWeightedProfitFactor,
            String evalLedgerPath
    ) {}

    public static final int MAX_TOP_CHECKPOINTS = 3;
    private static final double MIN_BEST_NET_DOLLARS = 0.0;
    private static final int MIN_BEST_TRADES = 5;
    private static final double MIN_BEST_PROFIT_FACTOR = 1.25;
    private static final double PROFIT_FACTOR_CAP = 5.0;

    private final String weightsFilePath;
    private final String bestWeightsFilePath;
    private final EpsilonPolicy epsilonPolicy;
    private final NetworkArchitecture architecture;
    private final double initialEpsilon;
    private final String initialPolicyState;
    private final List<EpisodeMetrics> episodeHistory = new ArrayList<>();
    private final List<CalibrationMilestoneMetrics> calibrationHistory = new ArrayList<>();
    private final List<RankedCheckpoint> topCheckpoints = new ArrayList<>();

    // 3-way episode outcome counters (Target Wins vs. Drawdown Busts vs. Window Timeouts)
    private int targetWins = 0;
    private int drawdownBusts = 0;
    private int windowTimeouts = 0;
    private int positiveTimeouts = 0;
    private int nonPositiveTimeouts = 0;

    private String lastCandleTimestamp = "";

    // Best-checkpoint qualification state (moved out of HistoricalBacktestHarness)
    private double bestEpisodeDollars = 0.0;
    private double bestQualityScore = 0.0;

    // Rolling 10-episode window state (moved out of HistoricalBacktestHarness)
    private int rollingWins = 0;
    private double rollingPnLDollars = 0.0;

    // Multi-episode evaluation aggregation state (moved out of HistoricalBacktestHarness)
    private int evalTotalTrades = 0;
    private int evalPositiveEpisodes = 0;
    private int evalTargetHits = 0;
    private double evalCumulativeNetDollars = 0.0;
    private double evalWorstEpisodeDollars = Double.POSITIVE_INFINITY;
    private double evalBestEpisodeDollars = Double.NEGATIVE_INFINITY;
    private double evalWeightedProfitFactorSum = 0.0;
    private int evalPfWeightTrades = 0;

    public TrainingStatsTracker(String weightsFilePath, EpsilonPolicy epsilonPolicy) {
        this(weightsFilePath, null, epsilonPolicy, null);
    }

    public TrainingStatsTracker(String weightsFilePath, String bestWeightsFilePath, EpsilonPolicy epsilonPolicy) {
        this(weightsFilePath, bestWeightsFilePath, epsilonPolicy, null);
    }

    public TrainingStatsTracker(String weightsFilePath, EpsilonPolicy epsilonPolicy, NetworkArchitecture architecture) {
        this(weightsFilePath, null, epsilonPolicy, architecture);
    }

    public TrainingStatsTracker(String weightsFilePath, String bestWeightsFilePath,
                                EpsilonPolicy epsilonPolicy, NetworkArchitecture architecture) {
        this.weightsFilePath = weightsFilePath;
        this.bestWeightsFilePath = bestWeightsFilePath;
        this.epsilonPolicy = Objects.requireNonNull(epsilonPolicy, "epsilonPolicy must not be null");
        this.architecture = (architecture != null) ? architecture : inferArchitectureFromPath(weightsFilePath);
        this.initialEpsilon = effectiveEpsilon();
        this.initialPolicyState = describeEffectivePolicyState();
    }

    private static NetworkArchitecture inferArchitectureFromPath(String path) {
        if (path == null) return NetworkArchitecture.SINGLE;
        String lower = path.toLowerCase(Locale.ROOT);
        if (lower.contains("rainbow") || lower.contains("iqn")) return NetworkArchitecture.RAINBOW_IQN;
        if (lower.contains("noisy")) return NetworkArchitecture.NOISY_DUELING;
        if (lower.contains("dueling")) return NetworkArchitecture.DUELING;
        return NetworkArchitecture.SINGLE;
    }

    private boolean usesNoisyNets() {
        return architecture != null && architecture.usesNoisyNets();
    }

    private double effectiveEpsilon() {
        return usesNoisyNets() ? 0.0 : epsilonPolicy.current();
    }

    private String describeEffectivePolicyState() {
        if (usesNoisyNets()) {
            return String.format("NOISY_NETS_ACTIVE (%s | Eps: 0.0000 | Factorized Gaussian Exploration)", architecture);
        }
        return epsilonPolicy.describeState();
    }

    public void updateLastCandleTimestamp(String timestamp) {
        if (timestamp != null && !timestamp.isBlank()) {
            this.lastCandleTimestamp = timestamp;
        }
    }

    public String getLastCandleTimestamp() {
        return this.lastCandleTimestamp;
    }

    public EpisodeMetrics recordEpisode(int episodeNumber, int stepsExecuted,
                                        TradingStatsTracker.PerformanceSnapshot financialSnapshot) {
        double epDollars = financialSnapshot.netDollars();

        if (financialSnapshot.profitTargetHit()) {
            targetWins++;
            rollingWins++;
            evalTargetHits++;
        } else if (financialSnapshot.drawdownBreached()) {
            drawdownBusts++;
        } else {
            windowTimeouts++;
            if (epDollars > 0.0) {
                positiveTimeouts++;
            } else {
                nonPositiveTimeouts++;
            }
        }

        rollingPnLDollars += epDollars;

        evalCumulativeNetDollars += epDollars;
        evalTotalTrades += financialSnapshot.totalTrades();
        if (epDollars > 0.0) {
            evalPositiveEpisodes++;
        }
        if (epDollars < evalWorstEpisodeDollars) {
            evalWorstEpisodeDollars = epDollars;
        }
        if (epDollars > evalBestEpisodeDollars) {
            evalBestEpisodeDollars = epDollars;
        }
        if (financialSnapshot.totalTrades() > 0 && Double.isFinite(financialSnapshot.profitFactor())) {
            evalWeightedProfitFactorSum += financialSnapshot.profitFactor() * financialSnapshot.totalTrades();
            evalPfWeightTrades += financialSnapshot.totalTrades();
        }

        EpisodeMetrics metrics = new EpisodeMetrics(
                episodeNumber,
                stepsExecuted,
                effectiveEpsilon(),
                financialSnapshot
        );
        episodeHistory.add(metrics);
        return metrics;
    }


    /**
     *  Walk-Forward Calibration Telemetry & Peak-and-Decay Selection
     * Records a Stage 1 walk-forward validation milestone snapshot and prints its single-line summary.
     * Top-K Sharpe * ProfitFactor Checkpoint Ranking
     * Computes risk-adjusted checkpoint quality score: Sharpe * min(ProfitFactor, 5.0).
     * Caps ProfitFactor at 5.0 so 0-loss (INF) flukes cannot overpower disciplined multi-trade runs.
     */
    public static double computeCheckpointQualityScore(TradingStatsTracker.PerformanceSnapshot snap) {
        if (snap == null) {
            return 0.0;
        }
        double sharpe = Math.max(0.0, snap.sharpeRatio());
        double pf = snap.profitFactor();
        double cappedPf = (!Double.isFinite(pf) || pf > PROFIT_FACTOR_CAP) ? PROFIT_FACTOR_CAP : Math.max(0.0, pf);
        return sharpe * cappedPf;
    }

    /**
     * Evaluates whether an episode qualifies for the Top-3 checkpoints ranked by
     * Sharpe * min(ProfitFactor, 5.0).
     *
     * @return 1-based rank (1, 2, or 3) if inserted into Top-3, or 0 if not qualified.
     */
    public int evaluateTopCheckpointRank(int episodeNumber, TradingStatsTracker.PerformanceSnapshot finSnapshot) {
        if (finSnapshot.netDollars() <= MIN_BEST_NET_DOLLARS
                || finSnapshot.totalTrades() < MIN_BEST_TRADES
                || finSnapshot.profitFactor() < MIN_BEST_PROFIT_FACTOR
                || finSnapshot.sharpeRatio() <= 0.0) {
            return 0;
        }

        double score = computeCheckpointQualityScore(finSnapshot);
        if (score <= 0.0) {
            return 0;
        }

        RankedCheckpoint candidate = new RankedCheckpoint(
                episodeNumber,
                score,
                finSnapshot.netDollars(),
                finSnapshot.sharpeRatio(),
                finSnapshot.profitFactor(),
                finSnapshot.totalTrades()
        );

        int insertIdx = 0;
        while (insertIdx < topCheckpoints.size() && topCheckpoints.get(insertIdx).qualityScore() >= score) {
            insertIdx++;
        }

        if (insertIdx >= MAX_TOP_CHECKPOINTS) {
            return 0;
        }

        topCheckpoints.add(insertIdx, candidate);
        if (topCheckpoints.size() > MAX_TOP_CHECKPOINTS) {
            topCheckpoints.remove(topCheckpoints.size() - 1);
        }

        if (insertIdx == 0) {
            bestQualityScore = score;
            if (finSnapshot.netDollars() > bestEpisodeDollars) {
                bestEpisodeDollars = finSnapshot.netDollars();
            }
        }
        return insertIdx + 1;
    }

    public List<RankedCheckpoint> getTopCheckpoints() {
        return Collections.unmodifiableList(topCheckpoints);
    }

    public double getBestQualityScore() {
        return bestQualityScore;
    }

    /**
     * Legacy single-best check retained for backward compatibility.
     */
    public boolean checkAndUpdateBestCheckpoint(TradingStatsTracker.PerformanceSnapshot finSnapshot) {
        if (finSnapshot.netDollars() > bestEpisodeDollars
                && finSnapshot.netDollars() > MIN_BEST_NET_DOLLARS
                && finSnapshot.totalTrades() >= MIN_BEST_TRADES
                && finSnapshot.profitFactor() >= MIN_BEST_PROFIT_FACTOR) {
            bestEpisodeDollars = finSnapshot.netDollars();
            return true;
        }
        return false;
    }

    public double getBestEpisodeDollars() {
        return bestEpisodeDollars;
    }

    // =========================================================================
    //   Walk-Forward Calibration Telemetry & Peak-and-Decay Reporting
    // =========================================================================

    public CalibrationMilestoneMetrics recordCalibrationMilestone(
            int foldNumber,
            int gradientUpdates,
            TradingStatsTracker.PerformanceSnapshot financialSnapshot,
            double compositeScore) {
        CalibrationMilestoneMetrics milestone = new CalibrationMilestoneMetrics(
                foldNumber, gradientUpdates, compositeScore, financialSnapshot
        );
        calibrationHistory.add(milestone);
        return milestone;
    }

    public List<CalibrationMilestoneMetrics> getCalibrationHistory() {
        return Collections.unmodifiableList(calibrationHistory);
    }

    public static void printCalibrationStage1Header(int totalBars, int warmupBars, int numFolds,
                                                    int maxUpdates, int milestoneStep) {
        System.out.println("\n========================================================");
        System.out.println("  STAGE 1: WALK-FORWARD CALIBRATION (REAL INTRADAY DATA)  ");
        System.out.println("========================================================");
        System.out.printf("Master 1m Bars: %d | Warmup: %d | Folds: %d | Max Updates: %d | Milestone Step: %d%n",
                totalBars, warmupBars, numFolds, maxUpdates, milestoneStep);
        System.out.flush();
    }

    public static void printCalibrationFoldHeader(int foldNumber, int trainStart, int trainEnd,
                                                  int embargoBars, int valStart, int valEnd) {
        System.out.printf("%n--- [FOLD %d] Train [%d, %d) | Embargo %d bars | Val [%d, %d) ---%n",
                foldNumber, trainStart, trainEnd, embargoBars, valStart, valEnd);
        System.out.flush();
    }

    public static void printCalibrationHeartbeat(String phaseLabel, int currentUpdates, int targetUpdates,
                                                 int episode, double elapsedSec) {
        double rate = (elapsedSec > 0.0) ? (currentUpdates / elapsedSec) : 0.0;
        System.out.printf(Locale.US,
                "  [%s Progress] Updates: %6d / %d (%.1f upd/sec) | Ep: %d | Elapsed: %.1fs%n",
                phaseLabel, currentUpdates, targetUpdates, rate, episode, elapsedSec);
        System.out.flush();
    }

    public static void printCalibrationMilestoneRow(CalibrationMilestoneMetrics m) {
        TradingStatsTracker.PerformanceSnapshot snap = m.financialSnapshot();
        System.out.printf(Locale.US,
                "  [CALIB FOLD %d @ %6d updates] Val PnL: $%+8.2f | MaxDD: $%6.2f | Trades: %2d | PF: %s | Score: %+8.2f%n",
                m.foldNumber(),
                m.gradientUpdates(),
                snap.netDollars(),
                snap.maxDrawdownDollars(),
                snap.totalTrades(),
                TradingStatsTracker.formatProfitFactor(snap.profitFactor()),
                m.compositeScore());
        System.out.flush();
    }

    public static int selectAndPrintOptimalUpdateBudget(
            Map<Integer, List<CalibrationMilestoneMetrics>> resultsByUpdate,
            int fallbackUpdates) {
        int optimalUpdates = fallbackUpdates;
        double bestMeanScore = Double.NEGATIVE_INFINITY;

        System.out.println("\n========================================================");
        System.out.println("       STAGE 1 PEAK-AND-DECAY MILESTONE SUMMARY         ");
        System.out.println("========================================================");

        for (Map.Entry<Integer, List<CalibrationMilestoneMetrics>> entry : resultsByUpdate.entrySet()) {
            int updates = entry.getKey();
            List<CalibrationMilestoneMetrics> list = entry.getValue();
            double meanScore = list.stream().mapToDouble(CalibrationMilestoneMetrics::compositeScore).average().orElse(-1e6);
            double meanDollars = list.stream().mapToDouble(m -> m.financialSnapshot().netDollars()).average().orElse(0.0);
            double meanDd = list.stream().mapToDouble(m -> m.financialSnapshot().maxDrawdownDollars()).average().orElse(0.0);
            double meanTrades = list.stream().mapToDouble(m -> m.financialSnapshot().totalTrades()).average().orElse(0.0);

            System.out.printf(Locale.US,
                    "Updates: %6d | Mean Val PnL: $%+8.2f | Mean DD: $%6.2f | Mean Trades: %5.1f | Composite Score: %+8.2f%n",
                    updates, meanDollars, meanDd, meanTrades, meanScore);

            if (meanScore > bestMeanScore) {
                bestMeanScore = meanScore;
                optimalUpdates = updates;
            }
        }

        System.out.println("--------------------------------------------------------");
        System.out.printf(Locale.US,
                "[CALIBRATION SWEET SPOT] Optimal Stopping Budget S* = %d gradient updates (Mean Score: %+.2f)%n",
                optimalUpdates, bestMeanScore);
        System.out.println("========================================================\n");
        System.out.flush();
        return optimalUpdates;
    }

    public static void printCalibrationStage2Header(int targetUpdates, int startIdx, int endIdx) {
        System.out.println("========================================================");
        System.out.printf("  STAGE 2: FRESH FULL-DATASET REFIT TO S* = %d UPDATES  %n", targetUpdates);
        System.out.printf("  Full Window Range: [%d, %d)%n", startIdx, endIdx);
        System.out.println("========================================================");
        System.out.flush();
    }

    public static void printCalibrationStage2Complete(int episodes, int totalUpdates,
                                                      int startIdx, int endIdx, String outputPath) {
        System.out.println("========================================================");
        System.out.printf("[STAGE 2 COMPLETE] Halted strictly at S* = %d gradient updates (%d episodes) across [%d, %d).%n",
                totalUpdates, episodes, startIdx, endIdx);
        System.out.printf("Production Calibrated Weights Saved To: %s%n", outputPath);
        System.out.println("========================================================");
        System.out.flush();
    }

    // =========================================================================
    //   Best-Checkpoint Qualification & Episode Reporting
    //   Episode, Evaluation & Lifecycle Reporting
    // =========================================================================

    public void printEpisodeBanner(EpisodeMetrics metrics) {
        TradingStatsTracker.PerformanceSnapshot fin = metrics.financialSnapshot();
        String epsLabel = usesNoisyNets()
                ? "0.0000 (NoisyNets)"
                : String.format(Locale.US, "%.4f", metrics.endEpsilon());
        System.out.printf("Episode %2d Complete | Intercepted %d Windows | Realized Net PnL: %+.2f pts ($%+.2f) | Trades: %d | Sharpe: %.2f | ExplRate (Eps): %s%n",
                metrics.episodeNumber(),
                metrics.stepsExecuted(),
                fin.netPoints(),
                fin.netDollars(),
                fin.totalTrades(),
                fin.sharpeRatio(),
                epsLabel);
        System.out.flush();
    }

    /**
     * Prints a single read-only evaluation episode status line.
     */
    public void printEvaluationEpisodeLine(int totalEvalEpisodes, EpisodeMetrics metrics) {
        TradingStatsTracker.PerformanceSnapshot snap = metrics.financialSnapshot();
        System.out.printf("[EVAL EP %2d/%2d] Trades: %2d | Net PnL: $%+8.2f | PF: %s | Sharpe: %.2f | TargetHit: %s%n",
                metrics.episodeNumber(),
                totalEvalEpisodes,
                snap.totalTrades(),
                snap.netDollars(),
                TradingStatsTracker.formatProfitFactor(snap.profitFactor()),
                snap.sharpeRatio(),
                snap.profitTargetHit());
        System.out.flush();
    }

    /**
     * Prints and resets the rolling 10-episode summary block when episodeNumber is a multiple of 10.
     */
    public void printRollingSummaryIfDue(int episodeNumber) {
        if (episodeNumber % 10 != 0) {
            return;
        }
        String epsLabel = usesNoisyNets()
                ? "0.0000 (NoisyNets)"
                : String.format(Locale.US, "%.4f", effectiveEpsilon());
        System.out.println("--------------------------------------------------------");
        System.out.printf("[ROLLING 10-EP SUMMARY | Episodes %d-%d] Wins: %d/10 (%.0f%%) | Avg Net PnL: $%+.2f | Eps: %s%n",
                episodeNumber - 9,
                episodeNumber,
                rollingWins,
                (rollingWins / 10.0) * 100.0,
                rollingPnLDollars / 10.0,
                epsLabel);
        System.out.println("--------------------------------------------------------");
        System.out.flush();
        rollingWins = 0;
        rollingPnLDollars = 0.0;
    }

    /**
     * Builds an immutable summary of all recorded read-only evaluation episodes.
     */
    public EvaluationSummary buildEvaluationSummary(NetworkArchitecture arch, String evalLedgerPath) {
        int episodes = episodeHistory.size();
        double avgNetDollars = (episodes > 0) ? (evalCumulativeNetDollars / episodes) : 0.0;
        double avgProfitFactor = (evalPfWeightTrades > 0) ? (evalWeightedProfitFactorSum / evalPfWeightTrades) : 0.0;
        double bestEp = (episodes > 0) ? evalBestEpisodeDollars : 0.0;
        double worstEp = (episodes > 0) ? evalWorstEpisodeDollars : 0.0;

        return new EvaluationSummary(
                weightsFilePath,
                arch,
                episodes,
                evalTotalTrades,
                evalPositiveEpisodes,
                evalTargetHits,
                evalCumulativeNetDollars,
                avgNetDollars,
                bestEp,
                worstEp,
                avgProfitFactor,
                evalLedgerPath
        );
    }

    /**
     * Prints the aggregated multi-window read-only checkpoint evaluation report.
     */
    public void printEvaluationReport(NetworkArchitecture arch, String evalLedgerPath) {
        EvaluationSummary summary = buildEvaluationSummary(arch, evalLedgerPath);
        int episodes = summary.episodesEvaluated();
        double avgTrades = (episodes > 0) ? ((double) summary.totalTradesExecuted() / episodes) : 0.0;
        double posPct = (episodes > 0) ? ((summary.positiveEpisodes() * 100.0) / episodes) : 0.0;
        double hitPct = (episodes > 0) ? ((summary.profitTargetHits() * 100.0) / episodes) : 0.0;

        System.out.println("========================================================");
        System.out.println("        CHECKPOINT EVALUATION SUMMARY (READ-ONLY)       ");
        System.out.println("========================================================");
        System.out.printf("- Checkpoint Evaluated   : %s (%s)%n", summary.checkpointPath(), summary.architecture());
        System.out.printf("- Evaluation Windows     : %d episodes%n", episodes);
        System.out.printf("- Total Trades Executed  : %d (Avg %.1f / ep)%n", summary.totalTradesExecuted(), avgTrades);
        System.out.printf("- Positive PnL Episodes  : %d / %d (%.1f%%)%n", summary.positiveEpisodes(), episodes, posPct);
        System.out.printf("- Profit Target Hits     : %d / %d (%.1f%%)%n", summary.profitTargetHits(), episodes, hitPct);
        System.out.printf("- Cumulative Net PnL     : $%+.2f%n", summary.cumulativeNetDollars());
        System.out.printf("- Average Episode PnL    : $%+.2f%n", summary.averageEpisodeDollars());
        System.out.printf("- Best / Worst Episode   : $%+.2f / $%+.2f%n", summary.bestEpisodeDollars(), summary.worstEpisodeDollars());
        System.out.printf("- Trade-Weighted Avg PF  : %.2f%n", summary.tradeWeightedProfitFactor());
        System.out.printf("- Evaluation Ledger      : %s%n", summary.evalLedgerPath());
        System.out.println("========================================================");
    }

    /**
     * Constructs and outputs the complete backtest / live-session lifecycle verification report.
     */
    public void printLifecycleReport() {
        double latestEpsilon = effectiveEpsilon();
        String candleLabel = (lastCandleTimestamp != null && !lastCandleTimestamp.isBlank())
                ? lastCandleTimestamp
                : "N/A";

        File file = new File(weightsFilePath);
        double fileSizeKB = file.exists() ? (double) file.length() / 1024.0 : 0.0;

        double percentDecay = (initialEpsilon > 0.0001)
                ? ((initialEpsilon - latestEpsilon) / initialEpsilon) * 100.0
                : 0.0;

        int totalEpisodes = targetWins + drawdownBusts + windowTimeouts;
        double targetWinRatio = (totalEpisodes > 0) ? ((double) targetWins / totalEpisodes) * 100.0 : 0.0;
        double survivalRatio = (totalEpisodes > 0) ? ((double) (targetWins + windowTimeouts) / totalEpisodes) * 100.0 : 0.0;

        EpisodeMetrics firstEp = episodeHistory.isEmpty() ? null : episodeHistory.getFirst();
        EpisodeMetrics lastEp = episodeHistory.isEmpty() ? null : episodeHistory.getLast();

        System.out.println("========================================================");
        System.out.println("            DDQN LIFECYCLE VERIFICATION REPORT          ");
        System.out.println("========================================================");
        System.out.printf("• Data Candle Timestamp  : %s%n", candleLabel);
        System.out.printf("• Checkpoint Target Path : %s%n", weightsFilePath);
        System.out.printf("• Checkpoint Status      : %s%n", file.exists() ? "ACTIVE (Verified on disk)" : "MISSING");
        System.out.printf("• Serialized File Size   : %.2f KB%n", fileSizeKB);
        if (bestWeightsFilePath != null && !bestWeightsFilePath.isBlank()) {
            File bestFile = new File(bestWeightsFilePath);
            System.out.printf("• Best Checkpoint Path   : %s (%s)%n",
                    bestWeightsFilePath, bestFile.exists() ? String.format("%.2f KB", bestFile.length() / 1024.0) : "NOT SAVED");
        }
        if (!topCheckpoints.isEmpty()) {
            System.out.println("--------------------------------------------------------");
            System.out.println("            Top-3 Checkpoints (Sharpe x ProfitFactor)   ");
            System.out.println("--------------------------------------------------------");
            for (int i = 0; i < topCheckpoints.size(); i++) {
                RankedCheckpoint rc = topCheckpoints.get(i);
                System.out.printf(Locale.US,
                        "• Rank #%d: Episode %2d | Score: %6.2f | Net PnL: $%+8.2f | Sharpe: %5.2f | PF: %s | Trades: %d%n",
                        i + 1, rc.episodeNumber(), rc.qualityScore(), rc.netDollars(),
                        rc.sharpeRatio(), TradingStatsTracker.formatProfitFactor(rc.profitFactor()), rc.totalTrades());
            }
        }
        System.out.println("--------------------------------------------------------");
        System.out.println("            Session Episode Outcome Breakdown           ");
        System.out.println("--------------------------------------------------------");
        System.out.printf("• Total Episodes Executed: %d%n", totalEpisodes);
        System.out.printf("• Target Milestone Wins  : %d (+Profit Target reached)%n", targetWins);
        System.out.printf("• Drawdown Busts         : %d (-Max Drawdown breached)%n", drawdownBusts);
        System.out.printf("• Window Timeouts        : %d (%d profitable / %d flat-or-neg, no bust)%n",
                windowTimeouts, positiveTimeouts, nonPositiveTimeouts);
        System.out.printf("• Target Win Rate        : %.2f%% | Non-Bust Survival Rate: %.2f%%%n",
                targetWinRatio, survivalRatio);
        System.out.println("--------------------------------------------------------");
        System.out.println("            Exploration Policy & Epsilon Dynamics       ");
        System.out.println("--------------------------------------------------------");
        System.out.printf("• Execution Run Mode     : %s%n", epsilonPolicy.runMode());
        System.out.printf("• Boot Policy State      : %s%n", initialPolicyState);
        System.out.printf("• Final Policy State     : %s%n", describeEffectivePolicyState());
        if (usesNoisyNets()) {
            System.out.printf("• Effective Epsilon      : 0.0000 (NoisyNets Active - raw epsilonPolicy: %.4f)%n",
                    epsilonPolicy.current());
        } else {
            System.out.printf("• Initial Session Epsilon: %.4f%n", initialEpsilon);
            System.out.printf("• Final Session Epsilon  : %.4f (Lower = More trust in NN models)%n", latestEpsilon);
            System.out.printf("• Cumulative Exploration : %s%.2f%%%n", (percentDecay > 0.0) ? "-" : "", percentDecay);
        }
        System.out.println("--------------------------------------------------------");
        System.out.println("            Optimization Curve Trajectory               ");
        System.out.println("--------------------------------------------------------");
        if (firstEp != null && lastEp != null) {
            System.out.printf("• Episode 1 Data Windows : %d steps%n", firstEp.stepsExecuted());
            System.out.printf("• Episode 1 Net Return   : %+.2f points ($%+.2f)%n",
                    firstEp.financialSnapshot().netPoints(), firstEp.financialSnapshot().netDollars());
            System.out.printf("• Final Ep  Data Windows : %d steps (Higher = Learning to stay alive)%n", lastEp.stepsExecuted());
            System.out.printf("• Final Ep  Net Return   : %+.2f points ($%+.2f)%n",
                    lastEp.financialSnapshot().netPoints(), lastEp.financialSnapshot().netDollars());
        } else {
            System.out.println("• No completed episodes recorded in this session.");
        }
        System.out.println("========================================================");
    }
}
