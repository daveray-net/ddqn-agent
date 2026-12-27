package net.daveray.ddqn.stats;

import java.io.File;
import java.io.FileWriter;
import java.io.IOException;
import java.io.PrintWriter;
import java.time.Duration;
import java.time.Instant;
import java.util.Arrays;
import java.util.Locale;

import net.daveray.ddqn.util.TimeUtil;

/**
 * Pure financial and trade execution accounting tracker.
 * Enforces round-trip slippage, scratch-trade reconciliation, prop-firm drawdown/target limits,
 * and writes a detailed New York time-stamped trade ledger file with fill-adjusted prices.
 * Starts the account with an initial capital buffer equal to maxDrawdownDollars ($1,000),
 * lets profitable trades grow the buffer, liquidates at $0.00, and wins at startingBalance + profitTarget.
 * Tracks the latest processed market candle timestamp so Strategy Performance Reports
 * always display the exact data boundary they represent.
 */
public class TradingStatsTracker {

    private static final String LEDGER_HEADER =
            "Id\tSize\tEntry Time\tExit Time\tDuration\tEntry Price\tExitPrice\tPnL\tCommisions\tFees\tDirection\tContract";

    // =========================================================================
    //   Data Records
    // =========================================================================

    public enum TradeSide {
        LONG(1.0, "Long"),
        SHORT(-1.0, "Short");

        public final double sign;
        public final String label;

        TradeSide(double sign, String label) {
            this.sign = sign;
            this.label = label;
        }
    }

    public enum ExitReason {
        SIGNAL_FLIP,
        STOP_LOSS,
        TAKE_PROFIT,
        EOD_FLATTEN,
        EPISODE_END_FLATTEN
    }

    /**
     * Immutable record representing a completed round-trip trade.
     */
    public record TradeRecord(
            TradeSide side,
            int size,
            String contract,
            String entryTimestamp,
            String exitTimestamp,
            double entryPrice,
            double exitPrice,
            ExitReason exitReason
    ) {
        // Backward-compatible 4-argument constructor
        public TradeRecord(TradeSide side, double entryPrice, double exitPrice, ExitReason exitReason) {
            this(side, 1, "NQ=F", "", "", entryPrice, exitPrice, exitReason);
        }

        public double grossPoints() {
            return (exitPrice - entryPrice) * side.sign;
        }
    }

    /**
     * Immutable configuration record for prop-firm / account evaluation boundaries and costs.
     */
    public record AccountRules(
            double slippagePointsPerSide,
            double contractMultiplier,
            double profitTargetDollars,
            double maxDrawdownDollars,
            double commissionPerContractRoundTrip,
            double feePerContractRoundTrip
    ) {
        public AccountRules(double slippagePointsPerSide, double contractMultiplier,
                            double profitTargetDollars, double maxDrawdownDollars) {
            this(slippagePointsPerSide, contractMultiplier, profitTargetDollars, maxDrawdownDollars, 0.0, 0.0);
        }

        public static AccountRules unlimited() {
            return new AccountRules(0.0, 1.0, Double.MAX_VALUE, Double.MAX_VALUE, 0.0, 0.0);
        }

        public double roundTripSlippagePoints() {
            return slippagePointsPerSide * 2.0;
        }
    }

    /**
     * Immutable snapshot of current performance metrics for reporting or telemetry.
     */
    public record PerformanceSnapshot(
            int totalTrades,
            int wins,
            int losses,
            int scratches,
            double netPoints,
            double netDollars,
            double accountBalanceDollars,
            double maxDrawdownPoints,
            double maxDrawdownDollars,
            double winRatePercent,
            double profitFactor,
            double sharpeRatio,
            boolean profitTargetHit,
            boolean drawdownBreached
    ) {}

    // =========================================================================
    //   Internal State
    // =========================================================================

    private static final double EPSILON_ZERO = 1e-9;

    private final int maxTrades;
    private final double[] pnlHistory;
    private final AccountRules rules;
    private final String ledgerFilePath;
    private final double startingBalanceDollars;

    private int currentEpisode = 1;
    private int tradeCount = 0;
    private int winningTrades = 0;
    private int losingTrades = 0;
    private int scratchTrades = 0;

    private double cumulativePoints = 0.0;
    private double peakPoints = 0.0;
    private double maxDrawdownPoints = 0.0;

    private double cumulativeDollars = 0.0;
    private double accountBalanceDollars;
    private double peakBalanceDollars;
    private double maxDrawdownDollars = 0.0;

    private double totalGrossProfitPoints = 0.0;
    private double totalGrossLossPoints = 0.0;

    private boolean profitTargetHit = false;
    private boolean drawdownBreached = false;

    private String lastCandleTimestamp = "";

    public TradingStatsTracker(int maxTrades, AccountRules rules) {
        this(maxTrades, rules, null);
    }

    public TradingStatsTracker(int maxTrades, AccountRules rules, String ledgerFilePath) {
        this.maxTrades = maxTrades;
        this.pnlHistory = new double[maxTrades];
        this.rules = rules;
        this.ledgerFilePath = ledgerFilePath;
        this.startingBalanceDollars = rules.maxDrawdownDollars();
        this.accountBalanceDollars = this.startingBalanceDollars;
        this.peakBalanceDollars = this.startingBalanceDollars;
        initializeLedgerFile();
    }

    public void setEpisode(int episodeNumber) {
        this.currentEpisode = episodeNumber;
    }

    public String getLedgerFilePath() {
        return ledgerFilePath;
    }

    public void updateLastCandleTimestamp(String timestamp) {
        if (timestamp != null && !timestamp.isBlank()) {
            this.lastCandleTimestamp = timestamp;
        }
    }

    public String getLastCandleTimestamp() {
        return this.lastCandleTimestamp;
    }

    // =========================================================================
    //   Isolated Tracking & Ledger Logging Operations
    // =========================================================================

    /**
     * Primary entry point for recording a completed trade.
     * Deducts round-trip slippage + commissions/fees, writes fill-adjusted prices to ledger file,
     * updates the capital buffer balance, and evaluates win/liquidation limits.
     *
     * @return true if an evaluation boundary (Profit Target or $0.00 Account Depletion) was reached.
     */
    public boolean recordTrade(TradeRecord trade) {
        if (trade.exitTimestamp() != null && !trade.exitTimestamp().isBlank()) {
            this.lastCandleTimestamp = trade.exitTimestamp();
        }

        double netPoints = calculateNetPoints(trade);
        double totalCommissions = -Math.abs(rules.commissionPerContractRoundTrip() * trade.size());
        double totalFees = -Math.abs(rules.feePerContractRoundTrip() * trade.size());
        double netDollars = (netPoints * rules.contractMultiplier() * trade.size()) + totalCommissions + totalFees;

        recordHistory(netPoints);
        classifyOutcome(netPoints);
        updatePointDrawdown(netPoints);
        updateBalanceAndDrawdown(netDollars);

        String tradeId = "E" + currentEpisode + "T" + tradeCount;
        appendTradeToLedger(tradeId, trade, netDollars, totalCommissions, totalFees);

        return evaluateAccountLimits();
    }

    private double calculateNetPoints(TradeRecord trade) {
        return trade.grossPoints() - rules.roundTripSlippagePoints();
    }

    private void recordHistory(double netPoints) {
        if (tradeCount < maxTrades) {
            pnlHistory[tradeCount] = netPoints;
        }
        tradeCount++;
    }

    private void classifyOutcome(double netPoints) {
        if (netPoints > EPSILON_ZERO) {
            winningTrades++;
            totalGrossProfitPoints += netPoints;
        } else if (netPoints < -EPSILON_ZERO) {
            losingTrades++;
            totalGrossLossPoints += Math.abs(netPoints);
        } else {
            scratchTrades++;
        }
    }

    private void updatePointDrawdown(double netPoints) {
        cumulativePoints += netPoints;
        if (cumulativePoints > peakPoints) {
            peakPoints = cumulativePoints;
        }
        double currentDd = peakPoints - cumulativePoints;
        if (currentDd > maxDrawdownPoints) {
            maxDrawdownPoints = currentDd;
        }
    }

    private void updateBalanceAndDrawdown(double netDollars) {
        cumulativeDollars += netDollars;
        accountBalanceDollars += netDollars;

        if (accountBalanceDollars > peakBalanceDollars) {
            peakBalanceDollars = accountBalanceDollars;
        }
        double currentDdDollars = peakBalanceDollars - accountBalanceDollars;
        if (currentDdDollars > maxDrawdownDollars) {
            maxDrawdownDollars = currentDdDollars;
        }
    }

    private boolean evaluateAccountLimits() {
        double targetBalance = startingBalanceDollars + rules.profitTargetDollars();

        if (accountBalanceDollars >= targetBalance) {
            profitTargetHit = true;
            System.out.printf("[GAME WON] Profit Target Reached! Balance: $%.2f (Net PnL: $%+.2f >= $%.2f)%n",
                    accountBalanceDollars, cumulativeDollars, rules.profitTargetDollars());
            return true;
        }

        if (accountBalanceDollars <= 0.0) {
            drawdownBreached = true;
            System.out.printf("[GAME OVER] Account Balance Depleted! Balance: $%.2f (Net PnL: $%.2f)%n",
                    accountBalanceDollars, cumulativeDollars);
            return true;
        }

        return false;
    }

    // =========================================================================
    //   New York Time Formatting & File Persistence (via TimeUtil) (Fill-Adjusted Prices)
    // =========================================================================

    private void initializeLedgerFile() {
        if (ledgerFilePath == null || ledgerFilePath.isBlank()) return;

        File file = new File(ledgerFilePath);
        if (file.getParentFile() != null) {
            file.getParentFile().mkdirs();
        }
        try (PrintWriter writer = new PrintWriter(new FileWriter(file, false))) {
            writer.println(LEDGER_HEADER);
        } catch (IOException e) {
            System.err.println("[WARNING] Could not initialize trade ledger file: " + e.getMessage());
        }
    }

    private void appendTradeToLedger(String tradeId, TradeRecord trade, double netDollars,
                                     double commissions, double fees) {
        if (ledgerFilePath == null || ledgerFilePath.isBlank()) return;

        Instant entryInstant = TimeUtil.parseInstantOrNow(trade.entryTimestamp());
        Instant exitInstant = TimeUtil.parseInstantOrNow(trade.exitTimestamp());

        String entryNy = TimeUtil.formatNyTimestamp(entryInstant, trade.entryTimestamp());
        String exitNy = TimeUtil.formatNyTimestamp(exitInstant, trade.exitTimestamp());
        String durationStr = formatDuration(entryInstant, exitInstant);

        double slip = rules.slippagePointsPerSide();
        double filledEntryPrice = trade.entryPrice() + (slip * trade.side().sign);
        double filledExitPrice = trade.exitPrice() - (slip * trade.side().sign);

        try (PrintWriter writer = new PrintWriter(new FileWriter(ledgerFilePath, true))) {
            writer.printf(Locale.US, "%s\t%d\t%s\t%s\t%s\t%.2f\t%.2f\t%.2f\t%.2f\t%.2f\t%s\t%s%n",
                    tradeId,
                    trade.size(),
                    entryNy,
                    exitNy,
                    durationStr,
                    filledEntryPrice,
                    filledExitPrice,
                    netDollars,
                    commissions,
                    fees,
                    trade.side().label,
                    trade.contract());
        } catch (IOException e) {
            System.err.println("[WARNING] Failed to write trade row to ledger: " + e.getMessage());
        }
    }

    private String formatDuration(Instant start, Instant end) {
        if (start == null || end == null) return "00:00:00";
        long totalSeconds = Math.max(0L, Duration.between(start, end).getSeconds());
        long hours = totalSeconds / 3600;
        long minutes = (totalSeconds % 3600) / 60;
        long seconds = totalSeconds % 60;
        return String.format(Locale.US, "%02d:%02d:%02d", hours, minutes, seconds);
    }

    // =========================================================================
    //   Calculations & Snapshots
    // =========================================================================

    public PerformanceSnapshot snapshot() {
        return new PerformanceSnapshot(
                tradeCount,
                winningTrades,
                losingTrades,
                scratchTrades,
                cumulativePoints,
                cumulativeDollars,
                accountBalanceDollars,
                maxDrawdownPoints,
                maxDrawdownDollars,
                getWinRate(),
                getProfitFactor(),
                getSharpeRatio(),
                profitTargetHit,
                drawdownBreached
        );
    }

    public double getSharpeRatio() {
        if (tradeCount < 2) return 0.0;

        int limit = Math.min(tradeCount, maxTrades);
        double mean = cumulativePoints / limit;
        double sumSquaredDiffs = 0.0;

        for (int i = 0; i < limit; i++) {
            double diff = pnlHistory[i] - mean;
            sumSquaredDiffs += diff * diff;
        }

        double variance = sumSquaredDiffs / (limit - 1);
        if (variance == 0.0) return 0.0;

        return (mean / Math.sqrt(variance)) * Math.sqrt(252);
    }

    public double getWinRate() {
        return (tradeCount == 0) ? 0.0 : ((double) winningTrades / tradeCount) * 100.0;
    }

    public double getProfitFactor() {
        if (totalGrossLossPoints == 0.0) {
            return totalGrossProfitPoints > 0.0 ? Double.MAX_VALUE : 0.0;
        }
        return totalGrossProfitPoints / totalGrossLossPoints;
    }

    /**
     * Formats Profit Factor cleanly for console reporting (e.g., "INF (0 losses)" when no losses occurred).
     *  format Profit Factor as "INF" (or "N/A (0 losses)")
     *  whenever totalGrossLossPoints == 0.0 
     *  (or snap.profitFactor() >= Double.MAX_VALUE):
     */
    public static String formatProfitFactor(double profitFactor) {
        if (profitFactor >= Double.MAX_VALUE / 2.0 || Double.isInfinite(profitFactor)) {
            return "INF (0 losses)";
        }
        if (Double.isNaN(profitFactor)) {
            return "0.00";
        }
        return String.format(Locale.US, "%.2f", profitFactor);
    }
    public String profitFactor(PerformanceSnapshot snap) {
        return formatProfitFactor(snap.profitFactor());
    }

    public void printSummary() {
        PerformanceSnapshot snap = snapshot();
        String candleLabel = (lastCandleTimestamp != null && !lastCandleTimestamp.isBlank())
                ? lastCandleTimestamp
                : "N/A";

        System.out.println("\n========================================================");
        System.out.println("               STRATEGY PERFORMANCE REPORT              ");
        System.out.println("========================================================");
        System.out.printf("Data Candle Timestamp : %s%n", candleLabel);
        System.out.printf("Total Trades Executed : %d%n", snap.totalTrades());
        System.out.printf("Net Cumulative PnL    : %+.2f points ($%+.2f)%n", snap.netPoints(), snap.netDollars());
        System.out.printf("Account Balance       : $%.2f (Start: $%.2f)%n", snap.accountBalanceDollars(), startingBalanceDollars);
        System.out.printf("Trade Breakdown       : %d wins / %d losses / %d scratch%n",
                snap.wins(), snap.losses(), snap.scratches());
        System.out.printf("Win Rate              : %.2f%%%n", snap.winRatePercent());
        System.out.printf("Profit Factor         : %s%n", profitFactor(snap));
        System.out.printf("Maximum Drawdown      : %.2f points ($%.2f)%n", snap.maxDrawdownPoints(), snap.maxDrawdownDollars());
        System.out.printf("Estimated Sharpe Ratio: %.2f%n", snap.sharpeRatio());
        System.out.println("========================================================\n");
    }

    public void reset() {
        tradeCount = 0;
        winningTrades = 0;
        losingTrades = 0;
        scratchTrades = 0;
        cumulativePoints = 0.0;
        peakPoints = 0.0;
        maxDrawdownPoints = 0.0;
        cumulativeDollars = 0.0;
        accountBalanceDollars = startingBalanceDollars;
        peakBalanceDollars = startingBalanceDollars;
        maxDrawdownDollars = 0.0;
        totalGrossProfitPoints = 0.0;
        totalGrossLossPoints = 0.0;
        profitTargetHit = false;
        drawdownBreached = false;
        lastCandleTimestamp = "";
        Arrays.fill(pnlHistory, 0.0);
    }
}
