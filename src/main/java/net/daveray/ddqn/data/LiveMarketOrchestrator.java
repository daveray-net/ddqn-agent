package net.daveray.ddqn.data;

import java.time.Instant;
import java.time.LocalTime;
import java.time.OffsetDateTime;
import java.time.ZoneId;
import java.util.ArrayList;
import java.util.List;

import net.daveray.ddqn.env.RiskManagedMultiTimeframeMarketEnv;
import net.daveray.ddqn.stats.TradingStatsTracker;
import net.daveray.ddqn.stats.TradingStatsTracker.ExitReason;
import net.daveray.ddqn.stats.TradingStatsTracker.TradeRecord;
import net.daveray.ddqn.stats.TradingStatsTracker.TradeSide;

/**
 * 
 * 
 * Part 1: The Live Real-Time Environment Orchestrator (LiveMarketOrchestrator.java) 
 * This component acts as your live state machine. It sits between your REST
 * client feed and the agent, tracking the current open position and monitoring
 * every incoming 1-minute bar for intraday Stop-Loss and Take-Profit breaks.
 * Tracks open positions with entry/exit timestamps, checks intraday SL/TP brackets,
 * and delegates trade accounting & ledger logging directly to TradingStatsTracker.
 *  enforces 16:10 ET EOD flattening,and
 * 15:45 / 15:50 ET MOC EOD flatten guardrails, enforcing 1-macro-bar minimum holds,
 * and applies anti-cascade consecutive stop-loss cooldowns synchronized with the
 * 19-feature observation vector in RiskManagedMultiTimeframeMarketEnv.
 **/
public class LiveMarketOrchestrator {

    public static final int ACTION_HOLD = 0;
    public static final int ACTION_BUY  = 1;
    public static final int ACTION_SELL = 2;

    public static final int POSITION_FLAT  = 0;
    public static final int POSITION_LONG  = 1;
    public static final int POSITION_SHORT = -1;

    private static final ZoneId NY_ZONE = ZoneId.of("America/New_York");
    private static final LocalTime EOD_ENTRY_CUTOFF = LocalTime.of(15, 45); // Block fresh entries 5m before MOC
    private static final LocalTime EOD_FLATTEN_TIME = LocalTime.of(15, 50); // Flatten prior to 15:50 ET MOC release
    private static final LocalTime GLOBEX_REOPEN    = LocalTime.of(18, 0);  // Resume at 18:00 ET Globex open

    private static final int CONSECUTIVE_LOSS_LIMIT = 2;
    private static final int CASCADE_COOLDOWN_MACRO_BARS = 6; // 6 x 5m bars = 30 minutes

    private final String contractSymbol;
    private final int lookbackMacroBars;
    private final int minutesPerMacroBar; // Tunable macro window: 5, 10, 15, 30
    private final int stateDim;
    private final int contracts;

    // Store structural history for feature engineering
    private final List<RiskManagedMultiTimeframeMarketEnv.Bar1M> historical1mBars = new ArrayList<>();

    private int currentPosition = POSITION_FLAT;
    private double entryPrice = 0.0;
    private String entryTimestamp = "";
    private String entryMacroBarTimestamp = "";
    private String lastStopLossBarTimestamp = "";
    private String latestBarTimestamp = "";

    // Anti-cascade consecutive stop-loss cooldown state
    private int consecutiveLossSide = POSITION_FLAT;
    private int consecutiveLossCount = 0;
    private int cooldownMacroBarsRemaining = 0;

    // Risk Management & Prop-Firm Parameters
    private final double slippage;
    private final double stopLossPoints;
    private final double takeProfitPoints;
    private final double contractMult;
    private final double profitTarget;
    private final double maxDrawdown;
    private TradingStatsTracker statsTracker;

    // Fully configurable constructor receiving runtime arguments
    public LiveMarketOrchestrator(int lookbackMacroBars, int minutesPerMacroBar,
                                  double slippage, double stopLossPoints, double takeProfitPoints,
                                  double contractMult, double profitTarget, double maxDrawdown) {
        this("NQ=F", lookbackMacroBars, minutesPerMacroBar, slippage, stopLossPoints, takeProfitPoints,
                contractMult, profitTarget, maxDrawdown, 1);
    }

    public LiveMarketOrchestrator(String contractSymbol, int lookbackMacroBars, int minutesPerMacroBar,
                                  double slippage, double stopLossPoints, double takeProfitPoints,
                                  double contractMult, double profitTarget, double maxDrawdown) {
        this(contractSymbol, lookbackMacroBars, minutesPerMacroBar, slippage, stopLossPoints, takeProfitPoints,
                contractMult, profitTarget, maxDrawdown, 1);
    }

    public LiveMarketOrchestrator(String contractSymbol, int lookbackMacroBars, int minutesPerMacroBar,
                                  double slippage, double stopLossPoints, double takeProfitPoints,
                                  double contractMult, double profitTarget, double maxDrawdown,
                                  int contracts) {
        this.contractSymbol = (contractSymbol != null && !contractSymbol.isBlank()) ? contractSymbol : "NQ=F";
        this.lookbackMacroBars = lookbackMacroBars;
        this.minutesPerMacroBar = minutesPerMacroBar;
        // 16 OHLC features (4 x 4) + currentPosition + activeCooldownSide + normalizedCooldownRem = 19
        this.stateDim = (lookbackMacroBars * 4) + 3;
        this.slippage = slippage;
        this.stopLossPoints = stopLossPoints;
        this.takeProfitPoints = takeProfitPoints;
        this.contractMult = contractMult;
        this.profitTarget = profitTarget;
        this.maxDrawdown = maxDrawdown;
        this.contracts = Math.max(1, contracts);
    }

    public int getStateDim() { return this.stateDim; }
    public int getCurrentPosition() { return this.currentPosition; }
    public int getContracts() { return this.contracts; }
    public int getRequiredWarmupBars() { return this.lookbackMacroBars * this.minutesPerMacroBar; }
    public int getCachedBarCount() { return this.historical1mBars.size(); }

    public boolean hasMinimumWarmup() {
        return historical1mBars.size() >= getRequiredWarmupBars();
    }

    public void setStatsTracker(TradingStatsTracker statsTracker) {
        this.statsTracker = statsTracker;
    }

    private LocalTime getNyLocalTime(String rawTimestamp) {
        if (rawTimestamp == null || rawTimestamp.isBlank()) return null;
        try {
            Instant instant = Instant.parse(rawTimestamp);
            return instant.atZone(NY_ZONE).toLocalTime();
        } catch (Exception e) {
            try {
                return OffsetDateTime.parse(rawTimestamp).atZoneSameInstant(NY_ZONE).toLocalTime();
            } catch (Exception ex) {
                return null;
            }
        }
    }

    private boolean isInClosingBlackout(LocalTime nyTime) {
        if (nyTime == null) return false;
        return !nyTime.isBefore(EOD_ENTRY_CUTOFF) && nyTime.isBefore(GLOBEX_REOPEN);
    }

    private boolean isAtOrPastEodFlatten(LocalTime nyTime) {
        if (nyTime == null) return false;
        return !nyTime.isBefore(EOD_FLATTEN_TIME) && nyTime.isBefore(GLOBEX_REOPEN);
    }

    /**
     * Ingests a brand new 1-minute bar, evaluates 15:50 ET MOC EOD auto-flatten,
     * and checks intraday bracket risk.
     *
     * @return true if an intraday risk liquidation or EOD flatten occurred.
     */
    public boolean processIncomingMinuteBar(RiskManagedMultiTimeframeMarketEnv.Bar1M newBar) {
        if (newBar == null) {
            return false;
        }
        this.latestBarTimestamp = newBar.timestamp;
        historical1mBars.add(newBar);
        // Keep buffer size lean to prevent memory leaks
        if (historical1mBars.size() > 500) {
            historical1mBars.remove(0);
        }

        LocalTime nyTime = getNyLocalTime(newBar.timestamp);

        if (currentPosition == POSITION_LONG) {
            if (isAtOrPastEodFlatten(nyTime)) {
                double exitPrice = newBar.close;
                System.out.printf("[EOD FLATTEN] 15:50 ET MOC rule liquidating Long (%d) at %.2f%n", contracts, exitPrice);
                recordClose(TradeSide.LONG, exitPrice, newBar.timestamp, ExitReason.EOD_FLATTEN);
                return true;
            } else if (newBar.low <= entryPrice - stopLossPoints) {
                double exitPrice = entryPrice - stopLossPoints;
                System.out.printf("[RISK] Intraday Stop Loss Hit! Liquidating Long (%d) at %.2f%n", contracts, exitPrice);
                this.lastStopLossBarTimestamp = newBar.timestamp;
                recordClose(TradeSide.LONG, exitPrice, newBar.timestamp, ExitReason.STOP_LOSS);
                return true;
            } else if (newBar.high >= entryPrice + takeProfitPoints) {
                double exitPrice = entryPrice + takeProfitPoints;
                System.out.printf("[RISK] Intraday Take Profit Hit! Liquidating Long (%d) at %.2f%n", contracts, exitPrice);
                recordClose(TradeSide.LONG, exitPrice, newBar.timestamp, ExitReason.TAKE_PROFIT);
                return true;
            }
        } else if (currentPosition == POSITION_SHORT) {
            if (isAtOrPastEodFlatten(nyTime)) {
                double exitPrice = newBar.close;
                System.out.printf("[EOD FLATTEN] 15:50 ET MOC rule liquidating Short (%d) at %.2f%n", contracts, exitPrice);
                recordClose(TradeSide.SHORT, exitPrice, newBar.timestamp, ExitReason.EOD_FLATTEN);
                return true;
            } else if (newBar.high >= entryPrice + stopLossPoints) {
                double exitPrice = entryPrice + stopLossPoints;
                System.out.printf("[RISK] Intraday Stop Loss Hit! Liquidating Short (%d) at %.2f%n", contracts, exitPrice);
                this.lastStopLossBarTimestamp = newBar.timestamp;
                recordClose(TradeSide.SHORT, exitPrice, newBar.timestamp, ExitReason.STOP_LOSS);
                return true;
            } else if (newBar.low <= entryPrice - takeProfitPoints) {
                double exitPrice = entryPrice - takeProfitPoints;
                System.out.printf("[RISK] Intraday Take Profit Hit! Liquidating Short (%d) at %.2f%n", contracts, exitPrice);
                recordClose(TradeSide.SHORT, exitPrice, newBar.timestamp, ExitReason.TAKE_PROFIT);
                return true;
            }
        }
        return false;
    }

    /**
     * Advances the anti-cascade cooldown timer by one completed macro boundary
     * BEFORE generating the live observation vector so getLiveObservation() reflects
     * the exact post-decrement cooldown state seen by RiskManagedMultiTimeframeMarketEnv.step5M().
     */
    public void onMacroBoundaryTick() {
        if (cooldownMacroBarsRemaining > 0) {
            cooldownMacroBarsRemaining--;
            if (cooldownMacroBarsRemaining == 0) {
                consecutiveLossSide = POSITION_FLAT;
                consecutiveLossCount = 0;
            }
        }
    }

    /**
     * Executes order decisions on macro boundaries (5m, 10m, etc.) and updates internal state.
     * Note: Call onMacroBoundaryTick() immediately prior to getLiveObservation() so cooldown
     * decrements once per macro bar before inference.
     * Note: Call onMacroBoundaryTick() immediately prior to getLiveObservation() so cooldown
     * decrements once per macro bar before inference.
     *
     * @return true if an actual broker order should be routed (state changed).
     */
    public boolean executeLiveAction(int action, double executionPrice) {
        LocalTime nyTime = getNyLocalTime(latestBarTimestamp);
        boolean blockNewEntries = isInClosingBlackout(nyTime);
        boolean sameBarAsStopLoss = !lastStopLossBarTimestamp.isEmpty()
                && lastStopLossBarTimestamp.equals(latestBarTimestamp);
        boolean sameBarAsEntry = !entryMacroBarTimestamp.isEmpty()
                && entryMacroBarTimestamp.equals(latestBarTimestamp);

        if (action == ACTION_BUY) {
            if (currentPosition == POSITION_FLAT && !blockNewEntries && !sameBarAsStopLoss) {
                if (cooldownMacroBarsRemaining > 0 && consecutiveLossSide == POSITION_LONG) {
                    System.out.printf("[COOLDOWN BLOCK] Blocked LONG entry at %.2f (%d macro bars remaining)%n",
                            executionPrice, cooldownMacroBarsRemaining);
                    return false;
                }
                currentPosition = POSITION_LONG;
                entryPrice = executionPrice;
                entryTimestamp = latestBarTimestamp;
                entryMacroBarTimestamp = latestBarTimestamp;
                System.out.printf("[EXECUTION] Opened Live LONG Position (%d contracts) at %.2f%n", contracts, entryPrice);
                return true;
            } else if (currentPosition == POSITION_SHORT && !sameBarAsEntry) {
                System.out.printf("[EXECUTION] Closed Live SHORT Position (%d contracts) at %.2f (Flattened).%n", contracts, executionPrice);
                recordClose(TradeSide.SHORT, executionPrice, latestBarTimestamp, ExitReason.SIGNAL_FLIP);
                return true;
            }
        } else if (action == ACTION_SELL) {
            if (currentPosition == POSITION_FLAT && !blockNewEntries && !sameBarAsStopLoss) {
                if (cooldownMacroBarsRemaining > 0 && consecutiveLossSide == POSITION_SHORT) {
                    System.out.printf("[COOLDOWN BLOCK] Blocked SHORT entry at %.2f (%d macro bars remaining)%n",
                            executionPrice, cooldownMacroBarsRemaining);
                    return false;
                }
                currentPosition = POSITION_SHORT;
                entryPrice = executionPrice;
                entryTimestamp = latestBarTimestamp;
                entryMacroBarTimestamp = latestBarTimestamp;
                System.out.printf("[EXECUTION] Opened Live SHORT Position (%d contracts) at %.2f%n", contracts, entryPrice);
                return true;
            } else if (currentPosition == POSITION_LONG && !sameBarAsEntry) {
                System.out.printf("[EXECUTION] Closed Live LONG Position (%d contracts) at %.2f (Flattened).%n", contracts, executionPrice);
                recordClose(TradeSide.LONG, executionPrice, latestBarTimestamp, ExitReason.SIGNAL_FLIP);
                return true;
            }
        }
        return false;
    }

    private void recordClose(TradeSide side, double exitPrice, String exitTimestamp, ExitReason reason) {
        TradeRecord trade = new TradeRecord(
                side,
                contracts,
                contractSymbol,
                entryTimestamp,
                exitTimestamp,
                entryPrice,
                exitPrice,
                reason
        );

        int closedPositionSide = (side == TradeSide.LONG) ? POSITION_LONG : POSITION_SHORT;
        double netPoints = trade.grossPoints() - (2.0 * slippage);

        if (reason == ExitReason.STOP_LOSS) {
            if (consecutiveLossSide == closedPositionSide) {
                consecutiveLossCount++;
            } else {
                consecutiveLossSide = closedPositionSide;
                consecutiveLossCount = 1;
            }
            if (consecutiveLossCount >= CONSECUTIVE_LOSS_LIMIT) {
                cooldownMacroBarsRemaining = CASCADE_COOLDOWN_MACRO_BARS;
                System.out.printf("[RISK COOLDOWN] Activated %d-macro-bar cooldown for %s after %d consecutive stop-losses.%n",
                        CASCADE_COOLDOWN_MACRO_BARS, side.label, consecutiveLossCount);
            }
        } else if (netPoints > 0.0 || reason == ExitReason.TAKE_PROFIT) {
            consecutiveLossSide = POSITION_FLAT;
            consecutiveLossCount = 0;
            cooldownMacroBarsRemaining = 0;
        }

        if (statsTracker != null) {
            statsTracker.recordTrade(trade);
        }

        currentPosition = POSITION_FLAT;
        entryPrice = 0.0;
        entryTimestamp = "";
        entryMacroBarTimestamp = "";
    }

    /**
     * Generates a synchronized 19-feature observation array matching RiskManagedMultiTimeframeMarketEnv:
     * [16 normalized 5m OHLC features] + [currentPosition, activeCooldownSide, normalizedCooldownRem].
     */
    public double[] getLiveObservation() {
        int requiredBars = getRequiredWarmupBars();
        if (historical1mBars.size() < requiredBars) {
            throw new IllegalStateException(String.format(
                    "Insufficient 1m warmup bars for observation: have %d, need %d",
                    historical1mBars.size(), requiredBars));
        }

        double[] obs = new double[stateDim];
        int total1mSize = historical1mBars.size();
        double currentBasePrice = historical1mBars.get(total1mSize - 1).close;
        int obsPtr = 0;

        for (int b = lookbackMacroBars - 1; b >= 0; b--) {
            int endOffset = (total1mSize - 1) - (b * minutesPerMacroBar);
            int startOffset = endOffset - (minutesPerMacroBar - 1);

            double openMacro = historical1mBars.get(startOffset).open;
            double closeMacro = historical1mBars.get(endOffset).close;
            double highMacro = Double.MIN_VALUE;
            double lowMacro = Double.MAX_VALUE;

            for (int i = startOffset; i <= endOffset; i++) {
                RiskManagedMultiTimeframeMarketEnv.Bar1M bar = historical1mBars.get(i);
                if (bar.high > highMacro) highMacro = bar.high;
                if (bar.low < lowMacro) lowMacro = bar.low;
            }

            obs[obsPtr++] = (openMacro - currentBasePrice) / 20.0;
            obs[obsPtr++] = (highMacro - currentBasePrice) / 20.0;
            obs[obsPtr++] = (lowMacro - currentBasePrice) / 20.0;
            obs[obsPtr++] = (closeMacro - currentBasePrice) / 20.0;
        }

        double activeCooldownSide = (cooldownMacroBarsRemaining > 0) ? (double) consecutiveLossSide : 0.0;
        double normalizedCooldownRem = (double) cooldownMacroBarsRemaining / (double) CASCADE_COOLDOWN_MACRO_BARS;

        obs[obsPtr++] = (double) currentPosition;
        obs[obsPtr++] = activeCooldownSide;
        obs[obsPtr]   = normalizedCooldownRem;
        return obs;
    }
}
