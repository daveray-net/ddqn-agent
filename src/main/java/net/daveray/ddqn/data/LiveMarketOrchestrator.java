package net.daveray.ddqn.data;

import java.time.Instant;
import java.time.LocalTime;
import java.time.OffsetDateTime;
import java.time.ZoneId;

import net.daveray.ddqn.chart.ChartSet;
import net.daveray.ddqn.env.BracketConfig;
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
 * Synchronizes incoming 1-minute bars across ChartSet (1m, 5m, 30m, Daily),
 * enforces 15:45 / 15:50 ET MOC EOD flatten guardrails, locks fixed or N*ATR
 * stop-loss/take-profit brackets on entry via BracketConfig, and maintains
 * anti-cascade consecutive stop-loss cooldown parity with RiskManagedMultiTimeframeMarketEnv.
 */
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
    private final int minutesPerMacroBar; // Tunable macro window: 5, 10, 15, 30
    private final int contracts;
    private final ChartSet chartSet;
    private final BracketConfig bracketConfig;

    private int currentPosition = POSITION_FLAT;
    private double entryPrice = 0.0;
    private double activeStopDistance = 0.0;
    private double activeTargetDistance = 0.0;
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
    private final double contractMult;
    private final double profitTarget;
    private final double maxDrawdown;
    private TradingStatsTracker statsTracker;

    // Fully configurable constructor receiving runtime arguments
    public LiveMarketOrchestrator(int lookbackMacroBars, int minutesPerMacroBar,
                                  double slippage, double stopLossPoints, double takeProfitPoints,
                                  double contractMult, double profitTarget, double maxDrawdown) {
        this("NQ=F", lookbackMacroBars, ChartSet.DEFAULT_LOOKBACK_30M, minutesPerMacroBar,
                slippage, BracketConfig.fixed(stopLossPoints, takeProfitPoints),
                contractMult, profitTarget, maxDrawdown, 1);
    }

    public LiveMarketOrchestrator(String contractSymbol, int lookbackMacroBars, int minutesPerMacroBar,
                                  double slippage, double stopLossPoints, double takeProfitPoints,
                                  double contractMult, double profitTarget, double maxDrawdown,
                                  int contracts) {
        this(contractSymbol, lookbackMacroBars, ChartSet.DEFAULT_LOOKBACK_30M, minutesPerMacroBar,
                slippage, BracketConfig.fixed(stopLossPoints, takeProfitPoints),
                contractMult, profitTarget, maxDrawdown, contracts);
    }

    public LiveMarketOrchestrator(String contractSymbol, int lookback5mBars, int lookback30mBars,
                                  int minutesPerMacroBar, double slippage, BracketConfig bracketConfig,
                                  double contractMult, double profitTarget, double maxDrawdown,
                                  int contracts) {
        this.contractSymbol = (contractSymbol != null && !contractSymbol.isBlank()) ? contractSymbol : "NQ=F";
        this.minutesPerMacroBar = Math.max(1, minutesPerMacroBar);
        this.chartSet = new ChartSet(lookback5mBars, lookback30mBars);
        this.bracketConfig = (bracketConfig != null) ? bracketConfig : BracketConfig.defaults();
        this.slippage = slippage;
        this.contractMult = contractMult;
        this.profitTarget = profitTarget;
        this.maxDrawdown = maxDrawdown;
        this.contracts = Math.max(1, contracts);
    }

    public int getStateDim() { return chartSet.getStateDim(); }
    public int getCurrentPosition() { return this.currentPosition; }
    public int getContracts() { return this.contracts; }
    public ChartSet getChartSet() { return this.chartSet; }
    public BracketConfig getBracketConfig() { return this.bracketConfig; }
    public int getRequiredWarmupBars() { return chartSet.getRequiredWarmup1mBars(); }
    public int getCachedBarCount() { return chartSet.chart1m().size(); }

    public boolean hasMinimumWarmup() {
        return chartSet.hasMinimumWarmup();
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
     * Ingests a newly completed 1-minute bar into ChartSet, evaluates 15:50 ET MOC
     * auto-flatten, and monitors entry-locked SL/TP brackets.
     *
     * @return true if an intraday risk liquidation or EOD flatten occurred.
     */
    public boolean processIncomingMinuteBar(RiskManagedMultiTimeframeMarketEnv.Bar1M newBar) {
        if (newBar == null) {
            return false;
        }
        this.latestBarTimestamp = newBar.timestamp;
        chartSet.ingestMinuteBar(newBar);

        LocalTime nyTime = getNyLocalTime(newBar.timestamp);

        if (currentPosition == POSITION_LONG) {
            if (isAtOrPastEodFlatten(nyTime)) {
                double exitPrice = newBar.close;
                System.out.printf("[EOD FLATTEN] 15:50 ET MOC rule liquidating Long (%d) at %.2f%n", contracts, exitPrice);
                recordClose(TradeSide.LONG, exitPrice, newBar.timestamp, ExitReason.EOD_FLATTEN);
                return true;
            } else if (newBar.low <= entryPrice - activeStopDistance) {
                double exitPrice = entryPrice - activeStopDistance;
                System.out.printf("[RISK] Intraday Stop Loss Hit (%.2f pts)! Liquidating Long (%d) at %.2f%n",
                        activeStopDistance, contracts, exitPrice);
                this.lastStopLossBarTimestamp = newBar.timestamp;
                recordClose(TradeSide.LONG, exitPrice, newBar.timestamp, ExitReason.STOP_LOSS);
                return true;
            } else if (newBar.high >= entryPrice + activeTargetDistance) {
                double exitPrice = entryPrice + activeTargetDistance;
                System.out.printf("[RISK] Intraday Take Profit Hit (%.2f pts)! Liquidating Long (%d) at %.2f%n",
                        activeTargetDistance, contracts, exitPrice);
                recordClose(TradeSide.LONG, exitPrice, newBar.timestamp, ExitReason.TAKE_PROFIT);
                return true;
            }
        } else if (currentPosition == POSITION_SHORT) {
            if (isAtOrPastEodFlatten(nyTime)) {
                double exitPrice = newBar.close;
                System.out.printf("[EOD FLATTEN] 15:50 ET MOC rule liquidating Short (%d) at %.2f%n", contracts, exitPrice);
                recordClose(TradeSide.SHORT, exitPrice, newBar.timestamp, ExitReason.EOD_FLATTEN);
                return true;
            } else if (newBar.high >= entryPrice + activeStopDistance) {
                double exitPrice = entryPrice + activeStopDistance;
                System.out.printf("[RISK] Intraday Stop Loss Hit (%.2f pts)! Liquidating Short (%d) at %.2f%n",
                        activeStopDistance, contracts, exitPrice);
                this.lastStopLossBarTimestamp = newBar.timestamp;
                recordClose(TradeSide.SHORT, exitPrice, newBar.timestamp, ExitReason.STOP_LOSS);
                return true;
            } else if (newBar.low <= entryPrice - activeTargetDistance) {
                double exitPrice = entryPrice - activeTargetDistance;
                System.out.printf("[RISK] Intraday Take Profit Hit (%.2f pts)! Liquidating Short (%d) at %.2f%n",
                        activeTargetDistance, contracts, exitPrice);
                recordClose(TradeSide.SHORT, exitPrice, newBar.timestamp, ExitReason.TAKE_PROFIT);
                return true;
            }
        }
        return false;
    }

    /**
     * Advances the anti-cascade cooldown timer by one completed macro boundary
     * BEFORE building the live observation vector to match RiskManagedMultiTimeframeMarketEnv.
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
     * Executes order decisions on macro boundaries (5m) and updates internal state.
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
                openPosition(POSITION_LONG, executionPrice);
                System.out.printf("[EXECUTION] Opened Live LONG Position (%d contracts) at %.2f [SL: %.2f pts | TP: %.2f pts]%n",
                        contracts, entryPrice, activeStopDistance, activeTargetDistance);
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
                openPosition(POSITION_SHORT, executionPrice);
                System.out.printf("[EXECUTION] Opened Live SHORT Position (%d contracts) at %.2f [SL: %.2f pts | TP: %.2f pts]%n",
                        contracts, entryPrice, activeStopDistance, activeTargetDistance);
                return true;
            } else if (currentPosition == POSITION_LONG && !sameBarAsEntry) {
                System.out.printf("[EXECUTION] Closed Live LONG Position (%d contracts) at %.2f (Flattened).%n", contracts, executionPrice);
                recordClose(TradeSide.LONG, executionPrice, latestBarTimestamp, ExitReason.SIGNAL_FLIP);
                return true;
            }
        }
        return false;
    }

    private void openPosition(int side, double executionPrice) {
        double currentAtr = chartSet.latestAtr14();
        this.currentPosition = side;
        this.entryPrice = executionPrice;
        this.activeStopDistance = bracketConfig.resolveStopLossPoints(currentAtr);
        this.activeTargetDistance = bracketConfig.resolveTakeProfitPoints(currentAtr);
        this.entryTimestamp = latestBarTimestamp;
        this.entryMacroBarTimestamp = latestBarTimestamp;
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
        activeStopDistance = 0.0;
        activeTargetDistance = 0.0;
        entryTimestamp = "";
        entryMacroBarTimestamp = "";
    }

    /**
     * Generates the multi-timeframe observation array from ChartSet matching RiskManagedMultiTimeframeMarketEnv.
     */
    public double[] getLiveObservation() {
        if (!chartSet.hasMinimumWarmup()) {
            throw new IllegalStateException(String.format(
                    "Insufficient warmup bars for multi-timeframe observation: 5m=%d/%d, 30m=%d/%d",
                    chartSet.chart5m().size(), chartSet.getLookback5mBars(),
                    chartSet.chart30m().size(), chartSet.getLookback30mBars()));
        }

        double activeCooldownSide = (cooldownMacroBarsRemaining > 0) ? (double) consecutiveLossSide : 0.0;
        double normalizedCooldownRem = (double) cooldownMacroBarsRemaining / (double) CASCADE_COOLDOWN_MACRO_BARS;

        return chartSet.buildObservation(currentPosition, (int) activeCooldownSide, normalizedCooldownRem);
    }
}
