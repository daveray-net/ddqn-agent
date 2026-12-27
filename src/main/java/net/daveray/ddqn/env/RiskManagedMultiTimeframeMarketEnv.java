package net.daveray.ddqn.env;

import java.time.Instant;
import java.time.LocalTime;
import java.time.OffsetDateTime;
import java.time.ZoneId;
import java.util.concurrent.ThreadLocalRandom;

import net.daveray.ddqn.stats.TradingStatsTracker;
import net.daveray.ddqn.stats.TradingStatsTracker.ExitReason;
import net.daveray.ddqn.stats.TradingStatsTracker.TradeRecord;
import net.daveray.ddqn.stats.TradingStatsTracker.TradeSide;

/**
 * Upgraded Environment with Intraday Risk Management & 15:45 / 15:50 ET MOC EOD Flatten.
 * MultiTimeframeMarketEnv class with hardcoded, adjustable point parameters for
 * SL and TP targets tailored for Nasdaq (NQ) futures volatility.
 * Captures entry and exit bar timestamps and delegates all trade accounting, slippage calculations, ledger logging, and account rule evaluations
 * directly to TradingStatsTracker via immutable TradeRecord instances.
 * Supports both deterministic sequential resets and randomized episode start offsets
 * to prevent overfitting on limited historical datasets.
 * Upgraded Environment with Intraday Risk Management & Topstep 4:10 PM ET EOD Flatten.
 * Enforces auto-flattening at 16:10 America/New_York and blocks fresh entries during
 * the 16:05 - 18:00 ET closing / CME maintenance window while keeping Globex training active.
 * Supports deterministic sequential resets, randomized episode start offsets, and bounded WindowSpec views.
 * Enforces auto-flattening at 15:50 America/New_York and blocks fresh entries during
 * the 15:45 - 18:00 ET closing / CME maintenance window while keeping Globex training active.
 * Includes anti-cascade consecutive stop-loss cooldown parity with LiveMarketOrchestrator.
 * exposing cooldown side and normalized remaining bars directly in the 19-feature observation tensor.
 */
public class RiskManagedMultiTimeframeMarketEnv {

    public static final int ACTION_HOLD = 0;
    public static final int ACTION_BUY = 1;
    public static final int ACTION_SELL = 2;

    public static final int POSITION_FLAT = 0;
    public static final int POSITION_LONG = 1;
    public static final int POSITION_SHORT = -1;

    private static final ZoneId NY_ZONE = ZoneId.of("America/New_York");
    private static final LocalTime EOD_ENTRY_CUTOFF = LocalTime.of(15, 45); // Block fresh entries 5m before MOC
    private static final LocalTime EOD_FLATTEN_TIME = LocalTime.of(15, 50); // Flatten prior to 15:50 ET MOC release
    private static final LocalTime GLOBEX_REOPEN    = LocalTime.of(18, 0);  // Resume at 18:00 ET Globex open

    private static final int CONSECUTIVE_LOSS_LIMIT = 2;
    private static final int CASCADE_COOLDOWN_MACRO_BARS = 6; // 6 x 5m bars = 30 minutes

    public static class Bar1M {
        public final String timestamp;
        public final double open, high, low, close;
        public final long volume;

        public Bar1M(String timestamp, double open, double high, double low, double close, long volume) {
            this.timestamp = timestamp;
            this.open = open;
            this.high = high;
            this.low = low;
            this.close = close;
            this.volume = volume;
        }
    }

    private final Bar1M[] dataStream;
    private final String contractSymbol;
    private final int lookback5mBars;
    private final int stateDim;
    private final int contracts;

    private int current1mIdx;
    private int currentPosition;
    private double entryPrice;
    private String entryTimestamp = "";

    // Anti-cascade consecutive stop-loss cooldown state
    private int consecutiveLossSide = POSITION_FLAT;
    private int consecutiveLossCount = 0;
    private int cooldownMacroBarsRemaining = 0;

    // Optional instrumentation reference for performance tracking
    private TradingStatsTracker statsTracker;

    // Windowed episode bounds & logging controls
    private int activeWindowEndIdx;
    private int activeMaxEpisodeSteps = -1;
    private int episodeStepsTaken = 0;
    private boolean quietLogging = false;

    // Configurable Risk, Frictional Drag & Operational Guardrails
    private final double slippagePoints;
    private final double stopLossPoints;
    private final double takeProfitPoints;

    public RiskManagedMultiTimeframeMarketEnv(Bar1M[] dataStream, int lookback5mBars, double slippagePoints,
                                              double stopLossPoints, double takeProfitPoints, double contractMultiplier,
                                              double profitTargetDollars, double maxDrawdownDollars) {
        this(dataStream, "NQ=F", lookback5mBars, slippagePoints, stopLossPoints, takeProfitPoints,
                contractMultiplier, profitTargetDollars, maxDrawdownDollars, 1);
    }

    public RiskManagedMultiTimeframeMarketEnv(Bar1M[] dataStream, String contractSymbol, int lookback5mBars,
                                              double slippagePoints, double stopLossPoints, double takeProfitPoints,
                                              double contractMultiplier, double profitTargetDollars,
                                              double maxDrawdownDollars) {
        this(dataStream, contractSymbol, lookback5mBars, slippagePoints, stopLossPoints, takeProfitPoints,
                contractMultiplier, profitTargetDollars, maxDrawdownDollars, 1);
    }

    public RiskManagedMultiTimeframeMarketEnv(Bar1M[] dataStream, String contractSymbol, int lookback5mBars,
                                              double slippagePoints, double stopLossPoints, double takeProfitPoints,
                                              double contractMultiplier, double profitTargetDollars,
                                              double maxDrawdownDollars, int contracts) {
        this.dataStream = dataStream;
        this.contractSymbol = (contractSymbol != null && !contractSymbol.isBlank()) ? contractSymbol : "NQ=F";
        this.lookback5mBars = lookback5mBars;
        // 16 OHLC features (4 x 4) + currentPosition + consecutiveLossSide + normalized cooldownRemaining = 19
        this.stateDim = (lookback5mBars * 4) + 3;
        this.slippagePoints = slippagePoints;
        this.stopLossPoints = stopLossPoints;
        this.takeProfitPoints = takeProfitPoints;
        this.contracts = Math.max(1, contracts);
        reset();
    }

    // Attach a stats tracker to automatically record completed trades
    public void setStatsTracker(TradingStatsTracker statsTracker) {
        this.statsTracker = statsTracker;
    }

    public void setQuietLogging(boolean quietLogging) {
        this.quietLogging = quietLogging;
    }

    public int getStateDim() {
        return this.stateDim;
    }

    public int getContracts() {
        return this.contracts;
    }

    public int getCurrentBarIndex() {
        return this.current1mIdx;
    }

    public String getCurrentBarTimestamp() {
        if (dataStream == null || dataStream.length == 0) return "";
        int safeIdx = Math.min(Math.max(0, current1mIdx), dataStream.length - 1);
        return dataStream[safeIdx].timestamp;
    }

    private void resetEpisodeState() {
        this.currentPosition = POSITION_FLAT;
        this.entryPrice = 0.0;
        this.entryTimestamp = "";
        this.consecutiveLossSide = POSITION_FLAT;
        this.consecutiveLossCount = 0;
        this.cooldownMacroBarsRemaining = 0;
    }

    /**
     * Deterministic reset starting from the earliest valid lookback index.
     */
    public double[] reset() {
        this.activeWindowEndIdx = dataStream.length;
        this.activeMaxEpisodeSteps = -1;
        this.episodeStepsTaken = 0;
        this.current1mIdx = (lookback5mBars * 5) - 1;
        resetEpisodeState();
        return getObservation();
    }

    /**
     * Randomized reset starting at a random bar index while guaranteeing at least
     * minRemainingBars of forward market data for the episode.
     */
    public double[] resetRandom(int minRemainingBars) {
        this.activeWindowEndIdx = dataStream.length;
        this.activeMaxEpisodeSteps = -1;
        this.episodeStepsTaken = 0;
        int minStartIdx = (lookback5mBars * 5) - 1;
        int maxStartIdx = dataStream.length - Math.max(minRemainingBars, 100);

        if (maxStartIdx <= minStartIdx) {
            return reset();
        }

        this.current1mIdx = ThreadLocalRandom.current().nextInt(minStartIdx, maxStartIdx + 1);
        resetEpisodeState();
        return getObservation();
    }

    /**
     * Resets the environment strictly within the bounds of a WindowSpec.
     * Deterministic windows begin at spec.start1mIdx(); stochastic training windows
     * pick a uniform random offset inside [start1mIdx, end1mIdx - minForward1m].
     */
    public double[] reset(WindowSpec spec) {
        int minLookbackIdx = (lookback5mBars * 5) - 1;
        int effectiveStart = Math.max(minLookbackIdx, spec.start1mIdx());
        int effectiveEnd = Math.min(dataStream.length, spec.end1mIdx());

        this.activeWindowEndIdx = effectiveEnd;
        this.activeMaxEpisodeSteps = spec.maxEpisode5mSteps();
        this.episodeStepsTaken = 0;
        resetEpisodeState();

        if (spec.deterministic()) {
            this.current1mIdx = effectiveStart;
            return getObservation();
        }

        int minForward1m = Math.min(500, Math.max(50, (effectiveEnd - effectiveStart) / 3));
        int maxStartIdx = effectiveEnd - minForward1m;

        if (maxStartIdx <= effectiveStart) {
            this.current1mIdx = effectiveStart;
        } else {
            this.current1mIdx = ThreadLocalRandom.current().nextInt(effectiveStart, maxStartIdx + 1);
        }
        return getObservation();
    }

    /**
     * Force-closes any open position at the final bar's close price when an episode ends
     * so unrealized PnL is properly realized and counted in TradingStatsTracker.
     *
     * @return The net realized points of the flattened trade (0.0 if already flat).
     */
    public double flattenOpenPosition() {
        if (currentPosition == POSITION_FLAT) {
            return 0.0;
        }

        Bar1M exitBar = dataStream[current1mIdx];
        double exitPrice = exitBar.close;
        TradeSide side = (currentPosition == POSITION_LONG) ? TradeSide.LONG : TradeSide.SHORT;
        TradeRecord record = new TradeRecord(
                side,
                contracts,
                contractSymbol,
                entryTimestamp,
                exitBar.timestamp,
                entryPrice,
                exitPrice,
                ExitReason.EPISODE_END_FLATTEN
        );

        if (statsTracker != null) {
            statsTracker.recordTrade(record);
        }

        double netPoints = record.grossPoints() - (2.0 * slippagePoints);
        System.out.printf("[EPISODE FLATTEN] Closed %s (%d contracts) at %.2f | Net PnL: %+.2f pts%n",
                side, contracts, exitPrice, netPoints);

        currentPosition = POSITION_FLAT;
        entryPrice = 0.0;
        entryTimestamp = "";
        return netPoints;
    }

    private void updateCascadeCooldownOnClose(int closedPositionSide, double netPnLPoints, ExitReason reason) {
        if (reason == ExitReason.STOP_LOSS) {
            if (consecutiveLossSide == closedPositionSide) {
                consecutiveLossCount++;
            } else {
                consecutiveLossSide = closedPositionSide;
                consecutiveLossCount = 1;
            }
            if (consecutiveLossCount >= CONSECUTIVE_LOSS_LIMIT) {
                cooldownMacroBarsRemaining = CASCADE_COOLDOWN_MACRO_BARS;
                    String sideLabel = (closedPositionSide == POSITION_LONG) ? "LONG" : "SHORT";
                    System.out.printf("[RISK COOLDOWN] %d consecutive %s stop-outs -> blocking %s entries for %d macro bars (%d min)%n",
                            consecutiveLossCount, sideLabel, sideLabel,
                            CASCADE_COOLDOWN_MACRO_BARS, CASCADE_COOLDOWN_MACRO_BARS * 5);
            }
        } else if (netPnLPoints > 0.0 || reason == ExitReason.TAKE_PROFIT) {
            consecutiveLossSide = POSITION_FLAT;
            consecutiveLossCount = 0;
            cooldownMacroBarsRemaining = 0;
        }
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
     * Advances the market by 5 minutes while actively tracking 1-minute risk
     * thresholds, 15:50 ET MOC EOD auto-flatten, anti-cascade cooldowns, and trade accounting.
     */
    public StepResult step5M(int action) {
        if (cooldownMacroBarsRemaining > 0) {
            cooldownMacroBarsRemaining--;
            if (cooldownMacroBarsRemaining == 0) {
                consecutiveLossSide = POSITION_FLAT;
                consecutiveLossCount = 0;
            }
        }

        int upperBoundIdx = (activeWindowEndIdx > 0) ? activeWindowEndIdx : dataStream.length;
        Bar1M boundaryBar = dataStream[current1mIdx];
        double startingPrice = boundaryBar.close;
        double transactionalCost = 0.0;
        double accumulatedReward = 0.0;
        boolean gameEnded = false;

        LocalTime boundaryNyTime = getNyLocalTime(boundaryBar.timestamp);
        boolean blockNewEntries = isInClosingBlackout(boundaryNyTime);

        // --- 1. Evaluate Entry/Exit/Hold Decisions on the 5-Minute Boundary ---
        if (action == ACTION_BUY) {
            boolean longInCooldown = (cooldownMacroBarsRemaining > 0 && consecutiveLossSide == POSITION_LONG);
            if (currentPosition == POSITION_FLAT) {
                if (longInCooldown) {
                        System.out.printf("[COOLDOWN BLOCK] Blocked LONG entry at %.2f (%d macro bars remaining | Bar Index: %d)%n",
                                startingPrice, cooldownMacroBarsRemaining, current1mIdx);
                } else if (!blockNewEntries) {
                    currentPosition = POSITION_LONG;
                    entryPrice = startingPrice;
                    entryTimestamp = boundaryBar.timestamp;
                    transactionalCost = slippagePoints;
                        System.out.printf("[TRADE OPEN] Opened LONG (%d) at %.2f (Bar Index: %d)%n",
                                contracts, entryPrice, current1mIdx);
                }
            } else if (currentPosition == POSITION_SHORT) {
                TradeRecord trade = new TradeRecord(
                        TradeSide.SHORT,
                        contracts,
                        contractSymbol,
                        entryTimestamp,
                        boundaryBar.timestamp,
                        entryPrice,
                        startingPrice,
                        ExitReason.SIGNAL_FLIP
                );
                double netPnL = trade.grossPoints() - (2.0 * slippagePoints);
                    System.out.printf("[TRADE CLOSE] Closed SHORT (%d) at %.2f | Net PnL: %+.2f pts (Exit Signal)%n",
                            contracts, startingPrice, netPnL);

                updateCascadeCooldownOnClose(POSITION_SHORT, netPnL, ExitReason.SIGNAL_FLIP);
                if (statsTracker != null) {
                    gameEnded = statsTracker.recordTrade(trade);
                }
                currentPosition = POSITION_FLAT;
                entryPrice = 0.0;
                entryTimestamp = "";
                transactionalCost = slippagePoints;
            }
        } else if (action == ACTION_SELL) {
            boolean shortInCooldown = (cooldownMacroBarsRemaining > 0 && consecutiveLossSide == POSITION_SHORT);
            if (currentPosition == POSITION_FLAT) {
                if (shortInCooldown) {
                        System.out.printf("[COOLDOWN BLOCK] Blocked SHORT entry at %.2f (%d macro bars remaining | Bar Index: %d)%n",
                                startingPrice, cooldownMacroBarsRemaining, current1mIdx);
                } else if (!blockNewEntries) {
                    currentPosition = POSITION_SHORT;
                    entryPrice = startingPrice;
                    entryTimestamp = boundaryBar.timestamp;
                    transactionalCost = slippagePoints;
                        System.out.printf("[TRADE OPEN] Opened SHORT (%d) at %.2f (Bar Index: %d)%n",
                                contracts, entryPrice, current1mIdx);
                }
            } else if (currentPosition == POSITION_LONG) {
                TradeRecord trade = new TradeRecord(
                        TradeSide.LONG,
                        contracts,
                        contractSymbol,
                        entryTimestamp,
                        boundaryBar.timestamp,
                        entryPrice,
                        startingPrice,
                        ExitReason.SIGNAL_FLIP
                );
                double netPnL = trade.grossPoints() - (2.0 * slippagePoints);
                System.out.printf("[TRADE CLOSE] Closed LONG (%d) at %.2f | Net PnL: %+.2f pts (Signal Flip)%n",
                        contracts, startingPrice, netPnL);

                updateCascadeCooldownOnClose(POSITION_LONG, netPnL, ExitReason.SIGNAL_FLIP);
                if (statsTracker != null) {
                    gameEnded = statsTracker.recordTrade(trade);
                }
                currentPosition = POSITION_FLAT;
                entryPrice = 0.0;
                entryTimestamp = "";
                transactionalCost = slippagePoints;
            }
        }

        accumulatedReward -= transactionalCost;

        // If game ended on signal exit, return immediately
        if (gameEnded) {
            return new StepResult(new double[stateDim], accumulatedReward, true);
        }

        // --- 2. Iterate Minute-by-Minute to Monitor Risk Parameters (SL / TP / 15:50 ET MOC Flatten) ---
        boolean structuralStopTriggered = false;

        for (int i = 0; i < 5; i++) {
            if (current1mIdx >= upperBoundIdx - 1) {
                break;
            }

            double prev1mClose = dataStream[current1mIdx].close;
            current1mIdx++;
            Bar1M currentBar = dataStream[current1mIdx];
            LocalTime barNyTime = getNyLocalTime(currentBar.timestamp);

            if (currentPosition == POSITION_LONG) {
                if (isAtOrPastEodFlatten(barNyTime)) {
                    double executionPrice = currentBar.close;
                    TradeRecord trade = new TradeRecord(
                            TradeSide.LONG, contracts, contractSymbol, entryTimestamp, currentBar.timestamp,
                            entryPrice, executionPrice, ExitReason.EOD_FLATTEN
                    );
                    double netPnL = trade.grossPoints() - (2.0 * slippagePoints);
                    accumulatedReward += (executionPrice - prev1mClose) - slippagePoints;
                    System.out.printf("[EOD FLATTEN] 15:50 ET MOC rule closed LONG (%d) at %.2f | Net PnL: %+.2f pts%n",
                            contracts, executionPrice, netPnL);

                    updateCascadeCooldownOnClose(POSITION_LONG, netPnL, ExitReason.EOD_FLATTEN);
                    if (statsTracker != null) {
                        gameEnded = statsTracker.recordTrade(trade);
                    }
                    currentPosition = POSITION_FLAT;
                    entryPrice = 0.0;
                    entryTimestamp = "";
                    structuralStopTriggered = true;
                } else if (currentBar.low <= entryPrice - stopLossPoints) {
                    double executionPrice = entryPrice - stopLossPoints;
                    TradeRecord trade = new TradeRecord(
                            TradeSide.LONG,
                            contracts,
                            contractSymbol,
                            entryTimestamp,
                            currentBar.timestamp,
                            entryPrice,
                            executionPrice,
                            ExitReason.STOP_LOSS
                    );
                    double netPnL = trade.grossPoints() - (2.0 * slippagePoints);
                    accumulatedReward += (executionPrice - prev1mClose) - slippagePoints;
                    System.out.printf("[STOP LOSS] LONG (%d) stopped out at %.2f | Net PnL: %+.2f pts%n",
                            contracts, executionPrice, netPnL);

                    updateCascadeCooldownOnClose(POSITION_LONG, netPnL, ExitReason.STOP_LOSS);
                    if (statsTracker != null) {
                        gameEnded = statsTracker.recordTrade(trade);
                    }
                    currentPosition = POSITION_FLAT;
                    entryPrice = 0.0;
                    entryTimestamp = "";
                    structuralStopTriggered = true;
                } else if (currentBar.high >= entryPrice + takeProfitPoints) {
                    double executionPrice = entryPrice + takeProfitPoints;
                    TradeRecord trade = new TradeRecord(
                            TradeSide.LONG,
                            contracts,
                            contractSymbol,
                            entryTimestamp,
                            currentBar.timestamp,
                            entryPrice,
                            executionPrice,
                            ExitReason.TAKE_PROFIT
                    );
                    double netPnL = trade.grossPoints() - (2.0 * slippagePoints);
                    accumulatedReward += (executionPrice - prev1mClose) - slippagePoints;
                    System.out.printf("[TAKE PROFIT] LONG (%d) hit target at %.2f | Net PnL: %+.2f pts%n",
                            contracts, executionPrice, netPnL);

                    updateCascadeCooldownOnClose(POSITION_LONG, netPnL, ExitReason.TAKE_PROFIT);
                    if (statsTracker != null) {
                        gameEnded = statsTracker.recordTrade(trade);
                    }
                    currentPosition = POSITION_FLAT;
                    entryPrice = 0.0;
                    entryTimestamp = "";
                    structuralStopTriggered = true;
                } else {
                    accumulatedReward += (currentBar.close - prev1mClose);
                }
            } else if (currentPosition == POSITION_SHORT) {
                if (isAtOrPastEodFlatten(barNyTime)) {
                    double executionPrice = currentBar.close;
                    TradeRecord trade = new TradeRecord(
                            TradeSide.SHORT, contracts, contractSymbol, entryTimestamp, currentBar.timestamp,
                            entryPrice, executionPrice, ExitReason.EOD_FLATTEN
                    );
                    double netPnL = trade.grossPoints() - (2.0 * slippagePoints);
                    accumulatedReward += (prev1mClose - executionPrice) - slippagePoints;
                    System.out.printf("[EOD FLATTEN] 15:50 ET MOC rule closed SHORT (%d) at %.2f | Net PnL: %+.2f pts%n",
                            contracts, executionPrice, netPnL);

                    updateCascadeCooldownOnClose(POSITION_SHORT, netPnL, ExitReason.EOD_FLATTEN);
                    if (statsTracker != null) {
                        gameEnded = statsTracker.recordTrade(trade);
                    }
                    currentPosition = POSITION_FLAT;
                    entryPrice = 0.0;
                    entryTimestamp = "";
                    structuralStopTriggered = true;
                } else if (currentBar.high >= entryPrice + stopLossPoints) {
                    double executionPrice = entryPrice + stopLossPoints;
                    TradeRecord trade = new TradeRecord(
                            TradeSide.SHORT,
                            contracts,
                            contractSymbol,
                            entryTimestamp,
                            currentBar.timestamp,
                            entryPrice,
                            executionPrice,
                            ExitReason.STOP_LOSS
                    );
                    double netPnL = trade.grossPoints() - (2.0 * slippagePoints);
                    accumulatedReward += (prev1mClose - executionPrice) - slippagePoints;
                    System.out.printf("[STOP LOSS] SHORT (%d) stopped out at %.2f | Net PnL: %+.2f pts%n",
                            contracts, executionPrice, netPnL);

                    updateCascadeCooldownOnClose(POSITION_SHORT, netPnL, ExitReason.STOP_LOSS);
                    if (statsTracker != null) {
                        gameEnded = statsTracker.recordTrade(trade);
                    }
                    currentPosition = POSITION_FLAT;
                    entryPrice = 0.0;
                    entryTimestamp = "";
                    structuralStopTriggered = true;
                } else if (currentBar.low <= entryPrice - takeProfitPoints) {
                    double executionPrice = entryPrice - takeProfitPoints;
                    TradeRecord trade = new TradeRecord(
                            TradeSide.SHORT,
                            contracts,
                            contractSymbol,
                            entryTimestamp,
                            currentBar.timestamp,
                            entryPrice,
                            executionPrice,
                            ExitReason.TAKE_PROFIT
                    );
                    double netPnL = trade.grossPoints() - (2.0 * slippagePoints);
                    accumulatedReward += (prev1mClose - executionPrice) - slippagePoints;
                    System.out.printf("[TAKE PROFIT] SHORT (%d) hit target at %.2f | Net PnL: %+.2f pts%n",
                            contracts, executionPrice, netPnL);

                    updateCascadeCooldownOnClose(POSITION_SHORT, netPnL, ExitReason.TAKE_PROFIT);
                    if (statsTracker != null) {
                        gameEnded = statsTracker.recordTrade(trade);
                    }
                    currentPosition = POSITION_FLAT;
                    entryPrice = 0.0;
                    entryTimestamp = "";
                    structuralStopTriggered = true;
                } else {
                    accumulatedReward += (prev1mClose - currentBar.close);
                }
            }

            // If a stop-loss or take-profit was executed mid-bar, we break early.
            // The remaining minute slots within this 5m block are forfeited.
            if (structuralStopTriggered) {
                // Fast-forward index to the end of this 5-minute block to maintain alignment
                int remainingMinutes = 4 - i;
                current1mIdx = Math.min(upperBoundIdx - 1, current1mIdx + remainingMinutes);
                break;
            }
        }

        // Game ends either if data stream ran out OR profit/drawdown bounds were hit
        episodeStepsTaken++;
        boolean reachedMaxSteps = (activeMaxEpisodeSteps > 0 && episodeStepsTaken >= activeMaxEpisodeSteps);
        boolean done = gameEnded || reachedMaxSteps || (current1mIdx >= upperBoundIdx - 5);
        double[] nextState = done ? new double[stateDim] : getObservation();

        return new StepResult(nextState, accumulatedReward, done);
    }

    private double[] getObservation() {
        double[] obs = new double[stateDim];
        double currentBasePrice = dataStream[current1mIdx].close;
        int obsPtr = 0;

        for (int b = lookback5mBars - 1; b >= 0; b--) {
            int end1mOffset = current1mIdx - (b * 5);
            int start1mOffset = end1mOffset - 4;

            double open5m = dataStream[start1mOffset].open;
            double close5m = dataStream[end1mOffset].close;
            double high5m = Double.MIN_VALUE;
            double low5m = Double.MAX_VALUE;

            for (int i = start1mOffset; i <= end1mOffset; i++) {
                if (dataStream[i].high > high5m)
                    high5m = dataStream[i].high;
                if (dataStream[i].low < low5m)
                    low5m = dataStream[i].low;
            }

            obs[obsPtr++] = (open5m - currentBasePrice) / 20.0;
            obs[obsPtr++] = (high5m - currentBasePrice) / 20.0;
            obs[obsPtr++] = (low5m - currentBasePrice) / 20.0;
            obs[obsPtr++] = (close5m - currentBasePrice) / 20.0;
        }

        double activeCooldownSide = (cooldownMacroBarsRemaining > 0) ? (double) consecutiveLossSide : 0.0;
        double normalizedCooldownRem = (double) cooldownMacroBarsRemaining / (double) CASCADE_COOLDOWN_MACRO_BARS;

        obs[obsPtr++] = (double) currentPosition;
        obs[obsPtr++] = activeCooldownSide;
        obs[obsPtr]   = normalizedCooldownRem;
        return obs;
    }

    public static class StepResult {
        public final double[] nextState;
        public final double reward;
        public final boolean done;

        public StepResult(double[] nextState, double reward, boolean done) {
            this.nextState = nextState;
            this.reward = reward;
            this.done = done;
        }
    }
}
