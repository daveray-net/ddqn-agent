package net.daveray.ddqn.chart;

import java.time.LocalDate;
import java.util.ArrayList;
import java.util.List;

import net.daveray.ddqn.env.RiskManagedMultiTimeframeMarketEnv.Bar1M;

/**
 * Daily Session Virtual Chart anchored to the 18:00 America/New_York CME Globex rollover.
 * Tracks daily OHLC, +/- points change, % change, and cumulative session volume.
 */
public class DailyChart implements MarketChart {

    private final int maxSessions;
    private final List<ChartCandle> completedSessions;
    private LocalDate activeSessionDate;
    private ChartCandle.Accumulator activeSessionAccumulator;

    public DailyChart() {
        this(60);
    }

    public DailyChart(int maxSessions) {
        this.maxSessions = Math.max(5, maxSessions);
        this.completedSessions = new ArrayList<>(this.maxSessions);
    }

    @Override
    public Timeframe timeframe() {
        return Timeframe.D1;
    }

    @Override
    public boolean ingestMinuteBar(Bar1M bar) {
        if (bar == null) {
            return false;
        }

        LocalDate barSessionDate = Timeframe.resolveGlobexSessionDate(bar.timestamp);
        boolean closedPriorSession = false;

        if (activeSessionAccumulator == null) {
            activeSessionDate = barSessionDate;
            activeSessionAccumulator = new ChartCandle.Accumulator(Timeframe.D1, bar);
        } else if (barSessionDate != null && !barSessionDate.equals(activeSessionDate)) {
            completedSessions.add(activeSessionAccumulator.snapshot());
            if (completedSessions.size() > maxSessions) {
                completedSessions.remove(0);
            }
            activeSessionDate = barSessionDate;
            activeSessionAccumulator = new ChartCandle.Accumulator(Timeframe.D1, bar);
            closedPriorSession = true;
        } else {
            activeSessionAccumulator.update(bar);
        }

        return closedPriorSession;
    }

    /**
     * Returns the currently developing Globex session candle, or null if no bars ingested yet.
     */
    public ChartCandle currentSessionCandle() {
        return (activeSessionAccumulator != null) ? activeSessionAccumulator.snapshot() : null;
    }

    /**
     * Returns up to {@code count} sessions ending with the currently developing session
     * (e.g., count=2 returns [priorCompletedSession, currentDevelopingSession]).
     */
    public List<ChartCandle> getRecentSessionsIncludingCurrent(int count) {
        List<ChartCandle> combined = new ArrayList<>(completedSessions);
        if (activeSessionAccumulator != null) {
            combined.add(activeSessionAccumulator.snapshot());
        }
        return ChartCandle.tail(combined, count);
    }

    @Override
    public int size() {
        return completedSessions.size();
    }

    @Override
    public ChartCandle getBar(int index) {
        return completedSessions.get(index);
    }

    @Override
    public List<ChartCandle> getLookback(int count) {
        return ChartCandle.tail(completedSessions, count);
    }

    @Override
    public void reset() {
        completedSessions.clear();
        activeSessionDate = null;
        activeSessionAccumulator = null;
    }
}
