package net.daveray.ddqn.chart;

import java.util.ArrayList;
import java.util.List;

import net.daveray.ddqn.env.RiskManagedMultiTimeframeMarketEnv.Bar1M;

/**
 * 5-Minute Primary Decision Chart.
 * Aggregates 1-minute bars on NY 5-minute boundaries (:04, :09, :14, ..., :59)
 * and captures the synchronized full 14-value indicator snapshot at each 5m close.
 */
public class FiveMinuteChart implements MarketChart {

    private final int maxBars;
    private final List<ChartCandle> completedCandles;
    private ChartCandle.Accumulator activeAccumulator;

    public FiveMinuteChart() {
        this(5_000);
    }

    public FiveMinuteChart(int maxBars) {
        this.maxBars = Math.max(128, maxBars);
        this.completedCandles = new ArrayList<>(Math.min(this.maxBars, 2048));
    }

    @Override
    public Timeframe timeframe() {
        return Timeframe.M5;
    }

    @Override
    public boolean ingestMinuteBar(Bar1M bar) {
        if (bar == null) {
            return false;
        }

        if (activeAccumulator == null) {
            activeAccumulator = new ChartCandle.Accumulator(Timeframe.M5, bar);
        } else {
            activeAccumulator.update(bar);
        }

        if (Timeframe.M5.isIntradayCloseBoundary(bar.timestamp)) {
            completedCandles.add(activeAccumulator.snapshot());
            if (completedCandles.size() > maxBars) {
                completedCandles.remove(0);
            }
            activeAccumulator = null;
            return true;
        }
        return false;
    }

    /**
     * Returns the currently developing (unclosed) 5m candle if mid-window, or null if aligned on a close.
     */
    public ChartCandle developingCandle() {
        return (activeAccumulator != null) ? activeAccumulator.snapshot() : null;
    }

    @Override
    public int size() {
        return completedCandles.size();
    }

    @Override
    public ChartCandle getBar(int index) {
        return completedCandles.get(index);
    }

    @Override
    public List<ChartCandle> getLookback(int count) {
        return ChartCandle.tail(completedCandles, count);
    }

    @Override
    public void reset() {
        completedCandles.clear();
        activeAccumulator = null;
    }
}
