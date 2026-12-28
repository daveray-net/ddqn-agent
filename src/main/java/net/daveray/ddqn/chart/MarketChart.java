package net.daveray.ddqn.chart;

import java.util.List;
import net.daveray.ddqn.env.RiskManagedMultiTimeframeMarketEnv.Bar1M;

/**
 * Common interface for virtual multi-timeframe charts (1m, 5m, 30m, Daily).
 */
public interface MarketChart {

    Timeframe timeframe();

    /**
     * Ingests a single newly closed 1-minute bar in streaming mode.
     * Returns true if this bar closed a new completed candle on this chart's timeframe.
     */
    boolean ingestMinuteBar(Bar1M bar);

    /**
     * Rebuilds the chart cleanly from a slice of 1-minute bars (used during backtest/calibration resets).
     */
    default void buildFromMinuteBars(Bar1M[] bars, int endExclusive) {
        reset();
        if (bars == null || endExclusive <= 0) {
            return;
        }
        int limit = Math.min(bars.length, endExclusive);
        for (int i = 0; i < limit; i++) {
            if (bars[i] != null) {
                ingestMinuteBar(bars[i]);
            }
        }
    }

    int size();

    ChartCandle getBar(int index);

    default ChartCandle latest() {
        int n = size();
        return (n > 0) ? getBar(n - 1) : null;
    }

    /**
     * Returns the most recent {@code count} bars in chronological order.
     */
    List<ChartCandle> getLookback(int count);

    void reset();
}
