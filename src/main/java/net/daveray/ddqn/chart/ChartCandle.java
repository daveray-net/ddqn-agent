package net.daveray.ddqn.chart;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

import net.daveray.ddqn.env.RiskManagedMultiTimeframeMarketEnv.Bar1M;

/**
 * Immutable aggregated candlestick on a virtual MarketChart.
 * Tracks OHLCV, point change, percent change, and synchronized indicator values.
 */
public record ChartCandle(
        Timeframe timeframe,
        String timestamp,
        double open,
        double high,
        double low,
        double close,
        long volume,
        double pointsChange,
        double percentChange,
        double[] indicatorValues
) {
    private static final double[] EMPTY_INDICATORS = new double[0];

    public ChartCandle {
        indicatorValues = (indicatorValues != null) ? indicatorValues.clone() : EMPTY_INDICATORS;
    }

    public static ChartCandle of(Timeframe timeframe, String timestamp,
                                 double open, double high, double low, double close,
                                 long volume, double[] indicatorValues) {
        double ptsChange = close - open;
        double pctChange = (Math.abs(open) > 1e-9) ? ((ptsChange / open) * 100.0) : 0.0;
        return new ChartCandle(timeframe, timestamp, open, high, low, close, volume, ptsChange, pctChange, indicatorValues);
    }

    public static ChartCandle fromBar1M(Bar1M bar) {
        return of(Timeframe.M1, bar.timestamp, bar.open, bar.high, bar.low, bar.close, bar.volume, bar.indicators);
    }

    @Override
    public double[] indicatorValues() {
        return indicatorValues.clone();
    }

    public double indicatorAt(int index, double fallback) {
        if (index < 0 || index >= indicatorValues.length) {
            return fallback;
        }
        double v = indicatorValues[index];
        return Double.isFinite(v) ? v : fallback;
    }

    /**
     * Mutable session/bar builder used while aggregating 1-minute bars into higher-timeframe candles.
     */
    public static final class Accumulator {
        private final Timeframe timeframe;
        private String openTimestamp;
        private String latestTimestamp;
        private double open;
        private double high;
        private double low;
        private double close;
        private long volume;
        private double[] latestIndicators;

        public Accumulator(Timeframe timeframe, Bar1M firstBar) {
            this.timeframe = timeframe;
            this.openTimestamp = firstBar.timestamp;
            this.latestTimestamp = firstBar.timestamp;
            this.open = firstBar.open;
            this.high = firstBar.high;
            this.low = firstBar.low;
            this.close = firstBar.close;
            this.volume = firstBar.volume;
            this.latestIndicators = firstBar.indicators;
        }

        public void update(Bar1M bar) {
            this.latestTimestamp = bar.timestamp;
            if (bar.high > this.high) this.high = bar.high;
            if (bar.low < this.low) this.low = bar.low;
            this.close = bar.close;
            this.volume += bar.volume;
            if (bar.indicators != null && bar.indicators.length > 0) {
                this.latestIndicators = bar.indicators;
            }
        }

        public ChartCandle snapshot() {
            return ChartCandle.of(timeframe, latestTimestamp, open, high, low, close, volume, latestIndicators);
        }

        public ChartCandle snapshotWithIndicators(double[] customIndicators) {
            return ChartCandle.of(timeframe, latestTimestamp, open, high, low, close, volume, customIndicators);
        }

        public String openTimestamp() {
            return openTimestamp;
        }
    }

    /**
     * Returns the last {@code count} elements from a list in chronological order.
     */
    public static List<ChartCandle> tail(List<ChartCandle> candles, int count) {
        if (candles == null || candles.isEmpty() || count <= 0) {
            return Collections.emptyList();
        }
        int from = Math.max(0, candles.size() - count);
        return new ArrayList<>(candles.subList(from, candles.size()));
    }
}
