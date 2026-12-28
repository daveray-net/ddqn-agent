package net.daveray.ddqn.chart;

import java.util.ArrayList;
import java.util.List;

import net.daveray.ddqn.env.RiskManagedMultiTimeframeMarketEnv.Bar1M;
import net.daveray.ddqn.indi.BollingerBandsIndicator;

/**
 * 30-Minute Virtual Chart.
 * Aggregates 1-minute bars on NY 30-minute boundaries (:29, :59) and maintains
 * the combined Bollinger Bands indicator (length=15, 1x & 2x StdDev, SMA).
 */
public class ThirtyMinuteChart implements MarketChart {

    private final int maxBars;
    private final List<ChartCandle> completedCandles;
    private final BollingerBandsIndicator bollingerBands;
    private ChartCandle.Accumulator activeAccumulator;
    private double[] latestBandValues;

    public ThirtyMinuteChart() {
        this(1_000);
    }

    public ThirtyMinuteChart(int maxBars) {
        this.maxBars = Math.max(64, maxBars);
        this.completedCandles = new ArrayList<>(Math.min(this.maxBars, 512));
        this.bollingerBands = new BollingerBandsIndicator(15, 1.0, 2.0);
        this.latestBandValues = new double[6];
    }

    @Override
    public Timeframe timeframe() {
        return Timeframe.M30;
    }

    @Override
    public boolean ingestMinuteBar(Bar1M bar) {
        if (bar == null) {
            return false;
        }

        if (activeAccumulator == null) {
            activeAccumulator = new ChartCandle.Accumulator(Timeframe.M30, bar);
        } else {
            activeAccumulator.update(bar);
        }

        if (Timeframe.M30.isIntradayCloseBoundary(bar.timestamp)) {
            ChartCandle raw30m = activeAccumulator.snapshot();
            Bar1M syntheticBar = new Bar1M(
                    raw30m.timestamp(), raw30m.open(), raw30m.high(), raw30m.low(), raw30m.close(), raw30m.volume());
            this.latestBandValues = bollingerBands.updateStreaming(syntheticBar);

            ChartCandle enriched30m = activeAccumulator.snapshotWithIndicators(this.latestBandValues);
            completedCandles.add(enriched30m);
            if (completedCandles.size() > maxBars) {
                completedCandles.remove(0);
            }
            activeAccumulator = null;
            return true;
        }
        return false;
    }

    /**
     * Returns the latest 6-element Bollinger Band vector:
     * [bb15_middle, bb15_upper_1sd, bb15_lower_1sd, bb15_upper_2sd, bb15_lower_2sd, bb15_zscore].
     */
    public double[] latestBollingerBands() {
        return latestBandValues.clone();
    }

    public ChartCandle developingCandle() {
        return (activeAccumulator != null) ? activeAccumulator.snapshotWithIndicators(latestBandValues) : null;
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
        bollingerBands.reset();
        activeAccumulator = null;
        latestBandValues = new double[6];
    }
}
