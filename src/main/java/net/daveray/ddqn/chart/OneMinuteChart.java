package net.daveray.ddqn.chart;

import java.util.ArrayList;
import java.util.List;

import net.daveray.ddqn.env.RiskManagedMultiTimeframeMarketEnv.Bar1M;

/**
 * 1-Minute Virtual Chart holding base 1-minute bars and their synchronized 14-value indicator vectors.
 */
public class OneMinuteChart implements MarketChart {

    private final int maxBars;
    private final List<ChartCandle> candles;

    public OneMinuteChart() {
        this(20_000);
    }

    public OneMinuteChart(int maxBars) {
        this.maxBars = Math.max(500, maxBars);
        this.candles = new ArrayList<>(Math.min(this.maxBars, 8192));
    }

    @Override
    public Timeframe timeframe() {
        return Timeframe.M1;
    }

    @Override
    public boolean ingestMinuteBar(Bar1M bar) {
        if (bar == null) {
            return false;
        }
        candles.add(ChartCandle.fromBar1M(bar));
        if (candles.size() > maxBars) {
            candles.remove(0);
        }
        return true;
    }

    @Override
    public int size() {
        return candles.size();
    }

    @Override
    public ChartCandle getBar(int index) {
        return candles.get(index);
    }

    @Override
    public List<ChartCandle> getLookback(int count) {
        return ChartCandle.tail(candles, count);
    }

    @Override
    public void reset() {
        candles.clear();
    }
}
