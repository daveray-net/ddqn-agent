package net.daveray.ddqn.indi;

import java.util.ArrayDeque;
import java.util.Deque;
import java.util.List;

import io.github.talib.Core;
import io.github.talib.OutRange;
import net.daveray.ddqn.env.RiskManagedMultiTimeframeMarketEnv.Bar1M;

/**
 * Double-Smoothed Simple Moving Average: SMA(basePeriod) smoothed by SMA(smoothingPeriod).
 * Configured per trade-indicator-settings.txt: SMA length 9, close, offset 0, smoothing length 21.
 */
public class SmoothedSmaIndicator implements TechnicalIndicator {

    private final int basePeriod;
    private final int smoothingPeriod;
    private final String indicatorId;
    private final List<String> columns;
    private final int historyCapacity;
    private final Deque<Double> closeWindow;

    public SmoothedSmaIndicator(int basePeriod, int smoothingPeriod) {
        this.basePeriod = basePeriod;
        this.smoothingPeriod = smoothingPeriod;
        this.indicatorId = String.format("sma_%d_smooth_%d", basePeriod, smoothingPeriod);
        this.columns = List.of(this.indicatorId);
        this.historyCapacity = basePeriod + smoothingPeriod + 16;
        this.closeWindow = new ArrayDeque<>(historyCapacity + 4);
    }

    @Override
    public String id() {
        return indicatorId;
    }

    @Override
    public List<String> columnNames() {
        return columns;
    }

    @Override
    public int warmupBars() {
        return basePeriod + smoothingPeriod - 1;
    }

    @Override
    public double[][] computeBatch(Bar1M[] bars) {
        int n = (bars == null) ? 0 : bars.length;
        double[][] result = new double[n][1];
        if (n == 0) {
            return result;
        }

        double[] close = new double[n];
        for (int i = 0; i < n; i++) {
            close[i] = bars[i].close;
            result[i][0] = bars[i].close;
        }

        double[] baseSma = new double[n];
        OutRange r1 = Core.DEFAULT.sma(0, n - 1, close, basePeriod, baseSma);
        if (r1.count() < smoothingPeriod) {
            return result;
        }

        double[] smoothed = new double[r1.count()];
        OutRange r2 = Core.DEFAULT.sma(0, r1.count() - 1, baseSma, smoothingPeriod, smoothed);

        int combinedOffset = r1.begIdx() + r2.begIdx();
        for (int i = 0; i < r2.count(); i++) {
            int barIdx = combinedOffset + i;
            if (barIdx >= 0 && barIdx < n && Double.isFinite(smoothed[i])) {
                result[barIdx][0] = smoothed[i];
            }
        }
        return result;
    }

    @Override
    public double[] updateStreaming(Bar1M latestBar) {
        if (latestBar == null) {
            return new double[]{0.0};
        }
        closeWindow.addLast(latestBar.close);
        while (closeWindow.size() > historyCapacity) {
            closeWindow.removeFirst();
        }

        int n = closeWindow.size();
        if (n < warmupBars()) {
            return new double[]{latestBar.close};
        }

        double[] close = new double[n];
        int idx = 0;
        for (double c : closeWindow) {
            close[idx++] = c;
        }

        double[] baseSma = new double[n];
        OutRange r1 = Core.DEFAULT.sma(0, n - 1, close, basePeriod, baseSma);
        if (r1.count() < smoothingPeriod) {
            return new double[]{latestBar.close};
        }

        double[] smoothed = new double[r1.count()];
        OutRange r2 = Core.DEFAULT.sma(0, r1.count() - 1, baseSma, smoothingPeriod, smoothed);
        if (r2.count() <= 0) {
            return new double[]{latestBar.close};
        }
        double val = smoothed[r2.count() - 1];
        return new double[]{Double.isFinite(val) ? val : latestBar.close};
    }

    @Override
    public void reset() {
        closeWindow.clear();
    }
}
