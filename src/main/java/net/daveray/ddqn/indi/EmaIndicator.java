package net.daveray.ddqn.indi;

import java.util.ArrayDeque;
import java.util.Deque;
import java.util.List;

import io.github.talib.Core;
import io.github.talib.OutRange;
import net.daveray.ddqn.env.RiskManagedMultiTimeframeMarketEnv.Bar1M;

/**
 * Exponential Moving Average (EMA) indicator via TA-Lib Core.ema.
 * Uses a generous rolling window in streaming mode so recursive EMA smoothing matches batch output.
 */
public class EmaIndicator implements TechnicalIndicator {

    private final int period;
    private final String indicatorId;
    private final List<String> columns;
    private final int historyCapacity;
    private final Deque<Double> closeWindow;

    public EmaIndicator(int period) {
        this.period = period;
        this.indicatorId = "ema_" + period;
        this.columns = List.of(this.indicatorId);
        this.historyCapacity = Math.max(300, period * 6);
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
        return period;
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

        double[] outEma = new double[n];
        OutRange range = Core.DEFAULT.ema(0, n - 1, close, period, outEma);

        for (int i = 0; i < range.count(); i++) {
            int barIdx = range.begIdx() + i;
            if (barIdx >= 0 && barIdx < n && Double.isFinite(outEma[i])) {
                result[barIdx][0] = outEma[i];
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

        double[] outEma = new double[n];
        OutRange range = Core.DEFAULT.ema(0, n - 1, close, period, outEma);
        if (range.count() <= 0) {
            return new double[]{latestBar.close};
        }
        double val = outEma[range.count() - 1];
        return new double[]{Double.isFinite(val) ? val : latestBar.close};
    }

    @Override
    public void reset() {
        closeWindow.clear();
    }
}
