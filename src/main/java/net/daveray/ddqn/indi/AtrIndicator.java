package net.daveray.ddqn.indi;

import java.util.ArrayDeque;
import java.util.Deque;
import java.util.List;

import io.github.talib.Core;
import io.github.talib.OutRange;
import net.daveray.ddqn.env.RiskManagedMultiTimeframeMarketEnv.Bar1M;

/**
 * Average True Range (ATR) indicator via TA-Lib Core.atr.
 * Uses a 250-bar rolling warmup buffer in streaming mode so Wilder smoothing matches batch values.
 */
public class AtrIndicator implements TechnicalIndicator {

    private final int period;
    private final String indicatorId;
    private final List<String> columns;
    private final int historyCapacity;
    private final Deque<Bar1M> window;

    public AtrIndicator(int period) {
        this.period = period;
        this.indicatorId = "atr_" + period;
        this.columns = List.of(this.indicatorId);
        this.historyCapacity = Math.max(250, period * 15);
        this.window = new ArrayDeque<>(historyCapacity + 4);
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
        return period + 1;
    }

    @Override
    public double[][] computeBatch(Bar1M[] bars) {
        int n = (bars == null) ? 0 : bars.length;
        double[][] result = new double[n][1];
        if (n == 0) {
            return result;
        }

        double[] high = new double[n];
        double[] low = new double[n];
        double[] close = new double[n];
        for (int i = 0; i < n; i++) {
            high[i] = bars[i].high;
            low[i] = bars[i].low;
            close[i] = bars[i].close;
            result[i][0] = Math.max(0.25, bars[i].high - bars[i].low);
        }

        double[] outAtr = new double[n];
        OutRange range = Core.DEFAULT.atr(0, n - 1, high, low, close, period, outAtr);

        // Backfill pre-warmup bars with first valid ATR so early steps never see 0.0 ATR
        double firstValid = (range.count() > 0 && Double.isFinite(outAtr[0])) ? outAtr[0] : result[0][0];
        for (int i = 0; i < range.begIdx() && i < n; i++) {
            result[i][0] = firstValid;
        }
        for (int i = 0; i < range.count(); i++) {
            int barIdx = range.begIdx() + i;
            if (barIdx >= 0 && barIdx < n) {
                result[barIdx][0] = Double.isFinite(outAtr[i]) ? outAtr[i] : firstValid;
            }
        }
        return result;
    }

    @Override
    public double[] updateStreaming(Bar1M latestBar) {
        if (latestBar == null) {
            return new double[]{0.25};
        }
        window.addLast(latestBar);
        while (window.size() > historyCapacity) {
            window.removeFirst();
        }

        int n = window.size();
        double fallback = Math.max(0.25, latestBar.high - latestBar.low);
        if (n < warmupBars()) {
            return new double[]{fallback};
        }

        double[] high = new double[n];
        double[] low = new double[n];
        double[] close = new double[n];
        int idx = 0;
        for (Bar1M b : window) {
            high[idx] = b.high;
            low[idx] = b.low;
            close[idx] = b.close;
            idx++;
        }

        double[] outAtr = new double[n];
        OutRange range = Core.DEFAULT.atr(0, n - 1, high, low, close, period, outAtr);
        if (range.count() <= 0) {
            return new double[]{fallback};
        }
        double val = outAtr[range.count() - 1];
        return new double[]{Double.isFinite(val) ? val : fallback};
    }

    @Override
    public void reset() {
        window.clear();
    }
}
