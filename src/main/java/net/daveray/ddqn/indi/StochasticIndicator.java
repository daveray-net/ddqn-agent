package net.daveray.ddqn.indi;

import java.util.ArrayDeque;
import java.util.Deque;
import java.util.List;

import io.github.talib.Core;
import io.github.talib.MAType;
import io.github.talib.OutRange;
import net.daveray.ddqn.env.RiskManagedMultiTimeframeMarketEnv.Bar1M;

/**
 * Stochastic Oscillator emitting %D (SlowD) via TA-Lib Core.stoch.
 * Supports %K length, %K smoothing (SlowK SMA), and %D smoothing (SlowD SMA).
 */
public class StochasticIndicator implements TechnicalIndicator {

    private static final double NEUTRAL_STOCH = 50.0;

    private final int fastKPeriod;
    private final int slowKPeriod;
    private final int slowDPeriod;
    private final String indicatorId;
    private final List<String> columns;
    private final int historyCapacity;
    private final Deque<Bar1M> window;

    public StochasticIndicator(int fastKPeriod, int slowKPeriod, int slowDPeriod, String columnName) {
        this.fastKPeriod = fastKPeriod;
        this.slowKPeriod = slowKPeriod;
        this.slowDPeriod = slowDPeriod;
        this.indicatorId = String.format("stoch_%d_%d_%d", fastKPeriod, slowKPeriod, slowDPeriod);
        this.columns = List.of(columnName);
        this.historyCapacity = fastKPeriod + slowKPeriod + slowDPeriod + 32;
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
        return fastKPeriod + slowKPeriod + slowDPeriod;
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
            result[i][0] = NEUTRAL_STOCH;
        }

        double[] outSlowK = new double[n];
        double[] outSlowD = new double[n];
        OutRange range = Core.DEFAULT.stoch(
                0, n - 1, high, low, close,
                fastKPeriod, slowKPeriod, MAType.SMA,
                slowDPeriod, MAType.SMA,
                outSlowK, outSlowD
        );

        for (int i = 0; i < range.count(); i++) {
            int barIdx = range.begIdx() + i;
            if (barIdx >= 0 && barIdx < n) {
                result[barIdx][0] = Double.isFinite(outSlowD[i]) ? outSlowD[i] : NEUTRAL_STOCH;
            }
        }
        return result;
    }

    @Override
    public double[] updateStreaming(Bar1M latestBar) {
        if (latestBar == null) {
            return new double[]{NEUTRAL_STOCH};
        }
        window.addLast(latestBar);
        while (window.size() > historyCapacity) {
            window.removeFirst();
        }

        int n = window.size();
        if (n < warmupBars()) {
            return new double[]{NEUTRAL_STOCH};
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

        double[] outSlowK = new double[n];
        double[] outSlowD = new double[n];
        OutRange range = Core.DEFAULT.stoch(
                0, n - 1, high, low, close,
                fastKPeriod, slowKPeriod, MAType.SMA,
                slowDPeriod, MAType.SMA,
                outSlowK, outSlowD
        );

        if (range.count() <= 0) {
            return new double[]{NEUTRAL_STOCH};
        }
        double val = outSlowD[range.count() - 1];
        return new double[]{Double.isFinite(val) ? val : NEUTRAL_STOCH};
    }

    @Override
    public void reset() {
        window.clear();
    }
}
