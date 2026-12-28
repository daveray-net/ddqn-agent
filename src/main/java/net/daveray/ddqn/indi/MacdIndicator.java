package net.daveray.ddqn.indi;

import java.util.ArrayDeque;
import java.util.Deque;
import java.util.List;

import io.github.talib.Core;
import io.github.talib.MAType;
import io.github.talib.OutRange;
import net.daveray.ddqn.env.RiskManagedMultiTimeframeMarketEnv.Bar1M;

/**
 * MACD indicator configured per trade-indicator-settings.txt:
 * fast=3 (SMA), slow=10 (SMA), signal=16 (SMA), source=Close.
 * Emits [macd_line, macd_signal, macd_hist].
 */
public class MacdIndicator implements TechnicalIndicator {

    private static final List<String> COLUMNS = List.of("macd_line", "macd_signal", "macd_hist");

    private final int fastPeriod;
    private final int slowPeriod;
    private final int signalPeriod;
    private final int historyCapacity;
    private final Deque<Double> closeWindow;

    public MacdIndicator(int fastPeriod, int slowPeriod, int signalPeriod) {
        this.fastPeriod = fastPeriod;
        this.slowPeriod = slowPeriod;
        this.signalPeriod = signalPeriod;
        this.historyCapacity = slowPeriod + signalPeriod + 32;
        this.closeWindow = new ArrayDeque<>(historyCapacity + 4);
    }

    @Override
    public String id() {
        return String.format("macd_%d_%d_%d_sma", fastPeriod, slowPeriod, signalPeriod);
    }

    @Override
    public List<String> columnNames() {
        return COLUMNS;
    }

    @Override
    public int warmupBars() {
        return slowPeriod + signalPeriod;
    }

    @Override
    public double[][] computeBatch(Bar1M[] bars) {
        int n = (bars == null) ? 0 : bars.length;
        double[][] result = new double[n][3];
        if (n == 0) {
            return result;
        }

        double[] close = new double[n];
        for (int i = 0; i < n; i++) {
            close[i] = bars[i].close;
        }

        double[] outMacd = new double[n];
        double[] outSignal = new double[n];
        double[] outHist = new double[n];

        OutRange range = Core.DEFAULT.macdext(
                0, n - 1, close,
                fastPeriod, MAType.SMA,
                slowPeriod, MAType.SMA,
                signalPeriod, MAType.SMA,
                outMacd, outSignal, outHist
        );

        for (int i = 0; i < range.count(); i++) {
            int barIdx = range.begIdx() + i;
            if (barIdx >= 0 && barIdx < n) {
                result[barIdx][0] = Double.isFinite(outMacd[i]) ? outMacd[i] : 0.0;
                result[barIdx][1] = Double.isFinite(outSignal[i]) ? outSignal[i] : 0.0;
                result[barIdx][2] = Double.isFinite(outHist[i]) ? outHist[i] : 0.0;
            }
        }
        return result;
    }

    @Override
    public double[] updateStreaming(Bar1M latestBar) {
        if (latestBar == null) {
            return new double[]{0.0, 0.0, 0.0};
        }
        closeWindow.addLast(latestBar.close);
        while (closeWindow.size() > historyCapacity) {
            closeWindow.removeFirst();
        }

        int n = closeWindow.size();
        if (n < warmupBars()) {
            return new double[]{0.0, 0.0, 0.0};
        }

        double[] close = new double[n];
        int idx = 0;
        for (double c : closeWindow) {
            close[idx++] = c;
        }

        double[] outMacd = new double[n];
        double[] outSignal = new double[n];
        double[] outHist = new double[n];

        OutRange range = Core.DEFAULT.macdext(
                0, n - 1, close,
                fastPeriod, MAType.SMA,
                slowPeriod, MAType.SMA,
                signalPeriod, MAType.SMA,
                outMacd, outSignal, outHist
        );

        if (range.count() <= 0) {
            return new double[]{0.0, 0.0, 0.0};
        }
        int last = range.count() - 1;
        return new double[]{
                Double.isFinite(outMacd[last]) ? outMacd[last] : 0.0,
                Double.isFinite(outSignal[last]) ? outSignal[last] : 0.0,
                Double.isFinite(outHist[last]) ? outHist[last] : 0.0
        };
    }

    @Override
    public void reset() {
        closeWindow.clear();
    }
}
