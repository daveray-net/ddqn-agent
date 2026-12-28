package net.daveray.ddqn.indi;

import java.util.ArrayDeque;
import java.util.Deque;
import java.util.List;

import io.github.talib.Core;
import io.github.talib.MAType;
import io.github.talib.OutRange;
import net.daveray.ddqn.env.RiskManagedMultiTimeframeMarketEnv.Bar1M;

/**
 * Combined Bollinger Bands indicator for the 30-minute chart:
 * BB1 (length=15, mult=1.0, SMA) + BB2 (length=15, mult=2.0, SMA).
 * Computes 15-SMA and 1-sigma bands in a single TA-Lib Core.bbands call, then derives
 * outer 2-sigma bands and standardized Z-score in O(1).
 *
 * Emits 6 values: [bb15_middle, bb15_upper_1sd, bb15_lower_1sd, bb15_upper_2sd, bb15_lower_2sd, bb15_zscore].
 */
public class BollingerBandsIndicator implements TechnicalIndicator {

    private static final List<String> COLUMNS = List.of(
            "bb15_middle",
            "bb15_upper_1sd",
            "bb15_lower_1sd",
            "bb15_upper_2sd",
            "bb15_lower_2sd",
            "bb15_zscore"
    );

    private final int period;
    private final double innerMult;
    private final double outerMult;
    private final Deque<Double> closeWindow;

    public BollingerBandsIndicator() {
        this(15, 1.0, 2.0);
    }

    public BollingerBandsIndicator(int period, double innerMult, double outerMult) {
        this.period = period;
        this.innerMult = innerMult;
        this.outerMult = outerMult;
        this.closeWindow = new ArrayDeque<>(period + 8);
    }

    @Override
    public String id() {
        return String.format("bb_%d_1sd_2sd_sma", period);
    }

    @Override
    public List<String> columnNames() {
        return COLUMNS;
    }

    @Override
    public int warmupBars() {
        return period;
    }

    @Override
    public double[][] computeBatch(Bar1M[] bars) {
        int n = (bars == null) ? 0 : bars.length;
        double[][] result = new double[n][6];
        if (n == 0) {
            return result;
        }

        double[] close = new double[n];
        for (int i = 0; i < n; i++) {
            double c = bars[i].close;
            close[i] = c;
            result[i] = new double[]{c, c, c, c, c, 0.0};
        }

        double[] upper1 = new double[n];
        double[] middle = new double[n];
        double[] lower1 = new double[n];

        OutRange range = Core.DEFAULT.bbands(
                0, n - 1, close,
                period, innerMult, innerMult, MAType.SMA,
                upper1, middle, lower1
        );

        for (int i = 0; i < range.count(); i++) {
            int barIdx = range.begIdx() + i;
            if (barIdx >= 0 && barIdx < n) {
                result[barIdx] = buildBandVector(close[barIdx], middle[i], upper1[i], lower1[i]);
            }
        }
        return result;
    }

    @Override
    public double[] updateStreaming(Bar1M latestBar) {
        if (latestBar == null) {
            return new double[]{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        }
        closeWindow.addLast(latestBar.close);
        while (closeWindow.size() > period + 4) {
            closeWindow.removeFirst();
        }

        int n = closeWindow.size();
        double c = latestBar.close;
        if (n < period) {
            return new double[]{c, c, c, c, c, 0.0};
        }

        double[] close = new double[n];
        int idx = 0;
        for (double val : closeWindow) {
            close[idx++] = val;
        }

        double[] upper1 = new double[n];
        double[] middle = new double[n];
        double[] lower1 = new double[n];

        OutRange range = Core.DEFAULT.bbands(
                0, n - 1, close,
                period, innerMult, innerMult, MAType.SMA,
                upper1, middle, lower1
        );

        if (range.count() <= 0) {
            return new double[]{c, c, c, c, c, 0.0};
        }
        int last = range.count() - 1;
        return buildBandVector(c, middle[last], upper1[last], lower1[last]);
    }

    private double[] buildBandVector(double closePrice, double mid, double up1, double low1) {
        if (!Double.isFinite(mid) || !Double.isFinite(up1) || !Double.isFinite(low1)) {
            return new double[]{closePrice, closePrice, closePrice, closePrice, closePrice, 0.0};
        }
        double oneSigma = (up1 - mid) / innerMult;
        double up2 = mid + (outerMult * oneSigma);
        double low2 = mid - (outerMult * oneSigma);
        double zScore = (oneSigma > 1e-6) ? ((closePrice - mid) / oneSigma) : 0.0;
        return new double[]{mid, up1, low1, up2, low2, zScore};
    }

    @Override
    public void reset() {
        closeWindow.clear();
    }
}
