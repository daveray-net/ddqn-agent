package net.daveray.ddqn.indi;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Locale;

import net.daveray.ddqn.env.RiskManagedMultiTimeframeMarketEnv.Bar1M;

/**
 * Orchestrates the 12 synchronized 1-minute technical indicators (14 scalar outputs)
 * defined in trade-indicator-settings.txt.
 * Handles batch array enrichment, incremental live streaming updates, CSV schema serialization,
 * and exposes ATR(14) for dynamic stop-loss/take-profit brackets.
 */
public class IndicatorManager {

    public static final int INDICATOR_COUNT = 14;
    public static final int ATR_14_INDEX = 4;

    private final List<TechnicalIndicator> indicators;
    private final List<String> allColumnNames;
    private double latestAtr14 = Double.NaN;

    public IndicatorManager() {
        List<TechnicalIndicator> list = new ArrayList<>(12);
        // 1-4: Stochastics (%D)
        list.add(new StochasticIndicator(9, 1, 3, "stoch_9_d"));
        list.add(new StochasticIndicator(14, 1, 3, "stoch_14_d"));
        list.add(new StochasticIndicator(40, 1, 4, "stoch_40_d"));
        list.add(new StochasticIndicator(60, 10, 10, "stoch_60_d"));
        // 5: ATR(14)
        list.add(new AtrIndicator(14));
        // 6-7: Session VWAP & NY Open AVWAP
        list.add(new SessionVwapIndicator());
        list.add(new AnchoredVwapIndicator());
        // 8: MACD(3, 10, 16) SMA oscillator & signal
        list.add(new MacdIndicator(3, 10, 16));
        // 9-11: Exponential Moving Averages (21, 42, 84)
        list.add(new EmaIndicator(21));
        list.add(new EmaIndicator(42));
        list.add(new EmaIndicator(84));
        // 12: Smoothed SMA (SMA 9 smoothed by SMA 21)
        list.add(new SmoothedSmaIndicator(9, 21));

        this.indicators = Collections.unmodifiableList(list);

        List<String> cols = new ArrayList<>(INDICATOR_COUNT);
        for (TechnicalIndicator ind : this.indicators) {
            cols.addAll(ind.columnNames());
        }
        this.allColumnNames = Collections.unmodifiableList(cols);
    }

    public List<String> columnNames() {
        return allColumnNames;
    }

    public int totalColumns() {
        return allColumnNames.size();
    }

    public double getLatestAtr14() {
        return latestAtr14;
    }

    public String csvHeaderSuffix() {
        return String.join(",", allColumnNames);
    }

    public String fullCsvHeader() {
        return "Timestamp,Open,High,Low,Close,Volume," + csvHeaderSuffix();
    }

    /**
     * Formats a 14-element indicator vector into a comma-separated CSV suffix.
     */
    public static String formatCsvValues(double[] values) {
        double[] safe = (values != null && values.length == INDICATOR_COUNT)
                ? values
                : new double[INDICATOR_COUNT];
        StringBuilder sb = new StringBuilder(140);
        for (int i = 0; i < INDICATOR_COUNT; i++) {
            if (i > 0) sb.append(',');
            double v = Double.isFinite(safe[i]) ? safe[i] : 0.0;
            sb.append(String.format(Locale.US, "%.4f", v));
        }
        return sb.toString();
    }

    /**
     * Computes all 14 indicator columns across a historical Bar1M array in batch mode
     * and returns a new array of enriched Bar1M instances.
     */
    public Bar1M[] enrichBars(Bar1M[] rawBars) {
        if (rawBars == null || rawBars.length == 0) {
            return rawBars;
        }
        int n = rawBars.length;
        double[][] matrix = new double[n][INDICATOR_COUNT];

        int colOffset = 0;
        for (TechnicalIndicator ind : indicators) {
            double[][] indOut = ind.computeBatch(rawBars);
            int width = ind.outputWidth();
            for (int r = 0; r < n; r++) {
                System.arraycopy(indOut[r], 0, matrix[r], colOffset, width);
            }
            colOffset += width;
        }

        Bar1M[] enriched = new Bar1M[n];
        for (int i = 0; i < n; i++) {
            Bar1M b = rawBars[i];
            enriched[i] = new Bar1M(b.timestamp, b.open, b.high, b.low, b.close, b.volume, matrix[i]);
        }
        this.latestAtr14 = matrix[n - 1][ATR_14_INDEX];
        return enriched;
    }

    /**
     * Updates all 12 indicators incrementally with a newly completed 1-minute bar
     * and returns an enriched Bar1M containing the 14 synchronized indicator values.
     */
    public Bar1M onNewBar(Bar1M rawBar) {
        if (rawBar == null) {
            return null;
        }
        double[] row = new double[INDICATOR_COUNT];
        int colOffset = 0;
        for (TechnicalIndicator ind : indicators) {
            double[] out = ind.updateStreaming(rawBar);
            System.arraycopy(out, 0, row, colOffset, out.length);
            colOffset += out.length;
        }
        this.latestAtr14 = row[ATR_14_INDEX];
        return new Bar1M(rawBar.timestamp, rawBar.open, rawBar.high, rawBar.low, rawBar.close, rawBar.volume, row);
    }

    /**
     * Seeds streaming indicator state from a historical tail slice (e.g., last 150 bars from CSV)
     * so live polling begins with warm EMA(84), Stoch(60), Session VWAP, and NY AVWAP buffers.
     */
    public void warmUpFromHistory(List<Bar1M> historyTail) {
        reset();
        if (historyTail == null || historyTail.isEmpty()) {
            return;
        }
        for (Bar1M bar : historyTail) {
            if (bar != null) {
                onNewBar(bar);
            }
        }
    }

    public void reset() {
        for (TechnicalIndicator ind : indicators) {
            ind.reset();
        }
        latestAtr14 = Double.NaN;
    }
}
