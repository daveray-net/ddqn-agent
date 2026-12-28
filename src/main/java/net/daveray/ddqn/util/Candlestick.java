package net.daveray.ddqn.util;

import java.util.Locale;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import net.daveray.ddqn.indi.IndicatorManager;

@JsonIgnoreProperties(ignoreUnknown = true)
public record Candlestick(
        String timestamp,
        double open,
        double high,
        double low,
        double close,
        long volume
) {
    public String toCsvRow() {
        return String.format(Locale.US, "%s,%.2f,%.2f,%.2f,%.2f,%d",
                timestamp, open, high, low, close, volume);
    }

    public String toCsvRow(double[] indicatorValues) {
        return toCsvRow() + "," + IndicatorManager.formatCsvValues(indicatorValues);
    }
}
