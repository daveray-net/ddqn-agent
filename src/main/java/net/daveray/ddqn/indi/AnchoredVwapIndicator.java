package net.daveray.ddqn.indi;

import java.time.LocalDate;
import java.time.LocalTime;
import java.time.ZonedDateTime;
import java.util.List;

import net.daveray.ddqn.env.RiskManagedMultiTimeframeMarketEnv.Bar1M;
import net.daveray.ddqn.util.TimeUtil;

/**
 * Anchored Volume-Weighted Average Price (AVWAP: Close ny-session-open).
 * Anchors at 09:30 America/New_York (RTH open) each trading day and accumulates
 * across RTH and overnight Globex until the next 09:30 ET NY open.
 */
public class AnchoredVwapIndicator implements TechnicalIndicator {

    private static final LocalTime NY_RTH_OPEN = LocalTime.of(9, 30);
    private static final List<String> COLUMNS = List.of("avwap_ny_open");

    private LocalDate currentAnchorDate = null;
    private double cumulativePv = 0.0;
    private double cumulativeVol = 0.0;
    private double lastAvwap = Double.NaN;

    @Override
    public String id() {
        return "avwap_ny_open";
    }

    @Override
    public List<String> columnNames() {
        return COLUMNS;
    }

    @Override
    public int warmupBars() {
        return 1;
    }

    @Override
    public double[][] computeBatch(Bar1M[] bars) {
        reset();
        int n = (bars == null) ? 0 : bars.length;
        double[][] result = new double[n][1];
        for (int i = 0; i < n; i++) {
            result[i][0] = updateStreaming(bars[i])[0];
        }
        return result;
    }

    @Override
    public double[] updateStreaming(Bar1M latestBar) {
        if (latestBar == null) {
            return new double[]{Double.isFinite(lastAvwap) ? lastAvwap : 0.0};
        }

        LocalDate anchorKey = resolveNyAnchorDate(latestBar.timestamp);
        if (anchorKey != null && !anchorKey.equals(currentAnchorDate)) {
            currentAnchorDate = anchorKey;
            cumulativePv = 0.0;
            cumulativeVol = 0.0;
        }

        double vol = (latestBar.volume > 0L) ? (double) latestBar.volume : 1.0;
        cumulativePv += latestBar.close * vol;
        cumulativeVol += vol;

        lastAvwap = (cumulativeVol > 0.0) ? (cumulativePv / cumulativeVol) : latestBar.close;
        return new double[]{lastAvwap};
    }

    @Override
    public void reset() {
        currentAnchorDate = null;
        cumulativePv = 0.0;
        cumulativeVol = 0.0;
        lastAvwap = Double.NaN;
    }

    private static LocalDate resolveNyAnchorDate(String rawTimestamp) {
        if (rawTimestamp == null || rawTimestamp.isBlank()) {
            return null;
        }
        try {
            ZonedDateTime nyZdt = TimeUtil.parseInstant(rawTimestamp).atZone(TimeUtil.NY_ZONE);
            LocalDate date = nyZdt.toLocalDate();
            LocalTime time = nyZdt.toLocalTime();
            // Prior to 09:30 ET, continue accumulating from the previous day's 09:30 ET anchor
            return time.isBefore(NY_RTH_OPEN) ? date.minusDays(1) : date;
        } catch (Exception e) {
            return null;
        }
    }
}
