package net.daveray.ddqn.indi;

import java.time.LocalDate;
import java.time.LocalTime;
import java.time.ZonedDateTime;
import java.util.List;

import net.daveray.ddqn.env.RiskManagedMultiTimeframeMarketEnv.Bar1M;
import net.daveray.ddqn.util.TimeUtil;

/**
 * Session Volume-Weighted Average Price (VWAP: Close Session).
 * Accumulates Sum(Close * Volume) / Sum(Volume) and resets cleanly at the
 * CME Globex session boundary (18:00 America/New_York).
 */
public class SessionVwapIndicator implements TechnicalIndicator {

    private static final LocalTime GLOBEX_SESSION_START = LocalTime.of(18, 0);
    private static final List<String> COLUMNS = List.of("vwap_session");

    private LocalDate currentSessionDate = null;
    private double cumulativePv = 0.0;
    private double cumulativeVol = 0.0;
    private double lastVwap = Double.NaN;

    @Override
    public String id() {
        return "vwap_session";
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
            return new double[]{Double.isFinite(lastVwap) ? lastVwap : 0.0};
        }

        LocalDate sessionKey = resolveGlobexSessionDate(latestBar.timestamp);
        if (sessionKey != null && !sessionKey.equals(currentSessionDate)) {
            currentSessionDate = sessionKey;
            cumulativePv = 0.0;
            cumulativeVol = 0.0;
        }

        double vol = (latestBar.volume > 0L) ? (double) latestBar.volume : 1.0;
        cumulativePv += latestBar.close * vol;
        cumulativeVol += vol;

        lastVwap = (cumulativeVol > 0.0) ? (cumulativePv / cumulativeVol) : latestBar.close;
        return new double[]{lastVwap};
    }

    @Override
    public void reset() {
        currentSessionDate = null;
        cumulativePv = 0.0;
        cumulativeVol = 0.0;
        lastVwap = Double.NaN;
    }

    private static LocalDate resolveGlobexSessionDate(String rawTimestamp) {
        if (rawTimestamp == null || rawTimestamp.isBlank()) {
            return null;
        }
        try {
            ZonedDateTime nyZdt = TimeUtil.parseInstant(rawTimestamp).atZone(TimeUtil.NY_ZONE);
            LocalDate date = nyZdt.toLocalDate();
            LocalTime time = nyZdt.toLocalTime();
            // Bars at or after 18:00 ET belong to the next calendar day's CME Globex session
            return !time.isBefore(GLOBEX_SESSION_START) ? date.plusDays(1) : date;
        } catch (Exception e) {
            return null;
        }
    }
}
