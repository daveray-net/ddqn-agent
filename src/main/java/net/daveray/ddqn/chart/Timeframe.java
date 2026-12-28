package net.daveray.ddqn.chart;

import java.time.LocalDate;
import java.time.LocalTime;
import java.time.ZonedDateTime;

import net.daveray.ddqn.util.TimeUtil;

/**
 * Supported virtual chart timeframes with New York (America/New_York) session and bar boundary helpers.
 */
public enum Timeframe {
    M1(1, "1m"),
    M5(5, "5m"),
    M30(30, "30m"),
    D1(1440, "Daily");

    private static final LocalTime GLOBEX_SESSION_START = LocalTime.of(18, 0);

    private final int minutes;
    private final String label;

    Timeframe(int minutes, String label) {
        this.minutes = minutes;
        this.label = label;
    }

    public int minutes() {
        return minutes;
    }

    public String label() {
        return label;
    }

    /**
     * Returns true when a 1-minute bar timestamp completes an intraday macro candle
     * (e.g., :04, :09, ... for M5; :29, :59 for M30).
     */
    public boolean isIntradayCloseBoundary(String rawTimestamp) {
        if (this == M1) {
            return true;
        }
        if (this == D1 || rawTimestamp == null || rawTimestamp.isBlank()) {
            return false;
        }
        try {
            ZonedDateTime nyZdt = TimeUtil.parseInstant(rawTimestamp).atZone(TimeUtil.NY_ZONE);
            int minute = nyZdt.getMinute();
            return (minute % minutes) == (minutes - 1);
        } catch (Exception e) {
            return false;
        }
    }

    /**
     * Resolves the CME Globex session date (18:00 America/New_York rollover) for Daily aggregation.
     */
    public static LocalDate resolveGlobexSessionDate(String rawTimestamp) {
        if (rawTimestamp == null || rawTimestamp.isBlank()) {
            return null;
        }
        try {
            ZonedDateTime nyZdt = TimeUtil.parseInstant(rawTimestamp).atZone(TimeUtil.NY_ZONE);
            LocalDate date = nyZdt.toLocalDate();
            LocalTime time = nyZdt.toLocalTime();
            return !time.isBefore(GLOBEX_SESSION_START) ? date.plusDays(1) : date;
        } catch (Exception e) {
            return null;
        }
    }
}
