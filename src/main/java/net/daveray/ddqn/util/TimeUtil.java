package net.daveray.ddqn.util;

import java.time.Instant;
import java.time.OffsetDateTime;
import java.time.ZoneId;
import java.time.ZonedDateTime;
import java.time.format.DateTimeFormatter;
import java.time.temporal.ChronoUnit;

public abstract class TimeUtil {
	public static final String AMERICA_NEW_YORK = "America/New_York";
	public static final ZoneId NY_ZONE = ZoneId.of(AMERICA_NEW_YORK);
	public static final DateTimeFormatter NY_ISO_FORMATTER = DateTimeFormatter.ISO_OFFSET_DATE_TIME;

	/**
	 * Subtract 5 minutes using Instant
	 * @param unixtime
	 * @return long 5 minutes earlier
	 */
	public static long get5mEarlier(long unixtime) {
		return Instant.from(
				Instant.ofEpochSecond(unixtime)
				.atZone(ZoneId.of(AMERICA_NEW_YORK))
				).minus(5, ChronoUnit.MINUTES)
				.getEpochSecond();
	}

	/**
	 * Instant.ofEpochSecond(1794459600).atZone(ZoneId.of("America/New_York"))
	 * Human readable timestamp from unixtime
	 * @param unixtime
	 * @return String timestamp
	 */
	public static String getTimestamp(long unixtime) {
		return Instant.ofEpochSecond(unixtime)
				.atZone(ZoneId.of(AMERICA_NEW_YORK))
				.format(NY_ISO_FORMATTER);
	}

	/**
	 * Parse any ISO-8601 timestamp back into Unix epoch seconds.
	 */
	public static long getUnixTimestamp(String timestamp) {
		return parseInstant(timestamp).getEpochSecond();
	}

	/**
	 * Parse any ISO-8601 timestamp ("...-05:00", "...-04:00", or "...Z") into a UTC
	 * Instant.
	 */
	public static Instant parseInstant(String timestamp) {
		return OffsetDateTime.parse(timestamp).toInstant();
	}


	/**
	 * Safely parses a timestamp string into an Instant, falling back to Instant.now()
	 * when null, blank, or unparseable.
	 * @deprecated not sure why this was added if not being used will remove 
	 */ 
	 @Deprecated
	public static Instant parseInstantOrNow(String rawTimestamp) {
		if (rawTimestamp == null || rawTimestamp.isBlank()) {
			return Instant.now();
		}
		try {
			return parseInstant(rawTimestamp);
		} catch (Exception e) {
			return Instant.now();
		}
	}

	/**
	 * Formats an Instant in America/New_York ISO-8601 offset format, returning fallback if null.
	 * @deprecated not sure why this was added if not being used will remove 
	 */
	 @Deprecated
	public static String formatNyTimestamp(Instant instant, String fallback) {
		if (instant == null) {
			return fallback != null ? fallback : "";
		}
		ZonedDateTime nyTime = instant.atZone(NY_ZONE);
		return nyTime.format(NY_ISO_FORMATTER);
	}

	/**
	 * Returns true when the given timestamp represents the final 1-minute bar
	 * completing a macro candle in America/New_York time (e.g. :04, :09, :14 for 5m
	 * bars).
	 */
	public static boolean isMacroBoundary(String rawTimestamp, int minutesPerMacroBar) {
		if (minutesPerMacroBar <= 1) {
			return true;
		}
		try {
			ZonedDateTime nyZdt = parseInstant(rawTimestamp).atZone(NY_ZONE);
			int minute = nyZdt.getMinute();
			return (minute % minutesPerMacroBar) == (minutesPerMacroBar - 1);
		} catch (Exception e) {
			return false;
		}
	}

	/**
	 * Truncates a parsed timestamp to the minute boundary.
	 */
	public static Instant parseMinuteBucket(String rawTimestamp) {
		return parseInstant(rawTimestamp).truncatedTo(ChronoUnit.MINUTES);
	}

}
