package net.daveray.ddqn.data;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import java.io.FileWriter;
import java.io.IOException;
import java.io.PrintWriter;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import net.daveray.ddqn.env.RiskManagedMultiTimeframeMarketEnv.Bar1M;
import net.daveray.ddqn.stats.TradingStatsTracker;
import net.daveray.ddqn.util.Candlestick;
import net.daveray.ddqn.util.TimeUtil;

/**
 * High-speed file-backed feed adapter implementing LiveMarketFeed.
 * Automatically downloads and caches historical data from Yahoo Finance if the
 * local CSV is missing.
 */
public class CsvFileFeedAdapter implements LiveMarketFeed {
	private final String csvPath;
	private final String tickerSymbol;
	private final boolean appendMode;
	private Bar1M[] cachedBars;
	private int currentIndex = 0;
	private TradingStatsTracker statsTracker;

	public CsvFileFeedAdapter(String csvPath, String tickerSymbol, boolean appendMode) {
		this.csvPath = csvPath;
		this.tickerSymbol = tickerSymbol;
		this.appendMode = appendMode;
	}

	
    @Override
    public void connect() throws Exception {
        File file = new File(csvPath);
        Instant lastInstant = null;

        if (!appendMode) {
            if (!file.exists()) {
                throw new IOException("Fatal: Backtest data lake file not found at " + csvPath
                        + ". Please run with '--append true' to initialize it.");
            }
            System.out.println("[FILE FEED] Operating in strict OFFLINE mode. Skipping network checks.");
            this.cachedBars = MarketDataParser.loadCsvData(csvPath, true);
            System.out.printf("[FILE FEED] Successfully loaded %d bars from local disk cache.%n", cachedBars.length);
            this.currentIndex = 0;
            return;
        }

        // Check the final line to extract the last known ISO string
        if (file.exists() && file.length() > 50) {
            try (BufferedReader reader = new BufferedReader(new FileReader(file))) {
                String line;
                String lastLine = null;
                while ((line = reader.readLine()) != null) {
                    if (!line.trim().isEmpty()) {
                        lastLine = line;
                    }
                }
                if (lastLine != null && !lastLine.startsWith("Timestamp")) {
                    String[] tokens = lastLine.split(",");
                    lastInstant = TimeUtil.parseInstant(tokens[0]);
                }
            }
        }

        Instant now = Instant.now();

        if (lastInstant == null) {
            System.out.printf("[FILE FEED] Initializing full lookback baseline for %s...%n", tickerSymbol);
            YFinanceClient client = new YFinanceClient();
            List<Candlestick> fetchedCandles = client.get1MinBars(tickerSymbol, 0, true);

            if (file.getParentFile() != null) {
                file.getParentFile().mkdirs();
            }

            try (PrintWriter writer = new PrintWriter(new FileWriter(file))) {
                writer.println("Timestamp,Open,High,Low,Close,Volume");
                for (Candlestick candle : fetchedCandles) {
                	writer.printf(java.util.Locale.US, "%s,%.2f,%.2f,%.2f,%.2f,%d%n",
                            candle.timestamp(),
                            candle.open(),
                            candle.high(),
                            candle.low(),
                            candle.close(),
                            candle.volume());
                }
            }
            System.out.printf("[FILE FEED] Successfully cached %d bars to %s%n", fetchedCandles.size(), csvPath);

        } else if (now.isAfter(lastInstant)) {
            long missingSeconds = now.getEpochSecond() - lastInstant.getEpochSecond();
            int missingMinutes = (int) (missingSeconds / 60L);

            // Time Gate: Only hit Yahoo if a meaningful gap has accumulated (more than 1 hour)
            if (missingMinutes >= 60) {
                System.out.println("[FILE FEED] Append switch active. Syncing missing bars from Yahoo Finance...");

                try {
                    YFinanceClient client = new YFinanceClient();
                    List<Candlestick> appendBars = client.get1MinBars(tickerSymbol, lastInstant.getEpochSecond());

                    if (appendBars != null && !appendBars.isEmpty()) {
                        try (PrintWriter writer = new PrintWriter(new FileWriter(file, true))) {
                            for (Candlestick candle : appendBars) {
                                Instant candleTime = TimeUtil.parseInstant(candle.timestamp());
                                if (candleTime.isAfter(lastInstant)) {
                                	writer.printf(java.util.Locale.US, "%s,%.2f,%.2f,%.2f,%.2f,%d%n",
                                            candle.timestamp(),
                                            candle.open(),
                                            candle.high(),
                                            candle.low(),
                                            candle.close(),
                                            candle.volume());
                                }
                            }
                        }
                        System.out.println("[FILE FEED] Append complete. Data lake expanded successfully.");
                    }
                } catch (Exception e) {
                    System.err.println("[WARNING] Could not append data (Market likely closed): " + e.getMessage());
                }
            } else {
                System.out.println("[FILE FEED] Cache is fresh (less than 1 hour old). Skipping network append pass.");
            }

        } else {
            System.out.println("[FILE FEED] Local cache timestamp is ahead of current clock (UTC drift). Skipping network append pass.");
        }

        // Load and parse the historical CSV into memory
        this.cachedBars = MarketDataParser.loadCsvData(csvPath, true);
        System.out.printf("[FILE FEED] Loaded %d bars from %s for high-speed backtesting.%n", cachedBars.length, csvPath);
        this.currentIndex = 0;
    }


	@Override
	public List<Bar1M> fetchHistoricalLookback(String symbol, int lookbackMinutes) throws Exception {
		if (currentIndex + lookbackMinutes > cachedBars.length) {
			currentIndex = 0; // Reset if bounds exceeded
		}
		List<Bar1M> lookback = Arrays.asList(cachedBars).subList(currentIndex, currentIndex + lookbackMinutes);
		currentIndex += lookbackMinutes;
		return new ArrayList<>(lookback);
	}

	@Override
	public Bar1M pollLatestMinuteBar(String symbol) throws Exception {
		if (currentIndex >= cachedBars.length) {
			throw new IllegalStateException("End of file stream reached.");
		}
		return cachedBars[currentIndex++];
	}

	@Override
	public void setStatsTracker(TradingStatsTracker statsTracker) {
		this.statsTracker = statsTracker;
	}

    @Override
    public void executeMarketOrder(String accountId, String symbol, int side, int quantity) throws Exception {
        // Simulated paper trade execution hook for backtesting stats tracking
    }

	public boolean hasMoreBars() {
		return cachedBars != null && currentIndex < cachedBars.length;
	}

	/**
	 * Exposes the full parsed file stream array for high-speed backtest indexing.
	 * This allows the environment's unrolling logic to view the entire timeline
	 * without advancing the active streaming index pointer. as a standard Java List
	 * to preserve the array conversion style in the harness.
	 */
	public List<Bar1M> getAllCachedBars() {
		return java.util.Arrays.asList(this.cachedBars);
	}

	public void resetStream() {
		this.currentIndex = 0;
	}
}
