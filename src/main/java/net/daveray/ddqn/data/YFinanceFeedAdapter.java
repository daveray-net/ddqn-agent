package net.daveray.ddqn.data;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import java.io.FileWriter;
import java.io.PrintWriter;
import java.time.Instant;
import java.time.temporal.ChronoUnit;
import java.util.List;
import java.util.logging.Logger;

import net.daveray.ddqn.env.RiskManagedMultiTimeframeMarketEnv.Bar1M;
import net.daveray.ddqn.stats.TradingStatsTracker;
import net.daveray.ddqn.util.CandleHelper;
import net.daveray.ddqn.util.Candlestick;
import net.daveray.ddqn.util.TimeUtil;

/**
 * Production-Grade Live Yahoo Finance Feed Adapter.
 * Replaces fake mock data with true REST queries and handles local paper trade accounting.
 * Fixes heavy URL polling lag and dynamically grows the historical CSV cache file mid-run.
 * Harvests real-time ticks and appends new data onto your historical lake file 
 * using the active data stream, avoiding redundant network queries.
 * Tracks marketplace timelines cleanly using an active memory class handle,
 * completely neutralizing race-condition traps from future timestamp boundaries.
 */
public class YFinanceFeedAdapter implements LiveMarketFeed {
	static final Logger logger = Logger.getLogger(YFinanceFeedAdapter.class.getName());
    private final YFinanceClient client;
    private TradingStatsTracker statsTracker;
    
    // File Target Cache Contexts
    private final String csvPath = "data/NQ_1M_Historical.csv";
    private final String csv5mPath = "data/NQ_5M_Historical.csv";
    private Instant lastLoggedFileInstant = null;
    private Instant lastLogged5mInstant = null;
    private Bar1M lastCurrentBar = null;
    // Real-time execution trackers
    private double liveEntryPrice = 0.0;
    private int activePositionSide = -1; // -1 = Flat, 0 = Long, 1 = Short
    private double lastKnownMarkPrice = 0.0;

    public YFinanceFeedAdapter() {
        this.client = new YFinanceClient();
    }

    @Override
    public void setStatsTracker(TradingStatsTracker statsTracker) {
        this.statsTracker = statsTracker;
    }

    @Override
    public void connect() throws Exception {
        logger.info("[YFINANCE] Connection established. Live REST sandbox pipeline active.");
        refreshFileBoundaryLock();
    }

    @Override
    public List<Bar1M> fetchHistoricalLookback(String symbol, int lookbackMinutes) throws Exception {
        logger.fine(String.format("ENTERING > fetchHistoricalLookback symbol=%s , lookbackMinutes=%s", 
        												symbol, lookbackMinutes) );

        List<Candlestick> rawCandles = client.get1MinBars(symbol, 0, true);
        if (rawCandles != null && !rawCandles.isEmpty()) {
            appendHistoryFile(rawCandles);

            List<Bar1M> bars = rawCandles.stream()
                    .map(CandleHelper::fromCandlestick)
                    .toList();

            this.lastCurrentBar = bars.get(bars.size() - 1);
            this.lastKnownMarkPrice = this.lastCurrentBar.close;

            logger.fine(String.format(
                    "EXITING > fetchHistoricalLookback > count=%d, lastCurrentBar=%s, lastKnownMarkPrice=%s",
                    bars.size(), lastCurrentBar, lastKnownMarkPrice));
            
            return bars;
        }

        logger.warning("fetchHistoricalLookback returned 0 bars for " + symbol);
        return List.of();
    }


    @Override
    public Bar1M pollLatestMinuteBar(String symbol) throws Exception {
        refreshFileBoundaryLock();

        Instant now = Instant.now();

        // Safety guardrail if no history file exists yet
        if (this.lastLoggedFileInstant == null) {
            this.lastLoggedFileInstant = now.minus(1, ChronoUnit.MINUTES).truncatedTo(ChronoUnit.MINUTES);
            logger.fine(() -> "Initialized blank lastLoggedFileInstant=" + this.lastLoggedFileInstant);
        }

        long missingSeconds = now.getEpochSecond() - this.lastLoggedFileInstant.getEpochSecond();
        logger.fine(() -> String.format("missingSeconds=%d, lastCurrentBar=%s", missingSeconds, lastCurrentBar));

        // Time-gate: bypass network call if a full 60-second minute hasn't elapsed yet
        if (missingSeconds < 60L) {
            return this.lastCurrentBar;
        }

        // Request bars starting 60 seconds after our last saved bar
        long startUnix = this.lastLoggedFileInstant.getEpochSecond() + 60L;
        long endUnix = now.getEpochSecond() + 5L;
        if (startUnix >= endUnix) {
            startUnix = endUnix - 120L;
        }

        logger.fine(String.format("Fetching 1m bars for %s: startUnix=%d (%s)",
                symbol, startUnix, Instant.ofEpochSecond(startUnix)));

        List<Candlestick> recentBars = (List<Candlestick>) client.get1MinBars(symbol, startUnix, false);
        logger.info(String.format("client.get1MinBars(symbol=%s, startUnix=%d) returned %d bar(s)",
                symbol, startUnix, recentBars != null ? recentBars.size() : 0));

        if (recentBars == null || recentBars.isEmpty()) {
            logger.fine("No new bars returned from client. Returning cached lastCurrentBar.");
            return this.lastCurrentBar;
        }

        // Persist all new bars (appendHistoryFile handles deduplication and advances lastLoggedFileInstant)
        appendHistoryFile(recentBars);

        // Update RAM state from the newest bar in the batch
        Candlestick latestBar = recentBars.get(recentBars.size() - 1);
        if (latestBar != null && latestBar.close() > 0.0) {
            this.lastCurrentBar = CandleHelper.fromCandlestick(latestBar);
            this.lastKnownMarkPrice = latestBar.close();
            logger.fine(() -> String.format("Updated memory state: lastCurrentBar=%s, lastKnownMarkPrice=%s",
                    this.lastCurrentBar, this.lastKnownMarkPrice));
        }

        return this.lastCurrentBar;
    }


    /**
     * Isolated helper method to safely format and append fresh real-time candles onto your disk history layout.
     */
    private void appendHistoryFile(List<Candlestick> candlesticks) {
        logger.fine(String.format("ENTERING: appendHistoryFile(candlesticks=%s) size=%d", candlesticks.subList(0, Math.min(10, candlesticks.size()) ), candlesticks.size()) );

        if (candlesticks == null || candlesticks.isEmpty()) {
            return;
        }

        refreshFileBoundaryLock();

        File file = new File(csvPath);
        try {
            if (file.getParentFile() != null) {
                file.getParentFile().mkdirs();
            }

            boolean isNewFile = !file.exists() || file.length() == 0;
            int writtenCount = 0;

            try (PrintWriter writer = new PrintWriter(new FileWriter(file, true))) {
                if (isNewFile) {
                    writer.println("Timestamp,Open,High,Low,Close,Volume");
                }

                for (Candlestick candle : candlesticks) {
                    if (candle == null || candle.timestamp() == null) {
                        continue;
                    }

                    Instant candleTime = TimeUtil.parseInstant(candle.timestamp());

                    if (lastLoggedFileInstant == null || candleTime.isAfter(lastLoggedFileInstant)) {
                    	writer.printf(java.util.Locale.US, "%s,%.2f,%.2f,%.2f,%.2f,%d%n",
                                candle.timestamp(),
                                candle.open(),
                                candle.high(),
                                candle.low(),
                                candle.close(),
                                candle.volume());

                        this.lastLoggedFileInstant = candleTime;
                        writtenCount++;
                    }
                }
            }

            if (writtenCount > 0) {
                logger.info(String.format("[FILE FEED] Append complete. Wrote %d new candle(s). Latest=%s",
                        writtenCount, lastLoggedFileInstant));
            }
        } catch (Exception e) {
            logger.severe(String.format("[WARNING] Live data lake collector failed to write candle lines to disk: %s", e.getMessage() ));
        }
    }

    /**
     * Aggregates the latest 5 1-minute bars into a single 5-minute candle and appends it
     * to the historical 5m CSV file if strictly newer than the last persisted 5m timestamp.
     */
    public void appendLatest5mCandle(List<Bar1M> bars) {
        if (bars == null || bars.size() < 5) {
            return;
        }

        int endIdx = bars.size() - 1;
        int startIdx = endIdx - 4;

        Bar1M firstBar = bars.get(startIdx);
        Bar1M lastBar = bars.get(endIdx);
        Instant candleTime = TimeUtil.parseInstant(lastBar.timestamp);

        File file = new File(csv5mPath);
        if (lastLogged5mInstant == null && file.exists() && file.length() > 50) {
            try (BufferedReader reader = new BufferedReader(new FileReader(file))) {
                String line;
                String lastLine = null;
                while ((line = reader.readLine()) != null) {
                    if (!line.trim().isEmpty()) {
                        lastLine = line;
                    }
                }
                if (lastLine != null && !lastLine.startsWith("Timestamp")) {
                    this.lastLogged5mInstant = TimeUtil.parseInstant(lastLine.split(",")[0]);
                }
            } catch (Exception e) {
                logger.severe("Failed to read last 5m timestamp boundary: " + e.getMessage());
            }
        }

        if (lastLogged5mInstant != null && !candleTime.isAfter(lastLogged5mInstant)) {
            return;
        }

        double open5m = firstBar.open;
        double close5m = lastBar.close;
        double high5m = Double.NEGATIVE_INFINITY;
        double low5m = Double.POSITIVE_INFINITY;
        long totalVolume = 0L;

        for (int i = startIdx; i <= endIdx; i++) {
            Bar1M b = bars.get(i);
            if (b.high > high5m) high5m = b.high;
            if (b.low < low5m) low5m = b.low;
            totalVolume += b.volume;
        }

        try {
            if (file.getParentFile() != null) {
                file.getParentFile().mkdirs();
            }
            boolean isNewFile = !file.exists() || file.length() == 0;
            try (PrintWriter writer = new PrintWriter(new FileWriter(file, true))) {
                if (isNewFile) {
                    writer.println("Timestamp,Open,High,Low,Close,Volume");
                }
                writer.printf(java.util.Locale.US, "%s,%.2f,%.2f,%.2f,%.2f,%d%n",
                        lastBar.timestamp,
                        open5m,
                        high5m,
                        low5m,
                        close5m,
                        totalVolume);
                this.lastLogged5mInstant = candleTime;
                logger.info(String.format("[FILE FEED 5M] Appended 5m candle @ %s (O:%.2f H:%.2f L:%.2f C:%.2f V:%d)",
                        lastBar.timestamp, open5m, high5m, low5m, close5m, totalVolume));
            }
        } catch (Exception e) {
            logger.severe("[WARNING] Failed to append 5m candle to disk: " + e.getMessage());
        }
    }



    /**
     * Reads the final row from disk layout to dynamically align your file memory boundary markers.
     */
    private void refreshFileBoundaryLock() {
        logger.fine(String.format("ENTERING > refreshFileBoundaryLock: lastLoggedFileInstant=%s", lastLoggedFileInstant));

        File file = new File(csvPath);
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
                    this.lastLoggedFileInstant = TimeUtil.parseInstant(lastLine.split(",")[0])
                            .truncatedTo(ChronoUnit.MINUTES);

                    logger.fine(String.format(
                            "UPDATED > refreshFileBoundaryLock: lastLoggedFileInstant=%s , lastline=%s ",
                            lastLoggedFileInstant, lastLine));

                }
            } catch (Exception e) {
                // Fail silently to prevent internal file locks from crashing training execution threads
                logger.severe(String.format(
                    "refreshFileBoundaryLock > lastLoggedFileInstant=%s , Exception: %s ",
                    lastLoggedFileInstant, e.getMessage()));            }
        }
        logger.fine(String.format(
                "EXITING > refreshFileBoundaryLock: lastLoggedFileInstant=%s , file=%s",
                lastLoggedFileInstant, file.getName()));
    }

    
    @Override
    public void executeMarketOrder(String accountId, String symbol, int side, int quantity) throws Exception {
        String sideLabel = (side == 0) ? "BUY" : "SELL";
        logger.info(String.format("[YFINANCE SANDBOX] Paper %s Order Routed (%d contracts) for %s @ %.2f",
                sideLabel, Math.max(1, quantity), symbol, this.lastKnownMarkPrice));
    }
    
//    @Override
//    public void executeMarketOrder(String accountId, String symbol, int side) throws Exception {
//    	logger.info(String.format("[YFINANCE SANDBOX] Paper Order Placed: Side=%d for %s%n", side, symbol));
//        
//        double fillPrice = this.lastKnownMarkPrice;
//
//        if (statsTracker != null) {
//            if (activePositionSide == -1) {
//                // Scenario 1: Opening a fresh position from Flat
//                this.liveEntryPrice = fillPrice;
//                this.activePositionSide = side; 
//                logger.info(String.format("[SANDBOX FILL] Registered initial position entry at %.2f%n", fillPrice));
//            } else if (activePositionSide == side) {
//                // Scenario 2: Forced Liquidation or Bracket hit (SL / TP target achieved)
//                double tradePnL = (activePositionSide == 0) ? (fillPrice - liveEntryPrice) : (liveEntryPrice - fillPrice);
//                
//                // Track the realized PnL points straight inside your central stats arrays!
////                statsTracker.recordTradeAndCheckGame(tradePnL);
//                
//                this.liveEntryPrice = 0.0;
//                this.activePositionSide = -1; // Reset to clean Flat state
//            } else {
//                // Scenario 3: Aggressive Signal Flip (Long immediately reverses into Short)
//                double tradePnL = (activePositionSide == 0) ? (fillPrice - liveEntryPrice) : (liveEntryPrice - fillPrice);
////                statsTracker.recordTradeAndCheckGame(tradePnL);
//                
//                // Instantly pivot values to trace the new position direction vector
//                this.liveEntryPrice = fillPrice;
//                this.activePositionSide = side;
//            }
//        }
//    }
}
