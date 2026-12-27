package net.daveray.ddqn.data;

import net.daveray.ddqn.env.RiskManagedMultiTimeframeMarketEnv.Bar1M;
import net.daveray.ddqn.stats.TradingStatsTracker;
import net.daveray.ddqn.util.TimeUtil;
import net.daveray.projectx.simple.client.ProjectXClient;
import net.daveray.projectx.simple.model.TopstepModels.Bar;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import java.io.FileWriter;
import java.io.PrintWriter;
import java.time.Instant;
import java.time.temporal.ChronoUnit;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.logging.Logger;

public class TopstepXFeedAdapter implements LiveMarketFeed {
    private static final Logger logger = Logger.getLogger(TopstepXFeedAdapter.class.getName());

    private final ProjectXClient client;
    private TradingStatsTracker statsTracker;

    // Historical CSV lake persistence state
    private final String csvPath = "data/NQ_1M_Historical.csv";
    private Instant lastLoggedFileInstant = null;

    public TopstepXFeedAdapter() {
        this.client = new ProjectXClient(); // Automatically runs lazy env-token validation
    }

    @Override
    public void connect() throws Exception {
        client.login(); // Explicit authentication step
        refreshFileBoundaryLock();
    }

    // For live broker implementations, account calculations are pulled directly
    // out of the true order execution response receipts, leaving this clean.
    @Override
    public void setStatsTracker(TradingStatsTracker statsTracker) {
        this.statsTracker = statsTracker;
    }

    @Override
    public List<Bar1M> fetchHistoricalLookback(String symbolId, int lookbackMinutes) throws Exception {
        // Calls your live retrieveBars method
        List<Bar> topstepBars = client.retrieveBars(symbolId, lookbackMinutes, lookbackMinutes);
        if (topstepBars != null && !topstepBars.isEmpty()) {
            appendHistoryFile(topstepBars);
        }

        List<Bar1M> standardBars = new ArrayList<>();
        if (topstepBars != null) {
            for (Bar tb : topstepBars) {
                standardBars.add(new Bar1M(tb.t, tb.o, tb.h, tb.l, tb.c, tb.v));
            }
        }
        return standardBars;
    }

    @Override
    public Bar1M pollLatestMinuteBar(String symbolId) throws Exception {
        // Fetch the most recent bars (limit 2 to ensure completed boundary capture)
        List<Bar> singleBarList = client.retrieveBars(symbolId, 2, 2);
        if (singleBarList == null || singleBarList.isEmpty()) {
            throw new IllegalStateException("TopstepX API returned an empty bar pool for " + symbolId);
        }

        appendHistoryFile(singleBarList);

        Bar tb = singleBarList.get(singleBarList.size() - 1);
        return new Bar1M(tb.t, tb.o, tb.h, tb.l, tb.c, tb.v);
    }

    /**
     * Appends new deduplicated 1-minute TopstepX bars onto the local CSV history file.
     */
    private void appendHistoryFile(List<Bar> bars) {
        if (bars == null || bars.isEmpty()) {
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

                for (Bar bar : bars) {
                    if (bar == null || bar.t == null || bar.t.isBlank()) {
                        continue;
                    }

                    Instant barTime = TimeUtil.parseInstant(bar.t).truncatedTo(ChronoUnit.MINUTES);

                    if (lastLoggedFileInstant == null || barTime.isAfter(lastLoggedFileInstant)) {
                        writer.printf(Locale.US, "%s,%.2f,%.2f,%.2f,%.2f,%d%n",
                                bar.t,
                                bar.o,
                                bar.h,
                                bar.l,
                                bar.c,
                                bar.v);

                        this.lastLoggedFileInstant = barTime;
                        writtenCount++;
                    }
                }
            }

            if (writtenCount > 0) {
                logger.info(String.format("[TOPSTEP FILE FEED] Append complete. Wrote %d new 1m bar(s). Latest=%s",
                        writtenCount, lastLoggedFileInstant));
            }
        } catch (Exception e) {
            logger.severe(String.format("[WARNING] TopstepX data collector failed to write candle lines to disk: %s",
                    e.getMessage()));
        }
    }

    /**
     * Reads the final row from disk to align the file timestamp boundary marker.
     */
    private void refreshFileBoundaryLock() {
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
                }
            } catch (Exception e) {
                logger.severe(String.format("refreshFileBoundaryLock exception: %s", e.getMessage()));
            }
        }
    }

    /**
     * TODO need to pass the number of contracts to the topstepX simple client.
     * note that the fix is required in the simple client library
     */
    @Override
    public void executeMarketOrder(String accountId, String symbolId, int side, int quantity) throws Exception {
        int lots = Math.max(1, quantity);
        for (int i = 0; i < lots; i++) {
            if (side == 0) {
                client.marketBuy(accountId, symbolId);
            } else {
                client.marketSell(accountId, symbolId);
            }
        }
    }
}
