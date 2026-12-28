package net.daveray.ddqn.data;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import java.io.FileWriter;
import java.io.IOException;
import java.io.PrintWriter;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.List;
import java.util.Locale;

import net.daveray.ddqn.env.RiskManagedMultiTimeframeMarketEnv.Bar1M;
import net.daveray.ddqn.indi.IndicatorManager;
import net.daveray.ddqn.util.TimeUtil;

public class MarketDataParser {

    public static final int BASE_OHLCV_COLUMNS = 6;
    public static final int ENRICHED_COLUMNS = BASE_OHLCV_COLUMNS + IndicatorManager.INDICATOR_COUNT; // 20

    /**
     * Parses a historical 1-minute bar CSV file into Bar1M elements.
     * Supports both 20-column enriched CSVs (with 14 TA-Lib indicator columns) and
     * legacy 6-column OHLCV CSVs (automatically computing missing indicators in memory).
     * @param filePath Path to the historical NQ 1-minute CSV file
     * @param hasHeader Set to true if the file contains a header row to skip
     * @return Array of structural Bar1M elements ready for the environment
     */
    public static Bar1M[] loadCsvData(String filePath, boolean hasHeader) throws IOException {
        List<Bar1M> temporaryList = new ArrayList<>(100_000);
        boolean needsEnrichment = false;

        try (BufferedReader reader = new BufferedReader(new FileReader(filePath))) {
            String line;
            
            // Skip the header row if present
            if (hasHeader) {
                reader.readLine();
            }

            while ((line = reader.readLine()) != null) {
                // Skip empty rows safely
                if (line.trim().isEmpty()) continue;

                // Split using a fast regex or basic comma delimiter
                String[] tokens = line.split(",");

                // Layout Mapping:
                // tokens[0] = Timestamp / Date (Skipped to avoid object overhead)
                // tokens[1] = Open
                // tokens[2] = High
                // tokens[3] = Low
                // tokens[4] = Close
                // tokens[5] = Volume
                try {
                    String timestamp = TimeUtil.getTimestamp(TimeUtil.getUnixTimestamp(tokens[0].trim()));
                    double open   = Double.parseDouble(tokens[1].trim());
                    double high   = Double.parseDouble(tokens[2].trim());
                    double low    = Double.parseDouble(tokens[3].trim());
                    double close  = Double.parseDouble(tokens[4].trim());
                    long volume   = Long.parseLong(tokens[5].trim());

                    if (tokens.length >= ENRICHED_COLUMNS) {
                        double[] indicators = new double[IndicatorManager.INDICATOR_COUNT];
                        boolean rowValid = true;
                        for (int k = 0; k < IndicatorManager.INDICATOR_COUNT; k++) {
                            double v = Double.parseDouble(tokens[BASE_OHLCV_COLUMNS + k].trim());
                            if (!Double.isFinite(v)) {
                                rowValid = false;
                                break;
                            }
                            indicators[k] = v;
                        }
                        if (rowValid) {
                            temporaryList.add(new Bar1M(timestamp, open, high, low, close, volume, indicators));
                        } else {
                            needsEnrichment = true;
                            temporaryList.add(new Bar1M(timestamp, open, high, low, close, volume));
                        }
                    } else {
                        needsEnrichment = true;
                        temporaryList.add(new Bar1M(timestamp, open, high, low, close, volume));
                    }
                } catch (NumberFormatException | ArrayIndexOutOfBoundsException | java.time.format.DateTimeParseException e) {
                    // Log malformed lines or data gaps without crashing the pipeline pass
                    System.err.println("Skipping malformed data row: " + line);
                }
            }
        }

        Bar1M[] result = temporaryList.toArray(new Bar1M[0]);
        if (needsEnrichment && result.length > 0) {
            System.out.printf("[DATA PARSER] Enriching %,d bars with %d synchronized 1m TA-Lib indicators...%n",
                    result.length, IndicatorManager.INDICATOR_COUNT);
            IndicatorManager manager = new IndicatorManager();
            result = manager.enrichBars(result);
        }
        return result;
    }

    /**
     * Reads up to {@code maxTailBars} from the end of a CSV file to warm up streaming indicators.
     */
    public static List<Bar1M> readTailBars(String filePath, int maxTailBars) {
        File file = new File(filePath);
        if (!file.exists() || file.length() == 0 || maxTailBars <= 0) {
            return List.of();
        }
        Deque<Bar1M> tail = new ArrayDeque<>(maxTailBars + 2);
        try (BufferedReader reader = new BufferedReader(new FileReader(file))) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.trim().isEmpty() || line.startsWith("Timestamp")) continue;
                String[] tokens = line.split(",");
                if (tokens.length < BASE_OHLCV_COLUMNS) continue;
                try {
                    String timestamp = TimeUtil.getTimestamp(TimeUtil.getUnixTimestamp(tokens[0].trim()));
                    double open   = Double.parseDouble(tokens[1].trim());
                    double high   = Double.parseDouble(tokens[2].trim());
                    double low    = Double.parseDouble(tokens[3].trim());
                    double close  = Double.parseDouble(tokens[4].trim());
                    long volume   = Long.parseLong(tokens[5].trim());

                    tail.addLast(new Bar1M(timestamp, open, high, low, close, volume));
                    while (tail.size() > maxTailBars) {
                        tail.removeFirst();
                    }
                } catch (Exception ignored) {
                }
            }
        } catch (IOException e) {
            System.err.println("[DATA PARSER WARN] Could not read tail bars from " + filePath + ": " + e.getMessage());
        }
        return new ArrayList<>(tail);
    }

    /**
     * Formats an enriched Bar1M as a 20-column CSV line.
     */
    public static String formatEnrichedCsvRow(Bar1M bar) {
        return String.format(Locale.US, "%s,%.2f,%.2f,%.2f,%.2f,%d,%s",
                bar.timestamp,
                bar.open,
                bar.high,
                bar.low,
                bar.close,
                bar.volume,
                IndicatorManager.formatCsvValues(bar.indicators));
    }

    /**
     * Writes an array of enriched Bar1M bars to disk with the canonical 20-column header.
     */
    public static void writeEnrichedCsv(String filePath, Bar1M[] bars) throws IOException {
        File file = new File(filePath);
        if (file.getParentFile() != null) {
            file.getParentFile().mkdirs();
        }
        IndicatorManager manager = new IndicatorManager();
        try (PrintWriter writer = new PrintWriter(new FileWriter(file, false))) {
            writer.println(manager.fullCsvHeader());
            if (bars != null) {
                for (Bar1M bar : bars) {
                    if (bar != null) {
                        writer.println(formatEnrichedCsvRow(bar));
                    }
                }
            }
        }
    }
}
