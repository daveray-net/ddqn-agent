package net.daveray.ddqn.data;

import java.io.BufferedReader;
import java.io.FileReader;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

import net.daveray.ddqn.env.RiskManagedMultiTimeframeMarketEnv;
import net.daveray.ddqn.util.TimeUtil;

public class MarketDataParser {

    /**
     * Parses a historical 1-minute bar CSV file directly into a primitive-backed array.
     * 
     * @param filePath Path to the historical NQ 1-minute CSV file
     * @param hasHeader Set to true if the file contains a header row to skip
     * @return Array of structural Bar1M elements ready for the environment
     */
    public static RiskManagedMultiTimeframeMarketEnv.Bar1M[] loadCsvData(String filePath, boolean hasHeader) throws IOException {
        List<RiskManagedMultiTimeframeMarketEnv.Bar1M> temporaryList = new ArrayList<>(100_000);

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
                	String timestamp = TimeUtil.getTimestamp( 
                			 TimeUtil.getUnixTimestamp(tokens[0]) );
                    double open   = Double.parseDouble(tokens[1]);
                    double high   = Double.parseDouble(tokens[2]);
                    double low    = Double.parseDouble(tokens[3]);
                    double close  = Double.parseDouble(tokens[4]);
                    long volume = Long.parseLong(tokens[5]);

                    temporaryList.add(new RiskManagedMultiTimeframeMarketEnv.Bar1M(timestamp, open, high, low, close, volume));
                } catch (NumberFormatException | ArrayIndexOutOfBoundsException | java.time.format.DateTimeParseException e) {
                    // Log malformed lines or data gaps without crashing the pipeline pass
                    System.err.println("Skipping malformed data row: " + line);
                }
            }
        }

        // Convert the structural list directly into a compact primitive array layout
        return temporaryList.toArray(new RiskManagedMultiTimeframeMarketEnv.Bar1M[0]);
    }
}
