package net.daveray.ddqn.indi;

import java.util.List;
import net.daveray.ddqn.env.RiskManagedMultiTimeframeMarketEnv.Bar1M;

/**
 * Common contract for technical indicators supporting both vectorized batch
 * calculation across historical arrays and incremental bar-by-bar streaming updates.
 */
public interface TechnicalIndicator {

    /**
     * Unique identifier for this indicator instance (e.g., "stoch_9_1_3", "atr_14").
     */
    String id();

    /**
     * Ordered CSV column names emitted by this indicator.
     */
    List<String> columnNames();

    /**
     * Number of scalar values emitted per bar (matches columnNames().size()).
     */
    default int outputWidth() {
        return columnNames().size();
    }

    /**
     * Minimum number of historical bars required before indicator outputs stabilize.
     */
    int warmupBars();

    /**
     * Computes indicator values across a complete historical bar array.
     * Returned matrix has dimensions [bars.length][outputWidth()], aligned 1-to-1 with input indices.
     */
    double[][] computeBatch(Bar1M[] bars);

    /**
     * Ingests a single newly closed bar and returns the updated scalar output vector [outputWidth()].
     */
    double[] updateStreaming(Bar1M latestBar);

    /**
     * Clears any internal rolling buffers or session state.
     */
    void reset();
}
