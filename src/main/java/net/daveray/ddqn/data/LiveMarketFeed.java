package net.daveray.ddqn.data;

import java.util.List;

import net.daveray.ddqn.env.RiskManagedMultiTimeframeMarketEnv.Bar1M;
import net.daveray.ddqn.stats.TradingStatsTracker;


/**
 * 
 * Step 1: Define a Unified Live Market Feed Interface (LiveMarketFeed.java)
 * 
 * We will create a standard interface that wraps both historical lookbacks and
 * real-time live bars. This interface uses the custom Bar1M primitive structure
 * we developed earlier.
 * as well as live/paper order execution with explicit contract quantity.
 * 
 **/
public interface LiveMarketFeed {
    /**
     * Connects, logs in, and authenticates against the target provider.
     */
    void connect() throws Exception;

    /**
     * Fetches a batch of historical 1-minute bars to pre-warm the agent's lookback window.
     */
    List<Bar1M> fetchHistoricalLookback(String symbol, int lookbackMinutes) throws Exception;

    /**
     * Polls the live REST API endpoint for the most recently completed 1-minute bar.
     */
    Bar1M pollLatestMinuteBar(String symbol) throws Exception;

    /**
     * Backward-compatible 1-contract market order execution overload.
     * @param side 0 = BUY (Long / Flatten Short), 1 = SELL (Short / Flatten Long)
     */
    default void executeMarketOrder(String accountId, String symbol, int side) throws Exception {
        executeMarketOrder(accountId, symbol, side, 1);
    }

    /**
     * Routes live order executions directly to the underlying account provider.
     * @param side 0 = BUY (Long / Flatten Short), 1 = SELL (Short / Flatten Long)
     * @param quantity Number of contracts to buy or sell
     */
    void executeMarketOrder(String accountId, String symbol, int side, int quantity) throws Exception;

    /**
     * Attaches the central financial accounting tracker.
     * @param statsTracker
     */
    void setStatsTracker(TradingStatsTracker statsTracker);
}
