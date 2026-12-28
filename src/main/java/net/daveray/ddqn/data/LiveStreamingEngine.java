package net.daveray.ddqn.data;

import java.time.Instant;
import java.util.List;

import net.daveray.ddqn.agent.DDQNAgent;
import net.daveray.ddqn.chart.ChartSet;
import net.daveray.ddqn.env.BracketConfig;
import net.daveray.ddqn.env.RiskManagedMultiTimeframeMarketEnv.Bar1M;
import net.daveray.ddqn.eps.EpsilonPolicy;
import net.daveray.ddqn.eps.EpsilonPolicy.RunMode;
import net.daveray.ddqn.net.NetworkConfig;
import net.daveray.ddqn.stats.TradingStatsTracker;
import net.daveray.ddqn.stats.TradingStatsTracker.AccountRules;
import net.daveray.ddqn.stats.TrainingStatsTracker;
import net.daveray.ddqn.util.TimeUtil;

/**
 * 
 * 
 * Part 2: The Tunable Polling Loop Engine (LiveStreamingEngine.java) This is
 * the main worker thread. By passing a value like 10 into
 * pollingIntervalSeconds, the loop awakens precisely on schedule, queries your
 * mock or live endpoint, routes the bar, and triggers model evaluations exactly
 * when your timeframe rolls over. Live Polling Loop Engine with unified
 * financial ledger and RL telemetry tracking. Tunable Polling Loop Engine with
 * unified financial ledger, RL telemetry tracking, and strict greedy LIVE mode
 * EpsilonPolicy enforcement.
 * Tunable Polling Loop Engine with unified financial ledger, RL telemetry tracking,
 * strict deterministic LIVE mode enforcement, multi-timeframe ChartSet synchronization,
 * and hybrid Fixed/ATR BracketConfig support.
 */
public class LiveStreamingEngine {
    static final String tradeLedgerPath = "logs/live_trades.tsv";

    public static void startEngine(LiveMarketFeed feed, String symbol, int minutesPerMacroBar,
            int pollingIntervalSeconds, double slippage, double stopLoss, double takeProfit, double contractMult,
            double profitTarget, double maxDrawdown) throws Exception {
        startEngine(feed, symbol, minutesPerMacroBar, ChartSet.DEFAULT_LOOKBACK_5M, ChartSet.DEFAULT_LOOKBACK_30M,
                pollingIntervalSeconds, slippage, BracketConfig.fixed(stopLoss, takeProfit),
                contractMult, profitTarget, maxDrawdown, 1, NetworkConfig.singleDefault());
    }

    public static void startEngine(LiveMarketFeed feed, String symbol, int minutesPerMacroBar,
            int pollingIntervalSeconds, double slippage, double stopLoss, double takeProfit, double contractMult,
            double profitTarget, double maxDrawdown, int contracts) throws Exception {
        startEngine(feed, symbol, minutesPerMacroBar, ChartSet.DEFAULT_LOOKBACK_5M, ChartSet.DEFAULT_LOOKBACK_30M,
                pollingIntervalSeconds, slippage, BracketConfig.fixed(stopLoss, takeProfit),
                contractMult, profitTarget, maxDrawdown, contracts, NetworkConfig.singleDefault());
    }

    public static void startEngine(LiveMarketFeed feed, String symbol, int minutesPerMacroBar,
            int pollingIntervalSeconds, double slippage, double stopLoss, double takeProfit, double contractMult,
            double profitTarget, double maxDrawdown, int contracts, NetworkConfig netConfig) throws Exception {
        startEngine(feed, symbol, minutesPerMacroBar, ChartSet.DEFAULT_LOOKBACK_5M, ChartSet.DEFAULT_LOOKBACK_30M,
                pollingIntervalSeconds, slippage, BracketConfig.fixed(stopLoss, takeProfit),
                contractMult, profitTarget, maxDrawdown, contracts, netConfig);
    }

    public static void startEngine(LiveMarketFeed feed, String symbol, int minutesPerMacroBar,
            int lookback5mBars, int lookback30mBars, int pollingIntervalSeconds,
            double slippage, BracketConfig bracketConfig, double contractMult,
            double profitTarget, double maxDrawdown, int contracts, NetworkConfig netConfig) throws Exception {

        NetworkConfig activeConfig = (netConfig != null) ? netConfig : NetworkConfig.singleDefault();
        BracketConfig activeBrackets = (bracketConfig != null) ? bracketConfig : BracketConfig.defaults();
        int positionSize = Math.max(1, contracts);
        int macroBars = Math.max(1, minutesPerMacroBar);
        int pollSeconds = Math.max(1, pollingIntervalSeconds);

        LiveMarketOrchestrator orchestrator = new LiveMarketOrchestrator(
                symbol, lookback5mBars, lookback30mBars, macroBars,
                slippage, activeBrackets, contractMult, profitTarget, maxDrawdown, positionSize);

        System.out.printf("[ENGINE] Starting Live Streaming Engine for %s (Arch: %s, StateDim: %d, N-Step: %d, Quantiles: %d, CVaR: %.2f, Weights: %s, Macro Bar: %dm, Poll: %ds, Contracts: %d)%n",
                symbol, activeConfig.architecture(), orchestrator.getStateDim(), activeConfig.nStep(),
                activeConfig.numQuantiles(), activeConfig.cvarAlpha(), activeConfig.weightsPath(),
                macroBars, pollSeconds, positionSize);
        System.out.printf("[CONFIG] Risk Rules -> %s | Slip: %.2f pts%n", activeBrackets.describe(), slippage);
        System.out.printf("[CONFIG] Prop Rules -> Target: $%.0f | Max DD: $%.0f | Multiplier: %.1f | Size: %d%n",
                profitTarget, maxDrawdown, contractMult, positionSize);

        EpsilonPolicy epsilonPolicy = EpsilonPolicy.forMode(RunMode.LIVE);
        DDQNAgent agent = new DDQNAgent(orchestrator.getStateDim(), 3, epsilonPolicy, activeConfig);

        AccountRules rules = new AccountRules(slippage, contractMult, profitTarget, maxDrawdown, 0.50, 0.72);
        TradingStatsTracker tradingStats = new TradingStatsTracker(5_000, rules, tradeLedgerPath);
        tradingStats.setEpisode(1);
        orchestrator.setStatsTracker(tradingStats);
        feed.setStatsTracker(tradingStats);

        String weightsFile = activeConfig.weightsPath();
        // Load prior memory weights if file path exists (LIVE mode locks epsilon to 0.0 and disables noisy layer variance)
        agent.loadWeights(weightsFile);

        TrainingStatsTracker trainingStats = new TrainingStatsTracker(
                weightsFile, epsilonPolicy, activeConfig.architecture());

        // Register a graceful JVM shutdown hook (read-only inference in LIVE mode; do not overwrite calibrated weights)
        // (read-only inference in LIVE mode; do not overwrite calibrated weights)
        Runtime.getRuntime().addShutdownHook(new Thread(() -> {
            System.out.println("\n[SHUTDOWN] Intercepted termination signal. Printing final live session reports...");
            tradingStats.printSummary();
            trainingStats.printLifecycleReport();
        }));

        // Pre-warm ChartSet (5m, 30m Bollinger Bands, Daily session) with historical 1m bars
        int warmupMinutesNeeded = Math.max(orchestrator.getRequiredWarmupBars() + 120, 1440);
        System.out.printf("[PRE-WARM] Fetching up to %d historical 1m initialization bars...%n", warmupMinutesNeeded);
        Instant lastProcessedMinute = null;
        try {
            List<Bar1M> historicalSetup = feed.fetchHistoricalLookback(symbol, warmupMinutesNeeded);

            for (Bar1M bar : historicalSetup) {
                if (bar == null || bar.timestamp == null) {
                    continue;
                }
                Instant barMinute = TimeUtil.parseMinuteBucket(bar.timestamp);
                if (lastProcessedMinute == null || barMinute.isAfter(lastProcessedMinute)) {
                    orchestrator.processIncomingMinuteBar(bar);
                    lastProcessedMinute = barMinute;
                    tradingStats.updateLastCandleTimestamp(bar.timestamp);
                    trainingStats.updateLastCandleTimestamp(bar.timestamp);
                }
            }
        } catch (Exception e) {
            System.err.println("[PRE-WARM WARN] Initial lookback fetch incomplete (" + e.getMessage() + "). Will warm up from live stream.");
        }

        System.out.printf("[PRE-WARM] ChartSet Status -> 1m: %d bars | 5m: %d/%d | 30m: %d/%d | Daily: %d sessions (Latest: %s)%n",
                orchestrator.getCachedBarCount(),
                orchestrator.getChartSet().chart5m().size(), orchestrator.getChartSet().getLookback5mBars(),
                orchestrator.getChartSet().chart30m().size(), orchestrator.getChartSet().getLookback30mBars(),
                orchestrator.getChartSet().chartDaily().size(),
                lastProcessedMinute);
        System.out.println("[LIVE] Active Strategy Loop Engaged.");

        int completedMacroBars = 0;

        while (!Thread.currentThread().isInterrupted()) {
            long startTime = System.currentTimeMillis();

            try {
                // 1. Fetch data from the selected interface adapter
                Bar1M freshBar = feed.pollLatestMinuteBar(symbol);

                if (freshBar != null && freshBar.timestamp != null) {
                    Instant freshMinute = TimeUtil.parseMinuteBucket(freshBar.timestamp);

                    // Strictly advance strategy state ONCE per newly completed 1-minute bar.
                    // Prevents intra-minute duplicate entries, premature signal flips, and closed-market report spam.
                    if (lastProcessedMinute != null && !freshMinute.isAfter(lastProcessedMinute)) {
                        sleepRemaining(startTime, pollSeconds);
                        continue;
                    }
                    lastProcessedMinute = freshMinute;
                    tradingStats.updateLastCandleTimestamp(freshBar.timestamp);
                    trainingStats.updateLastCandleTimestamp(freshBar.timestamp);

                    // Capture position before bar evaluation so we know which side to flatten on liquidation
                    int posBeforeBar = orchestrator.getCurrentPosition();

                    // 2. Run real-time bracket monitoring
                    boolean isLiquidated = orchestrator.processIncomingMinuteBar(freshBar);
                    if (isLiquidated) {
                        String accountId = System.getenv("ACCOUNT_ID");
                        int closingOrderSide = (posBeforeBar == LiveMarketOrchestrator.POSITION_LONG) ? 1 : 0;
                        feed.executeMarketOrder(accountId, symbol, closingOrderSide, positionSize);
                    }

                    if (!orchestrator.hasMinimumWarmup()) {
                        System.out.printf("[WARMUP] Accumulating bars (5m: %d/%d, 30m: %d/%d) before evaluating policy...%n",
                                orchestrator.getChartSet().chart5m().size(), orchestrator.getChartSet().getLookback5mBars(),
                                orchestrator.getChartSet().chart30m().size(), orchestrator.getChartSet().getLookback30mBars());
                        sleepRemaining(startTime, pollSeconds);
                        continue;
                    }

                    if (TimeUtil.isMacroBoundary(freshBar.timestamp, macroBars)) {
                        // Advance cooldown state prior to observation build to match step5M() ordering
                        orchestrator.onMacroBoundaryTick();

                        double[] state = orchestrator.getLiveObservation();
                        int action = agent.selectAction(state);

                        String accountId = System.getenv("ACCOUNT_ID");
                        boolean orderTriggered = orchestrator.executeLiveAction(action, freshBar.close);

                        // Map agent outputs directly back to real exchange orders
                        if (orderTriggered) {
                            if (action == LiveMarketOrchestrator.ACTION_BUY) {
                                feed.executeMarketOrder(accountId, symbol, 0, positionSize);
                            } else if (action == LiveMarketOrchestrator.ACTION_SELL) {
                                feed.executeMarketOrder(accountId, symbol, 1, positionSize);
                            }
                        }

                        // Print periodic performance telemetry every 20 completed active macro bars (100m on 5m bars)
                        completedMacroBars++;
                        if (completedMacroBars % 20 == 0) {
                            tradingStats.printSummary();
                        }
                    }
                }
            } catch (InterruptedException ie) {
                Thread.currentThread().interrupt();
                break;
            } catch (Exception e) {
                System.err.printf("[LOOP WARN] Transient feed/cycle error (retrying next poll): %s%n", e.getMessage());
            }

            sleepRemaining(startTime, pollSeconds);
        }
    }

    private static void sleepRemaining(long cycleStartMillis, int pollSeconds) throws InterruptedException {
        long elapsed = System.currentTimeMillis() - cycleStartMillis;
        long sleepDuration = (pollSeconds * 1000L) - elapsed;
        if (sleepDuration > 0) {
            Thread.sleep(sleepDuration);
        }
    }
}
