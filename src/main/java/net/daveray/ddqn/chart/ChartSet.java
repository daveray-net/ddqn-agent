package net.daveray.ddqn.chart;

import java.util.List;

import net.daveray.ddqn.env.RiskManagedMultiTimeframeMarketEnv.Bar1M;
import net.daveray.ddqn.indi.IndicatorManager;

/**
 * Unified Multi-Timeframe Virtual Chart Container (1m, 5m, 30m, Daily).
 * Synchronizes streaming 1m bar ingestion across all four charts, dynamically computes
 * the exact neural network stateDim from parameterized lookbacks, and constructs the
 * stationarized observation tensor identically for training, calibration, eval, and live inference.
 */
public class ChartSet {

    public static final int DEFAULT_LOOKBACK_5M = 48;   // 4 hours on 5m decision chart
    public static final int DEFAULT_LOOKBACK_30M = 16;  // 8 hours on 30m chart
    public static final int DAILY_CONTEXT_SESSIONS = 2; // Prior session + developing session

    private static final double PRICE_SCALE = 20.0;

    private final int lookback5mBars;
    private final int lookback30mBars;
    private final int stateDim;

    private final OneMinuteChart chart1m;
    private final FiveMinuteChart chart5m;
    private final ThirtyMinuteChart chart30m;
    private final DailyChart chartDaily;

    public ChartSet() {
        this(DEFAULT_LOOKBACK_5M, DEFAULT_LOOKBACK_30M);
    }

    public ChartSet(int lookback5mBars, int lookback30mBars) {
        this.lookback5mBars = Math.max(4, lookback5mBars);
        this.lookback30mBars = Math.max(2, lookback30mBars);

        // Dynamic stateDim formula (default = 192 + 14 + 64 + 6 + 10 + 3 = 289):
        //   5m OHLC (lookback5m * 4)
        // + 5m full indicator vector (14)
        // + 30m OHLC (lookback30m * 4)
        // + 30m combined BB1/BB2 features (6)
        // + Daily context (2 sessions * 5 features = 10)
        // + Position & cooldown state (3)
        this.stateDim = (this.lookback5mBars * 4)
                + IndicatorManager.INDICATOR_COUNT
                + (this.lookback30mBars * 4)
                + 6
                + (DAILY_CONTEXT_SESSIONS * 5)
                + 3;

        this.chart1m = new OneMinuteChart(Math.max(5000, this.lookback30mBars * 45));
        this.chart5m = new FiveMinuteChart(Math.max(1000, this.lookback5mBars * 4));
        this.chart30m = new ThirtyMinuteChart(Math.max(256, this.lookback30mBars * 4));
        this.chartDaily = new DailyChart(30);
    }

    public int getLookback5mBars() {
        return lookback5mBars;
    }

    public int getLookback30mBars() {
        return lookback30mBars;
    }

    public int getStateDim() {
        return stateDim;
    }

    /**
     * Minimum 1-minute bars required so both the 5m lookback and 30m lookback are fully populated.
     */
    public int getRequiredWarmup1mBars() {
        return Math.max(lookback5mBars * 5, lookback30mBars * 30);
    }

    public OneMinuteChart chart1m() { return chart1m; }
    public FiveMinuteChart chart5m() { return chart5m; }
    public ThirtyMinuteChart chart30m() { return chart30m; }
    public DailyChart chartDaily() { return chartDaily; }

    /**
     * Feeds a single 1-minute bar into all four virtual charts simultaneously.
     */
    public void ingestMinuteBar(Bar1M bar) {
        if (bar == null) {
            return;
        }
        chart1m.ingestMinuteBar(bar);
        chart5m.ingestMinuteBar(bar);
        chart30m.ingestMinuteBar(bar);
        chartDaily.ingestMinuteBar(bar);
    }

    /**
     * Fast historical window initialization: resets all charts and replays the trailing
     * warmup slice ending at {@code endIdxInclusive} so all 5m, 30m, and Daily candles align.
     */
    public void syncToBarIndex(Bar1M[] allBars, int endIdxInclusive) {
        reset();
        if (allBars == null || allBars.length == 0) {
            return;
        }
        int clampedEnd = Math.min(allBars.length - 1, Math.max(0, endIdxInclusive));
        // Include ~2 days (2,880 1m bars) prior to clampedEnd so Daily, 30m BB(15), and 5m lookbacks are warm
        int replaySpan = Math.max(getRequiredWarmup1mBars() + 450, 2_880);
        int startIdx = Math.max(0, clampedEnd - replaySpan);

        for (int i = startIdx; i <= clampedEnd; i++) {
            ingestMinuteBar(allBars[i]);
        }
    }

    public boolean hasMinimumWarmup() {
        return chart5m.size() >= lookback5mBars && chart30m.size() >= lookback30mBars;
    }

    /**
     * Exposes the latest 1m ATR(14) value for entry-locked dynamic stop-loss/take-profit brackets.
     */
    public double latestAtr14() {
        ChartCandle latest1m = chart1m.latest();
        if (latest1m != null) {
            double atr = latest1m.indicatorAt(IndicatorManager.ATR_14_INDEX, Double.NaN);
            if (Double.isFinite(atr) && atr > 0.0) {
                return atr;
            }
        }
        ChartCandle latest5m = chart5m.latest();
        if (latest5m != null) {
            double atr = latest5m.indicatorAt(IndicatorManager.ATR_14_INDEX, Double.NaN);
            if (Double.isFinite(atr) && atr > 0.0) {
                return atr;
            }
        }
        return 10.0;
    }

    /**
     * Builds the stationarized multi-timeframe observation vector [stateDim] used by DDQNAgent.
     */
    public double[] buildObservation(int currentPosition, int activeCooldownSide, double normalizedCooldownRem) {
        double[] obs = new double[stateDim];
        ChartCandle latest5m = chart5m.latest();
        ChartCandle latest1m = chart1m.latest();

        double refPrice = (latest5m != null) ? latest5m.close()
                : ((latest1m != null) ? latest1m.close() : 0.0);
        if (refPrice <= 0.0) {
            return obs;
        }

        int ptr = 0;

        // 1. 5m Decision Chart OHLC Lookback (lookback5mBars * 4)
        List<ChartCandle> bars5m = chart5m.getLookback(lookback5mBars);
        int pad5m = lookback5mBars - bars5m.size();
        for (int p = 0; p < pad5m; p++) {
            ptr += 4; // Zero-padded relative to refPrice
        }
        for (ChartCandle c : bars5m) {
            obs[ptr++] = (c.open() - refPrice) / PRICE_SCALE;
            obs[ptr++] = (c.high() - refPrice) / PRICE_SCALE;
            obs[ptr++] = (c.low() - refPrice) / PRICE_SCALE;
            obs[ptr++] = (c.close() - refPrice) / PRICE_SCALE;
        }

        // 2. 5m Decision Chart Full Indicator Snapshot (14 features)
        double[] ind5m = (latest5m != null) ? latest5m.indicatorValues() : new double[IndicatorManager.INDICATOR_COUNT];
        // Indices 0..3: Stochastics (%D in) -> centered to [-1, +1]
        for (int s = 0; s < 4; s++) {
            double stochVal = (s < ind5m.length && Double.isFinite(ind5m[s])) ? ind5m[s] : 50.0;
            obs[ptr++] = (stochVal - 50.0) / 50.0;
        }
        // Index 4: ATR(14) -> scaled by PRICE_SCALE
        double atrVal = (4 < ind5m.length && Double.isFinite(ind5m[4])) ? ind5m[4] : 0.0;
        obs[ptr++] = atrVal / PRICE_SCALE;
        // Indices 5..6: Session VWAP & NY AVWAP -> signed distance from refPrice
        for (int v = 5; v <= 6; v++) {
            double vwapVal = (v < ind5m.length && Double.isFinite(ind5m[v]) && ind5m[v] > 0.0) ? ind5m[v] : refPrice;
            obs[ptr++] = (refPrice - vwapVal) / PRICE_SCALE;
        }
        // Indices 7..9: MACD Line, Signal, Histogram -> scaled by PRICE_SCALE
        for (int m = 7; m <= 9; m++) {
            double macdVal = (m < ind5m.length && Double.isFinite(ind5m[m])) ? ind5m[m] : 0.0;
            obs[ptr++] = macdVal / PRICE_SCALE;
        }
        // Indices 10..13: EMA 21, EMA 42, EMA 84, Smoothed SMA(9,21) -> signed distance from refPrice
        for (int ma = 10; ma <= 13; ma++) {
            double maVal = (ma < ind5m.length && Double.isFinite(ind5m[ma]) && ind5m[ma] > 0.0) ? ind5m[ma] : refPrice;
            obs[ptr++] = (refPrice - maVal) / PRICE_SCALE;
        }

        // 3. 30m Chart OHLC Lookback (lookback30mBars * 4)
        List<ChartCandle> bars30m = chart30m.getLookback(lookback30mBars);
        int pad30m = lookback30mBars - bars30m.size();
        for (int p = 0; p < pad30m; p++) {
            ptr += 4;
        }
        for (ChartCandle c : bars30m) {
            obs[ptr++] = (c.open() - refPrice) / PRICE_SCALE;
            obs[ptr++] = (c.high() - refPrice) / PRICE_SCALE;
            obs[ptr++] = (c.low() - refPrice) / PRICE_SCALE;
            obs[ptr++] = (c.close() - refPrice) / PRICE_SCALE;
        }

        // 4. 30m Combined Bollinger Bands (BB1 1-SD & BB2 2-SD, length=15, SMA) -> 6 features
        double[] bb = chart30m.latestBollingerBands();
        for (int b = 0; b < 5; b++) {
            double bandLevel = (b < bb.length && Double.isFinite(bb[b]) && bb[b] > 0.0) ? bb[b] : refPrice;
            obs[ptr++] = (refPrice - bandLevel) / PRICE_SCALE;
        }
        double zScore = (bb.length > 5 && Double.isFinite(bb[5])) ? bb[5] : 0.0;
        obs[ptr++] = Math.max(-3.0, Math.min(3.0, zScore)) / 3.0;

        // 5. Daily Chart Context (2 sessions * 5 features = 10 features)
        List<ChartCandle> sessions = chartDaily.getRecentSessionsIncludingCurrent(DAILY_CONTEXT_SESSIONS);
        int padDaily = DAILY_CONTEXT_SESSIONS - sessions.size();
        for (int p = 0; p < padDaily; p++) {
            ptr += 5;
        }
        for (ChartCandle d : sessions) {
            obs[ptr++] = (refPrice - d.high()) / PRICE_SCALE;
            obs[ptr++] = (refPrice - d.low()) / PRICE_SCALE;
            obs[ptr++] = d.pointsChange() / PRICE_SCALE;
            obs[ptr++] = d.percentChange();
            obs[ptr++] = Math.log1p(Math.max(0L, d.volume())) / 15.0;
        }

        // 6. Position & Anti-Cascade Cooldown State (3 features)
        obs[ptr++] = (double) currentPosition;
        obs[ptr++] = (double) activeCooldownSide;
        obs[ptr]   = normalizedCooldownRem;

        return obs;
    }

    public void reset() {
        chart1m.reset();
        chart5m.reset();
        chart30m.reset();
        chartDaily.reset();
    }
}
