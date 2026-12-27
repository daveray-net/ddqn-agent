package net.daveray.ddqn.env;



/** 
 * Upgraded Multi-Timeframe Environment: MultiTimeframeMarketEnv.java
 * To implement this efficiently using raw arrays, we will create a dedicated 
 * structure for the 1-minute bars and let the environment handle the 
 * structural synthesis of the 5-minute state features dynamically.
 **/
public class MultiTimeframeMarketEnv {

    public static final int ACTION_HOLD = 0;
    public static final int ACTION_BUY  = 1;
    public static final int ACTION_SELL = 2;

    public static final int POSITION_FLAT  = 0;
    public static final int POSITION_LONG  = 1;
    public static final int POSITION_SHORT = -1;

    // Primitives container representing our 1-minute input data stream
    public static class Bar1M {
        public final double open;
        public final double high;
        public final double low;
        public final double close;
        public final double volume;

        public Bar1M(double open, double high, double low, double close, double volume) {
            this.open = open;
            this.high = high;
            this.low = low;
            this.close = close;
            this.volume = volume;
        }
    }

    private final Bar1M[] dataStream; // Comprehensive 1-minute historical array
    private final int lookback5mBars; // How many historical 5-minute bars the agent sees (e.g., 5 past bars)
    private final int stateDim;

    private int current1mIdx;
    private int currentPosition;
    private double entryPrice;
    private final double slippagePoints = 0.50; // Slippage drag factor

    public MultiTimeframeMarketEnv(Bar1M[] dataStream, int lookback5mBars) {
        this.dataStream = dataStream;
        this.lookback5mBars = lookback5mBars;
        // State = (Lookback * 4 OHLC metrics) + current position matrix tracking slot
        this.stateDim = (lookback5mBars * 4) + 1;
        reset();
    }

    public int getStateDim() {
        return this.stateDim;
    }

    public double[] reset() {
        // We need enough 1-minute data points to build our initial 5-minute lookback profile
        this.current1mIdx = (lookback5mBars * 5) - 1; 
        this.currentPosition = POSITION_FLAT;
        this.entryPrice = 0.0;
        return getObservation();
    }

    /**
     * Advances the environment forward by a 5-minute block using 1-minute granularity steps.
     */
    public StepResult step5M(int action) {
        double startingPrice = dataStream[current1mIdx].close;
        double transactionalCost = 0.0;
        double accumulatedReward = 0.0;

        // --- 1. Execute Decision Actions at the 5-Minute Structural Boundary ---
        if (action == ACTION_BUY) {
            if (currentPosition == POSITION_FLAT) {
                currentPosition = POSITION_LONG;
                entryPrice = startingPrice;
                transactionalCost = slippagePoints;
            } else if (currentPosition == POSITION_SHORT) {
                accumulatedReward += (entryPrice - startingPrice);
                currentPosition = POSITION_FLAT;
                entryPrice = 0.0;
                transactionalCost = slippagePoints;
            }
        } else if (action == ACTION_SELL) {
            if (currentPosition == POSITION_FLAT) {
                currentPosition = POSITION_SHORT;
                entryPrice = startingPrice;
                transactionalCost = slippagePoints;
            } else if (currentPosition == POSITION_LONG) {
                accumulatedReward += (currentPriceOffset() - entryPrice); // Flattening long
                currentPosition = POSITION_FLAT;
                entryPrice = 0.0;
                transactionalCost = slippagePoints;
            }
        }

        // --- 2. Step through the next 5 individual 1-minute steps ---
        for (int i = 0; i < 5; i++) {
            if (current1mIdx >= dataStream.length - 1) break;
            
            double prev1mClose = dataStream[current1mIdx].close;
            current1mIdx++;
            double current1mClose = dataStream[current1mIdx].close;

            // Track continuous reward deltas inside the 5-minute block
            if (currentPosition == POSITION_LONG) {
                accumulatedReward += (current1mClose - prev1mClose);
            } else if (currentPosition == POSITION_SHORT) {
                accumulatedReward += (prev1mClose - current1mClose);
            }
        }

        // Deduct transactional cost drag from the step reward block
        accumulatedReward -= transactionalCost;

        boolean done = (current1mIdx >= dataStream.length - 5);
        double[] nextState = done ? new double[stateDim] : getObservation();

        return new StepResult(nextState, accumulatedReward, done);
    }

    private double currentPriceOffset() {
        return dataStream[current1mIdx].close;
    }

    /**
     * Aggregates historical 1-minute bars into synthetic 5-minute vectors for the agent's observation state.
     */
    private double[] getObservation() {
        double[] obs = new double[stateDim];
        double currentBasePrice = dataStream[current1mIdx].close;
        int obsPtr = 0;

        // Unroll historical 1-minute blocks backward to synthesize distinct 5-minute segments
        for (int b = lookback5mBars - 1; b >= 0; b--) {
            int end1mOffset = current1mIdx - (b * 5);
            int start1mOffset = end1mOffset - 4;

            double open5m = dataStream[start1mOffset].open;
            double close5m = dataStream[end1mOffset].close;
            double high5m = Double.MIN_VALUE;
            double low5m = Double.MAX_VALUE;

            for (int i = start1mOffset; i <= end1mOffset; i++) {
                if (dataStream[i].high > high5m) high5m = dataStream[i].high;
                if (dataStream[i].low < low5m) low5m = dataStream[i].low;
            }

            // Normalize feature steps against current baseline price to stabilize Adam gradients
            obs[obsPtr++] = (open5m - currentBasePrice) / 20.0;
            obs[obsPtr++] = (high5m - currentBasePrice) / 20.0;
            obs[obsPtr++] = (low5m - currentBasePrice) / 20.0;
            obs[obsPtr++] = (close5m - currentBasePrice) / 20.0;
        }

        // Inject the active transactional position state context as the final parameter
        obs[obsPtr] = (double) currentPosition;

        return obs;
    }

    public static class StepResult {
        public final double[] nextState;
        public final double reward;
        public final boolean done;

        public StepResult(double[] nextState, double reward, boolean done) {
            this.nextState = nextState;
            this.reward = reward;
            this.done = done;
        }
    }
}
