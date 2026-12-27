package net.daveray.ddqn;

import net.daveray.ddqn.agent.DDQNAgent;
import net.daveray.ddqn.env.MultiTimeframeMarketEnv;



/**
 * Updated Training Harness Execution Flow
 * Notice how clean the high-level execution script remains. The internal timing
 * differences are completely encapsulated within the environment wrapper,
 * meaning your training pipeline can treat it as a standardized step engine:
 * @Deprecated
 * (You can delete MultiTimeframeHarness.java entirely, since it was just 
 * used for generating local mock data).
 **/
@Deprecated
public class MultiTimeframeHarness {
    public static void main(String[] args) {
        // Generating 2,000 mock 1-minute bars (representing roughly 400 distinct 5-minute steps)
        MultiTimeframeMarketEnv.Bar1M[] continuous1mStream = new MultiTimeframeMarketEnv.Bar1M[2000];
        double price = 18500.0;
        for (int i = 0; i < continuous1mStream.length; i++) {
            double open = price + (Math.random() - 0.5) * 2;
            double close = open + (Math.random() - 0.5) * 5;
            double high = Math.max(open, close) + Math.random() * 3;
            double low = Math.min(open, close) - Math.random() * 3;
            continuous1mStream[i] = new MultiTimeframeMarketEnv.Bar1M(open, high, low, close, 100);
            price = close; // Carry close forward to the next bar
        }

        int lookback5mCount = 4; // Look back at the past 4 blocks of 5-minute bars (20 minutes total)
        MultiTimeframeMarketEnv env = new MultiTimeframeMarketEnv(continuous1mStream, lookback5mCount);
        DDQNAgent agent = new DDQNAgent(env.getStateDim(), 3, 64);

        double[] state = env.reset();
        boolean done = false;

        while (!done) {
            int action = agent.selectAction(state);
            
            // Advance the market engine by a full 5-minute block
            MultiTimeframeMarketEnv.StepResult result = env.step5M(action);

            agent.storeTransition(state, action, result.reward, result.nextState, result.done);
            agent.train();

            state = result.nextState;
            done = result.done;
        }
        System.out.println("Multi-Timeframe Training Iteration Complete safely.");
    }
}
