package net.daveray.ddqn.per;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.List;

/**
 * Sliding-window N-step return accumulator for Multi-Step TD Learning.
 * Accumulates transitions (s_t, a_t, r_t, s_{t+1}, done_t) over up to N steps
 * and emits N-step transitions (s_t, a_t, R_t^{(n)}, s_{t+k}, done_{t+k}, k)
 * where R_t^{(n)} = sum_{i=0}^{k-1} gamma^i * r_{t+i}.
 */
public class NStepBuffer {

    public static class NStepTransition {
        public final double[] state;
        public final int action;
        public final double nStepReward;
        public final double[] nextState;
        public final boolean done;
        public final int actualSteps;

        public NStepTransition(double[] state, int action, double nStepReward,
                               double[] nextState, boolean done, int actualSteps) {
            this.state = state;
            this.action = action;
            this.nStepReward = nStepReward;
            this.nextState = nextState;
            this.done = done;
            this.actualSteps = actualSteps;
        }
    }

    private static class RawStep {
        final double[] state;
        final int action;
        final double reward;
        final double[] nextState;
        final boolean done;

        RawStep(double[] state, int action, double reward, double[] nextState, boolean done) {
            this.state = state;
            this.action = action;
            this.reward = reward;
            this.nextState = nextState;
            this.done = done;
        }
    }

    private final int nStep;
    private final double gamma;
    private final Deque<RawStep> window;

    public NStepBuffer(int nStep, double gamma) {
        if (nStep < 1) {
            throw new IllegalArgumentException("nStep must be >= 1, got: " + nStep);
        }
        this.nStep = nStep;
        this.gamma = gamma;
        this.window = new ArrayDeque<>(nStep + 1);
    }

    public int getNStep() {
        return nStep;
    }

    /**
     * Pushes a single-step transition into the sliding window.
     * Returns any completed N-step transitions ready for the replay buffer.
     * If {@code done} is true, flushes the entire remaining window immediately.
     */
    public List<NStepTransition> add(double[] state, int action, double reward, double[] nextState, boolean done) {
        window.addLast(new RawStep(state, action, reward, nextState, done));

        List<NStepTransition> ready = new ArrayList<>();
        if (done) {
            while (!window.isEmpty()) {
                ready.add(popOldestComputed());
            }
        } else if (window.size() >= nStep) {
            ready.add(popOldestComputed());
        }
        return ready;
    }

    /**
     * Flushes all remaining transitions at an episode boundary (e.g., episode end flatten).
     */
    public List<NStepTransition> flush() {
        List<NStepTransition> remaining = new ArrayList<>(window.size());
        while (!window.isEmpty()) {
            remaining.add(popOldestComputed());
        }
        return remaining;
    }

    public void clear() {
        window.clear();
    }

    private NStepTransition popOldestComputed() {
        RawStep first = window.peekFirst();
        double discountedReturn = 0.0;
        double discount = 1.0;
        double[] terminalNextState = first.nextState;
        boolean terminalDone = first.done;
        int stepsCounted = 0;

        for (RawStep step : window) {
            discountedReturn += discount * step.reward;
            discount *= gamma;
            terminalNextState = step.nextState;
            terminalDone = step.done;
            stepsCounted++;
            if (step.done || stepsCounted >= nStep) {
                break;
            }
        }

        window.removeFirst();
        return new NStepTransition(
                first.state,
                first.action,
                discountedReturn,
                terminalNextState,
                terminalDone,
                stepsCounted
        );
    }
}
