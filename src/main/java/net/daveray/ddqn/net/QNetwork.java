package net.daveray.ddqn.net;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.Random;

public interface QNetwork {

    NetworkArchitecture architecture();

    double[] predict(double[] state);

    void trainStep(double[] state, double[] targetQ, double lr, double isWeight);

    /**
     * Performs a distributional training update (e.g., RAINBOW_IQN) and returns the TD error
     * magnitude used to update Prioritized Experience Replay priorities.
     */
    default double trainDistributionalStep(double[] state, int action, double reward, double[] nextState,
                                           boolean done, double discountFactor, QNetwork targetNet,
                                           double lr, double isWeight, Random rand) {
        throw new UnsupportedOperationException(architecture() + " does not support distributional training.");
    }

    void updateFrom(QNetwork source);

    void saveModel(DataOutputStream dos) throws IOException;

    void loadModel(DataInputStream dis) throws IOException;

    /**
     * Resamples stochastic parameter noise for NoisyNet-enabled architectures.
     * No-op for deterministic networks.
     */
    default void resetNoise(Random rand) {
        // Default no-op
    }

    /**
     * Toggles deterministic evaluation/live mode (disabling parameter noise when true).
     * No-op for deterministic networks.
     */
    default void setEvalMode(boolean evalMode) {
        // Default no-op
    }

    /**
     * Loads a legacy SINGLE checkpoint where the first int read from disk was the Adam step counter t.
     */
    default void loadLegacyModel(DataInputStream dis, int alreadyReadStepT) throws IOException {
        throw new IOException("Legacy checkpoint without header can only be loaded into a SINGLE network.");
    }

    static QNetwork create(NetworkArchitecture arch, int stateDim, int hiddenDim, int actionDim, Random rand) {
        return switch (arch) {
            case SINGLE -> new SingleStreamQNetwork(stateDim, hiddenDim, actionDim, rand);
            case DUELING -> new DuelingQNetwork(stateDim, hiddenDim, actionDim, rand);
            case NOISY_DUELING -> new NoisyDuelingQNetwork(stateDim, hiddenDim, actionDim, rand);
            case RAINBOW_IQN -> new RainbowIQNNetwork(stateDim, hiddenDim, actionDim, 32, 0.25, 0.5, rand);
        };
    }

    static void relu(double[] arr) {
        for (int i = 0; i < arr.length; i++) {
            if (arr[i] < 0.0) arr[i] = 0.0;
        }
    }

    static double[] reluBackward(double[] rawPreActivation, double[] dActivated) {
        double[] dRaw = new double[rawPreActivation.length];
        for (int i = 0; i < rawPreActivation.length; i++) {
            dRaw[i] = (rawPreActivation[i] > 0.0) ? dActivated[i] : 0.0;
        }
        return dRaw;
    }
}
