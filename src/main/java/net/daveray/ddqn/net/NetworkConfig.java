package net.daveray.ddqn.net;

import java.util.Objects;
import java.util.Random;

/**
 * Immutable configuration record encapsulating Q-Network architecture topology,
 * layer widths, optimization rates, N-step horizon, IQN quantile/CVaR settings, and checkpoint paths.
 */
public record NetworkConfig(
        NetworkArchitecture architecture,
        int hiddenDim,
        double learningRate,
        double gradClipNorm,
        int nStep,
        double noisySigmaInit,
        int numQuantiles,
        double cvarAlpha,
        String weightsPath,
        String bestWeightsPath
) {
    public NetworkConfig {
        Objects.requireNonNull(architecture, "architecture must not be null");
        if (hiddenDim < 8) {
            throw new IllegalArgumentException("hiddenDim must be >= 8, got: " + hiddenDim);
        }
        if (learningRate <= 0.0) {
            throw new IllegalArgumentException("learningRate must be > 0.0, got: " + learningRate);
        }
        if (gradClipNorm <= 0.0) {
            throw new IllegalArgumentException("gradClipNorm must be > 0.0, got: " + gradClipNorm);
        }
        if (nStep < 1) {
            throw new IllegalArgumentException("nStep must be >= 1, got: " + nStep);
        }
        if (noisySigmaInit <= 0.0) {
            throw new IllegalArgumentException("noisySigmaInit must be > 0.0, got: " + noisySigmaInit);
        }
        if (numQuantiles < 1) {
            throw new IllegalArgumentException("numQuantiles must be >= 1, got: " + numQuantiles);
        }
        if (cvarAlpha <= 0.0 || cvarAlpha > 1.0) {
            throw new IllegalArgumentException("cvarAlpha must be in (0.0, 1.0], got: " + cvarAlpha);
        }
        if (weightsPath == null || weightsPath.isBlank()) {
            weightsPath = architecture.defaultWeightsPath();
        }
        if (bestWeightsPath == null || bestWeightsPath.isBlank()) {
            bestWeightsPath = architecture.defaultBestWeightsPath();
        }
    }

    public static NetworkConfig singleDefault() {
        return new NetworkConfig(
                NetworkArchitecture.SINGLE,
                64,
                0.001,
                10.0,
                1,
                0.5,
                32,
                1.0,
                NetworkArchitecture.SINGLE.defaultWeightsPath(),
                NetworkArchitecture.SINGLE.defaultBestWeightsPath()
        );
    }

    public static NetworkConfig duelingDefault() {
        return new NetworkConfig(
                NetworkArchitecture.DUELING,
                64,
                0.0005, // Slightly lower LR per Wang et al. Section 4.2 for Dueling + PER
                10.0,
                1,
                0.5,
                32,
                1.0,
                NetworkArchitecture.DUELING.defaultWeightsPath(),
                NetworkArchitecture.DUELING.defaultBestWeightsPath()
        );
    }

    public static NetworkConfig noisyDuelingDefault() {
        return new NetworkConfig(
                NetworkArchitecture.NOISY_DUELING,
                64,
                0.0005,
                10.0,
                3, // Default 3-step bootstrapped returns for Noisy Dueling
                0.5,
                32,
                1.0,
                NetworkArchitecture.NOISY_DUELING.defaultWeightsPath(),
                NetworkArchitecture.NOISY_DUELING.defaultBestWeightsPath()
        );
    }

    public static NetworkConfig rainbowIqnDefault() {
        return new NetworkConfig(
                NetworkArchitecture.RAINBOW_IQN,
                64,
                0.00025, // Slightly lower LR for pairwise Quantile Huber stability
                10.0,
                3,
                0.5,
                32,
                0.25, // Risk-averse CVaR alpha = 0.25 during eval/live inference
                NetworkArchitecture.RAINBOW_IQN.defaultWeightsPath(),
                NetworkArchitecture.RAINBOW_IQN.defaultBestWeightsPath()
        );
    }

    public static NetworkConfig forArchitecture(NetworkArchitecture arch) {
        return switch (arch) {
            case SINGLE -> singleDefault();
            case DUELING -> duelingDefault();
            case NOISY_DUELING -> noisyDuelingDefault();
            case RAINBOW_IQN -> rainbowIqnDefault();
        };
    }

    public NetworkConfig withHiddenDim(int newHiddenDim) {
        return new NetworkConfig(architecture, newHiddenDim, learningRate, gradClipNorm, nStep, noisySigmaInit, numQuantiles, cvarAlpha, weightsPath, bestWeightsPath);
    }

    public NetworkConfig withLearningRate(double newLr) {
        return new NetworkConfig(architecture, hiddenDim, newLr, gradClipNorm, nStep, noisySigmaInit, numQuantiles, cvarAlpha, weightsPath, bestWeightsPath);
    }

    public NetworkConfig withNStep(int newNStep) {
        return new NetworkConfig(architecture, hiddenDim, learningRate, gradClipNorm, newNStep, noisySigmaInit, numQuantiles, cvarAlpha, weightsPath, bestWeightsPath);
    }

    public NetworkConfig withNoisySigmaInit(double newSigmaInit) {
        return new NetworkConfig(architecture, hiddenDim, learningRate, gradClipNorm, nStep, newSigmaInit, numQuantiles, cvarAlpha, weightsPath, bestWeightsPath);
    }

    public NetworkConfig withNumQuantiles(int newNumQuantiles) {
        return new NetworkConfig(architecture, hiddenDim, learningRate, gradClipNorm, nStep, noisySigmaInit, newNumQuantiles, cvarAlpha, weightsPath, bestWeightsPath);
    }

    public NetworkConfig withCvarAlpha(double newCvarAlpha) {
        return new NetworkConfig(architecture, hiddenDim, learningRate, gradClipNorm, nStep, noisySigmaInit, numQuantiles, newCvarAlpha, weightsPath, bestWeightsPath);
    }

    public NetworkConfig withWeightsPaths(String weights, String bestWeights) {
        return new NetworkConfig(architecture, hiddenDim, learningRate, gradClipNorm, nStep, noisySigmaInit, numQuantiles, cvarAlpha, weights, bestWeights);
    }

    public QNetwork createNetwork(int stateDim, int actionDim, Random rand) {
        if (architecture == NetworkArchitecture.NOISY_DUELING) {
            return new NoisyDuelingQNetwork(stateDim, hiddenDim, actionDim, noisySigmaInit, rand);
        }
        if (architecture == NetworkArchitecture.RAINBOW_IQN) {
            return new RainbowIQNNetwork(stateDim, hiddenDim, actionDim, numQuantiles, cvarAlpha, noisySigmaInit, rand);
        }
        return QNetwork.create(architecture, stateDim, hiddenDim, actionDim, rand);
    }
}
