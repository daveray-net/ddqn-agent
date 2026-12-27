package net.daveray.ddqn.eps;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.Objects;

/**
 * Encapsulates exploration rate (epsilon) lifecycle, decay dynamics,
 * checkpoint persistence, and execution-mode awareness.
 */
public final class EpsilonPolicy {

    public enum RunMode {
        BACKTEST,
        EVAL,
        LIVE
    }

    private static final double DEFAULT_INITIAL = 1.0000;
    private static final double DEFAULT_MIN = 0.0500;
    private static final double DEFAULT_DECAY_RATE = 0.995;
    private static final double RESUME_CEILING = 0.1500;

    private final RunMode runMode;
    private final double initialEpsilon;
    private final double minEpsilon;
    private final double decayRate;

    private double currentEpsilon;
    private long decaySteps;
    private boolean resumedFromCheckpoint;

    private EpsilonPolicy(
            RunMode runMode,
            double initialEpsilon,
            double minEpsilon,
            double decayRate
    ) {
        this.runMode = Objects.requireNonNull(runMode, "runMode must not be null");
        this.initialEpsilon = initialEpsilon;
        this.minEpsilon = minEpsilon;
        this.decayRate = decayRate;
        this.decaySteps = 0L;
        this.resumedFromCheckpoint = false;

        // LIVE and EVAL modes enforce strict greedy/deterministic inference from boot
        this.currentEpsilon = isDeterministicMode(runMode) ? 0.0 : initialEpsilon;
    }

    private static boolean isDeterministicMode(RunMode mode) {
        return mode == RunMode.LIVE || mode == RunMode.EVAL;
    }

    public static EpsilonPolicy forMode(RunMode mode) {
        return new EpsilonPolicy(mode, DEFAULT_INITIAL, DEFAULT_MIN, DEFAULT_DECAY_RATE);
    }

    public static EpsilonPolicy custom(
            RunMode mode,
            double initialEpsilon,
            double minEpsilon,
            double decayRate
    ) {
        if (minEpsilon < 0.0 || initialEpsilon < minEpsilon || initialEpsilon > 1.0) {
            throw new IllegalArgumentException("Invalid epsilon bounds");
        }
        if (decayRate <= 0.0 || decayRate > 1.0) {
            throw new IllegalArgumentException("decayRate must be in (0.0, 1.0]");
        }
        return new EpsilonPolicy(mode, initialEpsilon, minEpsilon, decayRate);
    }

    public double current() {
        return isDeterministicMode(runMode) ? 0.0 : currentEpsilon;
    }

    public void stepDecay() {
        if (isDeterministicMode(runMode)) {
            return;
        }
        decaySteps++;
        currentEpsilon = Math.max(minEpsilon, currentEpsilon * decayRate);
    }

    public void writeTo(DataOutputStream out) throws IOException {
        out.writeDouble(currentEpsilon);
        out.writeLong(decaySteps);
    }

    public void readFrom(DataInputStream in) throws IOException {
        double persistedEpsilon = in.readDouble();
        long persistedSteps = in.readLong();

        this.decaySteps = persistedSteps;
        this.resumedFromCheckpoint = true;

        if (isDeterministicMode(runMode)) {
            this.currentEpsilon = 0.0;
        } else {
            this.currentEpsilon = Math.max(minEpsilon, Math.min(persistedEpsilon, RESUME_CEILING));
        }
    }

    /**
     * Handles upgrading legacy .bin checkpoints that predate epsilon serialization.
     */
    public void onLegacyCheckpointLoaded() {
        this.resumedFromCheckpoint = true;
        if (isDeterministicMode(runMode)) {
            this.currentEpsilon = 0.0;
        } else {
            this.currentEpsilon = Math.max(minEpsilon, Math.min(this.currentEpsilon, RESUME_CEILING));
        }
    }

    public RunMode runMode() {
        return runMode;
    }

    public long decaySteps() {
        return decaySteps;
    }

    public boolean isResumedFromCheckpoint() {
        return resumedFromCheckpoint;
    }

    public String describeState() {
        if (runMode == RunMode.LIVE) {
            return "LIVE_GREEDY (Eps: 0.0000 | Exploration Disabled)";
        }
        if (runMode == RunMode.EVAL) {
            return "EVAL_DETERMINISTIC (Eps: 0.0000 | Evaluation Mode)";
        }
        String origin = resumedFromCheckpoint ? "RESUMED" : "FRESH";
        return String.format("%s (Eps: %.4f | Min: %.4f | Steps: %d)",
                origin, currentEpsilon, minEpsilon, decaySteps);
    }
}
