package net.daveray.ddqn.env;

import java.util.ArrayList;
import java.util.List;

/**
 * Immutable index-window specification over the master 1-minute bar array.
 * Keeps rolling lookback windows continuous while strictly bounding episode
 * start/end indices and enforcing a 12-bar (60-minute) embargo between train
 * and validation folds.
 * 
 * 1. --folds 2 (Expanding Training + Sequential Validation Windows)
 * 
 * In WindowSpec.buildExpandingFolds(...), the final one-third of your usable
 * bars is divided into 2 equal validation slices (~16.5% each), and the
 * training window expands forward to cover everything before each validation
 * slice (minus a 60-bar / 1-hour embargo gap):
 * Fold 1: Trains on Days 1–14 (~67% of data)
 *  → 1-hour embargo
 *  → Validates on Days 15–17.5 (~16.5% of data).
 * Fold 2: Expands training to Days 1–17.5 (~83.5% of data)
 *  → 1-hour embargo
 *  → Validates on Days 17.5–21 (~16.5% of data).
 * Stage 2 (Automatic): After both folds finish, those temporary fold models are discarded, 
 * and a fresh model trains on 100% of Days 1–21 up to the winning update count \(S^{*}\).
 * 
 */
public record WindowSpec(
        String label,
        int start1mIdx,
        int end1mIdx,
        int maxEpisode5mSteps,
        boolean deterministic
) {
    public static final int DEFAULT_EMBARGO_1M_BARS = 60; // 12 x 5-minute bars = 60 minutes
    public static final int DEFAULT_MAX_EPISODE_5M_STEPS = 400; // ~1.5 trading days per training episode

    public record CalibrationFold(
            int foldNumber,
            WindowSpec trainWindow,
            WindowSpec valWindow
    ) {}

    public WindowSpec {
        if (start1mIdx < 0) {
            throw new IllegalArgumentException("start1mIdx must be >= 0, got: " + start1mIdx);
        }
        if (end1mIdx <= start1mIdx) {
            throw new IllegalArgumentException("end1mIdx must be > start1mIdx");
        }
    }

    public int span1mBars() {
        return end1mIdx - start1mIdx;
    }

    public static WindowSpec fullTrainWindow(int warmup1mBars, int total1mBars, int maxEpisode5mSteps) {
        return new WindowSpec("FULL_REFIT", warmup1mBars, total1mBars, maxEpisode5mSteps, false);
    }

    /**
     * Builds expanding chronological folds over the master 1-minute bar array.
     * Fold 1: ~67% train -> embargo -> ~16.5% val
     * Fold 2: ~83.5% train -> embargo -> ~16.5% val
     */
    public static List<CalibrationFold> buildExpandingFolds(int warmup1mBars, int total1mBars,
                                                            int numFolds, int maxEpisode5mSteps) {
        int folds = Math.max(2, numFolds);
        int usableBars = total1mBars - warmup1mBars;
        if (usableBars < 1500) {
            throw new IllegalArgumentException("Insufficient bars for walk-forward calibration: " + usableBars);
        }

        // Reserve final ~33% of usable bars across validation folds (e.g., 2 folds x ~16.5% each)
        int totalValBudget = usableBars / 3;
        int valSpan = totalValBudget / folds;
        int firstTrainEnd = total1mBars - totalValBudget;

        List<CalibrationFold> result = new ArrayList<>(folds);
        for (int f = 0; f < folds; f++) {
            int trainStart = warmup1mBars;
            int trainEnd = firstTrainEnd + (f * valSpan);
            int valStart = trainEnd + DEFAULT_EMBARGO_1M_BARS;
            int valEnd = (f == folds - 1) ? total1mBars : (trainEnd + valSpan);

            if (valEnd - valStart < 250) {
                throw new IllegalStateException("Validation slice too narrow on fold " + (f + 1));
            }

            WindowSpec trainSpec = new WindowSpec(
                    "Fold-" + (f + 1) + "-Train",
                    trainStart,
                    trainEnd,
                    maxEpisode5mSteps,
                    false
            );
            WindowSpec valSpec = new WindowSpec(
                    "Fold-" + (f + 1) + "-Val",
                    valStart,
                    valEnd,
                    -1,
                    true
            );
            result.add(new CalibrationFold(f + 1, trainSpec, valSpec));
        }
        return result;
    }
}
