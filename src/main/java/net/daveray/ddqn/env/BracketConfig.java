package net.daveray.ddqn.env;

/**
 * Encapsulates Stop-Loss and Take-Profit bracket configuration supporting both
 * fixed point distances and dynamic ATR(14) multiples.
 *
 * Precedence Rule:
 *   Whenever an explicit fixed point value is provided (--stop-loss or --take-profit),
 *   it strictly overrides the corresponding ATR multiple (--stop-loss-atr or --take-profit-atr).
 */
public record BracketConfig(
        boolean useAtrStop,
        double stopValue,
        boolean useAtrTarget,
        double targetValue
) {
    private static final double MIN_BRACKET_POINTS = 2.0;

    public BracketConfig {
        if (stopValue <= 0.0) {
            throw new IllegalArgumentException("stopValue must be > 0.0, got: " + stopValue);
        }
        if (targetValue <= 0.0) {
            throw new IllegalArgumentException("targetValue must be > 0.0, got: " + targetValue);
        }
    }

    public static BracketConfig defaults() {
        return fixed(15.0, 45.0);
    }

    public static BracketConfig fixed(double stopPoints, double targetPoints) {
        return new BracketConfig(false, stopPoints, false, targetPoints);
    }

    public static BracketConfig atr(double stopAtrMult, double targetAtrMult) {
        return new BracketConfig(true, stopAtrMult, true, targetAtrMult);
    }

    /**
     * Resolves CLI / environment parameters with strict precedence:
     * explicit fixed points win over ATR multiples if both are supplied.
     */
    public static BracketConfig fromCli(Double fixedStopPts, Double atrStopMult,
                                        Double fixedTargetPts, Double atrTargetMult,
                                        double defaultStopPts, double defaultTargetPts) {
        boolean useAtrStop;
        double resolvedStop;
        if (fixedStopPts != null && fixedStopPts > 0.0) {
            useAtrStop = false;
            resolvedStop = fixedStopPts;
        } else if (atrStopMult != null && atrStopMult > 0.0) {
            useAtrStop = true;
            resolvedStop = atrStopMult;
        } else {
            useAtrStop = false;
            resolvedStop = defaultStopPts;
        }

        boolean useAtrTarget;
        double resolvedTarget;
        if (fixedTargetPts != null && fixedTargetPts > 0.0) {
            useAtrTarget = false;
            resolvedTarget = fixedTargetPts;
        } else if (atrTargetMult != null && atrTargetMult > 0.0) {
            useAtrTarget = true;
            resolvedTarget = atrTargetMult;
        } else {
            useAtrTarget = false;
            resolvedTarget = defaultTargetPts;
        }

        return new BracketConfig(useAtrStop, resolvedStop, useAtrTarget, resolvedTarget);
    }

    public double resolveStopLossPoints(double entryAtr14) {
        if (!useAtrStop) {
            return stopValue;
        }
        double safeAtr = (Double.isFinite(entryAtr14) && entryAtr14 > 0.0) ? entryAtr14 : 10.0;
        return Math.max(MIN_BRACKET_POINTS, stopValue * safeAtr);
    }

    public double resolveTakeProfitPoints(double entryAtr14) {
        if (!useAtrTarget) {
            return targetValue;
        }
        double safeAtr = (Double.isFinite(entryAtr14) && entryAtr14 > 0.0) ? entryAtr14 : 10.0;
        return Math.max(MIN_BRACKET_POINTS, targetValue * safeAtr);
    }

    public double resolveStopDistance(double entryAtr14) {
        return resolveStopLossPoints(entryAtr14);
    }

    public double resolveTargetDistance(double entryAtr14) {
        return resolveTakeProfitPoints(entryAtr14);
    }
        
    public String describe() {
        String stopDesc = useAtrStop ? String.format("%.2fxATR", stopValue) : String.format("%.1fpts", stopValue);
        String targetDesc = useAtrTarget ? String.format("%.2fxATR", targetValue) : String.format("%.1fpts", targetValue);
        return "SL=" + stopDesc + " / TP=" + targetDesc;
    }
}
