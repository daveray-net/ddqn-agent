package net.daveray.ddqn.util;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.TreeMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import net.daveray.ddqn.agent.DDQNAgent;
import net.daveray.ddqn.net.NetworkArchitecture;
import net.daveray.ddqn.net.RainbowIQNNetwork;
import net.daveray.ddqn.util.CalibrationPlotterUtil.LedgerStats;
import net.daveray.ddqn.util.CalibrationPlotterUtil.MilestonePoint;

/**
 * Training Log Parsers, Checkpoint Binary Diagnostics & Training/Walk-Forward SVG Builders
 * for the 289-Feature Rainbow IQN Pipeline.
 */
public final class TrainingAnalyticsUtil {

    private static final int DEFAULT_HIDDEN_DIM = 64;
    private static final int DEFAULT_ACTION_DIM = 3;
    private static final double ZERO_EPS = 1e-6;

    private static final Pattern PROMOTION_PATTERN = Pattern.compile(
            ".*(PROMOT|REJECT|Incumbent|Candidate|Shadow|Champion).*", Pattern.CASE_INSENSITIVE
    );

    public record CalibrationSummary(
            int foldCount,
            int optimalUpdates,
            double bestMeanScore,
            String stage1Svg
    ) {}

    public record WeightHealthSummary(
            String fileName,
            boolean exists,
            int globalStep,
            int stateDim,
            double sharedWeightStd,
            int sharedDeadRelus,
            int sharedZeroInputs,
            double meanNoisySigma,
            int nonFiniteCount
    ) {
        public static WeightHealthSummary missing(String name) {
            return new WeightHealthSummary(name, false, 0, 0, 0.0, 0, 0, 0.0, 0);
        }
    }

    public record LiveSessionPoint(
            String label,
            int tradeCount,
            double sessionPnL,
            double cumulativePnL,
            boolean active
    ) {}

    public record LiveHistorySummary(
            int sessionCount,
            List<Path> orderedLedgers,
            List<LiveSessionPoint> sessions,
            String learningCurveSvg
    ) {
        public static LiveHistorySummary empty() {
            return new LiveHistorySummary(
                    0,
                    List.of(),
                    List.of(),
                    emptySvg(640, 225, "No live walk-forward sessions recorded yet.")
            );
        }
    }

    private TrainingAnalyticsUtil() {}

    public static Path resolveFirstExisting(Path dir, String... candidates) {
        for (String c : candidates) {
            Path p = dir.resolve(c);
            if (Files.exists(p)) return p;
        }
        return dir.resolve(candidates[0]);
    }

    public static CalibrationSummary analyzeCalibrationCurve(Path calibLog) throws IOException {
        List<MilestonePoint> milestones = CalibrationPlotterUtil.parseCalibrationLog(calibLog);

        Map<Integer, Map<Integer, Double>> stepFoldScores = new TreeMap<>();
        int maxFoldSeen = 0;
        for (MilestonePoint mp : milestones) {
            stepFoldScores.computeIfAbsent(mp.updates(), k -> new TreeMap<>()).put(mp.fold(), mp.score());
            if (mp.fold() > maxFoldSeen) maxFoldSeen = mp.fold();
        }
        int foldCount = Math.max(maxFoldSeen, 3);

        List<Integer> updateSteps = new ArrayList<>(stepFoldScores.keySet());
        List<List<Double>> perFoldSeries = new ArrayList<>();
        for (int f = 1; f <= foldCount; f++) perFoldSeries.add(new ArrayList<>());
        List<Double> meanScores = new ArrayList<>();

        int optimalUpdates = 0;
        double bestMeanScore = Double.NEGATIVE_INFINITY;

        for (int upd : updateSteps) {
            Map<Integer, Double> fm = stepFoldScores.get(upd);
            double sum = 0.0;
            int count = 0;
            for (int f = 1; f <= foldCount; f++) {
                Double val = fm.get(f);
                if (val != null) {
                    perFoldSeries.get(f - 1).add(val);
                    sum += val;
                    count++;
                } else {
                    perFoldSeries.get(f - 1).add(Double.NaN);
                }
            }
            double mean = count > 0 ? (sum / count) : 0.0;
            meanScores.add(mean);
            if (mean > bestMeanScore) {
                bestMeanScore = mean;
                optimalUpdates = upd;
            }
        }
        if (updateSteps.isEmpty()) bestMeanScore = 0.0;

        String svg = buildMultiFoldStage1Svg(updateSteps, perFoldSeries, meanScores, optimalUpdates);
        return new CalibrationSummary(foldCount, optimalUpdates, bestMeanScore, svg);
    }

    /**
     * Collects archived live ledgers from logs/live_history/live_trades_*.tsv (sorted chronologically)
     * plus the active logs/live_trades.tsv, building a cumulative learning curve SVG with session boundaries.
     */
    public static LiveHistorySummary analyzeLiveHistory(Path logsDir) throws IOException {
        List<Path> ordered = new ArrayList<>();
        Path historyDir = logsDir.resolve("live_history");
        if (Files.isDirectory(historyDir)) {
            try (Stream<Path> stream = Files.list(historyDir)) {
                stream.filter(Files::isRegularFile)
                      .filter(p -> {
                          String name = p.getFileName().toString();
                          return name.startsWith("live_trades_") && name.endsWith(".tsv");
                      })
                      .sorted(Comparator.comparing(p -> p.getFileName().toString()))
                      .forEach(ordered::add);
            }
        }
        Path activeLive = logsDir.resolve("live_trades.tsv");
        if (Files.exists(activeLive)) {
            ordered.add(activeLive);
        }

        List<LiveSessionPoint> sessions = new ArrayList<>();
        List<Path> nonEmptyLedgers = new ArrayList<>();
        List<Double> tradeEquityCurve = new ArrayList<>();
        List<Integer> boundaryTradeIndices = new ArrayList<>();
        List<String> boundaryLabels = new ArrayList<>();

        tradeEquityCurve.add(0.0);
        double runningPnL = 0.0;
        int sessionNum = 0;

        for (Path ledger : ordered) {
            boolean isActive = ledger.equals(activeLive);
            List<String> lines = Files.readAllLines(ledger, StandardCharsets.UTF_8);
            int tradesInFile = 0;
            double filePnL = 0.0;

            for (int i = 1; i < lines.size(); i++) {
                String line = lines.get(i).trim();
                if (line.isEmpty()) continue;
                String[] cols = line.split("\t");
                if (cols.length < 8) continue;
                try {
                    double pnl = Double.parseDouble(cols[7].trim());
                    tradesInFile++;
                    filePnL += pnl;
                    runningPnL += pnl;
                    tradeEquityCurve.add(runningPnL);
                } catch (NumberFormatException ignored) {
                }
            }

            if (tradesInFile > 0) {
                sessionNum++;
                nonEmptyLedgers.add(ledger);
                String label = isActive ? ("Active (S" + sessionNum + ")") : ("S" + sessionNum);
                sessions.add(new LiveSessionPoint(label, tradesInFile, filePnL, runningPnL, isActive));
                boundaryTradeIndices.add(tradeEquityCurve.size() - 1);
                boundaryLabels.add(label);
            }
        }

        if (sessions.isEmpty()) {
            return LiveHistorySummary.empty();
        }

        String svg = buildLiveLearningCurveSvg(tradeEquityCurve, sessions, boundaryTradeIndices, boundaryLabels);
        return new LiveHistorySummary(sessions.size(), nonEmptyLedgers, sessions, svg);
    }

    public static List<String> extractRefitDecisions(Path logPath, int maxLines) throws IOException {
        if (!Files.exists(logPath)) return List.of();
        List<String> matches = new ArrayList<>();
        for (String line : Files.readAllLines(logPath, StandardCharsets.UTF_8)) {
            Matcher m = PROMOTION_PATTERN.matcher(line);
            if (m.matches()) {
                matches.add(line.trim());
            }
        }
        if (matches.size() <= maxLines) return matches;
        return matches.subList(matches.size() - maxLines, matches.size());
    }

    public static String latestGateOutcome(List<String> refitDecisions) {
        for (int i = refitDecisions.size() - 1; i >= 0; i--) {
            String upper = refitDecisions.get(i).toUpperCase(Locale.US);
            if (upper.contains("PROMOTED")) return "PROMOTED";
            if (upper.contains("REJECTED") || upper.contains("RETAINED")) return "REJECTED";
        }
        return "PENDING";
    }

    public static WeightHealthSummary inspectCheckpoint(Path file) {
        String name = file.getFileName().toString();
        if (!Files.exists(file)) return WeightHealthSummary.missing(name);

        try (DataInputStream dis = new DataInputStream(new BufferedInputStream(Files.newInputStream(file)))) {
            long fileSize = Files.size(file);
            int magic = dis.readInt();
            if (magic != DDQNAgent.CHECKPOINT_MAGIC) return WeightHealthSummary.missing(name);

            NetworkArchitecture arch = NetworkArchitecture.fromTypeId(dis.readInt());
            int globalStep = dis.readInt();
            int hiddenDim = DEFAULT_HIDDEN_DIM;
            int actionDim = DEFAULT_ACTION_DIM;
            int streamDim = Math.max(16, hiddenDim / 2);

            long fixedBytes = 24L * ((long) RainbowIQNNetwork.COSINE_EMBEDDING_DIM * hiddenDim + hiddenDim)
                    + 48L * ((long) hiddenDim * streamDim + streamDim) * 2
                    + 48L * ((long) streamDim * 1 + 1)
                    + 48L * ((long) streamDim * actionDim + actionDim);
            long perInputBytes = 24L * hiddenDim;
            int stateDim = -1;
            for (long epsBytes : new long[]{16L, 0L}) {
                long firstLayerBytes = fileSize - 12L - fixedBytes - epsBytes - (24L * hiddenDim);
                if (firstLayerBytes > 0 && firstLayerBytes % perInputBytes == 0) {
                    stateDim = (int) (firstLayerBytes / perInputBytes);
                    break;
                }
            }
            if (stateDim <= 0 || arch != NetworkArchitecture.RAINBOW_IQN) {
                return WeightHealthSummary.missing(name);
            }

            double[] w = new double[stateDim * hiddenDim];
            double[] maxIn = new double[hiddenDim];
            double[] maxOut = new double[stateDim];
            double sumW = 0.0;
            int nonFinite = 0;
            int idx = 0;
            for (int i = 0; i < stateDim; i++) {
                for (int j = 0; j < hiddenDim; j++) {
                    double val = dis.readDouble();
                    dis.readDouble();
                    dis.readDouble();
                    w[idx++] = val;
                    if (!Double.isFinite(val)) {
                        nonFinite++;
                    } else {
                        sumW += val;
                        double abs = Math.abs(val);
                        if (abs > maxIn[j]) maxIn[j] = abs;
                        if (abs > maxOut[i]) maxOut[i] = abs;
                    }
                }
            }
            double[] b = new double[hiddenDim];
            for (int j = 0; j < hiddenDim; j++) {
                b[j] = dis.readDouble();
                dis.readDouble();
                dis.readDouble();
                if (!Double.isFinite(b[j])) nonFinite++;
            }

            double meanW = sumW / w.length;
            double sqSum = 0.0;
            for (double val : w) {
                if (Double.isFinite(val)) sqSum += (val - meanW) * (val - meanW);
            }
            double stdW = Math.sqrt(sqSum / w.length);

            int zeroInputs = 0;
            for (int i = 0; i < stateDim; i++) {
                if (maxOut[i] < ZERO_EPS) zeroInputs++;
            }
            int deadRelus = 0;
            for (int j = 0; j < hiddenDim; j++) {
                if (maxIn[j] < ZERO_EPS && b[j] <= ZERO_EPS) deadRelus++;
            }

            skipDoubles(dis, 3L * ((long) RainbowIQNNetwork.COSINE_EMBEDDING_DIM * hiddenDim + hiddenDim));

            double[] sigAcc = new double[2];
            readNoisySigmas(dis, hiddenDim, streamDim, sigAcc);
            readNoisySigmas(dis, streamDim, 1, sigAcc);
            readNoisySigmas(dis, hiddenDim, streamDim, sigAcc);
            readNoisySigmas(dis, streamDim, actionDim, sigAcc);

            double meanSig = sigAcc[1] > 0 ? (sigAcc[0] / sigAcc[1]) : 0.0;
            return new WeightHealthSummary(name, true, globalStep, stateDim, stdW, deadRelus, zeroInputs, meanSig, nonFinite);
        } catch (IOException e) {
            return WeightHealthSummary.missing(name);
        }
    }

    private static void skipDoubles(DataInputStream dis, long count) throws IOException {
        for (long i = 0; i < count; i++) dis.readDouble();
    }

    private static void readNoisySigmas(DataInputStream dis, int in, int out, double[] acc) throws IOException {
        long totalParams = (long) in * out + out;
        for (long i = 0; i < totalParams; i++) {
            dis.readDouble();
            dis.readDouble();
            dis.readDouble();
            double sig = dis.readDouble();
            dis.readDouble();
            dis.readDouble();
            if (Double.isFinite(sig)) {
                acc[0] += Math.abs(sig);
                acc[1] += 1.0;
            }
        }
    }

    // --- SVG BUILDERS ---

    public static String buildLiveLearningCurveSvg(List<Double> equityCurve,
                                                   List<LiveSessionPoint> sessions,
                                                   List<Integer> boundaryIndices,
                                                   List<String> boundaryLabels) {
        int w = 640, h = 235, padL = 58, padR = 18, padT = 22, padB = 26;
        int plotW = w - padL - padR, plotH = h - padT - padB;
        if (equityCurve.size() <= 1) {
            return emptySvg(w, h, "No live walk-forward trades recorded yet.");
        }

        double minY = Collections.min(equityCurve);
        double maxY = Collections.max(equityCurve);
        if (minY == maxY) { minY -= 100.0; maxY += 100.0; }
        double span = maxY - minY;
        minY -= span * 0.08;
        maxY += span * 0.12;

        StringBuilder sb = new StringBuilder();
        sb.append(String.format(Locale.US, "<svg viewBox=\"0 0 %d %d\" class=\"chart-svg\">", w, h));
        appendGridAndZero(sb, w, padL, padR, padT, plotH, minY, maxY, "$%.0f");

        int totalPts = equityCurve.size();
        // Draw vertical session/refit boundary markers
        for (int b = 0; b < boundaryIndices.size(); b++) {
            int tradeIdx = boundaryIndices.get(b);
            double xPx = padL + ((double) tradeIdx / (totalPts - 1)) * plotW;
            boolean isLast = (b == boundaryIndices.size() - 1);
            String strokeCol = isLast ? "#38bdf8" : "#64748b";
            sb.append(String.format(Locale.US,
                    "<line x1=\"%.1f\" y1=\"%d\" x2=\"%.1f\" y2=\"%d\" stroke=\"%s\" stroke-width=\"1.1\" stroke-dasharray=\"3,3\" opacity=\"0.75\"/>",
                    xPx, padT, xPx, padT + plotH, strokeCol));
            if (boundaryIndices.size() <= 14 || b % 2 == 0 || isLast) {
                sb.append(String.format(Locale.US,
                        "<text x=\"%.1f\" y=\"%d\" fill=\"%s\" font-size=\"9\" text-anchor=\"end\">%s</text>",
                        xPx - 2.0, padT - 6, strokeCol, escapeHtml(boundaryLabels.get(b))));
            }
        }

        // Downsample equity curve if > 600 points while keeping endpoints
        int maxDraw = 600;
        StringBuilder pts = new StringBuilder();
        if (totalPts <= maxDraw) {
            for (int i = 0; i < totalPts; i++) {
                double xPx = padL + ((double) i / (totalPts - 1)) * plotW;
                pts.append(String.format(Locale.US, "%.1f,%.1f ", xPx, mapY(equityCurve.get(i), minY, maxY, padT, plotH)));
            }
        } else {
            double step = (double) (totalPts - 1) / (maxDraw - 1);
            for (int i = 0; i < maxDraw; i++) {
                int srcIdx = Math.min((int) Math.round(i * step), totalPts - 1);
                double xPx = padL + ((double) srcIdx / (totalPts - 1)) * plotW;
                pts.append(String.format(Locale.US, "%.1f,%.1f ", xPx, mapY(equityCurve.get(srcIdx), minY, maxY, padT, plotH)));
            }
        }

        double finalPnL = equityCurve.get(totalPts - 1);
        String lineColor = finalPnL >= 0.0 ? "#38bdf8" : "#f87171";
        sb.append(String.format(Locale.US, "<polyline fill=\"none\" stroke=\"%s\" stroke-width=\"2.2\" points=\"%s\"/>",
                lineColor, pts));

        // Plot session end-point markers with hover tooltips
        for (int b = 0; b < boundaryIndices.size() && b < sessions.size(); b++) {
            int tradeIdx = boundaryIndices.get(b);
            LiveSessionPoint sp = sessions.get(b);
            double xPx = padL + ((double) tradeIdx / (totalPts - 1)) * plotW;
            double yPx = mapY(sp.cumulativePnL(), minY, maxY, padT, plotH);
            String dotCol = sp.sessionPnL() >= 0.0 ? "#4ade80" : "#f87171";
            sb.append(String.format(Locale.US,
                    "<circle cx=\"%.1f\" cy=\"%.1f\" r=\"3.2\" fill=\"%s\" stroke=\"#0b1120\" stroke-width=\"1\"><title>%s: %d trades | Session $%+.2f | Cum $%+.2f</title></circle>",
                    xPx, yPx, dotCol, escapeHtml(sp.label()), sp.tradeCount(), sp.sessionPnL(), sp.cumulativePnL()));
        }

        sb.append(String.format(Locale.US, "<text x=\"%d\" y=\"%d\" fill=\"#94a3b8\" font-size=\"9.5\">Live Trade #1</text>", padL, h - 7));
        sb.append(String.format(Locale.US, "<text x=\"%d\" y=\"%d\" fill=\"#94a3b8\" font-size=\"9.5\" text-anchor=\"end\">Live Trade #%,d across %d session(s)</text>",
                w - padR, h - 7, totalPts - 1, sessions.size()));
        sb.append("</svg>");
        return sb.toString();
    }

    public static String buildMultiFoldStage1Svg(List<Integer> steps, List<List<Double>> folds,
                                                 List<Double> mean, int optimalUpdates) {
        int w = 640, h = 235, padL = 56, padR = 18, padT = 22, padB = 26;
        int plotW = w - padL - padR, plotH = h - padT - padB;
        if (steps.isEmpty()) return emptySvg(w, h, "No [CALIB FOLD] milestones found in log.");

        double minY = Double.POSITIVE_INFINITY, maxY = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < steps.size(); i++) {
            for (List<Double> fSeries : folds) {
                double v = fSeries.get(i);
                if (!Double.isNaN(v)) {
                    minY = Math.min(minY, v);
                    maxY = Math.max(maxY, v);
                }
            }
            double m = mean.get(i);
            if (!Double.isNaN(m)) {
                minY = Math.min(minY, m);
                maxY = Math.max(maxY, m);
            }
        }
        if (minY == maxY) { minY -= 100.0; maxY += 100.0; }
        double span = maxY - minY;
        minY -= span * 0.08;
        maxY += span * 0.12;

        String[] foldColors = {"#60a5fa", "#c084fc", "#facc15", "#2dd4bf"};
        StringBuilder sb = new StringBuilder();
        sb.append(String.format(Locale.US, "<svg viewBox=\"0 0 %d %d\" class=\"chart-svg\">", w, h));
        appendGridAndZero(sb, w, padL, padR, padT, plotH, minY, maxY, "%.0f");

        int n = steps.size();
        List<StringBuilder> foldPts = new ArrayList<>();
        for (int f = 0; f < folds.size(); f++) foldPts.add(new StringBuilder());
        StringBuilder meanPts = new StringBuilder();

        for (int i = 0; i < n; i++) {
            double xPx = (n == 1) ? (padL + plotW / 2.0) : (padL + ((double) i / (n - 1)) * plotW);
            int upd = steps.get(i);
            if (upd == optimalUpdates) {
                sb.append(String.format(Locale.US,
                        "<line x1=\"%.1f\" y1=\"%d\" x2=\"%.1f\" y2=\"%d\" stroke=\"#fb923c\" stroke-width=\"1.5\" stroke-dasharray=\"5,3\"/>",
                        xPx, padT, xPx, padT + plotH));
                sb.append(String.format(Locale.US,
                        "<text x=\"%.1f\" y=\"%d\" fill=\"#fb923c\" font-size=\"10\" font-weight=\"bold\" text-anchor=\"middle\">S* = %,d</text>",
                        xPx, padT - 6, optimalUpdates));
            }
            int labelStride = Math.max(1, n / 10);
            if (i % labelStride == 0 || i == n - 1) {
                sb.append(String.format(Locale.US,
                        "<text x=\"%.1f\" y=\"%d\" fill=\"#94a3b8\" font-size=\"9.5\" text-anchor=\"middle\">%dk</text>",
                        xPx, h - 7, upd / 1000));
            }
            for (int f = 0; f < folds.size(); f++) {
                double v = folds.get(f).get(i);
                if (!Double.isNaN(v)) {
                    foldPts.get(f).append(String.format(Locale.US, "%.1f,%.1f ", xPx, mapY(v, minY, maxY, padT, plotH)));
                }
            }
            meanPts.append(String.format(Locale.US, "%.1f,%.1f ", xPx, mapY(mean.get(i), minY, maxY, padT, plotH)));
        }

        for (int f = 0; f < folds.size(); f++) {
            if (foldPts.get(f).length() > 0) {
                sb.append(String.format(Locale.US, "<polyline fill=\"none\" stroke=\"%s\" stroke-width=\"1.6\" opacity=\"0.85\" points=\"%s\"/>",
                        foldColors[f % foldColors.length], foldPts.get(f)));
            }
        }
        sb.append(String.format(Locale.US, "<polyline fill=\"none\" stroke=\"#4ade80\" stroke-width=\"2.4\" points=\"%s\"/>", meanPts));
        sb.append("</svg>");
        return sb.toString();
    }

    public static String buildEquityDrawdownSvg(LedgerStats stats) {
        int w = 640, h = 235, padL = 58, padR = 18, padT = 18, padB = 26;
        int plotW = w - padL - padR, plotH = h - padT - padB;
        List<Double> eq = stats.cumulativeEquity();
        List<Double> dd = stats.perGameDrawdownSeries();
        if (eq.size() <= 1) return emptySvg(w, h, "No trades in calibrated_refit_trades.tsv");

        double minY = Math.min(Collections.min(eq), Collections.min(dd));
        double maxY = Math.max(Collections.max(eq), 0.0);
        if (minY == maxY) { minY -= 100.0; maxY += 100.0; }
        double span = maxY - minY;
        minY -= span * 0.06;
        maxY += span * 0.08;

        StringBuilder sb = new StringBuilder();
        sb.append(String.format(Locale.US, "<svg viewBox=\"0 0 %d %d\" class=\"chart-svg\">", w, h));
        appendGridAndZero(sb, w, padL, padR, padT, plotH, minY, maxY, "$%.0f");

        double zeroY = mapY(0.0, minY, maxY, padT, plotH);
        List<Double> dsEq = downsample(eq, 500);
        List<Double> dsDd = downsample(dd, 500);
        int n = dsEq.size();

        StringBuilder eqPts = new StringBuilder();
        StringBuilder ddPoly = new StringBuilder(String.format(Locale.US, "%.1f,%.1f ", (double) padL, zeroY));
        for (int i = 0; i < n; i++) {
            double xPx = padL + ((double) i / (n - 1)) * plotW;
            eqPts.append(String.format(Locale.US, "%.1f,%.1f ", xPx, mapY(dsEq.get(i), minY, maxY, padT, plotH)));
            ddPoly.append(String.format(Locale.US, "%.1f,%.1f ", xPx, mapY(dsDd.get(i), minY, maxY, padT, plotH)));
        }
        ddPoly.append(String.format(Locale.US, "%.1f,%.1f", (double) (padL + plotW), zeroY));

        sb.append(String.format(Locale.US, "<polygon fill=\"rgba(248, 113, 113, 0.25)\" points=\"%s\"/>", ddPoly));
        sb.append(String.format(Locale.US, "<polyline fill=\"none\" stroke=\"#4ade80\" stroke-width=\"1.8\" points=\"%s\"/>", eqPts));
        sb.append(String.format(Locale.US, "<text x=\"%d\" y=\"%d\" fill=\"#94a3b8\" font-size=\"9.5\">Trade #1</text>", padL, h - 7));
        sb.append(String.format(Locale.US, "<text x=\"%d\" y=\"%d\" fill=\"#94a3b8\" font-size=\"9.5\" text-anchor=\"end\">Trade #%,d (%dW / %dL games)</text>",
                w - padR, h - 7, stats.totalTrades(), stats.gamesWon(), stats.gamesLost()));
        sb.append("</svg>");
        return sb.toString();
    }

    public static String buildLongShortSvg(LedgerStats stats) {
        int w = 640, h = 235, padL = 58, padR = 18, padT = 18, padB = 26;
        int plotW = w - padL - padR, plotH = h - padT - padB;
        List<Double> longEq = stats.longEquity();
        List<Double> shortEq = stats.shortEquity();
        if (longEq.size() <= 1 && shortEq.size() <= 1) return emptySvg(w, h, "No directional trades available.");

        double minY = Math.min(Collections.min(longEq), Collections.min(shortEq));
        double maxY = Math.max(Collections.max(longEq), Collections.max(shortEq));
        if (minY == maxY) { minY -= 100.0; maxY += 100.0; }
        double span = maxY - minY;
        minY -= span * 0.08;
        maxY += span * 0.08;

        StringBuilder sb = new StringBuilder();
        sb.append(String.format(Locale.US, "<svg viewBox=\"0 0 %d %d\" class=\"chart-svg\">", w, h));
        appendGridAndZero(sb, w, padL, padR, padT, plotH, minY, maxY, "$%.0f");

        List<Double> dsL = downsample(longEq, 500);
        List<Double> dsS = downsample(shortEq, 500);
        int n = dsL.size();
        StringBuilder ptsL = new StringBuilder();
        StringBuilder ptsS = new StringBuilder();
        for (int i = 0; i < n; i++) {
            double xPx = padL + ((double) i / (n - 1)) * plotW;
            ptsL.append(String.format(Locale.US, "%.1f,%.1f ", xPx, mapY(dsL.get(i), minY, maxY, padT, plotH)));
            ptsS.append(String.format(Locale.US, "%.1f,%.1f ", xPx, mapY(dsS.get(i), minY, maxY, padT, plotH)));
        }
        sb.append(String.format(Locale.US, "<polyline fill=\"none\" stroke=\"#38bdf8\" stroke-width=\"1.9\" points=\"%s\"/>", ptsL));
        sb.append(String.format(Locale.US, "<polyline fill=\"none\" stroke=\"#f472b6\" stroke-width=\"1.9\" points=\"%s\"/>", ptsS));
        sb.append(String.format(Locale.US, "<text x=\"%d\" y=\"%d\" fill=\"#94a3b8\" font-size=\"9.5\">Trade #1</text>", padL, h - 7));
        sb.append(String.format(Locale.US, "<text x=\"%d\" y=\"%d\" fill=\"#94a3b8\" font-size=\"9.5\" text-anchor=\"end\">Trade #%,d</text>", w - padR, h - 7, stats.totalTrades()));
        sb.append("</svg>");
        return sb.toString();
    }

    public static String buildMultiFoldValSvg(List<LedgerStats> foldStats) {
        int w = 640, h = 235, padL = 58, padR = 18, padT = 18, padB = 26;
        int plotW = w - padL - padR, plotH = h - padT - padB;

        double minY = 0.0, maxY = 0.0;
        boolean hasData = false;
        for (LedgerStats fs : foldStats) {
            if (fs.cumulativeEquity().size() > 1) {
                hasData = true;
                minY = Math.min(minY, Collections.min(fs.cumulativeEquity()));
                maxY = Math.max(maxY, Collections.max(fs.cumulativeEquity()));
            }
        }
        if (!hasData) return emptySvg(w, h, "No validation fold ledgers found.");
        if (minY == maxY) { minY -= 100.0; maxY += 100.0; }
        double span = maxY - minY;
        minY -= span * 0.08;
        maxY += span * 0.08;

        String[] colors = {"#60a5fa", "#c084fc", "#facc15", "#2dd4bf"};
        StringBuilder sb = new StringBuilder();
        sb.append(String.format(Locale.US, "<svg viewBox=\"0 0 %d %d\" class=\"chart-svg\">", w, h));
        appendGridAndZero(sb, w, padL, padR, padT, plotH, minY, maxY, "$%.0f");

        StringBuilder footer = new StringBuilder();
        for (int f = 0; f < foldStats.size(); f++) {
            LedgerStats fs = foldStats.get(f);
            List<Double> eq = fs.cumulativeEquity();
            if (eq.size() > 1) {
                List<Double> ds = downsample(eq, 450);
                StringBuilder pts = new StringBuilder();
                for (int i = 0; i < ds.size(); i++) {
                    double xPx = padL + ((double) i / (ds.size() - 1)) * plotW;
                    pts.append(String.format(Locale.US, "%.1f,%.1f ", xPx, mapY(ds.get(i), minY, maxY, padT, plotH)));
                }
                sb.append(String.format(Locale.US, "<polyline fill=\"none\" stroke=\"%s\" stroke-width=\"1.85\" points=\"%s\"/>",
                        colors[f % colors.length], pts));
            }
            if (f > 0) footer.append(" | ");
            footer.append(String.format(Locale.US, "F%d: %d tr ($%+.0f)", f + 1, fs.totalTrades(), fs.netPnL()));
        }
        sb.append(String.format(Locale.US, "<text x=\"%d\" y=\"%d\" fill=\"#94a3b8\" font-size=\"9.5\">Val Trade #1</text>", padL, h - 7));
        sb.append(String.format(Locale.US, "<text x=\"%d\" y=\"%d\" fill=\"#94a3b8\" font-size=\"9.5\" text-anchor=\"end\">%s</text>", w - padR, h - 7, footer));
        sb.append("</svg>");
        return sb.toString();
    }

    public static String buildShadowComparisonSvg(LedgerStats inc, LedgerStats cand) {
        int w = 640, h = 210, padL = 58, padR = 18, padT = 18, padB = 26;
        int plotW = w - padL - padR, plotH = h - padT - padB;

        List<Double> eqI = inc.cumulativeEquity();
        List<Double> eqC = cand.cumulativeEquity();
        if (eqI.size() <= 1 && eqC.size() <= 1) return emptySvg(w, h, "No shadow A/B trades recorded yet.");

        double minY = Math.min(Collections.min(eqI), Collections.min(eqC));
        double maxY = Math.max(Collections.max(eqI), Collections.max(eqC));
        if (minY == maxY) { minY -= 50.0; maxY += 50.0; }
        double span = maxY - minY;
        minY -= span * 0.1;
        maxY += span * 0.1;

        StringBuilder sb = new StringBuilder();
        sb.append(String.format(Locale.US, "<svg viewBox=\"0 0 %d %d\" class=\"chart-svg\">", w, h));
        appendGridAndZero(sb, w, padL, padR, padT, plotH, minY, maxY, "$%.0f");

        if (eqI.size() > 1) {
            List<Double> dsI = downsample(eqI, 300);
            StringBuilder ptsI = new StringBuilder();
            for (int i = 0; i < dsI.size(); i++) {
                double xPx = padL + ((double) i / (dsI.size() - 1)) * plotW;
                ptsI.append(String.format(Locale.US, "%.1f,%.1f ", xPx, mapY(dsI.get(i), minY, maxY, padT, plotH)));
            }
            sb.append(String.format(Locale.US, "<polyline fill=\"none\" stroke=\"#94a3b8\" stroke-width=\"1.9\" points=\"%s\"/>", ptsI));
        }
        if (eqC.size() > 1) {
            List<Double> dsC = downsample(eqC, 300);
            StringBuilder ptsC = new StringBuilder();
            for (int i = 0; i < dsC.size(); i++) {
                double xPx = padL + ((double) i / (dsC.size() - 1)) * plotW;
                ptsC.append(String.format(Locale.US, "%.1f,%.1f ", xPx, mapY(dsC.get(i), minY, maxY, padT, plotH)));
            }
            sb.append(String.format(Locale.US, "<polyline fill=\"none\" stroke=\"#34d399\" stroke-width=\"2.1\" points=\"%s\"/>", ptsC));
        }

        sb.append(String.format(Locale.US, "<text x=\"%d\" y=\"%d\" fill=\"#94a3b8\" font-size=\"9.5\">Shadow Start</text>", padL, h - 7));
        sb.append(String.format(Locale.US, "<text x=\"%d\" y=\"%d\" fill=\"#94a3b8\" font-size=\"9.5\" text-anchor=\"end\">Incumbent: %d tr | Candidate: %d tr</text>",
                w - padR, h - 7, inc.totalTrades(), cand.totalTrades()));
        sb.append("</svg>");
        return sb.toString();
    }

    private static void appendGridAndZero(StringBuilder sb, int w, int padL, int padR, int padT, int plotH,
                                          double minY, double maxY, String fmt) {
        for (int r = 0; r <= 4; r++) {
            double frac = r / 4.0;
            double yVal = maxY - frac * (maxY - minY);
            double yPx = padT + frac * plotH;
            sb.append(String.format(Locale.US, "<line x1=\"%d\" y1=\"%.1f\" x2=\"%d\" y2=\"%.1f\" stroke=\"#1e293b\" stroke-width=\"1\"/>",
                    padL, yPx, w - padR, yPx));
            sb.append(String.format(Locale.US, "<text x=\"%d\" y=\"%.1f\" fill=\"#94a3b8\" font-size=\"10\" text-anchor=\"end\">" + fmt + "</text>",
                    padL - 6, yPx + 3.5, yVal));
        }
        if (minY < 0.0 && maxY > 0.0) {
            double zeroY = mapY(0.0, minY, maxY, padT, plotH);
            sb.append(String.format(Locale.US, "<line x1=\"%d\" y1=\"%.1f\" x2=\"%d\" y2=\"%.1f\" stroke=\"#475569\" stroke-dasharray=\"4,4\" stroke-width=\"1\"/>",
                    padL, zeroY, w - padR, zeroY));
        }
    }

    private static double mapY(double val, double minY, double maxY, int padT, int plotH) {
        return padT + (1.0 - ((val - minY) / (maxY - minY))) * plotH;
    }

    private static List<Double> downsample(List<Double> series, int maxPoints) {
        if (series.size() <= maxPoints) return series;
        List<Double> sampled = new ArrayList<>(maxPoints);
        double step = (double) (series.size() - 1) / (maxPoints - 1);
        for (int i = 0; i < maxPoints; i++) {
            sampled.add(series.get(Math.min((int) Math.round(i * step), series.size() - 1)));
        }
        return sampled;
    }

    public static String emptySvg(int w, int h, String message) {
        return String.format(Locale.US,
                "<svg viewBox=\"0 0 %d %d\" class=\"chart-svg\"><text x=\"%d\" y=\"%d\" fill=\"#64748b\" font-size=\"12.5\" text-anchor=\"middle\">%s</text></svg>",
                w, h, w / 2, h / 2, escapeHtml(message));
    }

    public static String escapeHtml(String s) {
        if (s == null) return "";
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\"", "&quot;");
    }
}
