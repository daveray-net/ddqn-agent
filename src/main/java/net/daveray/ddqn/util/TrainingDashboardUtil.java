package net.daveray.ddqn.util;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.TreeMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import net.daveray.ddqn.agent.DDQNAgent;
import net.daveray.ddqn.net.NetworkArchitecture;
import net.daveray.ddqn.net.RainbowIQNNetwork;
import net.daveray.ddqn.util.CalibrationPlotterUtil.LedgerStats;
import net.daveray.ddqn.util.CalibrationPlotterUtil.MilestonePoint;

/**
 * Comprehensive 289-Feature Training, Walk-Forward Refit, Shadow A/B & Weight Health Dashboard.
 * Reuses CalibrationPlotterUtil ledger/log parsers and OfflineWeightInspector binary diagnostics.
 */
public final class TrainingDashboardUtil {

    private static final int DEFAULT_HIDDEN_DIM = 64;
    private static final int DEFAULT_ACTION_DIM = 3;
    private static final double ZERO_EPS = 1e-6;

    private static final Pattern PROMOTION_PATTERN = Pattern.compile(
            ".*(PROMOT|REJECT|Incumbent|Candidate|Shadow|Champion).*", Pattern.CASE_INSENSITIVE
    );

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

    private TrainingDashboardUtil() {}

    public static void main(String[] args) throws IOException {
        Path logsDir = Path.of(args.length > 0 ? args[0] : "logs");
        Path dataDir = Path.of(args.length > 1 ? args[1] : "data");
        Path outHtml = Path.of(args.length > 2 ? args[2] : logsDir.resolve("dashboard_289.html").toString());

        generateDashboard(logsDir, dataDir, outHtml);
        System.out.println("[DASHBOARD] Generated 289-feature training & trading dashboard: " + outHtml.toAbsolutePath());
    }

    public static void generateDashboard(Path logsDir, Path dataDir, Path outHtml) throws IOException {
        Path calibLog = resolveFirstExisting(logsDir, "stage1_calibrate_289.log", "rainbow_iqn-train.log");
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

        List<LedgerStats> foldValStats = new ArrayList<>();
        for (int f = 1; f <= foldCount; f++) {
            foldValStats.add(CalibrationPlotterUtil.parseTradeLedger(logsDir.resolve("calib_fold_" + f + "_val_trades.tsv")));
        }

        LedgerStats refitStats = CalibrationPlotterUtil.parseTradeLedger(logsDir.resolve("calibrated_refit_trades.tsv"));
        LedgerStats weekendRefitStats = CalibrationPlotterUtil.parseTradeLedger(logsDir.resolve("weekend_refit_train_trades.tsv"));
        LedgerStats shadowIncumbent = CalibrationPlotterUtil.parseTradeLedger(logsDir.resolve("shadow_incumbent_trades.tsv"));
        LedgerStats shadowCandidate = CalibrationPlotterUtil.parseTradeLedger(logsDir.resolve("shadow_candidate_trades.tsv"));
        LedgerStats liveStats = CalibrationPlotterUtil.parseTradeLedger(logsDir.resolve("live_trades.tsv"));

        List<WeightHealthSummary> checkpoints = List.of(
                inspectCheckpoint(dataDir.resolve("nq_rainbow_iqn_289_best.bin")),
                inspectCheckpoint(dataDir.resolve("nq_rainbow_iqn_289_active.bin")),
                inspectCheckpoint(dataDir.resolve("nq_rainbow_iqn_289_active_candidate.bin"))
        );

        List<String> refitDecisions = extractRefitDecisions(logsDir.resolve("daily_refit_289.log"), 6);

        String stage1Svg = buildMultiFoldStage1Svg(updateSteps, perFoldSeries, meanScores, optimalUpdates);
        String stage2Svg = buildEquityDrawdownSvg(refitStats);
        String longShortSvg = buildLongShortSvg(refitStats);
        String valFoldsSvg = buildMultiFoldValSvg(foldValStats);
        String shadowSvg = buildShadowComparisonSvg(shadowIncumbent, shadowCandidate);

        String html = buildHtml(
                logsDir, dataDir, optimalUpdates, bestMeanScore,
                refitStats, weekendRefitStats, shadowIncumbent, shadowCandidate, liveStats,
                foldValStats, checkpoints, refitDecisions,
                stage1Svg, stage2Svg, longShortSvg, valFoldsSvg, shadowSvg
        );

        if (outHtml.getParent() != null) {
            Files.createDirectories(outHtml.getParent());
        }
        Files.writeString(outHtml, html, StandardCharsets.UTF_8);
    }

    private static Path resolveFirstExisting(Path dir, String... candidates) {
        for (String c : candidates) {
            Path p = dir.resolve(c);
            if (Files.exists(p)) return p;
        }
        return dir.resolve(candidates[0]);
    }

    private static List<String> extractRefitDecisions(Path logPath, int maxLines) throws IOException {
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

    private static String buildMultiFoldStage1Svg(List<Integer> steps, List<List<Double>> folds,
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

    private static String buildEquityDrawdownSvg(LedgerStats stats) {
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

    private static String buildLongShortSvg(LedgerStats stats) {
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

    private static String buildMultiFoldValSvg(List<LedgerStats> foldStats) {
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

    private static String buildShadowComparisonSvg(LedgerStats inc, LedgerStats cand) {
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

    private static String emptySvg(int w, int h, String message) {
        return String.format(Locale.US,
                "<svg viewBox=\"0 0 %d %d\" class=\"chart-svg\"><text x=\"%d\" y=\"%d\" fill=\"#64748b\" font-size=\"12.5\" text-anchor=\"middle\">%s</text></svg>",
                w, h, w / 2, h / 2, escapeHtml(message));
    }

    // --- HTML RENDERER ---

    private static String buildHtml(Path logsDir, Path dataDir, int optimalUpdates, double bestMeanScore,
                                    LedgerStats refitStats, LedgerStats weekendStats,
                                    LedgerStats shadowInc, LedgerStats shadowCand, LedgerStats liveStats,
                                    List<LedgerStats> foldValStats, List<WeightHealthSummary> checkpoints,
                                    List<String> refitDecisions,
                                    String stage1Svg, String stage2Svg, String longShortSvg,
                                    String valFoldsSvg, String shadowSvg) {

        StringBuilder stageRows = new StringBuilder();
        Map<String, LedgerStats> stages = new LinkedHashMap<>();
        for (int i = 0; i < foldValStats.size(); i++) {
            stages.put("Stage 1: Fold " + (i + 1) + " OOS Val", foldValStats.get(i));
        }
        stages.put("Stage 2: Initial Refit (35d)", refitStats);
        stages.put("Daily/Weekend Refit Train", weekendStats);
        stages.put("Shadow Holdout: Incumbent", shadowInc);
        stages.put("Shadow Holdout: Candidate", shadowCand);
        stages.put("Live Walk-Forward (NQ=F)", liveStats);

        for (Map.Entry<String, LedgerStats> e : stages.entrySet()) {
            LedgerStats s = e.getValue();
            String pnlCls = s.netPnL() >= 0 ? "pos" : "neg";
            stageRows.append(String.format(Locale.US,
                    "<tr><td>%s</td><td>%,d</td><td class=\"%s\">$%+.2f</td><td>%.2f</td><td>%.1f%%</td><td>$%.2f</td><td>%dW / %dL (%.0f%%)</td></tr>%n",
                    escapeHtml(e.getKey()), s.totalTrades(), pnlCls, s.netPnL(),
                    s.profitFactor(), s.winRate(), s.maxPerGameDrawdown(),
                    s.gamesWon(), s.gamesLost(), s.gamePassRate()));
        }

        StringBuilder weightRows = new StringBuilder();
        for (WeightHealthSummary wh : checkpoints) {
            if (!wh.exists()) {
                weightRows.append(String.format("<tr><td>%s</td><td colspan=\"6\" style=\"color:#64748b;\">Not found</td></tr>%n",
                        escapeHtml(wh.fileName())));
            } else {
                String healthBadge = wh.nonFiniteCount() == 0
                        ? "<span class=\"badge-ok\">HEALTHY</span>"
                        : "<span class=\"badge-warn\">NaN/Inf</span>";
                weightRows.append(String.format(Locale.US,
                        "<tr><td>%s</td><td>%,d</td><td>%d</td><td>%.4f</td><td>%d / 64</td><td>%d / %d</td><td>%.4f &nbsp;%s</td></tr>%n",
                        escapeHtml(wh.fileName()), wh.globalStep(), wh.stateDim(),
                        wh.sharedWeightStd(), wh.sharedDeadRelus(),
                        wh.sharedZeroInputs(), wh.stateDim(), wh.meanNoisySigma(), healthBadge));
            }
        }

        StringBuilder decisionHtml = new StringBuilder();
        if (refitDecisions.isEmpty()) {
            decisionHtml.append("<div class=\"log-line\" style=\"color:#64748b;\">No promotion/rejection entries found in daily_refit_289.log</div>");
        } else {
            for (String line : refitDecisions) {
                decisionHtml.append("<div class=\"log-line\">").append(escapeHtml(line)).append("</div>");
            }
        }

        String pnlColor = refitStats.netPnL() >= 0.0 ? "#4ade80" : "#f87171";
        String scoreColor = bestMeanScore >= 0.0 ? "#4ade80" : "#fb923c";
        String gameColor = refitStats.gamesWon() >= refitStats.gamesLost() ? "#4ade80" : "#fb923c";

        return """
                <!DOCTYPE html>
                <html lang="en">
                <head>
                  <meta charset="UTF-8"/>
                  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
                  <title>Rainbow IQN (stateDim=289) Training &amp; Trading Telemetry</title>
                  <style>
                    * { box-sizing: border-box; margin: 0; padding: 0; }
                    body {
                      background: #0b1120;
                      color: #e2e8f0;
                      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
                      padding: 14px 20px 28px 20px;
                    }
                    .header { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 12px; }
                    .header h1 { font-size: 18px; color: #38bdf8; font-weight: 700; }
                    .header .meta { font-size: 11px; color: #94a3b8; }
                    .kpi-grid { display: grid; grid-template-columns: repeat(7, 1fr); gap: 8px; margin-bottom: 12px; }
                    .kpi-card { background: #111827; border: 1px solid #1e293b; border-radius: 8px; padding: 8px 10px; }
                    .kpi-label { font-size: 9.5px; text-transform: uppercase; letter-spacing: 0.04em; color: #94a3b8; margin-bottom: 2px; }
                    .kpi-val { font-size: 15px; font-weight: 700; }
                    .kpi-sub { font-size: 9.5px; color: #64748b; margin-top: 2px; }
                    .charts-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 12px; }
                    .card { background: #111827; border: 1px solid #1e293b; border-radius: 10px; padding: 11px 14px; }
                    .card-title { font-size: 13px; font-weight: 600; color: #f1f5f9; margin-bottom: 5px; }
                    .legend { display: flex; flex-wrap: wrap; gap: 12px; font-size: 11px; color: #94a3b8; margin-bottom: 6px; }
                    .legend span { display: inline-flex; align-items: center; gap: 5px; }
                    .dot { width: 8px; height: 8px; border-radius: 50%%; display: inline-block; }
                    .chart-svg { width: 100%%; height: auto; display: block; }
                    table { width: 100%%; border-collapse: collapse; font-size: 11.5px; margin-top: 6px; }
                    th { text-align: left; color: #94a3b8; font-weight: 600; border-bottom: 1px solid #1e293b; padding: 5px 6px; }
                    td { padding: 5px 6px; border-bottom: 1px solid #0f172a; }
                    .pos { color: #4ade80; font-weight: 600; }
                    .neg { color: #f87171; font-weight: 600; }
                    .badge-ok { background: rgba(74, 222, 128, 0.15); color: #4ade80; padding: 1px 6px; border-radius: 4px; font-size: 10px; font-weight: 700; }
                    .badge-warn { background: rgba(248, 113, 113, 0.15); color: #f87171; padding: 1px 6px; border-radius: 4px; font-size: 10px; font-weight: 700; }
                    .log-box { margin-top: 8px; background: #090d16; border: 1px solid #1e293b; border-radius: 6px; padding: 7px 10px; font-family: monospace; font-size: 10.5px; color: #cbd5e1; max-height: 110px; overflow-y: auto; }
                    .log-line { margin-bottom: 3px; }
                    @media (max-width: 1100px) {
                      .kpi-grid { grid-template-columns: repeat(3, 1fr); }
                      .charts-grid { grid-template-columns: 1fr; }
                    }
                  </style>
                </head>
                <body>
                  <div class="header">
                    <h1>Rainbow IQN (stateDim=289) Calibration, Shadow A/B &amp; Live Telemetry</h1>
                    <div class="meta">Logs: %s &nbsp;|&nbsp; Data: %s</div>
                  </div>

                  <div class="kpi-grid">
                    <div class="kpi-card">
                      <div class="kpi-label">Optimal Budget S*</div>
                      <div class="kpi-val" style="color:#c084fc;">%,d upd</div>
                      <div class="kpi-sub">3-Fold CV Peak</div>
                    </div>
                    <div class="kpi-card">
                      <div class="kpi-label">Best Mean Val Score</div>
                      <div class="kpi-val" style="color:%s;">%+.2f</div>
                      <div class="kpi-sub">Stage 1 OOS Mean</div>
                    </div>
                    <div class="kpi-card">
                      <div class="kpi-label">Games (+$4k / -$1k)</div>
                      <div class="kpi-val" style="color:%s;">%dW / %dL</div>
                      <div class="kpi-sub">Pass Rate: %.1f%%</div>
                    </div>
                    <div class="kpi-card">
                      <div class="kpi-label">Per-Game Trailing DD</div>
                      <div class="kpi-val" style="color:#f87171;">$%.2f</div>
                      <div class="kpi-sub">Raw Cum DD: $%.2f</div>
                    </div>
                    <div class="kpi-card">
                      <div class="kpi-label">Stage 2 Net PnL</div>
                      <div class="kpi-val" style="color:%s;">$%+.2f</div>
                      <div class="kpi-sub">Across %,d trades</div>
                    </div>
                    <div class="kpi-card">
                      <div class="kpi-label">Profit Factor / WR</div>
                      <div class="kpi-val" style="color:#4ade80;">%.2f (%.1f%%)</div>
                      <div class="kpi-sub">Initial Refit</div>
                    </div>
                    <div class="kpi-card">
                      <div class="kpi-label">Live Trades (NQ=F)</div>
                      <div class="kpi-val" style="color:#f8fafc;">%d tr</div>
                      <div class="kpi-sub">Net: $%+.2f</div>
                    </div>
                  </div>

                  <div class="charts-grid">
                    <div class="card">
                      <div class="card-title">Stage 1: 3-Fold Walk-Forward Validation Curve</div>
                      <div class="legend">
                        <span><i class="dot" style="background:#60a5fa;"></i>Fold 1</span>
                        <span><i class="dot" style="background:#c084fc;"></i>Fold 2</span>
                        <span><i class="dot" style="background:#facc15;"></i>Fold 3</span>
                        <span><i class="dot" style="background:#4ade80;"></i>Mean Composite</span>
                        <span><i class="dot" style="background:#fb923c;"></i>Optimal S*</span>
                      </div>
                      %s
                    </div>

                    <div class="card">
                      <div class="card-title">Stage 2: Initial Refit Equity &amp; Trailing Drawdown (-$1k / +$4k)</div>
                      <div class="legend">
                        <span><i class="dot" style="background:#4ade80;"></i>Cumulative Multi-Game PnL ($)</span>
                        <span><i class="dot" style="background:#f87171;"></i>Active Game Trailing DD ($)</span>
                      </div>
                      %s
                    </div>

                    <div class="card">
                      <div class="card-title">Long vs. Short Cumulative PnL Divergence (Stage 2)</div>
                      <div class="legend">
                        <span><i class="dot" style="background:#38bdf8;"></i>Long (%d tr | %.1f%% WR | $%+.2f)</span>
                        <span><i class="dot" style="background:#f472b6;"></i>Short (%d tr | %.1f%% WR | $%+.2f)</span>
                      </div>
                      %s
                    </div>

                    <div class="card">
                      <div class="card-title">Stage 1 Validation Milestone Equity Curves (Folds 1–3)</div>
                      <div class="legend">
                        <span><i class="dot" style="background:#60a5fa;"></i>Fold 1 Val</span>
                        <span><i class="dot" style="background:#c084fc;"></i>Fold 2 Val</span>
                        <span><i class="dot" style="background:#facc15;"></i>Fold 3 Val</span>
                      </div>
                      %s
                    </div>
                  </div>

                  <div class="charts-grid">
                    <div class="card">
                      <div class="card-title">Stage-by-Stage Trading Performance Breakdown</div>
                      <table>
                        <thead>
                          <tr>
                            <th>Pipeline Stage</th>
                            <th>Trades</th>
                            <th>Net PnL</th>
                            <th>PF</th>
                            <th>Win %</th>
                            <th>Max Game DD</th>
                            <th>Topstep Games</th>
                          </tr>
                        </thead>
                        <tbody>
                          %s
                        </tbody>
                      </table>
                    </div>

                    <div class="card">
                      <div class="card-title">Shadow Holdout: Champion (Incumbent) vs. Challenger (Candidate)</div>
                      <div class="legend">
                        <span><i class="dot" style="background:#94a3b8;"></i>Incumbent ($%+.2f | PF %.2f)</span>
                        <span><i class="dot" style="background:#34d399;"></i>Candidate ($%+.2f | PF %.2f)</span>
                      </div>
                      %s
                      <div class="log-box">%s</div>
                    </div>
                  </div>

                  <div class="card">
                    <div class="card-title">289-Feature Checkpoint Matrix Health Diagnostics (OfflineWeightInspector)</div>
                    <table>
                      <thead>
                        <tr>
                          <th>Checkpoint File</th>
                          <th>Adam Step (t)</th>
                          <th>stateDim</th>
                          <th>sharedFc1 StdDev</th>
                          <th>Dead ReLUs</th>
                          <th>Zero-Out Inputs</th>
                          <th>Noisy Mean |&sigma;| &amp; Status</th>
                        </tr>
                      </thead>
                      <tbody>
                        %s
                      </tbody>
                    </table>
                  </div>
                </body>
                </html>
                """.formatted(
                escapeHtml(logsDir.toString()), escapeHtml(dataDir.toString()),
                optimalUpdates,
                scoreColor, bestMeanScore,
                gameColor, refitStats.gamesWon(), refitStats.gamesLost(), refitStats.gamePassRate(),
                refitStats.maxPerGameDrawdown(), refitStats.rawCumulativeDrawdown(),
                pnlColor, refitStats.netPnL(), refitStats.totalTrades(),
                refitStats.profitFactor(), refitStats.winRate(),
                liveStats.totalTrades(), liveStats.netPnL(),
                stage1Svg, stage2Svg,
                refitStats.longTrades(), refitStats.longWinRate(), refitStats.longNetPnL(),
                refitStats.shortTrades(), refitStats.shortWinRate(), refitStats.shortNetPnL(),
                longShortSvg, valFoldsSvg,
                stageRows,
                shadowInc.netPnL(), shadowInc.profitFactor(),
                shadowCand.netPnL(), shadowCand.profitFactor(),
                shadowSvg, decisionHtml,
                weightRows
        );
    }

    private static String escapeHtml(String s) {
        if (s == null) return "";
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\"", "&quot;");
    }
}
