package net.daveray.ddqn.util;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.TreeMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Zero-dependency HTML/SVG Dashboard Generator for Rainbow IQN + CVaR Calibration & Equity Telemetry.
 *
 * Enforces Topstep Trailing Drawdown (-$1,000 from active game high-water mark) & +$4,000 Win Boundaries
 * when analyzing multi-episode trade ledgers (calibrated_refit_trades.tsv):
 *   - Tracks Games Won (+$4,000 net game PnL), Games Lost (gamePeakPnL - gamePnL >= $1,000), and Pass Rate (%)
 *   - Computes true Per-Game Trailing Drawdown bounded by the $1,000 trailing drawdown rule
 *   - Renders a 2x2 responsive dashboard fitting above the fold at 100% zoom:
 *       Top-Left:     Stage 1 Walk-Forward Peak-and-Decay Validation Curve (Fold 1, Fold 2, Mean, S*)
 *       Top-Right:    Stage 2 Cumulative Equity & Per-Game Trailing Drawdown Curve
 *       Bottom-Left:  Long vs. Short Cumulative PnL Divergence
 *       Bottom-Right: Stage 1 Validation Milestone Equity Curves (Fold 1 & Fold 2)
 *   - Embeds <script id="calibration-telemetry-json" type="application/json"> for UI consumers.
 */
public final class CalibrationPlotterUtil {

    private static final double TRAILING_DD_LIMIT = 1000.0;
    private static final double WIN_TARGET = 4000.0;

    private static final Pattern CALIB_LINE_PATTERN = Pattern.compile(
            "\\[CALIB FOLD\\s+(\\d+)\\s+@\\s+(\\d+)\\s+updates\\]\\s+Val PnL:\\s+\\$([+-]?[0-9.]+)\\s+\\|\\s+MaxDD:\\s+\\$([0-9.]+)\\s+\\|\\s+Trades:\\s+(\\d+)\\s+\\|\\s+PF:\\s+([^|]+)\\|\\s+Score:\\s+([+-]?[0-9.]+)"
    );

    public record MilestonePoint(
            int fold,
            int updates,
            double valPnL,
            double maxDd,
            int trades,
            String pf,
            double score
    ) {}

    public record LedgerStats(
            List<Double> cumulativeEquity,
            List<Double> perGameDrawdownSeries,
            List<Double> longEquity,
            List<Double> shortEquity,
            List<Integer> gameResetTradeIndices,
            double netPnL,
            double maxPerGameDrawdown,
            double rawCumulativeDrawdown,
            double profitFactor,
            double winRate,
            int totalTrades,
            int longTrades,
            int shortTrades,
            double longNetPnL,
            double shortNetPnL,
            double longWinRate,
            double shortWinRate,
            int gamesWon,
            int gamesLost,
            double currentGamePnL
    ) {
        public static LedgerStats empty() {
            return new LedgerStats(
                    List.of(0.0), List.of(0.0), List.of(0.0), List.of(0.0), List.of(),
                    0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0
            );
        }

        public double gamePassRate() {
            int completed = gamesWon + gamesLost;
            return completed > 0 ? (gamesWon * 100.0 / completed) : 0.0;
        }
    }

    private CalibrationPlotterUtil() {}

    public static void main(String[] args) throws IOException {
        Path logPath = Path.of(args.length > 0 ? args[0] : "logs/rainbow_iqn-train.log");
        Path ledgerPath = Path.of(args.length > 1 ? args[1] : "logs/calibrated_refit_trades.tsv");
        Path outHtmlPath = Path.of(args.length > 2 ? args[2] : "logs/report.html");

        generateReport(logPath, ledgerPath, outHtmlPath);
        System.out.println("[PLOTTER] Generated 2x2 Calibration & Equity SVG Dashboard: " + outHtmlPath.toAbsolutePath());
    }

    public static void generateReport(Path logPath, Path ledgerPath, Path outHtmlPath) throws IOException {
        List<MilestonePoint> milestones = parseCalibrationLog(logPath);
        LedgerStats mainStats = parseTradeLedger(ledgerPath);

        Path parentDir = ledgerPath.toAbsolutePath().getParent();
        Path fold1Ledger = (parentDir != null)
                ? parentDir.resolve("calib_fold_1_val_trades.tsv")
                : Path.of("logs/calib_fold_1_val_trades.tsv");
        Path fold2Ledger = (parentDir != null)
                ? parentDir.resolve("calib_fold_2_val_trades.tsv")
                : Path.of("logs/calib_fold_2_val_trades.tsv");

        LedgerStats fold1ValStats = parseTradeLedger(fold1Ledger);
        LedgerStats fold2ValStats = parseTradeLedger(fold2Ledger);

        Map<Integer, List<MilestonePoint>> byUpdates = new TreeMap<>();
        for (MilestonePoint mp : milestones) {
            byUpdates.computeIfAbsent(mp.updates(), k -> new ArrayList<>()).add(mp);
        }

        int optimalUpdates = 0;
        double bestMeanScore = Double.NEGATIVE_INFINITY;
        List<Integer> updateSteps = new ArrayList<>(byUpdates.keySet());
        List<Double> fold1Scores = new ArrayList<>();
        List<Double> fold2Scores = new ArrayList<>();
        List<Double> meanScores = new ArrayList<>();

        for (int upd : updateSteps) {
            List<MilestonePoint> pts = byUpdates.get(upd);
            double f1 = Double.NaN;
            double f2 = Double.NaN;
            double sum = 0.0;
            for (MilestonePoint p : pts) {
                sum += p.score();
                if (p.fold() == 1) f1 = p.score();
                if (p.fold() == 2) f2 = p.score();
            }
            double mean = pts.isEmpty() ? 0.0 : (sum / pts.size());
            fold1Scores.add(f1);
            fold2Scores.add(f2);
            meanScores.add(mean);

            if (mean > bestMeanScore) {
                bestMeanScore = mean;
                optimalUpdates = upd;
            }
        }

        if (updateSteps.isEmpty()) {
            bestMeanScore = 0.0;
        }

        String stage1Svg = buildStage1Svg(updateSteps, fold1Scores, fold2Scores, meanScores, optimalUpdates);
        String stage2Svg = buildStage2EquitySvg(mainStats);
        String longShortSvg = buildLongShortSvg(mainStats);
        String valFoldsSvg = buildValFoldsSvg(fold1ValStats, fold2ValStats);
        String jsonPayload = buildEmbeddedJson(updateSteps, fold1Scores, fold2Scores, meanScores,
                optimalUpdates, bestMeanScore, mainStats, fold1ValStats, fold2ValStats);

        String html = buildHtmlDocument(
                logPath.toString(),
                ledgerPath.toString(),
                optimalUpdates,
                bestMeanScore,
                mainStats,
                stage1Svg,
                stage2Svg,
                longShortSvg,
                valFoldsSvg,
                jsonPayload
        );

        if (outHtmlPath.getParent() != null) {
            Files.createDirectories(outHtmlPath.getParent());
        }
        Files.writeString(outHtmlPath, html, StandardCharsets.UTF_8);
    }

    public static List<MilestonePoint> parseCalibrationLog(Path logPath) throws IOException {
        if (logPath == null || !Files.exists(logPath)) {
            return List.of();
        }
        List<MilestonePoint> list = new ArrayList<>();
        for (String line : Files.readAllLines(logPath, StandardCharsets.UTF_8)) {
            Matcher m = CALIB_LINE_PATTERN.matcher(line);
            if (m.find()) {
                int fold = Integer.parseInt(m.group(1));
                int updates = Integer.parseInt(m.group(2));
                double valPnL = Double.parseDouble(m.group(3));
                double maxDd = Double.parseDouble(m.group(4));
                int trades = Integer.parseInt(m.group(5));
                String pf = m.group(6).trim();
                double score = Double.parseDouble(m.group(7));
                list.add(new MilestonePoint(fold, updates, valPnL, maxDd, trades, pf, score));
            }
        }
        return list;
    }

    public static LedgerStats parseTradeLedger(Path ledgerPath) throws IOException {
        if (ledgerPath == null || !Files.exists(ledgerPath)) {
            return LedgerStats.empty();
        }
        List<String> lines = Files.readAllLines(ledgerPath, StandardCharsets.UTF_8);
        if (lines.size() <= 1) {
            return LedgerStats.empty();
        }

        List<Double> equity = new ArrayList<>();
        List<Double> perGameDrawdown = new ArrayList<>();
        List<Double> longEq = new ArrayList<>();
        List<Double> shortEq = new ArrayList<>();
        List<Integer> gameResetIndices = new ArrayList<>();

        equity.add(0.0);
        perGameDrawdown.add(0.0);
        longEq.add(0.0);
        shortEq.add(0.0);

        double cumPnL = 0.0;
        double cumPeakPnL = 0.0;
        double rawCumMaxDd = 0.0;

        // Discrete Game tracking aligned with Topstep Trailing Drawdown ($1,000 from HWM) & +$4,000 Target
        double gamePnL = 0.0;
        double gameHighWaterMark = 0.0;
        double maxPerGameDd = 0.0;
        int gamesWon = 0;
        int gamesLost = 0;

        double grossWin = 0.0;
        double grossLoss = 0.0;

        int wins = 0;
        int total = 0;
        int longCount = 0;
        int shortCount = 0;
        int longWins = 0;
        int shortWins = 0;
        double longCum = 0.0;
        double shortCum = 0.0;

        for (int i = 1; i < lines.size(); i++) {
            String line = lines.get(i).trim();
            if (line.isEmpty()) continue;

            String[] cols = line.split("\t");
            if (cols.length < 11) continue;

            try {
                double pnl = Double.parseDouble(cols[7].trim());
                String direction = cols[10].trim();

                total++;
                cumPnL += pnl;
                if (cumPnL > cumPeakPnL) {
                    cumPeakPnL = cumPnL;
                }
                double rawDd = cumPeakPnL - cumPnL;
                if (rawDd > rawCumMaxDd) {
                    rawCumMaxDd = rawDd;
                }

                // Track within active game under Topstep trailing drawdown rule
                gamePnL += pnl;
                if (gamePnL > gameHighWaterMark) {
                    gameHighWaterMark = gamePnL;
                }
                double trailingDd = gameHighWaterMark - gamePnL;
                if (trailingDd > maxPerGameDd) {
                    maxPerGameDd = trailingDd;
                }

                if (pnl > 0.0) {
                    wins++;
                    grossWin += pnl;
                } else if (pnl < 0.0) {
                    grossLoss += Math.abs(pnl);
                }

                if ("Long".equalsIgnoreCase(direction)) {
                    longCount++;
                    longCum += pnl;
                    if (pnl > 0.0) longWins++;
                } else if ("Short".equalsIgnoreCase(direction)) {
                    shortCount++;
                    shortCum += pnl;
                    if (pnl > 0.0) shortWins++;
                }

                equity.add(cumPnL);
                perGameDrawdown.add(-trailingDd);
                longEq.add(longCum);
                shortEq.add(shortCum);

                // Reset game immediately when trailing drawdown breaches $1,000 OR +$4,000 target is hit
                if (trailingDd >= TRAILING_DD_LIMIT) {
                    gamesLost++;
                    gameResetIndices.add(total);
                    gamePnL = 0.0;
                    gameHighWaterMark = 0.0;
                } else if (gamePnL >= WIN_TARGET) {
                    gamesWon++;
                    gameResetIndices.add(total);
                    gamePnL = 0.0;
                    gameHighWaterMark = 0.0;
                }
            } catch (NumberFormatException ignored) {
                // Skip malformed row
            }
        }

        double pf = (grossLoss > 0.0) ? (grossWin / grossLoss) : (grossWin > 0.0 ? 99.99 : 0.0);
        double wr = (total > 0) ? (wins * 100.0 / total) : 0.0;
        double longWr = (longCount > 0) ? (longWins * 100.0 / longCount) : 0.0;
        double shortWr = (shortCount > 0) ? (shortWins * 100.0 / shortCount) : 0.0;

        return new LedgerStats(
                equity, perGameDrawdown, longEq, shortEq, gameResetIndices,
                cumPnL, maxPerGameDd, rawCumMaxDd, pf, wr, total,
                longCount, shortCount, longCum, shortCum, longWr, shortWr,
                gamesWon, gamesLost, gamePnL
        );
    }

    private static String buildStage1Svg(List<Integer> steps, List<Double> f1, List<Double> f2,
                                         List<Double> mean, int optimalUpdates) {
        int w = 640;
        int h = 245;
        int padL = 56;
        int padR = 18;
        int padT = 22;
        int padB = 28;
        int plotW = w - padL - padR;
        int plotH = h - padT - padB;

        if (steps.isEmpty()) {
            return emptySvg(w, h, "No [CALIB FOLD] milestones found in log.");
        }

        double minY = Double.POSITIVE_INFINITY;
        double maxY = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < steps.size(); i++) {
            for (double v : new double[]{f1.get(i), f2.get(i), mean.get(i)}) {
                if (!Double.isNaN(v)) {
                    if (v < minY) minY = v;
                    if (v > maxY) maxY = v;
                }
            }
        }
        if (minY == maxY) {
            minY -= 100.0;
            maxY += 100.0;
        }
        double spanY = maxY - minY;
        minY -= spanY * 0.08;
        maxY += spanY * 0.12;

        StringBuilder sb = new StringBuilder();
        sb.append(String.format(Locale.US, "<svg viewBox=\"0 0 %d %d\" class=\"chart-svg\">", w, h));

        int gridRows = 4;
        for (int r = 0; r <= gridRows; r++) {
            double frac = (double) r / gridRows;
            double yVal = maxY - frac * (maxY - minY);
            double yPx = padT + frac * plotH;
            sb.append(String.format(Locale.US,
                    "<line x1=\"%d\" y1=\"%.1f\" x2=\"%d\" y2=\"%.1f\" stroke=\"#1e293b\" stroke-width=\"1\"/>",
                    padL, yPx, w - padR, yPx));
            sb.append(String.format(Locale.US,
                    "<text x=\"%d\" y=\"%.1f\" fill=\"#94a3b8\" font-size=\"10\" text-anchor=\"end\">%.0f</text>",
                    padL - 6, yPx + 3.5, yVal));
        }

        if (minY < 0.0 && maxY > 0.0) {
            double zeroY = padT + ((maxY - 0.0) / (maxY - minY)) * plotH;
            sb.append(String.format(Locale.US,
                    "<line x1=\"%d\" y1=\"%.1f\" x2=\"%d\" y2=\"%.1f\" stroke=\"#475569\" stroke-dasharray=\"4,4\" stroke-width=\"1\"/>",
                    padL, zeroY, w - padR, zeroY));
        }

        int n = steps.size();
        StringBuilder ptsF1 = new StringBuilder();
        StringBuilder ptsF2 = new StringBuilder();
        StringBuilder ptsMean = new StringBuilder();

        for (int i = 0; i < n; i++) {
            double xPx = (n == 1) ? (padL + plotW / 2.0) : (padL + ((double) i / (n - 1)) * plotW);
            int upd = steps.get(i);

            if (upd == optimalUpdates) {
                sb.append(String.format(Locale.US,
                        "<line x1=\"%.1f\" y1=\"%d\" x2=\"%.1f\" y2=\"%d\" stroke=\"#fb923c\" stroke-width=\"1.5\" stroke-dasharray=\"5,3\"/>",
                        xPx, padT, xPx, padT + plotH));
                sb.append(String.format(Locale.US,
                        "<text x=\"%.1f\" y=\"%d\" fill=\"#fb923c\" font-size=\"10\" font-weight=\"bold\" text-anchor=\"middle\">S* = %d</text>",
                        xPx, padT - 6, optimalUpdates));
            }

            if (n <= 10 || i % 2 == 0 || i == n - 1) {
                sb.append(String.format(Locale.US,
                        "<text x=\"%.1f\" y=\"%d\" fill=\"#94a3b8\" font-size=\"9.5\" text-anchor=\"middle\">%dk</text>",
                        xPx, h - 8, upd / 1000));
            }

            appendSeriesPoint(ptsF1, xPx, f1.get(i), minY, maxY, padT, plotH);
            appendSeriesPoint(ptsF2, xPx, f2.get(i), minY, maxY, padT, plotH);
            appendSeriesPoint(ptsMean, xPx, mean.get(i), minY, maxY, padT, plotH);
        }

        sb.append(String.format(Locale.US, "<polyline fill=\"none\" stroke=\"#60a5fa\" stroke-width=\"1.75\" points=\"%s\"/>", ptsF1));
        sb.append(String.format(Locale.US, "<polyline fill=\"none\" stroke=\"#c084fc\" stroke-width=\"1.75\" points=\"%s\"/>", ptsF2));
        sb.append(String.format(Locale.US, "<polyline fill=\"none\" stroke=\"#4ade80\" stroke-width=\"2.4\" points=\"%s\"/>", ptsMean));

        for (int i = 0; i < n; i++) {
            double xPx = (n == 1) ? (padL + plotW / 2.0) : (padL + ((double) i / (n - 1)) * plotW);
            double yMean = mapY(mean.get(i), minY, maxY, padT, plotH);
            String color = (steps.get(i) == optimalUpdates) ? "#fb923c" : "#4ade80";
            double radius = (steps.get(i) == optimalUpdates) ? 4.5 : 3.0;
            sb.append(String.format(Locale.US,
                    "<circle cx=\"%.1f\" cy=\"%.1f\" r=\"%.1f\" fill=\"%s\"><title>Updates: %d | Mean: %+.2f | F1: %+.2f | F2: %+.2f</title></circle>",
                    xPx, yMean, radius, color, steps.get(i), mean.get(i), f1.get(i), f2.get(i)));
        }

        sb.append("</svg>");
        return sb.toString();
    }

    private static String buildStage2EquitySvg(LedgerStats stats) {
        int w = 640;
        int h = 245;
        int padL = 58;
        int padR = 18;
        int padT = 18;
        int padB = 28;
        int plotW = w - padL - padR;
        int plotH = h - padT - padB;

        List<Double> eq = stats.cumulativeEquity();
        List<Double> dd = stats.perGameDrawdownSeries();
        if (eq.size() <= 1) {
            return emptySvg(w, h, "No trades found in Stage 2 ledger.");
        }

        double minY = Math.min(Collections.min(eq), Collections.min(dd));
        double maxY = Math.max(Collections.max(eq), 0.0);
        if (minY == maxY) {
            minY -= 100.0;
            maxY += 100.0;
        }
        double spanY = maxY - minY;
        minY -= spanY * 0.06;
        maxY += spanY * 0.08;

        StringBuilder sb = new StringBuilder();
        sb.append(String.format(Locale.US, "<svg viewBox=\"0 0 %d %d\" class=\"chart-svg\">", w, h));

        int gridRows = 4;
        for (int r = 0; r <= gridRows; r++) {
            double frac = (double) r / gridRows;
            double yVal = maxY - frac * (maxY - minY);
            double yPx = padT + frac * plotH;
            sb.append(String.format(Locale.US,
                    "<line x1=\"%d\" y1=\"%.1f\" x2=\"%d\" y2=\"%.1f\" stroke=\"#1e293b\" stroke-width=\"1\"/>",
                    padL, yPx, w - padR, yPx));
            sb.append(String.format(Locale.US,
                    "<text x=\"%d\" y=\"%.1f\" fill=\"#94a3b8\" font-size=\"10\" text-anchor=\"end\">$%.0f</text>",
                    padL - 6, yPx + 3.5, yVal));
        }

        double zeroY = mapY(0.0, minY, maxY, padT, plotH);
        sb.append(String.format(Locale.US,
                "<line x1=\"%d\" y1=\"%.1f\" x2=\"%d\" y2=\"%.1f\" stroke=\"#475569\" stroke-dasharray=\"4,4\" stroke-width=\"1\"/>",
                padL, zeroY, w - padR, zeroY));

        List<Double> dsEq = downsample(eq, 500);
        List<Double> dsDd = downsample(dd, 500);
        int n = dsEq.size();

        StringBuilder eqPts = new StringBuilder();
        StringBuilder ddPoly = new StringBuilder();
        ddPoly.append(String.format(Locale.US, "%.1f,%.1f ", (double) padL, zeroY));

        for (int i = 0; i < n; i++) {
            double xPx = padL + ((double) i / (n - 1)) * plotW;
            double yEq = mapY(dsEq.get(i), minY, maxY, padT, plotH);
            double yDd = mapY(dsDd.get(i), minY, maxY, padT, plotH);
            eqPts.append(String.format(Locale.US, "%.1f,%.1f ", xPx, yEq));
            ddPoly.append(String.format(Locale.US, "%.1f,%.1f ", xPx, yDd));
        }
        ddPoly.append(String.format(Locale.US, "%.1f,%.1f", (double) (padL + plotW), zeroY));

        sb.append(String.format(Locale.US, "<polygon fill=\"rgba(248, 113, 113, 0.25)\" points=\"%s\"/>", ddPoly));
        sb.append(String.format(Locale.US, "<polyline fill=\"none\" stroke=\"#4ade80\" stroke-width=\"1.8\" points=\"%s\"/>", eqPts));

        sb.append(String.format(Locale.US,
                "<text x=\"%d\" y=\"%d\" fill=\"#94a3b8\" font-size=\"9.5\" text-anchor=\"start\">Trade #1</text>",
                padL, h - 8));
        sb.append(String.format(Locale.US,
                "<text x=\"%d\" y=\"%d\" fill=\"#94a3b8\" font-size=\"9.5\" text-anchor=\"end\">Trade #%d (%dW / %dL games)</text>",
                w - padR, h - 8, stats.totalTrades(), stats.gamesWon(), stats.gamesLost()));

        sb.append("</svg>");
        return sb.toString();
    }

    private static String buildLongShortSvg(LedgerStats stats) {
        int w = 640;
        int h = 245;
        int padL = 58;
        int padR = 18;
        int padT = 18;
        int padB = 28;
        int plotW = w - padL - padR;
        int plotH = h - padT - padB;

        List<Double> longEq = stats.longEquity();
        List<Double> shortEq = stats.shortEquity();
        if (longEq.size() <= 1 && shortEq.size() <= 1) {
            return emptySvg(w, h, "No directional trades available.");
        }

        double minY = Math.min(Collections.min(longEq), Collections.min(shortEq));
        double maxY = Math.max(Collections.max(longEq), Collections.max(shortEq));
        if (minY == maxY) {
            minY -= 100.0;
            maxY += 100.0;
        }
        double spanY = maxY - minY;
        minY -= spanY * 0.08;
        maxY += spanY * 0.08;

        StringBuilder sb = new StringBuilder();
        sb.append(String.format(Locale.US, "<svg viewBox=\"0 0 %d %d\" class=\"chart-svg\">", w, h));

        for (int r = 0; r <= 4; r++) {
            double frac = r / 4.0;
            double yVal = maxY - frac * (maxY - minY);
            double yPx = padT + frac * plotH;
            sb.append(String.format(Locale.US,
                    "<line x1=\"%d\" y1=\"%.1f\" x2=\"%d\" y2=\"%.1f\" stroke=\"#1e293b\" stroke-width=\"1\"/>",
                    padL, yPx, w - padR, yPx));
            sb.append(String.format(Locale.US,
                    "<text x=\"%d\" y=\"%.1f\" fill=\"#94a3b8\" font-size=\"10\" text-anchor=\"end\">$%.0f</text>",
                    padL - 6, yPx + 3.5, yVal));
        }

        if (minY < 0.0 && maxY > 0.0) {
            double zeroY = mapY(0.0, minY, maxY, padT, plotH);
            sb.append(String.format(Locale.US,
                    "<line x1=\"%d\" y1=\"%.1f\" x2=\"%d\" y2=\"%.1f\" stroke=\"#475569\" stroke-dasharray=\"4,4\" stroke-width=\"1\"/>",
                    padL, zeroY, w - padR, zeroY));
        }

        List<Double> dsLong = downsample(longEq, 500);
        List<Double> dsShort = downsample(shortEq, 500);
        int n = dsLong.size();

        StringBuilder ptsL = new StringBuilder();
        StringBuilder ptsS = new StringBuilder();
        for (int i = 0; i < n; i++) {
            double xPx = padL + ((double) i / (n - 1)) * plotW;
            ptsL.append(String.format(Locale.US, "%.1f,%.1f ", xPx, mapY(dsLong.get(i), minY, maxY, padT, plotH)));
            ptsS.append(String.format(Locale.US, "%.1f,%.1f ", xPx, mapY(dsShort.get(i), minY, maxY, padT, plotH)));
        }

        sb.append(String.format(Locale.US, "<polyline fill=\"none\" stroke=\"#38bdf8\" stroke-width=\"1.9\" points=\"%s\"/>", ptsL));
        sb.append(String.format(Locale.US, "<polyline fill=\"none\" stroke=\"#f472b6\" stroke-width=\"1.9\" points=\"%s\"/>", ptsS));

        sb.append(String.format(Locale.US,
                "<text x=\"%d\" y=\"%d\" fill=\"#94a3b8\" font-size=\"9.5\" text-anchor=\"start\">Trade #1</text>",
                padL, h - 8));
        sb.append(String.format(Locale.US,
                "<text x=\"%d\" y=\"%d\" fill=\"#94a3b8\" font-size=\"9.5\" text-anchor=\"end\">Trade #%d</text>",
                w - padR, h - 8, stats.totalTrades()));

        sb.append("</svg>");
        return sb.toString();
    }

    private static String buildValFoldsSvg(LedgerStats f1Stats, LedgerStats f2Stats) {
        int w = 640;
        int h = 245;
        int padL = 58;
        int padR = 18;
        int padT = 18;
        int padB = 28;
        int plotW = w - padL - padR;
        int plotH = h - padT - padB;

        List<Double> eq1 = f1Stats.cumulativeEquity();
        List<Double> eq2 = f2Stats.cumulativeEquity();
        if (eq1.size() <= 1 && eq2.size() <= 1) {
            return emptySvg(w, h, "No validation fold ledgers (calib_fold_1/2_val_trades.tsv) found.");
        }

        double minY = Math.min(Collections.min(eq1), Collections.min(eq2));
        double maxY = Math.max(Collections.max(eq1), Collections.max(eq2));
        if (minY == maxY) {
            minY -= 100.0;
            maxY += 100.0;
        }
        double spanY = maxY - minY;
        minY -= spanY * 0.08;
        maxY += spanY * 0.08;

        StringBuilder sb = new StringBuilder();
        sb.append(String.format(Locale.US, "<svg viewBox=\"0 0 %d %d\" class=\"chart-svg\">", w, h));

        for (int r = 0; r <= 4; r++) {
            double frac = r / 4.0;
            double yVal = maxY - frac * (maxY - minY);
            double yPx = padT + frac * plotH;
            sb.append(String.format(Locale.US,
                    "<line x1=\"%d\" y1=\"%.1f\" x2=\"%d\" y2=\"%.1f\" stroke=\"#1e293b\" stroke-width=\"1\"/>",
                    padL, yPx, w - padR, yPx));
            sb.append(String.format(Locale.US,
                    "<text x=\"%d\" y=\"%.1f\" fill=\"#94a3b8\" font-size=\"10\" text-anchor=\"end\">$%.0f</text>",
                    padL - 6, yPx + 3.5, yVal));
        }

        if (minY < 0.0 && maxY > 0.0) {
            double zeroY = mapY(0.0, minY, maxY, padT, plotH);
            sb.append(String.format(Locale.US,
                    "<line x1=\"%d\" y1=\"%.1f\" x2=\"%d\" y2=\"%.1f\" stroke=\"#475569\" stroke-dasharray=\"4,4\" stroke-width=\"1\"/>",
                    padL, zeroY, w - padR, zeroY));
        }

        if (eq1.size() > 1) {
            List<Double> ds1 = downsample(eq1, 450);
            StringBuilder pts1 = new StringBuilder();
            for (int i = 0; i < ds1.size(); i++) {
                double xPx = padL + ((double) i / (ds1.size() - 1)) * plotW;
                pts1.append(String.format(Locale.US, "%.1f,%.1f ", xPx, mapY(ds1.get(i), minY, maxY, padT, plotH)));
            }
            sb.append(String.format(Locale.US, "<polyline fill=\"none\" stroke=\"#60a5fa\" stroke-width=\"1.8\" points=\"%s\"/>", pts1));
        }

        if (eq2.size() > 1) {
            List<Double> ds2 = downsample(eq2, 450);
            StringBuilder pts2 = new StringBuilder();
            for (int i = 0; i < ds2.size(); i++) {
                double xPx = padL + ((double) i / (ds2.size() - 1)) * plotW;
                pts2.append(String.format(Locale.US, "%.1f,%.1f ", xPx, mapY(ds2.get(i), minY, maxY, padT, plotH)));
            }
            sb.append(String.format(Locale.US, "<polyline fill=\"none\" stroke=\"#c084fc\" stroke-width=\"1.8\" points=\"%s\"/>", pts2));
        }

        sb.append(String.format(Locale.US,
                "<text x=\"%d\" y=\"%d\" fill=\"#94a3b8\" font-size=\"9.5\" text-anchor=\"start\">Val Trade #1</text>",
                padL, h - 8));
        sb.append(String.format(Locale.US,
                "<text x=\"%d\" y=\"%d\" fill=\"#94a3b8\" font-size=\"9.5\" text-anchor=\"end\">F1: %d tr | F2: %d tr</text>",
                w - padR, h - 8, f1Stats.totalTrades(), f2Stats.totalTrades()));

        sb.append("</svg>");
        return sb.toString();
    }

    private static void appendSeriesPoint(StringBuilder pts, double xPx, double val,
                                          double minY, double maxY, int padT, int plotH) {
        if (Double.isNaN(val)) return;
        double yPx = mapY(val, minY, maxY, padT, plotH);
        pts.append(String.format(Locale.US, "%.1f,%.1f ", xPx, yPx));
    }

    private static double mapY(double val, double minY, double maxY, int padT, int plotH) {
        double frac = (val - minY) / (maxY - minY);
        return padT + (1.0 - frac) * plotH;
    }

    private static List<Double> downsample(List<Double> series, int maxPoints) {
        if (series.size() <= maxPoints) {
            return series;
        }
        List<Double> sampled = new ArrayList<>(maxPoints);
        double step = (double) (series.size() - 1) / (maxPoints - 1);
        for (int i = 0; i < maxPoints; i++) {
            int idx = (int) Math.round(i * step);
            sampled.add(series.get(Math.min(idx, series.size() - 1)));
        }
        return sampled;
    }

    private static String emptySvg(int w, int h, String message) {
        return String.format(Locale.US,
                "<svg viewBox=\"0 0 %d %d\" class=\"chart-svg\"><text x=\"%d\" y=\"%d\" fill=\"#64748b\" font-size=\"13\" text-anchor=\"middle\">%s</text></svg>",
                w, h, w / 2, h / 2, escapeHtml(message));
    }

    private static String buildEmbeddedJson(List<Integer> steps, List<Double> f1, List<Double> f2,
                                            List<Double> mean, int optimalUpdates, double bestMeanScore,
                                            LedgerStats mainStats, LedgerStats f1Val, LedgerStats f2Val) {
        return String.format(Locale.US,
                "{\"optimalUpdates\":%d,\"bestMeanScore\":%.2f,\"netPnL\":%.2f,\"profitFactor\":%.2f,\"winRate\":%.2f,\"maxPerGameDrawdown\":%.2f,\"rawCumulativeDrawdown\":%.2f,\"gamesWon\":%d,\"gamesLost\":%d,\"gamePassRate\":%.2f,\"totalTrades\":%d,\"longTrades\":%d,\"shortTrades\":%d,\"longNetPnL\":%.2f,\"shortNetPnL\":%.2f,\"fold1ValPnL\":%.2f,\"fold2ValPnL\":%.2f,\"updateSteps\":%s,\"meanScores\":%s,\"equitySeries\":%s,\"perGameDrawdownSeries\":%s,\"longEquity\":%s,\"shortEquity\":%s}",
                optimalUpdates,
                bestMeanScore,
                mainStats.netPnL(),
                mainStats.profitFactor(),
                mainStats.winRate(),
                mainStats.maxPerGameDrawdown(),
                mainStats.rawCumulativeDrawdown(),
                mainStats.gamesWon(),
                mainStats.gamesLost(),
                mainStats.gamePassRate(),
                mainStats.totalTrades(),
                mainStats.longTrades(),
                mainStats.shortTrades(),
                mainStats.longNetPnL(),
                mainStats.shortNetPnL(),
                f1Val.netPnL(),
                f2Val.netPnL(),
                steps.toString(),
                formatDoubleList(mean),
                formatDoubleList(downsample(mainStats.cumulativeEquity(), 400)),
                formatDoubleList(downsample(mainStats.perGameDrawdownSeries(), 400)),
                formatDoubleList(downsample(mainStats.longEquity(), 400)),
                formatDoubleList(downsample(mainStats.shortEquity(), 400))
        );
    }

    private static String formatDoubleList(List<Double> vals) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < vals.size(); i++) {
            if (i > 0) sb.append(',');
            double v = vals.get(i);
            sb.append(Double.isNaN(v) ? "null" : String.format(Locale.US, "%.2f", v));
        }
        sb.append(']');
        return sb.toString();
    }

    private static String buildHtmlDocument(String logPath, String ledgerPath,
                                            int optimalUpdates, double bestMeanScore,
                                            LedgerStats stats,
                                            String stage1Svg, String stage2Svg,
                                            String longShortSvg, String valFoldsSvg,
                                            String jsonPayload) {
        String pnlColor = stats.netPnL() >= 0.0 ? "#4ade80" : "#f87171";
        String scoreColor = bestMeanScore >= 0.0 ? "#4ade80" : "#fb923c";
        String gameColor = stats.gamesWon() >= stats.gamesLost() ? "#4ade80" : "#fb923c";

        String template = """
                <!DOCTYPE html>
                <html lang="en">
                <head>
                  <meta charset="UTF-8"/>
                  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
                  <title>DDQN / Rainbow IQN Calibration Dashboard</title>
                  <style>
                    * { box-sizing: border-box; margin: 0; padding: 0; }
                    body {
                      background: #0b1120;
                      color: #e2e8f0;
                      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
                      padding: 12px 18px 24px 18px;
                    }
                    .header {
                      display: flex;
                      justify-content: space-between;
                      align-items: baseline;
                      margin-bottom: 10px;
                    }
                    .header h1 {
                      font-size: 18px;
                      color: #38bdf8;
                      font-weight: 700;
                    }
                    .header .meta {
                      font-size: 11px;
                      color: #94a3b8;
                    }
                    .kpi-grid {
                      display: grid;
                      grid-template-columns: repeat(7, 1fr);
                      gap: 8px;
                      margin-bottom: 12px;
                    }
                    .kpi-card {
                      background: #111827;
                      border: 1px solid #1e293b;
                      border-radius: 8px;
                      padding: 7px 10px;
                    }
                    .kpi-label {
                      font-size: 9.5px;
                      text-transform: uppercase;
                      letter-spacing: 0.04em;
                      color: #94a3b8;
                      margin-bottom: 2px;
                    }
                    .kpi-val {
                      font-size: 15px;
                      font-weight: 700;
                    }
                    .kpi-sub {
                      font-size: 9.5px;
                      color: #64748b;
                      margin-top: 1px;
                    }
                    .charts-grid {
                      display: grid;
                      grid-template-columns: 1fr 1fr;
                      gap: 12px;
                    }
                    .chart-card {
                      background: #111827;
                      border: 1px solid #1e293b;
                      border-radius: 10px;
                      padding: 10px 14px;
                    }
                    .chart-title {
                      font-size: 13px;
                      font-weight: 600;
                      color: #f1f5f9;
                      margin-bottom: 4px;
                    }
                    .legend {
                      display: flex;
                      flex-wrap: wrap;
                      gap: 12px;
                      font-size: 11px;
                      color: #94a3b8;
                      margin-bottom: 6px;
                    }
                    .legend span { display: inline-flex; align-items: center; gap: 5px; }
                    .dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
                    .chart-svg {
                      width: 100%;
                      height: auto;
                      max-height: 31vh;
                      display: block;
                    }
                    @media (max-width: 1100px) {
                      .kpi-grid { grid-template-columns: repeat(3, 1fr); }
                      .charts-grid { grid-template-columns: 1fr; }
                      .chart-svg { max-height: none; }
                    }
                  </style>
                </head>
                <body>
                  <div class="header">
                    <h1>Rainbow IQN + CVaR Calibration &amp; Equity Telemetry</h1>
                    <div class="meta">Log: __LOG_PATH__ &nbsp;|&nbsp; Ledger: __LEDGER_PATH__</div>
                  </div>

                  <div class="kpi-grid">
                    <div class="kpi-card">
                      <div class="kpi-label">Optimal Budget S*</div>
                      <div class="kpi-val" style="color:#c084fc;">__OPT_UPDATES__ upd</div>
                      <div class="kpi-sub">Stage 1 Peak</div>
                    </div>
                    <div class="kpi-card">
                      <div class="kpi-label">Best Mean Val Score</div>
                      <div class="kpi-val" style="color:__SCORE_COLOR__;">__BEST_SCORE__</div>
                      <div class="kpi-sub">Walk-Forward CV</div>
                    </div>
                    <div class="kpi-card">
                      <div class="kpi-label">Games (+$4k / -$1k)</div>
                      <div class="kpi-val" style="color:__GAME_COLOR__;">__GAMES_WL__</div>
                      <div class="kpi-sub">Pass Rate: __PASS_RATE__</div>
                    </div>
                    <div class="kpi-card">
                      <div class="kpi-label">Per-Game Trailing DD</div>
                      <div class="kpi-val" style="color:#f87171;">__PER_GAME_DD__</div>
                      <div class="kpi-sub">Raw Cum DD: __RAW_CUM_DD__</div>
                    </div>
                    <div class="kpi-card">
                      <div class="kpi-label">Multi-Ep Net PnL</div>
                      <div class="kpi-val" style="color:__PNL_COLOR__;">__NET_PNL__</div>
                      <div class="kpi-sub">Across __TOTAL_TRADES__ trades</div>
                    </div>
                    <div class="kpi-card">
                      <div class="kpi-label">Profit Factor / WR</div>
                      <div class="kpi-val" style="color:#4ade80;">__PF_WR__</div>
                      <div class="kpi-sub">Stage 2 Refit</div>
                    </div>
                    <div class="kpi-card">
                      <div class="kpi-label">Long / Short Split</div>
                      <div class="kpi-val" style="color:#f8fafc;">__LS_COUNT__</div>
                      <div class="kpi-sub">__LS_PNL__</div>
                    </div>
                  </div>

                  <div class="charts-grid">
                    <div class="chart-card">
                      <div class="chart-title">Stage 1: Walk-Forward Peak-and-Decay Validation Curve</div>
                      <div class="legend">
                        <span><i class="dot" style="background:#60a5fa;"></i>Fold 1 Score</span>
                        <span><i class="dot" style="background:#c084fc;"></i>Fold 2 Score</span>
                        <span><i class="dot" style="background:#4ade80;"></i>Mean Composite Score</span>
                        <span><i class="dot" style="background:#fb923c;"></i>Optimal S*</span>
                      </div>
                      __STAGE1_SVG__
                    </div>

                    <div class="chart-card">
                      <div class="chart-title">Stage 2: Multi-Episode Equity &amp; Trailing Drawdown (-$1k / +$4k)</div>
                      <div class="legend">
                        <span><i class="dot" style="background:#4ade80;"></i>Cumulative Multi-Game PnL ($)</span>
                        <span><i class="dot" style="background:#f87171;"></i>Active Game Trailing DD ($)</span>
                      </div>
                      __STAGE2_SVG__
                    </div>

                    <div class="chart-card">
                      <div class="chart-title">Long vs. Short Cumulative PnL Divergence</div>
                      <div class="legend">
                        <span><i class="dot" style="background:#38bdf8;"></i>Long (__LONG_LEGEND__)</span>
                        <span><i class="dot" style="background:#f472b6;"></i>Short (__SHORT_LEGEND__)</span>
                      </div>
                      __LONG_SHORT_SVG__
                    </div>

                    <div class="chart-card">
                      <div class="chart-title">Stage 1 Validation Milestone Equity Curves</div>
                      <div class="legend">
                        <span><i class="dot" style="background:#60a5fa;"></i>Fold 1 Val Ledger</span>
                        <span><i class="dot" style="background:#c084fc;"></i>Fold 2 Val Ledger</span>
                      </div>
                      __VAL_FOLDS_SVG__
                    </div>
                  </div>

                  <script id="calibration-telemetry-json" type="application/json">__JSON_PAYLOAD__</script>
                </body>
                </html>
                """;

        return template
                .replace("__LOG_PATH__", escapeHtml(logPath))
                .replace("__LEDGER_PATH__", escapeHtml(ledgerPath))
                .replace("__OPT_UPDATES__", String.format(Locale.US, "%,d", optimalUpdates))
                .replace("__SCORE_COLOR__", scoreColor)
                .replace("__BEST_SCORE__", String.format(Locale.US, "%+.2f", bestMeanScore))
                .replace("__GAME_COLOR__", gameColor)
                .replace("__GAMES_WL__", String.format(Locale.US, "%dW / %dL", stats.gamesWon(), stats.gamesLost()))
                .replace("__PASS_RATE__", String.format(Locale.US, "%.1f%%", stats.gamePassRate()))
                .replace("__PER_GAME_DD__", String.format(Locale.US, "$%.2f", stats.maxPerGameDrawdown()))
                .replace("__RAW_CUM_DD__", String.format(Locale.US, "$%.2f", stats.rawCumulativeDrawdown()))
                .replace("__PNL_COLOR__", pnlColor)
                .replace("__NET_PNL__", String.format(Locale.US, "$%+.2f", stats.netPnL()))
                .replace("__TOTAL_TRADES__", String.valueOf(stats.totalTrades()))
                .replace("__PF_WR__", String.format(Locale.US, "%.2f (%.1f%%)", stats.profitFactor(), stats.winRate()))
                .replace("__LS_COUNT__", String.format(Locale.US, "%dL / %dS", stats.longTrades(), stats.shortTrades()))
                .replace("__LS_PNL__", String.format(Locale.US, "$%+.0f / $%+.0f", stats.longNetPnL(), stats.shortNetPnL()))
                .replace("__STAGE1_SVG__", stage1Svg)
                .replace("__STAGE2_SVG__", stage2Svg)
                .replace("__LONG_LEGEND__", String.format(Locale.US, "%d tr | %.1f%% WR | $%+.2f", stats.longTrades(), stats.longWinRate(), stats.longNetPnL()))
                .replace("__SHORT_LEGEND__", String.format(Locale.US, "%d tr | %.1f%% WR | $%+.2f", stats.shortTrades(), stats.shortWinRate(), stats.shortNetPnL()))
                .replace("__LONG_SHORT_SVG__", longShortSvg)
                .replace("__VAL_FOLDS_SVG__", valFoldsSvg)
                .replace("__JSON_PAYLOAD__", jsonPayload);
    }

    private static String escapeHtml(String s) {
        if (s == null) return "";
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\"", "&quot;");
    }
}
