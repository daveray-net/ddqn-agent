package net.daveray.ddqn.util;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalTime;
import java.time.OffsetDateTime;
import java.time.ZoneId;
import java.time.format.DateTimeParseException;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.TreeMap;

/**
 * Trade Ledger Analytics & SVG Chart Generator for NQ/MNQ Topstep Evaluations.
 * Parses 12-column trade TSVs (Id, Size, Entry Time, Exit Time, Duration, Entry Price,
 * ExitPrice, PnL, Commisions, Fees, Direction, Contract) and computes:
 *  - Discrete Topstep Games (+$4,000 target / -$1,000 trailing DD from HWM)
 *  - Daily Net PnL series, Annualized Sharpe Ratio, and Sortino Ratio
 *  - Win/Loss Expectancy, Payoff Ratio, Streaks, and RTH (09:30-16:00 ET) vs. Globex split
 *  - Zero-dependency SVG charts for Per-Game Outcomes/DD, Daily PnL, and Win/Loss Asymmetry.
 */
public final class TradeAnalyticsUtil {

    public static final double TRAILING_DD_LIMIT = 1000.0;
    public static final double WIN_TARGET = 4000.0;
    private static final ZoneId ET_ZONE = ZoneId.of("America/New_York");
    private static final LocalTime RTH_START = LocalTime.of(9, 30);
    private static final LocalTime RTH_END = LocalTime.of(16, 0);

    public record GameOutcome(
            int gameNumber,
            double netPnL,
            double maxTrailingDd,
            int tradeCount,
            boolean won,
            boolean completed
    ) {}

    public record DailyPnL(
            String date,
            double netPnL,
            int trades,
            int wins
    ) {}

    public record DetailedStats(
            int totalTrades,
            double netPnL,
            double profitFactor,
            double winRate,
            double expectancy,
            double avgWin,
            double avgLoss,
            double payoffRatio,
            double largestWin,
            double largestLoss,
            int maxConsecWins,
            int maxConsecLosses,
            double dailySharpe,
            double dailySortino,
            int winningDays,
            int totalDays,
            double bestDayPnL,
            double worstDayPnL,
            int gamesWon,
            int gamesLost,
            double maxPerGameDrawdown,
            int rthTrades,
            int rthWins,
            double rthNetPnL,
            int globexTrades,
            int globexWins,
            double globexNetPnL,
            List<GameOutcome> games,
            List<DailyPnL> dailySeries,
            String perGameSvg,
            String dailyPnLSvg,
            String winLossSvg
    ) {
        public static DetailedStats empty() {
            return new DetailedStats(
                    0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                    0, 0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0, 0, 0.0,
                    0, 0, 0.0, 0, 0, 0.0,
                    List.of(), List.of(),
                    emptySvg(640, 225, "No game data available."),
                    emptySvg(640, 225, "No daily PnL data available."),
                    emptySvg(640, 215, "No win/loss distribution available.")
            );
        }

        public double gamePassRate() {
            int completed = gamesWon + gamesLost;
            return completed > 0 ? (gamesWon * 100.0 / completed) : 0.0;
        }

        public double rthWinRate() {
            return rthTrades > 0 ? (rthWins * 100.0 / rthTrades) : 0.0;
        }

        public double globexWinRate() {
            return globexTrades > 0 ? (globexWins * 100.0 / globexTrades) : 0.0;
        }
    }

    private TradeAnalyticsUtil() {}

    public static DetailedStats analyze(Path ledgerPath) throws IOException {
        if (ledgerPath == null || !Files.exists(ledgerPath)) {
            return DetailedStats.empty();
        }
        return analyzeAll(List.of(ledgerPath));
    }

    public static DetailedStats analyzeAll(List<Path> ledgerPaths) throws IOException {
        if (ledgerPaths == null || ledgerPaths.isEmpty()) {
            return DetailedStats.empty();
        }

        int total = 0;
        int wins = 0;
        int losses = 0;
        double netPnL = 0.0;
        double grossWin = 0.0;
        double grossLoss = 0.0;
        double largestWin = 0.0;
        double largestLoss = 0.0;

        int curWinStreak = 0;
        int curLossStreak = 0;
        int maxWinStreak = 0;
        int maxLossStreak = 0;

        // Topstep discrete game state
        List<GameOutcome> games = new ArrayList<>();
        int gameNum = 1;
        double gamePnL = 0.0;
        double gameHwm = 0.0;
        double gameMaxDd = 0.0;
        int gameTrades = 0;
        int gamesWon = 0;
        int gamesLost = 0;
        double overallMaxGameDd = 0.0;

        // Daily aggregation
        Map<String, double[]> dayMap = new TreeMap<>(); // date -> [netPnL, trades, wins]

        // Session aggregation (RTH vs Globex)
        int rthTrades = 0, rthWins = 0;
        double rthPnL = 0.0;
        int globexTrades = 0, globexWins = 0;
        double globexPnL = 0.0;

        for (Path ledgerPath : ledgerPaths) {
            if (ledgerPath == null || !Files.exists(ledgerPath)) continue;
            List<String> lines = Files.readAllLines(ledgerPath, StandardCharsets.UTF_8);
            if (lines.size() <= 1) continue;

            // Reset active game state across separate fold/ledger boundaries so games don't bleed across folds
            if (gameTrades > 0) {
                games.add(new GameOutcome(gameNum++, gamePnL, gameMaxDd, gameTrades, gamePnL > 0, false));
                gamePnL = 0.0;
                gameHwm = 0.0;
                gameMaxDd = 0.0;
                gameTrades = 0;
            }
            curWinStreak = 0;
            curLossStreak = 0;

            for (int i = 1; i < lines.size(); i++) {
                String line = lines.get(i).trim();
                if (line.isEmpty()) continue;

                String[] cols = line.split("\t");
                if (cols.length < 8) continue;

                double pnl;
                try {
                    pnl = Double.parseDouble(cols[7].trim());
                } catch (NumberFormatException e) {
                    continue;
                }

                String exitRaw = cols.length > 3 ? cols[3].trim() : "";
                String entryRaw = cols.length > 2 ? cols[2].trim() : exitRaw;

                total++;
                netPnL += pnl;

                if (pnl > 0.0) {
                    wins++;
                    grossWin += pnl;
                    if (pnl > largestWin) largestWin = pnl;
                    curWinStreak++;
                    curLossStreak = 0;
                    if (curWinStreak > maxWinStreak) maxWinStreak = curWinStreak;
                } else if (pnl < 0.0) {
                    losses++;
                    grossLoss += Math.abs(pnl);
                    if (pnl < largestLoss) largestLoss = pnl;
                    curLossStreak++;
                    curWinStreak = 0;
                    if (curLossStreak > maxLossStreak) maxLossStreak = curLossStreak;
                }

                // Track discrete Topstep game (+$4,000 target / -$1,000 trailing DD)
                gameTrades++;
                gamePnL += pnl;
                if (gamePnL > gameHwm) gameHwm = gamePnL;
                double trailingDd = gameHwm - gamePnL;
                if (trailingDd > gameMaxDd) gameMaxDd = trailingDd;
                if (trailingDd > overallMaxGameDd) overallMaxGameDd = trailingDd;

                if (trailingDd >= TRAILING_DD_LIMIT) {
                    gamesLost++;
                    games.add(new GameOutcome(gameNum++, gamePnL, gameMaxDd, gameTrades, false, true));
                    gamePnL = 0.0;
                    gameHwm = 0.0;
                    gameMaxDd = 0.0;
                    gameTrades = 0;
                } else if (gamePnL >= WIN_TARGET) {
                    gamesWon++;
                    games.add(new GameOutcome(gameNum++, gamePnL, gameMaxDd, gameTrades, true, true));
                    gamePnL = 0.0;
                    gameHwm = 0.0;
                    gameMaxDd = 0.0;
                    gameTrades = 0;
                }

                // Parse timestamp for Daily & Session grouping
                OffsetDateTime exitDt = parseTimestamp(exitRaw);
                OffsetDateTime entryDt = parseTimestamp(entryRaw);
                String dateKey = (exitDt != null)
                        ? exitDt.atZoneSameInstant(ET_ZONE).toLocalDate().toString()
                        : (exitRaw.length() >= 10 ? exitRaw.substring(0, 10) : "Unknown");

                double[] dAcc = dayMap.computeIfAbsent(dateKey, k -> new double[3]);
                dAcc[0] += pnl;
                dAcc[1] += 1.0;
                if (pnl > 0.0) dAcc[2] += 1.0;

                OffsetDateTime sessionDt = (entryDt != null) ? entryDt : exitDt;
                boolean isRth = false;
                if (sessionDt != null) {
                    LocalTime lt = sessionDt.atZoneSameInstant(ET_ZONE).toLocalTime();
                    isRth = !lt.isBefore(RTH_START) && lt.isBefore(RTH_END);
                }
                if (isRth) {
                    rthTrades++;
                    rthPnL += pnl;
                    if (pnl > 0.0) rthWins++;
                } else {
                    globexTrades++;
                    globexPnL += pnl;
                    if (pnl > 0.0) globexWins++;
                }
            }
        }

        if (gameTrades > 0) {
            games.add(new GameOutcome(gameNum, gamePnL, gameMaxDd, gameTrades, gamePnL > 0, false));
        }

        if (total == 0) {
            return DetailedStats.empty();
        }

        double pf = grossLoss > 0.0 ? (grossWin / grossLoss) : (grossWin > 0.0 ? 99.99 : 0.0);
        double winRate = (wins * 100.0) / total;
        double expectancy = netPnL / total;
        double avgWin = wins > 0 ? (grossWin / wins) : 0.0;
        double avgLoss = losses > 0 ? (grossLoss / losses) : 0.0;
        double payoffRatio = avgLoss > 0.0 ? (avgWin / avgLoss) : (avgWin > 0.0 ? 99.99 : 0.0);

        List<DailyPnL> dailySeries = new ArrayList<>();
        int winningDays = 0;
        double bestDay = Double.NEGATIVE_INFINITY;
        double worstDay = Double.POSITIVE_INFINITY;
        double sumDayPnL = 0.0;

        for (Map.Entry<String, double[]> e : dayMap.entrySet()) {
            double dp = e.getValue()[0];
            int dt = (int) e.getValue()[1];
            int dw = (int) e.getValue()[2];
            dailySeries.add(new DailyPnL(e.getKey(), dp, dt, dw));
            if (dp > 0.0) winningDays++;
            if (dp > bestDay) bestDay = dp;
            if (dp < worstDay) worstDay = dp;
            sumDayPnL += dp;
        }
        if (dailySeries.isEmpty()) {
            bestDay = 0.0;
            worstDay = 0.0;
        }

        // Annualized Daily Sharpe & Sortino (252 trading days)
        double dailySharpe = 0.0;
        double dailySortino = 0.0;
        if (dailySeries.size() > 1) {
            double meanDay = sumDayPnL / dailySeries.size();
            double sqAll = 0.0;
            double sqDown = 0.0;
            for (DailyPnL d : dailySeries) {
                double diff = d.netPnL() - meanDay;
                sqAll += diff * diff;
                if (d.netPnL() < 0.0) {
                    sqDown += d.netPnL() * d.netPnL();
                }
            }
            double stdAll = Math.sqrt(sqAll / (dailySeries.size() - 1));
            double stdDown = Math.sqrt(sqDown / dailySeries.size());
            if (stdAll > 1e-9) {
                dailySharpe = (meanDay / stdAll) * Math.sqrt(252.0);
            }
            if (stdDown > 1e-9) {
                dailySortino = (meanDay / stdDown) * Math.sqrt(252.0);
            } else if (meanDay > 0.0) {
                dailySortino = 99.99;
            }
        }

        String perGameSvg = buildPerGameSvg(games);
        String dailySvg = buildDailyPnLSvg(dailySeries);
        String winLossSvg = buildWinLossSvg(wins, losses, grossWin, grossLoss, avgWin, avgLoss, largestWin, Math.abs(largestLoss));

        return new DetailedStats(
                total, netPnL, pf, winRate, expectancy, avgWin, avgLoss, payoffRatio,
                largestWin, largestLoss, maxWinStreak, maxLossStreak,
                dailySharpe, dailySortino, winningDays, dailySeries.size(), bestDay, worstDay,
                gamesWon, gamesLost, overallMaxGameDd,
                rthTrades, rthWins, rthPnL, globexTrades, globexWins, globexPnL,
                games, dailySeries, perGameSvg, dailySvg, winLossSvg
        );
    }

    private static OffsetDateTime parseTimestamp(String raw) {
        if (raw == null || raw.isBlank()) return null;
        try {
            return OffsetDateTime.parse(raw);
        } catch (DateTimeParseException e) {
            return null;
        }
    }

    // --- SVG CHART BUILDERS ---

    private static String buildPerGameSvg(List<GameOutcome> games) {
        int w = 640, h = 230, padL = 58, padR = 18, padT = 18, padB = 26;
        int plotW = w - padL - padR, plotH = h - padT - padB;
        if (games.isEmpty()) return emptySvg(w, h, "No discrete Topstep games found.");

        List<GameOutcome> view = games.size() > 80 ? games.subList(games.size() - 80, games.size()) : games;

        double minY = -1200.0;
        double maxY = 4400.0;
        for (GameOutcome g : view) {
            minY = Math.min(minY, Math.min(g.netPnL(), -g.maxTrailingDd()));
            maxY = Math.max(maxY, g.netPnL());
        }
        double span = maxY - minY;
        minY -= span * 0.05;
        maxY += span * 0.05;

        StringBuilder sb = new StringBuilder();
        sb.append(String.format(Locale.US, "<svg viewBox=\"0 0 %d %d\" class=\"chart-svg\">", w, h));
        appendGrid(sb, w, padL, padR, padT, plotH, minY, maxY);

        double zeroY = mapY(0.0, minY, maxY, padT, plotH);
        double targetY = mapY(WIN_TARGET, minY, maxY, padT, plotH);
        double ddLimitY = mapY(-TRAILING_DD_LIMIT, minY, maxY, padT, plotH);

        sb.append(String.format(Locale.US, "<line x1=\"%d\" y1=\"%.1f\" x2=\"%d\" y2=\"%.1f\" stroke=\"#4ade80\" stroke-dasharray=\"4,3\" stroke-width=\"1\" opacity=\"0.65\"/>",
                padL, targetY, w - padR, targetY));
        sb.append(String.format(Locale.US, "<line x1=\"%d\" y1=\"%.1f\" x2=\"%d\" y2=\"%.1f\" stroke=\"#f87171\" stroke-dasharray=\"4,3\" stroke-width=\"1\" opacity=\"0.65\"/>",
                padL, ddLimitY, w - padR, ddLimitY));
        sb.append(String.format(Locale.US, "<line x1=\"%d\" y1=\"%.1f\" x2=\"%d\" y2=\"%.1f\" stroke=\"#475569\" stroke-width=\"1\"/>",
                padL, zeroY, w - padR, zeroY));

        int n = view.size();
        double slotW = (double) plotW / n;
        double barW = Math.max(2.0, slotW * 0.68);
        StringBuilder ddLinePts = new StringBuilder();

        for (int i = 0; i < n; i++) {
            GameOutcome g = view.get(i);
            double xCenter = padL + (i + 0.5) * slotW;
            double xBar = xCenter - barW / 2.0;

            double valY = mapY(g.netPnL(), minY, maxY, padT, plotH);
            double topY = Math.min(zeroY, valY);
            double barH = Math.max(2.0, Math.abs(valY - zeroY));
            String color = !g.completed() ? "#38bdf8" : (g.won() ? "#4ade80" : "#f87171");

            sb.append(String.format(Locale.US,
                    "<rect x=\"%.1f\" y=\"%.1f\" width=\"%.1f\" height=\"%.1f\" fill=\"%s\" opacity=\"0.85\"><title>Game #%d (%d tr): Net $%+.2f | Peak DD: -$%.2f</title></rect>",
                    xBar, topY, barW, barH, color, g.gameNumber(), g.tradeCount(), g.netPnL(), g.maxTrailingDd()));

            double ddY = mapY(-g.maxTrailingDd(), minY, maxY, padT, plotH);
            ddLinePts.append(String.format(Locale.US, "%.1f,%.1f ", xCenter, ddY));
        }

        sb.append(String.format(Locale.US, "<polyline fill=\"none\" stroke=\"#fb923c\" stroke-width=\"1.6\" points=\"%s\"/>", ddLinePts));
        sb.append(String.format(Locale.US, "<text x=\"%d\" y=\"%d\" fill=\"#94a3b8\" font-size=\"9.5\">Game #%d</text>",
                padL, h - 7, view.get(0).gameNumber()));
        sb.append(String.format(Locale.US, "<text x=\"%d\" y=\"%d\" fill=\"#94a3b8\" font-size=\"9.5\" text-anchor=\"end\">Game #%d (showing last %d of %d games)</text>",
                w - padR, h - 7, view.get(n - 1).gameNumber(), n, games.size()));
        sb.append("</svg>");
        return sb.toString();
    }

    private static String buildDailyPnLSvg(List<DailyPnL> days) {
        int w = 640, h = 230, padL = 58, padR = 18, padT = 18, padB = 26;
        int plotW = w - padL - padR, plotH = h - padT - padB;
        if (days.isEmpty()) return emptySvg(w, h, "No daily PnL records found.");

        double minY = 0.0, maxY = 0.0;
        for (DailyPnL d : days) {
            minY = Math.min(minY, d.netPnL());
            maxY = Math.max(maxY, d.netPnL());
        }
        if (minY == maxY) { minY -= 100.0; maxY += 100.0; }
        double span = maxY - minY;
        minY -= span * 0.08;
        maxY += span * 0.08;

        StringBuilder sb = new StringBuilder();
        sb.append(String.format(Locale.US, "<svg viewBox=\"0 0 %d %d\" class=\"chart-svg\">", w, h));
        appendGrid(sb, w, padL, padR, padT, plotH, minY, maxY);

        double zeroY = mapY(0.0, minY, maxY, padT, plotH);
        sb.append(String.format(Locale.US, "<line x1=\"%d\" y1=\"%.1f\" x2=\"%d\" y2=\"%.1f\" stroke=\"#475569\" stroke-width=\"1\"/>",
                padL, zeroY, w - padR, zeroY));

        int n = days.size();
        double slotW = (double) plotW / n;
        double barW = Math.max(3.0, Math.min(22.0, slotW * 0.72));

        for (int i = 0; i < n; i++) {
            DailyPnL d = days.get(i);
            double xCenter = padL + (i + 0.5) * slotW;
            double xBar = xCenter - barW / 2.0;
            double valY = mapY(d.netPnL(), minY, maxY, padT, plotH);
            double topY = Math.min(zeroY, valY);
            double barH = Math.max(2.0, Math.abs(valY - zeroY));
            String color = d.netPnL() >= 0.0 ? "#4ade80" : "#f87171";

            sb.append(String.format(Locale.US,
                    "<rect x=\"%.1f\" y=\"%.1f\" width=\"%.1f\" height=\"%.1f\" fill=\"%s\" rx=\"2\"><title>%s: $%+.2f (%d trades, %d wins)</title></rect>",
                    xBar, topY, barW, barH, color, d.date(), d.netPnL(), d.trades(), d.wins()));
        }

        sb.append(String.format(Locale.US, "<text x=\"%d\" y=\"%d\" fill=\"#94a3b8\" font-size=\"9.5\">%s</text>",
                padL, h - 7, days.get(0).date()));
        sb.append(String.format(Locale.US, "<text x=\"%d\" y=\"%d\" fill=\"#94a3b8\" font-size=\"9.5\" text-anchor=\"end\">%s (%d trading days)</text>",
                w - padR, h - 7, days.get(n - 1).date(), n));
        sb.append("</svg>");
        return sb.toString();
    }

    private static String buildWinLossSvg(int wins, int losses, double grossWin, double grossLoss,
                                          double avgWin, double avgLoss, double maxWin, double maxLoss) {
        int w = 640, h = 215, padL = 62, padR = 24, padT = 22, padB = 30;
        int plotW = w - padL - padR, plotH = h - padT - padB;
        if (wins == 0 && losses == 0) return emptySvg(w, h, "No trades for Win/Loss breakdown.");

        String[] labels = {"Avg Trade ($)", "Largest Trade ($)", "Trade Count"};
        double[] winVals = {avgWin, maxWin, wins};
        double[] lossVals = {avgLoss, maxLoss, losses};

        StringBuilder sb = new StringBuilder();
        sb.append(String.format(Locale.US, "<svg viewBox=\"0 0 %d %d\" class=\"chart-svg\">", w, h));

        for (int r = 0; r <= 4; r++) {
            double yPx = padT + (r / 4.0) * plotH;
            sb.append(String.format(Locale.US, "<line x1=\"%d\" y1=\"%.1f\" x2=\"%d\" y2=\"%.1f\" stroke=\"#1e293b\" stroke-width=\"1\"/>",
                    padL, yPx, w - padR, yPx));
        }

        double groupW = plotW / 3.0;
        double barW = Math.min(44.0, groupW * 0.28);

        for (int g = 0; g < 3; g++) {
            double maxPair = Math.max(1.0, Math.max(winVals[g], lossVals[g]) * 1.15);
            double xMid = padL + (g + 0.5) * groupW;

            double wH = (winVals[g] / maxPair) * plotH;
            double lH = (lossVals[g] / maxPair) * plotH;
            double baseY = padT + plotH;

            sb.append(String.format(Locale.US,
                    "<rect x=\"%.1f\" y=\"%.1f\" width=\"%.1f\" height=\"%.1f\" fill=\"#4ade80\" rx=\"3\"/>",
                    xMid - barW - 4, baseY - wH, barW, Math.max(2.0, wH)));
            sb.append(String.format(Locale.US,
                    "<rect x=\"%.1f\" y=\"%.1f\" width=\"%.1f\" height=\"%.1f\" fill=\"#f87171\" rx=\"3\"/>",
                    xMid + 4, baseY - lH, barW, Math.max(2.0, lH)));

            String wTxt = (g < 2) ? String.format(Locale.US, "$%.0f", winVals[g]) : String.format(Locale.US, "%,d", wins);
            String lTxt = (g < 2) ? String.format(Locale.US, "-$%.0f", lossVals[g]) : String.format(Locale.US, "%,d", losses);

            sb.append(String.format(Locale.US,
                    "<text x=\"%.1f\" y=\"%.1f\" fill=\"#4ade80\" font-size=\"10\" font-weight=\"600\" text-anchor=\"middle\">%s</text>",
                    xMid - barW / 2.0 - 4, baseY - wH - 5, wTxt));
            sb.append(String.format(Locale.US,
                    "<text x=\"%.1f\" y=\"%.1f\" fill=\"#f87171\" font-size=\"10\" font-weight=\"600\" text-anchor=\"middle\">%s</text>",
                    xMid + barW / 2.0 + 4, baseY - lH - 5, lTxt));

            sb.append(String.format(Locale.US,
                    "<text x=\"%.1f\" y=\"%d\" fill=\"#cbd5e1\" font-size=\"10.5\" font-weight=\"600\" text-anchor=\"middle\">%s</text>",
                    xMid, h - 8, labels[g]));
        }

        sb.append("</svg>");
        return sb.toString();
    }

    private static void appendGrid(StringBuilder sb, int w, int padL, int padR, int padT, int plotH, double minY, double maxY) {
        for (int r = 0; r <= 4; r++) {
            double frac = r / 4.0;
            double yVal = maxY - frac * (maxY - minY);
            double yPx = padT + frac * plotH;
            sb.append(String.format(Locale.US, "<line x1=\"%d\" y1=\"%.1f\" x2=\"%d\" y2=\"%.1f\" stroke=\"#1e293b\" stroke-width=\"1\"/>",
                    padL, yPx, w - padR, yPx));
            sb.append(String.format(Locale.US, "<text x=\"%d\" y=\"%.1f\" fill=\"#94a3b8\" font-size=\"10\" text-anchor=\"end\">$%.0f</text>",
                    padL - 6, yPx + 3.5, yVal));
        }
    }

    private static double mapY(double val, double minY, double maxY, int padT, int plotH) {
        return padT + (1.0 - ((val - minY) / (maxY - minY))) * plotH;
    }

    private static String emptySvg(int w, int h, String message) {
        String safe = message == null ? "" : message.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;");
        return String.format(Locale.US,
                "<svg viewBox=\"0 0 %d %d\" class=\"chart-svg\"><text x=\"%d\" y=\"%d\" fill=\"#64748b\" font-size=\"12.5\" text-anchor=\"middle\">%s</text></svg>",
                w, h, w / 2, h / 2, safe);
    }
}
