package net.daveray.ddqn.util;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

import net.daveray.ddqn.util.CalibrationPlotterUtil.LedgerStats;
import net.daveray.ddqn.util.TradeAnalyticsUtil.DetailedStats;
import net.daveray.ddqn.util.TrainingAnalyticsUtil.CalibrationSummary;
import net.daveray.ddqn.util.TrainingAnalyticsUtil.LiveHistorySummary;
import net.daveray.ddqn.util.TrainingAnalyticsUtil.LiveSessionPoint;
import net.daveray.ddqn.util.TrainingAnalyticsUtil.WeightHealthSummary;

/**
 * Stage-Scoped 289-Feature Rainbow IQN Training, Walk-Forward Refit, Shadow A/B & Live Telemetry Dashboard.
 * Aggregates metrics from TradeAnalyticsUtil and TrainingAnalyticsUtil into 4 pipeline sections,
 * including Stage 4 Current Session + Cumulative Live Learning Curve across logs/live_history/*.tsv.
 */
public final class SummaryDashboardUtil {

    private SummaryDashboardUtil() {}

    public static void main(String[] args) throws IOException {
        Path logsDir = Path.of(args.length > 0 ? args[0] : "logs");
        Path dataDir = Path.of(args.length > 1 ? args[1] : "data");
        Path outHtml = Path.of(args.length > 2 ? args[2] : logsDir.resolve("dashboard_289.html").toString());

        generateDashboard(logsDir, dataDir, outHtml);
        System.out.println("[DASHBOARD] Generated stage-scoped 289-feature dashboard: " + outHtml.toAbsolutePath());
    }

    public static void generateDashboard(Path logsDir, Path dataDir, Path outHtml) throws IOException {
        // Stage 1: Calibration & 3-Fold OOS Validation
        Path calibLog = TrainingAnalyticsUtil.resolveFirstExisting(logsDir, "stage1_calibrate_289.log", "rainbow_iqn-train.log");
        CalibrationSummary calib = TrainingAnalyticsUtil.analyzeCalibrationCurve(calibLog);

        List<LedgerStats> foldValStats = new ArrayList<>();
        List<Path> foldValPaths = new ArrayList<>();
        for (int f = 1; f <= calib.foldCount(); f++) {
            Path fp = logsDir.resolve("calib_fold_" + f + "_val_trades.tsv");
            foldValPaths.add(fp);
            foldValStats.add(CalibrationPlotterUtil.parseTradeLedger(fp));
        }
        DetailedStats stage1OosDet = TradeAnalyticsUtil.analyzeAll(foldValPaths);
        String valFoldsSvg = TrainingAnalyticsUtil.buildMultiFoldValSvg(foldValStats);

        // Stage 2: Initial 35d Refit (In-Sample)
        Path refitLedger = logsDir.resolve("calibrated_refit_trades.tsv");
        LedgerStats refitStats = CalibrationPlotterUtil.parseTradeLedger(refitLedger);
        DetailedStats refitDet = TradeAnalyticsUtil.analyze(refitLedger);
        String stage2Svg = TrainingAnalyticsUtil.buildEquityDrawdownSvg(refitStats);
        String longShortSvg = TrainingAnalyticsUtil.buildLongShortSvg(refitStats);

        // Stage 3: Rolling Walk-Forward & Shadow A/B Gate
        Path weekendLedger = logsDir.resolve("weekend_refit_train_trades.tsv");
        Path incLedger = logsDir.resolve("shadow_incumbent_trades.tsv");
        Path candLedger = logsDir.resolve("shadow_candidate_trades.tsv");

        LedgerStats weekendStats = CalibrationPlotterUtil.parseTradeLedger(weekendLedger);
        LedgerStats shadowInc = CalibrationPlotterUtil.parseTradeLedger(incLedger);
        LedgerStats shadowCand = CalibrationPlotterUtil.parseTradeLedger(candLedger);
        DetailedStats incDet = TradeAnalyticsUtil.analyze(incLedger);
        DetailedStats candDet = TradeAnalyticsUtil.analyze(candLedger);

        String shadowSvg = TrainingAnalyticsUtil.buildShadowComparisonSvg(shadowInc, shadowCand);
        List<String> refitDecisions = TrainingAnalyticsUtil.extractRefitDecisions(logsDir.resolve("daily_refit_289.log"), 8);
        String gateStatus = TrainingAnalyticsUtil.latestGateOutcome(refitDecisions);

        // Stage 4: Current Live Walk-Forward Session + Cumulative Live History
        Path liveLedger = logsDir.resolve("live_trades.tsv");
        LedgerStats liveCurrentStats = CalibrationPlotterUtil.parseTradeLedger(liveLedger);
        DetailedStats liveCurrentDet = TradeAnalyticsUtil.analyze(liveLedger);

        LiveHistorySummary liveHistory = TrainingAnalyticsUtil.analyzeLiveHistory(logsDir);
        DetailedStats liveCumulativeDet = TradeAnalyticsUtil.analyzeAll(liveHistory.orderedLedgers());

        // Checkpoint Weight Diagnostics
        List<WeightHealthSummary> checkpoints = List.of(
                TrainingAnalyticsUtil.inspectCheckpoint(dataDir.resolve("nq_rainbow_iqn_289_best.bin")),
                TrainingAnalyticsUtil.inspectCheckpoint(dataDir.resolve("nq_rainbow_iqn_289_active.bin")),
                TrainingAnalyticsUtil.inspectCheckpoint(dataDir.resolve("nq_rainbow_iqn_289_active_candidate.bin"))
        );

        String html = buildHtml(
                logsDir, dataDir,
                calib, foldValStats, stage1OosDet, valFoldsSvg,
                refitStats, refitDet, stage2Svg, longShortSvg,
                weekendStats, shadowInc, shadowCand, incDet, candDet, shadowSvg, refitDecisions, gateStatus,
                liveCurrentStats, liveCurrentDet, liveHistory, liveCumulativeDet,
                checkpoints
        );

        if (outHtml.getParent() != null) {
            Files.createDirectories(outHtml.getParent());
        }
        Files.writeString(outHtml, html, StandardCharsets.UTF_8);
    }

    private static String buildHtml(
            Path logsDir, Path dataDir,
            CalibrationSummary calib, List<LedgerStats> foldValStats, DetailedStats s1Det, String valFoldsSvg,
            LedgerStats refitStats, DetailedStats s2Det, String stage2Svg, String longShortSvg,
            LedgerStats weekendStats, LedgerStats shadowInc, LedgerStats shadowCand,
            DetailedStats incDet, DetailedStats candDet, String shadowSvg,
            List<String> refitDecisions, String gateStatus,
            LedgerStats liveCur, DetailedStats liveCurDet,
            LiveHistorySummary liveHist, DetailedStats liveCumDet,
            List<WeightHealthSummary> checkpoints) {

        StringBuilder stageRows = new StringBuilder();
        Map<String, LedgerStats> stages = new LinkedHashMap<>();
        for (int i = 0; i < foldValStats.size(); i++) {
            stages.put("Stage 1: Fold " + (i + 1) + " OOS Val", foldValStats.get(i));
        }
        stages.put("Stage 2: Initial Refit (35d In-Sample)", refitStats);
        stages.put("Stage 3: Rolling Refit Train", weekendStats);
        stages.put("Stage 3: Shadow Holdout (Incumbent)", shadowInc);
        stages.put("Stage 3: Shadow Holdout (Candidate)", shadowCand);
        stages.put("Stage 4: Live Current Session (NQ=F)", liveCur);

        for (Map.Entry<String, LedgerStats> e : stages.entrySet()) {
            LedgerStats s = e.getValue();
            String pnlCls = s.netPnL() >= 0 ? "pos" : "neg";
            stageRows.append(String.format(Locale.US,
                    "<tr><td>%s</td><td>%,d</td><td class=\"%s\">$%+.2f</td><td>%.2f</td><td>%.1f%%</td><td>$%.2f</td><td>%dW / %dL (%.0f%%)</td></tr>%n",
                    TrainingAnalyticsUtil.escapeHtml(e.getKey()), s.totalTrades(), pnlCls, s.netPnL(),
                    s.profitFactor(), s.winRate(), s.maxPerGameDrawdown(),
                    s.gamesWon(), s.gamesLost(), s.gamePassRate()));
        }

        // Append All-Time Cumulative Live History row
        String cumPnlCls = liveCumDet.netPnL() >= 0 ? "pos" : "neg";
        stageRows.append(String.format(Locale.US,
                "<tr style=\"background:rgba(56,189,248,0.06);\"><td><strong>Stage 4: Live All-Time History (%d session(s))</strong></td><td><strong>%,d</strong></td><td class=\"%s\">$%+.2f</td><td>%.2f</td><td>%.1f%%</td><td>$%.2f</td><td>%dW / %dL (%.0f%%)</td></tr>%n",
                liveHist.sessionCount(), liveCumDet.totalTrades(), cumPnlCls, liveCumDet.netPnL(),
                liveCumDet.profitFactor(), liveCumDet.winRate(), liveCumDet.maxPerGameDrawdown(),
                liveCumDet.gamesWon(), liveCumDet.gamesLost(), liveCumDet.gamePassRate()));

        StringBuilder weightRows = new StringBuilder();
        for (WeightHealthSummary wh : checkpoints) {
            if (!wh.exists()) {
                weightRows.append(String.format("<tr><td>%s</td><td colspan=\"6\" style=\"color:#64748b;\">Not found</td></tr>%n",
                        TrainingAnalyticsUtil.escapeHtml(wh.fileName())));
            } else {
                String healthBadge = wh.nonFiniteCount() == 0
                        ? "<span class=\"badge-ok\">HEALTHY</span>"
                        : "<span class=\"badge-warn\">NaN/Inf</span>";
                weightRows.append(String.format(Locale.US,
                        "<tr><td><code>%s</code></td><td>%,d</td><td>%d</td><td>%.4f</td><td>%d / 64</td><td>%d / %d</td><td>%.4f &nbsp;%s</td></tr>%n",
                        TrainingAnalyticsUtil.escapeHtml(wh.fileName()), wh.globalStep(), wh.stateDim(),
                        wh.sharedWeightStd(), wh.sharedDeadRelus(),
                        wh.sharedZeroInputs(), wh.stateDim(), wh.meanNoisySigma(), healthBadge));
            }
        }

        StringBuilder decisionHtml = new StringBuilder();
        if (refitDecisions.isEmpty()) {
            decisionHtml.append("<div class=\"log-line\" style=\"color:#64748b;\">No promotion/rejection entries found in daily_refit_289.log</div>");
        } else {
            for (String line : refitDecisions) {
                decisionHtml.append("<div class=\"log-line\">").append(TrainingAnalyticsUtil.escapeHtml(line)).append("</div>");
            }
        }

        StringBuilder sessionBreakdownHtml = new StringBuilder();
        if (liveHist.sessions().isEmpty()) {
            sessionBreakdownHtml.append("<div style=\"font-size:11px;color:#64748b;padding:6px 0;\">No archived or active live walk-forward sessions yet.</div>");
        } else {
            sessionBreakdownHtml.append("<table><thead><tr><th>Session</th><th>Trades</th><th>Session Net PnL</th><th>Cumulative PnL</th><th>Status</th></tr></thead><tbody>");
            for (LiveSessionPoint sp : liveHist.sessions()) {
                String sCls = sp.sessionPnL() >= 0 ? "pos" : "neg";
                String cCls = sp.cumulativePnL() >= 0 ? "pos" : "neg";
                String badge = sp.active()
                        ? "<span class=\"badge-live\">ACTIVE</span>"
                        : "<span class=\"badge-muted\">ARCHIVED</span>";
                sessionBreakdownHtml.append(String.format(Locale.US,
                        "<tr><td>%s</td><td>%,d</td><td class=\"%s\">$%+.2f</td><td class=\"%s\">$%+.2f</td><td>%s</td></tr>",
                        TrainingAnalyticsUtil.escapeHtml(sp.label()), sp.tradeCount(),
                        sCls, sp.sessionPnL(), cCls, sp.cumulativePnL(), badge));
            }
            sessionBreakdownHtml.append("</tbody></table>");
        }

        String gateColor = "PROMOTED".equals(gateStatus) ? "#4ade80" : ("REJECTED".equals(gateStatus) ? "#fb923c" : "#94a3b8");

        String htmlTemplate = String.join("\n",
                "<!DOCTYPE html>",
                "<html lang=\"en\">",
                "<head>",
                "  <meta charset=\"UTF-8\"/>",
                "  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\"/>",
                "  <title>Rainbow IQN (stateDim=289) Stage-Scoped Training &amp; Live Telemetry</title>",
                "  <style>",
                "    * { box-sizing: border-box; margin: 0; padding: 0; }",
                "    body { background: #0b1120; color: #e2e8f0; font-family: -apple-system, BlinkMacSystemFont, \"Segoe UI\", Roboto, sans-serif; padding: 14px 20px 28px 20px; }",
                "    .header { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 14px; }",
                "    .header h1 { font-size: 18px; color: #38bdf8; font-weight: 700; }",
                "    .header .meta { font-size: 11px; color: #94a3b8; }",
                "    .stage-section { background: #0f172a; border: 1px solid #1e293b; border-radius: 12px; padding: 12px 14px; margin-bottom: 14px; }",
                "    .stage-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; border-bottom: 1px solid #1e293b; padding-bottom: 6px; }",
                "    .stage-title { font-size: 14px; font-weight: 700; color: #f8fafc; display: flex; align-items: center; gap: 8px; }",
                "    .stage-badge { font-size: 10px; font-weight: 700; padding: 2px 7px; border-radius: 4px; background: rgba(56, 189, 248, 0.15); color: #38bdf8; text-transform: uppercase; letter-spacing: 0.04em; }",
                "    .stage-src { font-size: 10.5px; color: #64748b; font-family: monospace; }",
                "    .sub-label { font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: #94a3b8; margin: 6px 0 6px 0; }",
                "    .kpi-grid-6 { display: grid; grid-template-columns: repeat(6, 1fr); gap: 8px; margin-bottom: 10px; }",
                "    .kpi-card { background: #111827; border: 1px solid #1e293b; border-radius: 8px; padding: 8px 10px; }",
                "    .kpi-label { font-size: 9.5px; text-transform: uppercase; letter-spacing: 0.04em; color: #94a3b8; margin-bottom: 2px; }",
                "    .kpi-val { font-size: 14px; font-weight: 700; }",
                "    .kpi-sub { font-size: 9.5px; color: #64748b; margin-top: 2px; }",
                "    .charts-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }",
                "    .card { background: #111827; border: 1px solid #1e293b; border-radius: 10px; padding: 11px 14px; }",
                "    .card-title { font-size: 12.5px; font-weight: 600; color: #f1f5f9; margin-bottom: 5px; }",
                "    .legend { display: flex; flex-wrap: wrap; gap: 12px; font-size: 11px; color: #94a3b8; margin-bottom: 6px; }",
                "    .legend span { display: inline-flex; align-items: center; gap: 5px; }",
                "    .dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }",
                "    .chart-svg { width: 100%; height: auto; display: block; }",
                "    .stat-pills { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-top: 8px; }",
                "    .pill { background: #0f172a; border: 1px solid #1e293b; border-radius: 6px; padding: 6px 8px; }",
                "    .pill-k { font-size: 9.5px; color: #94a3b8; text-transform: uppercase; }",
                "    .pill-v { font-size: 12px; font-weight: 700; color: #f8fafc; margin-top: 1px; }",
                "    table { width: 100%; border-collapse: collapse; font-size: 11.5px; margin-top: 6px; }",
                "    th { text-align: left; color: #94a3b8; font-weight: 600; border-bottom: 1px solid #1e293b; padding: 5px 6px; }",
                "    td { padding: 5px 6px; border-bottom: 1px solid #0f172a; }",
                "    .pos { color: #4ade80; font-weight: 600; }",
                "    .neg { color: #f87171; font-weight: 600; }",
                "    .badge-ok { background: rgba(74, 222, 128, 0.15); color: #4ade80; padding: 1px 6px; border-radius: 4px; font-size: 10px; font-weight: 700; }",
                "    .badge-warn { background: rgba(248, 113, 113, 0.15); color: #f87171; padding: 1px 6px; border-radius: 4px; font-size: 10px; font-weight: 700; }",
                "    .badge-live { background: rgba(56, 189, 248, 0.15); color: #38bdf8; padding: 1px 6px; border-radius: 4px; font-size: 10px; font-weight: 700; }",
                "    .badge-muted { background: rgba(148, 163, 184, 0.15); color: #94a3b8; padding: 1px 6px; border-radius: 4px; font-size: 10px; font-weight: 700; }",
                "    .log-box { margin-top: 8px; background: #090d16; border: 1px solid #1e293b; border-radius: 6px; padding: 7px 10px; font-family: monospace; font-size: 10.5px; color: #cbd5e1; max-height: 200px; overflow-y: auto; }",
                "    .log-line { margin-bottom: 3px; }",
                "    @media (max-width: 1200px) {",
                "      .kpi-grid-6 { grid-template-columns: repeat(3, 1fr); }",
                "      .charts-grid { grid-template-columns: 1fr; }",
                "    }",
                "  </style>",
                "</head>",
                "<body>",
                "  <div class=\"header\">",
                "    <h1>Rainbow IQN (stateDim=289) Stage-Scoped Calibration, Risk &amp; Live Telemetry</h1>",
                "    <div class=\"meta\">Logs: __LOGS_DIR__ &nbsp;|&nbsp; Data: __DATA_DIR__</div>",
                "  </div>",
                "",
                "  <!-- STAGE 1 -->",
                "  <div class=\"stage-section\">",
                "    <div class=\"stage-header\">",
                "      <div class=\"stage-title\"><span class=\"stage-badge\">Stage 1</span> 3-Fold Walk-Forward Calibration &amp; Out-of-Sample Validation</div>",
                "      <div class=\"stage-src\">stage1_calibrate_289.log + calib_fold_1..3_val_trades.tsv</div>",
                "    </div>",
                "    <div class=\"kpi-grid-6\">",
                "      <div class=\"kpi-card\"><div class=\"kpi-label\">Optimal Budget S*</div><div class=\"kpi-val\" style=\"color:#c084fc;\">__OPT_UPDATES__ upd</div><div class=\"kpi-sub\">3-Fold CV Peak</div></div>",
                "      <div class=\"kpi-card\"><div class=\"kpi-label\">Best Mean Val Score</div><div class=\"kpi-val\" style=\"color:__S1_SCORE_COL__;\">__BEST_SCORE__</div><div class=\"kpi-sub\">Composite CV Peak</div></div>",
                "      <div class=\"kpi-card\"><div class=\"kpi-label\">Combined OOS Net PnL</div><div class=\"kpi-val\" style=\"color:__S1_PNL_COL__;\">__S1_NET_PNL__</div><div class=\"kpi-sub\">Across __S1_TRADES__ OOS tr</div></div>",
                "      <div class=\"kpi-card\"><div class=\"kpi-label\">OOS Sharpe / Sortino</div><div class=\"kpi-val\" style=\"color:__S1_SHARPE_COL__;\">__S1_SHARPE_SORTINO__</div><div class=\"kpi-sub\">Annualized Daily OOS</div></div>",
                "      <div class=\"kpi-card\"><div class=\"kpi-label\">OOS PF / Win Rate</div><div class=\"kpi-val\" style=\"color:#cbd5e1;\">__S1_PF_WR__</div><div class=\"kpi-sub\">Exp: __S1_EXP__/tr</div></div>",
                "      <div class=\"kpi-card\"><div class=\"kpi-label\">OOS Episode Results</div><div class=\"kpi-val\" style=\"color:#fb923c;\">__S1_GAMES__</div><div class=\"kpi-sub\">Max DD: __S1_MAX_DD__</div></div>",
                "    </div>",
                "    <div class=\"charts-grid\">",
                "      <div class=\"card\">",
                "        <div class=\"card-title\">3-Fold Walk-Forward Calibration Curve</div>",
                "        <div class=\"legend\"><span><i class=\"dot\" style=\"background:#60a5fa;\"></i>Fold 1</span><span><i class=\"dot\" style=\"background:#c084fc;\"></i>Fold 2</span><span><i class=\"dot\" style=\"background:#facc15;\"></i>Fold 3</span><span><i class=\"dot\" style=\"background:#4ade80;\"></i>Mean Composite</span><span><i class=\"dot\" style=\"background:#fb923c;\"></i>Optimal S*</span></div>",
                "        __STAGE1_SVG__",
                "      </div>",
                "      <div class=\"card\">",
                "        <div class=\"card-title\">Out-of-Sample Validation Equity Curves (Folds 1–3)</div>",
                "        <div class=\"legend\"><span><i class=\"dot\" style=\"background:#60a5fa;\"></i>Fold 1 Val</span><span><i class=\"dot\" style=\"background:#c084fc;\"></i>Fold 2 Val</span><span><i class=\"dot\" style=\"background:#facc15;\"></i>Fold 3 Val</span></div>",
                "        __VAL_FOLDS_SVG__",
                "      </div>",
                "    </div>",
                "  </div>",
                "",
                "  <!-- STAGE 2 -->",
                "  <div class=\"stage-section\">",
                "    <div class=\"stage-header\">",
                "      <div class=\"stage-title\"><span class=\"stage-badge\">Stage 2</span> Initial Full-Dataset Refit (35d In-Sample Evaluation)</div>",
                "      <div class=\"stage-src\">calibrated_refit_trades.tsv</div>",
                "    </div>",
                "    <div class=\"kpi-grid-6\">",
                "      <div class=\"kpi-card\"><div class=\"kpi-label\">Stage 2 Net PnL</div><div class=\"kpi-val\" style=\"color:__S2_PNL_COL__;\">__S2_NET_PNL__</div><div class=\"kpi-sub\">Across __S2_TRADES__ trades</div></div>",
                "      <div class=\"kpi-card\"><div class=\"kpi-label\">Episode Results (+$4k/-$1k)</div><div class=\"kpi-val\" style=\"color:__S2_GAME_COL__;\">__S2_GAMES__</div><div class=\"kpi-sub\">Pass Rate: __S2_PASS_RATE__</div></div>",
                "      <div class=\"kpi-card\"><div class=\"kpi-label\">Per-Game Trailing DD</div><div class=\"kpi-val\" style=\"color:#f87171;\">__S2_GAME_DD__</div><div class=\"kpi-sub\">Raw Cum DD: __S2_RAW_DD__</div></div>",
                "      <div class=\"kpi-card\"><div class=\"kpi-label\">In-Sample Sharpe / Sortino</div><div class=\"kpi-val\" style=\"color:__S2_SHARPE_COL__;\">__S2_SHARPE_SORTINO__</div><div class=\"kpi-sub\">Annualized Daily (99.99 cap)</div></div>",
                "      <div class=\"kpi-card\"><div class=\"kpi-label\">Profit Factor / Win Rate</div><div class=\"kpi-val\" style=\"color:#4ade80;\">__S2_PF_WR__</div><div class=\"kpi-sub\">Exp: __S2_EXP__/tr</div></div>",
                "      <div class=\"kpi-card\"><div class=\"kpi-label\">RTH vs. Globex PnL</div><div class=\"kpi-val\" style=\"color:#38bdf8;\">__S2_RTH_PNL__</div><div class=\"kpi-sub\">Globex: __S2_GLOBEX_PNL__</div></div>",
                "    </div>",
                "    <div class=\"charts-grid\" style=\"margin-bottom:12px;\">",
                "      <div class=\"card\">",
                "        <div class=\"card-title\">Cumulative Equity &amp; Active Game Trailing Drawdown (-$1k / +$4k)</div>",
                "        <div class=\"legend\"><span><i class=\"dot\" style=\"background:#4ade80;\"></i>Cumulative Multi-Game PnL ($)</span><span><i class=\"dot\" style=\"background:#f87171;\"></i>Active Game Trailing DD ($)</span></div>",
                "        __STAGE2_SVG__",
                "      </div>",
                "      <div class=\"card\">",
                "        <div class=\"card-title\">Per-Game Outcomes (+$4k Target) &amp; Peak Trailing Drawdown</div>",
                "        <div class=\"legend\"><span><i class=\"dot\" style=\"background:#4ade80;\"></i>Passed Game (+$4k)</span><span><i class=\"dot\" style=\"background:#f87171;\"></i>Breached Game (-$1k)</span><span><i class=\"dot\" style=\"background:#38bdf8;\"></i>Active Game</span><span><i class=\"dot\" style=\"background:#fb923c;\"></i>Peak Trailing DD</span></div>",
                "        __PER_GAME_SVG__",
                "      </div>",
                "      <div class=\"card\">",
                "        <div class=\"card-title\">Daily Net PnL Distribution (__S2_WIN_DAYS__/__S2_TOT_DAYS__ Winning Days)</div>",
                "        <div class=\"legend\"><span><i class=\"dot\" style=\"background:#4ade80;\"></i>Winning Days</span><span><i class=\"dot\" style=\"background:#f87171;\"></i>Losing Days</span><span>Best: __S2_BEST_DAY__ &nbsp;|&nbsp; Worst: __S2_WORST_DAY__</span></div>",
                "        __DAILY_PNL_SVG__",
                "      </div>",
                "      <div class=\"card\">",
                "        <div class=\"card-title\">Long vs. Short Cumulative PnL Divergence</div>",
                "        <div class=\"legend\"><span><i class=\"dot\" style=\"background:#38bdf8;\"></i>Long (__LONG_LEGEND__)</span><span><i class=\"dot\" style=\"background:#f472b6;\"></i>Short (__SHORT_LEGEND__)</span></div>",
                "        __LONG_SHORT_SVG__",
                "      </div>",
                "    </div>",
                "    <div class=\"card\">",
                "      <div class=\"card-title\">Win vs. Loss Asymmetry &amp; Session Breakdown (Stage 2)</div>",
                "      <div class=\"legend\"><span><i class=\"dot\" style=\"background:#4ade80;\"></i>Winning Trades</span><span><i class=\"dot\" style=\"background:#f87171;\"></i>Losing Trades</span><span>Payoff Ratio: __S2_PAYOFF__x</span></div>",
                "      __WIN_LOSS_SVG__",
                "      <div class=\"stat-pills\">",
                "        <div class=\"pill\"><div class=\"pill-k\">RTH (09:30-16:00 ET)</div><div class=\"pill-v\">__S2_RTH_SUM__</div></div>",
                "        <div class=\"pill\"><div class=\"pill-k\">Globex Overnight</div><div class=\"pill-v\">__S2_GLOBEX_SUM__</div></div>",
                "        <div class=\"pill\"><div class=\"pill-k\">Avg Win / Avg Loss</div><div class=\"pill-v\">__S2_AVG_WL__</div></div>",
                "        <div class=\"pill\"><div class=\"pill-k\">Max Win / Loss Streak</div><div class=\"pill-v\">__S2_STREAKS__</div></div>",
                "      </div>",
                "    </div>",
                "  </div>",
                "",
                "  <!-- STAGE 3 -->",
                "  <div class=\"stage-section\">",
                "    <div class=\"stage-header\">",
                "      <div class=\"stage-title\"><span class=\"stage-badge\">Stage 3</span> Rolling Walk-Forward Refit &amp; Shadow A/B Promotion Gate</div>",
                "      <div class=\"stage-src\">shadow_incumbent_trades.tsv + shadow_candidate_trades.tsv + daily_refit_289.log</div>",
                "    </div>",
                "    <div class=\"kpi-grid-6\">",
                "      <div class=\"kpi-card\"><div class=\"kpi-label\">Incumbent Holdout PnL</div><div class=\"kpi-val\" style=\"color:__INC_PNL_COL__;\">__INC_PNL__</div><div class=\"kpi-sub\">__INC_TRADES__ tr | PF __INC_PF__</div></div>",
                "      <div class=\"kpi-card\"><div class=\"kpi-label\">Candidate Holdout PnL</div><div class=\"kpi-val\" style=\"color:__CAND_PNL_COL__;\">__CAND_PNL__</div><div class=\"kpi-sub\">__CAND_TRADES__ tr | PF __CAND_PF__</div></div>",
                "      <div class=\"kpi-card\"><div class=\"kpi-label\">Candidate Sharpe / Sortino</div><div class=\"kpi-val\" style=\"color:#38bdf8;\">__CAND_SHARPE_SORTINO__</div><div class=\"kpi-sub\">Incumbent: __INC_SHARPE_SORTINO__</div></div>",
                "      <div class=\"kpi-card\"><div class=\"kpi-label\">Holdout Games (Cand / Inc)</div><div class=\"kpi-val\" style=\"color:#cbd5e1;\">__CAND_GAMES__ / __INC_GAMES__</div><div class=\"kpi-sub\">Cand Max DD: __CAND_DD__</div></div>",
                "      <div class=\"kpi-card\"><div class=\"kpi-label\">Rolling Refit Train PnL</div><div class=\"kpi-val\" style=\"color:#cbd5e1;\">__WKND_PNL__</div><div class=\"kpi-sub\">__WKND_TRADES__ tr | PF __WKND_PF__</div></div>",
                "      <div class=\"kpi-card\"><div class=\"kpi-label\">Latest Gate Decision</div><div class=\"kpi-val\" style=\"color:__GATE_COL__;\">__GATE_STATUS__</div><div class=\"kpi-sub\">Auto-Promote Evaluation</div></div>",
                "    </div>",
                "    <div class=\"card\">",
                "      <div class=\"card-title\">Shadow Holdout Equity Comparison: Champion (Incumbent) vs. Challenger (Candidate)</div>",
                "      <div class=\"legend\"><span><i class=\"dot\" style=\"background:#94a3b8;\"></i>Incumbent (__INC_LEGEND__)</span><span><i class=\"dot\" style=\"background:#34d399;\"></i>Candidate (__CAND_LEGEND__)</span></div>",
                "      __SHADOW_SVG__",
                "      <div class=\"log-box\">__DECISION_HTML__</div>",
                "    </div>",
                "  </div>",
                "",
                "  <!-- STAGE 4 -->",
                "  <div class=\"stage-section\">",
                "    <div class=\"stage-header\">",
                "      <div class=\"stage-title\"><span class=\"stage-badge\">Stage 4</span> Live Walk-Forward Streaming &amp; Cumulative Learning Curve (NQ=F)</div>",
                "      <div class=\"stage-src\">live_trades.tsv (active) + logs/live_history/live_trades_*.tsv (__LIVE_SESSIONS__ session(s))</div>",
                "    </div>",
                "    <div class=\"sub-label\">Current Active Session (live_trades.tsv)</div>",
                "    <div class=\"kpi-grid-6\">",
                "      <div class=\"kpi-card\"><div class=\"kpi-label\">Current Session PnL</div><div class=\"kpi-val\" style=\"color:__LIVE_CUR_PNL_COL__;\">__LIVE_CUR_PNL__</div><div class=\"kpi-sub\">Active container session</div></div>",
                "      <div class=\"kpi-card\"><div class=\"kpi-label\">Current Live Trades</div><div class=\"kpi-val\" style=\"color:#38bdf8;\">__LIVE_CUR_TRADES__ tr</div><div class=\"kpi-sub\">Exp: __LIVE_CUR_EXP__/tr</div></div>",
                "      <div class=\"kpi-card\"><div class=\"kpi-label\">Session Sharpe / Sortino</div><div class=\"kpi-val\" style=\"color:#cbd5e1;\">__LIVE_CUR_SHARPE_SORTINO__</div><div class=\"kpi-sub\">Annualized Daily</div></div>",
                "      <div class=\"kpi-card\"><div class=\"kpi-label\">Session PF / Win Rate</div><div class=\"kpi-val\" style=\"color:#cbd5e1;\">__LIVE_CUR_PF_WR__</div><div class=\"kpi-sub\">Payoff: __LIVE_CUR_PAYOFF__x</div></div>",
                "      <div class=\"kpi-card\"><div class=\"kpi-label\">Session Max Game DD</div><div class=\"kpi-val\" style=\"color:#f87171;\">__LIVE_CUR_DD__</div><div class=\"kpi-sub\">Episode -$1,000 limit</div></div>",
                "      <div class=\"kpi-card\"><div class=\"kpi-label\">Session Episode Results</div><div class=\"kpi-val\" style=\"color:#cbd5e1;\">__LIVE_CUR_GAMES__</div><div class=\"kpi-sub\">+$4k Target / -$1k DD</div></div>",
                "    </div>",
                "    <div class=\"sub-label\">Cumulative Live Walk-Forward History (All Archived + Active Sessions)</div>",
                "    <div class=\"kpi-grid-6\">",
                "      <div class=\"kpi-card\"><div class=\"kpi-label\">All-Time Live Net PnL</div><div class=\"kpi-val\" style=\"color:__LIVE_CUM_PNL_COL__;\">__LIVE_CUM_PNL__</div><div class=\"kpi-sub\">Across __LIVE_SESSIONS__ session(s)</div></div>",
                "      <div class=\"kpi-card\"><div class=\"kpi-label\">All-Time Live Trades</div><div class=\"kpi-val\" style=\"color:#38bdf8;\">__LIVE_CUM_TRADES__ tr</div><div class=\"kpi-sub\">Exp: __LIVE_CUM_EXP__/tr</div></div>",
                "      <div class=\"kpi-card\"><div class=\"kpi-label\">All-Time Sharpe / Sortino</div><div class=\"kpi-val\" style=\"color:#cbd5e1;\">__LIVE_CUM_SHARPE_SORTINO__</div><div class=\"kpi-sub\">Annualized Daily</div></div>",
                "      <div class=\"kpi-card\"><div class=\"kpi-label\">All-Time PF / Win Rate</div><div class=\"kpi-val\" style=\"color:#cbd5e1;\">__LIVE_CUM_PF_WR__</div><div class=\"kpi-sub\">Payoff: __LIVE_CUM_PAYOFF__x</div></div>",
                "      <div class=\"kpi-card\"><div class=\"kpi-label\">All-Time Max Game DD</div><div class=\"kpi-val\" style=\"color:#f87171;\">__LIVE_CUM_DD__</div><div class=\"kpi-sub\">Worst per-game drawdown</div></div>",
                "      <div class=\"kpi-card\"><div class=\"kpi-label\">All-Time Episode Results</div><div class=\"kpi-val\" style=\"color:#cbd5e1;\">__LIVE_CUM_GAMES__</div><div class=\"kpi-sub\">Pass Rate: __LIVE_CUM_PASS__</div></div>",
                "    </div>",
                "    <div class=\"charts-grid\">",
                "      <div class=\"card\">",
                "        <div class=\"card-title\">Cumulative Live Walk-Forward Profit / Learning Curve</div>",
                "        <div class=\"legend\"><span><i class=\"dot\" style=\"background:#38bdf8;\"></i>Cumulative Live Equity ($)</span><span><i class=\"dot\" style=\"background:#4ade80;\"></i>Profitable Session End</span><span><i class=\"dot\" style=\"background:#f87171;\"></i>Losing Session End</span></div>",
                "        __LIVE_LEARNING_SVG__",
                "      </div>",
                "      <div class=\"card\">",
                "        <div class=\"card-title\">Walk-Forward Session Progression Breakdown</div>",
                "        __LIVE_SESSION_TABLE__",
                "      </div>",
                "    </div>",
                "  </div>",
                "",
                "  <!-- CROSS-STAGE SUMMARY & WEIGHT DIAGNOSTICS -->",
                "  <div class=\"card\" style=\"margin-bottom:12px;\">",
                "    <div class=\"card-title\">Cross-Stage Trading Performance Summary</div>",
                "    <table>",
                "      <thead><tr><th>Pipeline Stage</th><th>Trades</th><th>Net PnL</th><th>PF</th><th>Win %</th><th>Max Game DD</th><th>Episode Results</th></tr></thead>",
                "      <tbody>__STAGE_ROWS__</tbody>",
                "    </table>",
                "  </div>",
                "",
                "  <div class=\"card\">",
                "    <div class=\"card-title\">289-Feature Checkpoint Matrix Health Diagnostics (OfflineWeightInspector)</div>",
                "    <table>",
                "      <thead><tr><th>Checkpoint File</th><th>Adam Step (t)</th><th>stateDim</th><th>sharedFc1 StdDev</th><th>Dead ReLUs</th><th>Zero-Out Inputs</th><th>Noisy Mean |&sigma;| &amp; Status</th></tr></thead>",
                "      <tbody>__WEIGHT_ROWS__</tbody>",
                "    </table>",
                "  </div>",
                "</body>",
                "</html>"
        );

        return htmlTemplate
                .replace("__LOGS_DIR__", TrainingAnalyticsUtil.escapeHtml(logsDir.toString()))
                .replace("__DATA_DIR__", TrainingAnalyticsUtil.escapeHtml(dataDir.toString()))
                // Stage 1
                .replace("__OPT_UPDATES__", String.format(Locale.US, "%,d", calib.optimalUpdates()))
                .replace("__S1_SCORE_COL__", calib.bestMeanScore() >= 0 ? "#4ade80" : "#fb923c")
                .replace("__BEST_SCORE__", String.format(Locale.US, "%+.2f", calib.bestMeanScore()))
                .replace("__S1_PNL_COL__", s1Det.netPnL() >= 0 ? "#4ade80" : "#f87171")
                .replace("__S1_NET_PNL__", String.format(Locale.US, "$%+.2f", s1Det.netPnL()))
                .replace("__S1_TRADES__", String.format(Locale.US, "%,d", s1Det.totalTrades()))
                .replace("__S1_SHARPE_COL__", s1Det.dailySharpe() >= 1.0 ? "#4ade80" : (s1Det.dailySharpe() >= 0 ? "#facc15" : "#f87171"))
                .replace("__S1_SHARPE_SORTINO__", String.format(Locale.US, "%.2f / %.2f", s1Det.dailySharpe(), s1Det.dailySortino()))
                .replace("__S1_PF_WR__", String.format(Locale.US, "%.2f (%.1f%%)", s1Det.profitFactor(), s1Det.winRate()))
                .replace("__S1_EXP__", String.format(Locale.US, "$%+.2f", s1Det.expectancy()))
                .replace("__S1_GAMES__", String.format(Locale.US, "%dW / %dL", s1Det.gamesWon(), s1Det.gamesLost()))
                .replace("__S1_MAX_DD__", String.format(Locale.US, "$%.2f", s1Det.maxPerGameDrawdown()))
                .replace("__STAGE1_SVG__", calib.stage1Svg())
                .replace("__VAL_FOLDS_SVG__", valFoldsSvg)
                // Stage 2
                .replace("__S2_PNL_COL__", refitStats.netPnL() >= 0 ? "#4ade80" : "#f87171")
                .replace("__S2_NET_PNL__", String.format(Locale.US, "$%+.2f", refitStats.netPnL()))
                .replace("__S2_TRADES__", String.format(Locale.US, "%,d", refitStats.totalTrades()))
                .replace("__S2_GAME_COL__", refitStats.gamesWon() >= refitStats.gamesLost() ? "#4ade80" : "#fb923c")
                .replace("__S2_GAMES__", String.format(Locale.US, "%dW / %dL", refitStats.gamesWon(), refitStats.gamesLost()))
                .replace("__S2_PASS_RATE__", String.format(Locale.US, "%.1f%%", refitStats.gamePassRate()))
                .replace("__S2_GAME_DD__", String.format(Locale.US, "$%.2f", refitStats.maxPerGameDrawdown()))
                .replace("__S2_RAW_DD__", String.format(Locale.US, "$%.2f", refitStats.rawCumulativeDrawdown()))
                .replace("__S2_SHARPE_COL__", s2Det.dailySharpe() >= 1.0 ? "#4ade80" : (s2Det.dailySharpe() >= 0 ? "#facc15" : "#f87171"))
                .replace("__S2_SHARPE_SORTINO__", String.format(Locale.US, "%.2f / %.2f", s2Det.dailySharpe(), s2Det.dailySortino()))
                .replace("__S2_PF_WR__", String.format(Locale.US, "%.2f (%.1f%%)", refitStats.profitFactor(), refitStats.winRate()))
                .replace("__S2_EXP__", String.format(Locale.US, "$%+.2f", s2Det.expectancy()))
                .replace("__S2_RTH_PNL__", String.format(Locale.US, "RTH $%+.0f", s2Det.rthNetPnL()))
                .replace("__S2_GLOBEX_PNL__", String.format(Locale.US, "$%+.0f", s2Det.globexNetPnL()))
                .replace("__STAGE2_SVG__", stage2Svg)
                .replace("__PER_GAME_SVG__", s2Det.perGameSvg())
                .replace("__S2_WIN_DAYS__", String.valueOf(s2Det.winningDays()))
                .replace("__S2_TOT_DAYS__", String.valueOf(s2Det.totalDays()))
                .replace("__S2_BEST_DAY__", String.format(Locale.US, "$%+.0f", s2Det.bestDayPnL()))
                .replace("__S2_WORST_DAY__", String.format(Locale.US, "$%+.0f", s2Det.worstDayPnL()))
                .replace("__DAILY_PNL_SVG__", s2Det.dailyPnLSvg())
                .replace("__LONG_LEGEND__", String.format(Locale.US, "%d tr | %.1f%% WR | $%+.2f", refitStats.longTrades(), refitStats.longWinRate(), refitStats.longNetPnL()))
                .replace("__SHORT_LEGEND__", String.format(Locale.US, "%d tr | %.1f%% WR | $%+.2f", refitStats.shortTrades(), refitStats.shortWinRate(), refitStats.shortNetPnL()))
                .replace("__LONG_SHORT_SVG__", longShortSvg)
                .replace("__S2_PAYOFF__", String.format(Locale.US, "%.2f", s2Det.payoffRatio()))
                .replace("__WIN_LOSS_SVG__", s2Det.winLossSvg())
                .replace("__S2_RTH_SUM__", String.format(Locale.US, "$%+.0f (%d tr | %.0f%%)", s2Det.rthNetPnL(), s2Det.rthTrades(), s2Det.rthWinRate()))
                .replace("__S2_GLOBEX_SUM__", String.format(Locale.US, "$%+.0f (%d tr | %.0f%%)", s2Det.globexNetPnL(), s2Det.globexTrades(), s2Det.globexWinRate()))
                .replace("__S2_AVG_WL__", String.format(Locale.US, "$%.0f / -$%.0f", s2Det.avgWin(), s2Det.avgLoss()))
                .replace("__S2_STREAKS__", String.format(Locale.US, "%dW / %dL", s2Det.maxConsecWins(), s2Det.maxConsecLosses()))
                // Stage 3
                .replace("__INC_PNL_COL__", shadowInc.netPnL() >= 0 ? "#4ade80" : "#f87171")
                .replace("__INC_PNL__", String.format(Locale.US, "$%+.2f", shadowInc.netPnL()))
                .replace("__INC_TRADES__", String.valueOf(shadowInc.totalTrades()))
                .replace("__INC_PF__", String.format(Locale.US, "%.2f", shadowInc.profitFactor()))
                .replace("__CAND_PNL_COL__", shadowCand.netPnL() >= 0 ? "#4ade80" : "#f87171")
                .replace("__CAND_PNL__", String.format(Locale.US, "$%+.2f", shadowCand.netPnL()))
                .replace("__CAND_TRADES__", String.valueOf(shadowCand.totalTrades()))
                .replace("__CAND_PF__", String.format(Locale.US, "%.2f", shadowCand.profitFactor()))
                .replace("__CAND_SHARPE_SORTINO__", String.format(Locale.US, "%.2f / %.2f", candDet.dailySharpe(), candDet.dailySortino()))
                .replace("__INC_SHARPE_SORTINO__", String.format(Locale.US, "%.2f / %.2f", incDet.dailySharpe(), incDet.dailySortino()))
                .replace("__CAND_GAMES__", String.format(Locale.US, "%dW/%dL", shadowCand.gamesWon(), shadowCand.gamesLost()))
                .replace("__INC_GAMES__", String.format(Locale.US, "%dW/%dL", shadowInc.gamesWon(), shadowInc.gamesLost()))
                .replace("__CAND_DD__", String.format(Locale.US, "$%.2f", shadowCand.maxPerGameDrawdown()))
                .replace("__WKND_PNL__", String.format(Locale.US, "$%+.2f", weekendStats.netPnL()))
                .replace("__WKND_TRADES__", String.format(Locale.US, "%,d", weekendStats.totalTrades()))
                .replace("__WKND_PF__", String.format(Locale.US, "%.2f", weekendStats.profitFactor()))
                .replace("__GATE_COL__", gateColor)
                .replace("__GATE_STATUS__", gateStatus)
                .replace("__INC_LEGEND__", String.format(Locale.US, "$%+.2f | PF %.2f", shadowInc.netPnL(), shadowInc.profitFactor()))
                .replace("__CAND_LEGEND__", String.format(Locale.US, "$%+.2f | PF %.2f", shadowCand.netPnL(), shadowCand.profitFactor()))
                .replace("__SHADOW_SVG__", shadowSvg)
                .replace("__DECISION_HTML__", decisionHtml.toString())
                // Stage 4 (Current + Cumulative Live History)
                .replace("__LIVE_SESSIONS__", String.valueOf(liveHist.sessionCount()))
                .replace("__LIVE_CUR_PNL_COL__", liveCur.netPnL() >= 0 ? "#4ade80" : "#f87171")
                .replace("__LIVE_CUR_PNL__", String.format(Locale.US, "$%+.2f", liveCur.netPnL()))
                .replace("__LIVE_CUR_TRADES__", String.format(Locale.US, "%,d", liveCur.totalTrades()))
                .replace("__LIVE_CUR_EXP__", String.format(Locale.US, "$%+.2f", liveCurDet.expectancy()))
                .replace("__LIVE_CUR_SHARPE_SORTINO__", String.format(Locale.US, "%.2f / %.2f", liveCurDet.dailySharpe(), liveCurDet.dailySortino()))
                .replace("__LIVE_CUR_PF_WR__", String.format(Locale.US, "%.2f (%.1f%%)", liveCur.profitFactor(), liveCur.winRate()))
                .replace("__LIVE_CUR_PAYOFF__", String.format(Locale.US, "%.2f", liveCurDet.payoffRatio()))
                .replace("__LIVE_CUR_DD__", String.format(Locale.US, "$%.2f", liveCur.maxPerGameDrawdown()))
                .replace("__LIVE_CUR_GAMES__", String.format(Locale.US, "%dW / %dL", liveCur.gamesWon(), liveCur.gamesLost()))
                .replace("__LIVE_CUM_PNL_COL__", liveCumDet.netPnL() >= 0 ? "#4ade80" : "#f87171")
                .replace("__LIVE_CUM_PNL__", String.format(Locale.US, "$%+.2f", liveCumDet.netPnL()))
                .replace("__LIVE_CUM_TRADES__", String.format(Locale.US, "%,d", liveCumDet.totalTrades()))
                .replace("__LIVE_CUM_EXP__", String.format(Locale.US, "$%+.2f", liveCumDet.expectancy()))
                .replace("__LIVE_CUM_SHARPE_SORTINO__", String.format(Locale.US, "%.2f / %.2f", liveCumDet.dailySharpe(), liveCumDet.dailySortino()))
                .replace("__LIVE_CUM_PF_WR__", String.format(Locale.US, "%.2f (%.1f%%)", liveCumDet.profitFactor(), liveCumDet.winRate()))
                .replace("__LIVE_CUM_PAYOFF__", String.format(Locale.US, "%.2f", liveCumDet.payoffRatio()))
                .replace("__LIVE_CUM_DD__", String.format(Locale.US, "$%.2f", liveCumDet.maxPerGameDrawdown()))
                .replace("__LIVE_CUM_GAMES__", String.format(Locale.US, "%dW / %dL", liveCumDet.gamesWon(), liveCumDet.gamesLost()))
                .replace("__LIVE_CUM_PASS__", String.format(Locale.US, "%.1f%%", liveCumDet.gamePassRate()))
                .replace("__LIVE_LEARNING_SVG__", liveHist.learningCurveSvg())
                .replace("__LIVE_SESSION_TABLE__", sessionBreakdownHtml.toString())
                // Tables
                .replace("__STAGE_ROWS__", stageRows.toString())
                .replace("__WEIGHT_ROWS__", weightRows.toString());
    }
}
