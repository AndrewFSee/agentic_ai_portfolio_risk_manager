"""
Performance Tracker & Degradation Alerts for Paper Trading.

After each paper trading session, analyses cumulative performance vs.
benchmarks and checks for early-warning signals of model degradation:

Alerts:
  1. UNDERPERFORM  – Model trails SPY buy-and-hold by > threshold over
                     trailing N sessions.
  2. CONFIDENCE_DECLINE – Confidence score falling for 3+ consecutive
                          sessions.
  3. REGIME_INSTABILITY – More than K regime flips in N sessions.
  4. DRAWDOWN      – Model portfolio peak-to-trough exceeds threshold.
  5. BENCHMARK_LAG – Model beaten by *all* benchmarks over trailing N
                     sessions (consensus underperformance).

Output is a plain-text report written to data/paper_trading/tracker_report.txt
and also logged via loguru so the scheduled runner picks it up.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger


# ---------------------------------------------------------------------------
# Alert definitions
# ---------------------------------------------------------------------------

@dataclass
class Alert:
    """A single degradation alert."""
    severity: str          # INFO, WARNING, CRITICAL
    category: str          # UNDERPERFORM, DRAWDOWN, etc.
    message: str
    session_date: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "category": self.category,
            "message": self.message,
            "session_date": self.session_date,
            "details": self.details,
        }

    def __str__(self) -> str:
        return f"[{self.severity}] {self.category}: {self.message}"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class TrackerConfig:
    """Configurable thresholds for alerts."""
    # UNDERPERFORM: model trails SPY by this fraction over trailing window
    spy_underperform_threshold: float = 0.03   # 3%
    spy_underperform_window: int = 8           # trailing sessions (≈4 weeks)

    # CONFIDENCE_DECLINE: consecutive sessions with decreasing confidence
    confidence_decline_streak: int = 3

    # REGIME_INSTABILITY: max flips in a window
    regime_flip_max: int = 3
    regime_flip_window: int = 8                # trailing sessions

    # DRAWDOWN: max acceptable peak-to-trough
    max_drawdown_threshold: float = 0.10       # 10%

    # BENCHMARK_LAG: model beaten by all benchmarks over trailing window
    benchmark_lag_window: int = 6              # trailing sessions


# ---------------------------------------------------------------------------
# Tracker
# ---------------------------------------------------------------------------

class PerformanceTracker:
    """
    Analyses paper-trading session history and produces a performance
    report with degradation alerts.
    """

    def __init__(
        self,
        state_dir: Path = Path("data/paper_trading"),
        config: TrackerConfig | None = None,
    ):
        self.state_dir = state_dir
        self.config = config or TrackerConfig()
        self.sessions: list[dict] = []
        self.alerts: list[Alert] = []

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def load_sessions(self) -> None:
        """Load session history from JSON."""
        sessions_path = self.state_dir / "sessions.json"
        if not sessions_path.exists():
            logger.warning("No sessions.json found – nothing to track")
            return

        with open(sessions_path) as f:
            self.sessions = json.load(f)

        # Sort by date ascending
        self.sessions.sort(key=lambda s: s["date"])
        logger.debug(f"Tracker loaded {len(self.sessions)} sessions")

    # ------------------------------------------------------------------
    # Extracted series helpers
    # ------------------------------------------------------------------

    def _model_values(self) -> list[float]:
        return [s["model_value"] for s in self.sessions if s["model_value"] > 0]

    def _spy_values(self) -> list[float]:
        return [
            s["benchmark_values"].get("spy", 0)
            for s in self.sessions
            if s["benchmark_values"].get("spy", 0) > 0
        ]

    def _benchmark_values(self) -> dict[str, list[float]]:
        """Return {name: [values]} for each benchmark with data."""
        names: set[str] = set()
        for s in self.sessions:
            names.update(s.get("benchmark_values", {}).keys())

        out: dict[str, list[float]] = {}
        for name in sorted(names):
            vals = [
                s["benchmark_values"].get(name, 0)
                for s in self.sessions
                if s["benchmark_values"].get(name, 0) > 0
            ]
            if vals:
                out[name] = vals
        return out

    def _confidence_series(self) -> list[float | None]:
        """Extract confidence score from model_decision reasoning."""
        result: list[float | None] = []
        for s in self.sessions:
            conf = None
            md = s.get("model_decision")
            if md:
                # Primary: use the confidence field directly
                conf = md.get("confidence")
            result.append(conf)
        return result

    def _regime_series(self) -> list[str | None]:
        """Extract regime label from model_decision reasoning string."""
        result: list[str | None] = []
        for s in self.sessions:
            regime = None
            md = s.get("model_decision")
            if md:
                reasoning = md.get("reasoning", "")
                m = re.search(r"regime=(\w+)", reasoning)
                if m:
                    regime = m.group(1)
            result.append(regime)
        return result

    # ------------------------------------------------------------------
    # Alert checks
    # ------------------------------------------------------------------

    def _check_spy_underperformance(self) -> None:
        """Alert if model trails SPY over trailing window."""
        model = self._model_values()
        spy = self._spy_values()
        w = self.config.spy_underperform_window

        if len(model) < w or len(spy) < w:
            return

        model_ret = (model[-1] / model[-w]) - 1
        spy_ret = (spy[-1] / spy[-w]) - 1
        gap = spy_ret - model_ret

        if gap > self.config.spy_underperform_threshold:
            self.alerts.append(Alert(
                severity="WARNING",
                category="UNDERPERFORM",
                message=(
                    f"Model trails SPY by {gap:.1%} over last "
                    f"{w} sessions (model {model_ret:+.2%}, SPY {spy_ret:+.2%})"
                ),
                session_date=self.sessions[-1]["date"],
                details={"model_return": model_ret, "spy_return": spy_ret, "gap": gap},
            ))

    def _check_confidence_decline(self) -> None:
        """Alert if confidence score falls for N consecutive sessions."""
        confs = self._confidence_series()
        # Filter out None values but keep index
        valid = [(i, c) for i, c in enumerate(confs) if c is not None]

        streak = self.config.confidence_decline_streak
        if len(valid) < streak + 1:
            return

        # Check last N transitions
        recent = valid[-(streak + 1):]
        declining = all(
            recent[i + 1][1] < recent[i][1]
            for i in range(len(recent) - 1)
        )

        if declining:
            vals = [c for _, c in recent]
            self.alerts.append(Alert(
                severity="WARNING",
                category="CONFIDENCE_DECLINE",
                message=(
                    f"Confidence declining for {streak} consecutive sessions: "
                    f"{' -> '.join(f'{v:.1%}' for v in vals)}"
                ),
                session_date=self.sessions[-1]["date"],
                details={"confidence_series": vals},
            ))

    def _check_regime_instability(self) -> None:
        """Alert if regime flips too often in trailing window."""
        regimes = self._regime_series()
        w = self.config.regime_flip_window

        if len(regimes) < w:
            return

        recent = regimes[-w:]
        flips = 0
        for i in range(1, len(recent)):
            if recent[i] and recent[i - 1] and recent[i] != recent[i - 1]:
                flips += 1

        if flips > self.config.regime_flip_max:
            self.alerts.append(Alert(
                severity="WARNING",
                category="REGIME_INSTABILITY",
                message=(
                    f"{flips} regime flips in last {w} sessions "
                    f"(threshold: {self.config.regime_flip_max}). "
                    f"Regimes: {' -> '.join(r or '?' for r in recent)}"
                ),
                session_date=self.sessions[-1]["date"],
                details={"flips": flips, "regimes": recent},
            ))

    def _check_drawdown(self) -> None:
        """Alert if model portfolio drawdown exceeds threshold."""
        model = self._model_values()
        if len(model) < 2:
            return

        peak = model[0]
        max_dd = 0.0
        for v in model:
            if v > peak:
                peak = v
            dd = (peak - v) / peak
            if dd > max_dd:
                max_dd = dd

        if max_dd > self.config.max_drawdown_threshold:
            self.alerts.append(Alert(
                severity="CRITICAL",
                category="DRAWDOWN",
                message=(
                    f"Model drawdown {max_dd:.1%} exceeds "
                    f"{self.config.max_drawdown_threshold:.0%} threshold"
                ),
                session_date=self.sessions[-1]["date"],
                details={"max_drawdown": max_dd, "peak": peak, "current": model[-1]},
            ))

    def _check_benchmark_lag(self) -> None:
        """Alert if model is beaten by ALL benchmarks over trailing window."""
        model = self._model_values()
        benchmarks = self._benchmark_values()
        w = self.config.benchmark_lag_window

        if len(model) < w or not benchmarks:
            return

        model_ret = (model[-1] / model[-w]) - 1

        all_beat = True
        comparisons: dict[str, float] = {}
        for name, vals in benchmarks.items():
            if len(vals) < w:
                continue
            bm_ret = (vals[-1] / vals[-w]) - 1
            comparisons[name] = bm_ret
            if model_ret >= bm_ret:
                all_beat = False

        if all_beat and comparisons:
            self.alerts.append(Alert(
                severity="CRITICAL",
                category="BENCHMARK_LAG",
                message=(
                    f"Model ({model_ret:+.2%}) beaten by ALL "
                    f"{len(comparisons)} benchmarks over last {w} sessions"
                ),
                session_date=self.sessions[-1]["date"],
                details={"model_return": model_ret, "benchmark_returns": comparisons},
            ))

    # ------------------------------------------------------------------
    # Run all checks
    # ------------------------------------------------------------------

    def run_checks(self) -> list[Alert]:
        """Run all degradation checks and return alerts."""
        self.alerts = []

        if len(self.sessions) < 2:
            logger.info("Tracker: <2 sessions, skipping checks")
            return self.alerts

        self._check_spy_underperformance()
        self._check_confidence_decline()
        self._check_regime_instability()
        self._check_drawdown()
        self._check_benchmark_lag()

        return self.alerts

    # ------------------------------------------------------------------
    # Report generation
    # ------------------------------------------------------------------

    def generate_report(self) -> str:
        """Generate a full performance + alert report as text."""
        lines: list[str] = []
        lines.append("=" * 62)
        lines.append("  PAPER TRADING PERFORMANCE REPORT")
        lines.append(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        lines.append(f"  Sessions:  {len(self.sessions)}")
        lines.append("=" * 62)

        if not self.sessions:
            lines.append("\nNo sessions recorded yet.\n")
            return "\n".join(lines)

        # --- Current snapshot ---
        latest = self.sessions[-1]
        lines.append("")
        lines.append("CURRENT VALUES")
        lines.append("-" * 50)
        lines.append(f"  {'Model (V2)':<18} ${latest['model_value']:>12,.2f}")
        if latest.get("llm_value", 0) > 0:
            lines.append(f"  {'LLM-Enhanced':<18} ${latest['llm_value']:>12,.2f}")
        for name, val in sorted(latest.get("benchmark_values", {}).items()):
            lines.append(f"  {name:<18} ${val:>12,.2f}")

        # --- Cumulative returns ---
        model_vals = self._model_values()
        if len(model_vals) >= 1:
            model_total_ret = (model_vals[-1] / model_vals[0]) - 1
            lines.append("")
            lines.append("CUMULATIVE RETURNS (since inception)")
            lines.append("-" * 50)
            lines.append(f"  {'Model (V2)':<18} {model_total_ret:>+8.2%}")

            for name, vals in sorted(self._benchmark_values().items()):
                if vals:
                    bm_ret = (vals[-1] / vals[0]) - 1
                    diff = model_total_ret - bm_ret
                    marker = "  " if diff >= 0 else " *"
                    lines.append(
                        f"  {name:<18} {bm_ret:>+8.2%}   "
                        f"(model {'+'if diff>=0 else ''}{diff:.2%}){marker}"
                    )

        # --- Rolling metrics (trailing 4 sessions) ---
        window = min(4, len(model_vals))
        if window >= 2:
            lines.append("")
            lines.append(f"TRAILING {window}-SESSION RETURNS")
            lines.append("-" * 50)
            model_trail = (model_vals[-1] / model_vals[-window]) - 1
            lines.append(f"  {'Model (V2)':<18} {model_trail:>+8.2%}")
            for name, vals in sorted(self._benchmark_values().items()):
                if len(vals) >= window:
                    bm_trail = (vals[-1] / vals[-window]) - 1
                    lines.append(f"  {name:<18} {bm_trail:>+8.2%}")

        # --- Regime & confidence history ---
        regimes = self._regime_series()
        confs = self._confidence_series()
        if any(r is not None for r in regimes):
            lines.append("")
            lines.append("REGIME HISTORY")
            lines.append("-" * 50)
            # Slice last 10 of each, keeping alignment
            display_sessions = self.sessions[-10:]
            display_regimes = regimes[-10:]
            display_confs = confs[-10:]
            for s, r, c in zip(display_sessions, display_regimes, display_confs):
                r_str = r or "?"
                c_str = f"{c:.1%}" if c is not None else "?"
                lines.append(f"  {s['date']}  regime={r_str:<12} conf={c_str}")

        # --- Max drawdown ---
        if len(model_vals) >= 2:
            peak = model_vals[0]
            max_dd = 0.0
            for v in model_vals:
                if v > peak:
                    peak = v
                dd = (peak - v) / peak
                if dd > max_dd:
                    max_dd = dd
            lines.append("")
            lines.append(f"MAX DRAWDOWN:  {max_dd:.2%}")

        # --- Alerts ---
        lines.append("")
        lines.append("=" * 62)
        lines.append("  ALERTS")
        lines.append("=" * 62)

        if not self.alerts:
            lines.append("  No alerts. All checks passed.")
        else:
            for alert in self.alerts:
                icon = {"INFO": "[i]", "WARNING": "[!]", "CRITICAL": "[X]"}.get(
                    alert.severity, "[?]"
                )
                lines.append(f"  {icon} {alert.severity} | {alert.category}")
                lines.append(f"      {alert.message}")

        lines.append("")
        lines.append("=" * 62)
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_report(self, report: str) -> Path:
        """Save report to disk and return path."""
        out_path = self.state_dir / "tracker_report.txt"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            f.write(report)
        logger.debug(f"Tracker report saved to {out_path}")
        return out_path

    def save_alerts(self) -> Path:
        """Save alerts to JSON for programmatic consumption."""
        out_path = self.state_dir / "tracker_alerts.json"
        with open(out_path, "w") as f:
            json.dump([a.to_dict() for a in self.alerts], f, indent=2)
        return out_path

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(self) -> str:
        """Load data, run checks, generate report, save, and return report text."""
        self.load_sessions()
        self.run_checks()
        report = self.generate_report()
        self.save_report(report)
        self.save_alerts()

        # Log alerts at appropriate levels
        for alert in self.alerts:
            if alert.severity == "CRITICAL":
                logger.warning(f"TRACKER ALERT: {alert}")
            elif alert.severity == "WARNING":
                logger.warning(f"TRACKER ALERT: {alert}")
            else:
                logger.info(f"TRACKER: {alert}")

        return report
