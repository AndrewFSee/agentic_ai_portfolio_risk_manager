"""
Tearsheet generator for backtest results.

Creates HTML report with embedded charts and performance tables.
Optionally saves PNG bundle of key charts.
"""

from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger

from src.reporting.plots import (
    plot_equity_curve,
    plot_drawdown,
    plot_rolling_vol,
    plot_rolling_sharpe,
    plot_returns_histogram,
    plot_turnover,
    plot_exposures,
    plot_realized_vs_target_vol,
    plot_ensemble_weights,
    plot_constraint_frequency,
    prepare_exposure_data,
    prepare_turnover_data,
)


@dataclass
class TearsheetData:
    """
    Prepared data for tearsheet generation.
    
    Attributes:
        metrics: Performance metrics dict.
        benchmark_metrics: Dict of benchmark name to metrics.
        weights_df: Portfolio weights DataFrame.
        returns_series: Portfolio returns series.
        benchmark_returns: Dict of benchmark returns.
        turnover_series: Turnover per rebalance.
        gross_exposure: Gross exposure series.
        net_exposure: Net exposure series.
        ex_ante_vol: Ex-ante volatility series (optional).
        ensemble_weights: Ensemble model weights over time (optional).
        binding_constraints_freq: Dict of constraint to binding count.
        n_rebalances: Total number of rebalances.
        decision_trace_summary: Summary from decision trace (optional).
    """
    metrics: dict[str, float]
    benchmark_metrics: dict[str, dict[str, float]]
    weights_df: pd.DataFrame
    returns_series: pd.Series
    benchmark_returns: dict[str, pd.Series] = field(default_factory=dict)
    turnover_series: pd.Series = field(default_factory=pd.Series)
    gross_exposure: pd.Series = field(default_factory=pd.Series)
    net_exposure: pd.Series = field(default_factory=pd.Series)
    ex_ante_vol: pd.Series | None = None
    ensemble_weights: pd.DataFrame | None = None
    binding_constraints_freq: dict[str, int] = field(default_factory=dict)
    n_rebalances: int = 0
    decision_trace_summary: dict[str, Any] | None = None
    config_snapshot: dict[str, Any] = field(default_factory=dict)


class TearsheetGenerator:
    """
    Generates HTML tearsheet from backtest results.
    
    Creates a self-contained HTML file with:
    - Performance summary table
    - Strategy vs benchmark comparison
    - Embedded charts (base64 encoded)
    - Decision trace summary
    
    Attributes:
        output_dir: Directory to save outputs.
    """
    
    def __init__(self, output_dir: Path | str) -> None:
        """
        Initialize the generator.
        
        Args:
            output_dir: Directory to save tearsheet.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def generate(
        self,
        data: TearsheetData,
        save_pngs: bool = True,
        filename: str = "tearsheet.html",
    ) -> Path:
        """
        Generate HTML tearsheet.
        
        Args:
            data: Prepared tearsheet data.
            save_pngs: Whether to also save individual PNGs.
            filename: Output filename.
            
        Returns:
            Path to generated HTML file.
        """
        logger.info("Generating tearsheet...")
        
        # Generate all charts
        charts = self._generate_charts(data)
        
        # Save PNGs if requested
        if save_pngs:
            self._save_pngs(charts)
        
        # Convert charts to base64 for embedding
        chart_images = {name: self._fig_to_base64(fig) for name, fig in charts.items()}
        
        # Close all figures to free memory
        for fig in charts.values():
            plt.close(fig)
        
        # Generate HTML
        html = self._build_html(data, chart_images)
        
        # Save HTML
        html_path = self.output_dir / filename
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(html)
        
        logger.info(f"Tearsheet saved to {html_path}")
        return html_path
    
    def _generate_charts(self, data: TearsheetData) -> dict[str, plt.Figure]:
        """Generate all charts."""
        charts = {}
        
        # Equity curve
        charts["equity_curve"] = plot_equity_curve(
            data.returns_series,
            benchmark_returns=data.benchmark_returns,
            title="Equity Curve",
        )
        
        # Drawdown
        charts["drawdown"] = plot_drawdown(
            data.returns_series,
            title="Portfolio Drawdown",
        )
        
        # Rolling volatility
        target_vol = data.config_snapshot.get("constraints", {}).get("vol_target")
        charts["rolling_vol"] = plot_rolling_vol(
            data.returns_series,
            window=12,
            target_vol=target_vol,
            title="Rolling 12-Week Volatility",
        )
        
        # Rolling Sharpe
        charts["rolling_sharpe"] = plot_rolling_sharpe(
            data.returns_series,
            window=26,
            title="Rolling 26-Week Sharpe Ratio",
        )
        
        # Returns histogram
        charts["returns_hist"] = plot_returns_histogram(
            data.returns_series,
            title="Weekly Returns Distribution",
        )
        
        # Turnover
        if len(data.turnover_series) > 0:
            charts["turnover"] = plot_turnover(
                data.turnover_series,
                title="Portfolio Turnover",
            )
        
        # Exposures
        if len(data.gross_exposure) > 0 and len(data.net_exposure) > 0:
            charts["exposures"] = plot_exposures(
                data.gross_exposure,
                data.net_exposure,
                title="Gross and Net Exposure",
            )
        
        # Realized vs target vol
        realized_vol = data.returns_series.rolling(12).std() * np.sqrt(52)
        charts["realized_vs_target"] = plot_realized_vs_target_vol(
            realized_vol,
            ex_ante_vol=data.ex_ante_vol,
            target_vol=target_vol,
            title="Realized vs Target Volatility",
        )
        
        # Ensemble weights
        if data.ensemble_weights is not None and len(data.ensemble_weights) > 0:
            charts["ensemble_weights"] = plot_ensemble_weights(
                data.ensemble_weights,
                title="Ensemble Model Weights Over Time",
            )
        
        # Binding constraints
        if data.binding_constraints_freq:
            charts["constraint_freq"] = plot_constraint_frequency(
                data.binding_constraints_freq,
                data.n_rebalances,
                title="Binding Constraint Frequency",
            )
        
        return charts
    
    def _save_pngs(self, charts: dict[str, plt.Figure]) -> None:
        """Save charts as PNG files."""
        png_dir = self.output_dir / "charts"
        png_dir.mkdir(exist_ok=True)
        
        for name, fig in charts.items():
            path = png_dir / f"{name}.png"
            fig.savefig(path, dpi=100, bbox_inches="tight")
            logger.debug(f"Saved {path}")
    
    def _fig_to_base64(self, fig: plt.Figure) -> str:
        """Convert figure to base64 string."""
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("utf-8")
    
    def _build_html(
        self,
        data: TearsheetData,
        chart_images: dict[str, str],
    ) -> str:
        """Build complete HTML document."""
        # Performance table
        perf_table = self._build_performance_table(data)
        
        # Benchmark comparison table
        bench_table = self._build_benchmark_table(data)
        
        # Decision trace summary
        trace_section = self._build_trace_summary(data)
        
        # Chart sections
        chart_sections = self._build_chart_sections(chart_images)
        
        # Build HTML
        html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Backtest Tearsheet</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
            color: #333;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            padding: 30px;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #1a365d;
            border-bottom: 2px solid #4299e1;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #2c5282;
            margin-top: 30px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 15px 0;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #e2e8f0;
        }}
        th {{
            background-color: #edf2f7;
            font-weight: 600;
        }}
        tr:hover {{
            background-color: #f7fafc;
        }}
        .metric-positive {{
            color: #22543d;
        }}
        .metric-negative {{
            color: #c53030;
        }}
        .chart-container {{
            margin: 20px 0;
            text-align: center;
        }}
        .chart-container img {{
            max-width: 100%;
            height: auto;
            border: 1px solid #e2e8f0;
            border-radius: 4px;
        }}
        .chart-grid {{
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 20px;
        }}
        .trace-summary {{
            background-color: #edf2f7;
            padding: 15px;
            border-radius: 4px;
            margin: 15px 0;
        }}
        .trace-summary pre {{
            background: white;
            padding: 10px;
            border-radius: 4px;
            overflow-x: auto;
        }}
        .footer {{
            margin-top: 30px;
            padding-top: 15px;
            border-top: 1px solid #e2e8f0;
            text-align: center;
            color: #718096;
            font-size: 0.9em;
        }}
        @media (max-width: 768px) {{
            .chart-grid {{
                grid-template-columns: 1fr;
            }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>📊 Backtest Tearsheet</h1>
        <p>Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
        
        <h2>Performance Summary</h2>
        {perf_table}
        
        <h2>Strategy vs Benchmarks</h2>
        {bench_table}
        
        <h2>Charts</h2>
        {chart_sections}
        
        {trace_section}
        
        <div class="footer">
            <p>Portfolio Risk Manager - Backtest Report</p>
        </div>
    </div>
</body>
</html>
"""
        return html
    
    def _build_performance_table(self, data: TearsheetData) -> str:
        """Build performance metrics table."""
        metrics = data.metrics
        
        rows = []
        metric_configs = [
            ("sharpe_ratio", "Sharpe Ratio", ".2f", False),
            ("sortino_ratio", "Sortino Ratio", ".2f", False),
            ("annualized_return", "CAGR", ".1%", True),
            ("max_drawdown", "Max Drawdown", ".1%", True),
            ("volatility", "Volatility", ".1%", False),
            ("avg_turnover", "Avg Turnover", ".1%", False),
            ("avg_leverage", "Avg Leverage", ".2f", False),
        ]
        
        for key, label, fmt, is_pct in metric_configs:
            if key in metrics:
                value = metrics[key]
                formatted = f"{value:{fmt}}" if not is_pct else f"{value:{fmt}}"
                css_class = ""
                if key in ["sharpe_ratio", "sortino_ratio", "annualized_return"]:
                    css_class = "metric-positive" if value > 0 else "metric-negative"
                elif key == "max_drawdown":
                    css_class = "metric-negative" if value < -0.1 else ""
                
                rows.append(f'<tr><td>{label}</td><td class="{css_class}">{formatted}</td></tr>')
        
        return f"""
        <table>
            <thead><tr><th>Metric</th><th>Value</th></tr></thead>
            <tbody>{"".join(rows)}</tbody>
        </table>
        """
    
    def _build_benchmark_table(self, data: TearsheetData) -> str:
        """Build benchmark comparison table."""
        if not data.benchmark_metrics:
            return "<p>No benchmark comparison available.</p>"
        
        # Header row
        headers = ["Strategy", "Sharpe", "Sortino", "CAGR", "Max DD", "Vol"]
        header_row = "".join(f"<th>{h}</th>" for h in headers)
        
        # Strategy row
        m = data.metrics
        rows = [f"""
        <tr>
            <td><strong>Model Portfolio</strong></td>
            <td>{m.get('sharpe_ratio', 0):.2f}</td>
            <td>{m.get('sortino_ratio', 0):.2f}</td>
            <td>{m.get('annualized_return', 0):.1%}</td>
            <td>{m.get('max_drawdown', 0):.1%}</td>
            <td>{m.get('volatility', 0):.1%}</td>
        </tr>
        """]
        
        # Benchmark rows
        for name, bm in data.benchmark_metrics.items():
            rows.append(f"""
            <tr>
                <td>{name}</td>
                <td>{bm.get('sharpe_ratio', 0):.2f}</td>
                <td>{bm.get('sortino_ratio', 0):.2f}</td>
                <td>{bm.get('annualized_return', 0):.1%}</td>
                <td>{bm.get('max_drawdown', 0):.1%}</td>
                <td>{bm.get('volatility', 0):.1%}</td>
            </tr>
            """)
        
        return f"""
        <table>
            <thead><tr>{header_row}</tr></thead>
            <tbody>{"".join(rows)}</tbody>
        </table>
        """
    
    def _build_trace_summary(self, data: TearsheetData) -> str:
        """Build decision trace summary section."""
        if not data.decision_trace_summary:
            return ""
        
        summary = data.decision_trace_summary
        
        # Build binding constraints list
        binding_html = ""
        if "binding_constraints_frequency" in summary:
            freq = summary["binding_constraints_frequency"]
            if freq:
                items = sorted(freq.items(), key=lambda x: -x[1])
                binding_html = "<ul>" + "".join(
                    f"<li>{name}: {count} times ({count/data.n_rebalances*100:.1f}%)</li>"
                    for name, count in items
                ) + "</ul>"
            else:
                binding_html = "<p>No constraints were binding.</p>"
        
        # Solver status
        solver_html = ""
        if "solver_status_counts" in summary:
            statuses = summary["solver_status_counts"]
            solver_html = "<ul>" + "".join(
                f"<li>{status}: {count}</li>"
                for status, count in statuses.items()
            ) + "</ul>"
        
        return f"""
        <h2>Decision Trace Summary</h2>
        <div class="trace-summary">
            <p><strong>Rebalances:</strong> {summary.get('n_rebalances', data.n_rebalances)}</p>
            <p><strong>Date Range:</strong> {summary.get('date_range', {}).get('start', 'N/A')} to {summary.get('date_range', {}).get('end', 'N/A')}</p>
            
            <h4>Binding Constraints Frequency</h4>
            {binding_html}
            
            <h4>Solver Status</h4>
            {solver_html}
        </div>
        """
    
    def _build_chart_sections(self, chart_images: dict[str, str]) -> str:
        """Build chart HTML sections."""
        # Full-width charts
        full_width = ["equity_curve", "drawdown"]
        
        # Grid charts
        grid_charts = [
            "rolling_vol", "rolling_sharpe", "returns_hist", "turnover",
            "exposures", "realized_vs_target", "ensemble_weights", "constraint_freq"
        ]
        
        html_parts = []
        
        # Full-width charts
        for name in full_width:
            if name in chart_images:
                html_parts.append(f"""
                <div class="chart-container">
                    <img src="data:image/png;base64,{chart_images[name]}" alt="{name}">
                </div>
                """)
        
        # Grid layout for other charts
        grid_items = []
        for name in grid_charts:
            if name in chart_images:
                grid_items.append(f"""
                <div class="chart-container">
                    <img src="data:image/png;base64,{chart_images[name]}" alt="{name}">
                </div>
                """)
        
        if grid_items:
            html_parts.append(f'<div class="chart-grid">{"".join(grid_items)}</div>')
        
        return "".join(html_parts)


def generate_tearsheet(
    result: Any,  # BacktestResultV2
    output_dir: Path | str,
    decision_trace_path: Path | str | None = None,
    save_pngs: bool = True,
) -> Path:
    """
    High-level function to generate tearsheet from BacktestResultV2.
    
    Args:
        result: BacktestResultV2 object.
        output_dir: Directory to save tearsheet.
        decision_trace_path: Optional path to decision trace summary JSON.
        save_pngs: Whether to save PNG charts.
        
    Returns:
        Path to generated HTML tearsheet.
    """
    output_dir = Path(output_dir)
    
    # Extract returns series
    if hasattr(result.returns_history, "portfolio_return"):
        returns_series = result.returns_history["portfolio_return"]
    elif isinstance(result.returns_history, pd.DataFrame):
        returns_series = result.returns_history.iloc[:, 0]
    else:
        returns_series = result.returns_history
    
    # Prepare benchmark data
    benchmark_returns = {}
    benchmark_metrics = {}
    if hasattr(result, "benchmark_results") and result.benchmark_results:
        for name, bench in result.benchmark_results.items():
            if hasattr(bench, "returns_history") and len(bench.returns_history) > 0:
                if "portfolio_return" in bench.returns_history.columns:
                    benchmark_returns[name] = bench.returns_history["portfolio_return"]
                else:
                    benchmark_returns[name] = bench.returns_history.iloc[:, 0]
            if hasattr(bench, "metrics") and bench.metrics:
                benchmark_metrics[name] = bench.metrics
    
    # Prepare exposure data
    exposure_data = prepare_exposure_data(result.weights_history)
    
    # Prepare turnover data
    turnover_data = prepare_turnover_data(result.weights_history)
    
    # Build ensemble weights from rebalance records
    ensemble_weights = None
    if hasattr(result, "rebalance_records") and result.rebalance_records:
        # Extract model weights per date
        weight_records = []
        for rec in result.rebalance_records:
            if rec.aggregator_weights:
                # Flatten: average across assets for each model
                model_weights = {}
                for asset, weights in rec.aggregator_weights.items():
                    for model, w in weights.items():
                        if model not in model_weights:
                            model_weights[model] = []
                        model_weights[model].append(w)
                
                avg_weights = {m: np.mean(ws) for m, ws in model_weights.items()}
                avg_weights["date"] = rec.date
                weight_records.append(avg_weights)
        
        if weight_records:
            ensemble_weights = pd.DataFrame(weight_records).set_index("date")
    
    # Load decision trace summary
    decision_trace_summary = None
    if decision_trace_path:
        trace_path = Path(decision_trace_path)
        if trace_path.exists():
            with open(trace_path) as f:
                decision_trace_summary = json.load(f)
    
    # Build binding constraints from summary or records
    binding_freq = {}
    if decision_trace_summary and "binding_constraints_frequency" in decision_trace_summary:
        binding_freq = decision_trace_summary["binding_constraints_frequency"]
    
    # Build tearsheet data
    data = TearsheetData(
        metrics=result.metrics,
        benchmark_metrics=benchmark_metrics,
        weights_df=result.weights_history,
        returns_series=returns_series,
        benchmark_returns=benchmark_returns,
        turnover_series=pd.Series(
            turnover_data["turnover"].values,
            index=pd.DatetimeIndex(turnover_data["date"]),
        ),
        gross_exposure=pd.Series(
            exposure_data["gross_exposure"].values,
            index=pd.DatetimeIndex(exposure_data["date"]),
        ),
        net_exposure=pd.Series(
            exposure_data["net_exposure"].values,
            index=pd.DatetimeIndex(exposure_data["date"]),
        ),
        ensemble_weights=ensemble_weights,
        binding_constraints_freq=binding_freq,
        n_rebalances=len(result.rebalance_records) if hasattr(result, "rebalance_records") else 0,
        decision_trace_summary=decision_trace_summary,
        config_snapshot=result.config_snapshot if hasattr(result, "config_snapshot") else {},
    )
    
    generator = TearsheetGenerator(output_dir)
    return generator.generate(data, save_pngs=save_pngs)
