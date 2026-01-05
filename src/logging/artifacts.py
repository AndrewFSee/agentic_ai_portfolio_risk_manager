"""
Artifact logger for saving backtest results and reports.

Saves:
- Weights history (parquet)
- Returns history (parquet)
- Model reports (JSON + Markdown)
- Constraint violations (CSV)
- Configuration snapshot (YAML)
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from loguru import logger

from src.config import Settings, LoggingConfig
from src.backtest import BacktestResult


# Import V2 types conditionally to avoid circular imports
try:
    from src.backtest.engine_v2 import BacktestResultV2
except ImportError:
    BacktestResultV2 = None  # type: ignore


class ArtifactLogger:
    """
    Saves backtest artifacts to disk.
    
    Creates a run-specific directory with all outputs.
    
    Attributes:
        config: Logging configuration.
        base_dir: Base artifacts directory.
        run_dir: Run-specific directory.
    """
    
    def __init__(
        self,
        config: LoggingConfig,
        run_id: str | None = None,
    ) -> None:
        """
        Initialize the artifact logger.
        
        Args:
            config: Logging configuration.
            run_id: Optional run identifier (default = timestamp).
        """
        self.config = config
        self.base_dir = Path(config.artifacts_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        
        if run_id is None:
            run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        self.run_id = run_id
        self.run_dir = self.base_dir / run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Artifacts will be saved to: {self.run_dir}")
    
    def save_all(
        self,
        result: BacktestResult,
        settings: Settings,
    ) -> Path:
        """
        Save all backtest artifacts.
        
        Args:
            result: Backtest result.
            settings: Configuration used for the run.
            
        Returns:
            Path to the run directory.
        """
        logger.info(f"Saving artifacts to {self.run_dir}")
        
        # Save configuration
        self.save_config(settings)
        
        # Save weights history
        if self.config.save_weights_history:
            self.save_weights(result.weights_history)
        
        # Save returns history
        if self.config.save_returns_history:
            self.save_returns(result.returns_history)
        
        # Save model report
        if self.config.save_model_reports:
            self.save_model_report(result, settings)
        
        # Save constraint violations
        if self.config.save_constraint_violations:
            self.save_violations(result.constraint_violations)
        
        # Save diagnostics (sanity run artifact)
        self.save_diagnostics(result)
        
        # Save summary
        self.save_summary(result)
        
        logger.info(f"All artifacts saved to {self.run_dir}")
        
        return self.run_dir
    
    def save_config(self, settings: Settings) -> None:
        """Save configuration snapshot."""
        config_path = self.run_dir / "config.yaml"
        
        # Convert to dict (Pydantic v2)
        config_dict = settings.model_dump()
        
        # Convert Path objects to strings
        config_dict = self._convert_paths(config_dict)
        
        with open(config_path, "w") as f:
            yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)
        
        logger.debug(f"Saved config to {config_path}")
    
    def save_weights(self, weights: pd.DataFrame) -> None:
        """Save weights history."""
        weights_path = self.run_dir / "weights_history.parquet"
        weights.to_parquet(weights_path)
        
        # Also save as CSV for easy viewing
        csv_path = self.run_dir / "weights_history.csv"
        weights.to_csv(csv_path)
        
        logger.debug(f"Saved weights to {weights_path}")
    
    def save_returns(self, returns: pd.DataFrame) -> None:
        """Save returns history."""
        returns_path = self.run_dir / "returns_history.parquet"
        returns.to_parquet(returns_path)
        
        # Also save as CSV
        csv_path = self.run_dir / "returns_history.csv"
        returns.to_csv(csv_path)
        
        logger.debug(f"Saved returns to {returns_path}")
    
    def save_model_report(
        self,
        result: BacktestResult,
        settings: Settings,
    ) -> None:
        """Save model report in JSON and/or Markdown format."""
        report = self._build_report(result, settings)
        
        if "json" in self.config.report_format:
            json_path = self.run_dir / "model_report.json"
            with open(json_path, "w") as f:
                json.dump(report, f, indent=2, default=str)
            logger.debug(f"Saved JSON report to {json_path}")
        
        if "markdown" in self.config.report_format:
            md_path = self.run_dir / "model_report.md"
            md_content = self._report_to_markdown(report)
            with open(md_path, "w", encoding="utf-8") as f:
                f.write(md_content)
            logger.debug(f"Saved Markdown report to {md_path}")
    
    def save_violations(self, violations: list[dict[str, Any]]) -> None:
        """Save constraint violations."""
        violations_path = self.run_dir / "constraint_violations.csv"
        
        if len(violations) > 0:
            df = pd.DataFrame(violations)
            df.to_csv(violations_path, index=False)
        else:
            # Save empty file with header
            with open(violations_path, "w") as f:
                f.write("date,type,details\n")
        
        logger.debug(f"Saved violations to {violations_path}")
    
    def save_diagnostics(self, result: BacktestResult) -> None:
        """
        Save diagnostic artifact as CSV/parquet.
        
        This is the ONE clean diagnostic artifact per run containing:
        - date, weights per asset, expected/realized return/vol
        - gross leverage, max stress loss, flags (fallback_used, stress_scaled)
        """
        if not hasattr(result, 'diagnostics') or len(result.diagnostics) == 0:
            logger.debug("No diagnostics to save")
            return
        
        # Convert diagnostics to DataFrame
        diag_records = [d.to_dict() for d in result.diagnostics]
        diag_df = pd.DataFrame(diag_records)
        
        # Save as parquet (primary format)
        parquet_path = self.run_dir / "diagnostics.parquet"
        diag_df.to_parquet(parquet_path, index=False)
        
        # Save as CSV for easy viewing
        csv_path = self.run_dir / "diagnostics.csv"
        diag_df.to_csv(csv_path, index=False)
        
        logger.info(f"Saved diagnostics ({len(diag_df)} rows) to {parquet_path}")
    
    def save_summary(self, result: BacktestResult) -> None:
        """Save text summary."""
        summary_path = self.run_dir / "summary.txt"
        
        with open(summary_path, "w") as f:
            f.write(result.summary())
        
        logger.debug(f"Saved summary to {summary_path}")
    
    def _build_report(
        self,
        result: BacktestResult,
        settings: Settings,
    ) -> dict[str, Any]:
        """Build the model report dictionary."""
        weights = result.weights_history
        
        report = {
            "run_id": self.run_id,
            "timestamp": datetime.now().isoformat(),
            "config": {
                "universe": settings.universe.tickers,
                "enabled_models": settings.models.enabled_models,
                "constraints": {
                    "net_exposure": settings.constraints.net_exposure,
                    "gross_leverage_max": settings.constraints.gross_leverage_max,
                    "volatility_target": settings.constraints.volatility_target_annual,
                    "turnover_max": settings.constraints.turnover_max,
                    "scenario_floor": settings.constraints.scenario_floor,
                },
            },
            "data_range": {
                "start": str(weights.index.min()) if len(weights) > 0 else None,
                "end": str(weights.index.max()) if len(weights) > 0 else None,
                "n_periods": len(weights),
            },
            "portfolio_metrics": result.metrics,
            "constraint_violations": {
                "total": len(result.constraint_violations),
                "by_type": self._group_violations(result.constraint_violations),
            },
            "average_weights": weights.mean().to_dict() if len(weights) > 0 else {},
            "weight_ranges": {
                col: {
                    "min": weights[col].min(),
                    "max": weights[col].max(),
                    "mean": weights[col].mean(),
                }
                for col in weights.columns
            } if len(weights) > 0 else {},
        }
        
        # Add model diagnostics if available
        if len(result.signals_history) > 0:
            last_signal = result.signals_history[-1]
            report["last_signal_meta"] = last_signal.meta
        
        return report
    
    def _report_to_markdown(self, report: dict[str, Any]) -> str:
        """Convert report to Markdown format."""
        lines = [
            f"# Backtest Report: {report['run_id']}",
            "",
            f"Generated: {report['timestamp']}",
            "",
            "## Configuration",
            "",
            f"- **Universe**: {', '.join(report['config']['universe'])}",
            f"- **Models**: {', '.join(report['config']['enabled_models'])}",
            "",
            "### Constraints",
            "",
        ]
        
        for name, value in report["config"]["constraints"].items():
            if isinstance(value, float):
                if "target" in name or "floor" in name or "leverage" in name:
                    lines.append(f"- {name}: {value}")
                else:
                    lines.append(f"- {name}: {value}")
            else:
                lines.append(f"- {name}: {value}")
        
        lines.extend([
            "",
            "## Data Range",
            "",
            f"- **Start**: {report['data_range']['start']}",
            f"- **End**: {report['data_range']['end']}",
            f"- **Periods**: {report['data_range']['n_periods']}",
            "",
            "## Performance Metrics",
            "",
            "| Metric | Value |",
            "|--------|-------|",
        ])
        
        for name, value in report["portfolio_metrics"].items():
            if isinstance(value, float):
                if "return" in name.lower() or "drawdown" in name.lower():
                    lines.append(f"| {name} | {value:.2%} |")
                elif "ratio" in name.lower():
                    lines.append(f"| {name} | {value:.3f} |")
                else:
                    lines.append(f"| {name} | {value:.4f} |")
            else:
                lines.append(f"| {name} | {value} |")
        
        lines.extend([
            "",
            "## Constraint Compliance",
            "",
            f"**Total Violations**: {report['constraint_violations']['total']}",
            "",
        ])
        
        if report["constraint_violations"]["total"] > 0:
            lines.append("### Violations by Type")
            lines.append("")
            for vtype, count in report["constraint_violations"]["by_type"].items():
                lines.append(f"- {vtype}: {count}")
        else:
            lines.append("✅ All constraints satisfied")
        
        lines.extend([
            "",
            "## Average Weights",
            "",
            "| Asset | Weight |",
            "|-------|--------|",
        ])
        
        for asset, weight in report["average_weights"].items():
            lines.append(f"| {asset} | {weight:.2%} |")
        
        return "\n".join(lines)
    
    def _group_violations(self, violations: list[dict[str, Any]]) -> dict[str, int]:
        """Group violations by type."""
        counts: dict[str, int] = {}
        for v in violations:
            vtype = v.get("type", "unknown")
            counts[vtype] = counts.get(vtype, 0) + 1
        return counts
    
    def _convert_paths(self, obj: Any) -> Any:
        """Recursively convert Path objects to strings."""
        if isinstance(obj, Path):
            return str(obj)
        elif isinstance(obj, dict):
            return {k: self._convert_paths(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_paths(item) for item in obj]
        elif hasattr(obj, "value"):  # Enum
            return obj.value
        else:
            return obj

    # =========================================================================
    # V2 ARTIFACT METHODS
    # =========================================================================
    
    def save_all_v2(
        self,
        result: "BacktestResultV2",
        settings: Settings,
    ) -> Path:
        """
        Save all backtest V2 artifacts.
        
        Includes calibration stats, aggregator weights, and enhanced reports.
        
        Args:
            result: BacktestResultV2 result.
            settings: Configuration used for the run.
            
        Returns:
            Path to the run directory.
        """
        logger.info(f"Saving V2 artifacts to {self.run_dir}")
        
        # Save configuration
        self.save_config(settings)
        
        # Save weights history (CSV format as required)
        self._save_weights_csv(result.weights_history)
        
        # Save returns history (CSV format as required)
        self._save_returns_csv(result.returns_history)
        
        # Save run_config.yaml
        self._save_run_config(settings)
        
        # Save V2 JSON report
        self._save_v2_json_report(result, settings)
        
        # Save V2 Markdown summary
        self._save_v2_markdown_report(result, settings)
        
        # Save calibration stats
        self._save_calibration_stats(result)
        
        # Save aggregator weights per rebalance
        self._save_aggregator_weights(result)
        
        # Save decision trace (if present)
        if hasattr(result, 'decision_trace_records') and result.decision_trace_records:
            self._save_decision_trace(result.decision_trace_records)
        
        # Save summary text
        summary_path = self.run_dir / "summary.txt"
        with open(summary_path, "w") as f:
            f.write(result.summary())
        
        logger.info(f"All V2 artifacts saved to {self.run_dir}")
        
        return self.run_dir
    
    def _save_weights_csv(self, weights: pd.DataFrame) -> None:
        """Save weights history as CSV."""
        csv_path = self.run_dir / "weights_history.csv"
        weights.to_csv(csv_path)
        logger.debug(f"Saved weights to {csv_path}")
    
    def _save_returns_csv(self, returns: pd.DataFrame) -> None:
        """Save returns history as CSV."""
        csv_path = self.run_dir / "returns_history.csv"
        returns.to_csv(csv_path)
        logger.debug(f"Saved returns to {csv_path}")
    
    def _save_run_config(self, settings: Settings) -> None:
        """Save run configuration as YAML."""
        config_path = self.run_dir / "run_config.yaml"
        config_dict = self._convert_paths(settings.model_dump())
        
        with open(config_path, "w") as f:
            yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)
        
        logger.debug(f"Saved run_config to {config_path}")
    
    def _save_v2_json_report(
        self,
        result: "BacktestResultV2",
        settings: Settings,
    ) -> None:
        """Save V2 JSON report with all required fields."""
        report = {
            "run_id": self.run_id,
            "timestamp": datetime.now().isoformat(),
            
            # Performance metrics
            "performance": {
                "sharpe_ratio": result.metrics.get("sharpe_ratio", 0),
                "sortino_ratio": result.metrics.get("sortino_ratio", 0),
                "cagr": result.metrics.get("annualized_return", 0),
                "max_drawdown": result.metrics.get("max_drawdown", 0),
                "total_return": result.metrics.get("total_return", 0),
                "volatility": result.metrics.get("volatility", 0),
            },
            
            # Portfolio stats
            "portfolio_stats": {
                "avg_turnover": result.metrics.get("avg_turnover", 0),
                "avg_leverage": result.metrics.get("avg_leverage", 1.0),
                "n_rebalances": len(result.rebalance_records),
            },
            
            # Constraint compliance
            "constraints": {
                "total_violations": result.total_constraint_violations,
                "max_violation_magnitude": result.max_violation_magnitude,
            },
            
            # Calibration stats
            "calibration": {
                "per_model_avg_scale_factor": {
                    model: float(np.mean(list(assets.values())))
                    for model, assets in result.calibration_summary.items()
                },
                "detailed": result.calibration_summary,
            },
            
            # Aggregator weights
            "aggregator_weights": result.aggregator_weight_summary,
            
            # All metrics
            "all_metrics": result.metrics,
        }
        
        json_path = self.run_dir / "report.json"
        with open(json_path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        
        logger.debug(f"Saved V2 JSON report to {json_path}")
    
    def _save_v2_markdown_report(
        self,
        result: "BacktestResultV2",
        settings: Settings,
    ) -> None:
        """Save V2 Markdown report with ensemble weight table."""
        lines = [
            f"# Backtest V2 Report: {self.run_id}",
            "",
            f"Generated: {datetime.now().isoformat()}",
            "",
            "## Performance Summary",
            "",
            "| Metric | Value |",
            "|--------|-------|",
            f"| Sharpe Ratio | {result.metrics.get('sharpe_ratio', 0):.3f} |",
            f"| Sortino Ratio | {result.metrics.get('sortino_ratio', 0):.3f} |",
            f"| CAGR | {result.metrics.get('annualized_return', 0):.2%} |",
            f"| Max Drawdown | {result.metrics.get('max_drawdown', 0):.2%} |",
            f"| Volatility | {result.metrics.get('volatility', 0):.2%} |",
            "",
        ]
        
        # Benchmark comparison table (if available)
        if result.benchmark_results:
            lines.extend([
                "## Strategy vs Benchmarks",
                "",
                "| Strategy | Sharpe | Sortino | CAGR | Max DD | Vol |",
                "|----------|--------|---------|------|--------|-----|",
            ])
            
            # Model portfolio (strategy)
            lines.append(
                f"| **Model Portfolio** | "
                f"{result.metrics.get('sharpe_ratio', 0):.2f} | "
                f"{result.metrics.get('sortino_ratio', 0):.2f} | "
                f"{result.metrics.get('annualized_return', 0):.1%} | "
                f"{result.metrics.get('max_drawdown', 0):.1%} | "
                f"{result.metrics.get('volatility', 0):.1%} |"
            )
            
            # Benchmarks
            for name, bench_result in result.benchmark_results.items():
                if bench_result.metrics:
                    lines.append(
                        f"| {name} | "
                        f"{bench_result.metrics.get('sharpe_ratio', 0):.2f} | "
                        f"{bench_result.metrics.get('sortino_ratio', 0):.2f} | "
                        f"{bench_result.metrics.get('annualized_return', 0):.1%} | "
                        f"{bench_result.metrics.get('max_drawdown', 0):.1%} | "
                        f"{bench_result.metrics.get('volatility', 0):.1%} |"
                    )
            lines.append("")
        
        lines.extend([
            "## Portfolio Statistics",
            "",
            f"- **Average Turnover**: {result.metrics.get('avg_turnover', 0):.2%}",
            f"- **Average Leverage**: {result.metrics.get('avg_leverage', 1):.2f}",
            f"- **Rebalances**: {len(result.rebalance_records)}",
            "",
            "## Constraint Compliance",
            "",
            f"- **Total Violations**: {result.total_constraint_violations}",
            f"- **Max Violation Magnitude**: {result.max_violation_magnitude:.4f}",
            "",
        ])
        
        # Ensemble weights table
        if result.aggregator_weight_summary:
            lines.extend([
                "## Average Ensemble Weights by Model",
                "",
                "| Model | Weight |",
                "|-------|--------|",
            ])
            for model, weight in sorted(
                result.aggregator_weight_summary.items(),
                key=lambda x: -x[1]
            ):
                lines.append(f"| {model} | {weight:.3f} |")
            lines.append("")
        
        # Calibration summary
        if result.calibration_summary:
            lines.extend([
                "## Sigma Calibration Summary",
                "",
                "Average scale factors (s > 1 = model overconfident, s < 1 = underconfident):",
                "",
                "| Model | Avg Scale Factor |",
                "|-------|------------------|",
            ])
            for model, assets in result.calibration_summary.items():
                avg_factor = np.mean(list(assets.values()))
                lines.append(f"| {model} | {avg_factor:.3f} |")
            lines.append("")
        
        # Average weights
        weights = result.weights_history
        if len(weights) > 0:
            lines.extend([
                "## Average Portfolio Weights",
                "",
                "| Asset | Weight |",
                "|-------|--------|",
            ])
            for col in weights.columns:
                lines.append(f"| {col} | {weights[col].mean():.2%} |")
        
        md_path = self.run_dir / "report.md"
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        
        logger.debug(f"Saved V2 Markdown report to {md_path}")
    
    def _save_calibration_stats(self, result: "BacktestResultV2") -> None:
        """Save calibration statistics per rebalance."""
        records = []
        
        for record in result.rebalance_records:
            if record.calibration_state is None:
                continue
            
            for model, asset_results in record.calibration_state.calibration_results.items():
                for asset, cal_result in asset_results.items():
                    records.append({
                        "date": record.date,
                        "model": model,
                        "asset": asset,
                        "scale_factor": cal_result.scale_factor,
                        "rms_residual": cal_result.rms_residual,
                        "rms_predicted_sigma": cal_result.rms_predicted_sigma,
                        "n_samples": cal_result.n_samples,
                        "was_clipped": cal_result.was_clipped,
                    })
        
        if records:
            df = pd.DataFrame(records)
            csv_path = self.run_dir / "calibration_stats.csv"
            df.to_csv(csv_path, index=False)
            logger.debug(f"Saved calibration stats to {csv_path}")
    
    def _save_aggregator_weights(self, result: "BacktestResultV2") -> None:
        """Save aggregator weights per rebalance."""
        records = []
        
        for record in result.rebalance_records:
            for asset, model_weights in record.aggregator_weights.items():
                for model, weight in model_weights.items():
                    records.append({
                        "date": record.date,
                        "asset": asset,
                        "model": model,
                        "weight": weight,
                    })
        
        if records:
            df = pd.DataFrame(records)
            csv_path = self.run_dir / "aggregator_weights.csv"
            df.to_csv(csv_path, index=False)
            logger.debug(f"Saved aggregator weights to {csv_path}")
    
    def _save_decision_trace(self, trace_records: list) -> None:
        """
        Save decision trace records to disk.
        
        Args:
            trace_records: List of DecisionTraceRecord objects.
        """
        if not trace_records:
            return
        
        # Convert to flat dictionaries for DataFrame
        flat_records = []
        for record in trace_records:
            if hasattr(record, 'to_flat_dict'):
                flat_records.append(record.to_flat_dict())
            else:
                # Fallback for dict-like records
                flat_records.append(dict(record) if hasattr(record, '__iter__') else {})
        
        if not flat_records:
            return
        
        df = pd.DataFrame(flat_records)
        
        # Save as parquet
        parquet_path = self.run_dir / "decision_trace.parquet"
        try:
            df.to_parquet(parquet_path, index=False)
            logger.info(f"Saved decision trace to {parquet_path}")
        except Exception as e:
            # Fallback to CSV if parquet fails
            csv_path = self.run_dir / "decision_trace.csv"
            df.to_csv(csv_path, index=False)
            logger.warning(f"Parquet failed ({e}), saved to {csv_path}")
        
        # Compute and save summary statistics
        summary = self._compute_trace_summary(trace_records)
        summary_path = self.run_dir / "decision_trace_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        logger.info(f"Saved decision trace summary to {summary_path}")
    
    def _compute_trace_summary(self, trace_records: list) -> dict:
        """Compute summary statistics from decision trace records."""
        if not trace_records:
            return {}
        
        total = len(trace_records)
        
        # Count stress test failures
        stress_failures = sum(
            1 for r in trace_records
            if hasattr(r, 'stress_test') and r.stress_test and not r.stress_test.passed
        )
        
        # Count binding constraints
        constraint_counts: dict[str, int] = {}
        for record in trace_records:
            if hasattr(record, 'optimizer') and record.optimizer:
                for constraint in record.optimizer.binding_constraints:
                    constraint_counts[constraint] = constraint_counts.get(constraint, 0) + 1
        
        return {
            "total_rebalances": total,
            "stress_test_failure_rate": stress_failures / total if total > 0 else 0.0,
            "stress_test_failures": stress_failures,
            "constraint_binding_frequency": {
                k: v / total for k, v in constraint_counts.items()
            } if total > 0 else {},
            "constraint_binding_counts": constraint_counts,
        }
