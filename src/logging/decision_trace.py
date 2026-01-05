"""
Decision trace logging for audit and analysis.

Records per-rebalance decision data including:
- Raw model forecasts and calibration factors
- Aggregated forecasts and model weights
- Optimizer inputs, outputs, and constraint status
- Stress test results
- Realized outcomes

See docs/evaluation.md for usage in backtesting.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from loguru import logger


@dataclass
class ConstraintStatus:
    """
    Status of a single constraint.
    
    Attributes:
        name: Constraint name (e.g., 'net_exposure', 'max_position').
        type: Constraint type ('equality', 'inequality', 'box').
        limit: Constraint limit value.
        actual: Actual value achieved.
        slack: Slack (difference from limit). Near zero = binding.
        is_binding: Whether constraint is binding (slack < tolerance).
        violated: Whether constraint is violated.
    """
    name: str
    type: Literal["equality", "inequality", "box"]
    limit: float
    actual: float
    slack: float
    is_binding: bool = False
    violated: bool = False


@dataclass
class OptimizerTrace:
    """
    Optimizer inputs and outputs for a single rebalance.
    
    Attributes:
        cov_method: Covariance estimation method used.
        solver: Solver used.
        solver_status: Status from solver.
        used_fallback: Whether fallback weights were used due to solver failure.
        objective_value: Objective function value (if available).
        turnover: Portfolio turnover from previous weights.
        gross_exposure: Sum of absolute weights.
        net_exposure: Sum of weights.
        ex_ante_vol: Expected portfolio volatility (annualized).
        constraint_status: Status of each constraint.
        binding_constraints: List of binding constraint names.
        constraint_violations: Violation amounts for each constraint (from unified checker).
        total_violation: Sum of all constraint violations.
        max_violation: Maximum single constraint violation.
    """
    cov_method: str
    solver: str
    solver_status: str
    used_fallback: bool = False
    objective_value: float | None = None
    turnover: float = 0.0
    gross_exposure: float = 1.0
    net_exposure: float = 1.0
    ex_ante_vol: float = 0.0
    constraint_status: list[ConstraintStatus] = field(default_factory=list)
    binding_constraints: list[str] = field(default_factory=list)
    constraint_violations: dict[str, float] = field(default_factory=dict)  # {constraint_name: violation}
    total_violation: float = 0.0
    max_violation: float = 0.0


@dataclass
class StressTestTrace:
    """
    Stress test results for a single rebalance.
    
    Attributes:
        passed: Whether portfolio passed stress test.
        worst_scenario_name: Name of worst scenario.
        worst_scenario_loss: Loss under worst scenario.
        repair_applied: Whether weights were repaired.
        repair_reason: Reason for repair (if applied).
    """
    passed: bool = True
    worst_scenario_name: str | None = None
    worst_scenario_loss: float | None = None
    repair_applied: bool = False
    repair_reason: str | None = None


@dataclass
class AssetForecast:
    """
    Aggregated forecast for a single asset.
    
    Attributes:
        mu: Expected return.
        sigma: Uncertainty (calibrated).
        model_weights: Weight assigned to each model for this asset.
    """
    mu: float
    sigma: float
    model_weights: dict[str, float] = field(default_factory=dict)


@dataclass
class DecisionTraceRecord:
    """
    Complete decision trace for a single rebalance.
    
    Contains all information needed to audit and understand
    why a particular allocation was chosen.
    
    Attributes:
        date: Rebalance date.
        tickers: List of tickers in universe.
        prices_snapshot: Asset prices at rebalance.
        returns_snapshot: Asset returns at rebalance.
        prev_weights: Previous portfolio weights.
        new_weights: New portfolio weights.
        raw_forecasts: Per-model, per-asset (mu, sigma) before calibration.
        calibration_factors: Per-model, per-asset scale factor.
        aggregated_forecasts: Per-asset aggregated forecast.
        optimizer: Optimizer trace.
        stress_test: Stress test trace.
        regime_state: Regime detection output (HMM).
        shift_state: Distribution shift detection output (Wasserstein).
        realized_return: Realized portfolio return (next period, post-hoc).
        asset_contributions: Per-asset contribution to realized return.
    """
    date: pd.Timestamp
    tickers: list[str]
    
    # Market snapshot
    prices_snapshot: dict[str, float] = field(default_factory=dict)
    returns_snapshot: dict[str, float] = field(default_factory=dict)
    
    # Weights
    prev_weights: dict[str, float] = field(default_factory=dict)
    new_weights: dict[str, float] = field(default_factory=dict)
    
    # Model forecasts
    raw_forecasts: dict[str, dict[str, tuple[float, float]]] = field(
        default_factory=dict
    )  # {model: {asset: (mu, sigma)}}
    
    calibration_factors: dict[str, dict[str, float]] = field(
        default_factory=dict
    )  # {model: {asset: scale_factor}}
    
    # Aggregated forecasts
    aggregated_forecasts: dict[str, AssetForecast] = field(
        default_factory=dict
    )  # {asset: AssetForecast}
    
    # Optimizer
    optimizer: OptimizerTrace | None = None
    
    # Stress test
    stress_test: StressTestTrace | None = None
    
    # Regime detection (HMM)
    regime_state: dict[str, Any] | None = None  # Output from HMMRegimeDetector.to_dict()
    
    # Distribution shift detection (Wasserstein)
    shift_state: dict[str, Any] | None = None  # Output from WassersteinShiftDetector.to_dict()
    
    # Agent outputs (optional, populated when agents are enabled)
    agent_outputs: dict[str, Any] | None = None
    
    # Exposure gating (when enabled)
    confidence_score: float | None = None
    exposure_scale: float | None = None
    confidence_scores_by_asset: dict[str, float] = field(default_factory=dict)
    
    # Realized outcome (filled in post-hoc)
    realized_return: float | None = None
    asset_contributions: dict[str, float] = field(default_factory=dict)
    
    def to_flat_dict(self) -> dict[str, Any]:
        """
        Convert to a flat dictionary for DataFrame conversion.
        
        Flattens nested structures for parquet storage.
        """
        flat = {
            "date": self.date,
            "n_assets": len(self.tickers),
            "realized_return": self.realized_return,
        }
        
        # Add weights
        for t in self.tickers:
            flat[f"prev_weight_{t}"] = self.prev_weights.get(t, 0.0)
            flat[f"new_weight_{t}"] = self.new_weights.get(t, 0.0)
            flat[f"price_{t}"] = self.prices_snapshot.get(t, np.nan)
            flat[f"return_{t}"] = self.returns_snapshot.get(t, np.nan)
            flat[f"contribution_{t}"] = self.asset_contributions.get(t, 0.0)
            
            # Aggregated forecast
            if t in self.aggregated_forecasts:
                agg = self.aggregated_forecasts[t]
                flat[f"mu_agg_{t}"] = agg.mu
                flat[f"sigma_agg_{t}"] = agg.sigma
        
        # Optimizer trace
        if self.optimizer:
            flat["cov_method"] = self.optimizer.cov_method
            flat["solver"] = self.optimizer.solver
            flat["solver_status"] = self.optimizer.solver_status
            flat["objective_value"] = self.optimizer.objective_value
            flat["turnover"] = self.optimizer.turnover
            flat["gross_exposure"] = self.optimizer.gross_exposure
            flat["net_exposure"] = self.optimizer.net_exposure
            flat["ex_ante_vol"] = self.optimizer.ex_ante_vol
            flat["n_binding_constraints"] = len(self.optimizer.binding_constraints)
            flat["binding_constraints"] = ",".join(self.optimizer.binding_constraints)
            # New constraint violation fields
            flat["used_fallback"] = self.optimizer.used_fallback
            flat["total_violation"] = self.optimizer.total_violation
            flat["max_violation"] = self.optimizer.max_violation
            # Individual constraint violations
            for constraint_name, violation_val in self.optimizer.constraint_violations.items():
                flat[f"violation_{constraint_name}"] = violation_val
        
        # Stress test
        if self.stress_test:
            flat["stress_passed"] = self.stress_test.passed
            flat["worst_scenario"] = self.stress_test.worst_scenario_name
            flat["worst_loss"] = self.stress_test.worst_scenario_loss
            flat["repair_applied"] = self.stress_test.repair_applied
        
        # Regime state (HMM)
        if self.regime_state:
            flat["regime_id"] = self.regime_state.get("regime_id", -1)
            flat["regime_label"] = self.regime_state.get("regime_label", "")
            flat["regime_entropy"] = self.regime_state.get("regime_entropy", 0.0)
            flat["regime_persistence"] = self.regime_state.get("regime_persistence", 0.0)
            flat["regime_vol_scale"] = self.regime_state.get("regime_vol_scale", 1.0)
            flat["regime_shrinkage_scale"] = self.regime_state.get("regime_shrinkage_scale", 1.0)
            flat["regime_converged"] = self.regime_state.get("regime_converged", False)
            # Add regime probabilities
            for k, v in self.regime_state.items():
                if k.startswith("regime_prob_"):
                    flat[k] = v
        
        # Distribution shift state (Wasserstein)
        if self.shift_state:
            flat["wasserstein_distance"] = self.shift_state.get("wasserstein_distance", 0.0)
            flat["wasserstein_z_score"] = self.shift_state.get("wasserstein_z_score", 0.0)
            flat["shift_detected"] = self.shift_state.get("shift_detected", False)
            flat["shift_severity"] = self.shift_state.get("shift_severity", 0)
            flat["shift_vol_ratio"] = self.shift_state.get("shift_vol_ratio", 1.0)
            flat["shift_risk_adjustment"] = self.shift_state.get("shift_risk_adjustment", 1.0)
        
        # Agent outputs
        if self.agent_outputs:
            flat["agent_regime"] = self.agent_outputs.get("regime_label", "")
            flat["agent_aggregation_advice"] = self.agent_outputs.get("aggregation_advice", "")
            flat["agent_n_constraint_overrides"] = len(self.agent_outputs.get("constraint_overrides", []))
            flat["agent_summary"] = self.agent_outputs.get("summary", "")[:500]  # Truncate for storage
        
        # Exposure gating
        if self.confidence_score is not None:
            flat["confidence_score"] = self.confidence_score
            flat["exposure_scale"] = self.exposure_scale
            for asset, score in self.confidence_scores_by_asset.items():
                flat[f"conf_score_{asset}"] = score
        
        return flat


class DecisionTraceWriter:
    """
    Writer for decision trace records.
    
    Accumulates records during backtest and saves to disk.
    
    Attributes:
        run_dir: Directory to save trace files.
        records: Accumulated trace records.
    """
    
    def __init__(self, run_dir: Path) -> None:
        """
        Initialize the writer.
        
        Args:
            run_dir: Directory to save trace files.
        """
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.records: list[DecisionTraceRecord] = []
    
    def add_record(self, record: DecisionTraceRecord) -> None:
        """Add a trace record."""
        self.records.append(record)
        logger.debug(f"Added decision trace for {record.date}")
    
    def save(self) -> tuple[Path, Path]:
        """
        Save all records to disk.
        
        Returns:
            Tuple of (parquet_path, summary_path).
        """
        if not self.records:
            logger.warning("No decision trace records to save")
            return self.run_dir / "decision_trace.parquet", self.run_dir / "decision_trace_summary.json"
        
        # Convert to DataFrame
        flat_records = [r.to_flat_dict() for r in self.records]
        df = pd.DataFrame(flat_records)
        
        # Save parquet
        parquet_path = self.run_dir / "decision_trace.parquet"
        try:
            df.to_parquet(parquet_path, index=False)
            logger.info(f"Saved decision trace to {parquet_path}")
        except Exception as e:
            # Fallback to CSV if parquet fails
            csv_path = self.run_dir / "decision_trace.csv"
            df.to_csv(csv_path, index=False)
            logger.warning(f"Parquet failed ({e}), saved to {csv_path}")
            parquet_path = csv_path
        
        # Compute and save summary
        summary = self._compute_summary()
        summary_path = self.run_dir / "decision_trace_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        logger.info(f"Saved decision trace summary to {summary_path}")
        
        return parquet_path, summary_path
    
    def _compute_summary(self) -> dict[str, Any]:
        """
        Compute summary statistics from all records.
        
        Returns:
            Dictionary with aggregated statistics.
        """
        summary: dict[str, Any] = {
            "n_rebalances": len(self.records),
            "date_range": {
                "start": str(self.records[0].date.date()) if self.records else None,
                "end": str(self.records[-1].date.date()) if self.records else None,
            },
        }
        
        # Binding constraints frequency
        binding_freq: dict[str, int] = {}
        for record in self.records:
            if record.optimizer:
                for name in record.optimizer.binding_constraints:
                    binding_freq[name] = binding_freq.get(name, 0) + 1
        summary["binding_constraints_frequency"] = binding_freq
        
        # Solver stats
        statuses: dict[str, int] = {}
        for record in self.records:
            if record.optimizer:
                status = record.optimizer.solver_status
                statuses[status] = statuses.get(status, 0) + 1
        summary["solver_status_counts"] = statuses
        
        # Turnover stats
        turnovers = [
            r.optimizer.turnover for r in self.records
            if r.optimizer is not None
        ]
        if turnovers:
            summary["turnover"] = {
                "mean": float(np.mean(turnovers)),
                "std": float(np.std(turnovers)),
                "max": float(np.max(turnovers)),
            }
        
        # Stress test stats
        stress_passed = sum(
            1 for r in self.records
            if r.stress_test and r.stress_test.passed
        )
        stress_repairs = sum(
            1 for r in self.records
            if r.stress_test and r.stress_test.repair_applied
        )
        summary["stress_test"] = {
            "passed": stress_passed,
            "repairs": stress_repairs,
            "total": len(self.records),
        }
        
        # Realized return stats
        realized = [
            r.realized_return for r in self.records
            if r.realized_return is not None
        ]
        if realized:
            summary["realized_returns"] = {
                "mean": float(np.mean(realized)),
                "std": float(np.std(realized)),
                "total": float(np.sum(realized)),
            }
        
        # Calibration factor stats per model
        calibration_stats: dict[str, dict[str, float]] = {}
        for record in self.records:
            for model, asset_factors in record.calibration_factors.items():
                if model not in calibration_stats:
                    calibration_stats[model] = {"sum": 0.0, "count": 0}
                for factor in asset_factors.values():
                    calibration_stats[model]["sum"] += factor
                    calibration_stats[model]["count"] += 1
        
        summary["calibration_factors"] = {
            model: stats["sum"] / stats["count"] if stats["count"] > 0 else 1.0
            for model, stats in calibration_stats.items()
        }
        
        # Model contribution stats
        model_weights: dict[str, list[float]] = {}
        for record in self.records:
            for asset, forecast in record.aggregated_forecasts.items():
                for model, weight in forecast.model_weights.items():
                    if model not in model_weights:
                        model_weights[model] = []
                    model_weights[model].append(weight)
        
        summary["model_contributions"] = {
            model: float(np.mean(weights)) if weights else 0.0
            for model, weights in model_weights.items()
        }
        
        return summary


def compute_binding_constraints(
    weights: np.ndarray | dict[str, float],
    covariance: np.ndarray,
    prev_weights: np.ndarray | dict[str, float] | None,
    tickers: list[str],
    constraint_config: Any,
    tolerance: float = 1e-4,
) -> list[ConstraintStatus]:
    """
    Compute constraint status and identify binding constraints.
    
    A constraint is considered binding if slack < tolerance.
    
    Args:
        weights: Current portfolio weights.
        covariance: Covariance matrix.
        prev_weights: Previous weights (for turnover).
        tickers: Asset tickers.
        constraint_config: Constraint configuration.
        tolerance: Tolerance for binding check.
        
    Returns:
        List of ConstraintStatus objects.
    """
    # Convert to array if dict
    if isinstance(weights, dict):
        w = np.array([weights.get(t, 0.0) for t in tickers])
    else:
        w = weights
    
    if prev_weights is not None:
        if isinstance(prev_weights, dict):
            w_prev = np.array([prev_weights.get(t, 0.0) for t in tickers])
        else:
            w_prev = prev_weights
    else:
        w_prev = np.zeros_like(w)
    
    statuses = []
    
    # Net exposure
    net_exp = float(np.sum(w))
    net_target = getattr(constraint_config, "net_exposure", 1.0)
    net_slack = abs(net_exp - net_target)
    statuses.append(ConstraintStatus(
        name="net_exposure",
        type="equality",
        limit=net_target,
        actual=net_exp,
        slack=net_slack,
        is_binding=net_slack < tolerance,
    ))
    
    # Gross leverage
    gross = float(np.sum(np.abs(w)))
    gross_max = getattr(constraint_config, "gross_leverage_max", 1.5)
    gross_slack = gross_max - gross
    statuses.append(ConstraintStatus(
        name="gross_leverage",
        type="inequality",
        limit=gross_max,
        actual=gross,
        slack=gross_slack,
        is_binding=abs(gross_slack) < tolerance,
        violated=gross_slack < -tolerance,
    ))
    
    # Turnover
    turnover = float(np.sum(np.abs(w - w_prev)))
    turnover_max = getattr(constraint_config, "turnover_max", 0.5)
    turnover_slack = turnover_max - turnover
    statuses.append(ConstraintStatus(
        name="turnover",
        type="inequality",
        limit=turnover_max,
        actual=turnover,
        slack=turnover_slack,
        is_binding=abs(turnover_slack) < tolerance,
        violated=turnover_slack < -tolerance,
    ))
    
    # Volatility
    if covariance is not None and len(covariance) > 0:
        port_var = float(w @ covariance @ w)
        port_vol = np.sqrt(port_var) * np.sqrt(52)  # Annualized
        vol_target = getattr(constraint_config, "volatility_target_annual", 0.10)
        vol_slack = vol_target - port_vol
        statuses.append(ConstraintStatus(
            name="volatility",
            type="inequality",
            limit=vol_target,
            actual=port_vol,
            slack=vol_slack,
            is_binding=abs(vol_slack) < tolerance,
            violated=vol_slack < -tolerance,
        ))
    
    # Position bounds
    w_min = getattr(constraint_config, "weight_min", -0.3)
    w_max = getattr(constraint_config, "weight_max", 0.5)
    
    for i, ticker in enumerate(tickers):
        if abs(w[i] - w_min) < tolerance:
            statuses.append(ConstraintStatus(
                name=f"min_weight_{ticker}",
                type="box",
                limit=w_min,
                actual=w[i],
                slack=0.0,
                is_binding=True,
            ))
        if abs(w[i] - w_max) < tolerance:
            statuses.append(ConstraintStatus(
                name=f"max_weight_{ticker}",
                type="box",
                limit=w_max,
                actual=w[i],
                slack=0.0,
                is_binding=True,
            ))
    
    return statuses


def extract_binding_constraint_names(
    statuses: list[ConstraintStatus],
) -> list[str]:
    """Extract names of binding constraints."""
    return [s.name for s in statuses if s.is_binding]
