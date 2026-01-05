"""
Low Sharpe Diagnostics Module.

Provides comprehensive analysis to explain low portfolio Sharpe ratios by
decomposing performance into signal quality, risk model, constraints,
turnover/costs, and solver behavior.

Key Components:
- Performance decomposition: weekly stats, rolling Sharpe, benchmark deltas
- Signal quality: IC, directional hit rate, edge vs noise
- Portfolio behavior: concentration, turnover, constraint binding
- Cost analysis: turnover drag estimation
- Solver health: feasibility, fallbacks, renormalization
- Risk model checks: covariance condition numbers, eigenvalue clipping
"""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import json
import numpy as np
import pandas as pd
from loguru import logger
from scipy import stats

from src.config import Settings


@dataclass
class DiagnosticsConfig:
    """Configuration for diagnostics thresholds."""
    
    # Edge vs noise threshold
    edge_too_small_ratio: float = 0.1  # median |mu| < ratio * median sigma
    
    # Turnover thresholds
    turnover_high_avg_ratio: float = 0.5  # avg turnover > ratio * turnover_max
    turnover_high_p90_ratio: float = 1.0  # p90 turnover > ratio * turnover_max
    
    # Volatility binding threshold
    vol_binding_threshold: float = 0.50  # > 50% binding
    
    # Fallback threshold
    fallback_high_threshold: float = 0.05  # > 5% fallbacks
    
    # Condition number threshold
    condition_number_high: float = 1e6
    
    # IC thresholds
    ic_near_zero_threshold: float = 0.05
    ic_iqr_small_threshold: float = 0.1


def run_low_sharpe_diagnostics(
    result: "BacktestResultV2",
    returns: pd.DataFrame,
    prices: pd.DataFrame,
    settings: Settings,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """
    Run comprehensive low Sharpe diagnostics on backtest results.
    
    Analyzes backtest artifacts to explain low Sharpe ratio by decomposing
    performance into signal quality, risk model, constraints, turnover/costs,
    and solver behavior.
    
    Args:
        result: Complete backtest result from BacktestEngineV2.
        returns: Weekly returns DataFrame used in backtest.
        prices: Prices DataFrame used in backtest.
        settings: Configuration settings used in backtest.
        output_dir: Optional directory for saving diagnostic outputs.
                   If None, defaults to outputs/diagnostics/<timestamp>.
    
    Returns:
        Dictionary with diagnostic sections:
        - performance: Basic performance stats and rolling metrics
        - signal_quality: IC, hit rates, edge analysis
        - portfolio_behavior: Concentration, positions, exposure
        - constraints: Binding analysis, violations
        - costs: Turnover and cost drag estimates
        - solver: Feasibility and fallback analysis
        - risk_model: Covariance sanity checks
        - flags: Actionable diagnostic flags
    """
    config = DiagnosticsConfig()
    
    # Check for empty results
    if result.weights_history.empty or len(result.rebalance_records) == 0:
        logger.warning("No rebalance data available for diagnostics")
        return {
            "timestamp": datetime.now().isoformat(),
            "error": "Insufficient data for diagnostics - no rebalances executed",
            "flags": ["NO_REBALANCES_EXECUTED"],
        }
    
    # Initialize output
    diagnostics: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "backtest_period": {
            "start": str(result.weights_history.index.min()),
            "end": str(result.weights_history.index.max()),
            "n_rebalances": len(result.rebalance_records),
        },
        "performance": {},
        "signal_quality": {},
        "portfolio_behavior": {},
        "constraints": {},
        "costs": {},
        "solver": {},
        "risk_model": {},
        "flags": [],
    }
    
    # CSV outputs to save
    csv_outputs: dict[str, pd.DataFrame] = {}
    
    # =========================================================================
    # A) PERFORMANCE DECOMPOSITION
    # =========================================================================
    diagnostics["performance"] = _compute_performance_diagnostics(
        result, returns, config
    )
    
    # =========================================================================
    # B) SIGNAL QUALITY
    # =========================================================================
    signal_diag, ic_series = _compute_signal_quality_diagnostics(
        result, returns, settings, config
    )
    diagnostics["signal_quality"] = signal_diag
    if ic_series is not None:
        csv_outputs["ic_series"] = ic_series
    
    # =========================================================================
    # C) PORTFOLIO CONSTRUCTION BEHAVIOR
    # =========================================================================
    portfolio_diag, turnover_series = _compute_portfolio_behavior_diagnostics(
        result, settings, config
    )
    diagnostics["portfolio_behavior"] = portfolio_diag
    if turnover_series is not None:
        csv_outputs["turnover_series"] = turnover_series
    
    # =========================================================================
    # D) CONSTRAINT ANALYSIS
    # =========================================================================
    constraint_diag, binding_counts = _compute_constraint_diagnostics(
        result, settings, config
    )
    diagnostics["constraints"] = constraint_diag
    if binding_counts is not None:
        csv_outputs["binding_constraints_counts"] = binding_counts
    
    # =========================================================================
    # E) COSTS / FRICTIONS
    # =========================================================================
    diagnostics["costs"] = _compute_cost_diagnostics(
        result, diagnostics["portfolio_behavior"], settings, config
    )
    
    # =========================================================================
    # F) SOLVER / FEASIBILITY
    # =========================================================================
    diagnostics["solver"] = _compute_solver_diagnostics(result, config)
    
    # =========================================================================
    # G) RISK MODEL CHECKS
    # =========================================================================
    diagnostics["risk_model"] = _compute_risk_model_diagnostics(
        result, settings, config
    )
    
    # =========================================================================
    # H) FLAGS (Actionable Conclusions)
    # =========================================================================
    diagnostics["flags"] = _compute_diagnostic_flags(diagnostics, config)
    
    # =========================================================================
    # SAVE OUTPUTS
    # =========================================================================
    if output_dir is None:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path("outputs") / "diagnostics" / run_id
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save JSON report
    report_path = output_dir / "low_sharpe_report.json"
    with open(report_path, "w") as f:
        json.dump(diagnostics, f, indent=2, default=str)
    logger.info(f"Saved low Sharpe diagnostics to {report_path}")
    
    # Save CSV outputs
    for name, df in csv_outputs.items():
        csv_path = output_dir / f"{name}.csv"
        df.to_csv(csv_path)
        logger.info(f"Saved {name} to {csv_path}")
    
    return diagnostics


def _compute_performance_diagnostics(
    result: "BacktestResultV2",
    returns: pd.DataFrame,
    config: DiagnosticsConfig,
) -> dict[str, Any]:
    """Compute performance decomposition diagnostics."""
    metrics = result.metrics
    returns_hist = result.returns_history
    
    if isinstance(returns_hist, pd.DataFrame):
        # Sum across assets for portfolio return
        portfolio_returns = returns_hist.sum(axis=1)
    else:
        portfolio_returns = returns_hist
    
    # Drop NaN
    portfolio_returns = portfolio_returns.dropna()
    
    perf: dict[str, Any] = {
        # From result.metrics
        "sharpe_ratio": metrics.get("sharpe_ratio", np.nan),
        "cagr": metrics.get("annualized_return", np.nan),
        "max_drawdown": metrics.get("max_drawdown", np.nan),
        "sortino_ratio": metrics.get("sortino_ratio", np.nan),
        
        # Weekly stats
        "weekly_mean_return": float(portfolio_returns.mean()) if len(portfolio_returns) > 0 else np.nan,
        "weekly_std": float(portfolio_returns.std()) if len(portfolio_returns) > 0 else np.nan,
        "fraction_positive_weeks": float((portfolio_returns > 0).mean()) if len(portfolio_returns) > 0 else np.nan,
        "best_week": float(portfolio_returns.max()) if len(portfolio_returns) > 0 else np.nan,
        "worst_week": float(portfolio_returns.min()) if len(portfolio_returns) > 0 else np.nan,
        "n_weeks": len(portfolio_returns),
    }
    
    # Rolling 13-week Sharpe
    if len(portfolio_returns) >= 13:
        rolling_sharpe = portfolio_returns.rolling(13).apply(
            lambda x: x.mean() / x.std() * np.sqrt(52) if x.std() > 0 else 0,
            raw=False
        ).dropna()
        perf["rolling_sharpe_13w"] = {
            "min": float(rolling_sharpe.min()),
            "median": float(rolling_sharpe.median()),
            "max": float(rolling_sharpe.max()),
        }
    else:
        perf["rolling_sharpe_13w"] = None
    
    # Benchmark deltas
    if result.benchmark_results:
        perf["benchmark_deltas"] = {}
        for name, bm_result in result.benchmark_results.items():
            if bm_result.metrics:
                delta_sharpe = metrics.get("sharpe_ratio", 0) - bm_result.metrics.get("sharpe_ratio", 0)
                delta_cagr = metrics.get("annualized_return", 0) - bm_result.metrics.get("annualized_return", 0)
                perf["benchmark_deltas"][name] = {
                    "delta_sharpe": delta_sharpe,
                    "delta_cagr": delta_cagr,
                }
    
    return perf


def _compute_signal_quality_diagnostics(
    result: "BacktestResultV2",
    returns: pd.DataFrame,
    settings: Settings,
    config: DiagnosticsConfig,
) -> tuple[dict[str, Any], pd.DataFrame | None]:
    """Compute signal quality diagnostics: IC, hit rate, edge analysis."""
    signal_diag: dict[str, Any] = {}
    ic_records: list[dict[str, Any]] = []
    
    # Use decision_trace_records if available, else rebalance_records
    use_decision_trace = len(result.decision_trace_records) > 0
    
    # Collect forecasts and realized returns per rebalance
    rebal_dates = []
    portfolio_expected = []
    portfolio_realized = []
    mu_values_all: list[float] = []
    sigma_values_all: list[float] = []
    
    if use_decision_trace:
        for record in result.decision_trace_records:
            date = record.date
            rebal_dates.append(date)
            
            # Extract aggregated mu per asset
            mu_by_asset = {}
            sigma_by_asset = {}
            for ticker, forecast in record.aggregated_forecasts.items():
                mu_by_asset[ticker] = forecast.mu
                sigma_by_asset[ticker] = forecast.sigma
                mu_values_all.append(forecast.mu)
                sigma_values_all.append(forecast.sigma)
            
            # Get realized returns for next period
            # Find next date in returns
            future_dates = returns.index[returns.index > date]
            if len(future_dates) == 0:
                continue
            next_date = future_dates[0]
            
            # Cross-sectional IC: rank corr of mu vs realized
            tickers = list(mu_by_asset.keys())
            if len(tickers) >= 3:
                mu_arr = np.array([mu_by_asset.get(t, 0) for t in tickers])
                realized_arr = np.array([returns.loc[next_date, t] if t in returns.columns else 0 for t in tickers])
                
                if not np.all(np.isnan(realized_arr)):
                    try:
                        ic, _ = stats.spearmanr(mu_arr, realized_arr, nan_policy='omit')
                        if not np.isnan(ic):
                            ic_records.append({
                                "date": date,
                                "ic": ic,
                                "n_assets": len(tickers),
                            })
                    except Exception:
                        pass
            
            # Portfolio expected return
            weights = record.new_weights
            expected = sum(mu_by_asset.get(t, 0) * weights.get(t, 0) for t in tickers)
            portfolio_expected.append(expected)
            
            # Portfolio realized return
            realized = record.realized_return
            if realized is not None:
                portfolio_realized.append(realized)
            else:
                # Compute from weights and returns
                if len(future_dates) > 0:
                    realized = sum(returns.loc[next_date, t] * weights.get(t, 0) 
                                  for t in tickers if t in returns.columns)
                    portfolio_realized.append(realized)
                else:
                    portfolio_realized.append(np.nan)
    
    else:
        # Fallback to rebalance_records
        for record in result.rebalance_records:
            date = record.date
            rebal_dates.append(date)
            
            # Get mu from raw_predictions (aggregated)
            # This is harder without aggregated_forecasts - use expected_return as proxy
            portfolio_expected.append(record.expected_return)
            portfolio_realized.append(record.realized_return or np.nan)
            
            # Extract model outputs for mu/sigma
            for model_name, asset_outputs in record.raw_predictions.items():
                for ticker, output in asset_outputs.items():
                    if hasattr(output, 'mu') and hasattr(output, 'sigma'):
                        mu_values_all.append(output.mu)
                        sigma_values_all.append(output.sigma)
    
    # IC statistics
    if ic_records:
        ic_series = pd.DataFrame(ic_records).set_index("date")
        ic_values = ic_series["ic"].dropna()
        signal_diag["ic_stats"] = {
            "mean": float(ic_values.mean()),
            "median": float(ic_values.median()),
            "std": float(ic_values.std()),
            "min": float(ic_values.min()),
            "max": float(ic_values.max()),
            "p25": float(ic_values.quantile(0.25)),
            "p75": float(ic_values.quantile(0.75)),
            "iqr": float(ic_values.quantile(0.75) - ic_values.quantile(0.25)),
            "n_periods": len(ic_values),
        }
    else:
        ic_series = None
        signal_diag["ic_stats"] = None
    
    # Directional hit rate
    if len(portfolio_expected) == len(portfolio_realized) and len(portfolio_expected) > 0:
        expected_arr = np.array(portfolio_expected)
        realized_arr = np.array(portfolio_realized)
        valid_mask = ~np.isnan(expected_arr) & ~np.isnan(realized_arr)
        if valid_mask.sum() > 0:
            expected_sign = np.sign(expected_arr[valid_mask])
            realized_sign = np.sign(realized_arr[valid_mask])
            hit_rate = np.mean(expected_sign == realized_sign)
            signal_diag["directional_hit_rate"] = float(hit_rate)
        else:
            signal_diag["directional_hit_rate"] = None
    else:
        signal_diag["directional_hit_rate"] = None
    
    # Edge vs noise analysis
    if mu_values_all and sigma_values_all:
        mu_abs = np.abs(mu_values_all)
        sigma_arr = np.array(sigma_values_all)
        
        # Filter out zeros/nans
        valid = ~np.isnan(mu_abs) & ~np.isnan(sigma_arr) & (sigma_arr > 0)
        mu_abs = mu_abs[valid]
        sigma_arr = sigma_arr[valid]
        
        if len(mu_abs) > 0:
            signal_diag["edge_vs_noise"] = {
                "mu_abs_mean": float(np.mean(mu_abs)),
                "mu_abs_median": float(np.median(mu_abs)),
                "mu_abs_p90": float(np.percentile(mu_abs, 90)),
                "sigma_mean": float(np.mean(sigma_arr)),
                "sigma_median": float(np.median(sigma_arr)),
                "sigma_p90": float(np.percentile(sigma_arr, 90)),
            }
            
            # Risk-adjusted score = mu / sigma
            risk_adj = mu_abs / sigma_arr
            signal_diag["edge_vs_noise"]["risk_adj_mean"] = float(np.mean(risk_adj))
            signal_diag["edge_vs_noise"]["risk_adj_median"] = float(np.median(risk_adj))
            signal_diag["edge_vs_noise"]["risk_adj_p90"] = float(np.percentile(risk_adj, 90))
        else:
            signal_diag["edge_vs_noise"] = None
    else:
        signal_diag["edge_vs_noise"] = None
    
    # Shrinkage estimation
    shrinkage_k = settings.signals.uncertainty_shrinkage_k
    signal_diag["shrinkage_config"] = {
        "uncertainty_shrinkage_k": shrinkage_k,
    }
    if signal_diag.get("edge_vs_noise"):
        # Approximate shrinkage impact: mu_adj = mu / (1 + k * sigma)
        # If k * median_sigma is large relative to 1, heavy shrinkage
        median_sigma = signal_diag["edge_vs_noise"]["sigma_median"]
        shrinkage_factor = 1 / (1 + shrinkage_k * median_sigma)
        signal_diag["shrinkage_config"]["estimated_shrinkage_factor"] = float(shrinkage_factor)
        signal_diag["shrinkage_config"]["effective_mu_reduction_pct"] = float((1 - shrinkage_factor) * 100)
    
    return signal_diag, ic_series


def _compute_portfolio_behavior_diagnostics(
    result: "BacktestResultV2",
    settings: Settings,
    config: DiagnosticsConfig,
) -> tuple[dict[str, Any], pd.DataFrame | None]:
    """Compute portfolio construction behavior diagnostics."""
    portfolio_diag: dict[str, Any] = {}
    turnover_records: list[dict[str, Any]] = []
    
    weights_hist = result.weights_history
    
    # Turnover series
    turnovers = []
    gross_exposures = []
    net_exposures = []
    herfindahls = []
    top1_weights = []
    top5_sums = []
    active_positions = []
    
    prev_weights = None
    for date in weights_hist.index:
        w = weights_hist.loc[date].values
        
        # Turnover
        if prev_weights is not None:
            turnover = np.sum(np.abs(w - prev_weights))
            turnovers.append(turnover)
            turnover_records.append({
                "date": date,
                "turnover": turnover,
            })
        
        prev_weights = w.copy()
        
        # Exposures
        gross_exposures.append(np.sum(np.abs(w)))
        net_exposures.append(np.sum(w))
        
        # Concentration
        w_abs = np.abs(w)
        herfindahls.append(np.sum(w_abs ** 2))
        sorted_w = np.sort(w_abs)[::-1]
        top1_weights.append(sorted_w[0] if len(sorted_w) > 0 else 0)
        top5_sums.append(np.sum(sorted_w[:5]))
        
        # Active positions
        active_positions.append(np.sum(w_abs > 1e-4))
    
    # Aggregate stats
    portfolio_diag["exposure"] = {
        "avg_gross_exposure": float(np.mean(gross_exposures)),
        "avg_net_exposure": float(np.mean(net_exposures)),
        "std_net_exposure": float(np.std(net_exposures)),
    }
    
    portfolio_diag["concentration"] = {
        "avg_herfindahl": float(np.mean(herfindahls)),
        "avg_top1_weight": float(np.mean(top1_weights)),
        "max_top1_weight": float(np.max(top1_weights)),
        "avg_top5_sum": float(np.mean(top5_sums)),
        "avg_active_positions": float(np.mean(active_positions)),
    }
    
    if turnovers:
        turnover_arr = np.array(turnovers)
        portfolio_diag["turnover"] = {
            "mean": float(np.mean(turnover_arr)),
            "median": float(np.median(turnover_arr)),
            "std": float(np.std(turnover_arr)),
            "min": float(np.min(turnover_arr)),
            "max": float(np.max(turnover_arr)),
            "p90": float(np.percentile(turnover_arr, 90)),
            "turnover_max_limit": settings.constraints.turnover_max,
        }
        
        turnover_series = pd.DataFrame(turnover_records).set_index("date")
    else:
        portfolio_diag["turnover"] = None
        turnover_series = None
    
    return portfolio_diag, turnover_series


def _compute_constraint_diagnostics(
    result: "BacktestResultV2",
    settings: Settings,
    config: DiagnosticsConfig,
) -> tuple[dict[str, Any], pd.DataFrame | None]:
    """Compute constraint binding and violation diagnostics."""
    constraint_diag: dict[str, Any] = {}
    binding_records: list[dict[str, Any]] = []
    
    # Track constraint binding and violations
    total_rebalances = len(result.rebalance_records)
    violation_counts = 0
    binding_counts: dict[str, int] = {}
    total_violations: list[float] = []
    max_violations: list[float] = []
    ex_ante_vols: list[float] = []
    
    # Prefer decision_trace for detailed info
    use_decision_trace = len(result.decision_trace_records) > 0
    
    if use_decision_trace:
        for record in result.decision_trace_records:
            if record.optimizer:
                opt = record.optimizer
                
                # Track ex-ante vol
                ex_ante_vols.append(opt.ex_ante_vol)
                
                # Track violations
                if opt.total_violation > 1e-6:
                    violation_counts += 1
                total_violations.append(opt.total_violation)
                max_violations.append(opt.max_violation)
                
                # Track binding constraints
                for constraint_name in opt.binding_constraints:
                    binding_counts[constraint_name] = binding_counts.get(constraint_name, 0) + 1
    else:
        for record in result.rebalance_records:
            # Check for violations
            if record.constraint_violations:
                violation_counts += 1
            
            # Use expected vol as proxy for ex-ante vol
            ex_ante_vols.append(record.expected_vol)
    
    # Violation stats
    constraint_diag["violations"] = {
        "total_rebalances": total_rebalances,
        "rebalances_with_violations": violation_counts,
        "fraction_violated": violation_counts / total_rebalances if total_rebalances > 0 else 0,
    }
    
    if total_violations:
        constraint_diag["violations"]["avg_total_violation"] = float(np.mean(total_violations))
        constraint_diag["violations"]["max_total_violation"] = float(np.max(total_violations))
    
    if max_violations:
        constraint_diag["violations"]["avg_max_violation"] = float(np.mean(max_violations))
        constraint_diag["violations"]["max_max_violation"] = float(np.max(max_violations))
    
    # Binding counts
    if binding_counts:
        binding_df = pd.DataFrame([
            {"constraint": k, "binding_count": v, "binding_fraction": v / total_rebalances}
            for k, v in binding_counts.items()
        ])
        constraint_diag["binding_constraints"] = binding_counts
        constraint_diag["binding_fractions"] = {
            k: v / total_rebalances for k, v in binding_counts.items()
        }
    else:
        binding_df = None
        constraint_diag["binding_constraints"] = {}
        constraint_diag["binding_fractions"] = {}
    
    # Volatility target analysis
    vol_target = settings.constraints.volatility_target_annual
    if ex_ante_vols:
        ex_ante_arr = np.array(ex_ante_vols)
        within_1pct = np.abs(ex_ante_arr - vol_target) < 0.01
        
        constraint_diag["volatility"] = {
            "target_annual": vol_target,
            "avg_ex_ante_vol": float(np.mean(ex_ante_arr)),
            "std_ex_ante_vol": float(np.std(ex_ante_arr)),
            "min_ex_ante_vol": float(np.min(ex_ante_arr)),
            "max_ex_ante_vol": float(np.max(ex_ante_arr)),
            "fraction_within_1pct_of_target": float(np.mean(within_1pct)),
        }
    else:
        constraint_diag["volatility"] = None
    
    return constraint_diag, binding_df


def _compute_cost_diagnostics(
    result: "BacktestResultV2",
    portfolio_behavior: dict[str, Any],
    settings: Settings,
    config: DiagnosticsConfig,
) -> dict[str, Any]:
    """Compute cost and friction diagnostics."""
    cost_diag: dict[str, Any] = {}
    
    tc_penalty = settings.optimizer.transaction_cost_penalty
    turnover_stats = portfolio_behavior.get("turnover")
    
    cost_diag["transaction_cost_penalty"] = tc_penalty
    
    if turnover_stats:
        # Estimate cost drag = tc_penalty * turnover
        avg_turnover = turnover_stats["mean"]
        median_turnover = turnover_stats["median"]
        p90_turnover = turnover_stats["p90"]
        
        cost_diag["estimated_cost_drag"] = {
            "mean_drag_per_rebal": tc_penalty * avg_turnover,
            "median_drag_per_rebal": tc_penalty * median_turnover,
            "p90_drag_per_rebal": tc_penalty * p90_turnover,
            # Annualize (assume 52 rebalances per year)
            "annualized_drag_mean": tc_penalty * avg_turnover * 52,
            "annualized_drag_median": tc_penalty * median_turnover * 52,
        }
        
        # Turnover analysis vs limits
        turnover_max = settings.constraints.turnover_max
        high_turnover_threshold = turnover_max * 0.8
        n_rebalances = result.returns_history.shape[0] if hasattr(result.returns_history, 'shape') else len(result.returns_history)
        
        # Count high turnover events (from result data)
        if len(result.decision_trace_records) > 0:
            high_turnover_count = sum(
                1 for r in result.decision_trace_records
                if r.optimizer and r.optimizer.turnover > high_turnover_threshold
            )
            cost_diag["high_turnover_events"] = {
                "threshold": high_turnover_threshold,
                "count": high_turnover_count,
                "fraction": high_turnover_count / len(result.decision_trace_records) if result.decision_trace_records else 0,
            }
    else:
        cost_diag["estimated_cost_drag"] = None
        cost_diag["high_turnover_events"] = None
    
    return cost_diag


def _compute_solver_diagnostics(
    result: "BacktestResultV2",
    config: DiagnosticsConfig,
) -> dict[str, Any]:
    """Compute solver and feasibility diagnostics."""
    solver_diag: dict[str, Any] = {}
    
    total_rebalances = len(result.rebalance_records)
    
    # Analyze decision trace for solver info
    if result.decision_trace_records:
        solver_statuses: dict[str, int] = {}
        fallback_count = 0
        optimal_inaccurate_count = 0
        
        for record in result.decision_trace_records:
            if record.optimizer:
                status = record.optimizer.solver_status
                solver_statuses[status] = solver_statuses.get(status, 0) + 1
                
                if record.optimizer.used_fallback:
                    fallback_count += 1
                
                if status == "optimal_inaccurate":
                    optimal_inaccurate_count += 1
        
        n_records = len(result.decision_trace_records)
        solver_diag["solver_status_histogram"] = solver_statuses
        solver_diag["fallback_count"] = fallback_count
        solver_diag["fallback_fraction"] = fallback_count / n_records if n_records > 0 else 0
        solver_diag["optimal_inaccurate_count"] = optimal_inaccurate_count
        solver_diag["optimal_inaccurate_fraction"] = optimal_inaccurate_count / n_records if n_records > 0 else 0
    else:
        solver_diag["solver_status_histogram"] = None
        solver_diag["fallback_count"] = None
        solver_diag["fallback_fraction"] = None
    
    # Check for weight renormalization issues
    weights_hist = result.weights_history
    net_exposure_errors = []
    for date in weights_hist.index:
        w = weights_hist.loc[date].values
        net_exposure_errors.append(np.abs(np.sum(w) - 1.0))
    
    if net_exposure_errors:
        solver_diag["renormalization"] = {
            "mean_net_exposure_error": float(np.mean(net_exposure_errors)),
            "max_net_exposure_error": float(np.max(net_exposure_errors)),
        }
    
    return solver_diag


def _compute_risk_model_diagnostics(
    result: "BacktestResultV2",
    settings: Settings,
    config: DiagnosticsConfig,
) -> dict[str, Any]:
    """Compute risk model (covariance) diagnostics."""
    risk_diag: dict[str, Any] = {}
    
    # Covariance method
    risk_diag["covariance_method"] = settings.risk.covariance_method.value
    risk_diag["ewma_halflife"] = settings.risk.ewma_halflife
    
    # Note: We don't have direct access to covariance matrices here
    # unless stored in decision_trace. Add placeholder for condition numbers.
    risk_diag["note"] = (
        "Covariance condition numbers require instrumentation. "
        "Consider adding cov matrix diagnostics to DecisionTraceRecord."
    )
    
    # Check if config snapshot has risk info
    if result.config_snapshot:
        risk_cfg = result.config_snapshot.get("risk", {})
        if risk_cfg:
            risk_diag["config_snapshot"] = risk_cfg
    
    return risk_diag


def _compute_diagnostic_flags(
    diagnostics: dict[str, Any],
    config: DiagnosticsConfig,
) -> list[str]:
    """Compute actionable diagnostic flags based on thresholds."""
    flags: list[str] = []
    
    # EDGE_TOO_SMALL: median |mu| < ratio * median sigma
    edge_noise = diagnostics.get("signal_quality", {}).get("edge_vs_noise")
    if edge_noise:
        mu_median = edge_noise.get("mu_abs_median", 0)
        sigma_median = edge_noise.get("sigma_median", 1)
        if mu_median < config.edge_too_small_ratio * sigma_median:
            flags.append("EDGE_TOO_SMALL")
    
    # TURNOVER_TOO_HIGH
    turnover = diagnostics.get("portfolio_behavior", {}).get("turnover")
    if turnover:
        avg_turnover = turnover.get("mean", 0)
        p90_turnover = turnover.get("p90", 0)
        turnover_max = turnover.get("turnover_max_limit", 1)
        
        if avg_turnover > config.turnover_high_avg_ratio * turnover_max:
            flags.append("TURNOVER_TOO_HIGH")
        elif p90_turnover > config.turnover_high_p90_ratio * turnover_max:
            flags.append("TURNOVER_P90_EXCEEDS_MAX")
    
    # VOL_CONSTRAINT_BINDING
    vol_info = diagnostics.get("constraints", {}).get("volatility")
    if vol_info:
        binding_fraction = vol_info.get("fraction_within_1pct_of_target", 0)
        if binding_fraction > config.vol_binding_threshold:
            flags.append("VOL_CONSTRAINT_BINDING")
    
    # FALLBACK_FREQUENT
    solver = diagnostics.get("solver", {})
    fallback_frac = solver.get("fallback_fraction", 0)
    if fallback_frac is not None and fallback_frac > config.fallback_high_threshold:
        flags.append("FALLBACK_FREQUENT")
    
    # IC_NEAR_ZERO
    ic_stats = diagnostics.get("signal_quality", {}).get("ic_stats")
    if ic_stats:
        median_ic = abs(ic_stats.get("median", 0))
        iqr = ic_stats.get("iqr", 0)
        if median_ic < config.ic_near_zero_threshold and iqr < config.ic_iqr_small_threshold:
            flags.append("IC_NEAR_ZERO")
    
    # RISK_MODEL_ILL_CONDITIONED (placeholder - needs covariance instrumentation)
    # TODO: Add once covariance condition numbers are tracked
    
    # Check if we're beating benchmarks
    perf = diagnostics.get("performance", {})
    benchmark_deltas = perf.get("benchmark_deltas", {})
    if benchmark_deltas:
        all_negative = all(
            d.get("delta_sharpe", 0) < 0
            for d in benchmark_deltas.values()
        )
        if all_negative:
            flags.append("UNDERPERFORMING_ALL_BENCHMARKS")
    
    # Check hit rate
    hit_rate = diagnostics.get("signal_quality", {}).get("directional_hit_rate")
    if hit_rate is not None and hit_rate < 0.45:
        flags.append("LOW_DIRECTIONAL_ACCURACY")
    
    return flags


# Type hints for imported classes (avoid circular imports)
if False:  # TYPE_CHECKING
    from src.backtest.engine_v2 import BacktestResultV2
