"""Unit tests for low Sharpe diagnostics module."""

import numpy as np
import pandas as pd
import pytest
from datetime import datetime
from unittest.mock import Mock, MagicMock
from dataclasses import dataclass, field

from src.backtest.diagnostics.low_sharpe import (
    DiagnosticsConfig,
    run_low_sharpe_diagnostics,
    _compute_performance_diagnostics,
    _compute_diagnostic_flags,
)


@dataclass
class MockOptimizerTrace:
    """Mock optimizer trace for testing."""
    solver_status: str = "optimal"
    used_fallback: bool = False
    turnover: float = 0.1
    gross_exposure: float = 1.0
    net_exposure: float = 1.0
    ex_ante_vol: float = 0.10
    binding_constraints: list = field(default_factory=list)
    constraint_violations: dict = field(default_factory=dict)
    total_violation: float = 0.0
    max_violation: float = 0.0


@dataclass
class MockAssetForecast:
    """Mock asset forecast for testing."""
    mu: float = 0.001
    sigma: float = 0.02
    model_weights: dict = field(default_factory=dict)


@dataclass
class MockDecisionTraceRecord:
    """Mock decision trace record for testing."""
    date: pd.Timestamp = None
    tickers: list = field(default_factory=list)
    prices_snapshot: dict = field(default_factory=dict)
    returns_snapshot: dict = field(default_factory=dict)
    prev_weights: dict = field(default_factory=dict)
    new_weights: dict = field(default_factory=dict)
    raw_forecasts: dict = field(default_factory=dict)
    calibration_factors: dict = field(default_factory=dict)
    aggregated_forecasts: dict = field(default_factory=dict)
    optimizer: MockOptimizerTrace = None
    stress_test: dict = None
    regime_state: dict = None
    shift_state: dict = None
    realized_return: float = None


@dataclass
class MockRebalanceRecord:
    """Mock rebalance record for testing."""
    date: pd.Timestamp = None
    weights: dict = field(default_factory=dict)
    expected_return: float = 0.0
    expected_vol: float = 0.10
    realized_return: float = None
    raw_predictions: dict = field(default_factory=dict)
    calibration_state: dict = None
    aggregator_weights: dict = field(default_factory=dict)
    constraint_violations: list = field(default_factory=list)
    stress_test_passed: bool = True


@dataclass
class MockBacktestResultV2:
    """Mock backtest result for testing."""
    weights_history: pd.DataFrame = None
    returns_history: pd.DataFrame = None
    metrics: dict = field(default_factory=dict)
    rebalance_records: list = field(default_factory=list)
    decision_trace_records: list = field(default_factory=list)
    benchmark_results: dict = field(default_factory=dict)
    calibration_summary: dict = field(default_factory=dict)
    aggregator_weight_summary: dict = field(default_factory=dict)
    total_constraint_violations: int = 0
    max_violation_magnitude: float = 0.0
    config_snapshot: dict = field(default_factory=dict)


class TestDiagnosticsConfig:
    """Test DiagnosticsConfig defaults."""
    
    def test_default_values(self):
        config = DiagnosticsConfig()
        assert config.edge_too_small_ratio == 0.1
        assert config.turnover_high_avg_ratio == 0.5
        assert config.vol_binding_threshold == 0.50
        assert config.fallback_high_threshold == 0.05
        assert config.condition_number_high == 1e6
        assert config.ic_near_zero_threshold == 0.05
    
    def test_custom_values(self):
        config = DiagnosticsConfig(edge_too_small_ratio=0.2, ic_near_zero_threshold=0.1)
        assert config.edge_too_small_ratio == 0.2
        assert config.ic_near_zero_threshold == 0.1


class TestDiagnosticFlags:
    """Test diagnostic flag computation."""
    
    def test_edge_too_small_flag(self):
        """Test EDGE_TOO_SMALL flag is raised when mu << sigma."""
        config = DiagnosticsConfig(edge_too_small_ratio=0.1)
        
        diagnostics = {
            "signal_quality": {
                "edge_vs_noise": {
                    "mu_abs_median": 0.005,  # Small edge
                    "sigma_median": 0.10,    # Large uncertainty
                }
            },
            "portfolio_behavior": {"turnover": None},
            "constraints": {"volatility": None},
            "solver": {"fallback_fraction": 0},
            "performance": {},
        }
        
        flags = _compute_diagnostic_flags(diagnostics, config)
        assert "EDGE_TOO_SMALL" in flags
    
    def test_turnover_too_high_flag(self):
        """Test TURNOVER_TOO_HIGH flag is raised on excessive turnover."""
        config = DiagnosticsConfig(turnover_high_avg_ratio=0.5)
        
        diagnostics = {
            "signal_quality": {"edge_vs_noise": None},
            "portfolio_behavior": {
                "turnover": {
                    "mean": 0.20,        # High average turnover
                    "p90": 0.30,
                    "turnover_max_limit": 0.25,
                }
            },
            "constraints": {"volatility": None},
            "solver": {"fallback_fraction": 0},
            "performance": {},
        }
        
        flags = _compute_diagnostic_flags(diagnostics, config)
        assert "TURNOVER_TOO_HIGH" in flags
    
    def test_vol_constraint_binding_flag(self):
        """Test VOL_CONSTRAINT_BINDING flag when vol target is hit frequently."""
        config = DiagnosticsConfig(vol_binding_threshold=0.5)
        
        diagnostics = {
            "signal_quality": {"edge_vs_noise": None, "ic_stats": None},
            "portfolio_behavior": {"turnover": None},
            "constraints": {
                "volatility": {
                    "fraction_within_1pct_of_target": 0.80,  # Often binding
                }
            },
            "solver": {"fallback_fraction": 0},
            "performance": {},
        }
        
        flags = _compute_diagnostic_flags(diagnostics, config)
        assert "VOL_CONSTRAINT_BINDING" in flags
    
    def test_fallback_frequent_flag(self):
        """Test FALLBACK_FREQUENT flag when fallbacks are common."""
        config = DiagnosticsConfig(fallback_high_threshold=0.05)
        
        diagnostics = {
            "signal_quality": {"edge_vs_noise": None, "ic_stats": None},
            "portfolio_behavior": {"turnover": None},
            "constraints": {"volatility": None},
            "solver": {"fallback_fraction": 0.10},  # 10% fallbacks
            "performance": {},
        }
        
        flags = _compute_diagnostic_flags(diagnostics, config)
        assert "FALLBACK_FREQUENT" in flags
    
    def test_ic_near_zero_flag(self):
        """Test IC_NEAR_ZERO flag when signal has no predictive power."""
        config = DiagnosticsConfig(ic_near_zero_threshold=0.05, ic_iqr_small_threshold=0.1)
        
        diagnostics = {
            "signal_quality": {
                "edge_vs_noise": None,
                "ic_stats": {
                    "median": 0.01,  # Near zero IC
                    "iqr": 0.05,     # Small variance
                }
            },
            "portfolio_behavior": {"turnover": None},
            "constraints": {"volatility": None},
            "solver": {"fallback_fraction": 0},
            "performance": {},
        }
        
        flags = _compute_diagnostic_flags(diagnostics, config)
        assert "IC_NEAR_ZERO" in flags
    
    def test_no_flags_on_healthy_diagnostics(self):
        """Test no flags are raised when everything looks healthy."""
        config = DiagnosticsConfig()
        
        diagnostics = {
            "signal_quality": {
                "edge_vs_noise": {
                    "mu_abs_median": 0.02,
                    "sigma_median": 0.05,
                },
                "ic_stats": {
                    "median": 0.15,
                    "iqr": 0.20,
                },
                "directional_hit_rate": 0.55,
            },
            "portfolio_behavior": {
                "turnover": {
                    "mean": 0.08,
                    "p90": 0.15,
                    "turnover_max_limit": 0.25,
                }
            },
            "constraints": {
                "volatility": {
                    "fraction_within_1pct_of_target": 0.30,
                }
            },
            "solver": {"fallback_fraction": 0.01},
            "performance": {
                "benchmark_deltas": {
                    "equal_weight": {"delta_sharpe": 0.2}
                }
            },
        }
        
        flags = _compute_diagnostic_flags(diagnostics, config)
        assert len(flags) == 0


class TestEmptyResults:
    """Test handling of empty/insufficient results."""
    
    def test_empty_weights_history(self):
        """Test diagnostics gracefully handles empty weights."""
        result = MockBacktestResultV2(
            weights_history=pd.DataFrame(),
            returns_history=pd.DataFrame(),
            metrics={},
            rebalance_records=[],
        )
        
        # Create mock settings
        settings = MagicMock()
        settings.constraints.turnover_max = 0.25
        settings.constraints.volatility_target_annual = 0.10
        settings.optimizer.transaction_cost_penalty = 0.001
        settings.signals.uncertainty_shrinkage_k = 1.0
        settings.risk.covariance_method.value = "shrinkage"
        settings.risk.ewma_halflife = 12
        
        returns = pd.DataFrame()
        prices = pd.DataFrame()
        
        # Should return early without error
        result = run_low_sharpe_diagnostics(result, returns, prices, settings)
        assert "error" in result
        assert "NO_REBALANCES_EXECUTED" in result["flags"]


class TestPerformanceDiagnostics:
    """Test performance diagnostics computation."""
    
    def test_computes_weekly_stats(self):
        """Test weekly stats are computed correctly."""
        config = DiagnosticsConfig()
        
        # Create mock result with realistic returns
        dates = pd.date_range("2023-01-01", periods=20, freq="W")
        returns = pd.Series(np.random.randn(20) * 0.02, index=dates)
        
        result = MockBacktestResultV2(
            weights_history=pd.DataFrame({"SPY": [0.5] * 20, "QQQ": [0.5] * 20}, index=dates),
            returns_history=returns,
            metrics={
                "sharpe_ratio": 0.5,
                "annualized_return": 0.08,
                "max_drawdown": -0.10,
            },
        )
        
        raw_returns = pd.DataFrame({"SPY": returns * 0.5, "QQQ": returns * 0.5}, index=dates)
        
        perf = _compute_performance_diagnostics(result, raw_returns, config)
        
        assert "sharpe_ratio" in perf
        assert "weekly_mean_return" in perf
        assert "weekly_std" in perf
        assert "fraction_positive_weeks" in perf
        assert perf["n_weeks"] == 20
