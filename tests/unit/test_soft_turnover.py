"""Unit tests for soft turnover constraint and repair solver."""

import numpy as np
import pytest
from datetime import datetime

from src.config import Settings
from src.optimizer import (
    PortfolioOptimizer,
    ConstraintBuilder,
    ConstraintBuildResult,
    repair_weights,
    RepairResult,
)
from src.optimizer.constraints import ConstraintBuilder
from src.signals import SignalOutput


class TestSoftTurnoverConstraint:
    """Test soft turnover constraint implementation."""
    
    @pytest.fixture
    def settings(self) -> Settings:
        """Create test settings."""
        return Settings(
            universe={"tickers": ["SPY", "QQQ", "GLD", "TLT", "IEF"], "reference_asset": "SPY"},
            constraints={
                "turnover_max": 0.10,  # Very tight turnover limit
                "volatility_target_annual": 0.15,
                "weight_min": 0.0,
                "weight_max": 0.6,
                "gross_leverage_max": 1.5,
            },
            optimizer={
                "slack_penalty_turnover": 50.0,
                "transaction_cost_penalty": 0.001,
            },
        )
    
    @pytest.fixture
    def sigma(self) -> np.ndarray:
        """Create test covariance matrix."""
        # Simple diagonal covariance (weekly)
        vols = np.array([0.02, 0.025, 0.018, 0.022, 0.020])  # Weekly vols
        return np.diag(vols ** 2)
    
    def test_constraint_build_result_has_slack(self, settings):
        """Test that ConstraintBuildResult includes slack variable."""
        import cvxpy as cp
        
        builder = ConstraintBuilder(settings.constraints)
        w = cp.Variable(5)
        prev_weights = np.array([0.5, 0.3, 0.1, 0.05, 0.05])
        
        # Weekly covariance
        Sigma = np.eye(5) * 0.0004
        
        result = builder.build_constraints(
            w=w,
            Sigma=Sigma,
            prev_weights=prev_weights,
            use_soft_turnover=True,
        )
        
        assert isinstance(result, ConstraintBuildResult)
        assert "turnover" in result.slacks
        assert result.slacks["turnover"].is_nonneg()
    
    def test_hard_turnover_still_available(self, settings):
        """Test that hard turnover constraint is still available."""
        import cvxpy as cp
        
        builder = ConstraintBuilder(settings.constraints)
        w = cp.Variable(5)
        prev_weights = np.array([0.2] * 5)
        Sigma = np.eye(5) * 0.0004
        
        result = builder.build_constraints(
            w=w,
            Sigma=Sigma,
            prev_weights=prev_weights,
            use_soft_turnover=False,  # Hard constraint
        )
        
        assert isinstance(result, ConstraintBuildResult)
        assert "turnover" not in result.slacks  # No slack variable
    
    def test_soft_turnover_allows_infeasible_to_become_feasible(self, settings, sigma):
        """Test that soft turnover allows optimization to succeed when hard would fail."""
        # Create previous weights concentrated at bounds
        prev_weights = np.array([0.6, 0.2, 0.2, 0.0, 0.0])
        
        # Create signals that want dramatically different allocation
        signals = SignalOutput(
            mu={"SPY": -0.02, "QQQ": -0.01, "GLD": 0.03, "TLT": 0.04, "IEF": 0.02},
            sigma_model={"SPY": 0.01, "QQQ": 0.01, "GLD": 0.01, "TLT": 0.01, "IEF": 0.01},
            timestamp=datetime.now(),
        )
        
        optimizer = PortfolioOptimizer(settings)
        result = optimizer.optimize(
            signals=signals,
            Sigma=sigma,
            prev_weights=prev_weights,
        )
        
        # Should succeed (not fall back to equal weight)
        assert result.status in ["optimal", "optimal_inaccurate", "repaired_optimal"]
        
        # Should have used slack (turnover > 0.10)
        if "slack_used" in result.diagnostics:
            if result.diagnostics["slack_used"]:
                assert "turnover" in result.diagnostics["slack_used"]
    
    def test_slack_is_minimal_when_not_needed(self, settings, sigma):
        """Test that slack is near zero when turnover constraint is not binding."""
        # Create previous weights close to optimal
        prev_weights = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
        
        # Create signals that want small adjustments
        signals = SignalOutput(
            mu={"SPY": 0.001, "QQQ": 0.001, "GLD": 0.001, "TLT": 0.001, "IEF": 0.001},
            sigma_model={"SPY": 0.01, "QQQ": 0.01, "GLD": 0.01, "TLT": 0.01, "IEF": 0.01},
            timestamp=datetime.now(),
        )
        
        optimizer = PortfolioOptimizer(settings)
        result = optimizer.optimize(
            signals=signals,
            Sigma=sigma,
            prev_weights=prev_weights,
        )
        
        assert result.success
        
        # Slack should be zero or very small
        slack_used = result.diagnostics.get("slack_used", {})
        if "turnover" in slack_used:
            assert slack_used["turnover"] < 0.01  # Very small slack


class TestRepairSolver:
    """Test repair/projection solver."""
    
    @pytest.fixture
    def settings(self) -> Settings:
        """Create test settings."""
        return Settings(
            universe={"tickers": ["SPY", "QQQ", "GLD", "TLT", "IEF"], "reference_asset": "SPY"},
            constraints={
                "turnover_max": 0.25,
                "volatility_target_annual": 0.10,
                "weight_min": 0.0,
                "weight_max": 0.5,
                "gross_leverage_max": 1.2,
            },
        )
    
    @pytest.fixture
    def sigma(self) -> np.ndarray:
        """Create test covariance matrix."""
        vols = np.array([0.02, 0.025, 0.018, 0.022, 0.020])
        return np.diag(vols ** 2)
    
    def test_repair_returns_feasible_weights(self, settings, sigma):
        """Test repair solver returns feasible weights."""
        prev_weights = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
        
        result = repair_weights(
            prev_weights=prev_weights,
            Sigma=sigma,
            settings=settings,
        )
        
        assert isinstance(result, RepairResult)
        assert result.success
        assert len(result.weights) == 5
        
        # Check constraints
        assert abs(np.sum(result.weights) - 1.0) < 1e-4  # Net exposure
        assert np.all(result.weights >= -1e-4)  # Non-negative
        assert np.all(result.weights <= 0.5 + 1e-4)  # Max weight
    
    def test_repair_works_without_prev_weights(self, settings, sigma):
        """Test repair works when prev_weights is None."""
        result = repair_weights(
            prev_weights=None,
            Sigma=sigma,
            settings=settings,
        )
        
        assert result.success
        # Should use equal weight as reference
        assert len(result.weights) == 5
    
    def test_repair_projects_to_closest_feasible(self, settings, sigma):
        """Test repair finds closest feasible point."""
        # Start with infeasible weights (violate bounds)
        infeasible_weights = np.array([0.7, 0.2, 0.1, 0.0, 0.0])  # 0.7 > 0.5 max
        
        result = repair_weights(
            prev_weights=None,
            Sigma=sigma,
            settings=settings,
            reference_weights=infeasible_weights,
        )
        
        assert result.success
        # Max weight should be capped at 0.5
        assert np.max(result.weights) <= 0.5 + 1e-4
    
    def test_repair_respects_volatility_constraint(self, settings, sigma):
        """Test repair solver respects volatility constraint."""
        prev_weights = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
        
        result = repair_weights(
            prev_weights=prev_weights,
            Sigma=sigma,
            settings=settings,
        )
        
        assert result.success
        
        # Check volatility
        weekly_vol = np.sqrt(result.weights @ sigma @ result.weights)
        annual_vol = weekly_vol * np.sqrt(52)
        
        # Should be at or below target
        assert annual_vol <= settings.constraints.volatility_target_annual + 1e-4
    
    def test_repair_with_scenario_constraints(self, settings, sigma):
        """Test repair with stress scenario constraints."""
        prev_weights = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
        
        # Create stress scenarios
        scenario_returns = np.array([
            [-0.10, -0.08, -0.05, -0.03, -0.02],  # Equity crash
            [-0.02, -0.01, 0.02, 0.05, 0.03],     # Mixed
        ])
        
        result = repair_weights(
            prev_weights=prev_weights,
            Sigma=sigma,
            settings=settings,
            scenario_returns=scenario_returns,
        )
        
        assert result.success
        
        # Check scenario floor
        for scenario in scenario_returns:
            scenario_ret = scenario @ result.weights
            assert scenario_ret >= settings.constraints.scenario_floor - 1e-4


class TestOptimizerIntegration:
    """Integration tests for optimizer with soft constraints and repair."""
    
    @pytest.fixture
    def settings(self) -> Settings:
        """Create test settings."""
        return Settings(
            universe={"tickers": ["SPY", "QQQ", "GLD", "TLT", "IEF"]},
            constraints={
                "turnover_max": 0.15,
                "volatility_target_annual": 0.10,
                "weight_min": 0.0,
                "weight_max": 0.5,
                "gross_leverage_max": 1.2,
            },
            optimizer={
                "slack_penalty_turnover": 50.0,
            },
        )
    
    @pytest.fixture
    def sigma(self) -> np.ndarray:
        """Create realistic covariance matrix."""
        # Correlated assets (weekly covariance)
        vols = np.array([0.020, 0.025, 0.015, 0.012, 0.008])
        corr = np.array([
            [1.0, 0.8, -0.1, -0.3, -0.2],
            [0.8, 1.0, -0.1, -0.3, -0.2],
            [-0.1, -0.1, 1.0, 0.2, 0.1],
            [-0.3, -0.3, 0.2, 1.0, 0.8],
            [-0.2, -0.2, 0.1, 0.8, 1.0],
        ])
        D = np.diag(vols)
        return D @ corr @ D
    
    def test_optimizer_no_fallback_on_tight_turnover(self, settings, sigma):
        """Test optimizer uses slack rather than fallback on tight turnover."""
        # Very concentrated previous weights
        prev_weights = np.array([0.5, 0.3, 0.1, 0.05, 0.05])
        
        # Signals want to flip to different assets
        signals = SignalOutput(
            mu={"SPY": -0.01, "QQQ": -0.01, "GLD": 0.02, "TLT": 0.02, "IEF": 0.01},
            sigma_model={t: 0.01 for t in settings.universe.tickers},
            timestamp=datetime.now(),
        )
        
        optimizer = PortfolioOptimizer(settings)
        result = optimizer.optimize(
            signals=signals,
            Sigma=sigma,
            prev_weights=prev_weights,
        )
        
        # Should NOT use equal-weight fallback
        assert result.diagnostics.get("used_fallback", True) is False
        
        # Status should indicate success (possibly with repair)
        assert result.status not in ["failed", "infeasible"]
    
    def test_diagnostics_include_slack_info(self, settings, sigma):
        """Test diagnostics include slack usage information."""
        prev_weights = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
        
        signals = SignalOutput(
            mu={t: 0.001 for t in settings.universe.tickers},
            sigma_model={t: 0.01 for t in settings.universe.tickers},
            timestamp=datetime.now(),
        )
        
        optimizer = PortfolioOptimizer(settings)
        result = optimizer.optimize(
            signals=signals,
            Sigma=sigma,
            prev_weights=prev_weights,
        )
        
        # Diagnostics should include slack info
        assert "slack_used" in result.diagnostics
        assert "was_repaired" in result.diagnostics
        assert "n_constraint_violations" in result.diagnostics
    
    def test_weights_sum_to_one(self, settings, sigma):
        """Test final weights always sum to net exposure."""
        prev_weights = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
        
        signals = SignalOutput(
            mu={"SPY": 0.02, "QQQ": 0.01, "GLD": 0.005, "TLT": 0.003, "IEF": 0.002},
            sigma_model={t: 0.01 for t in settings.universe.tickers},
            timestamp=datetime.now(),
        )
        
        optimizer = PortfolioOptimizer(settings)
        result = optimizer.optimize(
            signals=signals,
            Sigma=sigma,
            prev_weights=prev_weights,
        )
        
        weights_array = result.to_array(settings.universe.tickers)
        assert abs(np.sum(weights_array) - 1.0) < 1e-4


if __name__ == "__main__":
    """Run tests with pytest."""
    pytest.main([__file__, "-v", "--tb=short"])
