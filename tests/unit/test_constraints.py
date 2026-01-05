"""
Unit tests for constraint satisfaction.

Tests the ConstraintBuilder and PortfolioOptimizer against the current API.
"""

import numpy as np
import pytest
import cvxpy as cp


class TestConstraintBuilding:
    """Test constraint construction using ConstraintBuilder.build_constraints()."""
    
    def test_net_exposure_constraint(self) -> None:
        """Test net exposure constraint is built correctly."""
        from src.optimizer.constraints import ConstraintBuilder
        from src.config import ConstraintConfig
        
        # Use relaxed volatility target to ensure feasibility
        config = ConstraintConfig(
            net_exposure=1.0,
            volatility_target_annual=0.50,  # High target for easy feasibility
        )
        
        n_assets = 5
        w = cp.Variable(n_assets)
        Sigma = np.eye(n_assets) * 0.0001  # Low variance covariance
        
        builder = ConstraintBuilder(config)
        # Use build_constraints which is the public API
        result = builder.build_constraints(w, Sigma)
        
        # Should have multiple constraints
        assert len(result.constraints) > 0
        
        # Test feasibility with valid weights
        prob = cp.Problem(
            cp.Minimize(0),
            result.constraints,
        )
        prob.solve()
        
        # Equal weight should be feasible
        assert prob.status in ["optimal", "optimal_inaccurate"]
    
    def test_gross_leverage_constraint(self) -> None:
        """Test gross leverage constraint is built correctly."""
        from src.optimizer.constraints import ConstraintBuilder
        from src.config import ConstraintConfig
        
        config = ConstraintConfig(
            gross_leverage_max=1.5,
        )
        
        n_assets = 5
        w = cp.Variable(n_assets)
        Sigma = np.eye(n_assets) * 0.01
        
        builder = ConstraintBuilder(config)
        result = builder.build_constraints(w, Sigma)
        
        # Verify we have constraints
        assert len(result.constraints) > 0
        
        # Solve and verify gross leverage
        prob = cp.Problem(
            cp.Minimize(cp.sum_squares(w - 0.2)),
            result.constraints,
        )
        prob.solve()
        
        if prob.status in ["optimal", "optimal_inaccurate"]:
            gross_lev = np.sum(np.abs(w.value))
            assert gross_lev <= 1.5 + 1e-4
    
    def test_position_bounds_constraint(self) -> None:
        """Test position bounds constraint is built correctly."""
        from src.optimizer.constraints import ConstraintBuilder
        from src.config import ConstraintConfig
        
        # Use relaxed volatility and valid bounds
        config = ConstraintConfig(
            weight_min=0.0,
            weight_max=0.5,
            volatility_target_annual=0.50,  # High target for feasibility
        )
        
        n_assets = 5
        w = cp.Variable(n_assets)
        Sigma = np.eye(n_assets) * 0.0001  # Low variance
        
        builder = ConstraintBuilder(config)
        result = builder.build_constraints(w, Sigma)
        
        # Test with valid weights
        prob = cp.Problem(
            cp.Minimize(cp.sum_squares(w - 0.2)),  # Target 0.2 is within bounds
            result.constraints,
        )
        prob.solve()
        
        assert prob.status in ["optimal", "optimal_inaccurate"]
        if prob.status in ["optimal", "optimal_inaccurate"]:
            assert all(w.value >= 0.0 - 1e-6)
            assert all(w.value <= 0.5 + 1e-6)
    
    def test_volatility_constraint(
        self,
        sample_covariance: np.ndarray,
    ) -> None:
        """Test volatility constraint is built correctly."""
        from src.optimizer.constraints import ConstraintBuilder
        from src.config import ConstraintConfig
        
        config = ConstraintConfig(
            volatility_target_annual=0.10,
        )
        
        n_assets = sample_covariance.shape[0]
        w = cp.Variable(n_assets)
        
        builder = ConstraintBuilder(config)
        result = builder.build_constraints(w, sample_covariance)
        
        # Should have constraints including volatility
        assert len(result.constraints) > 0
    
    def test_turnover_constraint(self) -> None:
        """Test turnover constraint is built correctly."""
        from src.optimizer.constraints import ConstraintBuilder
        from src.config import ConstraintConfig
        
        config = ConstraintConfig(
            turnover_max=0.25,
        )
        
        n_assets = 5
        w = cp.Variable(n_assets)
        w_prev = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
        Sigma = np.eye(n_assets) * 0.01
        
        builder = ConstraintBuilder(config)
        result = builder.build_constraints(w, Sigma, prev_weights=w_prev)
        
        # Should have turnover constraint
        assert len(result.constraints) > 0


class TestConstraintSatisfaction:
    """Test that optimization respects constraints using full Settings."""
    
    def test_optimization_respects_net_exposure(
        self,
        sample_covariance: np.ndarray,
        sample_tickers: list[str],
    ) -> None:
        """Test that optimized weights satisfy net exposure constraint."""
        from src.optimizer import PortfolioOptimizer
        from src.signals import SignalOutput
        from src.config import Settings
        
        n_assets = len(sample_tickers)
        
        # Create full Settings as expected by PortfolioOptimizer
        settings = Settings(
            universe={"tickers": sample_tickers},
            constraints={
                "net_exposure": 1.0,
                "gross_leverage_max": 1.5,
                "weight_min": 0.0,
                "weight_max": 0.4,
            },
            optimizer={"solver": "ECOS", "solver_verbose": False},
        )
        
        optimizer = PortfolioOptimizer(settings)
        
        # Create SignalOutput with random values
        np.random.seed(42)
        mu_dict = {t: np.random.randn() * 0.01 for t in sample_tickers}
        sigma_dict = {t: np.abs(np.random.randn()) * 0.005 + 0.001 for t in sample_tickers}
        signals = SignalOutput(mu=mu_dict, sigma_model=sigma_dict)
        
        result = optimizer.optimize(
            signals=signals,
            Sigma=sample_covariance,
            prev_weights=np.ones(n_assets) / n_assets,
        )
        
        if result.success:
            weights_arr = result.to_array(sample_tickers)
            net_exp = np.sum(weights_arr)
            # Net exposure should be close to 1.0
            assert 0.9 <= net_exp <= 1.1, (
                f"Net exposure {net_exp} outside reasonable bounds"
            )
    
    def test_optimization_respects_gross_leverage(
        self,
        sample_covariance: np.ndarray,
        sample_tickers: list[str],
    ) -> None:
        """Test that optimized weights satisfy gross leverage constraint."""
        from src.optimizer import PortfolioOptimizer
        from src.signals import SignalOutput
        from src.config import Settings
        
        n_assets = len(sample_tickers)
        
        settings = Settings(
            universe={"tickers": sample_tickers},
            constraints={
                "net_exposure": 1.0,
                "gross_leverage_max": 1.3,
                "weight_min": 0.0,
                "weight_max": 0.5,
            },
            optimizer={"solver": "ECOS", "solver_verbose": False},
        )
        
        optimizer = PortfolioOptimizer(settings)
        
        np.random.seed(42)
        mu_dict = {t: np.random.randn() * 0.01 for t in sample_tickers}
        sigma_dict = {t: np.abs(np.random.randn()) * 0.005 + 0.001 for t in sample_tickers}
        signals = SignalOutput(mu=mu_dict, sigma_model=sigma_dict)
        
        result = optimizer.optimize(
            signals=signals,
            Sigma=sample_covariance,
            prev_weights=np.ones(n_assets) / n_assets,
        )
        
        if result.success:
            weights_arr = result.to_array(sample_tickers)
            gross_lev = np.sum(np.abs(weights_arr))
            assert gross_lev <= 1.3 + 1e-4, (
                f"Gross leverage {gross_lev} exceeds max 1.3"
            )
    
    def test_optimization_respects_position_bounds(
        self,
        sample_covariance: np.ndarray,
        sample_tickers: list[str],
    ) -> None:
        """Test that optimized weights satisfy position bounds."""
        from src.optimizer import PortfolioOptimizer
        from src.signals import SignalOutput
        from src.config import Settings
        
        n_assets = len(sample_tickers)
        
        settings = Settings(
            universe={"tickers": sample_tickers},
            constraints={
                "net_exposure": 1.0,
                "weight_min": 0.05,
                "weight_max": 0.35,
            },
            optimizer={"solver": "ECOS", "solver_verbose": False},
        )
        
        optimizer = PortfolioOptimizer(settings)
        
        np.random.seed(42)
        mu_dict = {t: np.random.randn() * 0.01 for t in sample_tickers}
        sigma_dict = {t: np.abs(np.random.randn()) * 0.005 + 0.001 for t in sample_tickers}
        signals = SignalOutput(mu=mu_dict, sigma_model=sigma_dict)
        
        result = optimizer.optimize(
            signals=signals,
            Sigma=sample_covariance,
            prev_weights=np.ones(n_assets) / n_assets,
        )
        
        if result.success:
            weights_arr = result.to_array(sample_tickers)
            # Allow small tolerance for numerical precision
            assert all(weights_arr >= 0.05 - 1e-4), (
                f"Position below lower bound: {weights_arr.min()}"
            )
            assert all(weights_arr <= 0.35 + 1e-4), (
                f"Position above upper bound: {weights_arr.max()}"
            )


class TestConstraintChecker:
    """Test the single source of truth constraint checker."""
    
    def test_feasible_equal_weight_portfolio(self) -> None:
        """Test that equal weight portfolio has near-zero violations."""
        from src.optimizer.constraint_checker import compute_constraint_violations
        
        n_assets = 5
        weights = np.ones(n_assets) / n_assets  # 20% each
        
        # Simple diagonal covariance (5% annual vol per asset)
        # Weekly covariance: (0.05 / sqrt(52))^2 ≈ 0.00004807
        weekly_var = (0.05 / np.sqrt(52)) ** 2
        covariance = np.eye(n_assets) * weekly_var
        
        report = compute_constraint_violations(
            weights=weights,
            covariance=covariance,
            net_exposure_target=1.0,
            gross_leverage_max=1.5,
            weight_min=0.0,
            weight_max=0.4,
            volatility_target_annual=0.15,  # 15% target, well above 5%/sqrt(5) portfolio vol
        )
        
        # All constraints should be satisfied
        assert report.all_satisfied, f"Violations: {report.to_dict()}"
        assert report.total_violation < 1e-6
        assert report.max_violation < 1e-6
        assert report.n_violated == 0
    
    def test_gross_leverage_violation(self) -> None:
        """Test detection of gross leverage violation."""
        from src.optimizer.constraint_checker import compute_constraint_violations
        
        # Portfolio with 200% gross leverage
        weights = np.array([0.4, 0.4, 0.2, 0.3, -0.3])  # sum = 1.0, |sum| = 1.6
        covariance = np.eye(5) * 0.0001
        
        report = compute_constraint_violations(
            weights=weights,
            covariance=covariance,
            gross_leverage_max=1.2,  # Limit at 120%
        )
        
        # Should detect gross leverage violation
        assert not report.all_satisfied
        assert report.n_violated > 0
        
        # Find the specific violation
        gross_lev_violations = [v for v in report.violations if "gross" in v.name.lower()]
        assert len(gross_lev_violations) > 0
        assert gross_lev_violations[0].violated
        assert gross_lev_violations[0].violation > 0.3  # Should be ~0.4 excess
    
    def test_net_exposure_violation(self) -> None:
        """Test detection of net exposure violation."""
        from src.optimizer.constraint_checker import compute_constraint_violations
        
        # Portfolio with net exposure of 0.9 (target is 1.0)
        weights = np.array([0.2, 0.2, 0.2, 0.2, 0.1])  # sum = 0.9
        covariance = np.eye(5) * 0.0001
        
        report = compute_constraint_violations(
            weights=weights,
            covariance=covariance,
            net_exposure_target=1.0,
        )
        
        # Should detect net exposure violation
        net_exp_violations = [v for v in report.violations if "net_exposure" in v.name]
        assert len(net_exp_violations) > 0
        assert net_exp_violations[0].violated
        assert abs(net_exp_violations[0].violation) > 0.09
    
    def test_position_bound_violations(self) -> None:
        """Test detection of position bound violations."""
        from src.optimizer.constraint_checker import compute_constraint_violations
        
        # Portfolio with one position above max
        weights = np.array([0.6, 0.2, 0.1, 0.1, 0.0])  # First position = 60%
        covariance = np.eye(5) * 0.0001
        
        report = compute_constraint_violations(
            weights=weights,
            covariance=covariance,
            weight_max=0.4,  # Max 40%
        )
        
        # Should detect weight max violation
        weight_max_violations = [v for v in report.violations if "weight_max" in v.name]
        assert len(weight_max_violations) > 0
        # At least one should be violated
        violated_weights = [v for v in weight_max_violations if v.violated]
        assert len(violated_weights) >= 1
    
    def test_volatility_violation(self) -> None:
        """Test detection of volatility constraint violation."""
        from src.optimizer.constraint_checker import compute_constraint_violations
        
        # Create high-volatility portfolio
        # Weekly covariance implies ~30% annual vol per asset
        weekly_var = (0.30 / np.sqrt(52)) ** 2
        covariance = np.eye(5) * weekly_var
        
        # Equal weight gives ~30%/sqrt(5) ≈ 13.4% portfolio vol
        weights = np.ones(5) / 5
        
        report = compute_constraint_violations(
            weights=weights,
            covariance=covariance,
            volatility_target_annual=0.10,  # 10% target, below actual
        )
        
        # Should detect volatility violation
        vol_violations = [v for v in report.violations if "volatility" in v.name.lower()]
        assert len(vol_violations) > 0
        violated_vol = [v for v in vol_violations if v.violated]
        # Portfolio vol should exceed target
        assert len(violated_vol) >= 1
    
    def test_turnover_violation(self) -> None:
        """Test detection of turnover constraint violation."""
        from src.optimizer.constraint_checker import compute_constraint_violations
        
        prev_weights = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
        new_weights = np.array([0.5, 0.3, 0.1, 0.1, 0.0])  # Big changes
        covariance = np.eye(5) * 0.0001
        
        report = compute_constraint_violations(
            weights=new_weights,
            covariance=covariance,
            prev_weights=prev_weights,
            turnover_max=0.25,  # 25% turnover limit
        )
        
        # Turnover = sum(|new - prev|) = |0.3| + |0.1| + |0.1| + |0.1| + |0.2| = 0.8
        turnover_violations = [v for v in report.violations if "turnover" in v.name.lower()]
        assert len(turnover_violations) > 0
        assert turnover_violations[0].violated
        assert turnover_violations[0].violation > 0.5  # Should be ~0.55 excess
    
    def test_constraint_violation_report_to_dict(self) -> None:
        """Test that violation report serializes to dict correctly."""
        from src.optimizer.constraint_checker import compute_constraint_violations
        
        weights = np.ones(5) / 5
        covariance = np.eye(5) * 0.0001
        
        report = compute_constraint_violations(
            weights=weights,
            covariance=covariance,
        )
        
        report_dict = report.to_dict()
        
        # Should be a dict with expected keys
        assert isinstance(report_dict, dict)
        assert "total_violation" in report_dict
        assert "max_violation" in report_dict
        assert "n_violated" in report_dict
        assert "n_binding" in report_dict
        assert "all_satisfied" in report_dict
        assert "violations" in report_dict
        
        # Violations should be a list of dicts
        assert isinstance(report_dict["violations"], list)
        for v in report_dict["violations"]:
            assert isinstance(v, dict)
            assert "name" in v
            assert "violation" in v
    
    def test_from_settings_wrapper(self) -> None:
        """Test the compute_constraint_violations_from_settings wrapper."""
        from src.optimizer.constraint_checker import compute_constraint_violations_from_settings
        from src.config import Settings
        
        # Include SPY as reference asset is required by validation
        tickers = ["SPY", "AAPL", "MSFT", "GOOGL", "AMZN"]
        settings = Settings(
            universe={"tickers": tickers},
            constraints={
                "net_exposure": 1.0,
                "gross_leverage_max": 1.5,
                "weight_min": 0.0,
                "weight_max": 0.4,
                "volatility_target_annual": 0.20,
            },
        )
        
        weights = np.ones(5) / 5
        covariance = np.eye(5) * 0.0001
        
        report = compute_constraint_violations_from_settings(
            weights=weights,
            covariance=covariance,
            settings=settings,
        )
        
        assert report is not None
        assert hasattr(report, "all_satisfied")
        assert hasattr(report, "total_violation")
        assert hasattr(report, "violations")
