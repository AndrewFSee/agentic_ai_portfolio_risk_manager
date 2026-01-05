"""
Integration test for end-to-end sanity run.

This test validates that the full pipeline:
1. Runs without errors on synthetic data
2. All constraints are satisfied
3. Sanity checks pass (signals finite, optimizer feasible, stress tested)
4. Produces expected diagnostic artifact

Target: Complete in under 60 seconds.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


class TestSanityRun:
    """
    End-to-end sanity run test.
    
    Uses synthetic data to validate the full pipeline
    without external dependencies (yfinance).
    """
    
    @pytest.fixture
    def synthetic_data(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Generate synthetic price and returns data.
        
        Creates ~2.5 years of weekly data (2018-2020).
        """
        np.random.seed(42)
        
        tickers = ["SPY", "QQQ", "GLD", "TLT", "IEF"]
        
        # Weekly dates from 2018-01 to 2020-12 (~156 weeks)
        dates = pd.date_range("2018-01-05", "2020-12-25", freq="W-FRI")
        n_periods = len(dates)
        n_assets = len(tickers)
        
        # Realistic annual volatilities
        annual_vols = np.array([0.16, 0.22, 0.14, 0.12, 0.08])
        weekly_vols = annual_vols / np.sqrt(52)
        
        # Realistic correlation matrix
        corr = np.array([
            [1.0, 0.85, 0.05, -0.30, -0.15],  # SPY
            [0.85, 1.0, 0.00, -0.35, -0.20],   # QQQ
            [0.05, 0.00, 1.0, 0.30, 0.25],     # GLD
            [-0.30, -0.35, 0.30, 1.0, 0.90],   # TLT
            [-0.15, -0.20, 0.25, 0.90, 1.0],   # IEF
        ])
        
        D = np.diag(weekly_vols)
        cov = D @ corr @ D
        
        # Generate correlated returns
        returns = np.random.multivariate_normal(
            mean=np.zeros(n_assets),
            cov=cov,
            size=n_periods,
        )
        
        # Convert to prices (starting at 100)
        prices_array = 100 * np.exp(np.cumsum(returns, axis=0))
        
        prices = pd.DataFrame(prices_array, index=dates, columns=tickers)
        returns_df = pd.DataFrame(returns, index=dates, columns=tickers)
        
        return prices, returns_df
    
    @pytest.fixture
    def sanity_config(self):
        """Load sanity configuration."""
        from src.config import Settings
        
        return Settings(
            universe={"tickers": ["SPY", "QQQ", "GLD", "TLT", "IEF"]},
            data={
                "start_date": "2018-01-01",
                "end_date": "2020-12-31",
                "frequency": "weekly",
            },
            features={
                "return_lags": [1, 2, 4],
                "volatility_windows": [4, 12],
                "momentum_windows": [4, 12],
                "cross_asset": {"enabled": True, "pairs": [["SPY", "TLT"]]},
                "drawdown": {"enabled": True, "windows": [12]},
            },
            models={
                "enabled_models": ["gbm"],
                "gbm": {
                    "n_estimators": 20,  # Very small for speed
                    "max_depth": 3,
                    "learning_rate": 0.1,
                    "uncertainty_n_estimators": 3,
                },
            },
            signals={"combination_method": "equal_weight"},
            risk={"covariance_method": "ewma", "ewma_halflife": 12, "min_history": 20},
            constraints={
                "net_exposure": 1.0,
                "gross_leverage_max": 1.5,
                "weight_min": 0.0,
                "weight_max": 0.6,
                "volatility_target_annual": 0.10,
                "turnover_max": 0.30,  # Slightly loose for testing
                "scenario_floor": -0.12,  # Slightly loose for testing
            },
            optimizer={"solver": "ECOS", "solver_verbose": False},
            stress_testing={
                "scenarios": {
                    "equity_crash": {"enabled": True, "n_worst_weeks": 3},
                    "bond_crash": {"enabled": True, "n_worst_weeks": 3},
                },
                "repair": {"enabled": True, "max_iterations": 3},
            },
            evaluation={
                "train_ratio": 0.5,
                "val_ratio": 0.25,
                "test_ratio": 0.25,
                "min_train_periods": 20,
                "min_val_periods": 10,
                "min_test_periods": 10,
                "retrain_frequency": 12,
            },
            logging={"level": "WARNING"},  # Quiet for tests
        )
    
    def test_sanity_run_completes(
        self,
        synthetic_data: tuple[pd.DataFrame, pd.DataFrame],
        sanity_config,
        tmp_path: Path,
    ) -> None:
        """
        Test that sanity run completes without errors.
        
        This is the main integration test that validates:
        - Full pipeline runs
        - No crashes or exceptions
        - Completes in reasonable time
        """
        from src.data import DataPreprocessor, FeatureEngine
        from src.backtest import BacktestEngine
        
        prices, returns = synthetic_data
        
        # Save to temp processed dir
        processed_dir = tmp_path / "processed"
        processed_dir.mkdir()
        prices.to_parquet(processed_dir / "prices.parquet")
        returns.to_parquet(processed_dir / "returns.parquet")
        
        # Update config paths
        sanity_config.data.processed_dir = processed_dir
        
        # Initialize components with proper interfaces
        preprocessor = DataPreprocessor(sanity_config.universe, sanity_config.data)
        feature_engine = FeatureEngine(
            sanity_config.universe,
            sanity_config.features,
            processed_dir,
        )
        
        # Run backtest
        start_time = time.time()
        engine = BacktestEngine(sanity_config, preprocessor, feature_engine)
        result = engine.run()
        elapsed = time.time() - start_time
        
        # Assertions
        assert result is not None, "Backtest returned None"
        assert len(result.weights_history) > 0, "No weights produced"
        assert len(result.returns_history) > 0, "No returns produced"
        
        # Time constraint (60 seconds target, 90s for CI variability)
        assert elapsed < 90, f"Sanity run took {elapsed:.1f}s (target: <60s)"
    
    def test_all_constraints_satisfied(
        self,
        synthetic_data: tuple[pd.DataFrame, pd.DataFrame],
        sanity_config,
        tmp_path: Path,
    ) -> None:
        """
        Test that all constraints are satisfied post-solve.
        
        Validates:
        - Gross leverage <= max
        - Position bounds respected
        - Net exposure == target (within tolerance)
        """
        from src.data import DataPreprocessor, FeatureEngine
        from src.backtest import BacktestEngine
        
        prices, returns = synthetic_data
        
        processed_dir = tmp_path / "processed"
        processed_dir.mkdir()
        prices.to_parquet(processed_dir / "prices.parquet")
        returns.to_parquet(processed_dir / "returns.parquet")
        sanity_config.data.processed_dir = processed_dir
        
        preprocessor = DataPreprocessor(sanity_config.universe, sanity_config.data)
        feature_engine = FeatureEngine(
            sanity_config.universe,
            sanity_config.features,
            processed_dir,
        )
        engine = BacktestEngine(sanity_config, preprocessor, feature_engine)
        result = engine.run()
        
        weights = result.weights_history
        tolerance = 0.01  # 1% tolerance for numerical precision
        
        # Check gross leverage
        gross_lev = weights.abs().sum(axis=1)
        max_gross = sanity_config.constraints.gross_leverage_max
        assert all(gross_lev <= max_gross + tolerance), (
            f"Gross leverage exceeded: max={gross_lev.max():.4f}, limit={max_gross}"
        )
        
        # Check position bounds
        w_min, w_max = sanity_config.constraints.get_weight_bounds()
        assert weights.min().min() >= w_min - tolerance, (
            f"Position below lower bound: {weights.min().min():.4f} < {w_min}"
        )
        assert weights.max().max() <= w_max + tolerance, (
            f"Position above upper bound: {weights.max().max():.4f} > {w_max}"
        )
        
        # Check net exposure
        net_exp = weights.sum(axis=1)
        target_exp = sanity_config.constraints.net_exposure
        assert all(abs(net_exp - target_exp) <= tolerance), (
            f"Net exposure violated: range=[{net_exp.min():.4f}, {net_exp.max():.4f}], target={target_exp}"
        )
    
    def test_diagnostics_produced(
        self,
        synthetic_data: tuple[pd.DataFrame, pd.DataFrame],
        sanity_config,
        tmp_path: Path,
    ) -> None:
        """
        Test that diagnostic artifact is produced.
        
        Validates:
        - diagnostics list is populated
        - Each diagnostic has required fields
        """
        from src.data import DataPreprocessor, FeatureEngine
        from src.backtest import BacktestEngine
        
        prices, returns = synthetic_data
        
        processed_dir = tmp_path / "processed"
        processed_dir.mkdir()
        prices.to_parquet(processed_dir / "prices.parquet")
        returns.to_parquet(processed_dir / "returns.parquet")
        sanity_config.data.processed_dir = processed_dir
        
        preprocessor = DataPreprocessor(sanity_config.universe, sanity_config.data)
        feature_engine = FeatureEngine(
            sanity_config.universe,
            sanity_config.features,
            processed_dir,
        )
        engine = BacktestEngine(sanity_config, preprocessor, feature_engine)
        result = engine.run()
        
        # Check diagnostics exist
        assert hasattr(result, 'diagnostics'), "BacktestResult missing diagnostics"
        assert len(result.diagnostics) > 0, "No diagnostics recorded"
        
        # Check first diagnostic has required fields
        diag = result.diagnostics[0]
        assert hasattr(diag, 'date'), "Diagnostic missing date"
        assert hasattr(diag, 'weights'), "Diagnostic missing weights"
        assert hasattr(diag, 'expected_return'), "Diagnostic missing expected_return"
        assert hasattr(diag, 'expected_vol'), "Diagnostic missing expected_vol"
        assert hasattr(diag, 'gross_leverage'), "Diagnostic missing gross_leverage"
        assert hasattr(diag, 'max_stress_loss'), "Diagnostic missing max_stress_loss"
        assert hasattr(diag, 'fallback_used'), "Diagnostic missing fallback_used"
        assert hasattr(diag, 'stress_scaled'), "Diagnostic missing stress_scaled"
        
        # Check to_dict works
        diag_dict = diag.to_dict()
        assert 'date' in diag_dict
        assert 'gross_leverage' in diag_dict
    
    def test_fallback_and_stress_counters(
        self,
        synthetic_data: tuple[pd.DataFrame, pd.DataFrame],
        sanity_config,
        tmp_path: Path,
    ) -> None:
        """
        Test that fallback and stress counters are tracked.
        
        Note: We don't require fallback to happen, but verify counters exist.
        """
        from src.data import DataPreprocessor, FeatureEngine
        from src.backtest import BacktestEngine
        
        prices, returns = synthetic_data
        
        processed_dir = tmp_path / "processed"
        processed_dir.mkdir()
        prices.to_parquet(processed_dir / "prices.parquet")
        returns.to_parquet(processed_dir / "returns.parquet")
        sanity_config.data.processed_dir = processed_dir
        
        preprocessor = DataPreprocessor(sanity_config.universe, sanity_config.data)
        feature_engine = FeatureEngine(
            sanity_config.universe,
            sanity_config.features,
            processed_dir,
        )
        engine = BacktestEngine(sanity_config, preprocessor, feature_engine)
        result = engine.run()
        
        # Verify counters exist
        assert hasattr(result, 'fallback_count'), "Missing fallback_count"
        assert hasattr(result, 'stress_scaled_count'), "Missing stress_scaled_count"
        
        # Counters should be non-negative integers
        assert result.fallback_count >= 0
        assert result.stress_scaled_count >= 0
        
        # Log for visibility
        print(f"Fallback used: {result.fallback_count} times")
        print(f"Stress scaled: {result.stress_scaled_count} times")
    
    def test_signal_sanity_checks(
        self,
        synthetic_data: tuple[pd.DataFrame, pd.DataFrame],
    ) -> None:
        """
        Test signal sanity checker directly.
        
        Validates that checker correctly identifies:
        - Finite signals
        - Non-zero signals
        - Non-identical signals
        - Positive uncertainty
        """
        from src.sanity import SignalSanityChecker
        
        # Good signal
        mu_good = np.array([0.01, 0.005, -0.002, 0.003, 0.001])
        sigma_good = np.array([0.02, 0.025, 0.018, 0.015, 0.012])
        
        results = SignalSanityChecker.run_all(mu_good, sigma_good)
        assert all(r.passed for r in results), "Good signal failed sanity checks"
        
        # Bad signal: contains NaN
        mu_nan = np.array([0.01, np.nan, 0.005, 0.003, 0.001])
        results_nan = SignalSanityChecker.run_all(mu_nan, sigma_good)
        assert not results_nan[0].passed, "NaN signal should fail finite check"
        
        # Bad signal: all zeros
        mu_zero = np.zeros(5)
        results_zero = SignalSanityChecker.run_all(mu_zero, sigma_good)
        assert not results_zero[1].passed, "Zero signal should fail not_all_zero check"
        
        # Bad signal: all identical
        mu_identical = np.ones(5) * 0.01
        results_identical = SignalSanityChecker.run_all(mu_identical, sigma_good)
        assert not results_identical[2].passed, "Identical signal should fail not_identical check"
        
        # Bad signal: non-positive sigma
        sigma_bad = np.array([0.02, 0.0, 0.018, -0.01, 0.012])
        results_sigma = SignalSanityChecker.run_all(mu_good, sigma_bad)
        assert not results_sigma[3].passed, "Non-positive sigma should fail positive check"
    
    def test_optimizer_sanity_checks(self) -> None:
        """
        Test optimizer sanity checker directly.
        
        Validates constraint checking logic.
        """
        from src.sanity import OptimizerSanityChecker
        from src.config import ConstraintConfig
        
        config = ConstraintConfig(
            net_exposure=1.0,
            gross_leverage_max=1.5,
            weight_min=0.0,
            weight_max=0.6,
            volatility_target_annual=0.10,
            turnover_max=0.25,
        )
        
        # Good weights
        weights_good = np.array([0.25, 0.20, 0.15, 0.25, 0.15])
        Sigma = np.eye(5) * 0.0002  # Low vol
        
        result = OptimizerSanityChecker.check_gross_leverage(weights_good, 1.5)
        assert result.passed, "Good weights failed gross leverage check"
        
        result = OptimizerSanityChecker.check_net_exposure(weights_good, 1.0)
        assert result.passed, "Good weights failed net exposure check"
        
        # Bad weights: gross leverage exceeded
        weights_bad_lev = np.array([0.6, 0.5, 0.4, -0.3, -0.2])  # sum(abs) = 2.0
        result = OptimizerSanityChecker.check_gross_leverage(weights_bad_lev, 1.5)
        assert not result.passed, "Bad leverage should fail check"
        
        # Bad weights: position bounds violated
        weights_bad_bounds = np.array([0.7, 0.1, 0.1, 0.05, 0.05])  # 0.7 > 0.6
        result = OptimizerSanityChecker.check_position_bounds(weights_bad_bounds, 0.0, 0.6)
        assert not result.passed, "Bad bounds should fail check"
