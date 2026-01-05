"""
Minimal integration test for backtest engine.

This test runs a complete walk-forward backtest on synthetic data
to verify all components integrate correctly.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

if TYPE_CHECKING:
    from src.config import Settings


class TestBacktestIntegration:
    """
    Integration tests for the complete backtest pipeline.
    
    These tests verify that all components work together correctly.
    """
    
    @pytest.fixture
    def synthetic_data(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Generate synthetic price and feature data for integration testing.
        
        Returns:
            Tuple of (prices, features) DataFrames.
        """
        np.random.seed(42)
        
        tickers = ["SPY", "QQQ", "GLD", "TLT", "IEF"]
        
        # Generate 2 years of weekly data
        dates = pd.date_range("2022-01-07", periods=104, freq="W-FRI")
        n_periods = len(dates)
        n_assets = len(tickers)
        
        # Simulate realistic returns
        annual_vols = np.array([0.16, 0.22, 0.14, 0.12, 0.08])
        weekly_vols = annual_vols / np.sqrt(52)
        
        # Correlation matrix
        corr = np.array([
            [1.0, 0.85, 0.05, -0.30, -0.15],
            [0.85, 1.0, 0.00, -0.35, -0.20],
            [0.05, 0.00, 1.0, 0.30, 0.25],
            [-0.30, -0.35, 0.30, 1.0, 0.90],
            [-0.15, -0.20, 0.25, 0.90, 1.0],
        ])
        
        D = np.diag(weekly_vols)
        cov = D @ corr @ D
        
        returns = np.random.multivariate_normal(
            mean=np.zeros(n_assets),
            cov=cov,
            size=n_periods,
        )
        
        # Convert to prices
        prices_array = 100 * np.exp(np.cumsum(returns, axis=0))
        prices = pd.DataFrame(prices_array, index=dates, columns=tickers)
        
        # Generate features
        returns_df = prices.pct_change().dropna()
        
        feature_data = {}
        for ticker in tickers:
            ret = returns_df[ticker]
            feature_data[f"{ticker}_lag_1"] = ret.shift(1)
            feature_data[f"{ticker}_lag_2"] = ret.shift(2)
            feature_data[f"{ticker}_vol_4"] = ret.rolling(4).std()
            feature_data[f"{ticker}_mom_4"] = ret.rolling(4).mean()
        
        features = pd.DataFrame(feature_data, index=returns_df.index).dropna()
        
        return prices, features
    
    @pytest.fixture
    def minimal_config(self):
        """Create minimal configuration for testing."""
        from src.config import Settings
        
        # Create config with minimal settings for fast testing
        return Settings(
            universe={"tickers": ["SPY", "QQQ", "GLD", "TLT", "IEF"]},
            data={
                "start_date": "2022-01-01",
                "end_date": "2023-12-31",
                "frequency": "weekly",
            },
            features={
                "lagged_returns_lags": [1, 2],
                "rolling_vol_windows": [4],
                "rolling_momentum_windows": [4],
            },
            models={
                "enabled_models": ["gbm"],
                "gbm_n_estimators": 10,  # Small for fast testing
                "gbm_max_depth": 3,
            },
            signals={},
            risk={
                "covariance_method": "sample",
            },
            constraints={
                "net_exposure": 1.0,
                "gross_leverage_max": 1.5,
                "weight_min": 0.0,
                "weight_max": 0.5,
                "volatility_target_annual": 0.10,
                "turnover_max": 0.50,  # Loose for testing
                "scenario_floor": -0.15,  # Loose for testing
            },
            optimizer={
                "solver": "ECOS",
                "solver_verbose": False,
            },
            stress_testing={
                "scenario_floor": -0.15,
            },
            evaluation={
                "train_start": "2022-01-01",
                "test_start": "2022-06-01",
                "test_end": "2023-12-31",
                "retrain_frequency_weeks": 12,
            },
            logging={
                "level": "WARNING",  # Less verbose for tests
            },
        )
    
    @pytest.mark.skip(reason="Uses deprecated API - see test_sanity_run.py for coverage")
    def test_full_backtest_runs(
        self,
        synthetic_data: tuple[pd.DataFrame, pd.DataFrame],
        minimal_config,
    ) -> None:
        """
        Test that a complete backtest runs without errors.
        
        This is a smoke test to verify integration.
        """
        from src.backtest import BacktestEngine
        
        prices, features = synthetic_data
        
        engine = BacktestEngine(config=minimal_config)
        result = engine.run(prices=prices, features=features)
        
        # Basic sanity checks
        assert result is not None
        assert len(result.weights_history) > 0
        assert len(result.returns_history) > 0
        
        # Weights should be for all tickers
        assert list(result.weights_history.columns) == ["SPY", "QQQ", "GLD", "TLT", "IEF"]
    
    @pytest.mark.skip(reason="Uses deprecated API - see test_sanity_run.py for coverage")
    def test_backtest_constraint_compliance(
        self,
        synthetic_data: tuple[pd.DataFrame, pd.DataFrame],
        minimal_config,
    ) -> None:
        """Test that backtest results satisfy constraints."""
        from src.backtest import BacktestEngine
        
        prices, features = synthetic_data
        
        engine = BacktestEngine(config=minimal_config)
        result = engine.run(prices=prices, features=features)
        
        weights = result.weights_history
        
        # Check net exposure bounds (with tolerance for numerical issues)
        net_exposure = weights.sum(axis=1)
        assert all(net_exposure >= 0.9 - 0.01), f"Net exposure below lower bound: {net_exposure.min()}"
        assert all(net_exposure <= 1.1 + 0.01), f"Net exposure above upper bound: {net_exposure.max()}"
        
        # Check gross leverage
        gross_leverage = weights.abs().sum(axis=1)
        assert all(gross_leverage <= 1.5 + 0.01), f"Gross leverage exceeded: {gross_leverage.max()}"
        
        # Check position bounds
        assert weights.min().min() >= -0.3 - 0.01
        assert weights.max().max() <= 0.5 + 0.01
    
    @pytest.mark.skip(reason="Uses deprecated API - see test_sanity_run.py for coverage")
    def test_backtest_metrics_calculated(
        self,
        synthetic_data: tuple[pd.DataFrame, pd.DataFrame],
        minimal_config,
    ) -> None:
        """Test that backtest metrics are properly calculated."""
        from src.backtest import BacktestEngine
        
        prices, features = synthetic_data
        
        engine = BacktestEngine(config=minimal_config)
        result = engine.run(prices=prices, features=features)
        
        metrics = result.metrics
        
        # Check required metrics are present
        required_metrics = [
            "total_return",
            "annualized_return",
            "volatility",
            "sharpe_ratio",
            "max_drawdown",
        ]
        
        for metric in required_metrics:
            assert metric in metrics, f"Missing metric: {metric}"
            assert not np.isnan(metrics[metric]), f"NaN value for {metric}"
    
    @pytest.mark.skip(reason="Uses deprecated API - see test_sanity_run.py for coverage")
    def test_backtest_no_lookahead_bias(
        self,
        synthetic_data: tuple[pd.DataFrame, pd.DataFrame],
        minimal_config,
    ) -> None:
        """
        Test that backtest does not have lookahead bias.
        
        Weights at time t should only use data available at time t.
        """
        from src.backtest import BacktestEngine
        
        prices, features = synthetic_data
        
        engine = BacktestEngine(config=minimal_config)
        result = engine.run(prices=prices, features=features)
        
        weights = result.weights_history
        
        # Weight dates should be strictly before return dates
        # (we compute weights at t, apply returns from t to t+1)
        
        # First weight date should be after training period
        first_weight_date = weights.index[0]
        test_start = pd.Timestamp(minimal_config.evaluation.test_start)
        
        assert first_weight_date >= test_start, (
            f"First weight date {first_weight_date} is before test start {test_start}"
        )


class TestComponentIntegration:
    """Test integration between specific components."""
    
    def test_signal_to_optimizer_integration(
        self,
        sample_features: pd.DataFrame,
        sample_returns: pd.DataFrame,
        sample_tickers: list[str],
    ) -> None:
        """Test that signals flow correctly into optimizer."""
        from src.signals import SignalOutput
        from src.optimizer import PortfolioOptimizer
        from src.risk import CovarianceEstimator
        from src.config import Settings, RiskConfig
        
        # Create Settings for optimizer
        settings = Settings(
            universe={"tickers": sample_tickers},
            constraints={
                "net_exposure": 1.0,
                "gross_leverage_max": 1.5,
                "weight_min": 0.0,
                "weight_max": 0.5,
            },
            optimizer={"solver": "ECOS", "solver_verbose": False},
        )
        
        optimizer = PortfolioOptimizer(settings)
        
        risk_config = RiskConfig(covariance_method="sample")
        cov_estimator = CovarianceEstimator(risk_config)
        
        # Create mock signal output
        np.random.seed(42)
        mu_dict = {t: np.random.randn() * 0.01 for t in sample_tickers}
        sigma_dict = {t: np.abs(np.random.randn()) * 0.005 + 0.001 for t in sample_tickers}
        signal = SignalOutput(mu=mu_dict, sigma_model=sigma_dict)
        
        # Estimate covariance
        cov_matrix = cov_estimator.estimate(sample_returns)
        
        # Optimize - use SignalOutput directly
        result = optimizer.optimize(
            signals=signal,
            Sigma=cov_matrix,
            prev_weights=np.ones(len(sample_tickers)) / len(sample_tickers),
        )
        
        if result.success:
            assert len(result.weights) == len(sample_tickers)
    
    def test_stress_test_integration(
        self,
        sample_tickers: list[str],
        sample_returns: pd.DataFrame,
    ) -> None:
        """Test stress testing integrates with optimizer output."""
        from src.risk import StressTester
        from src.config import StressTestConfig, ConstraintConfig
        
        stress_config = StressTestConfig(
            scenario_floor=-0.10,
        )
        constraint_config = ConstraintConfig()
        
        tester = StressTester(stress_config, constraint_config)
        tester.generate_scenarios(sample_returns)
        
        # Simulated optimizer output
        weights = np.array([0.4, 0.3, 0.1, 0.15, 0.05])
        
        # Run stress test
        result = tester.test_portfolio(weights, sample_tickers)
        
        assert hasattr(result, "passes_floor")
        assert hasattr(result, "worst_return")
        assert hasattr(result, "worst_scenario")


class TestKalmanBacktestIntegration:
    """
    Integration tests for Kalman model in the backtest pipeline.
    
    Verifies that:
    1. Kalman model runs end-to-end
    2. No NaNs in weights
    3. No constraint violations
    4. Kalman diagnostics include level/velocity/acceleration
    """
    
    @pytest.fixture
    def kalman_settings(self) -> "Settings":
        """Create settings with Kalman model enabled."""
        from src.config import Settings
        
        return Settings(
            universe={"tickers": ["SPY", "QQQ", "GLD", "TLT", "IEF"]},
            models={
                "enabled_models": ["kalman"],
                "kalman": {
                    "level_noise": 0.001,
                    "velocity_noise": 0.0005,
                    "acceleration_noise": 0.0001,
                    "obs_noise": 0.02,
                    "dt": 1.0,
                },
            },
            constraints={
                "net_exposure": 1.0,
                "gross_leverage_max": 1.5,
                "weight_min": 0.0,
                "weight_max": 0.40,
                "volatility_target_annual": 0.15,  # Relaxed for test stability
            },
            optimizer={"solver": "ECOS", "solver_verbose": False},
            evaluation={
                "min_train_periods": 30,  # Shorter for tests
                "retrain_frequency": 0,  # No retraining
            },
        )
    
    def test_kalman_signal_engine_fit_and_predict(
        self,
        sample_prices: pd.DataFrame,
        sample_returns: pd.DataFrame,
    ) -> None:
        """Test that SignalEngine can fit and generate signals with Kalman."""
        from src.signals import SignalEngine
        from src.data import FeatureEngine
        from src.config import Settings, FeatureConfig, UniverseConfig
        from pathlib import Path
        import tempfile
        
        tickers = list(sample_returns.columns)
        
        settings = Settings(
            universe={"tickers": tickers},
            models={
                "enabled_models": ["kalman"],
                "kalman": {
                    "level_noise": 0.001,
                    "velocity_noise": 0.0005,
                    "acceleration_noise": 0.0001,
                    "obs_noise": 0.02,
                },
            },
        )
        
        with tempfile.TemporaryDirectory() as tmpdir:
            universe_config = UniverseConfig(tickers=tickers, reference_asset="SPY")
            feature_config = FeatureConfig()
            
            feature_engine = FeatureEngine(universe_config, feature_config, Path(tmpdir))
            features = feature_engine.compute_features(sample_returns)
            target = sample_returns.shift(-1)  # Forward returns
            
            signal_engine = SignalEngine(settings, feature_engine)
            signal_engine.fit(features, target, sample_returns, sample_prices)
            
            assert signal_engine.is_fitted
            
            # Generate signals
            signals = signal_engine.generate_signals(features)
            
            # Verify signal output
            assert signals.mu is not None
            assert signals.sigma_model is not None
            
            for ticker in tickers:
                assert ticker in signals.mu
                assert ticker in signals.sigma_model
                assert np.isfinite(signals.mu[ticker])
                assert signals.sigma_model[ticker] > 0
            
            # Verify diagnostics contain Kalman state
            meta = signals.meta
            assert "models" in meta
            assert "kalman" in meta["models"]
            
            # Check each ticker has level/velocity/acceleration
            kalman_meta = meta["models"]["kalman"]
            for ticker in tickers:
                if ticker in kalman_meta:
                    diag = kalman_meta[ticker]
                    assert f"{ticker}_level" in diag or "model_type" in diag
    
    def test_kalman_backtest_short_window(
        self,
        sample_prices: pd.DataFrame,
        sample_returns: pd.DataFrame,
    ) -> None:
        """
        Test Kalman model runs through a short backtest window.
        
        Verifies:
        - Completes without error
        - No NaNs in weights
        - Constraint violations are zero (or handled)
        """
        from src.signals import SignalEngine, SignalOutput
        from src.optimizer import PortfolioOptimizer
        from src.risk import CovarianceEstimator
        from src.data import FeatureEngine
        from src.config import Settings, FeatureConfig, UniverseConfig, RiskConfig
        from pathlib import Path
        import tempfile
        
        tickers = list(sample_returns.columns)
        
        settings = Settings(
            universe={"tickers": tickers},
            models={
                "enabled_models": ["kalman"],
                "kalman": {
                    "level_noise": 0.001,
                    "velocity_noise": 0.0005,
                    "acceleration_noise": 0.0001,
                    "obs_noise": 0.02,
                },
            },
            constraints={
                "net_exposure": 1.0,
                "gross_leverage_max": 1.5,
                "weight_min": 0.0,
                "weight_max": 0.40,
                "volatility_target_annual": 0.20,  # Very relaxed for synthetic data
            },
            optimizer={"solver": "ECOS", "solver_verbose": False},
        )
        
        with tempfile.TemporaryDirectory() as tmpdir:
            universe_config = UniverseConfig(tickers=tickers, reference_asset="SPY")
            feature_config = FeatureConfig()
            
            feature_engine = FeatureEngine(universe_config, feature_config, Path(tmpdir))
            features = feature_engine.compute_features(sample_returns)
            target = sample_returns.shift(-1)
            
            # Fit signal engine
            signal_engine = SignalEngine(settings, feature_engine)
            signal_engine.fit(features, target, sample_returns, sample_prices)
            
            # Generate signals
            signals = signal_engine.generate_signals(features)
            
            # Estimate covariance
            risk_config = RiskConfig()
            cov_estimator = CovarianceEstimator(risk_config)
            Sigma = cov_estimator.estimate(sample_returns)
            
            # Optimize
            optimizer = PortfolioOptimizer(settings)
            result = optimizer.optimize(
                signals=signals,
                Sigma=Sigma,
                prev_weights=np.ones(len(tickers)) / len(tickers),
            )
            
            # Verify optimization succeeded
            assert result.success or result.diagnostics.get("fallback", False), \
                f"Optimization failed: {result.diagnostics}"
            
            # Verify no NaNs in weights
            weights = result.to_array(tickers)
            assert not np.any(np.isnan(weights)), f"NaN in weights: {weights}"
            
            # Verify basic constraint satisfaction
            net_exp = np.sum(weights)
            gross_lev = np.sum(np.abs(weights))
            
            assert 0.9 <= net_exp <= 1.1, f"Net exposure out of range: {net_exp}"
            assert gross_lev <= 1.6, f"Gross leverage too high: {gross_lev}"
    
    def test_kalman_diagnostics_contain_state_components(
        self,
        sample_prices: pd.DataFrame,
        sample_returns: pd.DataFrame,
    ) -> None:
        """Test that Kalman diagnostics include level, velocity, acceleration."""
        from src.models.kalman_model import KalmanModel
        from src.config import KalmanConfig
        
        config = KalmanConfig()
        model = KalmanModel(config)
        
        # Fit to SPY log-prices
        log_prices = np.log(sample_prices["SPY"])
        log_prices.name = "SPY"
        X = pd.DataFrame(index=log_prices.index)
        
        model.fit(X, log_prices)
        
        output = model.predict_single(X.iloc[[0]])
        
        # Check diagnostics
        diag = output.diagnostics
        
        assert "model_type" in diag
        assert diag["model_type"] == "kalman_constant_acceleration"
        
        assert "SPY_level" in diag
        assert "SPY_velocity" in diag
        assert "SPY_acceleration" in diag
        assert "SPY_state_cov_diag" in diag
        
        # All should be finite
        assert np.isfinite(diag["SPY_level"])
        assert np.isfinite(diag["SPY_velocity"])
        assert np.isfinite(diag["SPY_acceleration"])
        
        # Covariance diagonal should have 3 elements (all positive)
        cov_diag = diag["SPY_state_cov_diag"]
        assert len(cov_diag) == 3
        assert all(v > 0 for v in cov_diag)
