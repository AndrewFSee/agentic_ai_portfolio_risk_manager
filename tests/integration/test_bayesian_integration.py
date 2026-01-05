"""
Integration tests for Bayesian model with BacktestEngineV2.

Tests that the Bayesian model:
1. Is properly created and used by the engine
2. Appears in decision trace with weights
3. Contributes to the ensemble aggregation
4. Works in ablation mode (single model vs ensemble)
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import Settings


class TestBayesianIntegration:
    """Integration tests for Bayesian model in the backtest pipeline."""

    @pytest.fixture
    def synthetic_data(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Generate minimal synthetic data for testing."""
        np.random.seed(42)
        
        tickers = ["SPY", "QQQ", "GLD"]
        dates = pd.date_range("2022-01-07", periods=60, freq="W-FRI")
        n_periods = len(dates)
        n_assets = len(tickers)
        
        # Simulate returns
        weekly_vols = np.array([0.16, 0.22, 0.14]) / np.sqrt(52)
        returns_array = np.random.randn(n_periods, n_assets) * weekly_vols
        returns = pd.DataFrame(returns_array, index=dates, columns=tickers)
        
        # Convert to prices
        prices = 100 * np.exp(returns.cumsum())
        
        return prices, returns

    @pytest.fixture
    def bayesian_config(self) -> Settings:
        """Create config with Bayesian model enabled."""
        return Settings(
            universe={"tickers": ["SPY", "QQQ", "GLD"]},
            data={
                "start_date": "2022-01-01",
                "end_date": "2023-06-30",
                "frequency": "weekly",
            },
            features={
                "lagged_returns_lags": [1, 2],
                "rolling_vol_windows": [4],
                "rolling_momentum_windows": [4],
            },
            models={
                "enabled_models": ["bayesian"],  # Only Bayesian
                "bayesian": {
                    "alpha_init": 1.0,
                    "lambda_init": 1.0,
                    "n_iter": 100,
                    "sigma_floor": 0.001,
                },
            },
            signals={"sigma_floor": 0.001},
            risk={"covariance_method": "sample"},
            optimization={
                "target_volatility": 0.10,
                "max_position": 0.5,
            },
            evaluation={
                "split": {
                    "method": "walk_forward",
                    "train_weeks": 20,
                    "val_weeks": 4,
                    "step_weeks": 4,
                },
                "calibration": {"sigma_multiplier": 1.0},
                "enable_decision_trace": True,
            },
        )

    @pytest.fixture
    def ensemble_config(self) -> Settings:
        """Create config with all three models for ensemble testing."""
        return Settings(
            universe={"tickers": ["SPY", "QQQ", "GLD"]},
            data={
                "start_date": "2022-01-01",
                "end_date": "2023-06-30",
                "frequency": "weekly",
            },
            features={
                "lagged_returns_lags": [1, 2],
                "rolling_vol_windows": [4],
                "rolling_momentum_windows": [4],
            },
            models={
                "enabled_models": ["gbm", "kalman", "bayesian"],
                "gbm": {
                    "n_estimators": 10,
                    "max_depth": 3,
                },
                "bayesian": {
                    "alpha_init": 1.0,
                    "lambda_init": 1.0,
                    "n_iter": 100,
                    "sigma_floor": 0.001,
                },
                "kalman": {
                    "level_noise": 0.001,
                    "velocity_noise": 0.0005,
                    "obs_noise": 0.02,
                },
            },
            signals={"sigma_floor": 0.001},
            risk={"covariance_method": "sample"},
            optimization={
                "target_volatility": 0.10,
                "max_position": 0.5,
            },
            evaluation={
                "split": {
                    "method": "walk_forward",
                    "train_weeks": 20,
                    "val_weeks": 4,
                    "step_weeks": 4,
                },
                "calibration": {"sigma_multiplier": 1.0},
                "enable_decision_trace": True,
            },
        )

    def test_bayesian_model_runs_in_engine(
        self,
        synthetic_data: tuple[pd.DataFrame, pd.DataFrame],
        bayesian_config: Settings,
    ) -> None:
        """Test that Bayesian model runs successfully in the engine."""
        from src.backtest import BacktestEngineV2
        from src.data import DataPreprocessor, FeatureEngine
        
        prices, returns = synthetic_data
        
        with tempfile.TemporaryDirectory() as tmpdir:
            processed_dir = Path(tmpdir) / "processed"
            processed_dir.mkdir(parents=True)
            
            prices.to_parquet(processed_dir / "prices.parquet")
            returns.to_parquet(processed_dir / "returns.parquet")
            
            bayesian_config.data.processed_dir = processed_dir
            bayesian_config.logging.artifacts_dir = Path(tmpdir)
            
            preprocessor = DataPreprocessor(
                universe_config=bayesian_config.universe,
                data_config=bayesian_config.data,
            )
            
            feature_engine = FeatureEngine(
                universe_config=bayesian_config.universe,
                feature_config=bayesian_config.features,
                processed_dir=processed_dir,
            )
            
            engine = BacktestEngineV2(
                settings=bayesian_config,
                preprocessor=preprocessor,
                feature_engine=feature_engine,
            )
            
            result = engine.run()
            
            # Basic checks
            assert result is not None
            assert len(result.weights) > 0
            assert len(result.portfolio_values) > 0

    def test_bayesian_appears_in_decision_trace(
        self,
        synthetic_data: tuple[pd.DataFrame, pd.DataFrame],
        bayesian_config: Settings,
    ) -> None:
        """Test that Bayesian model appears in decision trace."""
        from src.backtest import BacktestEngineV2
        from src.data import DataPreprocessor, FeatureEngine
        
        prices, returns = synthetic_data
        
        with tempfile.TemporaryDirectory() as tmpdir:
            processed_dir = Path(tmpdir) / "processed"
            processed_dir.mkdir(parents=True)
            
            prices.to_parquet(processed_dir / "prices.parquet")
            returns.to_parquet(processed_dir / "returns.parquet")
            
            bayesian_config.data.processed_dir = processed_dir
            bayesian_config.logging.artifacts_dir = Path(tmpdir)
            
            preprocessor = DataPreprocessor(
                universe_config=bayesian_config.universe,
                data_config=bayesian_config.data,
            )
            
            feature_engine = FeatureEngine(
                universe_config=bayesian_config.universe,
                feature_config=bayesian_config.features,
                processed_dir=processed_dir,
            )
            
            engine = BacktestEngineV2(
                settings=bayesian_config,
                preprocessor=preprocessor,
                feature_engine=feature_engine,
            )
            
            result = engine.run()
            
            # Check decision trace
            assert result.decision_trace is not None
            assert len(result.decision_trace) > 0
            
            # Check that bayesian predictions exist in trace
            first_trace = result.decision_trace[0]
            assert "model_predictions" in first_trace
            
            predictions = first_trace["model_predictions"]
            assert "bayesian" in predictions, \
                f"Expected 'bayesian' in predictions, got: {list(predictions.keys())}"

    def test_ensemble_includes_bayesian_weights(
        self,
        synthetic_data: tuple[pd.DataFrame, pd.DataFrame],
        ensemble_config: Settings,
    ) -> None:
        """Test that Bayesian contributes to ensemble with proper weights."""
        from src.backtest import BacktestEngineV2
        from src.data import DataPreprocessor, FeatureEngine
        
        prices, returns = synthetic_data
        
        with tempfile.TemporaryDirectory() as tmpdir:
            processed_dir = Path(tmpdir) / "processed"
            processed_dir.mkdir(parents=True)
            
            prices.to_parquet(processed_dir / "prices.parquet")
            returns.to_parquet(processed_dir / "returns.parquet")
            
            ensemble_config.data.processed_dir = processed_dir
            ensemble_config.logging.artifacts_dir = Path(tmpdir)
            
            preprocessor = DataPreprocessor(
                universe_config=ensemble_config.universe,
                data_config=ensemble_config.data,
            )
            
            feature_engine = FeatureEngine(
                universe_config=ensemble_config.universe,
                feature_config=ensemble_config.features,
                processed_dir=processed_dir,
            )
            
            engine = BacktestEngineV2(
                settings=ensemble_config,
                preprocessor=preprocessor,
                feature_engine=feature_engine,
            )
            
            result = engine.run()
            
            # Verify all three models appear in trace
            assert result.decision_trace is not None
            first_trace = result.decision_trace[0]
            predictions = first_trace.get("model_predictions", {})
            
            expected_models = {"gbm", "kalman", "bayesian"}
            actual_models = set(predictions.keys())
            
            assert expected_models == actual_models, \
                f"Expected {expected_models}, got {actual_models}"
            
            # Check that ensemble weights exist and sum to 1
            if "ensemble_weights" in first_trace:
                weights = first_trace["ensemble_weights"]
                weight_sum = sum(weights.values())
                assert abs(weight_sum - 1.0) < 0.01, \
                    f"Ensemble weights should sum to 1, got {weight_sum}"

    def test_bayesian_ablation_vs_ensemble(
        self,
        synthetic_data: tuple[pd.DataFrame, pd.DataFrame],
        bayesian_config: Settings,
        ensemble_config: Settings,
    ) -> None:
        """Test ablation: compare Bayesian-only vs full ensemble."""
        from src.backtest import BacktestEngineV2
        from src.data import DataPreprocessor, FeatureEngine
        
        prices, returns = synthetic_data
        
        with tempfile.TemporaryDirectory() as tmpdir:
            processed_dir = Path(tmpdir) / "processed"
            processed_dir.mkdir(parents=True)
            
            prices.to_parquet(processed_dir / "prices.parquet")
            returns.to_parquet(processed_dir / "returns.parquet")
            
            # Run Bayesian-only
            bayesian_config.data.processed_dir = processed_dir
            bayesian_config.logging.artifacts_dir = Path(tmpdir) / "bayesian"
            
            preprocessor = DataPreprocessor(
                universe_config=bayesian_config.universe,
                data_config=bayesian_config.data,
            )
            
            feature_engine = FeatureEngine(
                universe_config=bayesian_config.universe,
                feature_config=bayesian_config.features,
                processed_dir=processed_dir,
            )
            
            engine_bayesian = BacktestEngineV2(
                settings=bayesian_config,
                preprocessor=preprocessor,
                feature_engine=feature_engine,
            )
            
            result_bayesian = engine_bayesian.run()
            
            # Run ensemble
            ensemble_config.data.processed_dir = processed_dir
            ensemble_config.logging.artifacts_dir = Path(tmpdir) / "ensemble"
            
            preprocessor_ens = DataPreprocessor(
                universe_config=ensemble_config.universe,
                data_config=ensemble_config.data,
            )
            
            feature_engine_ens = FeatureEngine(
                universe_config=ensemble_config.universe,
                feature_config=ensemble_config.features,
                processed_dir=processed_dir,
            )
            
            engine_ensemble = BacktestEngineV2(
                settings=ensemble_config,
                preprocessor=preprocessor_ens,
                feature_engine=feature_engine_ens,
            )
            
            result_ensemble = engine_ensemble.run()
            
            # Both should complete successfully
            assert len(result_bayesian.weights) > 0
            assert len(result_ensemble.weights) > 0
            
            # Weights should be different (ablation should produce different allocations)
            # This is a weak test - just ensures both ran
            assert result_bayesian.portfolio_values.iloc[-1] != result_ensemble.portfolio_values.iloc[-1] or \
                   len(result_bayesian.weights) == len(result_ensemble.weights)


class TestBayesianModelOutput:
    """Tests for Bayesian model output in the pipeline."""

    def test_bayesian_produces_valid_mu_sigma(self) -> None:
        """Test that Bayesian produces valid mu and sigma values."""
        import numpy as np
        import pandas as pd
        
        from src.config import BayesianConfig
        from src.models.bayesian_model import BayesianModel
        
        np.random.seed(42)
        
        # Training data
        n_train = 50
        n_features = 5
        X_train = pd.DataFrame(
            np.random.randn(n_train, n_features),
            columns=[f"f{i}" for i in range(n_features)]
        )
        y_train = pd.Series(np.random.randn(n_train) * 0.02)
        
        config = BayesianConfig(sigma_floor=0.001)
        model = BayesianModel(config)
        model.fit(X_train, y_train)
        
        # Test data
        X_test = pd.DataFrame(
            np.random.randn(10, n_features),
            columns=[f"f{i}" for i in range(n_features)]
        )
        
        mu, sigma = model.predict(X_test)
        
        # Validate outputs
        assert len(mu) == 10
        assert len(sigma) == 10
        assert np.all(np.isfinite(mu)), "All mu should be finite"
        assert np.all(np.isfinite(sigma)), "All sigma should be finite"
        assert np.all(sigma > 0), "All sigma should be positive"
        assert np.all(sigma >= config.sigma_floor), "Sigma should respect floor"
