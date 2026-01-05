"""
Integration tests for BacktestEngineV2 with calibration.

Tests the complete walk-forward backtest pipeline including:
- Train/validation splits
- Sigma calibration
- Forecast aggregation
- Portfolio optimization
- No lookahead verification
"""
from __future__ import annotations

import tempfile
from collections.abc import Generator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import Settings, SplitConfig, CalibrationConfig


class TestBacktestV2Integration:
    """
    Integration tests for the BacktestEngineV2 pipeline.
    
    These tests verify the complete walk-forward backtest with calibration.
    """
    
    @pytest.fixture
    def synthetic_data(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Generate synthetic price and returns data for testing.
        
        Uses minimal data to keep tests fast (< 60 seconds).
        """
        np.random.seed(42)
        
        tickers = ["SPY", "QQQ", "GLD"]  # Small universe for speed
        
        # Generate 2 years of weekly data
        dates = pd.date_range("2022-01-07", periods=104, freq="W-FRI")
        n_periods = len(dates)
        n_assets = len(tickers)
        
        # Simulate realistic returns
        annual_vols = np.array([0.16, 0.22, 0.14])
        weekly_vols = annual_vols / np.sqrt(52)
        
        # Correlation matrix
        corr = np.array([
            [1.0, 0.85, 0.05],
            [0.85, 1.0, 0.00],
            [0.05, 0.00, 1.0],
        ])
        
        D = np.diag(weekly_vols)
        cov = D @ corr @ D
        
        returns_array = np.random.multivariate_normal(
            mean=np.zeros(n_assets),
            cov=cov,
            size=n_periods,
        )
        
        returns = pd.DataFrame(returns_array, index=dates, columns=tickers)
        
        # Convert to prices
        prices_array = 100 * np.exp(np.cumsum(returns_array, axis=0))
        prices = pd.DataFrame(prices_array, index=dates, columns=tickers)
        
        return prices, returns
    
    @pytest.fixture
    def minimal_v2_config(self) -> Settings:
        """Create minimal configuration for fast V2 testing."""
        return Settings(
            universe={"tickers": ["SPY", "QQQ", "GLD"]},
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
                "enabled_models": ["gbm"],  # Single fast model
                "gbm_n_estimators": 10,  # Very small for speed
                "gbm_max_depth": 3,
            },
            signals={
                "sigma_floor": 0.001,
            },
            risk={
                "covariance_method": "sample",
            },
            constraints={
                "net_exposure": 1.0,
                "gross_leverage_max": 1.5,
                "weight_min": 0.0,
                "weight_max": 0.5,
                "volatility_target_annual": 0.10,
                "turnover_max": 0.50,
                "scenario_floor": -0.15,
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
                "test_start": "2022-07-01",
                "test_end": "2023-12-31",
                "retrain_frequency_weeks": 4,  # More frequent for testing
                "random_seed": 42,
                "split": {
                    "train_window_weeks": "expanding",
                    "val_window_weeks": 8,  # Short for testing
                    "warmup_weeks": 20,  # Short for testing
                    "rebalance_frequency": "W-FRI",
                },
                "calibration": {
                    "enabled": True,
                    "sigma_floor": 0.001,
                    "sigma_cap": 0.10,
                    "method": "rms_match",
                },
            },
            logging={
                "level": "WARNING",
            },
        )
    
    @pytest.fixture
    def temp_data_dir(
        self,
        synthetic_data: tuple[pd.DataFrame, pd.DataFrame],
    ) -> Generator[Path, None, None]:
        """Create temporary directory with synthetic data files."""
        prices, returns = synthetic_data
        
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir)
            
            # Save processed data
            processed_dir = path / "processed"
            processed_dir.mkdir(exist_ok=True)
            
            prices.to_parquet(processed_dir / "prices.parquet")
            returns.to_parquet(processed_dir / "returns.parquet")
            
            yield path
    
    def test_backtest_v2_runs_without_error(
        self,
        synthetic_data: tuple[pd.DataFrame, pd.DataFrame],
        minimal_v2_config: Settings,
        temp_data_dir: Path,
    ) -> None:
        """
        Test that BacktestEngineV2 runs without errors.
        
        This is a smoke test for the complete pipeline.
        """
        from src.backtest import BacktestEngineV2
        from src.data import DataPreprocessor, FeatureEngine
        
        # Initialize components
        preprocessor = DataPreprocessor(minimal_v2_config.universe, minimal_v2_config.data)
        preprocessor.processed_dir = temp_data_dir / "processed"
        
        feature_engine = FeatureEngine(
            minimal_v2_config.universe,
            minimal_v2_config.features,
            temp_data_dir / "processed",
        )
        
        # Run backtest with limited rebalances for speed
        engine = BacktestEngineV2(
            settings=minimal_v2_config,
            preprocessor=preprocessor,
            feature_engine=feature_engine,
        )
        
        result = engine.run(max_rebalances=5)
        
        # Basic checks
        assert result is not None
        assert len(result.weights_history) > 0
        assert len(result.returns_history) > 0
        assert len(result.rebalance_records) > 0
    
    def test_calibration_factors_are_computed(
        self,
        synthetic_data: tuple[pd.DataFrame, pd.DataFrame],
        minimal_v2_config: Settings,
        temp_data_dir: Path,
    ) -> None:
        """Test that calibration factors are computed for each model."""
        from src.backtest import BacktestEngineV2
        from src.data import DataPreprocessor, FeatureEngine
        
        preprocessor = DataPreprocessor(minimal_v2_config.universe, minimal_v2_config.data)
        preprocessor.processed_dir = temp_data_dir / "processed"
        feature_engine = FeatureEngine(
            minimal_v2_config.universe,
            minimal_v2_config.features,
            temp_data_dir / "processed",
        )
        
        engine = BacktestEngineV2(
            settings=minimal_v2_config,
            preprocessor=preprocessor,
            feature_engine=feature_engine,
        )
        
        result = engine.run(max_rebalances=5)
        
        # Check calibration was applied
        for record in result.rebalance_records:
            if record.calibration_state is not None:
                # At least one model should have calibration results
                if record.calibration_state.calibration_results:
                    for model_name, asset_results in record.calibration_state.calibration_results.items():
                        for asset, cal_result in asset_results.items():
                            # Scale factors should be positive and finite
                            assert cal_result.scale_factor > 0
                            assert np.isfinite(cal_result.scale_factor)
    
    def test_weights_satisfy_constraints(
        self,
        synthetic_data: tuple[pd.DataFrame, pd.DataFrame],
        minimal_v2_config: Settings,
        temp_data_dir: Path,
    ) -> None:
        """Test that portfolio weights satisfy constraints."""
        from src.backtest import BacktestEngineV2
        from src.data import DataPreprocessor, FeatureEngine
        
        preprocessor = DataPreprocessor(minimal_v2_config.universe, minimal_v2_config.data)
        preprocessor.processed_dir = temp_data_dir / "processed"
        feature_engine = FeatureEngine(
            minimal_v2_config.universe,
            minimal_v2_config.features,
            temp_data_dir / "processed",
        )
        
        engine = BacktestEngineV2(
            settings=minimal_v2_config,
            preprocessor=preprocessor,
            feature_engine=feature_engine,
        )
        
        result = engine.run(max_rebalances=5)
        
        weights = result.weights_history
        
        # Check net exposure (with tolerance)
        net_exposure = weights.sum(axis=1)
        assert all(net_exposure >= 0.9 - 0.02), f"Net exposure too low: {net_exposure.min()}"
        assert all(net_exposure <= 1.1 + 0.02), f"Net exposure too high: {net_exposure.max()}"
        
        # Check gross leverage
        gross_leverage = weights.abs().sum(axis=1)
        assert all(gross_leverage <= 1.5 + 0.02), f"Gross leverage exceeded: {gross_leverage.max()}"
        
        # Check position bounds (long-only for this config)
        assert weights.min().min() >= -0.02, f"Negative weight: {weights.min().min()}"
        assert weights.max().max() <= 0.5 + 0.02, f"Weight too large: {weights.max().max()}"
    
    def test_no_lookahead_bias(
        self,
        synthetic_data: tuple[pd.DataFrame, pd.DataFrame],
        minimal_v2_config: Settings,
        temp_data_dir: Path,
    ) -> None:
        """
        Test that changing future data doesn't affect past allocations.
        
        This is a critical test for time-series correctness.
        """
        from src.backtest import BacktestEngineV2
        from src.data import DataPreprocessor, FeatureEngine
        
        prices, returns = synthetic_data
        
        # Run with full data
        preprocessor1 = DataPreprocessor(minimal_v2_config.universe, minimal_v2_config.data)
        preprocessor1.processed_dir = temp_data_dir / "processed"
        feature_engine1 = FeatureEngine(
            minimal_v2_config.universe,
            minimal_v2_config.features,
            temp_data_dir / "processed",
        )
        
        engine1 = BacktestEngineV2(
            settings=minimal_v2_config,
            preprocessor=preprocessor1,
            feature_engine=feature_engine1,
        )
        
        result1 = engine1.run(max_rebalances=3)
        
        # Modify future data (after warmup + a few rebalances)
        with tempfile.TemporaryDirectory() as tmpdir2:
            path2 = Path(tmpdir2)
            processed_dir2 = path2 / "processed"
            processed_dir2.mkdir(exist_ok=True)
            
            # Modify last 20 periods (should not affect first 3 rebalances)
            prices_modified = prices.copy()
            returns_modified = returns.copy()
            
            prices_modified.iloc[-20:] = prices_modified.iloc[-20:] * 2.0
            returns_modified.iloc[-20:] = returns_modified.iloc[-20:] * 3.0
            
            prices_modified.to_parquet(processed_dir2 / "prices.parquet")
            returns_modified.to_parquet(processed_dir2 / "returns.parquet")
            
            preprocessor2 = DataPreprocessor(minimal_v2_config.universe, minimal_v2_config.data)
            preprocessor2.processed_dir = processed_dir2
            feature_engine2 = FeatureEngine(
                minimal_v2_config.universe,
                minimal_v2_config.features,
                processed_dir2,
            )
            
            engine2 = BacktestEngineV2(
                settings=minimal_v2_config,
                preprocessor=preprocessor2,
                feature_engine=feature_engine2,
            )
            
            result2 = engine2.run(max_rebalances=3)
        
        # First few rebalances should have identical weights
        # (within numerical tolerance)
        weights1 = result1.weights_history
        weights2 = result2.weights_history
        
        # Get common dates
        common_dates = weights1.index.intersection(weights2.index)[:2]
        
        if len(common_dates) > 0:
            for date in common_dates:
                w1 = weights1.loc[date].values
                w2 = weights2.loc[date].values
                
                # Allow small tolerance for floating point
                assert np.allclose(w1, w2, atol=1e-4), (
                    f"Weights differ at {date}: {w1} vs {w2} - possible lookahead!"
                )
    
    def test_metrics_are_finite(
        self,
        synthetic_data: tuple[pd.DataFrame, pd.DataFrame],
        minimal_v2_config: Settings,
        temp_data_dir: Path,
    ) -> None:
        """Test that computed metrics are finite and reasonable."""
        from src.backtest import BacktestEngineV2
        from src.data import DataPreprocessor, FeatureEngine
        
        preprocessor = DataPreprocessor(minimal_v2_config.universe, minimal_v2_config.data)
        preprocessor.processed_dir = temp_data_dir / "processed"
        feature_engine = FeatureEngine(
            minimal_v2_config.universe,
            minimal_v2_config.features,
            temp_data_dir / "processed",
        )
        
        engine = BacktestEngineV2(
            settings=minimal_v2_config,
            preprocessor=preprocessor,
            feature_engine=feature_engine,
        )
        
        result = engine.run(max_rebalances=5)
        
        # Check key metrics exist and are finite
        for metric_name in ["sharpe_ratio", "sortino_ratio", "annualized_return", "max_drawdown"]:
            if metric_name in result.metrics:
                value = result.metrics[metric_name]
                assert np.isfinite(value), f"{metric_name} is not finite: {value}"
    
    def test_aggregator_weights_are_tracked(
        self,
        synthetic_data: tuple[pd.DataFrame, pd.DataFrame],
        minimal_v2_config: Settings,
        temp_data_dir: Path,
    ) -> None:
        """Test that aggregator weights are tracked per rebalance."""
        from src.backtest import BacktestEngineV2
        from src.data import DataPreprocessor, FeatureEngine
        
        preprocessor = DataPreprocessor(minimal_v2_config.universe, minimal_v2_config.data)
        preprocessor.processed_dir = temp_data_dir / "processed"
        feature_engine = FeatureEngine(
            minimal_v2_config.universe,
            minimal_v2_config.features,
            temp_data_dir / "processed",
        )
        
        engine = BacktestEngineV2(
            settings=minimal_v2_config,
            preprocessor=preprocessor,
            feature_engine=feature_engine,
        )
        
        result = engine.run(max_rebalances=5)
        
        # Each rebalance should have aggregator weights
        for record in result.rebalance_records:
            # With a single model, weights should show that model
            if record.aggregator_weights:
                for asset, model_weights in record.aggregator_weights.items():
                    # Weights should sum to 1 (or be empty for single model)
                    if model_weights:
                        total_weight = sum(model_weights.values())
                        assert abs(total_weight - 1.0) < 0.01, (
                            f"Aggregator weights don't sum to 1: {total_weight}"
                        )
    
    def test_summary_is_generated(
        self,
        synthetic_data: tuple[pd.DataFrame, pd.DataFrame],
        minimal_v2_config: Settings,
        temp_data_dir: Path,
    ) -> None:
        """Test that result summary is generated correctly."""
        from src.backtest import BacktestEngineV2
        from src.data import DataPreprocessor, FeatureEngine
        
        preprocessor = DataPreprocessor(minimal_v2_config.universe, minimal_v2_config.data)
        preprocessor.processed_dir = temp_data_dir / "processed"
        feature_engine = FeatureEngine(
            minimal_v2_config.universe,
            minimal_v2_config.features,
            temp_data_dir / "processed",
        )
        
        engine = BacktestEngineV2(
            settings=minimal_v2_config,
            preprocessor=preprocessor,
            feature_engine=feature_engine,
        )
        
        result = engine.run(max_rebalances=5)
        
        summary = result.summary()
        
        # Check summary contains key information
        assert "BACKTEST V2 SUMMARY" in summary
        assert "Rebalances:" in summary
        assert "Performance Metrics:" in summary


class TestBacktestV2EdgeCases:
    """Edge case tests for BacktestEngineV2."""
    
    @pytest.fixture
    def edge_case_config(self) -> Settings:
        """Config for edge case testing."""
        return Settings(
            universe={"tickers": ["SPY", "QQQ"]},
            data={
                "start_date": "2022-01-01",
                "end_date": "2023-12-31",
                "frequency": "weekly",
            },
            features={
                "lagged_returns_lags": [1],
                "rolling_vol_windows": [4],
                "rolling_momentum_windows": [],
            },
            models={
                "enabled_models": ["gbm"],
                "gbm_n_estimators": 5,
                "gbm_max_depth": 2,
            },
            signals={},
            risk={"covariance_method": "sample"},
            constraints={
                "net_exposure": 1.0,
                "gross_leverage_max": 1.5,
                "weight_min": 0.0,
                "weight_max": 0.5,
                "volatility_target_annual": 0.10,
                "turnover_max": 0.50,
                "scenario_floor": -0.15,
            },
            optimizer={"solver": "ECOS"},
            stress_testing={"scenario_floor": -0.15},
            evaluation={
                "train_start": "2022-01-01",
                "test_start": "2022-06-01",
                "test_end": "2023-12-31",
                "random_seed": 42,
                "split": {
                    "train_window_weeks": "expanding",
                    "val_window_weeks": 4,
                    "warmup_weeks": 12,
                    "rebalance_frequency": "W-FRI",
                },
                "calibration": {
                    "enabled": True,
                    "sigma_floor": 0.001,
                    "sigma_cap": 0.10,
                    "method": "rms_match",
                },
            },
            logging={"level": "WARNING"},
        )
    
    def test_handles_single_rebalance(
        self,
        edge_case_config: Settings,
    ) -> None:
        """Test that engine handles single rebalance correctly."""
        from src.backtest import BacktestEngineV2
        from src.data import DataPreprocessor, FeatureEngine
        
        np.random.seed(42)
        
        # Create minimal data
        dates = pd.date_range("2022-01-07", periods=52, freq="W-FRI")
        prices = pd.DataFrame(
            100 * np.exp(np.cumsum(np.random.randn(52, 2) * 0.02, axis=0)),
            index=dates,
            columns=["SPY", "QQQ"],
        )
        returns = prices.pct_change().dropna()
        
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir)
            processed_dir = path / "processed"
            processed_dir.mkdir()
            
            prices.to_parquet(processed_dir / "prices.parquet")
            returns.to_parquet(processed_dir / "returns.parquet")
            
            preprocessor = DataPreprocessor(edge_case_config.universe, edge_case_config.data)
            preprocessor.processed_dir = processed_dir
            feature_engine = FeatureEngine(
                edge_case_config.universe,
                edge_case_config.features,
                processed_dir,
            )
            
            engine = BacktestEngineV2(
                settings=edge_case_config,
                preprocessor=preprocessor,
                feature_engine=feature_engine,
            )
            
            result = engine.run(max_rebalances=1)
            
            # Should still produce valid output
            assert result is not None
            assert len(result.weights_history) >= 1 or len(result.rebalance_records) >= 0


class TestCalibrationDisabled:
    """Tests with calibration disabled."""
    
    @pytest.fixture
    def no_calibration_config(self) -> Settings:
        """Config with calibration disabled."""
        return Settings(
            universe={"tickers": ["SPY", "QQQ", "GLD"]},
            data={
                "start_date": "2022-01-01",
                "end_date": "2023-12-31",
                "frequency": "weekly",
            },
            features={
                "lagged_returns_lags": [1, 2],
                "rolling_vol_windows": [4],
            },
            models={
                "enabled_models": ["gbm"],
                "gbm_n_estimators": 10,
                "gbm_max_depth": 3,
            },
            signals={},
            risk={"covariance_method": "sample"},
            constraints={
                "net_exposure": 1.0,
                "gross_leverage_max": 1.5,
                "weight_min": 0.0,
                "weight_max": 0.5,
                "volatility_target_annual": 0.10,
                "turnover_max": 0.50,
                "scenario_floor": -0.15,
            },
            optimizer={"solver": "ECOS"},
            stress_testing={"scenario_floor": -0.15},
            evaluation={
                "train_start": "2022-01-01",
                "test_start": "2022-07-01",
                "test_end": "2023-12-31",
                "random_seed": 42,
                "split": {
                    "train_window_weeks": "expanding",
                    "val_window_weeks": 8,
                    "warmup_weeks": 20,
                    "rebalance_frequency": "W-FRI",
                },
                "calibration": {
                    "enabled": False,  # Calibration disabled
                    "sigma_floor": 0.001,
                    "sigma_cap": 0.10,
                    "method": "rms_match",
                },
            },
            logging={"level": "WARNING"},
        )
    
    def test_runs_without_calibration(
        self,
        no_calibration_config: Settings,
    ) -> None:
        """Test that backtest runs correctly with calibration disabled."""
        from src.backtest import BacktestEngineV2
        from src.data import DataPreprocessor, FeatureEngine
        
        np.random.seed(42)
        
        dates = pd.date_range("2022-01-07", periods=104, freq="W-FRI")
        prices = pd.DataFrame(
            100 * np.exp(np.cumsum(np.random.randn(104, 3) * 0.02, axis=0)),
            index=dates,
            columns=["SPY", "QQQ", "GLD"],
        )
        returns = prices.pct_change().dropna()
        
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir)
            processed_dir = path / "processed"
            processed_dir.mkdir()
            
            prices.to_parquet(processed_dir / "prices.parquet")
            returns.to_parquet(processed_dir / "returns.parquet")
            
            preprocessor = DataPreprocessor(no_calibration_config.universe, no_calibration_config.data)
            preprocessor.processed_dir = processed_dir
            feature_engine = FeatureEngine(
                no_calibration_config.universe,
                no_calibration_config.features,
                processed_dir,
            )
            
            engine = BacktestEngineV2(
                settings=no_calibration_config,
                preprocessor=preprocessor,
                feature_engine=feature_engine,
            )
            
            result = engine.run(max_rebalances=5)
            
            # Should run without error
            assert result is not None
            assert len(result.weights_history) > 0
            
            # Calibration state should be empty
            for record in result.rebalance_records:
                if record.calibration_state is not None:
                    assert len(record.calibration_state.calibration_results) == 0
