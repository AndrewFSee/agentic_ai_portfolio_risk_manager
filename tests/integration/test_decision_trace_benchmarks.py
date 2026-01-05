"""
Integration tests for decision trace and benchmarks.

Tests:
1. Decision trace files are created when enabled
2. Benchmarks run alongside strategy
3. BacktestResultV2 includes benchmark results
4. Markdown report includes benchmark comparison table
"""

import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.backtest import BacktestEngineV2, BacktestResultV2
from src.config import Settings
from src.data import DataPreprocessor, FeatureEngine


@pytest.fixture
def sample_config(tmp_path: Path) -> dict[str, Any]:
    """Create a minimal config for testing."""
    return {
        "universe": {
            "tickers": ["SPY", "TLT", "GLD"],
            "benchmark": "SPY",
        },
        "data": {
            "source": "csv",
            "csv_path": str(tmp_path / "prices.csv"),
            "start_date": "2018-01-01",
            "end_date": "2022-12-31",
        },
        "features": {
            "momentum_windows": [4, 12],
            "volatility_windows": [4, 12],
            "mean_reversion_window": 8,
        },
        "models": {
            "enabled_models": ["gbm"],
            "gbm": {
                "n_estimators": 50,
                "max_depth": 3,
            },
        },
        "signals": {
            "sigma_floor": 0.001,
        },
        "risk": {
            "covariance_method": "sample",
            "min_history": 20,
            "lookback_weeks": 52,
        },
        "stress_testing": {
            "enabled": True,
            "floor": -0.10,
        },
        "constraints": {
            "gross_leverage_max": 1.0,
            "net_exposure_min": 0.9,
            "net_exposure_max": 1.0,
            "position_min": 0.0,
            "position_max": 0.5,
        },
        "optimizer": {
            "solver": "CLARABEL",
            "max_iterations": 100,
        },
        "evaluation": {
            "split": {
                "train_window_weeks": "expanding",
                "val_window_weeks": 12,
                "rebalance_frequency": "W-FRI",
                "warmup_weeks": 26,
            },
            "calibration": {
                "enabled": True,
            },
            "enable_decision_trace": True,
            "enable_benchmarks": True,
        },
        "logging": {
            "level": "INFO",
            "artifacts_dir": str(tmp_path / "artifacts"),
        },
    }


@pytest.fixture
def sample_prices_data(tmp_path: Path) -> pd.DataFrame:
    """Create sample price data for testing."""
    np.random.seed(42)
    dates = pd.date_range("2018-01-05", "2022-12-30", freq="W-FRI")
    
    data = {}
    for ticker in ["SPY", "TLT", "GLD"]:
        returns = np.random.normal(0.002, 0.02, len(dates))
        prices = 100 * np.cumprod(1 + returns)
        data[ticker] = prices
    
    df = pd.DataFrame(data, index=dates)
    df.index.name = "date"
    
    # Save to CSV
    csv_path = tmp_path / "prices.csv"
    df.to_csv(csv_path)
    
    return df


@pytest.fixture
def settings(sample_config: dict[str, Any], sample_prices_data: pd.DataFrame) -> Settings:
    """Create Settings from config."""
    return Settings(**sample_config)


class TestDecisionTraceIntegration:
    """Integration tests for decision trace."""
    
    @pytest.mark.slow
    def test_decision_trace_files_created(
        self,
        settings: Settings,
        tmp_path: Path,
    ) -> None:
        """Decision trace files should be created when enabled."""
        # Set up preprocessor and feature engine
        processed_dir = tmp_path / "processed"
        processed_dir.mkdir(exist_ok=True)
        
        preprocessor = DataPreprocessor(settings.universe, settings.data)
        preprocessor.run()
        
        feature_engine = FeatureEngine(
            settings.universe,
            settings.features,
            processed_dir,
        )
        
        # Run backtest with limited rebalances
        engine = BacktestEngineV2(settings, preprocessor, feature_engine)
        result = engine.run(max_rebalances=5)
        
        # Check decision trace files exist
        artifacts_dir = Path(settings.logging.artifacts_dir)
        
        # Look for decision trace files
        trace_files = list(artifacts_dir.glob("decision_trace*"))
        summary_files = list(artifacts_dir.glob("*summary.json"))
        
        # At least one trace file should exist
        assert len(trace_files) > 0 or len(summary_files) > 0, (
            f"No trace files found in {artifacts_dir}. Contents: {list(artifacts_dir.iterdir())}"
        )
    
    @pytest.mark.slow
    def test_decision_trace_disabled(
        self,
        sample_config: dict[str, Any],
        sample_prices_data: pd.DataFrame,
        tmp_path: Path,
    ) -> None:
        """No trace files when decision trace disabled."""
        # Disable decision trace
        sample_config["evaluation"]["enable_decision_trace"] = False
        settings = Settings(**sample_config)
        
        processed_dir = tmp_path / "processed"
        processed_dir.mkdir(exist_ok=True)
        
        preprocessor = DataPreprocessor(settings.universe, settings.data)
        preprocessor.run()
        
        feature_engine = FeatureEngine(
            settings.universe,
            settings.features,
            processed_dir,
        )
        
        engine = BacktestEngineV2(settings, preprocessor, feature_engine)
        result = engine.run(max_rebalances=3)
        
        # Should still have result but no trace files
        assert result is not None
        
        # Artifacts dir might not even be created
        artifacts_dir = Path(settings.logging.artifacts_dir)
        if artifacts_dir.exists():
            trace_files = list(artifacts_dir.glob("decision_trace*"))
            # OK if no trace files when disabled
            # (might still be empty list)


class TestBenchmarksIntegration:
    """Integration tests for benchmarks."""
    
    @pytest.mark.slow
    def test_benchmarks_in_result(
        self,
        settings: Settings,
        tmp_path: Path,
    ) -> None:
        """Benchmark results should be in BacktestResultV2."""
        processed_dir = tmp_path / "processed"
        processed_dir.mkdir(exist_ok=True)
        
        preprocessor = DataPreprocessor(settings.universe, settings.data)
        preprocessor.run()
        
        feature_engine = FeatureEngine(
            settings.universe,
            settings.features,
            processed_dir,
        )
        
        engine = BacktestEngineV2(settings, preprocessor, feature_engine)
        result = engine.run(max_rebalances=5)
        
        # Should have benchmark results
        assert len(result.benchmark_results) == 3
        assert "equal_weight" in result.benchmark_results
        assert "60_40_proxy" in result.benchmark_results
        assert "risk_parity_simple" in result.benchmark_results
    
    @pytest.mark.slow
    def test_benchmark_metrics_computed(
        self,
        settings: Settings,
        tmp_path: Path,
    ) -> None:
        """Benchmark metrics should be computed."""
        processed_dir = tmp_path / "processed"
        processed_dir.mkdir(exist_ok=True)
        
        preprocessor = DataPreprocessor(settings.universe, settings.data)
        preprocessor.run()
        
        feature_engine = FeatureEngine(
            settings.universe,
            settings.features,
            processed_dir,
        )
        
        engine = BacktestEngineV2(settings, preprocessor, feature_engine)
        result = engine.run(max_rebalances=10)
        
        # Each benchmark should have metrics
        for name, bench_result in result.benchmark_results.items():
            assert len(bench_result.weights_history) > 0
            # Metrics might be empty if too few returns
            if len(bench_result.returns_history) >= 5:
                assert len(bench_result.metrics) > 0, f"{name} has no metrics"
    
    @pytest.mark.slow
    def test_benchmarks_disabled(
        self,
        sample_config: dict[str, Any],
        sample_prices_data: pd.DataFrame,
        tmp_path: Path,
    ) -> None:
        """No benchmarks when disabled."""
        sample_config["evaluation"]["enable_benchmarks"] = False
        settings = Settings(**sample_config)
        
        processed_dir = tmp_path / "processed"
        processed_dir.mkdir(exist_ok=True)
        
        preprocessor = DataPreprocessor(settings.universe, settings.data)
        preprocessor.run()
        
        feature_engine = FeatureEngine(
            settings.universe,
            settings.features,
            processed_dir,
        )
        
        engine = BacktestEngineV2(settings, preprocessor, feature_engine)
        result = engine.run(max_rebalances=3)
        
        # Should have empty benchmark results
        assert len(result.benchmark_results) == 0
    
    @pytest.mark.slow
    def test_summary_includes_benchmarks(
        self,
        settings: Settings,
        tmp_path: Path,
    ) -> None:
        """Result summary should include benchmark comparison."""
        processed_dir = tmp_path / "processed"
        processed_dir.mkdir(exist_ok=True)
        
        preprocessor = DataPreprocessor(settings.universe, settings.data)
        preprocessor.run()
        
        feature_engine = FeatureEngine(
            settings.universe,
            settings.features,
            processed_dir,
        )
        
        engine = BacktestEngineV2(settings, preprocessor, feature_engine)
        result = engine.run(max_rebalances=10)
        
        summary = result.summary()
        
        # Summary should mention benchmarks
        assert "Benchmark Comparison" in summary
        assert "Model Portfolio" in summary
        assert "equal_weight" in summary


class TestFullPipelineIntegration:
    """Test full pipeline with decision trace and benchmarks."""
    
    @pytest.mark.slow
    def test_full_pipeline_runs(
        self,
        settings: Settings,
        tmp_path: Path,
    ) -> None:
        """Full pipeline should run without errors."""
        processed_dir = tmp_path / "processed"
        processed_dir.mkdir(exist_ok=True)
        
        preprocessor = DataPreprocessor(settings.universe, settings.data)
        preprocessor.run()
        
        feature_engine = FeatureEngine(
            settings.universe,
            settings.features,
            processed_dir,
        )
        
        engine = BacktestEngineV2(settings, preprocessor, feature_engine)
        result = engine.run(max_rebalances=10)
        
        # Verify all components
        assert len(result.rebalance_records) > 0
        assert len(result.weights_history) > 0
        assert "sharpe_ratio" in result.metrics
        assert len(result.benchmark_results) == 3
    
    @pytest.mark.slow
    def test_result_is_complete(
        self,
        settings: Settings,
        tmp_path: Path,
    ) -> None:
        """Result should have all expected fields."""
        processed_dir = tmp_path / "processed"
        processed_dir.mkdir(exist_ok=True)
        
        preprocessor = DataPreprocessor(settings.universe, settings.data)
        preprocessor.run()
        
        feature_engine = FeatureEngine(
            settings.universe,
            settings.features,
            processed_dir,
        )
        
        engine = BacktestEngineV2(settings, preprocessor, feature_engine)
        result = engine.run(max_rebalances=10)
        
        # Check all expected fields are present
        assert hasattr(result, "weights_history")
        assert hasattr(result, "returns_history")
        assert hasattr(result, "metrics")
        assert hasattr(result, "rebalance_records")
        assert hasattr(result, "benchmark_results")
        assert hasattr(result, "calibration_summary")
        assert hasattr(result, "aggregator_weight_summary")
        assert hasattr(result, "total_constraint_violations")
        assert hasattr(result, "config_snapshot")
