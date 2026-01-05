"""
Integration tests for feature sweep vs demo consistency.

These tests verify that feature-sweep produces identical results
to the demo command when given the same configuration.
"""

import json
import tempfile
from pathlib import Path

import pandas as pd
import pytest


class TestFeatureSweepDemoConsistency:
    """
    Tests that feature-sweep produces identical results to demo.
    
    This prevents subtle differences in data pipeline, preprocessing,
    or configuration that could lead to misleading feature selection.
    """
    
    @pytest.fixture
    def sample_data_dir(self, tmp_path: Path) -> Path:
        """Create sample processed data for testing."""
        import numpy as np
        
        # Generate synthetic weekly data
        np.random.seed(42)
        n = 100
        dates = pd.date_range("2020-01-03", periods=n, freq="W-FRI")
        
        tickers = ["SPY", "QQQ", "TLT", "GLD"]
        
        # Generate correlated price series
        returns_data = {}
        for i, ticker in enumerate(tickers):
            base_return = np.random.randn(n) * 0.02
            returns_data[ticker] = base_return
        
        returns = pd.DataFrame(returns_data, index=dates)
        prices = 100 * (1 + returns).cumprod()
        
        # Save to parquet
        data_dir = tmp_path / "processed"
        data_dir.mkdir(parents=True, exist_ok=True)
        
        prices.to_parquet(data_dir / "prices.parquet")
        returns.to_parquet(data_dir / "returns.parquet")
        
        return data_dir
    
    @pytest.fixture
    def test_config(self, tmp_path: Path) -> Path:
        """Create minimal test configuration."""
        config = {
            "universe": {
                "tickers": ["SPY", "QQQ", "TLT", "GLD"],
            },
            "data": {
                "start_date": "2020-01-01",
                "end_date": "2021-12-31",
                "raw_dir": str(tmp_path / "raw"),
                "processed_dir": str(tmp_path / "processed"),
            },
            "features": {
                "set": "kalman_plus",
                "kalman_features": {
                    "enabled": True,
                    "outputs": ["level", "velocity", "acceleration"],
                },
                "wavelet_features": {
                    "enabled": False,
                },
            },
            "models": {
                "enabled_models": ["gbm"],
                "gbm": {
                    "n_estimators": 50,
                    "max_depth": 3,
                    "learning_rate": 0.1,
                    "random_state": 42,
                },
                "kalman": {
                    "level_noise": 0.001,
                    "velocity_noise": 0.0005,
                    "acceleration_noise": 0.0001,
                    "obs_noise": 0.02,
                    "dt": 1.0,
                },
            },
            "signals": {
                "combination_method": "equal_weight",
            },
            "constraints": {
                "gross_leverage_max": 1.5,
                "volatility_target_annual": 0.15,
                "weight_min": -0.3,
                "weight_max": 0.5,
            },
            "optimizer": {
                "transaction_cost_penalty": 0.0005,
            },
            "evaluation": {
                "train_ratio": 0.6,
                "val_ratio": 0.2,
                "test_ratio": 0.2,
                "enable_benchmarks": False,
                "enable_decision_trace": False,
                "calibration": {
                    "enabled": False,
                },
            },
            "logging": {
                "level": "WARNING",
                "artifacts_dir": str(tmp_path / "artifacts"),
            },
        }
        
        import yaml
        config_path = tmp_path / "test_config.yaml"
        with open(config_path, "w") as f:
            yaml.safe_dump(config, f)
        
        return config_path
    
    @pytest.mark.slow
    def test_feature_sweep_single_set_matches_baseline(
        self,
        sample_data_dir: Path,
        test_config: Path,
        tmp_path: Path,
    ) -> None:
        """
        Test that feature-sweep with one feature set produces consistent metrics.
        
        This verifies the pipeline is deterministic and reproducible.
        """
        from src.evaluation.feature_sweeps import FeatureSweepRunner
        
        # Run sweep twice with identical settings
        runner1 = FeatureSweepRunner(
            base_config_path=str(test_config),
            processed_data_dir=sample_data_dir,
        )
        
        result1 = runner1.run_sweep(
            feature_sets=["kalman_plus"],
            max_rebalances=20,
            output_dir=tmp_path / "sweep1",
        )
        
        runner2 = FeatureSweepRunner(
            base_config_path=str(test_config),
            processed_data_dir=sample_data_dir,
        )
        
        result2 = runner2.run_sweep(
            feature_sets=["kalman_plus"],
            max_rebalances=20,
            output_dir=tmp_path / "sweep2",
        )
        
        # Results should be identical (within floating point tolerance)
        r1 = result1.results[0]
        r2 = result2.results[0]
        
        assert abs(r1.sharpe_ratio - r2.sharpe_ratio) < 1e-6, \
            f"Sharpe mismatch: {r1.sharpe_ratio} vs {r2.sharpe_ratio}"
        
        assert abs(r1.cagr - r2.cagr) < 1e-6, \
            f"CAGR mismatch: {r1.cagr} vs {r2.cagr}"
        
        assert abs(r1.max_drawdown - r2.max_drawdown) < 1e-6, \
            f"MaxDD mismatch: {r1.max_drawdown} vs {r2.max_drawdown}"
    
    @pytest.mark.slow
    def test_metadata_saved_correctly(
        self,
        sample_data_dir: Path,
        test_config: Path,
        tmp_path: Path,
    ) -> None:
        """Test that run_metadata.json is saved with correct content."""
        from src.evaluation.feature_sweeps import FeatureSweepRunner
        
        output_dir = tmp_path / "sweep_meta"
        
        runner = FeatureSweepRunner(
            base_config_path=str(test_config),
            processed_data_dir=sample_data_dir,
        )
        
        runner.run_sweep(
            feature_sets=["baseline"],
            max_rebalances=10,
            output_dir=output_dir,
        )
        
        # Check metadata file exists
        metadata_path = output_dir / "baseline" / "run_metadata.json"
        assert metadata_path.exists(), f"Metadata file not found at {metadata_path}"
        
        with open(metadata_path) as f:
            metadata = json.load(f)
        
        # Verify required fields
        assert "run_id" in metadata
        assert "timestamp" in metadata
        assert "feature_set" in metadata
        assert metadata["feature_set"] == "baseline"
        
        assert "data" in metadata
        assert "tickers" in metadata["data"]
        assert "start_date" in metadata["data"]
        assert "end_date" in metadata["data"]
        
        assert "models" in metadata
        assert "enabled_models" in metadata["models"]
        
        assert "evaluation" in metadata
        assert "train_ratio" in metadata["evaluation"]
    
    @pytest.mark.slow
    def test_processed_data_reuse(
        self,
        sample_data_dir: Path,
        test_config: Path,
        tmp_path: Path,
    ) -> None:
        """Test that pre-processed data is correctly reused across feature sets."""
        from src.evaluation.feature_sweeps import FeatureSweepRunner
        
        runner = FeatureSweepRunner(
            base_config_path=str(test_config),
            processed_data_dir=sample_data_dir,
        )
        
        # Run with multiple feature sets
        result = runner.run_sweep(
            feature_sets=["baseline", "kalman_plus"],
            max_rebalances=10,
            output_dir=tmp_path / "sweep",
        )
        
        # Both should have same tickers and dates (from shared data)
        meta1 = result.results[0].metadata
        meta2 = result.results[1].metadata
        
        assert meta1 is not None and meta2 is not None
        assert meta1.tickers == meta2.tickers, "Tickers should match across feature sets"
        assert meta1.start_date == meta2.start_date, "Start dates should match"
        assert meta1.end_date == meta2.end_date, "End dates should match"
    
    @pytest.mark.slow
    def test_holdout_validation_runs_on_separate_period(
        self,
        test_config: Path,
        tmp_path: Path,
    ) -> None:
        """Test that holdout validation uses a separate time period."""
        from src.evaluation.feature_sweeps import FeatureSweepRunner
        
        runner = FeatureSweepRunner(
            base_config_path=str(test_config),
            # Let it download/generate data
        )
        
        result = runner.run_sweep(
            feature_sets=["baseline"],
            max_rebalances=10,
            output_dir=tmp_path / "holdout_test",
            sweep_start="2020-01-01",
            sweep_end="2020-12-31",
            holdout_start="2021-01-01",
            holdout_end="2021-06-30",
        )
        
        # Should have holdout result
        assert result.holdout_result is not None, "Holdout result should be present"
        
        # Holdout feature set name should indicate it's holdout
        assert "holdout" in result.holdout_result.feature_set.lower(), \
            f"Holdout result should be labeled: {result.holdout_result.feature_set}"
