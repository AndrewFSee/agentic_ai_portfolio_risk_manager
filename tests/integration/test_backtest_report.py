"""
Integration tests for backtest reporting artifacts.

These tests verify that:
1. Report files exist after a backtest run
2. Key metrics are populated in reports
3. JSON and Markdown reports contain required fields
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import Settings, LoggingConfig
from src.logging.artifacts import ArtifactLogger
from src.backtest import BacktestResult


# ==============================================================================
# TEST FIXTURES
# ==============================================================================


@pytest.fixture
def sample_backtest_result() -> BacktestResult:
    """Create a sample BacktestResult for testing."""
    # Create sample weight history
    dates = pd.date_range("2020-01-03", periods=52, freq="W-FRI")
    tickers = ["SPY", "QQQ", "GLD", "TLT", "IEF"]
    
    np.random.seed(42)
    
    # Random weights that sum to 1
    weights_data = []
    for _ in range(52):
        w = np.random.rand(5)
        w = w / w.sum()
        weights_data.append(dict(zip(tickers, w)))
    
    weights_history = pd.DataFrame(weights_data, index=dates)
    
    # Random returns
    returns_data = {
        "portfolio": np.random.randn(52) * 0.02,
    }
    for ticker in tickers:
        returns_data[ticker] = np.random.randn(52) * 0.02
    
    returns_history = pd.DataFrame(returns_data, index=dates)
    
    # Sample metrics
    metrics = {
        "total_return": 0.15,
        "cagr": 0.15,
        "volatility": 0.12,
        "sharpe_ratio": 1.25,
        "sortino_ratio": 1.8,
        "max_drawdown": -0.10,
        "avg_turnover": 0.15,
        "avg_gross_leverage": 1.05,
        "max_gross_leverage": 1.20,
    }
    
    return BacktestResult(
        weights_history=weights_history,
        returns_history=returns_history,
        metrics=metrics,
        signals_history=[],
        optimization_history=[],
        constraint_violations=[],
        diagnostics=[],
        fallback_count=0,
        stress_scaled_count=2,
    )


@pytest.fixture
def sample_settings() -> Settings:
    """Create sample settings for testing."""
    return Settings()


@pytest.fixture
def artifact_logger(tmp_path) -> ArtifactLogger:
    """Create an artifact logger with temp directory."""
    config = LoggingConfig(artifacts_dir=tmp_path)
    return ArtifactLogger(config, run_id="test_run")


# ==============================================================================
# REPORT EXISTENCE TESTS
# ==============================================================================


class TestReportExistence:
    """Tests that report files are created."""
    
    def test_save_all_creates_run_directory(
        self,
        artifact_logger: ArtifactLogger,
        sample_backtest_result: BacktestResult,
        sample_settings: Settings,
    ):
        """save_all should create a run directory."""
        run_dir = artifact_logger.save_all(sample_backtest_result, sample_settings)
        
        assert run_dir.exists()
        assert run_dir.is_dir()
    
    def test_weights_history_saved(
        self,
        artifact_logger: ArtifactLogger,
        sample_backtest_result: BacktestResult,
        sample_settings: Settings,
    ):
        """Weights history should be saved as parquet and CSV."""
        run_dir = artifact_logger.save_all(sample_backtest_result, sample_settings)
        
        parquet_path = run_dir / "weights_history.parquet"
        csv_path = run_dir / "weights_history.csv"
        
        assert parquet_path.exists(), "weights_history.parquet not created"
        assert csv_path.exists(), "weights_history.csv not created"
    
    def test_returns_history_saved(
        self,
        artifact_logger: ArtifactLogger,
        sample_backtest_result: BacktestResult,
        sample_settings: Settings,
    ):
        """Returns history should be saved as parquet and CSV."""
        run_dir = artifact_logger.save_all(sample_backtest_result, sample_settings)
        
        parquet_path = run_dir / "returns_history.parquet"
        csv_path = run_dir / "returns_history.csv"
        
        assert parquet_path.exists(), "returns_history.parquet not created"
        assert csv_path.exists(), "returns_history.csv not created"
    
    def test_config_saved(
        self,
        artifact_logger: ArtifactLogger,
        sample_backtest_result: BacktestResult,
        sample_settings: Settings,
    ):
        """Config snapshot should be saved as YAML."""
        run_dir = artifact_logger.save_all(sample_backtest_result, sample_settings)
        
        config_path = run_dir / "config.yaml"
        assert config_path.exists(), "config.yaml not created"
    
    def test_json_report_saved(
        self,
        artifact_logger: ArtifactLogger,
        sample_backtest_result: BacktestResult,
        sample_settings: Settings,
    ):
        """JSON model report should be saved."""
        run_dir = artifact_logger.save_all(sample_backtest_result, sample_settings)
        
        json_path = run_dir / "model_report.json"
        assert json_path.exists(), "model_report.json not created"
    
    def test_markdown_report_saved(
        self,
        artifact_logger: ArtifactLogger,
        sample_backtest_result: BacktestResult,
        sample_settings: Settings,
    ):
        """Markdown model report should be saved."""
        run_dir = artifact_logger.save_all(sample_backtest_result, sample_settings)
        
        md_path = run_dir / "model_report.md"
        assert md_path.exists(), "model_report.md not created"


# ==============================================================================
# REPORT CONTENT TESTS
# ==============================================================================


class TestReportContent:
    """Tests that report content is correct and complete."""
    
    def test_json_report_has_required_fields(
        self,
        artifact_logger: ArtifactLogger,
        sample_backtest_result: BacktestResult,
        sample_settings: Settings,
    ):
        """JSON report should contain all required fields."""
        run_dir = artifact_logger.save_all(sample_backtest_result, sample_settings)
        
        with open(run_dir / "model_report.json") as f:
            report = json.load(f)
        
        # Required top-level fields
        assert "run_id" in report
        assert "timestamp" in report
        assert "config" in report
        assert "data_range" in report
        assert "portfolio_metrics" in report
        assert "constraint_violations" in report
        assert "average_weights" in report
    
    def test_json_report_metrics_populated(
        self,
        artifact_logger: ArtifactLogger,
        sample_backtest_result: BacktestResult,
        sample_settings: Settings,
    ):
        """JSON report should have all required metrics."""
        run_dir = artifact_logger.save_all(sample_backtest_result, sample_settings)
        
        with open(run_dir / "model_report.json") as f:
            report = json.load(f)
        
        metrics = report["portfolio_metrics"]
        
        # Required metrics per spec
        required_metrics = [
            "cagr",
            "volatility", 
            "sharpe_ratio",
            "sortino_ratio",
            "max_drawdown",
            "avg_turnover",
        ]
        
        for metric in required_metrics:
            assert metric in metrics, f"Missing metric: {metric}"
            assert metrics[metric] is not None, f"Metric {metric} is None"
    
    def test_json_report_constraint_violations_zero(
        self,
        artifact_logger: ArtifactLogger,
        sample_backtest_result: BacktestResult,
        sample_settings: Settings,
    ):
        """Constraint violations should be tracked (and ideally zero)."""
        run_dir = artifact_logger.save_all(sample_backtest_result, sample_settings)
        
        with open(run_dir / "model_report.json") as f:
            report = json.load(f)
        
        violations = report["constraint_violations"]
        
        assert "total" in violations
        assert violations["total"] == 0, "Expected zero constraint violations"
    
    def test_json_report_weights_complete(
        self,
        artifact_logger: ArtifactLogger,
        sample_backtest_result: BacktestResult,
        sample_settings: Settings,
    ):
        """Average weights should include all assets."""
        run_dir = artifact_logger.save_all(sample_backtest_result, sample_settings)
        
        with open(run_dir / "model_report.json") as f:
            report = json.load(f)
        
        avg_weights = report["average_weights"]
        expected_tickers = ["SPY", "QQQ", "GLD", "TLT", "IEF"]
        
        for ticker in expected_tickers:
            assert ticker in avg_weights, f"Missing ticker in avg_weights: {ticker}"
    
    def test_markdown_report_has_sections(
        self,
        artifact_logger: ArtifactLogger,
        sample_backtest_result: BacktestResult,
        sample_settings: Settings,
    ):
        """Markdown report should have key sections."""
        run_dir = artifact_logger.save_all(sample_backtest_result, sample_settings)
        
        with open(run_dir / "model_report.md") as f:
            content = f.read()
        
        required_sections = [
            "# Backtest Report",
            "## Configuration",
            "## Data Range",
            "## Performance Metrics",
            "## Constraint Compliance",
            "## Average Weights",
        ]
        
        for section in required_sections:
            assert section in content, f"Missing section: {section}"
    
    def test_weights_history_loadable(
        self,
        artifact_logger: ArtifactLogger,
        sample_backtest_result: BacktestResult,
        sample_settings: Settings,
    ):
        """Saved weights should be loadable and match original."""
        run_dir = artifact_logger.save_all(sample_backtest_result, sample_settings)
        
        loaded_weights = pd.read_parquet(run_dir / "weights_history.parquet")
        
        # Check shape matches
        assert loaded_weights.shape == sample_backtest_result.weights_history.shape
        
        # Check columns match
        assert list(loaded_weights.columns) == list(sample_backtest_result.weights_history.columns)


# ==============================================================================
# METRIC COMPUTATION TESTS
# ==============================================================================


class TestMetricValues:
    """Tests that metric values are reasonable."""
    
    def test_sharpe_ratio_reasonable(
        self,
        artifact_logger: ArtifactLogger,
        sample_backtest_result: BacktestResult,
        sample_settings: Settings,
    ):
        """Sharpe ratio should be in reasonable range."""
        run_dir = artifact_logger.save_all(sample_backtest_result, sample_settings)
        
        with open(run_dir / "model_report.json") as f:
            report = json.load(f)
        
        sharpe = report["portfolio_metrics"]["sharpe_ratio"]
        
        # Sharpe typically between -3 and 3 for reasonable strategies
        assert -5 <= sharpe <= 5, f"Sharpe ratio {sharpe} out of reasonable range"
    
    def test_volatility_is_positive(
        self,
        artifact_logger: ArtifactLogger,
        sample_backtest_result: BacktestResult,
        sample_settings: Settings,
    ):
        """Volatility should be positive."""
        run_dir = artifact_logger.save_all(sample_backtest_result, sample_settings)
        
        with open(run_dir / "model_report.json") as f:
            report = json.load(f)
        
        vol = report["portfolio_metrics"]["volatility"]
        
        assert vol > 0, "Volatility should be positive"
    
    def test_max_drawdown_is_negative_or_zero(
        self,
        artifact_logger: ArtifactLogger,
        sample_backtest_result: BacktestResult,
        sample_settings: Settings,
    ):
        """Max drawdown should be <= 0."""
        run_dir = artifact_logger.save_all(sample_backtest_result, sample_settings)
        
        with open(run_dir / "model_report.json") as f:
            report = json.load(f)
        
        mdd = report["portfolio_metrics"]["max_drawdown"]
        
        assert mdd <= 0, "Max drawdown should be non-positive"


# ==============================================================================
# RUN TESTS
# ==============================================================================


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
