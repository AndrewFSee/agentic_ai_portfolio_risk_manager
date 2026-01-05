"""
Unit tests for tearsheet data preparation functions.

Tests focus on data shapes and columns, not visual output.
"""

import numpy as np
import pandas as pd
import pytest

from src.reporting.plots import (
    prepare_equity_data,
    prepare_drawdown_data,
    prepare_rolling_metrics,
    prepare_exposure_data,
    prepare_turnover_data,
    _compute_equity_curve,
    _compute_drawdown,
    _compute_rolling_vol,
    _compute_rolling_sharpe,
)
from src.reporting.tearsheet import TearsheetData, TearsheetGenerator


@pytest.fixture
def sample_returns() -> pd.Series:
    """Sample return series for testing."""
    np.random.seed(42)
    dates = pd.date_range("2020-01-03", periods=100, freq="W-FRI")
    returns = pd.Series(
        np.random.normal(0.002, 0.02, 100),
        index=dates,
        name="portfolio_return",
    )
    return returns


@pytest.fixture
def sample_weights() -> pd.DataFrame:
    """Sample weights DataFrame for testing."""
    np.random.seed(42)
    dates = pd.date_range("2020-01-03", periods=50, freq="W-FRI")
    tickers = ["SPY", "TLT", "GLD"]
    
    weights = []
    for _ in range(50):
        w = np.random.dirichlet([1, 1, 1])
        weights.append(w)
    
    return pd.DataFrame(weights, index=dates, columns=tickers)


class TestEquityCurveData:
    """Tests for equity curve data preparation."""
    
    def test_prepare_equity_data_shape(self, sample_returns: pd.Series) -> None:
        """Should return DataFrame with correct columns."""
        result = prepare_equity_data(sample_returns)
        
        assert isinstance(result, pd.DataFrame)
        assert "date" in result.columns
        assert "cumulative_return" in result.columns
        assert len(result) == len(sample_returns)
    
    def test_equity_curve_starts_at_one(self, sample_returns: pd.Series) -> None:
        """Equity curve should start at 1+first_return."""
        equity = _compute_equity_curve(sample_returns)
        
        expected_first = 1 + sample_returns.iloc[0]
        assert abs(equity.iloc[0] - expected_first) < 1e-10
    
    def test_equity_curve_compounding(self) -> None:
        """Equity should compound correctly."""
        returns = pd.Series([0.1, 0.1, -0.1])  # 10%, 10%, -10%
        equity = _compute_equity_curve(returns)
        
        # (1.1) * (1.1) * (0.9) = 1.089
        expected = 1.1 * 1.1 * 0.9
        assert abs(equity.iloc[-1] - expected) < 1e-10


class TestDrawdownData:
    """Tests for drawdown data preparation."""
    
    def test_prepare_drawdown_shape(self, sample_returns: pd.Series) -> None:
        """Should return DataFrame with correct columns."""
        result = prepare_drawdown_data(sample_returns)
        
        assert isinstance(result, pd.DataFrame)
        assert "date" in result.columns
        assert "drawdown" in result.columns
        assert len(result) == len(sample_returns)
    
    def test_drawdown_never_positive(self, sample_returns: pd.Series) -> None:
        """Drawdown should always be <= 0."""
        equity = _compute_equity_curve(sample_returns)
        dd = _compute_drawdown(equity)
        
        assert (dd <= 0).all()
    
    def test_drawdown_at_peak_is_zero(self) -> None:
        """Drawdown at peak should be zero."""
        returns = pd.Series([0.1, 0.1, 0.1])  # All positive
        equity = _compute_equity_curve(returns)
        dd = _compute_drawdown(equity)
        
        # At each step we're at a new high, so DD = 0
        assert (dd == 0).all()


class TestRollingMetrics:
    """Tests for rolling volatility and Sharpe."""
    
    def test_prepare_rolling_metrics_shape(self, sample_returns: pd.Series) -> None:
        """Should return DataFrame with correct columns."""
        result = prepare_rolling_metrics(sample_returns)
        
        assert isinstance(result, pd.DataFrame)
        assert "date" in result.columns
        assert "rolling_vol" in result.columns
        assert "rolling_sharpe" in result.columns
    
    def test_rolling_vol_positive(self, sample_returns: pd.Series) -> None:
        """Rolling volatility should be non-negative."""
        rolling_vol = _compute_rolling_vol(sample_returns, window=12)
        
        assert (rolling_vol.dropna() >= 0).all()
    
    def test_rolling_vol_annualized(self) -> None:
        """Rolling vol should be annualized (sqrt(52) factor)."""
        # Constant return with known vol
        np.random.seed(42)
        returns = pd.Series(np.random.normal(0, 0.02, 50))
        
        rolling_vol = _compute_rolling_vol(returns, window=20)
        
        # Should be around 0.02 * sqrt(52) ≈ 0.144
        expected = 0.02 * np.sqrt(52)
        actual_mean = rolling_vol.dropna().mean()
        
        # Allow 50% tolerance due to randomness
        assert abs(actual_mean - expected) / expected < 0.5
    
    def test_rolling_sharpe_reasonable(self, sample_returns: pd.Series) -> None:
        """Rolling Sharpe should be in reasonable range."""
        rolling_sharpe = _compute_rolling_sharpe(sample_returns, window=26)
        valid = rolling_sharpe.dropna()
        
        # Sharpe typically between -3 and 3
        assert (valid > -5).all()
        assert (valid < 5).all()


class TestExposureData:
    """Tests for exposure data preparation."""
    
    def test_prepare_exposure_data_shape(self, sample_weights: pd.DataFrame) -> None:
        """Should return DataFrame with correct columns."""
        result = prepare_exposure_data(sample_weights)
        
        assert isinstance(result, pd.DataFrame)
        assert "date" in result.columns
        assert "gross_exposure" in result.columns
        assert "net_exposure" in result.columns
        assert len(result) == len(sample_weights)
    
    def test_gross_exposure_always_positive(self, sample_weights: pd.DataFrame) -> None:
        """Gross exposure should always be positive."""
        result = prepare_exposure_data(sample_weights)
        
        assert (result["gross_exposure"] > 0).all()
    
    def test_long_only_gross_equals_net(self) -> None:
        """For long-only, gross = net = sum of weights."""
        weights = pd.DataFrame({
            "A": [0.3, 0.4],
            "B": [0.3, 0.3],
            "C": [0.4, 0.3],
        })
        
        result = prepare_exposure_data(weights)
        
        assert np.allclose(result["gross_exposure"], result["net_exposure"])
    
    def test_with_shorts_gross_differs_from_net(self) -> None:
        """With shorts, gross should differ from net."""
        weights = pd.DataFrame({
            "A": [0.5, 0.6],
            "B": [-0.2, -0.1],  # Short
            "C": [0.7, 0.5],
        })
        
        result = prepare_exposure_data(weights)
        
        # Gross = sum of abs = 0.5+0.2+0.7 = 1.4
        assert result["gross_exposure"].iloc[0] == pytest.approx(1.4)
        # Net = sum = 0.5-0.2+0.7 = 1.0
        assert result["net_exposure"].iloc[0] == pytest.approx(1.0)


class TestTurnoverData:
    """Tests for turnover data preparation."""
    
    def test_prepare_turnover_data_shape(self, sample_weights: pd.DataFrame) -> None:
        """Should return DataFrame with correct columns."""
        result = prepare_turnover_data(sample_weights)
        
        assert isinstance(result, pd.DataFrame)
        assert "date" in result.columns
        assert "turnover" in result.columns
        assert len(result) == len(sample_weights)
    
    def test_first_turnover_is_initial_weights(self) -> None:
        """First turnover should be sum of initial absolute weights."""
        weights = pd.DataFrame({
            "A": [0.3, 0.4],
            "B": [0.3, 0.3],
            "C": [0.4, 0.3],
        })
        
        result = prepare_turnover_data(weights)
        
        # Initial turnover = from 0 to initial = sum of abs weights
        expected = 0.3 + 0.3 + 0.4
        assert result["turnover"].iloc[0] == pytest.approx(expected)
    
    def test_no_change_zero_turnover(self) -> None:
        """No weight change should give zero turnover."""
        weights = pd.DataFrame({
            "A": [0.5, 0.5, 0.5],
            "B": [0.5, 0.5, 0.5],
        })
        
        result = prepare_turnover_data(weights)
        
        # After first rebalance, turnover should be 0
        assert result["turnover"].iloc[1] == pytest.approx(0.0)
        assert result["turnover"].iloc[2] == pytest.approx(0.0)


class TestTearsheetData:
    """Tests for TearsheetData dataclass."""
    
    def test_tearsheet_data_creation(
        self,
        sample_returns: pd.Series,
        sample_weights: pd.DataFrame,
    ) -> None:
        """Should create TearsheetData with required fields."""
        data = TearsheetData(
            metrics={"sharpe_ratio": 1.5},
            benchmark_metrics={},
            weights_df=sample_weights,
            returns_series=sample_returns,
        )
        
        assert data.metrics["sharpe_ratio"] == 1.5
        assert len(data.weights_df) == 50
        assert len(data.returns_series) == 100
    
    def test_tearsheet_data_with_benchmarks(
        self,
        sample_returns: pd.Series,
        sample_weights: pd.DataFrame,
    ) -> None:
        """Should handle benchmark data."""
        benchmark_returns = {"equal_weight": sample_returns * 0.9}
        benchmark_metrics = {"equal_weight": {"sharpe_ratio": 1.2}}
        
        data = TearsheetData(
            metrics={"sharpe_ratio": 1.5},
            benchmark_metrics=benchmark_metrics,
            weights_df=sample_weights,
            returns_series=sample_returns,
            benchmark_returns=benchmark_returns,
        )
        
        assert "equal_weight" in data.benchmark_metrics
        assert "equal_weight" in data.benchmark_returns


class TestTearsheetGenerator:
    """Tests for TearsheetGenerator (without actual chart generation)."""
    
    def test_generator_initialization(self, tmp_path) -> None:
        """Should initialize with output directory."""
        generator = TearsheetGenerator(tmp_path / "output")
        
        assert generator.output_dir.exists()
    
    def test_build_performance_table(
        self,
        tmp_path,
        sample_returns: pd.Series,
        sample_weights: pd.DataFrame,
    ) -> None:
        """Should build performance table HTML."""
        generator = TearsheetGenerator(tmp_path)
        
        data = TearsheetData(
            metrics={
                "sharpe_ratio": 1.5,
                "sortino_ratio": 2.0,
                "annualized_return": 0.12,
                "max_drawdown": -0.15,
            },
            benchmark_metrics={},
            weights_df=sample_weights,
            returns_series=sample_returns,
        )
        
        table_html = generator._build_performance_table(data)
        
        assert "Sharpe Ratio" in table_html
        assert "1.50" in table_html or "1.5" in table_html
        assert "CAGR" in table_html
    
    def test_build_benchmark_table(
        self,
        tmp_path,
        sample_returns: pd.Series,
        sample_weights: pd.DataFrame,
    ) -> None:
        """Should build benchmark comparison table."""
        generator = TearsheetGenerator(tmp_path)
        
        data = TearsheetData(
            metrics={
                "sharpe_ratio": 1.5,
                "sortino_ratio": 2.0,
                "annualized_return": 0.12,
                "max_drawdown": -0.15,
                "volatility": 0.10,
            },
            benchmark_metrics={
                "equal_weight": {
                    "sharpe_ratio": 1.2,
                    "sortino_ratio": 1.5,
                    "annualized_return": 0.10,
                    "max_drawdown": -0.12,
                    "volatility": 0.09,
                }
            },
            weights_df=sample_weights,
            returns_series=sample_returns,
        )
        
        table_html = generator._build_benchmark_table(data)
        
        assert "Model Portfolio" in table_html
        assert "equal_weight" in table_html
