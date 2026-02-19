"""
Unit tests for benchmark strategies.

Tests:
1. Equal weight returns valid weights
2. 60/40 returns correct allocation
3. Risk parity returns inverse-vol weights
4. All benchmarks sum to 1 (fully invested)
5. All benchmarks are long-only
"""

from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.backtest.benchmarks import (
    BenchmarkResult,
    BenchmarkStrategy,
    EqualWeightBenchmark,
    RiskParitySimpleBenchmark,
    SixtyFortyBenchmark,
    create_benchmark,
    run_all_benchmarks,
)


@pytest.fixture
def sample_tickers() -> list[str]:
    """Sample tickers for testing."""
    return ["SPY", "TLT", "GLD", "VNQ"]


@pytest.fixture
def sample_prices(sample_tickers: list[str]) -> pd.DataFrame:
    """Sample price history for testing."""
    np.random.seed(42)
    n_periods = 100
    dates = pd.date_range("2020-01-03", periods=n_periods, freq="W-FRI")
    
    # Generate random walk prices
    data = {}
    for ticker in sample_tickers:
        returns = np.random.normal(0.002, 0.02, n_periods)
        prices = 100 * np.cumprod(1 + returns)
        data[ticker] = prices
    
    return pd.DataFrame(data, index=dates)


@pytest.fixture
def sample_returns(sample_prices: pd.DataFrame) -> pd.DataFrame:
    """Sample returns from prices."""
    return sample_prices.pct_change().dropna()


@pytest.fixture
def sample_rebalance_dates(sample_prices: pd.DataFrame) -> pd.DatetimeIndex:
    """Sample rebalance dates (every 4 weeks)."""
    dates = sample_prices.index[10::4]  # Start after warmup, every 4 weeks
    return dates


class TestEqualWeightBenchmark:
    """Tests for equal weight benchmark."""
    
    def test_compute_weights_equal(self, sample_tickers: list[str]) -> None:
        """All weights should be equal."""
        benchmark = EqualWeightBenchmark(sample_tickers)
        
        # Create minimal data
        date = pd.Timestamp("2020-03-01")
        prices = pd.DataFrame()
        returns = pd.DataFrame()
        
        weights = benchmark.compute_weights(date, prices, returns)
        
        assert len(weights) == len(sample_tickers)
        expected = 1.0 / len(sample_tickers)
        for ticker, weight in weights.items():
            assert abs(weight - expected) < 1e-10
    
    def test_weights_sum_to_one(self, sample_tickers: list[str]) -> None:
        """Weights should sum to 1.0."""
        benchmark = EqualWeightBenchmark(sample_tickers)
        weights = benchmark.compute_weights(
            pd.Timestamp("2020-01-01"),
            pd.DataFrame(),
            pd.DataFrame(),
        )
        
        assert abs(sum(weights.values()) - 1.0) < 1e-10
    
    def test_all_positive_weights(self, sample_tickers: list[str]) -> None:
        """All weights should be positive (long-only)."""
        benchmark = EqualWeightBenchmark(sample_tickers)
        weights = benchmark.compute_weights(
            pd.Timestamp("2020-01-01"),
            pd.DataFrame(),
            pd.DataFrame(),
        )
        
        for weight in weights.values():
            assert weight > 0


class TestSixtyFortyBenchmark:
    """Tests for 60/40 benchmark."""
    
    def test_standard_allocation(self, sample_tickers: list[str]) -> None:
        """Should be 60% SPY, 40% TLT when both present."""
        benchmark = SixtyFortyBenchmark(sample_tickers)
        weights = benchmark.compute_weights(
            pd.Timestamp("2020-01-01"),
            pd.DataFrame(),
            pd.DataFrame(),
        )
        
        assert abs(weights["SPY"] - 0.6) < 1e-10
        assert abs(weights["TLT"] - 0.4) < 1e-10
        assert weights["GLD"] == 0.0
        assert weights["VNQ"] == 0.0
    
    def test_weights_sum_to_one(self, sample_tickers: list[str]) -> None:
        """Weights should sum to 1.0."""
        benchmark = SixtyFortyBenchmark(sample_tickers)
        weights = benchmark.compute_weights(
            pd.Timestamp("2020-01-01"),
            pd.DataFrame(),
            pd.DataFrame(),
        )
        
        assert abs(sum(weights.values()) - 1.0) < 1e-10
    
    def test_fallback_without_bond(self) -> None:
        """Should fallback when TLT not in universe."""
        tickers = ["SPY", "GLD", "VNQ"]
        benchmark = SixtyFortyBenchmark(tickers)
        
        weights = benchmark.compute_weights(
            pd.Timestamp("2020-01-01"),
            pd.DataFrame(),
            pd.DataFrame(),
        )
        
        # 60% SPY, 40% split across others
        assert abs(weights["SPY"] - 0.6) < 1e-10
        assert abs(sum(weights.values()) - 1.0) < 1e-10
    
    def test_no_negative_weights(self, sample_tickers: list[str]) -> None:
        """All weights should be non-negative."""
        benchmark = SixtyFortyBenchmark(sample_tickers)
        weights = benchmark.compute_weights(
            pd.Timestamp("2020-01-01"),
            pd.DataFrame(),
            pd.DataFrame(),
        )
        
        for weight in weights.values():
            assert weight >= 0


class TestRiskParitySimpleBenchmark:
    """Tests for simple risk parity benchmark."""
    
    def test_inverse_vol_weighting(self) -> None:
        """Higher vol assets should have lower weights."""
        tickers = ["LOW_VOL", "HIGH_VOL"]
        benchmark = RiskParitySimpleBenchmark(tickers, vol_lookback_weeks=10)
        
        # Create returns with different volatilities
        np.random.seed(42)
        n = 20
        dates = pd.date_range("2020-01-03", periods=n, freq="W-FRI")
        
        returns = pd.DataFrame({
            "LOW_VOL": np.random.normal(0.001, 0.01, n),
            "HIGH_VOL": np.random.normal(0.001, 0.03, n),  # 3x vol
        }, index=dates)
        
        weights = benchmark.compute_weights(
            dates[-1],
            pd.DataFrame(),
            returns,
        )
        
        # Low vol should have higher weight
        assert weights["LOW_VOL"] > weights["HIGH_VOL"]
    
    def test_weights_sum_to_one(self, sample_tickers: list[str], sample_returns: pd.DataFrame) -> None:
        """Weights should sum to 1.0."""
        benchmark = RiskParitySimpleBenchmark(sample_tickers)
        
        weights = benchmark.compute_weights(
            sample_returns.index[-1],
            pd.DataFrame(),
            sample_returns,
        )
        
        assert abs(sum(weights.values()) - 1.0) < 1e-10
    
    def test_all_positive_weights(self, sample_tickers: list[str], sample_returns: pd.DataFrame) -> None:
        """All weights should be positive."""
        benchmark = RiskParitySimpleBenchmark(sample_tickers)
        
        weights = benchmark.compute_weights(
            sample_returns.index[-1],
            pd.DataFrame(),
            sample_returns,
        )
        
        for weight in weights.values():
            assert weight > 0
    
    def test_fallback_to_equal_weight(self) -> None:
        """Should fallback to equal weight with insufficient data."""
        tickers = ["A", "B"]
        benchmark = RiskParitySimpleBenchmark(tickers, vol_lookback_weeks=52, min_periods=10)
        
        # Only 3 periods - less than min_periods
        dates = pd.date_range("2020-01-03", periods=3, freq="W-FRI")
        returns = pd.DataFrame({
            "A": [0.01, -0.01, 0.02],
            "B": [0.02, -0.02, 0.01],
        }, index=dates)
        
        weights = benchmark.compute_weights(dates[-1], pd.DataFrame(), returns)
        
        # Should fallback to equal weight
        assert abs(weights["A"] - 0.5) < 1e-10
        assert abs(weights["B"] - 0.5) < 1e-10


class TestBenchmarkRun:
    """Tests for running benchmarks end-to-end."""
    
    def test_run_returns_result(
        self,
        sample_tickers: list[str],
        sample_prices: pd.DataFrame,
        sample_returns: pd.DataFrame,
        sample_rebalance_dates: pd.DatetimeIndex,
    ) -> None:
        """Run should return a BenchmarkResult."""
        benchmark = EqualWeightBenchmark(sample_tickers)
        
        result = benchmark.run(sample_rebalance_dates, sample_prices, sample_returns)
        
        assert isinstance(result, BenchmarkResult)
        assert result.name == "equal_weight"
        assert len(result.weights_history) == len(sample_rebalance_dates)
    
    def test_weights_history_valid(
        self,
        sample_tickers: list[str],
        sample_prices: pd.DataFrame,
        sample_returns: pd.DataFrame,
        sample_rebalance_dates: pd.DatetimeIndex,
    ) -> None:
        """Weights history should have valid weights."""
        benchmark = EqualWeightBenchmark(sample_tickers)
        result = benchmark.run(sample_rebalance_dates, sample_prices, sample_returns)
        
        # Check each row sums to 1
        for _, row in result.weights_history.iterrows():
            assert abs(row.sum() - 1.0) < 1e-10
    
    def test_returns_history_computed(
        self,
        sample_tickers: list[str],
        sample_prices: pd.DataFrame,
        sample_returns: pd.DataFrame,
        sample_rebalance_dates: pd.DatetimeIndex,
    ) -> None:
        """Returns history should be computed."""
        benchmark = EqualWeightBenchmark(sample_tickers)
        result = benchmark.run(sample_rebalance_dates, sample_prices, sample_returns)
        
        assert len(result.returns_history) > 0
        assert "portfolio_return" in result.returns_history.columns


class TestCreateBenchmark:
    """Tests for create_benchmark factory."""
    
    def test_create_equal_weight(self, sample_tickers: list[str]) -> None:
        """Should create equal weight benchmark."""
        benchmark = create_benchmark("equal_weight", sample_tickers)
        assert isinstance(benchmark, EqualWeightBenchmark)
    
    def test_create_sixty_forty(self, sample_tickers: list[str]) -> None:
        """Should create 60/40 benchmark."""
        benchmark = create_benchmark("60_40_proxy", sample_tickers)
        assert isinstance(benchmark, SixtyFortyBenchmark)
    
    def test_create_risk_parity(self, sample_tickers: list[str]) -> None:
        """Should create risk parity benchmark."""
        benchmark = create_benchmark("risk_parity_simple", sample_tickers)
        assert isinstance(benchmark, RiskParitySimpleBenchmark)
    
    def test_unknown_benchmark_raises(self, sample_tickers: list[str]) -> None:
        """Should raise for unknown benchmark."""
        with pytest.raises(ValueError, match="Unknown benchmark"):
            create_benchmark("unknown_benchmark", sample_tickers)


class TestRunAllBenchmarks:
    """Tests for run_all_benchmarks."""
    
    def test_runs_all_three(
        self,
        sample_tickers: list[str],
        sample_prices: pd.DataFrame,
        sample_returns: pd.DataFrame,
        sample_rebalance_dates: pd.DatetimeIndex,
    ) -> None:
        """Should run all three benchmarks."""
        results = run_all_benchmarks(
            sample_tickers,
            sample_rebalance_dates,
            sample_prices,
            sample_returns,
        )
        
        assert len(results) == 4
        assert "equal_weight" in results
        assert "60_40_proxy" in results
        assert "risk_parity_simple" in results
        assert "spy_buy_hold" in results
    
    def test_all_results_have_weights(
        self,
        sample_tickers: list[str],
        sample_prices: pd.DataFrame,
        sample_returns: pd.DataFrame,
        sample_rebalance_dates: pd.DatetimeIndex,
    ) -> None:
        """All results should have weights history."""
        results = run_all_benchmarks(
            sample_tickers,
            sample_rebalance_dates,
            sample_prices,
            sample_returns,
        )
        
        for name, result in results.items():
            assert len(result.weights_history) > 0
            # Each weight row sums to 1
            for _, row in result.weights_history.iterrows():
                assert abs(row.sum() - 1.0) < 1e-10, f"{name} weights don't sum to 1"
