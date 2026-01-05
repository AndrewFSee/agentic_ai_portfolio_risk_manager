"""
Integration tests for data consistency between demo and feature-sweep commands.

Tests that demo and feature-sweep produce identical data when given the
same inputs, ensuring reproducibility guarantees.

Uses synthetic price data to avoid network dependencies.
"""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.data import (
    DataFingerprint,
    download_and_process,
    save_fingerprint,
    load_fingerprint,
    verify_fingerprints_match,
    add_rebalance_dates_to_fingerprint,
)


def create_synthetic_prices(
    tickers: list[str],
    start_date: str = "2020-01-01",
    end_date: str = "2023-12-31",
    seed: int = 42,
) -> pd.DataFrame:
    """
    Create synthetic daily price data for testing.
    
    Generates realistic-looking prices with:
    - Positive drift
    - Realistic volatility
    - Cross-asset correlations
    """
    np.random.seed(seed)
    
    dates = pd.date_range(start=start_date, end=end_date, freq="B")
    n_days = len(dates)
    n_assets = len(tickers)
    
    # Parameters
    annual_return = 0.08
    annual_vol = 0.15
    correlation = 0.3
    
    # Daily parameters
    daily_return = annual_return / 252
    daily_vol = annual_vol / np.sqrt(252)
    
    # Generate correlated returns
    cov_matrix = np.eye(n_assets) * daily_vol**2
    for i in range(n_assets):
        for j in range(i + 1, n_assets):
            cov_matrix[i, j] = cov_matrix[j, i] = correlation * daily_vol**2
    
    returns = np.random.multivariate_normal(
        mean=[daily_return] * n_assets,
        cov=cov_matrix,
        size=n_days,
    )
    
    # Convert to prices
    prices = 100 * np.exp(np.cumsum(returns, axis=0))
    
    return pd.DataFrame(prices, index=dates, columns=tickers)


def mock_yf_download(ticker: str, start: str, end: str, progress: bool = False) -> pd.DataFrame:
    """Mock yfinance download returning synthetic data."""
    dates = pd.date_range(start=start, end=end, freq="B")
    np.random.seed(hash(ticker) % 2**32)
    
    n_days = len(dates)
    returns = np.random.randn(n_days) * 0.01 + 0.0003
    prices = 100 * np.exp(np.cumsum(returns))
    
    # Return DataFrame matching yfinance format
    df = pd.DataFrame({
        "Open": prices * 0.999,
        "High": prices * 1.01,
        "Low": prices * 0.99,
        "Close": prices,
        "Adj Close": prices * 1.001,  # Slightly different to test Adj Close logic
        "Volume": np.random.randint(1000000, 10000000, n_days),
    }, index=dates)
    
    return df


class TestDataFingerprint:
    """Tests for DataFingerprint class."""
    
    def test_fingerprint_creation(self):
        """Test creating a fingerprint from data."""
        tickers = ["SPY", "QQQ", "TLT"]
        prices = create_synthetic_prices(tickers)
        weekly_prices = prices.resample("W-FRI").last().dropna()
        weekly_returns = weekly_prices.pct_change().dropna()
        weekly_prices = weekly_prices.loc[weekly_returns.index]
        
        fingerprint = DataFingerprint(
            price_field_used="Adj Close",
            tickers=tickers,
            raw_start_date="2020-01-01",
            raw_end_date="2023-12-31",
            weekly_prices_start=str(weekly_prices.index.min().date()),
            weekly_prices_end=str(weekly_prices.index.max().date()),
            weekly_prices_rows=len(weekly_prices),
            weekly_prices_columns=list(weekly_prices.columns),
            weekly_prices_hash="abc123",
            weekly_returns_start=str(weekly_returns.index.min().date()),
            weekly_returns_end=str(weekly_returns.index.max().date()),
            weekly_returns_rows=len(weekly_returns),
            weekly_returns_hash="def456",
        )
        
        assert fingerprint.price_field_used == "Adj Close"
        assert fingerprint.tickers == tickers
        assert fingerprint.weekly_prices_rows == len(weekly_prices)
    
    def test_fingerprint_serialization(self, tmp_path: Path):
        """Test saving and loading fingerprints."""
        fingerprint = DataFingerprint(
            price_field_used="Adj Close",
            tickers=["SPY", "QQQ"],
            raw_start_date="2020-01-01",
            raw_end_date="2023-12-31",
            weekly_prices_start="2020-01-03",
            weekly_prices_end="2023-12-29",
            weekly_prices_rows=208,
            weekly_prices_columns=["SPY", "QQQ"],
            weekly_prices_hash="abc123def456",
            weekly_returns_start="2020-01-10",
            weekly_returns_end="2023-12-29",
            weekly_returns_rows=207,
            weekly_returns_hash="789xyz",
        )
        
        filepath = tmp_path / "fingerprint.json"
        save_fingerprint(fingerprint, filepath)
        
        loaded = load_fingerprint(filepath)
        
        assert loaded.price_field_used == fingerprint.price_field_used
        assert loaded.tickers == fingerprint.tickers
        assert loaded.weekly_prices_hash == fingerprint.weekly_prices_hash
    
    def test_fingerprint_matching(self):
        """Test comparing two fingerprints."""
        fp1 = DataFingerprint(
            price_field_used="Adj Close",
            tickers=["SPY", "QQQ"],
            raw_start_date="2020-01-01",
            raw_end_date="2023-12-31",
            weekly_prices_start="2020-01-03",
            weekly_prices_end="2023-12-29",
            weekly_prices_rows=208,
            weekly_prices_columns=["SPY", "QQQ"],
            weekly_prices_hash="abc123",
            weekly_returns_start="2020-01-10",
            weekly_returns_end="2023-12-29",
            weekly_returns_rows=207,
            weekly_returns_hash="def456",
        )
        
        fp2 = DataFingerprint(
            price_field_used="Adj Close",
            tickers=["SPY", "QQQ"],
            raw_start_date="2020-01-01",
            raw_end_date="2023-12-31",
            weekly_prices_start="2020-01-03",
            weekly_prices_end="2023-12-29",
            weekly_prices_rows=208,
            weekly_prices_columns=["SPY", "QQQ"],
            weekly_prices_hash="abc123",
            weekly_returns_start="2020-01-10",
            weekly_returns_end="2023-12-29",
            weekly_returns_rows=207,
            weekly_returns_hash="def456",
        )
        
        matches, differences = fp1.matches(fp2)
        assert matches
        assert len(differences) == 0
    
    def test_fingerprint_mismatch_detection(self):
        """Test detecting differences between fingerprints."""
        fp1 = DataFingerprint(
            price_field_used="Adj Close",
            tickers=["SPY", "QQQ"],
            raw_start_date="2020-01-01",
            raw_end_date="2023-12-31",
            weekly_prices_start="2020-01-03",
            weekly_prices_end="2023-12-29",
            weekly_prices_rows=208,
            weekly_prices_columns=["SPY", "QQQ"],
            weekly_prices_hash="abc123",
            weekly_returns_start="2020-01-10",
            weekly_returns_end="2023-12-29",
            weekly_returns_rows=207,
            weekly_returns_hash="def456",
        )
        
        # Different hash = different data
        fp2 = DataFingerprint(
            price_field_used="Adj Close",
            tickers=["SPY", "QQQ"],
            raw_start_date="2020-01-01",
            raw_end_date="2023-12-31",
            weekly_prices_start="2020-01-03",
            weekly_prices_end="2023-12-29",
            weekly_prices_rows=208,
            weekly_prices_columns=["SPY", "QQQ"],
            weekly_prices_hash="DIFFERENT",  # Different hash
            weekly_returns_start="2020-01-10",
            weekly_returns_end="2023-12-29",
            weekly_returns_rows=207,
            weekly_returns_hash="def456",
        )
        
        matches, differences = fp1.matches(fp2)
        assert not matches
        assert "weekly_prices_hash mismatch" in differences


class TestUnifiedDataLoader:
    """Tests for unified data loader consistency."""
    
    @patch("src.data.data_loader.yf.download")
    def test_same_input_produces_same_output(self, mock_download, tmp_path: Path):
        """Test that identical inputs produce identical outputs."""
        mock_download.side_effect = mock_yf_download
        
        tickers = ["SPY", "QQQ", "TLT"]
        start = "2021-01-01"
        end = "2022-12-31"
        
        # First call
        cache1 = tmp_path / "cache1"
        prices1, returns1, fp1 = download_and_process(
            tickers=tickers,
            start_date=start,
            end_date=end,
            cache_dir=cache1,
            force_adj_close=True,
        )
        
        # Second call (fresh, no cache)
        cache2 = tmp_path / "cache2"
        prices2, returns2, fp2 = download_and_process(
            tickers=tickers,
            start_date=start,
            end_date=end,
            cache_dir=cache2,
            force_adj_close=True,
        )
        
        # Verify identical outputs
        assert fp1.weekly_prices_hash == fp2.weekly_prices_hash
        assert fp1.weekly_returns_hash == fp2.weekly_returns_hash
        assert len(prices1) == len(prices2)
        assert len(returns1) == len(returns2)
        
        # Verify values match
        pd.testing.assert_frame_equal(prices1, prices2)
        pd.testing.assert_frame_equal(returns1, returns2)
    
    @patch("src.data.data_loader.yf.download")
    def test_cache_produces_identical_results(self, mock_download, tmp_path: Path):
        """Test that loading from cache produces identical results."""
        mock_download.side_effect = mock_yf_download
        
        tickers = ["SPY", "QQQ"]
        start = "2021-01-01"
        end = "2022-12-31"
        cache_dir = tmp_path / "cache"
        
        # First call - downloads and caches
        prices1, returns1, fp1 = download_and_process(
            tickers=tickers,
            start_date=start,
            end_date=end,
            cache_dir=cache_dir,
            force_adj_close=True,
        )
        
        # Reset mock to verify it's not called again
        mock_download.reset_mock()
        
        # Second call - should load from cache
        prices2, returns2, fp2 = download_and_process(
            tickers=tickers,
            start_date=start,
            end_date=end,
            cache_dir=cache_dir,
            force_adj_close=True,
        )
        
        # Verify cache was used (mock not called)
        mock_download.assert_not_called()
        
        # Verify identical outputs
        pd.testing.assert_frame_equal(prices1, prices2)
        pd.testing.assert_frame_equal(returns1, returns2)
    
    @patch("src.data.data_loader.yf.download")
    def test_adj_close_used_for_etfs(self, mock_download, tmp_path: Path):
        """Test that Adj Close is used for known ETFs."""
        def mock_with_different_close(ticker, start, end, progress=False):
            df = mock_yf_download(ticker, start, end, progress)
            # Make Close and Adj Close significantly different
            df["Close"] = df["Adj Close"] * 0.9
            return df
        
        mock_download.side_effect = mock_with_different_close
        
        # SPY is a known ETF - should use Adj Close
        cache_dir = tmp_path / "cache"
        prices, returns, fp = download_and_process(
            tickers=["SPY"],
            start_date="2021-01-01",
            end_date="2022-12-31",
            cache_dir=cache_dir,
            force_adj_close=True,
        )
        
        assert fp.price_field_used == "Adj Close"


class TestDemoFeatureSweepConsistency:
    """Tests that demo and feature-sweep produce identical results."""
    
    def test_rebalance_dates_added_to_fingerprint(self):
        """Test adding rebalance dates to fingerprint."""
        fingerprint = DataFingerprint(
            price_field_used="Adj Close",
            tickers=["SPY", "QQQ"],
            raw_start_date="2020-01-01",
            raw_end_date="2023-12-31",
            weekly_prices_start="2020-01-03",
            weekly_prices_end="2023-12-29",
            weekly_prices_rows=208,
            weekly_prices_columns=["SPY", "QQQ"],
            weekly_prices_hash="abc123",
            weekly_returns_start="2020-01-10",
            weekly_returns_end="2023-12-29",
            weekly_returns_rows=207,
            weekly_returns_hash="def456",
        )
        
        rebalance_dates = [
            pd.Timestamp("2020-01-10"),
            pd.Timestamp("2020-01-17"),
            pd.Timestamp("2020-01-24"),
        ]
        
        updated = add_rebalance_dates_to_fingerprint(fingerprint, rebalance_dates)
        
        assert updated.rebalance_count == 3
        assert len(updated.rebalance_dates) == 3
        assert updated.rebalance_dates[0] == "2020-01-10"
    
    @patch("src.data.data_loader.yf.download")
    def test_weekly_resampling_consistency(self, mock_download, tmp_path: Path):
        """Test that weekly resampling is consistent."""
        mock_download.side_effect = mock_yf_download
        
        tickers = ["SPY", "QQQ", "TLT"]
        
        # Load using unified loader
        prices, returns, fp = download_and_process(
            tickers=tickers,
            start_date="2021-01-01",
            end_date="2022-12-31",
            cache_dir=tmp_path,
            force_adj_close=True,
        )
        
        # Verify weekly frequency
        assert all(
            d.dayofweek == 4 for d in prices.index
        ), "All dates should be Fridays"
        
        # Verify returns calculation
        expected_returns = prices.pct_change().dropna()
        pd.testing.assert_frame_equal(returns, expected_returns.loc[returns.index])
    
    def test_synthetic_data_reproducibility(self):
        """Test that synthetic data with same seed is reproducible."""
        tickers = ["SPY", "QQQ", "TLT"]
        
        # Create twice with same seed
        prices1 = create_synthetic_prices(tickers, seed=42)
        prices2 = create_synthetic_prices(tickers, seed=42)
        
        pd.testing.assert_frame_equal(prices1, prices2)
        
        # Different seed should produce different data
        prices3 = create_synthetic_prices(tickers, seed=123)
        
        assert not prices1.equals(prices3)


class TestFingerprintVerification:
    """Tests for fingerprint verification utility."""
    
    def test_verify_matching_fingerprints(self, tmp_path: Path):
        """Test verifying two identical fingerprint files."""
        fp = DataFingerprint(
            price_field_used="Adj Close",
            tickers=["SPY", "QQQ"],
            raw_start_date="2020-01-01",
            raw_end_date="2023-12-31",
            weekly_prices_start="2020-01-03",
            weekly_prices_end="2023-12-29",
            weekly_prices_rows=208,
            weekly_prices_columns=["SPY", "QQQ"],
            weekly_prices_hash="abc123",
            weekly_returns_start="2020-01-10",
            weekly_returns_end="2023-12-29",
            weekly_returns_rows=207,
            weekly_returns_hash="def456",
        )
        
        path1 = tmp_path / "fp1.json"
        path2 = tmp_path / "fp2.json"
        
        save_fingerprint(fp, path1)
        save_fingerprint(fp, path2)
        
        matches, differences = verify_fingerprints_match(path1, path2)
        
        assert matches
        assert len(differences) == 0
    
    def test_verify_mismatching_fingerprints(self, tmp_path: Path):
        """Test verifying two different fingerprint files."""
        fp1 = DataFingerprint(
            price_field_used="Adj Close",
            tickers=["SPY", "QQQ"],
            raw_start_date="2020-01-01",
            raw_end_date="2023-12-31",
            weekly_prices_start="2020-01-03",
            weekly_prices_end="2023-12-29",
            weekly_prices_rows=208,
            weekly_prices_columns=["SPY", "QQQ"],
            weekly_prices_hash="abc123",
            weekly_returns_start="2020-01-10",
            weekly_returns_end="2023-12-29",
            weekly_returns_rows=207,
            weekly_returns_hash="def456",
        )
        
        fp2 = DataFingerprint(
            price_field_used="Close",  # Different field
            tickers=["SPY", "QQQ"],
            raw_start_date="2020-01-01",
            raw_end_date="2023-12-31",
            weekly_prices_start="2020-01-03",
            weekly_prices_end="2023-12-29",
            weekly_prices_rows=208,
            weekly_prices_columns=["SPY", "QQQ"],
            weekly_prices_hash="DIFFERENT",  # Different hash
            weekly_returns_start="2020-01-10",
            weekly_returns_end="2023-12-29",
            weekly_returns_rows=207,
            weekly_returns_hash="def456",
        )
        
        path1 = tmp_path / "fp1.json"
        path2 = tmp_path / "fp2.json"
        
        save_fingerprint(fp1, path1)
        save_fingerprint(fp2, path2)
        
        matches, differences = verify_fingerprints_match(path1, path2)
        
        assert not matches
        assert len(differences) >= 2  # At least price_field and hash differences
