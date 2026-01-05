"""
Shared test fixtures and configuration.
"""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_tickers() -> list[str]:
    """Sample universe tickers."""
    return ["SPY", "QQQ", "GLD", "TLT", "IEF"]


@pytest.fixture
def sample_prices(sample_tickers: list[str]) -> pd.DataFrame:
    """
    Generate sample price data for testing.
    
    Creates 2 years of weekly price data with realistic properties.
    """
    np.random.seed(42)
    
    # Weekly dates for 2 years
    dates = pd.date_range("2022-01-07", periods=104, freq="W-FRI")
    
    # Simulate log returns with realistic correlations
    n_periods = len(dates)
    n_assets = len(sample_tickers)
    
    # Annual volatilities (roughly realistic)
    annual_vols = np.array([0.16, 0.22, 0.14, 0.12, 0.08])
    weekly_vols = annual_vols / np.sqrt(52)
    
    # Correlation matrix (roughly realistic)
    corr = np.array([
        [1.0, 0.85, 0.05, -0.30, -0.15],  # SPY
        [0.85, 1.0, 0.00, -0.35, -0.20],   # QQQ
        [0.05, 0.00, 1.0, 0.30, 0.25],     # GLD
        [-0.30, -0.35, 0.30, 1.0, 0.90],   # TLT
        [-0.15, -0.20, 0.25, 0.90, 1.0],   # IEF
    ])
    
    # Build covariance matrix
    D = np.diag(weekly_vols)
    cov = D @ corr @ D
    
    # Generate correlated returns
    returns = np.random.multivariate_normal(
        mean=np.zeros(n_assets),
        cov=cov,
        size=n_periods,
    )
    
    # Convert to prices
    log_returns = returns
    prices_array = 100 * np.exp(np.cumsum(log_returns, axis=0))
    
    prices = pd.DataFrame(
        prices_array,
        index=dates,
        columns=sample_tickers,
    )
    
    return prices


@pytest.fixture
def sample_returns(sample_prices: pd.DataFrame) -> pd.DataFrame:
    """Compute returns from sample prices."""
    return sample_prices.pct_change().dropna()


@pytest.fixture
def sample_features(sample_returns: pd.DataFrame) -> pd.DataFrame:
    """Generate sample feature DataFrame."""
    tickers = sample_returns.columns.tolist()
    
    feature_data = {}
    
    for ticker in tickers:
        ret = sample_returns[ticker]
        
        # Lagged returns
        feature_data[f"{ticker}_lag_1"] = ret.shift(1)
        feature_data[f"{ticker}_lag_2"] = ret.shift(2)
        
        # Rolling volatility
        feature_data[f"{ticker}_vol_4"] = ret.rolling(4).std()
        
        # Rolling momentum
        feature_data[f"{ticker}_mom_4"] = ret.rolling(4).mean()
    
    features = pd.DataFrame(feature_data, index=sample_returns.index)
    
    return features.dropna()


@pytest.fixture
def sample_weights(sample_tickers: list[str]) -> np.ndarray:
    """Sample portfolio weights."""
    # Equal weight with some variation
    weights = np.array([0.25, 0.20, 0.15, 0.25, 0.15])
    return weights


@pytest.fixture
def sample_covariance(sample_returns: pd.DataFrame) -> np.ndarray:
    """Sample covariance matrix."""
    return sample_returns.cov().values
