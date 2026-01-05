"""
Unit tests for signal engine outputs.

These tests verify that:
1. SignalOutput has correct shape and alignment
2. Signals are finite, bounded, and have proper variance
3. Uncertainty shrinkage is applied correctly
4. No NaN values in signal outputs
"""

import numpy as np
import pandas as pd
import pytest
from datetime import datetime

from src.signals.signal_engine import SignalOutput


# ==============================================================================
# TEST FIXTURES
# ==============================================================================


@pytest.fixture
def sample_signal() -> SignalOutput:
    """Create a sample SignalOutput for testing."""
    return SignalOutput(
        mu={"SPY": 0.01, "QQQ": 0.015, "GLD": -0.005, "TLT": 0.002, "IEF": 0.001},
        sigma_model={"SPY": 0.02, "QQQ": 0.025, "GLD": 0.015, "TLT": 0.01, "IEF": 0.008},
        meta={"model": "gbm"},
        timestamp=datetime.now(),
    )


@pytest.fixture
def tickers() -> list[str]:
    """Standard ticker list."""
    return ["SPY", "QQQ", "GLD", "TLT", "IEF"]


# ==============================================================================
# SIGNAL OUTPUT TESTS
# ==============================================================================


class TestSignalOutput:
    """Tests for SignalOutput dataclass."""
    
    def test_to_arrays_returns_correct_shape(
        self,
        sample_signal: SignalOutput,
        tickers: list[str],
    ):
        """to_arrays should return arrays with correct length."""
        mu, sigma = sample_signal.to_arrays(tickers)
        
        assert len(mu) == len(tickers)
        assert len(sigma) == len(tickers)
    
    def test_to_arrays_preserves_order(
        self,
        sample_signal: SignalOutput,
        tickers: list[str],
    ):
        """to_arrays should preserve ticker order."""
        mu, sigma = sample_signal.to_arrays(tickers)
        
        for i, ticker in enumerate(tickers):
            assert mu[i] == sample_signal.mu[ticker]
            assert sigma[i] == sample_signal.sigma_model[ticker]
    
    def test_to_arrays_handles_missing_tickers(self, tickers: list[str]):
        """to_arrays should use defaults for missing tickers."""
        partial_signal = SignalOutput(
            mu={"SPY": 0.01},  # Only SPY
            sigma_model={"SPY": 0.02},
        )
        
        mu, sigma = partial_signal.to_arrays(tickers)
        
        # SPY should have specified value
        assert mu[0] == 0.01
        
        # Others should have defaults (0 for mu, 0.02 for sigma)
        assert mu[1] == 0.0  # QQQ default
        assert sigma[1] == 0.02  # QQQ default
    
    def test_get_adjusted_mu_applies_shrinkage(
        self,
        sample_signal: SignalOutput,
        tickers: list[str],
    ):
        """Uncertainty shrinkage should reduce extreme predictions."""
        k = 1.0
        
        mu_adj = sample_signal.get_adjusted_mu(tickers, shrinkage_k=k)
        mu_raw, sigma = sample_signal.to_arrays(tickers)
        
        # Check shrinkage formula: mu_adj = mu / (1 + k * sigma)
        for i in range(len(tickers)):
            expected = mu_raw[i] / (1 + k * sigma[i])
            np.testing.assert_almost_equal(mu_adj[i], expected, decimal=10)
    
    def test_shrinkage_with_k_zero_returns_raw(
        self,
        sample_signal: SignalOutput,
        tickers: list[str],
    ):
        """With k=0, adjusted mu should equal raw mu."""
        mu_adj = sample_signal.get_adjusted_mu(tickers, shrinkage_k=0.0)
        mu_raw, _ = sample_signal.to_arrays(tickers)
        
        np.testing.assert_array_almost_equal(mu_adj, mu_raw)
    
    def test_higher_uncertainty_shrinks_more(self, tickers: list[str]):
        """Higher sigma should result in more shrinkage."""
        # Create signal with same mu but different sigmas
        signal = SignalOutput(
            mu={"SPY": 0.02, "QQQ": 0.02},  # Same mu
            sigma_model={"SPY": 0.01, "QQQ": 0.05},  # QQQ higher uncertainty
        )
        
        mu_adj = signal.get_adjusted_mu(["SPY", "QQQ"], shrinkage_k=1.0)
        
        # QQQ should be shrunk more (lower adjusted mu)
        assert mu_adj[1] < mu_adj[0]


class TestSignalSanityChecks:
    """Tests for signal sanity (finite, bounded, variance)."""
    
    def test_signals_are_finite(self, sample_signal: SignalOutput, tickers: list[str]):
        """All signal values should be finite."""
        mu, sigma = sample_signal.to_arrays(tickers)
        
        assert np.all(np.isfinite(mu)), "mu contains non-finite values"
        assert np.all(np.isfinite(sigma)), "sigma contains non-finite values"
    
    def test_sigma_is_positive(self, sample_signal: SignalOutput, tickers: list[str]):
        """Model uncertainty should always be positive."""
        _, sigma = sample_signal.to_arrays(tickers)
        
        assert np.all(sigma > 0), "sigma contains non-positive values"
    
    def test_mu_has_variance(self, sample_signal: SignalOutput, tickers: list[str]):
        """Expected returns should not all be identical."""
        mu, _ = sample_signal.to_arrays(tickers)
        
        assert np.std(mu) > 0, "mu has zero variance (all identical)"
    
    def test_mu_is_bounded(self, sample_signal: SignalOutput, tickers: list[str]):
        """Expected weekly returns should be in reasonable range."""
        mu, _ = sample_signal.to_arrays(tickers)
        
        # Weekly returns should typically be < 10% absolute
        assert np.all(np.abs(mu) < 0.10), "mu contains unrealistic values"
    
    def test_sigma_is_reasonable(self, sample_signal: SignalOutput, tickers: list[str]):
        """Model uncertainty should be in reasonable range."""
        _, sigma = sample_signal.to_arrays(tickers)
        
        # Uncertainty should be < 50% for weekly predictions
        assert np.all(sigma < 0.50), "sigma contains unrealistic values"


class TestSignalEdgeCases:
    """Tests for edge cases in signal handling."""
    
    def test_signal_with_nan_mu_detected(self, tickers: list[str]):
        """NaN in mu should be detectable."""
        signal = SignalOutput(
            mu={"SPY": np.nan, "QQQ": 0.01, "GLD": 0.0, "TLT": 0.0, "IEF": 0.0},
            sigma_model={"SPY": 0.02, "QQQ": 0.02, "GLD": 0.02, "TLT": 0.02, "IEF": 0.02},
        )
        
        mu, _ = signal.to_arrays(tickers)
        
        assert np.any(np.isnan(mu)), "NaN in mu should be preserved"
    
    def test_signal_with_zero_sigma_handled(self, tickers: list[str]):
        """Zero sigma should not cause division errors in shrinkage."""
        signal = SignalOutput(
            mu={"SPY": 0.01, "QQQ": 0.01, "GLD": 0.01, "TLT": 0.01, "IEF": 0.01},
            sigma_model={"SPY": 0.0, "QQQ": 0.02, "GLD": 0.02, "TLT": 0.02, "IEF": 0.02},
        )
        
        # This should not raise an error
        mu_adj = signal.get_adjusted_mu(tickers, shrinkage_k=1.0)
        
        # With sigma=0, mu_adj = mu / 1 = mu
        assert np.isclose(mu_adj[0], 0.01)
    
    def test_negative_mu_preserved(self, tickers: list[str]):
        """Negative expected returns should be preserved."""
        signal = SignalOutput(
            mu={"SPY": -0.02, "QQQ": 0.01, "GLD": -0.01, "TLT": 0.0, "IEF": 0.005},
            sigma_model={"SPY": 0.02, "QQQ": 0.02, "GLD": 0.02, "TLT": 0.02, "IEF": 0.02},
        )
        
        mu, _ = signal.to_arrays(tickers)
        
        # Negative values should be preserved
        assert mu[0] < 0  # SPY
        assert mu[2] < 0  # GLD


# ==============================================================================
# RUN TESTS
# ==============================================================================


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
