"""
Unit tests for signal engine and model outputs.

Tests use the current API:
- GBMModel (GBMModelV2) takes GBMConfig directly
- SignalEngine takes Settings and FeatureEngine
- SignalOutput provides mu/sigma dicts with to_arrays() method
"""

import numpy as np
import pandas as pd
import pytest
from pathlib import Path
import tempfile


class TestSignalShapes:
    """Test signal output shapes and consistency."""
    
    def test_signal_output_shape(
        self,
        sample_features: pd.DataFrame,
        sample_returns: pd.DataFrame,
        sample_tickers: list[str],
    ) -> None:
        """Test that SignalOutput provides correct arrays."""
        from src.signals import SignalOutput
        
        # Create a sample SignalOutput manually
        mu_dict = {t: np.random.randn() * 0.01 for t in sample_tickers}
        sigma_dict = {t: np.abs(np.random.randn()) * 0.005 + 0.001 for t in sample_tickers}
        
        signal = SignalOutput(mu=mu_dict, sigma_model=sigma_dict)
        
        # Convert to arrays
        mu_arr, sigma_arr = signal.to_arrays(sample_tickers)
        
        # Check output
        assert mu_arr.shape == (len(sample_tickers),)
        assert sigma_arr.shape == (len(sample_tickers),)
        assert not np.isnan(mu_arr).any()
        assert not np.isnan(sigma_arr).any()
        assert all(sigma_arr >= 0)
    
    def test_signal_zscore_clipping(
        self,
        sample_features: pd.DataFrame,
        sample_returns: pd.DataFrame,
        sample_tickers: list[str],
    ) -> None:
        """Test that adjusted mu applies shrinkage correctly."""
        from src.signals import SignalOutput
        
        # Create signal with known values
        mu_dict = {t: 0.05 for t in sample_tickers}  # 5% expected return
        sigma_dict = {t: 0.02 for t in sample_tickers}  # 2% uncertainty
        
        signal = SignalOutput(mu=mu_dict, sigma_model=sigma_dict)
        
        # Get adjusted mu with shrinkage k=1.0
        adjusted = signal.get_adjusted_mu(sample_tickers, shrinkage_k=1.0)
        
        # mu_adj = mu / (1 + k * sigma) = 0.05 / (1 + 1.0 * 0.02) = 0.05 / 1.02
        expected = 0.05 / 1.02
        np.testing.assert_almost_equal(adjusted[0], expected, decimal=6)
        
        # With higher uncertainty, shrinkage should be stronger
        high_sigma_dict = {t: 0.10 for t in sample_tickers}  # 10% uncertainty
        signal_high = SignalOutput(mu=mu_dict, sigma_model=high_sigma_dict)
        adjusted_high = signal_high.get_adjusted_mu(sample_tickers, shrinkage_k=1.0)
        
        assert adjusted_high[0] < adjusted[0], "Higher uncertainty should shrink more"


class TestModelProviders:
    """Test individual model providers."""
    
    def test_gbm_model_fit_predict(
        self,
        sample_features: pd.DataFrame,
        sample_returns: pd.DataFrame,
    ) -> None:
        """Test GBM model fit and predict."""
        from src.models import GBMModel
        from src.config import GBMConfig
        
        # Current API: GBMModel takes GBMConfig directly
        config = GBMConfig(
            n_estimators=10,
            max_depth=3,
            learning_rate=0.1,
            uncertainty_n_estimators=3,  # Small ensemble for testing
        )
        
        model = GBMModel(config)
        
        # Prepare data
        common_idx = sample_features.index.intersection(sample_returns.index)
        X = sample_features.loc[common_idx]
        y = sample_returns.loc[common_idx, "SPY"]
        
        # Fit on first 50
        train_X = X.iloc[:50]
        train_y = y.iloc[:50]
        model.fit(train_X, train_y)
        
        # Predict on last
        test_X = X.iloc[-1:]
        output = model.predict(test_X)
        
        # Output is (mu, sigma) tuple
        assert len(output) == 2
        mu, sigma = output
        assert mu.shape == (1,)
        assert sigma.shape == (1,)
        assert not np.isnan(mu).any()
        assert sigma[0] > 0  # Uncertainty should be positive
    
    def test_gbm_model_feature_importance(
        self,
        sample_features: pd.DataFrame,
        sample_returns: pd.DataFrame,
    ) -> None:
        """Test GBM model feature importance."""
        from src.models import GBMModel
        from src.config import GBMConfig
        
        config = GBMConfig(
            n_estimators=20,
            max_depth=3,
            uncertainty_n_estimators=3,
        )
        
        model = GBMModel(config)
        
        # Prepare data
        common_idx = sample_features.index.intersection(sample_returns.index)
        X = sample_features.loc[common_idx]
        y = sample_returns.loc[common_idx, "SPY"]
        
        # Fit
        model.fit(X.iloc[:50], y.iloc[:50])
        
        # Get diagnostics via the model's internal diagnostics
        assert model._fitted
        diag = model._diagnostics
        
        if diag is not None:
            assert diag.n_features == X.shape[1]
            assert len(diag.feature_importance) > 0


class TestCovarianceEstimation:
    """Test covariance estimator."""
    
    def test_sample_covariance_shape(
        self,
        sample_returns: pd.DataFrame,
    ) -> None:
        """Test sample covariance has correct shape."""
        from src.risk import CovarianceEstimator
        from src.config import RiskConfig
        
        config = RiskConfig(
            covariance_method="sample",
        )
        
        estimator = CovarianceEstimator(config)
        cov = estimator.estimate(sample_returns)
        
        n = sample_returns.shape[1]
        assert cov.shape == (n, n)
        
        # Should be symmetric
        np.testing.assert_array_almost_equal(cov, cov.T)
        
        # Should be positive semi-definite
        eigvals = np.linalg.eigvalsh(cov)
        assert all(eigvals >= -1e-10)
    
    def test_ewma_covariance(
        self,
        sample_returns: pd.DataFrame,
    ) -> None:
        """Test EWMA covariance estimation."""
        from src.risk import CovarianceEstimator
        from src.config import RiskConfig
        
        config = RiskConfig(
            covariance_method="ewma",
            ewma_halflife=12,
        )
        
        estimator = CovarianceEstimator(config)
        cov = estimator.estimate(sample_returns)
        
        n = sample_returns.shape[1]
        assert cov.shape == (n, n)
        
        # Should be symmetric
        np.testing.assert_array_almost_equal(cov, cov.T)
        
        # EWMA should give more weight to recent observations
        # So it may differ from sample covariance
        sample_cov = sample_returns.cov().values
        assert not np.allclose(cov, sample_cov, atol=1e-6)
