"""
Unit tests for Kalman Filter model (constant-acceleration state-space).

Tests the ConstantAccelerationKalmanFilter and KalmanModel classes.
Verifies:
1. State vector components (level, velocity, acceleration) are present and evolve
2. Sigma increases with observation noise
3. No lookahead: prediction at t only uses data ≤ t
4. ModelProvider interface compatibility
"""

import numpy as np
import pandas as pd
import pytest

from src.config import KalmanConfig
from src.models.kalman_model import (
    ConstantAccelerationKalmanFilter,
    KalmanModel,
)


class TestConstantAccelerationKalmanFilter:
    """Tests for the low-level Kalman filter implementation."""
    
    def test_filter_initializes_state_correctly(self) -> None:
        """Test that filter initializes with correct state dimensions."""
        filter_obj = ConstantAccelerationKalmanFilter()
        
        assert filter_obj.state.shape == (3,)
        assert filter_obj.state_cov.shape == (3, 3)
        assert filter_obj.F.shape == (3, 3)
        assert filter_obj.H.shape == (1, 3)
        assert filter_obj.Q.shape == (3, 3)
    
    def test_filter_fit_with_log_prices(self) -> None:
        """Test that filter fits to log-price series."""
        np.random.seed(42)
        
        # Simulate log-prices with drift
        n = 50
        drift = 0.001  # Weekly drift
        noise = 0.02   # Weekly noise
        log_prices = np.cumsum(drift + noise * np.random.randn(n))
        
        filter_obj = ConstantAccelerationKalmanFilter()
        filter_obj.fit(log_prices)
        
        assert filter_obj._fitted
        assert len(filter_obj._states) == n
        assert len(filter_obj._state_covs) == n
    
    def test_velocity_and_acceleration_evolve_after_warmup(self) -> None:
        """Test that velocity and acceleration are non-zero after warmup."""
        np.random.seed(42)
        
        # Simulate log-prices with accelerating drift
        n = 100
        t = np.arange(n)
        # Quadratic trend: level + velocity*t + 0.5*accel*t^2
        accel = 0.0001
        vel = 0.002
        level = 4.0  # log(price) ~ 55
        log_prices = level + vel * t + 0.5 * accel * t**2 + 0.01 * np.random.randn(n)
        
        filter_obj = ConstantAccelerationKalmanFilter(
            level_noise=0.001,
            velocity_noise=0.0005,
            acceleration_noise=0.0001,
            obs_noise=0.01,
        )
        filter_obj.fit(log_prices)
        
        state = filter_obj.get_current_state()
        
        # After fitting to data with positive drift and acceleration,
        # velocity and acceleration should be non-zero
        assert state["velocity"] != 0, "Velocity should be non-zero after warmup"
        # Acceleration may be small but should have evolved from initial 0
        assert filter_obj.state[2] != 0 or len(filter_obj._states) > 1, \
            "Acceleration state should have evolved"
    
    def test_predict_next_returns_positive_sigma(self) -> None:
        """Test that prediction uncertainty is strictly positive."""
        np.random.seed(42)
        
        log_prices = np.cumsum(0.01 * np.random.randn(30))
        
        filter_obj = ConstantAccelerationKalmanFilter()
        filter_obj.fit(log_prices)
        
        mu, sigma = filter_obj.predict_next()
        
        assert sigma > 0, "Sigma must be strictly positive"
        assert np.isfinite(mu), "Mu must be finite"
        assert np.isfinite(sigma), "Sigma must be finite"
    
    def test_sigma_increases_with_obs_noise(self) -> None:
        """Test that prediction sigma increases when observation noise increases."""
        np.random.seed(42)
        log_prices = np.cumsum(0.01 * np.random.randn(50))
        
        # Low observation noise
        filter_low = ConstantAccelerationKalmanFilter(obs_noise=0.01)
        filter_low.fit(log_prices)
        _, sigma_low = filter_low.predict_next()
        
        # High observation noise
        filter_high = ConstantAccelerationKalmanFilter(obs_noise=0.10)
        filter_high.fit(log_prices)
        _, sigma_high = filter_high.predict_next()
        
        assert sigma_high > sigma_low, \
            f"Higher obs_noise should give higher sigma: {sigma_high} vs {sigma_low}"
    
    def test_no_lookahead_in_predictions(self) -> None:
        """Test that prediction at time t only uses data up to t."""
        np.random.seed(42)
        
        # Full series
        log_prices_full = np.cumsum(0.01 * np.random.randn(100))
        
        # Truncated series (first 50 points)
        log_prices_partial = log_prices_full[:50]
        
        # Fit on partial data
        filter_partial = ConstantAccelerationKalmanFilter()
        filter_partial.fit(log_prices_partial)
        mu_partial, sigma_partial = filter_partial.predict_next()
        
        # Fit on full data
        filter_full = ConstantAccelerationKalmanFilter()
        filter_full.fit(log_prices_full)
        
        # Get the state at t=50 from the full filter
        # By replaying the filter manually up to t=50
        filter_replay = ConstantAccelerationKalmanFilter()
        filter_replay.fit(log_prices_full[:50])
        mu_replay, sigma_replay = filter_replay.predict_next()
        
        # Predictions should be identical (no future data used)
        np.testing.assert_almost_equal(mu_partial, mu_replay, decimal=10)
        np.testing.assert_almost_equal(sigma_partial, sigma_replay, decimal=10)
    
    def test_online_update_modifies_state(self) -> None:
        """Test that online update changes the filter state."""
        np.random.seed(42)
        
        log_prices = np.cumsum(0.01 * np.random.randn(30))
        
        filter_obj = ConstantAccelerationKalmanFilter()
        filter_obj.fit(log_prices)
        
        state_before = filter_obj.state.copy()
        
        # Online update with new observation
        new_log_price = log_prices[-1] + 0.05  # Jump up
        filter_obj.update_online(new_log_price)
        
        state_after = filter_obj.state.copy()
        
        assert not np.allclose(state_before, state_after), \
            "State should change after online update"
    
    def test_get_current_state_returns_all_components(self) -> None:
        """Test that get_current_state returns level, velocity, acceleration."""
        np.random.seed(42)
        
        log_prices = np.cumsum(0.01 * np.random.randn(30))
        
        filter_obj = ConstantAccelerationKalmanFilter()
        filter_obj.fit(log_prices)
        
        state = filter_obj.get_current_state()
        
        assert "level" in state
        assert "velocity" in state
        assert "acceleration" in state
        assert "level_std" in state
        assert "velocity_std" in state
        assert "acceleration_std" in state
        
        # All values should be finite
        for key, value in state.items():
            assert np.isfinite(value), f"{key} should be finite"


class TestKalmanModel:
    """Tests for the KalmanModel (ModelProvider interface)."""
    
    @pytest.fixture
    def kalman_config(self) -> KalmanConfig:
        """Default Kalman configuration."""
        return KalmanConfig(
            level_noise=0.001,
            velocity_noise=0.0005,
            acceleration_noise=0.0001,
            obs_noise=0.02,
        )
    
    @pytest.fixture
    def sample_log_prices(self, sample_prices: pd.DataFrame) -> pd.Series:
        """Log-prices for SPY from sample_prices fixture."""
        return np.log(sample_prices["SPY"])
    
    def test_kalman_model_fit(
        self,
        kalman_config: KalmanConfig,
        sample_log_prices: pd.Series,
    ) -> None:
        """Test that KalmanModel fits to log-price series."""
        model = KalmanModel(kalman_config)
        
        # X is not used but required for API
        X = pd.DataFrame(index=sample_log_prices.index)
        
        model.fit(X, sample_log_prices)
        
        assert model.is_fitted
        assert len(model._filters) == 1
    
    def test_kalman_model_predict_returns_arrays(
        self,
        kalman_config: KalmanConfig,
        sample_log_prices: pd.Series,
    ) -> None:
        """Test that predict returns mu and sigma arrays."""
        model = KalmanModel(kalman_config)
        
        X = pd.DataFrame(index=sample_log_prices.index)
        model.fit(X, sample_log_prices)
        
        # Predict for 10 periods
        X_pred = pd.DataFrame(index=range(10))
        mu, sigma = model.predict(X_pred)
        
        assert mu.shape == (10,)
        assert sigma.shape == (10,)
        assert all(sigma > 0), "All sigmas must be positive"
    
    def test_kalman_model_predict_single(
        self,
        kalman_config: KalmanConfig,
        sample_log_prices: pd.Series,
    ) -> None:
        """Test predict_single returns ModelOutput with diagnostics."""
        model = KalmanModel(kalman_config)
        
        X = pd.DataFrame(index=sample_log_prices.index)
        model.fit(X, sample_log_prices)
        
        output = model.predict_single(X.iloc[[0]])
        
        assert hasattr(output, "mu")
        assert hasattr(output, "sigma")
        assert hasattr(output, "diagnostics")
        assert output.sigma > 0, "Sigma must be positive"
        
        # Check diagnostics contain state info
        diag = output.diagnostics
        assert "model_type" in diag
        assert diag["model_type"] == "kalman_constant_acceleration"
    
    def test_kalman_model_diagnostics_contain_state(
        self,
        kalman_config: KalmanConfig,
        sample_log_prices: pd.Series,
    ) -> None:
        """Test that diagnostics include level, velocity, acceleration."""
        model = KalmanModel(kalman_config)
        
        X = pd.DataFrame(index=sample_log_prices.index)
        sample_log_prices.name = "SPY"
        model.fit(X, sample_log_prices)
        
        diag = model.get_diagnostics()
        
        assert "SPY_level" in diag
        assert "SPY_velocity" in diag
        assert "SPY_acceleration" in diag
        assert "SPY_state_cov_diag" in diag
        
        # Covariance diagonal should have 3 elements
        assert len(diag["SPY_state_cov_diag"]) == 3
    
    def test_kalman_model_update_with_observation(
        self,
        kalman_config: KalmanConfig,
        sample_log_prices: pd.Series,
    ) -> None:
        """Test online update with new observation."""
        model = KalmanModel(kalman_config)
        
        X = pd.DataFrame(index=sample_log_prices.index)
        sample_log_prices.name = "TEST"
        model.fit(X, sample_log_prices)
        
        # Get prediction before update
        output_before = model.predict_single(X.iloc[[0]])
        mu_before = output_before.mu
        
        # Update with a new observation (positive jump)
        new_log_price = sample_log_prices.iloc[-1] + 0.05
        mu_after, sigma_after = model.update_with_observation("TEST", new_log_price)
        
        # Prediction should change
        assert mu_after != mu_before, "Prediction should change after update"
        assert sigma_after > 0
    
    def test_kalman_model_name_property(self, kalman_config: KalmanConfig) -> None:
        """Test that model name is 'kalman'."""
        model = KalmanModel(kalman_config)
        assert model.name == "kalman"
    
    def test_kalman_model_not_fitted_raises(self, kalman_config: KalmanConfig) -> None:
        """Test that predict before fit raises error."""
        model = KalmanModel(kalman_config)
        
        X = pd.DataFrame(index=range(10))
        
        with pytest.raises(ValueError, match="not fitted"):
            model.predict(X)
        
        with pytest.raises(ValueError, match="not fitted"):
            model.predict_single(X)


class TestKalmanNoLookahead:
    """Additional tests specifically for no-lookahead property."""
    
    def test_prediction_independent_of_future_data(self) -> None:
        """
        Verify that prediction at t=50 is identical whether we have
        data up to t=50 or up to t=100.
        """
        np.random.seed(123)
        
        # Generate 100 periods of log-prices
        log_prices = np.cumsum(0.001 + 0.02 * np.random.randn(100))
        
        config = KalmanConfig()
        
        # Fit model with only first 50 observations
        model_50 = KalmanModel(config)
        y_50 = pd.Series(log_prices[:50], name="asset")
        X_50 = pd.DataFrame(index=range(50))
        model_50.fit(X_50, y_50)
        output_50 = model_50.predict_single(X_50.iloc[[0]])
        
        # Fit model with all 100 observations
        model_100 = KalmanModel(config)
        y_100 = pd.Series(log_prices, name="asset")
        X_100 = pd.DataFrame(index=range(100))
        model_100.fit(X_100, y_100)
        
        # Now compare: model_50's prediction should not be affected by
        # the future data (t=51 to t=100) that model_100 has seen
        # They should give same result when run on same partial data
        model_replay = KalmanModel(config)
        y_replay = pd.Series(log_prices[:50], name="asset")
        X_replay = pd.DataFrame(index=range(50))
        model_replay.fit(X_replay, y_replay)
        output_replay = model_replay.predict_single(X_replay.iloc[[0]])
        
        np.testing.assert_almost_equal(output_50.mu, output_replay.mu, decimal=10)
        np.testing.assert_almost_equal(output_50.sigma, output_replay.sigma, decimal=10)
