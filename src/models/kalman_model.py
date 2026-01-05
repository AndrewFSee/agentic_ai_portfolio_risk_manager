"""
Kalman Filter model for return prediction with uncertainty.

CONSTANT-ACCELERATION STATE-SPACE MODEL
========================================
Uses a 3D state vector [level, velocity, acceleration] to model the
log-price dynamics of financial assets. The model extracts trend signals
with natural uncertainty estimation from the Kalman filter covariance.

State Vector:
    x_t = [level_t, velocity_t, acceleration_t]'

State Transition (dt = 1 week):
    level_t      = level_{t-1} + velocity_{t-1}*dt + 0.5*accel_{t-1}*dt^2 + η_level
    velocity_t   = velocity_{t-1} + accel_{t-1}*dt + η_velocity
    acceleration_t = acceleration_{t-1} + η_accel

Observation Model:
    y_t = level_t + ε_t  (where y_t = log(price_t))

The observation is LOG-PRICE, not returns. Returns are computed at the
output stage as:
    mu = predicted_log_price_{t+1} - log_price_t

NOISE CONFIGURATION
===================
Process noise Q is diagonal with fixed variances from KalmanConfig:
    Q = diag([level_noise^2, velocity_noise^2, acceleration_noise^2])

Observation noise R is scalar from KalmanConfig:
    R = obs_noise^2

NOTE: Noise parameters are currently fixed by configuration.
See docs/gpt_researcher.md for future research on:
- EM-based maximum likelihood estimation of Q and R
- Regime-dependent noise calibration
- Kalman smoothing for retrospective analysis
"""

from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from src.config import KalmanConfig
from src.models.base import ModelProvider, ModelOutput


class ConstantAccelerationKalmanFilter:
    """
    Constant-acceleration Kalman filter for log-price modeling.
    
    State-space model with 3D state: [level, velocity, acceleration].
    
    State transition (F matrix, dt = time step):
        level_t      = level_{t-1} + vel_{t-1}*dt + 0.5*acc_{t-1}*dt^2
        velocity_t   = velocity_{t-1} + acc_{t-1}*dt
        acceleration_t = acceleration_{t-1}
    
    Observation (H matrix):
        y_t = level_t + ε_t
    
    Attributes:
        F: State transition matrix (3x3).
        H: Observation matrix (1x3).
        Q: Process noise covariance (3x3 diagonal).
        R: Observation noise variance (scalar).
        state: Current state estimate (3,).
        state_cov: Current state covariance (3x3).
    """
    
    def __init__(
        self,
        level_noise: float = 0.001,
        velocity_noise: float = 0.0005,
        acceleration_noise: float = 0.0001,
        obs_noise: float = 0.02,
        dt: float = 1.0,
    ) -> None:
        """
        Initialize the filter.
        
        Args:
            level_noise: Process noise std for level.
            velocity_noise: Process noise std for velocity.
            acceleration_noise: Process noise std for acceleration.
            obs_noise: Observation noise std.
            dt: Time step (weeks).
        """
        self.dt = dt
        
        # State transition matrix F
        # [level, velocity, acceleration]
        self.F = np.array([
            [1.0, dt, 0.5 * dt**2],
            [0.0, 1.0, dt],
            [0.0, 0.0, 1.0],
        ])
        
        # Observation matrix H (observe level only)
        self.H = np.array([[1.0, 0.0, 0.0]])
        
        # Process noise covariance Q (diagonal)
        self.Q = np.diag([
            level_noise**2,
            velocity_noise**2,
            acceleration_noise**2,
        ])
        
        # Observation noise variance R
        self.R = obs_noise**2
        
        # Filter state: [level, velocity, acceleration]
        self.state = np.zeros(3)
        
        # State covariance: initialize with moderate uncertainty
        self.state_cov = np.diag([obs_noise**2, 0.01**2, 0.001**2])
        
        # Store last log-price for return computation
        self._last_log_price: float | None = None
        
        # History for diagnostics
        self._states: list[np.ndarray] = []
        self._state_covs: list[np.ndarray] = []
        self._fitted = False
    
    def fit(self, log_prices: np.ndarray) -> "ConstantAccelerationKalmanFilter":
        """
        Run the filter through log-price data to estimate final state.
        
        Args:
            log_prices: Log-price sequence (NOT returns).
            
        Returns:
            Self.
        """
        if len(log_prices) < 2:
            raise ValueError("Need at least 2 observations to fit")
        
        # Initialize state from first few observations
        self.state[0] = log_prices[0]  # level = first log-price
        if len(log_prices) >= 2:
            self.state[1] = log_prices[1] - log_prices[0]  # velocity = first diff
        self.state[2] = 0.0  # acceleration starts at zero
        
        # Reset covariance
        self.state_cov = np.diag([self.R, 0.01**2, 0.001**2])
        
        self._states = [self.state.copy()]
        self._state_covs = [self.state_cov.copy()]
        
        # Run filter from second observation onward
        for obs in log_prices[1:]:
            self._update(obs)
        
        self._last_log_price = log_prices[-1]
        self._fitted = True
        return self
    
    def _update(self, y_obs: float) -> None:
        """
        Perform one Kalman filter update step (predict + correct).
        
        Args:
            y_obs: New log-price observation.
        """
        # ===== PREDICT STEP =====
        state_pred = self.F @ self.state
        cov_pred = self.F @ self.state_cov @ self.F.T + self.Q
        
        # ===== UPDATE STEP =====
        # Innovation (measurement residual)
        y_pred = self.H @ state_pred  # predicted observation
        innovation = y_obs - y_pred[0]
        
        # Innovation covariance
        S = self.H @ cov_pred @ self.H.T + self.R
        
        # Kalman gain (3x1)
        K = cov_pred @ self.H.T / S[0, 0]
        
        # Update state
        self.state = state_pred + K.flatten() * innovation
        
        # Update covariance (Joseph form for numerical stability)
        I = np.eye(3)
        self.state_cov = (I - K @ self.H) @ cov_pred
        
        # Ensure symmetry
        self.state_cov = (self.state_cov + self.state_cov.T) / 2
        
        self._states.append(self.state.copy())
        self._state_covs.append(self.state_cov.copy())
        self._last_log_price = y_obs
    
    def predict_next(self) -> tuple[float, float]:
        """
        Predict next log-price and return (as expected return).
        
        Returns:
            Tuple of (expected_return, return_uncertainty).
            Expected return = predicted_log_price_{t+1} - current_log_price_t.
            Uncertainty includes state uncertainty and observation noise.
        """
        if not self._fitted:
            raise ValueError("Filter not fitted")
        
        # Predict state for next period
        state_pred = self.F @ self.state
        cov_pred = self.F @ self.state_cov @ self.F.T + self.Q
        
        # Predicted log-price (level component)
        pred_log_price = state_pred[0]
        
        # Prediction variance for observation
        pred_var = self.H @ cov_pred @ self.H.T + self.R
        pred_std = np.sqrt(pred_var[0, 0])
        
        # Convert to return: log(P_{t+1}) - log(P_t)
        if self._last_log_price is not None:
            expected_return = pred_log_price - self._last_log_price
        else:
            expected_return = 0.0
        
        # Return uncertainty is the prediction std
        # (first-order approximation for log returns)
        return_uncertainty = pred_std
        
        return expected_return, return_uncertainty
    
    def update_online(self, log_price: float) -> tuple[float, float]:
        """
        Update filter with new log-price and return next prediction.
        
        Args:
            log_price: New log-price observation.
            
        Returns:
            Tuple of (expected_return, return_uncertainty).
        """
        self._update(log_price)
        return self.predict_next()
    
    def get_current_state(self) -> dict[str, float]:
        """
        Get current state estimates.
        
        Returns:
            Dict with level, velocity, acceleration and their uncertainties.
        """
        std = np.sqrt(np.diag(self.state_cov))
        return {
            "level": self.state[0],
            "velocity": self.state[1],
            "acceleration": self.state[2],
            "level_std": std[0],
            "velocity_std": std[1],
            "acceleration_std": std[2],
        }
    
    def get_state_history(self) -> np.ndarray:
        """Get history of state estimates (N x 3)."""
        return np.array(self._states)
    
    def get_covariance_history(self) -> list[np.ndarray]:
        """Get history of state covariances."""
        return self._state_covs


class KalmanModel(ModelProvider):
    """
    Kalman Filter model for return prediction using constant-acceleration state-space.
    
    Uses a 3D state vector [level, velocity, acceleration] to model log-price
    dynamics. The filter extracts trend signals with natural uncertainty
    estimation from the Kalman filter covariance.
    
    IMPORTANT: This model expects LOG-PRICES as input, not returns.
    Returns are computed internally as the difference in predicted vs current log-price.
    
    Attributes:
        config: Kalman model configuration.
        filters: Dictionary of per-asset Kalman filters.
    """
    
    def __init__(self, config: KalmanConfig) -> None:
        """
        Initialize Kalman model.
        
        Args:
            config: Kalman model configuration with noise parameters.
        """
        self.config = config
        self._filters: dict[str, ConstantAccelerationKalmanFilter] = {}
        self._fitted = False
        self._last_predictions: dict[str, tuple[float, float]] = {}
    
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sample_weight: np.ndarray | None = None,
    ) -> "KalmanModel":
        """
        Fit Kalman filter to log-price history.
        
        IMPORTANT: y must be LOG-PRICES, not returns.
        The filter operates on log(price) and predicts returns internally.
        
        Args:
            X: Feature DataFrame (not used, for API compatibility).
            y: Target Series - must be LOG-PRICES (log of price series).
            sample_weight: Not used.
            
        Returns:
            Self.
        """
        logger.info(f"Fitting Kalman filter with {len(y)} observations")
        
        # Create constant-acceleration filter with config parameters
        filter_obj = ConstantAccelerationKalmanFilter(
            level_noise=self.config.level_noise,
            velocity_noise=self.config.velocity_noise,
            acceleration_noise=self.config.acceleration_noise,
            obs_noise=self.config.obs_noise,
            dt=self.config.dt,
        )
        
        # Fit to log-prices
        filter_obj.fit(y.values)
        
        # Store filter (single asset)
        asset_name = y.name if y.name else "default"
        self._filters[asset_name] = filter_obj
        
        # Store last prediction (as return, not log-price)
        mu, sigma = filter_obj.predict_next()
        self._last_predictions[asset_name] = (mu, sigma)
        
        logger.info(
            f"Kalman filter fitted for {asset_name}: "
            f"level={filter_obj.state[0]:.4f}, "
            f"velocity={filter_obj.state[1]:.6f}, "
            f"acceleration={filter_obj.state[2]:.8f}"
        )
        
        self._fitted = True
        return self
    
    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """
        Generate return predictions for multiple periods.
        
        Note: For Kalman filter without updates, predictions use
        the last state forecast. Call update_with_observation() for
        online updates.
        
        Args:
            X: Feature DataFrame (for shape only).
            
        Returns:
            Tuple of (mu, sigma) arrays - expected returns and uncertainties.
        """
        if not self._fitted:
            raise ValueError("Model not fitted")
        
        n = len(X)
        
        # Get last prediction (same for all future periods without updates)
        if self._last_predictions:
            mu_val, sigma_val = list(self._last_predictions.values())[0]
        else:
            mu_val, sigma_val = 0.0, 0.02
        
        mu = np.full(n, mu_val)
        sigma = np.full(n, sigma_val)
        
        return mu, sigma
    
    def predict_single(self, X: pd.DataFrame) -> ModelOutput:
        """
        Predict return for single observation.
        
        Args:
            X: Feature DataFrame (not used).
            
        Returns:
            ModelOutput with expected return, uncertainty, and state diagnostics.
        """
        if not self._fitted:
            raise ValueError("Model not fitted")
        
        if self._last_predictions:
            mu, sigma = list(self._last_predictions.values())[0]
        else:
            mu, sigma = 0.0, 0.02
        
        # Ensure sigma is strictly positive
        sigma = max(sigma, 1e-8)
        
        return ModelOutput(
            mu=mu,
            sigma=sigma,
            diagnostics=self.get_diagnostics(),
        )
    
    def update_with_observation(
        self,
        asset: str,
        log_price: float,
    ) -> tuple[float, float]:
        """
        Update filter with new log-price observation and get next prediction.
        
        Args:
            asset: Asset name.
            log_price: New log-price observation (log of price).
            
        Returns:
            Tuple of (expected_return, return_uncertainty).
        """
        if asset not in self._filters:
            raise ValueError(f"No filter for asset {asset}")
        
        mu, sigma = self._filters[asset].update_online(log_price)
        self._last_predictions[asset] = (mu, sigma)
        
        return mu, sigma
    
    def get_diagnostics(self) -> dict[str, Any]:
        """
        Get model diagnostics including state vector components.
        
        Returns:
            Dictionary with filter state (level, velocity, acceleration)
            and covariance diagonal.
        """
        diagnostics = {
            "model_type": "kalman_constant_acceleration",
            "level_noise": self.config.level_noise,
            "velocity_noise": self.config.velocity_noise,
            "acceleration_noise": self.config.acceleration_noise,
            "obs_noise": self.config.obs_noise,
            "n_assets_fitted": len(self._filters),
        }
        
        # Add per-asset state info
        for asset, filter_obj in self._filters.items():
            state_info = filter_obj.get_current_state()
            diagnostics[f"{asset}_level"] = state_info["level"]
            diagnostics[f"{asset}_velocity"] = state_info["velocity"]
            diagnostics[f"{asset}_acceleration"] = state_info["acceleration"]
            diagnostics[f"{asset}_state_cov_diag"] = np.diag(filter_obj.state_cov).tolist()
        
        return diagnostics
    
    @property
    def is_fitted(self) -> bool:
        return self._fitted
    
    @property
    def name(self) -> str:
        return "kalman"
