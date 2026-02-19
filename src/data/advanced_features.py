"""
Advanced feature engineering module.

Provides Kalman-derived and wavelet-based features for predictive models.
All features are computed causally (no lookahead bias):
- Features at time t use only data available up to and including time t
- Features are aligned to predict return from t to t+1

Feature Categories:
1. Kalman Features: Extracted from constant-acceleration Kalman filter
2. Wavelet Features: Denoised signals via discrete wavelet transform (experimental)
3. Additional Features: Cross-asset correlations, term spreads, etc.

Usage:
    from src.data.advanced_features import AdvancedFeatureEngine
    
    engine = AdvancedFeatureEngine(config.features, config.models.kalman)
    features = engine.compute_all(prices, returns)
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from src.config import (
    FeatureConfig,
    KalmanConfig,
    KalmanFeaturesConfig,
    WaveletFeaturesConfig,
    AdditionalFeaturesConfig,
)

# Optional wavelet import
try:
    import pywt
    HAS_PYWAVELETS = True
except (ImportError, ValueError):
    HAS_PYWAVELETS = False
    logger.debug("PyWavelets not available. Wavelet features unavailable.")


@dataclass
class KalmanState:
    """State output from Kalman filter at a single time step."""
    level: float
    velocity: float
    acceleration: float
    level_uncertainty: float
    velocity_uncertainty: float
    acceleration_uncertainty: float


class KalmanFeatureExtractor:
    """
    Extract features from constant-acceleration Kalman filter.
    
    Runs the Kalman filter causally through log-prices to extract:
    - Smoothed level (log-price estimate)
    - Velocity (trend/drift rate)
    - Acceleration (trend change rate)
    - Innovation (observation - predicted)
    - State uncertainties from covariance diagonal
    
    All outputs are strictly causal: feature at t uses data [0, t] only.
    """
    
    def __init__(self, kalman_config: KalmanConfig) -> None:
        """
        Initialize with Kalman filter configuration.
        
        Args:
            kalman_config: Kalman model configuration with noise parameters.
        """
        self.config = kalman_config
        self.dt = kalman_config.dt
        
        # State transition matrix F
        dt = self.dt
        self.F = np.array([
            [1.0, dt, 0.5 * dt**2],
            [0.0, 1.0, dt],
            [0.0, 0.0, 1.0],
        ])
        
        # Observation matrix H (observe level only)
        self.H = np.array([[1.0, 0.0, 0.0]])
        
        # Process noise covariance Q (diagonal)
        self.Q = np.diag([
            kalman_config.level_noise**2,
            kalman_config.velocity_noise**2,
            kalman_config.acceleration_noise**2,
        ])
        
        # Observation noise variance R
        self.R = kalman_config.obs_noise**2
    
    def extract_features(
        self,
        log_prices: pd.Series,
        outputs: list[str],
    ) -> pd.DataFrame:
        """
        Run Kalman filter through log-prices and extract features.
        
        Args:
            log_prices: Log-price series (DatetimeIndex).
            outputs: Which features to output (level, velocity, etc.).
            
        Returns:
            DataFrame with Kalman-derived features, same index as input.
        """
        if len(log_prices) < 2:
            return pd.DataFrame(index=log_prices.index)
        
        n = len(log_prices)
        values = log_prices.values
        
        # Initialize state
        state = np.array([
            values[0],  # level = first observation
            values[1] - values[0] if n > 1 else 0.0,  # velocity = first diff
            0.0,  # acceleration = 0
        ])
        
        # Initialize covariance
        state_cov = np.diag([self.R, 0.01**2, 0.001**2])
        
        # Storage for outputs
        levels = np.zeros(n)
        velocities = np.zeros(n)
        accelerations = np.zeros(n)
        level_uncertainties = np.zeros(n)
        velocity_uncertainties = np.zeros(n)
        accel_uncertainties = np.zeros(n)
        innovations = np.zeros(n)
        
        # First observation: use initial state
        levels[0] = state[0]
        velocities[0] = state[1]
        accelerations[0] = state[2]
        level_uncertainties[0] = np.sqrt(state_cov[0, 0])
        velocity_uncertainties[0] = np.sqrt(state_cov[1, 1])
        accel_uncertainties[0] = np.sqrt(state_cov[2, 2])
        innovations[0] = 0.0  # No prediction for first observation
        
        # Run filter through data
        for t in range(1, n):
            # Predict
            state_pred = self.F @ state
            cov_pred = self.F @ state_cov @ self.F.T + self.Q
            
            # Innovation (observation - predicted level)
            y = values[t]
            y_pred = (self.H @ state_pred)[0]
            innovation = y - y_pred
            
            # Kalman gain
            S = (self.H @ cov_pred @ self.H.T)[0, 0] + self.R
            K = cov_pred @ self.H.T / S
            
            # Update
            state = state_pred + K.flatten() * innovation
            state_cov = (np.eye(3) - K @ self.H) @ cov_pred
            
            # Store results (filtered estimates at time t)
            levels[t] = state[0]
            velocities[t] = state[1]
            accelerations[t] = state[2]
            level_uncertainties[t] = np.sqrt(max(0, state_cov[0, 0]))
            velocity_uncertainties[t] = np.sqrt(max(0, state_cov[1, 1]))
            accel_uncertainties[t] = np.sqrt(max(0, state_cov[2, 2]))
            innovations[t] = innovation
        
        # Compute rolling volatility for normalization (12-week window)
        vol_window = 12
        rolling_vol = pd.Series(velocities).rolling(window=vol_window, min_periods=vol_window).std().values
        # Fill early NaN values with the first valid rolling vol value
        first_valid_vol = rolling_vol[vol_window - 1] if len(rolling_vol) >= vol_window else 0.01
        rolling_vol = np.where(np.isnan(rolling_vol), first_valid_vol, rolling_vol)
        
        # Build output DataFrame
        features = {}
        
        if "level" in outputs:
            features["kf_level"] = levels
        if "velocity" in outputs:
            features["kf_velocity"] = velocities
        if "acceleration" in outputs:
            features["kf_acceleration"] = accelerations
        if "smoothed_return" in outputs:
            # Smoothed return = level_t - level_{t-1}
            smoothed_ret = np.diff(levels, prepend=levels[0])
            features["kf_smoothed_return"] = smoothed_ret
        if "innovation" in outputs:
            features["kf_innovation"] = innovations
        if "uncertainty" in outputs:
            features["kf_level_uncertainty"] = level_uncertainties
            features["kf_velocity_uncertainty"] = velocity_uncertainties
        
        # Normalized features (divided by rolling volatility for scale invariance)
        if "velocity_norm" in outputs or "velocity" in outputs:
            # Velocity normalized by its own rolling std (z-score style)
            vel_norm = velocities / (rolling_vol + 1e-8)
            features["kf_velocity_norm"] = vel_norm
        
        if "acceleration_norm" in outputs or "acceleration" in outputs:
            # Acceleration normalized by rolling vol
            accel_norm = accelerations / (rolling_vol + 1e-8)
            features["kf_acceleration_norm"] = accel_norm
        
        if "innovation_norm" in outputs or "innovation" in outputs:
            # Innovation normalized by rolling vol
            innov_norm = innovations / (rolling_vol + 1e-8)
            features["kf_innovation_norm"] = innov_norm
        
        # Z-scored features (standardized by rolling mean and std)
        # These use expanding/rolling windows for proper standardization
        zscore_window = 26  # 6-month standardization window
        
        if "velocity_zscore" in outputs or "velocity" in outputs:
            vel_series = pd.Series(velocities, index=log_prices.index)
            vel_mean = vel_series.rolling(window=zscore_window, min_periods=zscore_window).mean()
            vel_std = vel_series.rolling(window=zscore_window, min_periods=zscore_window).std()
            vel_zscore = ((vel_series - vel_mean) / (vel_std + 1e-8)).values
            # Fill early NaN values with zero (no historical context)
            vel_zscore = np.where(np.isnan(vel_zscore), 0.0, vel_zscore)
            features["kf_velocity_zscore"] = vel_zscore
        
        if "acceleration_zscore" in outputs or "acceleration" in outputs:
            accel_series = pd.Series(accelerations, index=log_prices.index)
            accel_mean = accel_series.rolling(window=zscore_window, min_periods=zscore_window).mean()
            accel_std = accel_series.rolling(window=zscore_window, min_periods=zscore_window).std()
            accel_zscore = ((accel_series - accel_mean) / (accel_std + 1e-8)).values
            accel_zscore = np.where(np.isnan(accel_zscore), 0.0, accel_zscore)
            features["kf_acceleration_zscore"] = accel_zscore
        
        if "innovation_zscore" in outputs or "innovation" in outputs:
            innov_series = pd.Series(innovations, index=log_prices.index)
            innov_mean = innov_series.rolling(window=zscore_window, min_periods=zscore_window).mean()
            innov_std = innov_series.rolling(window=zscore_window, min_periods=zscore_window).std()
            innov_zscore = ((innov_series - innov_mean) / (innov_std + 1e-8)).values
            innov_zscore = np.where(np.isnan(innov_zscore), 0.0, innov_zscore)
            features["kf_innovation_zscore"] = innov_zscore
        
        # Lagged Kalman features (for additional predictive information)
        # Lag 1 = value from 1 week ago, Lag 4 = 4 weeks ago
        lag_periods = [1, 4]
        
        if "velocity_lagged" in outputs or "velocity" in outputs:
            vel_series = pd.Series(velocities, index=log_prices.index)
            for lag in lag_periods:
                lagged = vel_series.shift(lag).values
                lagged = np.where(np.isnan(lagged), 0.0, lagged)
                features[f"kf_velocity_lag{lag}"] = lagged
        
        if "velocity_norm_lagged" in outputs or "velocity" in outputs:
            vel_norm_series = pd.Series(features.get("kf_velocity_norm", vel_norm), index=log_prices.index)
            for lag in lag_periods:
                lagged = vel_norm_series.shift(lag).values
                lagged = np.where(np.isnan(lagged), 0.0, lagged)
                features[f"kf_velocity_norm_lag{lag}"] = lagged
        
        if "acceleration_lagged" in outputs or "acceleration" in outputs:
            accel_series = pd.Series(accelerations, index=log_prices.index)
            for lag in lag_periods:
                lagged = accel_series.shift(lag).values
                lagged = np.where(np.isnan(lagged), 0.0, lagged)
                features[f"kf_acceleration_lag{lag}"] = lagged
        
        if "innovation_lagged" in outputs or "innovation" in outputs:
            innov_series = pd.Series(innovations, index=log_prices.index)
            for lag in lag_periods:
                lagged = innov_series.shift(lag).values
                lagged = np.where(np.isnan(lagged), 0.0, lagged)
                features[f"kf_innovation_lag{lag}"] = lagged

        return pd.DataFrame(features, index=log_prices.index)


class WaveletFeatureExtractor:
    """
    Extract features from wavelet denoising.
    
    Uses discrete wavelet transform (DWT) to decompose and denoise
    return series. Features are computed using an EXPANDING WINDOW
    approach to ensure causality:
    - At each time t, wavelet transform uses data [0, t] only
    - Denoised value at t is from expanding-window reconstruction
    
    NOTE: This is computationally expensive for long series.
    Consider caching or batch computation.
    
    RESEARCH NOTE (see docs/gpt_researcher.md):
    Standard DWT is non-causal. The expanding window approach provides
    a causal approximation but may have different statistical properties
    near boundaries. Further research needed on:
    - Boundary effects and padding strategies
    - Causal wavelet alternatives (e.g., causal wavelets, online DWT)
    """
    
    def __init__(self, config: WaveletFeaturesConfig) -> None:
        """
        Initialize wavelet extractor.
        
        Args:
            config: Wavelet feature configuration.
        """
        if not HAS_PYWAVELETS:
            raise ImportError(
                "PyWavelets required for wavelet features. "
                "Install with: pip install pywavelets"
            )
        
        self.config = config
        self.wavelet = config.wavelet
        self.mode = config.mode
        self.levels = config.levels
        self.threshold_method = config.threshold_method
        self.threshold_scale = config.threshold_scale
        self.min_window = config.min_window
        self.window_mode = getattr(config, 'window_mode', 'expanding')
        self.rolling_window = getattr(config, 'rolling_window', 52)
    
    def extract_features(
        self,
        returns: pd.Series,
        outputs: list[str],
    ) -> pd.DataFrame:
        """
        Extract wavelet features from return series using expanding or rolling window.
        
        Window modes:
        - "expanding": Uses all data from start to current time t
        - "rolling": Uses a fixed-size window ending at time t
        
        Both modes are strictly causal (no lookahead bias).
        
        Args:
            returns: Return series (DatetimeIndex).
            outputs: Which features to output.
            
        Returns:
            DataFrame with wavelet-derived features.
        """
        n = len(returns)
        min_obs = max(self.min_window, self.rolling_window if self.window_mode == "rolling" else self.min_window)
        
        if n < min_obs:
            # Return empty DataFrame if not enough data
            return pd.DataFrame(index=returns.index)
        
        values = returns.values
        
        # Storage
        denoised = np.full(n, np.nan)
        residuals = np.full(n, np.nan)
        detail_energies = np.full(n, np.nan)
        approx_energies = np.full(n, np.nan)
        low_high_ratios = np.full(n, np.nan)
        
        # Process each time point
        for t in range(min_obs, n):
            # Determine window based on mode
            if self.window_mode == "rolling":
                # Rolling window: fixed-size window ending at t
                start_idx = max(0, t + 1 - self.rolling_window)
                window_data = values[start_idx:t + 1]
            else:
                # Expanding window: all data up to and including t
                window_data = values[:t + 1]
            
            try:
                # Decompose
                coeffs = pywt.wavedec(window_data, self.wavelet, mode=self.mode, level=self.levels)
                
                # Compute threshold (universal threshold)
                # sigma = MAD / 0.6745 (robust noise estimate from finest detail)
                detail_finest = coeffs[-1]
                sigma = np.median(np.abs(detail_finest)) / 0.6745
                threshold = sigma * np.sqrt(2 * np.log(len(window_data))) * self.threshold_scale
                
                # Compute energy at each level
                approx_energy = np.sum(coeffs[0]**2)
                approx_energies[t] = approx_energy
                
                # Soft threshold detail coefficients (keep approximation)
                coeffs_thresh = [coeffs[0]]  # Keep approximation
                total_detail_energy = 0.0
                for i, detail in enumerate(coeffs[1:], 1):
                    thresholded = pywt.threshold(detail, threshold, mode='soft')
                    coeffs_thresh.append(thresholded)
                    total_detail_energy += np.sum(detail**2)
                
                # Low/high frequency energy ratio
                # Low = approximation, High = detail
                if total_detail_energy > 0:
                    low_high_ratios[t] = approx_energy / (total_detail_energy + 1e-10)
                else:
                    low_high_ratios[t] = 0.0
                
                # Reconstruct
                reconstructed = pywt.waverec(coeffs_thresh, self.wavelet, mode=self.mode)
                
                # Align length (waverec may produce different length)
                if len(reconstructed) > len(window_data):
                    reconstructed = reconstructed[:len(window_data)]
                elif len(reconstructed) < len(window_data):
                    # Pad with last value
                    reconstructed = np.pad(
                        reconstructed,
                        (0, len(window_data) - len(reconstructed)),
                        mode='edge'
                    )
                
                # Extract the value at time t (last in window)
                denoised[t] = reconstructed[-1]
                residuals[t] = values[t] - denoised[t]
                detail_energies[t] = total_detail_energy
                
            except Exception as e:
                logger.warning(f"Wavelet decomposition failed at t={t}: {e}")
                denoised[t] = values[t]
                residuals[t] = 0.0
                detail_energies[t] = 0.0
                low_high_ratios[t] = 0.0
        
        # Build output DataFrame
        features = {}
        
        if "denoised_return" in outputs:
            features["wavelet_denoised_return"] = denoised
        if "residual" in outputs:
            features["wavelet_residual"] = residuals
        if "detail_energy" in outputs:
            features["wavelet_detail_energy"] = detail_energies
        if "low_high_ratio" in outputs or "detail_energy" in outputs:
            # Low/high frequency energy ratio (low energy = smooth trend, high = noise)
            features["wavelet_low_high_ratio"] = low_high_ratios
        if "approx_energy" in outputs:
            features["wavelet_approx_energy"] = approx_energies
        
        return pd.DataFrame(features, index=returns.index)


class AdditionalFeatureExtractor:
    """
    Extract additional cross-asset and time-series features.
    
    Features:
    - Rolling correlation to SPY (market beta proxy)
    - Term spread proxy (TLT - IEF returns)
    - Additional momentum/vol on smoothed series
    """
    
    def __init__(self, config: AdditionalFeaturesConfig) -> None:
        """
        Initialize additional feature extractor.
        
        Args:
            config: Additional features configuration.
        """
        self.config = config
        self.spy_corr_window = config.spy_correlation_window
        self.term_spread_enabled = config.term_spread_enabled
    
    def compute_spy_correlation(
        self,
        returns: pd.DataFrame,
        ticker: str,
    ) -> pd.Series:
        """
        Compute rolling correlation of asset returns to SPY.
        
        Args:
            returns: Returns DataFrame with all assets.
            ticker: Target ticker.
            
        Returns:
            Series of rolling correlations.
        """
        if "SPY" not in returns.columns or ticker not in returns.columns:
            return pd.Series(index=returns.index, dtype=float)
        
        if ticker == "SPY":
            # SPY correlation with itself is 1
            return pd.Series(1.0, index=returns.index)
        
        return returns[ticker].rolling(self.spy_corr_window).corr(returns["SPY"])
    
    def compute_term_spread(self, returns: pd.DataFrame) -> pd.Series:
        """
        Compute term spread proxy from TLT - IEF returns.
        
        This is a proxy for yield curve slope changes:
        - Positive: Long-end yields falling more than intermediate
        - Negative: Long-end yields rising more than intermediate
        
        Args:
            returns: Returns DataFrame.
            
        Returns:
            Term spread proxy series.
        """
        if "TLT" not in returns.columns or "IEF" not in returns.columns:
            return pd.Series(index=returns.index, dtype=float)
        
        return returns["TLT"] - returns["IEF"]
    
    def extract_features(
        self,
        returns: pd.DataFrame,
        ticker: str,
    ) -> pd.DataFrame:
        """
        Extract additional features for a ticker.
        
        Args:
            returns: Returns DataFrame with all assets.
            ticker: Target ticker.
            
        Returns:
            DataFrame with additional features.
        """
        features = {}
        
        # SPY correlation
        features["spy_corr"] = self.compute_spy_correlation(returns, ticker)
        
        # Term spread (same for all tickers, but compute once per ticker call)
        if self.term_spread_enabled:
            features["term_spread"] = self.compute_term_spread(returns)
        
        return pd.DataFrame(features, index=returns.index)


class AdvancedFeatureEngine:
    """
    Unified engine for computing advanced features.
    
    Orchestrates Kalman, wavelet, and additional feature extractors
    based on configuration. Respects feature set presets.
    
    Usage:
        engine = AdvancedFeatureEngine(feature_config, kalman_config)
        features = engine.compute_all_features(prices, returns, ticker)
    """
    
    def __init__(
        self,
        feature_config: FeatureConfig,
        kalman_config: KalmanConfig,
    ) -> None:
        """
        Initialize the advanced feature engine.
        
        Args:
            feature_config: Feature configuration with set and sub-configs.
            kalman_config: Kalman model configuration.
        """
        self.feature_config = feature_config
        self.kalman_config = kalman_config
        
        # Get active flags based on feature set
        self.active_flags = feature_config.get_active_feature_flags()
        
        # Initialize extractors based on what's active
        self._kalman_extractor: KalmanFeatureExtractor | None = None
        self._wavelet_extractor: WaveletFeatureExtractor | None = None
        self._additional_extractor: AdditionalFeatureExtractor | None = None
        
        if self.active_flags["kalman"] and feature_config.kalman_features.enabled:
            self._kalman_extractor = KalmanFeatureExtractor(kalman_config)
            logger.debug("Kalman feature extractor initialized")
        
        if self.active_flags["wavelets"] and feature_config.wavelet_features.enabled:
            if HAS_PYWAVELETS:
                self._wavelet_extractor = WaveletFeatureExtractor(
                    feature_config.wavelet_features
                )
                logger.debug("Wavelet feature extractor initialized")
            else:
                logger.warning(
                    "Wavelet features enabled but PyWavelets not installed. "
                    "Install with: pip install pywavelets"
                )
        
        if self.active_flags["additional"] and feature_config.additional_features.enabled:
            self._additional_extractor = AdditionalFeatureExtractor(
                feature_config.additional_features
            )
            logger.debug("Additional feature extractor initialized")
    
    def compute_ticker_features(
        self,
        ticker: str,
        prices: pd.Series,
        returns: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Compute all advanced features for a single ticker.
        
        Args:
            ticker: Asset ticker symbol.
            prices: Price series for this ticker.
            returns: Full returns DataFrame (for cross-asset features).
            
        Returns:
            DataFrame with advanced features, index aligned to prices.
        """
        all_features = []
        
        # Kalman features (from log-prices)
        if self._kalman_extractor is not None:
            log_prices = np.log(prices.replace(0, np.nan)).dropna()
            if len(log_prices) > 1:
                kalman_features = self._kalman_extractor.extract_features(
                    log_prices,
                    outputs=self.feature_config.kalman_features.outputs,
                )
                all_features.append(kalman_features)
        
        # Wavelet features (from returns)
        if self._wavelet_extractor is not None and ticker in returns.columns:
            wavelet_features = self._wavelet_extractor.extract_features(
                returns[ticker],
                outputs=self.feature_config.wavelet_features.outputs,
            )
            all_features.append(wavelet_features)
        
        # Additional features
        if self._additional_extractor is not None:
            additional_features = self._additional_extractor.extract_features(
                returns,
                ticker,
            )
            all_features.append(additional_features)
        
        if not all_features:
            return pd.DataFrame(index=prices.index)
        
        # Combine and align to price index
        combined = pd.concat(all_features, axis=1)
        combined = combined.reindex(prices.index)
        
        return combined
    
    def get_feature_names(self) -> list[str]:
        """
        Get list of feature names that will be generated.
        
        Returns:
            List of feature column names.
        """
        names = []
        
        if self._kalman_extractor is not None:
            for output in self.feature_config.kalman_features.outputs:
                if output == "level":
                    names.append("kf_level")
                elif output == "velocity":
                    names.append("kf_velocity")
                elif output == "acceleration":
                    names.append("kf_acceleration")
                elif output == "smoothed_return":
                    names.append("kf_smoothed_return")
                elif output == "innovation":
                    names.append("kf_innovation")
                elif output == "uncertainty":
                    names.extend(["kf_level_uncertainty", "kf_velocity_uncertainty"])
        
        if self._wavelet_extractor is not None:
            for output in self.feature_config.wavelet_features.outputs:
                if output == "denoised_return":
                    names.append("wavelet_denoised_return")
                elif output == "residual":
                    names.append("wavelet_residual")
                elif output == "detail_energy":
                    names.append("wavelet_detail_energy")
        
        if self._additional_extractor is not None:
            names.append("spy_corr")
            if self.feature_config.additional_features.term_spread_enabled:
                names.append("term_spread")
        
        return names
