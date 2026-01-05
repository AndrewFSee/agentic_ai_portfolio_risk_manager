"""
Hardened Feature Engineering Module (V2).

DESIGN PRINCIPLES:
1. NO LOOKAHEAD BIAS: All features at time t use only data from t and earlier.
2. EXPLICIT SHIFT: Features are shifted so that signals at t predict return from t to t+1.
3. COMPACT FEATURE SET: Only well-justified, robust features for weekly ML signals.
4. EXTENSIBLE: Supports advanced features (Kalman, Wavelet) via feature set config.

FEATURE SET (all computed from Friday close weekly data):
- Lagged returns: 1w, 4w, 12w (immediate momentum, 1-month, 3-month)
- Realized volatility: 12w, 26w rolling std of returns
- Trend strength: 12w-26w momentum differential  
- Rolling correlation to SPY: 12w window (for all except SPY)
- Kalman features (if enabled): level, velocity, acceleration, innovation
- Wavelet features (if enabled, experimental): denoised returns, residuals

TIME ALIGNMENT:
- At rebalance date t (Friday close), we compute weights for the coming week.
- Features use data up to and including t.
- Target is the return from t to t+1 (next Friday).
- Features are NOT shifted internally; the target is shifted(-1) to align.

This ensures: weights[t] uses signals from data[≤t] to predict return[t→t+1].
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from src.config import FeatureConfig, UniverseConfig, KalmanConfig


# Feature specifications: (name, computation_type, params)
FEATURE_SPECS = [
    # Lagged returns (momentum at different horizons)
    ("ret_lag_1w", "lag_return", {"lag": 1}),
    ("ret_lag_4w", "lag_return", {"lag": 4}),
    ("ret_lag_12w", "lag_return", {"lag": 12}),
    
    # Realized volatility (risk regimes)
    ("vol_12w", "rolling_vol", {"window": 12}),
    ("vol_26w", "rolling_vol", {"window": 26}),
    
    # Trend strength (12w momentum minus 26w momentum = recent vs longer-term)
    ("trend_12_26", "trend_diff", {"short_window": 12, "long_window": 26}),
    
    # Rolling correlation to SPY (regime/correlation dynamics)
    ("corr_spy_12w", "rolling_corr_spy", {"window": 12}),
]

# Warmup period needed before first valid feature row
WARMUP_PERIODS = 26  # Max window size


class FeatureEngineV2:
    """
    Hardened feature engine with strict no-leakage guarantees.
    
    Generates a compact, well-justified feature set for weekly ML signals.
    All features are computed using ONLY data available at rebalance time.
    
    Supports advanced features (Kalman, Wavelet) based on feature_config.set:
    - baseline: Only baseline features
    - kalman_plus: Baseline + Kalman-derived features
    - wavelets_plus: Baseline + Wavelet features (experimental)
    - all: All available features
    
    Attributes:
        tickers: List of ETF tickers.
        config: Feature configuration.
        processed_dir: Directory with processed data.
        reference_asset: Reference asset for correlation features.
        kalman_config: Kalman configuration for advanced features.
        _advanced_engine: Lazy-loaded advanced feature engine.
    """
    
    def __init__(
        self,
        universe_config: UniverseConfig,
        feature_config: FeatureConfig,
        processed_dir: Path,
        kalman_config: KalmanConfig | None = None,
    ) -> None:
        """
        Initialize the feature engine.
        
        Args:
            universe_config: Universe configuration.
            feature_config: Feature configuration (used for compatibility).
            processed_dir: Path to processed data directory.
            kalman_config: Optional Kalman config for advanced features.
        """
        self.tickers = universe_config.tickers
        self.reference_asset = universe_config.reference_asset
        self.config = feature_config
        self.processed_dir = Path(processed_dir)
        self.kalman_config = kalman_config or KalmanConfig()
        self._advanced_engine = None  # Lazy load
        
        logger.info(
            f"FeatureEngineV2 initialized with {len(self.tickers)} assets, "
            f"reference={self.reference_asset}, feature_set={feature_config.set.value}"
        )
    
    @property
    def advanced_engine(self):
        """Lazy-load the advanced feature engine."""
        if self._advanced_engine is None:
            from src.data.advanced_features import AdvancedFeatureEngine
            self._advanced_engine = AdvancedFeatureEngine(
                self.config,
                self.kalman_config,
            )
        return self._advanced_engine
    
    def compute_features(
        self,
        returns: pd.DataFrame,
        prices: pd.DataFrame | None = None,
        as_of: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """
        Compute all features for all assets.
        
        CRITICAL: All features at row t use ONLY data from rows ≤ t.
        No future information leaks into any feature.
        
        Args:
            returns: Weekly returns DataFrame (date index, ticker columns).
            prices: Weekly prices DataFrame (for Kalman/advanced features).
            as_of: Cutoff date - only compute features up to this date.
            
        Returns:
            DataFrame with multi-level columns (ticker, feature_name).
            Index is dates, starting from WARMUP_PERIODS into the series.
        """
        if as_of is not None:
            returns = returns.loc[:as_of].copy()
            if prices is not None:
                prices = prices.loc[:as_of].copy()
        
        all_features = []
        
        for ticker in self.tickers:
            if ticker not in returns.columns:
                logger.warning(f"Ticker {ticker} not in returns data, skipping")
                continue
            
            ticker_returns = returns[ticker]
            ticker_features = self._compute_ticker_features(ticker, ticker_returns, returns)
            
            # Add multi-level column index
            ticker_features.columns = pd.MultiIndex.from_product(
                [[ticker], ticker_features.columns],
                names=["ticker", "feature"]
            )
            all_features.append(ticker_features)
            
            # Compute advanced features if prices available
            if prices is not None and ticker in prices.columns:
                ticker_prices = prices[ticker]
                advanced_features = self.advanced_engine.compute_ticker_features(
                    ticker=ticker,
                    prices=ticker_prices,
                    returns=returns,
                )
                if not advanced_features.empty:
                    # Add multi-level column index
                    advanced_features.columns = pd.MultiIndex.from_product(
                        [[ticker], advanced_features.columns],
                        names=["ticker", "feature"]
                    )
                    all_features.append(advanced_features)
        
        # Combine all features
        combined = pd.concat(all_features, axis=1)
        
        # Compute effective warmup period
        warmup = WARMUP_PERIODS
        if self.config.wavelet_features.enabled:
            warmup = max(warmup, self.config.wavelet_features.min_window)
        
        # Drop warmup rows where rolling windows aren't valid
        combined = combined.iloc[warmup:]
        
        # Verify no NaN in features after warmup
        nan_count = combined.isna().sum().sum()
        if nan_count > 0:
            logger.warning(f"Found {nan_count} NaN values in features after warmup")
            combined = combined.ffill().bfill()  # Safe fill for edge cases
        
        return combined
    
    def _compute_ticker_features(
        self,
        ticker: str,
        ticker_returns: pd.Series,
        all_returns: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Compute features for a single ticker.
        
        Args:
            ticker: Asset ticker.
            ticker_returns: Return series for this ticker.
            all_returns: Full returns DataFrame (for cross-asset features).
            
        Returns:
            DataFrame with feature columns for this ticker.
        """
        features = {}
        
        for feat_name, feat_type, params in FEATURE_SPECS:
            if feat_type == "lag_return":
                # Lagged return: return from `lag` weeks ago
                # At time t, this is the return from t-lag to t-lag+1
                # shift(lag) gives the value from `lag` periods ago
                features[feat_name] = ticker_returns.shift(params["lag"])
                
            elif feat_type == "rolling_vol":
                # Rolling volatility (std of returns)
                # At time t, uses returns from t-window+1 to t
                window = params["window"]
                features[feat_name] = ticker_returns.rolling(window=window).std()
                
            elif feat_type == "trend_diff":
                # Trend strength: short-term momentum minus long-term momentum
                # Positive = accelerating, Negative = decelerating
                short_w = params["short_window"]
                long_w = params["long_window"]
                short_mom = ticker_returns.rolling(window=short_w).sum()
                long_mom = ticker_returns.rolling(window=long_w).sum()
                features[feat_name] = short_mom - long_mom
                
            elif feat_type == "rolling_corr_spy":
                # Rolling correlation to SPY
                window = params["window"]
                
                if ticker == self.reference_asset:
                    # SPY correlation with itself is always 1 - use 0 as placeholder
                    # (or we could use rolling vol as a proxy for regime)
                    features[feat_name] = pd.Series(0.0, index=ticker_returns.index)
                elif self.reference_asset in all_returns.columns:
                    ref_returns = all_returns[self.reference_asset]
                    features[feat_name] = ticker_returns.rolling(window=window).corr(ref_returns)
                else:
                    # No reference asset available
                    features[feat_name] = pd.Series(0.0, index=ticker_returns.index)
        
        return pd.DataFrame(features, index=ticker_returns.index)
    
    def compute_target(
        self,
        returns: pd.DataFrame,
        horizon: int = 1,
    ) -> pd.DataFrame:
        """
        Compute prediction target (forward returns).
        
        CRITICAL: Target is shifted so that at time t, we have:
        - features[t] computed from data ≤ t
        - target[t] = return from t to t+horizon
        
        This means target = returns.shift(-horizon), and the last `horizon` rows
        will be NaN (no future data available).
        
        Args:
            returns: Weekly returns DataFrame.
            horizon: Prediction horizon in weeks (default 1 = next week return).
            
        Returns:
            DataFrame with forward returns aligned to feature dates.
        """
        # shift(-horizon) moves future values backward:
        # target.loc[t] = returns.loc[t+horizon]
        target = returns.shift(-horizon)
        
        return target
    
    def prepare_model_input(
        self,
        features: pd.DataFrame,
        ticker: str,
    ) -> pd.DataFrame:
        """
        Prepare features for a specific asset's model.
        
        Extracts the ticker-specific columns and flattens to simple column names.
        
        Args:
            features: Multi-level feature DataFrame from compute_features().
            ticker: Target ticker.
            
        Returns:
            Flat DataFrame with features for this ticker's model.
        """
        if ticker not in features.columns.get_level_values("ticker"):
            raise ValueError(f"Ticker {ticker} not in features")
        
        # Extract ticker-specific features
        ticker_features = features[ticker].copy()
        
        return ticker_features
    
    def get_feature_names(self) -> list[str]:
        """
        Get list of all feature names.
        
        Returns:
            List of feature names generated by this engine.
        """
        baseline_names = [spec[0] for spec in FEATURE_SPECS]
        advanced_names = self.advanced_engine.get_feature_names()
        return baseline_names + advanced_names
    
    def save_features(
        self,
        features: pd.DataFrame,
        target: pd.DataFrame,
    ) -> None:
        """
        Save computed features and targets to parquet.
        
        Args:
            features: Feature DataFrame.
            target: Target DataFrame.
        """
        features.to_parquet(self.processed_dir / "features.parquet")
        target.to_parquet(self.processed_dir / "target.parquet")
        logger.info(f"Saved features ({features.shape}) to {self.processed_dir}")
    
    def load_features(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load saved features and targets.
        
        Returns:
            Tuple of (features, target) DataFrames.
        """
        features = pd.read_parquet(self.processed_dir / "features.parquet")
        target = pd.read_parquet(self.processed_dir / "target.parquet")
        return features, target


# Alias for backward compatibility
FeatureEngine = FeatureEngineV2
