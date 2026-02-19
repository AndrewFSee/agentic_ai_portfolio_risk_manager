"""
Feature engineering module.

Creates features for predictive models from price and return data.
All features respect time alignment to prevent lookahead bias.

Feature Categories:
1. Baseline: Lagged returns, rolling volatility, momentum, drawdown, cross-asset
2. Kalman: Kalman filter-derived features (level, velocity, acceleration)
3. Wavelet: Wavelet denoising features (experimental, off by default)
4. Additional: SPY correlation, term spread proxy

Feature sets are configured via features.set in config:
- baseline: Only baseline features
- kalman_plus: Baseline + Kalman features
- wavelets_plus: Baseline + Wavelet features
- all: All features
"""

from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from src.config import FeatureConfig, UniverseConfig, KalmanConfig


class FeatureEngine:
    """
    Generates features for predictive models.
    
    Feature categories:
    - Lagged returns
    - Rolling volatility
    - Rolling momentum
    - Drawdown metrics
    - Cross-asset spreads
    - Advanced features (Kalman, Wavelet, etc.)
    
    All features are computed using only data available at time t
    to prevent lookahead bias.
    
    Attributes:
        tickers: List of ETF tickers.
        config: Feature configuration.
        processed_dir: Directory with processed parquet files.
        kalman_config: Kalman configuration (for advanced features).
        advanced_engine: Advanced feature engine (lazy loaded).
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
            feature_config: Feature configuration.
            processed_dir: Path to processed data directory.
            kalman_config: Optional Kalman config for advanced features.
        """
        self.tickers = universe_config.tickers
        self.config = feature_config
        self.processed_dir = Path(processed_dir)
        self.kalman_config = kalman_config or KalmanConfig()
        self._advanced_engine = None  # Lazy load
    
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
        
        Args:
            returns: Weekly returns DataFrame (date index, ticker columns).
            prices: Weekly prices DataFrame (optional, for drawdown features).
            as_of: Cutoff date for feature computation (optional).
            
        Returns:
            DataFrame with multi-level columns (ticker, feature_name).
            Each row is a date, each column is an asset-feature combination.
        """
        if as_of is not None:
            returns = returns.loc[:as_of]
            if prices is not None:
                prices = prices.loc[:as_of]
        
        all_features = []
        
        for ticker in self.tickers:
            if ticker not in returns.columns:
                logger.warning(f"Ticker {ticker} not in returns data")
                continue
            
            ticker_returns = returns[ticker]
            ticker_prices = prices[ticker] if prices is not None else None
            
            # Compute features for this ticker
            features = self._compute_ticker_features(
                ticker=ticker,
                returns=ticker_returns,
                prices=ticker_prices,
            )
            
            # Add ticker prefix to column names
            features.columns = pd.MultiIndex.from_product(
                [[ticker], features.columns],
                names=["ticker", "feature"]
            )
            
            all_features.append(features)
            
            # Compute advanced features for this ticker
            if prices is not None and ticker_prices is not None:
                advanced_features = self.advanced_engine.compute_ticker_features(
                    ticker=ticker,
                    prices=ticker_prices,
                    returns=returns,
                )
                if not advanced_features.empty:
                    # Add ticker prefix
                    advanced_features.columns = pd.MultiIndex.from_product(
                        [[ticker], advanced_features.columns],
                        names=["ticker", "feature"]
                    )
                    all_features.append(advanced_features)
        
        # Compute cross-asset features
        if self.config.cross_asset.enabled:
            cross_features = self._compute_cross_asset_features(returns)
            all_features.append(cross_features)
        
        # Compute macro features (VIX proxy, yield curve slope)
        if self.config.macro.enabled:
            macro_features = self._compute_macro_features(returns)
            if not macro_features.empty:
                all_features.append(macro_features)
        
        # Combine all features
        combined = pd.concat(all_features, axis=1)
        
        # Drop rows with NaN (from rolling windows)
        # Use the maximum lag/window as the warmup period
        max_warmup = max(
            max(self.config.return_lags),
            max(self.config.volatility_windows),
            max(self.config.momentum_windows),
        )
        
        # Account for wavelet min_window if wavelets enabled
        if self.config.wavelet_features.enabled:
            max_warmup = max(max_warmup, self.config.wavelet_features.min_window)
        
        combined = combined.iloc[max_warmup:]
        
        return combined
    
    def _compute_ticker_features(
        self,
        ticker: str,
        returns: pd.Series,
        prices: pd.Series | None,
    ) -> pd.DataFrame:
        """
        Compute features for a single ticker.
        
        Args:
            ticker: Ticker symbol.
            returns: Weekly returns series.
            prices: Weekly prices series (optional).
            
        Returns:
            DataFrame with feature columns for this ticker.
        """
        features = {}
        
        # Lagged returns
        for lag in self.config.return_lags:
            features[f"ret_lag_{lag}"] = returns.shift(lag)
        
        # Rolling volatility
        for window in self.config.volatility_windows:
            features[f"vol_{window}w"] = returns.rolling(window).std()
        
        # Rolling momentum (cumulative return)
        for window in self.config.momentum_windows:
            features[f"mom_{window}w"] = returns.rolling(window).sum()
        
        # Drawdown features
        if self.config.drawdown.enabled and prices is not None:
            drawdown_features = self._compute_drawdown_features(prices)
            features.update(drawdown_features)
        
        return pd.DataFrame(features, index=returns.index)
    
    def _compute_drawdown_features(self, prices: pd.Series) -> dict[str, pd.Series]:
        """
        Compute drawdown features from prices.
        
        Args:
            prices: Price series.
            
        Returns:
            Dictionary of drawdown feature series.
        """
        features = {}
        
        for window in self.config.drawdown.windows:
            # Rolling max (peak)
            rolling_max = prices.rolling(window).max()
            
            # Current drawdown from rolling peak
            drawdown = (prices - rolling_max) / rolling_max
            features[f"dd_{window}w"] = drawdown
            
            # Max drawdown over window
            min_in_window = prices.rolling(window).min()
            max_dd = (min_in_window - rolling_max) / rolling_max
            features[f"max_dd_{window}w"] = max_dd
        
        return features
    
    def _compute_cross_asset_features(self, returns: pd.DataFrame) -> pd.DataFrame:
        """
        Compute cross-asset features (spreads, relative performance).
        
        Args:
            returns: Weekly returns DataFrame.
            
        Returns:
            DataFrame with cross-asset features.
        """
        features = {}
        
        for pair in self.config.cross_asset.pairs:
            if len(pair) != 2:
                continue
            
            asset1, asset2 = pair
            
            if asset1 not in returns.columns or asset2 not in returns.columns:
                continue
            
            # Return spread (relative performance)
            spread_name = f"spread_{asset1}_{asset2}"
            features[spread_name] = returns[asset1] - returns[asset2]
            
            # Rolling correlation
            for window in [12, 26]:
                corr_name = f"corr_{asset1}_{asset2}_{window}w"
                features[corr_name] = returns[asset1].rolling(window).corr(returns[asset2])
        
        if not features:
            return pd.DataFrame(index=returns.index)
        
        df = pd.DataFrame(features, index=returns.index)
        
        # Add "cross" as ticker level for consistency
        df.columns = pd.MultiIndex.from_product(
            [["cross"], df.columns],
            names=["ticker", "feature"]
        )
        
        return df
    
    def _compute_macro_features(self, returns: pd.DataFrame) -> pd.DataFrame:
        """
        Compute macro features from existing price/return data.
        
        Features:
        - VIX proxy: ratio of short-window realized vol to long-window realized
          vol for SPY. Values > 1 indicate elevated volatility (risk-off signal).
        - Yield curve slope proxy: rolling cumulative TLT-IEF return spread.
          Positive = steepening (long bonds outperforming), negative = flattening.
        
        All features are strictly causal (use data up to t only).
        
        Args:
            returns: Weekly returns DataFrame with ticker columns.
            
        Returns:
            DataFrame with macro features under the "macro" ticker level.
        """
        features: dict[str, pd.Series] = {}
        macro_cfg = self.config.macro
        
        # VIX proxy: realized vol ratio for SPY
        if macro_cfg.vix_proxy_enabled and "SPY" in returns.columns:
            spy_ret = returns["SPY"]
            short_w = macro_cfg.vix_short_window
            long_w = macro_cfg.vix_long_window
            
            short_vol = spy_ret.rolling(short_w).std()
            long_vol = spy_ret.rolling(long_w).std()
            
            # Ratio (> 1 means elevated short-term vol)
            vix_ratio = short_vol / long_vol.clip(lower=1e-8)
            features["vix_proxy_ratio"] = vix_ratio
            
            # Also provide log ratio for symmetry
            features["vix_proxy_log"] = np.log(vix_ratio.clip(lower=0.01))
        
        # Yield curve slope proxy: TLT - IEF rolling momentum spread
        if macro_cfg.yield_curve_slope_enabled:
            tlt_col = "TLT" if "TLT" in returns.columns else None
            ief_col = "IEF" if "IEF" in returns.columns else None
            
            if tlt_col and ief_col:
                window = macro_cfg.yield_curve_window
                tlt_mom = returns[tlt_col].rolling(window).sum()
                ief_mom = returns[ief_col].rolling(window).sum()
                features["yield_curve_slope"] = tlt_mom - ief_mom
                
                # Short-term slope (4w)
                tlt_mom_short = returns[tlt_col].rolling(4).sum()
                ief_mom_short = returns[ief_col].rolling(4).sum()
                features["yield_curve_slope_4w"] = tlt_mom_short - ief_mom_short
        
        if not features:
            return pd.DataFrame(index=returns.index)
        
        df = pd.DataFrame(features, index=returns.index)
        
        # Add "macro" as ticker level for consistency with cross-asset features
        df.columns = pd.MultiIndex.from_product(
            [["macro"], df.columns],
            names=["ticker", "feature"],
        )
        
        return df
    
    def compute_target(
        self,
        returns: pd.DataFrame,
        horizon: int = 1,
    ) -> pd.DataFrame:
        """
        Compute prediction target (forward returns).
        
        Args:
            returns: Weekly returns DataFrame.
            horizon: Prediction horizon in weeks (default 1 = next week).
            
        Returns:
            DataFrame with forward returns (shifted back so features align).
        """
        # Shift returns back by horizon to get forward returns
        # At time t, target is the return from t to t+horizon
        target = returns.shift(-horizon)
        
        # The last `horizon` rows will be NaN (no future data)
        return target
    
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
        logger.info(f"Saved features to {self.processed_dir}")
    
    def load_features(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load saved features and targets.
        
        Returns:
            Tuple of (features, target) DataFrames.
        """
        features = pd.read_parquet(self.processed_dir / "features.parquet")
        target = pd.read_parquet(self.processed_dir / "target.parquet")
        return features, target
    
    def get_feature_names(self) -> list[str]:
        """
        Get list of all feature names that will be generated.
        
        Returns:
            List of feature name patterns.
        """
        names = []
        
        # Per-asset features
        for lag in self.config.return_lags:
            names.append(f"ret_lag_{lag}")
        
        for window in self.config.volatility_windows:
            names.append(f"vol_{window}w")
        
        for window in self.config.momentum_windows:
            names.append(f"mom_{window}w")
        
        if self.config.drawdown.enabled:
            for window in self.config.drawdown.windows:
                names.append(f"dd_{window}w")
                names.append(f"max_dd_{window}w")
        
        return names
    
    def prepare_model_input(
        self,
        features: pd.DataFrame,
        ticker: str,
    ) -> pd.DataFrame:
        """
        Prepare features for a specific asset's model.
        
        Extracts asset-specific features plus cross-asset features.
        
        Args:
            features: Multi-level feature DataFrame.
            ticker: Target ticker.
            
        Returns:
            Flat DataFrame with features for this ticker's model.
        """
        # Get ticker-specific features
        if ticker in features.columns.get_level_values("ticker"):
            ticker_features = features[ticker]
        else:
            raise ValueError(f"Ticker {ticker} not in features")
        
        # Get cross-asset features
        if "cross" in features.columns.get_level_values("ticker"):
            cross_features = features["cross"]
            # Rename columns to avoid conflicts
            cross_features.columns = [f"cross_{c}" for c in cross_features.columns]
            result = pd.concat([ticker_features, cross_features], axis=1)
        else:
            result = ticker_features
        
        # Get macro features (VIX proxy, yield curve slope)
        if "macro" in features.columns.get_level_values("ticker"):
            macro_features = features["macro"]
            macro_features.columns = [f"macro_{c}" for c in macro_features.columns]
            result = pd.concat([result, macro_features], axis=1)
        
        return result
