"""
Signal Engine for orchestrating model predictions.

The Signal Engine is the central component that:
1. Manages multiple model providers
2. Generates predictions for all assets
3. Combines predictions if multiple models are active
4. Produces standardized SignalOutput for the optimizer

This is NOT a separate "agent" per model - it's a single orchestrator
that delegates to model providers and collects results.

DESIGN NOTES:
- Uses registry-based model creation for flexibility
- Supports both feature-based (GBM) and price-based (Kalman) models
- Applies uncertainty-based shrinkage: mu_adj = mu / (1 + k * sigma)
- Enforces signal sanity checks (finite, bounded, non-zero variance)
- Uses ForecastAggregator for multi-model ensemble combination

ENSEMBLE METHODS:
- equal_weight: Simple average of model predictions
- inverse_variance / precision_weighted: Weight by inverse variance
  Combined mu = sum(w_i * mu_i), sigma = sqrt(1 / sum(1/sigma_i^2))
- pick_best_by_validation: Select model with best rolling validation metric

See docs/ensemble.md for mathematical details and rationale.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from src.config import Settings, SignalConfig, ModelConfig, CombinationMethod
from src.models.base import ModelProvider, ModelOutput
from src.models import create_model, get_model_input_type, validate_model_selection
from src.data import FeatureEngine
from src.signals.forecast_aggregator import (
    ForecastAggregator,
    AggregationMethod,
    AggregatedForecast,
    map_combination_to_aggregation,
)


@dataclass
class SignalOutput:
    """
    Standardized signal output from the Signal Engine.
    
    This is the interface between model predictions and the optimizer.
    
    Attributes:
        mu: Expected return estimate per asset.
        sigma_model: Predictive uncertainty per asset (model uncertainty).
        meta: Model diagnostics and metadata.
        timestamp: When the signal was generated.
    """
    mu: dict[str, float]
    sigma_model: dict[str, float]
    meta: dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)
    
    def to_arrays(self, tickers: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """
        Convert to numpy arrays in specified ticker order.
        
        Args:
            tickers: Ordered list of tickers.
            
        Returns:
            Tuple of (mu_array, sigma_array).
        """
        mu = np.array([self.mu.get(t, 0.0) for t in tickers])
        sigma = np.array([self.sigma_model.get(t, 0.02) for t in tickers])
        return mu, sigma
    
    def get_adjusted_mu(
        self,
        tickers: list[str],
        shrinkage_k: float = 1.0,
    ) -> np.ndarray:
        """
        Get uncertainty-adjusted expected returns.
        
        Applies shrinkage: mu_adj = mu / (1 + k * sigma_model)
        
        Args:
            tickers: Ordered list of tickers.
            shrinkage_k: Shrinkage coefficient.
            
        Returns:
            Adjusted mu array.
        """
        mu, sigma = self.to_arrays(tickers)
        return mu / (1 + shrinkage_k * sigma)


class SignalEngine:
    """
    Orchestrates model predictions across assets.
    
    The Signal Engine:
    1. Maintains model providers for each enabled model type
    2. Trains models on historical data (per asset)
    3. Generates predictions for each asset at rebalance time
    4. Combines predictions if multiple models are active
    5. Returns standardized SignalOutput
    
    Design:
    - One model provider instance per (model_type, asset) pair
    - Models are retrained periodically (configurable)
    - Signal combination is configurable (equal weight, inverse variance, etc.)
    
    Attributes:
        settings: Full configuration.
        tickers: List of assets.
        models: Dictionary of {(model_type, asset): ModelProvider}.
        feature_engine: For preparing model inputs.
    """
    
    def __init__(
        self,
        settings: Settings,
        feature_engine: FeatureEngine,
    ) -> None:
        """
        Initialize the Signal Engine.
        
        Args:
            settings: Full configuration.
            feature_engine: For feature preparation.
        """
        self.settings = settings
        self.tickers = settings.universe.tickers
        self.signal_config = settings.signals
        self.model_config = settings.models
        self.feature_engine = feature_engine
        
        # Initialize model providers
        self._models: dict[tuple[str, str], ModelProvider] = {}
        self._is_fitted = False
        
        # Initialize ForecastAggregator if enabled
        self._aggregator: ForecastAggregator | None = None
        if self.signal_config.use_forecast_aggregator:
            # Use canonical mapping helper
            agg_method = map_combination_to_aggregation(
                self.signal_config.combination_method
            )
            self._aggregator = ForecastAggregator(
                method=agg_method,
                sigma_floor=self.signal_config.sigma_floor,
            )
    
    def _create_model(self, model_type: str) -> ModelProvider:
        """
        Create a model provider instance using the registry.
        
        Args:
            model_type: Type of model ('gbm', 'kalman').
            
        Returns:
            ModelProvider instance.
        """
        return create_model(model_type, self.model_config)
    
    def fit(
        self,
        features: pd.DataFrame,
        target: pd.DataFrame,
        returns: pd.DataFrame,
        prices: pd.DataFrame | None = None,
    ) -> "SignalEngine":
        """
        Train all enabled models on historical data.
        
        Args:
            features: Multi-level feature DataFrame.
            target: Forward returns DataFrame.
            returns: Historical returns (for GBM target alignment).
            prices: Historical prices (for Kalman - will compute log(prices)).
            
        Returns:
            Self.
        """
        logger.info(f"Fitting Signal Engine with {len(features)} observations")
        
        enabled_models = self.model_config.enabled_models
        
        # Validate model selection
        validate_model_selection(enabled_models)
        logger.info(f"Enabled models: {enabled_models}")
        
        # Compute log-prices if needed (for Kalman)
        log_prices: pd.DataFrame | None = None
        if "kalman" in enabled_models:
            if prices is None:
                logger.warning(
                    "Kalman model enabled but prices not provided. "
                    "Will attempt to reconstruct from returns."
                )
                # Reconstruct cumulative log-returns as proxy for log-prices
                # This is approximate but allows Kalman to run
                log_prices = returns.cumsum()
            else:
                log_prices = np.log(prices)
        
        for model_type in enabled_models:
            logger.info(f"Training {model_type} models for all assets")
            
            input_type = get_model_input_type(model_type)
            
            for ticker in self.tickers:
                key = (model_type, ticker)
                
                # Create model instance
                model = self._create_model(model_type)
                
                # Prepare data based on model input type
                if input_type == "features":
                    # Feature-based models (GBM)
                    X = self.feature_engine.prepare_model_input(features, ticker)
                    y = target[ticker]
                    
                    # Align and drop NaN
                    valid_idx = X.dropna().index.intersection(y.dropna().index)
                    X = X.loc[valid_idx]
                    y = y.loc[valid_idx]
                    
                    if len(X) < 50:
                        logger.warning(
                            f"Insufficient data for {ticker} {model_type}: "
                            f"{len(X)} samples"
                        )
                        continue
                    
                    model.fit(X, y)
                    
                elif input_type == "log_prices":
                    # Log-price based models (Kalman)
                    if log_prices is None or ticker not in log_prices.columns:
                        logger.warning(
                            f"No log-prices for {ticker}, skipping Kalman"
                        )
                        continue
                    
                    y = log_prices[ticker].dropna()
                    y.name = ticker
                    
                    if len(y) < 10:
                        logger.warning(
                            f"Insufficient data for {ticker} {model_type}: "
                            f"{len(y)} samples"
                        )
                        continue
                    
                    # Dummy X for API compatibility
                    X = pd.DataFrame(index=y.index)
                    
                    model.fit(X, y)
                
                self._models[key] = model
                logger.debug(f"Fitted {model_type} for {ticker}")
        
        self._is_fitted = True
        logger.info(f"Signal Engine fitted with {len(self._models)} model instances")
        
        return self
    
    def generate_signals(
        self,
        features: pd.DataFrame,
        as_of: pd.Timestamp | None = None,
    ) -> SignalOutput:
        """
        Generate signals for all assets.
        
        Args:
            features: Current feature values (last row used).
            as_of: Optional timestamp for the signal.
            
        Returns:
            SignalOutput with predictions for all assets.
        """
        if not self._is_fitted:
            raise ValueError("Signal Engine not fitted")
        
        mu_by_asset: dict[str, list[float]] = {t: [] for t in self.tickers}
        sigma_by_asset: dict[str, list[float]] = {t: [] for t in self.tickers}
        meta: dict[str, Any] = {"models": {}}
        
        enabled_models = self.model_config.enabled_models
        
        for model_type in enabled_models:
            model_meta: dict[str, Any] = {}
            input_type = get_model_input_type(model_type)
            
            for ticker in self.tickers:
                key = (model_type, ticker)
                
                if key not in self._models:
                    logger.warning(f"No model for {key}, using zeros")
                    mu_by_asset[ticker].append(0.0)
                    sigma_by_asset[ticker].append(0.02)
                    continue
                
                model = self._models[key]
                
                # Prepare input based on model type
                if input_type == "features":
                    # Feature-based models (GBM)
                    X = self.feature_engine.prepare_model_input(features, ticker)
                    if len(X) > 0:
                        X = X.iloc[[-1]]  # Last row
                    
                    if X.isna().any().any():
                        logger.warning(f"NaN in features for {ticker}, using zeros")
                        mu_by_asset[ticker].append(0.0)
                        sigma_by_asset[ticker].append(0.02)
                        continue
                    
                    output = model.predict_single(X)
                    
                elif input_type == "log_prices":
                    # Log-price models (Kalman) - already fitted, just get prediction
                    output = model.predict_single(pd.DataFrame())
                
                mu_by_asset[ticker].append(output.mu)
                sigma_by_asset[ticker].append(output.sigma)
                model_meta[ticker] = output.diagnostics
            
            meta["models"][model_type] = model_meta
        
        # Combine predictions from multiple models
        final_mu, final_sigma = self._combine_predictions(
            mu_by_asset, sigma_by_asset
        )
        
        # Clip extreme predictions
        clip_std = self.signal_config.mu_clip_std
        mu_mean = np.mean(list(final_mu.values()))
        mu_std = np.std(list(final_mu.values())) if len(final_mu) > 1 else 0.02
        
        for ticker in final_mu:
            final_mu[ticker] = np.clip(
                final_mu[ticker],
                mu_mean - clip_std * mu_std,
                mu_mean + clip_std * mu_std,
            )
        
        return SignalOutput(
            mu=final_mu,
            sigma_model=final_sigma,
            meta=meta,
            timestamp=datetime.now() if as_of is None else as_of.to_pydatetime(),
        )
    
    def _combine_predictions(
        self,
        mu_by_asset: dict[str, list[float]],
        sigma_by_asset: dict[str, list[float]],
        model_names: list[str] | None = None,
    ) -> tuple[dict[str, float], dict[str, float]]:
        """
        Combine predictions from multiple models.
        
        Uses ForecastAggregator if enabled for precision-weighted or
        pick-best-by-validation combination. Falls back to legacy
        implementation otherwise.
        
        Args:
            mu_by_asset: {ticker: [mu from each model]}.
            sigma_by_asset: {ticker: [sigma from each model]}.
            model_names: Optional list of model names for pick_best tracking.
            
        Returns:
            Tuple of (combined_mu, combined_sigma) dictionaries.
        """
        final_mu: dict[str, float] = {}
        final_sigma: dict[str, float] = {}
        
        for ticker in self.tickers:
            mus = np.array(mu_by_asset[ticker])
            sigmas = np.array(sigma_by_asset[ticker])
            
            if len(mus) == 0:
                final_mu[ticker] = 0.0
                final_sigma[ticker] = 0.02
                continue
            
            # Use ForecastAggregator if available
            if self._aggregator is not None:
                # Build model_outputs dict for this asset
                names = model_names or [f"model_{i}" for i in range(len(mus))]
                model_outputs: dict[str, ModelOutput] = {
                    name: ModelOutput(mu=float(mu), sigma=float(sig))
                    for name, mu, sig in zip(names, mus, sigmas)
                }
                
                # Use aggregate_for_asset when ADAPTIVE to pass asset context
                from src.signals.forecast_aggregator import AggregationMethod
                if self._aggregator.method == AggregationMethod.ADAPTIVE:
                    agg_result = self._aggregator.aggregate_for_asset(model_outputs, asset=ticker)
                else:
                    agg_result = self._aggregator.aggregate(model_outputs)
                final_mu[ticker] = agg_result.mu
                final_sigma[ticker] = agg_result.sigma
            else:
                # Legacy implementation
                method = self.signal_config.combination_method.value
                
                if method == "equal_weight":
                    final_mu[ticker] = float(np.mean(mus))
                    # Combined uncertainty: sqrt(mean of variances + variance of means)
                    final_sigma[ticker] = float(
                        np.sqrt(np.mean(sigmas**2) + np.var(mus))
                    )
                
                elif method == "inverse_variance":
                    # Weight by inverse variance
                    weights = 1 / (sigmas**2 + 1e-10)
                    weights = weights / weights.sum()
                    
                    final_mu[ticker] = float(np.sum(weights * mus))
                    # Combined variance is inverse of sum of precisions
                    combined_var = 1 / np.sum(1 / (sigmas**2 + 1e-10))
                    final_sigma[ticker] = float(np.sqrt(combined_var))
                
                elif method == "stacking":
                    # TODO: Implement stacking (meta-learner)
                    logger.warning("Stacking not implemented, using equal_weight")
                    final_mu[ticker] = float(np.mean(mus))
                    final_sigma[ticker] = float(np.mean(sigmas))
                
                else:
                    final_mu[ticker] = float(np.mean(mus))
                    final_sigma[ticker] = float(np.mean(sigmas))
        
        return final_mu, final_sigma
    
    def update_with_returns(
        self,
        returns: pd.Series,
    ) -> None:
        """
        Update Kalman models with new return observations.
        
        Args:
            returns: New return observations per asset.
        """
        for ticker in self.tickers:
            key = ("kalman", ticker)
            
            if key in self._models:
                model = self._models[key]
                if hasattr(model, "update_with_observation"):
                    model.update_with_observation(ticker, returns[ticker])
    
    def get_model(
        self,
        model_type: str,
        ticker: str,
    ) -> ModelProvider | None:
        """
        Get a specific model instance.
        
        Args:
            model_type: Model type.
            ticker: Asset ticker.
            
        Returns:
            ModelProvider or None if not found.
        """
        return self._models.get((model_type, ticker))
    
    @property
    def is_fitted(self) -> bool:
        """Check if the engine is fitted."""
        return self._is_fitted
