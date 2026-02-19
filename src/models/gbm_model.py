"""
Gradient Boosting Model (XGBoost) for return prediction.

Uses XGBoost with ensemble-based uncertainty estimation.
Wrapped in sklearn-compatible API.
"""

from typing import Any

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.base import BaseEstimator, RegressorMixin

from src.config import GBMConfig
from src.models.base import ModelProvider, ModelOutput


class XGBoostWrapper(BaseEstimator, RegressorMixin):
    """
    sklearn-compatible wrapper for XGBoost.
    
    Provides a clean interface with proper hyperparameter handling.
    """
    
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 4,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        min_child_weight: int = 5,
        reg_alpha: float = 0.1,
        reg_lambda: float = 1.0,
        random_state: int = 42,
        monotonic_constraints: dict[str, int] | None = None,
    ) -> None:
        """Initialize XGBoost wrapper with hyperparameters."""
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.min_child_weight = min_child_weight
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.random_state = random_state
        self.monotonic_constraints = monotonic_constraints or {}
        
        self._model = None
        self._feature_names: list[str] = []
    
    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "XGBoostWrapper":
        """
        Fit XGBoost model.
        
        Args:
            X: Features.
            y: Target.
            sample_weight: Optional sample weights.
            
        Returns:
            Self.
        """
        import xgboost as xgb
        
        # Store feature names
        if isinstance(X, pd.DataFrame):
            self._feature_names = list(X.columns)
            X = X.values
        
        if isinstance(y, pd.Series):
            y = y.values
        
        # Build monotonic constraints tuple if specified
        mc_tuple = None
        if self.monotonic_constraints and self._feature_names:
            mc_tuple = tuple(
                self.monotonic_constraints.get(f, 0)
                for f in self._feature_names
            )
        
        # Create and fit model
        self._model = xgb.XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            min_child_weight=self.min_child_weight,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            random_state=self.random_state,
            monotone_constraints=mc_tuple,
            n_jobs=-1,
            verbosity=0,
        )
        
        self._model.fit(X, y, sample_weight=sample_weight)
        
        return self
    
    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Generate predictions."""
        if self._model is None:
            raise ValueError("Model not fitted")
        
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        return self._model.predict(X)
    
    @property
    def feature_importances_(self) -> np.ndarray:
        """Get feature importances."""
        if self._model is None:
            raise ValueError("Model not fitted")
        return self._model.feature_importances_
    
    def get_feature_importance_dict(self) -> dict[str, float]:
        """Get feature importances as a dictionary."""
        if not self._feature_names:
            return {}
        
        importances = self.feature_importances_
        return dict(zip(self._feature_names, importances))


class GBMModel(ModelProvider):
    """
    Gradient Boosting Model for return prediction.
    
    Uses XGBoost with ensemble-based uncertainty estimation.
    
    Uncertainty Estimation Methods:
    - ensemble: Train multiple models with different seeds, use std of predictions
    - quantile: Train quantile regressors (TODO: requires research)
    - bootstrap: Bootstrap residuals (TODO: requires research)
    
    Attributes:
        config: GBM configuration.
        models: List of fitted models (for ensemble).
    """
    
    def __init__(self, config: GBMConfig) -> None:
        """
        Initialize GBM model.
        
        Args:
            config: GBM configuration.
        """
        self.config = config
        self._models: list[XGBoostWrapper] = []
        self._fitted = False
        self._feature_names: list[str] = []
        self._residual_std: float = 0.02  # Fallback
    
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sample_weight: np.ndarray | None = None,
    ) -> "GBMModel":
        """
        Train the GBM model(s).
        
        For ensemble uncertainty, trains multiple models with different seeds.
        Optionally applies exponential decay sample weighting so recent
        observations receive higher importance.
        
        Args:
            X: Feature DataFrame.
            y: Target Series.
            sample_weight: Optional sample weights.
            
        Returns:
            Self.
        """
        logger.info(f"Fitting GBM model with {len(X)} samples, {X.shape[1]} features")
        
        self._feature_names = list(X.columns)
        self._models = []
        
        # Compute exponential decay sample weights if configured
        decay_rate = getattr(self.config, "sample_weight_decay", 0.0)
        if decay_rate > 0 and len(X) > 1:
            n_samples = len(X)
            # Age 0 for most recent, n-1 for oldest
            ages = np.arange(n_samples - 1, -1, -1, dtype=float)
            decay_weights = np.exp(-decay_rate * ages)
            # Normalize so mean weight ≈ 1 (doesn't change relative ordering)
            decay_weights = decay_weights / decay_weights.mean()
            if sample_weight is not None:
                sample_weight = sample_weight * decay_weights
            else:
                sample_weight = decay_weights
            logger.info(
                f"Applied exponential sample weighting: decay={decay_rate}, "
                f"oldest_weight={decay_weights[0]:.3f}, newest_weight={decay_weights[-1]:.3f}"
            )
        
        if self.config.uncertainty_method.value == "ensemble":
            # Train multiple models with different seeds
            n_models = self.config.uncertainty_n_estimators
            
            for i in range(n_models):
                model = XGBoostWrapper(
                    n_estimators=self.config.n_estimators,
                    max_depth=self.config.max_depth,
                    learning_rate=self.config.learning_rate,
                    subsample=self.config.subsample,
                    colsample_bytree=self.config.colsample_bytree,
                    min_child_weight=self.config.min_child_weight,
                    reg_alpha=self.config.reg_alpha,
                    reg_lambda=self.config.reg_lambda,
                    random_state=self.config.random_state + i,
                    monotonic_constraints=self.config.monotonic_constraints,
                )
                model.fit(X, y, sample_weight=sample_weight)
                self._models.append(model)
            
            logger.info(f"Trained {n_models} ensemble members")
        else:
            # Single model
            model = XGBoostWrapper(
                n_estimators=self.config.n_estimators,
                max_depth=self.config.max_depth,
                learning_rate=self.config.learning_rate,
                subsample=self.config.subsample,
                colsample_bytree=self.config.colsample_bytree,
                min_child_weight=self.config.min_child_weight,
                reg_alpha=self.config.reg_alpha,
                reg_lambda=self.config.reg_lambda,
                random_state=self.config.random_state,
                monotonic_constraints=self.config.monotonic_constraints,
            )
            model.fit(X, y, sample_weight=sample_weight)
            self._models.append(model)
        
        # Mark as fitted before computing residuals (needed for predict)
        self._fitted = True
        
        # Compute residual standard deviation for uncertainty calibration
        preds, _ = self.predict(X)
        residuals = y.values - preds
        self._residual_std = np.std(residuals)
        
        return self
    
    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """
        Generate predictions with uncertainty.
        
        Args:
            X: Feature DataFrame.
            
        Returns:
            Tuple of (mu, sigma):
            - mu: Mean predictions across ensemble
            - sigma: Std of predictions across ensemble (model uncertainty)
        """
        if not self._fitted:
            raise ValueError("Model not fitted")
        
        if self.config.uncertainty_method.value == "ensemble" and len(self._models) > 1:
            # Get predictions from all ensemble members
            all_preds = np.array([m.predict(X) for m in self._models])
            
            # Mean and std across ensemble
            mu = np.mean(all_preds, axis=0)
            sigma = np.std(all_preds, axis=0)
            
            # Add residual uncertainty (irreducible noise estimate)
            # Total uncertainty = sqrt(model_uncertainty^2 + noise^2)
            sigma = np.sqrt(sigma**2 + self._residual_std**2)
        else:
            # Single model - use residual std as uncertainty
            mu = self._models[0].predict(X)
            sigma = np.full_like(mu, self._residual_std)
        
        return mu, sigma
    
    def predict_single(self, X: pd.DataFrame) -> ModelOutput:
        """
        Predict for single observation.
        
        Args:
            X: Single row DataFrame.
            
        Returns:
            ModelOutput with prediction and diagnostics.
        """
        if len(X) != 1:
            X = X.iloc[[-1]]  # Take last row
        
        mu, sigma = self.predict(X)
        
        return ModelOutput(
            mu=float(mu[0]),
            sigma=float(sigma[0]),
            diagnostics=self.get_diagnostics(),
        )
    
    def get_diagnostics(self) -> dict[str, Any]:
        """
        Get model diagnostics.
        
        Returns:
            Dictionary with feature importances and training stats.
        """
        if not self._fitted:
            return {}
        
        # Average feature importance across ensemble
        if len(self._models) > 1:
            all_importances = [m.feature_importances_ for m in self._models]
            avg_importance = np.mean(all_importances, axis=0)
        else:
            avg_importance = self._models[0].feature_importances_
        
        importance_dict = dict(zip(self._feature_names, avg_importance))
        
        # Sort by importance
        importance_dict = dict(
            sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
        )
        
        return {
            "model_type": "gbm_xgboost",
            "n_ensemble": len(self._models),
            "n_features": len(self._feature_names),
            "feature_importance": importance_dict,
            "residual_std": self._residual_std,
            "uncertainty_method": self.config.uncertainty_method.value,
        }
    
    @property
    def is_fitted(self) -> bool:
        return self._fitted
    
    @property
    def name(self) -> str:
        return "gbm"
