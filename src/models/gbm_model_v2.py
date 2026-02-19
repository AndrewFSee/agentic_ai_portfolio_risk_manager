"""
Hardened Gradient Boosting Model (XGBoost) for Return Prediction.

DESIGN PRINCIPLES:
1. PRODUCTION-READY: No TODOs, fully implemented uncertainty estimation.
2. DETERMINISTIC: Fixed random seeds for reproducibility.
3. WALK-FORWARD: Designed for expanding window training with validation.
4. UNCERTAINTY: Ensemble over multiple seeds for predictive uncertainty.
5. EARLY STOPPING: Prevents overfitting via validation-based early stopping.

MODEL ARCHITECTURE:
- Base: XGBoost with regularization (L1/L2, max_depth, min_child_weight)
- Uncertainty: Train N models with different seeds, use std of predictions
- Total uncertainty = sqrt(model_uncertainty² + residual_noise²)

OUTPUTS:
- mu: Expected next-week return (mean across ensemble)
- sigma: Predictive uncertainty (ensemble std + residual std)
- diagnostics: Feature importance, residual std, validation metrics
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    logger.warning("XGBoost not installed. GBM model will not be available.")

from src.config import GBMConfig
from src.models.base import ModelProvider, ModelOutput


@dataclass
class GBMDiagnostics:
    """Diagnostics from GBM model training."""
    
    n_ensemble: int
    n_features: int
    n_train_samples: int
    feature_importance: dict[str, float]
    residual_std: float
    val_rmse: float | None = None
    val_corr: float | None = None
    early_stop_rounds: list[int] | None = None


class GBMModelV2(ModelProvider):
    """
    Production-ready Gradient Boosting Model for return prediction.
    
    Uses XGBoost with ensemble-based uncertainty estimation.
    Designed for walk-forward backtesting with proper train/val splits.
    
    UNCERTAINTY ESTIMATION:
    - Train N models with different random seeds
    - Prediction = mean of ensemble predictions
    - Model uncertainty = std of ensemble predictions
    - Total uncertainty = sqrt(model_var + noise_var)
    
    Attributes:
        config: GBM configuration.
        _models: List of fitted XGBoost models.
        _feature_names: Feature column names.
        _residual_std: Estimated irreducible noise.
        _diagnostics: Training diagnostics.
    """
    
    def __init__(self, config: GBMConfig) -> None:
        """
        Initialize GBM model.
        
        Args:
            config: GBM configuration with hyperparameters.
        """
        if not HAS_XGBOOST:
            raise ImportError("XGBoost is required for GBMModel")
        
        self.config = config
        self._models: list[xgb.XGBRegressor] = []
        self._feature_names: list[str] = []
        self._residual_std: float = 0.02  # Fallback value
        self._fitted = False
        self._diagnostics: GBMDiagnostics | None = None
    
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sample_weight: np.ndarray | None = None,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
    ) -> "GBMModelV2":
        """
        Train the GBM model ensemble with optional early stopping.
        
        For walk-forward training:
        - X, y: Training data (historical, up to validation start)
        - X_val, y_val: Validation data (for early stopping, if provided)
        
        Args:
            X: Training features (n_samples, n_features).
            y: Training targets (n_samples,).
            sample_weight: Optional sample weights.
            X_val: Validation features (optional, for early stopping).
            y_val: Validation targets (optional, for early stopping).
            
        Returns:
            Self (fitted model).
        """
        logger.info(f"Fitting GBM model: {len(X)} samples, {X.shape[1]} features")
        
        self._feature_names = list(X.columns) if isinstance(X, pd.DataFrame) else []
        self._models = []
        
        # Convert to numpy if needed
        X_train = X.values if isinstance(X, pd.DataFrame) else X
        y_train = y.values if isinstance(y, pd.Series) else y
        
        # Prepare validation data
        use_early_stopping = X_val is not None and y_val is not None
        eval_set = None
        
        if use_early_stopping:
            X_v = X_val.values if isinstance(X_val, pd.DataFrame) else X_val
            y_v = y_val.values if isinstance(y_val, pd.Series) else y_val
            eval_set = [(X_v, y_v)]
            logger.debug(f"Using early stopping with {len(X_v)} validation samples")
        
        # Train ensemble with different seeds
        n_ensemble = self.config.uncertainty_n_estimators
        early_stop_rounds: list[int] = []
        
        for i in range(n_ensemble):
            seed = self.config.random_state + i
            
            model = xgb.XGBRegressor(
                n_estimators=self.config.n_estimators,
                max_depth=self.config.max_depth,
                learning_rate=self.config.learning_rate,
                subsample=self.config.subsample,
                colsample_bytree=self.config.colsample_bytree,
                min_child_weight=self.config.min_child_weight,
                reg_alpha=self.config.reg_alpha,
                reg_lambda=self.config.reg_lambda,
                random_state=seed,
                n_jobs=-1,
                verbosity=0,
                early_stopping_rounds=10 if use_early_stopping else None,
            )
            
            if use_early_stopping:
                model.fit(
                    X_train, y_train,
                    sample_weight=sample_weight,
                    eval_set=eval_set,
                    verbose=False,
                )
                # Record when early stopping occurred
                best_iter = model.best_iteration if hasattr(model, 'best_iteration') else self.config.n_estimators
                early_stop_rounds.append(best_iter)
            else:
                model.fit(X_train, y_train, sample_weight=sample_weight)
            
            self._models.append(model)
        
        self._fitted = True
        logger.info(f"Trained ensemble of {n_ensemble} models")
        
        if use_early_stopping:
            avg_rounds = np.mean(early_stop_rounds)
            logger.info(f"Early stopping: avg {avg_rounds:.0f} rounds (range {min(early_stop_rounds)}-{max(early_stop_rounds)})")
        
        # Compute residual std — prefer out-of-sample (validation) over in-sample
        if use_early_stopping:
            val_preds_for_res, _ = self.predict(X_val)
            residuals = y_v - val_preds_for_res
            self._residual_std = float(np.std(residuals))
            logger.debug(f"Residual std from validation: {self._residual_std:.4f}")
        else:
            train_preds, _ = self.predict(X)
            residuals = y_train - train_preds
            self._residual_std = float(np.std(residuals))
        
        # Compute validation metrics if available
        val_rmse = None
        val_corr = None
        if use_early_stopping:
            val_preds, _ = self.predict(X_val)
            val_rmse = float(np.sqrt(np.mean((y_v - val_preds) ** 2)))
            if np.std(val_preds) > 0:
                val_corr = float(np.corrcoef(y_v, val_preds)[0, 1])
            logger.info(f"Validation RMSE: {val_rmse:.4f}, Corr: {val_corr:.3f}" if val_corr else f"Validation RMSE: {val_rmse:.4f}")
        
        # Compute feature importance (average across ensemble)
        importance = self._compute_feature_importance()
        
        # Store diagnostics
        self._diagnostics = GBMDiagnostics(
            n_ensemble=n_ensemble,
            n_features=len(self._feature_names),
            n_train_samples=len(X_train),
            feature_importance=importance,
            residual_std=self._residual_std,
            val_rmse=val_rmse,
            val_corr=val_corr,
            early_stop_rounds=early_stop_rounds if use_early_stopping else None,
        )
        
        return self
    
    def predict(self, X: pd.DataFrame | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Generate predictions with uncertainty estimates.
        
        Uncertainty = sqrt(ensemble_variance + residual_variance)
        
        Args:
            X: Features (n_samples, n_features).
            
        Returns:
            Tuple of (mu, sigma):
            - mu: Mean predictions across ensemble (n_samples,)
            - sigma: Total uncertainty per sample (n_samples,)
        """
        if not self._fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        X_arr = X.values if isinstance(X, pd.DataFrame) else X
        
        # Get predictions from all ensemble members
        all_preds = np.array([model.predict(X_arr) for model in self._models])
        
        # Mean prediction
        mu = np.mean(all_preds, axis=0)
        
        # Model uncertainty (ensemble std)
        model_std = np.std(all_preds, axis=0)
        
        # Total uncertainty: sqrt(model_var + noise_var)
        sigma = np.sqrt(model_std**2 + self._residual_std**2)
        
        # Ensure minimum uncertainty (prevent division by zero downstream)
        sigma = np.maximum(sigma, 0.001)
        
        return mu, sigma
    
    def predict_single(self, X: pd.DataFrame) -> ModelOutput:
        """
        Predict for a single observation (or last row of multi-row input).
        
        Args:
            X: Feature DataFrame (takes last row if multiple).
            
        Returns:
            ModelOutput with mu, sigma, and diagnostics.
        """
        if len(X) > 1:
            X = X.iloc[[-1]]
        
        mu, sigma = self.predict(X)
        
        return ModelOutput(
            mu=float(mu[0]),
            sigma=float(sigma[0]),
            diagnostics=self.get_diagnostics(),
        )
    
    def _compute_feature_importance(self) -> dict[str, float]:
        """
        Compute average feature importance across ensemble.
        
        Returns:
            Dictionary mapping feature names to importance scores.
        """
        if not self._models or not self._feature_names:
            return {}
        
        # Get importance from each model
        all_importance = []
        for model in self._models:
            imp = model.feature_importances_
            all_importance.append(imp)
        
        # Average across ensemble
        avg_importance = np.mean(all_importance, axis=0)
        
        # Create sorted dictionary
        importance_dict = dict(zip(self._feature_names, avg_importance))
        importance_dict = dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))
        
        return importance_dict
    
    def get_diagnostics(self) -> dict[str, Any]:
        """
        Get model diagnostics for logging and reporting.
        
        Returns:
            Dictionary with model statistics and feature importances.
        """
        if self._diagnostics is None:
            return {"fitted": False}
        
        # Get top 5 features for compact logging
        top_features = dict(list(self._diagnostics.feature_importance.items())[:5])
        
        return {
            "model_type": "gbm_xgboost_v2",
            "n_ensemble": self._diagnostics.n_ensemble,
            "n_features": self._diagnostics.n_features,
            "n_train_samples": self._diagnostics.n_train_samples,
            "residual_std": self._diagnostics.residual_std,
            "val_rmse": self._diagnostics.val_rmse,
            "val_corr": self._diagnostics.val_corr,
            "top_features": top_features,
            "early_stop_avg": (
                np.mean(self._diagnostics.early_stop_rounds)
                if self._diagnostics.early_stop_rounds else None
            ),
        }
    
    @property
    def is_fitted(self) -> bool:
        """Check if model is fitted."""
        return self._fitted
    
    @property
    def name(self) -> str:
        """Model identifier."""
        return "gbm"
    
    @property
    def feature_importance(self) -> dict[str, float]:
        """Get feature importance dictionary."""
        if self._diagnostics is None:
            return {}
        return self._diagnostics.feature_importance


# Backward-compatible alias
GBMModel = GBMModelV2
