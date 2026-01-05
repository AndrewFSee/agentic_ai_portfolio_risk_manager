"""
Bayesian Ridge Regression Model for Return Prediction.

DESIGN PRINCIPLES:
1. PROBABILISTIC: Uses Bayesian posterior for principled uncertainty.
2. ANALYTICAL: No sampling - closed-form posterior predictive distribution.
3. WALK-FORWARD: Designed for expanding window training.
4. REGULARIZED: Automatic relevance determination via alpha/lambda priors.

MODEL ARCHITECTURE:
- Base: sklearn.linear_model.BayesianRidge
- Uncertainty: Posterior predictive standard deviation
- sigma² = noise_variance + x @ sigma_ @ x.T (full posterior predictive)

OUTPUTS:
- mu: Expected return prediction (posterior mean)
- sigma: Posterior predictive uncertainty
- diagnostics: Top coefficients, alpha_, lambda_, noise std

INTEGRATION:
- Implements ModelProvider interface for registry compatibility
- Uses input_type="features" (same as GBM)
- Blends with other models via precision-weighted combination
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

try:
    from sklearn.linear_model import BayesianRidge
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    logger.warning("scikit-learn not installed. Bayesian model will not be available.")

from src.config import BayesianConfig
from src.models.base import ModelProvider, ModelOutput


@dataclass
class BayesianDiagnostics:
    """Diagnostics from Bayesian model training."""
    
    n_features: int
    n_train_samples: int
    alpha: float  # Precision of weights
    lambda_: float  # Precision of noise
    noise_std: float  # sqrt(1 / lambda_)
    top_coefficients: dict[str, float]
    iterations: int


class BayesianModel(ModelProvider):
    """
    Bayesian Ridge Regression for return prediction with uncertainty.
    
    Uses sklearn's BayesianRidge which provides:
    - Posterior mean of weights (point prediction)
    - Posterior covariance of weights (for predictive uncertainty)
    - Evidence-based hyperparameter estimation (alpha, lambda)
    
    UNCERTAINTY ESTIMATION:
    For each prediction x:
        mu = x @ coef_ + intercept_
        sigma² = noise_variance_ + x @ sigma_ @ x.T
    
    Where sigma_ is the posterior covariance of the weights.
    
    Attributes:
        config: Bayesian configuration.
        _model: Fitted BayesianRidge model.
        _feature_names: Feature column names.
        _diagnostics: Training diagnostics.
    """
    
    def __init__(self, config: BayesianConfig) -> None:
        """
        Initialize Bayesian model.
        
        Args:
            config: Bayesian configuration with hyperparameters.
        """
        if not HAS_SKLEARN:
            raise ImportError("scikit-learn is required for BayesianModel")
        
        self.config = config
        self._model: BayesianRidge | None = None
        self._feature_names: list[str] = []
        self._fitted = False
        self._diagnostics: BayesianDiagnostics | None = None
    
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sample_weight: np.ndarray | None = None,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
    ) -> "BayesianModel":
        """
        Train the Bayesian Ridge model.
        
        For walk-forward training:
        - X, y: Training data (historical, up to validation start)
        - X_val, y_val: Ignored (BayesianRidge doesn't use validation split)
        
        Args:
            X: Training features (n_samples, n_features).
            y: Training targets (n_samples,).
            sample_weight: Optional sample weights.
            X_val: Unused (for API compatibility).
            y_val: Unused (for API compatibility).
            
        Returns:
            Self (fitted model).
        """
        logger.info(f"Fitting Bayesian model: {len(X)} samples, {X.shape[1]} features")
        
        self._feature_names = list(X.columns) if isinstance(X, pd.DataFrame) else []
        
        # Convert to numpy if needed
        X_train = X.values if isinstance(X, pd.DataFrame) else X
        y_train = y.values if isinstance(y, pd.Series) else y
        
        # Create and fit BayesianRidge model
        self._model = BayesianRidge(
            alpha_init=self.config.alpha_init,
            lambda_init=self.config.lambda_init,
            fit_intercept=self.config.fit_intercept,
            compute_score=True,  # For convergence monitoring
            max_iter=self.config.n_iter,
            tol=self.config.tol,
        )
        
        # BayesianRidge doesn't support sample_weight in sklearn
        self._model.fit(X_train, y_train)
        
        self._fitted = True
        
        # Compute diagnostics
        noise_std = np.sqrt(1.0 / self._model.lambda_)
        
        # Get top coefficients by magnitude
        top_coeffs = self._compute_top_coefficients(k=5)
        
        self._diagnostics = BayesianDiagnostics(
            n_features=X_train.shape[1],
            n_train_samples=len(X_train),
            alpha=float(self._model.alpha_),
            lambda_=float(self._model.lambda_),
            noise_std=float(noise_std),
            top_coefficients=top_coeffs,
            iterations=self._model.n_iter_,
        )
        
        logger.info(
            f"Bayesian model fitted: alpha={self._model.alpha_:.4f}, "
            f"lambda={self._model.lambda_:.4f}, "
            f"noise_std={noise_std:.4f}, "
            f"iterations={self._model.n_iter_}"
        )
        
        return self
    
    def predict(self, X: pd.DataFrame | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Generate predictions with posterior predictive uncertainty.
        
        Posterior predictive variance:
            sigma² = noise_variance + x @ sigma_ @ x.T
        
        Args:
            X: Features (n_samples, n_features).
            
        Returns:
            Tuple of (mu, sigma):
            - mu: Posterior mean predictions (n_samples,)
            - sigma: Posterior predictive std per sample (n_samples,)
        """
        if not self._fitted or self._model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        X_arr = X.values if isinstance(X, pd.DataFrame) else X
        n_samples = X_arr.shape[0]
        
        # Mean prediction
        mu = self._model.predict(X_arr)
        
        # Posterior predictive variance
        # sigma² = noise_variance + x @ sigma_ @ x.T
        # where sigma_ is the posterior covariance of weights
        noise_var = 1.0 / self._model.lambda_
        weight_cov = self._model.sigma_  # Posterior covariance of weights
        
        # Compute predictive variance for each sample
        # For each x_i: var_i = noise_var + x_i @ weight_cov @ x_i.T
        predictive_var = np.zeros(n_samples)
        for i in range(n_samples):
            x_i = X_arr[i]
            predictive_var[i] = noise_var + x_i @ weight_cov @ x_i.T
        
        sigma = np.sqrt(predictive_var)
        
        # Apply sigma floor to prevent numerical issues
        sigma = np.maximum(sigma, self.config.sigma_floor)
        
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
    
    def _compute_top_coefficients(self, k: int = 5) -> dict[str, float]:
        """
        Get top k coefficients by absolute magnitude.
        
        Args:
            k: Number of top coefficients to return.
            
        Returns:
            Dictionary mapping feature names to coefficient values.
        """
        if self._model is None or not self._feature_names:
            return {}
        
        coefs = self._model.coef_
        abs_coefs = np.abs(coefs)
        top_idx = np.argsort(abs_coefs)[::-1][:k]
        
        return {
            self._feature_names[i]: float(coefs[i])
            for i in top_idx
        }
    
    def get_diagnostics(self) -> dict[str, Any]:
        """
        Get model diagnostics for logging and reporting.
        
        Returns:
            Dictionary with model statistics and top coefficients.
        """
        if self._diagnostics is None:
            return {"fitted": False}
        
        return {
            "model_type": "bayesian_ridge",
            "n_features": self._diagnostics.n_features,
            "n_train_samples": self._diagnostics.n_train_samples,
            "alpha": self._diagnostics.alpha,
            "lambda": self._diagnostics.lambda_,
            "noise_std": self._diagnostics.noise_std,
            "iterations": self._diagnostics.iterations,
            "top_coefficients": self._diagnostics.top_coefficients,
        }
    
    @property
    def is_fitted(self) -> bool:
        """Check if model is fitted."""
        return self._fitted
    
    @property
    def name(self) -> str:
        """Model identifier."""
        return "bayesian"
    
    @property
    def coefficients(self) -> np.ndarray:
        """Get model coefficients."""
        if self._model is None:
            return np.array([])
        return self._model.coef_
    
    @property
    def intercept(self) -> float:
        """Get model intercept."""
        if self._model is None:
            return 0.0
        return float(self._model.intercept_)
    
    @property
    def alpha(self) -> float:
        """Get estimated precision of weights."""
        if self._model is None:
            return 0.0
        return float(self._model.alpha_)
    
    @property
    def lambda_(self) -> float:
        """Get estimated precision of noise."""
        if self._model is None:
            return 0.0
        return float(self._model.lambda_)
