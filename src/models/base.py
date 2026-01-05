"""
Base interface for predictive models.

All model providers must implement this interface to be used
with the Signal Engine.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class ModelOutput:
    """
    Standardized output from a model prediction.
    
    Attributes:
        mu: Expected return prediction.
        sigma: Prediction uncertainty (model uncertainty / forecast error).
        diagnostics: Optional model diagnostics (feature importance, etc.).
    """
    mu: float
    sigma: float
    diagnostics: dict[str, Any] = field(default_factory=dict)


class ModelProvider(ABC):
    """
    Abstract base class for predictive models.
    
    All model providers must implement this interface.
    Models take features and produce expected return predictions
    with uncertainty estimates.
    
    Design principles:
    - sklearn-compatible API (fit/predict)
    - Returns both point estimate and uncertainty
    - Provides diagnostics for model interpretation
    """
    
    @abstractmethod
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sample_weight: np.ndarray | None = None,
    ) -> "ModelProvider":
        """
        Train the model on historical data.
        
        Args:
            X: Feature DataFrame (n_samples, n_features).
            y: Target Series (n_samples,) - typically forward returns.
            sample_weight: Optional sample weights.
            
        Returns:
            Self (for method chaining).
        """
        pass
    
    @abstractmethod
    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """
        Generate predictions with uncertainty estimates.
        
        Args:
            X: Feature DataFrame (n_samples, n_features).
            
        Returns:
            Tuple of (mu, sigma) where:
            - mu: Expected return predictions (n_samples,)
            - sigma: Prediction uncertainty (n_samples,)
        """
        pass
    
    @abstractmethod
    def predict_single(self, X: pd.DataFrame) -> ModelOutput:
        """
        Generate prediction for a single observation.
        
        Convenience method for real-time use.
        
        Args:
            X: Feature DataFrame (1, n_features) or Series.
            
        Returns:
            ModelOutput with mu, sigma, and diagnostics.
        """
        pass
    
    @abstractmethod
    def get_diagnostics(self) -> dict[str, Any]:
        """
        Get model diagnostics.
        
        Returns:
            Dictionary with model-specific diagnostics:
            - Feature importances (if applicable)
            - Residual statistics
            - Training metrics
        """
        pass
    
    @property
    @abstractmethod
    def is_fitted(self) -> bool:
        """Check if model has been fitted."""
        pass
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Model name for identification."""
        pass


class DummyModel(ModelProvider):
    """
    Dummy model for testing and baseline comparison.
    
    Predicts zero return with constant uncertainty.
    """
    
    def __init__(self, default_sigma: float = 0.02) -> None:
        """
        Initialize dummy model.
        
        Args:
            default_sigma: Default uncertainty estimate.
        """
        self._default_sigma = default_sigma
        self._fitted = False
        self._n_features = 0
    
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sample_weight: np.ndarray | None = None,
    ) -> "DummyModel":
        """Fit does nothing but records that model was 'trained'."""
        self._fitted = True
        self._n_features = X.shape[1]
        return self
    
    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Predict zero return with constant uncertainty."""
        n = len(X)
        mu = np.zeros(n)
        sigma = np.full(n, self._default_sigma)
        return mu, sigma
    
    def predict_single(self, X: pd.DataFrame) -> ModelOutput:
        """Predict for single observation."""
        return ModelOutput(mu=0.0, sigma=self._default_sigma)
    
    def get_diagnostics(self) -> dict[str, Any]:
        """Return empty diagnostics."""
        return {
            "model_type": "dummy",
            "n_features": self._n_features,
        }
    
    @property
    def is_fitted(self) -> bool:
        return self._fitted
    
    @property
    def name(self) -> str:
        return "dummy"
