"""
Covariance estimation module.

Provides different methods for estimating the covariance matrix
of asset returns:
- Sample covariance
- Exponentially weighted moving average (EWMA)
- Shrinkage estimators (Ledoit-Wolf, etc.)
"""

from enum import Enum
from typing import Literal

import numpy as np
import pandas as pd
from loguru import logger

from src.config import RiskConfig


class CovarianceEstimator:
    """
    Covariance matrix estimator for portfolio risk.
    
    Provides multiple estimation methods:
    - sample: Standard sample covariance
    - ewma: Exponentially weighted moving average
    - shrinkage: Shrinkage estimators (stub)
    
    Attributes:
        config: Risk configuration.
        method: Estimation method.
    """
    
    def __init__(self, config: RiskConfig) -> None:
        """
        Initialize the estimator.
        
        Args:
            config: Risk configuration.
        """
        self.config = config
        self.method = config.covariance_method.value
        self._last_cov: np.ndarray | None = None
        self._tickers: list[str] = []
    
    def estimate(
        self,
        returns: pd.DataFrame,
        as_of: pd.Timestamp | None = None,
    ) -> np.ndarray:
        """
        Estimate the covariance matrix.
        
        Args:
            returns: Weekly returns DataFrame.
            as_of: Cutoff date (if None, use all data).
            
        Returns:
            Covariance matrix as numpy array (N x N).
        """
        if as_of is not None:
            returns = returns.loc[:as_of]
        
        if len(returns) < self.config.min_history:
            logger.warning(
                f"Insufficient history for covariance: {len(returns)} < {self.config.min_history}"
            )
        
        self._tickers = list(returns.columns)
        
        if self.method == "sample":
            cov = self._sample_covariance(returns)
        elif self.method == "ewma":
            cov = self._ewma_covariance(returns)
        elif self.method == "shrinkage":
            cov = self._shrinkage_covariance(returns)
        else:
            raise ValueError(f"Unknown covariance method: {self.method}")
        
        # Ensure positive semi-definite
        cov = self._ensure_psd(cov)
        
        self._last_cov = cov
        return cov
    
    def _sample_covariance(self, returns: pd.DataFrame) -> np.ndarray:
        """
        Compute sample covariance matrix.
        
        Args:
            returns: Returns DataFrame.
            
        Returns:
            Sample covariance matrix.
        """
        return returns.cov().values
    
    def _ewma_covariance(self, returns: pd.DataFrame) -> np.ndarray:
        """
        Compute EWMA covariance matrix.
        
        Uses exponentially decaying weights with specified halflife.
        
        Args:
            returns: Returns DataFrame.
            
        Returns:
            EWMA covariance matrix.
        """
        halflife = self.config.ewma_halflife
        
        # Compute decay factor (lambda)
        alpha = 1 - np.exp(-np.log(2) / halflife)
        
        n_obs, n_assets = returns.shape
        
        # Initialize weights
        weights = np.array([(1 - alpha) ** i for i in range(n_obs - 1, -1, -1)])
        weights = weights / weights.sum()
        
        # Demean returns
        returns_array = returns.values
        mean_returns = np.average(returns_array, axis=0, weights=weights)
        demeaned = returns_array - mean_returns
        
        # Compute weighted covariance
        cov = np.zeros((n_assets, n_assets))
        for i in range(n_obs):
            cov += weights[i] * np.outer(demeaned[i], demeaned[i])
        
        return cov
    
    def _shrinkage_covariance(self, returns: pd.DataFrame) -> np.ndarray:
        """
        Compute shrinkage covariance estimator using Ledoit-Wolf.
        
        Uses sklearn's Ledoit-Wolf estimator which automatically computes
        the optimal shrinkage intensity toward a structured target.
        Falls back to simple shrinkage if sklearn is unavailable.
        
        Args:
            returns: Returns DataFrame.
            
        Returns:
            Shrinkage covariance matrix.
        """
        try:
            from sklearn.covariance import LedoitWolf
            
            lw = LedoitWolf()
            lw.fit(returns.values)
            
            logger.debug(
                f"Ledoit-Wolf shrinkage: intensity={lw.shrinkage_:.4f}"
            )
            return lw.covariance_
            
        except ImportError:
            logger.warning(
                "sklearn not available for Ledoit-Wolf; using simple shrinkage fallback."
            )
        except Exception as e:
            logger.warning(f"Ledoit-Wolf failed ({e}); using simple shrinkage fallback.")
        
        # Fallback: simple shrinkage to scaled identity
        sample_cov = self._sample_covariance(returns)
        n = sample_cov.shape[0]
        n_obs = len(returns)
        shrinkage_intensity = min(1.0, max(0.0, (n / n_obs) * 0.5))
        avg_var = np.trace(sample_cov) / n
        target = np.eye(n) * avg_var
        return (1 - shrinkage_intensity) * sample_cov + shrinkage_intensity * target
    
    def _ensure_psd(self, cov: np.ndarray, min_eigenvalue: float = 1e-8) -> np.ndarray:
        """
        Ensure covariance matrix is positive semi-definite.
        
        Args:
            cov: Covariance matrix.
            min_eigenvalue: Minimum eigenvalue threshold.
            
        Returns:
            PSD covariance matrix.
        """
        # Check symmetry
        cov = (cov + cov.T) / 2
        
        # Eigenvalue decomposition
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        
        # Clip negative eigenvalues
        eigenvalues = np.maximum(eigenvalues, min_eigenvalue)
        
        # Reconstruct
        cov_psd = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
        
        return cov_psd
    
    def get_correlation_matrix(self, returns: pd.DataFrame) -> np.ndarray:
        """
        Compute correlation matrix from returns.
        
        Args:
            returns: Returns DataFrame.
            
        Returns:
            Correlation matrix.
        """
        return returns.corr().values
    
    def get_volatilities(
        self,
        returns: pd.DataFrame,
        annualize: bool = True,
    ) -> pd.Series:
        """
        Compute volatility (std) per asset.
        
        Args:
            returns: Returns DataFrame.
            annualize: Whether to annualize (multiply by sqrt(52)).
            
        Returns:
            Volatility Series.
        """
        vols = returns.std()
        
        if annualize:
            vols = vols * np.sqrt(52)
        
        return vols
    
    @property
    def last_covariance(self) -> np.ndarray | None:
        """Get last computed covariance matrix."""
        return self._last_cov
    
    @property
    def tickers(self) -> list[str]:
        """Get tickers from last estimation."""
        return self._tickers


# =============================================================================
# TODO: Research needed for shrinkage estimators
# =============================================================================
#
# 1. Ledoit-Wolf Shrinkage
#    - Optimal shrinkage intensity estimation
#    - Choice of target matrix (identity vs constant correlation)
#    - Reference: Ledoit & Wolf (2004), "A Well-Conditioned Estimator"
#
# 2. Oracle Approximating Shrinkage (OAS)
#    - When is OAS better than Ledoit-Wolf?
#    - Implementation details
#    - Reference: Chen et al. (2010)
#
# 3. Factor Model Covariance
#    - Statistical factor models vs fundamental factors
#    - Number of factors to use
#    - Residual covariance handling
#
# Consider using sklearn.covariance for production implementation:
#   from sklearn.covariance import LedoitWolf, OAS
#
# =============================================================================
