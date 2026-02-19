"""
Objective function builder for portfolio optimization.

Defines the risk-first objective function with uncertainty adjustment.
"""

from typing import Literal

import cvxpy as cp
import numpy as np
from loguru import logger

from src.config import OptimizerConfig, SignalConfig


class ObjectiveBuilder:
    """
    Builds the optimization objective for portfolio construction.
    
    Objective (risk-first):
        maximize  μ' w  -  λ_risk * (w' Σ w)  -  λ_tc * ||w - w_prev||_1
    
    Uncertainty adjustment (Option A - implemented):
        μ_adj = μ / (1 + k * σ_model)
    
    Robust optimization (Option B - TODO):
        Use worst-case μ in an uncertainty ellipsoid.
    
    Attributes:
        optimizer_config: Optimizer configuration.
        signal_config: Signal configuration.
    """
    
    def __init__(
        self,
        optimizer_config: OptimizerConfig,
        signal_config: SignalConfig,
    ) -> None:
        """
        Initialize the objective builder.
        
        Args:
            optimizer_config: Optimizer configuration.
            signal_config: Signal configuration.
        """
        self.optimizer_config = optimizer_config
        self.signal_config = signal_config
    
    def build_objective(
        self,
        w: cp.Variable,
        mu: np.ndarray,
        sigma_model: np.ndarray,
        Sigma: np.ndarray,
        prev_weights: np.ndarray | None = None,
        slacks: dict[str, cp.Variable] | None = None,
    ) -> cp.Expression:
        """
        Build the optimization objective.
        
        Args:
            w: CVXPY weight variable (n,).
            mu: Expected return vector (n,).
            sigma_model: Model uncertainty vector (n,).
            Sigma: Covariance matrix (n, n).
            prev_weights: Previous weights for turnover penalty (n,).
            slacks: Dictionary of slack variables to penalize (e.g., {"turnover": s_turn}).
            
        Returns:
            CVXPY objective expression to MAXIMIZE.
        """
        # Adjust mu for uncertainty (Option A)
        if self.optimizer_config.use_uncertainty_adjustment:
            k = self.signal_config.uncertainty_shrinkage_k
            mu_adj = self._adjust_mu_for_uncertainty(mu, sigma_model, k)
        else:
            mu_adj = mu
        
        # Robust optimization (Option B - ellipsoidal uncertainty set)
        if self.optimizer_config.use_robust_optimization:
            # Worst-case return for ellipsoidal uncertainty:
            #   max_w min_{μ ∈ U} μ'w = μ̂'w - κ * ||Ω^{1/2} w||_2
            # where Ω = diag(σ_model²) and κ controls conservatism
            kappa = getattr(self.optimizer_config, "robust_kappa", 0.5)
            
            # Build Ω^{1/2} from model uncertainty (diagonal)
            sigma_safe = np.maximum(sigma_model, 1e-6)
            Omega_sqrt = np.diag(sigma_safe)
            
            # Robust penalty: penalises exposure to uncertain assets
            robust_penalty = kappa * cp.norm2(Omega_sqrt @ w)
        else:
            robust_penalty = 0
        
        # Expected return term
        expected_return = mu_adj @ w
        
        # Risk penalty term (variance)
        # Ensure Sigma is PSD
        Sigma_psd = self._ensure_psd(Sigma)
        risk_penalty = self.optimizer_config.risk_aversion * cp.quad_form(w, Sigma_psd)
        
        # Transaction cost penalty (turnover)
        if prev_weights is not None:
            tc_penalty = (
                self.optimizer_config.transaction_cost_penalty * 
                cp.norm1(w - prev_weights)
            )
        else:
            tc_penalty = 0
        
        # Slack penalties (for soft constraints)
        slack_penalty = 0
        if slacks:
            # Turnover slack penalty
            if "turnover" in slacks:
                s_turn = slacks["turnover"]
                lambda_slack = self.optimizer_config.slack_penalty_turnover
                slack_penalty = slack_penalty + lambda_slack * s_turn
        
        # Full objective (to maximize)
        objective = expected_return - risk_penalty - tc_penalty - slack_penalty - robust_penalty
        
        return objective
    
    def _adjust_mu_for_uncertainty(
        self,
        mu: np.ndarray,
        sigma_model: np.ndarray,
        k: float,
    ) -> np.ndarray:
        """
        Adjust expected returns for model uncertainty.
        
        μ_adj = μ / (1 + k * σ_model)
        
        This shrinks predictions toward zero when uncertainty is high.
        
        Args:
            mu: Expected return vector.
            sigma_model: Model uncertainty vector.
            k: Shrinkage coefficient.
            
        Returns:
            Adjusted expected return vector.
        """
        # Avoid division by very small numbers
        sigma_model = np.maximum(sigma_model, 1e-6)
        
        adjustment = 1 + k * sigma_model
        mu_adj = mu / adjustment
        
        return mu_adj
    
    def _ensure_psd(
        self,
        Sigma: np.ndarray,
        min_eigenvalue: float = 1e-8,
    ) -> np.ndarray:
        """
        Ensure matrix is positive semi-definite.
        
        Args:
            Sigma: Covariance matrix.
            min_eigenvalue: Minimum eigenvalue.
            
        Returns:
            PSD matrix.
        """
        Sigma = (Sigma + Sigma.T) / 2
        eigenvalues, eigenvectors = np.linalg.eigh(Sigma)
        eigenvalues = np.maximum(eigenvalues, min_eigenvalue)
        return eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
    
    def compute_objective_value(
        self,
        weights: np.ndarray,
        mu: np.ndarray,
        sigma_model: np.ndarray,
        Sigma: np.ndarray,
        prev_weights: np.ndarray | None = None,
    ) -> dict[str, float]:
        """
        Compute objective value and components for given weights.
        
        Useful for analysis and logging.
        
        Args:
            weights: Portfolio weights.
            mu: Expected returns.
            sigma_model: Model uncertainty.
            Sigma: Covariance matrix.
            prev_weights: Previous weights.
            
        Returns:
            Dictionary with objective components.
        """
        # Adjusted mu
        if self.optimizer_config.use_uncertainty_adjustment:
            k = self.signal_config.uncertainty_shrinkage_k
            mu_adj = self._adjust_mu_for_uncertainty(mu, sigma_model, k)
        else:
            mu_adj = mu
        
        expected_return = mu_adj @ weights
        variance = weights @ Sigma @ weights
        risk_penalty = self.optimizer_config.risk_aversion * variance
        
        if prev_weights is not None:
            turnover = np.sum(np.abs(weights - prev_weights))
            tc_penalty = self.optimizer_config.transaction_cost_penalty * turnover
        else:
            turnover = 0.0
            tc_penalty = 0.0
        
        total = expected_return - risk_penalty - tc_penalty
        
        return {
            "total_objective": total,
            "expected_return": expected_return,
            "raw_expected_return": mu @ weights,
            "variance": variance,
            "volatility_weekly": np.sqrt(variance),
            "volatility_annual": np.sqrt(variance) * np.sqrt(52),
            "risk_penalty": risk_penalty,
            "turnover": turnover,
            "tc_penalty": tc_penalty,
        }


# =============================================================================
# ROBUST OPTIMIZATION — IMPLEMENTED
# =============================================================================
#
# Ellipsoidal Uncertainty Set (Goldfarb & Iyengar, 2003):
#   U = { μ : (μ - μ̂)'Ω⁻¹(μ - μ̂) <= κ² }
#
# The robust objective becomes:
#   max_w  μ̂'w - κ * ||Ω^{1/2} w||_2 - λ * w'Σw
#
# Implementation:
#   - Ω = diag(σ_model²) — diagonal uncertainty from model predictions
#   - κ (robust_kappa in config) controls conservatism (default 0.5)
#   - When use_robust_optimization=True AND use_uncertainty_adjustment=True,
#     BOTH shrinkage and robust penalty apply (belt-and-suspenders).
#
# =============================================================================
