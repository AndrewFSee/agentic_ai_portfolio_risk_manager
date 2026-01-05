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
        
        # Robust optimization (Option B - TODO)
        if self.optimizer_config.use_robust_optimization:
            logger.warning(
                "Robust optimization requested but not implemented. "
                "See TODO in objective.py. Using adjusted mu instead."
            )
            # TODO: Implement robust optimization
            # This would replace mu_adj @ w with:
            # worst_case_return = mu_adj @ w - kappa * uncertainty_norm
        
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
        objective = expected_return - risk_penalty - tc_penalty - slack_penalty
        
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
# TODO: Research needed for robust optimization
# =============================================================================
#
# ROBUST OPTIMIZATION (Option B)
# ==============================
#
# Instead of using a fixed μ, optimize for worst-case μ in an uncertainty set.
#
# Ellipsoidal Uncertainty Set:
#   U = { μ : (μ - μ̂)'Ω⁻¹(μ - μ̂) <= κ² }
#   where μ̂ is the estimated mean and Ω is the uncertainty covariance
#
# The robust counterpart becomes:
#   max_w min_{μ ∈ U} μ'w - λ * w'Σw
#
# For ellipsoidal sets, this simplifies to:
#   max_w  μ̂'w - κ * ||Ω^{1/2} w||_2 - λ * w'Σw
#
# This is convex and can be formulated in CVXPY.
#
# Implementation Steps:
# 1. Define Ω from σ_model (diagonal or full covariance)
# 2. Add term: -κ * cp.norm2(Omega_sqrt @ w)
# 3. κ controls conservatism (higher = more conservative)
#
# Research Questions:
# 1. How to set κ? Cross-validation? Confidence level?
# 2. Should Ω be diagonal (independent uncertainties) or full?
# 3. How does this interact with the volatility constraint?
#
# References:
# - Goldfarb & Iyengar (2003), "Robust Portfolio Selection"
# - Ben-Tal & Nemirovski (2001), "Robust Optimization"
# - CVXPY docs on robust optimization patterns
#
# See: docs/gpt_researcher.md for research protocol
#
# =============================================================================
