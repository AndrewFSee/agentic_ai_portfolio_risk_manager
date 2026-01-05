"""
Constraint builder for portfolio optimization.

Defines all portfolio constraints in CVXPY format.
"""

from dataclasses import dataclass, field
from typing import Any

import cvxpy as cp
import numpy as np
from loguru import logger

from src.config import ConstraintConfig


@dataclass
class ConstraintBuildResult:
    """
    Result from building constraints.
    
    Attributes:
        constraints: List of CVXPY constraints.
        slacks: Dictionary of slack variables by name (e.g., {"turnover": s_turn}).
    """
    constraints: list[Any]
    slacks: dict[str, cp.Variable] = field(default_factory=dict)


class ConstraintBuilder:
    """
    Builds CVXPY constraints for portfolio optimization.
    
    Constraints implemented:
    - Net exposure (sum of weights)
    - Gross leverage (sum of absolute weights)
    - Position bounds (per-asset min/max)
    - Volatility target
    - Turnover constraint
    - Scenario floor (stress test)
    
    Constraints NOT fully implemented (require research):
    - Risk contribution (non-convex, uses approximation)
    - CVaR constraint (requires LP reformulation)
    
    Attributes:
        config: Constraint configuration.
    """
    
    def __init__(self, config: ConstraintConfig) -> None:
        """
        Initialize the constraint builder.
        
        Args:
            config: Constraint configuration.
        """
        self.config = config
    
    def build_constraints(
        self,
        w: cp.Variable,
        Sigma: np.ndarray,
        prev_weights: np.ndarray | None = None,
        scenario_returns: np.ndarray | None = None,
        use_soft_turnover: bool = True,
    ) -> ConstraintBuildResult:
        """
        Build all enabled constraints.
        
        Args:
            w: CVXPY weight variable (n,).
            Sigma: Covariance matrix (n, n).
            prev_weights: Previous period weights for turnover (n,).
            scenario_returns: Stress scenario returns matrix (k, n).
            use_soft_turnover: If True, use slack variable for turnover constraint.
            
        Returns:
            ConstraintBuildResult with constraints and any slack variables.
        """
        constraints = []
        slacks: dict[str, cp.Variable] = {}
        n = w.shape[0]
        
        # 1. Net exposure constraint
        constraints.append(
            self._net_exposure_constraint(w)
        )
        
        # 2. Gross leverage constraint
        constraints.extend(
            self._gross_leverage_constraint(w)
        )
        
        # 3. Position bounds
        constraints.extend(
            self._position_bounds(w, n)
        )
        
        # 4. Volatility constraint
        constraints.append(
            self._volatility_constraint(w, Sigma)
        )
        
        # 5. Turnover constraint (if previous weights available)
        if prev_weights is not None:
            turnover_result = self._turnover_constraint(
                w, prev_weights, use_soft=use_soft_turnover
            )
            constraints.extend(turnover_result["constraints"])
            if "slack" in turnover_result:
                slacks["turnover"] = turnover_result["slack"]
        
        # 6. Scenario floor constraint (if scenarios available)
        if scenario_returns is not None and len(scenario_returns) > 0:
            constraints.extend(
                self._scenario_floor_constraint(w, scenario_returns)
            )
        
        # 7. Risk contribution constraint (approximation - optional)
        if self.config.risk_contribution_enabled:
            # NOTE: This is a non-convex constraint
            # We use an iterative approximation approach
            logger.warning(
                "Risk contribution constraint enabled but is non-convex. "
                "Using post-optimization check instead."
            )
        
        # 8. CVaR constraint (optional - requires research)
        if self.config.cvar_enabled:
            logger.warning(
                "CVaR constraint requested but not implemented. "
                "See TODO in constraints.py. Skipping."
            )
        
        return ConstraintBuildResult(constraints=constraints, slacks=slacks)
    
    def build_hard_constraints(
        self,
        w: cp.Variable,
        Sigma: np.ndarray,
        scenario_returns: np.ndarray | None = None,
        include_turnover: bool = False,
        prev_weights: np.ndarray | None = None,
    ) -> list[Any]:
        """
        Build hard constraints only (for repair/feasibility solver).
        
        Excludes turnover by default since it's often the cause of infeasibility.
        
        Args:
            w: CVXPY weight variable (n,).
            Sigma: Covariance matrix (n, n).
            scenario_returns: Stress scenario returns matrix (k, n).
            include_turnover: If True, include hard turnover constraint.
            prev_weights: Previous weights (required if include_turnover=True).
            
        Returns:
            List of CVXPY constraints.
        """
        constraints = []
        n = w.shape[0]
        
        # Net exposure
        constraints.append(self._net_exposure_constraint(w))
        
        # Gross leverage
        constraints.extend(self._gross_leverage_constraint(w))
        
        # Position bounds
        constraints.extend(self._position_bounds(w, n))
        
        # Volatility
        constraints.append(self._volatility_constraint(w, Sigma))
        
        # Scenario floor
        if scenario_returns is not None and len(scenario_returns) > 0:
            constraints.extend(self._scenario_floor_constraint(w, scenario_returns))
        
        # Turnover (optional)
        if include_turnover and prev_weights is not None:
            result = self._turnover_constraint(w, prev_weights, use_soft=False)
            constraints.extend(result["constraints"])
        
        return constraints
    
    def _net_exposure_constraint(self, w: cp.Variable) -> Any:
        """
        Net exposure constraint: sum(w) = target.
        
        Args:
            w: Weight variable.
            
        Returns:
            CVXPY constraint.
        """
        return cp.sum(w) == self.config.net_exposure
    
    def _gross_leverage_constraint(self, w: cp.Variable) -> list[Any]:
        """
        Gross leverage constraint: sum(|w|) <= L_max.
        
        Uses cp.norm1 for convex formulation.
        
        Args:
            w: Weight variable.
            
        Returns:
            List of CVXPY constraints.
        """
        L_max = self.config.gross_leverage_max
        return [cp.norm1(w) <= L_max]
    
    def _position_bounds(self, w: cp.Variable, n: int) -> list[Any]:
        """
        Position bounds: w_min <= w_i <= w_max.
        
        Args:
            w: Weight variable.
            n: Number of assets.
            
        Returns:
            List of CVXPY constraints.
        """
        w_min, w_max = self.config.get_weight_bounds()
        
        return [
            w >= w_min,
            w <= w_max,
        ]
    
    def _volatility_constraint(
        self,
        w: cp.Variable,
        Sigma: np.ndarray,
    ) -> Any:
        """
        Volatility constraint: sqrt(w' Sigma w) <= sigma_target.
        
        Uses cp.quad_form for convex formulation:
        w' Sigma w <= sigma_target^2
        
        Args:
            w: Weight variable.
            Sigma: Covariance matrix.
            
        Returns:
            CVXPY constraint.
        """
        # Convert annualized target to weekly
        weekly_vol_target = self.config.volatility_target_annual / np.sqrt(52)
        variance_target = weekly_vol_target ** 2
        
        # Ensure Sigma is positive semi-definite for CVXPY
        Sigma_psd = self._ensure_psd(Sigma)
        
        return cp.quad_form(w, Sigma_psd) <= variance_target
    
    def _turnover_constraint(
        self,
        w: cp.Variable,
        prev_weights: np.ndarray,
        use_soft: bool = True,
    ) -> dict[str, Any]:
        """
        Turnover constraint: sum(|w - w_prev|) <= tau_max (+ slack if soft).
        
        Args:
            w: Weight variable.
            prev_weights: Previous weights.
            use_soft: If True, add slack variable for feasibility.
            
        Returns:
            Dictionary with "constraints" list and optionally "slack" variable.
        """
        tau_max = self.config.turnover_max
        
        if use_soft:
            # Soft constraint with slack variable
            s_turn = cp.Variable(nonneg=True, name="s_turn")
            constraints = [cp.norm1(w - prev_weights) <= tau_max + s_turn]
            return {"constraints": constraints, "slack": s_turn}
        else:
            # Hard constraint (original behavior)
            constraints = [cp.norm1(w - prev_weights) <= tau_max]
            return {"constraints": constraints}
    
    def _scenario_floor_constraint(
        self,
        w: cp.Variable,
        scenario_returns: np.ndarray,
    ) -> list[Any]:
        """
        Scenario floor constraint: r_s @ w >= floor for all scenarios.
        
        This is a linear constraint for each scenario.
        
        Args:
            w: Weight variable.
            scenario_returns: Matrix of shape (n_scenarios, n_assets).
            
        Returns:
            List of CVXPY constraints.
        """
        floor = self.config.scenario_floor
        constraints = []
        
        for i in range(scenario_returns.shape[0]):
            r_s = scenario_returns[i]
            constraints.append(r_s @ w >= floor)
        
        return constraints
    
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
    
    def check_constraint_satisfaction(
        self,
        weights: np.ndarray,
        Sigma: np.ndarray,
        prev_weights: np.ndarray | None = None,
        scenario_returns: np.ndarray | None = None,
        tolerance: float = 1e-4,
    ) -> dict[str, dict[str, Any]]:
        """
        Check if weights satisfy all constraints.
        
        Args:
            weights: Portfolio weights.
            Sigma: Covariance matrix.
            prev_weights: Previous weights (optional).
            scenario_returns: Scenario returns matrix (optional).
            tolerance: Tolerance for constraint violation.
            
        Returns:
            Dictionary with constraint status and values.
        """
        results = {}
        
        # Net exposure
        net_exp = np.sum(weights)
        results["net_exposure"] = {
            "value": net_exp,
            "target": self.config.net_exposure,
            "satisfied": abs(net_exp - self.config.net_exposure) <= tolerance,
        }
        
        # Gross leverage
        gross_lev = np.sum(np.abs(weights))
        results["gross_leverage"] = {
            "value": gross_lev,
            "limit": self.config.gross_leverage_max,
            "satisfied": gross_lev <= self.config.gross_leverage_max + tolerance,
        }
        
        # Position bounds
        w_min, w_max = self.config.get_weight_bounds()
        results["position_bounds"] = {
            "min_weight": np.min(weights),
            "max_weight": np.max(weights),
            "limit_min": w_min,
            "limit_max": w_max,
            "satisfied": np.all(weights >= w_min - tolerance) and np.all(weights <= w_max + tolerance),
        }
        
        # Volatility
        weekly_vol = np.sqrt(weights @ Sigma @ weights)
        annual_vol = weekly_vol * np.sqrt(52)
        results["volatility"] = {
            "value_annual": annual_vol,
            "target_annual": self.config.volatility_target_annual,
            "satisfied": annual_vol <= self.config.volatility_target_annual + tolerance,
        }
        
        # Turnover
        if prev_weights is not None:
            turnover = np.sum(np.abs(weights - prev_weights))
            results["turnover"] = {
                "value": turnover,
                "limit": self.config.turnover_max,
                "satisfied": turnover <= self.config.turnover_max + tolerance,
            }
        
        # Scenario floor
        if scenario_returns is not None and len(scenario_returns) > 0:
            scenario_rets = scenario_returns @ weights
            min_scenario_ret = np.min(scenario_rets)
            results["scenario_floor"] = {
                "worst_return": min_scenario_ret,
                "floor": self.config.scenario_floor,
                "satisfied": min_scenario_ret >= self.config.scenario_floor - tolerance,
            }
        
        # Risk contribution (informational only)
        if self.config.risk_contribution_enabled:
            rc = self._compute_risk_contributions(weights, Sigma)
            max_rc = np.max(rc)
            results["risk_contribution"] = {
                "max_contribution": max_rc,
                "limit": self.config.risk_contribution_max,
                "satisfied": max_rc <= self.config.risk_contribution_max + tolerance,
                "all_contributions": rc.tolist(),
            }
        
        return results
    
    def _compute_risk_contributions(
        self,
        weights: np.ndarray,
        Sigma: np.ndarray,
    ) -> np.ndarray:
        """
        Compute risk contribution per asset.
        
        RC_i = w_i * (Sigma @ w)_i / (w' Sigma w)
        
        Args:
            weights: Portfolio weights.
            Sigma: Covariance matrix.
            
        Returns:
            Array of risk contributions (sums to 1).
        """
        portfolio_var = weights @ Sigma @ weights
        
        if portfolio_var < 1e-10:
            return np.ones(len(weights)) / len(weights)
        
        marginal_risk = Sigma @ weights
        risk_contribution = weights * marginal_risk / portfolio_var
        
        return risk_contribution


# =============================================================================
# TODO: Research needed for advanced constraints
# =============================================================================
#
# 1. Risk Contribution Constraint
#    The constraint RC_i <= rc_max is NOT convex because:
#    RC_i = w_i * (Σw)_i / (w'Σw)
#    is a ratio of quadratic forms.
#
#    Approaches to research:
#    a) Sequential convex approximation (linearize around current point)
#    b) Successive convex optimization (SCP)
#    c) Penalization in objective instead of hard constraint
#    d) Risk budgeting reformulation (Roncalli, 2013)
#
#    See: docs/gpt_researcher.md for research protocol
#
# 2. CVaR Constraint
#    CVaR can be formulated as:
#    CVaR_α = min_ν { ν + (1/α) * E[max(0, -r'w - ν)] }
#
#    For scenario-based:
#    CVaR_α <= c  becomes:
#    ν + (1/(α*K)) * Σ_k u_k <= c
#    u_k >= -r_k'w - ν
#    u_k >= 0
#
#    This is an LP if we have discrete scenarios.
#
#    See: Rockafellar & Uryasev (2000), "Optimization of CVaR"
#
# 3. Correlation Constraint
#    corr(portfolio, SPY) = cov(port, SPY) / (σ_port * σ_SPY)
#
#    This is also a ratio and non-convex.
#    Could use linearization or penalty approach.
#
# =============================================================================
