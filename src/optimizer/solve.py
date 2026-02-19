"""
Portfolio optimizer using CVXPY.

Solves the constrained portfolio optimization problem.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal, TYPE_CHECKING

import cvxpy as cp
import numpy as np
from loguru import logger

from src.config import Settings, ConstraintConfig, OptimizerConfig, SignalConfig
from src.optimizer.constraints import ConstraintBuilder, ConstraintBuildResult
from src.optimizer.constraint_checker import compute_constraint_violations_from_settings
from src.optimizer.objective import ObjectiveBuilder
from src.optimizer.repair import repair_weights, check_and_repair_renormalization
from src.signals import SignalOutput

if TYPE_CHECKING:
    from src.agents.base import ConstraintOverride


@dataclass
class OptimizationResult:
    """
    Result from portfolio optimization.
    
    Attributes:
        weights: Optimal portfolio weights.
        status: Solver status.
        objective_value: Optimal objective value.
        solve_time: Time to solve (seconds).
        constraint_status: Status of each constraint.
        diagnostics: Additional diagnostics.
    """
    weights: dict[str, float]
    status: str
    objective_value: float
    solve_time: float
    constraint_status: dict[str, dict[str, Any]] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    
    @property
    def success(self) -> bool:
        """Check if optimization was successful."""
        return self.status in ["optimal", "optimal_inaccurate"]
    
    def to_array(self, tickers: list[str]) -> np.ndarray:
        """Convert weights to numpy array in ticker order."""
        return np.array([self.weights.get(t, 0.0) for t in tickers])


class PortfolioOptimizer:
    """
    Portfolio optimizer using CVXPY.
    
    Solves:
        maximize  μ' w  -  λ_risk * (w' Σ w)  -  λ_tc * ||w - w_prev||_1
        
        subject to:
            sum(w) = 1                    (net exposure)
            ||w||_1 <= L_max              (gross leverage)
            w_min <= w <= w_max           (position bounds)
            w' Σ w <= σ²_target           (volatility)
            ||w - w_prev||_1 <= τ_max     (turnover)
            r_s' w >= floor  ∀s           (scenario floor)
    
    Attributes:
        settings: Full configuration.
        tickers: List of asset tickers.
        constraint_builder: Builds CVXPY constraints.
        objective_builder: Builds CVXPY objective.
    """
    
    def __init__(self, settings: Settings) -> None:
        """
        Initialize the optimizer.
        
        Args:
            settings: Full configuration.
        """
        self.settings = settings
        # Use get_tickers_with_cash() to include CASH if enabled
        self.tickers = settings.universe.get_tickers_with_cash()
        self.n_assets = len(self.tickers)
        
        self.constraint_builder = ConstraintBuilder(settings.constraints, tickers=self.tickers)
        self.objective_builder = ObjectiveBuilder(
            settings.optimizer,
            settings.signals,
        )
        
        # Solver settings
        self._solver = self._get_solver(settings.optimizer.solver.value)
        self._solver_kwargs = {
            "verbose": settings.optimizer.solver_verbose,
            "max_iters": settings.optimizer.solver_max_iters,
        }
    
    def _get_solver(self, solver_name: str) -> Any:
        """Get CVXPY solver from name."""
        solvers = {
            "ECOS": cp.ECOS,
            "OSQP": cp.OSQP,
            "SCS": cp.SCS,
        }
        return solvers.get(solver_name, cp.ECOS)
    
    def optimize(
        self,
        signals: SignalOutput,
        Sigma: np.ndarray,
        prev_weights: np.ndarray | None = None,
        scenario_returns: np.ndarray | None = None,
        constraint_overrides: list[ConstraintOverride] | None = None,
    ) -> OptimizationResult:
        """
        Solve the portfolio optimization problem.
        
        Uses soft turnover constraint with slack variable to improve feasibility.
        Falls back to repair solver if main optimization fails.
        
        Args:
            signals: Signal output with mu and sigma_model.
            Sigma: Covariance matrix (n x n).
            prev_weights: Previous weights for turnover (n,).
            scenario_returns: Stress scenario returns (k x n).
            constraint_overrides: Agent constraint overrides to apply before solving.
            
        Returns:
            OptimizationResult with optimal weights.
        """
        import time
        start_time = time.time()
        
        n = self.n_assets
        
        # Apply agent constraint overrides (temporarily patch config)
        applied_overrides: list[ConstraintOverride] = []
        if constraint_overrides:
            applied_overrides = self.constraint_builder.apply_overrides(constraint_overrides)
        
        try:
            result = self._solve_inner(signals, Sigma, prev_weights, scenario_returns, n, start_time)
        finally:
            # Always restore original config values
            if applied_overrides:
                self.constraint_builder.reset_overrides()
        
        # Record which overrides were applied in diagnostics
        if applied_overrides:
            result.diagnostics["constraint_overrides_applied"] = [
                ov.to_dict() for ov in applied_overrides
            ]
        
        return result
    
    def _solve_inner(
        self,
        signals: SignalOutput,
        Sigma: np.ndarray,
        prev_weights: np.ndarray | None,
        scenario_returns: np.ndarray | None,
        n: int,
        start_time: float,
    ) -> OptimizationResult:
        """Core optimization logic (called within override context)."""
        
        # Extract mu and sigma from signals
        mu, sigma_model = signals.to_arrays(self.tickers)
        
        # Define weight variable
        w = cp.Variable(n)
        
        # Build constraints (with soft turnover)
        constraint_result = self.constraint_builder.build_constraints(
            w=w,
            Sigma=Sigma,
            prev_weights=prev_weights,
            scenario_returns=scenario_returns,
            use_soft_turnover=True,  # Enable soft turnover constraint
        )
        constraints = constraint_result.constraints
        slacks = constraint_result.slacks
        
        # Build objective (with slack penalties)
        objective_expr = self.objective_builder.build_objective(
            w=w,
            mu=mu,
            sigma_model=sigma_model,
            Sigma=Sigma,
            prev_weights=prev_weights,
            slacks=slacks,
        )
        objective = cp.Maximize(objective_expr)
        
        # Formulate problem
        problem = cp.Problem(objective, constraints)
        
        # Solve
        solver_status = "failed"
        try:
            problem.solve(solver=self._solver, **self._solver_kwargs)
            solver_status = problem.status
        except cp.error.SolverError as e:
            logger.warning(f"Primary solver error: {e}")
            # Try backup solver
            try:
                problem.solve(solver=cp.SCS, verbose=False, max_iters=5000)
                solver_status = problem.status
            except cp.error.SolverError as e2:
                logger.warning(f"Backup solver also failed: {e2}")
        
        solve_time = time.time() - start_time
        
        # Check solution status
        if solver_status in ["optimal", "optimal_inaccurate"]:
            weights = w.value
            
            # Check if slack was used
            slack_used = {}
            if "turnover" in slacks:
                s_turn_value = slacks["turnover"].value
                if s_turn_value is not None and s_turn_value > 1e-6:
                    slack_used["turnover"] = float(s_turn_value)
                    logger.info(
                        f"Turnover slack used: {s_turn_value:.4f} "
                        f"(turnover_max={self.settings.constraints.turnover_max})"
                    )
            
            # Renormalize to net exposure (if needed)
            net_exposure_error = abs(np.sum(weights) - self.settings.constraints.net_exposure)
            if net_exposure_error > 1e-6:
                weights_before = weights.copy()
                weights = weights / np.sum(weights) * self.settings.constraints.net_exposure
                
                # Check if renormalization broke any constraints
                weights, was_repaired, repair_diag = check_and_repair_renormalization(
                    weights=weights,
                    Sigma=Sigma,
                    settings=self.settings,
                    scenario_returns=scenario_returns,
                )
                
                if was_repaired:
                    logger.info("Renormalization caused violations; repair invoked")
            else:
                was_repaired = False
                repair_diag = {}
            
            # Compute final constraint violations
            violations = compute_constraint_violations_from_settings(
                weights=weights,
                covariance=Sigma,
                settings=self.settings,
                prev_weights=prev_weights,
                scenario_returns=scenario_returns,
            )
            
            # Create weights dict
            weights_dict = dict(zip(self.tickers, weights))
            
            # Check constraint satisfaction
            constraint_status = self.constraint_builder.check_constraint_satisfaction(
                weights=weights,
                Sigma=Sigma,
                prev_weights=prev_weights,
                scenario_returns=scenario_returns,
            )
            
            # Compute objective diagnostics
            obj_diagnostics = self.objective_builder.compute_objective_value(
                weights=weights,
                mu=mu,
                sigma_model=sigma_model,
                Sigma=Sigma,
                prev_weights=prev_weights,
            )
            
            # Add slack and repair info to diagnostics
            obj_diagnostics["slack_used"] = slack_used
            obj_diagnostics["was_repaired"] = was_repaired
            obj_diagnostics["repair_diagnostics"] = repair_diag
            obj_diagnostics["n_constraint_violations"] = violations.n_violated
            obj_diagnostics["used_fallback"] = False
            
            return OptimizationResult(
                weights=weights_dict,
                status=solver_status,
                objective_value=problem.value if problem.value is not None else 0.0,
                solve_time=solve_time,
                constraint_status=constraint_status,
                diagnostics=obj_diagnostics,
            )
        else:
            # Main optimization failed - try repair
            # Log structured infeasibility diagnostics
            infeasibility_diag = {
                "rebalance_timestamp": None,  # Diagnostic only
                "solver": self.settings.optimizer.solver.value,
                "status": solver_status,
                "constraint_limits": {
                    "turnover_max": self.settings.constraints.turnover_max,
                    "volatility_target_annual": self.settings.constraints.volatility_target_annual,
                    "weight_min": self.settings.constraints.weight_min,
                    "weight_max": self.settings.constraints.weight_max,
                    "gross_leverage_max": self.settings.constraints.gross_leverage_max,
                    "net_exposure": self.settings.constraints.net_exposure,
                },
                "prev_weights_summary": {
                    "sum": float(np.sum(prev_weights)) if prev_weights is not None else None,
                    "min": float(np.min(prev_weights)) if prev_weights is not None else None,
                    "max": float(np.max(prev_weights)) if prev_weights is not None else None,
                    "n_assets": len(prev_weights) if prev_weights is not None else 0,
                } if prev_weights is not None else None,
                "soft_turnover_enabled": True,
                "turnover_slack_value": float(slacks["turnover"].value) if "turnover" in slacks and slacks["turnover"].value is not None else None,
            }
            logger.warning(
                f"Optimization failed with status: {solver_status}. "
                f"Invoking repair solver. Diagnostics: {infeasibility_diag}"
            )
            
            result = repair_weights(
                prev_weights=prev_weights,
                Sigma=Sigma,
                settings=self.settings,
                scenario_returns=scenario_returns,
            )
            
            if result.success:
                weights = result.weights
                weights_dict = dict(zip(self.tickers, weights))
                
                # Compute constraint violations
                violations = compute_constraint_violations_from_settings(
                    weights=weights,
                    covariance=Sigma,
                    settings=self.settings,
                    prev_weights=prev_weights,
                    scenario_returns=scenario_returns,
                )
                
                # Check constraint satisfaction
                constraint_status = self.constraint_builder.check_constraint_satisfaction(
                    weights=weights,
                    Sigma=Sigma,
                    prev_weights=prev_weights,
                    scenario_returns=scenario_returns,
                )
                
                # Compute objective diagnostics
                obj_diagnostics = self.objective_builder.compute_objective_value(
                    weights=weights,
                    mu=mu,
                    sigma_model=sigma_model,
                    Sigma=Sigma,
                    prev_weights=prev_weights,
                )
                obj_diagnostics["repaired"] = True
                obj_diagnostics["repair_solver"] = result.solver_used
                obj_diagnostics["repair_distance"] = result.projection_distance
                obj_diagnostics["n_constraint_violations"] = violations.n_violated
                obj_diagnostics["used_fallback"] = False
                
                return OptimizationResult(
                    weights=weights_dict,
                    status=f"repaired_{result.solver_status}",
                    objective_value=0.0,  # Unknown since we used projection
                    solve_time=time.time() - start_time,
                    constraint_status=constraint_status,
                    diagnostics=obj_diagnostics,
                )
            else:
                # Repair also failed - fall back to equal weight
                logger.warning("Repair failed. Using equal-weight fallback.")
                return self._fallback_weights(start_time, solver_status)
    
    def _fallback_weights(
        self,
        start_time: float,
        status: str = "failed",
    ) -> OptimizationResult:
        """
        Generate fallback weights when optimization fails.
        
        Uses equal-weight portfolio.
        
        Args:
            start_time: Start time for solve_time calculation.
            status: Status string.
            
        Returns:
            OptimizationResult with equal weights.
        """
        import time
        
        logger.warning("Using equal-weight fallback")
        
        equal_weights = np.ones(self.n_assets) / self.n_assets
        weights_dict = dict(zip(self.tickers, equal_weights))
        
        return OptimizationResult(
            weights=weights_dict,
            status=status,
            objective_value=0.0,
            solve_time=time.time() - start_time,
            diagnostics={"fallback": True, "used_fallback": True},
        )
    
    def optimize_with_signals_dict(
        self,
        mu: dict[str, float],
        sigma_model: dict[str, float],
        Sigma: np.ndarray,
        prev_weights: dict[str, float] | None = None,
        scenario_returns: np.ndarray | None = None,
    ) -> OptimizationResult:
        """
        Convenience method with dictionary inputs.
        
        Args:
            mu: Expected returns per asset.
            sigma_model: Model uncertainty per asset.
            Sigma: Covariance matrix.
            prev_weights: Previous weights (dict).
            scenario_returns: Scenario returns matrix.
            
        Returns:
            OptimizationResult.
        """
        from datetime import datetime
        
        signals = SignalOutput(
            mu=mu,
            sigma_model=sigma_model,
            timestamp=datetime.now(),
        )
        
        prev_w = None
        if prev_weights is not None:
            prev_w = np.array([prev_weights.get(t, 0.0) for t in self.tickers])
        
        return self.optimize(
            signals=signals,
            Sigma=Sigma,
            prev_weights=prev_w,
            scenario_returns=scenario_returns,
        )
    
    def check_feasibility(
        self,
        Sigma: np.ndarray,
        prev_weights: np.ndarray | None = None,
        scenario_returns: np.ndarray | None = None,
    ) -> bool:
        """
        Check if a feasible solution exists.
        
        Uses equal-weight as test point and checks constraints.
        
        Args:
            Sigma: Covariance matrix.
            prev_weights: Previous weights.
            scenario_returns: Scenario returns.
            
        Returns:
            True if feasible, False otherwise.
        """
        n = self.n_assets
        w = cp.Variable(n)
        
        constraints = self.constraint_builder.build_constraints(
            w=w,
            Sigma=Sigma,
            prev_weights=prev_weights,
            scenario_returns=scenario_returns,
        )
        
        # Feasibility problem
        problem = cp.Problem(cp.Minimize(0), constraints)
        
        try:
            problem.solve(solver=self._solver)
            return problem.status == "optimal"
        except cp.error.SolverError:
            return False
