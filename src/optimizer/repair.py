"""
Portfolio repair/projection solver.

Provides fallback mechanism when main optimization fails or returns infeasible.
Projects weights onto the feasible set while minimizing distance from reference.
"""

from dataclasses import dataclass
from typing import Literal

import cvxpy as cp
import numpy as np
from loguru import logger

from src.config import Settings
from src.optimizer.constraints import ConstraintBuilder


@dataclass
class RepairResult:
    """
    Result from repair solver.
    
    Attributes:
        weights: Repaired portfolio weights (n,).
        success: Whether repair succeeded.
        solver_status: Status from CVXPY solver.
        projection_distance: Distance from reference weights.
        solver_used: Which solver succeeded.
    """
    weights: np.ndarray
    success: bool
    solver_status: str
    projection_distance: float
    solver_used: str


def repair_weights(
    prev_weights: np.ndarray | None,
    Sigma: np.ndarray,
    settings: Settings,
    scenario_returns: np.ndarray | None = None,
    reference_weights: np.ndarray | None = None,
    norm_type: Literal["L1", "L2"] = "L2",
) -> RepairResult:
    """
    Repair/project weights to satisfy hard constraints.
    
    Solves a projection problem:
        minimize ||w - w_ref||_2^2  (or L1)
        subject to all HARD constraints (net exposure, leverage, bounds, volatility, scenario floor)
    
    Turnover is excluded since it's often the cause of infeasibility.
    
    Args:
        prev_weights: Previous weights (used as reference if reference_weights is None).
        Sigma: Covariance matrix (n x n).
        settings: Full configuration settings.
        scenario_returns: Stress scenario returns (k x n).
        reference_weights: Optional explicit reference weights. If None, uses prev_weights
                          or equal-weight if prev_weights is also None.
        norm_type: Distance norm for projection ("L1" or "L2").
        
    Returns:
        RepairResult with repaired weights.
    """
    n = Sigma.shape[0]
    
    # Determine reference weights
    if reference_weights is not None:
        w_ref = reference_weights
    elif prev_weights is not None:
        w_ref = prev_weights
    else:
        w_ref = np.ones(n) / n  # Equal weight
    
    # Build constraint builder
    tickers = settings.universe.get_tickers_with_cash()
    constraint_builder = ConstraintBuilder(settings.constraints, tickers=tickers)
    
    # Define weight variable
    w = cp.Variable(n)
    
    # Build hard constraints (excluding turnover)
    constraints = constraint_builder.build_hard_constraints(
        w=w,
        Sigma=Sigma,
        scenario_returns=scenario_returns,
        include_turnover=False,  # Exclude turnover - it's often the problem
    )
    
    # Define projection objective
    if norm_type == "L2":
        objective = cp.Minimize(cp.sum_squares(w - w_ref))
    else:  # L1
        objective = cp.Minimize(cp.norm1(w - w_ref))
    
    # Formulate problem
    problem = cp.Problem(objective, constraints)
    
    # Try solvers in order: ECOS -> OSQP -> SCS
    solvers = [
        (cp.ECOS, {"verbose": False}),
        (cp.OSQP, {"verbose": False}),
        (cp.SCS, {"verbose": False, "max_iters": 5000}),
    ]
    
    for solver, kwargs in solvers:
        try:
            problem.solve(solver=solver, **kwargs)
            
            if problem.status in ["optimal", "optimal_inaccurate"]:
                weights = w.value
                
                # Compute projection distance
                if norm_type == "L2":
                    distance = float(np.sqrt(np.sum((weights - w_ref) ** 2)))
                else:
                    distance = float(np.sum(np.abs(weights - w_ref)))
                
                logger.info(
                    f"Repair succeeded with {solver}: status={problem.status}, "
                    f"distance={distance:.4f}"
                )
                
                return RepairResult(
                    weights=weights,
                    success=True,
                    solver_status=problem.status,
                    projection_distance=distance,
                    solver_used=str(solver),
                )
        except cp.error.SolverError as e:
            logger.debug(f"Repair solver {solver} failed: {e}")
            continue
    
    # All solvers failed - return equal weight
    logger.warning("All repair solvers failed. Returning equal-weight portfolio.")
    equal_weights = np.ones(n) / n
    
    # Compute distance from reference
    if norm_type == "L2":
        distance = float(np.sqrt(np.sum((equal_weights - w_ref) ** 2)))
    else:
        distance = float(np.sum(np.abs(equal_weights - w_ref)))
    
    return RepairResult(
        weights=equal_weights,
        success=False,
        solver_status="repair_failed",
        projection_distance=distance,
        solver_used="fallback_equal_weight",
    )


def check_and_repair_renormalization(
    weights: np.ndarray,
    Sigma: np.ndarray,
    settings: Settings,
    scenario_returns: np.ndarray | None = None,
    tolerance: float = 1e-4,
) -> tuple[np.ndarray, bool, dict]:
    """
    Check if renormalized weights satisfy constraints, repair if needed.
    
    After renormalization to net_exposure=1, some constraints may be violated.
    This function checks feasibility and repairs if necessary.
    
    Args:
        weights: Portfolio weights (after renormalization).
        Sigma: Covariance matrix.
        settings: Full configuration.
        scenario_returns: Stress scenario returns.
        tolerance: Tolerance for constraint violations.
        
    Returns:
        Tuple of (final_weights, was_repaired, diagnostics).
    """
    from src.optimizer.constraint_checker import compute_constraint_violations_from_settings
    
    # Check constraint violations
    violation_report = compute_constraint_violations_from_settings(
        weights=weights,
        covariance=Sigma,
        settings=settings,
        prev_weights=None,  # Ignore turnover for this check
        scenario_returns=scenario_returns,
    )
    
    diagnostics = {
        "n_violations": violation_report.n_violated,
        "total_violation": violation_report.total_violation,
        "violated_constraints": [v.constraint_type.value for v in violation_report.violations],
    }
    
    # If violations are within tolerance, accept
    if violation_report.total_violation <= tolerance:
        return weights, False, diagnostics
    
    # Need repair
    logger.info(
        f"Renormalized weights have violations ({violation_report.n_violated} constraints, "
        f"total={violation_report.total_violation:.6f}). Invoking repair."
    )
    
    result = repair_weights(
        prev_weights=weights,  # Use current weights as reference
        Sigma=Sigma,
        settings=settings,
        scenario_returns=scenario_returns,
        reference_weights=weights,
    )
    
    diagnostics["repair_result"] = {
        "success": result.success,
        "solver_status": result.solver_status,
        "projection_distance": result.projection_distance,
    }
    
    return result.weights, True, diagnostics


def ensure_feasible_weights(
    weights: np.ndarray,
    Sigma: np.ndarray,
    settings: Settings,
    prev_weights: np.ndarray | None = None,
    scenario_returns: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Ensure weights are feasible, repairing if necessary.
    
    First checks if weights satisfy all hard constraints. If not, invokes
    the repair solver to project onto the feasible set.
    
    Args:
        weights: Input portfolio weights.
        Sigma: Covariance matrix.
        settings: Full configuration.
        prev_weights: Previous weights (for turnover check only, not repair).
        scenario_returns: Stress scenario returns.
        
    Returns:
        Tuple of (feasible_weights, diagnostics).
    """
    from src.optimizer.constraint_checker import compute_constraint_violations_from_settings
    
    # Check violations
    violation_report = compute_constraint_violations_from_settings(
        weights=weights,
        covariance=Sigma,
        settings=settings,
        prev_weights=prev_weights,
        scenario_returns=scenario_returns,
    )
    
    diagnostics = {
        "input_violations": violation_report.n_violated,
        "repaired": False,
    }
    
    # If no violations, return as-is
    if violation_report.n_violated == 0:
        return weights, diagnostics
    
    # Check if only turnover is violated (that's expected after repair)
    non_turnover_violations = [
        v for v in violation_report.violations 
        if v.constraint_type.value != "turnover"
    ]
    
    if len(non_turnover_violations) == 0:
        # Only turnover violated - acceptable
        diagnostics["turnover_only_violation"] = True
        return weights, diagnostics
    
    # Need repair for hard constraint violations
    logger.info(
        f"Weights violate {len(non_turnover_violations)} hard constraints. "
        f"Invoking repair."
    )
    
    result = repair_weights(
        prev_weights=prev_weights,
        Sigma=Sigma,
        settings=settings,
        scenario_returns=scenario_returns,
        reference_weights=weights,
    )
    
    diagnostics["repaired"] = True
    diagnostics["repair_success"] = result.success
    diagnostics["repair_solver"] = result.solver_used
    diagnostics["repair_distance"] = result.projection_distance
    
    return result.weights, diagnostics
