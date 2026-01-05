"""
Single source of truth for constraint violation computation.

This module provides a unified function for computing constraint violations
that is used consistently across the optimizer, decision trace, and reports.

Key design decisions:
- All volatility calculations use the SAME scaling (weekly covariance, annualized target)
- Violation magnitudes are computed as (actual - limit) for inequality constraints
- Tolerance is applied consistently across all checks
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from loguru import logger


@dataclass
class ConstraintViolation:
    """
    Detailed violation information for a single constraint.
    
    Attributes:
        name: Constraint name.
        constraint_type: 'equality', 'inequality_upper', 'inequality_lower'.
        limit: Constraint limit/target.
        actual: Actual achieved value.
        violation: Violation amount (positive = violated, zero or negative = satisfied).
        violated: Whether the constraint is violated (beyond tolerance).
        is_binding: Whether constraint is binding (near limit but not violated).
        slack: Distance from limit (negative = inside, positive = violated).
    """
    name: str
    constraint_type: Literal["equality", "inequality_upper", "inequality_lower"]
    limit: float
    actual: float
    violation: float  # Positive means violated
    violated: bool
    is_binding: bool = False
    slack: float = 0.0


@dataclass 
class ConstraintViolationReport:
    """
    Complete constraint violation report for a portfolio.
    
    Attributes:
        violations: List of all constraint violations.
        total_violation: Sum of all positive violations.
        max_violation: Maximum single violation.
        n_violated: Number of violated constraints.
        n_binding: Number of binding constraints.
        all_satisfied: Whether all constraints are satisfied.
        turnover_slack_used: Amount of turnover slack used (if soft constraint).
    """
    violations: list[ConstraintViolation] = field(default_factory=list)
    total_violation: float = 0.0
    max_violation: float = 0.0
    n_violated: int = 0
    n_binding: int = 0
    all_satisfied: bool = True
    turnover_slack_used: float = 0.0  # Slack used by soft turnover constraint
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for logging."""
        return {
            "total_violation": self.total_violation,
            "max_violation": self.max_violation,
            "n_violated": self.n_violated,
            "n_binding": self.n_binding,
            "all_satisfied": self.all_satisfied,
            "turnover_slack_used": self.turnover_slack_used,
            "violations": [
                {
                    "name": v.name,
                    "type": v.constraint_type,
                    "limit": v.limit,
                    "actual": v.actual,
                    "violation": v.violation,
                    "violated": v.violated,
                    "is_binding": v.is_binding,
                }
                for v in self.violations
            ]
        }
    
    def to_vector(self) -> np.ndarray:
        """Return violations as a numpy array."""
        return np.array([v.violation for v in self.violations])


def compute_constraint_violations(
    weights: np.ndarray,
    covariance: np.ndarray,
    net_exposure_target: float = 1.0,
    gross_leverage_max: float = 1.5,
    weight_min: float = 0.0,
    weight_max: float = 0.6,
    volatility_target_annual: float = 0.15,
    prev_weights: np.ndarray | None = None,
    turnover_max: float = 0.5,
    scenario_returns: np.ndarray | None = None,
    scenario_floor: float = -0.10,
    tolerance: float = 1e-4,
    binding_threshold: float = 1e-3,
    turnover_slack_used: float = 0.0,  # Slack used by soft turnover constraint
) -> ConstraintViolationReport:
    """
    Compute constraint violations for a portfolio.
    
    This is the SINGLE SOURCE OF TRUTH for constraint checking.
    All volatility calculations use weekly covariance and annualized targets
    with consistent sqrt(52) scaling.
    
    Args:
        weights: Portfolio weights array.
        covariance: WEEKLY covariance matrix.
        net_exposure_target: Target net exposure (sum of weights).
        gross_leverage_max: Maximum gross leverage (sum of |weights|).
        weight_min: Minimum weight per asset.
        weight_max: Maximum weight per asset.
        volatility_target_annual: ANNUALIZED volatility target.
        prev_weights: Previous weights for turnover calculation.
        turnover_max: Maximum turnover (sum of |delta weights|).
        scenario_returns: Stress scenario returns matrix (k x n).
        scenario_floor: Minimum allowed scenario return.
        tolerance: Tolerance for constraint satisfaction.
        binding_threshold: Threshold for considering constraint as binding.
        turnover_slack_used: Amount of slack used by soft turnover constraint.
            This is recorded but NOT treated as a violation.
        
    Returns:
        ConstraintViolationReport with all violations.
    """
    violations = []
    
    # 1. Net exposure: sum(w) == target
    net_exposure = float(np.sum(weights))
    net_exp_violation = abs(net_exposure - net_exposure_target)
    violations.append(ConstraintViolation(
        name="net_exposure",
        constraint_type="equality",
        limit=net_exposure_target,
        actual=net_exposure,
        violation=net_exp_violation,
        violated=net_exp_violation > tolerance,
        is_binding=True,  # Equality constraints are always binding
        slack=0.0,
    ))
    
    # 2. Gross leverage: sum(|w|) <= L_max
    gross_leverage = float(np.sum(np.abs(weights)))
    leverage_slack = gross_leverage_max - gross_leverage
    leverage_violation = max(0.0, -leverage_slack)
    violations.append(ConstraintViolation(
        name="gross_leverage",
        constraint_type="inequality_upper",
        limit=gross_leverage_max,
        actual=gross_leverage,
        violation=leverage_violation,
        violated=leverage_violation > tolerance,
        is_binding=leverage_slack < binding_threshold,
        slack=leverage_slack,
    ))
    
    # 3. Position lower bounds: w_i >= w_min
    min_weight = float(np.min(weights))
    min_bound_slack = min_weight - weight_min
    min_bound_violation = max(0.0, -min_bound_slack)
    violations.append(ConstraintViolation(
        name="weight_min",
        constraint_type="inequality_lower",
        limit=weight_min,
        actual=min_weight,
        violation=min_bound_violation,
        violated=min_bound_violation > tolerance,
        is_binding=abs(min_bound_slack) < binding_threshold,
        slack=min_bound_slack,
    ))
    
    # 4. Position upper bounds: w_i <= w_max
    max_weight = float(np.max(weights))
    max_bound_slack = weight_max - max_weight
    max_bound_violation = max(0.0, -max_bound_slack)
    violations.append(ConstraintViolation(
        name="weight_max",
        constraint_type="inequality_upper",
        limit=weight_max,
        actual=max_weight,
        violation=max_bound_violation,
        violated=max_bound_violation > tolerance,
        is_binding=abs(max_bound_slack) < binding_threshold,
        slack=max_bound_slack,
    ))
    
    # 5. Volatility: sqrt(w' Sigma w) * sqrt(52) <= vol_target_annual
    # IMPORTANT: Covariance is WEEKLY, target is ANNUAL
    weekly_variance = float(weights @ covariance @ weights)
    weekly_vol = np.sqrt(max(0.0, weekly_variance))
    annual_vol = weekly_vol * np.sqrt(52)
    vol_slack = volatility_target_annual - annual_vol
    vol_violation = max(0.0, -vol_slack)
    violations.append(ConstraintViolation(
        name="volatility",
        constraint_type="inequality_upper",
        limit=volatility_target_annual,
        actual=annual_vol,
        violation=vol_violation,
        violated=vol_violation > tolerance,
        is_binding=abs(vol_slack) < binding_threshold,
        slack=vol_slack,
    ))
    
    # 6. Turnover: sum(|w - w_prev|) <= tau_max
    if prev_weights is not None:
        turnover = float(np.sum(np.abs(weights - prev_weights)))
        turnover_slack = turnover_max - turnover
        turnover_violation = max(0.0, -turnover_slack)
        violations.append(ConstraintViolation(
            name="turnover",
            constraint_type="inequality_upper",
            limit=turnover_max,
            actual=turnover,
            violation=turnover_violation,
            violated=turnover_violation > tolerance,
            is_binding=abs(turnover_slack) < binding_threshold,
            slack=turnover_slack,
        ))
    
    # 7. Scenario floor: r_s @ w >= floor for all scenarios
    if scenario_returns is not None and len(scenario_returns) > 0:
        scenario_rets = scenario_returns @ weights
        worst_return = float(np.min(scenario_rets))
        floor_slack = worst_return - scenario_floor
        floor_violation = max(0.0, -floor_slack)
        violations.append(ConstraintViolation(
            name="scenario_floor",
            constraint_type="inequality_lower",
            limit=scenario_floor,
            actual=worst_return,
            violation=floor_violation,
            violated=floor_violation > tolerance,
            is_binding=abs(floor_slack) < binding_threshold,
            slack=floor_slack,
        ))
    
    # Aggregate report
    total_violation = sum(v.violation for v in violations)
    max_violation = max(v.violation for v in violations) if violations else 0.0
    n_violated = sum(1 for v in violations if v.violated)
    n_binding = sum(1 for v in violations if v.is_binding)
    all_satisfied = n_violated == 0
    
    return ConstraintViolationReport(
        violations=violations,
        total_violation=total_violation,
        max_violation=max_violation,
        n_violated=n_violated,
        n_binding=n_binding,
        all_satisfied=all_satisfied,
        turnover_slack_used=turnover_slack_used,  # Record slack (not a violation)
    )


def compute_constraint_violations_from_settings(
    weights: np.ndarray,
    covariance: np.ndarray,
    settings: Any,
    prev_weights: np.ndarray | None = None,
    scenario_returns: np.ndarray | None = None,
    tolerance: float = 1e-4,
    turnover_slack_used: float = 0.0,
) -> ConstraintViolationReport:
    """
    Compute constraint violations using settings object.
    
    Convenience wrapper that extracts constraint parameters from settings.
    
    Args:
        weights: Portfolio weights.
        covariance: WEEKLY covariance matrix.
        settings: Settings object with constraints configuration.
        prev_weights: Previous weights.
        scenario_returns: Stress scenario returns.
        tolerance: Tolerance for violations.
        turnover_slack_used: Amount of slack used by soft turnover constraint.
        
    Returns:
        ConstraintViolationReport.
    """
    constraints = settings.constraints
    w_min, w_max = constraints.get_weight_bounds()
    
    return compute_constraint_violations(
        weights=weights,
        covariance=covariance,
        net_exposure_target=constraints.net_exposure,
        gross_leverage_max=constraints.gross_leverage_max,
        weight_min=w_min,
        weight_max=w_max,
        volatility_target_annual=constraints.volatility_target_annual,
        prev_weights=prev_weights,
        turnover_max=constraints.turnover_max,
        scenario_returns=scenario_returns,
        scenario_floor=constraints.scenario_floor,
        tolerance=tolerance,
        turnover_slack_used=turnover_slack_used,
    )


# =============================================================================
# TESTS
# =============================================================================

if __name__ == "__main__":
    import numpy as np
    
    # Test with valid portfolio
    n = 5
    weights = np.ones(n) / n  # Equal weight
    Sigma = np.eye(n) * 0.02**2  # 2% weekly vol per asset
    
    report = compute_constraint_violations(
        weights=weights,
        covariance=Sigma,
        net_exposure_target=1.0,
        gross_leverage_max=1.5,
        weight_min=0.0,
        weight_max=0.6,
        volatility_target_annual=0.15,
    )
    
    print("=" * 60)
    print("CONSTRAINT VIOLATION TEST - Valid Portfolio")
    print("=" * 60)
    print(f"Weights: {weights}")
    print(f"Total violation: {report.total_violation:.6f}")
    print(f"Max violation: {report.max_violation:.6f}")
    print(f"All satisfied: {report.all_satisfied}")
    print()
    
    for v in report.violations:
        status = "VIOLATED" if v.violated else ("BINDING" if v.is_binding else "OK")
        print(f"  {v.name:20s}: actual={v.actual:.4f}, limit={v.limit:.4f}, violation={v.violation:.6f} [{status}]")
    
    print()
    
    # Test with violated portfolio
    bad_weights = np.array([0.7, 0.3, 0.0, 0.0, 0.0])  # Violates max weight
    bad_report = compute_constraint_violations(
        weights=bad_weights,
        covariance=Sigma,
        net_exposure_target=1.0,
        gross_leverage_max=1.5,
        weight_min=0.0,
        weight_max=0.6,
        volatility_target_annual=0.15,
    )
    
    print("=" * 60)
    print("CONSTRAINT VIOLATION TEST - Violated Portfolio")
    print("=" * 60)
    print(f"Weights: {bad_weights}")
    print(f"Total violation: {bad_report.total_violation:.6f}")
    print(f"Max violation: {bad_report.max_violation:.6f}")
    print(f"All satisfied: {bad_report.all_satisfied}")
    print()
    
    for v in bad_report.violations:
        status = "VIOLATED" if v.violated else ("BINDING" if v.is_binding else "OK")
        print(f"  {v.name:20s}: actual={v.actual:.4f}, limit={v.limit:.4f}, violation={v.violation:.6f} [{status}]")
    
    print()
    print("Tests passed!" if not report.all_satisfied == False else "")
