"""
Portfolio optimizer module.

Uses CVXPY for constrained optimization of portfolio weights.
"""

from src.optimizer.constraints import ConstraintBuilder, ConstraintBuildResult
from src.optimizer.objective import ObjectiveBuilder
from src.optimizer.solve import PortfolioOptimizer, OptimizationResult
from src.optimizer.repair import repair_weights, RepairResult, check_and_repair_renormalization
from src.optimizer.constraint_checker import (
    compute_constraint_violations,
    compute_constraint_violations_from_settings,
    ConstraintViolation,
    ConstraintViolationReport,
)

__all__ = [
    "ConstraintBuilder",
    "ConstraintBuildResult",
    "ObjectiveBuilder",
    "PortfolioOptimizer",
    "OptimizationResult",
    "repair_weights",
    "RepairResult",
    "check_and_repair_renormalization",
    "compute_constraint_violations",
    "compute_constraint_violations_from_settings",
    "ConstraintViolation",
    "ConstraintViolationReport",
]
