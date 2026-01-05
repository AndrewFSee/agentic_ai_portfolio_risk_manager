"""
Sanity checks and assertions for portfolio pipeline validation.

These checks are minimal invariant assertions to ensure correctness.
They do NOT add new features, only validate existing outputs.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from loguru import logger


@dataclass
class SanityCheckResult:
    """Result of a sanity check."""
    
    name: str
    passed: bool
    message: str
    details: dict[str, Any] = field(default_factory=dict)


class SignalSanityChecker:
    """
    Sanity checks for signal outputs.
    
    Validates:
    - mu is finite and not all zeros
    - mu is not identical across assets (no degenerate signal)
    - sigma_model is positive and non-zero
    """
    
    @staticmethod
    def check_mu_finite(mu: np.ndarray) -> SanityCheckResult:
        """Assert mu is finite (no NaN or Inf)."""
        is_finite = np.all(np.isfinite(mu))
        return SanityCheckResult(
            name="mu_finite",
            passed=is_finite,
            message="mu is finite" if is_finite else f"mu contains non-finite values: {mu}",
            details={"mu": mu.tolist(), "is_finite": bool(is_finite)},
        )
    
    @staticmethod
    def check_mu_not_all_zero(mu: np.ndarray, tolerance: float = 1e-10) -> SanityCheckResult:
        """Assert mu is not all zeros (model is producing signal)."""
        all_zero = np.all(np.abs(mu) < tolerance)
        return SanityCheckResult(
            name="mu_not_all_zero",
            passed=not all_zero,
            message="mu has non-zero values" if not all_zero else "mu is all zeros - no signal",
            details={"mu": mu.tolist(), "max_abs": float(np.max(np.abs(mu)))},
        )
    
    @staticmethod
    def check_mu_not_identical(mu: np.ndarray, tolerance: float = 1e-10) -> SanityCheckResult:
        """Assert mu is not identical across assets (differentiated signal)."""
        mu_range = np.max(mu) - np.min(mu)
        is_identical = mu_range < tolerance
        return SanityCheckResult(
            name="mu_not_identical",
            passed=not is_identical,
            message="mu varies across assets" if not is_identical else "mu is identical across all assets",
            details={"mu": mu.tolist(), "range": float(mu_range)},
        )
    
    @staticmethod
    def check_sigma_positive(sigma: np.ndarray, tolerance: float = 1e-12) -> SanityCheckResult:
        """Assert sigma_model is positive and non-zero."""
        all_positive = np.all(sigma > tolerance)
        return SanityCheckResult(
            name="sigma_positive",
            passed=all_positive,
            message="sigma is positive" if all_positive else f"sigma has non-positive values: {sigma}",
            details={"sigma": sigma.tolist(), "min": float(np.min(sigma))},
        )
    
    @classmethod
    def run_all(
        cls,
        mu: np.ndarray,
        sigma: np.ndarray,
        raise_on_fail: bool = False,
    ) -> list[SanityCheckResult]:
        """
        Run all signal sanity checks.
        
        Args:
            mu: Expected returns array.
            sigma: Model uncertainty array.
            raise_on_fail: If True, raise AssertionError on any failure.
            
        Returns:
            List of check results.
        """
        results = [
            cls.check_mu_finite(mu),
            cls.check_mu_not_all_zero(mu),
            cls.check_mu_not_identical(mu),
            cls.check_sigma_positive(sigma),
        ]
        
        for result in results:
            if not result.passed:
                logger.warning(f"Signal sanity check failed: {result.name} - {result.message}")
                if raise_on_fail:
                    raise AssertionError(f"Signal sanity check failed: {result.name} - {result.message}")
        
        return results
    
    @staticmethod
    def log_signal_stats(
        mu: np.ndarray,
        sigma: np.ndarray,
        date: str = "",
    ) -> None:
        """Log min/median/max of mu and sigma for a rebalance."""
        logger.info(
            f"[{date}] Signal stats: "
            f"mu=[{np.min(mu):.4f}, {np.median(mu):.4f}, {np.max(mu):.4f}] "
            f"sigma=[{np.min(sigma):.4f}, {np.median(sigma):.4f}, {np.max(sigma):.4f}]"
        )


class OptimizerSanityChecker:
    """
    Sanity checks for optimizer outputs.
    
    Validates that all constraints are satisfied post-solve.
    """
    
    @staticmethod
    def check_gross_leverage(
        weights: np.ndarray,
        max_gross: float,
        tolerance: float = 1e-4,
    ) -> SanityCheckResult:
        """Assert gross leverage <= max_gross."""
        gross_lev = np.sum(np.abs(weights))
        passed = gross_lev <= max_gross + tolerance
        return SanityCheckResult(
            name="gross_leverage",
            passed=passed,
            message=f"Gross leverage {gross_lev:.4f} <= {max_gross}" if passed else f"Gross leverage {gross_lev:.4f} > {max_gross}",
            details={"gross_leverage": float(gross_lev), "limit": max_gross},
        )
    
    @staticmethod
    def check_volatility(
        weights: np.ndarray,
        Sigma: np.ndarray,
        target_vol_annual: float,
        tolerance: float = 0.01,  # 1% tolerance
    ) -> SanityCheckResult:
        """Assert portfolio volatility <= target (within tolerance)."""
        weekly_vol = np.sqrt(weights @ Sigma @ weights)
        annual_vol = weekly_vol * np.sqrt(52)
        passed = annual_vol <= target_vol_annual + tolerance
        return SanityCheckResult(
            name="volatility",
            passed=passed,
            message=f"Vol {annual_vol:.2%} <= {target_vol_annual:.2%}" if passed else f"Vol {annual_vol:.2%} > {target_vol_annual:.2%}",
            details={"volatility_annual": float(annual_vol), "target": target_vol_annual},
        )
    
    @staticmethod
    def check_turnover(
        weights: np.ndarray,
        prev_weights: np.ndarray | None,
        max_turnover: float,
        tolerance: float = 1e-4,
    ) -> SanityCheckResult:
        """Assert turnover <= max_turnover."""
        if prev_weights is None:
            return SanityCheckResult(
                name="turnover",
                passed=True,
                message="No previous weights, skipping turnover check",
                details={},
            )
        
        turnover = np.sum(np.abs(weights - prev_weights))
        passed = turnover <= max_turnover + tolerance
        return SanityCheckResult(
            name="turnover",
            passed=passed,
            message=f"Turnover {turnover:.4f} <= {max_turnover}" if passed else f"Turnover {turnover:.4f} > {max_turnover}",
            details={"turnover": float(turnover), "limit": max_turnover},
        )
    
    @staticmethod
    def check_position_bounds(
        weights: np.ndarray,
        w_min: float,
        w_max: float,
        tolerance: float = 1e-4,
    ) -> SanityCheckResult:
        """Assert all weights within position bounds."""
        min_w = np.min(weights)
        max_w = np.max(weights)
        passed = (min_w >= w_min - tolerance) and (max_w <= w_max + tolerance)
        return SanityCheckResult(
            name="position_bounds",
            passed=passed,
            message=f"Weights in [{min_w:.4f}, {max_w:.4f}]" if passed else f"Weight bounds violated: [{min_w:.4f}, {max_w:.4f}]",
            details={"min_weight": float(min_w), "max_weight": float(max_w), "limit_min": w_min, "limit_max": w_max},
        )
    
    @staticmethod
    def check_net_exposure(
        weights: np.ndarray,
        target: float,
        tolerance: float = 1e-4,
    ) -> SanityCheckResult:
        """Assert net exposure equals target."""
        net_exp = np.sum(weights)
        passed = abs(net_exp - target) <= tolerance
        return SanityCheckResult(
            name="net_exposure",
            passed=passed,
            message=f"Net exposure {net_exp:.4f} == {target}" if passed else f"Net exposure {net_exp:.4f} != {target}",
            details={"net_exposure": float(net_exp), "target": target},
        )
    
    @classmethod
    def run_all(
        cls,
        weights: np.ndarray,
        Sigma: np.ndarray,
        config: Any,
        prev_weights: np.ndarray | None = None,
        raise_on_fail: bool = False,
    ) -> list[SanityCheckResult]:
        """
        Run all optimizer sanity checks.
        
        Args:
            weights: Portfolio weights.
            Sigma: Covariance matrix.
            config: ConstraintConfig.
            prev_weights: Previous weights (optional).
            raise_on_fail: If True, raise AssertionError on failure.
            
        Returns:
            List of check results.
        """
        w_min, w_max = config.get_weight_bounds()
        
        results = [
            cls.check_net_exposure(weights, config.net_exposure),
            cls.check_gross_leverage(weights, config.gross_leverage_max),
            cls.check_position_bounds(weights, w_min, w_max),
            cls.check_volatility(weights, Sigma, config.volatility_target_annual),
            cls.check_turnover(weights, prev_weights, config.turnover_max),
        ]
        
        for result in results:
            if not result.passed:
                logger.warning(f"Optimizer sanity check failed: {result.name} - {result.message}")
                if raise_on_fail:
                    raise AssertionError(f"Optimizer sanity check failed: {result.name} - {result.message}")
        
        return results


class StressSanityChecker:
    """
    Sanity checks for stress testing.
    
    Validates stress test execution and repair behavior.
    """
    
    @staticmethod
    def check_stress_test_ran(
        n_scenarios_tested: int,
    ) -> SanityCheckResult:
        """Assert stress test ran with scenarios."""
        passed = n_scenarios_tested > 0
        return SanityCheckResult(
            name="stress_test_ran",
            passed=passed,
            message=f"Tested {n_scenarios_tested} scenarios" if passed else "No stress scenarios tested",
            details={"n_scenarios": n_scenarios_tested},
        )
    
    @staticmethod
    def log_repair(
        original_weights: np.ndarray,
        repaired_weights: np.ndarray,
        tickers: list[str],
    ) -> None:
        """Log original vs repaired weights when repair occurs."""
        logger.info("Stress repair applied:")
        for i, ticker in enumerate(tickers):
            if abs(original_weights[i] - repaired_weights[i]) > 1e-6:
                logger.info(
                    f"  {ticker}: {original_weights[i]:.4f} -> {repaired_weights[i]:.4f}"
                )


@dataclass
class RebalanceDiagnostics:
    """
    Diagnostics for a single rebalance period.
    
    This is the structured output for the diagnostic artifact.
    """
    date: str
    weights: dict[str, float]
    expected_return: float
    expected_vol: float
    realized_return: float | None
    realized_vol: float | None
    gross_leverage: float
    max_stress_loss: float
    fallback_used: bool
    stress_scaled: bool
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for DataFrame creation."""
        row = {
            "date": self.date,
            "expected_return": self.expected_return,
            "expected_vol": self.expected_vol,
            "realized_return": self.realized_return,
            "realized_vol": self.realized_vol,
            "gross_leverage": self.gross_leverage,
            "max_stress_loss": self.max_stress_loss,
            "fallback_used": self.fallback_used,
            "stress_scaled": self.stress_scaled,
        }
        # Add individual weights
        for ticker, weight in self.weights.items():
            row[f"w_{ticker}"] = weight
        return row
    
    def log_summary(self) -> None:
        """Log structured summary line for this rebalance."""
        flags = []
        if self.fallback_used:
            flags.append("FALLBACK")
        if self.stress_scaled:
            flags.append("SCALED")
        flag_str = ",".join(flags) if flags else "OK"
        
        logger.info(
            f"[{self.date}] "
            f"gross={self.gross_leverage:.2f} | "
            f"exp_vol={self.expected_vol:.2%} | "
            f"stress={self.max_stress_loss:.2%} | "
            f"flags={flag_str}"
        )
