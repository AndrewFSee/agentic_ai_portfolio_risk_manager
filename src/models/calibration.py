"""
Sigma calibration for model uncertainty estimates.

Calibrates model-predicted sigma values using validation residuals to ensure
that predicted uncertainties match observed forecast errors.

CALIBRATION MATH:
Given validation predictions (mu_val, sigma_val) and actuals y_val:
1. Compute residuals: r = y_val - mu_val
2. Compute RMS residual: rms_r = sqrt(mean(r^2))
3. Compute RMS predicted sigma: rms_sigma = sqrt(mean(sigma_val^2))
4. Scale factor: s = rms_r / rms_sigma
5. Calibrated sigma: sigma_cal = clip(s * sigma, sigma_floor, sigma_cap)

A well-calibrated model should have s ≈ 1.0. If s > 1, the model is
overconfident; if s < 1, the model is underconfident.

See docs/evaluation.md for detailed rationale.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as np
from loguru import logger

if TYPE_CHECKING:
    from src.config import CalibrationConfig


@dataclass
class CalibrationResult:
    """
    Result of sigma calibration for one model/asset.
    
    Attributes:
        model_name: Name of the model.
        asset: Asset ticker (if per-asset calibration).
        scale_factor: Multiplicative factor applied to raw sigma.
        rms_residual: RMS of validation residuals.
        rms_predicted_sigma: RMS of predicted sigmas on validation.
        n_samples: Number of validation samples used.
        was_clipped: Whether the scale factor was clipped.
    """
    model_name: str
    asset: str | None = None
    scale_factor: float = 1.0
    rms_residual: float = 0.0
    rms_predicted_sigma: float = 0.0
    n_samples: int = 0
    was_clipped: bool = False


@dataclass
class CalibratorState:
    """
    Stores calibration factors for all models/assets.
    
    This is saved per rebalance and logged for diagnostics.
    """
    calibration_results: dict[str, dict[str, CalibrationResult]] = field(
        default_factory=dict
    )  # {model_name: {asset: CalibrationResult}}
    
    def get_factor(self, model_name: str, asset: str | None = None) -> float:
        """Get calibration factor for a model/asset."""
        if model_name not in self.calibration_results:
            return 1.0
        
        model_results = self.calibration_results[model_name]
        
        if asset is not None and asset in model_results:
            return model_results[asset].scale_factor
        
        # Return average factor across assets if specific not found
        if model_results:
            return float(np.mean([r.scale_factor for r in model_results.values()]))
        
        return 1.0
    
    def to_summary_dict(self) -> dict[str, dict[str, float]]:
        """Convert to a simple summary dict for logging."""
        summary = {}
        for model_name, asset_results in self.calibration_results.items():
            summary[model_name] = {
                asset: result.scale_factor
                for asset, result in asset_results.items()
            }
        return summary


class SigmaCalibrator:
    """
    Calibrates model sigma predictions using validation data.
    
    The calibrator adjusts predicted uncertainties so that they better match
    observed forecast errors. This is critical for proper position sizing
    in the optimizer, where positions are inversely proportional to sigma.
    
    DESIGN PRINCIPLES:
    1. Per-model, per-asset calibration for heterogeneous error structures
    2. Robust to outliers via RMS matching (not mean matching)
    3. Floor and cap to prevent extreme positions
    4. Stateless computation - call calibrate() fresh each rebalance
    
    Attributes:
        sigma_floor: Minimum allowed calibrated sigma.
        sigma_cap: Maximum allowed calibrated sigma.
        method: Calibration method ('rms_match' or 'std_match').
    """
    
    EPS = 1e-10  # Numerical stability
    
    def __init__(
        self,
        sigma_floor: float = 1e-3,
        sigma_cap: float = 0.10,
        method: Literal["rms_match", "std_match"] = "rms_match",
    ) -> None:
        """
        Initialize the calibrator.
        
        Args:
            sigma_floor: Minimum sigma after calibration.
            sigma_cap: Maximum sigma after calibration.
            method: 'rms_match' matches RMS residual to RMS sigma;
                   'std_match' matches std(residual) to mean(sigma).
        """
        self.sigma_floor = sigma_floor
        self.sigma_cap = sigma_cap
        self.method = method
    
    def calibrate(
        self,
        y_val: np.ndarray,
        mu_val: np.ndarray,
        sigma_val: np.ndarray,
        model_name: str = "model",
        asset: str | None = None,
    ) -> CalibrationResult:
        """
        Compute calibration factor from validation data.
        
        Args:
            y_val: Actual returns on validation set (n_samples,).
            mu_val: Predicted returns on validation set (n_samples,).
            sigma_val: Predicted sigmas on validation set (n_samples,).
            model_name: Name of the model (for logging).
            asset: Asset ticker (optional, for per-asset calibration).
            
        Returns:
            CalibrationResult with computed scale factor and diagnostics.
        """
        # Input validation
        y_val = np.asarray(y_val).flatten()
        mu_val = np.asarray(mu_val).flatten()
        sigma_val = np.asarray(sigma_val).flatten()
        
        n_samples = len(y_val)
        
        # Handle edge cases
        if n_samples < 3:
            logger.warning(
                f"Insufficient validation samples for {model_name}/{asset}: "
                f"{n_samples} < 3. Using scale_factor=1.0"
            )
            return CalibrationResult(
                model_name=model_name,
                asset=asset,
                scale_factor=1.0,
                n_samples=n_samples,
            )
        
        # Compute residuals
        residuals = y_val - mu_val
        
        # Handle constant returns (zero variance)
        if np.std(residuals) < self.EPS:
            logger.warning(
                f"Near-constant residuals for {model_name}/{asset}. "
                "Using scale_factor=1.0"
            )
            return CalibrationResult(
                model_name=model_name,
                asset=asset,
                scale_factor=1.0,
                rms_residual=0.0,
                rms_predicted_sigma=float(np.sqrt(np.mean(sigma_val**2))),
                n_samples=n_samples,
            )
        
        # Handle near-zero predicted sigma
        if np.mean(sigma_val) < self.EPS:
            logger.warning(
                f"Near-zero predicted sigma for {model_name}/{asset}. "
                f"Using scale_factor=1.0"
            )
            return CalibrationResult(
                model_name=model_name,
                asset=asset,
                scale_factor=1.0,
                rms_residual=float(np.sqrt(np.mean(residuals**2))),
                rms_predicted_sigma=0.0,
                n_samples=n_samples,
            )
        
        # Compute scale factor based on method
        if self.method == "rms_match":
            rms_residual = float(np.sqrt(np.mean(residuals**2)))
            rms_sigma = float(np.sqrt(np.mean(sigma_val**2)))
            scale_factor = rms_residual / (rms_sigma + self.EPS)
        else:  # std_match
            std_residual = float(np.std(residuals))
            mean_sigma = float(np.mean(sigma_val))
            scale_factor = std_residual / (mean_sigma + self.EPS)
            rms_residual = std_residual
            rms_sigma = mean_sigma
        
        # Clip extreme scale factors
        was_clipped = False
        if scale_factor < 0.1:
            logger.debug(
                f"Clipping scale_factor {scale_factor:.3f} -> 0.1 for {model_name}/{asset}"
            )
            scale_factor = 0.1
            was_clipped = True
        elif scale_factor > 10.0:
            logger.debug(
                f"Clipping scale_factor {scale_factor:.3f} -> 10.0 for {model_name}/{asset}"
            )
            scale_factor = 10.0
            was_clipped = True
        
        logger.debug(
            f"Calibration {model_name}/{asset}: "
            f"scale_factor={scale_factor:.3f}, "
            f"rms_residual={rms_residual:.4f}, "
            f"rms_sigma={rms_sigma:.4f}, "
            f"n={n_samples}"
        )
        
        return CalibrationResult(
            model_name=model_name,
            asset=asset,
            scale_factor=scale_factor,
            rms_residual=rms_residual,
            rms_predicted_sigma=rms_sigma,
            n_samples=n_samples,
            was_clipped=was_clipped,
        )
    
    def apply_calibration(
        self,
        sigma_raw: float | np.ndarray,
        scale_factor: float,
    ) -> float | np.ndarray:
        """
        Apply calibration to raw sigma values.
        
        Args:
            sigma_raw: Raw predicted sigma(s).
            scale_factor: Calibration scale factor.
            
        Returns:
            Calibrated sigma(s), clipped to [sigma_floor, sigma_cap].
        """
        sigma_cal = scale_factor * sigma_raw
        return np.clip(sigma_cal, self.sigma_floor, self.sigma_cap)
    
    def calibrate_all_models(
        self,
        validation_data: dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]],
    ) -> CalibratorState:
        """
        Calibrate all models for all assets.
        
        Args:
            validation_data: Nested dict {model_name: {asset: (y_val, mu_val, sigma_val)}}.
            
        Returns:
            CalibratorState with all calibration results.
        """
        state = CalibratorState()
        
        for model_name, asset_data in validation_data.items():
            state.calibration_results[model_name] = {}
            
            for asset, (y_val, mu_val, sigma_val) in asset_data.items():
                result = self.calibrate(
                    y_val=y_val,
                    mu_val=mu_val,
                    sigma_val=sigma_val,
                    model_name=model_name,
                    asset=asset,
                )
                state.calibration_results[model_name][asset] = result
        
        return state


def create_calibrator_from_config(config: CalibrationConfig) -> SigmaCalibrator:
    """
    Factory function to create a SigmaCalibrator from config.
    
    Args:
        config: CalibrationConfig from settings.
        
    Returns:
        Configured SigmaCalibrator instance.
    """
    return SigmaCalibrator(
        sigma_floor=config.sigma_floor,
        sigma_cap=config.sigma_cap,
        method=config.method,
    )
