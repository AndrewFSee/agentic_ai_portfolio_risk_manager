"""
Unit tests for sigma calibration.

Tests the SigmaCalibrator class for edge cases:
- Tiny validation set
- Near-zero predicted sigma
- Constant returns
- Scale factor clipping
- RMS vs std matching methods
"""

import numpy as np
import pytest

from src.models.calibration import (
    SigmaCalibrator,
    CalibrationResult,
    CalibratorState,
)


# ===== Fixtures =====


@pytest.fixture
def calibrator() -> SigmaCalibrator:
    """Create a standard calibrator."""
    return SigmaCalibrator(
        sigma_floor=1e-3,
        sigma_cap=0.10,
        method="rms_match",
    )


@pytest.fixture
def std_calibrator() -> SigmaCalibrator:
    """Create a std_match calibrator."""
    return SigmaCalibrator(
        sigma_floor=1e-3,
        sigma_cap=0.10,
        method="std_match",
    )


# ===== Basic Functionality Tests =====


class TestBasicCalibration:
    """Tests for basic calibration functionality."""

    def test_calibrator_init(self, calibrator: SigmaCalibrator) -> None:
        """Calibrator initializes with correct parameters."""
        assert calibrator.sigma_floor == 1e-3
        assert calibrator.sigma_cap == 0.10
        assert calibrator.method == "rms_match"

    def test_calibrate_returns_result(self, calibrator: SigmaCalibrator) -> None:
        """Calibration returns a CalibrationResult."""
        y_val = np.array([0.01, 0.02, -0.01, 0.015, 0.005])
        mu_val = np.array([0.008, 0.018, -0.005, 0.012, 0.003])
        sigma_val = np.array([0.01, 0.01, 0.01, 0.01, 0.01])
        
        result = calibrator.calibrate(y_val, mu_val, sigma_val, "model", "SPY")
        
        assert isinstance(result, CalibrationResult)
        assert result.model_name == "model"
        assert result.asset == "SPY"

    def test_scale_factor_is_positive(self, calibrator: SigmaCalibrator) -> None:
        """Scale factor is always positive."""
        y_val = np.array([0.01, 0.02, -0.01, 0.015, 0.005])
        mu_val = np.array([0.008, 0.018, -0.005, 0.012, 0.003])
        sigma_val = np.array([0.01, 0.01, 0.01, 0.01, 0.01])
        
        result = calibrator.calibrate(y_val, mu_val, sigma_val)
        
        assert result.scale_factor > 0

    def test_perfect_calibration_scale_near_one(self, calibrator: SigmaCalibrator) -> None:
        """Well-calibrated model has scale factor near 1.0."""
        np.random.seed(42)
        n = 100
        
        # True sigma = 0.02
        true_sigma = 0.02
        mu_val = np.zeros(n)
        y_val = mu_val + np.random.randn(n) * true_sigma
        sigma_val = np.full(n, true_sigma)
        
        result = calibrator.calibrate(y_val, mu_val, sigma_val)
        
        # Scale factor should be close to 1.0 for well-calibrated model
        assert 0.8 < result.scale_factor < 1.2


class TestOverconfidentModel:
    """Tests for overconfident models (need upward calibration)."""

    def test_overconfident_scale_greater_than_one(
        self, calibrator: SigmaCalibrator
    ) -> None:
        """Overconfident model (sigma too small) gets scale > 1."""
        np.random.seed(42)
        n = 100
        
        # True noise is large, but model predicts small sigma
        true_sigma = 0.04
        predicted_sigma = 0.01  # Model is overconfident
        
        mu_val = np.zeros(n)
        y_val = mu_val + np.random.randn(n) * true_sigma
        sigma_val = np.full(n, predicted_sigma)
        
        result = calibrator.calibrate(y_val, mu_val, sigma_val)
        
        # Scale factor should be > 1 to correct overconfidence
        assert result.scale_factor > 1.5  # Should be around 4


class TestUnderconfidentModel:
    """Tests for underconfident models (need downward calibration)."""

    def test_underconfident_scale_less_than_one(
        self, calibrator: SigmaCalibrator
    ) -> None:
        """Underconfident model (sigma too large) gets scale < 1."""
        np.random.seed(42)
        n = 100
        
        # True noise is small, but model predicts large sigma
        true_sigma = 0.01
        predicted_sigma = 0.05  # Model is underconfident
        
        mu_val = np.zeros(n)
        y_val = mu_val + np.random.randn(n) * true_sigma
        sigma_val = np.full(n, predicted_sigma)
        
        result = calibrator.calibrate(y_val, mu_val, sigma_val)
        
        # Scale factor should be < 1 to correct underconfidence
        assert result.scale_factor < 0.5


# ===== Edge Case Tests =====


class TestTinyValidationSet:
    """Tests for tiny validation sets."""

    def test_too_few_samples_returns_default(
        self, calibrator: SigmaCalibrator
    ) -> None:
        """With < 3 samples, return scale_factor=1.0."""
        y_val = np.array([0.01, 0.02])  # Only 2 samples
        mu_val = np.array([0.008, 0.018])
        sigma_val = np.array([0.01, 0.01])
        
        result = calibrator.calibrate(y_val, mu_val, sigma_val)
        
        assert result.scale_factor == 1.0
        assert result.n_samples == 2

    def test_single_sample_returns_default(
        self, calibrator: SigmaCalibrator
    ) -> None:
        """Single sample returns scale_factor=1.0."""
        result = calibrator.calibrate(
            np.array([0.01]),
            np.array([0.008]),
            np.array([0.01]),
        )
        
        assert result.scale_factor == 1.0

    def test_empty_arrays_returns_default(
        self, calibrator: SigmaCalibrator
    ) -> None:
        """Empty arrays return scale_factor=1.0."""
        result = calibrator.calibrate(
            np.array([]),
            np.array([]),
            np.array([]),
        )
        
        assert result.scale_factor == 1.0
        assert result.n_samples == 0


class TestNearZeroSigma:
    """Tests for near-zero predicted sigma."""

    def test_near_zero_sigma_returns_default(
        self, calibrator: SigmaCalibrator
    ) -> None:
        """Near-zero predicted sigma returns scale_factor=1.0."""
        y_val = np.array([0.01, 0.02, -0.01, 0.015, 0.005])
        mu_val = np.array([0.008, 0.018, -0.005, 0.012, 0.003])
        sigma_val = np.array([1e-15, 1e-15, 1e-15, 1e-15, 1e-15])  # Tiny sigma
        
        result = calibrator.calibrate(y_val, mu_val, sigma_val)
        
        assert result.scale_factor == 1.0

    def test_zero_sigma_returns_default(
        self, calibrator: SigmaCalibrator
    ) -> None:
        """Zero predicted sigma returns scale_factor=1.0."""
        y_val = np.array([0.01, 0.02, -0.01])
        mu_val = np.array([0.008, 0.018, -0.005])
        sigma_val = np.zeros(3)
        
        result = calibrator.calibrate(y_val, mu_val, sigma_val)
        
        assert result.scale_factor == 1.0


class TestConstantReturns:
    """Tests for constant returns (zero variance)."""

    def test_constant_returns_returns_default(
        self, calibrator: SigmaCalibrator
    ) -> None:
        """Constant returns (zero residual variance) returns scale_factor=1.0."""
        y_val = np.array([0.01, 0.01, 0.01, 0.01, 0.01])  # Constant
        mu_val = np.array([0.01, 0.01, 0.01, 0.01, 0.01])  # Perfect predictions
        sigma_val = np.array([0.02, 0.02, 0.02, 0.02, 0.02])
        
        result = calibrator.calibrate(y_val, mu_val, sigma_val)
        
        # Residuals are all zero, so we should get default
        assert result.scale_factor == 1.0
        assert result.rms_residual == 0.0

    def test_near_constant_returns_returns_default(
        self, calibrator: SigmaCalibrator
    ) -> None:
        """Near-constant returns returns scale_factor=1.0."""
        y_val = np.array([0.01, 0.01, 0.01, 0.01, 0.01 + 1e-15])
        mu_val = np.array([0.01, 0.01, 0.01, 0.01, 0.01])
        sigma_val = np.array([0.02, 0.02, 0.02, 0.02, 0.02])
        
        result = calibrator.calibrate(y_val, mu_val, sigma_val)
        
        assert result.scale_factor == 1.0


# ===== Scale Factor Clipping Tests =====


class TestScaleFactorClipping:
    """Tests for scale factor clipping."""

    def test_extreme_scale_factor_clipped_high(
        self, calibrator: SigmaCalibrator
    ) -> None:
        """Extreme scale factors are clipped to 10.0."""
        np.random.seed(42)
        n = 100
        
        # Huge residuals, tiny predicted sigma
        y_val = np.random.randn(n) * 10.0  # Huge noise
        mu_val = np.zeros(n)
        sigma_val = np.full(n, 0.001)  # Tiny predicted sigma
        
        result = calibrator.calibrate(y_val, mu_val, sigma_val)
        
        assert result.scale_factor <= 10.0
        assert result.was_clipped

    def test_extreme_scale_factor_clipped_low(
        self, calibrator: SigmaCalibrator
    ) -> None:
        """Extreme low scale factors are clipped to 0.1."""
        np.random.seed(42)
        n = 100
        
        # Tiny residuals, huge predicted sigma
        y_val = np.random.randn(n) * 0.0001  # Tiny noise
        mu_val = np.zeros(n)
        sigma_val = np.full(n, 10.0)  # Huge predicted sigma
        
        result = calibrator.calibrate(y_val, mu_val, sigma_val)
        
        assert result.scale_factor >= 0.1
        assert result.was_clipped


# ===== Apply Calibration Tests =====


class TestApplyCalibration:
    """Tests for applying calibration to raw sigma."""

    def test_apply_calibration_multiplies(
        self, calibrator: SigmaCalibrator
    ) -> None:
        """Apply calibration multiplies sigma by scale factor."""
        raw_sigma = 0.02
        scale_factor = 2.0
        
        calibrated = calibrator.apply_calibration(raw_sigma, scale_factor)
        
        assert calibrated == pytest.approx(0.04, rel=1e-6)

    def test_apply_calibration_respects_floor(
        self, calibrator: SigmaCalibrator
    ) -> None:
        """Applied calibration respects sigma floor."""
        raw_sigma = 0.0001
        scale_factor = 0.1
        
        calibrated = calibrator.apply_calibration(raw_sigma, scale_factor)
        
        assert calibrated >= calibrator.sigma_floor

    def test_apply_calibration_respects_cap(
        self, calibrator: SigmaCalibrator
    ) -> None:
        """Applied calibration respects sigma cap."""
        raw_sigma = 0.5
        scale_factor = 5.0
        
        calibrated = calibrator.apply_calibration(raw_sigma, scale_factor)
        
        assert calibrated <= calibrator.sigma_cap

    def test_apply_calibration_vectorized(
        self, calibrator: SigmaCalibrator
    ) -> None:
        """Apply calibration works on arrays."""
        raw_sigmas = np.array([0.01, 0.02, 0.03])
        scale_factor = 2.0
        
        calibrated = calibrator.apply_calibration(raw_sigmas, scale_factor)
        
        assert isinstance(calibrated, np.ndarray)
        assert len(calibrated) == 3


# ===== Method Comparison Tests =====


class TestMethodComparison:
    """Tests comparing rms_match vs std_match methods."""

    def test_rms_match_uses_rms(self, calibrator: SigmaCalibrator) -> None:
        """RMS match uses RMS residual / RMS sigma."""
        np.random.seed(42)
        n = 50
        
        y_val = np.random.randn(n) * 0.02
        mu_val = np.zeros(n)
        sigma_val = np.full(n, 0.01)
        
        result = calibrator.calibrate(y_val, mu_val, sigma_val)
        
        # Verify RMS values are computed
        assert result.rms_residual > 0
        assert result.rms_predicted_sigma == pytest.approx(0.01, rel=1e-6)

    def test_std_match_uses_std(self, std_calibrator: SigmaCalibrator) -> None:
        """Std match uses std(residual) / mean(sigma)."""
        np.random.seed(42)
        n = 50
        
        y_val = np.random.randn(n) * 0.02
        mu_val = np.zeros(n)
        sigma_val = np.full(n, 0.01)
        
        result = std_calibrator.calibrate(y_val, mu_val, sigma_val)
        
        # Should still produce valid result
        assert result.scale_factor > 0
        assert result.n_samples == n
        # For std_match, rms_residual stores std(residual) and rms_predicted_sigma stores mean(sigma)
        assert result.rms_residual > 0
        assert result.rms_predicted_sigma == pytest.approx(0.01, rel=1e-6)  # mean(sigma)


# ===== CalibratorState Tests =====


class TestCalibratorState:
    """Tests for CalibratorState."""

    def test_get_factor_missing_model(self) -> None:
        """Get factor for missing model returns 1.0."""
        state = CalibratorState()
        
        factor = state.get_factor("nonexistent_model", "SPY")
        
        assert factor == 1.0

    def test_get_factor_existing_model(self) -> None:
        """Get factor for existing model returns correct value."""
        state = CalibratorState()
        state.calibration_results["gbm"] = {
            "SPY": CalibrationResult(
                model_name="gbm",
                asset="SPY",
                scale_factor=1.5,
            ),
        }
        
        factor = state.get_factor("gbm", "SPY")
        
        assert factor == 1.5

    def test_get_factor_average_when_asset_missing(self) -> None:
        """Get factor averages across assets when specific asset missing."""
        state = CalibratorState()
        state.calibration_results["gbm"] = {
            "SPY": CalibrationResult(model_name="gbm", asset="SPY", scale_factor=1.5),
            "QQQ": CalibrationResult(model_name="gbm", asset="QQQ", scale_factor=2.5),
        }
        
        factor = state.get_factor("gbm", "GLD")  # Not in results
        
        assert factor == pytest.approx(2.0, rel=1e-6)  # Average of 1.5 and 2.5

    def test_to_summary_dict(self) -> None:
        """Summary dict has correct structure."""
        state = CalibratorState()
        state.calibration_results["gbm"] = {
            "SPY": CalibrationResult(model_name="gbm", asset="SPY", scale_factor=1.5),
        }
        
        summary = state.to_summary_dict()
        
        assert "gbm" in summary
        assert "SPY" in summary["gbm"]
        assert summary["gbm"]["SPY"] == 1.5


# ===== Multi-Model Calibration Tests =====


class TestMultiModelCalibration:
    """Tests for calibrating multiple models."""

    def test_calibrate_all_models(self, calibrator: SigmaCalibrator) -> None:
        """Calibrate all models at once."""
        np.random.seed(42)
        n = 20
        
        validation_data = {
            "gbm": {
                "SPY": (
                    np.random.randn(n) * 0.02,
                    np.zeros(n),
                    np.full(n, 0.01),
                ),
                "QQQ": (
                    np.random.randn(n) * 0.03,
                    np.zeros(n),
                    np.full(n, 0.02),
                ),
            },
            "bayesian": {
                "SPY": (
                    np.random.randn(n) * 0.015,
                    np.zeros(n),
                    np.full(n, 0.015),
                ),
            },
        }
        
        state = calibrator.calibrate_all_models(validation_data)
        
        assert "gbm" in state.calibration_results
        assert "bayesian" in state.calibration_results
        assert "SPY" in state.calibration_results["gbm"]
        assert "QQQ" in state.calibration_results["gbm"]
        assert "SPY" in state.calibration_results["bayesian"]


# ===== Determinism Tests =====


class TestDeterminism:
    """Tests for deterministic behavior."""

    def test_same_inputs_same_outputs(self, calibrator: SigmaCalibrator) -> None:
        """Same inputs produce same outputs."""
        y_val = np.array([0.01, 0.02, -0.01, 0.015, 0.005])
        mu_val = np.array([0.008, 0.018, -0.005, 0.012, 0.003])
        sigma_val = np.array([0.01, 0.01, 0.01, 0.01, 0.01])
        
        result1 = calibrator.calibrate(y_val, mu_val, sigma_val)
        result2 = calibrator.calibrate(y_val, mu_val, sigma_val)
        
        assert result1.scale_factor == result2.scale_factor
        assert result1.rms_residual == result2.rms_residual
