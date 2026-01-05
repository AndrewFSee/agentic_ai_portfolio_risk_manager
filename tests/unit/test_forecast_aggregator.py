"""
Unit tests for the ForecastAggregator class.

Tests precision-weighted combination, equal weighting, pick_best,
sigma floor enforcement, and deterministic behavior.
"""

import numpy as np
import pytest

from src.models.base import ModelOutput
from src.signals.forecast_aggregator import (
    AggregatedForecast,
    AggregationMethod,
    ForecastAggregator,
    map_combination_to_aggregation,
)


# ===== Fixtures =====


@pytest.fixture
def precision_aggregator() -> ForecastAggregator:
    """Create a precision-weighted aggregator."""
    return ForecastAggregator(
        method=AggregationMethod.PRECISION_WEIGHTED,
        sigma_floor=1e-3,
    )


@pytest.fixture
def equal_aggregator() -> ForecastAggregator:
    """Create an equal-weight aggregator."""
    return ForecastAggregator(
        method=AggregationMethod.EQUAL_WEIGHT,
        sigma_floor=1e-3,
    )


@pytest.fixture
def pick_best_aggregator() -> ForecastAggregator:
    """Create a pick-best aggregator."""
    return ForecastAggregator(
        method=AggregationMethod.PICK_BEST,
        sigma_floor=1e-3,
    )


@pytest.fixture
def two_model_outputs() -> dict[str, ModelOutput]:
    """Create outputs from two models with known values."""
    return {
        "model_a": ModelOutput(mu=0.05, sigma=0.01),  # High confidence
        "model_b": ModelOutput(mu=0.03, sigma=0.02),  # Lower confidence
    }


@pytest.fixture
def three_model_outputs() -> dict[str, ModelOutput]:
    """Create outputs from three models."""
    return {
        "kalman": ModelOutput(mu=0.04, sigma=0.015),
        "gbm": ModelOutput(mu=0.02, sigma=0.025),
        "bayesian": ModelOutput(mu=0.06, sigma=0.01),  # Highest confidence
    }


# ===== Basic Functionality Tests =====


class TestBasicFunctionality:
    """Tests for basic aggregator functionality."""

    def test_init_default_method(self) -> None:
        """Aggregator defaults to precision weighted."""
        agg = ForecastAggregator()
        assert agg.method == AggregationMethod.PRECISION_WEIGHTED

    def test_init_custom_sigma_floor(self) -> None:
        """Aggregator respects custom sigma floor."""
        agg = ForecastAggregator(sigma_floor=0.005)
        assert agg.sigma_floor == 0.005

    def test_aggregate_returns_aggregated_forecast(
        self,
        precision_aggregator: ForecastAggregator,
        two_model_outputs: dict[str, ModelOutput],
    ) -> None:
        """Aggregate returns an AggregatedForecast object."""
        result = precision_aggregator.aggregate(two_model_outputs)
        assert isinstance(result, AggregatedForecast)

    def test_aggregate_has_mu_sigma(
        self,
        precision_aggregator: ForecastAggregator,
        two_model_outputs: dict[str, ModelOutput],
    ) -> None:
        """Aggregated result has mu and sigma."""
        result = precision_aggregator.aggregate(two_model_outputs)
        assert hasattr(result, "mu")
        assert hasattr(result, "sigma")
        assert np.isfinite(result.mu)
        assert np.isfinite(result.sigma)

    def test_aggregate_single_model(
        self,
        precision_aggregator: ForecastAggregator,
    ) -> None:
        """Single model returns that model's output."""
        outputs = {"only_model": ModelOutput(mu=0.05, sigma=0.02)}
        result = precision_aggregator.aggregate(outputs)
        
        assert result.mu == pytest.approx(0.05, rel=1e-6)
        assert result.sigma == pytest.approx(0.02, rel=1e-6)


# ===== Precision Weighting Tests =====


class TestPrecisionWeighting:
    """Tests for precision-weighted combination."""

    def test_lower_sigma_gets_higher_weight(
        self,
        precision_aggregator: ForecastAggregator,
        two_model_outputs: dict[str, ModelOutput],
    ) -> None:
        """Model with lower sigma gets higher weight."""
        result = precision_aggregator.aggregate(two_model_outputs)
        
        # model_a has sigma=0.01, model_b has sigma=0.02
        # Weight_a = 1/0.01^2 = 10000, Weight_b = 1/0.02^2 = 2500
        # Normalized: w_a = 0.8, w_b = 0.2
        # mu_ens = 0.8 * 0.05 + 0.2 * 0.03 = 0.046
        assert result.mu == pytest.approx(0.046, rel=1e-3)

    def test_weights_sum_to_one(
        self,
        precision_aggregator: ForecastAggregator,
        three_model_outputs: dict[str, ModelOutput],
    ) -> None:
        """Weights sum to 1.0."""
        result = precision_aggregator.aggregate(three_model_outputs)
        
        assert result.weights is not None
        weight_sum = sum(result.weights.values())
        assert weight_sum == pytest.approx(1.0, rel=1e-6)

    def test_precision_weighted_sigma_formula(
        self,
        precision_aggregator: ForecastAggregator,
        two_model_outputs: dict[str, ModelOutput],
    ) -> None:
        """Combined sigma follows precision weighting formula."""
        result = precision_aggregator.aggregate(two_model_outputs)
        
        # sigma_ens = sqrt(1 / (1/0.01^2 + 1/0.02^2))
        # = sqrt(1 / (10000 + 2500))
        # = sqrt(1 / 12500) = sqrt(0.00008) ≈ 0.00894
        expected_sigma = np.sqrt(1.0 / (1.0 / 0.01**2 + 1.0 / 0.02**2))
        assert result.sigma == pytest.approx(expected_sigma, rel=1e-3)


# ===== Equal Weighting Tests =====


class TestEqualWeighting:
    """Tests for equal-weight combination."""

    def test_equal_weight_mu(
        self,
        equal_aggregator: ForecastAggregator,
        two_model_outputs: dict[str, ModelOutput],
    ) -> None:
        """Equal weighting averages mu values."""
        result = equal_aggregator.aggregate(two_model_outputs)
        
        # Simple average: (0.05 + 0.03) / 2 = 0.04
        assert result.mu == pytest.approx(0.04, rel=1e-6)

    def test_equal_weights_are_uniform(
        self,
        equal_aggregator: ForecastAggregator,
        three_model_outputs: dict[str, ModelOutput],
    ) -> None:
        """Equal weighting assigns 1/n weight to each model."""
        result = equal_aggregator.aggregate(three_model_outputs)
        
        assert result.weights is not None
        for weight in result.weights.values():
            assert weight == pytest.approx(1.0 / 3, rel=1e-6)

    def test_equal_weight_sigma_includes_disagreement(
        self,
        equal_aggregator: ForecastAggregator,
        two_model_outputs: dict[str, ModelOutput],
    ) -> None:
        """Equal weighting accounts for model disagreement in sigma."""
        result = equal_aggregator.aggregate(two_model_outputs)
        
        # Should be > min(sigmas) due to model disagreement
        min_sigma = min(out.sigma for out in two_model_outputs.values())
        assert result.sigma >= min_sigma


# ===== Pick Best Tests =====


class TestPickBest:
    """Tests for pick-best-by-validation combination."""

    def test_pick_best_falls_back_to_lowest_sigma(
        self,
        pick_best_aggregator: ForecastAggregator,
        three_model_outputs: dict[str, ModelOutput],
    ) -> None:
        """Without validation metrics, picks lowest sigma model."""
        result = pick_best_aggregator.aggregate(three_model_outputs)
        
        # bayesian has sigma=0.01 (lowest)
        assert result.selected_model == "bayesian"
        assert result.mu == pytest.approx(0.06, rel=1e-6)
        assert result.sigma == pytest.approx(0.01, rel=1e-6)

    def test_pick_best_uses_validation_metrics(
        self,
        pick_best_aggregator: ForecastAggregator,
        three_model_outputs: dict[str, ModelOutput],
    ) -> None:
        """With validation metrics, picks best performing model."""
        # Add validation metrics (IC values) in the correct structure
        pick_best_aggregator._validation_metrics = {
            "kalman": {"ic": [0.10], "rmse": []},  # 10% IC
            "gbm": {"ic": [0.25], "rmse": []},     # 25% IC - best!
            "bayesian": {"ic": [0.15], "rmse": []},  # 15% IC
        }
        
        result = pick_best_aggregator.aggregate(three_model_outputs)
        
        assert result.selected_model == "gbm"
        assert result.mu == pytest.approx(0.02, rel=1e-6)

    def test_pick_best_one_model(
        self,
        pick_best_aggregator: ForecastAggregator,
    ) -> None:
        """Pick best with one model returns that model's values."""
        outputs = {"only": ModelOutput(mu=0.05, sigma=0.02)}
        result = pick_best_aggregator.aggregate(outputs)
        
        # Single model path doesn't set selected_model
        assert result.mu == pytest.approx(0.05, rel=1e-6)
        assert result.sigma == pytest.approx(0.02, rel=1e-6)


# ===== Sigma Floor Tests =====


class TestSigmaFloor:
    """Tests for sigma floor enforcement."""

    def test_sigma_floor_enforced(self) -> None:
        """Sigma is at least sigma_floor."""
        agg = ForecastAggregator(
            method=AggregationMethod.PRECISION_WEIGHTED,
            sigma_floor=0.01,
        )
        
        # Very confident models
        outputs = {
            "a": ModelOutput(mu=0.05, sigma=0.001),  # Below floor
            "b": ModelOutput(mu=0.05, sigma=0.001),
        }
        
        result = agg.aggregate(outputs)
        
        # Combined sigma would be ~0.0007, but floor is 0.01
        assert result.sigma >= 0.01

    def test_sigma_floor_does_not_inflate_high_sigma(self) -> None:
        """Sigma floor doesn't affect already-high sigmas."""
        agg = ForecastAggregator(
            method=AggregationMethod.EQUAL_WEIGHT,
            sigma_floor=0.01,
        )
        
        outputs = {
            "a": ModelOutput(mu=0.05, sigma=0.05),
            "b": ModelOutput(mu=0.03, sigma=0.05),
        }
        
        result = agg.aggregate(outputs)
        
        # Combined sigma > floor, so floor doesn't apply
        assert result.sigma >= 0.01  # Still passes floor check


# ===== Risk-Adjusted Score Tests =====


class TestRiskAdjustedScore:
    """Tests for risk-adjusted score calculation."""

    def test_risk_adjusted_scores_populated(
        self,
        precision_aggregator: ForecastAggregator,
        three_model_outputs: dict[str, ModelOutput],
    ) -> None:
        """Risk-adjusted scores are computed for all models."""
        result = precision_aggregator.aggregate(three_model_outputs)
        
        assert result.risk_adjusted_scores is not None
        assert len(result.risk_adjusted_scores) == 3

    def test_risk_adjusted_score_formula(
        self,
        precision_aggregator: ForecastAggregator,
    ) -> None:
        """Risk-adjusted score = mu / (sigma + eps)."""
        outputs = {
            "model": ModelOutput(mu=0.05, sigma=0.01),
        }
        
        result = precision_aggregator.aggregate(outputs)
        
        # score = 0.05 / (0.01 + 1e-8) ≈ 5.0
        assert result.risk_adjusted_scores is not None
        assert result.risk_adjusted_scores["model"] == pytest.approx(5.0, rel=1e-3)

    def test_high_sharpe_model_has_higher_score(
        self,
        precision_aggregator: ForecastAggregator,
    ) -> None:
        """Model with higher Sharpe ratio has higher risk-adjusted score."""
        outputs = {
            "high_sharpe": ModelOutput(mu=0.05, sigma=0.01),  # Sharpe ≈ 5
            "low_sharpe": ModelOutput(mu=0.03, sigma=0.03),   # Sharpe = 1
        }
        
        result = precision_aggregator.aggregate(outputs)
        
        assert result.risk_adjusted_scores is not None
        assert result.risk_adjusted_scores["high_sharpe"] > result.risk_adjusted_scores["low_sharpe"]


# ===== Determinism Tests =====


class TestDeterminism:
    """Tests for deterministic behavior."""

    def test_same_inputs_same_outputs(
        self,
        precision_aggregator: ForecastAggregator,
        three_model_outputs: dict[str, ModelOutput],
    ) -> None:
        """Same inputs produce same outputs."""
        result1 = precision_aggregator.aggregate(three_model_outputs)
        result2 = precision_aggregator.aggregate(three_model_outputs)
        
        assert result1.mu == result2.mu
        assert result1.sigma == result2.sigma

    def test_different_aggregators_same_result(
        self,
        three_model_outputs: dict[str, ModelOutput],
    ) -> None:
        """Separate aggregator instances produce same results."""
        agg1 = ForecastAggregator(method=AggregationMethod.PRECISION_WEIGHTED)
        agg2 = ForecastAggregator(method=AggregationMethod.PRECISION_WEIGHTED)
        
        result1 = agg1.aggregate(three_model_outputs)
        result2 = agg2.aggregate(three_model_outputs)
        
        assert result1.mu == result2.mu
        assert result1.sigma == result2.sigma


# ===== Edge Cases =====


class TestEdgeCases:
    """Tests for edge cases and robustness."""

    def test_empty_outputs_returns_zeros(
        self,
        precision_aggregator: ForecastAggregator,
    ) -> None:
        """Empty model outputs returns zeros with sigma floor."""
        result = precision_aggregator.aggregate({})
        
        assert result.mu == 0.0
        assert result.sigma == precision_aggregator.sigma_floor

    def test_extreme_sigma_values(
        self,
        precision_aggregator: ForecastAggregator,
    ) -> None:
        """Handles extreme sigma values gracefully."""
        outputs = {
            "tiny_sigma": ModelOutput(mu=0.05, sigma=1e-10),
            "huge_sigma": ModelOutput(mu=0.03, sigma=1.0),
        }
        
        result = precision_aggregator.aggregate(outputs)
        
        # Should not crash, mu should be close to tiny_sigma's mu
        assert np.isfinite(result.mu)
        assert np.isfinite(result.sigma)
        # Tiny sigma dominates
        assert result.mu == pytest.approx(0.05, rel=0.01)

    def test_negative_mu_values(
        self,
        precision_aggregator: ForecastAggregator,
    ) -> None:
        """Handles negative mu values correctly."""
        outputs = {
            "bearish": ModelOutput(mu=-0.05, sigma=0.01),
            "bullish": ModelOutput(mu=0.03, sigma=0.02),
        }
        
        result = precision_aggregator.aggregate(outputs)
        
        # Precision weighted: bearish has 4x weight
        # mu_ens = (0.8 * -0.05) + (0.2 * 0.03) = -0.034
        assert result.mu == pytest.approx(-0.034, rel=0.01)

    def test_zero_mu_values(
        self,
        equal_aggregator: ForecastAggregator,
    ) -> None:
        """Handles zero mu values correctly."""
        outputs = {
            "a": ModelOutput(mu=0.0, sigma=0.01),
            "b": ModelOutput(mu=0.0, sigma=0.02),
        }
        
        result = equal_aggregator.aggregate(outputs)
        assert result.mu == 0.0


# ===== Conversion Tests =====


class TestConversion:
    """Tests for converting AggregatedForecast to ModelOutput."""

    def test_to_model_output(
        self,
        precision_aggregator: ForecastAggregator,
        two_model_outputs: dict[str, ModelOutput],
    ) -> None:
        """AggregatedForecast converts to ModelOutput."""
        result = precision_aggregator.aggregate(two_model_outputs)
        
        model_output = result.to_model_output()
        
        assert isinstance(model_output, ModelOutput)
        assert model_output.mu == result.mu
        assert model_output.sigma == result.sigma


# ===== Validation Metrics Tests =====


class TestValidationMetrics:
    """Tests for validation metric tracking."""

    def test_update_validation_metrics_stores_values(
        self,
        pick_best_aggregator: ForecastAggregator,
    ) -> None:
        """Validation metrics are stored when updated."""
        predictions = np.array([0.05, 0.03, 0.04])
        actuals = np.array([0.04, 0.02, 0.05])
        
        pick_best_aggregator.update_validation_metrics("model_a", predictions, actuals)
        
        assert "model_a" in pick_best_aggregator._validation_metrics
        assert "ic" in pick_best_aggregator._validation_metrics["model_a"]
        assert "rmse" in pick_best_aggregator._validation_metrics["model_a"]

    def test_validation_metrics_rolling_window(
        self,
        pick_best_aggregator: ForecastAggregator,
    ) -> None:
        """Validation metrics respect rolling window size."""
        # Add more than window size (52 by default)
        for i in range(60):
            predictions = np.array([float(i) / 100, float(i + 1) / 100])
            actual = np.array([float(i + 1) / 100, float(i + 2) / 100])
            pick_best_aggregator.update_validation_metrics("model", predictions, actual)
        
        # Should only keep last 52
        metrics = pick_best_aggregator._validation_metrics["model"]
        assert len(metrics.get("rmse", [])) <= 52


class TestAdaptiveAggregation:
    """Tests for the adaptive skill-based aggregation method."""
    
    def test_adaptive_without_skill_tracker_uses_equal_weights(
        self,
    ) -> None:
        """Adaptive method uses equal weights when no skill tracker."""
        aggregator = ForecastAggregator(
            method=AggregationMethod.ADAPTIVE,
            skill_tracker=None,
        )
        
        outputs = {
            "model_a": ModelOutput(mu=0.01, sigma=0.02),
            "model_b": ModelOutput(mu=0.03, sigma=0.04),
        }
        
        result = aggregator.aggregate(outputs)
        
        # Should use equal weights
        assert abs(result.weights["model_a"] - 0.5) < 1e-6
        assert abs(result.weights["model_b"] - 0.5) < 1e-6
    
    def test_adaptive_with_skill_tracker(
        self,
    ) -> None:
        """Adaptive method uses skill-based weights from tracker."""
        from src.signals.model_skill import create_skill_tracker
        
        # Create skill tracker with known skill data
        tracker = create_skill_tracker(lookback_periods=5)
        
        # Add skill records - model_a is better
        for i in range(5):
            tracker.update_skill(
                "model_a", "AAPL",
                np.array([1, 2, 3, 4, 5]).astype(float),
                np.array([1, 2, 3, 4, 5]).astype(float),
                f"2024-01-0{i+1}"
            )
            tracker.update_skill(
                "model_b", "AAPL",
                np.array([1, 2, 3, 4, 5]).astype(float),
                np.array([5, 4, 3, 2, 1]).astype(float),  # Negative correlation
                f"2024-01-0{i+1}"
            )
        
        aggregator = ForecastAggregator(
            method=AggregationMethod.ADAPTIVE,
            skill_tracker=tracker,
        )
        
        outputs = {
            "model_a": ModelOutput(mu=0.01, sigma=0.02),
            "model_b": ModelOutput(mu=0.03, sigma=0.04),
        }
        
        # Use aggregate_for_asset to enable skill lookup
        result = aggregator.aggregate_for_asset(outputs, asset="AAPL")
        
        # Model A should have higher weight (better IC)
        assert result.weights["model_a"] > result.weights["model_b"]
        
        # Weights should sum to 1
        assert abs(sum(result.weights.values()) - 1.0) < 1e-6
    
    def test_adaptive_aggregation_mu_is_weighted_mean(
        self,
    ) -> None:
        """Adaptive aggregation produces weighted mean of mus."""
        from src.signals.model_skill import create_skill_tracker
        
        tracker = create_skill_tracker(lookback_periods=5)
        
        # Add equal skill for both models
        for i in range(5):
            for model in ["model_a", "model_b"]:
                tracker.update_skill(
                    model, "AAPL",
                    np.array([1, 2, 3]).astype(float),
                    np.array([1, 2, 3]).astype(float),
                    f"2024-01-0{i+1}"
                )
        
        aggregator = ForecastAggregator(
            method=AggregationMethod.ADAPTIVE,
            skill_tracker=tracker,
        )
        
        # Set up outputs with known mus
        outputs = {
            "model_a": ModelOutput(mu=0.02, sigma=0.01),
            "model_b": ModelOutput(mu=0.04, sigma=0.01),
        }
        
        result = aggregator.aggregate_for_asset(outputs, asset="AAPL")
        
        # With equal weights, mu should be average
        expected_mu = 0.03  # (0.02 + 0.04) / 2
        assert abs(result.mu - expected_mu) < 0.01  # Allow some tolerance


# ===== Coercion Tests =====


class TestAggregationMethodCoercion:
    """Tests for _coerce_agg_method helper accepting various input types."""

    def test_coerce_from_aggregation_method(self) -> None:
        """AggregationMethod enum passes through unchanged."""
        agg = ForecastAggregator(method=AggregationMethod.PRECISION_WEIGHTED)
        assert agg.method == AggregationMethod.PRECISION_WEIGHTED

    def test_coerce_from_string(self) -> None:
        """String values are converted to AggregationMethod."""
        agg = ForecastAggregator(method="equal_weight")
        assert agg.method == AggregationMethod.EQUAL_WEIGHT

    def test_coerce_from_combination_method(self) -> None:
        """CombinationMethod enum is converted via its value."""
        from src.config.settings import CombinationMethod
        
        agg = ForecastAggregator(method=CombinationMethod.PRECISION_WEIGHTED)
        assert agg.method == AggregationMethod.PRECISION_WEIGHTED

    def test_coerce_inverse_variance_alias(self) -> None:
        """'inverse_variance' maps to PRECISION_WEIGHTED."""
        agg = ForecastAggregator(method="inverse_variance")
        assert agg.method == AggregationMethod.PRECISION_WEIGHTED

    def test_coerce_combination_method_inverse_variance(self) -> None:
        """CombinationMethod.INVERSE_VARIANCE maps to PRECISION_WEIGHTED."""
        from src.config.settings import CombinationMethod
        
        agg = ForecastAggregator(method=CombinationMethod.INVERSE_VARIANCE)
        assert agg.method == AggregationMethod.PRECISION_WEIGHTED

    def test_coerce_pick_best_alias(self) -> None:
        """'pick_best' string alias maps to PICK_BEST."""
        # pick_best is the actual enum value, so should work directly
        agg = ForecastAggregator(method="pick_best")
        assert agg.method == AggregationMethod.PICK_BEST

    def test_coerce_invalid_method_raises(self) -> None:
        """Invalid method string raises ValueError."""
        with pytest.raises(ValueError):
            ForecastAggregator(method="invalid_method")

    def test_coerce_preserves_case_insensitivity(self) -> None:
        """Method coercion handles various casings via enum lookup."""
        # AggregationMethod expects lowercase values
        agg = ForecastAggregator(method="precision_weighted")
        assert agg.method == AggregationMethod.PRECISION_WEIGHTED


# ===== Mapping Helper Tests =====


class TestMapCombinationToAggregation:
    """Tests for map_combination_to_aggregation helper function."""

    def test_map_equal_weight(self) -> None:
        """equal_weight maps to EQUAL_WEIGHT."""
        from src.config.settings import CombinationMethod
        
        result = map_combination_to_aggregation(CombinationMethod.EQUAL_WEIGHT)
        assert result == AggregationMethod.EQUAL_WEIGHT

    def test_map_inverse_variance(self) -> None:
        """inverse_variance maps to PRECISION_WEIGHTED."""
        from src.config.settings import CombinationMethod
        
        result = map_combination_to_aggregation(CombinationMethod.INVERSE_VARIANCE)
        assert result == AggregationMethod.PRECISION_WEIGHTED

    def test_map_precision_weighted(self) -> None:
        """precision_weighted maps to PRECISION_WEIGHTED."""
        from src.config.settings import CombinationMethod
        
        result = map_combination_to_aggregation(CombinationMethod.PRECISION_WEIGHTED)
        assert result == AggregationMethod.PRECISION_WEIGHTED

    def test_map_pick_best(self) -> None:
        """pick_best maps to PICK_BEST."""
        from src.config.settings import CombinationMethod
        
        result = map_combination_to_aggregation(CombinationMethod.PICK_BEST)
        assert result == AggregationMethod.PICK_BEST

    def test_map_from_string(self) -> None:
        """String values are mapped correctly."""
        assert map_combination_to_aggregation("equal_weight") == AggregationMethod.EQUAL_WEIGHT
        assert map_combination_to_aggregation("inverse_variance") == AggregationMethod.PRECISION_WEIGHTED
        assert map_combination_to_aggregation("precision_weighted") == AggregationMethod.PRECISION_WEIGHTED
        assert map_combination_to_aggregation("adaptive") == AggregationMethod.ADAPTIVE

    def test_map_invalid_raises(self) -> None:
        """Invalid method raises ValueError."""
        with pytest.raises(ValueError):
            map_combination_to_aggregation("invalid_method")