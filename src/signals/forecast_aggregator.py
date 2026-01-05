"""
Forecast Aggregator for combining multiple model predictions.

The ForecastAggregator combines outputs from multiple ModelProviders into
a single (mu, sigma) estimate per asset. This is the core ensembling
component for multi-model portfolio construction.

DESIGN PRINCIPLES:
1. RISK-FIRST: More confident models get higher weight (precision weighting)
2. CONSERVATIVE: Combined sigma reflects total uncertainty, not just agreement
3. INTERPRETABLE: Clear weighting scheme with diagnostics
4. EXTENSIBLE: Supports multiple aggregation methods

AGGREGATION METHODS:
- precision_weighted: Weight by inverse variance (1/sigma^2)
  - mu_ens = sum(w_i * mu_i) where w_i ∝ 1/sigma_i^2
  - sigma_ens = sqrt(1 / sum(1/sigma_i^2)) (conservative)
  
- pick_best_by_validation: Select model with best rolling validation metric
  - Uses the single best model's (mu, sigma) directly
  - Requires validation metrics to be tracked during backtest

- adaptive: Uses ModelSkillTracker for skill-based weighting (NEW)
  - Weights computed from rolling IC on validation data only
  - Models with IC < threshold are gated (zeroed out)
  - No lookahead bias - uses only past validation performance

See docs/ensemble.md for mathematical details and rationale.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, TYPE_CHECKING

import numpy as np
from loguru import logger

from src.models.base import ModelOutput

if TYPE_CHECKING:
    from src.signals.model_skill import ModelSkillTracker


class AggregationMethod(str, Enum):
    """Methods for aggregating multiple model forecasts."""
    PRECISION_WEIGHTED = "precision_weighted"
    EQUAL_WEIGHT = "equal_weight"
    PICK_BEST = "pick_best_by_validation"
    ADAPTIVE = "adaptive"  # NEW: Uses ModelSkillTracker for skill-based weighting


# Alias mapping for method coercion
_METHOD_ALIASES: dict[str, str] = {
    "inverse_variance": "precision_weighted",
    "pick_best": "pick_best_by_validation",
    "adaptive": "adaptive",
}


def map_combination_to_aggregation(
    method: "CombinationMethod | str",
) -> AggregationMethod:
    """
    Map CombinationMethod (from config) to AggregationMethod.
    
    This is the canonical mapping function used at all aggregator construction
    sites to ensure consistent behavior between config enums and aggregator enums.
    
    Mappings:
        - equal_weight -> EQUAL_WEIGHT
        - inverse_variance -> PRECISION_WEIGHTED
        - precision_weighted -> PRECISION_WEIGHTED
        - pick_best -> PICK_BEST
        - adaptive -> ADAPTIVE
    
    Args:
        method: CombinationMethod enum or string value.
        
    Returns:
        Corresponding AggregationMethod.
        
    Raises:
        ValueError: If method cannot be mapped.
    """
    # Extract string value if enum
    if hasattr(method, "value"):
        value = method.value
    else:
        value = str(method)
    
    # Apply aliases (inverse_variance -> precision_weighted, etc.)
    value = _METHOD_ALIASES.get(value, value)
    
    try:
        return AggregationMethod(value)
    except ValueError:
        raise ValueError(
            f"Cannot map '{method}' to AggregationMethod. "
            f"Valid values: {[m.value for m in AggregationMethod]}"
        )


# Import CombinationMethod for type hints (at runtime, already imported at module level if needed)
CombinationMethod = Any  # Forward reference, actual type from src.config.settings


def _coerce_agg_method(method: str | Enum | AggregationMethod) -> AggregationMethod:
    """
    Coerce various method representations to AggregationMethod.
    
    Accepts:
        - AggregationMethod: returned as-is
        - str: looked up by value (with alias mapping)
        - Any Enum (e.g. CombinationMethod): extract .value and map
    
    Aliases:
        - "inverse_variance" -> PRECISION_WEIGHTED
        - "pick_best" -> PICK_BEST (pick_best_by_validation)
    
    Args:
        method: Method specification in any supported form.
        
    Returns:
        AggregationMethod enum value.
        
    Raises:
        ValueError: If method cannot be coerced.
    """
    if isinstance(method, AggregationMethod):
        return method
    
    # Extract string value from any Enum (including CombinationMethod)
    if isinstance(method, Enum):
        value = method.value
    elif isinstance(method, str):
        value = method
    else:
        raise ValueError(f"Cannot coerce {type(method)} to AggregationMethod")
    
    # Apply aliases
    value = _METHOD_ALIASES.get(value, value)
    
    try:
        return AggregationMethod(value)
    except ValueError:
        raise ValueError(
            f"Unknown aggregation method: '{value}'. "
            f"Valid methods: {[m.value for m in AggregationMethod]}"
        )


@dataclass
class AggregatedForecast:
    """
    Output from the ForecastAggregator.
    
    Attributes:
        mu: Combined expected return estimate.
        sigma: Combined predictive uncertainty.
        weights: Weights assigned to each model (for diagnostics).
        risk_adjusted_scores: mu/(sigma+eps) for each model (for diagnostics).
        selected_model: If pick_best, which model was selected.
    """
    mu: float
    sigma: float
    weights: dict[str, float] = field(default_factory=dict)
    risk_adjusted_scores: dict[str, float] = field(default_factory=dict)
    selected_model: str | None = None
    
    def to_model_output(self) -> ModelOutput:
        """Convert to ModelOutput for compatibility."""
        return ModelOutput(
            mu=self.mu,
            sigma=self.sigma,
            diagnostics={
                "aggregation_weights": self.weights,
                "risk_adjusted_scores": self.risk_adjusted_scores,
                "selected_model": self.selected_model,
            }
        )


class ForecastAggregator:
    """
    Combines predictions from multiple models into a single forecast.
    
    The aggregator takes ModelOutputs from different models and produces
    a single (mu, sigma) estimate using configurable combination methods.
    
    Risk-first philosophy:
    - Models with lower sigma (more confident) get higher weight
    - Combined sigma is conservative: reflects total uncertainty
    - Diagnostics include risk-adjusted scores for interpretability
    
    Attributes:
        method: Aggregation method to use.
        sigma_floor: Minimum sigma to prevent numerical issues.
        validation_metrics: Rolling validation metrics per model (for pick_best).
        skill_tracker: ModelSkillTracker for adaptive/skill-based weighting.
    """
    
    # Numerical stability constant
    EPS = 1e-8
    
    def __init__(
        self,
        method: str | Enum | AggregationMethod = AggregationMethod.PRECISION_WEIGHTED,
        sigma_floor: float = 1e-3,
        skill_tracker: "ModelSkillTracker | None" = None,
    ) -> None:
        """
        Initialize the ForecastAggregator.
        
        Args:
            method: Aggregation method - can be AggregationMethod, CombinationMethod,
                   or string ('precision_weighted', 'equal_weight', 'inverse_variance',
                   'pick_best_by_validation', 'adaptive').
            sigma_floor: Minimum allowed sigma value.
            skill_tracker: Optional ModelSkillTracker for adaptive weighting.
        """
        # Use coercion helper to handle CombinationMethod, strings, aliases
        self.method = _coerce_agg_method(method)
        self.sigma_floor = sigma_floor
        self.skill_tracker = skill_tracker
        
        # Validation metrics per model (for pick_best method)
        # Structure: {model_name: {"ic": [], "rmse": []}}
        self._validation_metrics: dict[str, dict[str, list[float]]] = {}
        
        logger.debug(f"ForecastAggregator initialized: method={self.method.value}")
    
    def aggregate(
        self,
        model_outputs: dict[str, ModelOutput],
    ) -> AggregatedForecast:
        """
        Aggregate predictions from multiple models.
        
        Args:
            model_outputs: Dictionary mapping model names to their outputs.
                          Example: {"gbm": ModelOutput(...), "kalman": ModelOutput(...)}
        
        Returns:
            AggregatedForecast with combined (mu, sigma) and diagnostics.
        """
        if not model_outputs:
            logger.warning("No model outputs to aggregate, returning zeros")
            return AggregatedForecast(
                mu=0.0,
                sigma=self.sigma_floor,
                weights={},
                risk_adjusted_scores={},
            )
        
        if len(model_outputs) == 1:
            # Single model - no aggregation needed
            name, output = next(iter(model_outputs.items()))
            sigma = max(output.sigma, self.sigma_floor)
            ra_score = output.mu / (sigma + self.EPS)
            
            return AggregatedForecast(
                mu=output.mu,
                sigma=sigma,
                weights={name: 1.0},
                risk_adjusted_scores={name: ra_score},
            )
        
        # Compute risk-adjusted scores for diagnostics
        ra_scores = {
            name: output.mu / (max(output.sigma, self.sigma_floor) + self.EPS)
            for name, output in model_outputs.items()
        }
        
        if self.method == AggregationMethod.PRECISION_WEIGHTED:
            return self._aggregate_precision_weighted(model_outputs, ra_scores)
        elif self.method == AggregationMethod.EQUAL_WEIGHT:
            return self._aggregate_equal_weight(model_outputs, ra_scores)
        elif self.method == AggregationMethod.PICK_BEST:
            return self._aggregate_pick_best(model_outputs, ra_scores)
        elif self.method == AggregationMethod.ADAPTIVE:
            # For backward compatibility, call without asset (will use equal weights)
            return self._aggregate_adaptive(model_outputs, ra_scores, asset=None)
        else:
            logger.warning(f"Unknown method {self.method}, using precision_weighted")
            return self._aggregate_precision_weighted(model_outputs, ra_scores)
    
    def aggregate_for_asset(
        self,
        model_outputs: dict[str, ModelOutput],
        asset: str,
    ) -> AggregatedForecast:
        """
        Aggregate predictions for a specific asset.
        
        This method should be used when adaptive/skill-based weighting is needed,
        as it uses per-asset skill metrics from the ModelSkillTracker.
        
        Args:
            model_outputs: Dictionary mapping model names to their outputs.
            asset: Asset ticker for skill-based weight lookup.
        
        Returns:
            AggregatedForecast with combined (mu, sigma) and diagnostics.
        """
        if not model_outputs:
            return AggregatedForecast(
                mu=0.0,
                sigma=self.sigma_floor,
                weights={},
                risk_adjusted_scores={},
            )
        
        if len(model_outputs) == 1:
            name, output = next(iter(model_outputs.items()))
            sigma = max(output.sigma, self.sigma_floor)
            ra_score = output.mu / (sigma + self.EPS)
            return AggregatedForecast(
                mu=output.mu,
                sigma=sigma,
                weights={name: 1.0},
                risk_adjusted_scores={name: ra_score},
            )
        
        ra_scores = {
            name: output.mu / (max(output.sigma, self.sigma_floor) + self.EPS)
            for name, output in model_outputs.items()
        }
        
        if self.method == AggregationMethod.ADAPTIVE:
            return self._aggregate_adaptive(model_outputs, ra_scores, asset=asset)
        else:
            # Other methods don't need asset
            return self.aggregate(model_outputs)
    
    def _aggregate_precision_weighted(
        self,
        model_outputs: dict[str, ModelOutput],
        ra_scores: dict[str, float],
    ) -> AggregatedForecast:
        """
        Precision-weighted aggregation.
        
        w_i = 1 / (sigma_i^2 + eps), normalized
        mu_ens = sum(w_i * mu_i)
        sigma_ens = sqrt(1 / sum(1 / (sigma_i^2 + eps)))
        
        This is the standard inverse-variance weighting from statistics.
        It's optimal under the assumption of independent, normally distributed
        predictions with known variances.
        """
        names = list(model_outputs.keys())
        mus = np.array([model_outputs[n].mu for n in names])
        sigmas = np.array([
            max(model_outputs[n].sigma, self.sigma_floor) 
            for n in names
        ])
        
        # Compute precision weights
        precisions = 1.0 / (sigmas**2 + self.EPS)
        weights = precisions / precisions.sum()
        
        # Weighted mean
        mu_ens = float(np.sum(weights * mus))
        
        # Combined variance (inverse of sum of precisions)
        # This is the "conservative" estimate - it assumes models are independent
        combined_precision = np.sum(precisions)
        sigma_ens = float(np.sqrt(1.0 / combined_precision))
        sigma_ens = max(sigma_ens, self.sigma_floor)
        
        weight_dict = {name: float(w) for name, w in zip(names, weights)}
        
        return AggregatedForecast(
            mu=mu_ens,
            sigma=sigma_ens,
            weights=weight_dict,
            risk_adjusted_scores=ra_scores,
        )
    
    def _aggregate_equal_weight(
        self,
        model_outputs: dict[str, ModelOutput],
        ra_scores: dict[str, float],
    ) -> AggregatedForecast:
        """
        Equal-weight aggregation.
        
        Simple average of predictions. Combined sigma includes both
        average variance and variance of predictions (model disagreement).
        """
        names = list(model_outputs.keys())
        n_models = len(names)
        
        mus = np.array([model_outputs[n].mu for n in names])
        sigmas = np.array([
            max(model_outputs[n].sigma, self.sigma_floor) 
            for n in names
        ])
        
        # Simple average
        mu_ens = float(np.mean(mus))
        
        # Combined uncertainty: sqrt(mean variance + variance of means)
        # This accounts for both individual model uncertainty and disagreement
        mean_var = np.mean(sigmas**2)
        var_of_means = np.var(mus)
        sigma_ens = float(np.sqrt(mean_var + var_of_means))
        sigma_ens = max(sigma_ens, self.sigma_floor)
        
        weight_dict = {name: 1.0 / n_models for name in names}
        
        return AggregatedForecast(
            mu=mu_ens,
            sigma=sigma_ens,
            weights=weight_dict,
            risk_adjusted_scores=ra_scores,
        )
    
    def _aggregate_pick_best(
        self,
        model_outputs: dict[str, ModelOutput],
        ra_scores: dict[str, float],
    ) -> AggregatedForecast:
        """
        Pick the single best model based on validation metrics.
        
        Uses rolling validation metrics (IC or RMSE) to select the best model.
        If no validation metrics are available, falls back to the model with
        lowest sigma (most confident).
        
        TODO: Implement proper rolling validation metric tracking during backtest.
              See docs/gpt_researcher.md for research on model selection criteria.
        """
        names = list(model_outputs.keys())
        
        # Check if we have validation metrics
        has_metrics = bool(self._validation_metrics)
        
        if has_metrics:
            # Select model with best average IC (highest) or RMSE (lowest)
            best_model = None
            best_score = float('-inf')
            
            for name in names:
                if name not in self._validation_metrics:
                    continue
                    
                metrics = self._validation_metrics[name]
                
                # Prefer IC if available, else use negative RMSE
                if metrics.get("ic"):
                    score = np.mean(metrics["ic"][-20:])  # Last 20 periods
                elif metrics.get("rmse"):
                    score = -np.mean(metrics["rmse"][-20:])  # Negative RMSE
                else:
                    continue
                
                if score > best_score:
                    best_score = score
                    best_model = name
            
            if best_model is not None:
                output = model_outputs[best_model]
                sigma = max(output.sigma, self.sigma_floor)
                
                return AggregatedForecast(
                    mu=output.mu,
                    sigma=sigma,
                    weights={n: 1.0 if n == best_model else 0.0 for n in names},
                    risk_adjusted_scores=ra_scores,
                    selected_model=best_model,
                )
        
        # Fallback: pick model with lowest sigma (most confident)
        logger.debug(
            "No validation metrics available for pick_best, "
            "using lowest-sigma model"
        )
        
        best_name = min(
            names,
            key=lambda n: model_outputs[n].sigma
        )
        output = model_outputs[best_name]
        sigma = max(output.sigma, self.sigma_floor)
        
        return AggregatedForecast(
            mu=output.mu,
            sigma=sigma,
            weights={n: 1.0 if n == best_name else 0.0 for n in names},
            risk_adjusted_scores=ra_scores,
            selected_model=best_name,
        )
    
    def _aggregate_adaptive(
        self,
        model_outputs: dict[str, ModelOutput],
        ra_scores: dict[str, float],
        asset: str | None = None,
    ) -> AggregatedForecast:
        """
        Skill-based adaptive aggregation using ModelSkillTracker.
        
        Uses rolling validation IC to compute model weights:
        - Models with IC < threshold are gated (zeroed out)
        - Remaining models weighted by softmax over IC
        - Falls back to equal weights if no skill tracker or data
        
        This method uses ONLY validation data for skill metrics,
        ensuring no lookahead bias.
        
        Args:
            model_outputs: Model predictions to aggregate.
            ra_scores: Risk-adjusted scores for diagnostics.
            asset: Asset ticker for per-asset skill lookup.
        
        Returns:
            AggregatedForecast with skill-weighted combination.
        """
        names = list(model_outputs.keys())
        n_models = len(names)
        
        # Get skill-based weights from tracker
        if self.skill_tracker is not None and asset is not None:
            # Use skill tracker for adaptive weights
            weights = self.skill_tracker.compute_adaptive_weights(
                model_names=names,
                asset=asset,
                method="softmax",
                temperature=1.0,
            )
        else:
            # No skill tracker or no asset - use equal weights
            logger.debug(
                "No skill tracker or asset for adaptive aggregation, "
                "falling back to equal weights"
            )
            weights = {name: 1.0 / n_models for name in names}
        
        # Extract mu and sigma arrays
        mus = np.array([model_outputs[n].mu for n in names])
        sigmas = np.array([
            max(model_outputs[n].sigma, self.sigma_floor)
            for n in names
        ])
        weight_arr = np.array([weights[n] for n in names])
        
        # Weighted mean
        mu_ens = float(np.sum(weight_arr * mus))
        
        # Combined uncertainty: weighted average + disagreement
        # sigma_ens^2 = sum(w_i * sigma_i^2) + sum(w_i * (mu_i - mu_ens)^2)
        weighted_var = np.sum(weight_arr * sigmas**2)
        disagreement = np.sum(weight_arr * (mus - mu_ens)**2)
        sigma_ens = float(np.sqrt(weighted_var + disagreement))
        sigma_ens = max(sigma_ens, self.sigma_floor)
        
        # Identify selected model if one dominates
        selected_model = None
        max_weight = max(weights.values())
        if max_weight > 0.9:  # One model dominates
            selected_model = max(weights, key=lambda k: weights[k])
        
        return AggregatedForecast(
            mu=mu_ens,
            sigma=sigma_ens,
            weights=weights,
            risk_adjusted_scores=ra_scores,
            selected_model=selected_model,
        )

    def update_validation_metrics(
        self,
        model_name: str,
        predictions: np.ndarray,
        actuals: np.ndarray,
    ) -> None:
        """
        Update rolling validation metrics for a model.
        
        Call this after each backtest period with realized returns.
        
        Args:
            model_name: Name of the model.
            predictions: Model predictions for the period.
            actuals: Realized returns for the period.
        """
        if model_name not in self._validation_metrics:
            self._validation_metrics[model_name] = {"ic": [], "rmse": []}
        
        metrics = self._validation_metrics[model_name]
        
        # Compute Information Coefficient (rank correlation)
        if len(predictions) > 2 and np.std(predictions) > 0:
            from scipy.stats import spearmanr
            ic, _ = spearmanr(predictions, actuals)
            if np.isfinite(ic):
                metrics["ic"].append(float(ic))
        
        # Compute RMSE
        rmse = float(np.sqrt(np.mean((predictions - actuals)**2)))
        if np.isfinite(rmse):
            metrics["rmse"].append(rmse)
        
        # Keep only last 52 periods (1 year of weekly data)
        for key in metrics:
            if len(metrics[key]) > 52:
                metrics[key] = metrics[key][-52:]
    
    def get_validation_summary(self) -> dict[str, dict[str, float]]:
        """
        Get summary of validation metrics for all models.
        
        Returns:
            Dictionary mapping model names to their average metrics.
        """
        summary = {}
        for name, metrics in self._validation_metrics.items():
            summary[name] = {
                "avg_ic": float(np.mean(metrics["ic"])) if metrics["ic"] else None,
                "avg_rmse": float(np.mean(metrics["rmse"])) if metrics["rmse"] else None,
                "n_periods": len(metrics.get("ic", [])),
            }
        return summary
    
    def reset_validation_metrics(self) -> None:
        """Clear all stored validation metrics."""
        self._validation_metrics.clear()


class RegimeAwareAggregator(ForecastAggregator):
    """
    Forecast aggregator with regime-aware adjustments.
    
    Extends ForecastAggregator to apply regime-based modifications:
    - Shrink mu toward zero in high-uncertainty regimes
    - Scale sigma based on regime volatility expectations
    - Apply additional shrinkage when distribution shifts detected
    
    This helps prevent overconfident forecasts during turbulent markets
    and increases risk awareness during regime transitions.
    
    Usage:
        aggregator = RegimeAwareAggregator()
        
        # At each rebalance
        regime_output = hmm_detector.detect(returns, as_of)
        shift_output = wasserstein_detector.detect(returns, as_of)
        
        forecast = aggregator.aggregate_with_regime(
            model_outputs,
            regime_state=regime_output,
            shift_state=shift_output,
        )
    """
    
    def __init__(
        self,
        method: str | Enum | AggregationMethod = AggregationMethod.PRECISION_WEIGHTED,
        sigma_floor: float = 1e-3,
        base_shrinkage: float = 0.3,  # Default shrinkage toward zero
    ) -> None:
        """
        Initialize the regime-aware aggregator.
        
        Args:
            method: Base aggregation method (supports CombinationMethod, strings, aliases).
            sigma_floor: Minimum sigma value.
            base_shrinkage: Base shrinkage factor for mu (0 = no shrinkage, 1 = full).
        """
        super().__init__(method=method, sigma_floor=sigma_floor)
        self.base_shrinkage = base_shrinkage
    
    def aggregate_with_regime(
        self,
        model_outputs: dict[str, ModelOutput],
        regime_state: dict | None = None,
        shift_state: dict | None = None,
        asset: str | None = None,
    ) -> AggregatedForecast:
        """
        Aggregate forecasts with regime-aware adjustments.
        
        Args:
            model_outputs: Model predictions to aggregate.
            regime_state: Output from HMMRegimeDetector.to_dict().
            shift_state: Output from WassersteinShiftDetector.to_dict().
            asset: Optional asset ticker for adaptive aggregation.
        
        Returns:
            AggregatedForecast with regime-adjusted mu and sigma.
        """
        # Get base aggregation (use aggregate_for_asset if ADAPTIVE and asset provided)
        if self.method == AggregationMethod.ADAPTIVE and asset is not None:
            base_forecast = self.aggregate_for_asset(model_outputs, asset=asset)
        else:
            base_forecast = self.aggregate(model_outputs)
        
        # Apply regime adjustments
        mu_adjusted = base_forecast.mu
        sigma_adjusted = base_forecast.sigma
        
        # Compute total shrinkage factor
        shrinkage_factor = self.base_shrinkage
        vol_scale = 1.0
        
        if regime_state:
            # Increase shrinkage based on regime entropy (uncertainty)
            entropy = regime_state.get("regime_entropy", 0.0)
            regime_shrinkage = regime_state.get("regime_shrinkage_scale", 1.0)
            
            # Higher entropy -> more shrinkage
            shrinkage_factor = self.base_shrinkage + (1 - self.base_shrinkage) * entropy * 0.5
            shrinkage_factor *= regime_shrinkage
            
            # Adjust vol based on regime
            vol_scale = regime_state.get("regime_vol_scale", 1.0)
        
        if shift_state:
            # Additional shrinkage if shift detected
            if shift_state.get("shift_detected", False):
                severity = shift_state.get("shift_severity", 0)
                shift_shrinkage = 1.0 + 0.1 * severity  # 10% more shrinkage per severity level
                shrinkage_factor *= shift_shrinkage
            
            # Multiply risk adjustment
            shift_risk_adj = shift_state.get("shift_risk_adjustment", 1.0)
            vol_scale *= shift_risk_adj
        
        # Apply shrinkage to mu (toward zero)
        # shrinkage_factor > 1 means more shrinkage
        shrinkage_factor = min(shrinkage_factor, 2.0)  # Cap at 2x
        effective_shrink = min(1.0, self.base_shrinkage * shrinkage_factor)
        mu_adjusted = mu_adjusted * (1 - effective_shrink)
        
        # Adjust sigma (lower vol_scale = reduce target vol = increase sigma)
        # Inverting the logic: if vol_scale < 1, we want to be more conservative
        # This means we should increase sigma to reduce position sizes
        if vol_scale < 1.0:
            sigma_adjusted = sigma_adjusted / vol_scale
        
        # Ensure sigma floor
        sigma_adjusted = max(sigma_adjusted, self.sigma_floor)
        
        return AggregatedForecast(
            mu=mu_adjusted,
            sigma=sigma_adjusted,
            weights=base_forecast.weights,
            risk_adjusted_scores=base_forecast.risk_adjusted_scores,
            selected_model=base_forecast.selected_model,
        )
