# Ensemble Forecast Aggregation

This document describes how the **ForecastAggregator** combines predictions from
multiple models (Kalman Filter, GBM, Bayesian Regression) into a single per-asset
(μ, σ) forecast for the portfolio optimizer.

## Risk-First Philosophy

The aggregator is designed around the principle that **uncertainty matters as much
as expected return**. Models that are more confident (lower σ) receive higher weight,
ensuring that positions are sized appropriately based on conviction.

Key principles:

1. **Never overfit to point estimates** - always consider the full (μ, σ) distribution
2. **Reward calibrated uncertainty** - models with good calibration get higher influence
3. **Preserve conservatism** - combined σ reflects true aggregation uncertainty
4. **No lookahead** - all validation metrics use only past data

## Aggregation Methods

### Precision-Weighted (Default)

The default method uses **inverse-variance weighting**, where each model's weight is
proportional to the precision (inverse variance) of its predictions.

#### Formulas

Given predictions from $n$ models with expected returns $\mu_i$ and uncertainties $\sigma_i$:

**Precision weights:**
$$w_i = \frac{1}{\sigma_i^2 + \epsilon}$$

**Normalized weights:**
$$\hat{w}_i = \frac{w_i}{\sum_{j=1}^{n} w_j}$$

**Combined expected return:**
$$\mu_{\text{ens}} = \sum_{i=1}^{n} \hat{w}_i \cdot \mu_i$$

**Combined uncertainty (conservative):**
$$\sigma_{\text{ens}} = \sqrt{\frac{1}{\sum_{i=1}^{n} \frac{1}{\sigma_i^2 + \epsilon}}}$$

Where $\epsilon = 10^{-8}$ for numerical stability.

#### Why Precision Weighting?

- **Bayesian interpretation**: This is the optimal weighting under Gaussian assumptions
- **Self-correcting**: Poorly calibrated models naturally get down-weighted
- **Conservative**: The combined σ is always ≤ min(σᵢ), reflecting increased confidence from multiple agreeing sources

### Equal Weight

Simple averaging of all model predictions:

$$\mu_{\text{ens}} = \frac{1}{n} \sum_{i=1}^{n} \mu_i$$

$$\sigma_{\text{ens}} = \sqrt{\frac{1}{n}\sum_{i=1}^{n} \sigma_i^2 + \text{Var}(\mu_1, ..., \mu_n)}$$

The equal-weight σ formula includes **model disagreement** as an additional source of
uncertainty, which is ignored by precision weighting.

### Pick Best by Validation

Instead of combining, select the single best-performing model based on rolling
validation metrics.

**Selection criteria:**

1. If validation metrics exist: pick model with highest average IC (Information Coefficient)
2. Otherwise: pick model with lowest σ (most confident)

**Validation metric tracking:**

- Uses a rolling window of the last 52 periods (≈ 1 year weekly)
- IC is calculated as Spearman correlation between predictions and realized returns
- Metrics are updated after each prediction via `update_validation_metrics()`

**When to use:**

- When models are very different in nature (e.g., momentum vs. mean-reversion)
- When you want to avoid diluting a strong signal
- In regime-switching environments where one model excels at a time

## Risk-Adjusted Scores

For diagnostics, the aggregator computes a risk-adjusted score for each model:

$$\text{score}_i = \frac{\mu_i}{\sigma_i + \epsilon}$$

This can be interpreted as a Sharpe-ratio-like metric and helps identify which
models are contributing most useful signals.

## Sigma Floor

To prevent over-confidence, a minimum uncertainty floor is enforced:

$$\sigma_{\text{final}} = \max(\sigma_{\text{ens}}, \sigma_{\text{floor}})$$

Default: `sigma_floor = 0.001` (0.1%)

This prevents the optimizer from taking extreme positions when models artificially
report very low uncertainty.

## Configuration

In `settings.yaml`:

```yaml
signals:
  combination_method: "precision_weighted"  # or "equal_weight", "pick_best_by_validation"
  use_forecast_aggregator: true
  sigma_floor: 0.001
```

Or via `SignalConfig`:

```python
from src.config.settings import SignalConfig, CombinationMethod

config = SignalConfig(
    combination_method=CombinationMethod.PRECISION_WEIGHTED,
    use_forecast_aggregator=True,
    sigma_floor=0.001,
)
```

## API Reference

### ForecastAggregator

```python
from src.signals.forecast_aggregator import (
    ForecastAggregator,
    AggregationMethod,
    AggregatedForecast,
)

# Create aggregator
aggregator = ForecastAggregator(
    method=AggregationMethod.PRECISION_WEIGHTED,
    sigma_floor=0.001,
)

# Aggregate model outputs
from src.models.model_provider import ModelOutput

model_outputs = {
    "kalman": ModelOutput(mu=0.04, sigma=0.015),
    "gbm": ModelOutput(mu=0.02, sigma=0.025),
    "bayesian": ModelOutput(mu=0.06, sigma=0.01),
}

result: AggregatedForecast = aggregator.aggregate(model_outputs)

print(f"Combined μ: {result.mu:.4f}")
print(f"Combined σ: {result.sigma:.4f}")
print(f"Weights: {result.weights}")
print(f"Risk-adjusted scores: {result.risk_adjusted_scores}")

# Convert back to ModelOutput for downstream use
final_output: ModelOutput = result.to_model_output()
```

### AggregatedForecast

```python
@dataclass
class AggregatedForecast:
    mu: float                                    # Combined expected return
    sigma: float                                 # Combined uncertainty
    weights: dict[str, float] | None             # Model weights used
    risk_adjusted_scores: dict[str, float] | None # μ/σ for each model
    selected_model: str | None                   # For pick_best method
    
    def to_model_output(self) -> ModelOutput:
        """Convert to standard ModelOutput."""
```

### Updating Validation Metrics

For the `pick_best_by_validation` method:

```python
# After observing realized returns
predictions = {"kalman": 0.04, "gbm": 0.02, "bayesian": 0.06}
actual_return = 0.035

aggregator.update_validation_metrics(predictions, actual_return)
```

## Integration with SignalEngine

The `SignalEngine` automatically uses `ForecastAggregator` when
`use_forecast_aggregator=True` in the signal config. The aggregation
happens in `_combine_predictions()`:

```
┌─────────────────────────────────────────────────────────────────┐
│                        SignalEngine                             │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   ┌──────────┐   ┌──────────┐   ┌──────────┐                   │
│   │  Kalman  │   │   GBM    │   │ Bayesian │                   │
│   │ (μ₁,σ₁)  │   │ (μ₂,σ₂)  │   │ (μ₃,σ₃)  │                   │
│   └────┬─────┘   └────┬─────┘   └────┬─────┘                   │
│        │              │              │                          │
│        └──────────────┼──────────────┘                          │
│                       ▼                                         │
│              ┌────────────────┐                                 │
│              │ ForecastAggregator                               │
│              │ ───────────────                                  │
│              │ precision_weighted()                             │
│              │ equal_weight()                                   │
│              │ pick_best()                                      │
│              └────────┬───────┘                                 │
│                       ▼                                         │
│              ┌────────────────┐                                 │
│              │ AggregatedForecast                               │
│              │ (μ_ens, σ_ens) │                                 │
│              └────────┬───────┘                                 │
│                       ▼                                         │
│              ┌────────────────┐                                 │
│              │  SignalOutput  │ → Optimizer                     │
│              └────────────────┘                                 │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## Example: Comparing Methods

```python
from src.signals.forecast_aggregator import ForecastAggregator, AggregationMethod
from src.models.model_provider import ModelOutput

outputs = {
    "confident": ModelOutput(mu=0.05, sigma=0.01),  # High conviction
    "uncertain": ModelOutput(mu=0.02, sigma=0.04),  # Low conviction
}

# Precision weighted: confident model dominates
pw = ForecastAggregator(method=AggregationMethod.PRECISION_WEIGHTED)
result_pw = pw.aggregate(outputs)
# μ ≈ 0.048 (close to confident model)
# weights: confident ≈ 0.94, uncertain ≈ 0.06

# Equal weight: both models equal
ew = ForecastAggregator(method=AggregationMethod.EQUAL_WEIGHT)
result_ew = ew.aggregate(outputs)
# μ = 0.035 (simple average)
# weights: confident = 0.5, uncertain = 0.5
```

## References

- [Bayesian Model Averaging](https://en.wikipedia.org/wiki/Bayesian_model_averaging)
- [Inverse Variance Weighting](https://en.wikipedia.org/wiki/Inverse-variance_weighting)
- [Optimal Portfolio Estimation](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2544621)
