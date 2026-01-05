# Evaluation Methodology

This document describes the backtesting methodology, data splits, and evaluation metrics.

## Philosophy: Predictive Models as Inputs

**Key Insight**: The model predictions (μ, σ) are *inputs* to the portfolio construction process,
not outputs. The optimizer finds weights that maximize risk-adjusted expected returns while
respecting hard constraints.

The evaluation focuses on:
1. **Prediction Quality**: How accurate are the model's expected return forecasts?
2. **Uncertainty Calibration**: Is the model's uncertainty estimate reliable?
3. **Portfolio Performance**: Does the risk-constrained portfolio perform well?
4. **Constraint Compliance**: Are all constraints satisfied?

---

## Feature Sets and Feature Engineering

The system supports multiple feature sets for systematic ablation studies. Feature sets
control which features are computed and passed to GBM/Bayesian models.

### Feature Set Types

| Feature Set | Description |
|-------------|-------------|
| `baseline` | Core features only (lagged returns, rolling volatility, momentum) |
| `kalman_plus` | Baseline + Kalman-derived features (level, velocity, acceleration, innovation) |
| `wavelets_plus` | Baseline + Wavelet denoising features (denoised return, residual, detail energy) |
| `all` | All available features enabled |

### Kalman-Derived Features

The Kalman filter state estimates can be used as inputs to GBM/Bayesian models, not just as a standalone predictor.
These features are extracted from a constant-acceleration state-space model run on log-prices:

| Feature | Description | Formula |
|---------|-------------|---------|
| `kf_level` | Smoothed log-price level | $\hat{x}_1$ from Kalman state |
| `kf_velocity` | Estimated log-price velocity | $\hat{x}_2$ from Kalman state |
| `kf_acceleration` | Estimated acceleration | $\hat{x}_3$ from Kalman state |
| `kf_smoothed_return` | Velocity normalized by dt | $\hat{x}_2 \cdot dt$ |
| `kf_innovation` | Observation residual (surprise) | $y_t - H\hat{x}_{t|t-1}$ |
| `kf_uncertainty` | State uncertainty | $\sqrt{P_{11}}$ (level variance) |

**Causality**: All Kalman features at time $t$ use only observations from $[0, t]$.

### Wavelet Denoising Features

**WARNING**: Wavelet features are disabled by default due to causality concerns.
Standard DWT is non-causal (uses future data). We implement an expanding window approach:

```
For each time t:
    window = returns[0:t+1]  # Only past data
    denoised = wavelet_denoise(window)
    feature[t] = denoised[-1]  # Last value only
```

| Feature | Description |
|---------|-------------|
| `wavelet_denoised_return` | Wavelet-denoised return using past data only |
| `wavelet_residual` | Original minus denoised (noise component) |
| `wavelet_detail_energy` | Energy in high-frequency detail coefficients |

**References**: Stefan Jansen, "Machine Learning for Algorithmic Trading", Chapter on Wavelets.

### Configuration

```yaml
features:
  set: kalman_plus  # baseline, kalman_plus, wavelets_plus, all
  
  kalman_features:
    enabled: true
    use_existing_filter: true  # Reuse Kalman filter from model layer
    outputs:
      - level
      - velocity
      - acceleration
      - smoothed_return
      - innovation
  
  wavelet_features:
    enabled: false  # Disabled by default due to causality concerns
    wavelet: db6
    mode: per
    levels: 3
    threshold_method: universal
    threshold_scale: 0.5
    min_window: 52
    outputs:
      - denoised_return
      - residual
      - detail_energy
```

### Feature Sweep CLI

Run ablation studies across feature sets:

```bash
# Compare baseline vs kalman_plus vs all features
python -m src.main feature-sweep --sets baseline kalman_plus all -n 52

# Full sweep with output directory
python -m src.main feature-sweep --config config/default.yaml --output-dir results/feature_ablation
```

Output includes:
- Per-set metrics (Sharpe, Sortino, CAGR, Max Drawdown)
- Comparison table ranked by Sharpe ratio
- JSON results for further analysis

## Data Split Strategy

We use a **three-way temporal split** to prevent overfitting and ensure honest evaluation.

```
Time ──────────────────────────────────────────────────────────────────────▶

|◄──────────── TRAIN (60%) ────────────▶|◄─── VAL (20%) ───▶|◄── TEST (20%) ──▶|

                                         │                   │
                                         │                   │
                              Model selection &          Final evaluation
                              hyperparameter tuning      (UNTOUCHED until
                                                         final reporting)
```

### Split Rules

1. **Train**: First 60% of data (chronologically)
   - Used for model training
   - Feature engineering development

2. **Validation**: Middle 20% of data
   - Hyperparameter tuning
   - Model selection (GBM vs alternatives)
   - Walk-forward evaluation during development

3. **Test (Holdout)**: Last 20% of data
   - **NEVER TOUCHED** until final reporting
   - Single evaluation for publication/decision
   - No iterations based on test results

### Configuration

```yaml
evaluation:
  train_ratio: 0.60
  val_ratio: 0.20
  test_ratio: 0.20
  min_train_periods: 52   # 1 year minimum
  min_val_periods: 26     # 6 months minimum
  window_type: expanding  # expanding or rolling
  retrain_frequency: 4    # retrain every 4 weeks
```

---

## Walk-Forward Methodology

We use an **expanding window** approach with weekly rebalancing and periodic retraining.

### Time Alignment (CRITICAL)

All data is aligned to **Friday close** (W-FRI resampling):

```
Week:  t-2       t-1        t         t+1
       Fri       Fri       Fri        Fri
        |         |         |          |
        └─────────┴─────────┴──────────┘
                            │          
        Features[t] use ────┘          │
        data from here                 │
        and earlier                    │
                                       │
        Target[t] = return ────────────┘
        from t to t+1
```

**Guarantee**: At rebalance time t:
- `features[t]` computed from `returns[t-26:t+1]` (inclusive)
- `target[t]` = `returns[t+1]` (the forward return)
- Weights computed at t are applied to the return from t to t+1

### Walk-Forward Algorithm

```
for each rebalance_date in schedule:
    
    # 1. DATA PREPARATION (no lookahead)
    train_end_idx = returns.index.get_loc(rebalance_date)
    returns_train = returns.iloc[:train_end_idx + 1]  # Up to and including t
    features_train = features.iloc[:train_end_idx + 1]
    target_train = target.iloc[:train_end_idx]  # Excludes t (it's the next return)
    
    # 2. MODEL TRAINING (periodic refit)
    if should_retrain(rebalance_date):
        model.fit(features_train, target_train)
    
    # 3. SIGNAL GENERATION
    # Use last row of features (which uses only data ≤ t)
    signals = signal_engine.generate(features_train)
    
    # 4. COVARIANCE ESTIMATION
    Sigma = cov_estimator.estimate(returns_train)
    
    # 5. PORTFOLIO OPTIMIZATION
    weights = optimizer.solve(signals, Sigma, prev_weights)
    
    # 6. STRESS TEST & REPAIR
    if not stress_test.passes(weights):
        weights = stress_test.repair(weights)
    
    # 7. RECORD RESULTS
    weight_history[rebalance_date] = weights
```

### Retraining Strategy

- **Expanding Window**: Training set grows over time (default)
- **Retrain Frequency**: Every N weeks (default: 4 weeks)
- **Early Stopping**: Uses 20% of training data as validation
- **Deterministic Seeds**: Fixed random_state for reproducibility

---

## Leakage Prevention

### Feature Construction Rules

1. **Time Alignment**: All features at time t use only data from times ≤ t
2. **Return Calculation**: Return[t] = (Price[t] / Price[t-1]) - 1
3. **Rolling Statistics**: `rolling(window).mean()` uses only past data
4. **Lag Features**: Explicitly shifted: `feature.shift(lag)`

### Verification Tests

```python
def test_no_feature_leakage():
    """Features at time t should not use data from t+1 or later."""
    for t in test_dates:
        features_t = compute_features(data, as_of=t)
        features_t_minus_1 = compute_features(data, as_of=t - 1)
        
        # Features should only change based on new data at t
        # Not based on future data
        assert features_t depends only on data[:t]
```

### Implementation

- All feature functions take an `as_of` parameter
- Data is filtered before any computation
- Rolling windows use `min_periods` to avoid NaN at edges

---

## Evaluation Metrics

### Model Metrics (per model, per asset)

| Metric | Description | Formula |
|--------|-------------|---------|
| Directional Accuracy | % correct direction predictions | `mean(sign(pred) == sign(actual))` |
| MAE | Mean Absolute Error | `mean(|pred - actual|)` |
| RMSE | Root Mean Square Error | `sqrt(mean((pred - actual)^2))` |
| Spearman Rank | Cross-sectional rank correlation | `spearman(pred_ranks, actual_ranks)` |
| IC (Information Coefficient) | Correlation of predictions with returns | `corr(pred, actual)` |

### Model-Specific Inputs and Outputs

Different models have different input data requirements and output characteristics.

#### GBM Model (Gradient Boosting Machine)

| Aspect | Description |
|--------|-------------|
| **Input** | Tabular feature DataFrame (lagged returns, rolling volatility, momentum, cross-asset features) |
| **Output μ** | XGBoost regression prediction for next-period return |
| **Output σ** | Ensemble uncertainty from quantile predictions or variance across trees |
| **Diagnostics** | Feature importance scores, training metrics |

#### Kalman Model (Constant-Acceleration State-Space)

| Aspect | Description |
|--------|-------------|
| **Input** | Log of price series per asset: `log(price)` |
| **State Vector** | `x = [level, velocity, acceleration]` |
| **Output μ** | Predicted return: $\mu = \hat{y}_{t+1\|t} - \log(p_t)$ |
| **Output σ** | Predictive standard deviation: $\sigma = \sqrt{H P_{t+1\|t} H^T + R}$ |
| **Diagnostics** | Current state estimates (level, velocity, acceleration), state covariance diagonal |

**Kalman Filter Equations**:

$$
\text{State transition: } x_{t+1} = F x_t + w_t, \quad w_t \sim N(0, Q)
$$

$$
\text{Observation: } y_t = H x_t + v_t, \quad v_t \sim N(0, R)
$$

where:
- $F = \begin{bmatrix} 1 & dt & 0.5 dt^2 \\ 0 & 1 & dt \\ 0 & 0 & 1 \end{bmatrix}$ (constant acceleration dynamics)
- $H = [1, 0, 0]$ (observes log-price level)
- $Q = \text{diag}(\sigma_{\text{level}}^2, \sigma_{\text{velocity}}^2, \sigma_{\text{accel}}^2)$
- $R = \sigma_{\text{obs}}^2$

#### Bayesian Model (Bayesian Ridge Regression)

| Aspect | Description |
|--------|-------------|
| **Input** | Tabular feature DataFrame (same as GBM) |
| **Output μ** | Posterior mean prediction for next-period return |
| **Output σ** | Posterior predictive standard deviation |
| **Diagnostics** | Top coefficients, α (weight precision), λ (noise precision), convergence iterations |

**Bayesian Uncertainty Estimation**:

The posterior predictive distribution provides principled uncertainty quantification:

$$
\sigma^2 = \underbrace{\frac{1}{\lambda}}_{\text{noise variance}} + \underbrace{x^T \Sigma_w x}_{\text{weight uncertainty}}
$$

where:
- $\lambda$ = estimated noise precision (inverse variance)
- $\Sigma_w$ = posterior covariance of regression weights
- The first term captures irreducible noise; the second captures model uncertainty

**Key Properties**:
- Uncertainty is higher for inputs far from training distribution (larger $x^T \Sigma_w x$)
- Automatic regularization via evidence-based estimation of α and λ
- Closed-form posterior (no sampling required)

### Model Blending

When multiple models are enabled, predictions are combined using configurable methods:

| Method | μ Combination | σ Combination |
|--------|---------------|---------------|
| **equal_weight** | $\bar{\mu} = \frac{1}{K}\sum_i \mu_i$ | $\sigma^2 = \bar{\sigma^2_i} + \text{Var}(\mu_i)$ |
| **inverse_variance** | $\mu = \sum_i w_i \mu_i$ where $w_i \propto 1/\sigma_i^2$ | $\sigma = \sqrt{1/\sum_i (1/\sigma_i^2)}$ |

The inverse_variance (precision-weighted) method gives more weight to confident predictions,
and the combined uncertainty represents the precision of the ensemble.

### Uncertainty Calibration (if applicable)

| Metric | Description |
|--------|-------------|
| Coverage | % of actuals within predicted intervals |
| Average Width | Mean width of prediction intervals |
| Calibration Error | Deviation from expected coverage |

### Portfolio Metrics

| Metric | Description | Formula |
|--------|-------------|---------|
| Total Return | Cumulative return | `prod(1 + r) - 1` |
| Annualized Return | Annualized total return | `(1 + total_return)^(52/n_weeks) - 1` |
| Volatility | Annualized standard deviation | `std(r) * sqrt(52)` |
| Sharpe Ratio | Risk-adjusted return | `(ann_return - rf) / ann_vol` |
| Max Drawdown | Largest peak-to-trough decline | `max(peak - trough) / peak` |
| Calmar Ratio | Return over drawdown | `ann_return / |max_drawdown|` |
| Sortino Ratio | Return over downside deviation | `ann_return / downside_vol` |

### Risk Metrics

| Metric | Description |
|--------|-------------|
| Average Turnover | Mean weekly turnover |
| Max Turnover | Maximum weekly turnover |
| Leverage Utilization | Average gross exposure |
| Volatility Target Hit Rate | % of periods within target |

### Constraint Metrics

| Metric | Description |
|--------|-------------|
| Constraint Violations | Count of constraint breaches |
| Violation Severity | Magnitude of breaches |
| Stress Test Failures | Count of scenario floor breaches |

---

## Model Report Artifact

Each backtest run produces a model report containing:

### JSON Structure

```json
{
  "run_id": "2024-01-15_143022",
  "config": {...},
  "data_range": {
    "start": "2010-01-01",
    "end": "2024-01-01",
    "train_end": "2020-01-01",
    "val_end": "2022-01-01"
  },
  "model_metrics": {
    "SPY": {
      "directional_accuracy": 0.54,
      "mae": 0.018,
      "rmse": 0.025,
      "ic": 0.12
    },
    ...
  },
  "feature_importance": {
    "SPY": {
      "lag_1_return": 0.15,
      "rolling_vol_20": 0.12,
      ...
    }
  },
  "portfolio_metrics": {
    "total_return": 0.85,
    "annualized_return": 0.12,
    "volatility": 0.09,
    "sharpe_ratio": 1.2,
    "max_drawdown": -0.15
  },
  "constraint_violations": {
    "total": 0,
    "by_type": {}
  },
  "residual_diagnostics": {
    "mean": 0.001,
    "std": 0.02,
    "skew": -0.1,
    "kurtosis": 3.2
  }
}
```

### Markdown Report

Auto-generated summary for review:

```markdown
# Backtest Report: 2024-01-15

## Performance Summary
- **Sharpe Ratio**: 1.20
- **Annual Return**: 12.0%
- **Max Drawdown**: -15.0%

## Constraint Compliance
✅ All constraints satisfied (0 violations)

## Model Quality
| Asset | Dir. Acc. | IC | RMSE |
|-------|-----------|-----|------|
| SPY   | 54%       | 0.12 | 2.5% |
...
```

---

## Walk-Forward vs Rolling Window

### Expanding Window (Default)

- Training data grows: `[start, t]`
- More data, potentially more stable
- May include stale data from distant past

### Rolling Window (Optional)

- Fixed training window: `[t - window, t]`
- Adapts faster to regime changes
- May have less data, more variance

**Configuration**:

```yaml
evaluation:
  window_type: expanding  # or 'rolling'
  rolling_window_weeks: 156  # 3 years if rolling
```

---

## Reproducibility

### Data Pipeline Consistency

The `demo` and `feature-sweep` commands use a **unified data loader** to ensure identical
data processing. This prevents discrepancies caused by different price columns, resampling
methods, or date handling.

#### Key Guarantees

| Aspect | Guarantee |
|--------|-----------|
| **Price Field** | `Adj Close` used for all known ETFs (SPY, QQQ, etc.) |
| **Weekly Resampling** | `W-FRI` (Friday close) consistent across all commands |
| **Date Handling** | yfinance end date is exclusive (handled consistently) |
| **Returns Calculation** | Simple returns: `pct_change()` on weekly prices |
| **NaN Handling** | `dropna()` after resampling, then align indices |

#### Unified Data Loader

Both `demo` and `feature-sweep` use `src.data.download_and_process()`:

```python
from src.data import download_and_process

weekly_prices, weekly_returns, fingerprint = download_and_process(
    tickers=["SPY", "QQQ", "TLT", "GLD", "IEF"],
    start_date="2015-01-01",
    end_date="2024-01-01",
    cache_dir=Path("data/processed"),
    force_adj_close=True,  # Use Adj Close for ETFs
)
```

### Data Fingerprinting

Every run saves a `data_fingerprint.json` file containing:

```json
{
  "data_source": {
    "price_field_used": "Adj Close",
    "tickers": ["SPY", "QQQ", "TLT", "GLD", "IEF"],
    "raw_start_date": "2015-01-01",
    "raw_end_date": "2024-01-01"
  },
  "weekly_prices": {
    "start_date": "2015-01-09",
    "end_date": "2023-12-29",
    "row_count": 468,
    "columns": ["SPY", "QQQ", "TLT", "GLD", "IEF"],
    "sha256_hash": "a3b8c9d..."
  },
  "weekly_returns": {
    "start_date": "2015-01-16",
    "end_date": "2023-12-29",
    "row_count": 467,
    "sha256_hash": "e4f5g6h..."
  },
  "rebalances": {
    "dates": ["2015-03-06", "2015-03-13", ...],
    "count": 420
  },
  "metadata": {
    "generated_at": "2024-01-15T10:30:00",
    "loader_version": "1.0.0"
  }
}
```

#### Verifying Consistency

Compare fingerprints between runs:

```python
from src.data import verify_fingerprints_match

matches, differences = verify_fingerprints_match(
    Path("runs/demo/data_fingerprint.json"),
    Path("runs/feature_sweep/baseline/data_fingerprint.json"),
)

if not matches:
    print(f"Data mismatch: {differences}")
```

### Random Seed Control

All randomness is seeded:

```yaml
random_seed: 42
```

Applies to:
- Train/validation splits
- Model random states (GBM `random_state`)
- Bootstrap samples
- Scenario sampling

### Run Metadata

Feature sweep runs also save `run_metadata.json` with full configuration:

```json
{
  "run_id": "baseline_20240115_103000",
  "timestamp": "2024-01-15T10:30:00",
  "feature_set": "baseline",
  "evaluation": {
    "train_ratio": 0.6,
    "val_ratio": 0.2,
    "test_ratio": 0.2
  },
  "models": {
    "enabled_models": ["gbm", "kalman", "bayesian"],
    "aggregator_method": "equal_weight"
  }
}
```

---

## BacktestEngineV2: Walk-Forward with Calibration

The `BacktestEngineV2` implements a refined walk-forward methodology with per-rebalance
train/validation splits and uncertainty calibration.

### Per-Rebalance Data Splits

For each rebalance date $t$, data is split into three windows:

```
Time ────────────────────────────────────────────────────────▶

|◄──── Train Window ─────▶|◄─ Val Window ─▶|◄── Decision ──▶|
                                            │
                                            t (rebalance date)
```

- **Train Window**: Data for model fitting
  - If `train_window_weeks = "expanding"`: all data before validation
  - If `train_window_weeks = 52`: rolling 52-week window
  
- **Validation Window**: Data for calibration (configurable, default 26 weeks)
  - Ends at $t-1$ (never includes $t$)
  - Used to compute calibration factors
  
- **Decision Point**: Features at $t$ used for predictions

**Critical**: Neither train nor validation windows include any data from time $t$ or later.

### Configuration

```yaml
evaluation:
  split:
    train_window_weeks: "expanding"  # or integer for rolling
    val_window_weeks: 26             # 6 months of validation
    warmup_weeks: 52                 # skip first year
    rebalance_frequency: "W-FRI"     # weekly on Fridays
```

---

## Sigma Calibration Methodology

Sigma calibration adjusts model-predicted uncertainties to match observed forecast errors.
This is critical for proper position sizing, where positions are inversely proportional to sigma.

### The Problem

Models often produce poorly-calibrated uncertainty estimates:
- **Overconfident**: $\sigma$ too small → excessive positions → large drawdowns
- **Underconfident**: $\sigma$ too large → tiny positions → missed opportunities

### Calibration Math

Given validation predictions $(\mu_{val}, \sigma_{val})$ and actual returns $y_{val}$:

1. Compute residuals: $r = y_{val} - \mu_{val}$
2. Compute RMS residual: $\text{rms}_r = \sqrt{\frac{1}{n}\sum_i r_i^2}$
3. Compute RMS predicted sigma: $\text{rms}_\sigma = \sqrt{\frac{1}{n}\sum_i \sigma_i^2}$
4. Scale factor: $s = \frac{\text{rms}_r}{\text{rms}_\sigma}$
5. Calibrated sigma: $\sigma_{cal} = \text{clip}(s \cdot \sigma, \sigma_{floor}, \sigma_{cap})$

### Interpretation

- $s \approx 1.0$: Model is well-calibrated
- $s > 1$: Model is overconfident (needs upward adjustment)
- $s < 1$: Model is underconfident (needs downward adjustment)

### Why RMS, Not Mean?

RMS matching is more robust than mean matching:
- Handles outliers better
- Preserves the shape of the sigma distribution
- Standard approach in probabilistic forecasting

### Implementation

```python
from src.models.calibration import SigmaCalibrator

calibrator = SigmaCalibrator(
    sigma_floor=0.001,   # Minimum 0.1% weekly
    sigma_cap=0.10,      # Maximum 10% weekly
    method="rms_match",  # or "std_match"
)

result = calibrator.calibrate(y_val, mu_val, sigma_val)
# result.scale_factor: the multiplicative adjustment
# result.was_clipped: True if scale_factor was clipped to [0.1, 10]
```

### Per-Model, Per-Asset Calibration

Calibration is performed independently for each (model, asset) pair because:
- Different models have different error structures
- Different assets have different volatility regimes
- This allows the optimizer to weight predictions appropriately

### Configuration

```yaml
evaluation:
  calibration:
    enabled: true
    sigma_floor: 0.001   # Weekly sigma floor (0.1%)
    sigma_cap: 0.10      # Weekly sigma cap (10%)
    method: "rms_match"  # or "std_match"
```

---

## Forecast Aggregation

When multiple models are enabled, forecasts are aggregated using the `ForecastAggregator`.

### Precision-Weighted Combination

The default method is **precision-weighted** averaging, which gives more weight to
confident (low-sigma) predictions:

$$
\mu_{agg} = \frac{\sum_i \mu_i / \sigma_i^2}{\sum_i 1/\sigma_i^2}
$$

$$
\sigma_{agg} = \sqrt{\frac{1}{\sum_i 1/\sigma_i^2}}
$$

### Interpretation

- Models with smaller $\sigma$ get more influence on the combined forecast
- The combined $\sigma$ is smaller than any individual $\sigma$ (precision adds)
- This is equivalent to treating predictions as independent Gaussian observations

### Why Precision Weighting?

1. **Risk-First Philosophy**: Uncertainty matters. A model that says "I'm not sure"
   should have less influence than one that says "I'm confident."

2. **Natural Information Combination**: If two independent sources estimate the same
   quantity, the optimal combination weights by precision.

3. **Incentive Alignment**: Encourages models to be honest about uncertainty. An
   overconfident model will be calibrated down, reducing its effective weight.

### Alternative Methods

| Method | μ Combination | σ Combination |
|--------|---------------|---------------|
| **equal_weight** | Simple average | $\sqrt{\bar{\sigma}^2 + \text{Var}(\mu)}$ |
| **precision_weighted** | Precision-weighted | $1/\sqrt{\sum 1/\sigma^2}$ |

### Model Selection: Pick Best by Validation

An alternative to blending is to select the single best model based on validation performance:

```yaml
signals:
  aggregation_method: "pick_best"
  pick_best_by_validation:
    metric: "sharpe"        # or "rmse", "mae", "directional_accuracy"
    lookback_weeks: 26      # validation window for selection
```

This selects the model with the best metric on recent validation data for each rebalance.

---

## Backtest Engine V2 Algorithm

```python
for each rebalance_date in schedule:
    
    # 1. SPLIT DATA (no lookahead)
    train_idx, val_idx = get_train_val_indices(rebalance_date)
    
    # 2. FIT MODELS on training data
    for model in enabled_models:
        model.fit(features_train, target_train)
    
    # 3. CALIBRATE SIGMAS using validation data
    for model in enabled_models:
        mu_val, sigma_val = model.predict(features_val)
        scale_factor = calibrate(y_val, mu_val, sigma_val)
        calibration_state[model] = scale_factor
    
    # 4. PREDICT at decision point
    for model in enabled_models:
        mu, sigma = model.predict(features_decision)
        sigma_calibrated = scale_factor * sigma
        predictions[model] = (mu, sigma_calibrated)
    
    # 5. AGGREGATE forecasts across models
    mu_agg, sigma_agg, weights = aggregator.aggregate(predictions)
    
    # 6. ESTIMATE COVARIANCE
    Sigma = cov_estimator.estimate(returns_train)
    
    # 7. OPTIMIZE PORTFOLIO
    weights = optimizer.solve(mu_agg, sigma_agg, Sigma, prev_weights)
    
    # 8. STRESS TEST & REPAIR
    if not stress_test.passes(weights):
        weights = stress_test.repair(weights)
    
    # 9. RECORD everything for analysis
    record = RebalanceRecord(
        date=rebalance_date,
        weights=weights,
        calibration_state=calibration_state,
        aggregator_weights=weights,
    )
```

---

## CLI: Running Backtest V2

```bash
# Run full backtest
python -m src.main backtest v2 --config config/default.yaml

# Limit rebalances for testing
python -m src.main backtest v2 --config config/default.yaml --max-rebalances 10

# Dry run (load data only)
python -m src.main backtest v2 --config config/default.yaml --dry-run

# Custom output directory
python -m src.main backtest v2 --output-dir artifacts/my_run
```

### Output Artifacts

| File | Description |
|------|-------------|
| `weights_history.csv` | Portfolio weights at each rebalance |
| `returns_history.csv` | Portfolio returns |
| `run_config.yaml` | Configuration snapshot |
| `report.json` | Full metrics and diagnostics |
| `report.md` | Human-readable summary |
| `calibration_stats.csv` | Per-rebalance calibration factors |
| `aggregator_weights.csv` | Per-rebalance model weights |

---

## Risk-First Philosophy

The entire evaluation methodology is built on a **risk-first** philosophy:

1. **Uncertainty is First-Class**: Every prediction includes $\sigma$, not just $\mu$.
   Calibration ensures this $\sigma$ is meaningful.

2. **Position Sizing by Confidence**: The optimizer naturally allocates more to assets
   where models are confident (low $\sigma$) and less where uncertain.

3. **Hard Constraints Are Hard**: Volatility targets, leverage limits, and scenario
   floors are never violated, even if it means taking no positions.

4. **Honest Evaluation**: Separate train/val/test splits, walk-forward methodology,
   and no peeking at future data.

This approach may produce lower returns in bull markets, but provides robust
protection during drawdowns—the primary goal for a risk manager.
---

## Tearsheet & Decision Trace Viewer

### Tearsheet Generation

The reporting module generates a self-contained HTML tearsheet with 10+ embedded charts:

```python
from src.reporting import generate_tearsheet

tearsheet_path = generate_tearsheet(
    result=backtest_result,  # BacktestResultV2
    output_dir="runs/demo",
    title="Backtest Tearsheet",
)
```

**Charts Included**:
- Equity curve (with optional benchmark overlay)
- Drawdown over time
- Rolling 12-week volatility vs target
- Rolling 26-week Sharpe ratio
- Returns histogram with normal fit
- Portfolio turnover over time
- Gross/net exposure over time
- Realized vs target volatility scatter
- Ensemble model weights (if multi-model)
- Constraint binding frequency bar chart

Charts are embedded as base64-encoded PNGs for self-contained HTML distribution.

**CLI Command**:
```bash
# Generate tearsheet from existing run
python -m src.main report tearsheet --run-dir runs/demo --title "My Backtest"
```

### Decision Trace Viewer

The Streamlit-based trace viewer provides interactive exploration of rebalance decisions:

```bash
# Install optional viewer dependencies
pip install portfolio-risk-agent[viewer]

# Launch the viewer
streamlit run apps/trace_viewer.py -- --trace-path runs/demo/decision_trace.parquet
```

**Features**:
- Date range filtering
- Filter by binding constraint type
- Filter by stress test pass/fail
- Per-rebalance detail view (weights, adjustments, constraints)
- Export filtered data to CSV or Parquet

### Demo Command

A one-command demo downloads real market data and runs a complete backtest:

```bash
python -m src.main demo \
    --config config/default.yaml \
    --start 2020-01-01 \
    --end 2023-12-31 \
    --output-dir runs/demo
```

**Output Files**:
| File | Description |
|------|-------------|
| `tearsheet.html` | Self-contained HTML tearsheet with embedded charts |
| `decision_trace.parquet` | Full decision log for trace viewer |
| `decision_trace_summary.json` | Summary statistics (binding frequencies, etc.) |
| `backtest_result.pkl` | Pickled BacktestResultV2 for regeneration |
| `report.md` | Human-readable summary |
| `charts/` | Individual chart PNGs |
| `README.md` | Instructions for viewing outputs |