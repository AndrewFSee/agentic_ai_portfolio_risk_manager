# Architecture

## Overview

The Portfolio Construction Agent follows a modular architecture with clear separation of concerns.
Each component has a single responsibility and communicates through well-defined interfaces.

## Component Diagram

```
┌─────────────────────────────────────────────────────────────────────────────────────────┐
│                                    PORTFOLIO AGENT                                       │
│                                                                                          │
│  ┌─────────────────────────────────────────────────────────────────────────────────────┐│
│  │                               CONFIGURATION LAYER                                    ││
│  │                                                                                      ││
│  │  config/default.yaml ──────▶ src/config/settings.py (Pydantic Models)              ││
│  │                                                                                      ││
│  └─────────────────────────────────────────────────────────────────────────────────────┘│
│                                           │                                              │
│                                           ▼                                              │
│  ┌─────────────────────────────────────────────────────────────────────────────────────┐│
│  │                                  DATA LAYER                                          ││
│  │                                                                                      ││
│  │  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐                 ││
│  │  │   Downloader    │───▶│   Preprocessor  │───▶│ Feature Engine  │                 ││
│  │  │                 │    │                 │    │                 │                 ││
│  │  │ • yfinance API  │    │ • Weekly resamp │    │ • Lagged rets   │                 ││
│  │  │ • Raw prices    │    │ • Returns calc  │    │ • Rolling vol   │                 ││
│  │  │ • to data/raw/  │    │ • Alignment     │    │ • Momentum      │                 ││
│  │  │                 │    │ • to parquet    │    │ • Cross-asset   │                 ││
│  │  └─────────────────┘    └─────────────────┘    └─────────────────┘                 ││
│  │                                                         │                           ││
│  │                                                         ▼                           ││
│  │                                              data/processed/*.parquet               ││
│  └─────────────────────────────────────────────────────────────────────────────────────┘│
│                                           │                                              │
│                                           ▼                                              │
│  ┌─────────────────────────────────────────────────────────────────────────────────────┐│
│  │                                 SIGNAL LAYER                                         ││
│  │                                                                                      ││
│  │  ┌─────────────────────────────────────────────────────────────────────────────┐   ││
│  │  │                           Signal Engine                                      │   ││
│  │  │                                                                              │   ││
│  │  │  Orchestrates multiple model providers and returns standardized output:     │   ││
│  │  │                                                                              │   ││
│  │  │    SignalOutput:                                                             │   ││
│  │  │      - mu: Dict[str, float]           # Expected return per asset           │   ││
│  │  │      - sigma_model: Dict[str, float]  # Predictive uncertainty per asset    │   ││
│  │  │      - meta: Dict[str, Any]           # Diagnostics, importances, etc.      │   ││
│  │  │                                                                              │   ││
│  │  └──────────────────────────────────────────────────────────────────────────────┘   ││
│  │                         │                   │                   │                   ││
│  │                         ▼                   ▼                   ▼                   ││
│  │  ┌─────────────────────────┐  ┌──────────────────────────┐  ┌──────────────────────┐││
│  │  │  GBM Model Provider     │  │ Kalman Model Provider    │  │ Bayesian Model       │││
│  │  │                         │  │                          │  │                      │││
│  │  │ • XGBoost regressor     │  │ • Const-accel state-space│  │ • BayesianRidge      │││
│  │  │ • Tabular features      │  │ • State: [lvl,vel,acc]   │  │ • Tabular features   │││
│  │  │ • Ensemble uncertainty  │  │ • Observes log(price)    │  │ • Posterior predict. │││
│  │  │ • sklearn-compat API    │  │ • σ from state covariance│  │ • σ² = noise+x'Σx   │││
│  │  │                         │  │                          │  │                      │││
│  │  └─────────────────────────┘  └──────────────────────────┘  └──────────────────────┘││
│  │                                                                                      ││
│  │  Model Blending (when multiple models enabled):                                      ││
│  │  • equal_weight: μ = mean(μ_i), σ² = mean(σ_i²) + var(μ_i)                          ││
│  │  • inverse_variance: w_i ∝ 1/σ_i², μ = Σw_i·μ_i, σ = √(1/Σ(1/σ_i²))                ││
│  │                                                                                      ││
│  └─────────────────────────────────────────────────────────────────────────────────────┘│
│                                           │                                              │
│                                           ▼                                              │
│  ┌─────────────────────────────────────────────────────────────────────────────────────┐│
│  │                                  RISK LAYER                                          ││
│  │                                                                                      ││
│  │  ┌─────────────────────────────┐      ┌─────────────────────────────────────────┐  ││
│  │  │    Covariance Estimator     │      │         Stress Tester                   │  ││
│  │  │                             │      │                                         │  ││
│  │  │ • Sample covariance         │      │ • Historical scenario sampling          │  ││
│  │  │ • EWMA covariance           │      │ • Equity crash scenarios                │  ││
│  │  │ • Shrinkage (stub)          │      │ • Bond crash scenarios                  │  ││
│  │  │                             │      │ • Inflation shock scenarios             │  ││
│  │  │ Output: Σ (N×N matrix)      │      │ • Portfolio loss distribution           │  ││
│  │  │                             │      │                                         │  ││
│  │  └─────────────────────────────┘      └─────────────────────────────────────────┘  ││
│  │                                                                                      ││
│  └─────────────────────────────────────────────────────────────────────────────────────┘│
│                                           │                                              │
│                                           ▼                                              │
│  ┌─────────────────────────────────────────────────────────────────────────────────────┐│
│  │                              OPTIMIZATION LAYER                                      ││
│  │                                                                                      ││
│  │  ┌───────────────┐  ┌──────────────────────┐  ┌────────────────────────────────┐   ││
│  │  │   Objective   │  │     Constraints      │  │          Solver                │   ││
│  │  │               │  │                      │  │                                │   ││
│  │  │ max μ'w       │  │ • sum(w) = 1        │  │ • CVXPY problem formulation   │   ││
│  │  │ - λ_risk w'Σw │  │ • sum|w| ≤ L_max    │  │ • ECOS/OSQP solver            │   ││
│  │  │ - λ_tc |Δw|   │  │ • w_min ≤ w ≤ w_max │  │ • Feasibility checking        │   ││
│  │  │               │  │ • w'Σw ≤ σ²_target  │  │ • Solution extraction         │   ││
│  │  │ Uncertainty:  │  │ • |w - w_prev| ≤ τ  │  │                                │   ││
│  │  │ μ_adj = μ/(1  │  │ • RC constraints    │  │                                │   ││
│  │  │   +k·σ_model) │  │   [STUB - RESEARCH] │  │                                │   ││
│  │  │               │  │ • CVaR [STUB]       │  │                                │   ││
│  │  └───────────────┘  └──────────────────────┘  └────────────────────────────────┘   ││
│  │                                                                                      ││
│  └─────────────────────────────────────────────────────────────────────────────────────┘│
│                                           │                                              │
│                                           ▼                                              │
│  ┌─────────────────────────────────────────────────────────────────────────────────────┐│
│  │                               POST-OPTIMIZATION                                      ││
│  │                                                                                      ││
│  │  ┌─────────────────────────────────────────────────────────────────────────────┐   ││
│  │  │                        Stress Test Validation                                │   ││
│  │  │                                                                              │   ││
│  │  │  1. Apply optimized weights to historical stress scenarios                  │   ││
│  │  │  2. Check: min(scenario_returns) ≥ scenario_floor                           │   ││
│  │  │  3. If violated: REPAIR STEP - reduce exposure proportionally               │   ││
│  │  │  4. Output: final_weights (stress-tested)                                   │   ││
│  │  │                                                                              │   ││
│  │  └─────────────────────────────────────────────────────────────────────────────┘   ││
│  │                                                                                      ││
│  └─────────────────────────────────────────────────────────────────────────────────────┘│
│                                           │                                              │
│                                           ▼                                              │
│  ┌─────────────────────────────────────────────────────────────────────────────────────┐│
│  │                               BACKTEST ENGINE                                        ││
│  │                                                                                      ││
│  │  ┌─────────────────────────────────────────────────────────────────────────────┐   ││
│  │  │                         Walk-Forward Loop                                    │   ││
│  │  │                                                                              │   ││
│  │  │  for each rebalance_date in weekly_dates:                                   │   ││
│  │  │      1. Get data up to rebalance_date (no leakage)                          │   ││
│  │  │      2. Train/update models (if needed)                                     │   ││
│  │  │      3. Generate signals (μ, σ_model)                                       │   ││
│  │  │      4. Estimate covariance Σ                                               │   ││
│  │  │      5. Optimize weights                                                     │   ││
│  │  │      6. Stress test and repair                                              │   ││
│  │  │      7. Record weights and metrics                                          │   ││
│  │  │      8. Compute realized returns for next period                            │   ││
│  │  │                                                                              │   ││
│  │  └─────────────────────────────────────────────────────────────────────────────┘   ││
│  │                                                                                      ││
│  │  ┌────────────────────────────┐  ┌────────────────────────────────────────────┐    ││
│  │  │     Metrics Calculator     │  │           Artifact Logger                  │    ││
│  │  │                            │  │                                            │    ││
│  │  │ • Sharpe ratio             │  │ • weights_history.parquet                  │    ││
│  │  │ • Max drawdown             │  │ • model_report.json                        │    ││
│  │  │ • Volatility               │  │ • backtest_summary.md                      │    ││
│  │  │ • Turnover                 │  │ • constraint_violations.csv               │    ││
│  │  │ • Constraint violations    │  │                                            │    ││
│  │  │                            │  │                                            │    ││
│  │  └────────────────────────────┘  └────────────────────────────────────────────┘    ││
│  │                                                                                      ││
│  └─────────────────────────────────────────────────────────────────────────────────────┘│
│                                                                                          │
└─────────────────────────────────────────────────────────────────────────────────────────┘
```

## Data Flow

```
                    ┌────────────┐
                    │  yfinance  │
                    └─────┬──────┘
                          │ Daily OHLCV
                          ▼
                    ┌────────────┐
                    │  data/raw  │
                    └─────┬──────┘
                          │ Resample to weekly
                          ▼
              ┌───────────────────────┐
              │   Preprocessor        │
              │   • Weekly returns    │
              │   • Alignment         │
              └───────────┬───────────┘
                          │
                          ▼
              ┌───────────────────────┐
              │   Feature Engine      │
              │   • Lagged returns    │
              │   • Rolling stats     │
              │   • Cross-asset       │
              │   • Kalman features   │
              │   • Wavelet features  │
              └───────────┬───────────┘
                          │
                          ▼
              ┌───────────────────────┐
              │  data/processed/      │
              │   • features.parquet  │
              │   • returns.parquet   │
              └───────────────────────┘
```

## Feature Engineering Pipeline

The `FeatureEngineV2` supports configurable feature sets with advanced extractors.

### Feature Set Architecture

```
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                                 FEATURE ENGINE                                       │
│                                                                                      │
│  ┌─────────────────────────────────────────────────────────────────────────────────┐│
│  │                            Baseline Features (FEATURE_SPECS)                     ││
│  │                                                                                  ││
│  │  • ret_lag_1..4  (lagged returns)                                               ││
│  │  • vol_4, vol_8, vol_12, vol_26  (rolling volatility at various windows)        ││
│  │  • mom_4, mom_8, mom_12  (momentum signals)                                     ││
│  │  • ret_spy, ret_tlt, ret_gld  (cross-asset returns)                             ││
│  │                                                                                  ││
│  └─────────────────────────────────────────────────────────────────────────────────┘│
│                                          │                                           │
│                                          ▼                                           │
│  ┌─────────────────────────────────────────────────────────────────────────────────┐│
│  │                         Advanced Feature Engine (optional)                       ││
│  │                                                                                  ││
│  │  ┌─────────────────────────┐  ┌─────────────────────────┐  ┌──────────────────┐ ││
│  │  │ Kalman Feature Extractor│  │ Wavelet Feature Extractor│  │ Additional       │ ││
│  │  │                         │  │                          │  │                  │ ││
│  │  │ • kf_level             │  │ • wavelet_denoised       │  │ • spy_corr       │ ││
│  │  │ • kf_velocity          │  │ • wavelet_residual       │  │ • term_spread    │ ││
│  │  │ • kf_acceleration      │  │ • wavelet_detail_energy  │  │                  │ ││
│  │  │ • kf_smoothed_return   │  │                          │  │                  │ ││
│  │  │ • kf_innovation        │  │ (off by default - causal │  │                  │ ││
│  │  │ • kf_uncertainty       │  │  concerns with DWT)      │  │                  │ ││
│  │  │                         │  │                          │  │                  │ ││
│  │  └─────────────────────────┘  └─────────────────────────┘  └──────────────────┘ ││
│  │                                                                                  ││
│  └─────────────────────────────────────────────────────────────────────────────────┘│
│                                          │                                           │
│                                          ▼                                           │
│  ┌─────────────────────────────────────────────────────────────────────────────────┐│
│  │                              Feature Set Selection                               ││
│  │                                                                                  ││
│  │  baseline:      [lagged_returns, rolling_vol, momentum, cross_asset]            ││
│  │  kalman_plus:   baseline + [kf_level, kf_velocity, kf_acceleration, ...]        ││
│  │  wavelets_plus: baseline + [wavelet_denoised, wavelet_residual, ...]            ││
│  │  all:           baseline + kalman + wavelets + additional                       ││
│  │                                                                                  ││
│  └─────────────────────────────────────────────────────────────────────────────────┘│
│                                                                                      │
└─────────────────────────────────────────────────────────────────────────────────────┘
```

### Causality Guarantee

All features are strictly causal (no lookahead bias):

1. **Baseline features**: Rolling windows with `min_periods`, explicit lag shifts
2. **Kalman features**: Causal filtering (state at t uses only observations ≤ t)
3. **Wavelet features**: Expanding window approach (disabled by default)

### Feature Set Configuration

```yaml
features:
  set: kalman_plus  # FeatureSetType enum
  
  kalman_features:
    enabled: true
    outputs: [level, velocity, acceleration, smoothed_return, innovation]
    
  wavelet_features:
    enabled: false  # Disabled due to causality concerns
```

### Feature Sweep Evaluation

The `FeatureSweepRunner` enables systematic comparison of feature sets:

```python
# Run backtest across feature sets
runner = FeatureSweepRunner(settings, processed_dir, output_dir)
summary = runner.run_sweep(
    feature_sets=["baseline", "kalman_plus", "all"],
    max_rebalances=52
)
summary.print_comparison_table()
```

## Interface Definitions

### ModelProvider (Abstract Base)

```python
class ModelProvider(ABC):
    """Base interface for all predictive models."""
    
    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Train the model."""
        pass
    
    @abstractmethod
    def predict(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Return (mu, sigma_model) predictions."""
        pass
    
    @abstractmethod
    def get_diagnostics(self) -> Dict[str, Any]:
        """Return model diagnostics (feature importance, etc.)."""
        pass
```

### SignalOutput (Data Class)

```python
@dataclass
class SignalOutput:
    """Standardized signal output from the Signal Engine."""
    
    mu: Dict[str, float]           # Expected return per asset
    sigma_model: Dict[str, float]  # Model uncertainty per asset
    meta: Dict[str, Any]           # Model diagnostics
    timestamp: datetime            # Signal generation time
```

### OptimizationResult (Data Class)

```python
@dataclass
class OptimizationResult:
    """Result from the portfolio optimizer."""
    
    weights: Dict[str, float]      # Final weights per asset
    objective_value: float         # Optimal objective value
    status: str                    # Solver status
    constraint_slack: Dict[str, float]  # Slack for each constraint
    solve_time: float              # Time to solve (seconds)
```

## Model Selection and Ensembling

The pipeline supports multiple signal-generating models via a registry pattern.

### Model Registry (`src/models/registry.py`)

```python
# Available models
MODEL_REGISTRY = {
    "gbm": _create_gbm,      # XGBoost gradient boosting
    "kalman": _create_kalman, # Constant-acceleration Kalman filter
}

# Create model from config
model = create_model("kalman", settings.models.kalman)

# Check input type
input_type = get_model_input_type("kalman")  # Returns "log_prices"
```

### Input Types

Models have different input requirements:

| Model  | Input Type    | Description                                    |
|--------|---------------|------------------------------------------------|
| `gbm`  | `"features"`  | Tabular feature DataFrame (lagged returns, rolling stats, etc.) |
| `kalman` | `"log_prices"` | Log of price series per asset              |

The `SignalEngine` automatically routes the correct input to each model based on `get_model_input_type()`.

### Ensembling

When multiple models are enabled (`enabled_models: [gbm, kalman]`), the engine combines predictions using **inverse-variance weighting**:

$$
\mu_{\text{ens}} = \frac{\sum_i w_i \cdot \mu_i}{\sum_i w_i}, \quad w_i = \frac{1}{\sigma_i^2}
$$

$$
\sigma_{\text{ens}} = \sqrt{\frac{1}{\sum_i \frac{1}{\sigma_i^2}}}
$$

This gives more weight to models with lower uncertainty (higher confidence).

### Configuration Example

```yaml
# config/default.yaml
models:
  enabled_models: [gbm, kalman]  # Run both, ensemble outputs
  
  gbm:
    n_estimators: 100
    max_depth: 3
    learning_rate: 0.05
    
  kalman:
    level_noise: 0.001
    velocity_noise: 0.0005
    acceleration_noise: 0.0001
    obs_noise: 0.02
    dt: 1.0
```

To run only Kalman:

```yaml
models:
  enabled_models: [kalman]
```

---

## Research Needed

The following items require deep research before implementation:

- [ ] **Robust Optimization with Uncertainty Sets**
  - Location: `src/optimizer/objective.py`
  - Question: How to formulate worst-case μ optimization in CVXPY?
  - Resources: Ben-Tal & Nemirovski, "Robust Optimization"
  
- [ ] **Convex Risk Contribution Constraints**
  - Location: `src/optimizer/constraints.py`
  - Question: Is RC_i ≤ rc_max convex? If not, what approximation?
  - Resources: Maillard et al., "On the properties of equally-weighted risk contributions portfolios"

- [x] **Kalman Filter State-Space Details** ✓ IMPLEMENTED
  - Location: `src/models/kalman_model.py`
  - Implementation: Constant-acceleration state-space model
  - State vector: `x = [level, velocity, acceleration]`
  - State transition: `F = [[1, dt, 0.5*dt²], [0, 1, dt], [0, 0, 1]]`
  - Observation: `H = [1, 0, 0]` (observes log-price)
  - Process noise: Diagonal Q from KalmanConfig (level, velocity, accel noise)
  - Observation noise: Scalar R from KalmanConfig (obs_noise)
  - Returns computed as: `mu = predicted_log_price_{t+1} - log_price_t`
  - Uncertainty: `sigma` from predictive covariance
  - See `docs/gpt_researcher.md` for future research (EM, smoothing, regimes)

- [ ] **CVaR Constraint Formulation**
  - Location: `src/optimizer/constraints.py`
  - Question: How to implement CVaR constraint in CVXPY efficiently?
  - Resources: Rockafellar & Uryasev, "Optimization of Conditional Value-at-Risk"

- [ ] **Conformal Prediction for Return Forecasts**
  - Location: `src/models/gbm_model.py`
  - Question: How to provide valid prediction intervals with coverage guarantees?
  - Resources: Shafer & Vovk, "A Tutorial on Conformal Prediction"
