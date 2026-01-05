# Constraint Specification

This document provides the mathematical specification for all portfolio constraints.

## Universe

$$
\mathcal{U} = \{\text{SPY}, \text{QQQ}, \text{GLD}, \text{TLT}, \text{IEF}\}
$$

Number of assets: $N = 5$

## Decision Variable

$$
\mathbf{w} \in \mathbb{R}^N
$$

where $w_i$ is the portfolio weight for asset $i$.

---

## Constraint Definitions

### 1. Budget Constraint (Net Exposure)

The portfolio must be fully invested (net exposure = 100%).

$$
\sum_{i=1}^{N} w_i = 1
$$

**Config key**: `constraints.net_exposure`  
**Default**: `1.0`

---

### 2. Gross Leverage Constraint

Limits the total absolute exposure.

$$
\sum_{i=1}^{N} |w_i| \leq L_{\max}
$$

**Config key**: `constraints.gross_leverage_max`  
**Default**: `1.5` (allows 50% leverage)

**Note**: This requires reformulation for CVXPY. Introduce auxiliary variables:

$$
w_i = w_i^+ - w_i^-, \quad w_i^+, w_i^- \geq 0
$$

Then:

$$
\sum_{i=1}^{N} (w_i^+ + w_i^-) \leq L_{\max}
$$

---

### 3. Position Bounds

Per-asset weight limits.

$$
w_{\min,i} \leq w_i \leq w_{\max,i} \quad \forall i
$$

**Config keys**:
- `constraints.weight_min`: Lower bound (default: `0.0` for long-only)
- `constraints.weight_max`: Upper bound (default: `0.6`)

**Long-short mode**:
- `constraints.weight_min`: `-0.3`
- `constraints.weight_max`: `0.6`

---

### 4. Volatility Constraint

Portfolio volatility must not exceed target.

$$
\sqrt{\mathbf{w}^\top \boldsymbol{\Sigma} \mathbf{w}} \leq \sigma_{\text{target}}
$$

Or equivalently (convex form):

$$
\mathbf{w}^\top \boldsymbol{\Sigma} \mathbf{w} \leq \sigma_{\text{target}}^2
$$

**Config key**: `constraints.volatility_target_annual`  
**Default**: `0.10` (10% annualized)

**Conversion to weekly**:

$$
\sigma_{\text{weekly}} = \frac{\sigma_{\text{annual}}}{\sqrt{52}}
$$

---

### 5. Turnover Constraint

Limits portfolio rebalancing.

$$
\sum_{i=1}^{N} |w_i - w_{i,\text{prev}}| \leq \tau_{\max}
$$

**Config key**: `constraints.turnover_max`  
**Default**: `0.25` (25% maximum turnover per week)

**Note**: Requires auxiliary variables similar to leverage constraint.

---

### 6. Drawdown Constraint (Scenario-Based Proxy)

The portfolio's worst-case return in historical stress scenarios must exceed a floor.

$$
\min_{s \in \mathcal{S}} \mathbf{r}_s^\top \mathbf{w} \geq r_{\text{floor}}
$$

Where:
- $\mathcal{S}$ is a set of historical stress scenarios
- $\mathbf{r}_s$ is the return vector for scenario $s$

**Config key**: `constraints.scenario_floor`  
**Default**: `-0.08` (-8% maximum loss in any scenario)

**Implementation**: This is a linear constraint for each scenario:

$$
\mathbf{r}_s^\top \mathbf{w} \geq r_{\text{floor}} \quad \forall s \in \mathcal{S}
$$

---

### 7. Risk Contribution Constraint

Limits concentration of risk in any single asset.

$$
RC_i = \frac{w_i \cdot (\boldsymbol{\Sigma} \mathbf{w})_i}{\mathbf{w}^\top \boldsymbol{\Sigma} \mathbf{w}} \leq RC_{\max}
$$

**Config key**: `constraints.risk_contribution_max`  
**Default**: `0.45` (no asset contributes >45% of portfolio risk)

**⚠️ RESEARCH NEEDED**: This constraint is NOT convex in its standard form.

**Current approach**: Iterative heuristic or post-optimization check with repair.

See `src/optimizer/constraints.py` for implementation status.

---

### 8. CVaR Constraint (Optional)

Conditional Value-at-Risk constraint.

$$
\text{CVaR}_\alpha(\mathbf{w}) \leq \text{CVaR}_{\max}
$$

**⚠️ RESEARCH NEEDED**: Full CVaR formulation requires scenario-based LP reformulation.

**Config key**: `constraints.cvar_max`  
**Default**: `None` (disabled)

---

## CVXPY Implementation Notes

### Convex Constraints (Directly Implementable)

| Constraint | CVXPY Form | Notes |
|------------|------------|-------|
| Net Exposure | `cp.sum(w) == 1` | Linear equality |
| Gross Leverage | `cp.sum(cp.abs(w)) <= L_max` | Use `cp.abs()` or split variables |
| Position Bounds | `w >= w_min, w <= w_max` | Box constraints |
| Volatility | `cp.quad_form(w, Sigma) <= sigma_sq` | Quadratic constraint |
| Turnover | `cp.sum(cp.abs(w - w_prev)) <= tau` | Use `cp.abs()` |
| Scenario Floor | `r_s @ w >= floor` for each s | Linear constraints |

### Non-Convex Constraints (Require Approximation)

| Constraint | Issue | Approach |
|------------|-------|----------|
| Risk Contribution | Ratio is non-convex | Iterative linearization or post-check |
| CVaR | Requires scenario formulation | LP reformulation with auxiliary vars |
| Correlation Cap | Non-convex | Post-optimization check |

---

## Default Configuration Summary

```yaml
constraints:
  net_exposure: 1.0
  gross_leverage_max: 1.5
  weight_min: 0.0
  weight_max: 0.6
  long_short_enabled: false
  volatility_target_annual: 0.10
  turnover_max: 0.25
  scenario_floor: -0.08
  risk_contribution_max: 0.45
  transaction_cost_penalty: 0.001
```

---

## Constraint Verification

All constraints are verified:

1. **At optimization time**: Feasibility check
2. **Post-optimization**: Stress test validation
3. **In backtest**: Logged violations per period

Zero constraint violations is the target for any production run.
