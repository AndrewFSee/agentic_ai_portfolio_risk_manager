# GPT-Researcher Integration

This document describes when and how to use GPT-Researcher for deep research on ambiguous implementation details.

## Philosophy

> **Rule**: If you are not 100% certain about an implementation, **STOP and research**.
> Do not guess. Do not implement untested approaches.

Quantitative finance is full of subtle pitfalls:
- Mathematical formulations that look simple but have edge cases
- Optimization constraints that seem convex but aren't
- Time series methods with specific assumptions
- Backtest methodologies with hidden lookahead bias

## When to Use GPT-Researcher

### Use When:

1. **Mathematical Uncertainty**
   - Constraint formulation unclear (e.g., "Is risk contribution convex?")
   - Optimization theory questions
   - Statistical estimator properties

2. **Implementation Details**
   - Library-specific API questions
   - Performance optimization approaches
   - Edge case handling

3. **Domain Knowledge**
   - Financial conventions
   - Market microstructure details
   - Risk management best practices

4. **Research Paper Implementation**
   - Translating academic papers to code
   - Understanding assumptions and limitations

### Do NOT Use When:

1. **Straightforward Coding**
   - Basic data manipulation
   - Standard library usage
   - Clear algorithm implementation

2. **Subjective Decisions**
   - Hyperparameter choices (use validation)
   - Feature selection (use empirical testing)
   - Model selection (use walk-forward)

---

## Current Research Backlog

### High Priority

#### 1. Robust Optimization with Uncertainty Sets
**Location**: `src/optimizer/objective.py`  
**Status**: TODO stub  
**Question**: How to formulate worst-case μ optimization where μ is uncertain within an ellipsoidal set?

**Research Template**:
```
Topic: Robust portfolio optimization with uncertainty sets in CVXPY

Context:
- We have expected return estimates μ with uncertainty σ_model
- Want to optimize for worst-case μ within uncertainty set
- Using CVXPY for convex optimization

Questions:
1. What is the mathematical formulation for ellipsoidal uncertainty?
2. Is this reformulable as a cone program?
3. Example CVXPY implementation?

Sources to check:
- Ben-Tal & Nemirovski, "Robust Convex Optimization" (2001)
- Goldfarb & Iyengar, "Robust Portfolio Selection Problems" (2003)
- CVXPY documentation on robust optimization
```

#### 2. Convex Risk Contribution Constraints
**Location**: `src/optimizer/constraints.py`  
**Status**: Heuristic approximation  
**Question**: Can RC constraints be made convex, or what's the best approximation?

**Research Template**:
```
Topic: Convex formulation of risk contribution constraints

Context:
- Risk contribution: RC_i = w_i * (Σw)_i / (w'Σw)
- Want: RC_i <= rc_max for all i
- This ratio form is non-convex

Questions:
1. Are there convex relaxations?
2. Iterative linearization approaches?
3. Alternative risk concentration measures that are convex?

Sources to check:
- Maillard et al., "Equally-weighted risk contributions" (2010)
- Roncalli, "Introduction to Risk Parity" (2013)
- Costa & Paiva, "Robust optimization of currency portfolios" (2002)
```

#### 3. Kalman Filter Enhancements (IMPLEMENTED - FUTURE RESEARCH)
**Location**: `src/models/kalman_model.py`  
**Status**: ✓ Constant-acceleration state-space model implemented  
**Current Implementation**:
- State vector: `[level, velocity, acceleration]` for log-price dynamics
- State transition: Physics-based constant-acceleration model
- Observation: log(price), returns computed as log-price differences
- Noise: Fixed diagonal Q (process) and scalar R (observation) from config

**FUTURE RESEARCH OPPORTUNITIES**:

```
Topic: Advanced Kalman filter calibration and extensions

Current Limitation:
- Process noise Q and observation noise R are fixed by configuration
- No adaptive estimation of noise parameters

Research Questions:
1. EM Algorithm for Noise Estimation
   - How to implement EM for state-space models?
   - Convergence properties for financial time series?
   - Should we constrain Q/R to positive definite?

2. Kalman Smoothing (Fixed-Interval)
   - When is RTS smoother useful for retrospective analysis?
   - How to use smoothed states for model diagnostics?

3. Regime-Dependent Noise
   - Can we estimate different Q/R for high-vol vs low-vol regimes?
   - Integration with regime-switching models?

4. Multi-Asset State Space
   - VAR-like dynamics in state space?
   - Factor model formulation?

Sources to check:
- Durbin & Koopman, "Time Series Analysis by State Space Methods" (2012)
- Harvey, "Forecasting, Structural Time Series Models" (1989)
- Shumway & Stoffer, "Time Series Analysis and Its Applications" (2017)
- statsmodels UnobservedComponents documentation
```

### Medium Priority

#### 4. CVaR Constraint in CVXPY
**Location**: `src/optimizer/constraints.py`  
**Status**: Not implemented  
**Question**: How to implement CVaR constraint efficiently?

#### 5. Conformal Prediction Intervals
**Location**: `src/models/gbm_model.py`  
**Status**: Not implemented  
**Question**: How to provide coverage guarantees for return forecasts?

#### 6. Covariance Shrinkage Estimators
**Location**: `src/risk/covariance.py`  
**Status**: Stub  
**Question**: Ledoit-Wolf vs OAS vs other shrinkage for small sample?

---

## Using the Research Script

### Setup

1. Copy environment template:
```bash
cp .env.example .env
```

2. Add API keys:
```
OPENAI_API_KEY=your_key
TAVILY_API_KEY=your_key  # For web search
```

3. Install research dependencies:
```bash
make install-research
```

### Running Research

The research script is a placeholder that guides you through the process:

```bash
./scripts/run_research.sh
```

This will:
1. Print instructions for using gpt-researcher
2. Point to the research template
3. Remind you to document findings

### Documenting Findings

After research, update:

1. **Source file**: Replace TODO with implementation
2. **This document**: Mark item as resolved
3. **Architecture doc**: Update if design changed
4. **Tests**: Add tests for new implementation

---

## Research Template

Use `scripts/research_template.md` for structured research queries:

```markdown
# Research Query: [TOPIC]

## Context
[What are we trying to implement?]

## Specific Questions
1. [Question 1]
2. [Question 2]

## Constraints
- Must be convex for CVXPY
- Must work at weekly frequency
- Must handle 5 assets

## Sources to Check
- [Paper 1]
- [Paper 2]
- [Library docs]

## Findings
[Fill after research]

## Implementation Decision
[What approach will we use?]

## Code Location
[Where is this implemented?]
```

---

## Implementation TODOs

### Model Ablation in Feature Sweep
**Location**: `src/evaluation/feature_sweeps.py`
**Status**: TODO
**Requested**: Extend feature sweep to support model ablation testing.
**Details**:
- Allow running feature sweep with different model combinations (e.g., GBM only, Kalman only, GBM+Kalman)
- Add `model_combinations` parameter to FeatureSweepRunner.run_sweep()
- Generate comparison CSV showing performance for each (feature_set, model_combination) pair
- Ensure identical data splits across all runs using data fingerprinting

**Implementation Notes**:
- Consider using itertools.combinations to generate model ablation sets
- May need to modify Settings.models to dynamically enable/disable models
- CSV output should include model configuration alongside feature set columns

### Identical Splits Guarantee
**Location**: `src/evaluation/feature_sweeps.py`
**Status**: Partially implemented (uses DataFingerprint)
**Requested**: Verify that all feature set comparisons use exactly the same train/val/test splits.
**Details**:
- Current implementation downloads data once and reuses it
- Should add explicit assertion that all runs use identical rebalance dates
- Consider logging hash of rebalance dates for verification

---

## Quality Standards

After research, the implementation must:

1. **Be mathematically correct**: Cite sources
2. **Be tested**: Unit tests for edge cases
3. **Be documented**: Docstrings with references
4. **Be configurable**: Parameters in config file
5. **Handle failures gracefully**: Clear error messages
