# Agent Orchestration Layer

This document describes the agent orchestration layer for the Portfolio Risk Manager.

## Overview

The agent layer provides a set of **advisory** rule-based agents that analyze market conditions and provide recommendations during each rebalance. Agents do NOT modify the optimizer behavior directly - they log their recommendations in the decision trace for review and future enforcement.

### Design Principles

1. **Advisory Only**: Agents recommend, they don't enforce. This allows human review before automation.
2. **Deterministic**: No LLM integration yet. All logic is rule-based and reproducible.
3. **No External Calls**: Agents use only data available at rebalance time. No network calls.
4. **Minimal Core Changes**: The optimizer and risk modules are unchanged.

## Configuration

Enable agents in your config file:

```yaml
evaluation:
  agents:
    enabled: true
    enabled_agents:
      - regime
      - constraint_advisor
      - model_weighting
    fail_on_error: false
    timeout_ms: 5000
    
    # Regime agent settings
    regime_spy_trend_window: 13
    regime_vol_lookback: 26
    regime_crisis_drawdown_threshold: -0.15
    
    # Constraint advisor settings
    constraint_vol_adjustment_range: [0.8, 1.2]
    constraint_floor_adjustment_range: [0.8, 1.2]
```

## Available Agents

### 1. RegimeAgent (`regime`)

Classifies the current market regime based on:

- **SPY trend strength**: SMA crossover analysis
- **Rolling volatility**: High/low vol relative to historical
- **Drawdown**: Current drawdown from peak
- **Cross-asset correlations**: Correlation clustering

**Regime Labels**:
- `risk_on`: Positive trend, low vol, shallow drawdown
- `risk_off`: Negative trend, rising vol, deeper drawdown
- `neutral`: Mixed signals
- `high_vol`: Elevated volatility environment
- `crisis`: Severe drawdown (> 15%) or correlation breakdown

**Output**:
```python
{
    "regime": "risk_on",
    "spy_trend": 0.15,       # z-score
    "rolling_vol": 0.12,     # annualized
    "drawdown": -0.03,       # current drawdown
    "vol_percentile": 0.35,  # historical percentile
}
```

### 2. ConstraintAdvisorAgent (`constraint_advisor`)

Proposes adjustments to constraint parameters based on current conditions:

- **Leverage adjustment**: Scale gross exposure based on volatility
- **Scenario floor adjustment**: Tighten floor during drawdowns
- **Position caps**: Suggest caps based on correlation clustering
- **Turnover adjustment**: Allow more/less turnover based on uncertainty

**Output**:
```python
{
    "overrides": [
        {
            "constraint_name": "max_gross_exposure",
            "current_value": 1.5,
            "suggested_value": 1.2,
            "reason": "High volatility environment",
            "confidence": 0.8,
            "is_tightening": true
        }
    ]
}
```

### 3. ModelWeightingAgent (`model_weighting`)

Recommends aggregation strategy based on model calibration:

- Analyzes calibration scale factors
- Identifies well-calibrated vs. poorly-calibrated models
- Suggests aggregation method (precision_weighted, equal_weighted, pick_best)

**Output**:
```python
{
    "aggregation_advice": "precision_weighted",
    "model_weights": [
        {
            "model_name": "gbm",
            "suggested_weight": 0.6,
            "reason": "Well-calibrated (avg scale factor 1.05)",
            "recent_performance": null
        }
    ]
}
```

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                    BacktestEngineV2                               │
│                                                                   │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │                   Per Rebalance Loop                         │ │
│  │                                                              │ │
│  │  Models → Calibration → Aggregation → Optimizer → Stress    │ │
│  │                             │                                │ │
│  │                             ▼                                │ │
│  │                    ┌─────────────────┐                       │ │
│  │                    │ AgentOrchestrator│                      │ │
│  │                    └────────┬────────┘                       │ │
│  │                             │                                │ │
│  │       ┌─────────────────────┼─────────────────────┐          │ │
│  │       ▼                     ▼                     ▼          │ │
│  │  RegimeAgent     ConstraintAdvisor    ModelWeighting         │ │
│  │       │                     │                     │          │ │
│  │       └─────────────────────┼─────────────────────┘          │ │
│  │                             ▼                                │ │
│  │                      AgentOutput                             │ │
│  │                             │                                │ │
│  │                             ▼                                │ │
│  │                   DecisionTraceRecord                        │ │
│  └─────────────────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────────┘
```

## Key Components

### AgentContext

The context passed to each agent contains all available information:

```python
@dataclass
class AgentContext:
    date: pd.Timestamp
    tickers: list[str]
    returns_history: pd.DataFrame
    prices_history: pd.DataFrame | None
    raw_forecasts: dict[str, dict[str, tuple[float, float]]]
    calibrated_forecasts: dict[str, tuple[float, float]]
    calibration_factors: dict[str, dict[str, float]]
    prev_weights: dict[str, float]
    covariance: np.ndarray | None
    stress_results: dict[str, Any] | None
    current_constraints: dict[str, Any]
    regime_history: list[str]  # Filled by orchestrator
```

Helper methods:
- `get_rolling_vol(ticker, window)`: Rolling volatility
- `get_drawdown(ticker)`: Current drawdown from peak
- `get_trend_strength(ticker, short, long)`: SMA crossover z-score
- `get_correlation_to_reference(ticker, reference)`: Rolling correlation

### AgentResult

Each agent returns a standardized result:

```python
@dataclass
class AgentResult:
    success: bool
    outputs: dict[str, Any]
    rationale: str
    confidence: float  # 0.0 to 1.0
    execution_time_ms: float
```

### AgentOutput

The orchestrator aggregates results into:

```python
@dataclass
class AgentOutput:
    date: pd.Timestamp
    regime_label: RegimeLabel | None
    constraint_overrides: list[ConstraintOverride]
    model_weight_advice: list[ModelWeightAdvice]
    aggregation_advice: str | None
    summary: str
```

## Adding a New Agent

1. Create a new class in `src/agents/agents.py`:

```python
@register_agent("my_custom_agent")
class MyCustomAgent(Agent):
    """Description of what this agent does."""
    
    @property
    def name(self) -> str:
        return "my_custom_agent"
    
    def run(self, context: AgentContext) -> AgentResult:
        # Your analysis logic here
        outputs = {
            "my_metric": 0.5,
            "recommendation": "do something",
        }
        
        return AgentResult(
            success=True,
            outputs=outputs,
            rationale="Explanation of why this recommendation",
            confidence=0.8,
        )
```

2. Add to the enabled agents list in config:

```yaml
evaluation:
  agents:
    enabled_agents:
      - regime
      - constraint_advisor
      - model_weighting
      - my_custom_agent  # Add here
```

3. If your agent produces structured outputs, extend the `AgentOrchestrator._process_agent_outputs()` method to parse them into the `AgentOutput` dataclass.

## Viewing Agent Outputs

### In Decision Trace Viewer

Run the Streamlit app:

```bash
streamlit run src/visualization/trace_viewer.py
```

The viewer shows agent recommendations for each rebalance date.

### In Artifacts

Agent outputs are stored in `decision_trace.json`:

```json
{
  "date": "2024-01-05",
  "agent_outputs": {
    "regime_label": "risk_on",
    "constraint_overrides": [],
    "aggregation_advice": "precision_weighted",
    "summary": "Regime: risk_on (SPY trend +0.15, vol percentile 35%)"
  }
}
```

### Flat CSV Fields

The `decision_trace.csv` includes flattened agent fields:
- `agent_regime`: Current regime label
- `agent_aggregation_advice`: Recommended aggregation method
- `agent_n_constraint_overrides`: Number of override suggestions
- `agent_summary`: First 500 chars of summary

## Future Enhancements

1. **LLM Integration**: Allow agents to use LLM for natural language analysis
2. **Enforcement Mode**: Apply constraint overrides automatically (with safeguards)
3. **Learning Agents**: Agents that learn from historical outcomes
4. **Custom Agent Plugins**: Load agents dynamically from external packages

## Testing

Run agent tests:

```bash
# Unit tests
pytest tests/unit/test_agents.py -v

# Integration tests
pytest tests/integration/test_agents_backtest.py -v
```

Key test properties verified:
- **Determinism**: Same input → same output
- **Schema validation**: Outputs conform to expected structure
- **Error handling**: Agents fail gracefully
- **Serialization**: Outputs serialize to JSON correctly
