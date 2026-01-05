"""
Base classes for the agents framework.

Defines the Agent abstract base class, context object that agents receive,
and structured result objects that agents return.

All data structures are designed to be serializable for logging and
reproducibility.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd


class RegimeLabel(str, Enum):
    """Market regime classification labels."""
    RISK_ON = "risk_on"
    RISK_OFF = "risk_off"
    NEUTRAL = "neutral"
    HIGH_VOL = "high_vol"
    LOW_VOL = "low_vol"
    TRENDING = "trending"
    MEAN_REVERTING = "mean_reverting"
    CRISIS = "crisis"


class AggregationAdvice(str, Enum):
    """Aggregation method recommendations."""
    PRECISION_WEIGHTED = "precision_weighted"
    EQUAL_WEIGHTED = "equal_weighted"
    PICK_BEST = "pick_best"
    BAYESIAN_COMBINATION = "bayesian_combination"


@dataclass
class ConstraintOverride:
    """
    Advisory constraint adjustment.
    
    Represents a suggested change to a constraint parameter.
    These are advisory only and not automatically enforced.
    
    Attributes:
        constraint_name: Name of the constraint to adjust.
        current_value: Current value of the constraint.
        suggested_value: Suggested new value.
        reason: Explanation for the suggestion.
        confidence: Confidence in the suggestion (0-1).
        is_tightening: Whether this tightens the constraint.
    """
    constraint_name: str
    current_value: float
    suggested_value: float
    reason: str
    confidence: float = 0.5
    is_tightening: bool = True
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "constraint_name": self.constraint_name,
            "current_value": self.current_value,
            "suggested_value": self.suggested_value,
            "reason": self.reason,
            "confidence": self.confidence,
            "is_tightening": self.is_tightening,
        }


@dataclass
class ModelWeightAdvice:
    """
    Advisory model weighting.
    
    Represents suggested weights for forecast aggregation.
    
    Attributes:
        model_name: Name of the model.
        suggested_weight: Suggested weight (0-1).
        reason: Explanation for the weight.
        recent_performance: Recent performance metric.
    """
    model_name: str
    suggested_weight: float
    reason: str
    recent_performance: float | None = None
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "model_name": self.model_name,
            "suggested_weight": self.suggested_weight,
            "reason": self.reason,
            "recent_performance": self.recent_performance,
        }


@dataclass
class AgentContext:
    """
    Context provided to agents for decision-making.
    
    Contains all information available at rebalance time that agents
    might need to make recommendations. All data is as-of the rebalance
    date with no lookahead.
    
    Attributes:
        date: Current rebalance date.
        tickers: Universe of assets.
        returns_history: Recent returns (lookback window).
        prices_history: Recent prices (lookback window).
        raw_forecasts: Raw model predictions {model: {asset: (mu, sigma)}}.
        calibrated_forecasts: Calibrated predictions {asset: (mu, sigma)}.
        calibration_factors: Calibration scale factors {model: {asset: factor}}.
        prev_weights: Previous portfolio weights.
        covariance: Current covariance matrix estimate.
        stress_results: Stress test results (if available).
        current_constraints: Current constraint configuration.
        regime_history: Previous regime labels (for continuity).
        validation_metrics: Recent validation performance {model: {metric: value}}.
    """
    date: pd.Timestamp
    tickers: list[str]
    returns_history: pd.DataFrame
    prices_history: pd.DataFrame | None = None
    raw_forecasts: dict[str, dict[str, tuple[float, float]]] = field(default_factory=dict)
    calibrated_forecasts: dict[str, tuple[float, float]] = field(default_factory=dict)
    calibration_factors: dict[str, dict[str, float]] = field(default_factory=dict)
    prev_weights: dict[str, float] = field(default_factory=dict)
    covariance: np.ndarray | None = None
    stress_results: dict[str, Any] | None = None
    current_constraints: dict[str, Any] = field(default_factory=dict)
    regime_history: list[str] = field(default_factory=list)
    validation_metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    
    def get_reference_returns(self, reference: str = "SPY") -> pd.Series | None:
        """Get returns for the reference asset."""
        if reference in self.returns_history.columns:
            return self.returns_history[reference]
        return None
    
    def get_rolling_vol(
        self,
        asset: str,
        window: int = 12,
        annualize: bool = True,
    ) -> float | None:
        """Compute rolling volatility for an asset."""
        if asset not in self.returns_history.columns:
            return None
        
        returns = self.returns_history[asset].dropna()
        if len(returns) < window:
            return None
        
        vol = returns.iloc[-window:].std()
        if annualize:
            vol *= np.sqrt(52)  # Weekly to annual
        return float(vol)
    
    def get_drawdown(self, asset: str) -> float | None:
        """Compute current drawdown for an asset."""
        if asset not in self.returns_history.columns:
            return None
        
        returns = self.returns_history[asset].dropna()
        if len(returns) == 0:
            return None
        
        equity = (1 + returns).cumprod()
        peak = equity.expanding().max()
        drawdown = (equity - peak) / peak
        return float(drawdown.iloc[-1])
    
    def get_trend_strength(
        self,
        asset: str,
        short_window: int = 12,
        long_window: int = 26,
    ) -> float | None:
        """
        Compute trend strength as momentum difference.
        
        Returns positive value for uptrend, negative for downtrend.
        """
        if asset not in self.returns_history.columns:
            return None
        
        returns = self.returns_history[asset].dropna()
        if len(returns) < long_window:
            return None
        
        short_mom = returns.iloc[-short_window:].sum()
        long_mom = returns.iloc[-long_window:].sum()
        
        return float(short_mom - long_mom)
    
    def get_correlation_to_reference(
        self,
        asset: str,
        reference: str = "SPY",
        window: int = 26,
    ) -> float | None:
        """Compute rolling correlation to reference asset."""
        if asset not in self.returns_history.columns:
            return None
        if reference not in self.returns_history.columns:
            return None
        
        returns = self.returns_history[[asset, reference]].dropna()
        if len(returns) < window:
            return None
        
        corr = returns.iloc[-window:].corr().loc[asset, reference]
        return float(corr)


@dataclass
class AgentResult:
    """
    Result from a single agent execution.
    
    Attributes:
        agent_name: Name of the agent that produced this result.
        success: Whether the agent ran successfully.
        timestamp: When the agent was run.
        outputs: Agent-specific outputs (serializable dict).
        rationale: Human-readable explanation of the decision.
        confidence: Overall confidence in the recommendation (0-1).
        error: Error message if agent failed.
        execution_time_ms: Time taken to execute (milliseconds).
    """
    agent_name: str
    success: bool = True
    timestamp: datetime = field(default_factory=datetime.now)
    outputs: dict[str, Any] = field(default_factory=dict)
    rationale: str = ""
    confidence: float = 0.5
    error: str | None = None
    execution_time_ms: float = 0.0
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "agent_name": self.agent_name,
            "success": self.success,
            "timestamp": self.timestamp.isoformat(),
            "outputs": self.outputs,
            "rationale": self.rationale,
            "confidence": self.confidence,
            "error": self.error,
            "execution_time_ms": self.execution_time_ms,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AgentResult":
        """Create from dictionary."""
        data = data.copy()
        if isinstance(data.get("timestamp"), str):
            data["timestamp"] = datetime.fromisoformat(data["timestamp"])
        return cls(**data)


@dataclass
class AgentOutput:
    """
    Aggregated output from all agents for a single rebalance.
    
    Attributes:
        date: Rebalance date.
        results: Results from each agent.
        regime_label: Current regime classification.
        constraint_overrides: Advisory constraint adjustments.
        model_weight_advice: Advisory model weighting.
        aggregation_advice: Recommended aggregation method.
        summary: Human-readable summary of all agent outputs.
    """
    date: pd.Timestamp
    results: list[AgentResult] = field(default_factory=list)
    regime_label: str = RegimeLabel.NEUTRAL.value
    constraint_overrides: list[ConstraintOverride] = field(default_factory=list)
    model_weight_advice: list[ModelWeightAdvice] = field(default_factory=list)
    aggregation_advice: str = AggregationAdvice.PRECISION_WEIGHTED.value
    summary: str = ""
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "date": self.date.isoformat() if hasattr(self.date, 'isoformat') else str(self.date),
            "results": [r.to_dict() for r in self.results],
            "regime_label": self.regime_label,
            "constraint_overrides": [c.to_dict() for c in self.constraint_overrides],
            "model_weight_advice": [m.to_dict() for m in self.model_weight_advice],
            "aggregation_advice": self.aggregation_advice,
            "summary": self.summary,
        }
    
    def get_result(self, agent_name: str) -> AgentResult | None:
        """Get result for a specific agent."""
        for r in self.results:
            if r.agent_name == agent_name:
                return r
        return None
    
    def all_succeeded(self) -> bool:
        """Check if all agents succeeded."""
        return all(r.success for r in self.results)
    
    def generate_summary(self) -> str:
        """Generate human-readable summary."""
        lines = [
            f"Agent Analysis for {self.date.date() if hasattr(self.date, 'date') else self.date}",
            "=" * 60,
            f"Regime: {self.regime_label}",
            f"Aggregation Advice: {self.aggregation_advice}",
            "",
        ]
        
        if self.constraint_overrides:
            lines.append("Constraint Overrides:")
            for override in self.constraint_overrides:
                direction = "↓" if override.is_tightening else "↑"
                lines.append(
                    f"  {direction} {override.constraint_name}: "
                    f"{override.current_value:.3f} → {override.suggested_value:.3f} "
                    f"({override.reason})"
                )
            lines.append("")
        
        if self.model_weight_advice:
            lines.append("Model Weight Advice:")
            for advice in self.model_weight_advice:
                lines.append(
                    f"  {advice.model_name}: {advice.suggested_weight:.2f} "
                    f"({advice.reason})"
                )
            lines.append("")
        
        lines.append("Agent Results:")
        for result in self.results:
            status = "✓" if result.success else "✗"
            lines.append(
                f"  {status} {result.agent_name}: "
                f"confidence={result.confidence:.2f}, "
                f"time={result.execution_time_ms:.1f}ms"
            )
            if result.rationale:
                lines.append(f"      {result.rationale[:80]}")
        
        self.summary = "\n".join(lines)
        return self.summary


class Agent(ABC):
    """
    Abstract base class for all agents.
    
    Agents are rule-based analyzers that examine market conditions,
    portfolio state, and model outputs to provide advisory recommendations.
    
    Key principles:
    - Agents are advisory-only; they do not directly modify behavior
    - Agents must be deterministic given the same context
    - Agents must be serializable and reproducible
    - Agents should fail gracefully and return partial results
    """
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Unique name for this agent."""
        pass
    
    @property
    def description(self) -> str:
        """Human-readable description of what this agent does."""
        return ""
    
    @property
    def version(self) -> str:
        """Version string for reproducibility tracking."""
        return "1.0.0"
    
    @abstractmethod
    def run(self, context: AgentContext) -> AgentResult:
        """
        Execute the agent logic.
        
        Args:
            context: Current market context at rebalance time.
            
        Returns:
            AgentResult with outputs and rationale.
        """
        pass
    
    def validate_context(self, context: AgentContext) -> bool:
        """
        Validate that context has required data for this agent.
        
        Override in subclasses to add specific validation.
        """
        return (
            context.date is not None
            and len(context.tickers) > 0
            and len(context.returns_history) > 0
        )
    
    def _create_error_result(self, error: str) -> AgentResult:
        """Create an error result."""
        return AgentResult(
            agent_name=self.name,
            success=False,
            error=error,
            confidence=0.0,
        )
    
    def _create_success_result(
        self,
        outputs: dict[str, Any],
        rationale: str,
        confidence: float,
        execution_time_ms: float = 0.0,
    ) -> AgentResult:
        """Create a success result."""
        return AgentResult(
            agent_name=self.name,
            success=True,
            outputs=outputs,
            rationale=rationale,
            confidence=confidence,
            execution_time_ms=execution_time_ms,
        )
