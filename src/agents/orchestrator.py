"""
Agent orchestrator for running agents in a fixed order.

The orchestrator manages agent execution, collects outputs, and
produces aggregated results for the decision trace.
"""

import time
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from loguru import logger

from src.agents.base import (
    Agent,
    AgentContext,
    AgentResult,
    AgentOutput,
    ConstraintOverride,
    ModelWeightAdvice,
    RegimeLabel,
    AggregationAdvice,
)
from src.agents.registry import AgentRegistry


@dataclass
class OrchestratorConfig:
    """
    Configuration for the agent orchestrator.
    
    Attributes:
        enabled: Whether orchestrator is enabled.
        agent_order: Order in which to run agents.
        fail_on_error: Whether to stop on agent error.
        timeout_ms: Maximum time per agent (0 = no limit).
    """
    enabled: bool = True
    agent_order: list[str] = field(default_factory=lambda: [
        "regime",
        "constraint_advisor",
        "model_weighting",
    ])
    fail_on_error: bool = False
    timeout_ms: float = 0.0


class AgentOrchestrator:
    """
    Orchestrates agent execution for each rebalance.
    
    Runs agents in a fixed order, collects their outputs, and produces
    an aggregated AgentOutput that can be stored in the decision trace.
    
    Agents are run in order so that later agents can use outputs from
    earlier agents (e.g., ConstraintAdvisor uses RegimeAgent output).
    
    Attributes:
        config: Orchestrator configuration.
        regime_history: History of regime labels for continuity.
    """
    
    def __init__(self, config: OrchestratorConfig | None = None) -> None:
        """
        Initialize the orchestrator.
        
        Args:
            config: Orchestrator configuration.
        """
        self.config = config or OrchestratorConfig()
        self.regime_history: list[str] = []
    
    def run(self, context: AgentContext) -> AgentOutput:
        """
        Run all enabled agents for a rebalance.
        
        Args:
            context: Current market context.
            
        Returns:
            Aggregated agent outputs.
        """
        start_time = time.perf_counter()
        
        # Initialize output
        output = AgentOutput(date=context.date)
        
        if not self.config.enabled:
            output.summary = "Agent orchestration disabled"
            return output
        
        # Add regime history to context
        context.regime_history = self.regime_history.copy()
        
        # Get enabled agents in order
        agents = self._get_ordered_agents()
        
        if not agents:
            output.summary = "No agents enabled"
            return output
        
        logger.debug(f"Running {len(agents)} agents for {context.date}")
        
        # Run each agent
        for agent in agents:
            try:
                result = self._run_agent(agent, context)
                output.results.append(result)
                
                # Process agent-specific outputs
                self._process_result(result, output)
                
                if not result.success and self.config.fail_on_error:
                    logger.warning(f"Agent {agent.name} failed: {result.error}")
                    break
                    
            except Exception as e:
                logger.error(f"Agent {agent.name} exception: {e}")
                output.results.append(AgentResult(
                    agent_name=agent.name,
                    success=False,
                    error=str(e),
                ))
                if self.config.fail_on_error:
                    break
        
        # Update regime history
        if output.regime_label != RegimeLabel.NEUTRAL.value:
            self.regime_history.append(output.regime_label)
            # Keep only last 12 regime labels
            if len(self.regime_history) > 12:
                self.regime_history = self.regime_history[-12:]
        
        # Generate summary
        output.generate_summary()
        
        total_time = (time.perf_counter() - start_time) * 1000
        logger.debug(f"Orchestrator completed in {total_time:.1f}ms")
        
        return output
    
    def _get_ordered_agents(self) -> list[Agent]:
        """Get enabled agents in configured order."""
        agents = []
        
        for name in self.config.agent_order:
            if AgentRegistry.is_enabled(name):
                agent = AgentRegistry.get_instance(name)
                if agent is not None:
                    agents.append(agent)
        
        # Add any enabled agents not in the order list (at the end)
        for name in AgentRegistry.list_enabled():
            if name not in self.config.agent_order:
                agent = AgentRegistry.get_instance(name)
                if agent is not None:
                    agents.append(agent)
        
        return agents
    
    def _run_agent(self, agent: Agent, context: AgentContext) -> AgentResult:
        """Run a single agent with timing."""
        start = time.perf_counter()
        
        try:
            result = agent.run(context)
            result.execution_time_ms = (time.perf_counter() - start) * 1000
            return result
        except Exception as e:
            return AgentResult(
                agent_name=agent.name,
                success=False,
                error=str(e),
                execution_time_ms=(time.perf_counter() - start) * 1000,
            )
    
    def _process_result(self, result: AgentResult, output: AgentOutput) -> None:
        """Process agent result and update aggregated output."""
        if not result.success:
            return
        
        outputs = result.outputs
        
        # Extract regime label
        if "regime_label" in outputs:
            output.regime_label = outputs["regime_label"]
        
        # Extract constraint overrides
        if "suggested_overrides" in outputs:
            for override_dict in outputs["suggested_overrides"]:
                try:
                    override = ConstraintOverride(
                        constraint_name=override_dict["constraint_name"],
                        current_value=override_dict["current_value"],
                        suggested_value=override_dict["suggested_value"],
                        reason=override_dict["reason"],
                        confidence=override_dict.get("confidence", 0.5),
                        is_tightening=override_dict.get("is_tightening", True),
                    )
                    output.constraint_overrides.append(override)
                except (KeyError, TypeError) as e:
                    logger.warning(f"Invalid override format: {e}")
        
        # Extract model weight advice
        if "model_weights" in outputs:
            for advice_dict in outputs["model_weights"]:
                try:
                    advice = ModelWeightAdvice(
                        model_name=advice_dict["model_name"],
                        suggested_weight=advice_dict["suggested_weight"],
                        reason=advice_dict["reason"],
                        recent_performance=advice_dict.get("recent_performance"),
                    )
                    output.model_weight_advice.append(advice)
                except (KeyError, TypeError) as e:
                    logger.warning(f"Invalid model weight format: {e}")
        
        # Extract aggregation advice
        if "aggregation_advice" in outputs:
            output.aggregation_advice = outputs["aggregation_advice"]
    
    def reset(self) -> None:
        """Reset orchestrator state."""
        self.regime_history.clear()


def create_agent_context(
    date: pd.Timestamp,
    tickers: list[str],
    returns_history: pd.DataFrame,
    prices_history: pd.DataFrame | None = None,
    raw_forecasts: dict[str, dict[str, tuple[float, float]]] | None = None,
    calibrated_forecasts: dict[str, tuple[float, float]] | None = None,
    calibration_factors: dict[str, dict[str, float]] | None = None,
    prev_weights: dict[str, float] | None = None,
    covariance: Any | None = None,
    stress_results: dict[str, Any] | None = None,
    current_constraints: dict[str, Any] | None = None,
    validation_metrics: dict[str, dict[str, float]] | None = None,
) -> AgentContext:
    """
    Factory function to create AgentContext.
    
    Provides sensible defaults and data cleaning.
    """
    return AgentContext(
        date=date,
        tickers=tickers,
        returns_history=returns_history,
        prices_history=prices_history,
        raw_forecasts=raw_forecasts or {},
        calibrated_forecasts=calibrated_forecasts or {},
        calibration_factors=calibration_factors or {},
        prev_weights=prev_weights or {t: 0.0 for t in tickers},
        covariance=covariance,
        stress_results=stress_results,
        current_constraints=current_constraints or {},
        validation_metrics=validation_metrics or {},
    )
