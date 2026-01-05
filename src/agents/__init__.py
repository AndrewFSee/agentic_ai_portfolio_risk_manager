"""
Agents module for portfolio risk management.

Provides an orchestration layer of rule-based agents that analyze market regime,
advise on constraint adjustments, and propose model weighting strategies.

All agents are advisory-only in the initial implementation - they do not
directly modify optimization parameters but log recommendations for review.
"""

from src.agents.base import (
    Agent,
    AgentContext,
    AgentResult,
    AgentOutput,
    RegimeLabel,
    ConstraintOverride,
    ModelWeightAdvice,
    AggregationAdvice,
)
from src.agents.registry import (
    AgentRegistry,
    register_agent,
    get_agent,
    list_agents,
)
from src.agents.orchestrator import (
    AgentOrchestrator,
    OrchestratorConfig,
    create_agent_context,
)

# Import agents module to register agents via decorators
from src.agents import agents as _agents_module  # noqa: F401

__all__ = [
    # Base classes
    "Agent",
    "AgentContext",
    "AgentResult",
    "AgentOutput",
    # Data classes
    "RegimeLabel",
    "ConstraintOverride",
    "ModelWeightAdvice",
    "AggregationAdvice",
    # Registry
    "AgentRegistry",
    "register_agent",
    "get_agent",
    "list_agents",
    # Orchestrator
    "AgentOrchestrator",
    "OrchestratorConfig",
    "create_agent_context",
]
