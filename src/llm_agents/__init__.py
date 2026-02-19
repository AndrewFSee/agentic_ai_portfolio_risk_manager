"""
LLM-powered multi-agent system for portfolio analysis.

This module provides LLM-based agents that collaborate to:
- Analyze market context and sentiment (via Polygon/Massive MCP)
- Explain portfolio decisions in natural language
- Assess risks and suggest constraint adjustments
- Propose strategy improvements

Uses cheap LLM models (GPT-4o-mini, Claude Haiku) for cost efficiency.
"""

from src.llm_agents.client import LLMClient, LLMConfig
from src.llm_agents.base import LLMAgent, LLMAgentResult
from src.llm_agents.circuit_breaker import CircuitBreaker, CircuitBreakerConfig, CircuitState
from src.llm_agents.polygon_tools import PolygonMCPClient, create_polygon_tools
from src.llm_agents.market_context_agent import MarketContextAgent
from src.llm_agents.portfolio_reasoning_agent import PortfolioReasoningAgent, PortfolioMemoGenerator
from src.llm_agents.risk_agent import RiskAnalysisAgent
from src.llm_agents.strategy_agent import StrategyTuningAgent, StrategyAnalyzer
from src.llm_agents.orchestrator import MultiAgentOrchestrator, OrchestratorResult, create_orchestrator

__all__ = [
    # Core
    "LLMClient",
    "LLMConfig",
    "LLMAgent",
    "LLMAgentResult",
    # Circuit Breaker
    "CircuitBreaker",
    "CircuitBreakerConfig",
    "CircuitState",
    # Polygon Integration
    "PolygonMCPClient",
    "create_polygon_tools",
    # Agents
    "MarketContextAgent",
    "PortfolioReasoningAgent",
    "PortfolioMemoGenerator",
    "RiskAnalysisAgent",
    "StrategyTuningAgent",
    "StrategyAnalyzer",
    # Orchestrator
    "MultiAgentOrchestrator",
    "OrchestratorResult",
    "create_orchestrator",
]
