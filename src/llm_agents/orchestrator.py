"""
Multi-Agent Orchestrator.

Coordinates multiple LLM agents in a collaborative flow to produce
unified analysis and recommendations for portfolio decisions.
"""

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from loguru import logger

from src.agents.base import AgentContext
from src.llm_agents.base import LLMAgent, LLMAgentResult
from src.llm_agents.client import LLMConfig, LLMClient
from src.llm_agents.market_context_agent import MarketContextAgent
from src.llm_agents.portfolio_reasoning_agent import PortfolioReasoningAgent
from src.llm_agents.risk_agent import RiskAnalysisAgent
from src.llm_agents.strategy_agent import StrategyTuningAgent
from src.rag.config import RAGConfig
from src.rag.context_builder import RAGContextBuilder


@dataclass
class OrchestratorResult:
    """Result from multi-agent orchestration."""
    
    timestamp: datetime
    success: bool
    
    # Individual agent results
    market_context: LLMAgentResult | None = None
    portfolio_reasoning: LLMAgentResult | None = None
    risk_analysis: LLMAgentResult | None = None
    strategy_tuning: LLMAgentResult | None = None
    
    # Synthesized outputs
    unified_analysis: str = ""
    executive_summary: str = ""
    action_items: list[str] = field(default_factory=list)
    
    # Errors
    errors: list[str] = field(default_factory=list)
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "success": self.success,
            "market_context": self.market_context.to_dict() if self.market_context else None,
            "portfolio_reasoning": self.portfolio_reasoning.to_dict() if self.portfolio_reasoning else None,
            "risk_analysis": self.risk_analysis.to_dict() if self.risk_analysis else None,
            "strategy_tuning": self.strategy_tuning.to_dict() if self.strategy_tuning else None,
            "unified_analysis": self.unified_analysis,
            "executive_summary": self.executive_summary,
            "action_items": self.action_items,
            "errors": self.errors,
        }


class MultiAgentOrchestrator:
    """
    Orchestrates multiple LLM agents to produce comprehensive portfolio analysis.
    
    Agent Flow:
    1. MarketContextAgent - Gathers market sentiment and news
    2. PortfolioReasoningAgent - Explains portfolio decisions
    3. RiskAnalysisAgent - Assesses risks and constraints
    4. StrategyTuningAgent - Suggests improvements (optional)
    
    Each agent's output is passed to subsequent agents as context.
    """
    
    def __init__(
        self,
        llm_config: LLMConfig | None = None,
        polygon_api_key: str | None = None,
        enable_strategy_tuning: bool = False,
        rag_config: RAGConfig | None = None,
    ) -> None:
        """
        Initialize orchestrator with agents.
        
        Args:
            llm_config: LLM configuration (shared across agents).
            polygon_api_key: API key for Polygon/Massive.
            enable_strategy_tuning: Whether to run strategy tuning agent.
            rag_config: RAG configuration (None = use defaults).
        """
        self.llm_config = llm_config or LLMConfig()
        self.polygon_api_key = polygon_api_key
        self.enable_strategy_tuning = enable_strategy_tuning
        
        # Create shared LLM client
        self.llm_client = LLMClient(self.llm_config)
        
        # Create shared RAG context builder
        self.rag_config = rag_config or RAGConfig()
        self.rag_builder: RAGContextBuilder | None = None
        if self.rag_config.enabled:
            try:
                self.rag_builder = RAGContextBuilder(config=self.rag_config)
                logger.info("RAG context builder initialised")
            except Exception as e:
                logger.warning(f"RAG init failed (agents will run without RAG): {e}")
        
        # Create shared circuit breaker for all agents
        from src.llm_agents.circuit_breaker import CircuitBreaker
        self.circuit_breaker = CircuitBreaker()
        
        # Initialize agents (PolygonMCPClient reads POLYGON_API_KEY from env)
        self.market_context_agent = MarketContextAgent(
            llm_config=llm_config,
            llm_client=self.llm_client,
            rag_builder=self.rag_builder,
            circuit_breaker=self.circuit_breaker,
        )
        self.portfolio_reasoning_agent = PortfolioReasoningAgent(
            llm_config=llm_config,
            llm_client=self.llm_client,
            rag_builder=self.rag_builder,
            circuit_breaker=self.circuit_breaker,
        )
        self.risk_analysis_agent = RiskAnalysisAgent(
            llm_config=llm_config,
            llm_client=self.llm_client,
            rag_builder=self.rag_builder,
            circuit_breaker=self.circuit_breaker,
        )
        self.strategy_tuning_agent = StrategyTuningAgent(
            llm_config=llm_config,
            llm_client=self.llm_client,
            rag_builder=self.rag_builder,
            circuit_breaker=self.circuit_breaker,
        )
        
        logger.info("MultiAgentOrchestrator initialized with all agents")
    
    def run(
        self,
        context: AgentContext,
        new_weights: dict[str, float] | None = None,
        decision_trace: str | None = None,
        backtest_results: dict[str, Any] | None = None,
        current_config: dict[str, Any] | None = None,
        stress_results: dict[str, Any] | None = None,
    ) -> OrchestratorResult:
        """
        Run the full multi-agent analysis flow.
        
        Args:
            context: Market context.
            new_weights: New portfolio weights (for reasoning agent).
            decision_trace: Decision rationale from quant system.
            backtest_results: Performance metrics (for strategy agent).
            current_config: Current config (for strategy agent).
            stress_results: Stress test results (for risk agent).
            
        Returns:
            OrchestratorResult with all agent outputs.
        """
        timestamp = datetime.now()
        errors = []
        
        logger.info("Starting multi-agent analysis flow")
        
        # Step 1: Market Context Analysis
        logger.info("Step 1: Running Market Context Agent")
        market_context_result = None
        market_context_summary = ""
        
        try:
            market_context_result = self.market_context_agent.run(context)
            if market_context_result.success:
                market_context_summary = market_context_result.outputs.get(
                    "analysis", ""
                )[:1000]  # Limit size for downstream
                logger.info(f"Market context: {market_context_result.rationale}")
            else:
                errors.append(f"Market context failed: {market_context_result.rationale}")
        except Exception as e:
            logger.error(f"Market context agent error: {e}")
            errors.append(f"Market context error: {str(e)}")
        
        # Step 2: Portfolio Reasoning
        logger.info("Step 2: Running Portfolio Reasoning Agent")
        portfolio_reasoning_result = None
        portfolio_memo = ""
        
        try:
            portfolio_reasoning_result = self.portfolio_reasoning_agent.run(
                context,
                new_weights=new_weights,
                decision_trace=decision_trace,
                market_context=market_context_summary,
            )
            if portfolio_reasoning_result.success:
                portfolio_memo = portfolio_reasoning_result.outputs.get(
                    "memo", ""
                )[:1500]
                logger.info(f"Portfolio reasoning: {portfolio_reasoning_result.rationale}")
            else:
                errors.append(f"Portfolio reasoning failed: {portfolio_reasoning_result.rationale}")
        except Exception as e:
            logger.error(f"Portfolio reasoning agent error: {e}")
            errors.append(f"Portfolio reasoning error: {str(e)}")
        
        # Step 3: Risk Analysis
        logger.info("Step 3: Running Risk Analysis Agent")
        risk_analysis_result = None
        risk_summary = ""
        
        try:
            risk_analysis_result = self.risk_analysis_agent.run(
                context,
                stress_results=stress_results,
                market_context=market_context_summary,
            )
            if risk_analysis_result.success:
                risk_level = risk_analysis_result.outputs.get("risk_level", "unknown")
                risk_score = risk_analysis_result.outputs.get("risk_score", 0)
                risk_summary = f"Risk Level: {risk_level} ({risk_score}/10)"
                logger.info(f"Risk analysis: {risk_analysis_result.rationale}")
            else:
                errors.append(f"Risk analysis failed: {risk_analysis_result.rationale}")
        except Exception as e:
            logger.error(f"Risk analysis agent error: {e}")
            errors.append(f"Risk analysis error: {str(e)}")
        
        # Step 4: Strategy Tuning (optional)
        logger.info("Step 4: Running Strategy Tuning Agent")
        strategy_tuning_result = None
        
        if self.enable_strategy_tuning and (backtest_results or current_config):
            try:
                strategy_tuning_result = self.strategy_tuning_agent.run(
                    context,
                    backtest_results=backtest_results,
                    current_config=current_config,
                    market_context=market_context_summary,
                )
                if strategy_tuning_result.success:
                    logger.info(f"Strategy tuning: {strategy_tuning_result.rationale}")
                else:
                    errors.append(f"Strategy tuning failed: {strategy_tuning_result.rationale}")
            except Exception as e:
                logger.error(f"Strategy tuning agent error: {e}")
                errors.append(f"Strategy tuning error: {str(e)}")
        else:
            logger.info("Strategy tuning skipped (not enabled or no backtest data)")
        
        # Step 5: Synthesize Results
        logger.info("Step 5: Synthesizing multi-agent results")
        unified_analysis, executive_summary, action_items = self._synthesize_results(
            market_context_result,
            portfolio_reasoning_result,
            risk_analysis_result,
            strategy_tuning_result,
        )
        
        success = len(errors) == 0 or any([
            market_context_result and market_context_result.success,
            portfolio_reasoning_result and portfolio_reasoning_result.success,
            risk_analysis_result and risk_analysis_result.success,
        ])
        
        logger.info(f"Multi-agent analysis complete. Success: {success}, Errors: {len(errors)}")
        
        return OrchestratorResult(
            timestamp=timestamp,
            success=success,
            market_context=market_context_result,
            portfolio_reasoning=portfolio_reasoning_result,
            risk_analysis=risk_analysis_result,
            strategy_tuning=strategy_tuning_result,
            unified_analysis=unified_analysis,
            executive_summary=executive_summary,
            action_items=action_items,
            errors=errors,
        )
    
    def _synthesize_results(
        self,
        market_context: LLMAgentResult | None,
        portfolio_reasoning: LLMAgentResult | None,
        risk_analysis: LLMAgentResult | None,
        strategy_tuning: LLMAgentResult | None,
    ) -> tuple[str, str, list[str]]:
        """
        Synthesize results from all agents into unified output.
        
        Returns:
            Tuple of (unified_analysis, executive_summary, action_items).
        """
        sections = []
        action_items = []
        
        # Market Context Section
        if market_context and market_context.success:
            sentiment = market_context.outputs.get("sentiment", "neutral")
            sections.append(f"""## Market Context
**Sentiment:** {sentiment}

{market_context.outputs.get('analysis', 'No analysis available.')[:500]}
""")
            
            risk_flags = market_context.outputs.get("risk_flags", [])
            if risk_flags:
                for flag in risk_flags[:3]:
                    action_items.append(f"Monitor: {flag}")
        
        # Portfolio Reasoning Section
        if portfolio_reasoning and portfolio_reasoning.success:
            sections.append(f"""## Portfolio Decision
{portfolio_reasoning.outputs.get('summary', 'No summary available.')}

### Investment Memo
{portfolio_reasoning.outputs.get('memo', 'No memo available.')[:600]}
""")
        
        # Risk Analysis Section
        if risk_analysis and risk_analysis.success:
            risk_level = risk_analysis.outputs.get("risk_level", "unknown")
            risk_score = risk_analysis.outputs.get("risk_score", 0)
            sections.append(f"""## Risk Assessment
**Risk Level:** {risk_level.upper()} ({risk_score}/10)

{risk_analysis.outputs.get('analysis', 'No analysis available.')[:400]}
""")
            
            constraint_overrides = risk_analysis.outputs.get("constraint_overrides", [])
            for override in constraint_overrides[:3]:
                if isinstance(override, dict):
                    action_items.append(
                        f"Consider: {override.get('constraint_name', '?')} → {override.get('suggested_value', '?')}"
                    )
        
        # Strategy Tuning Section
        if strategy_tuning and strategy_tuning.success:
            sections.append(f"""## Strategy Recommendations
{strategy_tuning.outputs.get('analysis', 'No analysis available.')[:400]}
""")
            
            suggestions = strategy_tuning.outputs.get("param_suggestions", [])
            for suggestion in suggestions[:3]:
                if isinstance(suggestion, dict):
                    action_items.append(
                        f"Tune: {suggestion.get('name', '?')} → {suggestion.get('to_value', '?')}"
                    )
        
        unified_analysis = "\n---\n".join(sections) if sections else "No analysis available."
        
        # Generate executive summary
        summary_parts = []
        
        if market_context and market_context.success:
            sentiment = market_context.outputs.get("sentiment", "neutral")
            summary_parts.append(f"Market sentiment is {sentiment}.")
        
        if portfolio_reasoning and portfolio_reasoning.success:
            key_points = portfolio_reasoning.outputs.get("key_points", [])
            if key_points:
                summary_parts.append(key_points[0] if isinstance(key_points[0], str) else str(key_points[0]))
        
        if risk_analysis and risk_analysis.success:
            risk_level = risk_analysis.outputs.get("risk_level", "unknown")
            summary_parts.append(f"Risk assessment: {risk_level}.")
        
        executive_summary = " ".join(summary_parts) if summary_parts else "Analysis incomplete."
        
        return unified_analysis, executive_summary, action_items
    
    def run_quick_analysis(
        self,
        tickers: list[str],
        weights: dict[str, float],
    ) -> OrchestratorResult:
        """
        Run a quick analysis with minimal context.
        
        Args:
            tickers: List of tickers.
            weights: Current portfolio weights.
            
        Returns:
            OrchestratorResult.
        """
        import pandas as pd
        
        context = AgentContext(
            date=pd.Timestamp.now(),
            tickers=tickers,
            returns_history=pd.DataFrame(),
            prev_weights=weights,
        )
        
        return self.run(
            context,
            new_weights=weights,
        )


def create_orchestrator(
    polygon_api_key: str | None = None,
    enable_strategy_tuning: bool = False,
    provider: str = "openai",
    rag_config: RAGConfig | None = None,
) -> MultiAgentOrchestrator:
    """
    Factory function to create orchestrator with configuration.
    
    Args:
        polygon_api_key: API key for Polygon (reads from POLYGON_API_KEY env var if not provided).
        enable_strategy_tuning: Whether to enable strategy tuning agent.
        provider: LLM provider ("openai" or "anthropic").
        rag_config: RAG configuration (None = use defaults with RAG enabled).
        
    Returns:
        Configured MultiAgentOrchestrator.
    """
    import os
    
    api_key = polygon_api_key or os.environ.get("POLYGON_API_KEY")
    
    llm_config = LLMConfig(
        provider=provider,  # type: ignore
        temperature=0.3,
        max_tokens=1500,
    )
    
    return MultiAgentOrchestrator(
        llm_config=llm_config,
        polygon_api_key=api_key,
        enable_strategy_tuning=enable_strategy_tuning,
        rag_config=rag_config,
    )
