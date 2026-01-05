"""
Base classes for LLM-powered agents.

Extends the existing agent framework to support LLM-based reasoning
with tool calling and multi-agent collaboration.
"""

from abc import abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from loguru import logger

from src.agents.base import Agent, AgentContext, AgentResult
from src.llm_agents.client import LLMClient, LLMConfig, LLMMessage, ToolDefinition


@dataclass
class LLMAgentResult(AgentResult):
    """
    Extended result for LLM agents.
    
    Adds LLM-specific metadata like tokens used and tool calls made.
    """
    tokens_used: dict[str, int] = field(default_factory=dict)
    tool_calls_made: list[dict[str, Any]] = field(default_factory=list)
    model_used: str = ""
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        base = super().to_dict()
        base.update({
            "tokens_used": self.tokens_used,
            "tool_calls_made": self.tool_calls_made,
            "model_used": self.model_used,
        })
        return base


class LLMAgent(Agent):
    """
    Base class for LLM-powered agents.
    
    Provides infrastructure for:
    - LLM client management
    - System prompt generation
    - Tool registration
    - Structured output parsing
    """
    
    def __init__(
        self,
        llm_config: LLMConfig | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        """
        Initialize LLM agent.
        
        Args:
            llm_config: Configuration for LLM (creates new client if provided).
            llm_client: Existing client to reuse (for shared context).
        """
        if llm_client:
            self.llm = llm_client
        elif llm_config:
            self.llm = LLMClient(llm_config)
        else:
            # Default: cheap OpenAI model
            self.llm = LLMClient(LLMConfig())
        
        # Register tools
        self._register_tools()
    
    def validate_context(self, context: AgentContext) -> bool:
        """
        LLM agents have relaxed validation since they can work with limited data.
        
        Only require tickers list - LLM can fetch data via tools.
        """
        return len(context.tickers) > 0
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Unique agent name."""
        pass
    
    @property
    def system_prompt(self) -> str:
        """System prompt for this agent."""
        return f"""You are {self.name}, an AI agent specialized in portfolio analysis.
You help analyze portfolio decisions, market conditions, and risk management.
Be concise, quantitative, and actionable in your responses.
Always cite specific data and metrics to support your analysis."""
    
    def _register_tools(self) -> None:
        """Register tools for this agent. Override in subclasses."""
        pass
    
    def _get_tools(self) -> list[ToolDefinition]:
        """Get tools available to this agent."""
        return []
    
    def _build_context_prompt(self, context: AgentContext) -> str:
        """Build a prompt section describing the current context."""
        lines = [
            f"Current Date: {context.date.strftime('%Y-%m-%d') if hasattr(context.date, 'strftime') else context.date}",
            f"Portfolio Assets: {', '.join(context.tickers)}",
            "",
        ]
        
        # Add previous weights
        if context.prev_weights:
            lines.append("Current Portfolio Weights:")
            for ticker, weight in sorted(context.prev_weights.items(), key=lambda x: -x[1]):
                if weight > 0.01:
                    lines.append(f"  {ticker}: {weight:.1%}")
            lines.append("")
        
        # Add recent performance
        lines.append("Recent Performance (last 4 weeks):")
        for ticker in context.tickers[:5]:  # Limit for prompt length
            if ticker in context.returns_history.columns:
                recent_ret = context.returns_history[ticker].iloc[-4:].sum()
                lines.append(f"  {ticker}: {recent_ret:.2%}")
        lines.append("")
        
        # Add volatility
        lines.append("Current Volatility (annualized):")
        for ticker in context.tickers[:5]:
            vol = context.get_rolling_vol(ticker, window=12)
            if vol:
                lines.append(f"  {ticker}: {vol:.1%}")
        
        return "\n".join(lines)
    
    def _build_forecasts_prompt(self, context: AgentContext) -> str:
        """Build a prompt section describing model forecasts."""
        if not context.calibrated_forecasts:
            return "No model forecasts available."
        
        lines = ["Model Forecasts (expected return, uncertainty):"]
        for ticker, (mu, sigma) in sorted(
            context.calibrated_forecasts.items(),
            key=lambda x: -x[1][0],
        ):
            lines.append(f"  {ticker}: {mu:.2%} ± {sigma:.2%}")
        
        return "\n".join(lines)
    
    @abstractmethod
    def _build_task_prompt(self, context: AgentContext, **kwargs: Any) -> str:
        """Build the task-specific prompt. Override in subclasses."""
        pass
    
    def run(self, context: AgentContext, **kwargs: Any) -> LLMAgentResult:
        """
        Execute the LLM agent.
        
        Args:
            context: Current market context.
            **kwargs: Additional arguments for the specific agent.
            
        Returns:
            LLMAgentResult with analysis and recommendations.
        """
        import time
        start_time = time.perf_counter()
        
        if not self.validate_context(context):
            return LLMAgentResult(
                agent_name=self.name,
                success=False,
                error="Insufficient context data",
            )
        
        try:
            # Build messages
            messages = [
                LLMMessage(role="system", content=self.system_prompt),
                LLMMessage(role="user", content=self._build_task_prompt(context, **kwargs)),
            ]
            
            # Get response
            response = self.llm.chat(
                messages=messages,
                tools=self._get_tools(),
                auto_execute_tools=True,
            )
            
            # Parse response into structured output
            outputs, rationale, confidence = self._parse_response(response.content, context)
            
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            
            return LLMAgentResult(
                agent_name=self.name,
                success=True,
                outputs=outputs,
                rationale=rationale,
                confidence=confidence,
                execution_time_ms=elapsed_ms,
                tokens_used=response.usage,
                tool_calls_made=response.tool_calls,
                model_used=response.model,
            )
            
        except Exception as e:
            logger.error(f"LLM agent {self.name} failed: {e}")
            return LLMAgentResult(
                agent_name=self.name,
                success=False,
                error=str(e),
            )
    
    def _parse_response(
        self,
        content: str,
        context: AgentContext,
    ) -> tuple[dict[str, Any], str, float]:
        """
        Parse LLM response into structured outputs.
        
        Override in subclasses for custom parsing.
        
        Returns:
            Tuple of (outputs dict, rationale string, confidence float).
        """
        # Default: return content as analysis
        return {
            "analysis": content,
        }, content[:200], 0.7
