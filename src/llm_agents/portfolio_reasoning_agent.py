"""
Portfolio Reasoning Agent.

Explains portfolio decisions using decision traces and model outputs,
generating human-readable investment memos.
"""

import json
from typing import Any

from loguru import logger

from src.agents.base import AgentContext
from src.llm_agents.base import LLMAgent, LLMAgentResult
from src.llm_agents.client import LLMConfig, LLMClient, ToolDefinition
from src.rag.context_builder import RAGContextBuilder


class PortfolioReasoningAgent(LLMAgent):
    """
    LLM agent that explains portfolio decisions.
    
    Capabilities:
    - Interprets decision traces from the backtest engine
    - Explains why weights changed between rebalances
    - Generates investment memos with rationale
    - Identifies key drivers of allocation decisions
    
    Uses cheap models (GPT-4o-mini) by default.
    """
    
    def __init__(
        self,
        llm_config: LLMConfig | None = None,
        llm_client: LLMClient | None = None,
        rag_builder: RAGContextBuilder | None = None,
        circuit_breaker: Any | None = None,
    ) -> None:
        super().__init__(llm_config, llm_client, rag_builder=rag_builder, circuit_breaker=circuit_breaker)
    
    @property
    def name(self) -> str:
        return "portfolio_reasoning"
    
    @property
    def description(self) -> str:
        return "Explains portfolio decisions and generates investment memos"
    
    @property
    def system_prompt(self) -> str:
        return """You are a Portfolio Analyst AI agent specializing in explaining investment decisions.

Your role is to:
1. Analyze decision traces from the portfolio optimization system
2. Explain why specific allocation changes were made
3. Identify the key drivers (forecasts, risk, constraints)
4. Generate clear, professional investment memos

Write in a professional financial analysis style:
- Be specific about numbers and percentages
- Explain the "why" behind each decision
- Highlight risk considerations
- Make it understandable to a sophisticated investor

Format your response as an investment memo:

## Portfolio Rebalancing Memo
**Date:** [date]
**Action Summary:** [brief summary of changes]

### Key Allocation Changes
[Detailed explanation of major position changes]

### Decision Drivers
[What drove these decisions - forecasts, risk, constraints]

### Risk Considerations
[Any risk factors considered]

### Outlook
[Forward-looking context]"""
    
    def _build_task_prompt(
        self,
        context: AgentContext,
        decision_trace: dict[str, Any] | None = None,
        new_weights: dict[str, float] | None = None,
        market_context: str | None = None,
        **kwargs: Any,
    ) -> str:
        """Build the reasoning prompt."""
        # Build context sections
        context_section = self._build_context_prompt(context)
        forecasts_section = self._build_forecasts_prompt(context)
        
        # Weight changes
        weight_changes = []
        if context.prev_weights and new_weights:
            for ticker in context.tickers:
                old_w = context.prev_weights.get(ticker, 0)
                new_w = new_weights.get(ticker, 0)
                if abs(new_w - old_w) > 0.01:
                    direction = "↑" if new_w > old_w else "↓"
                    weight_changes.append(
                        f"  {ticker}: {old_w:.1%} → {new_w:.1%} ({direction} {abs(new_w - old_w):.1%})"
                    )
        
        weight_changes_str = "\n".join(weight_changes) if weight_changes else "No significant changes"
        
        # Decision trace info
        trace_str = ""
        if decision_trace:
            trace_str = f"""
## Decision Trace Data
- Regime: {decision_trace.get('regime', 'N/A')}
- Confidence Score: {decision_trace.get('confidence_score', 'N/A')}
- Exposure Scale: {decision_trace.get('exposure_scale', 'N/A')}
- Rebalance Trigger: {decision_trace.get('rebalance_trigger', 'N/A')}
- Constraint Violations: {decision_trace.get('constraint_violations', 'None')}
"""
        
        # Market context from other agent
        market_ctx_str = ""
        if market_context:
            market_ctx_str = f"""
## Market Context (from Market Context Agent)
{market_context}
"""
        
        prompt = f"""Explain the portfolio rebalancing decision.

## Portfolio Context
{context_section}

## Model Forecasts
{forecasts_section}

## Weight Changes
{weight_changes_str}
{trace_str}
{market_ctx_str}

## Your Task
Write a professional investment memo explaining:
1. What changes were made and why
2. Which forecasts or risk factors drove the decision
3. How market context (if provided) influenced the allocation
4. Any risk considerations or constraints that affected the outcome

Be specific - cite the actual numbers from the forecasts and weights."""

        return prompt
    
    def _parse_response(
        self,
        content: str,
        context: AgentContext,
    ) -> tuple[dict[str, Any], str, float]:
        """Parse the investment memo."""
        outputs = {
            "memo": content,
            "date": str(context.date),
        }
        
        # Extract key points
        lines = content.split("\n")
        summary = ""
        for i, line in enumerate(lines):
            if "action summary" in line.lower() or "summary" in line.lower():
                if i + 1 < len(lines):
                    summary = lines[i + 1].strip()
                    break
        
        if not summary:
            summary = content[:200].replace("\n", " ")
        
        outputs["summary"] = summary
        
        return outputs, summary, 0.85


class PortfolioMemoGenerator:
    """
    Convenience class for generating investment memos from backtest results.
    """
    
    def __init__(
        self,
        llm_config: LLMConfig | None = None,
    ) -> None:
        self.agent = PortfolioReasoningAgent(llm_config)
    
    def generate_memo(
        self,
        context: AgentContext,
        decision_trace: dict[str, Any] | None = None,
        new_weights: dict[str, float] | None = None,
        market_context: str | None = None,
    ) -> str:
        """
        Generate an investment memo for a rebalancing decision.
        
        Args:
            context: Market context at rebalance time.
            decision_trace: Decision trace from backtest engine.
            new_weights: New portfolio weights.
            market_context: Optional context from MarketContextAgent.
            
        Returns:
            Investment memo as formatted string.
        """
        result = self.agent.run(
            context,
            decision_trace=decision_trace,
            new_weights=new_weights,
            market_context=market_context,
        )
        
        if result.success:
            return result.outputs.get("memo", "")
        else:
            return f"Failed to generate memo: {result.error}"
    
    def generate_batch_summary(
        self,
        memos: list[str],
        period_start: str,
        period_end: str,
    ) -> str:
        """
        Generate a summary of multiple rebalancing memos.
        
        Args:
            memos: List of individual investment memos.
            period_start: Start date of period.
            period_end: End date of period.
            
        Returns:
            Summary memo covering the entire period.
        """
        prompt = f"""Summarize these investment memos from {period_start} to {period_end}.

## Individual Memos
{chr(10).join([f"### Memo {i+1}{chr(10)}{m[:500]}..." for i, m in enumerate(memos[:10])])}

## Your Task
Create a period summary that covers:
1. Overall allocation trends during this period
2. Major theme shifts in positioning
3. Key risk events and how the portfolio responded
4. Performance attribution (which decisions worked, which didn't)

Be concise but comprehensive."""

        response = self.agent.llm.simple_chat(prompt, self.agent.system_prompt)
        return response
