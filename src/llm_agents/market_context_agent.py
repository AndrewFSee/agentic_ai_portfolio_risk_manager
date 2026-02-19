"""
Market Context Agent.

Uses Polygon/Massive MCP to fetch news and sentiment data,
providing qualitative market context that quantitative models miss.
"""

import json
from typing import Any

from loguru import logger

from src.agents.base import AgentContext
from src.llm_agents.base import LLMAgent, LLMAgentResult
from src.llm_agents.client import LLMConfig, LLMClient, ToolDefinition
from src.llm_agents.polygon_tools import PolygonMCPClient, create_polygon_tools
from src.rag.context_builder import RAGContextBuilder


class MarketContextAgent(LLMAgent):
    """
    LLM agent that analyzes market context and sentiment.
    
    Capabilities:
    - Fetches news for portfolio assets via Polygon API
    - Analyzes sentiment and identifies key themes
    - Provides macro context for portfolio decisions
    - Flags potential risks from news events
    
    Uses cheap models (GPT-4o-mini) by default.
    """
    
    def __init__(
        self,
        llm_config: LLMConfig | None = None,
        llm_client: LLMClient | None = None,
        polygon_client: PolygonMCPClient | None = None,
        rag_builder: RAGContextBuilder | None = None,
        circuit_breaker: Any | None = None,
    ) -> None:
        super().__init__(llm_config, llm_client, rag_builder=rag_builder, circuit_breaker=circuit_breaker)
        
        # Initialize Polygon client and tools
        self.polygon = polygon_client or PolygonMCPClient()
        self._polygon_tools = create_polygon_tools(self.polygon)
        
        # Tools are passed per-request via _get_tools() — NOT registered
        # on the shared LLMClient — to isolate tool scope per agent.
    
    def _get_tools(self) -> list[ToolDefinition]:
        """Return Polygon tools scoped to this agent only."""
        return self._polygon_tools
    
    @property
    def name(self) -> str:
        return "market_context"
    
    @property
    def description(self) -> str:
        return "Analyzes market news and sentiment to provide qualitative context"
    
    @property
    def system_prompt(self) -> str:
        return """You are a Market Context Analyst AI agent specializing in financial news analysis.

Your role is to:
1. Gather recent news for the portfolio's assets using the available tools
2. Analyze sentiment and identify key market themes
3. Flag potential risks or opportunities from news events
4. Provide context that quantitative models might miss

You have access to these tools:
- get_ticker_news: Fetch recent news for a ticker
- get_ticker_details: Get company information
- get_market_status: Check market open/closed status

Be concise and focus on actionable insights. Highlight:
- Major news events affecting portfolio assets
- Sentiment shifts (bullish/bearish)
- Macro themes (Fed policy, earnings, geopolitical)
- Risk flags that warrant attention

Format your response as:
## Market Sentiment
[Overall sentiment: Bullish/Neutral/Bearish]
[Key drivers]

## Asset-Specific News
[Relevant news for each major holding]

## Risk Flags
[Any concerning developments]

## Actionable Insights
[What this means for portfolio positioning]"""
    
    def _get_tools(self) -> list[ToolDefinition]:
        """Return Polygon tools for this agent."""
        return self._polygon_tools
    
    def _build_task_prompt(self, context: AgentContext, **kwargs: Any) -> str:
        """Build the analysis prompt."""
        # Get top holdings
        top_holdings = []
        if context.prev_weights:
            sorted_weights = sorted(
                context.prev_weights.items(),
                key=lambda x: -x[1]
            )
            top_holdings = [t for t, w in sorted_weights if w > 0.05][:5]
        else:
            top_holdings = context.tickers[:5]
        
        # Build context
        context_section = self._build_context_prompt(context)
        
        prompt = f"""Analyze the current market context for this portfolio.

## Portfolio Context
{context_section}

## Your Task
1. Use the tools to fetch recent news for these key holdings: {', '.join(top_holdings)}
2. Also check overall market sentiment using SPY news
3. Analyze the news and provide a market context summary

Focus on:
- Any earnings announcements or guidance changes
- Fed/macro policy implications
- Sector-specific trends
- Risk events (downgrades, investigations, geopolitical)

Be specific about which news items are most relevant to current portfolio positioning."""

        return prompt
    
    def _parse_response(
        self,
        content: str,
        context: AgentContext,
    ) -> tuple[dict[str, Any], str, float]:
        """Parse the market context analysis."""
        # Extract sentiment from response
        sentiment = "neutral"
        if "bullish" in content.lower():
            sentiment = "bullish"
        elif "bearish" in content.lower():
            sentiment = "bearish"
        
        # Extract risk flags
        risk_flags = []
        if "risk flag" in content.lower():
            # Simple extraction - look for bullet points after Risk Flags
            lines = content.split("\n")
            in_risk_section = False
            for line in lines:
                if "risk flag" in line.lower():
                    in_risk_section = True
                    continue
                if in_risk_section:
                    if line.strip().startswith("-") or line.strip().startswith("•"):
                        risk_flags.append(line.strip().lstrip("-•").strip())
                    elif line.startswith("#"):
                        in_risk_section = False
        
        # Calculate confidence based on tool usage
        confidence = 0.6  # Base confidence
        if "error" not in content.lower():
            confidence = 0.8
        
        outputs = {
            "analysis": content,
            "sentiment": sentiment,
            "risk_flags": risk_flags,
        }
        
        # Generate concise rationale
        rationale = f"Market sentiment: {sentiment}. "
        if risk_flags:
            rationale += f"Risk flags: {len(risk_flags)}. "
        rationale += content[:150].replace("\n", " ")
        
        return outputs, rationale, confidence
    
    def get_sentiment_for_asset(
        self,
        context: AgentContext,
        ticker: str,
    ) -> dict[str, Any]:
        """
        Quick sentiment check for a single asset.
        
        Args:
            context: Market context.
            ticker: Asset ticker.
            
        Returns:
            Sentiment analysis for the asset.
        """
        # Direct API call without full LLM analysis
        news = self.polygon.get_ticker_news(ticker, limit=3)
        
        # Count sentiment
        sentiments = [a.get("sentiment", "neutral") for a in news.get("articles", [])]
        bullish = sentiments.count("positive") + sentiments.count("bullish")
        bearish = sentiments.count("negative") + sentiments.count("bearish")
        
        if bullish > bearish:
            overall = "bullish"
        elif bearish > bullish:
            overall = "bearish"
        else:
            overall = "neutral"
        
        return {
            "ticker": ticker,
            "sentiment": overall,
            "bullish_count": bullish,
            "bearish_count": bearish,
            "articles": news.get("articles", []),
        }
