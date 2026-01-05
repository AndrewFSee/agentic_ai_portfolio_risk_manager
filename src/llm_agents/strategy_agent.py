"""
Strategy Tuning Agent.

Analyzes backtest performance and proposes configuration improvements
based on historical results and market conditions.
"""

import json
from typing import Any

from loguru import logger

from src.agents.base import AgentContext
from src.llm_agents.base import LLMAgent, LLMAgentResult
from src.llm_agents.client import LLMConfig, LLMClient


class StrategyTuningAgent(LLMAgent):
    """
    LLM agent that analyzes backtest results and suggests improvements.
    
    Capabilities:
    - Analyzes performance metrics across periods
    - Identifies patterns in what's working/not working
    - Suggests config parameter changes
    - Explains trade-offs of different settings
    
    Uses cheap models (GPT-4o-mini) by default.
    """
    
    def __init__(
        self,
        llm_config: LLMConfig | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        super().__init__(llm_config, llm_client)
    
    def validate_context(self, context: AgentContext) -> bool:
        """Strategy tuning doesn't require tickers - just config and results."""
        return True  # Always valid - we just need config/results
    
    @property
    def name(self) -> str:
        return "strategy_tuning"
    
    @property
    def description(self) -> str:
        return "Analyzes backtest performance and suggests config improvements"
    
    @property
    def system_prompt(self) -> str:
        return """You are a Quantitative Strategy AI specializing in portfolio optimization tuning.

Your role is to:
1. Analyze backtest performance across different time periods
2. Identify what's driving results (good and bad)
3. Suggest config parameter improvements
4. Explain trade-offs between different settings

Key parameters you can tune:
- momentum_weight: Weight on momentum signals (0-1)
- volatility_weight: Weight on low-vol factor (0-1)
- mean_reversion_weight: Weight on mean reversion (0-1)
- regime_enabled: Whether to use regime detection
- max_position_size: Maximum weight per position
- min_position_size: Minimum weight per position
- target_volatility: Target portfolio volatility
- rebalance_threshold: Minimum change for rebalance

When suggesting changes, consider:
- Overfitting risk (simple is better)
- Regime dependence (will it work in different markets?)
- Transaction costs (more trading = more costs)
- Robustness (small changes shouldn't break it)

Format your response as:

## Performance Analysis
[What the numbers tell us]

## Key Insights
[What's working, what's not]

## Recommended Changes
For each change:
PARAM: {name} | FROM: {value} | TO: {value} | RATIONALE: {reason}

## Trade-offs
[What are the risks of these changes]

## Confidence Assessment
[How confident are you, and why]"""
    
    def _build_task_prompt(
        self,
        context: AgentContext,
        backtest_results: dict[str, Any] | None = None,
        current_config: dict[str, Any] | None = None,
        period_comparisons: list[dict[str, Any]] | None = None,
        market_context: str | None = None,
        **kwargs: Any,
    ) -> str:
        """Build the strategy tuning prompt."""
        # Current config
        config_str = ""
        if current_config:
            config_str = "## Current Configuration\n```yaml\n"
            for key, value in current_config.items():
                config_str += f"{key}: {value}\n"
            config_str += "```\n"
        
        # Backtest results
        results_str = ""
        if backtest_results:
            results_str = "## Latest Backtest Results\n"
            for metric, value in backtest_results.items():
                if isinstance(value, float):
                    results_str += f"- {metric}: {value:.4f}\n"
                else:
                    results_str += f"- {metric}: {value}\n"
        
        # Period comparisons
        period_str = ""
        if period_comparisons:
            period_str = "## Performance Across Periods\n"
            for period in period_comparisons:
                period_str += f"\n### {period.get('name', 'Period')}\n"
                period_str += f"- Period: {period.get('start', '?')} to {period.get('end', '?')}\n"
                for metric, value in period.items():
                    if metric not in ('name', 'start', 'end'):
                        if isinstance(value, float):
                            period_str += f"- {metric}: {value:.4f}\n"
                        else:
                            period_str += f"- {metric}: {value}\n"
        
        # Agent signals if available
        agent_str = ""
        if hasattr(context, 'agent_signals') and context.agent_signals:
            agent_str = "## Current Agent Signals\n"
            for agent_name, signal in context.agent_signals.items():
                agent_str += f"- {agent_name}: {signal}\n"
        
        # Market context from other agent
        market_ctx_str = ""
        if market_context:
            market_ctx_str = f"""
## Current Market Context
{market_context[:500]}
"""
        
        prompt = f"""Analyze the strategy's performance and suggest improvements.

{config_str}

{results_str}

{period_str}

{agent_str}

{market_ctx_str}

## Your Task
1. Analyze what's driving the strategy's performance
2. Identify patterns across different market conditions
3. Suggest specific parameter changes
4. Explain the trade-offs and risks

Be specific about parameter recommendations using the format:
PARAM: {{name}} | FROM: {{value}} | TO: {{value}} | RATIONALE: {{reason}}

Focus on robust changes that will generalize well, not overfit to past data."""

        return prompt
    
    def _parse_response(
        self,
        content: str,
        context: AgentContext,
    ) -> tuple[dict[str, Any], str, float]:
        """Parse the strategy tuning response."""
        import re
        
        # Extract parameter suggestions
        param_suggestions = []
        param_pattern = r'PARAM:\s*(\w+)\s*\|\s*FROM:\s*([\w.]+)\s*\|\s*TO:\s*([\w.]+)\s*\|\s*RATIONALE:\s*(.+?)(?=\n|$)'
        matches = re.findall(param_pattern, content, re.IGNORECASE)
        
        for name, from_val, to_val, rationale in matches:
            # Try to parse numeric values
            try:
                from_parsed = float(from_val)
            except ValueError:
                from_parsed = from_val.strip().lower() == 'true' if from_val.strip().lower() in ('true', 'false') else from_val.strip()
            
            try:
                to_parsed = float(to_val)
            except ValueError:
                to_parsed = to_val.strip().lower() == 'true' if to_val.strip().lower() in ('true', 'false') else to_val.strip()
            
            param_suggestions.append({
                "name": name.strip(),
                "from_value": from_parsed,
                "to_value": to_parsed,
                "rationale": rationale.strip(),
            })
        
        # Extract confidence level
        confidence = 0.7  # Default
        if "high confidence" in content.lower():
            confidence = 0.85
        elif "moderate confidence" in content.lower():
            confidence = 0.7
        elif "low confidence" in content.lower():
            confidence = 0.5
        
        outputs = {
            "analysis": content,
            "param_suggestions": param_suggestions,
            "num_suggestions": len(param_suggestions),
        }
        
        # Generate rationale
        if param_suggestions:
            params = [s["name"] for s in param_suggestions[:3]]
            rationale = f"Suggested {len(param_suggestions)} changes: {', '.join(params)}"
        else:
            rationale = "No specific parameter changes suggested"
        
        return outputs, rationale, confidence
    
    def get_config_suggestions(
        self,
        context: AgentContext,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        Get config change suggestions.
        
        Args:
            context: Market context.
            **kwargs: Backtest results, current config, etc.
            
        Returns:
            Dict with suggested config changes.
        """
        result = self.run(context, **kwargs)
        
        if result.success:
            suggestions = result.outputs.get("param_suggestions", [])
            return {
                s["name"]: s["to_value"]
                for s in suggestions
            }
        return {}


class StrategyAnalyzer:
    """
    Convenience class for analyzing strategy performance.
    """
    
    def __init__(self, agent: StrategyTuningAgent | None = None):
        self.agent = agent or StrategyTuningAgent()
    
    def analyze_performance(
        self,
        backtest_results: dict[str, Any],
        current_config: dict[str, Any],
        period_comparisons: list[dict[str, Any]] | None = None,
        tickers: list[str] | None = None,
    ) -> dict[str, Any]:
        """
        Analyze strategy performance and get improvement suggestions.
        
        Args:
            backtest_results: Latest backtest metrics.
            current_config: Current strategy config.
            period_comparisons: Results across different periods.
            tickers: List of tickers in universe.
            
        Returns:
            Dict with analysis and suggestions.
        """
        # Create minimal context
        context = AgentContext(
            timestamp=None,
            tickers=tickers or [],
            prices={},
            volumes={},
        )
        
        result = self.agent.run(
            context,
            backtest_results=backtest_results,
            current_config=current_config,
            period_comparisons=period_comparisons,
        )
        
        return {
            "success": result.success,
            "analysis": result.outputs.get("analysis", ""),
            "suggestions": result.outputs.get("param_suggestions", []),
            "rationale": result.rationale,
            "confidence": result.confidence,
        }
