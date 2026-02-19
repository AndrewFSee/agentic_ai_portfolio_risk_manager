"""
Risk Analysis Agent.

Assesses portfolio risks and suggests constraint adjustments
based on market conditions and stress test results.
"""

import json
from typing import Any

from loguru import logger

from src.agents.base import AgentContext, ConstraintOverride
from src.llm_agents.base import LLMAgent, LLMAgentResult
from src.llm_agents.client import LLMConfig, LLMClient, ToolDefinition
from src.rag.context_builder import RAGContextBuilder


class RiskAnalysisAgent(LLMAgent):
    """
    LLM agent that analyzes portfolio risks.
    
    Capabilities:
    - Evaluates current risk exposure
    - Interprets stress test results
    - Suggests constraint adjustments
    - Identifies concentration and correlation risks
    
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
        return "risk_analysis"
    
    @property
    def description(self) -> str:
        return "Analyzes portfolio risks and suggests constraint adjustments"
    
    @property
    def system_prompt(self) -> str:
        return """You are a Risk Management AI agent specializing in portfolio risk analysis.
You MUST respond with a JSON object (no markdown, no extra text).

Your role is to:
1. Analyze current portfolio risk exposure
2. Interpret stress test results and their implications
3. Identify concentration, correlation, and tail risks
4. Suggest constraint adjustments when appropriate

Respond with this JSON schema:
{
  "risk_level": "low" | "moderate" | "elevated" | "high",
  "risk_score": <integer 1-10>,
  "summary": "<2-3 sentence risk assessment>",
  "position_analysis": "<concentration/sizing assessment>",
  "stress_implications": "<what stress tests reveal>",
  "constraint_overrides": [
    {
      "constraint_name": "<parameter name>",
      "current_value": <number>,
      "suggested_value": <number>,
      "reason": "<rationale>"
    }
  ]
}

Valid constraint_name values: gross_leverage_max, vol_target, scenario_floor, 
max_turnover, weight_max, weight_min, risk_contribution_max, cvar_max,
group_equity_max, group_bond_max, group_commodity_max."""
    
    def _build_task_prompt(
        self,
        context: AgentContext,
        stress_results: dict[str, Any] | None = None,
        current_drawdown: float | None = None,
        volatility_regime: str | None = None,
        market_context: str | None = None,
        **kwargs: Any,
    ) -> str:
        """Build the risk analysis prompt."""
        # Build context sections
        context_section = self._build_context_prompt(context)
        
        # Current constraints
        constraints_str = ""
        if context.current_constraints:
            constraints_str = "## Current Constraints\n"
            for name, value in context.current_constraints.items():
                if isinstance(value, (int, float)):
                    constraints_str += f"- {name}: {value}\n"
        
        # Stress test results
        stress_str = ""
        if stress_results or context.stress_results:
            stress_data = stress_results or context.stress_results
            stress_str = "## Stress Test Results\n"
            for scenario, impact in stress_data.items():
                if isinstance(impact, dict):
                    stress_str += f"- {scenario}: {json.dumps(impact)}\n"
                else:
                    stress_str += f"- {scenario}: {impact}\n"
        
        # Portfolio concentration
        concentration_str = ""
        if context.prev_weights:
            sorted_weights = sorted(
                context.prev_weights.items(),
                key=lambda x: -x[1]
            )
            top_3 = sorted_weights[:3]
            top_3_sum = sum(w for _, w in top_3)
            concentration_str = f"""## Concentration Analysis
Top 3 positions: {', '.join([f'{t} ({w:.1%})' for t, w in top_3])}
Top 3 total: {top_3_sum:.1%}
"""
        
        # Volatility info
        vol_str = ""
        if context.tickers:
            portfolio_vol = context.get_rolling_vol(context.tickers[0], window=12)
            if portfolio_vol:
                vol_str = f"Reference asset volatility: {portfolio_vol:.1%} annualized\n"
        
        # Current drawdown
        dd_str = ""
        if current_drawdown is not None:
            dd_str = f"Current portfolio drawdown: {current_drawdown:.2%}\n"
        
        # Market context from other agent
        market_ctx_str = ""
        if market_context:
            market_ctx_str = f"""
## Market Context (from Market Context Agent)
{market_context[:500]}
"""
        
        prompt = f"""Analyze the portfolio's risk exposure and provide recommendations.

## Portfolio Context
{context_section}

{concentration_str}

{vol_str}
{dd_str}

{constraints_str}

{stress_str}

{market_ctx_str}

## Your Task
1. Assess the overall risk level of the portfolio
2. Identify any concerning concentration or correlation risks
3. Evaluate how the portfolio would perform under stress
4. Suggest specific constraint adjustments if risk is elevated

Be specific about constraint recommendations using the format:
CONSTRAINT: {{name}} | CURRENT: {{value}} | SUGGESTED: {{value}} | REASON: {{reason}}"""

        return prompt
    
    @property
    def json_mode(self) -> bool:
        return True
    
    def _parse_response(
        self,
        content: str,
        context: AgentContext,
    ) -> tuple[dict[str, Any], str, float]:
        """Parse the structured JSON risk analysis response."""
        import re
        
        # Try JSON parsing first (structured output mode)
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            logger.warning("Risk agent response was not valid JSON, falling back to regex parsing")
            return self._parse_response_legacy(content, context)
        
        risk_level = data.get("risk_level", "moderate").lower()
        risk_score = int(data.get("risk_score", 5))
        
        # Build ConstraintOverride objects from JSON
        constraint_overrides = []
        for ov in data.get("constraint_overrides", []):
            try:
                current_val = float(ov["current_value"])
                suggested_val = float(ov["suggested_value"])
                constraint_overrides.append(ConstraintOverride(
                    constraint_name=ov["constraint_name"].strip(),
                    current_value=current_val,
                    suggested_value=suggested_val,
                    reason=ov.get("reason", "").strip(),
                    confidence=0.7,
                    is_tightening=suggested_val < current_val,
                ))
            except (ValueError, KeyError) as e:
                logger.debug(f"Skipping malformed constraint override: {e}")
                continue
        
        outputs = {
            "analysis": data.get("summary", content),
            "risk_level": risk_level,
            "risk_score": risk_score,
            "position_analysis": data.get("position_analysis", ""),
            "stress_implications": data.get("stress_implications", ""),
            "constraint_overrides": [c.to_dict() for c in constraint_overrides],
        }
        
        # Generate rationale
        rationale = f"Risk level: {risk_level} (score: {risk_score}/10). "
        if constraint_overrides:
            rationale += f"Suggested {len(constraint_overrides)} constraint changes. "
        
        # Confidence based on risk level
        confidence_map = {"low": 0.9, "moderate": 0.8, "elevated": 0.75, "high": 0.7}
        confidence = confidence_map.get(risk_level, 0.8)
        
        return outputs, rationale, confidence
    
    def _parse_response_legacy(
        self,
        content: str,
        context: AgentContext,
    ) -> tuple[dict[str, Any], str, float]:
        """Legacy regex-based parser as fallback."""
        import re
        
        # Extract risk level
        risk_level = "moderate"
        for level in ["low", "moderate", "elevated", "high"]:
            if level in content.lower():
                risk_level = level
                break
        
        # Extract risk score
        risk_score = 5
        score_match = re.search(r'risk score[:\s]+(\d+)', content.lower())
        if score_match:
            risk_score = int(score_match.group(1))
        
        # Extract constraint recommendations
        constraint_overrides = []
        constraint_pattern = r'CONSTRAINT:\s*(\w+)\s*\|\s*CURRENT:\s*([\d.]+)\s*\|\s*SUGGESTED:\s*([\d.]+)\s*\|\s*REASON:\s*(.+?)(?=\n|$)'
        matches = re.findall(constraint_pattern, content, re.IGNORECASE)
        
        for name, current, suggested, reason in matches:
            try:
                current_val = float(current)
                suggested_val = float(suggested)
                constraint_overrides.append(ConstraintOverride(
                    constraint_name=name.strip(),
                    current_value=current_val,
                    suggested_value=suggested_val,
                    reason=reason.strip(),
                    confidence=0.7,
                    is_tightening=suggested_val < current_val,
                ))
            except ValueError:
                continue
        
        outputs = {
            "analysis": content,
            "risk_level": risk_level,
            "risk_score": risk_score,
            "constraint_overrides": [c.to_dict() for c in constraint_overrides],
        }
        
        rationale = f"Risk level: {risk_level} (score: {risk_score}/10). "
        if constraint_overrides:
            rationale += f"Suggested {len(constraint_overrides)} constraint changes. "
        
        confidence_map = {"low": 0.9, "moderate": 0.8, "elevated": 0.75, "high": 0.7}
        confidence = confidence_map.get(risk_level, 0.8)
        
        return outputs, rationale, confidence
    
    def get_constraint_overrides(
        self,
        context: AgentContext,
        **kwargs: Any,
    ) -> list[ConstraintOverride]:
        """
        Get constraint override suggestions.
        
        Args:
            context: Market context.
            **kwargs: Additional context (stress_results, etc.)
            
        Returns:
            List of ConstraintOverride suggestions.
        """
        result = self.run(context, **kwargs)
        
        if result.success:
            overrides_data = result.outputs.get("constraint_overrides", [])
            return [
                ConstraintOverride(**o) if isinstance(o, dict) else o
                for o in overrides_data
            ]
        return []
