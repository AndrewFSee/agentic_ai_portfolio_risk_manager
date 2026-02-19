"""
Tests for LLM agent system.

Tests cover:
- Circuit breaker behavior
- Agent response parsing (JSON + legacy fallback)
- Polygon TTL cache
- Constraint override application
- Tool scope isolation
"""

import json
import time
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.agents.base import AgentContext, ConstraintOverride
from src.llm_agents.circuit_breaker import CircuitBreaker, CircuitBreakerConfig, CircuitState
from src.llm_agents.polygon_tools import ttl_cache


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def agent_context() -> AgentContext:
    """Minimal AgentContext for testing."""
    return AgentContext(
        date=pd.Timestamp("2024-01-15"),
        tickers=["SPY", "TLT", "GLD"],
        returns_history=pd.DataFrame(
            np.random.randn(52, 3) * 0.02,
            columns=["SPY", "TLT", "GLD"],
            index=pd.date_range("2023-01-01", periods=52, freq="W"),
        ),
        prev_weights={"SPY": 0.5, "TLT": 0.3, "GLD": 0.2},
        covariance=np.eye(3) * 0.01,
        current_constraints={
            "gross_leverage_max": 1.5,
            "volatility_target_annual": 0.10,
            "scenario_floor": -0.08,
            "weight_max": 0.6,
            "turnover_max": 0.25,
        },
    )


# ── Circuit Breaker Tests ────────────────────────────────────────────────────

class TestCircuitBreaker:

    def test_initial_state_is_closed(self):
        cb = CircuitBreaker()
        assert cb.state == CircuitState.CLOSED
        assert cb.allow_request() is True

    def test_opens_after_threshold_failures(self):
        config = CircuitBreakerConfig(failure_threshold=3, cooldown_seconds=60)
        cb = CircuitBreaker(config)
        
        cb.record_failure()
        cb.record_failure()
        assert cb.state == CircuitState.CLOSED
        
        cb.record_failure()
        assert cb.state == CircuitState.OPEN
        assert cb.allow_request() is False

    def test_success_resets_failure_count(self):
        config = CircuitBreakerConfig(failure_threshold=3)
        cb = CircuitBreaker(config)
        
        cb.record_failure()
        cb.record_failure()
        cb.record_success()
        cb.record_failure()
        cb.record_failure()
        # Still CLOSED because success reset the counter
        assert cb.state == CircuitState.CLOSED

    def test_transitions_to_half_open_after_cooldown(self):
        config = CircuitBreakerConfig(failure_threshold=2, cooldown_seconds=0.1)
        cb = CircuitBreaker(config)
        
        cb.record_failure()
        cb.record_failure()
        assert cb.state == CircuitState.OPEN
        
        time.sleep(0.15)
        assert cb.state == CircuitState.HALF_OPEN
        assert cb.allow_request() is True

    def test_half_open_success_closes_circuit(self):
        config = CircuitBreakerConfig(failure_threshold=2, cooldown_seconds=0.05)
        cb = CircuitBreaker(config)
        
        cb.record_failure()
        cb.record_failure()
        time.sleep(0.1)
        
        assert cb.state == CircuitState.HALF_OPEN
        cb.record_success()
        assert cb.state == CircuitState.CLOSED

    def test_half_open_failure_reopens_circuit(self):
        config = CircuitBreakerConfig(failure_threshold=2, cooldown_seconds=0.05)
        cb = CircuitBreaker(config)
        
        cb.record_failure()
        cb.record_failure()
        time.sleep(0.1)
        
        assert cb.state == CircuitState.HALF_OPEN
        cb.record_failure()
        assert cb.state == CircuitState.OPEN

    def test_reset_clears_everything(self):
        cb = CircuitBreaker(CircuitBreakerConfig(failure_threshold=1))
        cb.record_failure()
        assert cb.state == CircuitState.OPEN
        
        cb.reset()
        assert cb.state == CircuitState.CLOSED
        assert cb.allow_request() is True

    def test_get_stats(self):
        cb = CircuitBreaker()
        cb.record_failure()
        stats = cb.get_stats()
        assert stats["failure_count"] == 1
        assert stats["state"] == "closed"


# ── TTL Cache Tests ──────────────────────────────────────────────────────────

class TestTTLCache:

    def test_caches_result(self):
        call_count = 0
        
        class Obj:
            @ttl_cache(ttl_seconds=60)
            def method(self, key: str) -> str:
                nonlocal call_count
                call_count += 1
                return f"result_{key}"
        
        obj = Obj()
        assert obj.method("a") == "result_a"
        assert obj.method("a") == "result_a"
        assert call_count == 1  # Cached

    def test_different_args_not_cached(self):
        call_count = 0
        
        class Obj:
            @ttl_cache(ttl_seconds=60)
            def method(self, key: str) -> str:
                nonlocal call_count
                call_count += 1
                return f"result_{key}"
        
        obj = Obj()
        obj.method("a")
        obj.method("b")
        assert call_count == 2

    def test_expires_after_ttl(self):
        call_count = 0
        
        class Obj:
            @ttl_cache(ttl_seconds=0.05)
            def method(self, key: str) -> str:
                nonlocal call_count
                call_count += 1
                return f"result_{key}"
        
        obj = Obj()
        obj.method("a")
        time.sleep(0.1)
        obj.method("a")
        assert call_count == 2  # Re-fetched after TTL expired

    def test_cache_clear(self):
        class Obj:
            @ttl_cache(ttl_seconds=60)
            def method(self, key: str) -> str:
                return "result"
        
        obj = Obj()
        obj.method("a")
        assert len(obj.method.cache) == 1
        obj.method.cache_clear()
        assert len(obj.method.cache) == 0


# ── Risk Agent Response Parsing Tests ────────────────────────────────────────

class TestRiskAgentParsing:

    def test_json_response_parsing(self, agent_context):
        """Test that structured JSON response is parsed correctly."""
        from src.llm_agents.risk_agent import RiskAnalysisAgent
        
        agent = RiskAnalysisAgent.__new__(RiskAnalysisAgent)
        
        json_response = json.dumps({
            "risk_level": "elevated",
            "risk_score": 7,
            "summary": "Portfolio shows elevated risk due to concentration",
            "position_analysis": "SPY at 50% is high",
            "stress_implications": "Would lose 12% in crash scenario",
            "constraint_overrides": [
                {
                    "constraint_name": "gross_leverage_max",
                    "current_value": 1.5,
                    "suggested_value": 1.2,
                    "reason": "High vol regime"
                },
                {
                    "constraint_name": "weight_max",
                    "current_value": 0.6,
                    "suggested_value": 0.4,
                    "reason": "Reduce concentration"
                }
            ]
        })
        
        outputs, rationale, confidence = agent._parse_response(json_response, agent_context)
        
        assert outputs["risk_level"] == "elevated"
        assert outputs["risk_score"] == 7
        assert len(outputs["constraint_overrides"]) == 2
        assert outputs["constraint_overrides"][0]["constraint_name"] == "gross_leverage_max"
        assert outputs["constraint_overrides"][0]["suggested_value"] == 1.2
        assert "elevated" in rationale.lower()
        assert confidence == 0.75  # elevated → 0.75

    def test_legacy_fallback_parsing(self, agent_context):
        """Test that non-JSON response falls back to regex parsing."""
        from src.llm_agents.risk_agent import RiskAnalysisAgent
        
        agent = RiskAnalysisAgent.__new__(RiskAnalysisAgent)
        
        legacy_response = """## Risk Assessment Summary
Overall risk level: High

## Constraint Recommendations
CONSTRAINT: gross_leverage_max | CURRENT: 1.5 | SUGGESTED: 1.0 | REASON: Crisis regime

## Risk Score
Risk score: 8
"""
        outputs, rationale, confidence = agent._parse_response(legacy_response, agent_context)
        
        assert outputs["risk_level"] == "high"
        assert outputs["risk_score"] == 8
        assert len(outputs["constraint_overrides"]) == 1


# ── Strategy Agent Response Parsing Tests ────────────────────────────────────

class TestStrategyAgentParsing:

    def test_json_response_parsing(self, agent_context):
        """Test structured JSON response parsing."""
        from src.llm_agents.strategy_agent import StrategyTuningAgent
        
        agent = StrategyTuningAgent.__new__(StrategyTuningAgent)
        
        json_response = json.dumps({
            "performance_analysis": "Strategy performed well in trending markets",
            "key_insights": "Momentum factor drove most returns",
            "param_suggestions": [
                {
                    "name": "momentum_weight",
                    "from_value": 0.3,
                    "to_value": 0.4,
                    "rationale": "Strong momentum signal"
                }
            ],
            "trade_offs": "Higher momentum weight increases crash sensitivity",
            "confidence": "moderate"
        })
        
        outputs, rationale, confidence = agent._parse_response(json_response, agent_context)
        
        assert outputs["num_suggestions"] == 1
        assert outputs["param_suggestions"][0]["name"] == "momentum_weight"
        assert outputs["param_suggestions"][0]["to_value"] == 0.4
        assert confidence == 0.7  # moderate

    def test_legacy_fallback_parsing(self, agent_context):
        """Test non-JSON response falls back to regex parsing."""
        from src.llm_agents.strategy_agent import StrategyTuningAgent
        
        agent = StrategyTuningAgent.__new__(StrategyTuningAgent)
        
        legacy_response = """## Recommended Changes
PARAM: momentum_weight | FROM: 0.3 | TO: 0.5 | RATIONALE: Better signal quality
PARAM: target_volatility | FROM: 0.10 | TO: 0.08 | RATIONALE: De-risk

## Confidence Assessment
High confidence in these changes.
"""
        outputs, rationale, confidence = agent._parse_response(legacy_response, agent_context)
        
        assert outputs["num_suggestions"] == 2
        assert confidence == 0.85  # "high confidence"


# ── Constraint Override Application Tests ────────────────────────────────────

class TestConstraintOverrideApplication:

    def test_apply_overrides_to_constraint_builder(self):
        """Test that ConstraintBuilder.apply_overrides patches config."""
        from src.config import ConstraintConfig
        from src.optimizer.constraints import ConstraintBuilder
        
        config = ConstraintConfig(
            gross_leverage_max=1.5,
            volatility_target_annual=0.10,
            weight_max=0.6,
        )
        builder = ConstraintBuilder(config, tickers=["SPY", "TLT", "GLD"])
        
        overrides = [
            ConstraintOverride(
                constraint_name="gross_leverage_max",
                current_value=1.5,
                suggested_value=1.2,
                reason="High vol",
                confidence=0.8,
                is_tightening=True,
            ),
            ConstraintOverride(
                constraint_name="vol_target",  # Maps to volatility_target_annual
                current_value=0.10,
                suggested_value=0.07,
                reason="Crisis",
                confidence=0.75,
                is_tightening=True,
            ),
        ]
        
        applied = builder.apply_overrides(overrides, min_confidence=0.6)
        
        assert len(applied) == 2
        assert config.gross_leverage_max == 1.2
        assert config.volatility_target_annual == 0.07
        
        # Reset restores originals
        builder.reset_overrides()
        assert config.gross_leverage_max == 1.5
        assert config.volatility_target_annual == 0.10

    def test_low_confidence_overrides_skipped(self):
        """Test that overrides below confidence threshold are skipped."""
        from src.config import ConstraintConfig
        from src.optimizer.constraints import ConstraintBuilder
        
        config = ConstraintConfig(gross_leverage_max=1.5)
        builder = ConstraintBuilder(config)
        
        overrides = [
            ConstraintOverride(
                constraint_name="gross_leverage_max",
                current_value=1.5,
                suggested_value=1.0,
                reason="Low confidence",
                confidence=0.3,  # Below threshold
                is_tightening=True,
            ),
        ]
        
        applied = builder.apply_overrides(overrides, min_confidence=0.6)
        assert len(applied) == 0
        assert config.gross_leverage_max == 1.5

    def test_loosening_overrides_skipped_by_default(self):
        """Test that loosening overrides are skipped unless explicitly allowed."""
        from src.config import ConstraintConfig
        from src.optimizer.constraints import ConstraintBuilder
        
        config = ConstraintConfig(gross_leverage_max=1.5)
        builder = ConstraintBuilder(config)
        
        overrides = [
            ConstraintOverride(
                constraint_name="gross_leverage_max",
                current_value=1.5,
                suggested_value=2.0,
                reason="Risk-on",
                confidence=0.8,
                is_tightening=False,
            ),
        ]
        
        applied = builder.apply_overrides(overrides, min_confidence=0.6)
        assert len(applied) == 0
        
        # Allow loosening
        applied = builder.apply_overrides(overrides, min_confidence=0.6, allow_loosening=True)
        assert len(applied) == 1
        assert config.gross_leverage_max == 2.0
        builder.reset_overrides()

    def test_unknown_constraint_name_skipped(self):
        """Test that unknown constraint names are skipped gracefully."""
        from src.config import ConstraintConfig
        from src.optimizer.constraints import ConstraintBuilder
        
        config = ConstraintConfig()
        builder = ConstraintBuilder(config)
        
        overrides = [
            ConstraintOverride(
                constraint_name="max_weight_SPY",  # Per-asset, not mapped
                current_value=0.5,
                suggested_value=0.3,
                reason="Concentration",
                confidence=0.8,
                is_tightening=True,
            ),
        ]
        
        applied = builder.apply_overrides(overrides, min_confidence=0.6)
        assert len(applied) == 0


# ── Tool Scope Isolation Tests ───────────────────────────────────────────────

class TestToolScopeIsolation:

    def test_market_context_agent_has_polygon_tools(self):
        """MarketContextAgent should expose Polygon tools via _get_tools()."""
        from src.llm_agents.market_context_agent import MarketContextAgent
        from src.llm_agents.client import LLMClient, LLMConfig
        
        client = LLMClient(LLMConfig())
        agent = MarketContextAgent(llm_client=client)
        
        tools = agent._get_tools()
        tool_names = {t.name for t in tools}
        assert "get_ticker_news" in tool_names
        assert "get_ticker_details" in tool_names
        assert "get_market_status" in tool_names
        assert "get_price_data" not in tool_names  # Redundant with engine data
        assert len(tools) == 3

    def test_risk_agent_has_no_tools(self):
        """RiskAnalysisAgent should have no tools."""
        from src.llm_agents.risk_agent import RiskAnalysisAgent
        from src.llm_agents.client import LLMClient, LLMConfig
        
        client = LLMClient(LLMConfig())
        agent = RiskAnalysisAgent(llm_client=client)
        
        assert agent._get_tools() == []

    def test_polygon_tools_not_on_shared_client(self):
        """Polygon tools should NOT be registered on the shared LLM client."""
        from src.llm_agents.market_context_agent import MarketContextAgent
        from src.llm_agents.client import LLMClient, LLMConfig
        
        shared_client = LLMClient(LLMConfig())
        agent = MarketContextAgent(llm_client=shared_client)
        
        # Shared client should have no registered tools
        assert len(shared_client._tools) == 0
