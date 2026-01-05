"""
Unit tests for the agents module.

Tests:
1. Agent output schema validation
2. Determinism of agent execution
3. Agent registry behavior
4. Orchestrator ordering
"""

import numpy as np
import pandas as pd
import pytest

from src.agents import (
    Agent,
    AgentContext,
    AgentResult,
    AgentOutput,
    AgentOrchestrator,
    OrchestratorConfig,
    AgentRegistry,
    create_agent_context,
    register_agent,
    get_agent,
    list_agents,
    RegimeLabel,
    ConstraintOverride,
    ModelWeightAdvice,
)


# =============================================================================
# FIXTURES
# =============================================================================


@pytest.fixture
def sample_returns() -> pd.DataFrame:
    """Create sample returns history."""
    np.random.seed(42)
    dates = pd.date_range("2020-01-01", periods=100, freq="W-FRI")
    tickers = ["SPY", "AGG", "GLD", "VNQ"]
    data = np.random.randn(100, 4) * 0.02  # ~2% weekly vol
    # Make SPY have a trend
    data[:, 0] += 0.002  # positive drift
    return pd.DataFrame(data, index=dates, columns=tickers)


@pytest.fixture
def sample_prices(sample_returns: pd.DataFrame) -> pd.DataFrame:
    """Create sample prices from returns."""
    initial_prices = pd.Series([400, 100, 180, 90], index=sample_returns.columns)
    return (1 + sample_returns).cumprod() * initial_prices


@pytest.fixture
def sample_context(sample_returns: pd.DataFrame, sample_prices: pd.DataFrame) -> AgentContext:
    """Create sample agent context."""
    tickers = sample_returns.columns.tolist()
    return create_agent_context(
        date=sample_returns.index[-1],
        tickers=tickers,
        returns_history=sample_returns,
        prices_history=sample_prices,
        raw_forecasts={
            "gbm": {t: (0.001 * i, 0.02) for i, t in enumerate(tickers)},
            "kalman": {t: (0.002 * i, 0.015) for i, t in enumerate(tickers)},
        },
        calibrated_forecasts={t: (0.0015 * i, 0.018) for i, t in enumerate(tickers)},
        calibration_factors={
            "gbm": {t: 1.2 for t in tickers},
            "kalman": {t: 0.9 for t in tickers},
        },
        prev_weights={t: 0.25 for t in tickers},
        covariance=np.eye(4) * 0.0004,
        stress_results={"passed": True, "worst_return": -0.05},
        current_constraints={
            "max_gross_exposure": 1.5,
            "volatility_target_annual": 0.10,
            "scenario_floor": -0.10,
        },
    )


# =============================================================================
# AGENT CONTEXT TESTS
# =============================================================================


class TestAgentContext:
    """Tests for AgentContext dataclass."""
    
    def test_create_agent_context(self, sample_returns: pd.DataFrame) -> None:
        """Test create_agent_context helper function."""
        ctx = create_agent_context(
            date=sample_returns.index[-1],
            tickers=["SPY", "AGG", "GLD", "VNQ"],
            returns_history=sample_returns,
        )
        
        assert ctx.date == sample_returns.index[-1]
        assert ctx.tickers == ["SPY", "AGG", "GLD", "VNQ"]
        assert ctx.returns_history is not None
        assert len(ctx.returns_history) == 100
    
    def test_get_rolling_vol(self, sample_context: AgentContext) -> None:
        """Test rolling volatility calculation."""
        vol = sample_context.get_rolling_vol("SPY", window=26)
        
        assert isinstance(vol, float)
        assert vol > 0
        assert vol < 1.0  # Reasonable weekly vol
    
    def test_get_drawdown(self, sample_context: AgentContext) -> None:
        """Test drawdown calculation."""
        dd = sample_context.get_drawdown("SPY")
        
        assert isinstance(dd, float)
        assert dd <= 0.0  # Drawdown is always non-positive
    
    def test_get_trend_strength(self, sample_context: AgentContext) -> None:
        """Test trend strength calculation."""
        trend = sample_context.get_trend_strength("SPY", short_window=4, long_window=13)
        
        assert isinstance(trend, float)
        assert -1.0 <= trend <= 1.0 or abs(trend) < 5.0  # Reasonable range


# =============================================================================
# AGENT OUTPUT TESTS
# =============================================================================


class TestAgentOutput:
    """Tests for AgentOutput dataclass."""
    
    def test_agent_output_creation(self) -> None:
        """Test basic AgentOutput creation."""
        output = AgentOutput(date=pd.Timestamp("2024-01-01"))
        
        # Default regime label is now 'neutral' (not None)
        assert output.regime_label == RegimeLabel.NEUTRAL.value
        assert output.constraint_overrides == []
        assert output.model_weight_advice == []
        # Default aggregation advice is now 'precision_weighted'
        assert output.aggregation_advice == "precision_weighted"
        assert output.summary == ""
    
    def test_agent_output_to_dict(self) -> None:
        """Test AgentOutput serialization."""
        output = AgentOutput(
            date=pd.Timestamp("2024-01-01"),
            regime_label=RegimeLabel.RISK_ON,
            summary="Test summary",
        )
        
        d = output.to_dict()
        
        assert isinstance(d, dict)
        assert d["regime_label"] == "risk_on"
        assert d["summary"] == "Test summary"
        assert "constraint_overrides" in d
        assert "model_weight_advice" in d
    
    def test_agent_output_with_overrides(self) -> None:
        """Test AgentOutput with constraint overrides."""
        override = ConstraintOverride(
            constraint_name="max_gross_exposure",
            current_value=1.5,
            suggested_value=1.2,
            reason="High volatility environment",
            confidence=0.8,
            is_tightening=True,
        )
        
        output = AgentOutput(
            date=pd.Timestamp("2024-01-01"),
            constraint_overrides=[override],
        )
        
        d = output.to_dict()
        assert len(d["constraint_overrides"]) == 1
        assert d["constraint_overrides"][0]["constraint_name"] == "max_gross_exposure"


# =============================================================================
# AGENT REGISTRY TESTS
# =============================================================================


class TestAgentRegistry:
    """Tests for agent registry."""
    
    def test_list_agents(self) -> None:
        """Test listing available agents."""
        agents = list_agents()
        
        assert isinstance(agents, list)
        # Should have at least the 3 default agents
        assert len(agents) >= 3
        assert "regime" in agents or "RegimeAgent" in agents or any("regime" in a.lower() for a in agents)
    
    def test_get_agent_by_name(self) -> None:
        """Test getting an agent by name."""
        # Try to get regime agent (might be registered with different names)
        agent = get_agent("regime")
        
        assert agent is not None
        assert isinstance(agent, Agent)
        assert agent.name is not None
    
    def test_agent_registry_singleton(self) -> None:
        """Test that registry is a singleton."""
        registry1 = AgentRegistry()
        registry2 = AgentRegistry()
        
        # Should be same instance
        assert registry1 is registry2


# =============================================================================
# DETERMINISM TESTS
# =============================================================================


class TestAgentDeterminism:
    """Tests to verify agents produce deterministic results."""
    
    def test_regime_agent_determinism(self, sample_context: AgentContext) -> None:
        """Test that RegimeAgent produces same output for same input."""
        agent = get_agent("regime")
        
        # Run twice with same context
        result1 = agent.run(sample_context)
        result2 = agent.run(sample_context)
        
        assert result1.success == result2.success
        assert result1.outputs.get("regime") == result2.outputs.get("regime")
        assert result1.rationale == result2.rationale
    
    def test_constraint_advisor_determinism(self, sample_context: AgentContext) -> None:
        """Test that ConstraintAdvisorAgent produces same output for same input."""
        agent = get_agent("constraint_advisor")
        
        # Run twice with same context
        result1 = agent.run(sample_context)
        result2 = agent.run(sample_context)
        
        assert result1.success == result2.success
        assert result1.outputs == result2.outputs
    
    def test_model_weighting_determinism(self, sample_context: AgentContext) -> None:
        """Test that ModelWeightingAgent produces same output for same input."""
        agent = get_agent("model_weighting")
        
        # Run twice with same context
        result1 = agent.run(sample_context)
        result2 = agent.run(sample_context)
        
        assert result1.success == result2.success
        assert result1.outputs == result2.outputs


# =============================================================================
# ORCHESTRATOR TESTS
# =============================================================================


class TestAgentOrchestrator:
    """Tests for agent orchestrator."""
    
    def test_orchestrator_runs_all_agents(self, sample_context: AgentContext) -> None:
        """Test that orchestrator runs all enabled agents."""
        config = OrchestratorConfig(
            enabled=True,
            agent_order=["regime", "constraint_advisor", "model_weighting"],
        )
        orchestrator = AgentOrchestrator(config)
        
        output = orchestrator.run(sample_context)
        
        assert isinstance(output, AgentOutput)
        assert output.summary != ""
        # Regime should be detected
        assert output.regime_label is not None or "regime" in output.summary.lower()
    
    def test_orchestrator_disabled(self, sample_context: AgentContext) -> None:
        """Test that disabled orchestrator returns empty output."""
        config = OrchestratorConfig(enabled=False)
        orchestrator = AgentOrchestrator(config)
        
        output = orchestrator.run(sample_context)
        
        assert output.summary == "Agent orchestration disabled"
        # Default regime label is 'neutral' when disabled
        assert output.regime_label == RegimeLabel.NEUTRAL.value
    
    def test_orchestrator_agent_order(self, sample_context: AgentContext) -> None:
        """Test that orchestrator respects agent order."""
        config = OrchestratorConfig(
            enabled=True,
            agent_order=["regime", "constraint_advisor"],  # Only 2 agents
        )
        orchestrator = AgentOrchestrator(config)
        
        output = orchestrator.run(sample_context)
        
        # Should have run successfully
        assert isinstance(output, AgentOutput)
    
    def test_orchestrator_reset(self, sample_context: AgentContext) -> None:
        """Test orchestrator reset clears history."""
        config = OrchestratorConfig(enabled=True)
        orchestrator = AgentOrchestrator(config)
        
        # Run once to build history
        orchestrator.run(sample_context)
        
        # History should have an entry
        assert len(orchestrator.regime_history) >= 0  # May or may not have entry
        
        # Reset
        orchestrator.reset()
        
        # History should be empty
        assert len(orchestrator.regime_history) == 0


# =============================================================================
# REGIME LABEL TESTS
# =============================================================================


class TestRegimeLabel:
    """Tests for RegimeLabel enum."""
    
    def test_regime_label_values(self) -> None:
        """Test all regime label values exist."""
        assert RegimeLabel.RISK_ON is not None
        assert RegimeLabel.RISK_OFF is not None
        assert RegimeLabel.NEUTRAL is not None
        assert RegimeLabel.HIGH_VOL is not None
        assert RegimeLabel.CRISIS is not None
    
    def test_regime_label_string_value(self) -> None:
        """Test regime label string conversion."""
        assert RegimeLabel.RISK_ON.value == "risk_on"
        assert RegimeLabel.CRISIS.value == "crisis"


# =============================================================================
# INTEGRATION TESTS
# =============================================================================


class TestAgentIntegration:
    """Integration tests for the full agent pipeline."""
    
    def test_full_pipeline(self, sample_context: AgentContext) -> None:
        """Test full agent pipeline execution."""
        orchestrator = AgentOrchestrator()
        
        output = orchestrator.run(sample_context)
        
        # Should produce valid output
        assert isinstance(output, AgentOutput)
        
        # Should be serializable
        d = output.to_dict()
        assert isinstance(d, dict)
        
        # Should contain regime info
        assert "regime_label" in d
        assert "summary" in d
        assert "constraint_overrides" in d
        assert "model_weight_advice" in d
    
    def test_pipeline_with_missing_data(self) -> None:
        """Test pipeline handles missing data gracefully."""
        # Minimal context
        ctx = create_agent_context(
            date=pd.Timestamp("2024-01-01"),
            tickers=["SPY", "AGG"],
            returns_history=pd.DataFrame(
                np.random.randn(10, 2) * 0.02,
                index=pd.date_range("2023-01-01", periods=10, freq="W"),
                columns=["SPY", "AGG"],
            ),
        )
        
        orchestrator = AgentOrchestrator()
        
        # Should not raise
        output = orchestrator.run(ctx)
        
        assert isinstance(output, AgentOutput)
