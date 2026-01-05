"""
Integration tests for agents in the backtest loop.

Tests that:
1. Agents run during backtest when enabled
2. Agent outputs are stored in decision trace
3. Agent outputs are serialized correctly to artifacts
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import Settings, AgentsConfig
from src.backtest.engine_v2 import BacktestEngineV2
from src.data import DataPreprocessor, FeatureEngine


@pytest.fixture
def settings_with_agents(tmp_path: Path) -> Settings:
    """Create settings with agents enabled."""
    settings = Settings()
    
    # Enable agents
    settings.evaluation.agents = AgentsConfig(
        enabled=True,
        enabled_agents=["regime", "constraint_advisor", "model_weighting"],
        fail_on_error=False,
    )
    
    # Enable decision trace
    settings.evaluation.enable_decision_trace = True
    settings.evaluation.enable_benchmarks = False  # Disable for speed
    
    # Use minimal config for testing
    settings.universe.tickers = ["SPY", "AGG"]
    settings.models.enabled_models = ["gbm"]
    
    # Set data paths
    settings.data.raw_dir = tmp_path / "raw"
    settings.data.processed_dir = tmp_path / "processed"
    settings.logging.artifacts_dir = tmp_path / "artifacts"
    
    return settings


@pytest.fixture
def settings_without_agents(tmp_path: Path) -> Settings:
    """Create settings with agents disabled."""
    settings = Settings()
    
    # Disable agents
    settings.evaluation.agents = AgentsConfig(enabled=False)
    
    # Enable decision trace
    settings.evaluation.enable_decision_trace = True
    settings.evaluation.enable_benchmarks = False
    
    # Use minimal config
    settings.universe.tickers = ["SPY", "AGG"]
    settings.models.enabled_models = ["gbm"]
    
    # Set data paths
    settings.data.raw_dir = tmp_path / "raw"
    settings.data.processed_dir = tmp_path / "processed"
    settings.logging.artifacts_dir = tmp_path / "artifacts"
    
    return settings


@pytest.fixture
def sample_data(tmp_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create sample data for testing."""
    np.random.seed(42)
    
    # Create 2 years of weekly data
    dates = pd.date_range("2020-01-03", periods=104, freq="W-FRI")
    tickers = ["SPY", "AGG"]
    
    # Generate random returns
    returns = pd.DataFrame(
        np.random.randn(104, 2) * 0.02,
        index=dates,
        columns=tickers,
    )
    # Add positive drift to SPY
    returns["SPY"] += 0.002
    
    # Create prices from returns
    initial_prices = pd.Series([400.0, 100.0], index=tickers)
    prices = (1 + returns).cumprod() * initial_prices
    
    # Save to processed directory
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    prices.to_parquet(processed_dir / "prices.parquet")
    returns.to_parquet(processed_dir / "returns.parquet")
    
    return prices, returns


class TestAgentsBacktestIntegration:
    """Integration tests for agents in backtest."""
    
    @pytest.mark.slow
    def test_backtest_with_agents_enabled(
        self,
        settings_with_agents: Settings,
        sample_data: tuple[pd.DataFrame, pd.DataFrame],
    ) -> None:
        """Test that backtest runs with agents enabled."""
        prices, returns = sample_data
        
        # Create components
        preprocessor = DataPreprocessor(settings_with_agents)
        feature_engine = FeatureEngine(settings_with_agents)
        
        # Create engine
        engine = BacktestEngineV2(
            settings=settings_with_agents,
            preprocessor=preprocessor,
            feature_engine=feature_engine,
        )
        
        # Verify agent orchestrator is initialized
        assert engine.agent_orchestrator is not None
        
        # Run backtest (limit rebalances for speed)
        result = engine.run(max_rebalances=5)
        
        # Should have decision trace records
        assert len(result.decision_trace_records) > 0
        
        # At least some records should have agent outputs
        records_with_agents = [
            r for r in result.decision_trace_records
            if r.agent_outputs is not None
        ]
        assert len(records_with_agents) > 0
        
        # Verify agent output structure
        first_with_agents = records_with_agents[0]
        agent_outputs = first_with_agents.agent_outputs
        
        assert "regime_label" in agent_outputs
        assert "summary" in agent_outputs
        assert "constraint_overrides" in agent_outputs
    
    @pytest.mark.slow
    def test_backtest_without_agents(
        self,
        settings_without_agents: Settings,
        sample_data: tuple[pd.DataFrame, pd.DataFrame],
    ) -> None:
        """Test that backtest works with agents disabled."""
        prices, returns = sample_data
        
        # Create components
        preprocessor = DataPreprocessor(settings_without_agents)
        feature_engine = FeatureEngine(settings_without_agents)
        
        # Create engine
        engine = BacktestEngineV2(
            settings=settings_without_agents,
            preprocessor=preprocessor,
            feature_engine=feature_engine,
        )
        
        # Verify agent orchestrator is NOT initialized
        assert engine.agent_orchestrator is None
        
        # Run backtest
        result = engine.run(max_rebalances=5)
        
        # Should have decision trace records
        assert len(result.decision_trace_records) > 0
        
        # Records should NOT have agent outputs
        for record in result.decision_trace_records:
            assert record.agent_outputs is None
    
    def test_agent_outputs_serialization(
        self,
        settings_with_agents: Settings,
        sample_data: tuple[pd.DataFrame, pd.DataFrame],
    ) -> None:
        """Test that agent outputs serialize correctly to flat dict."""
        prices, returns = sample_data
        
        # Create components
        preprocessor = DataPreprocessor(settings_with_agents)
        feature_engine = FeatureEngine(settings_with_agents)
        
        # Create engine
        engine = BacktestEngineV2(
            settings=settings_with_agents,
            preprocessor=preprocessor,
            feature_engine=feature_engine,
        )
        
        # Run short backtest
        result = engine.run(max_rebalances=3)
        
        # Get a record with agent outputs
        records_with_agents = [
            r for r in result.decision_trace_records
            if r.agent_outputs is not None
        ]
        
        if len(records_with_agents) > 0:
            record = records_with_agents[0]
            
            # Should serialize to flat dict
            flat = record.to_flat_dict()
            
            # Should have agent-related keys
            assert "agent_regime" in flat
            assert "agent_summary" in flat
            
            # Values should be strings or primitives (not objects)
            assert isinstance(flat["agent_regime"], str)


class TestAgentsConfig:
    """Tests for agents configuration."""
    
    def test_default_agents_config(self) -> None:
        """Test default agents configuration."""
        config = AgentsConfig()
        
        # Should be disabled by default
        assert config.enabled is False
        
        # Should have default agents list
        assert len(config.enabled_agents) == 3
        assert "RegimeAgent" in config.enabled_agents
    
    def test_agents_config_in_settings(self) -> None:
        """Test agents config is accessible from settings."""
        settings = Settings()
        
        assert hasattr(settings.evaluation, "agents")
        assert isinstance(settings.evaluation.agents, AgentsConfig)
    
    def test_agents_config_serialization(self) -> None:
        """Test agents config serializes correctly."""
        config = AgentsConfig(
            enabled=True,
            enabled_agents=["regime", "constraint_advisor"],
            fail_on_error=True,
            timeout_ms=10000,
        )
        
        d = config.model_dump()
        
        assert d["enabled"] is True
        assert d["fail_on_error"] is True
        assert d["timeout_ms"] == 10000
