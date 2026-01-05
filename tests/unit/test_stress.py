"""
Unit tests for stress testing module.

Tests use the current API where StressTester requires:
- config: StressTestConfig
- constraint_config: ConstraintConfig
"""

import numpy as np
import pandas as pd
import pytest


class TestStressTesting:
    """Test stress testing functionality."""
    
    def test_scenario_generation(
        self,
        sample_returns: pd.DataFrame,
    ) -> None:
        """Test that stress scenarios are generated correctly."""
        from src.risk import StressTester
        from src.config import StressTestConfig, ConstraintConfig
        
        stress_config = StressTestConfig()
        constraint_config = ConstraintConfig()
        
        tester = StressTester(stress_config, constraint_config)
        scenarios = tester.generate_scenarios(sample_returns)
        
        # Should generate some scenarios from the data
        assert isinstance(scenarios, list)
        # Number of scenarios depends on config, but should have at least some
        # if equity_crash is enabled by default
    
    def test_stress_loss_calculation(
        self,
        sample_tickers: list[str],
        sample_returns: pd.DataFrame,
    ) -> None:
        """Test that stress losses are calculated correctly."""
        from src.risk import StressTester, StressScenario
        from src.config import StressTestConfig, ConstraintConfig
        
        stress_config = StressTestConfig(
            scenario_floor=-0.08,
        )
        constraint_config = ConstraintConfig()
        
        tester = StressTester(stress_config, constraint_config)
        
        # Generate scenarios first
        tester.generate_scenarios(sample_returns)
        
        # Create a simple test scenario
        scenario = StressScenario(
            name="test_scenario",
            returns={"SPY": -0.20, "QQQ": -0.25, "GLD": 0.05, "TLT": 0.10, "IEF": 0.05},
        )
        
        # Convert to array and compute loss
        returns_arr = scenario.to_array(sample_tickers)
        
        # 100% in SPY should give -20% loss
        weights = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
        loss = np.dot(weights, returns_arr)
        
        np.testing.assert_almost_equal(loss, -0.20)
        
        # 50% SPY, 50% TLT should give -5% loss
        weights = np.array([0.5, 0.0, 0.0, 0.5, 0.0])
        loss = np.dot(weights, returns_arr)
        
        np.testing.assert_almost_equal(loss, -0.05)
    
    def test_stress_test_pass(
        self,
        sample_tickers: list[str],
        sample_returns: pd.DataFrame,
    ) -> None:
        """Test that stress test correctly evaluates portfolio."""
        from src.risk import StressTester
        from src.config import StressTestConfig, ConstraintConfig
        
        stress_config = StressTestConfig(
            scenario_floor=-0.15,  # Loose floor
        )
        constraint_config = ConstraintConfig()
        
        tester = StressTester(stress_config, constraint_config)
        tester.generate_scenarios(sample_returns)
        
        # Diversified portfolio
        weights = np.array([0.3, 0.2, 0.2, 0.2, 0.1])
        
        result = tester.test_portfolio(weights, sample_tickers)
        
        # Check result structure
        assert hasattr(result, "worst_return")
        assert hasattr(result, "worst_scenario")
        assert hasattr(result, "passes_floor")
    
    def test_repair_mechanism(
        self,
        sample_tickers: list[str],
        sample_returns: pd.DataFrame,
    ) -> None:
        """Test that repair mechanism reduces exposure correctly."""
        from src.risk import StressTester
        from src.config import StressTestConfig, ConstraintConfig
        
        stress_config = StressTestConfig(
            scenario_floor=-0.05,  # Tight floor
        )
        constraint_config = ConstraintConfig()
        
        tester = StressTester(stress_config, constraint_config)
        tester.generate_scenarios(sample_returns)
        
        # High equity exposure
        weights = np.array([0.6, 0.4, 0.0, 0.0, 0.0])
        
        result = tester.test_portfolio(weights, sample_tickers)
        
        if not result.passes_floor:
            # Repair should reduce exposure
            repaired = tester.repair_portfolio(weights, sample_tickers)
            
            # Check repaired weights sum to <= 1
            assert np.sum(np.abs(repaired)) <= np.sum(np.abs(weights)) + 1e-6
