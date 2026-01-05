"""Unit tests for BacktestResultV2 summary output."""

import numpy as np
import pandas as pd
import pytest
from datetime import datetime, timedelta

from src.backtest.engine_v2 import BacktestResultV2, RebalanceRecord


class TestBacktestResultV2Summary:
    """Test BacktestResultV2.summary() output."""
    
    @pytest.fixture
    def sample_result(self) -> BacktestResultV2:
        """Create a sample BacktestResultV2 for testing."""
        # Create minimal data
        dates = [datetime(2023, 1, 1) + timedelta(weeks=i) for i in range(4)]
        tickers = ["SPY", "QQQ", "GLD"]
        
        # Weights history
        weights_data = {
            "SPY": [0.4, 0.35, 0.38, 0.42],
            "QQQ": [0.35, 0.40, 0.37, 0.33],
            "GLD": [0.25, 0.25, 0.25, 0.25],
        }
        weights_df = pd.DataFrame(weights_data, index=pd.DatetimeIndex(dates))
        
        # Returns history
        returns_data = {"portfolio": [0.01, -0.02, 0.015, 0.005]}
        returns_df = pd.DataFrame(returns_data, index=pd.DatetimeIndex(dates))
        
        # Metrics
        metrics = {
            "sharpe_ratio": 1.25,
            "sortino_ratio": 1.50,
            "annualized_return": 0.12,
            "max_drawdown": -0.08,
        }
        
        # Rebalance records
        records = []
        for i, date in enumerate(dates):
            record = RebalanceRecord(
                date=pd.Timestamp(date),
                weights={t: weights_data[t][i] for t in tickers},
                expected_return=0.01,
                expected_vol=0.15,
                realized_return=returns_data["portfolio"][i] if i < len(returns_data["portfolio"]) else None,
            )
            records.append(record)
        
        return BacktestResultV2(
            weights_history=weights_df,
            returns_history=returns_df,
            metrics=metrics,
            rebalance_records=records,
            decision_trace_records=[],
            benchmark_results={},
            calibration_summary={},
            aggregator_weight_summary={},
            total_constraint_violations=2,
            max_violation_magnitude=0.005,
            infeasible_count=1,
            non_optimal_count=2,
            repair_count=3,
            fallback_count=1,
            stress_repair_count=2,
            turnover_slack_total=0.0123,
            config_snapshot={},
        )
    
    def test_summary_contains_solver_feasibility_section(self, sample_result: BacktestResultV2):
        """Test that summary contains Solver / Feasibility section."""
        summary = sample_result.summary()
        
        assert "Solver / Feasibility:" in summary
    
    def test_summary_contains_infeasible_count(self, sample_result: BacktestResultV2):
        """Test that summary contains infeasible count with percentage."""
        summary = sample_result.summary()
        
        # Should contain "Infeasible solves: 1"
        assert "Infeasible solves:" in summary
        assert "25.0%" in summary  # 1/4 = 25%
    
    def test_summary_contains_non_optimal_count(self, sample_result: BacktestResultV2):
        """Test that summary contains non-optimal count."""
        summary = sample_result.summary()
        
        assert "Non-optimal solves:" in summary
        assert "50.0%" in summary  # 2/4 = 50%
    
    def test_summary_contains_repair_count(self, sample_result: BacktestResultV2):
        """Test that summary contains repair count."""
        summary = sample_result.summary()
        
        assert "Optimizer repairs:" in summary
        assert "75.0%" in summary  # 3/4 = 75%
    
    def test_summary_contains_fallback_count(self, sample_result: BacktestResultV2):
        """Test that summary contains fallback count."""
        summary = sample_result.summary()
        
        assert "Fallbacks used:" in summary
    
    def test_summary_contains_stress_repair_count(self, sample_result: BacktestResultV2):
        """Test that summary contains stress repair count."""
        summary = sample_result.summary()
        
        assert "Stress test repairs:" in summary
    
    def test_summary_contains_turnover_slack(self, sample_result: BacktestResultV2):
        """Test that summary contains turnover slack total."""
        summary = sample_result.summary()
        
        assert "Total turnover slack:" in summary
        assert "0.0123" in summary
    
    def test_summary_contains_all_expected_sections(self, sample_result: BacktestResultV2):
        """Test that summary contains all expected sections."""
        summary = sample_result.summary()
        
        # Check main sections
        assert "BACKTEST V2 SUMMARY" in summary
        assert "Performance Metrics:" in summary
        assert "sharpe_ratio:" in summary
        assert "Constraint Violations:" in summary
        assert "Solver / Feasibility:" in summary
    
    def test_summary_percentages_are_fractions(self, sample_result: BacktestResultV2):
        """Test that percentages are shown as fractions of rebalances."""
        summary = sample_result.summary()
        
        # With 4 rebalances:
        # - 1 infeasible = 25%
        # - 2 non_optimal = 50%
        # - 3 repairs = 75%
        # - 1 fallback = 25%
        # - 2 stress_repairs = 50%
        
        lines = summary.split("\n")
        solver_section = False
        for line in lines:
            if "Solver / Feasibility:" in line:
                solver_section = True
            if solver_section:
                if "Infeasible solves:" in line:
                    assert "1 (25.0%)" in line
                if "Non-optimal solves:" in line:
                    assert "2 (50.0%)" in line
                if "Optimizer repairs:" in line:
                    assert "3 (75.0%)" in line
                if "Fallbacks used:" in line:
                    assert "1 (25.0%)" in line
                if "Stress test repairs:" in line:
                    assert "2 (50.0%)" in line


class TestBacktestResultV2SummaryZeroRebalances:
    """Test summary with zero rebalances (edge case)."""
    
    @pytest.fixture
    def empty_result(self) -> BacktestResultV2:
        """Create an empty BacktestResultV2."""
        return BacktestResultV2(
            weights_history=pd.DataFrame(),
            returns_history=pd.DataFrame(),
            metrics={},
            rebalance_records=[],
            decision_trace_records=[],
            benchmark_results={},
            calibration_summary={},
            aggregator_weight_summary={},
            total_constraint_violations=0,
            max_violation_magnitude=0.0,
            infeasible_count=0,
            non_optimal_count=0,
            repair_count=0,
            fallback_count=0,
            stress_repair_count=0,
            turnover_slack_total=0.0,
            config_snapshot={},
        )
    
    def test_summary_with_zero_rebalances_no_division_error(self, empty_result: BacktestResultV2):
        """Test that summary doesn't crash with zero rebalances."""
        # Should not raise ZeroDivisionError
        summary = empty_result.summary()
        
        # Should still contain section headers
        assert "Solver / Feasibility:" in summary
        # No percentages when zero rebalances
        assert "Infeasible solves: 0" in summary


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
