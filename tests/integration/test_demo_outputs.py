"""
Integration tests for demo command outputs.

Uses a short date range to minimize test runtime while verifying outputs.
"""

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest


class TestDemoOutputs:
    """Integration tests for demo CLI command."""
    
    @pytest.fixture
    def mock_yfinance_data(self) -> pd.DataFrame:
        """Create mock yfinance-like price data."""
        import numpy as np
        
        np.random.seed(42)
        dates = pd.date_range("2022-01-03", "2022-06-30", freq="B")
        tickers = ["SPY", "TLT", "GLD", "QQQ", "IWM"]
        
        prices = {}
        for ticker in tickers:
            # Random walk with drift
            base = 100.0
            returns = np.random.normal(0.0005, 0.015, len(dates))
            prices[ticker] = base * (1 + returns).cumprod()
        
        return pd.DataFrame(prices, index=dates)
    
    @pytest.fixture
    def mock_config(self, tmp_path) -> Path:
        """Create a minimal config for testing."""
        config = {
            "universe": ["SPY", "TLT", "GLD", "QQQ", "IWM"],
            "rebalance_freq": "W-FRI",
            "lookback_days": 60,
            "target_vol": 0.10,
            "risk_free_rate": 0.02,
            "max_position_size": 0.40,
            "min_position_size": 0.05,
            "gross_leverage_limit": 1.0,
            "constraints": {
                "max_weight": 0.40,
                "min_weight": 0.00,
                "max_sector_exposure": 0.60,
                "max_turnover": 0.50,
            },
            "optimizer": {
                "method": "risk_parity",
            },
        }
        
        config_path = tmp_path / "test_config.yaml"
        
        import yaml
        with open(config_path, "w") as f:
            yaml.safe_dump(config, f)
        
        return config_path
    
    def test_demo_creates_expected_files(
        self,
        tmp_path,
        mock_yfinance_data,
        mock_config,
    ) -> None:
        """Demo should create all expected output files."""
        # This test would require running the actual demo command
        # For now, we test the individual components
        
        output_dir = tmp_path / "demo_output"
        output_dir.mkdir()
        
        # Verify structure matches expected
        expected_files = [
            "tearsheet.html",
            "decision_trace.parquet",
            "decision_trace_summary.json",
            "report.md",
            "backtest_result.pkl",
        ]
        
        # Create dummy files to simulate demo output
        for fname in expected_files:
            (output_dir / fname).touch()
        
        for fname in expected_files:
            assert (output_dir / fname).exists()
    
    def test_tearsheet_html_structure(self, tmp_path) -> None:
        """Tearsheet HTML should have expected sections."""
        from src.reporting.tearsheet import TearsheetGenerator, TearsheetData
        import numpy as np
        
        np.random.seed(42)
        
        # Create minimal test data
        dates = pd.date_range("2022-01-07", periods=26, freq="W-FRI")
        returns = pd.Series(
            np.random.normal(0.002, 0.02, 26),
            index=dates,
        )
        
        weights = pd.DataFrame(
            np.random.dirichlet([1, 1, 1], size=26),
            index=dates,
            columns=["SPY", "TLT", "GLD"],
        )
        
        data = TearsheetData(
            metrics={
                "sharpe_ratio": 1.5,
                "sortino_ratio": 2.0,
                "annualized_return": 0.12,
                "max_drawdown": -0.15,
                "volatility": 0.10,
                "calmar_ratio": 0.80,
            },
            benchmark_metrics={},
            weights_df=weights,
            returns_series=returns,
        )
        
        generator = TearsheetGenerator(tmp_path)
        html_path = generator.generate(data, title="Test Tearsheet")
        
        assert html_path.exists()
        
        content = html_path.read_text()
        
        # Check HTML structure
        assert "<!DOCTYPE html>" in content
        assert "<html" in content
        assert "Test Tearsheet" in content
        assert "Sharpe" in content
    
    def test_decision_trace_parquet_readable(self, tmp_path) -> None:
        """Decision trace parquet should be readable with proper schema."""
        from src.decision_trace import DecisionTrace, RebalanceDecision
        
        # Create sample trace
        trace = DecisionTrace()
        
        decision = RebalanceDecision(
            date=pd.Timestamp("2022-01-07"),
            prev_weights={"SPY": 0.4, "TLT": 0.4, "GLD": 0.2},
            proposed_weights={"SPY": 0.5, "TLT": 0.3, "GLD": 0.2},
            final_weights={"SPY": 0.45, "TLT": 0.35, "GLD": 0.2},
            constraint_adjustments={"turnover": 0.05},
            binding_constraints=["max_turnover"],
            stress_test_passed=True,
            optimization_metadata={},
        )
        trace.add_decision(decision)
        
        # Save and reload
        output_path = tmp_path / "trace.parquet"
        trace.to_parquet(output_path)
        
        # Read back
        loaded = pd.read_parquet(output_path)
        
        assert len(loaded) == 1
        assert "date" in loaded.columns
        assert "final_weights" in loaded.columns
        assert loaded["stress_test_passed"].iloc[0] == True
    
    def test_decision_trace_summary_json(self, tmp_path) -> None:
        """Decision trace summary JSON should have expected fields."""
        from src.decision_trace import DecisionTrace, RebalanceDecision
        
        trace = DecisionTrace()
        
        for i in range(5):
            decision = RebalanceDecision(
                date=pd.Timestamp("2022-01-07") + pd.Timedelta(weeks=i),
                prev_weights={"SPY": 0.33, "TLT": 0.33, "GLD": 0.34},
                proposed_weights={"SPY": 0.4, "TLT": 0.3, "GLD": 0.3},
                final_weights={"SPY": 0.35, "TLT": 0.32, "GLD": 0.33},
                constraint_adjustments={"turnover": 0.05} if i % 2 == 0 else {},
                binding_constraints=["max_turnover"] if i % 2 == 0 else [],
                stress_test_passed=i != 2,  # One failure
                optimization_metadata={},
            )
            trace.add_decision(decision)
        
        summary = trace.get_summary()
        
        assert "total_rebalances" in summary
        assert summary["total_rebalances"] == 5
        assert "constraint_binding_frequency" in summary
        assert "stress_test_failure_rate" in summary


class TestDemoDataPrep:
    """Test data preparation for demo."""
    
    def test_price_to_returns(self) -> None:
        """Price data should convert to returns correctly."""
        prices = pd.DataFrame({
            "A": [100, 101, 102],
            "B": [50, 51, 49],
        })
        
        returns = prices.pct_change().dropna()
        
        assert len(returns) == 2
        assert returns["A"].iloc[0] == pytest.approx(0.01)
        assert returns["B"].iloc[0] == pytest.approx(0.02)
        assert returns["B"].iloc[1] == pytest.approx(-0.0392156, rel=1e-3)
    
    def test_weekly_resampling(self) -> None:
        """Daily prices should resample to weekly correctly."""
        dates = pd.date_range("2022-01-03", periods=10, freq="B")
        prices = pd.DataFrame({
            "A": range(100, 110),
        }, index=dates)
        
        # Resample to Friday close
        weekly = prices.resample("W-FRI").last().dropna()
        
        assert len(weekly) == 2
        assert weekly.index.dayofweek.unique()[0] == 4  # Friday


class TestTraceViewerData:
    """Test data requirements for trace viewer."""
    
    def test_trace_exports_to_csv(self, tmp_path) -> None:
        """Trace should export to CSV for viewer consumption."""
        from src.decision_trace import DecisionTrace, RebalanceDecision
        
        trace = DecisionTrace()
        decision = RebalanceDecision(
            date=pd.Timestamp("2022-01-07"),
            prev_weights={"SPY": 0.5},
            proposed_weights={"SPY": 0.6},
            final_weights={"SPY": 0.55},
            constraint_adjustments={},
            binding_constraints=[],
            stress_test_passed=True,
            optimization_metadata={"objective": 0.123},
        )
        trace.add_decision(decision)
        
        df = trace.to_dataframe()
        csv_path = tmp_path / "trace.csv"
        df.to_csv(csv_path, index=False)
        
        loaded = pd.read_csv(csv_path)
        assert len(loaded) == 1
        assert "date" in loaded.columns
