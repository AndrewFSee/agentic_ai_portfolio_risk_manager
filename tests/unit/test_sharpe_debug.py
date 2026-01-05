"""Unit tests for Sharpe debug instrumentation and Wasserstein z_score fix."""

import numpy as np
import pandas as pd
import pytest
from datetime import datetime, timedelta
from pathlib import Path
from dataclasses import dataclass
from typing import Any
import tempfile
import json


class TestSharpeDebugRecord:
    """Tests for SharpeDebugRecord dataclass and CSV writer."""
    
    def test_sharpe_debug_record_creation(self):
        """Test that SharpeDebugRecord can be created with all fields."""
        from src.backtest.sharpe_debug import SharpeDebugRecord
        
        record = SharpeDebugRecord(
            date=pd.Timestamp("2023-01-01"),
            next_date=pd.Timestamp("2023-01-08"),
            weights={"SPY": 0.4, "QQQ": 0.35, "GLD": 0.25},
            mu={"SPY": 0.01, "QQQ": 0.02, "GLD": 0.005},
            sigma={"SPY": 0.02, "QQQ": 0.025, "GLD": 0.015},
            realized_asset_returns={"SPY": 0.015, "QQQ": -0.01, "GLD": 0.002},
            portfolio_return=0.005,
            equal_weight_return=0.002,
            mu_top_asset="QQQ",
            mu_top_asset_return=-0.01,
            top_contributors=[("SPY", 0.006), ("QQQ", -0.0035), ("GLD", 0.0005)],
            binding_constraints=["volatility", "turnover"],
            turnover=0.15,
            ex_ante_vol=0.12,
            solver_status="optimal",
            used_fallback=False,
            turnover_slack_used=0.02,
        )
        
        assert record.date == pd.Timestamp("2023-01-01")
        assert record.portfolio_return == 0.005
        assert record.equal_weight_return == 0.002
        assert record.mu_top_asset == "QQQ"
        assert len(record.top_contributors) == 3
        assert len(record.binding_constraints) == 2
        assert record.turnover_slack_used == 0.02
    
    def test_sharpe_debug_record_to_dict(self):
        """Test that to_dict produces expected JSON-serialized columns."""
        from src.backtest.sharpe_debug import SharpeDebugRecord
        
        record = SharpeDebugRecord(
            date=pd.Timestamp("2023-01-01"),
            next_date=pd.Timestamp("2023-01-08"),
            weights={"SPY": 0.5, "QQQ": 0.5},
            mu={"SPY": 0.01, "QQQ": 0.02},
            sigma={"SPY": 0.02, "QQQ": 0.025},
            realized_asset_returns={"SPY": 0.01, "QQQ": -0.01},
            portfolio_return=0.0,
            equal_weight_return=0.0,
            mu_top_asset="QQQ",
            mu_top_asset_return=-0.01,
            top_contributors=[("SPY", 0.005), ("QQQ", -0.005)],
            binding_constraints=["volatility"],
            turnover=0.1,
            ex_ante_vol=0.15,
            solver_status="optimal",
            used_fallback=False,
            turnover_slack_used=0.0,
        )
        
        d = record.to_dict()
        
        # Check scalar fields
        assert d["date"] == pd.Timestamp("2023-01-01")
        assert d["portfolio_return"] == 0.0
        assert d["solver_status"] == "optimal"
        assert d["used_fallback"] == False
        
        # Check JSON-serialized fields can be parsed back
        weights_parsed = json.loads(d["weights"])
        assert weights_parsed["SPY"] == 0.5
        assert weights_parsed["QQQ"] == 0.5
        
        binding_parsed = json.loads(d["binding_constraints"])
        assert "volatility" in binding_parsed
    
    def test_write_sharpe_debug_csv_creates_file(self):
        """Test that write_sharpe_debug_csv creates a file with expected columns."""
        from src.backtest.sharpe_debug import SharpeDebugRecord, write_sharpe_debug_csv
        
        records = [
            SharpeDebugRecord(
                date=pd.Timestamp("2023-01-01"),
                next_date=pd.Timestamp("2023-01-08"),
                weights={"SPY": 0.5, "QQQ": 0.5},
                mu={"SPY": 0.01, "QQQ": 0.02},
                sigma={"SPY": 0.02, "QQQ": 0.025},
                realized_asset_returns={"SPY": 0.01, "QQQ": -0.01},
                portfolio_return=0.0,
                equal_weight_return=0.0,
                mu_top_asset="QQQ",
                mu_top_asset_return=-0.01,
                top_contributors=[("SPY", 0.005)],
                binding_constraints=["volatility"],
                turnover=0.1,
                ex_ante_vol=0.15,
                solver_status="optimal",
                used_fallback=False,
                turnover_slack_used=0.0,
            ),
            SharpeDebugRecord(
                date=pd.Timestamp("2023-01-08"),
                next_date=pd.Timestamp("2023-01-15"),
                weights={"SPY": 0.6, "QQQ": 0.4},
                mu={"SPY": 0.015, "QQQ": 0.018},
                sigma={"SPY": 0.019, "QQQ": 0.024},
                realized_asset_returns={"SPY": 0.02, "QQQ": 0.01},
                portfolio_return=0.016,
                equal_weight_return=0.015,
                mu_top_asset="QQQ",
                mu_top_asset_return=0.01,
                top_contributors=[("SPY", 0.012)],
                binding_constraints=["turnover"],
                turnover=0.2,
                ex_ante_vol=0.14,
                solver_status="optimal",
                used_fallback=False,
                turnover_slack_used=0.05,
            ),
        ]
        
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "sharpe_debug.csv"
            write_sharpe_debug_csv(records, output_path)
            
            # Verify file exists
            assert output_path.exists()
            
            # Read and verify columns
            df = pd.read_csv(output_path)
            expected_columns = [
                "date", "next_date", "portfolio_return", "equal_weight_return",
                "mu_top_asset", "mu_top_asset_return", "turnover", "ex_ante_vol",
                "solver_status", "used_fallback", "turnover_slack_used",
                "weights", "mu", "sigma", "realized_asset_returns",
                "top_contributors", "binding_constraints"
            ]
            for col in expected_columns:
                assert col in df.columns, f"Missing column: {col}"
            
            # Verify row count
            assert len(df) == 2
    
    def test_compute_sharpe_debug_summary(self):
        """Test summary computation from debug records."""
        from src.backtest.sharpe_debug import SharpeDebugRecord, compute_sharpe_debug_summary
        
        # Create records where portfolio underperforms half the time
        records = [
            SharpeDebugRecord(
                date=pd.Timestamp("2023-01-01"),
                next_date=pd.Timestamp("2023-01-08"),
                weights={"SPY": 0.5, "QQQ": 0.5},
                mu={"SPY": 0.01, "QQQ": 0.02},
                sigma={"SPY": 0.02, "QQQ": 0.025},
                realized_asset_returns={"SPY": 0.01, "QQQ": -0.01},
                portfolio_return=-0.005,  # Underperforms EW
                equal_weight_return=0.0,
                mu_top_asset="QQQ",
                mu_top_asset_return=-0.01,
                top_contributors=[],
                binding_constraints=["volatility"],
                turnover=0.1,
                ex_ante_vol=0.15,
                solver_status="optimal",
                used_fallback=False,
                turnover_slack_used=0.0,
            ),
            SharpeDebugRecord(
                date=pd.Timestamp("2023-01-08"),
                next_date=pd.Timestamp("2023-01-15"),
                weights={"SPY": 0.6, "QQQ": 0.4},
                mu={"SPY": 0.015, "QQQ": 0.018},
                sigma={"SPY": 0.019, "QQQ": 0.024},
                realized_asset_returns={"SPY": 0.02, "QQQ": 0.01},
                portfolio_return=0.02,  # Outperforms EW
                equal_weight_return=0.015,
                mu_top_asset="QQQ",
                mu_top_asset_return=0.01,
                top_contributors=[],
                binding_constraints=["turnover"],
                turnover=0.2,
                ex_ante_vol=0.14,
                solver_status="optimal",
                used_fallback=False,
                turnover_slack_used=0.05,
            ),
        ]
        
        summary = compute_sharpe_debug_summary(records)
        
        assert summary["underperformance_fraction"] == 0.5  # 1/2
        assert summary["n_weeks_underperforming"] == 1
        assert summary["n_weeks_total"] == 2
        assert summary["n_weeks_vol_binding"] == 1
        assert summary["n_weeks_turnover_binding"] == 1


class TestWassersteinZScoreFix:
    """Tests for the Wasserstein z_score logging fix."""
    
    def test_shift_output_without_z_score_attribute(self):
        """Test that a mock ShiftOutput without z_score doesn't raise on access."""
        # Create a mock ShiftOutput that lacks z_score attribute
        @dataclass
        class MockShiftOutput:
            shift_detected: bool
            shift_severity: int
            wasserstein_z_score: float  # The correct attribute name
            
            def to_dict(self) -> dict[str, Any]:
                return {
                    "shift_detected": self.shift_detected,
                    "shift_severity": self.shift_severity,
                    "wasserstein_z_score": self.wasserstein_z_score,
                }
        
        shift_output = MockShiftOutput(
            shift_detected=True,
            shift_severity=2,
            wasserstein_z_score=2.5,
        )
        
        # Simulate the robust access pattern from engine_v2.py
        z_val = getattr(shift_output, "wasserstein_z_score", None)
        if z_val is None:
            z_val = getattr(shift_output, "z_score", None)
        if z_val is None:
            z_val = shift_output.to_dict().get("wasserstein_z_score")
        z_str = f"{z_val:.2f}" if z_val is not None else "N/A"
        
        # Should get the correct value
        assert z_val == 2.5
        assert z_str == "2.50"
    
    def test_shift_output_with_neither_attribute(self):
        """Test fallback to N/A when neither z_score nor wasserstein_z_score exists."""
        @dataclass
        class BrokenShiftOutput:
            shift_detected: bool
            shift_severity: int
            # Missing both z_score and wasserstein_z_score
            
            def to_dict(self) -> dict[str, Any]:
                return {
                    "shift_detected": self.shift_detected,
                    "shift_severity": self.shift_severity,
                    # No z_score in dict either
                }
        
        shift_output = BrokenShiftOutput(
            shift_detected=True,
            shift_severity=1,
        )
        
        # Simulate the robust access pattern
        z_val = getattr(shift_output, "wasserstein_z_score", None)
        if z_val is None:
            z_val = getattr(shift_output, "z_score", None)
        if z_val is None:
            z_val = shift_output.to_dict().get("wasserstein_z_score")
        z_str = f"{z_val:.2f}" if z_val is not None else "N/A"
        
        # Should fallback to N/A
        assert z_val is None
        assert z_str == "N/A"
    
    def test_real_shift_output_has_wasserstein_z_score(self):
        """Test that the real ShiftOutput has the wasserstein_z_score attribute."""
        from src.regime.wasserstein_detector import ShiftOutput
        
        shift_output = ShiftOutput(
            date=pd.Timestamp("2023-01-01"),
            wasserstein_distance=0.5,
            wasserstein_z_score=2.0,
            shift_detected=True,
            shift_severity=2,
            vol_ratio=1.2,
            mean_shift=0.001,
            skew_shift=0.1,
            risk_adjustment=0.8,
        )
        
        # Verify the correct attribute exists
        assert hasattr(shift_output, "wasserstein_z_score")
        assert shift_output.wasserstein_z_score == 2.0
        
        # Verify z_score doesn't exist (the bug was referencing z_score)
        assert not hasattr(shift_output, "z_score")


class TestSharpeDebugIntegration:
    """Integration tests for Sharpe debug with minimal mocking."""
    
    def test_sharpe_debug_record_with_none_values(self):
        """Test SharpeDebugRecord handles None values correctly."""
        from src.backtest.sharpe_debug import SharpeDebugRecord
        
        record = SharpeDebugRecord(
            date=pd.Timestamp("2023-01-01"),
            next_date=None,  # Last period
            weights={"SPY": 1.0},
            mu={"SPY": 0.01},
            sigma={"SPY": 0.02},
            realized_asset_returns=None,  # No next period
            portfolio_return=None,
            equal_weight_return=None,
            mu_top_asset=None,
            mu_top_asset_return=None,
            top_contributors=[],
            binding_constraints=[],
            turnover=0.0,
            ex_ante_vol=0.15,
            solver_status="optimal",
            used_fallback=False,
            turnover_slack_used=0.0,
        )
        
        # Should not raise
        d = record.to_dict()
        assert d["next_date"] is None
        assert d["portfolio_return"] is None
        assert d["realized_asset_returns"] is None


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
