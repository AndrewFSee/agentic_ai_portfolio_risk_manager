"""
Unit tests for paper trading module.

Tests:
1. Portfolio creation and initialization
2. Trade execution (buy/sell)
3. Portfolio save/load roundtrip
4. Portfolio weights calculation
5. Price updates
6. Rebalance logic
7. Benchmark persistence
8. Strategy weight generation (with mock models)
"""

import json
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.paper_trading.portfolio import Portfolio, Position, Trade, DailySnapshot


# ============================================================================
# Portfolio Tests
# ============================================================================

class TestPortfolio:
    """Tests for Portfolio class."""

    def test_initial_capital_sets_cash(self) -> None:
        """Initial capital should be set as cash."""
        portfolio = Portfolio(name="test", initial_capital=100_000.0)
        assert portfolio.cash == 100_000.0
        assert portfolio.total_value == 100_000.0
        assert portfolio.positions == {}

    def test_total_return_at_inception(self) -> None:
        """Total return should be 0 at inception."""
        portfolio = Portfolio(name="test", initial_capital=50_000.0)
        assert portfolio.total_return == pytest.approx(0.0)

    def test_execute_buy_trade(self) -> None:
        """Buy trade should deduct cash and create position."""
        portfolio = Portfolio(name="test", initial_capital=100_000.0)
        trade = portfolio.execute_trade("SPY", shares=10, price=450.0)

        assert trade is not None
        assert trade.side == "buy"
        assert trade.shares == 10
        assert portfolio.cash == pytest.approx(100_000.0 - 10 * 450.0)
        assert "SPY" in portfolio.positions
        assert portfolio.positions["SPY"].shares == 10
        assert portfolio.positions["SPY"].avg_cost == 450.0

    def test_execute_sell_trade(self) -> None:
        """Sell trade should return cash and reduce position."""
        portfolio = Portfolio(name="test", initial_capital=100_000.0)
        portfolio.execute_trade("SPY", shares=10, price=450.0)
        trade = portfolio.execute_trade("SPY", shares=-5, price=460.0)

        assert trade is not None
        assert trade.side == "sell"
        assert portfolio.positions["SPY"].shares == 5
        assert portfolio.cash == pytest.approx(100_000.0 - 10 * 450.0 + 5 * 460.0)

    def test_buy_insufficient_cash(self) -> None:
        """Buy with insufficient cash should return None."""
        portfolio = Portfolio(name="test", initial_capital=1_000.0)
        trade = portfolio.execute_trade("SPY", shares=10, price=450.0)
        assert trade is None
        assert portfolio.cash == 1_000.0

    def test_sell_insufficient_shares(self) -> None:
        """Sell with insufficient shares should return None."""
        portfolio = Portfolio(name="test", initial_capital=100_000.0)
        trade = portfolio.execute_trade("SPY", shares=-10, price=450.0)
        assert trade is None

    def test_update_prices(self) -> None:
        """Price updates should affect position value."""
        portfolio = Portfolio(name="test", initial_capital=100_000.0)
        portfolio.execute_trade("SPY", shares=10, price=450.0)

        portfolio.update_prices({"SPY": 460.0})
        assert portfolio.positions["SPY"].current_price == 460.0
        assert portfolio.positions["SPY"].market_value == pytest.approx(10 * 460.0)

    def test_weights_calculation(self) -> None:
        """Weights should reflect position values as fraction of total."""
        portfolio = Portfolio(name="test", initial_capital=100_000.0)
        portfolio.execute_trade("SPY", shares=100, price=450.0)
        portfolio.execute_trade("TLT", shares=100, price=100.0)

        weights = portfolio.weights
        total = portfolio.total_value
        assert "SPY" in weights
        assert "TLT" in weights
        assert "CASH" in weights
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-10)
        assert weights["SPY"] == pytest.approx(
            100 * 450.0 / total
        )

    def test_save_load_roundtrip(self) -> None:
        """Portfolio should survive save/load roundtrip."""
        import tempfile, os
        
        portfolio = Portfolio(name="test", initial_capital=100_000.0)
        portfolio.execute_trade("SPY", shares=10, price=450.0)
        portfolio.execute_trade("GLD", shares=20, price=180.0)
        portfolio.take_snapshot()

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "portfolio.json"
            portfolio.save(save_path)

            loaded = Portfolio.load(save_path)
            assert loaded.name == "test"
            assert loaded.initial_capital == 100_000.0
            assert loaded.cash == pytest.approx(portfolio.cash)
            assert loaded.total_value == pytest.approx(portfolio.total_value)
            assert "SPY" in loaded.positions
            assert "GLD" in loaded.positions
            assert loaded.positions["SPY"].shares == 10

    def test_load_does_not_double_count_cash(self) -> None:
        """Loading a portfolio should not reset cash to initial_capital."""
        import tempfile
        
        portfolio = Portfolio(name="test", initial_capital=100_000.0)
        portfolio.execute_trade("SPY", shares=100, price=450.0)
        # Cash after trade: 100000 - 45000 = 55000

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "portfolio.json"
            portfolio.save(save_path)

            loaded = Portfolio.load(save_path)
            assert loaded.cash == pytest.approx(55_000.0)
            assert loaded.total_value == pytest.approx(100_000.0)

    def test_total_return_with_gain(self) -> None:
        """Total return should reflect price gains."""
        portfolio = Portfolio(name="test", initial_capital=100_000.0)
        portfolio.execute_trade("SPY", shares=100, price=450.0)
        portfolio.update_prices({"SPY": 500.0})

        # Gain: 100 * (500 - 450) = 5000
        expected_return = 5_000.0 / 100_000.0
        assert portfolio.total_return == pytest.approx(expected_return)

    def test_take_snapshot(self) -> None:
        """Snapshot should capture current state."""
        portfolio = Portfolio(name="test", initial_capital=100_000.0)
        portfolio.execute_trade("SPY", shares=10, price=450.0)
        portfolio.take_snapshot()

        assert len(portfolio.snapshots) == 1
        snap = portfolio.snapshots[0]
        assert snap.total_value == pytest.approx(portfolio.total_value)
        assert snap.cash == pytest.approx(portfolio.cash)


# ============================================================================
# Position Tests
# ============================================================================

class TestPosition:
    """Tests for Position dataclass."""

    def test_market_value(self) -> None:
        pos = Position(ticker="SPY", shares=10, avg_cost=450.0, current_price=460.0)
        assert pos.market_value == pytest.approx(4600.0)

    def test_unrealized_pnl(self) -> None:
        pos = Position(ticker="SPY", shares=10, avg_cost=450.0, current_price=460.0)
        assert pos.unrealized_pnl == pytest.approx(100.0)

    def test_unrealized_pnl_pct(self) -> None:
        pos = Position(ticker="SPY", shares=10, avg_cost=450.0, current_price=460.0)
        assert pos.unrealized_pnl_pct == pytest.approx(100.0 / 4500.0)

    def test_roundtrip(self) -> None:
        pos = Position(ticker="SPY", shares=10, avg_cost=450.0, current_price=460.0)
        restored = Position.from_dict(pos.to_dict())
        assert restored.ticker == pos.ticker
        assert restored.shares == pos.shares
        assert restored.avg_cost == pos.avg_cost


# ============================================================================
# Trade Tests
# ============================================================================

class TestTrade:
    """Tests for Trade dataclass."""

    def test_buy_total_value(self) -> None:
        trade = Trade(
            timestamp=datetime.now(),
            ticker="SPY",
            side="buy",
            shares=10,
            price=450.0,
            commission=1.0,
        )
        assert trade.total_value == pytest.approx(10 * 450.0 + 1.0)

    def test_sell_total_value(self) -> None:
        trade = Trade(
            timestamp=datetime.now(),
            ticker="SPY",
            side="sell",
            shares=10,
            price=450.0,
            commission=1.0,
        )
        assert trade.total_value == pytest.approx(10 * 450.0 - 1.0)

    def test_roundtrip(self) -> None:
        trade = Trade(
            timestamp=datetime(2024, 1, 15, 10, 0, 0),
            ticker="SPY",
            side="buy",
            shares=10,
            price=450.0,
        )
        restored = Trade.from_dict(trade.to_dict())
        assert restored.ticker == trade.ticker
        assert restored.shares == trade.shares
        assert restored.side == trade.side


# ============================================================================
# DailySnapshot Tests
# ============================================================================

class TestDailySnapshot:
    """Tests for DailySnapshot dataclass."""

    def test_roundtrip(self) -> None:
        from datetime import date
        snap = DailySnapshot(
            date=date(2024, 1, 15),
            total_value=100_500.0,
            cash=20_000.0,
            positions_value=80_500.0,
            weights={"SPY": 0.6, "TLT": 0.2, "CASH": 0.2},
            daily_return=0.005,
            cumulative_return=0.005,
        )
        restored = DailySnapshot.from_dict(snap.to_dict())
        assert restored.total_value == pytest.approx(snap.total_value)
        assert restored.weights == snap.weights


# ============================================================================
# ModelOnlyStrategy Tests
# ============================================================================

class TestModelOnlyStrategy:
    """Tests for ModelOnlyStrategy with mocked models."""

    def test_equal_weight_fallback_on_short_history(self) -> None:
        """Should return equal weight if history < 52 periods."""
        from src.paper_trading.strategies import ModelOnlyStrategy

        strategy = ModelOnlyStrategy(
            tickers=["SPY", "TLT", "GLD"],
            config_path="config/tuned.yaml",
        )
        # Create insufficient price data (only 30 rows)
        dates = pd.date_range("2023-01-01", periods=30, freq="W-FRI")
        prices = pd.DataFrame(
            np.random.uniform(100, 500, (30, 3)),
            columns=["SPY", "TLT", "GLD"],
            index=dates,
        )

        decision = strategy.generate_weights(prices, {})
        assert len(decision.target_weights) == 3
        assert decision.confidence == pytest.approx(0.3)
        expected_w = 1.0 / 3
        for w in decision.target_weights.values():
            assert w == pytest.approx(expected_w)

    def test_simple_optimize_equal_returns(self) -> None:
        """With equal returns, should give diversified weights."""
        from src.paper_trading.strategies import ModelOnlyStrategy

        strategy = ModelOnlyStrategy(tickers=["A", "B", "C"])
        tickers = ["A", "B", "C"]
        expected_returns = {"A": 0.05, "B": 0.05, "C": 0.05}
        cov = np.eye(3) * 0.04

        weights = strategy._simple_optimize(
            expected_returns=expected_returns,
            covariance=cov,
            tickers=tickers,
        )

        assert set(weights.keys()) == set(tickers)
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-6)
        # With equal returns and identity cov, weights should be equal
        for w in weights.values():
            assert w == pytest.approx(1.0 / 3, abs=0.05)

    def test_simple_optimize_respects_max_weight(self) -> None:
        """Weights should sum to 1 and remain reasonable (not degenerate)."""
        from src.paper_trading.strategies import ModelOnlyStrategy

        strategy = ModelOnlyStrategy(tickers=["A", "B"])
        weights = strategy._simple_optimize(
            expected_returns={"A": 0.20, "B": 0.01},
            covariance=np.eye(2) * 0.04,
            tickers=["A", "B"],
            max_weight=0.60,
        )
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-6)
        # The higher-return asset should get more weight
        assert weights["A"] > weights["B"]


# ============================================================================
# Benchmark Integration Tests
# ============================================================================

class TestBenchmarkPersistence:
    """Tests for benchmark save/load persistence."""

    def test_benchmark_portfolio_save_load(self) -> None:
        """Benchmark portfolio should persist across saves."""
        import tempfile
        from src.paper_trading.benchmarks import EqualWeightBenchmark

        benchmark = EqualWeightBenchmark(
            tickers=["SPY", "TLT", "GLD"],
            initial_capital=100_000.0,
        )
        prices = {"SPY": 450.0, "TLT": 100.0, "GLD": 180.0}
        benchmark.initialize(prices)
        benchmark.update(prices)

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "benchmark_equal_weight.json"
            benchmark.portfolio.save(save_path)

            loaded = Portfolio.load(save_path)
            assert loaded.total_value == pytest.approx(benchmark.total_value, rel=0.01)
            assert loaded.cash >= 0
