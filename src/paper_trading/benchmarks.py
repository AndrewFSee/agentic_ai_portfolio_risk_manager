"""
Benchmark portfolios for comparison.

Provides standard benchmarks:
- Equal Weight: Equally weighted across universe
- 60/40: 60% SPY / 40% TLT (classic allocation)
- SPY Only: S&P 500 benchmark
- Risk Parity: Inverse volatility weighting
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from src.paper_trading.portfolio import Portfolio, DailySnapshot


class BenchmarkPortfolio(ABC):
    """Base class for benchmark portfolios."""
    
    def __init__(
        self,
        name: str,
        tickers: list[str],
        initial_capital: float = 100000.0,
    ):
        self.name = name
        self.tickers = tickers
        self.portfolio = Portfolio(
            name=f"benchmark_{name}",
            initial_capital=initial_capital,
        )
        self._initialized = False
    
    @abstractmethod
    def get_target_weights(
        self,
        prices: dict[str, float],
        historical_data: pd.DataFrame | None = None,
    ) -> dict[str, float]:
        """Get target weights for this benchmark."""
        pass
    
    def initialize(self, prices: dict[str, float]) -> None:
        """Initialize benchmark with initial weights."""
        if self._initialized:
            return
        
        weights = self.get_target_weights(prices)
        self.portfolio.rebalance_to_weights(weights, prices, reason="Initial allocation")
        self._initialized = True
        logger.info(f"Initialized benchmark {self.name}")
    
    def update(
        self,
        prices: dict[str, float],
        historical_data: pd.DataFrame | None = None,
        rebalance: bool = False,
    ) -> None:
        """Update benchmark prices and optionally rebalance."""
        self.portfolio.update_prices(prices)
        
        if rebalance:
            weights = self.get_target_weights(prices, historical_data)
            self.portfolio.rebalance_to_weights(
                weights, prices, reason="Periodic rebalance"
            )
        
        self.portfolio.take_snapshot()
    
    @property
    def total_value(self) -> float:
        return self.portfolio.total_value
    
    @property
    def total_return(self) -> float:
        return self.portfolio.total_return
    
    def get_performance_df(self) -> pd.DataFrame:
        return self.portfolio.get_performance_df()


class EqualWeightBenchmark(BenchmarkPortfolio):
    """Equal weight across all assets."""
    
    def __init__(
        self,
        tickers: list[str],
        initial_capital: float = 100000.0,
        rebalance_frequency: str = "monthly",  # monthly, quarterly, never
    ):
        super().__init__("equal_weight", tickers, initial_capital)
        self.rebalance_frequency = rebalance_frequency
    
    def get_target_weights(
        self,
        prices: dict[str, float],
        historical_data: pd.DataFrame | None = None,
    ) -> dict[str, float]:
        """Equal weight across all available tickers."""
        available = [t for t in self.tickers if t in prices]
        if not available:
            return {}
        
        weight = 1.0 / len(available)
        return {t: weight for t in available}


class SixtyFortyBenchmark(BenchmarkPortfolio):
    """Classic 60% stocks / 40% bonds allocation."""
    
    def __init__(
        self,
        stock_ticker: str = "SPY",
        bond_ticker: str = "TLT",
        initial_capital: float = 100000.0,
    ):
        super().__init__("60_40", [stock_ticker, bond_ticker], initial_capital)
        self.stock_ticker = stock_ticker
        self.bond_ticker = bond_ticker
    
    def get_target_weights(
        self,
        prices: dict[str, float],
        historical_data: pd.DataFrame | None = None,
    ) -> dict[str, float]:
        """60% stocks, 40% bonds."""
        return {
            self.stock_ticker: 0.60,
            self.bond_ticker: 0.40,
        }


class SPYBenchmark(BenchmarkPortfolio):
    """100% SPY benchmark (S&P 500)."""
    
    def __init__(self, initial_capital: float = 100000.0):
        super().__init__("spy", ["SPY"], initial_capital)
    
    def get_target_weights(
        self,
        prices: dict[str, float],
        historical_data: pd.DataFrame | None = None,
    ) -> dict[str, float]:
        """100% SPY."""
        return {"SPY": 1.0}


class RiskParityBenchmark(BenchmarkPortfolio):
    """
    Risk parity: weight inversely proportional to volatility.
    
    Each asset contributes equally to portfolio risk.
    """
    
    def __init__(
        self,
        tickers: list[str],
        initial_capital: float = 100000.0,
        vol_lookback: int = 60,  # Days for volatility calculation
    ):
        super().__init__("risk_parity", tickers, initial_capital)
        self.vol_lookback = vol_lookback
    
    def get_target_weights(
        self,
        prices: dict[str, float],
        historical_data: pd.DataFrame | None = None,
    ) -> dict[str, float]:
        """Weight inversely proportional to volatility."""
        if historical_data is None or historical_data.empty:
            # Fall back to equal weight
            available = [t for t in self.tickers if t in prices]
            if not available:
                return {}
            weight = 1.0 / len(available)
            return {t: weight for t in available}
        
        # Calculate volatilities
        returns = historical_data.pct_change().dropna()
        
        vols = {}
        for ticker in self.tickers:
            if ticker in returns.columns:
                vol = returns[ticker].iloc[-self.vol_lookback:].std()
                if vol > 0:
                    vols[ticker] = vol
        
        if not vols:
            return {}
        
        # Inverse volatility weights
        inv_vols = {t: 1.0 / v for t, v in vols.items()}
        total_inv_vol = sum(inv_vols.values())
        
        return {t: iv / total_inv_vol for t, iv in inv_vols.items()}


class MomentumBenchmark(BenchmarkPortfolio):
    """
    Momentum benchmark: overweight recent winners.
    """
    
    def __init__(
        self,
        tickers: list[str],
        initial_capital: float = 100000.0,
        lookback: int = 60,  # Days for momentum calculation
        top_n: int = 3,  # Number of top performers to hold
    ):
        super().__init__("momentum", tickers, initial_capital)
        self.lookback = lookback
        self.top_n = top_n
    
    def get_target_weights(
        self,
        prices: dict[str, float],
        historical_data: pd.DataFrame | None = None,
    ) -> dict[str, float]:
        """Equal weight top N momentum performers."""
        if historical_data is None or historical_data.empty:
            # Fall back to equal weight
            available = [t for t in self.tickers if t in prices]
            if not available:
                return {}
            weight = 1.0 / len(available)
            return {t: weight for t in available}
        
        # Calculate momentum (return over lookback period)
        momentum = {}
        for ticker in self.tickers:
            if ticker in historical_data.columns:
                data = historical_data[ticker].dropna()
                if len(data) >= self.lookback:
                    ret = (data.iloc[-1] / data.iloc[-self.lookback]) - 1
                    momentum[ticker] = ret
        
        if not momentum:
            return {}
        
        # Select top N
        sorted_tickers = sorted(momentum.keys(), key=lambda t: -momentum[t])
        top_tickers = sorted_tickers[:self.top_n]
        
        weight = 1.0 / len(top_tickers)
        return {t: weight for t in top_tickers}


def create_benchmarks(
    tickers: list[str],
    initial_capital: float = 100000.0,
) -> dict[str, BenchmarkPortfolio]:
    """
    Create standard set of benchmarks.
    
    Args:
        tickers: Universe of tickers.
        initial_capital: Starting capital.
        
    Returns:
        Dictionary of benchmark name to benchmark object.
    """
    benchmarks = {
        "equal_weight": EqualWeightBenchmark(tickers, initial_capital),
        "60_40": SixtyFortyBenchmark(initial_capital=initial_capital),
        "spy": SPYBenchmark(initial_capital),
        "risk_parity": RiskParityBenchmark(tickers, initial_capital),
        "momentum": MomentumBenchmark(tickers, initial_capital),
    }
    
    return benchmarks
