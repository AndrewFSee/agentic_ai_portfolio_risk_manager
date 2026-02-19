"""
Benchmark strategies for backtest comparison.

Implements simple benchmark strategies that run on the same rebalance
schedule as the main strategy. These provide context for evaluating
the model-driven portfolio.

STRATEGIES:
1. equal_weight: Equal allocation across all assets (long-only)
2. 60_40_proxy: 60% equities (SPY), 40% bonds (TLT)
3. risk_parity_simple: Inverse-volatility weighting (long-only)

All strategies are normalized to sum to 1.0 (fully invested).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from loguru import logger


@dataclass
class BenchmarkResult:
    """
    Result from running a benchmark strategy.
    
    Attributes:
        name: Benchmark strategy name.
        weights_history: Portfolio weights at each rebalance.
        returns_history: Portfolio returns.
        metrics: Performance metrics.
    """
    name: str
    weights_history: pd.DataFrame
    returns_history: pd.DataFrame
    metrics: dict[str, float] = field(default_factory=dict)


class BenchmarkStrategy:
    """
    Base class for benchmark strategies.
    
    Subclasses implement compute_weights() to define allocation logic.
    """
    
    name: str = "base"
    
    def __init__(self, tickers: list[str]) -> None:
        """
        Initialize the strategy.
        
        Args:
            tickers: Universe of asset tickers.
        """
        self.tickers = tickers
        self.n_assets = len(tickers)
    
    def compute_weights(
        self,
        date: pd.Timestamp,
        prices: pd.DataFrame,
        returns: pd.DataFrame,
    ) -> dict[str, float]:
        """
        Compute portfolio weights for a rebalance date.
        
        Args:
            date: Rebalance date.
            prices: Historical prices up to and including date.
            returns: Historical returns up to and including date.
            
        Returns:
            Dictionary mapping ticker to weight.
        """
        raise NotImplementedError
    
    def run(
        self,
        rebalance_dates: pd.DatetimeIndex,
        prices: pd.DataFrame,
        returns: pd.DataFrame,
    ) -> BenchmarkResult:
        """
        Run the strategy over the rebalance schedule.
        
        Args:
            rebalance_dates: Dates to rebalance.
            prices: Full price history.
            returns: Full return history.
            
        Returns:
            BenchmarkResult with weights and returns history.
        """
        weights_list = []
        weights_dates = []
        
        for date in rebalance_dates:
            # Get data up to rebalance date (no lookahead)
            prices_asof = prices.loc[:date]
            returns_asof = returns.loc[:date]
            
            try:
                weights = self.compute_weights(date, prices_asof, returns_asof)
                weights_list.append(weights)
                weights_dates.append(date)
            except Exception as e:
                logger.warning(f"Benchmark {self.name} failed at {date}: {e}")
                # Use previous weights or equal weight fallback
                if weights_list:
                    weights_list.append(weights_list[-1].copy())
                else:
                    weights_list.append({t: 1.0 / self.n_assets for t in self.tickers})
                weights_dates.append(date)
        
        # Build weights DataFrame
        weights_df = pd.DataFrame(weights_list, index=pd.DatetimeIndex(weights_dates))
        weights_df = weights_df[self.tickers]  # Ensure column order
        
        # Compute portfolio returns
        portfolio_returns = self._compute_portfolio_returns(
            weights_df, returns, rebalance_dates
        )
        
        return BenchmarkResult(
            name=self.name,
            weights_history=weights_df,
            returns_history=portfolio_returns,
        )
    
    def _compute_portfolio_returns(
        self,
        weights_df: pd.DataFrame,
        returns: pd.DataFrame,
        rebalance_dates: pd.DatetimeIndex,
    ) -> pd.DataFrame:
        """
        Compute portfolio returns from weights and asset returns.
        
        Uses weights from each rebalance until the next rebalance.
        """
        portfolio_returns = []
        portfolio_dates = []
        
        for i, reb_date in enumerate(rebalance_dates):
            # Get weights at this rebalance
            weights = weights_df.loc[reb_date]
            
            # Next rebalance date (or end of data)
            if i + 1 < len(rebalance_dates):
                next_reb = rebalance_dates[i + 1]
            else:
                next_reb = returns.index[-1] + pd.Timedelta(days=1)
            
            # Get returns between this and next rebalance
            period_mask = (returns.index > reb_date) & (returns.index <= next_reb)
            period_returns = returns.loc[period_mask]
            
            for date, ret_row in period_returns.iterrows():
                port_ret = sum(weights[t] * ret_row.get(t, 0.0) for t in self.tickers)
                portfolio_returns.append(port_ret)
                portfolio_dates.append(date)
        
        return pd.DataFrame(
            {"portfolio_return": portfolio_returns},
            index=pd.DatetimeIndex(portfolio_dates),
        )


class EqualWeightBenchmark(BenchmarkStrategy):
    """
    Equal-weight benchmark.
    
    Allocates equally across all assets: w_i = 1/n.
    Long-only, fully invested.
    """
    
    name = "equal_weight"
    
    def compute_weights(
        self,
        date: pd.Timestamp,
        prices: pd.DataFrame,
        returns: pd.DataFrame,
    ) -> dict[str, float]:
        """Equal weight allocation."""
        weight = 1.0 / self.n_assets
        return {t: weight for t in self.tickers}


class SixtyFortyBenchmark(BenchmarkStrategy):
    """
    60/40 benchmark (proxy).
    
    Classic 60% equities / 40% bonds allocation.
    Uses first ticker as equity proxy, TLT as bond proxy.
    Falls back to equal weight if TLT not in universe.
    """
    
    name = "60_40_proxy"
    
    def __init__(
        self,
        tickers: list[str],
        equity_ticker: str = "SPY",
        bond_ticker: str = "TLT",
    ) -> None:
        """
        Initialize 60/40 benchmark.
        
        Args:
            tickers: Universe of tickers.
            equity_ticker: Equity proxy (default: SPY).
            bond_ticker: Bond proxy (default: TLT).
        """
        super().__init__(tickers)
        self.equity_ticker = equity_ticker
        self.bond_ticker = bond_ticker
        
        # Validate tickers are in universe
        self.has_equity = equity_ticker in tickers
        self.has_bond = bond_ticker in tickers
        
        if not self.has_equity:
            logger.warning(f"60/40: {equity_ticker} not in universe, using first ticker")
            self.equity_ticker = tickers[0]
            self.has_equity = True
        
        if not self.has_bond:
            logger.warning(f"60/40: {bond_ticker} not in universe, falling back")
    
    def compute_weights(
        self,
        date: pd.Timestamp,
        prices: pd.DataFrame,
        returns: pd.DataFrame,
    ) -> dict[str, float]:
        """60% equity, 40% bonds allocation."""
        weights = {t: 0.0 for t in self.tickers}
        
        if self.has_bond:
            weights[self.equity_ticker] = 0.6
            weights[self.bond_ticker] = 0.4
        else:
            # Fallback: 60% equity, rest equal across others
            weights[self.equity_ticker] = 0.6
            remaining = [t for t in self.tickers if t != self.equity_ticker]
            if remaining:
                other_weight = 0.4 / len(remaining)
                for t in remaining:
                    weights[t] = other_weight
            else:
                weights[self.equity_ticker] = 1.0
        
        return weights


class RiskParitySimpleBenchmark(BenchmarkStrategy):
    """
    Simple risk parity benchmark.
    
    Inverse-volatility weighting using trailing volatility.
    w_i = (1/σ_i) / Σ(1/σ_j)
    
    Long-only, fully invested.
    """
    
    name = "risk_parity_simple"
    
    def __init__(
        self,
        tickers: list[str],
        vol_lookback_weeks: int = 12,
        min_periods: int = 4,
    ) -> None:
        """
        Initialize risk parity benchmark.
        
        Args:
            tickers: Universe of tickers.
            vol_lookback_weeks: Lookback for volatility estimation.
            min_periods: Minimum periods for volatility (else fallback).
        """
        super().__init__(tickers)
        self.vol_lookback_weeks = vol_lookback_weeks
        self.min_periods = min_periods
    
    def compute_weights(
        self,
        date: pd.Timestamp,
        prices: pd.DataFrame,
        returns: pd.DataFrame,
    ) -> dict[str, float]:
        """Inverse-volatility weighting."""
        # Get trailing returns
        lookback_returns = returns.tail(self.vol_lookback_weeks)
        
        # Compute volatility for each asset
        vols = {}
        for ticker in self.tickers:
            if ticker in lookback_returns.columns:
                asset_returns = lookback_returns[ticker].dropna()
                if len(asset_returns) >= self.min_periods:
                    vols[ticker] = asset_returns.std()
                else:
                    vols[ticker] = None
            else:
                vols[ticker] = None
        
        # Compute inverse-vol weights
        inv_vols = {}
        for t, vol in vols.items():
            if vol is not None and vol > 1e-8:
                inv_vols[t] = 1.0 / vol
            else:
                inv_vols[t] = 0.0
        
        total_inv_vol = sum(inv_vols.values())
        
        if total_inv_vol < 1e-8:
            # Fallback to equal weight
            return {t: 1.0 / self.n_assets for t in self.tickers}
        
        return {t: inv_vols[t] / total_inv_vol for t in self.tickers}


class SPYBuyHoldBenchmark(BenchmarkStrategy):
    """
    SPY buy-and-hold benchmark.
    
    100% allocation to SPY (or the equity reference asset).
    The canonical "can you beat the market?" benchmark.
    """
    
    name = "spy_buy_hold"
    
    def __init__(
        self,
        tickers: list[str],
        equity_ticker: str = "SPY",
    ) -> None:
        """
        Initialize SPY buy-and-hold benchmark.
        
        Args:
            tickers: Universe of tickers.
            equity_ticker: Equity reference ticker (default: SPY).
        """
        super().__init__(tickers)
        self.equity_ticker = equity_ticker
        if equity_ticker not in tickers:
            logger.warning(f"SPY buy-hold: {equity_ticker} not in universe, using first ticker")
            self.equity_ticker = tickers[0]
    
    def compute_weights(
        self,
        date: pd.Timestamp,
        prices: pd.DataFrame,
        returns: pd.DataFrame,
    ) -> dict[str, float]:
        """100% equity allocation."""
        weights = {t: 0.0 for t in self.tickers}
        weights[self.equity_ticker] = 1.0
        return weights


def create_benchmark(
    name: str,
    tickers: list[str],
    **kwargs: Any,
) -> BenchmarkStrategy:
    """
    Factory function to create benchmark strategies.
    
    Args:
        name: Benchmark name.
        tickers: Universe of tickers.
        **kwargs: Additional arguments for specific benchmarks.
        
    Returns:
        BenchmarkStrategy instance.
    """
    strategies = {
        "equal_weight": EqualWeightBenchmark,
        "60_40_proxy": SixtyFortyBenchmark,
        "risk_parity_simple": RiskParitySimpleBenchmark,
        "spy_buy_hold": SPYBuyHoldBenchmark,
    }
    
    if name not in strategies:
        raise ValueError(f"Unknown benchmark: {name}. Available: {list(strategies.keys())}")
    
    return strategies[name](tickers, **kwargs)


def run_all_benchmarks(
    tickers: list[str],
    rebalance_dates: pd.DatetimeIndex,
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    metrics_calculator: Any = None,
) -> dict[str, BenchmarkResult]:
    """
    Run all benchmark strategies.
    
    Args:
        tickers: Universe of tickers.
        rebalance_dates: Rebalance schedule.
        prices: Full price history.
        returns: Full return history.
        metrics_calculator: Optional MetricsCalculator for computing metrics.
        
    Returns:
        Dictionary mapping benchmark name to BenchmarkResult.
    """
    benchmark_names = ["equal_weight", "60_40_proxy", "risk_parity_simple", "spy_buy_hold"]
    results = {}
    
    for name in benchmark_names:
        logger.info(f"Running benchmark: {name}")
        
        benchmark = create_benchmark(name, tickers)
        result = benchmark.run(rebalance_dates, prices, returns)
        
        # Compute metrics if calculator provided
        if metrics_calculator is not None and len(result.returns_history) > 0:
            try:
                metrics = metrics_calculator.calculate_all(
                    result.returns_history["portfolio_return"]
                )
                result.metrics = metrics
            except Exception as e:
                logger.warning(f"Failed to compute metrics for {name}: {e}")
        
        results[name] = result
    
    return results
