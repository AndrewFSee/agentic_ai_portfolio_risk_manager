"""
Portfolio state management for paper trading.

Tracks positions, cash, trades, and performance over time.
"""

import json
from dataclasses import dataclass, field
from datetime import datetime, date
from pathlib import Path
from typing import Any

import pandas as pd
from loguru import logger


@dataclass
class Position:
    """A position in an asset."""
    ticker: str
    shares: float
    avg_cost: float
    current_price: float = 0.0
    
    @property
    def market_value(self) -> float:
        """Current market value."""
        return self.shares * self.current_price
    
    @property
    def cost_basis(self) -> float:
        """Total cost basis."""
        return self.shares * self.avg_cost
    
    @property
    def unrealized_pnl(self) -> float:
        """Unrealized profit/loss."""
        return self.market_value - self.cost_basis
    
    @property
    def unrealized_pnl_pct(self) -> float:
        """Unrealized P&L as percentage."""
        if self.cost_basis == 0:
            return 0.0
        return self.unrealized_pnl / self.cost_basis
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "ticker": self.ticker,
            "shares": self.shares,
            "avg_cost": self.avg_cost,
            "current_price": self.current_price,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Position":
        return cls(**data)


@dataclass
class Trade:
    """A trade execution record."""
    timestamp: datetime
    ticker: str
    side: str  # "buy" or "sell"
    shares: float
    price: float
    commission: float = 0.0
    reason: str = ""
    
    @property
    def total_value(self) -> float:
        """Total trade value including commission."""
        if self.side == "buy":
            return self.shares * self.price + self.commission
        else:
            return self.shares * self.price - self.commission
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "ticker": self.ticker,
            "side": self.side,
            "shares": self.shares,
            "price": self.price,
            "commission": self.commission,
            "reason": self.reason,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Trade":
        data = data.copy()
        data["timestamp"] = datetime.fromisoformat(data["timestamp"])
        return cls(**data)


@dataclass
class DailySnapshot:
    """Daily portfolio snapshot for performance tracking."""
    date: date
    total_value: float
    cash: float
    positions_value: float
    weights: dict[str, float]
    daily_return: float = 0.0
    cumulative_return: float = 0.0
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "date": self.date.isoformat(),
            "total_value": self.total_value,
            "cash": self.cash,
            "positions_value": self.positions_value,
            "weights": self.weights,
            "daily_return": self.daily_return,
            "cumulative_return": self.cumulative_return,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DailySnapshot":
        data = data.copy()
        data["date"] = date.fromisoformat(data["date"])
        return cls(**data)


@dataclass
class Portfolio:
    """
    Paper trading portfolio with full state tracking.
    """
    name: str
    initial_capital: float
    cash: float = 0.0
    positions: dict[str, Position] = field(default_factory=dict)
    trades: list[Trade] = field(default_factory=list)
    snapshots: list[DailySnapshot] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    last_rebalance: datetime | None = None
    
    def __post_init__(self):
        if self.cash == 0.0 and not self.positions:
            self.cash = self.initial_capital
    
    @property
    def positions_value(self) -> float:
        """Total value of all positions."""
        return sum(p.market_value for p in self.positions.values())
    
    @property
    def total_value(self) -> float:
        """Total portfolio value (cash + positions)."""
        return self.cash + self.positions_value
    
    @property
    def weights(self) -> dict[str, float]:
        """Current portfolio weights."""
        total = self.total_value
        if total == 0:
            return {}
        
        weights = {}
        for ticker, pos in self.positions.items():
            weights[ticker] = pos.market_value / total
        weights["CASH"] = self.cash / total
        return weights
    
    @property
    def total_return(self) -> float:
        """Total return since inception."""
        if self.initial_capital == 0:
            return 0.0
        return (self.total_value - self.initial_capital) / self.initial_capital
    
    def update_prices(self, prices: dict[str, float]) -> None:
        """Update position prices."""
        for ticker, pos in self.positions.items():
            if ticker in prices:
                pos.current_price = prices[ticker]
    
    def execute_trade(
        self,
        ticker: str,
        shares: float,
        price: float,
        commission: float = 0.0,
        reason: str = "",
    ) -> Trade | None:
        """
        Execute a trade.
        
        Args:
            ticker: Asset ticker.
            shares: Number of shares (positive=buy, negative=sell).
            price: Execution price.
            commission: Commission cost.
            reason: Reason for trade.
            
        Returns:
            Trade record if successful, None if failed.
        """
        if shares == 0:
            return None
        
        side = "buy" if shares > 0 else "sell"
        abs_shares = abs(shares)
        trade_value = abs_shares * price
        
        # Validate
        if side == "buy":
            if self.cash < trade_value + commission:
                logger.warning(f"Insufficient cash for {ticker} buy: need {trade_value + commission:.2f}, have {self.cash:.2f}")
                return None
        else:
            current_pos = self.positions.get(ticker)
            if not current_pos or current_pos.shares < abs_shares:
                logger.warning(f"Insufficient shares for {ticker} sell")
                return None
        
        # Execute
        trade = Trade(
            timestamp=datetime.now(),
            ticker=ticker,
            side=side,
            shares=abs_shares,
            price=price,
            commission=commission,
            reason=reason,
        )
        
        if side == "buy":
            self.cash -= trade_value + commission
            
            if ticker in self.positions:
                # Average in
                pos = self.positions[ticker]
                total_shares = pos.shares + abs_shares
                total_cost = pos.cost_basis + trade_value
                pos.shares = total_shares
                pos.avg_cost = total_cost / total_shares
                pos.current_price = price
            else:
                self.positions[ticker] = Position(
                    ticker=ticker,
                    shares=abs_shares,
                    avg_cost=price,
                    current_price=price,
                )
        else:
            self.cash += trade_value - commission
            
            pos = self.positions[ticker]
            pos.shares -= abs_shares
            
            if pos.shares <= 0.0001:  # Close position if near zero
                del self.positions[ticker]
        
        self.trades.append(trade)
        logger.info(f"Executed {side} {abs_shares:.4f} {ticker} @ {price:.2f}")
        
        return trade
    
    def rebalance_to_weights(
        self,
        target_weights: dict[str, float],
        prices: dict[str, float],
        commission_rate: float = 0.0,
        reason: str = "",
    ) -> list[Trade]:
        """
        Rebalance portfolio to target weights.
        
        Args:
            target_weights: Target weights by ticker (should sum to ~1.0).
            prices: Current prices.
            commission_rate: Commission as fraction of trade value.
            reason: Reason for rebalance.
            
        Returns:
            List of executed trades.
        """
        # Update prices first
        self.update_prices(prices)
        
        total_value = self.total_value
        trades = []
        
        # Calculate required trades
        trade_orders = []
        
        for ticker, target_weight in target_weights.items():
            if ticker == "CASH":
                continue
                
            target_value = total_value * target_weight
            current_value = self.positions.get(ticker, Position(ticker, 0, 0)).market_value
            
            diff_value = target_value - current_value
            
            if ticker not in prices:
                logger.warning(f"No price for {ticker}, skipping")
                continue
            
            price = prices[ticker]
            shares_diff = diff_value / price
            
            # Only trade if meaningful change
            if abs(shares_diff) * price > 10:  # Min $10 trade
                trade_orders.append((ticker, shares_diff, price))
        
        # Execute sells first, then buys
        sells = [(t, s, p) for t, s, p in trade_orders if s < 0]
        buys = [(t, s, p) for t, s, p in trade_orders if s > 0]
        
        for ticker, shares, price in sells:
            commission = abs(shares * price * commission_rate)
            trade = self.execute_trade(ticker, shares, price, commission, reason)
            if trade:
                trades.append(trade)
        
        for ticker, shares, price in buys:
            commission = abs(shares * price * commission_rate)
            trade = self.execute_trade(ticker, shares, price, commission, reason)
            if trade:
                trades.append(trade)
        
        self.last_rebalance = datetime.now()
        
        return trades
    
    def take_snapshot(self) -> DailySnapshot:
        """Take a daily snapshot."""
        today = date.today()
        
        # Calculate daily return
        daily_return = 0.0
        if self.snapshots:
            last = self.snapshots[-1]
            if last.total_value > 0:
                daily_return = (self.total_value - last.total_value) / last.total_value
        
        snapshot = DailySnapshot(
            date=today,
            total_value=self.total_value,
            cash=self.cash,
            positions_value=self.positions_value,
            weights=self.weights.copy(),
            daily_return=daily_return,
            cumulative_return=self.total_return,
        )
        
        # Only add if new day or no snapshots
        if not self.snapshots or self.snapshots[-1].date != today:
            self.snapshots.append(snapshot)
        else:
            self.snapshots[-1] = snapshot  # Update today's snapshot
        
        return snapshot
    
    def get_performance_df(self) -> pd.DataFrame:
        """Get performance history as DataFrame."""
        if not self.snapshots:
            return pd.DataFrame()
        
        data = [s.to_dict() for s in self.snapshots]
        df = pd.DataFrame(data)
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
        return df
    
    def save(self, path: Path) -> None:
        """Save portfolio state to JSON file."""
        data = {
            "name": self.name,
            "initial_capital": self.initial_capital,
            "cash": self.cash,
            "positions": {t: p.to_dict() for t, p in self.positions.items()},
            "trades": [t.to_dict() for t in self.trades],
            "snapshots": [s.to_dict() for s in self.snapshots],
            "created_at": self.created_at.isoformat(),
            "last_rebalance": self.last_rebalance.isoformat() if self.last_rebalance else None,
        }
        
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        
        logger.debug(f"Saved portfolio {self.name} to {path}")
    
    @classmethod
    def load(cls, path: Path) -> "Portfolio":
        """Load portfolio state from JSON file."""
        with open(path) as f:
            data = json.load(f)
        
        # Create without triggering cash initialization
        portfolio = cls.__new__(cls)
        portfolio.name = data["name"]
        portfolio.initial_capital = data["initial_capital"]
        portfolio.cash = data["cash"]
        portfolio.positions = {
            t: Position.from_dict(p) for t, p in data["positions"].items()
        }
        portfolio.trades = [Trade.from_dict(t) for t in data["trades"]]
        portfolio.snapshots = [DailySnapshot.from_dict(s) for s in data["snapshots"]]
        portfolio.created_at = datetime.fromisoformat(data["created_at"])
        portfolio.last_rebalance = (
            datetime.fromisoformat(data["last_rebalance"])
            if data["last_rebalance"]
            else None
        )
        
        return portfolio
    
    def summary(self) -> str:
        """Get portfolio summary string."""
        lines = [
            f"Portfolio: {self.name}",
            f"Total Value: ${self.total_value:,.2f}",
            f"Cash: ${self.cash:,.2f} ({self.cash/self.total_value*100:.1f}%)",
            f"Total Return: {self.total_return:.2%}",
            "",
            "Positions:",
        ]
        
        for ticker, pos in sorted(self.positions.items(), key=lambda x: -x[1].market_value):
            weight = pos.market_value / self.total_value * 100
            lines.append(
                f"  {ticker}: {pos.shares:.4f} shares @ ${pos.current_price:.2f} "
                f"= ${pos.market_value:,.2f} ({weight:.1f}%) P&L: {pos.unrealized_pnl_pct:.1%}"
            )
        
        if self.snapshots:
            lines.append("")
            lines.append(f"History: {len(self.snapshots)} days")
            lines.append(f"Trades: {len(self.trades)}")
        
        return "\n".join(lines)
