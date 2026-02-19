"""
Paper Trading Engine.

Orchestrates daily paper trading simulation with:
- Multiple strategy portfolios
- Benchmark comparisons
- State persistence
- Performance reporting
"""

import json
from dataclasses import dataclass, field
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf
from loguru import logger

from src.paper_trading.portfolio import Portfolio
from src.paper_trading.benchmarks import (
    BenchmarkPortfolio,
    create_benchmarks,
)
from src.paper_trading.strategies import (
    TradingStrategy,
    BacktestEngineStrategy,
    ModelOnlyStrategy,
    LLMEnhancedStrategy,
    StrategyDecision,
)


@dataclass
class TradingSession:
    """Record of a single trading session."""
    date: date
    timestamp: datetime
    market_open: bool
    
    # Prices at session time
    prices: dict[str, float]
    
    # Strategy decisions
    model_decision: StrategyDecision | None = None
    llm_decision: StrategyDecision | None = None
    
    # Trades executed
    model_trades: int = 0
    llm_trades: int = 0
    
    # Portfolio values after session
    model_value: float = 0.0
    llm_value: float = 0.0
    benchmark_values: dict[str, float] = field(default_factory=dict)
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "date": self.date.isoformat(),
            "timestamp": self.timestamp.isoformat(),
            "market_open": self.market_open,
            "prices": self.prices,
            "model_decision": self.model_decision.to_dict() if self.model_decision else None,
            "llm_decision": self.llm_decision.to_dict() if self.llm_decision else None,
            "model_trades": self.model_trades,
            "llm_trades": self.llm_trades,
            "model_value": self.model_value,
            "llm_value": self.llm_value,
            "benchmark_values": self.benchmark_values,
        }


class PaperTradingEngine:
    """
    Paper trading engine for forward simulation.
    
    Runs two parallel strategies:
    1. Model-only: Pure quantitative signals
    2. LLM-enhanced: Model + LLM agent recommendations
    
    Plus multiple benchmarks for comparison.
    """
    
    DEFAULT_STATE_DIR = Path("data/paper_trading")
    
    def __init__(
        self,
        tickers: list[str],
        initial_capital: float = 100000.0,
        config_path: str = "config/tuned.yaml",
        state_dir: Path | None = None,
        llm_provider: str = "openai",
        rebalance_threshold: float = 0.02,  # Only trade if weight diff > 2%
        enable_llm: bool = False,  # LLM portfolio is optional
    ):
        """
        Initialize paper trading engine.
        
        Args:
            tickers: Universe of tradeable assets.
            initial_capital: Starting capital for each portfolio.
            config_path: Path to strategy configuration.
            state_dir: Directory for persisting state.
            llm_provider: LLM provider for enhanced strategy.
            rebalance_threshold: Min weight change to trigger trade.
            enable_llm: Whether to run the LLM-enhanced portfolio.
        """
        self.tickers = tickers
        self.initial_capital = initial_capital
        self.config_path = config_path
        self.state_dir = state_dir or self.DEFAULT_STATE_DIR
        self.llm_provider = llm_provider
        self.rebalance_threshold = rebalance_threshold
        self.enable_llm = enable_llm
        
        # Create state directory
        self.state_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize or load portfolios
        self.model_portfolio: Portfolio | None = None
        self.llm_portfolio: Portfolio | None = None
        self.benchmarks: dict[str, BenchmarkPortfolio] = {}
        
        # Strategies
        self.model_strategy: ModelOnlyStrategy | None = None
        self.llm_strategy: LLMEnhancedStrategy | None = None
        
        # Session history
        self.sessions: list[TradingSession] = []
        
        # Load existing state if available
        self._load_state()
    
    def _load_state(self) -> None:
        """Load existing state from disk."""
        model_path = self.state_dir / "model_portfolio.json"
        llm_path = self.state_dir / "llm_portfolio.json"
        sessions_path = self.state_dir / "sessions.json"
        
        if model_path.exists():
            try:
                self.model_portfolio = Portfolio.load(model_path)
                logger.info(f"Loaded model portfolio: ${self.model_portfolio.total_value:,.2f}")
            except Exception as e:
                logger.warning(f"Failed to load model portfolio: {e}")
        
        if llm_path.exists():
            try:
                self.llm_portfolio = Portfolio.load(llm_path)
                logger.info(f"Loaded LLM portfolio: ${self.llm_portfolio.total_value:,.2f}")
            except Exception as e:
                logger.warning(f"Failed to load LLM portfolio: {e}")
        
        if sessions_path.exists():
            try:
                with open(sessions_path) as f:
                    data = json.load(f)
                # Just store count for now, full history in portfolios
                logger.info(f"Loaded {len(data)} previous sessions")
            except Exception as e:
                logger.warning(f"Failed to load sessions: {e}")
        
        # Load benchmarks
        for name in ["equal_weight", "60_40", "spy", "risk_parity", "momentum"]:
            bench_path = self.state_dir / f"benchmark_{name}.json"
            if bench_path.exists():
                try:
                    portfolio = Portfolio.load(bench_path)
                    # Reconstruct a BenchmarkPortfolio wrapper with the loaded portfolio
                    from src.paper_trading.benchmarks import create_benchmarks
                    temp_benchmarks = create_benchmarks(self.tickers, self.initial_capital)
                    if name in temp_benchmarks:
                        benchmark = temp_benchmarks[name]
                        benchmark.portfolio = portfolio
                        benchmark._initialized = True
                        self.benchmarks[name] = benchmark
                    logger.info(f"Loaded benchmark {name}: ${portfolio.total_value:,.2f}")
                except Exception as e:
                    logger.warning(f"Failed to load benchmark {name}: {e}")
    
    def _save_state(self) -> None:
        """Save current state to disk."""
        if self.model_portfolio:
            self.model_portfolio.save(self.state_dir / "model_portfolio.json")
        
        if self.llm_portfolio:
            self.llm_portfolio.save(self.state_dir / "llm_portfolio.json")
        
        # Save benchmarks
        for name, benchmark in self.benchmarks.items():
            benchmark.portfolio.save(self.state_dir / f"benchmark_{name}.json")
        
        # Save sessions summary
        sessions_path = self.state_dir / "sessions.json"
        with open(sessions_path, "w") as f:
            json.dump([s.to_dict() for s in self.sessions[-100:]], f, indent=2)
        
        logger.debug("Saved paper trading state")
    
    def initialize(self) -> None:
        """Initialize portfolios and strategies for first run."""
        logger.info("Initializing paper trading engine...")
        
        # Create portfolios if not loaded
        if not self.model_portfolio:
            self.model_portfolio = Portfolio(
                name="model_only",
                initial_capital=self.initial_capital,
            )
            logger.info(f"Created model portfolio with ${self.initial_capital:,.2f}")
        
        if self.enable_llm and not self.llm_portfolio:
            self.llm_portfolio = Portfolio(
                name="llm_enhanced",
                initial_capital=self.initial_capital,
            )
            logger.info(f"Created LLM portfolio with ${self.initial_capital:,.2f}")
        
        # Create strategies — use BacktestEngineStrategy (full pipeline)
        self.model_strategy = BacktestEngineStrategy(self.tickers, self.config_path)
        
        if self.enable_llm:
            self.llm_strategy = LLMEnhancedStrategy(
                self.tickers,
                self.config_path,
                llm_provider=self.llm_provider,
            )
        
        # Create benchmarks only if not already loaded from disk
        if not self.benchmarks:
            self.benchmarks = create_benchmarks(self.tickers, self.initial_capital)
        
        logger.info("Paper trading engine initialized")
    
    def fetch_prices(self) -> dict[str, float]:
        """Fetch current prices from Yahoo Finance."""
        prices = {}
        
        for ticker in self.tickers:
            try:
                stock = yf.Ticker(ticker)
                hist = stock.history(period="1d")
                if not hist.empty:
                    price = float(hist["Close"].iloc[-1])
                    if np.isfinite(price) and price > 0:
                        prices[ticker] = price
                    else:
                        logger.warning(f"Invalid price for {ticker}: {price}")
            except Exception as e:
                logger.warning(f"Failed to fetch price for {ticker}: {e}")
        
        logger.info(f"Fetched prices for {len(prices)}/{len(self.tickers)} tickers")
        return prices
    
    def fetch_historical_prices(self, lookback_days: int = 365) -> pd.DataFrame:
        """Fetch historical price data."""
        end = datetime.now()
        start = end - timedelta(days=lookback_days)
        
        prices_list = []
        for ticker in self.tickers:
            try:
                stock = yf.Ticker(ticker)
                hist = stock.history(start=start, end=end)
                if not hist.empty:
                    prices_list.append(hist["Close"].rename(ticker))
            except Exception as e:
                logger.warning(f"Failed to fetch history for {ticker}: {e}")
        
        if not prices_list:
            return pd.DataFrame()
        
        prices_df = pd.concat(prices_list, axis=1).dropna()
        logger.info(f"Fetched {len(prices_df)} days of history for {len(prices_list)} tickers")
        return prices_df
    
    def is_market_open(self) -> bool:
        """Check if US market is open (simple check)."""
        import exchange_calendars as xcals
        
        try:
            nyse = xcals.get_calendar("NYSE")
            today = pd.Timestamp.now(tz="America/New_York").normalize()
            return nyse.is_session(today)
        except Exception:
            # Fallback: weekday check
            now = datetime.now()
            return now.weekday() < 5  # Mon-Fri
    
    def should_rebalance(
        self,
        current_weights: dict[str, float],
        target_weights: dict[str, float],
    ) -> bool:
        """Check if rebalance is needed based on threshold."""
        for ticker in set(current_weights.keys()) | set(target_weights.keys()):
            current = current_weights.get(ticker, 0.0)
            target = target_weights.get(ticker, 0.0)
            if abs(target - current) > self.rebalance_threshold:
                return True
        return False
    
    def run_daily_update(self, force: bool = False) -> TradingSession:
        """
        Run daily paper trading update.
        
        Args:
            force: Run even if market is closed.
            
        Returns:
            TradingSession with results.
        """
        logger.info("=" * 60)
        logger.info("PAPER TRADING DAILY UPDATE")
        logger.info("=" * 60)
        
        # Initialize if needed
        if not self.model_portfolio or not self.model_strategy:
            self.initialize()
        
        # Check market status
        market_open = self.is_market_open()
        if not market_open and not force:
            logger.info("Market is closed, skipping update")
            return TradingSession(
                date=date.today(),
                timestamp=datetime.now(),
                market_open=False,
                prices={},
            )
        
        # Fetch current prices
        prices = self.fetch_prices()
        if not prices:
            logger.error("No prices available, skipping update")
            return TradingSession(
                date=date.today(),
                timestamp=datetime.now(),
                market_open=market_open,
                prices={},
            )
        
        # Fetch historical data for strategies
        historical_prices = self.fetch_historical_prices(lookback_days=365)
        
        session = TradingSession(
            date=date.today(),
            timestamp=datetime.now(),
            market_open=market_open,
            prices=prices,
        )
        
        # Update prices for all portfolios
        self.model_portfolio.update_prices(prices)
        if self.llm_portfolio:
            self.llm_portfolio.update_prices(prices)
        
        # === Model Strategy (BacktestEngineV2 pipeline) ===
        logger.info("-" * 40)
        logger.info("Running BacktestEngine Strategy...")
        
        model_decision = self.model_strategy.generate_weights(
            historical_prices,
            self.model_portfolio.weights,
        )
        session.model_decision = model_decision
        
        if self.should_rebalance(self.model_portfolio.weights, model_decision.target_weights):
            trades = self.model_portfolio.rebalance_to_weights(
                model_decision.target_weights,
                prices,
                reason=model_decision.reasoning,
            )
            session.model_trades = len(trades)
            logger.info(f"Model portfolio: {len(trades)} trades executed")
        else:
            logger.info("Model portfolio: No rebalance needed")
        
        self.model_portfolio.take_snapshot()
        session.model_value = self.model_portfolio.total_value
        
        # === LLM-Enhanced Strategy (optional) ===
        if self.enable_llm and self.llm_portfolio and self.llm_strategy:
            logger.info("-" * 40)
            logger.info("Running LLM-Enhanced Strategy...")
            
            llm_decision = self.llm_strategy.generate_weights(
                historical_prices,
                self.llm_portfolio.weights,
            )
            session.llm_decision = llm_decision
            
            if self.should_rebalance(self.llm_portfolio.weights, llm_decision.target_weights):
                trades = self.llm_portfolio.rebalance_to_weights(
                    llm_decision.target_weights,
                    prices,
                    reason=llm_decision.reasoning,
                )
                session.llm_trades = len(trades)
                logger.info(f"LLM portfolio: {len(trades)} trades executed")
            else:
                logger.info("LLM portfolio: No rebalance needed")
            
            self.llm_portfolio.take_snapshot()
            session.llm_value = self.llm_portfolio.total_value
        else:
            logger.info("LLM-Enhanced Strategy: skipped (disabled)")
        
        # === Update Benchmarks ===
        logger.info("-" * 40)
        logger.info("Updating benchmarks...")
        
        for name, benchmark in self.benchmarks.items():
            if not benchmark._initialized:
                benchmark.initialize(prices)
            
            # Monthly rebalance for benchmarks
            should_rebalance = (
                not benchmark.portfolio.last_rebalance or
                (datetime.now() - benchmark.portfolio.last_rebalance).days >= 30
            )
            
            benchmark.update(prices, historical_prices, rebalance=should_rebalance)
            session.benchmark_values[name] = benchmark.total_value
        
        # Save state
        self.sessions.append(session)
        self._save_state()
        
        # Print summary
        self._print_session_summary(session)
        
        # Run performance tracker & degradation alerts
        try:
            from src.paper_trading.tracker import PerformanceTracker
            tracker = PerformanceTracker(state_dir=self.state_dir)
            report = tracker.run()
            logger.info("\n" + report)
        except Exception as e:
            logger.warning(f"Tracker failed (non-fatal): {e}")
        
        return session
    
    def _print_session_summary(self, session: TradingSession) -> None:
        """Print session summary."""
        logger.info("=" * 60)
        logger.info("SESSION SUMMARY")
        logger.info("=" * 60)
        
        logger.info(f"Date: {session.date}")
        logger.info(f"Market Open: {session.market_open}")
        
        logger.info("")
        logger.info("Portfolio Values:")
        logger.info(f"  Model (V2):    ${session.model_value:>12,.2f} ({self.model_portfolio.total_return:+.2%})")
        if self.llm_portfolio and session.llm_value > 0:
            logger.info(f"  LLM-Enhanced:  ${session.llm_value:>12,.2f} ({self.llm_portfolio.total_return:+.2%})")
        
        logger.info("")
        logger.info("Benchmarks:")
        for name, value in sorted(session.benchmark_values.items()):
            benchmark = self.benchmarks[name]
            logger.info(f"  {name:14}: ${value:>12,.2f} ({benchmark.total_return:+.2%})")
        
        logger.info("")
        logger.info("Trades This Session:")
        logger.info(f"  Model (V2):   {session.model_trades}")
        if self.enable_llm:
            logger.info(f"  LLM-Enhanced: {session.llm_trades}")
        
        if session.model_decision:
            logger.info("")
            logger.info(f"Model Reasoning: {session.model_decision.reasoning}")
        
        if session.llm_decision and session.llm_decision.risk_assessment:
            logger.info("")
            logger.info(f"LLM Risk Assessment: {session.llm_decision.risk_assessment}")
    
    def get_performance_summary(self) -> pd.DataFrame:
        """Get performance summary across all portfolios."""
        data = []
        
        # Model portfolio
        if self.model_portfolio and self.model_portfolio.snapshots:
            data.append({
                "portfolio": "Model (V2)",
                "initial_value": self.initial_capital,
                "current_value": self.model_portfolio.total_value,
                "total_return": self.model_portfolio.total_return,
                "num_trades": len(self.model_portfolio.trades),
                "num_days": len(self.model_portfolio.snapshots),
            })
        
        # LLM portfolio (optional)
        if self.llm_portfolio and self.llm_portfolio.snapshots:
            data.append({
                "portfolio": "LLM-Enhanced",
                "initial_value": self.initial_capital,
                "current_value": self.llm_portfolio.total_value,
                "total_return": self.llm_portfolio.total_return,
                "num_trades": len(self.llm_portfolio.trades),
                "num_days": len(self.llm_portfolio.snapshots),
            })
        
        # Benchmarks
        for name, benchmark in self.benchmarks.items():
            if benchmark.portfolio.snapshots:
                data.append({
                    "portfolio": f"Benchmark: {name}",
                    "initial_value": self.initial_capital,
                    "current_value": benchmark.total_value,
                    "total_return": benchmark.total_return,
                    "num_trades": len(benchmark.portfolio.trades),
                    "num_days": len(benchmark.portfolio.snapshots),
                })
        
        return pd.DataFrame(data)
    
    def reset(self) -> None:
        """Reset all portfolios and state."""
        import shutil
        
        if self.state_dir.exists():
            shutil.rmtree(self.state_dir)
            self.state_dir.mkdir(parents=True, exist_ok=True)
        
        self.model_portfolio = None
        self.llm_portfolio = None
        self.benchmarks = {}
        self.sessions = []
        
        logger.info("Paper trading state reset")


def create_paper_trading_engine(
    config_path: str = "config/tuned.yaml",
    initial_capital: float = 100000.0,
    llm_provider: str = "openai",
    enable_llm: bool = False,
) -> PaperTradingEngine:
    """
    Factory function to create paper trading engine.
    
    Args:
        config_path: Path to strategy config.
        initial_capital: Starting capital.
        llm_provider: LLM provider for enhanced strategy.
        enable_llm: Whether to run LLM-enhanced portfolio.
        
    Returns:
        Configured PaperTradingEngine.
    """
    from src.config import load_config
    
    config = load_config(config_path)
    tickers = config.universe.tickers
    
    return PaperTradingEngine(
        tickers=tickers,
        initial_capital=initial_capital,
        config_path=config_path,
        llm_provider=llm_provider,
        enable_llm=enable_llm,
    )
