"""
Paper Trading Simulation Module.

Provides forward paper trading with:
- Model-only strategy (quantitative signals)
- LLM-enhanced strategy (model + agent recommendations)
- Multiple benchmarks for comparison

Designed to run daily at market open/close.
"""

from src.paper_trading.portfolio import Portfolio, Position, Trade
from src.paper_trading.engine import PaperTradingEngine
from src.paper_trading.benchmarks import (
    BenchmarkPortfolio,
    EqualWeightBenchmark,
    SixtyFortyBenchmark,
    SPYBenchmark,
    RiskParityBenchmark,
)
from src.paper_trading.strategies import (
    TradingStrategy,
    ModelOnlyStrategy,
    LLMEnhancedStrategy,
)

__all__ = [
    # Core
    "Portfolio",
    "Position",
    "Trade",
    "PaperTradingEngine",
    # Benchmarks
    "BenchmarkPortfolio",
    "EqualWeightBenchmark",
    "SixtyFortyBenchmark",
    "SPYBenchmark",
    "RiskParityBenchmark",
    # Strategies
    "TradingStrategy",
    "ModelOnlyStrategy",
    "LLMEnhancedStrategy",
]
