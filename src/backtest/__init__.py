"""
Backtest module for portfolio strategy evaluation.

Contains the walk-forward backtest engine and metrics calculator.

V2 adds proper train/val splits and sigma calibration.
"""

from src.backtest.benchmarks import (
    BenchmarkResult,
    BenchmarkStrategy,
    EqualWeightBenchmark,
    RiskParitySimpleBenchmark,
    SixtyFortyBenchmark,
    create_benchmark,
    run_all_benchmarks,
)
from src.backtest.engine import BacktestEngine, BacktestResult
from src.backtest.engine_v2 import BacktestEngineV2, BacktestResultV2, RebalanceRecord
from src.backtest.metrics import MetricsCalculator

__all__ = [
    "BacktestEngine",
    "BacktestResult",
    "BacktestEngineV2",
    "BacktestResultV2",
    "RebalanceRecord",
    "MetricsCalculator",
    "BenchmarkResult",
    "BenchmarkStrategy",
    "EqualWeightBenchmark",
    "SixtyFortyBenchmark",
    "RiskParitySimpleBenchmark",
    "create_benchmark",
    "run_all_benchmarks",
]
