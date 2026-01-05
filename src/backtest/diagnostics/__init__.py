"""
Backtest diagnostics module.

Provides tools for analyzing and explaining backtest performance.
"""

from src.backtest.diagnostics.low_sharpe import (
    DiagnosticsConfig,
    run_low_sharpe_diagnostics,
)

__all__ = [
    "DiagnosticsConfig",
    "run_low_sharpe_diagnostics",
]
