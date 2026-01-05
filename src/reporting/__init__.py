"""
Reporting module for tearsheet generation and visualization.

Contains:
- Tearsheet generator (HTML + PNG charts)
- Plot helpers for standard performance charts
"""

from src.reporting.plots import (
    plot_equity_curve,
    plot_drawdown,
    plot_rolling_vol,
    plot_rolling_sharpe,
    plot_returns_histogram,
    plot_turnover,
    plot_exposures,
    plot_realized_vs_target_vol,
    plot_ensemble_weights,
    plot_constraint_frequency,
)
from src.reporting.tearsheet import TearsheetGenerator, generate_tearsheet

__all__ = [
    "TearsheetGenerator",
    "generate_tearsheet",
    "plot_equity_curve",
    "plot_drawdown",
    "plot_rolling_vol",
    "plot_rolling_sharpe",
    "plot_returns_histogram",
    "plot_turnover",
    "plot_exposures",
    "plot_realized_vs_target_vol",
    "plot_ensemble_weights",
    "plot_constraint_frequency",
]
