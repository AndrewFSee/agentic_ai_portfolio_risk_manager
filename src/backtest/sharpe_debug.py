"""Sharpe debugging instrumentation for BacktestEngineV2.

This module provides structured per-rebalance diagnostic logging and summary
artifacts to help diagnose low Sharpe ratio issues.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import json
import numpy as np
import pandas as pd
from loguru import logger


@dataclass
class SharpeDebugRecord:
    """
    Per-rebalance diagnostic record for Sharpe debugging.
    
    Captures all information needed to understand why portfolio returns
    may differ from expectations or underperform equal-weight.
    """
    # Dates
    date: pd.Timestamp
    next_date: pd.Timestamp | None
    
    # Portfolio state
    weights: dict[str, float]
    mu: dict[str, float]  # Expected returns by asset
    sigma: dict[str, float]  # Volatility by asset
    
    # Realized returns
    realized_asset_returns: dict[str, float] | None
    portfolio_return: float | None
    equal_weight_return: float | None
    
    # Top contributor analysis
    mu_top_asset: str | None  # Asset with highest expected return
    mu_top_asset_return: float | None  # Realized return of top mu asset
    top_contributors: list[tuple[str, float]] = field(default_factory=list)  # Top 3 by |w*r|
    
    # Constraint state
    binding_constraints: list[str] = field(default_factory=list)
    
    # Optimization state
    turnover: float = 0.0
    ex_ante_vol: float = 0.0
    solver_status: str = "unknown"
    used_fallback: bool = False
    turnover_slack_used: float = 0.0
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to flat dictionary for DataFrame/CSV."""
        return {
            "date": self.date,
            "next_date": self.next_date,
            "portfolio_return": self.portfolio_return,
            "equal_weight_return": self.equal_weight_return,
            "mu_top_asset": self.mu_top_asset,
            "mu_top_asset_return": self.mu_top_asset_return,
            "turnover": self.turnover,
            "ex_ante_vol": self.ex_ante_vol,
            "solver_status": self.solver_status,
            "used_fallback": self.used_fallback,
            "turnover_slack_used": self.turnover_slack_used,
            # JSON-serialized columns
            "weights": json.dumps(self.weights),
            "mu": json.dumps(self.mu),
            "sigma": json.dumps(self.sigma),
            "realized_asset_returns": json.dumps(self.realized_asset_returns) if self.realized_asset_returns else None,
            "top_contributors": json.dumps(self.top_contributors),
            "binding_constraints": json.dumps(self.binding_constraints),
        }


def write_sharpe_debug_csv(
    records: list[SharpeDebugRecord],
    output_path: Path,
) -> None:
    """
    Write SharpeDebugRecords to CSV file.
    
    Args:
        records: List of SharpeDebugRecord objects.
        output_path: Path to output CSV file.
    """
    if not records:
        logger.warning("No Sharpe debug records to write")
        return
    
    # Ensure parent directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert to DataFrame
    rows = [r.to_dict() for r in records]
    df = pd.DataFrame(rows)
    
    # Write CSV
    df.to_csv(output_path, index=False)
    logger.info(f"Wrote {len(records)} Sharpe debug records to {output_path}")


def compute_sharpe_debug_summary(records: list[SharpeDebugRecord]) -> dict[str, Any]:
    """
    Compute summary statistics from Sharpe debug records.
    
    Returns a dict with:
        - underperformance_fraction: Fraction of weeks where portfolio < equal-weight
        - avg_return_vol_binding: Average return when volatility constraint is binding
        - avg_return_vol_not_binding: Average return when volatility is not binding
        - avg_return_turnover_binding: Average return when turnover is binding
        - avg_return_turnover_not_binding: Average return when turnover is not binding
        - turnover_return_correlation: Correlation between turnover and next-week return
    """
    if not records:
        return {}
    
    # Filter to records with realized returns
    valid_records = [r for r in records if r.portfolio_return is not None and r.equal_weight_return is not None]
    
    if not valid_records:
        return {"warning": "No records with realized returns"}
    
    # Fraction underperforming equal-weight
    underperforming = sum(
        1 for r in valid_records
        if r.portfolio_return is not None and r.equal_weight_return is not None
        and r.portfolio_return < r.equal_weight_return
    )
    underperformance_fraction = underperforming / len(valid_records) if valid_records else 0.0
    
    # Split by volatility binding
    vol_binding = [r for r in valid_records if "volatility" in r.binding_constraints]
    vol_not_binding = [r for r in valid_records if "volatility" not in r.binding_constraints]
    
    avg_return_vol_binding = np.mean([r.portfolio_return for r in vol_binding]) if vol_binding else None
    avg_return_vol_not_binding = np.mean([r.portfolio_return for r in vol_not_binding]) if vol_not_binding else None
    
    # Split by turnover binding
    turnover_binding = [r for r in valid_records if "turnover" in r.binding_constraints]
    turnover_not_binding = [r for r in valid_records if "turnover" not in r.binding_constraints]
    
    avg_return_turnover_binding = np.mean([r.portfolio_return for r in turnover_binding]) if turnover_binding else None
    avg_return_turnover_not_binding = np.mean([r.portfolio_return for r in turnover_not_binding]) if turnover_not_binding else None
    
    # Turnover-return correlation
    turnovers = [r.turnover for r in valid_records]
    returns = [r.portfolio_return for r in valid_records]
    
    if len(turnovers) > 2 and np.std(turnovers) > 1e-9 and np.std(returns) > 1e-9:
        turnover_return_corr = float(np.corrcoef(turnovers, returns)[0, 1])
    else:
        turnover_return_corr = None
    
    return {
        "underperformance_fraction": underperformance_fraction,
        "n_weeks_underperforming": underperforming,
        "n_weeks_total": len(valid_records),
        "avg_return_vol_binding": avg_return_vol_binding,
        "avg_return_vol_not_binding": avg_return_vol_not_binding,
        "n_weeks_vol_binding": len(vol_binding),
        "n_weeks_vol_not_binding": len(vol_not_binding),
        "avg_return_turnover_binding": avg_return_turnover_binding,
        "avg_return_turnover_not_binding": avg_return_turnover_not_binding,
        "n_weeks_turnover_binding": len(turnover_binding),
        "n_weeks_turnover_not_binding": len(turnover_not_binding),
        "turnover_return_correlation": turnover_return_corr,
    }


def log_sharpe_debug_summary(summary: dict[str, Any]) -> None:
    """Log a concise Sharpe debug summary."""
    if not summary:
        return
    
    if "warning" in summary:
        logger.warning(f"Sharpe debug: {summary['warning']}")
        return
    
    upf = summary.get("underperformance_fraction", 0)
    n_under = summary.get("n_weeks_underperforming", 0)
    n_total = summary.get("n_weeks_total", 0)
    
    logger.info(
        f"Sharpe Debug Summary: "
        f"underperformed EW {n_under}/{n_total} weeks ({upf:.1%})"
    )
    
    # Volatility binding impact
    avg_vol_bind = summary.get("avg_return_vol_binding")
    avg_vol_no_bind = summary.get("avg_return_vol_not_binding")
    n_vol_bind = summary.get("n_weeks_vol_binding", 0)
    
    if avg_vol_bind is not None and avg_vol_no_bind is not None:
        logger.info(
            f"  Vol binding impact: {avg_vol_bind:.4f} (n={n_vol_bind}) vs "
            f"{avg_vol_no_bind:.4f} (not binding)"
        )
    
    # Turnover binding impact
    avg_to_bind = summary.get("avg_return_turnover_binding")
    avg_to_no_bind = summary.get("avg_return_turnover_not_binding")
    n_to_bind = summary.get("n_weeks_turnover_binding", 0)
    
    if avg_to_bind is not None and avg_to_no_bind is not None:
        logger.info(
            f"  Turnover binding impact: {avg_to_bind:.4f} (n={n_to_bind}) vs "
            f"{avg_to_no_bind:.4f} (not binding)"
        )
    
    # Turnover-return correlation
    corr = summary.get("turnover_return_correlation")
    if corr is not None:
        logger.info(f"  Turnover-return correlation: {corr:.3f}")
