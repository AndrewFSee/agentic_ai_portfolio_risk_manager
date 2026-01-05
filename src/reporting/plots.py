"""
Plot helpers for tearsheet generation.

All functions return matplotlib Figure objects for embedding in HTML or saving as PNG.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Use non-interactive backend for server-side rendering
plt.switch_backend("Agg")

# Style configuration
FIGSIZE = (10, 5)
FIGSIZE_SMALL = (8, 4)
FIGSIZE_WIDE = (12, 5)
DPI = 100
STYLE = "seaborn-v0_8-whitegrid"

try:
    plt.style.use(STYLE)
except OSError:
    plt.style.use("ggplot")


def _compute_equity_curve(returns: pd.Series) -> pd.Series:
    """Compute cumulative equity curve from returns."""
    return (1 + returns).cumprod()


def _compute_drawdown(equity: pd.Series) -> pd.Series:
    """Compute drawdown from equity curve."""
    peak = equity.expanding().max()
    return (equity - peak) / peak


def _compute_rolling_vol(returns: pd.Series, window: int = 12) -> pd.Series:
    """Compute rolling annualized volatility."""
    return returns.rolling(window=window).std() * np.sqrt(52)


def _compute_rolling_sharpe(
    returns: pd.Series,
    window: int = 26,
    risk_free: float = 0.0,
) -> pd.Series:
    """Compute rolling Sharpe ratio (annualized)."""
    excess = returns - risk_free / 52
    rolling_mean = excess.rolling(window=window).mean() * 52
    rolling_vol = returns.rolling(window=window).std() * np.sqrt(52)
    return rolling_mean / rolling_vol.replace(0, np.nan)


def plot_equity_curve(
    returns: pd.Series,
    benchmark_returns: dict[str, pd.Series] | None = None,
    title: str = "Equity Curve",
) -> plt.Figure:
    """
    Plot cumulative equity curves.
    
    Args:
        returns: Strategy returns series.
        benchmark_returns: Optional dict of benchmark returns.
        title: Plot title.
        
    Returns:
        Matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE)
    
    equity = _compute_equity_curve(returns)
    ax.plot(equity.index, equity.values, label="Strategy", linewidth=2, color="blue")
    
    if benchmark_returns:
        colors = ["gray", "orange", "green", "red", "purple"]
        for i, (name, bench_ret) in enumerate(benchmark_returns.items()):
            bench_eq = _compute_equity_curve(bench_ret)
            # Align to same index
            common_idx = equity.index.intersection(bench_eq.index)
            if len(common_idx) > 0:
                ax.plot(
                    common_idx,
                    bench_eq.loc[common_idx].values,
                    label=name,
                    linewidth=1,
                    color=colors[i % len(colors)],
                    alpha=0.7,
                )
    
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return")
    ax.set_title(title)
    ax.legend(loc="upper left")
    ax.axhline(y=1.0, color="black", linestyle="--", alpha=0.3)
    
    fig.tight_layout()
    return fig


def plot_drawdown(
    returns: pd.Series,
    title: str = "Drawdown",
) -> plt.Figure:
    """
    Plot drawdown over time.
    
    Args:
        returns: Strategy returns series.
        title: Plot title.
        
    Returns:
        Matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE)
    
    equity = _compute_equity_curve(returns)
    dd = _compute_drawdown(equity)
    
    ax.fill_between(dd.index, dd.values, 0, color="red", alpha=0.4)
    ax.plot(dd.index, dd.values, color="red", linewidth=1)
    
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown")
    ax.set_title(title)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    
    fig.tight_layout()
    return fig


def plot_rolling_vol(
    returns: pd.Series,
    window: int = 12,
    target_vol: float | None = None,
    title: str = "Rolling 12-Week Volatility",
) -> plt.Figure:
    """
    Plot rolling volatility.
    
    Args:
        returns: Strategy returns series.
        window: Rolling window in weeks.
        target_vol: Optional target volatility line.
        title: Plot title.
        
    Returns:
        Matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE)
    
    rolling_vol = _compute_rolling_vol(returns, window)
    
    ax.plot(rolling_vol.index, rolling_vol.values, color="blue", linewidth=1.5)
    ax.fill_between(rolling_vol.index, 0, rolling_vol.values, alpha=0.3)
    
    if target_vol is not None:
        ax.axhline(y=target_vol, color="red", linestyle="--", label=f"Target ({target_vol:.1%})")
        ax.legend()
    
    ax.set_xlabel("Date")
    ax.set_ylabel("Annualized Volatility")
    ax.set_title(title)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    
    fig.tight_layout()
    return fig


def plot_rolling_sharpe(
    returns: pd.Series,
    window: int = 26,
    title: str = "Rolling 26-Week Sharpe Ratio",
) -> plt.Figure:
    """
    Plot rolling Sharpe ratio.
    
    Args:
        returns: Strategy returns series.
        window: Rolling window in weeks.
        title: Plot title.
        
    Returns:
        Matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE)
    
    rolling_sharpe = _compute_rolling_sharpe(returns, window)
    
    ax.plot(rolling_sharpe.index, rolling_sharpe.values, color="blue", linewidth=1.5)
    ax.fill_between(
        rolling_sharpe.index,
        0,
        rolling_sharpe.values,
        where=rolling_sharpe.values >= 0,
        color="green",
        alpha=0.3,
    )
    ax.fill_between(
        rolling_sharpe.index,
        0,
        rolling_sharpe.values,
        where=rolling_sharpe.values < 0,
        color="red",
        alpha=0.3,
    )
    
    ax.axhline(y=0, color="black", linestyle="-", alpha=0.3)
    ax.axhline(y=1, color="green", linestyle="--", alpha=0.5, label="Sharpe = 1")
    ax.axhline(y=-1, color="red", linestyle="--", alpha=0.5, label="Sharpe = -1")
    
    ax.set_xlabel("Date")
    ax.set_ylabel("Sharpe Ratio")
    ax.set_title(title)
    ax.legend()
    
    fig.tight_layout()
    return fig


def plot_returns_histogram(
    returns: pd.Series,
    bins: int = 50,
    title: str = "Weekly Returns Distribution",
) -> plt.Figure:
    """
    Plot histogram of returns.
    
    Args:
        returns: Strategy returns series.
        bins: Number of histogram bins.
        title: Plot title.
        
    Returns:
        Matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE_SMALL)
    
    ax.hist(returns.dropna().values, bins=bins, color="blue", alpha=0.7, edgecolor="black")
    
    mean_ret = returns.mean()
    ax.axvline(x=mean_ret, color="red", linestyle="--", label=f"Mean: {mean_ret:.2%}")
    ax.axvline(x=0, color="black", linestyle="-", alpha=0.5)
    
    ax.set_xlabel("Weekly Return")
    ax.set_ylabel("Frequency")
    ax.set_title(title)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.1%}"))
    ax.legend()
    
    fig.tight_layout()
    return fig


def plot_turnover(
    turnover: pd.Series,
    title: str = "Portfolio Turnover Over Time",
) -> plt.Figure:
    """
    Plot turnover over time.
    
    Args:
        turnover: Series of turnover values.
        title: Plot title.
        
    Returns:
        Matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE)
    
    ax.bar(turnover.index, turnover.values, color="steelblue", alpha=0.7, width=5)
    
    avg_turnover = turnover.mean()
    ax.axhline(y=avg_turnover, color="red", linestyle="--", label=f"Average: {avg_turnover:.2%}")
    
    ax.set_xlabel("Date")
    ax.set_ylabel("Turnover")
    ax.set_title(title)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.legend()
    
    fig.tight_layout()
    return fig


def plot_exposures(
    gross_exposure: pd.Series,
    net_exposure: pd.Series,
    title: str = "Portfolio Exposures",
) -> plt.Figure:
    """
    Plot gross and net exposure over time.
    
    Args:
        gross_exposure: Series of gross exposure.
        net_exposure: Series of net exposure.
        title: Plot title.
        
    Returns:
        Matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE)
    
    ax.plot(gross_exposure.index, gross_exposure.values, label="Gross", color="blue", linewidth=1.5)
    ax.plot(net_exposure.index, net_exposure.values, label="Net", color="green", linewidth=1.5)
    
    ax.axhline(y=1.0, color="black", linestyle="--", alpha=0.5)
    
    ax.set_xlabel("Date")
    ax.set_ylabel("Exposure")
    ax.set_title(title)
    ax.legend()
    
    fig.tight_layout()
    return fig


def plot_realized_vs_target_vol(
    realized_vol: pd.Series,
    ex_ante_vol: pd.Series | None = None,
    target_vol: float | None = None,
    title: str = "Realized vs Target Volatility",
) -> plt.Figure:
    """
    Plot realized volatility vs ex-ante/target.
    
    Args:
        realized_vol: Rolling realized volatility.
        ex_ante_vol: Optional ex-ante volatility series.
        target_vol: Optional target volatility.
        title: Plot title.
        
    Returns:
        Matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE)
    
    ax.plot(realized_vol.index, realized_vol.values, label="Realized", color="blue", linewidth=1.5)
    
    if ex_ante_vol is not None:
        ax.plot(ex_ante_vol.index, ex_ante_vol.values, label="Ex-Ante", color="orange", linewidth=1.5, alpha=0.7)
    
    if target_vol is not None:
        ax.axhline(y=target_vol, color="red", linestyle="--", label=f"Target ({target_vol:.1%})")
    
    ax.set_xlabel("Date")
    ax.set_ylabel("Annualized Volatility")
    ax.set_title(title)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.legend()
    
    fig.tight_layout()
    return fig


def plot_ensemble_weights(
    weights_df: pd.DataFrame,
    title: str = "Ensemble Model Weights Over Time",
) -> plt.Figure:
    """
    Plot stacked area chart of ensemble weights over time.
    
    Args:
        weights_df: DataFrame with model weights per date.
        title: Plot title.
        
    Returns:
        Matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE)
    
    if len(weights_df) == 0:
        ax.text(0.5, 0.5, "No data available", ha="center", va="center")
        ax.set_title(title)
        return fig
    
    # Normalize to sum to 1
    weights_norm = weights_df.div(weights_df.sum(axis=1), axis=0).fillna(0)
    
    ax.stackplot(
        weights_norm.index,
        [weights_norm[col].values for col in weights_norm.columns],
        labels=weights_norm.columns,
        alpha=0.7,
    )
    
    ax.set_xlabel("Date")
    ax.set_ylabel("Weight")
    ax.set_title(title)
    ax.legend(loc="upper left", ncol=min(len(weights_norm.columns), 4))
    ax.set_ylim(0, 1)
    
    fig.tight_layout()
    return fig


def plot_constraint_frequency(
    binding_freq: dict[str, int],
    n_rebalances: int,
    title: str = "Binding Constraint Frequency",
) -> plt.Figure:
    """
    Plot bar chart of constraint binding frequency.
    
    Args:
        binding_freq: Dictionary of constraint name to count.
        n_rebalances: Total number of rebalances.
        title: Plot title.
        
    Returns:
        Matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE_SMALL)
    
    if not binding_freq:
        ax.text(0.5, 0.5, "No binding constraints", ha="center", va="center")
        ax.set_title(title)
        return fig
    
    # Sort by frequency
    sorted_items = sorted(binding_freq.items(), key=lambda x: -x[1])
    names = [x[0] for x in sorted_items]
    counts = [x[1] for x in sorted_items]
    pcts = [c / n_rebalances * 100 for c in counts]
    
    bars = ax.barh(names, pcts, color="steelblue", alpha=0.7)
    
    # Add count labels
    for bar, count in zip(bars, counts):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2, 
                f"({count})", va="center", fontsize=9)
    
    ax.set_xlabel("% of Rebalances")
    ax.set_title(title)
    ax.invert_yaxis()
    
    fig.tight_layout()
    return fig


# =============================================================================
# Data preparation helpers (for unit testing without plotting)
# =============================================================================


def prepare_equity_data(returns: pd.Series) -> pd.DataFrame:
    """
    Prepare equity curve data for plotting.
    
    Args:
        returns: Strategy returns series.
        
    Returns:
        DataFrame with date, cumulative_return columns.
    """
    equity = _compute_equity_curve(returns)
    return pd.DataFrame({
        "date": equity.index,
        "cumulative_return": equity.values,
    })


def prepare_drawdown_data(returns: pd.Series) -> pd.DataFrame:
    """
    Prepare drawdown data for plotting.
    
    Args:
        returns: Strategy returns series.
        
    Returns:
        DataFrame with date, drawdown columns.
    """
    equity = _compute_equity_curve(returns)
    dd = _compute_drawdown(equity)
    return pd.DataFrame({
        "date": dd.index,
        "drawdown": dd.values,
    })


def prepare_rolling_metrics(
    returns: pd.Series,
    vol_window: int = 12,
    sharpe_window: int = 26,
) -> pd.DataFrame:
    """
    Prepare rolling metrics data.
    
    Args:
        returns: Strategy returns series.
        vol_window: Window for volatility.
        sharpe_window: Window for Sharpe.
        
    Returns:
        DataFrame with rolling vol and Sharpe.
    """
    return pd.DataFrame({
        "date": returns.index,
        "rolling_vol": _compute_rolling_vol(returns, vol_window).values,
        "rolling_sharpe": _compute_rolling_sharpe(returns, sharpe_window).values,
    })


def prepare_exposure_data(weights_df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare exposure data from weights.
    
    Args:
        weights_df: Portfolio weights DataFrame.
        
    Returns:
        DataFrame with gross/net exposure.
    """
    return pd.DataFrame({
        "date": weights_df.index,
        "gross_exposure": weights_df.abs().sum(axis=1).values,
        "net_exposure": weights_df.sum(axis=1).values,
    })


def prepare_turnover_data(weights_df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare turnover data from weights.
    
    Args:
        weights_df: Portfolio weights DataFrame.
        
    Returns:
        DataFrame with turnover.
    """
    turnover = weights_df.diff().abs().sum(axis=1)
    turnover.iloc[0] = weights_df.iloc[0].abs().sum()  # Initial turnover
    return pd.DataFrame({
        "date": turnover.index,
        "turnover": turnover.values,
    })
