"""
Performance metrics calculator.

Computes various risk and return metrics for backtested portfolios.
"""

from typing import Any

import numpy as np
import pandas as pd


class MetricsCalculator:
    """
    Calculator for portfolio performance metrics.
    
    Metrics computed:
    - Total return
    - Annualized return
    - Volatility (annualized)
    - Sharpe ratio
    - Sortino ratio
    - Maximum drawdown
    - Calmar ratio
    - Average turnover
    - Hit rate (% positive returns)
    """
    
    def __init__(self, risk_free_rate: float = 0.0) -> None:
        """
        Initialize the calculator.
        
        Args:
            risk_free_rate: Annualized risk-free rate (default 0).
        """
        self.risk_free_rate = risk_free_rate
    
    def calculate_all(
        self,
        returns: pd.Series,
        weights: pd.DataFrame | None = None,
    ) -> dict[str, float]:
        """
        Calculate all performance metrics.
        
        Args:
            returns: Portfolio returns series.
            weights: Portfolio weights DataFrame (for turnover).
            
        Returns:
            Dictionary of metrics.
        """
        returns = returns.dropna()
        
        if len(returns) == 0:
            return self._empty_metrics()
        
        metrics = {}
        
        # Return metrics
        metrics["total_return"] = self.total_return(returns)
        metrics["annualized_return"] = self.annualized_return(returns)
        
        # Risk metrics
        metrics["volatility"] = self.volatility(returns)
        metrics["downside_volatility"] = self.downside_volatility(returns)
        metrics["max_drawdown"] = self.max_drawdown(returns)
        
        # Risk-adjusted metrics
        metrics["sharpe_ratio"] = self.sharpe_ratio(returns)
        metrics["sortino_ratio"] = self.sortino_ratio(returns)
        metrics["calmar_ratio"] = self.calmar_ratio(returns)
        
        # Other metrics
        metrics["hit_rate"] = self.hit_rate(returns)
        metrics["avg_return"] = returns.mean()
        metrics["skewness"] = returns.skew()
        metrics["kurtosis"] = returns.kurtosis()
        
        # Turnover (if weights provided)
        if weights is not None and len(weights) > 1:
            metrics["avg_turnover"] = self.average_turnover(weights)
            metrics["max_turnover"] = self.max_turnover(weights)
        
        # Period info
        metrics["n_periods"] = len(returns)
        
        return metrics
    
    def total_return(self, returns: pd.Series) -> float:
        """Compute total cumulative return."""
        return (1 + returns).prod() - 1
    
    def annualized_return(
        self,
        returns: pd.Series,
        periods_per_year: int = 52,
    ) -> float:
        """Compute annualized return."""
        total = self.total_return(returns)
        n_periods = len(returns)
        
        if n_periods == 0:
            return 0.0
        
        return (1 + total) ** (periods_per_year / n_periods) - 1
    
    def volatility(
        self,
        returns: pd.Series,
        periods_per_year: int = 52,
    ) -> float:
        """Compute annualized volatility."""
        return returns.std() * np.sqrt(periods_per_year)
    
    def downside_volatility(
        self,
        returns: pd.Series,
        threshold: float = 0.0,
        periods_per_year: int = 52,
    ) -> float:
        """Compute annualized downside volatility."""
        downside = returns[returns < threshold]
        
        if len(downside) == 0:
            return 0.0
        
        return downside.std() * np.sqrt(periods_per_year)
    
    def sharpe_ratio(
        self,
        returns: pd.Series,
        periods_per_year: int = 52,
        min_vol: float = 0.01,
    ) -> float:
        """Compute Sharpe ratio.
        
        Args:
            returns: Period returns.
            periods_per_year: Annualization factor.
            min_vol: Minimum annualized vol floor (default 1%) to prevent
                     extreme Sharpe values when volatility is near zero.
        """
        ann_return = self.annualized_return(returns, periods_per_year)
        ann_vol = self.volatility(returns, periods_per_year)
        
        if ann_vol == 0:
            return 0.0
        
        # Floor volatility to prevent astronomical Sharpe from near-zero vol
        ann_vol = max(ann_vol, min_vol)
        
        return (ann_return - self.risk_free_rate) / ann_vol
    
    def sortino_ratio(
        self,
        returns: pd.Series,
        periods_per_year: int = 52,
        min_vol: float = 0.01,
    ) -> float:
        """Compute Sortino ratio.
        
        Args:
            returns: Period returns.
            periods_per_year: Annualization factor.
            min_vol: Minimum downside vol floor (default 1%).
        """
        ann_return = self.annualized_return(returns, periods_per_year)
        downside_vol = self.downside_volatility(returns, 0, periods_per_year)
        
        if downside_vol == 0:
            return 0.0
        
        # Floor downside volatility to prevent extreme Sortino values
        downside_vol = max(downside_vol, min_vol)
        
        return (ann_return - self.risk_free_rate) / downside_vol
    
    def max_drawdown(self, returns: pd.Series) -> float:
        """Compute maximum drawdown."""
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.cummax()
        drawdown = (cumulative - running_max) / running_max
        
        return drawdown.min()
    
    def calmar_ratio(
        self,
        returns: pd.Series,
        periods_per_year: int = 52,
    ) -> float:
        """Compute Calmar ratio (return / max drawdown)."""
        ann_return = self.annualized_return(returns, periods_per_year)
        mdd = self.max_drawdown(returns)
        
        if mdd == 0:
            return 0.0
        
        return ann_return / abs(mdd)
    
    def hit_rate(self, returns: pd.Series) -> float:
        """Compute hit rate (% of positive returns)."""
        if len(returns) == 0:
            return 0.0
        
        return (returns > 0).mean()
    
    def average_turnover(self, weights: pd.DataFrame) -> float:
        """Compute average turnover from weights."""
        if len(weights) < 2:
            return 0.0
        
        weight_changes = weights.diff().abs()
        turnover_per_period = weight_changes.sum(axis=1)
        
        return turnover_per_period.mean()
    
    def max_turnover(self, weights: pd.DataFrame) -> float:
        """Compute maximum turnover from weights."""
        if len(weights) < 2:
            return 0.0
        
        weight_changes = weights.diff().abs()
        turnover_per_period = weight_changes.sum(axis=1)
        
        return turnover_per_period.max()
    
    def _empty_metrics(self) -> dict[str, float]:
        """Return empty metrics for edge cases."""
        return {
            "total_return": 0.0,
            "annualized_return": 0.0,
            "volatility": 0.0,
            "downside_volatility": 0.0,
            "max_drawdown": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "calmar_ratio": 0.0,
            "hit_rate": 0.0,
            "avg_return": 0.0,
            "skewness": 0.0,
            "kurtosis": 0.0,
            "n_periods": 0,
        }
    
    def calculate_model_metrics(
        self,
        predictions: pd.Series,
        actuals: pd.Series,
    ) -> dict[str, float]:
        """
        Calculate model prediction metrics.
        
        Args:
            predictions: Predicted returns.
            actuals: Actual returns.
            
        Returns:
            Dictionary with prediction metrics.
        """
        # Align
        common_idx = predictions.index.intersection(actuals.index)
        pred = predictions.loc[common_idx]
        actual = actuals.loc[common_idx]
        
        if len(pred) == 0:
            return {
                "directional_accuracy": 0.0,
                "mae": 0.0,
                "rmse": 0.0,
                "ic": 0.0,
                "spearman": 0.0,
            }
        
        # Directional accuracy
        dir_acc = (np.sign(pred) == np.sign(actual)).mean()
        
        # MAE and RMSE
        errors = pred - actual
        mae = np.abs(errors).mean()
        rmse = np.sqrt((errors ** 2).mean())
        
        # Information Coefficient (Pearson correlation)
        ic = pred.corr(actual)
        
        # Spearman rank correlation
        spearman = pred.corr(actual, method="spearman")
        
        return {
            "directional_accuracy": dir_acc,
            "mae": mae,
            "rmse": rmse,
            "ic": ic if not np.isnan(ic) else 0.0,
            "spearman": spearman if not np.isnan(spearman) else 0.0,
        }
