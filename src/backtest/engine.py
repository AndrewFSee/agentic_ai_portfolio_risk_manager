"""
Walk-forward backtest engine.

Implements the main backtest loop with proper time alignment
to prevent lookahead bias.
"""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from src.config import Settings
from src.data import DataPreprocessor, FeatureEngine
from src.signals import SignalEngine, SignalOutput
from src.risk import CovarianceEstimator, StressTester
from src.optimizer import PortfolioOptimizer, OptimizationResult
from src.backtest.metrics import MetricsCalculator
from src.sanity import (
    SignalSanityChecker,
    OptimizerSanityChecker,
    StressSanityChecker,
    RebalanceDiagnostics,
)


@dataclass
class BacktestResult:
    """
    Complete backtest results.
    
    Attributes:
        weights_history: DataFrame of weights over time.
        returns_history: DataFrame of portfolio returns.
        metrics: Dictionary of performance metrics.
        signals_history: List of signals per rebalance.
        optimization_history: List of optimization results.
        constraint_violations: List of any constraint violations.
    """
    weights_history: pd.DataFrame
    returns_history: pd.DataFrame
    metrics: dict[str, float]
    signals_history: list[SignalOutput] = field(default_factory=list)
    optimization_history: list[OptimizationResult] = field(default_factory=list)
    constraint_violations: list[dict[str, Any]] = field(default_factory=list)
    diagnostics: list[RebalanceDiagnostics] = field(default_factory=list)
    fallback_count: int = 0
    stress_scaled_count: int = 0
    
    def summary(self) -> str:
        """Generate a summary string."""
        lines = [
            "=" * 60,
            "BACKTEST SUMMARY",
            "=" * 60,
            f"Period: {self.weights_history.index.min()} to {self.weights_history.index.max()}",
            f"Rebalances: {len(self.weights_history)}",
            "",
            "Performance Metrics:",
        ]
        
        for name, value in self.metrics.items():
            if "return" in name.lower() or "drawdown" in name.lower():
                lines.append(f"  {name}: {value:.2%}")
            elif "ratio" in name.lower():
                lines.append(f"  {name}: {value:.3f}")
            else:
                lines.append(f"  {name}: {value:.4f}")
        
        lines.append("")
        lines.append(f"Constraint Violations: {len(self.constraint_violations)}")
        lines.append("=" * 60)
        
        return "\n".join(lines)


class BacktestEngine:
    """
    Walk-forward backtest engine for portfolio strategies.
    
    Implements a weekly rebalancing loop with:
    1. Data retrieval up to rebalance date (no lookahead)
    2. Model training/updating
    3. Signal generation
    4. Covariance estimation
    5. Portfolio optimization
    6. Stress testing and repair
    7. Performance tracking
    
    Attributes:
        settings: Full configuration.
        preprocessor: Data preprocessor.
        feature_engine: Feature generator.
        signal_engine: Signal orchestrator.
        cov_estimator: Covariance estimator.
        stress_tester: Stress testing.
        optimizer: Portfolio optimizer.
        metrics_calc: Metrics calculator.
    """
    
    def __init__(
        self,
        settings: Settings,
        preprocessor: DataPreprocessor,
        feature_engine: FeatureEngine,
    ) -> None:
        """
        Initialize the backtest engine.
        
        Args:
            settings: Full configuration.
            preprocessor: Data preprocessor.
            feature_engine: Feature generator.
        """
        self.settings = settings
        self.preprocessor = preprocessor
        self.feature_engine = feature_engine
        self.tickers = settings.universe.tickers
        
        # Initialize components
        self.signal_engine = SignalEngine(settings, feature_engine)
        self.cov_estimator = CovarianceEstimator(settings.risk)
        self.stress_tester = StressTester(settings.stress_testing, settings.constraints)
        self.optimizer = PortfolioOptimizer(settings)
        self.metrics_calc = MetricsCalculator()
    
    def run(
        self,
        start_date: pd.Timestamp | None = None,
        end_date: pd.Timestamp | None = None,
        quick: bool = False,
    ) -> BacktestResult:
        """
        Run the backtest.
        
        Args:
            start_date: Backtest start date (None = use config).
            end_date: Backtest end date (None = use all data).
            quick: If True, use last year only.
            
        Returns:
            BacktestResult with all history and metrics.
        """
        logger.info("Starting backtest...")
        
        # Load processed data
        prices, returns = self.preprocessor.load_processed()
        
        # Compute features
        features = self.feature_engine.compute_features(returns, prices)
        target = self.feature_engine.compute_target(returns, horizon=1)
        
        # Align data
        common_idx = features.index.intersection(target.dropna().index)
        features = features.loc[common_idx]
        target = target.loc[common_idx]
        returns = returns.loc[common_idx]
        prices = prices.loc[common_idx]  # Align prices too (for Kalman)
        
        logger.info(f"Data range: {returns.index.min()} to {returns.index.max()}")
        logger.info(f"Total periods: {len(returns)}")
        
        # Determine rebalance dates
        if quick:
            # Last 52 weeks
            rebalance_dates = returns.index[-52:]
        else:
            # Get train/val/test splits
            splits = self.preprocessor.get_train_val_test_split(
                train_ratio=self.settings.evaluation.train_ratio,
                val_ratio=self.settings.evaluation.val_ratio,
            )
            
            # Start backtest from validation period
            val_start = splits["val"][0]
            rebalance_dates = returns.loc[val_start:].index
        
        if start_date is not None:
            rebalance_dates = rebalance_dates[rebalance_dates >= start_date]
        if end_date is not None:
            rebalance_dates = rebalance_dates[rebalance_dates <= end_date]
        
        # Minimum training period
        min_train = self.settings.evaluation.min_train_periods
        first_valid_idx = min_train
        
        if len(rebalance_dates) <= first_valid_idx:
            raise ValueError(
                f"Insufficient data for backtest: {len(rebalance_dates)} periods, "
                f"need at least {first_valid_idx}"
            )
        
        # Initialize tracking
        weights_history: list[dict[str, float]] = []
        weights_dates: list[pd.Timestamp] = []
        portfolio_returns: list[float] = []
        signals_history: list[SignalOutput] = []
        optimization_history: list[OptimizationResult] = []
        constraint_violations: list[dict[str, Any]] = []
        diagnostics_history: list[RebalanceDiagnostics] = []
        
        prev_weights: np.ndarray | None = None
        retrain_counter = 0
        retrain_freq = self.settings.evaluation.retrain_frequency
        fallback_count = 0
        stress_scaled_count = 0
        
        # Generate stress scenarios from full history
        self.stress_tester.generate_scenarios(returns)
        scenario_returns = self.stress_tester.get_scenario_matrix(self.tickers)
        
        logger.info(f"Running backtest over {len(rebalance_dates)} periods...")
        
        for i, rebalance_date in enumerate(rebalance_dates):
            # Skip initial warmup period
            train_end_idx = returns.index.get_loc(rebalance_date)
            if train_end_idx < min_train:
                continue
            
            # Get data up to rebalance date (NO LOOKAHEAD)
            returns_train = returns.iloc[:train_end_idx + 1]
            features_train = features.iloc[:train_end_idx + 1]
            prices_train = prices.iloc[:train_end_idx + 1]  # Prices for Kalman
            target_train = target.iloc[:train_end_idx]  # Target excludes current (it's the next return)
            
            # Retrain models if needed
            if retrain_freq > 0 and retrain_counter % retrain_freq == 0:
                logger.debug(f"Retraining models at {rebalance_date}")
                self.signal_engine.fit(features_train, target_train, returns_train, prices_train)
            retrain_counter += 1
            
            # Ensure signal engine is fitted
            if not self.signal_engine.is_fitted:
                self.signal_engine.fit(features_train, target_train, returns_train, prices_train)
            
            # Generate signals
            signals = self.signal_engine.generate_signals(features_train, rebalance_date)
            signals_history.append(signals)
            
            # --- SIGNAL SANITY CHECKS ---
            mu_arr, sigma_arr = signals.to_arrays(self.tickers)
            SignalSanityChecker.run_all(mu_arr, sigma_arr, raise_on_fail=False)
            SignalSanityChecker.log_signal_stats(mu_arr, sigma_arr, str(rebalance_date.date()))
            
            # Estimate covariance
            Sigma = self.cov_estimator.estimate(returns_train, rebalance_date)
            
            # Optimize portfolio
            opt_result = self.optimizer.optimize(
                signals=signals,
                Sigma=Sigma,
                prev_weights=prev_weights,
                scenario_returns=scenario_returns,
            )
            optimization_history.append(opt_result)
            
            # Track fallback usage
            is_fallback = opt_result.diagnostics.get("fallback", False)
            if is_fallback:
                fallback_count += 1
                logger.warning(f"Fallback used at {rebalance_date}")
            
            # Get weights array
            new_weights = opt_result.to_array(self.tickers)
            original_weights = new_weights.copy()  # For stress repair logging
            
            # Stress test and repair if needed
            stress_result = self.stress_tester.test_portfolio(new_weights, self.tickers)
            stress_scaled = False
            
            # --- STRESS SANITY CHECK ---
            StressSanityChecker.check_stress_test_ran(len(stress_result.portfolio_returns))
            
            if not stress_result.passes_floor:
                logger.warning(
                    f"Stress test failed at {rebalance_date}: "
                    f"worst={stress_result.worst_return:.2%}"
                )
                new_weights, repair_success = self.stress_tester.repair_portfolio(
                    new_weights, self.tickers
                )
                stress_scaled = True
                stress_scaled_count += 1
                
                # Log original vs repaired weights
                StressSanityChecker.log_repair(original_weights, new_weights, self.tickers)
                
                if not repair_success:
                    constraint_violations.append({
                        "date": rebalance_date,
                        "type": "stress_test",
                        "worst_return": stress_result.worst_return,
                    })
            
            # Check all constraints
            constraint_status = self.optimizer.constraint_builder.check_constraint_satisfaction(
                weights=new_weights,
                Sigma=Sigma,
                prev_weights=prev_weights,
                scenario_returns=scenario_returns,
            )
            
            # --- OPTIMIZER SANITY CHECKS ---
            OptimizerSanityChecker.run_all(
                weights=new_weights,
                Sigma=Sigma,
                config=self.settings.constraints,
                prev_weights=prev_weights,
                raise_on_fail=False,  # Log warnings but don't crash
            )
            
            for name, status in constraint_status.items():
                if not status.get("satisfied", True):
                    constraint_violations.append({
                        "date": rebalance_date,
                        "type": name,
                        **status,
                    })
            
            # Record weights
            weights_dict = dict(zip(self.tickers, new_weights))
            weights_history.append(weights_dict)
            weights_dates.append(rebalance_date)
            
            # Compute expected return and vol from signals
            mu_arr, sigma_arr = signals.to_arrays(self.tickers)
            expected_return = float(np.dot(new_weights, mu_arr))
            expected_vol = float(np.sqrt(new_weights @ Sigma @ new_weights) * np.sqrt(52))  # Annualized
            gross_leverage = float(np.sum(np.abs(new_weights)))
            
            # Compute realized return for next period (if available)
            realized_return: float | None = None
            if train_end_idx + 1 < len(returns):
                next_returns = returns.iloc[train_end_idx + 1]
                portfolio_ret = np.sum(new_weights * next_returns.values)
                portfolio_returns.append(portfolio_ret)
                realized_return = float(portfolio_ret)
            
            # --- CREATE DIAGNOSTIC RECORD ---
            diag = RebalanceDiagnostics(
                date=str(rebalance_date.date()),
                weights=weights_dict,
                expected_return=expected_return,
                expected_vol=expected_vol,
                realized_return=realized_return,
                realized_vol=None,  # Computed later from rolling window
                gross_leverage=gross_leverage,
                max_stress_loss=float(stress_result.worst_return),
                fallback_used=is_fallback,
                stress_scaled=stress_scaled,
            )
            diagnostics_history.append(diag)
            diag.log_summary()
            
            # Update previous weights
            prev_weights = new_weights
            
            # Progress logging
            if (i + 1) % 50 == 0:
                logger.info(f"Processed {i + 1}/{len(rebalance_dates)} periods")
        
        # Create results DataFrames
        weights_df = pd.DataFrame(weights_history, index=weights_dates)
        
        # Align returns (portfolio returns are for period AFTER the rebalance)
        if len(portfolio_returns) < len(weights_df):
            # Last period has no realized return yet
            portfolio_returns.append(np.nan)
        
        returns_df = pd.DataFrame({
            "portfolio": portfolio_returns,
        }, index=weights_dates)
        
        # Add asset returns for reference
        for ticker in self.tickers:
            asset_rets = []
            for date in weights_dates:
                idx = returns.index.get_loc(date)
                if idx + 1 < len(returns):
                    asset_rets.append(returns[ticker].iloc[idx + 1])
                else:
                    asset_rets.append(np.nan)
            returns_df[ticker] = asset_rets
        
        # Calculate metrics
        metrics = self.metrics_calc.calculate_all(
            returns_df["portfolio"].dropna(),
            weights_df,
        )
        
        result = BacktestResult(
            weights_history=weights_df,
            returns_history=returns_df,
            metrics=metrics,
            signals_history=signals_history,
            optimization_history=optimization_history,
            constraint_violations=constraint_violations,
            diagnostics=diagnostics_history,
            fallback_count=fallback_count,
            stress_scaled_count=stress_scaled_count,
        )
        
        logger.info(f"Backtest complete!")
        logger.info(f"Sharpe Ratio: {metrics.get('sharpe_ratio', 0):.3f}")
        logger.info(f"Total Return: {metrics.get('total_return', 0):.2%}")
        logger.info(f"Max Drawdown: {metrics.get('max_drawdown', 0):.2%}")
        logger.info(f"Constraint Violations: {len(constraint_violations)}")
        logger.info(f"Fallback used: {fallback_count} times")
        logger.info(f"Stress scaled: {stress_scaled_count} times")
        
        return result
