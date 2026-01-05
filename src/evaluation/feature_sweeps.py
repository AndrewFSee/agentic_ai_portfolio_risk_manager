"""
Feature Sweep Evaluation Module.

Provides systematic evaluation of different feature sets to compare
their impact on backtest performance.

Features:
- Aligned data pipeline with demo command for reproducibility
- Run metadata logging (run_metadata.json) for full reproducibility
- Outer holdout validation to prevent feature selection bias
- CLI args for universe, dates to match demo exactly

Usage:
    from src.evaluation.feature_sweeps import FeatureSweepRunner
    
    runner = FeatureSweepRunner(base_config_path="config/default.yaml")
    results = runner.run_sweep(
        feature_sets=["baseline", "kalman_plus", "all"],
        max_rebalances=52,
    )
    runner.save_results(results, output_dir="artifacts")

CLI:
    python -m src.main feature-sweep --sets baseline kalman_plus all -n 52
    
    # With demo-aligned args:
    python -m src.main feature-sweep --universe SPY,QQQ,TLT,GLD --start 2015-01-01 --end 2024-01-01
    
    # With outer holdout for unbiased selection:
    python -m src.main feature-sweep --sweep-start 2015-01-01 --sweep-end 2022-01-01 \\
        --holdout-start 2022-01-01 --holdout-end 2024-01-01
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, TYPE_CHECKING

import pandas as pd
from loguru import logger

from src.config import Settings, FeatureSetType, load_config

if TYPE_CHECKING:
    from src.data import DataFingerprint


@dataclass
class RunMetadata:
    """
    Metadata for a feature sweep run.
    
    Captures all parameters needed to reproduce the run exactly.
    """
    # Run identification
    run_id: str
    timestamp: str
    feature_set: str
    
    # Data parameters
    tickers: list[str]
    start_date: str
    end_date: str
    processed_dir: str
    
    # Evaluation config
    train_ratio: float
    val_ratio: float
    test_ratio: float
    max_rebalances: int | None
    
    # Model config
    enabled_models: list[str]
    aggregator_method: str
    
    # Risk/trading config
    transaction_cost_bps: float
    slippage_bps: float
    gross_leverage_max: float
    volatility_target_annual: float
    
    # Calibration config
    calibration_enabled: bool
    calibration_method: str
    
    # Random seeds
    random_seed: int | None
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "run_id": self.run_id,
            "timestamp": self.timestamp,
            "feature_set": self.feature_set,
            "data": {
                "tickers": self.tickers,
                "start_date": self.start_date,
                "end_date": self.end_date,
                "processed_dir": self.processed_dir,
            },
            "evaluation": {
                "train_ratio": self.train_ratio,
                "val_ratio": self.val_ratio,
                "test_ratio": self.test_ratio,
                "max_rebalances": self.max_rebalances,
            },
            "models": {
                "enabled_models": self.enabled_models,
                "aggregator_method": self.aggregator_method,
            },
            "trading": {
                "transaction_cost_bps": self.transaction_cost_bps,
                "slippage_bps": self.slippage_bps,
                "gross_leverage_max": self.gross_leverage_max,
                "volatility_target_annual": self.volatility_target_annual,
            },
            "calibration": {
                "enabled": self.calibration_enabled,
                "method": self.calibration_method,
            },
            "random_seed": self.random_seed,
        }


@dataclass
class FeatureSetResult:
    """Results from evaluating a single feature set."""
    
    feature_set: str
    sharpe_ratio: float
    sortino_ratio: float
    cagr: float
    max_drawdown: float
    volatility: float
    total_return: float
    n_rebalances: int
    n_features: int
    runtime_seconds: float
    error: str | None = None
    metadata: RunMetadata | None = None
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        result = {
            "feature_set": self.feature_set,
            "sharpe_ratio": self.sharpe_ratio,
            "sortino_ratio": self.sortino_ratio,
            "cagr": self.cagr,
            "max_drawdown": self.max_drawdown,
            "volatility": self.volatility,
            "total_return": self.total_return,
            "n_rebalances": self.n_rebalances,
            "n_features": self.n_features,
            "runtime_seconds": self.runtime_seconds,
            "error": self.error,
        }
        if self.metadata:
            result["metadata"] = self.metadata.to_dict()
        return result


@dataclass
class FeatureSweepSummary:
    """Summary of feature sweep evaluation."""
    
    results: list[FeatureSetResult]
    best_by_sharpe: str
    best_by_sortino: str
    best_by_cagr: str
    comparison_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    holdout_result: FeatureSetResult | None = None  # Result from holdout validation
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        result = {
            "results": [r.to_dict() for r in self.results],
            "best_by_sharpe": self.best_by_sharpe,
            "best_by_sortino": self.best_by_sortino,
            "best_by_cagr": self.best_by_cagr,
        }
        if self.holdout_result:
            result["holdout_result"] = self.holdout_result.to_dict()
        return result


class FeatureSweepRunner:
    """
    Runs backtest evaluations across multiple feature sets.
    
    Provides systematic comparison of feature engineering choices
    with consistent train/test splits and metrics.
    
    Aligned with demo command pipeline for reproducibility.
    
    Attributes:
        base_config_path: Path to base configuration file.
        base_settings: Base settings loaded from config.
        tickers: Override tickers (for demo alignment).
        start_date: Override start date.
        end_date: Override end date.
        processed_data_dir: Use pre-processed data from this dir (optional).
    """
    
    def __init__(
        self,
        base_config_path: str = "config/default.yaml",
        tickers: list[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        processed_data_dir: Path | str | None = None,
    ) -> None:
        """
        Initialize the feature sweep runner.
        
        Args:
            base_config_path: Path to base configuration file.
            tickers: Override tickers (like demo --universe).
            start_date: Override start date (like demo --start).
            end_date: Override end date (like demo --end).
            processed_data_dir: Use pre-processed data from this directory.
                If provided, skips data download/preprocessing to match demo exactly.
        """
        self.base_config_path = Path(base_config_path)
        self.base_settings = load_config(str(self.base_config_path))
        
        # Override settings for demo alignment
        self.tickers = tickers
        self.start_date = start_date
        self.end_date = end_date
        self.processed_data_dir = Path(processed_data_dir) if processed_data_dir else None
        
        # Pre-loaded data cache (for reuse across feature sets)
        self._prices_cache: pd.DataFrame | None = None
        self._returns_cache: pd.DataFrame | None = None
        self._fingerprint_cache: "DataFingerprint | None" = None
        
        logger.info(f"FeatureSweepRunner initialized with config: {base_config_path}")
        if tickers:
            logger.info(f"  Universe override: {tickers}")
        if start_date or end_date:
            logger.info(f"  Date range override: {start_date} to {end_date}")
        if processed_data_dir:
            logger.info(f"  Using pre-processed data from: {processed_data_dir}")
    
    def _load_or_process_data(
        self, settings: Settings
    ) -> tuple[pd.DataFrame, pd.DataFrame, "DataFingerprint"]:
        """
        Load pre-processed data or process from raw using unified loader.
        
        Uses caching to ensure identical data across feature sets.
        
        Returns:
            Tuple of (prices, returns, fingerprint).
        """
        from src.data import download_and_process, DataFingerprint, load_fingerprint
        
        # Return cached data if available
        if (
            self._prices_cache is not None
            and self._returns_cache is not None
            and self._fingerprint_cache is not None
        ):
            return self._prices_cache, self._returns_cache, self._fingerprint_cache
        
        tickers = self.tickers or settings.universe.tickers
        start = self.start_date or settings.data.start_date
        end = self.end_date or settings.data.end_date
        
        # Use unified data loader (same as demo command)
        cache_dir = self.processed_data_dir
        
        weekly_prices, weekly_returns, fingerprint = download_and_process(
            tickers=tickers,
            start_date=start,
            end_date=end,
            cache_dir=cache_dir,
            force_adj_close=True,  # Use Adj Close for ETFs (consistent with demo)
        )
        
        # Cache for reuse across feature sets
        self._prices_cache = weekly_prices
        self._returns_cache = weekly_returns
        self._fingerprint_cache = fingerprint
        
        logger.info(f"Data loaded: {len(weekly_returns)} weekly returns")
        logger.info(f"  Price field: {fingerprint.price_field_used}")
        logger.info(f"  Data hash: {fingerprint.weekly_prices_hash[:16]}...")
        
        return self._prices_cache, self._returns_cache, self._fingerprint_cache
    
    def run_sweep(
        self,
        feature_sets: list[str] | None = None,
        max_rebalances: int | None = None,
        output_dir: Path | str | None = None,
        sweep_start: str | None = None,
        sweep_end: str | None = None,
        holdout_start: str | None = None,
        holdout_end: str | None = None,
    ) -> FeatureSweepSummary:
        """
        Run backtest evaluation across feature sets.
        
        Args:
            feature_sets: List of feature set names to evaluate.
                Options: "baseline", "kalman_plus", "wavelets_plus", "all"
            max_rebalances: Maximum number of rebalances (for faster testing).
            output_dir: Directory to save intermediate results.
            sweep_start: Start date for feature selection period (outer holdout).
            sweep_end: End date for feature selection period.
            holdout_start: Start date for unbiased holdout evaluation.
            holdout_end: End date for holdout evaluation.
            
        Returns:
            FeatureSweepSummary with comparison results.
        """
        if feature_sets is None:
            feature_sets = ["baseline", "kalman_plus", "all"]
        
        if output_dir is not None:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
        
        # Check for outer holdout mode
        has_holdout = all([holdout_start, holdout_end])
        if has_holdout:
            logger.info("=" * 60)
            logger.info("OUTER HOLDOUT MODE ENABLED")
            logger.info(f"  Selection period: {sweep_start} to {sweep_end}")
            logger.info(f"  Holdout period: {holdout_start} to {holdout_end}")
            logger.info("=" * 60)
        
        results: list[FeatureSetResult] = []
        
        for feature_set in feature_sets:
            logger.info(f"Evaluating feature set: {feature_set}")
            
            try:
                # Use sweep period dates if in holdout mode
                eval_start = sweep_start if has_holdout else None
                eval_end = sweep_end if has_holdout else None
                
                result = self._evaluate_feature_set(
                    feature_set=feature_set,
                    max_rebalances=max_rebalances,
                    output_dir=output_dir,
                    date_start=eval_start,
                    date_end=eval_end,
                )
                results.append(result)
                
                logger.info(
                    f"  {feature_set}: Sharpe={result.sharpe_ratio:.3f}, "
                    f"CAGR={result.cagr:.2%}, MaxDD={result.max_drawdown:.2%}"
                )
                
            except Exception as e:
                logger.error(f"Failed to evaluate {feature_set}: {e}")
                import traceback
                traceback.print_exc()
                results.append(FeatureSetResult(
                    feature_set=feature_set,
                    sharpe_ratio=0.0,
                    sortino_ratio=0.0,
                    cagr=0.0,
                    max_drawdown=0.0,
                    volatility=0.0,
                    total_return=0.0,
                    n_rebalances=0,
                    n_features=0,
                    runtime_seconds=0.0,
                    error=str(e),
                ))
        
        # Determine best feature sets
        valid_results = [r for r in results if r.error is None]
        
        if not valid_results:
            logger.error("No valid results from feature sweep")
            return FeatureSweepSummary(
                results=results,
                best_by_sharpe="none",
                best_by_sortino="none",
                best_by_cagr="none",
            )
        
        best_by_sharpe = max(valid_results, key=lambda r: r.sharpe_ratio).feature_set
        best_by_sortino = max(valid_results, key=lambda r: r.sortino_ratio).feature_set
        best_by_cagr = max(valid_results, key=lambda r: r.cagr).feature_set
        
        # Create comparison DataFrame
        comparison_df = pd.DataFrame([r.to_dict() for r in results])
        comparison_df = comparison_df.set_index("feature_set")
        
        summary = FeatureSweepSummary(
            results=results,
            best_by_sharpe=best_by_sharpe,
            best_by_sortino=best_by_sortino,
            best_by_cagr=best_by_cagr,
            comparison_df=comparison_df,
        )
        
        logger.info(f"Feature sweep complete. Best by Sharpe: {best_by_sharpe}")
        
        # Run holdout validation if enabled
        if has_holdout:
            logger.info("=" * 60)
            logger.info(f"HOLDOUT VALIDATION: Running best feature set '{best_by_sharpe}' on holdout period")
            logger.info("=" * 60)
            
            try:
                # Clear data cache to force reload for holdout period
                self._prices_cache = None
                self._returns_cache = None
                
                holdout_result = self._evaluate_feature_set(
                    feature_set=best_by_sharpe,
                    max_rebalances=None,  # Full evaluation on holdout
                    output_dir=output_dir,
                    date_start=holdout_start,
                    date_end=holdout_end,
                    is_holdout=True,
                )
                summary.holdout_result = holdout_result
                
                logger.info(
                    f"  HOLDOUT {best_by_sharpe}: Sharpe={holdout_result.sharpe_ratio:.3f}, "
                    f"CAGR={holdout_result.cagr:.2%}, MaxDD={holdout_result.max_drawdown:.2%}"
                )
                
            except Exception as e:
                logger.error(f"Holdout validation failed: {e}")
        
        return summary
    
    def _evaluate_feature_set(
        self,
        feature_set: str,
        max_rebalances: int | None = None,
        output_dir: Path | str | None = None,
        date_start: str | None = None,
        date_end: str | None = None,
        is_holdout: bool = False,
    ) -> FeatureSetResult:
        """
        Evaluate a single feature set configuration.
        
        Args:
            feature_set: Feature set name.
            max_rebalances: Max rebalances for faster testing.
            output_dir: Directory to save run artifacts.
            date_start: Override start date for this evaluation.
            date_end: Override end date for this evaluation.
            is_holdout: Whether this is a holdout validation run.
            
        Returns:
            FeatureSetResult with metrics.
        """
        import uuid
        
        from src.backtest import BacktestEngineV2
        from src.data import DataPreprocessor, FeatureEngine
        
        start_time = time.time()
        run_id = f"{feature_set}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        
        # Create modified settings with the target feature set
        settings = self._create_feature_set_config(feature_set)
        
        # Apply date overrides
        if date_start:
            settings.data.start_date = date_start
        if date_end:
            settings.data.end_date = date_end
        
        # Apply ticker overrides
        if self.tickers:
            settings.universe.tickers = self.tickers
        
        # Set up output directory for this run
        if output_dir:
            run_dir = Path(output_dir) / ("holdout_" + feature_set if is_holdout else feature_set)
            run_dir.mkdir(parents=True, exist_ok=True)
            settings.data.processed_dir = run_dir / "processed"
            settings.logging.artifacts_dir = run_dir
        else:
            import tempfile
            tmpdir = tempfile.mkdtemp()
            run_dir = Path(tmpdir)
            settings.data.processed_dir = run_dir / "processed"
            settings.logging.artifacts_dir = run_dir
        
        settings.data.processed_dir.mkdir(parents=True, exist_ok=True)
        
        # Load data (uses cache for consistency across feature sets)
        prices, returns, data_fingerprint = self._load_or_process_data(settings)
        
        # Filter to date range if specified
        if date_start:
            prices = prices[prices.index >= date_start]
            returns = returns[returns.index >= date_start]
        if date_end:
            prices = prices[prices.index <= date_end]
            returns = returns[returns.index <= date_end]
        
        # Save processed data
        prices.to_parquet(settings.data.processed_dir / "prices.parquet")
        returns.to_parquet(settings.data.processed_dir / "returns.parquet")
        
        # Initialize components
        preprocessor = DataPreprocessor(
            universe_config=settings.universe,
            data_config=settings.data,
        )
        
        feature_engine = FeatureEngine(
            universe_config=settings.universe,
            feature_config=settings.features,
            processed_dir=settings.data.processed_dir,
            kalman_config=settings.models.kalman,
        )
        
        # Run backtest
        engine = BacktestEngineV2(
            settings=settings,
            preprocessor=preprocessor,
            feature_engine=feature_engine,
        )
        
        result = engine.run()
        
        # Create metadata
        metadata = RunMetadata(
            run_id=run_id,
            timestamp=datetime.now().isoformat(),
            feature_set=feature_set,
            tickers=list(prices.columns),
            start_date=str(prices.index.min().date()) if len(prices) > 0 else "",
            end_date=str(prices.index.max().date()) if len(prices) > 0 else "",
            processed_dir=str(settings.data.processed_dir),
            train_ratio=settings.evaluation.train_ratio,
            val_ratio=settings.evaluation.val_ratio,
            test_ratio=settings.evaluation.test_ratio,
            max_rebalances=max_rebalances,
            enabled_models=settings.models.enabled_models,
            aggregator_method=settings.signals.combination_method.value if hasattr(settings.signals.combination_method, 'value') else str(settings.signals.combination_method),
            transaction_cost_bps=settings.optimizer.transaction_cost_penalty * 10000,  # Convert to bps
            slippage_bps=0.0,  # Not configured in settings
            gross_leverage_max=settings.constraints.gross_leverage_max,
            volatility_target_annual=settings.constraints.volatility_target_annual,
            calibration_enabled=settings.evaluation.calibration.enabled,
            calibration_method=settings.evaluation.calibration.method,
            random_seed=getattr(settings.models.gbm, 'random_state', None),
        )
        
        # Save metadata to run directory
        if output_dir:
            metadata_path = run_dir / "run_metadata.json"
            with open(metadata_path, "w") as f:
                json.dump(metadata.to_dict(), f, indent=2)
            logger.info(f"Saved run metadata to {metadata_path}")
            
            # Save data fingerprint with rebalance dates
            from src.data import save_fingerprint, add_rebalance_dates_to_fingerprint
            
            rebalance_dates = [r.date for r in result.rebalance_records]
            fingerprint_with_dates = add_rebalance_dates_to_fingerprint(
                data_fingerprint, rebalance_dates
            )
            save_fingerprint(fingerprint_with_dates, run_dir / "data_fingerprint.json")
            logger.info(f"Saved data fingerprint with {len(rebalance_dates)} rebalance dates")
        
        # Limit to max_rebalances if specified
        actual_rebalances = len(result.weights_history)
        if max_rebalances is not None and actual_rebalances > max_rebalances:
            result.weights_history = result.weights_history.iloc[:max_rebalances]
            result.returns_history = result.returns_history.iloc[:max_rebalances]
            actual_rebalances = max_rebalances
        
        # Use pre-computed metrics from BacktestResultV2
        metrics = self._compute_metrics(result)
        
        runtime = time.time() - start_time
        
        return FeatureSetResult(
            feature_set=feature_set + ("_holdout" if is_holdout else ""),
            sharpe_ratio=metrics["sharpe_ratio"],
            sortino_ratio=metrics["sortino_ratio"],
            cagr=metrics["cagr"],
            max_drawdown=metrics["max_drawdown"],
            volatility=metrics["volatility"],
            total_return=metrics["total_return"],
            n_rebalances=actual_rebalances,
            n_features=metrics.get("n_features", 0),
            runtime_seconds=runtime,
            metadata=metadata,
        )
    
    def _create_feature_set_config(self, feature_set: str) -> Settings:
        """
        Create settings with specific feature set.
        
        Args:
            feature_set: Feature set name.
            
        Returns:
            Modified Settings object.
        """
        # Create a copy of base settings
        settings_dict = self.base_settings.model_dump()
        
        # Map feature set name to enum
        set_mapping = {
            "baseline": FeatureSetType.BASELINE,
            "kalman_plus": FeatureSetType.KALMAN_PLUS,
            "wavelets_plus": FeatureSetType.WAVELETS_PLUS,
            "all": FeatureSetType.ALL,
        }
        
        if feature_set not in set_mapping:
            raise ValueError(f"Unknown feature set: {feature_set}")
        
        settings_dict["features"]["set"] = set_mapping[feature_set].value
        
        # Adjust feature flags based on set
        if feature_set == "baseline":
            settings_dict["features"]["kalman_features"]["enabled"] = False
            settings_dict["features"]["wavelet_features"]["enabled"] = False
        elif feature_set == "kalman_plus":
            settings_dict["features"]["kalman_features"]["enabled"] = True
            settings_dict["features"]["wavelet_features"]["enabled"] = False
        elif feature_set == "wavelets_plus":
            settings_dict["features"]["kalman_features"]["enabled"] = False
            settings_dict["features"]["wavelet_features"]["enabled"] = True
        elif feature_set == "all":
            settings_dict["features"]["kalman_features"]["enabled"] = True
            settings_dict["features"]["wavelet_features"]["enabled"] = True
        
        return Settings(**settings_dict)
    
    def _compute_metrics(self, result: Any) -> dict[str, float]:
        """
        Compute performance metrics from backtest result.
        
        Args:
            result: BacktestResultV2 object.
            
        Returns:
            Dictionary of metrics.
        """
        import numpy as np
        
        # BacktestResultV2 already has pre-computed metrics
        if hasattr(result, 'metrics') and result.metrics:
            metrics = result.metrics
            return {
                "sharpe_ratio": float(metrics.get("sharpe_ratio", 0.0)),
                "sortino_ratio": float(metrics.get("sortino_ratio", 0.0)),
                "cagr": float(metrics.get("annualized_return", 0.0)),
                "max_drawdown": float(metrics.get("max_drawdown", 0.0)),
                "volatility": float(metrics.get("volatility", 0.0)),
                "total_return": float(metrics.get("total_return", 0.0)),
                "n_features": int(metrics.get("n_features", 0)),
            }
        
        # Fallback: compute from returns_history if metrics not available
        returns_history = result.returns_history
        
        if len(returns_history) == 0:
            return {
                "sharpe_ratio": 0.0,
                "sortino_ratio": 0.0,
                "cagr": 0.0,
                "max_drawdown": 0.0,
                "volatility": 0.0,
                "total_return": 0.0,
            }
        
        # Sum returns across assets for each period (portfolio return)
        if isinstance(returns_history, pd.DataFrame):
            # If weights_history available, compute weighted portfolio returns
            weights_history = result.weights_history
            # Compute portfolio returns: sum of (weight * asset_return)
            portfolio_returns = (returns_history * weights_history.shift(1)).sum(axis=1).dropna()
        else:
            portfolio_returns = returns_history
        
        if len(portfolio_returns) == 0:
            return {
                "sharpe_ratio": 0.0,
                "sortino_ratio": 0.0,
                "cagr": 0.0,
                "max_drawdown": 0.0,
                "volatility": 0.0,
                "total_return": 0.0,
            }
        
        # Annualization factor (weekly data)
        ann_factor = 52
        
        # Sharpe ratio (assuming 0 risk-free rate)
        mean_ret = portfolio_returns.mean()
        std_ret = portfolio_returns.std()
        sharpe = (mean_ret / std_ret) * np.sqrt(ann_factor) if std_ret > 0 else 0.0
        
        # Sortino ratio (downside deviation)
        downside_returns = portfolio_returns[portfolio_returns < 0]
        downside_std = downside_returns.std() if len(downside_returns) > 0 else std_ret
        sortino = (mean_ret / downside_std) * np.sqrt(ann_factor) if downside_std > 0 else 0.0
        
        # Cumulative returns to compute CAGR and max drawdown
        cumulative = (1 + portfolio_returns).cumprod()
        
        # CAGR
        n_years = len(portfolio_returns) / ann_factor
        total_return = cumulative.iloc[-1] - 1
        cagr = (1 + total_return) ** (1 / n_years) - 1 if n_years > 0 else 0.0
        
        # Max drawdown
        rolling_max = cumulative.expanding().max()
        drawdown = (cumulative - rolling_max) / rolling_max
        max_dd = drawdown.min()
        
        # Annualized volatility
        volatility = std_ret * np.sqrt(ann_factor)
        
        return {
            "sharpe_ratio": float(sharpe),
            "sortino_ratio": float(sortino),
            "cagr": float(cagr),
            "max_drawdown": float(max_dd),
            "volatility": float(volatility),
            "total_return": float(total_return),
        }
    
    def save_results(
        self,
        summary: FeatureSweepSummary,
        output_dir: Path | str,
    ) -> Path:
        """
        Save sweep results to files.
        
        Args:
            summary: FeatureSweepSummary to save.
            output_dir: Output directory.
            
        Returns:
            Path to saved summary file.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save JSON summary
        summary_path = output_dir / "feature_sweep_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary.to_dict(), f, indent=2)
        
        # Save CSV comparison
        csv_path = output_dir / "feature_sweep_comparison.csv"
        summary.comparison_df.to_csv(csv_path)
        
        logger.info(f"Feature sweep results saved to {output_dir}")
        
        return summary_path
    
    def print_comparison_table(self, summary: FeatureSweepSummary) -> None:
        """
        Print formatted comparison table.
        
        Args:
            summary: FeatureSweepSummary to display.
        """
        try:
            from rich.console import Console
            from rich.table import Table
            
            console = Console()
            table = Table(title="Feature Set Comparison")
            
            table.add_column("Feature Set", style="cyan")
            table.add_column("Sharpe", justify="right")
            table.add_column("Sortino", justify="right")
            table.add_column("CAGR", justify="right")
            table.add_column("Max DD", justify="right")
            table.add_column("Vol", justify="right")
            table.add_column("Runtime", justify="right")
            
            for result in summary.results:
                style = "green" if result.feature_set == summary.best_by_sharpe else ""
                table.add_row(
                    result.feature_set,
                    f"{result.sharpe_ratio:.3f}",
                    f"{result.sortino_ratio:.3f}",
                    f"{result.cagr:.2%}",
                    f"{result.max_drawdown:.2%}",
                    f"{result.volatility:.2%}",
                    f"{result.runtime_seconds:.1f}s",
                    style=style,
                )
            
            console.print(table)
            console.print(f"\n[green]Best by Sharpe:[/] {summary.best_by_sharpe}")
            console.print(f"[green]Best by Sortino:[/] {summary.best_by_sortino}")
            console.print(f"[green]Best by CAGR:[/] {summary.best_by_cagr}")
            
            # Print holdout result if available
            if summary.holdout_result:
                console.print("\n" + "=" * 60)
                console.print("[bold yellow]HOLDOUT VALIDATION RESULT (Unbiased)[/]")
                console.print("=" * 60)
                hr = summary.holdout_result
                console.print(f"  Feature Set: {hr.feature_set}")
                console.print(f"  Sharpe: {hr.sharpe_ratio:.3f}")
                console.print(f"  Sortino: {hr.sortino_ratio:.3f}")
                console.print(f"  CAGR: {hr.cagr:.2%}")
                console.print(f"  Max Drawdown: {hr.max_drawdown:.2%}")
                console.print(f"  Rebalances: {hr.n_rebalances}")
            
        except ImportError:
            # Fallback to plain text
            print("\nFeature Set Comparison:")
            print("-" * 80)
            print(f"{'Set':<15} {'Sharpe':>8} {'Sortino':>8} {'CAGR':>8} {'MaxDD':>8} {'Vol':>8}")
            print("-" * 80)
            for result in summary.results:
                print(
                    f"{result.feature_set:<15} "
                    f"{result.sharpe_ratio:>8.3f} "
                    f"{result.sortino_ratio:>8.3f} "
                    f"{result.cagr:>7.2%} "
                    f"{result.max_drawdown:>7.2%} "
                    f"{result.volatility:>7.2%}"
                )
            print("-" * 80)
            print(f"Best by Sharpe: {summary.best_by_sharpe}")
            
            if summary.holdout_result:
                print("\n" + "=" * 60)
                print("HOLDOUT VALIDATION RESULT (Unbiased)")
                print("=" * 60)
                hr = summary.holdout_result
                print(f"  Feature Set: {hr.feature_set}")
                print(f"  Sharpe: {hr.sharpe_ratio:.3f}")
                print(f"  CAGR: {hr.cagr:.2%}")
