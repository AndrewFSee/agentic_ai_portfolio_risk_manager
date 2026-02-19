"""
Walk-forward backtest engine V2 with uncertainty calibration.

This engine implements proper train/validation/backtest splits per rebalance
date, sigma calibration using validation residuals, and comprehensive logging.

KEY FEATURES:
1. Per-rebalance data splits: train window -> validation window -> decision point
2. Sigma calibration: scale predicted sigmas to match validation residual RMS
3. Model-selection logging: track aggregator weights and calibration factors
4. No lookahead: strictly use only data available at decision time
5. Optional agent orchestration layer for advisory recommendations
6. Regime detection: HMM-based regime detection and Wasserstein shift detection

See docs/evaluation.md for mathematical details.
"""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from loguru import logger

from src.config import Settings, SplitConfig, CalibrationConfig
from src.data import DataPreprocessor, FeatureEngine
from src.data.data_loader import download_cash_yield
from src.models import (
    ModelProvider,
    ModelOutput,
    SigmaCalibrator,
    CalibratorState,
    create_model,
    get_model_input_type,
)
from src.models.base import ModelOutput
from src.signals import SignalOutput, ForecastAggregator, AggregationMethod, map_combination_to_aggregation
from src.signals.forecast_aggregator import RegimeAwareAggregator
from src.risk import CovarianceEstimator, StressTester
from src.optimizer import PortfolioOptimizer, OptimizationResult
from src.optimizer.constraint_checker import compute_constraint_violations_from_settings
from src.backtest.metrics import MetricsCalculator
from src.backtest.benchmarks import run_all_benchmarks, BenchmarkResult
from src.backtest.diagnostics import run_low_sharpe_diagnostics
from src.logging.decision_trace import (
    DecisionTraceRecord,
    DecisionTraceWriter,
    AssetForecast,
    OptimizerTrace,
    StressTestTrace,
    compute_binding_constraints,
)
from src.agents import AgentOrchestrator, create_agent_context, OrchestratorConfig
from src.llm_agents.orchestrator import MultiAgentOrchestrator, create_orchestrator
from src.regime import (
    BOCPDDetector,
    BOCPDConfig,
    ConsensusDetector,
    ConsensusConfig,
    HMMRegimeDetector,
    WassersteinShiftDetector,
    HMMConfig,
    WassersteinConfig,
    AdaptiveRebalanceController,
    AdaptiveRebalanceConfig,
    TriggerType,
)
from src.backtest.sharpe_debug import (
    SharpeDebugRecord,
    write_sharpe_debug_csv,
    compute_sharpe_debug_summary,
    log_sharpe_debug_summary,
)


@dataclass
class RebalanceRecord:
    """
    Record for a single rebalance date.
    
    Stores all information needed for post-hoc analysis and debugging.
    """
    date: pd.Timestamp
    weights: dict[str, float]
    expected_return: float
    expected_vol: float
    realized_return: float | None = None
    
    # Model outputs before calibration
    raw_predictions: dict[str, dict[str, ModelOutput]] = field(default_factory=dict)
    # {model_name: {asset: ModelOutput}}
    
    # Calibration state
    calibration_state: CalibratorState | None = None
    
    # Aggregator output
    aggregator_weights: dict[str, dict[str, float]] = field(default_factory=dict)
    # {asset: {model_name: weight}}
    
    # Constraint status
    constraint_violations: list[dict[str, Any]] = field(default_factory=list)
    
    # Stress test result
    stress_test_passed: bool = True
    stress_worst_return: float | None = None
    
    # Exposure gating (when enabled)
    confidence_score: float | None = None
    exposure_scale: float | None = None
    confidence_scores_by_asset: dict[str, float] = field(default_factory=dict)


@dataclass
class BacktestResultV2:
    """
    Complete backtest results for V2 engine.
    
    Extends the original BacktestResult with calibration and aggregation logs.
    """
    # Core results
    weights_history: pd.DataFrame
    returns_history: pd.DataFrame
    metrics: dict[str, float]
    
    # Detailed records
    rebalance_records: list[RebalanceRecord] = field(default_factory=list)
    
    # Decision trace records (for tearsheet/viewer)
    decision_trace_records: list["DecisionTraceRecord"] = field(default_factory=list)
    
    # Benchmark results
    benchmark_results: dict[str, BenchmarkResult] = field(default_factory=dict)
    
    # Aggregated statistics
    calibration_summary: dict[str, dict[str, float]] = field(default_factory=dict)
    # {model_name: {asset: avg_scale_factor}}
    
    aggregator_weight_summary: dict[str, float] = field(default_factory=dict)
    # {model_name: avg_weight_across_all_rebalances}
    
    # Constraint tracking
    total_constraint_violations: int = 0
    max_violation_magnitude: float = 0.0
    
    # Infeasibility tracking
    infeasible_count: int = 0  # CVXPY status in {"infeasible", "infeasible_inaccurate"}
    non_optimal_count: int = 0  # CVXPY status not in {"optimal", "optimal_inaccurate"}
    repair_count: int = 0  # Optimizer repair invoked (after primary solver failed)
    fallback_count: int = 0  # Equal-weight fallback was used
    stress_repair_count: int = 0  # Stress test repair_portfolio() was invoked
    turnover_slack_total: float = 0.0  # Total turnover slack used across all rebalances
    
    # Config used
    config_snapshot: dict[str, Any] = field(default_factory=dict)
    
    def summary(self) -> str:
        """Generate a summary string."""
        lines = [
            "=" * 70,
            "BACKTEST V2 SUMMARY",
            "=" * 70,
            f"Period: {self.weights_history.index.min()} to {self.weights_history.index.max()}",
            f"Rebalances: {len(self.rebalance_records)}",
            "",
            "Performance Metrics:",
        ]
        
        for name in ["sharpe_ratio", "sortino_ratio", "annualized_return", "max_drawdown"]:
            if name in self.metrics:
                value = self.metrics[name]
                if "return" in name or "drawdown" in name:
                    lines.append(f"  {name}: {value:.2%}")
                else:
                    lines.append(f"  {name}: {value:.3f}")
        
        # Benchmark comparison
        if self.benchmark_results:
            lines.append("")
            lines.append("Benchmark Comparison:")
            lines.append(f"  {'Strategy':<20} {'Sharpe':>8} {'CAGR':>10} {'MaxDD':>10}")
            lines.append(f"  {'-'*20} {'-'*8} {'-'*10} {'-'*10}")
            
            # Strategy
            lines.append(
                f"  {'Model Portfolio':<20} "
                f"{self.metrics.get('sharpe_ratio', 0):>8.2f} "
                f"{self.metrics.get('annualized_return', 0):>9.1%} "
                f"{self.metrics.get('max_drawdown', 0):>9.1%}"
            )
            
            # Benchmarks
            for name, result in self.benchmark_results.items():
                if result.metrics:
                    lines.append(
                        f"  {name:<20} "
                        f"{result.metrics.get('sharpe_ratio', 0):>8.2f} "
                        f"{result.metrics.get('annualized_return', 0):>9.1%} "
                        f"{result.metrics.get('max_drawdown', 0):>9.1%}"
                    )
        
        lines.append("")
        lines.append(f"Constraint Violations: {self.total_constraint_violations}")
        lines.append(f"Max Violation Magnitude: {self.max_violation_magnitude:.4f}")
        
        # Solver / Feasibility section (always shown)
        n_rebalances = len(self.rebalance_records)
        lines.append("")
        lines.append("Solver / Feasibility:")
        if n_rebalances > 0:
            lines.append(f"  Infeasible solves: {self.infeasible_count} ({self.infeasible_count / n_rebalances:.1%})")
            lines.append(f"  Non-optimal solves: {self.non_optimal_count} ({self.non_optimal_count / n_rebalances:.1%})")
            lines.append(f"  Optimizer repairs: {self.repair_count} ({self.repair_count / n_rebalances:.1%})")
            lines.append(f"  Fallbacks used: {self.fallback_count} ({self.fallback_count / n_rebalances:.1%})")
            lines.append(f"  Stress test repairs: {self.stress_repair_count} ({self.stress_repair_count / n_rebalances:.1%})")
        else:
            lines.append(f"  Infeasible solves: {self.infeasible_count}")
            lines.append(f"  Non-optimal solves: {self.non_optimal_count}")
            lines.append(f"  Optimizer repairs: {self.repair_count}")
            lines.append(f"  Fallbacks used: {self.fallback_count}")
            lines.append(f"  Stress test repairs: {self.stress_repair_count}")
        lines.append(f"  Total turnover slack: {self.turnover_slack_total:.4f}")
        
        # Regime detection summary
        if self.decision_trace_records:
            regime_records = [r for r in self.decision_trace_records if r.regime_state is not None]
            if regime_records:
                lines.append("")
                lines.append("Regime Detection (HMM + Wasserstein):")
                # Count regime occurrences
                regime_counts = {}
                for r in regime_records:
                    label = r.regime_state.get("regime_label", "unknown")
                    regime_counts[label] = regime_counts.get(label, 0) + 1
                for label, count in sorted(regime_counts.items()):
                    pct = count / len(regime_records) * 100
                    lines.append(f"  {label}: {count} periods ({pct:.1f}%)")
                # Shift detection summary
                shift_records = [r for r in self.decision_trace_records if r.shift_state is not None]
                if shift_records:
                    shifts_detected = sum(1 for r in shift_records if r.shift_state.get("shift_detected", False))
                    lines.append(f"  Distribution shifts detected: {shifts_detected} / {len(shift_records)} periods")
        
        if self.aggregator_weight_summary:
            lines.append("")
            lines.append("Average Aggregator Weights:")
            for model, weight in sorted(
                self.aggregator_weight_summary.items(),
                key=lambda x: -x[1]
            ):
                lines.append(f"  {model}: {weight:.3f}")
        
        if self.calibration_summary:
            lines.append("")
            lines.append("Average Calibration Scale Factors:")
            for model, asset_factors in self.calibration_summary.items():
                avg_factor = np.mean(list(asset_factors.values()))
                lines.append(f"  {model}: {avg_factor:.3f}")
        
        lines.append("=" * 70)
        
        return "\n".join(lines)


class BacktestEngineV2:
    """
    Walk-forward backtest engine with proper train/val splits and calibration.
    
    For each rebalance date t:
    1. Split data into train/validation windows (no data after t)
    2. Fit models on training data
    3. Generate predictions on validation data
    4. Calibrate sigmas using validation residuals
    5. Generate predictions for decision point (as-of t)
    6. Apply calibration to decision sigmas
    7. Aggregate forecasts with calibrated sigmas
    8. Optimize portfolio
    9. Record allocation for [t, t+1]
    
    Attributes:
        settings: Full configuration.
        split_config: Train/val/rebalance configuration.
        calibration_config: Sigma calibration settings.
        preprocessor: Data preprocessor.
        feature_engine: Feature generator.
        calibrator: Sigma calibrator.
        agent_orchestrator: Agent orchestrator (if enabled).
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
        self.split_config = settings.evaluation.split
        self.calibration_config = settings.evaluation.calibration
        self.agents_config = settings.evaluation.agents
        self.preprocessor = preprocessor
        self.feature_engine = feature_engine
        
        # Get tickers with optional CASH asset
        self.tickers = settings.universe.get_tickers_with_cash()
        self._cash_enabled = settings.universe.include_cash
        self._cash_ticker = settings.universe.cash_ticker.upper()
        
        # Initialize calibrator
        self.calibrator = SigmaCalibrator(
            sigma_floor=self.calibration_config.sigma_floor,
            sigma_cap=self.calibration_config.sigma_cap,
            method=self.calibration_config.method,
        )
        
        # Initialize other components
        self.cov_estimator = CovarianceEstimator(settings.risk)
        self.stress_tester = StressTester(settings.stress_testing, settings.constraints)
        self.optimizer = PortfolioOptimizer(settings)
        self.metrics_calc = MetricsCalculator()
        
        # Initialize decision store for agent feedback/memory (if agents + RAG enabled)
        self.decision_store = None
        if self.agents_config.enabled:
            try:
                from src.rag.decision_store import DecisionStore
                rag_cfg = getattr(settings, "rag", None)
                persist_dir = "data/rag/decisions"
                if rag_cfg and hasattr(rag_cfg, "decision_store_dir"):
                    persist_dir = str(rag_cfg.decision_store_dir)
                self.decision_store = DecisionStore(persist_dir=persist_dir)
                logger.info("Decision store initialized for agent feedback")
            except Exception as e:
                logger.debug(f"Decision store not available: {e}")
        
        # Initialize agent orchestrator (if enabled)
        self.agent_orchestrator: AgentOrchestrator | None = None
        if self.agents_config.enabled:
            orchestrator_config = OrchestratorConfig(
                enabled=True,
                agent_order=self.agents_config.enabled_agents,
                fail_on_error=self.agents_config.fail_on_error,
                timeout_ms=self.agents_config.timeout_ms,
            )
            self.agent_orchestrator = AgentOrchestrator(orchestrator_config)
            logger.info(f"Agent orchestrator enabled with agents: {self.agents_config.enabled_agents}")
        
        # Initialize LLM agent orchestrator (if enabled)
        self.llm_orchestrator: MultiAgentOrchestrator | None = None
        if self.agents_config.enable_llm_agents:
            try:
                import os
                polygon_key = os.environ.get("POLYGON_API_KEY")
                rag_cfg = getattr(settings, "rag", None)
                # Convert pydantic RAGSettings → dataclass RAGConfig if needed
                if rag_cfg is not None and hasattr(rag_cfg, "to_rag_config"):
                    rag_cfg = rag_cfg.to_rag_config()
                self.llm_orchestrator = create_orchestrator(
                    polygon_api_key=polygon_key,
                    enable_strategy_tuning=self.agents_config.enable_strategy_tuning,
                    provider=self.agents_config.llm_provider,
                    rag_config=rag_cfg,
                )
                logger.info("LLM agent orchestrator enabled")
            except Exception as e:
                logger.warning(f"Failed to initialize LLM orchestrator: {e}")
        
        # Initialize regime detection (if enabled)
        self.regime_config = settings.regime
        self.hmm_detector: HMMRegimeDetector | None = None
        self.wasserstein_detector: WassersteinShiftDetector | None = None
        self.bocpd_detector: BOCPDDetector | None = None
        self.consensus_detector: ConsensusDetector | None = None
        self.regime_aggregator: RegimeAwareAggregator | None = None
        
        if self.regime_config.enabled:
            detector_type = getattr(self.regime_config, "detector", "hmm")
            
            if detector_type == "consensus":
                # Consensus detector (runs both BOCPD + HMM in parallel)
                bocpd_config = BOCPDConfig(
                    hazard=self.regime_config.bocpd_hazard,
                    use_dynamic_hazard=self.regime_config.bocpd_use_dynamic_hazard,
                    hazard_min=self.regime_config.bocpd_hazard_min,
                    hazard_max=self.regime_config.bocpd_hazard_max,
                    hazard_vol_window=self.regime_config.bocpd_hazard_vol_window,
                    hazard_vol_z_window=self.regime_config.bocpd_hazard_vol_z_window,
                    use_volatility_scaling=self.regime_config.bocpd_use_volatility_scaling,
                    vol_scale_window=self.regime_config.bocpd_vol_scale_window,
                    mu0=self.regime_config.bocpd_mu0,
                    kappa0=self.regime_config.bocpd_kappa0,
                    alpha0=self.regime_config.bocpd_alpha0,
                    beta0=self.regime_config.bocpd_beta0,
                    erl_stress=self.regime_config.bocpd_erl_stress,
                    erl_risk_off=self.regime_config.bocpd_erl_risk_off,
                    erl_sideways=self.regime_config.bocpd_erl_sideways,
                    cp_shift_mild=self.regime_config.bocpd_cp_shift_mild,
                    cp_shift_moderate=self.regime_config.bocpd_cp_shift_moderate,
                    cp_shift_severe=self.regime_config.bocpd_cp_shift_severe,
                    max_run_length=self.regime_config.bocpd_max_run_length,
                    risk_on_vol_scale=self.regime_config.risk_on_vol_scale,
                    sideways_vol_scale=self.regime_config.sideways_vol_scale,
                    risk_off_vol_scale=self.regime_config.risk_off_vol_scale,
                    stress_vol_scale=self.regime_config.stress_vol_scale,
                    high_entropy_shrinkage=self.regime_config.high_entropy_shrinkage,
                )
                hmm_config = HMMConfig(
                    n_regimes=self.regime_config.hmm_n_regimes,
                    lookback_weeks=self.regime_config.hmm_lookback_weeks,
                    min_observations=self.regime_config.hmm_min_observations,
                )
                wasserstein_config = WassersteinConfig(
                    short_window=self.regime_config.wasserstein_short_window,
                    long_window=self.regime_config.wasserstein_long_window,
                    z_threshold_moderate=self.regime_config.wasserstein_z_threshold,
                )
                consensus_config = ConsensusConfig(
                    bocpd_config=bocpd_config,
                    hmm_config=hmm_config,
                    wasserstein_config=wasserstein_config,
                    policy="conservative",
                )
                self.consensus_detector = ConsensusDetector(consensus_config)
                # Set bocpd_detector reference so BOCPD features and existing
                # call sites work transparently
                self.bocpd_detector = self.consensus_detector.bocpd
                logger.info("Consensus regime detector enabled (BOCPD + HMM)")
            elif detector_type == "bocpd":
                # BOCPD detector (replaces both HMM + Wasserstein)
                bocpd_config = BOCPDConfig(
                    hazard=self.regime_config.bocpd_hazard,
                    use_dynamic_hazard=self.regime_config.bocpd_use_dynamic_hazard,
                    hazard_min=self.regime_config.bocpd_hazard_min,
                    hazard_max=self.regime_config.bocpd_hazard_max,
                    hazard_vol_window=self.regime_config.bocpd_hazard_vol_window,
                    hazard_vol_z_window=self.regime_config.bocpd_hazard_vol_z_window,
                    use_volatility_scaling=self.regime_config.bocpd_use_volatility_scaling,
                    vol_scale_window=self.regime_config.bocpd_vol_scale_window,
                    mu0=self.regime_config.bocpd_mu0,
                    kappa0=self.regime_config.bocpd_kappa0,
                    alpha0=self.regime_config.bocpd_alpha0,
                    beta0=self.regime_config.bocpd_beta0,
                    erl_stress=self.regime_config.bocpd_erl_stress,
                    erl_risk_off=self.regime_config.bocpd_erl_risk_off,
                    erl_sideways=self.regime_config.bocpd_erl_sideways,
                    cp_shift_mild=self.regime_config.bocpd_cp_shift_mild,
                    cp_shift_moderate=self.regime_config.bocpd_cp_shift_moderate,
                    cp_shift_severe=self.regime_config.bocpd_cp_shift_severe,
                    max_run_length=self.regime_config.bocpd_max_run_length,
                    risk_on_vol_scale=self.regime_config.risk_on_vol_scale,
                    sideways_vol_scale=self.regime_config.sideways_vol_scale,
                    risk_off_vol_scale=self.regime_config.risk_off_vol_scale,
                    stress_vol_scale=self.regime_config.stress_vol_scale,
                    high_entropy_shrinkage=self.regime_config.high_entropy_shrinkage,
                )
                self.bocpd_detector = BOCPDDetector(bocpd_config)
                logger.info("BOCPD regime detector enabled (replaces HMM + Wasserstein)")
            else:
                # Legacy HMM + Wasserstein
                try:
                    hmm_config = HMMConfig(
                        n_regimes=self.regime_config.hmm_n_regimes,
                        lookback_weeks=self.regime_config.hmm_lookback_weeks,
                        min_observations=self.regime_config.hmm_min_observations,
                    )
                    self.hmm_detector = HMMRegimeDetector(hmm_config)
                    logger.info(f"HMM regime detector enabled with {self.regime_config.hmm_n_regimes} regimes")
                except ImportError:
                    logger.warning("hmmlearn not installed - HMM regime detection disabled")
                
                wasserstein_config = WassersteinConfig(
                    short_window=self.regime_config.wasserstein_short_window,
                    long_window=self.regime_config.wasserstein_long_window,
                    z_threshold_moderate=self.regime_config.wasserstein_z_threshold,
                )
                self.wasserstein_detector = WassersteinShiftDetector(wasserstein_config)
                logger.info("Wasserstein shift detector enabled")
            
            # Create regime-aware aggregator with configured adjustments
            # Use canonical mapping helper
            agg_method = map_combination_to_aggregation(
                settings.signals.combination_method
            )
            self.regime_aggregator = RegimeAwareAggregator(
                method=agg_method,
                base_shrinkage=0.3,  # Default shrinkage
            )
        
        # Initialize adaptive rebalancing controller (if enabled)
        self.adaptive_rebalance_config = settings.adaptive_rebalance
        self.adaptive_controller: AdaptiveRebalanceController | None = None
        
        if self.adaptive_rebalance_config.enabled:
            adaptive_config = AdaptiveRebalanceConfig(
                enabled=True,
                max_interval_weeks=self.adaptive_rebalance_config.max_interval_weeks,
                min_interval_weeks=self.adaptive_rebalance_config.min_interval_weeks,
                regime_change_enabled=self.adaptive_rebalance_config.regime_change_enabled,
                regime_entropy_threshold=self.adaptive_rebalance_config.regime_entropy_threshold,
                structural_break_enabled=self.adaptive_rebalance_config.structural_break_enabled,
                wasserstein_z_threshold=self.adaptive_rebalance_config.wasserstein_z_threshold,
                trend_detection_enabled=self.adaptive_rebalance_config.trend_detection_enabled,
                trend_short_window=self.adaptive_rebalance_config.trend_short_window,
                trend_long_window=self.adaptive_rebalance_config.trend_long_window,
                trend_reversal_threshold=self.adaptive_rebalance_config.trend_reversal_threshold,
                volatility_trigger_enabled=self.adaptive_rebalance_config.volatility_trigger_enabled,
                volatility_spike_threshold=self.adaptive_rebalance_config.volatility_spike_threshold,
                volatility_lookback=self.adaptive_rebalance_config.volatility_lookback,
                drawdown_trigger_enabled=self.adaptive_rebalance_config.drawdown_trigger_enabled,
                drawdown_threshold=self.adaptive_rebalance_config.drawdown_threshold,
                drawdown_lookback=self.adaptive_rebalance_config.drawdown_lookback,
                drift_trigger_enabled=self.adaptive_rebalance_config.drift_trigger_enabled,
                drift_threshold=self.adaptive_rebalance_config.drift_threshold,
                crisis_exposure_min=self.adaptive_rebalance_config.crisis_exposure_min,
                trend_exposure_boost=self.adaptive_rebalance_config.trend_exposure_boost,
                neutral_exposure=self.adaptive_rebalance_config.neutral_exposure,
            )
            self.adaptive_controller = AdaptiveRebalanceController(adaptive_config)
            logger.info("Adaptive rebalancing controller enabled")
        
        # Map enabled models
        self.enabled_models = settings.models.enabled_models
        
        # Random state for reproducibility
        np.random.seed(settings.evaluation.random_seed)
    
    def _get_rebalance_dates(
        self,
        index: pd.DatetimeIndex,
        feature_warmup_applied: int = 0,
    ) -> pd.DatetimeIndex:
        """
        Generate rebalance dates from data index.
        
        Uses the configured rebalance frequency (e.g., 'W-FRI').
        Skips periods at the start where there's insufficient training data.
        
        The minimum warmup before first valid rebalance is:
        - val_window_weeks (validation consumes this data)
        - Plus at least 10 periods for training (hardcoded minimum)
        
        The configured warmup_weeks is treated as a MINIMUM warmup on top
        of the feature engine warmup, but the actual warmup may be larger
        if val_window + min_train exceeds it.
        
        Args:
            index: Date index of the data (after feature computation).
            feature_warmup_applied: Number of periods already dropped by feature engine.
        """
        # Resample to get rebalance dates
        freq = self.split_config.rebalance_frequency
        
        # Get weekly dates aligned to the frequency
        date_range = pd.date_range(
            start=index.min(),
            end=index.max(),
            freq=freq,
        )
        
        # Only keep dates that are in our data
        rebalance_dates = date_range[date_range.isin(index)]
        
        # Calculate minimum warmup needed for valid training:
        # - val_window uses up data before the rebalance date
        # - We need at least 10 training samples before the validation window
        val_window = self.split_config.val_window_weeks
        min_train_samples = 10
        implicit_warmup = val_window + min_train_samples
        
        # The configured warmup_weeks should be the TOTAL warmup from original data start.
        # If feature engine already applied some warmup, reduce our additional warmup.
        # But we must also account for the implicit warmup from val_window + min_train.
        warmup_weeks = self.split_config.warmup_weeks
        effective_warmup = max(0, warmup_weeks - feature_warmup_applied)
        
        # The actual warmup applied to rebalance dates is the max of:
        # - User-configured warmup (minus feature warmup already applied)
        # - Implicit warmup from val_window + min_train
        actual_warmup = max(effective_warmup, implicit_warmup)
        
        if len(rebalance_dates) > actual_warmup:
            rebalance_dates = rebalance_dates[actual_warmup:]
        
        return rebalance_dates
    
    def _get_feature_warmup_periods(self) -> int:
        """
        Get the number of warmup periods applied by the feature engine.
        
        The feature engine drops rows at the start of the data for:
        - Rolling window features (26 weeks default)
        - Wavelet features (52 weeks if enabled)
        
        This is used to avoid double-counting warmup in rebalance date calculation.
        """
        from src.data.features_v2 import WARMUP_PERIODS
        
        feature_config = self.settings.features
        warmup = WARMUP_PERIODS  # Default 26
        
        # If wavelets enabled, more warmup is applied
        if feature_config.wavelet_features.enabled:
            warmup = max(warmup, feature_config.wavelet_features.min_window)
        
        return warmup
    
    def _get_train_val_indices(
        self,
        rebalance_date: pd.Timestamp,
        all_dates: pd.DatetimeIndex,
    ) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
        """
        Get train and validation date indices for a rebalance date.
        
        Train: all data before validation window
        Validation: last val_window_weeks before rebalance_date
        
        NOTE: Neither includes rebalance_date or any data after it.
        """
        # Get position of rebalance date
        reb_pos = all_dates.get_loc(rebalance_date)
        
        val_weeks = self.split_config.val_window_weeks
        train_window = self.split_config.train_window_weeks
        
        # Validation indices: [reb_pos - val_weeks, reb_pos - 1]
        val_end_pos = reb_pos - 1  # Don't include rebalance date
        val_start_pos = max(0, reb_pos - val_weeks)
        
        val_indices = all_dates[val_start_pos : val_end_pos + 1]
        
        # Train indices: everything before validation
        if train_window == "expanding":
            train_end_pos = val_start_pos - 1
            train_start_pos = 0
        else:
            train_end_pos = val_start_pos - 1
            train_start_pos = max(0, train_end_pos - train_window + 1)
        
        if train_end_pos >= 0:
            train_indices = all_dates[train_start_pos : train_end_pos + 1]
        else:
            train_indices = pd.DatetimeIndex([])
        
        return train_indices, val_indices
    
    def _create_models(self) -> dict[tuple[str, str], ModelProvider]:
        """
        Create model instances for each (model_type, asset) pair.
        
        Returns:
            Dictionary mapping (model_type, asset) to ModelProvider.
        """
        models = {}
        
        for model_name in self.enabled_models:
            for ticker in self.tickers:
                # Skip synthetic CASH asset — no features or prices to model
                if self._cash_enabled and ticker == self._cash_ticker:
                    continue
                model = create_model(model_name, self.settings.models)
                models[(model_name, ticker)] = model
        
        return models
    
    def _add_bocpd_features(
        self,
        features: pd.DataFrame,
        returns: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Add BOCPD-derived features to existing feature DataFrame.
        
        Runs BOCPD independently on each ticker's return series and adds
        features: bocpd_cp_prob, bocpd_erl, bocpd_erl_norm, bocpd_run_mean,
        bocpd_run_var, bocpd_regime_id, bocpd_entropy.
        
        Args:
            features: Multi-level feature DataFrame (ticker, feature).
            returns: Weekly returns DataFrame.
        
        Returns:
            Features with BOCPD columns appended for each ticker.
        """
        from src.regime.bocpd_detector import run_bocpd_on_series, BOCPDConfig as _BOCPDCfg
        
        # Use same config as the detector
        bocpd_cfg = self.bocpd_detector.config if self.bocpd_detector else _BOCPDCfg()
        
        bocpd_features_list = []
        
        for ticker in self.tickers:
            if ticker not in returns.columns:
                continue
            # Check if this ticker is in the features
            if ticker not in features.columns.get_level_values("ticker"):
                continue
            
            ticker_returns = returns[ticker].dropna()
            if len(ticker_returns) < 10:
                continue
            
            try:
                # Run BOCPD on this ticker's returns
                bocpd_df = run_bocpd_on_series(ticker_returns, bocpd_cfg)
                
                # Select features to add
                feat_cols = ["cp_prob", "erl", "erl_norm", "run_mean", "run_var",
                             "regime_id", "entropy"]
                
                for col in feat_cols:
                    if col in bocpd_df.columns:
                        col_name = f"bocpd_{col}"
                        series = bocpd_df[col].reindex(features.index)
                        # Create multi-index column matching the features format
                        mi_col = pd.MultiIndex.from_tuples(
                            [(ticker, col_name)], names=["ticker", "feature"]
                        )
                        bocpd_features_list.append(
                            pd.DataFrame(series.values, index=features.index,
                                         columns=mi_col)
                        )
            except Exception as e:
                logger.warning(f"BOCPD feature computation failed for {ticker}: {e}")
                continue
        
        if bocpd_features_list:
            bocpd_combined = pd.concat(bocpd_features_list, axis=1)
            # Fill NaN from warmup with forward/backward fill
            bocpd_combined = bocpd_combined.ffill().bfill().fillna(0.0)
            features = pd.concat([features, bocpd_combined], axis=1)
            logger.info(
                f"Added {len(bocpd_features_list)} BOCPD feature columns "
                f"({len(bocpd_features_list) // max(len(self.tickers), 1)} features per ticker)"
            )
        
        return features
    
    def _fit_models(
        self,
        models: dict[tuple[str, str], ModelProvider],
        features_train: pd.DataFrame,
        target_train: pd.Series,
        returns_train: pd.DataFrame,
        prices_train: pd.DataFrame,
        features_val: pd.DataFrame | None = None,
        target_val: pd.Series | None = None,
    ) -> None:
        """
        Fit all models on training data.
        
        Different models may need different inputs:
        - GBM/Bayesian: features -> target (GBM uses val data for early stopping)
        - Kalman: log-prices
        """
        for (model_name, ticker), model in models.items():
            input_type = get_model_input_type(model_name)
            
            if input_type == "features":
                # Filter features for this ticker
                ticker_cols = [c for c in features_train.columns if ticker in c]
                X = features_train[ticker_cols]
                y = target_train[ticker] if ticker in target_train.columns else target_train
                
                if X.shape[1] > 0 and len(X) > 0 and len(y) > 0:
                    # Align X and y
                    common_idx = X.index.intersection(y.dropna().index)
                    if len(common_idx) > 0:
                        # Prepare validation data for models that support early stopping
                        fit_kwargs: dict = {}
                        if features_val is not None and len(features_val) > 0:
                            val_ticker_cols = [c for c in features_val.columns if ticker in c]
                            X_v = features_val[val_ticker_cols]
                            y_v = target_val[ticker] if ticker in target_val.columns else target_val
                            val_common = X_v.index.intersection(y_v.dropna().index)
                            if len(val_common) >= 5:
                                fit_kwargs["X_val"] = X_v.loc[val_common]
                                fit_kwargs["y_val"] = y_v.loc[val_common]
                        model.fit(X.loc[common_idx], y.loc[common_idx], **fit_kwargs)
                else:
                    logger.debug(f"Skipping {model_name}/{ticker}: no features ({X.shape[1]} cols)")
            
            elif input_type in ("prices", "log_prices"):
                # Kalman uses log-prices
                if ticker in prices_train.columns:
                    price_series = prices_train[ticker].dropna()
                    if len(price_series) > 0:
                        # Convert to log-prices for Kalman
                        log_prices = np.log(price_series)
                        log_prices.name = ticker
                        # Pass log-prices as y (Kalman API expects y, not X)
                        model.fit(pd.DataFrame(), log_prices)
    
    def _predict_models(
        self,
        models: dict[tuple[str, str], ModelProvider],
        features: pd.DataFrame,
        prices: pd.DataFrame,
        as_of_date: pd.Timestamp,
    ) -> dict[str, dict[str, ModelOutput]]:
        """
        Generate predictions from all models.
        
        Returns:
            {model_name: {asset: ModelOutput}}.
        """
        predictions: dict[str, dict[str, ModelOutput]] = {}
        
        for (model_name, ticker), model in models.items():
            if model_name not in predictions:
                predictions[model_name] = {}
            
            input_type = get_model_input_type(model_name)
            
            try:
                if input_type == "features":
                    ticker_cols = [c for c in features.columns if ticker in c]
                    X = features[ticker_cols]
                    
                    if X.shape[1] > 0 and len(X) > 0:
                        # Use predict_single for as-of prediction
                        output = model.predict_single(X)
                        predictions[model_name][ticker] = output
                
                elif input_type in ("prices", "log_prices"):
                    # Kalman was already fitted on log-prices, just need to predict
                    if ticker in prices.columns:
                        price_series = prices[ticker].dropna()
                        if len(price_series) > 0:
                            # For Kalman, we update with the latest log-price and get prediction
                            # The model already has state from fitting, predict_single uses that
                            output = model.predict_single(pd.DataFrame())
                            predictions[model_name][ticker] = output
            
            except Exception as e:
                logger.warning(f"Prediction failed for {model_name}/{ticker}: {e}")
                # Use default conservative estimate
                predictions[model_name][ticker] = ModelOutput(mu=0.0, sigma=0.02)
        
        return predictions
    
    def _calibrate_sigmas(
        self,
        models: dict[tuple[str, str], ModelProvider],
        features_val: pd.DataFrame,
        target_val: pd.Series,
        prices_val: pd.DataFrame,
    ) -> CalibratorState:
        """
        Calibrate model sigmas using validation data.
        
        For each model and asset:
        1. Generate predictions on validation data
        2. Compute calibration factor from residuals
        
        Returns:
            CalibratorState with calibration factors.
        """
        if not self.calibration_config.enabled:
            return CalibratorState()
        
        validation_data: dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        
        for (model_name, ticker), model in models.items():
            if model_name not in validation_data:
                validation_data[model_name] = {}
            
            input_type = get_model_input_type(model_name)
            
            try:
                if input_type == "features":
                    ticker_cols = [c for c in features_val.columns if ticker in c]
                    X_val = features_val[ticker_cols]
                    y_val_series = target_val[ticker] if ticker in target_val.columns else target_val
                    
                    # Align
                    common_idx = X_val.index.intersection(y_val_series.dropna().index)
                    if len(common_idx) >= 3:
                        X_aligned = X_val.loc[common_idx]
                        y_aligned = y_val_series.loc[common_idx]
                        
                        mu_val, sigma_val = model.predict(X_aligned)
                        validation_data[model_name][ticker] = (
                            y_aligned.values,
                            mu_val,
                            sigma_val,
                        )
                
                elif input_type in ("prices", "log_prices"):
                    if ticker in prices_val.columns:
                        # For Kalman, generate rolling one-step-ahead predictions
                        # Use the validation period to compute prediction errors
                        price_series = prices_val[ticker].dropna()
                        if len(price_series) >= 5:
                            log_prices = np.log(price_series.values)
                            
                            # Generate one-step-ahead predictions by updating filter
                            # and predicting next step for each observation
                            n = len(log_prices)
                            actual_returns = np.diff(log_prices)  # Log returns
                            pred_returns = np.zeros(n - 1)
                            pred_sigmas = np.zeros(n - 1)
                            
                            # Get prediction for each step
                            for i in range(n - 1):
                                try:
                                    mu, sigma = model.update_with_observation(
                                        ticker, log_prices[i]
                                    )
                                    pred_returns[i] = mu
                                    pred_sigmas[i] = sigma
                                except Exception:
                                    pred_returns[i] = 0.0
                                    pred_sigmas[i] = 0.02
                            
                            validation_data[model_name][ticker] = (
                                actual_returns,
                                pred_returns,
                                pred_sigmas,
                            )
            
            except Exception as e:
                logger.debug(f"Calibration failed for {model_name}/{ticker}: {e}")
        
        return self.calibrator.calibrate_all_models(validation_data)
    
    def _apply_calibration_to_predictions(
        self,
        predictions: dict[str, dict[str, ModelOutput]],
        calibration_state: CalibratorState,
    ) -> dict[str, dict[str, ModelOutput]]:
        """
        Apply calibration factors to model predictions.
        
        Returns new predictions dict with calibrated sigmas.
        """
        calibrated = {}
        
        for model_name, asset_preds in predictions.items():
            calibrated[model_name] = {}
            
            for asset, output in asset_preds.items():
                scale_factor = calibration_state.get_factor(model_name, asset)
                calibrated_sigma = self.calibrator.apply_calibration(
                    output.sigma,
                    scale_factor,
                )
                
                calibrated[model_name][asset] = ModelOutput(
                    mu=output.mu,
                    sigma=float(calibrated_sigma),
                    diagnostics=output.diagnostics,
                )
        
        return calibrated
    
    def _aggregate_predictions(
        self,
        predictions: dict[str, dict[str, ModelOutput]],
    ) -> tuple[dict[str, float], dict[str, float], dict[str, dict[str, float]]]:
        """
        Aggregate predictions across models for each asset.
        
        Returns:
            (mu_by_asset, sigma_by_asset, weights_by_asset).
            weights_by_asset: {asset: {model: weight}}.
        """
        # Use canonical mapping helper
        agg_method = map_combination_to_aggregation(
            self.settings.signals.combination_method
        )
        aggregator = ForecastAggregator(
            method=agg_method,
            sigma_floor=self.settings.signals.sigma_floor,
        )
        
        mu_by_asset: dict[str, float] = {}
        sigma_by_asset: dict[str, float] = {}
        weights_by_asset: dict[str, dict[str, float]] = {}
        
        for asset in self.tickers:
            # Collect all model predictions for this asset
            asset_outputs: dict[str, ModelOutput] = {}
            for model_name in predictions:
                if asset in predictions[model_name]:
                    asset_outputs[model_name] = predictions[model_name][asset]
            
            if not asset_outputs:
                mu_by_asset[asset] = 0.0
                sigma_by_asset[asset] = 0.02
                weights_by_asset[asset] = {}
                continue
            
            # Use aggregate_for_asset when ADAPTIVE to pass asset context
            from src.signals.forecast_aggregator import AggregationMethod
            if aggregator.method == AggregationMethod.ADAPTIVE:
                result = aggregator.aggregate_for_asset(asset_outputs, asset=asset)
            else:
                result = aggregator.aggregate(asset_outputs)
            mu_by_asset[asset] = result.mu
            sigma_by_asset[asset] = result.sigma
            weights_by_asset[asset] = result.weights or {}
        
        return mu_by_asset, sigma_by_asset, weights_by_asset
    
    def _aggregate_predictions_with_regime(
        self,
        predictions: dict[str, dict[str, ModelOutput]],
        regime_state: dict[str, Any] | None,
        shift_state: dict[str, Any] | None,
    ) -> tuple[dict[str, float], dict[str, float], dict[str, dict[str, float]]]:
        """
        Aggregate predictions with regime-aware adjustments.
        
        Applies entropy-based shrinkage and regime-dependent volatility scaling.
        
        Args:
            predictions: {model_name: {asset: ModelOutput}}.
            regime_state: Regime detection output dict.
            shift_state: Shift detection output dict.
            
        Returns:
            (mu_by_asset, sigma_by_asset, weights_by_asset).
        """
        if self.regime_aggregator is None:
            return self._aggregate_predictions(predictions)
        
        mu_by_asset: dict[str, float] = {}
        sigma_by_asset: dict[str, float] = {}
        weights_by_asset: dict[str, dict[str, float]] = {}
        
        for asset in self.tickers:
            # Collect all model predictions for this asset
            asset_outputs: dict[str, ModelOutput] = {}
            for model_name in predictions:
                if asset in predictions[model_name]:
                    asset_outputs[model_name] = predictions[model_name][asset]
            
            if not asset_outputs:
                mu_by_asset[asset] = 0.0
                sigma_by_asset[asset] = 0.02
                weights_by_asset[asset] = {}
                continue
            
            # Use regime-aware aggregation with asset context for ADAPTIVE
            result = self.regime_aggregator.aggregate_with_regime(
                asset_outputs, regime_state, shift_state, asset=asset
            )
            mu_by_asset[asset] = result.mu
            sigma_by_asset[asset] = result.sigma
            weights_by_asset[asset] = result.weights or {}
        
        return mu_by_asset, sigma_by_asset, weights_by_asset

    def _compute_confidence_score(
        self,
        mu_by_asset: dict[str, float],
        sigma_by_asset: dict[str, float],
    ) -> tuple[float, dict[str, float]]:
        """
        Compute portfolio-level confidence score from aggregated forecasts.
        
        Score for each asset i = |mu_i| / (sigma_i + epsilon).
        Confidence = mean(top_k scores) if top_k set, else mean(all scores).
        
        Args:
            mu_by_asset: Expected returns per asset.
            sigma_by_asset: Uncertainty per asset.
            
        Returns:
            (confidence_score, per_asset_scores).
        """
        eps = 1e-8
        scores: dict[str, float] = {}
        
        # Get cash ticker if present
        cash_ticker = self.settings.universe.cash_ticker.upper()
        
        for asset in mu_by_asset:
            # Skip CASH in confidence calculation
            if asset.upper() == cash_ticker:
                continue
            mu = mu_by_asset[asset]
            sigma = sigma_by_asset.get(asset, 0.02)
            scores[asset] = abs(mu) / (sigma + eps)
        
        if not scores:
            return 0.0, {}
        
        # Use top_k if configured
        top_k = self.settings.exposure_gating.top_k
        score_values = sorted(scores.values(), reverse=True)
        
        if top_k is not None and top_k < len(score_values):
            confidence = float(np.mean(score_values[:top_k]))
        else:
            confidence = float(np.mean(score_values))
        
        return confidence, scores

    def _compute_exposure_scale(self, confidence: float) -> float:
        """
        Compute exposure scale factor based on confidence.
        
        Uses a linear ramp between low_threshold and high_threshold.
        
        Args:
            confidence: Portfolio confidence score.
            
        Returns:
            Exposure scale factor g in [min_exposure, 1.0].
        """
        gating = self.settings.exposure_gating
        low = gating.low_threshold
        high = gating.high_threshold
        min_exp = gating.min_exposure
        
        # Linear ramp
        if confidence <= low:
            raw_g = 0.0
        elif confidence >= high:
            raw_g = 1.0
        else:
            raw_g = (confidence - low) / (high - low)
        
        # Scale to [min_exposure, 1.0]
        g = min_exp + (1.0 - min_exp) * raw_g
        return float(np.clip(g, min_exp, 1.0))

    def _apply_exposure_gating(
        self,
        weights: np.ndarray,
        exposure_scale: float,
        cash_idx: int | None,
    ) -> np.ndarray:
        """
        Apply exposure gating by scaling non-cash weights and assigning remainder to CASH.
        
        Args:
            weights: Optimized portfolio weights (n,).
            exposure_scale: Scale factor g in [0, 1].
            cash_idx: Index of CASH in tickers, or None if no CASH.
            
        Returns:
            Gated weights with CASH absorbing unscaled exposure.
        """
        if cash_idx is None or exposure_scale >= 1.0:
            return weights
        
        w = weights.copy()
        n = len(w)
        
        # Scale non-cash weights
        non_cash_mask = np.ones(n, dtype=bool)
        non_cash_mask[cash_idx] = False
        
        w[non_cash_mask] *= exposure_scale
        
        # Assign remainder to CASH
        non_cash_sum = float(np.sum(w[non_cash_mask]))
        w[cash_idx] = 1.0 - non_cash_sum
        
        # Ensure CASH weight is within bounds
        weight_min, weight_max = self.settings.constraints.get_weight_bounds()
        w[cash_idx] = float(np.clip(w[cash_idx], weight_min, weight_max))
        
        # Renormalize if needed
        total = float(np.sum(w))
        if abs(total - 1.0) > 1e-6:
            logger.warning(f"Exposure gating caused weights sum={total:.4f}, renormalizing")
            w = w / total
        
        return w

    def run(
        self,
        start_date: pd.Timestamp | None = None,
        end_date: pd.Timestamp | None = None,
        max_rebalances: int | None = None,
    ) -> BacktestResultV2:
        """
        Run the walk-forward backtest.
        
        Args:
            start_date: Optional start date (default: after warmup).
            end_date: Optional end date (default: end of data).
            max_rebalances: Optional limit on number of rebalances (for testing).
            
        Returns:
            BacktestResultV2 with all results and diagnostics.
        """
        logger.info("Starting BacktestEngineV2...")
        
        # Load processed data
        prices, returns = self.preprocessor.load_processed()
        
        # Inject CASH asset if enabled — use time-varying T-bill yield
        if self._cash_enabled and self._cash_ticker not in returns.columns:
            yield_ticker = getattr(
                self.settings.universe, "cash_yield_ticker", "^IRX"
            )
            cash_returns = download_cash_yield(
                start_date=str(returns.index.min().date()),
                end_date=str(returns.index.max().date()),
                yield_ticker=yield_ticker,
                weekly_index=returns.index,
            )
            returns[self._cash_ticker] = cash_returns.values
            # Build a synthetic price series from compounded cash returns
            prices[self._cash_ticker] = (1.0 + returns[self._cash_ticker]).cumprod()
            avg_annual = returns[self._cash_ticker].mean() * 52 * 100
            logger.info(
                f"CASH asset injected with time-varying T-bill yield "
                f"(avg {avg_annual:.2f}% pa) from {yield_ticker}"
            )
        
        # DEBUG: Log raw data range
        logger.info(f"[DEBUG] Raw data - prices: {prices.index.min()} to {prices.index.max()}, {len(prices)} rows")
        logger.info(f"[DEBUG] Raw data - returns: {returns.index.min()} to {returns.index.max()}, {len(returns)} rows")
        
        # Compute features and target
        features = self.feature_engine.compute_features(returns, prices)
        target = self.feature_engine.compute_target(returns, horizon=1)
        
        # Add BOCPD features if enabled
        if (
            self.bocpd_detector is not None
            and getattr(self.regime_config, "bocpd_features_enabled", False)
        ):
            features = self._add_bocpd_features(features, returns)
        
        # DEBUG: Log after feature computation
        logger.info(f"[DEBUG] After features: {features.index.min()} to {features.index.max()}, {len(features)} rows")
        logger.info(f"[DEBUG] After target: {target.index.min()} to {target.index.max()}, {len(target)} rows")
        
        # Align all data
        common_idx = features.index.intersection(target.index).intersection(returns.index)
        features = features.loc[common_idx]
        target = target.loc[common_idx]
        returns = returns.loc[common_idx]
        prices = prices.loc[common_idx]
        
        logger.info(f"[DEBUG] After alignment (common_idx): {common_idx.min()} to {common_idx.max()}, {len(common_idx)} rows")
        logger.info(f"Data range: {common_idx.min()} to {common_idx.max()}")
        logger.info(f"Total periods: {len(common_idx)}")
        
        # Calculate feature warmup that was applied
        # Feature engine drops rows for rolling windows and wavelet min_window
        feature_warmup = self._get_feature_warmup_periods()
        warmup_weeks = self.split_config.warmup_weeks
        val_window = self.split_config.val_window_weeks
        min_train = 10
        implicit_warmup = val_window + min_train
        effective_warmup = max(0, warmup_weeks - feature_warmup)
        actual_warmup = max(effective_warmup, implicit_warmup)
        
        # Log warmup information
        total_warmup = feature_warmup + actual_warmup
        logger.info(f"Warmup breakdown: {feature_warmup} weeks (features) + {actual_warmup} weeks (training) = {total_warmup} weeks total")
        if actual_warmup > effective_warmup:
            logger.warning(
                f"Note: Validation window ({val_window} weeks) + minimum training ({min_train} samples) "
                f"requires {implicit_warmup} weeks before first prediction. "
                f"Consider reducing val_window_weeks if earlier backtest start is needed."
            )
        
        # Get rebalance dates (accounting for feature warmup already applied)
        rebalance_dates = self._get_rebalance_dates(common_idx, feature_warmup)
        logger.info(f"[DEBUG] Rebalance dates: first={rebalance_dates[0] if len(rebalance_dates) > 0 else 'N/A'}, last={rebalance_dates[-1] if len(rebalance_dates) > 0 else 'N/A'}, count={len(rebalance_dates)}")
        
        if start_date is not None:
            rebalance_dates = rebalance_dates[rebalance_dates >= start_date]
            logger.info(f"[DEBUG] After start_date filter ({start_date}): {len(rebalance_dates)} rebalances")
        if end_date is not None:
            rebalance_dates = rebalance_dates[rebalance_dates <= end_date]
            logger.info(f"[DEBUG] After end_date filter ({end_date}): {len(rebalance_dates)} rebalances")
        if max_rebalances is not None:
            rebalance_dates = rebalance_dates[:max_rebalances]
        
        logger.info(f"Running backtest over {len(rebalance_dates)} rebalances...")
        
        # Log aggregation method once per run
        agg_method = self.settings.signals.combination_method
        agg_method_str = agg_method.value if hasattr(agg_method, 'value') else str(agg_method)
        logger.info(f"Aggregation method: {agg_method_str}")
        
        # Create models
        models = self._create_models()
        
        # Initialize stress scenarios
        self.stress_tester.generate_scenarios(returns)
        scenario_returns = self.stress_tester.get_scenario_matrix(self.tickers)
        
        # Tracking
        rebalance_records: list[RebalanceRecord] = []
        weights_history: list[dict[str, float]] = []
        weights_dates: list[pd.Timestamp] = []
        portfolio_returns: list[float] = []
        return_dates: list[pd.Timestamp] = []  # Track dates for each return
        prev_weights: np.ndarray | None = None
        
        # Infeasibility tracking
        infeasible_count = 0  # CVXPY status in {"infeasible", "infeasible_inaccurate"}
        non_optimal_count = 0  # CVXPY status not in {"optimal", "optimal_inaccurate"}
        repair_count = 0  # Optimizer repair invoked
        fallback_count = 0  # Equal-weight fallback used
        stress_repair_count = 0  # Stress test repair invoked
        turnover_slack_total = 0.0  # Accumulated turnover slack
        
        # Aggregation tracking
        all_aggregator_weights: list[dict[str, dict[str, float]]] = []
        all_calibration_states: list[CalibratorState] = []
        
        # Decision trace records (stored in memory, saved later by ArtifactLogger)
        decision_trace_records: list[DecisionTraceRecord] = []
        
        # Sharpe debug records for low-Sharpe diagnosis
        sharpe_debug_records: list[SharpeDebugRecord] = []
        # Adaptive rebalancing tracking
        adaptive_trigger_info: dict[str, Any] | None = None
        skipped_dates_count = 0
        
        for i, reb_date in enumerate(rebalance_dates):
            logger.debug(f"Candidate {i+1}/{len(rebalance_dates)}: {reb_date.date()}")
            
            # --- Adaptive Rebalancing Check ---
            # For adaptive mode, check if we should rebalance at this date.
            # We need to do regime detection first to inform the trigger check.
            if self.adaptive_controller is not None:
                # Get returns up to this date for trigger analysis
                returns_for_trigger = returns.loc[returns.index <= reb_date]
                
                # Pre-compute regime/shift state for trigger check
                trigger_regime_state: dict[str, Any] | None = None
                trigger_shift_state: dict[str, Any] | None = None
                
                if self.regime_config.enabled:
                    if self.consensus_detector is not None and len(returns_for_trigger) > 10:
                        try:
                            regime_out, shift_out = self.consensus_detector.detect(
                                returns_for_trigger.mean(axis=1), reb_date
                            )
                            trigger_regime_state = regime_out.to_dict()
                            trigger_shift_state = shift_out.to_dict()
                        except Exception:
                            pass
                    elif self.bocpd_detector is not None and len(returns_for_trigger) > 10:
                        try:
                            regime_out, shift_out = self.bocpd_detector.detect(
                                returns_for_trigger.mean(axis=1), reb_date
                            )
                            trigger_regime_state = regime_out.to_dict()
                            trigger_shift_state = shift_out.to_dict()
                        except Exception:
                            pass
                    else:
                        # Legacy HMM + Wasserstein path
                        if self.hmm_detector is not None and len(returns_for_trigger) > 52:
                            try:
                                regime_out = self.hmm_detector.detect(returns_for_trigger.mean(axis=1), reb_date)
                                trigger_regime_state = regime_out.to_dict()
                            except Exception:
                                pass
                        
                        if self.wasserstein_detector is not None and len(returns_for_trigger) > 26:
                            try:
                                shift_out = self.wasserstein_detector.detect(returns_for_trigger.mean(axis=1), reb_date)
                                trigger_shift_state = shift_out.to_dict()
                            except Exception:
                                pass
                
                # Check trigger
                trigger_result = self.adaptive_controller.check_trigger(
                    returns=returns_for_trigger,
                    as_of_date=reb_date,
                    regime_state=trigger_regime_state,
                    shift_state=trigger_shift_state,
                    current_weights=prev_weights,
                    target_weights=None,  # Will be computed if we rebalance
                )
                
                if not trigger_result.should_rebalance:
                    # Skip this date - no trigger fired
                    skipped_dates_count += 1
                    logger.debug(
                        f"Skipping {reb_date.date()}: no trigger (cooldown={trigger_result.cooldown_remaining})"
                    )
                    # Still need to track portfolio returns if we have weights
                    if prev_weights is not None:
                        # Signal decay: blend held weights toward equal-weight
                        if getattr(self.settings.signals, "signal_decay_enabled", False):
                            halflife = getattr(self.settings.signals, "signal_decay_halflife_weeks", 8.0)
                            decay = np.exp(-np.log(2) / halflife)
                            eq_w = np.ones_like(prev_weights) / len(prev_weights)
                            prev_weights = decay * prev_weights + (1 - decay) * eq_w
                            # Re-normalise to net-exposure target
                            prev_weights = prev_weights / prev_weights.sum() * self.settings.constraints.net_exposure
                            logger.debug(
                                f"Signal decay applied at {reb_date.date()}: "
                                f"decay={decay:.4f}, halflife={halflife}"
                            )
                        # Compute realized return for this period
                        next_period_idx = common_idx[common_idx > reb_date]
                        if len(next_period_idx) > 0:
                            next_date = next_period_idx[0]
                            period_returns = returns.loc[next_date].values
                            realized_ret = float(np.dot(prev_weights, period_returns))
                            portfolio_returns.append(realized_ret)
                            return_dates.append(next_date)
                    continue
                
                # Trigger fired - record it
                adaptive_trigger_info = trigger_result.to_dict()
                logger.info(
                    f"Adaptive trigger at {reb_date.date()}: {trigger_result.trigger_type.value} "
                    f"(score={trigger_result.trigger_score:.2f})"
                )
            
            # Get train/val indices
            train_idx, val_idx = self._get_train_val_indices(reb_date, common_idx)
            
            if len(train_idx) < 10:
                logger.warning(f"Insufficient training data at {reb_date}, skipping")
                continue
            
            # Split data
            features_train = features.loc[train_idx]
            target_train = target.loc[train_idx]
            prices_train = prices.loc[train_idx]
            returns_train = returns.loc[train_idx]
            
            features_val = features.loc[val_idx] if len(val_idx) > 0 else pd.DataFrame()
            target_val = target.loc[val_idx] if len(val_idx) > 0 else pd.Series()
            prices_val = prices.loc[val_idx] if len(val_idx) > 0 else pd.DataFrame()
            
            # Data up to and including rebalance date (for decision)
            decision_idx = common_idx[common_idx <= reb_date]
            features_decision = features.loc[decision_idx]
            prices_decision = prices.loc[decision_idx]
            
            # Fit models on training data (pass val data for early stopping)
            self._fit_models(
                models, features_train, target_train, returns_train, prices_train,
                features_val=features_val, target_val=target_val,
            )
            
            # Calibrate using validation data
            calibration_state = self._calibrate_sigmas(
                models, features_val, target_val, prices_val
            )
            all_calibration_states.append(calibration_state)
            
            # Generate predictions at decision point
            raw_predictions = self._predict_models(
                models, features_decision, prices_decision, reb_date
            )
            
            # Apply calibration
            calibrated_predictions = self._apply_calibration_to_predictions(
                raw_predictions, calibration_state
            )
            
            # Regime detection (if enabled)
            regime_state: dict[str, Any] | None = None
            shift_state: dict[str, Any] | None = None
            
            if self.regime_config.enabled:
                # Use returns up to the rebalance date for regime detection
                returns_for_regime = returns.loc[returns.index <= reb_date]
                
                if self.consensus_detector is not None:
                    # Consensus detector (BOCPD + HMM)
                    try:
                        regime_output, shift_output = self.consensus_detector.detect(
                            returns_for_regime.mean(axis=1), reb_date
                        )
                        regime_state = regime_output.to_dict()
                        shift_state = shift_output.to_dict()
                        logger.debug(
                            f"Consensus at {reb_date.date()}: {regime_output.regime_label} "
                            f"(ERL={regime_output.erl:.1f}, entropy={regime_output.regime_entropy:.2f})"
                        )
                        if shift_output.shift_detected:
                            logger.debug(
                                f"Consensus shift at {reb_date.date()}: "
                                f"severity={shift_output.shift_severity}, cp_prob={shift_output.cp_prob:.4f}"
                            )
                    except Exception as e:
                        logger.warning(f"Consensus detection failed at {reb_date}: {e}")
                elif self.bocpd_detector is not None:
                    # BOCPD detector (produces both regime + shift)
                    try:
                        regime_output, shift_output = self.bocpd_detector.detect(
                            returns_for_regime.mean(axis=1), reb_date
                        )
                        regime_state = regime_output.to_dict()
                        shift_state = shift_output.to_dict()
                        logger.debug(
                            f"BOCPD at {reb_date.date()}: {regime_output.regime_label} "
                            f"(ERL={regime_output.erl:.1f}, entropy={regime_output.regime_entropy:.2f})"
                        )
                        if shift_output.shift_detected:
                            logger.debug(
                                f"BOCPD shift at {reb_date.date()}: "
                                f"severity={shift_output.shift_severity}, cp_prob={shift_output.cp_prob:.4f}"
                            )
                    except Exception as e:
                        logger.warning(f"BOCPD detection failed at {reb_date}: {e}")
                else:
                    # Legacy path: HMM + Wasserstein
                    if self.hmm_detector is not None:
                        try:
                            regime_output = self.hmm_detector.detect(returns_for_regime.mean(axis=1), reb_date)
                            regime_state = regime_output.to_dict()
                            logger.debug(
                                f"Regime at {reb_date.date()}: {regime_output.regime_label} "
                                f"(entropy={regime_output.regime_entropy:.2f})"
                            )
                        except Exception as e:
                            logger.warning(f"HMM detection failed at {reb_date}: {e}")
                    
                    if self.wasserstein_detector is not None:
                        try:
                            shift_output = self.wasserstein_detector.detect(returns_for_regime.mean(axis=1), reb_date)
                            shift_state = shift_output.to_dict()
                            if shift_output.shift_detected:
                                z_val = getattr(shift_output, "wasserstein_z_score", None)
                                if z_val is None:
                                    z_val = getattr(shift_output, "z_score", None)
                                if z_val is None:
                                    z_val = shift_output.to_dict().get("wasserstein_z_score")
                                z_str = f"{z_val:.2f}" if z_val is not None else "N/A"
                                logger.debug(
                                    f"Shift detected at {reb_date.date()}: "
                                    f"severity={shift_output.shift_severity}, z={z_str}"
                                )
                        except Exception as e:
                            logger.warning(f"Wasserstein detection failed at {reb_date}: {e}")
            
            # Aggregate across models (with regime adjustments if enabled)
            if self.regime_aggregator is not None and (regime_state is not None or shift_state is not None):
                mu_by_asset, sigma_by_asset, agg_weights = self._aggregate_predictions_with_regime(
                    calibrated_predictions, regime_state, shift_state
                )
            else:
                mu_by_asset, sigma_by_asset, agg_weights = self._aggregate_predictions(
                    calibrated_predictions
                )
            
            # Handle CASH asset: set mu to current week's T-bill yield, sigma=small
            if self._cash_enabled and self._cash_ticker in self.tickers:
                # Use the actual T-bill weekly return for this date as the expected return
                if self._cash_ticker in returns.columns and reb_date in returns.index:
                    cash_mu = float(returns.loc[reb_date, self._cash_ticker])
                else:
                    cash_mu = 0.0
                mu_by_asset[self._cash_ticker] = cash_mu
                sigma_by_asset[self._cash_ticker] = 1e-6
                agg_weights[self._cash_ticker] = {}
            all_aggregator_weights.append(agg_weights)
            
            # Cross-sectional z-score normalization of expected returns
            if getattr(self.settings.signals, "cross_sectional_zscore", False):
                non_cash_tickers = [t for t in mu_by_asset if t != self._cash_ticker]
                if len(non_cash_tickers) >= 2:
                    raw_vals = np.array([mu_by_asset[t] for t in non_cash_tickers])
                    mu_mean = raw_vals.mean()
                    mu_std = raw_vals.std()
                    if mu_std > 1e-10:
                        z_vals = (raw_vals - mu_mean) / mu_std
                        if getattr(self.settings.signals, "zscore_preserve_scale", True):
                            # Rescale z-scores so mean-absolute matches original
                            original_scale = np.abs(raw_vals).mean()
                            z_scale = np.abs(z_vals).mean()
                            if z_scale > 1e-10:
                                z_vals = z_vals * (original_scale / z_scale)
                        for i, t in enumerate(non_cash_tickers):
                            mu_by_asset[t] = float(z_vals[i])
                        logger.debug(
                            f"Cross-sectional z-score applied: "
                            f"mu_std={mu_std:.6f}, tickers={non_cash_tickers}"
                        )
            
            # Asset screening: drop low-conviction assets before optimization
            screened_tickers: list[str] = []
            if getattr(self.settings.signals, "asset_screen_enabled", False):
                screen_method = getattr(self.settings.signals, "asset_screen_method", "below_median")
                min_keep = getattr(self.settings.signals, "asset_screen_min_assets", 4)
                non_cash = [t for t in mu_by_asset if t != self._cash_ticker]
                mu_vals = {t: mu_by_asset[t] for t in non_cash}

                if screen_method == "below_median":
                    median_mu = float(np.median([mu_vals[t] for t in non_cash]))
                    candidates = [t for t in non_cash if mu_vals[t] < median_mu]
                elif screen_method == "below_cash":
                    cash_mu = mu_by_asset.get(self._cash_ticker, 0.0)
                    candidates = [t for t in non_cash if mu_vals[t] < cash_mu]
                elif screen_method == "bottom_k":
                    bottom_k = getattr(self.settings.signals, "asset_screen_bottom_k", 3)
                    ranked = sorted(non_cash, key=lambda t: mu_vals[t])
                    candidates = ranked[:bottom_k]
                else:
                    candidates = []

                # Ensure we keep at least min_keep non-cash assets
                n_kept = len(non_cash) - len(candidates)
                if n_kept < min_keep:
                    # Keep the best min_keep assets, drop the rest
                    ranked_desc = sorted(non_cash, key=lambda t: mu_vals[t], reverse=True)
                    keep_set = set(ranked_desc[:min_keep])
                    candidates = [t for t in non_cash if t not in keep_set]

                # Screen out: set mu to large negative so optimizer avoids them
                for t in candidates:
                    mu_by_asset[t] = -1.0  # Strong penalty
                    screened_tickers.append(t)

                if screened_tickers:
                    kept = [t for t in non_cash if t not in screened_tickers]
                    logger.info(
                        f"Asset screen ({screen_method}): dropped {screened_tickers}, "
                        f"kept {kept}"
                    )

            # Compute exposure gating if enabled
            confidence_score = 0.0
            exposure_scale = 1.0
            confidence_scores_by_asset: dict[str, float] = {}
            
            if self.settings.exposure_gating.enabled:
                confidence_score, confidence_scores_by_asset = self._compute_confidence_score(
                    mu_by_asset, sigma_by_asset
                )
                exposure_scale = self._compute_exposure_scale(confidence_score)
                logger.debug(
                    f"Exposure gating at {reb_date.date()}: "
                    f"confidence={confidence_score:.3f}, exposure_scale={exposure_scale:.3f}"
                )
            
            # Apply adaptive rebalancing exposure recommendation if available
            if adaptive_trigger_info is not None and "recommended_exposure" in adaptive_trigger_info:
                adaptive_exposure = adaptive_trigger_info["recommended_exposure"]
                # Use the minimum of adaptive and confidence-based exposure
                if self.settings.exposure_gating.enabled:
                    exposure_scale = min(exposure_scale, adaptive_exposure)
                else:
                    exposure_scale = adaptive_exposure
                logger.debug(
                    f"Adaptive exposure adjustment: recommended={adaptive_exposure:.3f}, "
                    f"final_scale={exposure_scale:.3f}"
                )
            
            # Create SignalOutput for optimizer
            signals = SignalOutput(
                mu=mu_by_asset,
                sigma_model=sigma_by_asset,
                meta={},
                timestamp=reb_date.to_pydatetime(),
            )
            
            # Estimate covariance
            returns_up_to_date = returns.loc[returns.index <= reb_date]
            Sigma = self.cov_estimator.estimate(returns_up_to_date, reb_date)
            
            # Ensure CASH has near-zero variance for numerical stability
            if self._cash_enabled and self._cash_ticker in self.tickers:
                cash_idx = self.tickers.index(self._cash_ticker)
                # Set CASH variance to tiny value, covariances to zero
                Sigma[cash_idx, :] = 0.0
                Sigma[:, cash_idx] = 0.0
                Sigma[cash_idx, cash_idx] = 1e-10  # Near-zero but positive
            
            # ── Run agents BEFORE optimization to get constraint overrides ──
            agent_output = None
            agent_outputs_dict: dict[str, Any] | None = None
            agent_constraint_overrides: list | None = None
            
            if self.agent_orchestrator is not None:
                try:
                    # Build calibrated forecasts (mu, sigma) tuples
                    calibrated_forecasts = {
                        asset: (mu_by_asset[asset], sigma_by_asset[asset])
                        for asset in self.tickers
                    }
                    
                    # Build prev_weights_dict for agent context
                    agent_prev_weights_dict = (
                        dict(zip(self.tickers, prev_weights))
                        if prev_weights is not None
                        else {t: 0.0 for t in self.tickers}
                    )
                    
                    agent_context = create_agent_context(
                        date=reb_date,
                        tickers=self.tickers,
                        returns_history=returns_up_to_date,
                        prices_history=prices.loc[prices.index <= reb_date],
                        calibrated_forecasts=calibrated_forecasts,
                        prev_weights=agent_prev_weights_dict,
                        covariance=Sigma,
                        current_constraints=self.settings.constraints.model_dump(),
                    )
                    agent_output = self.agent_orchestrator.run(agent_context)
                    agent_outputs_dict = agent_output.to_dict()
                    agent_constraint_overrides = agent_output.constraint_overrides
                    logger.debug(
                        f"Agents ran (pre-optimize): regime={agent_output.regime_label}, "
                        f"overrides={len(agent_output.constraint_overrides)}, "
                        f"summary={agent_output.summary[:80]}..."
                    )
                except Exception as e:
                    logger.warning(f"Agent orchestrator failed at {reb_date}: {e}")
                    if self.agents_config.fail_on_error:
                        raise
            
            # Run LLM orchestrator (optional, after rule-based agents)
            llm_orchestrator_result = None
            if self.llm_orchestrator is not None:
                try:
                    # Build context if not already built by rule-based agents
                    if agent_output is None:
                        calibrated_forecasts = {
                            asset: (mu_by_asset[asset], sigma_by_asset[asset])
                            for asset in self.tickers
                        }
                        agent_prev_weights_dict = (
                            dict(zip(self.tickers, prev_weights))
                            if prev_weights is not None
                            else {t: 0.0 for t in self.tickers}
                        )
                        agent_context = create_agent_context(
                            date=reb_date,
                            tickers=self.tickers,
                            returns_history=returns_up_to_date,
                            prices_history=prices.loc[prices.index <= reb_date],
                            calibrated_forecasts=calibrated_forecasts,
                            prev_weights=agent_prev_weights_dict,
                            covariance=Sigma,
                            current_constraints=self.settings.constraints.model_dump(),
                        )
                    
                    llm_result = self.llm_orchestrator.run(
                        context=agent_context,
                        new_weights=agent_prev_weights_dict if 'agent_prev_weights_dict' in locals() else None,
                    )
                    llm_orchestrator_result = llm_result
                    if agent_outputs_dict is None:
                        agent_outputs_dict = {}
                    agent_outputs_dict["llm_orchestrator"] = {
                        "success": llm_result.success,
                        "executive_summary": llm_result.executive_summary,
                        "action_items": llm_result.action_items,
                    }
                    logger.debug(f"LLM orchestrator ran: success={llm_result.success}")
                except Exception as e:
                    logger.warning(f"LLM orchestrator failed at {reb_date}: {e}")
            
            # Optimize (with agent constraint overrides if available)
            opt_result = self.optimizer.optimize(
                signals=signals,
                Sigma=Sigma,
                prev_weights=prev_weights,
                scenario_returns=scenario_returns,
                constraint_overrides=agent_constraint_overrides,
            )
            
            new_weights = opt_result.to_array(self.tickers)
            
            # Track solver status stats (use exact CVXPY status comparisons)
            if opt_result.status in ["infeasible", "infeasible_inaccurate"]:
                infeasible_count += 1
            if opt_result.status not in ["optimal", "optimal_inaccurate"]:
                non_optimal_count += 1
            if opt_result.diagnostics.get("repaired", False):
                repair_count += 1
            if opt_result.diagnostics.get("used_fallback", False):
                fallback_count += 1
            if "slack_used" in opt_result.diagnostics and "turnover" in opt_result.diagnostics["slack_used"]:
                turnover_slack_total += opt_result.diagnostics["slack_used"]["turnover"]
            
            # Stress test
            stress_result = self.stress_tester.test_portfolio(new_weights, self.tickers)
            stress_passed = stress_result.passes_floor
            
            if not stress_passed:
                stress_repair_count += 1
                new_weights, _ = self.stress_tester.repair_portfolio(
                    new_weights, self.tickers
                )
            
            # Apply exposure gating if enabled
            if self.settings.exposure_gating.enabled and exposure_scale < 1.0:
                cash_ticker = self.settings.universe.cash_ticker.upper()
                cash_idx = None
                if cash_ticker in self.tickers:
                    cash_idx = self.tickers.index(cash_ticker)
                
                if cash_idx is not None:
                    new_weights = self._apply_exposure_gating(
                        new_weights, exposure_scale, cash_idx
                    )
                    logger.debug(
                        f"Applied exposure gating: CASH weight={new_weights[cash_idx]:.3f}"
                    )
                else:
                    logger.warning(
                        "Exposure gating enabled but CASH ticker not in universe. "
                        "Set universe.include_cash=true to enable cash allocation."
                    )
            
            # Check constraints
            # Check constraint satisfaction using single source of truth
            constraint_status = self.optimizer.constraint_builder.check_constraint_satisfaction(
                weights=new_weights,
                Sigma=Sigma,
                prev_weights=prev_weights,
                scenario_returns=scenario_returns,
            )
            
            # Use single source of truth constraint checker for detailed violations
            violation_report = compute_constraint_violations_from_settings(
                weights=new_weights,
                covariance=Sigma,
                settings=self.settings,
                prev_weights=prev_weights,
            )
            
            # Accumulate turnover slack from violation report
            if violation_report.turnover_slack_used > 0:
                turnover_slack_total += violation_report.turnover_slack_used
            
            # Build legacy violations list from violation report
            violations = []
            for cv in violation_report.violations:
                if cv.violated:
                    violations.append({
                        "type": cv.name,
                        "constraint_type": cv.constraint_type,
                        "limit": cv.limit,
                        "actual": cv.actual,
                        "violation": cv.violation,
                    })
            
            # Record weights
            weights_dict = dict(zip(self.tickers, new_weights))
            weights_history.append(weights_dict)
            weights_dates.append(reb_date)
            
            # Compute expected return/vol
            mu_arr = np.array([mu_by_asset[t] for t in self.tickers])
            expected_return = float(np.dot(new_weights, mu_arr))
            expected_vol = float(np.sqrt(new_weights @ Sigma @ new_weights) * np.sqrt(52))
            
            # Compute realized return (if next period available)
            reb_pos = common_idx.get_loc(reb_date)
            realized_return = None
            realized_asset_returns: dict[str, float] | None = None
            equal_weight_return: float | None = None
            sharpe_next_date: pd.Timestamp | None = None
            
            if reb_pos + 1 < len(common_idx):
                next_date = common_idx[reb_pos + 1]
                sharpe_next_date = next_date
                next_returns = returns.loc[next_date]
                portfolio_ret = float(np.sum(new_weights * next_returns.values))
                
                # Deduct realized transaction costs from returns (honest reporting)
                turnover_for_tc = float(
                    np.sum(np.abs(new_weights - (prev_weights if prev_weights is not None else np.zeros_like(new_weights))))
                )
                slippage_bps = getattr(self.settings.optimizer, "realized_slippage_bps", 0.0)
                tc_deduction = (slippage_bps / 10_000.0) * turnover_for_tc
                portfolio_ret -= tc_deduction
                
                portfolio_returns.append(portfolio_ret)
                return_dates.append(next_date)
                realized_return = portfolio_ret
                
                # For Sharpe debug: realized asset returns and equal-weight return
                realized_asset_returns = next_returns.to_dict()
                equal_weight_return = float(np.mean(list(realized_asset_returns.values())))
            
            # Create record
            record = RebalanceRecord(
                date=reb_date,
                weights=weights_dict,
                expected_return=expected_return,
                expected_vol=expected_vol,
                realized_return=realized_return,
                raw_predictions=raw_predictions,
                calibration_state=calibration_state,
                aggregator_weights=agg_weights,
                constraint_violations=violations,
                stress_test_passed=stress_passed,
                stress_worst_return=stress_result.worst_return,
                confidence_score=confidence_score if self.settings.exposure_gating.enabled else None,
                exposure_scale=exposure_scale if self.settings.exposure_gating.enabled else None,
                confidence_scores_by_asset=confidence_scores_by_asset,
            )
            rebalance_records.append(record)
            
            # Build SharpeDebugRecord for low-Sharpe diagnosis
            # Compute turnover
            sharpe_turnover = float(
                np.sum(np.abs(new_weights - (prev_weights if prev_weights is not None else np.zeros_like(new_weights))))
            )
            
            # Get binding constraint names (recompute for sharpe debug - cheap operation)
            sharpe_constraint_statuses = compute_binding_constraints(
                weights=new_weights,
                covariance=Sigma,
                prev_weights=prev_weights if prev_weights is not None else None,
                tickers=self.tickers,
                constraint_config=self.settings.constraints,
            )
            sharpe_binding_names = [cs.name for cs in sharpe_constraint_statuses if cs.is_binding]
            
            # Determine mu_top_asset and its realized return
            mu_top_asset = max(mu_by_asset, key=mu_by_asset.get) if mu_by_asset else None
            mu_top_asset_return = (
                realized_asset_returns.get(mu_top_asset) 
                if realized_asset_returns and mu_top_asset else None
            )
            
            # Compute top contributors (weight * return for each asset)
            top_contributors: list[tuple[str, float]] = []
            if realized_asset_returns:
                contributions = [
                    (ticker, new_weights[i] * realized_asset_returns.get(ticker, 0.0))
                    for i, ticker in enumerate(self.tickers)
                ]
                # Sort by absolute contribution, descending
                contributions_sorted = sorted(contributions, key=lambda x: abs(x[1]), reverse=True)
                top_contributors = contributions_sorted[:3]
            
            # Get turnover slack used from violation report
            sharpe_turnover_slack = violation_report.turnover_slack_used
            
            # Get solver status and fallback flag
            sharpe_solver_status = opt_result.status
            sharpe_used_fallback = opt_result.diagnostics.get("used_fallback", False)
            
            sharpe_debug_record = SharpeDebugRecord(
                date=reb_date,
                next_date=sharpe_next_date,
                weights=weights_dict,
                mu=mu_by_asset,
                sigma=sigma_by_asset,
                realized_asset_returns=realized_asset_returns,
                portfolio_return=realized_return,
                equal_weight_return=equal_weight_return,
                mu_top_asset=mu_top_asset,
                mu_top_asset_return=mu_top_asset_return,
                top_contributors=top_contributors,
                binding_constraints=sharpe_binding_names,
                turnover=sharpe_turnover,
                ex_ante_vol=expected_vol,
                solver_status=sharpe_solver_status,
                used_fallback=sharpe_used_fallback,
                turnover_slack_used=sharpe_turnover_slack,
            )
            sharpe_debug_records.append(sharpe_debug_record)
            
            # Build decision trace record (if enabled)
            if self.settings.evaluation.enable_decision_trace:
                # Build raw forecasts dict
                raw_forecasts_dict = {}
                for model_name, asset_preds in raw_predictions.items():
                    raw_forecasts_dict[model_name] = {
                        asset: (out.mu, out.sigma)
                        for asset, out in asset_preds.items()
                    }
                
                # Build calibration factors dict
                calibration_factors_dict = {}
                if calibration_state:
                    for model_name, asset_results in calibration_state.calibration_results.items():
                        calibration_factors_dict[model_name] = {
                            asset: result.scale_factor
                            for asset, result in asset_results.items()
                        }
                
                # Build aggregated forecasts
                aggregated_forecasts_dict = {
                    asset: AssetForecast(mu=mu_by_asset[asset], sigma=sigma_by_asset[asset])
                    for asset in self.tickers
                }
                
                # Build optimizer trace
                constraint_statuses = compute_binding_constraints(
                    weights=new_weights,
                    covariance=Sigma,
                    prev_weights=prev_weights if prev_weights is not None else None,
                    tickers=self.tickers,
                    constraint_config=self.settings.constraints,
                )
                binding_names = [cs.name for cs in constraint_statuses if cs.is_binding]
                
                # Determine if fallback was used
                used_fallback = opt_result.diagnostics.get("used_fallback", False)
                
                opt_trace = OptimizerTrace(
                    cov_method=self.cov_estimator.method,
                    solver=self.settings.optimizer.solver.value,
                    solver_status=opt_result.status,
                    objective_value=opt_result.objective_value,
                    turnover=float(np.sum(np.abs(new_weights - (prev_weights if prev_weights is not None else np.zeros_like(new_weights))))),
                    gross_exposure=float(np.sum(np.abs(new_weights))),
                    net_exposure=float(np.sum(new_weights)),
                    ex_ante_vol=expected_vol,
                    constraint_status=constraint_statuses,
                    binding_constraints=binding_names,
                    # New constraint violation fields from single source of truth
                    used_fallback=used_fallback,
                    constraint_violations=violation_report.to_dict(),
                    total_violation=violation_report.total_violation,
                    max_violation=violation_report.max_violation,
                )
                
                # Build stress test trace
                stress_trace = StressTestTrace(
                    passed=stress_passed,
                    worst_scenario_name=stress_result.worst_scenario,
                    worst_scenario_loss=stress_result.worst_return,
                    repair_applied=False,
                    repair_reason=None,
                )
                
                # Enrich agent_outputs_dict with stress results (agents ran pre-optimize)
                if agent_output is not None and agent_outputs_dict is not None:
                    agent_outputs_dict["stress_results_post"] = {
                        "passed": stress_passed,
                        "worst_scenario": stress_result.worst_scenario,
                        "worst_return": stress_result.worst_return,
                    }
                
                # Prices snapshot
                prices_snapshot = prices.loc[reb_date].to_dict()
                returns_snapshot = returns.loc[reb_date].to_dict()
                
                prev_weights_dict = (
                    dict(zip(self.tickers, prev_weights))
                    if prev_weights is not None
                    else {t: 0.0 for t in self.tickers}
                )
                
                trace_record = DecisionTraceRecord(
                    date=reb_date,
                    tickers=self.tickers,
                    prices_snapshot=prices_snapshot,
                    returns_snapshot=returns_snapshot,
                    prev_weights=prev_weights_dict,
                    new_weights=weights_dict,
                    raw_forecasts=raw_forecasts_dict,
                    calibration_factors=calibration_factors_dict,
                    aggregated_forecasts=aggregated_forecasts_dict,
                    optimizer=opt_trace,
                    stress_test=stress_trace,
                    agent_outputs=agent_outputs_dict,
                    realized_return=realized_return,
                    regime_state=regime_state,
                    shift_state=shift_state,
                    confidence_score=confidence_score if self.settings.exposure_gating.enabled else None,
                    exposure_scale=exposure_scale if self.settings.exposure_gating.enabled else None,
                    confidence_scores_by_asset=confidence_scores_by_asset,
                )
                decision_trace_records.append(trace_record)
            
            # Auto-ingest agent feedback into decision store
            if self.decision_store is not None and agent_outputs_dict is not None:
                try:
                    weights_dict_for_store = dict(zip(self.tickers, new_weights))
                    regime_label = agent_outputs_dict.get("regime_label", "unknown") if agent_outputs_dict else "unknown"
                    applied_ov = opt_result.diagnostics.get("constraint_overrides_applied", []) if opt_result else []
                    self.decision_store.add_agent_feedback(
                        date=reb_date,
                        tickers=self.tickers,
                        weights=weights_dict_for_store,
                        regime=str(regime_label),
                        agent_outputs=agent_outputs_dict,
                        realized_return=realized_return,
                        constraint_overrides_applied=applied_ov,
                    )
                except Exception as e:
                    logger.debug(f"Decision store feedback ingestion failed: {e}")
            
            # Record rebalance in adaptive controller (for cooldown tracking)
            if self.adaptive_controller is not None:
                regime_id = regime_state.get("regime_id") if regime_state else None
                trigger_type = TriggerType(adaptive_trigger_info.get("trigger_type", "scheduled")) if adaptive_trigger_info else TriggerType.SCHEDULED
                self.adaptive_controller.record_rebalance(reb_date, trigger_type, regime_id)
            
            prev_weights = new_weights
        
        # Log adaptive rebalancing summary
        if self.adaptive_controller is not None:
            diagnostics = self.adaptive_controller.get_diagnostics()
            logger.info(
                f"Adaptive rebalancing: {diagnostics['n_rebalances']} rebalances, "
                f"{skipped_dates_count} candidate dates skipped"
            )
            if diagnostics.get("trigger_counts"):
                logger.info(f"Trigger breakdown: {diagnostics['trigger_counts']}")
        
        # Build result DataFrames
        weights_df = pd.DataFrame(weights_history, index=weights_dates)
        weights_df.index.name = "date"
        
        # Use return_dates which tracks all returns (including skipped rebalance periods)
        returns_series = pd.Series(portfolio_returns, index=return_dates)
        returns_df = returns_series.to_frame(name="portfolio_return")
        
        # Compute metrics
        metrics = self.metrics_calc.calculate_all(returns_series, weights_df)
        
        # Compute average leverage
        metrics["avg_leverage"] = float(weights_df.abs().sum(axis=1).mean())
        
        # Compute turnover
        if len(weights_df) > 1:
            turnover = weights_df.diff().abs().sum(axis=1).mean()
            metrics["avg_turnover"] = float(turnover)
        
        # Aggregate calibration factors
        calibration_summary = self._summarize_calibration(all_calibration_states)
        
        # Aggregate aggregator weights
        aggregator_summary = self._summarize_aggregator_weights(all_aggregator_weights)
        
        # Count violations
        total_violations = sum(len(r.constraint_violations) for r in rebalance_records)
        max_violation = 0.0
        for r in rebalance_records:
            for v in r.constraint_violations:
                if "value" in v:
                    max_violation = max(max_violation, abs(v["value"]))
        
        # Run benchmarks (if enabled)
        benchmark_results: dict[str, BenchmarkResult] = {}
        if self.settings.evaluation.enable_benchmarks and len(weights_dates) > 0:
            logger.info("Running benchmark strategies...")
            try:
                benchmark_results = run_all_benchmarks(
                    tickers=self.tickers,
                    rebalance_dates=pd.DatetimeIndex(weights_dates),
                    prices=prices,
                    returns=returns,
                    metrics_calculator=self.metrics_calc,
                )
            except Exception as e:
                logger.warning(f"Benchmark computation failed: {e}")
        
        result = BacktestResultV2(
            weights_history=weights_df,
            returns_history=returns_df,
            metrics=metrics,
            rebalance_records=rebalance_records,
            decision_trace_records=decision_trace_records,
            benchmark_results=benchmark_results,
            calibration_summary=calibration_summary,
            aggregator_weight_summary=aggregator_summary,
            total_constraint_violations=total_violations,
            max_violation_magnitude=max_violation,
            infeasible_count=infeasible_count,
            non_optimal_count=non_optimal_count,
            repair_count=repair_count,
            fallback_count=fallback_count,
            stress_repair_count=stress_repair_count,
            turnover_slack_total=turnover_slack_total,
            config_snapshot=self.settings.model_dump(),
        )
        
        logger.info(f"Backtest complete. Sharpe: {metrics.get('sharpe_ratio', 0):.3f}")
        
        # Run low Sharpe diagnostics if Sharpe is below threshold
        sharpe = metrics.get("sharpe_ratio", 0)
        if sharpe < 1.0:
            try:
                diagnostics = run_low_sharpe_diagnostics(
                    result=result,
                    returns=returns,
                    prices=prices,
                    settings=self.settings,
                )
                logger.info(f"Low Sharpe diagnostics: {len(diagnostics.get('flags', []))} flags raised")
            except Exception as e:
                logger.warning(f"Low Sharpe diagnostics failed: {e}")
        
        # Write Sharpe debug artifacts and log summary
        if sharpe_debug_records:
            try:
                # Write CSV to artifacts directory
                artifacts_dir = Path("runs") / "artifacts"
                artifacts_dir.mkdir(parents=True, exist_ok=True)
                sharpe_debug_csv_path = artifacts_dir / "sharpe_debug.csv"
                write_sharpe_debug_csv(sharpe_debug_records, sharpe_debug_csv_path)
                
                # Compute and log summary
                sharpe_debug_summary = compute_sharpe_debug_summary(sharpe_debug_records)
                log_sharpe_debug_summary(sharpe_debug_summary)
                
                # Also write summary as JSON
                import json
                summary_path = artifacts_dir / "sharpe_debug_summary.json"
                with open(summary_path, "w") as f:
                    json.dump(sharpe_debug_summary, f, indent=2, default=str)
                logger.debug(f"Wrote Sharpe debug summary to {summary_path}")
            except Exception as e:
                logger.warning(f"Sharpe debug artifact writing failed: {e}")
        
        return result
    
    def _summarize_calibration(
        self,
        states: list[CalibratorState],
    ) -> dict[str, dict[str, float]]:
        """Compute average calibration factors across all rebalances."""
        if not states:
            return {}
        
        # Collect factors per model/asset
        factors: dict[str, dict[str, list[float]]] = {}
        
        for state in states:
            for model_name, asset_results in state.calibration_results.items():
                if model_name not in factors:
                    factors[model_name] = {}
                for asset, result in asset_results.items():
                    if asset not in factors[model_name]:
                        factors[model_name][asset] = []
                    factors[model_name][asset].append(result.scale_factor)
        
        # Compute averages
        summary = {}
        for model_name, asset_lists in factors.items():
            summary[model_name] = {
                asset: float(np.mean(vals))
                for asset, vals in asset_lists.items()
            }
        
        return summary
    
    def _summarize_aggregator_weights(
        self,
        all_weights: list[dict[str, dict[str, float]]],
    ) -> dict[str, float]:
        """Compute average aggregator weights per model across all rebalances."""
        if not all_weights:
            return {}
        
        # Collect weights per model
        model_weights: dict[str, list[float]] = {}
        
        for asset_weights in all_weights:
            for asset, weights in asset_weights.items():
                for model_name, weight in weights.items():
                    if model_name not in model_weights:
                        model_weights[model_name] = []
                    model_weights[model_name].append(weight)
        
        # Compute averages
        return {
            model: float(np.mean(weights))
            for model, weights in model_weights.items()
        }
