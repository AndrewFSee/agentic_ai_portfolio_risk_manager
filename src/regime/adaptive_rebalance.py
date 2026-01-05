"""
Adaptive Rebalancing Module.

Provides trigger-based rebalancing that responds to:
1. Regime changes (HMM state transitions)
2. Structural breaks (Wasserstein shift detection)
3. Trend reversals (momentum-based)
4. Volatility spikes
5. Drawdown events

Unlike fixed-interval rebalancing, adaptive rebalancing:
- Rebalances IMMEDIATELY when structural breaks are detected
- Stays patient during stable trending markets
- Scales to cash during high uncertainty/regime transitions

Usage:
    controller = AdaptiveRebalanceController(config)
    
    for date in date_range:
        result = controller.check_trigger(returns, date)
        if result.should_rebalance:
            # Execute rebalance
            controller.record_rebalance(date, result.trigger_reason)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger


class TriggerType(str, Enum):
    """Types of rebalancing triggers."""
    SCHEDULED = "scheduled"           # Regular fixed interval
    REGIME_CHANGE = "regime_change"   # HMM regime transition
    STRUCTURAL_BREAK = "structural_break"  # Wasserstein shift
    TREND_REVERSAL = "trend_reversal"  # Momentum flip
    VOLATILITY_SPIKE = "volatility_spike"  # Vol exceeds threshold
    DRAWDOWN_EVENT = "drawdown_event"  # Significant drawdown
    DRIFT_THRESHOLD = "drift_threshold"  # Portfolio drift exceeded
    MANUAL = "manual"  # Forced rebalance


class TrendState(str, Enum):
    """Market trend states."""
    BULLISH = "bullish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"
    TRANSITIONING = "transitioning"


@dataclass
class TrendSignal:
    """Trend detection output."""
    state: TrendState
    strength: float  # 0-1, higher = stronger trend
    momentum_short: float  # Short-term momentum
    momentum_long: float  # Long-term momentum
    slope: float  # Trend slope
    confidence: float  # 0-1
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "trend_state": self.state.value,
            "trend_strength": self.strength,
            "trend_momentum_short": self.momentum_short,
            "trend_momentum_long": self.momentum_long,
            "trend_slope": self.slope,
            "trend_confidence": self.confidence,
        }


@dataclass
class RebalanceTriggerResult:
    """Result from checking if rebalance should occur."""
    should_rebalance: bool
    trigger_type: TriggerType
    trigger_score: float  # 0-1, urgency of rebalance
    cooldown_remaining: int  # Periods until next allowed rebalance
    
    # Diagnostic information
    regime_change_detected: bool = False
    structural_break_detected: bool = False
    trend_state: TrendState | None = None
    volatility_ratio: float = 1.0
    drawdown_level: float = 0.0
    drift_level: float = 0.0
    
    # Exposure adjustment recommendation
    recommended_exposure: float = 1.0
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "should_rebalance": self.should_rebalance,
            "trigger_type": self.trigger_type.value,
            "trigger_score": self.trigger_score,
            "cooldown_remaining": self.cooldown_remaining,
            "regime_change_detected": self.regime_change_detected,
            "structural_break_detected": self.structural_break_detected,
            "trend_state": self.trend_state.value if self.trend_state else None,
            "volatility_ratio": self.volatility_ratio,
            "drawdown_level": self.drawdown_level,
            "drift_level": self.drift_level,
            "recommended_exposure": self.recommended_exposure,
        }


@dataclass
class AdaptiveRebalanceConfig:
    """Configuration for adaptive rebalancing."""
    enabled: bool = True
    
    # Scheduled rebalancing (fallback)
    max_interval_weeks: int = 4  # Force rebalance after this many weeks
    min_interval_weeks: int = 1  # Cooldown between rebalances
    
    # Regime change triggers
    regime_change_enabled: bool = True
    regime_entropy_threshold: float = 0.8  # High entropy = uncertain regime
    
    # Structural break triggers
    structural_break_enabled: bool = True
    wasserstein_z_threshold: float = 2.0  # Z-score for break detection
    
    # Trend detection parameters
    trend_detection_enabled: bool = True
    trend_short_window: int = 4  # Weeks for short-term trend
    trend_long_window: int = 12  # Weeks for long-term trend
    trend_reversal_threshold: float = 0.7  # Min strength for reversal trigger
    
    # Volatility triggers
    volatility_trigger_enabled: bool = True
    volatility_spike_threshold: float = 1.5  # Ratio vs rolling avg
    volatility_lookback: int = 26  # Weeks for rolling vol
    
    # Drawdown triggers
    drawdown_trigger_enabled: bool = True
    drawdown_threshold: float = -0.10  # 10% drawdown triggers rebalance
    drawdown_lookback: int = 52  # Weeks for peak calculation
    
    # Portfolio drift triggers
    drift_trigger_enabled: bool = True
    drift_threshold: float = 0.15  # 15% drift from target
    
    # Exposure gating integration
    crisis_exposure_min: float = 0.3  # Minimum exposure during crisis
    trend_exposure_boost: float = 1.1  # Boost during strong trends
    neutral_exposure: float = 1.0


class TrendDetector:
    """
    Detects bullish/bearish trends from return series.
    
    Uses multiple signals:
    1. Dual moving average crossover
    2. Momentum slope
    3. Trend persistence
    """
    
    def __init__(
        self,
        short_window: int = 4,
        long_window: int = 12,
    ) -> None:
        self.short_window = short_window
        self.long_window = long_window
    
    def detect(
        self,
        returns: pd.Series,
        as_of_date: pd.Timestamp,
    ) -> TrendSignal:
        """
        Detect trend state from returns up to as_of_date.
        
        Args:
            returns: Return series (usually portfolio or reference asset).
            as_of_date: Date to evaluate.
            
        Returns:
            TrendSignal with state and diagnostics.
        """
        # Filter to data up to as_of_date
        returns = returns.loc[returns.index <= as_of_date].dropna()
        
        if len(returns) < self.long_window + 5:
            return TrendSignal(
                state=TrendState.NEUTRAL,
                strength=0.0,
                momentum_short=0.0,
                momentum_long=0.0,
                slope=0.0,
                confidence=0.0,
            )
        
        # Compute cumulative returns for momentum
        cum_returns = (1 + returns).cumprod()
        
        # Short-term momentum: return over short window
        mom_short = float(cum_returns.iloc[-1] / cum_returns.iloc[-self.short_window] - 1)
        
        # Long-term momentum: return over long window
        mom_long = float(cum_returns.iloc[-1] / cum_returns.iloc[-self.long_window] - 1)
        
        # Moving averages of returns
        ma_short = returns.rolling(self.short_window).mean()
        ma_long = returns.rolling(self.long_window).mean()
        
        # Current crossover state
        current_short = float(ma_short.iloc[-1]) if not np.isnan(ma_short.iloc[-1]) else 0.0
        current_long = float(ma_long.iloc[-1]) if not np.isnan(ma_long.iloc[-1]) else 0.0
        
        # Trend slope: regression of cumulative returns
        x = np.arange(min(self.long_window, len(cum_returns)))
        y = cum_returns.iloc[-len(x):].values
        if len(x) > 1:
            slope = float(np.polyfit(x, y, 1)[0])
        else:
            slope = 0.0
        
        # Determine trend state
        if mom_short > 0 and mom_long > 0 and current_short > current_long:
            state = TrendState.BULLISH
        elif mom_short < 0 and mom_long < 0 and current_short < current_long:
            state = TrendState.BEARISH
        elif np.sign(mom_short) != np.sign(mom_long):
            state = TrendState.TRANSITIONING
        else:
            state = TrendState.NEUTRAL
        
        # Trend strength: based on magnitude of momentum and consistency
        raw_strength = abs(mom_long) * 10  # Scale for typical weekly returns
        strength = float(np.clip(raw_strength, 0, 1))
        
        # Confidence: based on consistency of signals
        signals_aligned = (
            (np.sign(mom_short) == np.sign(mom_long)) +
            (np.sign(current_short - current_long) == np.sign(mom_long)) +
            (np.sign(slope) == np.sign(mom_long))
        ) / 3.0
        confidence = float(signals_aligned * strength)
        
        return TrendSignal(
            state=state,
            strength=strength,
            momentum_short=mom_short,
            momentum_long=mom_long,
            slope=slope,
            confidence=confidence,
        )


class AdaptiveRebalanceController:
    """
    Controls adaptive rebalancing based on market conditions.
    
    Key features:
    1. Immediate rebalance on regime changes or structural breaks
    2. Patient during stable trending markets (avoid overtrading)
    3. Forced rebalance after max interval
    4. Cooldown period to prevent whipsaws
    5. Exposure recommendations based on conditions
    """
    
    def __init__(
        self,
        config: AdaptiveRebalanceConfig,
    ) -> None:
        self.config = config
        self.trend_detector = TrendDetector(
            short_window=config.trend_short_window,
            long_window=config.trend_long_window,
        )
        
        # State tracking
        self._last_rebalance_date: pd.Timestamp | None = None
        self._last_regime_id: int | None = None
        self._rebalance_history: list[tuple[pd.Timestamp, TriggerType]] = []
        self._peak_value: float = 1.0
        self._current_drawdown: float = 0.0
    
    def reset(self) -> None:
        """Reset controller state."""
        self._last_rebalance_date = None
        self._last_regime_id = None
        self._rebalance_history = []
        self._peak_value = 1.0
        self._current_drawdown = 0.0
    
    def check_trigger(
        self,
        returns: pd.Series | pd.DataFrame,
        as_of_date: pd.Timestamp,
        regime_state: dict[str, Any] | None = None,
        shift_state: dict[str, Any] | None = None,
        current_weights: np.ndarray | None = None,
        target_weights: np.ndarray | None = None,
    ) -> RebalanceTriggerResult:
        """
        Check if rebalancing should be triggered.
        
        Args:
            returns: Historical returns (Series for single asset, DataFrame for portfolio).
            as_of_date: Current date to evaluate.
            regime_state: Output from HMM regime detector (optional).
            shift_state: Output from Wasserstein shift detector (optional).
            current_weights: Current portfolio weights (optional).
            target_weights: Target portfolio weights (optional).
            
        Returns:
            RebalanceTriggerResult with recommendation and diagnostics.
        """
        if not self.config.enabled:
            return RebalanceTriggerResult(
                should_rebalance=True,  # Always rebalance if adaptive disabled
                trigger_type=TriggerType.SCHEDULED,
                trigger_score=1.0,
                cooldown_remaining=0,
            )
        
        # Convert DataFrame to Series if needed (use mean return)
        if isinstance(returns, pd.DataFrame):
            returns_series = returns.mean(axis=1)
        else:
            returns_series = returns
        
        # Check cooldown
        cooldown = self._check_cooldown(as_of_date)
        if cooldown > 0:
            return RebalanceTriggerResult(
                should_rebalance=False,
                trigger_type=TriggerType.SCHEDULED,
                trigger_score=0.0,
                cooldown_remaining=cooldown,
            )
        
        # Initialize trigger tracking
        triggers: list[tuple[TriggerType, float]] = []
        result = RebalanceTriggerResult(
            should_rebalance=False,
            trigger_type=TriggerType.SCHEDULED,
            trigger_score=0.0,
            cooldown_remaining=0,
        )
        
        # 1. Check regime change
        if self.config.regime_change_enabled and regime_state is not None:
            regime_triggered, regime_score = self._check_regime_change(regime_state)
            if regime_triggered:
                triggers.append((TriggerType.REGIME_CHANGE, regime_score))
                result.regime_change_detected = True
        
        # 2. Check structural break
        if self.config.structural_break_enabled and shift_state is not None:
            break_triggered, break_score = self._check_structural_break(shift_state)
            if break_triggered:
                triggers.append((TriggerType.STRUCTURAL_BREAK, break_score))
                result.structural_break_detected = True
        
        # 3. Check trend reversal
        if self.config.trend_detection_enabled:
            trend_signal = self.trend_detector.detect(returns_series, as_of_date)
            result.trend_state = trend_signal.state
            
            trend_triggered, trend_score = self._check_trend_reversal(trend_signal)
            if trend_triggered:
                triggers.append((TriggerType.TREND_REVERSAL, trend_score))
        
        # 4. Check volatility spike
        if self.config.volatility_trigger_enabled:
            vol_triggered, vol_score, vol_ratio = self._check_volatility_spike(
                returns_series, as_of_date
            )
            result.volatility_ratio = vol_ratio
            if vol_triggered:
                triggers.append((TriggerType.VOLATILITY_SPIKE, vol_score))
        
        # 5. Check drawdown
        if self.config.drawdown_trigger_enabled:
            dd_triggered, dd_score, dd_level = self._check_drawdown(
                returns_series, as_of_date
            )
            result.drawdown_level = dd_level
            if dd_triggered:
                triggers.append((TriggerType.DRAWDOWN_EVENT, dd_score))
        
        # 6. Check drift
        if self.config.drift_trigger_enabled and current_weights is not None and target_weights is not None:
            drift_triggered, drift_score, drift_level = self._check_drift(
                current_weights, target_weights
            )
            result.drift_level = drift_level
            if drift_triggered:
                triggers.append((TriggerType.DRIFT_THRESHOLD, drift_score))
        
        # 7. Check max interval (force rebalance)
        if self._check_max_interval(as_of_date):
            triggers.append((TriggerType.SCHEDULED, 0.5))
        
        # Determine if we should rebalance
        if triggers:
            # Use highest-scoring trigger
            best_trigger = max(triggers, key=lambda x: x[1])
            result.should_rebalance = True
            result.trigger_type = best_trigger[0]
            result.trigger_score = best_trigger[1]
        
        # Compute recommended exposure
        result.recommended_exposure = self._compute_recommended_exposure(
            result, regime_state, shift_state
        )
        
        return result
    
    def record_rebalance(
        self,
        date: pd.Timestamp,
        trigger_type: TriggerType,
        regime_id: int | None = None,
    ) -> None:
        """Record that a rebalance occurred."""
        self._last_rebalance_date = date
        self._rebalance_history.append((date, trigger_type))
        if regime_id is not None:
            self._last_regime_id = regime_id
    
    def _check_cooldown(self, as_of_date: pd.Timestamp) -> int:
        """Check if we're in cooldown period. Returns weeks remaining."""
        if self._last_rebalance_date is None:
            return 0
        
        weeks_since = (as_of_date - self._last_rebalance_date).days / 7
        min_interval = self.config.min_interval_weeks
        
        if weeks_since < min_interval:
            return int(np.ceil(min_interval - weeks_since))
        return 0
    
    def _check_max_interval(self, as_of_date: pd.Timestamp) -> bool:
        """Check if max interval exceeded (force rebalance)."""
        if self._last_rebalance_date is None:
            return True
        
        weeks_since = (as_of_date - self._last_rebalance_date).days / 7
        return weeks_since >= self.config.max_interval_weeks
    
    def _check_regime_change(
        self,
        regime_state: dict[str, Any],
    ) -> tuple[bool, float]:
        """Check for regime change trigger."""
        regime_id = regime_state.get("regime_id", 0)
        entropy = regime_state.get("regime_entropy", 0.0)
        
        # Trigger on regime transition
        if self._last_regime_id is not None and regime_id != self._last_regime_id:
            # Higher score for transition to/from risk-off
            if regime_id >= 2 or self._last_regime_id >= 2:
                return True, 0.9
            return True, 0.7
        
        # Also trigger on very high entropy (regime uncertainty)
        if entropy > self.config.regime_entropy_threshold:
            return True, 0.6
        
        return False, 0.0
    
    def _check_structural_break(
        self,
        shift_state: dict[str, Any],
    ) -> tuple[bool, float]:
        """Check for structural break trigger."""
        shift_detected = shift_state.get("shift_detected", False)
        severity = shift_state.get("shift_severity", 0)
        z_score = shift_state.get("wasserstein_z_score", 0.0)
        
        if shift_detected:
            # Score based on severity
            if severity >= 3:
                return True, 1.0
            elif severity >= 2:
                return True, 0.85
            elif z_score >= self.config.wasserstein_z_threshold:
                return True, 0.7
        
        return False, 0.0
    
    def _check_trend_reversal(
        self,
        trend_signal: TrendSignal,
    ) -> tuple[bool, float]:
        """Check for trend reversal trigger."""
        # Trigger on transition state with sufficient strength
        if (trend_signal.state == TrendState.TRANSITIONING and 
            trend_signal.strength >= self.config.trend_reversal_threshold):
            return True, 0.75 * trend_signal.strength
        
        return False, 0.0
    
    def _check_volatility_spike(
        self,
        returns: pd.Series,
        as_of_date: pd.Timestamp,
    ) -> tuple[bool, float, float]:
        """Check for volatility spike trigger."""
        returns = returns.loc[returns.index <= as_of_date].dropna()
        
        if len(returns) < self.config.volatility_lookback:
            return False, 0.0, 1.0
        
        # Recent volatility (last 4 weeks)
        recent_vol = returns.iloc[-4:].std() * np.sqrt(52)
        
        # Rolling average volatility
        rolling_vol = returns.iloc[-self.config.volatility_lookback:].std() * np.sqrt(52)
        
        if rolling_vol < 1e-6:
            return False, 0.0, 1.0
        
        vol_ratio = recent_vol / rolling_vol
        
        if vol_ratio >= self.config.volatility_spike_threshold:
            score = min(1.0, (vol_ratio - 1.0) / (self.config.volatility_spike_threshold - 1.0))
            return True, 0.7 * score, vol_ratio
        
        return False, 0.0, vol_ratio
    
    def _check_drawdown(
        self,
        returns: pd.Series,
        as_of_date: pd.Timestamp,
    ) -> tuple[bool, float, float]:
        """Check for drawdown trigger."""
        returns = returns.loc[returns.index <= as_of_date].dropna()
        
        if len(returns) < 10:
            return False, 0.0, 0.0
        
        # Compute cumulative returns
        cum_returns = (1 + returns).cumprod()
        
        # Rolling peak
        lookback = min(self.config.drawdown_lookback, len(cum_returns))
        rolling_peak = cum_returns.iloc[-lookback:].cummax()
        
        # Current drawdown
        current_dd = float(cum_returns.iloc[-1] / rolling_peak.iloc[-1] - 1)
        self._current_drawdown = current_dd
        
        if current_dd <= self.config.drawdown_threshold:
            score = min(1.0, abs(current_dd) / abs(self.config.drawdown_threshold))
            return True, 0.8 * score, current_dd
        
        return False, 0.0, current_dd
    
    def _check_drift(
        self,
        current_weights: np.ndarray,
        target_weights: np.ndarray,
    ) -> tuple[bool, float, float]:
        """Check for portfolio drift trigger."""
        drift = np.sum(np.abs(current_weights - target_weights))
        
        if drift >= self.config.drift_threshold:
            score = min(1.0, drift / (self.config.drift_threshold * 2))
            return True, 0.6 * score, drift
        
        return False, 0.0, drift
    
    def _compute_recommended_exposure(
        self,
        result: RebalanceTriggerResult,
        regime_state: dict[str, Any] | None,
        shift_state: dict[str, Any] | None,
    ) -> float:
        """Compute recommended exposure based on conditions."""
        exposure = self.config.neutral_exposure
        
        # Reduce exposure on structural break or high drawdown
        if result.structural_break_detected:
            severity = shift_state.get("shift_severity", 1) if shift_state else 1
            reduction = 0.1 * severity
            exposure -= reduction
        
        if abs(result.drawdown_level) > 0.05:
            # Scale down during drawdowns
            exposure *= (1 - min(0.3, abs(result.drawdown_level)))
        
        # Reduce on high volatility
        if result.volatility_ratio > 1.5:
            exposure *= 0.85
        
        # Reduce during regime transition or risk-off
        if regime_state is not None:
            regime_id = regime_state.get("regime_id", 0)
            entropy = regime_state.get("regime_entropy", 0.0)
            
            if regime_id >= 2:  # Risk-off
                exposure *= 0.7
            elif entropy > 0.8:  # High uncertainty
                exposure *= 0.85
        
        # Boost during strong bullish trends
        if result.trend_state == TrendState.BULLISH:
            exposure = min(exposure * self.config.trend_exposure_boost, 1.0)
        elif result.trend_state == TrendState.BEARISH:
            exposure *= 0.8
        
        # Apply minimum
        exposure = max(exposure, self.config.crisis_exposure_min)
        
        return float(np.clip(exposure, 0.0, 1.0))
    
    def get_diagnostics(self) -> dict[str, Any]:
        """Get diagnostic information about rebalancing history."""
        if not self._rebalance_history:
            return {"n_rebalances": 0}
        
        trigger_counts = {}
        for _, trigger in self._rebalance_history:
            trigger_counts[trigger.value] = trigger_counts.get(trigger.value, 0) + 1
        
        return {
            "n_rebalances": len(self._rebalance_history),
            "trigger_counts": trigger_counts,
            "last_rebalance_date": str(self._last_rebalance_date) if self._last_rebalance_date else None,
            "current_drawdown": self._current_drawdown,
        }


def create_adaptive_config_from_settings(settings: Any) -> AdaptiveRebalanceConfig:
    """
    Create AdaptiveRebalanceConfig from Settings object.
    
    Args:
        settings: Full Settings object.
        
    Returns:
        AdaptiveRebalanceConfig populated from settings.
    """
    adaptive_settings = getattr(settings, "adaptive_rebalance", None)
    
    if adaptive_settings is None:
        # Use defaults with regime settings
        return AdaptiveRebalanceConfig(
            enabled=True,
            regime_change_enabled=settings.regime.enabled if hasattr(settings, "regime") else False,
            structural_break_enabled=settings.regime.enabled if hasattr(settings, "regime") else False,
        )
    
    return AdaptiveRebalanceConfig(
        enabled=adaptive_settings.enabled,
        max_interval_weeks=adaptive_settings.max_interval_weeks,
        min_interval_weeks=adaptive_settings.min_interval_weeks,
        regime_change_enabled=adaptive_settings.regime_change_enabled,
        regime_entropy_threshold=adaptive_settings.regime_entropy_threshold,
        structural_break_enabled=adaptive_settings.structural_break_enabled,
        wasserstein_z_threshold=adaptive_settings.wasserstein_z_threshold,
        trend_detection_enabled=adaptive_settings.trend_detection_enabled,
        trend_short_window=adaptive_settings.trend_short_window,
        trend_long_window=adaptive_settings.trend_long_window,
        trend_reversal_threshold=adaptive_settings.trend_reversal_threshold,
        volatility_trigger_enabled=adaptive_settings.volatility_trigger_enabled,
        volatility_spike_threshold=adaptive_settings.volatility_spike_threshold,
        volatility_lookback=adaptive_settings.volatility_lookback,
        drawdown_trigger_enabled=adaptive_settings.drawdown_trigger_enabled,
        drawdown_threshold=adaptive_settings.drawdown_threshold,
        drawdown_lookback=adaptive_settings.drawdown_lookback,
        drift_trigger_enabled=adaptive_settings.drift_trigger_enabled,
        drift_threshold=adaptive_settings.drift_threshold,
        crisis_exposure_min=adaptive_settings.crisis_exposure_min,
        trend_exposure_boost=adaptive_settings.trend_exposure_boost,
        neutral_exposure=adaptive_settings.neutral_exposure,
    )
