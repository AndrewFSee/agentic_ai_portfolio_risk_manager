"""
Concrete agent implementations.

Contains the initial rule-based agents:
- RegimeAgent: Market regime classification
- ConstraintAdvisorAgent: Advisory constraint adjustments
- ModelWeightingAgent: Model aggregation recommendations
"""

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from src.agents.base import (
    Agent,
    AgentContext,
    AgentResult,
    RegimeLabel,
    AggregationAdvice,
    ConstraintOverride,
    ModelWeightAdvice,
)
from src.agents.registry import register_agent


@register_agent(name="regime", enabled_by_default=True)
class RegimeAgent(Agent):
    """
    Market regime classification agent.
    
    Analyzes market conditions to classify the current regime:
    - Risk-on: Strong uptrend, low vol, shallow drawdowns
    - Risk-off: Downtrend or high stress
    - Crisis: Extreme vol, deep drawdowns, correlation spike
    - High/low vol: Volatility-based classification
    
    Uses SPY as the reference asset by default.
    
    Attributes:
        reference_asset: Reference asset for regime analysis.
        lookback_weeks: Lookback period for analysis.
        vol_threshold_high: Annualized vol threshold for high vol regime.
        vol_threshold_low: Annualized vol threshold for low vol regime.
        drawdown_threshold: Drawdown threshold for crisis detection.
        trend_threshold: Trend strength threshold for direction.
    """
    
    def __init__(
        self,
        reference_asset: str = "SPY",
        lookback_weeks: int = 26,
        vol_threshold_high: float = 0.25,  # 25% annualized
        vol_threshold_low: float = 0.10,   # 10% annualized
        drawdown_threshold: float = -0.15, # -15% drawdown
        trend_threshold: float = 0.02,     # 2% momentum diff
        correlation_crisis_threshold: float = 0.7,  # High cross-asset correlation
    ) -> None:
        self.reference_asset = reference_asset
        self.lookback_weeks = lookback_weeks
        self.vol_threshold_high = vol_threshold_high
        self.vol_threshold_low = vol_threshold_low
        self.drawdown_threshold = drawdown_threshold
        self.trend_threshold = trend_threshold
        self.correlation_crisis_threshold = correlation_crisis_threshold
    
    @property
    def name(self) -> str:
        return "regime"
    
    @property
    def description(self) -> str:
        return "Classifies market regime based on trend, volatility, and drawdown"
    
    def run(self, context: AgentContext) -> AgentResult:
        """Classify the current market regime."""
        start_time = time.perf_counter()
        
        if not self.validate_context(context):
            return self._create_error_result("Insufficient context data")
        
        try:
            # Compute regime indicators
            vol = context.get_rolling_vol(
                self.reference_asset,
                window=min(12, len(context.returns_history)),
            )
            drawdown = context.get_drawdown(self.reference_asset)
            trend = context.get_trend_strength(
                self.reference_asset,
                short_window=min(12, len(context.returns_history) // 2),
                long_window=min(26, len(context.returns_history)),
            )
            
            # Compute average cross-asset correlation
            avg_correlation = self._compute_avg_correlation(context)
            
            # Determine regime
            regime, confidence, rationale = self._classify_regime(
                vol, drawdown, trend, avg_correlation
            )
            
            # Build constraint override suggestions based on regime
            overrides = self._suggest_overrides(
                regime, vol, drawdown, context.current_constraints
            )
            
            execution_time = (time.perf_counter() - start_time) * 1000
            
            return self._create_success_result(
                outputs={
                    "regime_label": regime,
                    "indicators": {
                        "volatility": vol,
                        "drawdown": drawdown,
                        "trend_strength": trend,
                        "avg_correlation": avg_correlation,
                    },
                    "suggested_overrides": [o.to_dict() for o in overrides],
                },
                rationale=rationale,
                confidence=confidence,
                execution_time_ms=execution_time,
            )
            
        except Exception as e:
            logger.warning(f"RegimeAgent error: {e}")
            return self._create_error_result(str(e))
    
    def _compute_avg_correlation(self, context: AgentContext) -> float:
        """Compute average pairwise correlation across assets."""
        if len(context.returns_history.columns) < 2:
            return 0.0
        
        window = min(26, len(context.returns_history))
        if window < 4:
            return 0.0
        
        returns = context.returns_history.iloc[-window:].dropna(axis=1, how="all")
        if len(returns.columns) < 2:
            return 0.0
        
        corr_matrix = returns.corr()
        
        # Get upper triangle (excluding diagonal)
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
        upper_corrs = corr_matrix.values[mask]
        
        return float(np.nanmean(upper_corrs))
    
    def _classify_regime(
        self,
        vol: float | None,
        drawdown: float | None,
        trend: float | None,
        avg_correlation: float,
    ) -> tuple[str, float, str]:
        """Classify regime and return (label, confidence, rationale)."""
        
        # Default values
        if vol is None:
            vol = 0.15
        if drawdown is None:
            drawdown = 0.0
        if trend is None:
            trend = 0.0
        
        reasons = []
        confidence = 0.5
        
        # Crisis detection (highest priority)
        if drawdown < self.drawdown_threshold and vol > self.vol_threshold_high:
            reasons.append(f"deep drawdown ({drawdown:.1%}) + high vol ({vol:.1%})")
            if avg_correlation > self.correlation_crisis_threshold:
                reasons.append(f"correlation spike ({avg_correlation:.2f})")
                confidence = 0.85
            else:
                confidence = 0.75
            return RegimeLabel.CRISIS.value, confidence, "CRISIS: " + ", ".join(reasons)
        
        # High volatility regime
        if vol > self.vol_threshold_high:
            reasons.append(f"high volatility ({vol:.1%})")
            confidence = 0.7
            return RegimeLabel.HIGH_VOL.value, confidence, "HIGH_VOL: " + ", ".join(reasons)
        
        # Low volatility regime
        if vol < self.vol_threshold_low:
            reasons.append(f"low volatility ({vol:.1%})")
            confidence = 0.65
            
            # Combine with trend for risk-on/off
            if trend > self.trend_threshold:
                reasons.append(f"positive trend ({trend:.1%})")
                return RegimeLabel.RISK_ON.value, 0.7, "RISK_ON: " + ", ".join(reasons)
            elif trend < -self.trend_threshold:
                reasons.append(f"negative trend ({trend:.1%})")
                return RegimeLabel.RISK_OFF.value, 0.7, "RISK_OFF: " + ", ".join(reasons)
            
            return RegimeLabel.LOW_VOL.value, confidence, "LOW_VOL: " + ", ".join(reasons)
        
        # Moderate volatility - use trend
        if trend > self.trend_threshold:
            reasons.append(f"positive trend ({trend:.1%})")
            if drawdown > -0.05:
                reasons.append(f"shallow drawdown ({drawdown:.1%})")
                confidence = 0.65
            else:
                confidence = 0.55
            return RegimeLabel.RISK_ON.value, confidence, "RISK_ON: " + ", ".join(reasons)
        
        if trend < -self.trend_threshold:
            reasons.append(f"negative trend ({trend:.1%})")
            confidence = 0.6
            return RegimeLabel.RISK_OFF.value, confidence, "RISK_OFF: " + ", ".join(reasons)
        
        # Default to neutral
        reasons.append("no strong signals")
        return RegimeLabel.NEUTRAL.value, 0.5, "NEUTRAL: " + ", ".join(reasons)
    
    def _suggest_overrides(
        self,
        regime: str,
        vol: float | None,
        drawdown: float | None,
        current_constraints: dict[str, Any],
    ) -> list[ConstraintOverride]:
        """Suggest constraint overrides based on regime."""
        overrides = []
        
        # Get current constraint values
        current_gross = current_constraints.get("gross_leverage_max", 1.5)
        current_vol_target = current_constraints.get("vol_target", 0.10)
        current_scenario_floor = current_constraints.get("scenario_floor", -0.08)
        
        if regime == RegimeLabel.CRISIS.value:
            # Tighten everything in crisis
            overrides.append(ConstraintOverride(
                constraint_name="gross_leverage_max",
                current_value=current_gross,
                suggested_value=min(current_gross, 1.0),
                reason="Crisis regime - reduce leverage",
                confidence=0.8,
                is_tightening=True,
            ))
            overrides.append(ConstraintOverride(
                constraint_name="vol_target",
                current_value=current_vol_target,
                suggested_value=current_vol_target * 0.7,
                reason="Crisis regime - reduce vol target",
                confidence=0.75,
                is_tightening=True,
            ))
        
        elif regime == RegimeLabel.HIGH_VOL.value:
            # Moderate tightening
            overrides.append(ConstraintOverride(
                constraint_name="gross_leverage_max",
                current_value=current_gross,
                suggested_value=min(current_gross, 1.2),
                reason="High vol regime - reduce leverage",
                confidence=0.65,
                is_tightening=True,
            ))
        
        elif regime == RegimeLabel.RISK_OFF.value:
            # Slight tightening
            if drawdown is not None and drawdown < -0.10:
                overrides.append(ConstraintOverride(
                    constraint_name="scenario_floor",
                    current_value=current_scenario_floor,
                    suggested_value=max(current_scenario_floor, -0.06),
                    reason="Risk-off with drawdown - tighter floor",
                    confidence=0.6,
                    is_tightening=True,
                ))
        
        elif regime == RegimeLabel.RISK_ON.value:
            # Can loosen slightly (advisory only)
            if vol is not None and vol < 0.12:
                overrides.append(ConstraintOverride(
                    constraint_name="gross_leverage_max",
                    current_value=current_gross,
                    suggested_value=min(current_gross + 0.1, 1.5),
                    reason="Low vol risk-on - can increase leverage",
                    confidence=0.5,
                    is_tightening=False,
                ))
        
        return overrides


@register_agent(name="constraint_advisor", enabled_by_default=True)
class ConstraintAdvisorAgent(Agent):
    """
    Constraint advisory agent.
    
    Analyzes current regime, portfolio state, and forecasts to propose
    constraint adjustments. All recommendations are advisory-only and
    must respect hard safety floors.
    
    Recommendations include:
    - Tighter gross leverage in high volatility
    - Tighter drawdown target after large drawdowns
    - Position caps based on correlation clustering
    """
    
    def __init__(
        self,
        min_gross_leverage: float = 0.5,
        max_gross_leverage: float = 1.5,
        min_scenario_floor: float = -0.15,
        concentration_threshold: float = 0.5,
    ) -> None:
        self.min_gross_leverage = min_gross_leverage
        self.max_gross_leverage = max_gross_leverage
        self.min_scenario_floor = min_scenario_floor
        self.concentration_threshold = concentration_threshold
    
    @property
    def name(self) -> str:
        return "constraint_advisor"
    
    @property
    def description(self) -> str:
        return "Proposes constraint adjustments based on regime and portfolio state"
    
    def run(self, context: AgentContext) -> AgentResult:
        """Generate constraint adjustment recommendations."""
        start_time = time.perf_counter()
        
        if not self.validate_context(context):
            return self._create_error_result("Insufficient context data")
        
        try:
            overrides = []
            reasons = []
            
            # 1. Leverage adjustment based on volatility
            leverage_override = self._analyze_leverage(context)
            if leverage_override:
                overrides.append(leverage_override)
                reasons.append(f"leverage: {leverage_override.reason}")
            
            # 2. Scenario floor adjustment based on drawdown
            floor_override = self._analyze_scenario_floor(context)
            if floor_override:
                overrides.append(floor_override)
                reasons.append(f"floor: {floor_override.reason}")
            
            # 3. Position concentration analysis
            concentration_overrides = self._analyze_concentration(context)
            overrides.extend(concentration_overrides)
            if concentration_overrides:
                reasons.append(f"{len(concentration_overrides)} position cap suggestions")
            
            # 4. Turnover adjustment based on forecast uncertainty
            turnover_override = self._analyze_turnover(context)
            if turnover_override:
                overrides.append(turnover_override)
                reasons.append(f"turnover: {turnover_override.reason}")
            
            execution_time = (time.perf_counter() - start_time) * 1000
            
            confidence = 0.5 + 0.1 * len(overrides)  # More suggestions = more confidence
            confidence = min(confidence, 0.85)
            
            return self._create_success_result(
                outputs={
                    "suggested_overrides": [o.to_dict() for o in overrides],
                    "n_suggestions": len(overrides),
                },
                rationale="; ".join(reasons) if reasons else "No adjustments recommended",
                confidence=confidence,
                execution_time_ms=execution_time,
            )
            
        except Exception as e:
            logger.warning(f"ConstraintAdvisorAgent error: {e}")
            return self._create_error_result(str(e))
    
    def _analyze_leverage(self, context: AgentContext) -> ConstraintOverride | None:
        """Analyze and suggest leverage adjustment."""
        # Get current volatility across assets
        vols = []
        for ticker in context.tickers:
            vol = context.get_rolling_vol(ticker, window=12)
            if vol is not None:
                vols.append(vol)
        
        if not vols:
            return None
        
        avg_vol = np.mean(vols)
        current_leverage = context.current_constraints.get("gross_leverage_max", 1.5)
        
        # High vol → reduce leverage
        if avg_vol > 0.25:
            suggested = max(self.min_gross_leverage, current_leverage * 0.7)
            return ConstraintOverride(
                constraint_name="gross_leverage_max",
                current_value=current_leverage,
                suggested_value=suggested,
                reason=f"avg vol {avg_vol:.1%} > 25%",
                confidence=0.7,
                is_tightening=True,
            )
        
        # Very low vol → can increase (carefully)
        if avg_vol < 0.08 and current_leverage < self.max_gross_leverage:
            suggested = min(self.max_gross_leverage, current_leverage * 1.1)
            return ConstraintOverride(
                constraint_name="gross_leverage_max",
                current_value=current_leverage,
                suggested_value=suggested,
                reason=f"avg vol {avg_vol:.1%} < 8%",
                confidence=0.5,
                is_tightening=False,
            )
        
        return None
    
    def _analyze_scenario_floor(self, context: AgentContext) -> ConstraintOverride | None:
        """Analyze and suggest scenario floor adjustment."""
        # Check portfolio drawdown
        portfolio_dd = None
        if context.prev_weights:
            weighted_dd = 0.0
            for ticker, weight in context.prev_weights.items():
                dd = context.get_drawdown(ticker)
                if dd is not None:
                    weighted_dd += weight * dd
            portfolio_dd = weighted_dd
        
        current_floor = context.current_constraints.get("scenario_floor", -0.08)
        
        if portfolio_dd is not None and portfolio_dd < -0.10:
            # After significant drawdown, tighten floor
            suggested = max(self.min_scenario_floor, current_floor * 0.75)
            return ConstraintOverride(
                constraint_name="scenario_floor",
                current_value=current_floor,
                suggested_value=suggested,
                reason=f"portfolio DD {portfolio_dd:.1%}",
                confidence=0.65,
                is_tightening=True,
            )
        
        return None
    
    def _analyze_concentration(self, context: AgentContext) -> list[ConstraintOverride]:
        """Analyze correlation clustering for position caps."""
        overrides = []
        
        if context.covariance is None or len(context.tickers) < 2:
            return overrides
        
        # Convert covariance to correlation
        n = len(context.tickers)
        if context.covariance.shape[0] != n:
            return overrides
        
        std = np.sqrt(np.diag(context.covariance))
        std[std == 0] = 1e-8
        corr = context.covariance / np.outer(std, std)
        
        # Find highly correlated pairs
        current_max_weight = context.current_constraints.get("max_weight", 0.40)
        
        for i in range(n):
            high_corr_count = 0
            for j in range(n):
                if i != j and corr[i, j] > 0.7:
                    high_corr_count += 1
            
            if high_corr_count >= 2:
                # Asset is highly correlated with multiple others
                suggested = max(0.15, current_max_weight * 0.75)
                overrides.append(ConstraintOverride(
                    constraint_name=f"max_weight_{context.tickers[i]}",
                    current_value=current_max_weight,
                    suggested_value=suggested,
                    reason=f"{context.tickers[i]} corr>0.7 with {high_corr_count} assets",
                    confidence=0.6,
                    is_tightening=True,
                ))
        
        return overrides
    
    def _analyze_turnover(self, context: AgentContext) -> ConstraintOverride | None:
        """Analyze forecast uncertainty for turnover adjustment."""
        if not context.calibrated_forecasts:
            return None
        
        # High uncertainty → reduce turnover
        avg_sigma = np.mean([sigma for _, sigma in context.calibrated_forecasts.values()])
        current_turnover = context.current_constraints.get("max_turnover", 0.25)
        
        if avg_sigma > 0.05:  # High uncertainty
            suggested = max(0.10, current_turnover * 0.7)
            return ConstraintOverride(
                constraint_name="max_turnover",
                current_value=current_turnover,
                suggested_value=suggested,
                reason=f"high avg σ ({avg_sigma:.1%})",
                confidence=0.6,
                is_tightening=True,
            )
        
        return None


@register_agent(name="model_weighting", enabled_by_default=True)
class ModelWeightingAgent(Agent):
    """
    Model weighting advisory agent.
    
    Analyzes recent validation metrics and calibration factors to propose:
    - Aggregation method (precision_weighted, equal_weighted, pick_best)
    - Per-model weight adjustments
    
    Uses calibration scale factors as a proxy for model reliability:
    - Scale factor ≈ 1 means well-calibrated
    - Scale factor >> 1 means model underestimates uncertainty
    - Scale factor << 1 means model overestimates uncertainty
    """
    
    def __init__(
        self,
        calibration_threshold_low: float = 0.5,
        calibration_threshold_high: float = 2.0,
        min_model_weight: float = 0.1,
    ) -> None:
        self.calibration_threshold_low = calibration_threshold_low
        self.calibration_threshold_high = calibration_threshold_high
        self.min_model_weight = min_model_weight
    
    @property
    def name(self) -> str:
        return "model_weighting"
    
    @property
    def description(self) -> str:
        return "Proposes model aggregation method and weight adjustments"
    
    def run(self, context: AgentContext) -> AgentResult:
        """Generate model weighting recommendations."""
        start_time = time.perf_counter()
        
        try:
            model_advice = []
            aggregation_advice = AggregationAdvice.PRECISION_WEIGHTED
            reasons = []
            
            # Analyze calibration factors
            if context.calibration_factors:
                calibration_analysis = self._analyze_calibration(context.calibration_factors)
                model_advice.extend(calibration_analysis["advice"])
                aggregation_advice = calibration_analysis["aggregation"]
                reasons.extend(calibration_analysis["reasons"])
            else:
                reasons.append("No calibration data - using default precision_weighted")
            
            # Analyze validation metrics if available
            if context.validation_metrics:
                validation_analysis = self._analyze_validation(context.validation_metrics)
                # Merge with calibration advice
                for va in validation_analysis["advice"]:
                    existing = next((a for a in model_advice if a.model_name == va.model_name), None)
                    if existing:
                        # Average the weights
                        existing.suggested_weight = (existing.suggested_weight + va.suggested_weight) / 2
                        existing.reason += f"; {va.reason}"
                    else:
                        model_advice.append(va)
                reasons.extend(validation_analysis["reasons"])
            
            execution_time = (time.perf_counter() - start_time) * 1000
            
            # Confidence based on data availability
            confidence = 0.5
            if context.calibration_factors:
                confidence += 0.15
            if context.validation_metrics:
                confidence += 0.15
            
            return self._create_success_result(
                outputs={
                    "aggregation_advice": aggregation_advice.value,
                    "model_weights": [m.to_dict() for m in model_advice],
                },
                rationale="; ".join(reasons) if reasons else "Default settings recommended",
                confidence=confidence,
                execution_time_ms=execution_time,
            )
            
        except Exception as e:
            logger.warning(f"ModelWeightingAgent error: {e}")
            return self._create_error_result(str(e))
    
    def _analyze_calibration(
        self,
        calibration_factors: dict[str, dict[str, float]],
    ) -> dict[str, Any]:
        """Analyze calibration factors to recommend model weights."""
        advice = []
        reasons = []
        
        # Compute average calibration factor per model
        model_avg_factors = {}
        for model_name, asset_factors in calibration_factors.items():
            factors = list(asset_factors.values())
            if factors:
                model_avg_factors[model_name] = np.mean(factors)
        
        if not model_avg_factors:
            return {
                "advice": [],
                "aggregation": AggregationAdvice.EQUAL_WEIGHTED,
                "reasons": ["No calibration factors available"],
            }
        
        # Determine aggregation method
        factors_std = np.std(list(model_avg_factors.values()))
        
        if factors_std > 0.5:
            # High variance in calibration → use pick_best
            aggregation = AggregationAdvice.PICK_BEST
            reasons.append(f"high calibration variance ({factors_std:.2f}) → pick_best")
        elif factors_std < 0.2:
            # Low variance → equal weight is fine
            aggregation = AggregationAdvice.EQUAL_WEIGHTED
            reasons.append(f"similar calibration ({factors_std:.2f}) → equal_weighted")
        else:
            aggregation = AggregationAdvice.PRECISION_WEIGHTED
            reasons.append("moderate calibration variance → precision_weighted")
        
        # Generate per-model advice
        for model_name, avg_factor in model_avg_factors.items():
            if avg_factor < self.calibration_threshold_low:
                # Model overestimates uncertainty - trust it less
                weight = self.min_model_weight
                reason = f"overestimates σ (factor={avg_factor:.2f})"
            elif avg_factor > self.calibration_threshold_high:
                # Model underestimates uncertainty - trust it less
                weight = self.min_model_weight
                reason = f"underestimates σ (factor={avg_factor:.2f})"
            else:
                # Well calibrated
                # Weight inversely proportional to distance from 1.0
                distance = abs(avg_factor - 1.0)
                weight = max(self.min_model_weight, 1.0 - distance)
                reason = f"well calibrated (factor={avg_factor:.2f})"
            
            advice.append(ModelWeightAdvice(
                model_name=model_name,
                suggested_weight=weight,
                reason=reason,
                recent_performance=avg_factor,
            ))
        
        # Normalize weights
        total_weight = sum(a.suggested_weight for a in advice)
        if total_weight > 0:
            for a in advice:
                a.suggested_weight /= total_weight
        
        return {
            "advice": advice,
            "aggregation": aggregation,
            "reasons": reasons,
        }
    
    def _analyze_validation(
        self,
        validation_metrics: dict[str, dict[str, float]],
    ) -> dict[str, Any]:
        """Analyze validation metrics for model weighting."""
        advice = []
        reasons = []
        
        # Look for directional accuracy or IC
        for model_name, metrics in validation_metrics.items():
            weight = 0.5  # Default
            reason_parts = []
            
            if "directional_accuracy" in metrics:
                da = metrics["directional_accuracy"]
                if da > 0.55:
                    weight = min(1.0, weight + 0.2)
                    reason_parts.append(f"good DA ({da:.1%})")
                elif da < 0.45:
                    weight = max(0.1, weight - 0.2)
                    reason_parts.append(f"poor DA ({da:.1%})")
            
            if "information_coefficient" in metrics:
                ic = metrics["information_coefficient"]
                if ic > 0.05:
                    weight = min(1.0, weight + 0.15)
                    reason_parts.append(f"positive IC ({ic:.3f})")
                elif ic < -0.05:
                    weight = max(0.1, weight - 0.2)
                    reason_parts.append(f"negative IC ({ic:.3f})")
            
            if reason_parts:
                advice.append(ModelWeightAdvice(
                    model_name=model_name,
                    suggested_weight=weight,
                    reason=", ".join(reason_parts),
                ))
                reasons.append(f"{model_name}: {', '.join(reason_parts)}")
        
        return {"advice": advice, "reasons": reasons}
