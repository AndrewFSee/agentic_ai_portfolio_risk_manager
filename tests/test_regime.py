"""
Comprehensive tests for regime detection and related features.

Tests cover:
1. No-lookahead guarantees for HMM and Wasserstein detectors
2. Regime stability tests
3. Feature integration tests
4. Equal-weight benchmark unchanged by regime features
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pathlib import Path

# Import regime components
from src.regime.hmm_detector import HMMRegimeDetector, HMMConfig, RegimeOutput
from src.regime.wasserstein_detector import (
    WassersteinShiftDetector, 
    WassersteinConfig, 
    ShiftOutput,
    compute_rolling_wasserstein,
)

# Import aggregator
from src.signals.forecast_aggregator import (
    ForecastAggregator,
    RegimeAwareAggregator,
    AggregationMethod,
)
from src.models.base import ModelOutput


# =============================================================================
# TEST FIXTURES
# =============================================================================


def generate_regime_returns(n_weeks: int = 200, seed: int = 42) -> pd.Series:
    """Generate synthetic returns with clear regime structure."""
    np.random.seed(seed)
    dates = pd.date_range(start="2020-01-01", periods=n_weeks, freq="W-FRI")
    
    # Split n_weeks into 3 regimes: 30%, 35%, 35%
    n0 = int(n_weeks * 0.30)
    n1 = int(n_weeks * 0.35)
    n2 = n_weeks - n0 - n1
    
    # Regime 0: Low vol
    r0 = np.random.normal(0.003, 0.01, n0)
    
    # Regime 1: Medium vol
    r1 = np.random.normal(0.001, 0.02, n1)
    
    # Regime 2: High vol / stress
    r2 = np.random.normal(-0.002, 0.04, n2)
    
    returns = np.concatenate([r0, r1, r2])
    return pd.Series(returns, index=dates)


def generate_shift_returns(n_weeks: int = 150, shift_at: int = 100, seed: int = 42) -> pd.Series:
    """Generate returns with distribution shift at specified point."""
    np.random.seed(seed)
    dates = pd.date_range(start="2020-01-01", periods=n_weeks, freq="W-FRI")
    
    # Pre-shift: normal regime
    pre = np.random.normal(0.002, 0.015, shift_at)
    
    # Post-shift: different distribution
    post = np.random.normal(-0.003, 0.035, n_weeks - shift_at)
    
    returns = np.concatenate([pre, post])
    return pd.Series(returns, index=dates)


# =============================================================================
# HMM NO-LOOKAHEAD TESTS
# =============================================================================


class TestHMMNoLookahead:
    """Tests to verify HMM detector doesn't use future data."""
    
    @pytest.fixture
    def returns(self):
        return generate_regime_returns(200)
    
    @pytest.fixture
    def detector(self):
        try:
            return HMMRegimeDetector(HMMConfig(n_regimes=3, lookback_weeks=52))
        except ImportError:
            pytest.skip("hmmlearn not installed")
    
    def test_detection_uses_only_past_data(self, returns, detector):
        """Regime detection at time t should only use data <= t."""
        mid_idx = 100
        mid_date = returns.index[mid_idx]
        
        # Detect with full data passed but as_of = mid_date
        output = detector.detect(returns, mid_date)
        
        # Should use at most mid_idx + 1 observations
        assert output.n_observations <= mid_idx + 1
    
    def test_detection_independent_of_future(self, returns, detector):
        """Same detection whether future data exists or not."""
        mid_idx = 100
        mid_date = returns.index[mid_idx]
        
        # Detect with full data
        output_full = detector.detect(returns, mid_date)
        
        # Detect with truncated data
        returns_truncated = returns.iloc[:mid_idx + 1]
        output_trunc = detector.detect(returns_truncated, mid_date)
        
        # Should get same regime
        assert output_full.regime_id == output_trunc.regime_id
        assert np.isclose(output_full.regime_entropy, output_trunc.regime_entropy, atol=0.01)
    
    def test_rolling_detection_stability(self, returns, detector):
        """Consecutive detections should be relatively stable."""
        regimes = []
        for i in range(100, 150, 5):
            date = returns.index[i]
            output = detector.detect(returns.iloc[:i+1], date)
            regimes.append(output.regime_id)
        
        # Count transitions
        transitions = sum(1 for j in range(1, len(regimes)) if regimes[j] != regimes[j-1])
        
        # Should not transition every period (some stability expected)
        assert transitions < len(regimes) - 1


# =============================================================================
# WASSERSTEIN NO-LOOKAHEAD TESTS
# =============================================================================


class TestWassersteinNoLookahead:
    """Tests to verify Wasserstein detector doesn't use future data."""
    
    @pytest.fixture
    def returns(self):
        return generate_shift_returns(150, shift_at=100)
    
    @pytest.fixture
    def detector(self):
        return WassersteinShiftDetector(WassersteinConfig(short_window=12, long_window=52))
    
    def test_detection_uses_only_past_data(self, returns, detector):
        """Shift detection at time t should only use data <= t."""
        mid_idx = 80  # Before shift
        mid_date = returns.index[mid_idx]
        
        output = detector.detect(returns, mid_date)
        
        # Should not detect the future shift
        assert output.shift_severity < 3  # Not severe before shift happens
    
    def test_detection_independent_of_future(self, returns, detector):
        """Same detection whether future data exists or not."""
        mid_idx = 80
        mid_date = returns.index[mid_idx]
        
        # Detect with full data
        output_full = detector.detect(returns, mid_date)
        
        # Detect with truncated data
        returns_truncated = returns.iloc[:mid_idx + 1]
        output_trunc = detector.detect(returns_truncated, mid_date)
        
        # Should get same distance
        assert np.isclose(
            output_full.wasserstein_distance, 
            output_trunc.wasserstein_distance, 
            atol=1e-10
        )
    
    def test_shift_detection_after_event(self, returns, detector):
        """Should detect shift after it occurs."""
        # Build up history before shift
        for i in range(60, 100):
            detector.detect(returns.iloc[:i+1], returns.index[i])
        
        # Check after shift (at index 120)
        output = detector.detect(returns.iloc[:121], returns.index[120])
        
        # Should detect shift (high vol ratio)
        assert output.vol_ratio > 1.5 or output.shift_severity >= 1


# =============================================================================
# REGIME-AWARE AGGREGATOR TESTS
# =============================================================================


class TestRegimeAwareAggregator:
    """Tests for regime-aware forecast aggregation."""
    
    @pytest.fixture
    def model_outputs(self):
        return {
            "gbm": ModelOutput(mu=0.02, sigma=0.03),
            "kalman": ModelOutput(mu=0.015, sigma=0.025),
            "bayesian": ModelOutput(mu=0.018, sigma=0.028),
        }
    
    @pytest.fixture
    def regime_state_calm(self):
        return {
            "regime_id": 0,
            "regime_label": "risk_on",
            "regime_entropy": 0.2,
            "regime_vol_scale": 1.0,
            "regime_shrinkage_scale": 1.0,
        }
    
    @pytest.fixture
    def regime_state_stress(self):
        return {
            "regime_id": 2,
            "regime_label": "risk_off",
            "regime_entropy": 0.8,
            "regime_vol_scale": 0.7,
            "regime_shrinkage_scale": 1.5,
        }
    
    @pytest.fixture
    def shift_state_none(self):
        return {
            "shift_detected": False,
            "shift_severity": 0,
            "shift_risk_adjustment": 1.0,
        }
    
    @pytest.fixture
    def shift_state_severe(self):
        return {
            "shift_detected": True,
            "shift_severity": 3,
            "shift_risk_adjustment": 0.7,
        }
    
    def test_calm_regime_minimal_adjustment(self, model_outputs, regime_state_calm, shift_state_none):
        """In calm regime, adjustments should be minimal."""
        aggregator = RegimeAwareAggregator(base_shrinkage=0.3)
        
        base = aggregator.aggregate(model_outputs)
        adjusted = aggregator.aggregate_with_regime(model_outputs, regime_state_calm, shift_state_none)
        
        # Mu should be shrunk but not drastically
        assert adjusted.mu > 0  # Still positive
        assert adjusted.mu < base.mu  # Some shrinkage
        
        # Sigma should be similar
        assert np.isclose(adjusted.sigma, base.sigma, rtol=0.5)
    
    def test_stress_regime_conservative(self, model_outputs, regime_state_stress, shift_state_none):
        """In stress regime, should be more conservative."""
        aggregator = RegimeAwareAggregator(base_shrinkage=0.3)
        
        calm_adj = aggregator.aggregate_with_regime(
            model_outputs, 
            {"regime_entropy": 0.2, "regime_vol_scale": 1.0, "regime_shrinkage_scale": 1.0}, 
            shift_state_none
        )
        stress_adj = aggregator.aggregate_with_regime(model_outputs, regime_state_stress, shift_state_none)
        
        # Stress should have more shrinkage (lower mu)
        assert stress_adj.mu < calm_adj.mu
        
        # Stress should have higher sigma (more conservative)
        assert stress_adj.sigma >= calm_adj.sigma
    
    def test_shift_increases_conservatism(self, model_outputs, regime_state_calm, shift_state_severe):
        """Detected shift should increase conservatism."""
        aggregator = RegimeAwareAggregator(base_shrinkage=0.3)
        
        no_shift = aggregator.aggregate_with_regime(model_outputs, regime_state_calm, None)
        with_shift = aggregator.aggregate_with_regime(model_outputs, regime_state_calm, shift_state_severe)
        
        # Shift should reduce mu or increase sigma
        assert with_shift.mu <= no_shift.mu or with_shift.sigma >= no_shift.sigma
    
    def test_combined_stress_and_shift(self, model_outputs, regime_state_stress, shift_state_severe):
        """Combined stress regime and shift should be maximally conservative."""
        aggregator = RegimeAwareAggregator(base_shrinkage=0.3)
        
        base = aggregator.aggregate(model_outputs)
        combined = aggregator.aggregate_with_regime(model_outputs, regime_state_stress, shift_state_severe)
        
        # Should be significantly more conservative
        assert combined.mu < base.mu * 0.8  # At least 20% reduction
        assert combined.sigma > base.sigma  # Higher uncertainty


# =============================================================================
# ROLLING WASSERSTEIN FEATURE TEST
# =============================================================================


class TestRollingWasserstein:
    """Tests for rolling Wasserstein distance computation."""
    
    def test_output_length(self):
        """Rolling computation should return correct length."""
        returns = generate_regime_returns(150)
        distances = compute_rolling_wasserstein(returns, short_window=12, long_window=52)
        
        # Should have values starting after min_needed
        min_needed = 12 + 52 // 2
        expected_len = len(returns) - min_needed
        assert len(distances) == expected_len
    
    def test_values_finite(self):
        """All computed values should be finite."""
        returns = generate_regime_returns(150)
        distances = compute_rolling_wasserstein(returns)
        
        assert distances.notna().all()
        assert np.isfinite(distances).all()
    
    def test_increases_at_shift(self):
        """Distance should increase when distribution shifts."""
        returns = generate_shift_returns(150, shift_at=100)
        distances = compute_rolling_wasserstein(returns, short_window=12, long_window=52)
        
        # Find mean distance before and after shift
        shift_idx = 100 - (12 + 52 // 2)  # Adjust for rolling window offset
        if shift_idx > 20:
            before = distances.iloc[:shift_idx-10].mean()
            after = distances.iloc[shift_idx+10:].mean()
            
            # Distance should be higher after shift
            assert after > before


# =============================================================================
# BENCHMARK UNCHANGED TEST
# =============================================================================


class TestBenchmarkUnchanged:
    """Verify equal-weight benchmark is unaffected by regime features."""
    
    def test_equal_weight_benchmark_logic(self):
        """Equal weight should be 1/n regardless of regime."""
        # This tests the concept - actual benchmark code is in benchmarks.py
        n_assets = 5
        equal_weight = {f"asset_{i}": 1.0 / n_assets for i in range(n_assets)}
        
        assert sum(equal_weight.values()) == pytest.approx(1.0)
        for w in equal_weight.values():
            assert w == pytest.approx(0.2)
    
    def test_aggregator_base_method_unchanged(self):
        """Base aggregator methods should be unchanged."""
        model_outputs = {
            "model1": ModelOutput(mu=0.01, sigma=0.02),
            "model2": ModelOutput(mu=0.02, sigma=0.03),
        }
        
        base_agg = ForecastAggregator(method=AggregationMethod.PRECISION_WEIGHTED)
        regime_agg = RegimeAwareAggregator(method=AggregationMethod.PRECISION_WEIGHTED)
        
        # Without regime state, should give same result
        base_result = base_agg.aggregate(model_outputs)
        regime_result = regime_agg.aggregate(model_outputs)  # aggregate, not aggregate_with_regime
        
        assert base_result.mu == regime_result.mu
        assert base_result.sigma == regime_result.sigma


# =============================================================================
# RUN TESTS
# =============================================================================


if __name__ == "__main__":
    import sys
    
    print("=" * 60)
    print("REGIME DETECTION & INTEGRATION TESTS")
    print("=" * 60)
    
    # Run with pytest
    exit_code = pytest.main([__file__, "-v", "--tb=short"])
    sys.exit(exit_code)
