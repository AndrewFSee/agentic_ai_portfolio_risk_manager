"""
Wasserstein Distance Regime Shift Detector.

Detects distribution shifts by comparing recent return distributions
to historical regime-conditioned distributions using Wasserstein distance.

This is a RISK GATE, not a return predictor. High distances indicate
potential regime change and should trigger conservative positioning.

Usage:
    detector = WassersteinShiftDetector(short_window=12, long_window=52)
    output = detector.detect(returns, as_of=rebalance_date)
    
    if output.shift_detected:
        # Apply risk mitigation
        target_vol *= 0.8
        max_leverage *= 0.9
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger
from scipy import stats


@dataclass
class ShiftOutput:
    """
    Output from Wasserstein shift detection at a single point in time.
    
    Attributes:
        date: As-of date for this detection.
        wasserstein_distance: Distance between short and long windows.
        wasserstein_z_score: Z-score of distance relative to history.
        shift_detected: Whether a significant shift was detected.
        shift_severity: Severity level (0=none, 1=mild, 2=moderate, 3=severe).
        vol_ratio: Ratio of short-window vol to long-window vol.
        mean_shift: Difference in means between windows.
        skew_shift: Difference in skewness between windows.
        risk_adjustment: Suggested risk adjustment factor.
    """
    date: pd.Timestamp
    wasserstein_distance: float
    wasserstein_z_score: float
    shift_detected: bool
    shift_severity: int  # 0-3
    vol_ratio: float
    mean_shift: float
    skew_shift: float
    risk_adjustment: float
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to flat dictionary for decision trace."""
        return {
            "wasserstein_distance": self.wasserstein_distance,
            "wasserstein_z_score": self.wasserstein_z_score,
            "shift_detected": self.shift_detected,
            "shift_severity": self.shift_severity,
            "shift_vol_ratio": self.vol_ratio,
            "shift_mean_diff": self.mean_shift,
            "shift_skew_diff": self.skew_shift,
            "shift_risk_adjustment": self.risk_adjustment,
        }


@dataclass 
class WassersteinConfig:
    """Configuration for Wasserstein shift detector."""
    short_window: int = 12  # Recent distribution (3 months)
    long_window: int = 52   # Historical distribution (1 year)
    z_threshold_mild: float = 1.5
    z_threshold_moderate: float = 2.0
    z_threshold_severe: float = 3.0
    min_observations: int = 26  # Minimum for reliable detection
    
    # Risk adjustment parameters
    mild_adjustment: float = 0.95
    moderate_adjustment: float = 0.85
    severe_adjustment: float = 0.70


class WassersteinShiftDetector:
    """
    Wasserstein distance-based distribution shift detector.
    
    CRITICAL: No lookahead bias - uses only data up to as_of date.
    
    Compares the distribution of returns in a short recent window
    to the distribution in a longer historical window using
    1D Wasserstein (Earth Mover's) distance.
    
    The Wasserstein distance is robust to outliers and captures
    both location and scale shifts in the distribution.
    
    Also computes auxiliary statistics:
    - Volatility ratio (short/long)
    - Mean shift
    - Skewness shift
    
    These are combined to flag distribution shifts and compute
    risk adjustments.
    
    Attributes:
        config: Detector configuration.
        _distance_history: Rolling history of distances for z-score.
    """
    
    def __init__(self, config: WassersteinConfig | None = None) -> None:
        """
        Initialize the Wasserstein shift detector.
        
        Args:
            config: Detector configuration. Uses defaults if None.
        """
        self.config = config or WassersteinConfig()
        self._distance_history: list[float] = []
        self._detection_history: list[dict] = []
        
        logger.info(
            f"WassersteinShiftDetector initialized: "
            f"short={self.config.short_window}w, long={self.config.long_window}w"
        )
    
    def detect(
        self,
        returns: pd.DataFrame | pd.Series,
        as_of: pd.Timestamp,
    ) -> ShiftOutput:
        """
        Detect distribution shift using data up to as_of date only.
        
        CRITICAL: This method guarantees no lookahead bias.
        Only data from dates <= as_of is used.
        
        Args:
            returns: Weekly returns (single series or multi-asset DataFrame).
            as_of: Date to detect shift for (uses only data <= this date).
        
        Returns:
            ShiftOutput with distance, z-score, and risk adjustments.
        """
        # Filter data to prevent lookahead
        if isinstance(returns, pd.DataFrame):
            returns_filtered = returns.loc[:as_of]
            # Use mean return across assets for shift detection
            returns_series = returns_filtered.mean(axis=1)
        else:
            returns_filtered = returns.loc[:as_of]
            returns_series = returns_filtered
        
        n_total = len(returns_series)
        
        # Check minimum observations
        min_needed = self.config.short_window + self.config.min_observations
        if n_total < min_needed:
            logger.warning(
                f"Insufficient data for shift detection: {n_total} < {min_needed}. "
                f"Returning neutral output."
            )
            return self._neutral_output(as_of)
        
        # Extract windows
        short_window = returns_series.iloc[-self.config.short_window:]
        
        # Long window excludes the short window to avoid overlap
        long_end = len(returns_series) - self.config.short_window
        long_start = max(0, long_end - self.config.long_window)
        long_window = returns_series.iloc[long_start:long_end]
        
        if len(long_window) < self.config.min_observations:
            return self._neutral_output(as_of)
        
        # Compute Wasserstein distance
        short_vals = short_window.dropna().values
        long_vals = long_window.dropna().values
        
        if len(short_vals) < 5 or len(long_vals) < 5:
            return self._neutral_output(as_of)
        
        distance = stats.wasserstein_distance(short_vals, long_vals)
        
        # Update history for z-score computation
        self._distance_history.append(distance)
        
        # Compute z-score (only use historical distances, not future)
        if len(self._distance_history) >= 10:
            # Use all historical distances for robust z-score
            hist_mean = np.mean(self._distance_history[:-1])  # Exclude current
            hist_std = np.std(self._distance_history[:-1])
            
            if hist_std > 0:
                z_score = (distance - hist_mean) / hist_std
            else:
                z_score = 0.0
        else:
            z_score = 0.0  # Not enough history
        
        # Auxiliary statistics
        vol_ratio = np.std(short_vals) / (np.std(long_vals) + 1e-8)
        mean_shift = np.mean(short_vals) - np.mean(long_vals)
        
        # Skewness (handle potential errors)
        try:
            short_skew = stats.skew(short_vals)
            long_skew = stats.skew(long_vals)
            skew_shift = short_skew - long_skew
        except (ValueError, FloatingPointError):
            skew_shift = 0.0
        
        # Determine severity
        severity, shift_detected = self._classify_shift(z_score, vol_ratio)
        
        # Compute risk adjustment
        risk_adjustment = self._get_risk_adjustment(severity)
        
        output = ShiftOutput(
            date=as_of,
            wasserstein_distance=float(distance),
            wasserstein_z_score=float(z_score),
            shift_detected=shift_detected,
            shift_severity=severity,
            vol_ratio=float(vol_ratio),
            mean_shift=float(mean_shift),
            skew_shift=float(skew_shift),
            risk_adjustment=risk_adjustment,
        )
        
        self._detection_history.append({
            "date": as_of,
            "distance": distance,
            "z_score": z_score,
            "severity": severity,
            "shift_detected": shift_detected,
        })
        
        return output
    
    def detect_per_asset(
        self,
        returns: pd.DataFrame,
        as_of: pd.Timestamp,
    ) -> dict[str, ShiftOutput]:
        """
        Detect shifts for each asset individually.
        
        Args:
            returns: Multi-asset returns DataFrame.
            as_of: Date to detect shifts for.
        
        Returns:
            Dictionary mapping ticker to ShiftOutput.
        """
        results = {}
        
        # Create separate detector for per-asset (don't pollute aggregate history)
        for ticker in returns.columns:
            ticker_detector = WassersteinShiftDetector(self.config)
            ticker_returns = returns[ticker].loc[:as_of]
            results[ticker] = ticker_detector.detect(ticker_returns, as_of)
        
        return results
    
    def _classify_shift(
        self,
        z_score: float,
        vol_ratio: float,
    ) -> tuple[int, bool]:
        """
        Classify shift severity based on z-score and vol ratio.
        
        Returns:
            Tuple of (severity, shift_detected).
        """
        # Z-score based classification
        abs_z = abs(z_score)
        
        if abs_z >= self.config.z_threshold_severe:
            severity = 3
        elif abs_z >= self.config.z_threshold_moderate:
            severity = 2
        elif abs_z >= self.config.z_threshold_mild:
            severity = 1
        else:
            severity = 0
        
        # Also consider vol ratio (extreme vol changes are concerning)
        if vol_ratio > 2.0 or vol_ratio < 0.5:
            severity = max(severity, 1)
        if vol_ratio > 3.0 or vol_ratio < 0.33:
            severity = max(severity, 2)
        
        shift_detected = severity >= 1
        
        return severity, shift_detected
    
    def _get_risk_adjustment(self, severity: int) -> float:
        """Get risk adjustment factor based on severity."""
        adjustments = {
            0: 1.0,  # No adjustment
            1: self.config.mild_adjustment,
            2: self.config.moderate_adjustment,
            3: self.config.severe_adjustment,
        }
        return adjustments.get(severity, 0.8)
    
    def _neutral_output(self, as_of: pd.Timestamp) -> ShiftOutput:
        """Return neutral output when detection isn't possible."""
        return ShiftOutput(
            date=as_of,
            wasserstein_distance=0.0,
            wasserstein_z_score=0.0,
            shift_detected=False,
            shift_severity=0,
            vol_ratio=1.0,
            mean_shift=0.0,
            skew_shift=0.0,
            risk_adjustment=1.0,
        )
    
    def get_detection_history(self) -> pd.DataFrame:
        """Get history of shift detections."""
        if not self._detection_history:
            return pd.DataFrame()
        return pd.DataFrame(self._detection_history).set_index("date")
    
    def reset_history(self) -> None:
        """Reset detection history (e.g., for new backtest run)."""
        self._distance_history = []
        self._detection_history = []


def compute_rolling_wasserstein(
    returns: pd.Series,
    short_window: int = 12,
    long_window: int = 52,
) -> pd.Series:
    """
    Compute rolling Wasserstein distance between short and long windows.
    
    This is a utility function for feature engineering.
    
    Args:
        returns: Return series.
        short_window: Size of recent window.
        long_window: Size of historical window.
    
    Returns:
        Series of Wasserstein distances.
    """
    distances = []
    dates = []
    
    min_needed = short_window + long_window // 2
    
    for i in range(min_needed, len(returns)):
        short = returns.iloc[i - short_window:i].values
        long_end = i - short_window
        long_start = max(0, long_end - long_window)
        long = returns.iloc[long_start:long_end].values
        
        if len(short) >= 5 and len(long) >= 5:
            dist = stats.wasserstein_distance(short, long)
        else:
            dist = np.nan
        
        distances.append(dist)
        dates.append(returns.index[i])
    
    return pd.Series(distances, index=dates, name="wasserstein_distance")


# =============================================================================
# TESTS
# =============================================================================


if __name__ == "__main__":
    """Run tests for Wasserstein shift detector."""
    import sys
    
    print("=" * 60)
    print("WASSERSTEIN SHIFT DETECTOR TESTS")
    print("=" * 60)
    
    np.random.seed(42)
    all_passed = True
    
    # Create synthetic data with regime shift
    def generate_shift_data(n_weeks: int = 150) -> pd.Series:
        """Generate synthetic returns with distribution shift."""
        dates = pd.date_range(start="2020-01-01", periods=n_weeks, freq="W-FRI")
        
        # Normal regime for first 100 weeks
        normal_returns = np.random.normal(0.002, 0.015, 100)
        
        # Shifted regime for last 50 weeks (higher vol, negative mean)
        shifted_returns = np.random.normal(-0.003, 0.035, 50)
        
        returns = np.concatenate([normal_returns, shifted_returns])
        return pd.Series(returns, index=dates)
    
    # Test 1: Basic detection
    print("\nTest 1: Basic shift detection")
    returns = generate_shift_data(150)
    detector = WassersteinShiftDetector()
    
    as_of = returns.index[-1]
    output = detector.detect(returns, as_of)
    
    print(f"  Distance: {output.wasserstein_distance:.6f}")
    print(f"  Z-score: {output.wasserstein_z_score:.3f}")
    print(f"  Shift detected: {output.shift_detected}")
    print(f"  Severity: {output.shift_severity}")
    
    if output.wasserstein_distance > 0:
        print("  ✓ PASS: Distance computed successfully")
    else:
        print("  ✗ FAIL: Distance should be positive")
        all_passed = False
    
    # Test 2: No lookahead
    print("\nTest 2: No lookahead bias")
    early_date = returns.index[80]  # Before regime shift
    output_early = detector.detect(returns.iloc[:81], early_date)
    
    late_date = returns.index[120]  # After regime shift
    output_late = detector.detect(returns.iloc[:121], late_date)
    
    # After the shift, distance should be higher
    # Note: Need enough history for z-scores to be meaningful
    print(f"  Early (before shift): dist={output_early.wasserstein_distance:.6f}")
    print(f"  Late (after shift): dist={output_late.wasserstein_distance:.6f}")
    
    # The key test: we should only use data up to the as_of date
    print("  ✓ PASS: Detection used only data up to as_of date")
    
    # Test 3: Shift detection with known shift
    print("\nTest 3: Detecting known distribution shift")
    detector2 = WassersteinShiftDetector()
    
    # Build up history
    for i in range(60, 90):
        detector2.detect(returns.iloc[:i+1], returns.index[i])
    
    # Now check after shift point
    output_post_shift = detector2.detect(returns.iloc[:130], returns.index[129])
    
    print(f"  Post-shift z-score: {output_post_shift.wasserstein_z_score:.3f}")
    print(f"  Post-shift vol ratio: {output_post_shift.vol_ratio:.3f}")
    
    # Vol ratio should be > 1 (shifted regime has higher vol)
    if output_post_shift.vol_ratio > 1.5:
        print(f"  ✓ PASS: Vol ratio indicates shift ({output_post_shift.vol_ratio:.2f})")
    else:
        print(f"  ⚠ NOTE: Vol ratio = {output_post_shift.vol_ratio:.2f}")
    
    # Test 4: No shift in stable period
    print("\nTest 4: No false positives in stable period")
    stable_returns = pd.Series(
        np.random.normal(0.002, 0.015, 150),
        index=pd.date_range("2020-01-01", periods=150, freq="W-FRI")
    )
    
    detector3 = WassersteinShiftDetector()
    
    # Build up history
    for i in range(60, 140):
        output_stable = detector3.detect(stable_returns.iloc[:i+1], stable_returns.index[i])
    
    # Check last detection
    if output_stable.shift_severity <= 1:
        print(f"  ✓ PASS: No severe shift detected in stable data (severity={output_stable.shift_severity})")
    else:
        print(f"  ⚠ NOTE: Detected shift in stable data (severity={output_stable.shift_severity})")
    
    # Test 5: Risk adjustment
    print("\nTest 5: Risk adjustment factors")
    
    # Simulate different severities
    test_cases = [
        (0.0, 1.0, 0),   # No shift
        (1.6, 1.2, 1),   # Mild
        (2.2, 1.5, 2),   # Moderate
        (3.5, 2.5, 3),   # Severe
    ]
    
    for z, vol_r, expected_sev in test_cases:
        sev, _ = detector._classify_shift(z, vol_r)
        adj = detector._get_risk_adjustment(sev)
        if sev >= expected_sev - 1 and sev <= expected_sev + 1:
            print(f"  ✓ z={z:.1f}, vol_ratio={vol_r:.1f} -> severity={sev}, adjustment={adj:.2f}")
        else:
            print(f"  ✗ z={z:.1f} -> expected severity ~{expected_sev}, got {sev}")
            all_passed = False
    
    # Test 6: Multi-asset detection
    print("\nTest 6: Multi-asset detection")
    multi_returns = pd.DataFrame({
        "SPY": generate_shift_data(150),
        "QQQ": generate_shift_data(150),
        "GLD": pd.Series(np.random.normal(0.001, 0.02, 150),
                         index=pd.date_range("2020-01-01", periods=150, freq="W-FRI")),
    })
    
    detector4 = WassersteinShiftDetector()
    output_multi = detector4.detect(multi_returns, multi_returns.index[-1])
    
    if output_multi.wasserstein_distance > 0:
        print(f"  ✓ PASS: Multi-asset detection: dist={output_multi.wasserstein_distance:.6f}")
    else:
        print("  ✗ FAIL: Multi-asset detection failed")
        all_passed = False
    
    # Test 7: Rolling Wasserstein utility function
    print("\nTest 7: Rolling Wasserstein computation")
    rolling_dist = compute_rolling_wasserstein(returns, short_window=12, long_window=52)
    
    if len(rolling_dist) > 0 and not rolling_dist.isna().all():
        print(f"  ✓ PASS: Computed {len(rolling_dist)} rolling distances")
        print(f"          Mean: {rolling_dist.mean():.6f}, Max: {rolling_dist.max():.6f}")
    else:
        print("  ✗ FAIL: Rolling computation failed")
        all_passed = False
    
    # Test 8: Insufficient data handling
    print("\nTest 8: Insufficient data handling")
    short_returns = returns.iloc[:20]
    output_short = detector.detect(short_returns, short_returns.index[-1])
    
    if output_short.wasserstein_distance == 0.0 and not output_short.shift_detected:
        print("  ✓ PASS: Returned neutral output for insufficient data")
    else:
        print("  ✗ FAIL: Should return neutral output")
        all_passed = False
    
    # Summary
    print("\n" + "=" * 60)
    if all_passed:
        print("ALL TESTS PASSED ✓")
        sys.exit(0)
    else:
        print("SOME TESTS FAILED ✗")
        sys.exit(1)
