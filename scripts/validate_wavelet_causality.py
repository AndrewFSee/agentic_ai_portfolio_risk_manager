"""
Wavelet Feature Causality Validation Script.

This script validates that the expanding-window wavelet implementation
has NO LOOKAHEAD BIAS. It runs three validation tests:

1. PERTURBATION TEST: Modify future data and verify past features unchanged
2. SEQUENTIAL CONSISTENCY: Compare incremental vs batch computation
3. BOUNDARY ANALYSIS: Check for edge effects that might leak information

Run with:
    python scripts/validate_wavelet_causality.py

If all tests pass, wavelet features can be safely enabled in config.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd


def check_pywavelets():
    """Check if PyWavelets is installed."""
    try:
        import pywt
        print(f"✓ PyWavelets version: {pywt.__version__}")
        return True
    except ImportError:
        print("✗ PyWavelets not installed. Install with: pip install pywavelets")
        return False


def generate_test_data(n: int = 200, seed: int = 42) -> pd.Series:
    """Generate synthetic return series for testing."""
    np.random.seed(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="W-FRI")
    
    # Create returns with some structure (mean-reverting + noise)
    returns = np.zeros(n)
    for i in range(1, n):
        returns[i] = -0.1 * returns[i-1] + np.random.randn() * 0.02
    
    return pd.Series(returns, index=dates, name="returns")


def test_perturbation(returns: pd.Series, min_window: int = 52) -> tuple[bool, str]:
    """
    PERTURBATION TEST: Verify that modifying future data doesn't change past features.
    
    This is the gold standard test for causality. If changing data after time t
    affects features at time t or earlier, there is lookahead bias.
    """
    from src.config import WaveletFeaturesConfig
    from src.data.advanced_features import WaveletFeatureExtractor
    
    print("\n" + "=" * 60)
    print("TEST 1: Perturbation Test")
    print("=" * 60)
    print("If features at time t only use data [0, t], then modifying")
    print("data after time t should NOT change features at t or earlier.")
    print()
    
    config = WaveletFeaturesConfig(
        enabled=True,
        wavelet="db6",
        mode="per",
        levels=3,
        threshold_method="universal",
        threshold_scale=0.5,
        min_window=min_window,
        outputs=["denoised_return", "residual", "detail_energy"],
    )
    
    extractor = WaveletFeatureExtractor(config)
    
    # Compute features on original data
    features_original = extractor.extract_features(returns, outputs=config.outputs)
    
    # Test multiple modification points
    modification_points = [
        min_window + 10,
        min_window + 30,
        len(returns) - 20,
    ]
    
    all_passed = True
    
    for mod_point in modification_points:
        if mod_point >= len(returns):
            continue
            
        print(f"  Modification point: t={mod_point}")
        
        # Create modified data with dramatically different future values
        modified_returns = returns.copy()
        modified_returns.iloc[mod_point:] = 0.5  # Extreme change
        
        # Recompute features
        features_modified = extractor.extract_features(modified_returns, outputs=config.outputs)
        
        # Check features before modification point
        for col in features_original.columns:
            orig_before = features_original[col].iloc[:mod_point].dropna()
            mod_before = features_modified[col].iloc[:mod_point].dropna()
            
            if len(orig_before) == 0:
                continue
            
            # Check for exact equality
            max_diff = np.abs(orig_before.values - mod_before.values).max()
            
            if max_diff > 1e-10:
                print(f"    ✗ FAIL: {col} changed at t < {mod_point}! Max diff: {max_diff:.2e}")
                all_passed = False
            else:
                print(f"    ✓ PASS: {col} unchanged at t < {mod_point}")
    
    if all_passed:
        return True, "Perturbation test passed - no lookahead detected"
    else:
        return False, "LOOKAHEAD DETECTED: Future data affects past features!"


def test_sequential_consistency(returns: pd.Series, min_window: int = 52) -> tuple[bool, str]:
    """
    SEQUENTIAL CONSISTENCY TEST: Compare incremental vs batch computation.
    
    If the implementation is truly causal, computing features for data [0, T]
    and taking features at time t should equal computing features for data [0, t].
    """
    from src.config import WaveletFeaturesConfig
    from src.data.advanced_features import WaveletFeatureExtractor
    
    print("\n" + "=" * 60)
    print("TEST 2: Sequential Consistency Test")
    print("=" * 60)
    print("Features from [0, t] should match features from [0, T] at times <= t.")
    print()
    
    config = WaveletFeaturesConfig(
        enabled=True,
        wavelet="db6",
        mode="per",
        levels=3,
        threshold_method="universal",
        threshold_scale=0.5,
        min_window=min_window,
        outputs=["denoised_return", "residual", "detail_energy"],
    )
    
    extractor = WaveletFeatureExtractor(config)
    
    # Compute on full data
    features_full = extractor.extract_features(returns, outputs=config.outputs)
    
    # Test at various truncation points
    test_points = [min_window + 5, min_window + 20, len(returns) - 30]
    
    all_passed = True
    
    for trunc_point in test_points:
        if trunc_point >= len(returns) or trunc_point <= min_window:
            continue
            
        print(f"  Truncation point: t={trunc_point}")
        
        # Compute on truncated data
        returns_partial = returns.iloc[:trunc_point + 1]
        features_partial = extractor.extract_features(returns_partial, outputs=config.outputs)
        
        # Compare at time trunc_point (last point of partial)
        for col in features_full.columns:
            full_val = features_full[col].iloc[trunc_point]
            partial_val = features_partial[col].iloc[-1]
            
            if pd.isna(full_val) or pd.isna(partial_val):
                continue
            
            diff = abs(full_val - partial_val)
            
            if diff > 1e-10:
                print(f"    ✗ FAIL: {col} at t={trunc_point} differs! Diff: {diff:.2e}")
                all_passed = False
            else:
                print(f"    ✓ PASS: {col} consistent at t={trunc_point}")
    
    if all_passed:
        return True, "Sequential consistency test passed"
    else:
        return False, "Inconsistency detected between incremental and batch computation"


def test_boundary_effects(returns: pd.Series, min_window: int = 52) -> tuple[bool, str]:
    """
    BOUNDARY EFFECTS TEST: Check for anomalies near the start of valid window.
    
    The expanding window starts producing features at min_window. Check that
    these early features are reasonable and don't have extreme values that
    might indicate improper initialization.
    """
    from src.config import WaveletFeaturesConfig
    from src.data.advanced_features import WaveletFeatureExtractor
    
    print("\n" + "=" * 60)
    print("TEST 3: Boundary Effects Analysis")
    print("=" * 60)
    print("Check that features near the boundary are reasonable.")
    print()
    
    config = WaveletFeaturesConfig(
        enabled=True,
        wavelet="db6",
        mode="per",
        levels=3,
        threshold_method="universal",
        threshold_scale=0.5,
        min_window=min_window,
        outputs=["denoised_return", "residual", "detail_energy"],
    )
    
    extractor = WaveletFeatureExtractor(config)
    features = extractor.extract_features(returns, outputs=config.outputs)
    
    all_passed = True
    
    # Check that NaN structure is correct
    print(f"  Checking NaN structure (should be NaN before min_window={min_window})...")
    
    for col in features.columns:
        nan_before = features[col].iloc[:min_window].isna().all()
        non_nan_after = features[col].iloc[min_window:].notna().mean()
        
        if not nan_before:
            print(f"    ⚠ WARNING: {col} has non-NaN values before min_window")
            # This isn't necessarily a failure, just unexpected
        
        if non_nan_after < 0.9:
            print(f"    ⚠ WARNING: {col} has many NaN values after min_window ({non_nan_after:.1%} valid)")
        else:
            print(f"    ✓ PASS: {col} has correct NaN structure")
    
    # Check for extreme values at boundary
    print(f"\n  Checking for extreme values at boundary...")
    
    for col in features.columns:
        valid_features = features[col].dropna()
        if len(valid_features) < 10:
            continue
        
        # Compare boundary values to bulk statistics
        boundary_vals = valid_features.iloc[:5]
        bulk_vals = valid_features.iloc[10:]
        
        bulk_mean = bulk_vals.mean()
        bulk_std = bulk_vals.std()
        
        if bulk_std > 0:
            boundary_zscores = (boundary_vals - bulk_mean) / bulk_std
            max_zscore = boundary_zscores.abs().max()
            
            if max_zscore > 5:
                print(f"    ⚠ WARNING: {col} has extreme boundary values (max z-score: {max_zscore:.1f})")
            else:
                print(f"    ✓ PASS: {col} boundary values are reasonable (max z-score: {max_zscore:.1f})")
    
    return True, "Boundary analysis complete (check warnings above)"


def run_all_validations():
    """Run all validation tests."""
    print("=" * 60)
    print("WAVELET FEATURE CAUSALITY VALIDATION")
    print("=" * 60)
    
    if not check_pywavelets():
        return False
    
    # Generate test data
    print("\nGenerating test data...")
    returns = generate_test_data(n=200, seed=42)
    print(f"  Created {len(returns)} weekly returns from {returns.index[0]} to {returns.index[-1]}")
    
    min_window = 52
    
    # Run tests
    results = []
    
    try:
        passed, msg = test_perturbation(returns, min_window)
        results.append(("Perturbation Test", passed, msg))
    except Exception as e:
        results.append(("Perturbation Test", False, f"Error: {e}"))
    
    try:
        passed, msg = test_sequential_consistency(returns, min_window)
        results.append(("Sequential Consistency", passed, msg))
    except Exception as e:
        results.append(("Sequential Consistency", False, f"Error: {e}"))
    
    try:
        passed, msg = test_boundary_effects(returns, min_window)
        results.append(("Boundary Effects", passed, msg))
    except Exception as e:
        results.append(("Boundary Effects", False, f"Error: {e}"))
    
    # Summary
    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)
    
    all_passed = True
    for test_name, passed, msg in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {status}: {test_name}")
        print(f"         {msg}")
        if not passed:
            all_passed = False
    
    print()
    if all_passed:
        print("🎉 ALL VALIDATION TESTS PASSED!")
        print()
        print("You can now safely enable wavelet features in config/default.yaml:")
        print()
        print("  wavelet_features:")
        print("    enabled: true")
        print()
    else:
        print("❌ VALIDATION FAILED - DO NOT ENABLE WAVELET FEATURES")
        print("   Review the failures above and fix the implementation.")
    
    return all_passed


if __name__ == "__main__":
    success = run_all_validations()
    sys.exit(0 if success else 1)
