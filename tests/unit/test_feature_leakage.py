"""
Unit tests for data leakage prevention and feature engineering.

These tests verify that:
1. Features at time t use ONLY data from t and earlier
2. Targets are properly shifted (forward returns)
3. No lookahead bias in the feature computation pipeline
"""

import numpy as np
import pandas as pd
import pytest
from datetime import datetime, timedelta

from src.config import UniverseConfig, FeatureConfig
from src.data.features_v2 import FeatureEngineV2, WARMUP_PERIODS, FEATURE_SPECS


# ==============================================================================
# TEST FIXTURES
# ==============================================================================


@pytest.fixture
def sample_returns() -> pd.DataFrame:
    """Create sample weekly returns data."""
    np.random.seed(42)
    
    dates = pd.date_range("2020-01-03", periods=100, freq="W-FRI")
    tickers = ["SPY", "QQQ", "GLD", "TLT", "IEF"]
    
    # Generate correlated returns
    returns = pd.DataFrame(
        np.random.randn(100, 5) * 0.02,
        index=dates,
        columns=tickers,
    )
    
    return returns


@pytest.fixture
def universe_config() -> UniverseConfig:
    """Create universe configuration."""
    return UniverseConfig(
        tickers=["SPY", "QQQ", "GLD", "TLT", "IEF"],
        reference_asset="SPY",
    )


@pytest.fixture
def feature_config() -> FeatureConfig:
    """Create feature configuration."""
    return FeatureConfig()


@pytest.fixture
def feature_engine(universe_config, feature_config, tmp_path) -> FeatureEngineV2:
    """Create feature engine instance."""
    return FeatureEngineV2(
        universe_config=universe_config,
        feature_config=feature_config,
        processed_dir=tmp_path,
    )


# ==============================================================================
# LEAKAGE DETECTION TESTS
# ==============================================================================


class TestFeatureLeakage:
    """Tests that features do not leak future information."""
    
    def test_lagged_returns_use_past_data_only(
        self,
        sample_returns: pd.DataFrame,
        feature_engine: FeatureEngineV2,
    ):
        """
        Lagged return features must use only past data.
        
        For ret_lag_1w at time t, the value should be the return at t-1.
        """
        features = feature_engine.compute_features(sample_returns)
        
        # Get SPY features
        spy_features = features["SPY"]
        
        # Check ret_lag_1w: should equal the return from 1 week ago
        for i, date in enumerate(spy_features.index):
            # Feature value at date
            feat_val = spy_features.loc[date, "ret_lag_1w"]
            
            # Expected: return from 1 week before
            # The feature index starts after WARMUP_PERIODS, so we need to
            # find the corresponding return in the original data
            ret_idx = sample_returns.index.get_loc(date)
            expected_val = sample_returns["SPY"].iloc[ret_idx - 1]
            
            np.testing.assert_almost_equal(
                feat_val, expected_val, decimal=10,
                err_msg=f"ret_lag_1w at {date} uses incorrect data"
            )
    
    def test_rolling_vol_uses_past_data_only(
        self,
        sample_returns: pd.DataFrame,
        feature_engine: FeatureEngineV2,
    ):
        """
        Rolling volatility must use only current and past returns.
        
        vol_12w at time t should use returns from t-11 to t (inclusive).
        """
        features = feature_engine.compute_features(sample_returns)
        spy_features = features["SPY"]
        
        # Check vol_12w
        for date in spy_features.index[5:10]:  # Check a few dates
            feat_val = spy_features.loc[date, "vol_12w"]
            
            # Compute expected: std of 12 returns ending at date
            ret_idx = sample_returns.index.get_loc(date)
            window_returns = sample_returns["SPY"].iloc[ret_idx-11:ret_idx+1]
            expected_val = window_returns.std()
            
            np.testing.assert_almost_equal(
                feat_val, expected_val, decimal=10,
                err_msg=f"vol_12w at {date} uses incorrect window"
            )
    
    def test_no_future_returns_in_features(
        self,
        sample_returns: pd.DataFrame,
        feature_engine: FeatureEngineV2,
    ):
        """
        No feature should depend on returns after time t.
        
        We verify this by modifying future returns and checking
        that features at time t don't change.
        """
        # Compute features with original data
        features_original = feature_engine.compute_features(sample_returns)
        
        # Modify returns after a specific date
        cutoff_date = sample_returns.index[60]
        returns_modified = sample_returns.copy()
        returns_modified.loc[cutoff_date:] = 999.0  # Absurd values
        
        # Compute features with modified data up to cutoff
        features_cutoff = feature_engine.compute_features(
            returns_modified,
            as_of=cutoff_date - timedelta(days=1),
        )
        
        # Features before cutoff should be identical
        common_dates = features_cutoff.index.intersection(features_original.index)
        
        # Only compare dates that are before the cutoff
        valid_dates = [d for d in common_dates if d < cutoff_date]
        
        if len(valid_dates) > 0:
            for date in valid_dates[:5]:  # Check first 5
                for ticker in ["SPY", "QQQ"]:
                    for feat_name in ["ret_lag_1w", "vol_12w"]:
                        orig_val = features_original.loc[date, (ticker, feat_name)]
                        mod_val = features_cutoff.loc[date, (ticker, feat_name)]
                        
                        np.testing.assert_almost_equal(
                            orig_val, mod_val, decimal=10,
                            err_msg=f"Feature {ticker}/{feat_name} at {date} leaked future data"
                        )
    
    def test_target_is_forward_return(
        self,
        sample_returns: pd.DataFrame,
        feature_engine: FeatureEngineV2,
    ):
        """
        Target at time t should be the return from t to t+1.
        """
        target = feature_engine.compute_target(sample_returns, horizon=1)
        
        for i in range(len(sample_returns) - 1):
            date = sample_returns.index[i]
            next_date = sample_returns.index[i + 1]
            
            expected_target = sample_returns["SPY"].loc[next_date]
            actual_target = target["SPY"].loc[date]
            
            np.testing.assert_almost_equal(
                actual_target, expected_target, decimal=10,
                err_msg=f"Target at {date} is not the return for {next_date}"
            )
    
    def test_last_rows_of_target_are_nan(
        self,
        sample_returns: pd.DataFrame,
        feature_engine: FeatureEngineV2,
    ):
        """
        The last `horizon` rows of target should be NaN (no future data).
        """
        target = feature_engine.compute_target(sample_returns, horizon=1)
        
        # Last row should be NaN
        last_date = sample_returns.index[-1]
        assert target.loc[last_date].isna().all(), \
            "Last row of target should be NaN (no future data)"
    
    def test_features_and_target_align_correctly(
        self,
        sample_returns: pd.DataFrame,
        feature_engine: FeatureEngineV2,
    ):
        """
        Features[t] should predict target[t], which is return from t to t+1.
        
        This ensures we can train a model with (features[t], target[t]) pairs
        where features use data ≤t and target is the forward return.
        """
        features = feature_engine.compute_features(sample_returns)
        target = feature_engine.compute_target(sample_returns, horizon=1)
        
        # Align features and target
        common_idx = features.index.intersection(target.dropna().index)
        
        # For each date in common_idx:
        # - features[date] uses data up to and including `date`
        # - target[date] is the return from `date` to next week
        
        for date in common_idx[:5]:
            # Feature is based on past data
            feat_ret_lag = features.loc[date, ("SPY", "ret_lag_1w")]
            ret_idx = sample_returns.index.get_loc(date)
            assert ret_idx >= 1, "Feature date too early"
            
            # Target is future return
            tgt_val = target.loc[date, "SPY"]
            next_ret = sample_returns["SPY"].iloc[ret_idx + 1]
            
            np.testing.assert_almost_equal(tgt_val, next_ret, decimal=10)


class TestFeatureCompleteness:
    """Tests that feature set is complete and correct."""
    
    def test_all_expected_features_present(
        self,
        sample_returns: pd.DataFrame,
        feature_engine: FeatureEngineV2,
    ):
        """All features from FEATURE_SPECS should be present."""
        features = feature_engine.compute_features(sample_returns)
        
        expected_features = [spec[0] for spec in FEATURE_SPECS]
        
        for ticker in ["SPY", "QQQ"]:
            actual_features = list(features[ticker].columns)
            
            for expected in expected_features:
                assert expected in actual_features, \
                    f"Missing feature {expected} for {ticker}"
    
    def test_no_nan_after_warmup(
        self,
        sample_returns: pd.DataFrame,
        feature_engine: FeatureEngineV2,
    ):
        """No NaN values should exist after warmup period."""
        features = feature_engine.compute_features(sample_returns)
        
        nan_count = features.isna().sum().sum()
        assert nan_count == 0, f"Found {nan_count} NaN values after warmup"
    
    def test_warmup_period_enforced(
        self,
        sample_returns: pd.DataFrame,
        feature_engine: FeatureEngineV2,
    ):
        """Features should start after WARMUP_PERIODS."""
        features = feature_engine.compute_features(sample_returns)
        
        expected_start_idx = WARMUP_PERIODS
        actual_start = features.index[0]
        expected_start = sample_returns.index[expected_start_idx]
        
        assert actual_start == expected_start, \
            f"Features start at {actual_start}, expected {expected_start}"
    
    def test_spy_correlation_with_self_is_zero(
        self,
        sample_returns: pd.DataFrame,
        feature_engine: FeatureEngineV2,
    ):
        """SPY's correlation with itself should be 0 (placeholder)."""
        features = feature_engine.compute_features(sample_returns)
        
        spy_corr = features["SPY"]["corr_spy_12w"]
        assert (spy_corr == 0).all(), \
            "SPY correlation with itself should be 0"
    
    def test_other_assets_have_spy_correlation(
        self,
        sample_returns: pd.DataFrame,
        feature_engine: FeatureEngineV2,
    ):
        """Non-SPY assets should have meaningful SPY correlation."""
        features = feature_engine.compute_features(sample_returns)
        
        for ticker in ["QQQ", "GLD", "TLT"]:
            corr = features[ticker]["corr_spy_12w"]
            
            # Should be between -1 and 1
            assert (corr >= -1).all() and (corr <= 1).all(), \
                f"{ticker} SPY correlation out of range"
            
            # Should have some variance (not all zeros)
            assert corr.std() > 0, \
                f"{ticker} SPY correlation has no variance"


class TestFeatureValues:
    """Tests that feature values are reasonable."""
    
    def test_volatility_is_positive(
        self,
        sample_returns: pd.DataFrame,
        feature_engine: FeatureEngineV2,
    ):
        """Volatility features should be positive."""
        features = feature_engine.compute_features(sample_returns)
        
        for ticker in ["SPY", "QQQ"]:
            vol_12w = features[ticker]["vol_12w"]
            vol_26w = features[ticker]["vol_26w"]
            
            assert (vol_12w > 0).all(), f"{ticker} vol_12w has non-positive values"
            assert (vol_26w > 0).all(), f"{ticker} vol_26w has non-positive values"
    
    def test_trend_diff_is_bounded(
        self,
        sample_returns: pd.DataFrame,
        feature_engine: FeatureEngineV2,
    ):
        """Trend difference should be reasonable (not extremely large)."""
        features = feature_engine.compute_features(sample_returns)
        
        for ticker in ["SPY", "QQQ"]:
            trend = features[ticker]["trend_12_26"]
            
            # Should be within reasonable bounds for 12-26 week momentum diff
            assert trend.abs().max() < 1.0, \
                f"{ticker} trend_12_26 has extreme values"


# ==============================================================================
# RUN TESTS
# ==============================================================================


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
