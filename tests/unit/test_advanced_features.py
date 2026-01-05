"""
No-lookahead tests for advanced features.

These tests verify that Kalman and Wavelet features do not leak future
information into past feature values. The test methodology:

1. Compute features on full data [0, T]
2. Modify data after some point t' < T
3. Recompute features
4. Verify features at times <= t' are unchanged

This catches any implementation bugs where future data influences past features.
"""

import numpy as np
import pandas as pd
import pytest

from src.config import (
    FeatureConfig,
    FeatureSetType,
    KalmanConfig,
    KalmanFeaturesConfig,
    WaveletFeaturesConfig,
    AdditionalFeaturesConfig,
)


class TestKalmanFeaturesNoLookahead:
    """Tests that Kalman-derived features have no lookahead bias."""
    
    @pytest.fixture
    def sample_prices(self) -> pd.Series:
        """Generate sample price series."""
        np.random.seed(42)
        n = 100
        dates = pd.date_range("2020-01-01", periods=n, freq="W-FRI")
        # Random walk prices
        returns = np.random.randn(n) * 0.02
        log_prices = np.cumsum(returns)
        prices = pd.Series(100 * np.exp(log_prices), index=dates)
        return prices
    
    @pytest.fixture
    def kalman_config(self) -> KalmanConfig:
        """Default Kalman configuration."""
        return KalmanConfig(
            level_noise=0.001,
            velocity_noise=0.0005,
            acceleration_noise=0.0001,
            obs_noise=0.02,
            dt=1.0,
        )
    
    @pytest.fixture
    def kalman_feature_config(self) -> KalmanFeaturesConfig:
        """Default Kalman feature configuration."""
        return KalmanFeaturesConfig(
            enabled=True,
            outputs=["level", "velocity", "acceleration", "smoothed_return", "innovation"],
        )
    
    def test_kalman_features_unchanged_when_future_modified(
        self,
        sample_prices: pd.Series,
        kalman_config: KalmanConfig,
        kalman_feature_config: KalmanFeaturesConfig,
    ) -> None:
        """
        Test that changing future prices does not affect past Kalman features.
        
        This is the core no-lookahead test:
        1. Compute features on full data
        2. Modify prices after midpoint
        3. Recompute features
        4. Assert features at times <= midpoint are identical
        """
        from src.data.advanced_features import KalmanFeatureExtractor
        
        extractor = KalmanFeatureExtractor(kalman_config)
        
        # Compute features on original data
        log_prices = np.log(sample_prices)
        features_original = extractor.extract_features(
            log_prices,
            outputs=kalman_feature_config.outputs,
        )
        
        # Modify prices after midpoint
        midpoint = len(sample_prices) // 2
        modified_prices = sample_prices.copy()
        modified_prices.iloc[midpoint:] = modified_prices.iloc[midpoint:] * 1.5  # Dramatic change
        
        # Recompute features
        log_prices_modified = np.log(modified_prices)
        features_modified = extractor.extract_features(
            log_prices_modified,
            outputs=kalman_feature_config.outputs,
        )
        
        # Features before midpoint should be IDENTICAL
        for col in features_original.columns:
            original_before = features_original[col].iloc[:midpoint].values
            modified_before = features_modified[col].iloc[:midpoint].values
            
            np.testing.assert_array_almost_equal(
                original_before,
                modified_before,
                decimal=10,
                err_msg=f"Feature {col} at times < midpoint changed when future modified!"
            )
    
    def test_kalman_features_sequential_consistency(
        self,
        sample_prices: pd.Series,
        kalman_config: KalmanConfig,
        kalman_feature_config: KalmanFeaturesConfig,
    ) -> None:
        """
        Test that computing features incrementally matches full computation.
        
        Features from [0, t] should match features from [0, T] at times <= t.
        """
        from src.data.advanced_features import KalmanFeatureExtractor
        
        extractor = KalmanFeatureExtractor(kalman_config)
        
        # Compute on full data
        log_prices = np.log(sample_prices)
        features_full = extractor.extract_features(
            log_prices,
            outputs=kalman_feature_config.outputs,
        )
        
        # Compute on partial data (first 50 points)
        partial_len = 50
        log_prices_partial = log_prices.iloc[:partial_len]
        features_partial = extractor.extract_features(
            log_prices_partial,
            outputs=kalman_feature_config.outputs,
        )
        
        # Features should match for times in partial data
        for col in features_partial.columns:
            full_values = features_full[col].iloc[:partial_len].values
            partial_values = features_partial[col].values
            
            np.testing.assert_array_almost_equal(
                full_values,
                partial_values,
                decimal=10,
                err_msg=f"Feature {col}: partial vs full computation mismatch!"
            )
    
    def test_kalman_features_output_shape(
        self,
        sample_prices: pd.Series,
        kalman_config: KalmanConfig,
        kalman_feature_config: KalmanFeaturesConfig,
    ) -> None:
        """Test that Kalman features have correct shape and no NaN."""
        from src.data.advanced_features import KalmanFeatureExtractor
        
        extractor = KalmanFeatureExtractor(kalman_config)
        
        log_prices = np.log(sample_prices)
        features = extractor.extract_features(
            log_prices,
            outputs=kalman_feature_config.outputs,
        )
        
        # Shape should match input
        assert len(features) == len(sample_prices)
        
        # Should have expected columns
        expected_cols = {"kf_level", "kf_velocity", "kf_acceleration", 
                        "kf_smoothed_return", "kf_innovation"}
        assert expected_cols.issubset(set(features.columns))
        
        # No NaN after first observation
        assert features.iloc[1:].isna().sum().sum() == 0, "Unexpected NaN in Kalman features"


class TestWaveletFeaturesNoLookahead:
    """Tests that wavelet features have no lookahead bias."""
    
    @pytest.fixture
    def sample_returns(self) -> pd.Series:
        """Generate sample return series."""
        np.random.seed(42)
        n = 100
        dates = pd.date_range("2020-01-01", periods=n, freq="W-FRI")
        returns = pd.Series(np.random.randn(n) * 0.02, index=dates)
        return returns
    
    @pytest.fixture
    def wavelet_config(self) -> WaveletFeaturesConfig:
        """Default wavelet configuration with smaller window for testing."""
        return WaveletFeaturesConfig(
            enabled=True,
            wavelet="db6",
            mode="per",
            levels=3,
            threshold_method="universal",
            threshold_scale=0.5,
            min_window=30,  # Smaller for testing
            outputs=["denoised_return", "residual", "detail_energy"],
        )
    
    @pytest.mark.skipif(
        not pytest.importorskip("pywt", reason="PyWavelets not installed"),
        reason="PyWavelets required"
    )
    def test_wavelet_features_unchanged_when_future_modified(
        self,
        sample_returns: pd.Series,
        wavelet_config: WaveletFeaturesConfig,
    ) -> None:
        """
        Test that changing future returns does not affect past wavelet features.
        
        Uses expanding window approach, so features at t should only use [0, t].
        """
        try:
            from src.data.advanced_features import WaveletFeatureExtractor
        except ImportError:
            pytest.skip("PyWavelets not available")
        
        extractor = WaveletFeatureExtractor(wavelet_config)
        
        # Compute features on original data
        features_original = extractor.extract_features(
            sample_returns,
            outputs=wavelet_config.outputs,
        )
        
        # Modify returns after time where features are valid
        # (after min_window + some buffer)
        modification_point = wavelet_config.min_window + 10
        modified_returns = sample_returns.copy()
        modified_returns.iloc[modification_point:] = 0.5  # Dramatic change
        
        # Recompute features
        features_modified = extractor.extract_features(
            modified_returns,
            outputs=wavelet_config.outputs,
        )
        
        # Features before modification point should be IDENTICAL
        for col in features_original.columns:
            if features_original[col].isna().all():
                continue  # Skip if all NaN
            
            original_before = features_original[col].iloc[:modification_point].dropna()
            modified_before = features_modified[col].iloc[:modification_point].dropna()
            
            if len(original_before) == 0 or len(modified_before) == 0:
                continue
            
            np.testing.assert_array_almost_equal(
                original_before.values,
                modified_before.values,
                decimal=8,
                err_msg=f"Wavelet feature {col} changed when future modified!"
            )


class TestFeatureAlignment:
    """Tests for feature-target alignment."""
    
    @pytest.fixture
    def sample_data(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Generate sample price and return data."""
        np.random.seed(42)
        n = 100
        dates = pd.date_range("2020-01-01", periods=n, freq="W-FRI")
        
        tickers = ["SPY", "QQQ", "GLD"]
        
        # Generate correlated returns
        returns_data = {}
        for ticker in tickers:
            returns_data[ticker] = np.random.randn(n) * 0.02
        
        returns = pd.DataFrame(returns_data, index=dates)
        prices = 100 * np.exp(returns.cumsum())
        
        return prices, returns
    
    def test_feature_index_aligns_with_returns(
        self,
        sample_data: tuple[pd.DataFrame, pd.DataFrame],
    ) -> None:
        """Test that feature index aligns correctly with returns."""
        from src.config import UniverseConfig
        from src.data.features_v2 import FeatureEngineV2
        import tempfile
        from pathlib import Path
        
        prices, returns = sample_data
        
        with tempfile.TemporaryDirectory() as tmpdir:
            feature_config = FeatureConfig(set=FeatureSetType.BASELINE)
            universe_config = UniverseConfig(tickers=["SPY", "QQQ", "GLD"])
            
            engine = FeatureEngineV2(
                universe_config=universe_config,
                feature_config=feature_config,
                processed_dir=Path(tmpdir),
            )
            
            features = engine.compute_features(returns, prices)
            target = engine.compute_target(returns)
            
            # Features and target should have overlapping index
            common_idx = features.index.intersection(target.dropna().index)
            
            assert len(common_idx) > 0, "No overlapping dates between features and target"
            
            # Features should be strictly before target values
            # i.e., features[t] predicts target[t] which is return from t to t+1
            for date in common_idx:
                # This date should exist in both
                assert date in features.index
                assert date in target.index
    
    def test_warmup_period_respected(
        self,
        sample_data: tuple[pd.DataFrame, pd.DataFrame],
    ) -> None:
        """Test that warmup period is correctly applied."""
        from src.config import UniverseConfig
        from src.data.features_v2 import FeatureEngineV2, WARMUP_PERIODS
        import tempfile
        from pathlib import Path
        
        prices, returns = sample_data
        
        with tempfile.TemporaryDirectory() as tmpdir:
            feature_config = FeatureConfig(set=FeatureSetType.BASELINE)
            universe_config = UniverseConfig(tickers=["SPY", "QQQ", "GLD"])
            
            engine = FeatureEngineV2(
                universe_config=universe_config,
                feature_config=feature_config,
                processed_dir=Path(tmpdir),
            )
            
            features = engine.compute_features(returns, prices)
            
            # First feature date should be WARMUP_PERIODS into returns
            first_feature_date = features.index[0]
            expected_first_date = returns.index[WARMUP_PERIODS]
            
            assert first_feature_date == expected_first_date, \
                f"Expected first feature at {expected_first_date}, got {first_feature_date}"


class TestFeatureCompleteness:
    """Tests that expected features are present when enabled."""
    
    def test_baseline_features_present(self) -> None:
        """Test that baseline features are generated."""
        from src.config import UniverseConfig
        from src.data.features_v2 import FeatureEngineV2, FEATURE_SPECS
        import tempfile
        from pathlib import Path
        
        np.random.seed(42)
        n = 100
        dates = pd.date_range("2020-01-01", periods=n, freq="W-FRI")
        returns = pd.DataFrame({
            "SPY": np.random.randn(n) * 0.02,
            "QQQ": np.random.randn(n) * 0.03,
        }, index=dates)
        prices = 100 * np.exp(returns.cumsum())
        
        with tempfile.TemporaryDirectory() as tmpdir:
            feature_config = FeatureConfig(set=FeatureSetType.BASELINE)
            universe_config = UniverseConfig(tickers=["SPY", "QQQ"])
            
            engine = FeatureEngineV2(
                universe_config=universe_config,
                feature_config=feature_config,
                processed_dir=Path(tmpdir),
            )
            
            features = engine.compute_features(returns, prices)
            
            # Check expected baseline features exist for each ticker
            for ticker in ["SPY", "QQQ"]:
                ticker_features = features[ticker]
                expected_names = [spec[0] for spec in FEATURE_SPECS]
                
                for name in expected_names:
                    assert name in ticker_features.columns, \
                        f"Missing baseline feature {name} for {ticker}"
    
    def test_kalman_features_present_when_enabled(self) -> None:
        """Test that Kalman features are generated when enabled."""
        from src.config import UniverseConfig, KalmanConfig
        from src.data.features_v2 import FeatureEngineV2
        import tempfile
        from pathlib import Path
        
        np.random.seed(42)
        n = 100
        dates = pd.date_range("2020-01-01", periods=n, freq="W-FRI")
        returns = pd.DataFrame({
            "SPY": np.random.randn(n) * 0.02,
            "QQQ": np.random.randn(n) * 0.03,
        }, index=dates)
        prices = 100 * np.exp(returns.cumsum())
        
        with tempfile.TemporaryDirectory() as tmpdir:
            feature_config = FeatureConfig(
                set=FeatureSetType.KALMAN_PLUS,
                kalman_features=KalmanFeaturesConfig(
                    enabled=True,
                    outputs=["level", "velocity", "acceleration"],
                ),
            )
            universe_config = UniverseConfig(tickers=["SPY", "QQQ"])
            kalman_config = KalmanConfig()
            
            engine = FeatureEngineV2(
                universe_config=universe_config,
                feature_config=feature_config,
                processed_dir=Path(tmpdir),
                kalman_config=kalman_config,
            )
            
            features = engine.compute_features(returns, prices)
            
            # Check Kalman features exist for each ticker
            for ticker in ["SPY", "QQQ"]:
                ticker_features = features[ticker]
                
                expected_kalman = ["kf_level", "kf_velocity", "kf_acceleration"]
                for name in expected_kalman:
                    assert name in ticker_features.columns, \
                        f"Missing Kalman feature {name} for {ticker}"


class TestKalmanLaggedAndZscoredFeatures:
    """Tests for the new lagged and z-scored Kalman features."""
    
    @pytest.fixture
    def sample_prices(self) -> pd.Series:
        """Generate sample price series."""
        np.random.seed(42)
        n = 100
        dates = pd.date_range("2020-01-01", periods=n, freq="W-FRI")
        returns = np.random.randn(n) * 0.02
        log_prices = np.cumsum(returns)
        prices = pd.Series(100 * np.exp(log_prices), index=dates)
        return prices
    
    @pytest.fixture
    def kalman_config(self) -> KalmanConfig:
        """Default Kalman configuration."""
        return KalmanConfig(
            level_noise=0.001,
            velocity_noise=0.0005,
            acceleration_noise=0.0001,
            obs_noise=0.02,
            dt=1.0,
        )
    
    def test_lagged_features_are_generated(
        self,
        sample_prices: pd.Series,
        kalman_config: KalmanConfig,
    ) -> None:
        """Test that lagged Kalman features are generated."""
        from src.data.advanced_features import KalmanFeatureExtractor
        
        extractor = KalmanFeatureExtractor(kalman_config)
        log_prices = np.log(sample_prices)
        
        features = extractor.extract_features(
            log_prices,
            outputs=["velocity", "acceleration", "innovation"],
        )
        
        # Check lagged features exist
        expected_lagged = [
            "kf_velocity_lag1", "kf_velocity_lag4",
            "kf_velocity_norm_lag1", "kf_velocity_norm_lag4",
            "kf_acceleration_lag1", "kf_acceleration_lag4",
            "kf_innovation_lag1", "kf_innovation_lag4",
        ]
        
        for name in expected_lagged:
            assert name in features.columns, f"Missing lagged feature: {name}"
    
    def test_zscore_features_are_generated(
        self,
        sample_prices: pd.Series,
        kalman_config: KalmanConfig,
    ) -> None:
        """Test that z-scored Kalman features are generated."""
        from src.data.advanced_features import KalmanFeatureExtractor
        
        extractor = KalmanFeatureExtractor(kalman_config)
        log_prices = np.log(sample_prices)
        
        features = extractor.extract_features(
            log_prices,
            outputs=["velocity", "acceleration", "innovation"],
        )
        
        # Check z-scored features exist
        expected_zscore = [
            "kf_velocity_zscore",
            "kf_acceleration_zscore",
            "kf_innovation_zscore",
        ]
        
        for name in expected_zscore:
            assert name in features.columns, f"Missing z-score feature: {name}"
    
    def test_lagged_feature_values_match_shifted_original(
        self,
        sample_prices: pd.Series,
        kalman_config: KalmanConfig,
    ) -> None:
        """Test that lagged features are correctly shifted versions of originals."""
        from src.data.advanced_features import KalmanFeatureExtractor
        
        extractor = KalmanFeatureExtractor(kalman_config)
        log_prices = np.log(sample_prices)
        
        features = extractor.extract_features(
            log_prices,
            outputs=["velocity"],
        )
        
        velocity = features["kf_velocity"]
        velocity_lag1 = features["kf_velocity_lag1"]
        velocity_lag4 = features["kf_velocity_lag4"]
        
        # Lag 1: value at index i should equal original at index i-1
        for i in range(1, len(velocity)):
            # NaN-filled early values should be 0
            expected = velocity.iloc[i - 1] if i >= 1 else 0.0
            actual = velocity_lag1.iloc[i]
            if not (np.isnan(expected) or expected == 0):
                np.testing.assert_almost_equal(actual, expected, decimal=8)
        
        # Lag 4: value at index i should equal original at index i-4
        for i in range(4, len(velocity)):
            expected = velocity.iloc[i - 4]
            actual = velocity_lag4.iloc[i]
            if not (np.isnan(expected) or expected == 0):
                np.testing.assert_almost_equal(actual, expected, decimal=8)
    
    def test_zscore_features_have_reasonable_range(
        self,
        sample_prices: pd.Series,
        kalman_config: KalmanConfig,
    ) -> None:
        """Test that z-scored features have reasonable statistical properties."""
        from src.data.advanced_features import KalmanFeatureExtractor
        
        extractor = KalmanFeatureExtractor(kalman_config)
        log_prices = np.log(sample_prices)
        
        features = extractor.extract_features(
            log_prices,
            outputs=["velocity"],
        )
        
        zscore = features["kf_velocity_zscore"]
        valid_zscore = zscore[~np.isnan(zscore) & (zscore != 0)]
        
        # Z-scores should typically be within [-3, 3] for most values
        assert len(valid_zscore) > 0, "No valid z-score values"
        assert np.abs(valid_zscore).mean() < 2.0, "Z-score mean absolute value too high"
    
    def test_lagged_features_no_lookahead(
        self,
        sample_prices: pd.Series,
        kalman_config: KalmanConfig,
    ) -> None:
        """Test that lagged features don't use future information."""
        from src.data.advanced_features import KalmanFeatureExtractor
        
        extractor = KalmanFeatureExtractor(kalman_config)
        log_prices = np.log(sample_prices)
        
        # Compute features on original
        features_original = extractor.extract_features(
            log_prices,
            outputs=["velocity"],
        )
        
        # Modify future data
        midpoint = len(log_prices) // 2
        modified_log_prices = log_prices.copy()
        modified_log_prices.iloc[midpoint:] = modified_log_prices.iloc[midpoint:] + 0.5
        
        # Recompute features
        features_modified = extractor.extract_features(
            modified_log_prices,
            outputs=["velocity"],
        )
        
        # Check lagged features before midpoint are unchanged
        for col in ["kf_velocity_lag1", "kf_velocity_lag4"]:
            original_before = features_original[col].iloc[:midpoint].values
            modified_before = features_modified[col].iloc[:midpoint].values
            
            np.testing.assert_array_almost_equal(
                original_before,
                modified_before,
                decimal=10,
                err_msg=f"{col} changed when future modified!"
            )
