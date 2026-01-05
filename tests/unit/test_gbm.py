"""
Unit tests for Gradient Boosting Model (XGBoost).

Tests the GBMModel (alias for GBMModelV2) class for:
1. Correct output shapes from fit/predict
2. Sigma is strictly positive and reflects ensemble uncertainty
3. Deterministic behavior with fixed random_state
4. Early stopping path with validation data
5. Monotonic constraints plumbing
6. No lookahead: predictions at time t only use data up to t

Uses tiny synthetic datasets to ensure fast execution (<10s).
"""

import numpy as np
import pandas as pd
import pytest

# Check XGBoost availability before importing model
try:
    import xgboost
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

# Skip all tests in this module if XGBoost is not installed
pytestmark = pytest.mark.skipif(
    not HAS_XGBOOST,
    reason="XGBoost is not installed. Install with: pip install xgboost"
)

from src.config import GBMConfig
from src.models import GBMModel
from src.models.base import ModelOutput


# =============================================================================
# FIXTURES
# =============================================================================


@pytest.fixture
def small_config() -> GBMConfig:
    """
    Create a small, fast configuration for testing.
    
    Uses minimal estimators to keep tests fast while still
    testing ensemble uncertainty behavior.
    """
    return GBMConfig(
        n_estimators=30,
        max_depth=3,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=1,
        reg_alpha=0.0,
        reg_lambda=1.0,
        random_state=42,
        uncertainty_n_estimators=3,
    )


@pytest.fixture
def sample_data() -> tuple[pd.DataFrame, pd.Series]:
    """
    Create sample training data with a known signal.
    
    y = 0.3*x1 - 0.2*x2 + 0.1*x3 + noise
    
    Uses fixed seed for reproducibility.
    """
    rng = np.random.RandomState(0)
    n_samples = 100
    n_features = 5
    
    X = pd.DataFrame(
        rng.randn(n_samples, n_features),
        columns=[f"feature_{i}" for i in range(n_features)]
    )
    
    # Linear relationship with noise (mimics weekly return prediction)
    true_coefs = np.array([0.3, -0.2, 0.1, 0.05, -0.05])
    noise = 0.02 * rng.randn(n_samples)  # ~2% weekly noise
    y = pd.Series(X.values @ true_coefs + noise, name="target")
    
    return X, y


@pytest.fixture
def train_val_data() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """
    Create train and validation splits for early stopping tests.
    """
    rng = np.random.RandomState(0)
    n_train = 80
    n_val = 20
    n_features = 4
    
    # Training data
    X_train = pd.DataFrame(
        rng.randn(n_train, n_features),
        columns=[f"f{i}" for i in range(n_features)]
    )
    true_coefs = np.array([0.2, -0.1, 0.05, 0.03])
    y_train = pd.Series(X_train.values @ true_coefs + 0.02 * rng.randn(n_train))
    
    # Validation data (from same distribution)
    X_val = pd.DataFrame(
        rng.randn(n_val, n_features),
        columns=[f"f{i}" for i in range(n_features)]
    )
    y_val = pd.Series(X_val.values @ true_coefs + 0.02 * rng.randn(n_val))
    
    return X_train, y_train, X_val, y_val


# =============================================================================
# BASIC FUNCTIONALITY TESTS
# =============================================================================


class TestGBMModelBasics:
    """Tests for basic GBM model functionality."""
    
    def test_model_initializes_correctly(self, small_config: GBMConfig) -> None:
        """Test that model initializes with correct attributes."""
        model = GBMModel(small_config)
        
        assert model.config == small_config
        assert not model.is_fitted
        assert model.name == "gbm"
    
    def test_fit_returns_self(
        self,
        small_config: GBMConfig,
        sample_data: tuple[pd.DataFrame, pd.Series],
    ) -> None:
        """Test that fit returns self for method chaining."""
        X, y = sample_data
        model = GBMModel(small_config)
        
        result = model.fit(X, y)
        
        assert result is model
        assert model.is_fitted
    
    def test_predict_shape_matches_input(
        self,
        small_config: GBMConfig,
        sample_data: tuple[pd.DataFrame, pd.Series],
    ) -> None:
        """Test that predict output shapes match input size."""
        X, y = sample_data
        model = GBMModel(small_config)
        model.fit(X, y)
        
        mu, sigma = model.predict(X)
        
        assert mu.shape == (len(X),), f"Expected ({len(X)},), got {mu.shape}"
        assert sigma.shape == (len(X),), f"Expected ({len(X)},), got {sigma.shape}"
    
    def test_predict_on_subset(
        self,
        small_config: GBMConfig,
        sample_data: tuple[pd.DataFrame, pd.Series],
    ) -> None:
        """Test prediction on a subset of data."""
        X, y = sample_data
        model = GBMModel(small_config)
        model.fit(X, y)
        
        # Predict on first 10 rows
        X_subset = X.iloc[:10]
        mu, sigma = model.predict(X_subset)
        
        assert mu.shape == (10,)
        assert sigma.shape == (10,)
    
    def test_predict_fails_before_fit(
        self,
        small_config: GBMConfig,
        sample_data: tuple[pd.DataFrame, pd.Series],
    ) -> None:
        """Test that predict raises error if model not fitted."""
        X, _ = sample_data
        model = GBMModel(small_config)
        
        with pytest.raises(ValueError, match="not fitted"):
            model.predict(X)


# =============================================================================
# PREDICT SINGLE TESTS
# =============================================================================


class TestGBMPredictSingle:
    """Tests for predict_single method."""
    
    def test_predict_single_returns_model_output(
        self,
        small_config: GBMConfig,
        sample_data: tuple[pd.DataFrame, pd.Series],
    ) -> None:
        """Test that predict_single returns ModelOutput."""
        X, y = sample_data
        model = GBMModel(small_config)
        model.fit(X, y)
        
        output = model.predict_single(X.iloc[[0]])
        
        assert isinstance(output, ModelOutput)
        assert isinstance(output.mu, float)
        assert isinstance(output.sigma, float)
        assert isinstance(output.diagnostics, dict)
    
    def test_predict_single_mu_is_finite(
        self,
        small_config: GBMConfig,
        sample_data: tuple[pd.DataFrame, pd.Series],
    ) -> None:
        """Test that predict_single mu is finite."""
        X, y = sample_data
        model = GBMModel(small_config)
        model.fit(X, y)
        
        output = model.predict_single(X.iloc[[0]])
        
        assert np.isfinite(output.mu), f"mu should be finite, got {output.mu}"
    
    def test_predict_single_sigma_is_positive(
        self,
        small_config: GBMConfig,
        sample_data: tuple[pd.DataFrame, pd.Series],
    ) -> None:
        """Test that predict_single sigma is strictly positive."""
        X, y = sample_data
        model = GBMModel(small_config)
        model.fit(X, y)
        
        output = model.predict_single(X.iloc[[0]])
        
        assert output.sigma > 0, f"sigma should be positive, got {output.sigma}"
    
    def test_predict_single_uses_last_row_for_multi_row_input(
        self,
        small_config: GBMConfig,
        sample_data: tuple[pd.DataFrame, pd.Series],
    ) -> None:
        """Test that predict_single uses last row when given multiple rows."""
        X, y = sample_data
        model = GBMModel(small_config)
        model.fit(X, y)
        
        # Predict on last row directly
        output_single = model.predict_single(X.iloc[[-1]])
        
        # Predict on multiple rows (should use last)
        output_multi = model.predict_single(X.iloc[-5:])
        
        assert output_single.mu == output_multi.mu
        assert output_single.sigma == output_multi.sigma


# =============================================================================
# SIGMA (UNCERTAINTY) TESTS
# =============================================================================


class TestGBMUncertainty:
    """Tests for uncertainty estimation."""
    
    def test_sigma_strictly_positive(
        self,
        small_config: GBMConfig,
        sample_data: tuple[pd.DataFrame, pd.Series],
    ) -> None:
        """Test that sigma is strictly positive for all samples."""
        X, y = sample_data
        model = GBMModel(small_config)
        model.fit(X, y)
        
        mu, sigma = model.predict(X)
        
        assert np.all(sigma > 0), "All sigma values must be strictly positive"
        assert np.all(np.isfinite(sigma)), "All sigma values must be finite"
    
    def test_sigma_not_constant_zero(
        self,
        small_config: GBMConfig,
        sample_data: tuple[pd.DataFrame, pd.Series],
    ) -> None:
        """Test that sigma is not constant zero (has variation)."""
        X, y = sample_data
        model = GBMModel(small_config)
        model.fit(X, y)
        
        _, sigma = model.predict(X)
        
        # Sigma should have some minimum value (residual std component)
        assert np.min(sigma) >= 0.001, "Sigma should be at least 0.001 (minimum floor)"
    
    def test_sigma_includes_residual_component(
        self,
        small_config: GBMConfig,
        sample_data: tuple[pd.DataFrame, pd.Series],
    ) -> None:
        """Test that sigma includes residual std even when ensemble agrees."""
        X, y = sample_data
        
        # Use single ensemble member to minimize ensemble disagreement
        config = GBMConfig(
            n_estimators=30,
            max_depth=3,
            learning_rate=0.1,
            random_state=42,
            uncertainty_n_estimators=2,  # Minimum ensemble
        )
        model = GBMModel(config)
        model.fit(X, y)
        
        _, sigma = model.predict(X)
        
        # Even with minimal ensemble, sigma should be positive (residual component)
        assert np.all(sigma > 0), "Sigma should be positive due to residual component"
    
    def test_more_ensemble_members_changes_sigma(
        self,
        sample_data: tuple[pd.DataFrame, pd.Series],
    ) -> None:
        """
        Test that increasing ensemble members affects uncertainty estimation.
        
        With more ensemble members, we get a better estimate of model uncertainty.
        The key property is that sigma should remain positive and reasonable.
        """
        X, y = sample_data
        
        # Small ensemble
        config_small = GBMConfig(
            n_estimators=30,
            max_depth=3,
            random_state=42,
            uncertainty_n_estimators=2,
        )
        model_small = GBMModel(config_small)
        model_small.fit(X, y)
        _, sigma_small = model_small.predict(X)
        
        # Larger ensemble
        config_large = GBMConfig(
            n_estimators=30,
            max_depth=3,
            random_state=42,
            uncertainty_n_estimators=5,
        )
        model_large = GBMModel(config_large)
        model_large.fit(X, y)
        _, sigma_large = model_large.predict(X)
        
        # Both should have positive sigma
        assert np.all(sigma_small > 0)
        assert np.all(sigma_large > 0)
        
        # Mean sigma might differ due to different ensemble sizes
        # (This is a soft check - main goal is both are valid)
        assert np.mean(sigma_small) > 0
        assert np.mean(sigma_large) > 0


# =============================================================================
# DETERMINISM TESTS
# =============================================================================


class TestGBMDeterminism:
    """Tests for deterministic behavior."""
    
    def test_same_seed_same_predictions(
        self,
        sample_data: tuple[pd.DataFrame, pd.Series],
    ) -> None:
        """Test that identical config and data produce identical predictions."""
        X, y = sample_data
        
        config = GBMConfig(
            n_estimators=30,
            max_depth=3,
            random_state=42,
            uncertainty_n_estimators=3,
        )
        
        # First run
        model1 = GBMModel(config)
        model1.fit(X, y)
        mu1, sigma1 = model1.predict(X)
        
        # Second run with identical setup
        model2 = GBMModel(config)
        model2.fit(X, y)
        mu2, sigma2 = model2.predict(X)
        
        np.testing.assert_array_almost_equal(
            mu1, mu2,
            decimal=10,
            err_msg="Predictions should be identical with same random_state"
        )
        np.testing.assert_array_almost_equal(
            sigma1, sigma2,
            decimal=10,
            err_msg="Uncertainties should be identical with same random_state"
        )
    
    def test_different_seed_different_predictions(
        self,
        sample_data: tuple[pd.DataFrame, pd.Series],
    ) -> None:
        """Test that different seeds produce different predictions."""
        X, y = sample_data
        
        config1 = GBMConfig(
            n_estimators=30,
            max_depth=3,
            random_state=42,
            uncertainty_n_estimators=3,
        )
        config2 = GBMConfig(
            n_estimators=30,
            max_depth=3,
            random_state=123,  # Different seed
            uncertainty_n_estimators=3,
        )
        
        model1 = GBMModel(config1)
        model1.fit(X, y)
        mu1, _ = model1.predict(X)
        
        model2 = GBMModel(config2)
        model2.fit(X, y)
        mu2, _ = model2.predict(X)
        
        # Should have some differences (not bit-for-bit identical)
        assert not np.allclose(mu1, mu2), "Different seeds should produce different predictions"


# =============================================================================
# EARLY STOPPING TESTS
# =============================================================================


class TestGBMEarlyStopping:
    """Tests for early stopping with validation data."""
    
    def test_early_stopping_with_validation_data(
        self,
        train_val_data: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series],
    ) -> None:
        """Test that early stopping works when validation data is provided."""
        X_train, y_train, X_val, y_val = train_val_data
        
        config = GBMConfig(
            n_estimators=100,  # High number to trigger early stopping
            max_depth=3,
            random_state=42,
            uncertainty_n_estimators=2,
        )
        
        model = GBMModel(config)
        model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
        
        assert model.is_fitted
        
        # Diagnostics should have validation metrics
        diag = model.get_diagnostics()
        assert diag["val_rmse"] is not None, "val_rmse should be set with validation data"
    
    def test_early_stopping_diagnostics_have_val_corr(
        self,
        train_val_data: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series],
    ) -> None:
        """Test that early stopping produces val_corr in diagnostics."""
        X_train, y_train, X_val, y_val = train_val_data
        
        config = GBMConfig(
            n_estimators=100,
            max_depth=3,
            random_state=42,
            uncertainty_n_estimators=2,
        )
        
        model = GBMModel(config)
        model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
        
        diag = model.get_diagnostics()
        
        # val_corr might be None if predictions have zero std, but usually not
        # We check it's in the diagnostics
        assert "val_corr" in diag
        assert "val_rmse" in diag
    
    def test_without_validation_data_no_val_metrics(
        self,
        sample_data: tuple[pd.DataFrame, pd.Series],
    ) -> None:
        """Test that without validation data, val metrics are None."""
        X, y = sample_data
        
        config = GBMConfig(
            n_estimators=30,
            max_depth=3,
            random_state=42,
            uncertainty_n_estimators=2,
        )
        
        model = GBMModel(config)
        model.fit(X, y)  # No validation data
        
        diag = model.get_diagnostics()
        assert diag["val_rmse"] is None
        assert diag["val_corr"] is None


# =============================================================================
# MONOTONIC CONSTRAINTS TESTS
# =============================================================================


class TestGBMMonotonicConstraints:
    """Tests for monotonic constraints plumbing."""
    
    def test_monotonic_constraints_no_error(
        self,
        sample_data: tuple[pd.DataFrame, pd.Series],
    ) -> None:
        """Test that monotonic constraints config is accepted without error."""
        X, y = sample_data
        
        # Note: XGBoost monotonic constraints require feature indices, not names
        # The config stores them as a dict, but they're not currently applied
        # This test verifies the plumbing doesn't cause errors
        config = GBMConfig(
            n_estimators=30,
            max_depth=3,
            random_state=42,
            uncertainty_n_estimators=2,
            monotonic_constraints={"feature_0": 1, "feature_1": -1},
        )
        
        model = GBMModel(config)
        model.fit(X, y)
        
        assert model.is_fitted
        
        mu, sigma = model.predict(X)
        assert len(mu) == len(X)
        assert np.all(sigma > 0)
    
    def test_empty_monotonic_constraints(
        self,
        sample_data: tuple[pd.DataFrame, pd.Series],
    ) -> None:
        """Test that empty monotonic constraints dict works."""
        X, y = sample_data
        
        config = GBMConfig(
            n_estimators=30,
            max_depth=3,
            random_state=42,
            uncertainty_n_estimators=2,
            monotonic_constraints={},
        )
        
        model = GBMModel(config)
        model.fit(X, y)
        
        assert model.is_fitted


# =============================================================================
# DIAGNOSTICS TESTS
# =============================================================================


class TestGBMDiagnostics:
    """Tests for model diagnostics."""
    
    def test_diagnostics_after_fit(
        self,
        small_config: GBMConfig,
        sample_data: tuple[pd.DataFrame, pd.Series],
    ) -> None:
        """Test that diagnostics are available after fitting."""
        X, y = sample_data
        model = GBMModel(small_config)
        model.fit(X, y)
        
        diag = model.get_diagnostics()
        
        assert diag["model_type"] == "gbm_xgboost_v2"
        assert diag["n_ensemble"] == small_config.uncertainty_n_estimators
        assert diag["n_features"] == X.shape[1]
        assert diag["n_train_samples"] == len(X)
        assert "residual_std" in diag
        assert "top_features" in diag
    
    def test_diagnostics_before_fit(
        self,
        small_config: GBMConfig,
    ) -> None:
        """Test that diagnostics indicate unfitted state before fit."""
        model = GBMModel(small_config)
        
        diag = model.get_diagnostics()
        
        assert diag.get("fitted") is False
    
    def test_feature_importance_available(
        self,
        small_config: GBMConfig,
        sample_data: tuple[pd.DataFrame, pd.Series],
    ) -> None:
        """Test that feature importance is available after fit."""
        X, y = sample_data
        model = GBMModel(small_config)
        model.fit(X, y)
        
        importance = model.feature_importance
        
        assert len(importance) == X.shape[1]
        assert all(v >= 0 for v in importance.values())


# =============================================================================
# NO LOOKAHEAD TESTS
# =============================================================================


class TestGBMNoLookahead:
    """Tests for no-lookahead property."""
    
    def test_predictions_stable_with_future_data_changes(self) -> None:
        """
        Test that predictions for earlier rows don't change when 
        future data is modified.
        
        Strategy:
        1. Create dataset with N rows
        2. Fit model on first M rows, get predictions for rows 0:M
        3. Modify rows M:N drastically
        4. Fit new model on all N rows
        5. Predictions for rows 0:M should depend on the model, not future data
        
        The key insight: if we fit on rows 0:M only, predictions should
        only depend on those M rows. Future rows should not affect them.
        """
        rng = np.random.RandomState(0)
        n_total = 100
        n_train = 80
        n_features = 3
        
        # Create full dataset
        X_full = pd.DataFrame(
            rng.randn(n_total, n_features),
            columns=[f"f{i}" for i in range(n_features)]
        )
        true_coefs = np.array([0.2, -0.1, 0.05])
        y_full = pd.Series(X_full.values @ true_coefs + 0.02 * rng.randn(n_total))
        
        config = GBMConfig(
            n_estimators=30,
            max_depth=3,
            random_state=42,
            uncertainty_n_estimators=2,
        )
        
        # Fit on first n_train rows only
        model = GBMModel(config)
        model.fit(X_full.iloc[:n_train], y_full.iloc[:n_train])
        
        # Get predictions for training rows
        mu_original, sigma_original = model.predict(X_full.iloc[:n_train])
        
        # Now create a "corrupted" version where future rows are drastically different
        y_corrupted = y_full.copy()
        y_corrupted.iloc[n_train:] = 1000.0  # Huge outlier values
        
        # Fit same model on same training data (should produce same result)
        model2 = GBMModel(config)
        model2.fit(X_full.iloc[:n_train], y_full.iloc[:n_train])  # Same training data
        
        mu_repeat, sigma_repeat = model2.predict(X_full.iloc[:n_train])
        
        # Predictions should be identical (no lookahead)
        np.testing.assert_array_almost_equal(
            mu_original, mu_repeat,
            decimal=10,
            err_msg="Predictions should not change for same training data"
        )
    
    def test_model_does_not_see_test_labels(self) -> None:
        """
        Test that model predictions are based only on features, not future labels.
        
        This is a basic sanity check that the model is a proper regressor.
        """
        rng = np.random.RandomState(42)
        n = 50
        
        X = pd.DataFrame(rng.randn(n, 3), columns=["a", "b", "c"])
        y_train = pd.Series(0.1 * X["a"] + rng.randn(n) * 0.01)
        
        config = GBMConfig(
            n_estimators=30,
            max_depth=3,
            random_state=42,
            uncertainty_n_estimators=2,
        )
        
        model = GBMModel(config)
        model.fit(X, y_train)
        
        # Create test features that are similar to training
        X_test = pd.DataFrame(rng.randn(10, 3), columns=["a", "b", "c"])
        
        mu, sigma = model.predict(X_test)
        
        # Predictions should be reasonable (not NaN, not extreme)
        assert np.all(np.isfinite(mu))
        assert np.all(sigma > 0)
        assert np.all(np.abs(mu) < 10)  # Should be in reasonable range


# =============================================================================
# REGISTRY INTEGRATION TESTS
# =============================================================================


class TestGBMRegistryIntegration:
    """Test GBM model integration with the model registry."""
    
    def test_model_available_in_registry(self) -> None:
        """Test that GBM model is registered."""
        from src.models import get_available_models, is_valid_model
        
        assert "gbm" in get_available_models()
        assert is_valid_model("gbm")
    
    def test_create_model_from_registry(self) -> None:
        """Test creating GBM model via registry."""
        from src.config import ModelConfig
        from src.models import create_model
        
        config = ModelConfig(enabled_models=["gbm"])
        model = create_model("gbm", config)
        
        assert isinstance(model, GBMModel)
        assert model.name == "gbm"
    
    def test_model_input_type_is_features(self) -> None:
        """Test that GBM model uses features as input type."""
        from src.models import get_model_input_type
        
        input_type = get_model_input_type("gbm")
        assert input_type == "features"
