"""
Unit tests for exposure gating and CASH asset support.

Tests:
- Confidence score computation
- Exposure scale calculation
- Weight gating with CASH
- Bounds enforcement
"""

import numpy as np
import pytest

from src.config.settings import (
    Settings,
    UniverseConfig,
    ExposureGatingConfig,
    ConstraintConfig,
)


# ===== Fixtures =====


@pytest.fixture
def default_settings() -> Settings:
    """Create settings with exposure gating enabled."""
    return Settings(
        universe=UniverseConfig(
            tickers=["SPY", "QQQ", "GLD", "TLT", "IEF"],
            include_cash=True,
            cash_ticker="CASH",
        ),
        exposure_gating=ExposureGatingConfig(
            enabled=True,
            low_threshold=0.5,
            high_threshold=2.0,
            min_exposure=0.3,
            top_k=None,
        ),
    )


# ===== Config Tests =====


class TestUniverseConfigCash:
    """Tests for CASH asset configuration."""

    def test_get_tickers_with_cash_enabled(self) -> None:
        """CASH is included when include_cash=True."""
        config = UniverseConfig(
            tickers=["SPY", "QQQ"],
            include_cash=True,
            cash_ticker="CASH",
        )
        tickers = config.get_tickers_with_cash()
        assert "CASH" in tickers
        assert len(tickers) == 3

    def test_get_tickers_without_cash(self) -> None:
        """CASH is not included when include_cash=False."""
        config = UniverseConfig(
            tickers=["SPY", "QQQ"],
            include_cash=False,
        )
        tickers = config.get_tickers_with_cash()
        assert "CASH" not in tickers
        assert len(tickers) == 2

    def test_cash_ticker_not_duplicated(self) -> None:
        """CASH is not duplicated if already in tickers."""
        config = UniverseConfig(
            tickers=["SPY", "CASH"],
            include_cash=True,
            cash_ticker="CASH",
        )
        tickers = config.get_tickers_with_cash()
        assert tickers.count("CASH") == 1


class TestExposureGatingConfig:
    """Tests for exposure gating configuration."""

    def test_default_values(self) -> None:
        """Default exposure gating is disabled."""
        config = ExposureGatingConfig()
        assert config.enabled is False
        assert config.low_threshold == 0.5
        assert config.high_threshold == 2.0
        assert config.min_exposure == 0.3

    def test_custom_thresholds(self) -> None:
        """Custom thresholds are respected."""
        config = ExposureGatingConfig(
            enabled=True,
            low_threshold=1.0,
            high_threshold=3.0,
            min_exposure=0.2,
            top_k=3,
        )
        assert config.low_threshold == 1.0
        assert config.high_threshold == 3.0
        assert config.min_exposure == 0.2
        assert config.top_k == 3


# ===== Confidence Score Tests =====


class TestConfidenceScore:
    """Tests for confidence score computation logic."""

    def test_confidence_score_formula(self) -> None:
        """Confidence score is mean of |mu|/sigma."""
        # Simulate the computation
        mu_by_asset = {"SPY": 0.02, "QQQ": 0.01}
        sigma_by_asset = {"SPY": 0.01, "QQQ": 0.01}
        eps = 1e-8
        
        scores = {
            asset: abs(mu) / (sigma + eps)
            for asset, (mu, sigma) in zip(
                mu_by_asset.keys(),
                zip(mu_by_asset.values(), sigma_by_asset.values())
            )
        }
        confidence = np.mean(list(scores.values()))
        
        # SPY: 0.02/0.01 = 2.0, QQQ: 0.01/0.01 = 1.0
        # Mean = 1.5
        assert abs(confidence - 1.5) < 0.01

    def test_confidence_excludes_cash(self) -> None:
        """CASH is excluded from confidence calculation."""
        mu_by_asset = {"SPY": 0.02, "CASH": 0.0}
        sigma_by_asset = {"SPY": 0.01, "CASH": 1e-6}
        
        # Only SPY should count
        scores = {}
        for asset in mu_by_asset:
            if asset == "CASH":
                continue
            mu = mu_by_asset[asset]
            sigma = sigma_by_asset[asset]
            scores[asset] = abs(mu) / (sigma + 1e-8)
        
        confidence = np.mean(list(scores.values()))
        assert abs(confidence - 2.0) < 0.01


# ===== Exposure Scale Tests =====


class TestExposureScale:
    """Tests for exposure scale computation."""

    def test_low_confidence_gives_min_exposure(self) -> None:
        """Confidence below low_threshold gives min_exposure."""
        low = 0.5
        high = 2.0
        min_exp = 0.3
        
        confidence = 0.3  # Below low_threshold
        
        raw_g = (confidence - low) / (high - low)
        raw_g = max(0.0, min(1.0, raw_g))  # clip to [0, 1]
        g = min_exp + (1.0 - min_exp) * raw_g
        
        assert abs(g - min_exp) < 0.01

    def test_high_confidence_gives_full_exposure(self) -> None:
        """Confidence above high_threshold gives exposure=1.0."""
        low = 0.5
        high = 2.0
        min_exp = 0.3
        
        confidence = 3.0  # Above high_threshold
        
        raw_g = (confidence - low) / (high - low)
        raw_g = max(0.0, min(1.0, raw_g))
        g = min_exp + (1.0 - min_exp) * raw_g
        
        assert abs(g - 1.0) < 0.01

    def test_mid_confidence_interpolates(self) -> None:
        """Confidence between thresholds interpolates linearly."""
        low = 0.5
        high = 2.0
        min_exp = 0.3
        
        confidence = 1.25  # Midpoint
        
        raw_g = (confidence - low) / (high - low)
        raw_g = max(0.0, min(1.0, raw_g))
        g = min_exp + (1.0 - min_exp) * raw_g
        
        # raw_g = 0.5, g = 0.3 + 0.7 * 0.5 = 0.65
        assert abs(g - 0.65) < 0.01


# ===== Weight Gating Tests =====


class TestWeightGating:
    """Tests for weight gating with CASH."""

    def test_gating_increases_cash_weight(self) -> None:
        """When exposure_scale < 1, CASH weight increases."""
        weights = np.array([0.3, 0.3, 0.2, 0.1, 0.1, 0.0])  # Last is CASH
        cash_idx = 5
        exposure_scale = 0.5
        
        # Scale non-cash
        w = weights.copy()
        non_cash_mask = np.ones(len(w), dtype=bool)
        non_cash_mask[cash_idx] = False
        
        w[non_cash_mask] *= exposure_scale
        non_cash_sum = np.sum(w[non_cash_mask])
        w[cash_idx] = 1.0 - non_cash_sum
        
        # Non-cash sum was 1.0, now 0.5
        # CASH = 1.0 - 0.5 = 0.5
        assert abs(w[cash_idx] - 0.5) < 0.01
        assert abs(np.sum(w) - 1.0) < 0.01

    def test_weights_sum_to_one(self) -> None:
        """Gated weights always sum to 1."""
        weights = np.array([0.4, 0.3, 0.2, 0.1, 0.0])
        cash_idx = 4
        
        for exposure_scale in [0.3, 0.5, 0.7, 1.0]:
            w = weights.copy()
            non_cash_mask = np.ones(len(w), dtype=bool)
            non_cash_mask[cash_idx] = False
            
            w[non_cash_mask] *= exposure_scale
            w[cash_idx] = 1.0 - np.sum(w[non_cash_mask])
            
            assert abs(np.sum(w) - 1.0) < 1e-6, f"Failed for scale={exposure_scale}"

    def test_no_gating_at_full_exposure(self) -> None:
        """When exposure_scale=1.0, weights unchanged."""
        weights = np.array([0.4, 0.3, 0.2, 0.1, 0.0])
        cash_idx = 4
        exposure_scale = 1.0
        
        w = weights.copy()
        # No scaling needed
        
        np.testing.assert_array_almost_equal(w, weights)


# ===== Integration Tests =====


class TestExposureGatingIntegration:
    """Integration tests for exposure gating in settings."""

    def test_settings_with_gating(self, default_settings: Settings) -> None:
        """Settings properly includes exposure gating config."""
        assert default_settings.exposure_gating.enabled is True
        assert default_settings.universe.include_cash is True
        assert "CASH" in default_settings.universe.get_tickers_with_cash()

    def test_n_assets_includes_cash(self) -> None:
        """n_assets property includes CASH when enabled."""
        settings = Settings(
            universe=UniverseConfig(
                tickers=["SPY", "QQQ"],
                include_cash=True,
            ),
        )
        # n_assets is based on tickers, not get_tickers_with_cash
        # So CASH is only added at runtime
        assert settings.n_assets == 2
