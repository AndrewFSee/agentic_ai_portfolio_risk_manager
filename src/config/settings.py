"""
Pydantic configuration models for Portfolio Risk Agent.

All configuration is validated at load time to catch errors early.
"""

from datetime import date
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


# =============================================================================
# ENUMS
# =============================================================================


class FrequencyType(str, Enum):
    """Rebalance frequency options."""
    WEEKLY = "weekly"
    MONTHLY = "monthly"


class CovarianceMethod(str, Enum):
    """Covariance estimation methods."""
    SAMPLE = "sample"
    EWMA = "ewma"
    SHRINKAGE = "shrinkage"


class SolverType(str, Enum):
    """CVXPY solver options."""
    ECOS = "ECOS"
    OSQP = "OSQP"
    SCS = "SCS"


class WindowType(str, Enum):
    """Walk-forward window types."""
    EXPANDING = "expanding"
    ROLLING = "rolling"


class UncertaintyMethod(str, Enum):
    """Methods for estimating prediction uncertainty."""
    ENSEMBLE = "ensemble"
    QUANTILE = "quantile"
    BOOTSTRAP = "bootstrap"


class CombinationMethod(str, Enum):
    """Methods for combining multiple model signals."""
    EQUAL_WEIGHT = "equal_weight"
    INVERSE_VARIANCE = "inverse_variance"
    PRECISION_WEIGHTED = "precision_weighted"  # Alias for inverse_variance
    PICK_BEST = "pick_best_by_validation"
    STACKING = "stacking"


# =============================================================================
# CONFIG MODELS
# =============================================================================


class UniverseConfig(BaseModel):
    """ETF universe configuration."""
    
    tickers: list[str] = Field(
        default=["SPY", "QQQ", "VEA", "EEM", "IWM", "GLD", "DBC", "TLT", "IEF", "TIP"],
        description="List of ETF tickers in the universe"
    )
    reference_asset: str = Field(
        default="SPY",
        description="Reference asset for correlation constraints"
    )
    
    # Cash asset options
    include_cash: bool = Field(
        default=False,
        description="Include synthetic CASH asset for exposure gating."
    )
    cash_ticker: str = Field(
        default="CASH",
        description="Name for the synthetic cash asset."
    )
    cash_yield_ticker: str = Field(
        default="^IRX",
        description="Yahoo Finance ticker for risk-free rate (annualised %). ^IRX = 13-week T-Bill."
    )
    
    @field_validator("tickers")
    @classmethod
    def validate_tickers(cls, v: list[str]) -> list[str]:
        if len(v) < 2:
            raise ValueError("Universe must have at least 2 assets")
        return [t.upper() for t in v]
    
    @model_validator(mode="after")
    def validate_reference_in_universe(self) -> "UniverseConfig":
        if self.reference_asset.upper() not in [t.upper() for t in self.tickers]:
            raise ValueError(f"Reference asset {self.reference_asset} not in universe")
        return self
    
    def get_tickers_with_cash(self) -> list[str]:
        """Return tickers list, including CASH if enabled."""
        tickers = [t.upper() for t in self.tickers]
        if self.include_cash and self.cash_ticker.upper() not in tickers:
            tickers.append(self.cash_ticker.upper())
        return tickers


class DataConfig(BaseModel):
    """Data pipeline configuration."""
    
    source: str = Field(default="yfinance", description="Data source")
    start_date: str = Field(default="2005-01-01", description="Data start date")
    end_date: str | None = Field(default=None, description="Data end date (null = today)")
    frequency: FrequencyType = Field(default=FrequencyType.WEEKLY)
    raw_dir: Path = Field(default=Path("data/raw"))
    processed_dir: Path = Field(default=Path("data/processed"))


class CrossAssetConfig(BaseModel):
    """Cross-asset feature configuration."""
    
    enabled: bool = True
    pairs: list[list[str]] = Field(
        default=[["SPY", "TLT"], ["SPY", "GLD"], ["TLT", "IEF"]]
    )


class DrawdownConfig(BaseModel):
    """Drawdown feature configuration."""
    
    enabled: bool = True
    windows: list[int] = Field(default=[12, 26, 52])


class MacroConfig(BaseModel):
    """Macro feature configuration."""
    
    enabled: bool = False
    vix_proxy_enabled: bool = Field(
        default=True,
        description="Add realised-vol ratio as VIX proxy (5d vol / 63d vol)."
    )
    yield_curve_slope_enabled: bool = Field(
        default=True,
        description="Add TLT-IEF momentum spread as yield-curve slope proxy."
    )
    yield_curve_window: int = Field(
        default=26,
        ge=4,
        description="Rolling window (weeks) for yield-curve slope proxy."
    )
    vix_short_window: int = Field(
        default=4,
        ge=2,
        description="Short vol window for VIX proxy (weeks)."
    )
    vix_long_window: int = Field(
        default=52,
        ge=12,
        description="Long vol window for VIX proxy (weeks)."
    )


class FeatureSetType(str, Enum):
    """Available feature set presets."""
    BASELINE = "baseline"
    KALMAN_PLUS = "kalman_plus"
    WAVELETS_PLUS = "wavelets_plus"
    REGIME_PLUS = "regime_plus"
    ALL = "all"


class KalmanFeaturesConfig(BaseModel):
    """
    Kalman-derived feature configuration.
    
    Uses the constant-acceleration Kalman filter to extract features
    from log-prices. All features are strictly causal (use data up to t only).
    """
    
    enabled: bool = Field(default=True, description="Enable Kalman-derived features")
    use_existing_filter: bool = Field(
        default=True,
        description="Reuse existing Kalman filter implementation"
    )
    outputs: list[str] = Field(
        default=["level", "velocity", "acceleration", "smoothed_return", "innovation", "uncertainty"],
        description="Which Kalman-derived features to output"
    )


class WaveletFeaturesConfig(BaseModel):
    """
    Wavelet denoising feature configuration.
    
    Uses PyWavelets for discrete wavelet transform. Features are computed
    using an expanding window (causal) approach to prevent lookahead bias.
    
    NOTE: Strict causal wavelet implementation requires rolling/expanding window.
    If uncertainty exists, features are gated behind enabled=False by default.
    
    Window modes:
    - "expanding": Uses all data from start to current time t
    - "rolling": Uses a fixed-size window ending at time t (more responsive)
    """
    
    enabled: bool = Field(
        default=False,  # OFF by default until causal implementation verified
        description="Enable wavelet-derived features (experimental)"
    )
    wavelet: str = Field(
        default="db6",
        description="Wavelet family (e.g., 'db6', 'haar', 'sym4')"
    )
    mode: str = Field(
        default="per",
        description="Signal extension mode for boundary effects"
    )
    levels: int | None = Field(
        default=3,
        description="Decomposition levels (None = auto based on signal length)"
    )
    threshold_method: str = Field(
        default="universal",
        description="Thresholding method: 'universal' (safe) or 'scale'"
    )
    threshold_scale: float = Field(
        default=0.5,
        gt=0,
        description="Scale factor for threshold (0.5 = conservative)"
    )
    outputs: list[str] = Field(
        default=["denoised_return", "residual", "detail_energy"],
        description="Which wavelet-derived features to output"
    )
    min_window: int = Field(
        default=52,
        description="Minimum window for expanding wavelet computation"
    )
    window_mode: str = Field(
        default="expanding",
        description="Window mode: 'expanding' or 'rolling'"
    )
    rolling_window: int = Field(
        default=52,
        description="Window size for rolling mode (ignored in expanding mode)"
    )

class AdditionalFeaturesConfig(BaseModel):
    """Additional cross-asset and time-series features."""
    
    enabled: bool = Field(default=True)
    spy_correlation_window: int = Field(default=12, description="Window for SPY correlation")
    term_spread_enabled: bool = Field(
        default=True,
        description="Enable TLT-IEF term spread proxy"
    )


class RegimeConfig(BaseModel):
    """Regime detection configuration."""
    
    enabled: bool = Field(default=True, description="Enable regime detection")
    
    # Detector type: "bocpd" (default) or "hmm" (legacy)
    detector: str = Field(default="bocpd", description="Detector type: bocpd or hmm")
    
    # --- BOCPD settings (default detector) ---
    bocpd_hazard: float = Field(default=1.0/26.0, description="BOCPD hazard rate (1/expected_run_length_weeks)")
    bocpd_use_dynamic_hazard: bool = Field(default=True, description="Enable volatility-adaptive hazard")
    bocpd_hazard_min: float = Field(default=1.0/52.0, description="Min hazard (dynamic)")
    bocpd_hazard_max: float = Field(default=1.0/8.0, description="Max hazard (dynamic)")
    bocpd_hazard_vol_window: int = Field(default=4, description="Hazard vol window (weeks)")
    bocpd_hazard_vol_z_window: int = Field(default=26, description="Hazard vol z-score window")
    bocpd_use_volatility_scaling: bool = Field(default=True, description="Scale input by rolling vol")
    bocpd_vol_scale_window: int = Field(default=4, description="Vol scaling window (weeks)")
    bocpd_mu0: float = Field(default=0.0, description="NIG prior mean")
    bocpd_kappa0: float = Field(default=0.1, description="NIG prior precision scaling")
    bocpd_alpha0: float = Field(default=2.0, description="NIG prior shape")
    bocpd_beta0: float = Field(default=2.0, description="NIG prior rate")
    bocpd_erl_stress: float = Field(default=4.0, description="ERL below this = stress")
    bocpd_erl_risk_off: float = Field(default=8.0, description="ERL below this = risk_off")
    bocpd_erl_sideways: float = Field(default=16.0, description="ERL below this = sideways")
    bocpd_cp_shift_mild: float = Field(default=0.10, description="cp_prob for mild shift")
    bocpd_cp_shift_moderate: float = Field(default=0.25, description="cp_prob for moderate shift")
    bocpd_cp_shift_severe: float = Field(default=0.50, description="cp_prob for severe shift")
    bocpd_max_run_length: int = Field(default=200, description="Max tracked run length")
    
    # --- Legacy HMM settings (used when detector=hmm) ---
    hmm_n_regimes: int = Field(default=3, ge=2, le=5, description="Number of HMM regimes")
    hmm_lookback_weeks: int = Field(default=104, description="HMM lookback window (weeks)")
    hmm_min_observations: int = Field(default=52, description="Minimum observations for HMM")
    
    # --- Legacy Wasserstein settings (used when detector=hmm) ---
    wasserstein_short_window: int = Field(default=12, description="Short window for Wasserstein")
    wasserstein_long_window: int = Field(default=52, description="Long window for Wasserstein")
    wasserstein_z_threshold: float = Field(default=2.0, description="Z-score threshold for shift")
    
    # Risk adjustments (shared by all detectors)
    risk_on_vol_scale: float = Field(default=1.0, ge=0.5, le=1.5)
    sideways_vol_scale: float = Field(default=0.95, ge=0.5, le=1.2)
    risk_off_vol_scale: float = Field(default=0.75, ge=0.3, le=1.0)
    stress_vol_scale: float = Field(default=0.55, ge=0.2, le=0.8)
    
    high_entropy_shrinkage: float = Field(default=1.2, ge=1.0, le=3.0)
    
    # BOCPD features for models
    bocpd_features_enabled: bool = Field(default=True, description="Add BOCPD features to model inputs")


class FeatureConfig(BaseModel):
    """Feature engineering configuration."""
    
    # Feature set selection
    set: FeatureSetType = Field(
        default=FeatureSetType.KALMAN_PLUS,
        description="Feature set preset to use"
    )
    
    # Baseline features
    return_lags: list[int] = Field(default=[1, 2, 4, 8, 12])
    volatility_windows: list[int] = Field(default=[4, 12, 26, 52])
    momentum_windows: list[int] = Field(default=[4, 12, 26])
    cross_asset: CrossAssetConfig = Field(default_factory=CrossAssetConfig)
    drawdown: DrawdownConfig = Field(default_factory=DrawdownConfig)
    macro: MacroConfig = Field(default_factory=MacroConfig)
    
    # Advanced features
    kalman_features: KalmanFeaturesConfig = Field(default_factory=KalmanFeaturesConfig)
    wavelet_features: WaveletFeaturesConfig = Field(default_factory=WaveletFeaturesConfig)
    additional_features: AdditionalFeaturesConfig = Field(default_factory=AdditionalFeaturesConfig)
    
    def get_active_feature_flags(self) -> dict[str, bool]:
        """Get which feature categories are active based on feature set."""
        if self.set == FeatureSetType.BASELINE:
            return {
                "kalman": False,
                "wavelets": False,
                "additional": True,
                "regime": False,
            }
        elif self.set == FeatureSetType.KALMAN_PLUS:
            return {
                "kalman": self.kalman_features.enabled,
                "wavelets": False,
                "additional": self.additional_features.enabled,
                "regime": False,
            }
        elif self.set == FeatureSetType.WAVELETS_PLUS:
            return {
                "kalman": False,
                "wavelets": self.wavelet_features.enabled,
                "additional": self.additional_features.enabled,
                "regime": False,
            }
        elif self.set == FeatureSetType.REGIME_PLUS:
            return {
                "kalman": self.kalman_features.enabled,
                "wavelets": False,
                "additional": self.additional_features.enabled,
                "regime": True,
            }
        else:  # ALL
            return {
                "kalman": self.kalman_features.enabled,
                "wavelets": self.wavelet_features.enabled,
                "additional": self.additional_features.enabled,
                "regime": True,
            }


class GBMConfig(BaseModel):
    """Gradient Boosting Model (XGBoost) configuration."""
    
    n_estimators: int = Field(default=100, ge=10)
    max_depth: int = Field(default=4, ge=1, le=10)
    learning_rate: float = Field(default=0.05, gt=0, le=1)
    subsample: float = Field(default=0.8, gt=0, le=1)
    colsample_bytree: float = Field(default=0.8, gt=0, le=1)
    min_child_weight: int = Field(default=5, ge=1)
    reg_alpha: float = Field(default=0.1, ge=0)
    reg_lambda: float = Field(default=1.0, ge=0)
    random_state: int = Field(default=42)
    monotonic_constraints: dict[str, int] = Field(default_factory=dict)
    uncertainty_method: UncertaintyMethod = Field(default=UncertaintyMethod.ENSEMBLE)
    uncertainty_n_estimators: int = Field(default=10, ge=2)
    sample_weight_decay: float = Field(
        default=0.0,
        ge=0.0,
        le=0.1,
        description="Exponential decay rate for sample weighting. "
        "0 = uniform, 0.01 = ~60% weight on most-recent half of data."
    )


class KalmanConfig(BaseModel):
    """
    Kalman Filter model configuration for constant-acceleration state-space.
    
    The model uses a 3D state vector [level, velocity, acceleration] with
    observations being log(price). Process noise Q is diagonal with variances
    for each state component. Observation noise R is scalar.
    
    NOTE: Noise parameters are fixed by configuration. Future research may
    add EM-based estimation or regime-dependent calibration.
    """
    
    # Process noise standard deviations (diagonal of Q)
    level_noise: float = Field(
        default=0.001,
        gt=0,
        description="Process noise std for level state (per week)."
    )
    velocity_noise: float = Field(
        default=0.0005,
        gt=0,
        description="Process noise std for velocity state (per week)."
    )
    acceleration_noise: float = Field(
        default=0.0001,
        gt=0,
        description="Process noise std for acceleration state (per week)."
    )
    
    # Observation noise standard deviation
    obs_noise: float = Field(
        default=0.02,
        gt=0,
        description="Observation noise std for log-price."
    )
    
    # Time step in weeks
    dt: float = Field(default=1.0, gt=0, description="Time step in weeks.")


class BayesianConfig(BaseModel):
    """
    Bayesian Ridge Regression configuration.
    
    Uses sklearn.linear_model.BayesianRidge which provides:
    - Posterior mean for point predictions
    - Posterior covariance for uncertainty quantification
    - Evidence-based hyperparameter estimation
    
    Posterior predictive std:
        sigma² = noise_variance + x @ sigma_ @ x.T
    """
    
    # Prior precision initialization
    alpha_init: float = Field(
        default=1.0,
        gt=0,
        description="Initial precision of weights (regularization strength)."
    )
    lambda_init: float = Field(
        default=1.0,
        gt=0,
        description="Initial precision of noise."
    )
    
    # Model options
    fit_intercept: bool = Field(
        default=True,
        description="Whether to fit an intercept term."
    )
    n_iter: int = Field(
        default=300,
        ge=1,
        description="Maximum number of iterations for EM algorithm."
    )
    tol: float = Field(
        default=1e-3,
        gt=0,
        description="Convergence tolerance for EM algorithm."
    )
    
    # Uncertainty floor
    sigma_floor: float = Field(
        default=1e-3,
        gt=0,
        description="Minimum prediction uncertainty to prevent numerical issues."
    )


class ModelConfig(BaseModel):
    """Model configuration."""
    
    enabled_models: list[str] = Field(default=["gbm"])
    gbm: GBMConfig = Field(default_factory=GBMConfig)
    kalman: KalmanConfig = Field(default_factory=KalmanConfig)
    bayesian: BayesianConfig = Field(default_factory=BayesianConfig)


class SignalConfig(BaseModel):
    """Signal engine configuration."""
    
    combination_method: CombinationMethod = Field(default=CombinationMethod.EQUAL_WEIGHT)
    uncertainty_shrinkage_k: float = Field(default=1.0, ge=0)
    mu_clip_std: float = Field(default=3.0, gt=0)
    
    # Cross-sectional normalization
    cross_sectional_zscore: bool = Field(
        default=False,
        description="Z-score mu across assets before sending to optimizer."
    )
    zscore_preserve_scale: bool = Field(
        default=True,
        description="After z-scoring, rescale to match original mean absolute mu."
    )
    
    # Signal decay between rebalances
    signal_decay_enabled: bool = Field(
        default=False,
        description="Blend held weights toward equal-weight at skipped rebalance dates."
    )
    signal_decay_halflife_weeks: float = Field(
        default=8.0,
        gt=0,
        description="Half-life (weeks) for blending toward equal-weight when not rebalancing."
    )
    
    # Asset screening (drop low-conviction assets before optimization)
    asset_screen_enabled: bool = Field(
        default=False,
        description="Screen out low-conviction assets before optimization. "
                    "Screened assets get mu set to large negative so optimizer avoids them."
    )
    asset_screen_method: str = Field(
        default="below_median",
        description="Screening method: 'below_median' (drop below cross-sectional median mu), "
                    "'below_cash' (drop below CASH mu), 'bottom_k' (drop worst k assets)."
    )
    asset_screen_bottom_k: int = Field(
        default=3,
        ge=1,
        description="Number of worst assets to drop when method='bottom_k'."
    )
    asset_screen_min_assets: int = Field(
        default=4,
        ge=2,
        description="Minimum number of (non-CASH) assets to keep after screening."
    )

    # ForecastAggregator settings
    use_forecast_aggregator: bool = Field(
        default=True,
        description="Use ForecastAggregator for multi-model combination."
    )
    sigma_floor: float = Field(
        default=1e-3,
        gt=0,
        description="Minimum sigma floor for numerical stability."
    )


class ExposureGatingConfig(BaseModel):
    """
    Exposure gating configuration.
    
    When enabled, scales portfolio exposure based on aggregate forecast confidence.
    Low-confidence forecasts result in higher cash allocation.
    """
    
    enabled: bool = Field(
        default=False,
        description="Enable exposure gating based on forecast confidence."
    )
    low_threshold: float = Field(
        default=0.5,
        ge=0,
        description="Confidence score below which exposure is at minimum."
    )
    high_threshold: float = Field(
        default=2.0,
        gt=0,
        description="Confidence score above which exposure is at maximum (1.0)."
    )
    min_exposure: float = Field(
        default=0.3,
        ge=0,
        le=1.0,
        description="Minimum exposure when confidence is below low_threshold."
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        description="If set, use only top-k assets by score for confidence calculation."
    )


class AdaptiveRebalanceConfig(BaseModel):
    """
    Adaptive rebalancing configuration.
    
    Enables trigger-based rebalancing that responds to:
    - Regime changes (HMM state transitions)
    - Structural breaks (Wasserstein shift detection)
    - Trend reversals
    - Volatility spikes
    - Drawdown events
    """
    
    enabled: bool = Field(
        default=False,
        description="Enable adaptive rebalancing triggers."
    )
    
    # Scheduled rebalancing (fallback)
    max_interval_weeks: int = Field(
        default=4,
        ge=1,
        description="Maximum weeks between rebalances (force rebalance)."
    )
    min_interval_weeks: int = Field(
        default=1,
        ge=0,
        description="Minimum weeks between rebalances (cooldown)."
    )
    
    # Regime change triggers
    regime_change_enabled: bool = Field(
        default=True,
        description="Rebalance on regime changes."
    )
    regime_entropy_threshold: float = Field(
        default=0.8,
        ge=0,
        le=1.0,
        description="Regime entropy above which triggers rebalance."
    )
    
    # Structural break triggers
    structural_break_enabled: bool = Field(
        default=True,
        description="Rebalance on Wasserstein shift detection."
    )
    wasserstein_z_threshold: float = Field(
        default=2.0,
        ge=0,
        description="Z-score threshold for structural break."
    )
    
    # Trend detection
    trend_detection_enabled: bool = Field(
        default=True,
        description="Enable trend-based triggers."
    )
    trend_short_window: int = Field(
        default=4,
        ge=1,
        description="Short window for trend momentum."
    )
    trend_long_window: int = Field(
        default=12,
        ge=2,
        description="Long window for trend momentum."
    )
    trend_reversal_threshold: float = Field(
        default=0.7,
        ge=0,
        le=1.0,
        description="Minimum trend strength for reversal trigger."
    )
    
    # Volatility triggers
    volatility_trigger_enabled: bool = Field(
        default=True,
        description="Rebalance on volatility spikes."
    )
    volatility_spike_threshold: float = Field(
        default=1.5,
        ge=1.0,
        description="Vol ratio vs rolling avg to trigger."
    )
    volatility_lookback: int = Field(
        default=26,
        ge=4,
        description="Weeks for rolling volatility."
    )
    
    # Drawdown triggers
    drawdown_trigger_enabled: bool = Field(
        default=True,
        description="Rebalance on significant drawdowns."
    )
    drawdown_threshold: float = Field(
        default=-0.10,
        le=0,
        description="Drawdown level to trigger rebalance."
    )
    drawdown_lookback: int = Field(
        default=52,
        ge=4,
        description="Weeks for peak calculation."
    )
    
    # Portfolio drift triggers
    drift_trigger_enabled: bool = Field(
        default=True,
        description="Rebalance on portfolio drift."
    )
    drift_threshold: float = Field(
        default=0.15,
        ge=0,
        description="Total weight drift to trigger rebalance."
    )
    
    # Exposure gating integration
    crisis_exposure_min: float = Field(
        default=0.3,
        ge=0,
        le=1.0,
        description="Minimum exposure during crisis/drawdown."
    )
    trend_exposure_boost: float = Field(
        default=1.1,
        ge=1.0,
        le=1.5,
        description="Exposure multiplier during strong bullish trends."
    )
    neutral_exposure: float = Field(
        default=1.0,
        ge=0,
        le=1.0,
        description="Base exposure in neutral conditions."
    )


class ShrinkageConfig(BaseModel):
    """Covariance shrinkage configuration."""
    
    method: Literal["ledoit_wolf", "oas", "constant"] = "ledoit_wolf"
    target: Literal["identity", "constant_correlation"] = "constant_correlation"


class RiskConfig(BaseModel):
    """Risk estimation configuration."""
    
    covariance_method: CovarianceMethod = Field(default=CovarianceMethod.EWMA)
    ewma_halflife: int = Field(default=12, ge=1)
    shrinkage: ShrinkageConfig = Field(default_factory=ShrinkageConfig)
    min_history: int = Field(default=52, ge=10)


class ConstraintConfig(BaseModel):
    """Portfolio constraint configuration."""
    
    # Net exposure
    net_exposure: float = Field(default=1.0)
    
    # Gross leverage
    gross_leverage_max: float = Field(default=1.5, ge=1.0)
    
    # Position bounds
    long_short_enabled: bool = Field(default=False)
    weight_min: float = Field(default=0.0)
    weight_max: float = Field(default=0.6, le=1.0)
    weight_min_short: float = Field(default=-0.3)
    weight_max_long: float = Field(default=0.6)
    
    # Volatility
    volatility_target_annual: float = Field(default=0.10, gt=0, le=1.0)
    
    # Turnover
    turnover_max: float = Field(default=0.25, gt=0, le=2.0)
    
    # Scenario/drawdown
    scenario_floor: float = Field(default=-0.08, le=0)
    
    # Risk contribution
    risk_contribution_max: float = Field(default=0.45, gt=0, le=1.0)
    risk_contribution_enabled: bool = Field(default=False)
    
    # CVaR
    cvar_enabled: bool = Field(default=False)
    cvar_alpha: float = Field(default=0.05, gt=0, lt=1)
    cvar_max: float = Field(default=-0.05, le=0)
    
    # Asset-class group limits
    group_constraints_enabled: bool = Field(
        default=False,
        description="Enable asset-class group weight limits."
    )
    group_equity_tickers: list[str] = Field(
        default=["SPY", "QQQ", "VEA", "EEM", "IWM"],
        description="Tickers classified as equities."
    )
    group_equity_max: float = Field(
        default=0.65,
        ge=0,
        le=1.0,
        description="Max combined weight for equity group."
    )
    group_bond_tickers: list[str] = Field(
        default=["TLT", "IEF", "TIP"],
        description="Tickers classified as bonds."
    )
    group_bond_max: float = Field(
        default=0.55,
        ge=0,
        le=1.0,
        description="Max combined weight for bond group."
    )
    group_commodity_tickers: list[str] = Field(
        default=["GLD", "DBC"],
        description="Tickers classified as commodities."
    )
    group_commodity_max: float = Field(
        default=0.35,
        ge=0,
        le=1.0,
        description="Max combined weight for commodity group."
    )
    
    def get_weight_bounds(self) -> tuple[float, float]:
        """Return (min, max) weight bounds based on long_short setting."""
        if self.long_short_enabled:
            return (self.weight_min_short, self.weight_max_long)
        return (self.weight_min, self.weight_max)


class OptimizerConfig(BaseModel):
    """Portfolio optimizer configuration."""
    
    risk_aversion: float = Field(default=1.0, ge=0)
    transaction_cost_penalty: float = Field(default=0.001, ge=0)
    use_uncertainty_adjustment: bool = Field(default=True)
    use_robust_optimization: bool = Field(default=False)
    robust_kappa: float = Field(default=0.5, ge=0)
    solver: SolverType = Field(default=SolverType.ECOS)
    solver_verbose: bool = Field(default=False)
    solver_max_iters: int = Field(default=10000, ge=100)
    eps_abs: float = Field(default=1e-6, gt=0)
    eps_rel: float = Field(default=1e-6, gt=0)
    
    # Soft constraint slack penalties
    slack_penalty_turnover: float = Field(
        default=50.0,
        ge=0,
        description="Penalty for turnover constraint slack. Higher = prefer hard constraint.",
    )
    
    # Realized transaction cost deduction (for honest performance reporting)
    realized_slippage_bps: float = Field(
        default=3.0,
        ge=0,
        description="One-way slippage in bps deducted from realized returns per unit turnover."
    )


class ScenarioConfig(BaseModel):
    """Individual scenario configuration."""
    
    enabled: bool = True
    reference_asset: str | None = None
    n_worst_weeks: int = Field(default=10, ge=1)


class RepairConfig(BaseModel):
    """Stress test repair configuration."""
    
    enabled: bool = True
    method: Literal["proportional_scale", "max_drawdown_limit"] = "proportional_scale"
    max_iterations: int = Field(default=10, ge=1)
    scale_factor: float = Field(default=0.9, gt=0, lt=1)


class StressTestConfig(BaseModel):
    """Stress testing configuration."""
    
    scenarios: dict[str, ScenarioConfig] = Field(
        default_factory=lambda: {
            "equity_crash": ScenarioConfig(reference_asset="SPY"),
            "bond_crash": ScenarioConfig(reference_asset="TLT"),
            "inflation_shock": ScenarioConfig(),
        }
    )
    repair: RepairConfig = Field(default_factory=RepairConfig)


class SplitConfig(BaseModel):
    """
    Walk-forward data split configuration for BacktestEngineV2.
    
    At each rebalance date t, the data is split into:
    - train: [start, t - val_window_weeks - 1]
    - validation: [t - val_window_weeks, t - 1] (used for sigma calibration)
    - decision: use only info available as-of t for allocation [t, t+1]
    """
    
    # Training window configuration
    train_window_weeks: int | Literal["expanding"] = Field(
        default="expanding",
        description="Training window size in weeks, or 'expanding' for all available history."
    )
    
    # Validation window (for sigma calibration)
    val_window_weeks: int = Field(
        default=26,
        ge=4,
        description="Number of weeks for validation (sigma calibration)."
    )
    
    # Warmup period (minimum data before first rebalance)
    warmup_weeks: int = Field(
        default=52,
        ge=10,
        description="Minimum weeks of data before first rebalance."
    )
    
    # Rebalance frequency (pandas offset alias)
    rebalance_frequency: str = Field(
        default="W-FRI",
        description="Pandas frequency string for rebalance dates (e.g., 'W-FRI', 'W-MON')."
    )
    
    @field_validator("train_window_weeks")
    @classmethod
    def validate_train_window(cls, v: int | str) -> int | str:
        if isinstance(v, str):
            if v != "expanding":
                raise ValueError("train_window_weeks must be an int or 'expanding'")
            return v
        if v < 26:
            raise ValueError("train_window_weeks must be at least 26 weeks")
        return v


class CalibrationConfig(BaseModel):
    """Sigma calibration configuration."""
    
    enabled: bool = Field(
        default=True,
        description="Enable sigma calibration using validation residuals."
    )
    
    sigma_floor: float = Field(
        default=1e-3,
        gt=0,
        description="Minimum sigma after calibration."
    )
    
    sigma_cap: float = Field(
        default=0.10,
        gt=0,
        description="Maximum sigma after calibration."
    )
    
    method: Literal["rms_match", "std_match"] = Field(
        default="rms_match",
        description="Calibration method: 'rms_match' matches RMS residual to RMS sigma."
    )


class AgentsConfig(BaseModel):
    """Configuration for the agent orchestration layer.
    
    Agents are advisory-only: they analyze the current state and log
    recommendations but do NOT modify optimizer behavior directly.
    """
    
    enabled: bool = Field(
        default=False,
        description="Enable agent orchestration layer. Agents are advisory-only."
    )
    
    enabled_agents: list[str] = Field(
        default=["RegimeAgent", "ConstraintAdvisorAgent", "ModelWeightingAgent"],
        description="List of agent names to run. Order determines execution order."
    )
    
    fail_on_error: bool = Field(
        default=False,
        description="If True, raise exception when an agent fails. If False, log and continue."
    )
    
    timeout_ms: int = Field(
        default=5000,
        ge=100,
        description="Timeout in milliseconds per agent execution."
    )
    
    # LLM agent orchestration (optional, runs after rule-based agents)
    enable_llm_agents: bool = Field(
        default=False,
        description="Enable LLM-based multi-agent orchestrator (requires OPENAI_API_KEY)."
    )
    
    llm_provider: str = Field(
        default="openai",
        description="LLM provider for agent orchestration ('openai' or 'anthropic')."
    )
    
    enable_strategy_tuning: bool = Field(
        default=False,
        description="Enable strategy tuning LLM agent (requires backtest results)."
    )
    
    # Regime agent settings
    regime_spy_trend_window: int = Field(
        default=13,
        ge=4,
        description="Window (weeks) for SPY trend SMA used by RegimeAgent."
    )
    
    regime_vol_lookback: int = Field(
        default=26,
        ge=4,
        description="Lookback (weeks) for rolling volatility in RegimeAgent."
    )
    
    regime_crisis_drawdown_threshold: float = Field(
        default=-0.15,
        lt=0,
        description="Drawdown threshold to classify crisis regime."
    )
    
    # Constraint advisor settings
    constraint_vol_adjustment_range: tuple[float, float] = Field(
        default=(0.8, 1.2),
        description="(min, max) multiplier for leverage adjustment."
    )
    
    constraint_floor_adjustment_range: tuple[float, float] = Field(
        default=(0.8, 1.2),
        description="(min, max) multiplier for scenario floor adjustment."
    )


class EvaluationConfig(BaseModel):
    """Backtest and evaluation configuration."""
    
    # Legacy splits (for BacktestEngine v1 compatibility)
    train_ratio: float = Field(default=0.60, gt=0, lt=1)
    val_ratio: float = Field(default=0.20, gt=0, lt=1)
    test_ratio: float = Field(default=0.20, gt=0, lt=1)
    
    # Minimum periods
    min_train_periods: int = Field(default=52, ge=10)
    min_val_periods: int = Field(default=26, ge=5)
    min_test_periods: int = Field(default=26, ge=5)
    
    # Walk-forward
    window_type: WindowType = Field(default=WindowType.EXPANDING)
    rolling_window_weeks: int = Field(default=156, ge=52)
    
    # Rebalance
    rebalance_day: Literal["monday", "friday"] = "friday"
    
    # Retraining
    retrain_frequency: int = Field(default=4, ge=0)
    
    # Reproducibility
    random_seed: int = Field(default=42)
    
    # V2: Walk-forward split configuration
    split: SplitConfig = Field(default_factory=SplitConfig)
    
    # V2: Sigma calibration configuration
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    
    # V2: Decision trace for auditability
    enable_decision_trace: bool = Field(
        default=True,
        description="Enable per-rebalance decision trace logging."
    )
    
    # V2: Benchmark comparison
    enable_benchmarks: bool = Field(
        default=True,
        description="Run benchmark strategies for comparison."
    )
    
    # V2: Agent orchestration layer
    agents: AgentsConfig = Field(
        default_factory=AgentsConfig,
        description="Configuration for the agent orchestration layer."
    )
    
    @model_validator(mode="after")
    def validate_ratios_sum(self) -> "EvaluationConfig":
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 0.01:
            raise ValueError(f"Split ratios must sum to 1.0, got {total}")
        return self


class LoggingConfig(BaseModel):
    """Logging and artifact configuration."""
    
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    format: Literal["text", "json"] = "text"
    artifacts_dir: Path = Field(default=Path("artifacts"))
    save_weights_history: bool = True
    save_returns_history: bool = True
    save_model_reports: bool = True
    save_constraint_violations: bool = True
    report_format: list[Literal["json", "markdown"]] = ["json", "markdown"]


class RAGSettings(BaseModel):
    """RAG (Retrieval-Augmented Generation) configuration."""

    enabled: bool = Field(default=True, description="Master switch for RAG")
    enable_books: bool = Field(default=True, description="Enable books vectorstore retrieval")
    enable_decisions: bool = Field(default=True, description="Enable decision-trace retrieval")

    # Paths
    books_index_dir: Path = Field(
        default=Path(__file__).resolve().parents[3] / "agentic_ai_trader" / "db" / "vectorstore",
        description="Path to the LlamaIndex books vectorstore",
    )
    decision_store_dir: Path = Field(
        default=Path("data/rag/decisions"),
        description="Path to the ChromaDB decision store directory",
    )
    decision_collection_name: str = Field(
        default="decision_traces",
        description="ChromaDB collection name for decision traces",
    )

    # Embedding settings (must match the books index)
    embed_model: str = Field(default="text-embedding-3-large")
    embed_dimensions: int = Field(default=1536)

    # Retrieval parameters
    books_top_k: int = Field(default=4, ge=1, le=20)
    decisions_top_k: int = Field(default=3, ge=1, le=20)
    score_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    book_categories: list[str] | None = Field(
        default=None,
        description="Categories to include (null = all)",
    )

    def to_rag_config(self) -> Any:
        """Convert to the dataclass RAGConfig used by the RAG module."""
        from src.rag.config import RAGConfig
        return RAGConfig(
            books_index_dir=self.books_index_dir,
            decision_store_dir=self.decision_store_dir,
            decision_collection_name=self.decision_collection_name,
            embed_model=self.embed_model,
            embed_dimensions=self.embed_dimensions,
            books_top_k=self.books_top_k,
            decisions_top_k=self.decisions_top_k,
            score_threshold=self.score_threshold,
            book_categories=self.book_categories,
            enabled=self.enabled,
            enable_books=self.enable_books,
            enable_decisions=self.enable_decisions,
        )


# =============================================================================
# MAIN SETTINGS
# =============================================================================


class Settings(BaseModel):
    """Main settings container."""
    
    universe: UniverseConfig = Field(default_factory=UniverseConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    models: ModelConfig = Field(default_factory=ModelConfig)
    signals: SignalConfig = Field(default_factory=SignalConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    constraints: ConstraintConfig = Field(default_factory=ConstraintConfig)
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    stress_testing: StressTestConfig = Field(default_factory=StressTestConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    regime: RegimeConfig = Field(default_factory=RegimeConfig)
    exposure_gating: ExposureGatingConfig = Field(default_factory=ExposureGatingConfig)
    adaptive_rebalance: AdaptiveRebalanceConfig = Field(default_factory=AdaptiveRebalanceConfig)
    rag: RAGSettings = Field(default_factory=RAGSettings)
    
    @property
    def n_assets(self) -> int:
        """Number of assets in universe."""
        return len(self.universe.tickers)
    
    @property
    def weekly_vol_target(self) -> float:
        """Convert annualized vol target to weekly."""
        import numpy as np
        return self.constraints.volatility_target_annual / np.sqrt(52)


def load_config(config_path: str | Path) -> Settings:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to the YAML configuration file.
        
    Returns:
        Validated Settings object.
        
    Raises:
        FileNotFoundError: If config file doesn't exist.
        ValidationError: If config values are invalid.
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, "r") as f:
        config_dict = yaml.safe_load(f)
    
    return Settings(**config_dict)
