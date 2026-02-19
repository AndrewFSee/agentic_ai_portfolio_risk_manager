"""
Bayesian Online Changepoint Detection (BOCPD) Regime Detector.

Replaces HMM regime detection and Wasserstein shift detection with a single
BOCPD model that detects both regime states and structural breaks.

Based on Adams & MacKay (2007) with Normal-Inverse-Gamma conjugate prior.
The BOCPD model produces:
  - cp_prob: Changepoint probability → maps to structural break detection
  - erl: Expected run length → maps to regime classification
  - run_mean: Posterior mean → regime characterization
  - run_var: Posterior variance → volatility regime signal

Regime mapping (from ERL):
  - High ERL (stable):  risk_on (regime 0)
  - Medium ERL:         sideways (regime 1)
  - Low ERL:            risk_off (regime 2)
  - Very low ERL:       stress (regime 3)

Shift mapping (from cp_prob):
  - High cp_prob:       structural break detected
  - cp_prob magnitude:  shift severity (0-3)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger
from scipy.special import gammaln


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class BOCPDConfig:
    """
    Configuration for BOCPD regime detector.

    Parameters are tuned for WEEKLY return data (not daily).
    hazard = 1/26 means expected run length of ~26 weeks (~6 months).
    """

    # Hazard rate: 1/H is the expected run length in weeks
    hazard: float = 1.0 / 26.0  # ~6 months for weekly data

    # Dynamic hazard (volatility-adaptive)
    use_dynamic_hazard: bool = True
    hazard_min: float = 1.0 / 52.0   # ~1 year expected run length
    hazard_max: float = 1.0 / 8.0    # ~2 months expected run length
    hazard_vol_window: int = 4        # 4-week rolling vol (≈1 month)
    hazard_vol_z_window: int = 26     # 26-week z-score window (≈6 months)
    hazard_vol_scale: float = 1.0
    hazard_mapping: str = "sigmoid"   # "sigmoid", "linear", or "tanh"

    # Volatility-scaled input
    use_volatility_scaling: bool = True
    vol_scale_window: int = 4         # 4-week rolling vol for scaling
    vol_scale_floor: float = 1e-6

    # Normal-Inverse-Gamma prior
    mu0: float = 0.0       # Prior mean (centered on zero)
    kappa0: float = 0.1    # Weak prior on mean
    alpha0: float = 2.0    # Shape > 1 for defined variance
    beta0: float = 2.0     # Rate; E[var] = beta0/(alpha0-1) = 2.0

    # Regime classification thresholds (based on ERL)
    erl_stress: float = 4.0      # ERL below this → stress
    erl_risk_off: float = 8.0    # ERL below this → risk_off
    erl_sideways: float = 16.0   # ERL below this → sideways
    # ERL above sideways → risk_on

    # Shift detection thresholds (based on cp_prob)
    cp_shift_mild: float = 0.10      # cp_prob above this → mild shift
    cp_shift_moderate: float = 0.25  # cp_prob above this → moderate shift
    cp_shift_severe: float = 0.50    # cp_prob above this → severe shift

    # Risk adjustment factors (per severity)
    mild_adjustment: float = 0.95
    moderate_adjustment: float = 0.85
    severe_adjustment: float = 0.70

    # Vol scale per regime
    risk_on_vol_scale: float = 1.0
    sideways_vol_scale: float = 0.95
    risk_off_vol_scale: float = 0.75
    stress_vol_scale: float = 0.55

    # Shrinkage
    high_entropy_shrinkage: float = 1.2

    # Run length truncation for memory efficiency
    max_run_length: int = 200


# ---------------------------------------------------------------------------
# Core BOCPD Model
# ---------------------------------------------------------------------------

class BOCPDModel:
    """
    Bayesian Online Changepoint Detection with Normal-Inverse-Gamma prior.

    Maintains a run length distribution at each time step, where run length
    r_t represents the number of observations since the last changepoint.
    """

    def __init__(self, config: BOCPDConfig) -> None:
        self.config = config
        self.reset()

    def reset(self) -> None:
        """Reset model state for a new sequence."""
        self.run_length_probs = np.array([1.0])
        self.run_length_values = np.array([0], dtype=np.int64)
        self.posterior_params = np.array([[
            self.config.mu0,
            self.config.kappa0,
            self.config.alpha0,
            self.config.beta0,
        ]])
        self.t = 0
        self.observations: list[float] = []

    def _hazard(
        self, r: np.ndarray, hazard_override: Optional[float] = None
    ) -> np.ndarray:
        """Constant hazard rate P(r_t=0 | r_{t-1}=r)."""
        h = self.config.hazard if hazard_override is None else hazard_override
        return np.full_like(r, h, dtype=np.float64)

    def _student_t_log_pdf(
        self,
        x: float,
        mu: np.ndarray,
        kappa: np.ndarray,
        alpha: np.ndarray,
        beta: np.ndarray,
    ) -> np.ndarray:
        """Log predictive probability under Student-t distribution."""
        df = 2 * alpha
        scale = np.sqrt(beta * (kappa + 1) / (kappa * alpha))
        z = (x - mu) / scale
        log_pdf = (
            gammaln((df + 1) / 2) - gammaln(df / 2)
            - 0.5 * np.log(np.pi * df)
            - np.log(scale)
            - ((df + 1) / 2) * np.log(1 + z**2 / df)
        )
        return log_pdf

    def _update_posterior(
        self,
        x: float,
        mu: np.ndarray,
        kappa: np.ndarray,
        alpha: np.ndarray,
        beta: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Update NIG posterior with new observation."""
        kappa_new = kappa + 1
        mu_new = (kappa * mu + x) / kappa_new
        alpha_new = alpha + 0.5
        beta_new = beta + kappa * (x - mu) ** 2 / (2 * kappa_new)
        return mu_new, kappa_new, alpha_new, beta_new

    def update(
        self, x: float, hazard_override: Optional[float] = None
    ) -> Tuple[float, float, float, float]:
        """
        Process a new observation and update run length distribution.

        Returns:
            (cp_prob, erl, run_mean, run_var)
        """
        self.t += 1
        self.observations.append(x)

        n_hyp = len(self.run_length_probs)
        mu = self.posterior_params[:, 0]
        kappa = self.posterior_params[:, 1]
        alpha = self.posterior_params[:, 2]
        beta = self.posterior_params[:, 3]

        # Predictive probabilities
        log_pred = self._student_t_log_pdf(x, mu, kappa, alpha, beta)
        pred = np.exp(log_pred - np.max(log_pred))

        H = self._hazard(self.run_length_values, hazard_override=hazard_override)

        # Growth and changepoint probabilities
        growth = self.run_length_probs * pred * (1 - H)
        cp_unnorm = np.sum(self.run_length_probs * pred * H)

        new_probs = np.zeros(n_hyp + 1)
        new_probs[0] = cp_unnorm
        new_probs[1:] = growth

        total = np.sum(new_probs)
        if total > 0:
            new_probs /= total
        else:
            new_probs = np.zeros_like(new_probs)
            new_probs[0] = 1.0

        self.run_length_probs = new_probs
        self.run_length_values = np.concatenate([
            np.array([0], dtype=np.int64),
            self.run_length_values + 1,
        ])

        # Update posterior
        mu_new, kappa_new, alpha_new, beta_new = self._update_posterior(
            x, mu, kappa, alpha, beta
        )
        new_posterior = np.zeros((n_hyp + 1, 4))
        new_posterior[0] = [
            self.config.mu0, self.config.kappa0,
            self.config.alpha0, self.config.beta0,
        ]
        new_posterior[1:, 0] = mu_new
        new_posterior[1:, 1] = kappa_new
        new_posterior[1:, 2] = alpha_new
        new_posterior[1:, 3] = beta_new
        self.posterior_params = new_posterior

        # Expected run length
        erl = float(np.sum(self.run_length_values * self.run_length_probs))

        # MAP run length posterior estimates
        map_idx = int(np.argmax(self.run_length_probs))
        run_mean = float(self.posterior_params[map_idx, 0])
        map_alpha = self.posterior_params[map_idx, 2]
        map_beta = self.posterior_params[map_idx, 3]
        run_var = float(map_beta / (map_alpha - 1)) if map_alpha > 1 else float("inf")

        cp_prob = float(self.run_length_probs[0])
        return cp_prob, erl, run_mean, run_var

    def _truncate(self) -> None:
        """Truncate run length distribution for memory efficiency."""
        max_rl = self.config.max_run_length
        if len(self.run_length_probs) > max_rl:
            top_idx = np.argsort(self.run_length_probs)[-max_rl:]
            top_idx.sort()
            self.run_length_probs = self.run_length_probs[top_idx]
            self.run_length_probs /= self.run_length_probs.sum()
            self.posterior_params = self.posterior_params[top_idx]
            self.run_length_values = self.run_length_values[top_idx]


# ---------------------------------------------------------------------------
# Output dataclasses (drop-in compatible with RegimeOutput / ShiftOutput)
# ---------------------------------------------------------------------------

@dataclass
class BOCPDRegimeOutput:
    """
    BOCPD regime output — drop-in replacement for RegimeOutput.

    Provides the same interface consumed by RegimeAwareAggregator
    and AdaptiveRebalanceController.
    """
    date: pd.Timestamp
    regime_id: int
    regime_label: str
    regime_probabilities: dict[int, float]
    regime_entropy: float
    regime_persistence: float
    vol_scale: float
    shrinkage_scale: float
    model_converged: bool
    n_observations: int
    # Extra BOCPD-specific fields
    erl: float = 0.0
    cp_prob: float = 0.0
    run_mean: float = 0.0
    run_var: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "regime_id": self.regime_id,
            "regime_label": self.regime_label,
            "regime_entropy": self.regime_entropy,
            "regime_persistence": self.regime_persistence,
            "regime_vol_scale": self.vol_scale,
            "regime_shrinkage_scale": self.shrinkage_scale,
            "regime_converged": self.model_converged,
            "bocpd_erl": self.erl,
            "bocpd_cp_prob": self.cp_prob,
            "bocpd_run_mean": self.run_mean,
            "bocpd_run_var": self.run_var,
            **{f"regime_prob_{k}": v for k, v in self.regime_probabilities.items()},
        }


@dataclass
class BOCPDShiftOutput:
    """
    BOCPD shift output — drop-in replacement for ShiftOutput.

    Replaces Wasserstein distance detection with BOCPD changepoint
    probability-based structural break detection.
    """
    date: pd.Timestamp
    wasserstein_distance: float  # Repurposed: cp_prob raw value
    wasserstein_z_score: float   # Repurposed: cp_prob z-score
    shift_detected: bool
    shift_severity: int  # 0-3
    vol_ratio: float
    mean_shift: float
    skew_shift: float
    risk_adjustment: float
    # Extra BOCPD fields
    cp_prob: float = 0.0
    erl: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "wasserstein_distance": self.wasserstein_distance,
            "wasserstein_z_score": self.wasserstein_z_score,
            "shift_detected": self.shift_detected,
            "shift_severity": self.shift_severity,
            "shift_vol_ratio": self.vol_ratio,
            "shift_mean_diff": self.mean_shift,
            "shift_skew_diff": self.skew_shift,
            "shift_risk_adjustment": self.risk_adjustment,
            "bocpd_cp_prob": self.cp_prob,
            "bocpd_erl": self.erl,
        }


# ---------------------------------------------------------------------------
# Main Detector
# ---------------------------------------------------------------------------

class BOCPDDetector:
    """
    BOCPD-based regime and shift detector.

    Replaces both HMMRegimeDetector and WassersteinShiftDetector with a
    single BOCPD model that produces:
    - Regime classification (from ERL) → BOCPDRegimeOutput
    - Shift detection (from cp_prob) → BOCPDShiftOutput

    The BOCPD model runs incrementally: it processes the entire history
    on first call, then incrementally updates on subsequent calls.

    Usage:
        detector = BOCPDDetector(config)
        regime_out, shift_out = detector.detect(returns_series, as_of_date)
        regime_state = regime_out.to_dict()
        shift_state = shift_out.to_dict()
    """

    REGIME_LABELS = {
        0: "risk_on",
        1: "sideways",
        2: "risk_off",
        3: "stress",
    }

    def __init__(self, config: BOCPDConfig | None = None) -> None:
        self.config = config or BOCPDConfig()
        self._model = BOCPDModel(self.config)
        self._last_processed_idx: int = 0
        self._results: dict[str, list[float]] = {
            "cp_prob": [], "erl": [], "run_mean": [], "run_var": [],
        }
        self._dates: list[pd.Timestamp] = []
        self._cp_prob_history: list[float] = []
        self._erl_history: list[float] = []
        self._hazard_series: pd.Series | None = None
        self._prepared_series: pd.Series | None = None
        logger.info(
            f"BOCPDDetector initialized: hazard={self.config.hazard:.4f}, "
            f"dynamic_hazard={self.config.use_dynamic_hazard}"
        )

    def reset(self) -> None:
        """Reset detector state."""
        self._model.reset()
        self._last_processed_idx = 0
        self._results = {
            "cp_prob": [], "erl": [], "run_mean": [], "run_var": [],
        }
        self._dates = []
        self._cp_prob_history = []
        self._erl_history = []
        self._hazard_series = None
        self._prepared_series = None

    def _prepare_series(self, returns: pd.Series) -> pd.Series:
        """Prepare input series with optional volatility scaling."""
        x = returns.dropna()

        if self.config.use_volatility_scaling and len(x) > self.config.vol_scale_window:
            rolling_vol = x.rolling(window=self.config.vol_scale_window).std()
            rolling_vol = rolling_vol.clip(lower=self.config.vol_scale_floor)
            x = x / rolling_vol
            x = x.dropna()

        return x

    def _compute_dynamic_hazard(self, x: pd.Series) -> pd.Series:
        """Compute volatility-adaptive hazard series."""
        if not self.config.use_dynamic_hazard:
            return pd.Series(self.config.hazard, index=x.index)

        vol = x.rolling(window=self.config.hazard_vol_window).std()
        vol_mean = vol.rolling(window=self.config.hazard_vol_z_window).mean()
        vol_std = vol.rolling(window=self.config.hazard_vol_z_window).std()
        vol_z = ((vol - vol_mean) / vol_std).clip(-3, 3) * self.config.hazard_vol_scale

        if self.config.hazard_mapping == "linear":
            scaled = (vol_z + 3) / 6
        elif self.config.hazard_mapping == "tanh":
            scaled = (np.tanh(vol_z) + 1) / 2
        else:  # sigmoid
            scaled = 1 / (1 + np.exp(-vol_z))

        hazard = self.config.hazard_min + (
            self.config.hazard_max - self.config.hazard_min
        ) * scaled
        hazard = hazard.fillna(self.config.hazard)
        return hazard

    def _run_bocpd(self, x: pd.Series, as_of: pd.Timestamp) -> None:
        """
        Run BOCPD up to as_of date, incrementally processing new observations.

        On first call, processes entire history. On subsequent calls, only
        processes new observations since last call.
        """
        x_filtered = x.loc[x.index <= as_of]

        if len(x_filtered) == 0:
            return

        # If the series has changed (e.g., different lookback), reset
        if self._prepared_series is not None:
            if len(x_filtered) < self._last_processed_idx:
                self.reset()

        # Prepare series if needed
        if self._prepared_series is None or len(x_filtered) > len(self._prepared_series):
            self._prepared_series = self._prepare_series(x_filtered)
            self._hazard_series = self._compute_dynamic_hazard(self._prepared_series)
            # If we had previous state and the series grew, we need to compute
            # only the new portion
            if self._last_processed_idx > 0:
                # Check alignment — if misaligned, reset
                if (
                    len(self._dates) > 0
                    and len(self._prepared_series) > 0
                    and self._dates[-1] not in self._prepared_series.index
                ):
                    self.reset()
                    self._prepared_series = self._prepare_series(x_filtered)
                    self._hazard_series = self._compute_dynamic_hazard(
                        self._prepared_series
                    )

        prepared = self._prepared_series
        hazard_s = self._hazard_series

        # Process new observations
        start_idx = self._last_processed_idx
        for i in range(start_idx, len(prepared)):
            date = prepared.index[i]
            value = float(prepared.iloc[i])

            hazard_override = None
            if hazard_s is not None:
                h = hazard_s.iloc[i]
                hazard_override = float(h) if not pd.isna(h) else None

            cp_prob, erl, run_mean, run_var = self._model.update(
                value, hazard_override=hazard_override
            )

            self._results["cp_prob"].append(cp_prob)
            self._results["erl"].append(erl)
            self._results["run_mean"].append(run_mean)
            self._results["run_var"].append(run_var)
            self._dates.append(date)
            self._cp_prob_history.append(cp_prob)
            self._erl_history.append(erl)

            # Truncate for memory
            self._model._truncate()

        self._last_processed_idx = len(prepared)

    def _classify_regime(self, erl: float) -> int:
        """Classify regime from expected run length."""
        if erl < self.config.erl_stress:
            return 3  # stress
        elif erl < self.config.erl_risk_off:
            return 2  # risk_off
        elif erl < self.config.erl_sideways:
            return 1  # sideways
        else:
            return 0  # risk_on

    def _compute_regime_entropy(self, cp_prob: float, erl: float) -> float:
        """
        Compute regime uncertainty as entropy-like measure in [0, 1].

        High cp_prob or low ERL = high uncertainty.
        """
        # cp_prob contribution (0 to 1)
        cp_entropy = min(1.0, cp_prob * 5)  # Scale cp_prob (typically 0-0.2) to 0-1

        # ERL contribution: low ERL = high uncertainty
        erl_entropy = max(0.0, 1.0 - erl / max(self.config.erl_sideways, 1.0))

        # Combine with more weight on ERL
        entropy = 0.3 * cp_entropy + 0.7 * erl_entropy
        return float(np.clip(entropy, 0.0, 1.0))

    def _get_vol_scale(self, regime_id: int) -> float:
        """Get volatility scale factor for regime."""
        scales = {
            0: self.config.risk_on_vol_scale,
            1: self.config.sideways_vol_scale,
            2: self.config.risk_off_vol_scale,
            3: self.config.stress_vol_scale,
        }
        return scales.get(regime_id, 1.0)

    def _get_shrinkage_scale(self, entropy: float) -> float:
        """Get forecast shrinkage scale based on entropy."""
        if entropy > 0.6:
            return self.config.high_entropy_shrinkage
        return 1.0

    def _compute_regime_probabilities(self, erl: float) -> dict[int, float]:
        """
        Compute approximate regime probabilities from ERL.

        Uses a soft mapping: ERL distance to each threshold determines
        relative probability of each regime.
        """
        thresholds = [
            self.config.erl_stress,
            self.config.erl_risk_off,
            self.config.erl_sideways,
        ]

        # Compute distance-based scores
        scores = np.zeros(4)
        if erl < thresholds[0]:
            scores[3] = 1.0  # stress
        elif erl < thresholds[1]:
            frac = (erl - thresholds[0]) / max(thresholds[1] - thresholds[0], 1)
            scores[3] = 1 - frac
            scores[2] = frac
        elif erl < thresholds[2]:
            frac = (erl - thresholds[1]) / max(thresholds[2] - thresholds[1], 1)
            scores[2] = 1 - frac
            scores[1] = frac
        else:
            # Above sideways threshold: mostly risk_on, some sideways
            excess = (erl - thresholds[2]) / max(thresholds[2], 1)
            scores[0] = min(1.0, 0.5 + excess * 0.5)
            scores[1] = 1 - scores[0]

        # Normalize
        total = scores.sum()
        if total > 0:
            scores /= total

        return {i: float(scores[i]) for i in range(4)}

    def _classify_shift(
        self, cp_prob: float
    ) -> Tuple[bool, int, float]:
        """
        Classify structural break from changepoint probability.

        Returns:
            (shift_detected, severity, risk_adjustment)
        """
        if cp_prob >= self.config.cp_shift_severe:
            return True, 3, self.config.severe_adjustment
        elif cp_prob >= self.config.cp_shift_moderate:
            return True, 2, self.config.moderate_adjustment
        elif cp_prob >= self.config.cp_shift_mild:
            return True, 1, self.config.mild_adjustment
        else:
            return False, 0, 1.0

    def _compute_cp_z_score(self) -> float:
        """Compute z-score of current cp_prob vs history."""
        if len(self._cp_prob_history) < 10:
            return 0.0
        recent = self._cp_prob_history[-1]
        hist = np.array(self._cp_prob_history[:-1])
        mu = hist.mean()
        sigma = hist.std()
        if sigma < 1e-10:
            return 0.0
        return float((recent - mu) / sigma)

    def detect(
        self,
        returns: pd.DataFrame | pd.Series,
        as_of: pd.Timestamp,
    ) -> Tuple[BOCPDRegimeOutput, BOCPDShiftOutput]:
        """
        Run BOCPD and produce regime + shift outputs.

        This is the main entry point. Returns both regime and shift outputs
        which are drop-in compatible with RegimeOutput and ShiftOutput.

        Args:
            returns: Weekly returns (Series or multi-asset DataFrame).
            as_of: Date to detect regime for (only data <= this used).

        Returns:
            Tuple of (BOCPDRegimeOutput, BOCPDShiftOutput)
        """
        # Convert DataFrame to mean series if needed
        if isinstance(returns, pd.DataFrame):
            returns_series = returns.mean(axis=1)
        else:
            returns_series = returns

        # Filter to as_of
        returns_filtered = returns_series.loc[returns_series.index <= as_of].dropna()

        if len(returns_filtered) < 10:
            # Insufficient data — return safe defaults
            regime_out = BOCPDRegimeOutput(
                date=as_of, regime_id=0, regime_label="risk_on",
                regime_probabilities={0: 1.0, 1: 0.0, 2: 0.0, 3: 0.0},
                regime_entropy=0.0, regime_persistence=1.0,
                vol_scale=1.0, shrinkage_scale=1.0,
                model_converged=False, n_observations=len(returns_filtered),
            )
            shift_out = BOCPDShiftOutput(
                date=as_of, wasserstein_distance=0.0, wasserstein_z_score=0.0,
                shift_detected=False, shift_severity=0,
                vol_ratio=1.0, mean_shift=0.0, skew_shift=0.0,
                risk_adjustment=1.0,
            )
            return regime_out, shift_out

        # Run BOCPD incrementally
        self._run_bocpd(returns_filtered, as_of)

        if len(self._results["cp_prob"]) == 0:
            # No results (shouldn't happen but defensive)
            return self._default_outputs(as_of, len(returns_filtered))

        # Get latest values
        cp_prob = self._results["cp_prob"][-1]
        erl = self._results["erl"][-1]
        run_mean = self._results["run_mean"][-1]
        run_var = self._results["run_var"][-1]

        # --- Regime output ---
        regime_id = self._classify_regime(erl)
        regime_label = self.REGIME_LABELS[regime_id]
        entropy = self._compute_regime_entropy(cp_prob, erl)
        persistence = 1.0 - cp_prob
        vol_scale = self._get_vol_scale(regime_id)
        shrinkage_scale = self._get_shrinkage_scale(entropy)
        regime_probs = self._compute_regime_probabilities(erl)

        regime_out = BOCPDRegimeOutput(
            date=as_of,
            regime_id=regime_id,
            regime_label=regime_label,
            regime_probabilities=regime_probs,
            regime_entropy=entropy,
            regime_persistence=persistence,
            vol_scale=vol_scale,
            shrinkage_scale=shrinkage_scale,
            model_converged=True,
            n_observations=len(returns_filtered),
            erl=erl,
            cp_prob=cp_prob,
            run_mean=run_mean,
            run_var=run_var,
        )

        # --- Shift output ---
        shift_detected, severity, risk_adj = self._classify_shift(cp_prob)
        cp_z = self._compute_cp_z_score()

        # vol_ratio: use run_var relative to its history
        if len(self._results["run_var"]) >= 10:
            recent_var = run_var
            hist_var = np.mean(self._results["run_var"][-26:])
            vol_ratio = float(recent_var / max(hist_var, 1e-10))
        else:
            vol_ratio = 1.0

        shift_out = BOCPDShiftOutput(
            date=as_of,
            wasserstein_distance=cp_prob,  # Repurposed: raw cp_prob
            wasserstein_z_score=cp_z,      # cp_prob z-score
            shift_detected=shift_detected,
            shift_severity=severity,
            vol_ratio=vol_ratio,
            mean_shift=run_mean,
            skew_shift=0.0,  # Not applicable for BOCPD
            risk_adjustment=risk_adj,
            cp_prob=cp_prob,
            erl=erl,
        )

        logger.debug(
            f"BOCPD at {as_of.date()}: regime={regime_label} (ERL={erl:.1f}), "
            f"cp_prob={cp_prob:.4f}, shift={'YES' if shift_detected else 'no'} "
            f"(sev={severity})"
        )

        return regime_out, shift_out

    def detect_regime(
        self,
        returns: pd.DataFrame | pd.Series,
        as_of: pd.Timestamp,
    ) -> BOCPDRegimeOutput:
        """Convenience: detect and return only regime output."""
        regime_out, _ = self.detect(returns, as_of)
        return regime_out

    def detect_shift(
        self,
        returns: pd.DataFrame | pd.Series,
        as_of: pd.Timestamp,
    ) -> BOCPDShiftOutput:
        """Convenience: detect and return only shift output."""
        _, shift_out = self.detect(returns, as_of)
        return shift_out

    def get_bocpd_features(self, as_of: pd.Timestamp | None = None) -> dict[str, float]:
        """
        Get current BOCPD feature values for use as model features.

        Returns dict with:
            bocpd_cp_prob: Changepoint probability
            bocpd_erl: Expected run length
            bocpd_erl_norm: Normalized ERL (0-1 scale)
            bocpd_run_mean: Posterior mean
            bocpd_run_var: Posterior variance
            bocpd_regime_id: Current regime classification
            bocpd_entropy: Regime uncertainty
        """
        if len(self._results["cp_prob"]) == 0:
            return {
                "bocpd_cp_prob": 0.0,
                "bocpd_erl": 26.0,
                "bocpd_erl_norm": 1.0,
                "bocpd_run_mean": 0.0,
                "bocpd_run_var": 0.0,
                "bocpd_regime_id": 0,
                "bocpd_entropy": 0.0,
            }

        cp_prob = self._results["cp_prob"][-1]
        erl = self._results["erl"][-1]
        run_mean = self._results["run_mean"][-1]
        run_var = self._results["run_var"][-1]
        regime_id = self._classify_regime(erl)
        entropy = self._compute_regime_entropy(cp_prob, erl)

        # Normalize ERL to [0, 1] using sigmoid-like transform
        erl_max = self.config.erl_sideways * 2
        erl_norm = float(np.clip(erl / erl_max, 0.0, 1.0))

        return {
            "bocpd_cp_prob": cp_prob,
            "bocpd_erl": erl,
            "bocpd_erl_norm": erl_norm,
            "bocpd_run_mean": run_mean,
            "bocpd_run_var": min(run_var, 100.0),  # Cap extreme values
            "bocpd_regime_id": float(regime_id),
            "bocpd_entropy": entropy,
        }

    def get_full_results(self) -> pd.DataFrame:
        """Get full BOCPD results as DataFrame."""
        if len(self._dates) == 0:
            return pd.DataFrame(
                columns=["cp_prob", "erl", "run_mean", "run_var"]
            )
        return pd.DataFrame(self._results, index=pd.DatetimeIndex(self._dates))

    def _default_outputs(
        self, as_of: pd.Timestamp, n_obs: int
    ) -> Tuple[BOCPDRegimeOutput, BOCPDShiftOutput]:
        """Return safe default outputs."""
        regime_out = BOCPDRegimeOutput(
            date=as_of, regime_id=0, regime_label="risk_on",
            regime_probabilities={0: 1.0, 1: 0.0, 2: 0.0, 3: 0.0},
            regime_entropy=0.0, regime_persistence=1.0,
            vol_scale=1.0, shrinkage_scale=1.0,
            model_converged=False, n_observations=n_obs,
        )
        shift_out = BOCPDShiftOutput(
            date=as_of, wasserstein_distance=0.0, wasserstein_z_score=0.0,
            shift_detected=False, shift_severity=0,
            vol_ratio=1.0, mean_shift=0.0, skew_shift=0.0,
            risk_adjustment=1.0,
        )
        return regime_out, shift_out


def run_bocpd_on_series(
    returns: pd.Series,
    config: BOCPDConfig | None = None,
) -> pd.DataFrame:
    """
    Run BOCPD on a return series and return full results DataFrame.

    Convenience function for feature engineering. Runs BOCPD on the
    entire series and returns a DataFrame with columns:
    cp_prob, erl, run_mean, run_var, erl_norm, regime_id, entropy.
    """
    config = config or BOCPDConfig()
    detector = BOCPDDetector(config)

    # Process all observations
    detector._run_bocpd(returns.dropna(), returns.index[-1])

    df = detector.get_full_results()
    if len(df) == 0:
        return pd.DataFrame(
            columns=["cp_prob", "erl", "run_mean", "run_var",
                      "erl_norm", "regime_id", "entropy"],
            index=returns.index,
        )

    # Add derived features
    erl_max = config.erl_sideways * 2
    df["erl_norm"] = (df["erl"] / erl_max).clip(0, 1)
    df["regime_id"] = df["erl"].apply(detector._classify_regime)
    df["entropy"] = [
        detector._compute_regime_entropy(cp, erl)
        for cp, erl in zip(df["cp_prob"], df["erl"])
    ]

    # Reindex to original index (NaN for warmup periods)
    df = df.reindex(returns.index)

    return df
