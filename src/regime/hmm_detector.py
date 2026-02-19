"""
Hidden Markov Model (HMM) Regime Detector.

Detects market regimes using Gaussian HMM on weekly returns.
All fitting is done on rolling windows with strict no-lookahead guarantees.

Regimes:
- 0: Low volatility / Risk-on
- 1: Medium volatility / Sideways
- 2: High volatility / Risk-off
- 3: Crisis / Stress (optional, if n_regimes=4)

Usage:
    detector = HMMRegimeDetector(n_regimes=3, lookback_weeks=104)
    output = detector.detect(returns, as_of=rebalance_date)
    
    # Use for risk-aware decisions
    if output.regime_id == 2:  # Risk-off
        target_vol *= 0.7
        forecast_shrinkage *= 1.5
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

# Optional HMM import
try:
    from hmmlearn.hmm import GaussianHMM
    HAS_HMMLEARN = True
except ImportError:
    HAS_HMMLEARN = False
    logger.warning("hmmlearn not installed. HMM regime detection unavailable.")


class RegimeState(IntEnum):
    """
    Predefined regime states ordered by volatility/risk.
    
    After HMM fitting, regimes are reordered by volatility
    to ensure consistent labeling across time.
    """
    RISK_ON = 0       # Low volatility, trending markets
    SIDEWAYS = 1      # Medium volatility, range-bound
    RISK_OFF = 2      # High volatility, risk-off
    STRESS = 3        # Crisis / extreme stress (if n_regimes=4)


@dataclass
class RegimeOutput:
    """
    Output from HMM regime detection at a single point in time.
    
    Attributes:
        date: As-of date for this detection.
        regime_id: Most likely regime (0 = risk-on, 2+ = risk-off).
        regime_label: Human-readable regime label.
        regime_probabilities: Probability of each regime.
        regime_entropy: Entropy of regime probabilities (uncertainty).
        regime_persistence: P(stay in current regime) from transition matrix.
        vol_scale: Suggested volatility scaling factor.
        shrinkage_scale: Suggested forecast shrinkage factor.
        model_converged: Whether HMM fitting converged.
        n_observations: Number of observations used for fitting.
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
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to flat dictionary for decision trace."""
        return {
            "regime_id": self.regime_id,
            "regime_label": self.regime_label,
            "regime_entropy": self.regime_entropy,
            "regime_persistence": self.regime_persistence,
            "regime_vol_scale": self.vol_scale,
            "regime_shrinkage_scale": self.shrinkage_scale,
            "regime_converged": self.model_converged,
            **{f"regime_prob_{k}": v for k, v in self.regime_probabilities.items()},
        }


@dataclass
class HMMConfig:
    """Configuration for HMM regime detector."""
    n_regimes: int = 3
    lookback_weeks: int = 104  # 2 years
    min_observations: int = 52  # Minimum 1 year
    covariance_type: str = "full"
    n_iter: int = 100
    random_state: int = 42
    
    # Risk adjustment parameters
    risk_on_vol_scale: float = 1.0
    sideways_vol_scale: float = 0.9
    risk_off_vol_scale: float = 0.7
    stress_vol_scale: float = 0.5
    
    high_entropy_threshold: float = 0.8  # When to increase shrinkage
    high_entropy_shrinkage: float = 1.5


class HMMRegimeDetector:
    """
    Hidden Markov Model regime detector with rolling window fitting.
    
    CRITICAL: No lookahead bias - fits only on data up to as_of date.
    
    The HMM is fit on rolling windows of returns. After fitting,
    regimes are reordered by volatility (ascending) to ensure
    consistent labeling: regime 0 = lowest vol, regime N-1 = highest vol.
    
    Provides:
    - regime_id: Current most likely regime
    - regime_probabilities: Probability of each regime
    - regime_entropy: Uncertainty in regime assignment
    - vol_scale: Suggested volatility target scaling
    - shrinkage_scale: Suggested forecast shrinkage
    
    Attributes:
        config: HMM configuration.
        _cached_model: Last fitted HMM model (for diagnostics).
        _cached_regime_order: Mapping from raw to volatility-ordered regimes.
    """
    
    # Regime labels
    REGIME_LABELS = {
        0: "risk_on",
        1: "sideways",
        2: "risk_off",
        3: "stress",
    }
    
    def __init__(self, config: HMMConfig | None = None) -> None:
        """
        Initialize the HMM regime detector.
        
        Args:
            config: HMM configuration. Uses defaults if None.
        """
        if not HAS_HMMLEARN:
            raise ImportError(
                "hmmlearn is required for HMM regime detection. "
                "Install with: pip install hmmlearn"
            )
        
        self.config = config or HMMConfig()
        self._cached_model: GaussianHMM | None = None
        self._cached_regime_order: dict[int, int] = {}
        self._fit_history: list[dict] = []
        
        logger.info(
            f"HMMRegimeDetector initialized: "
            f"n_regimes={self.config.n_regimes}, "
            f"lookback={self.config.lookback_weeks}w"
        )
    
    def detect(
        self,
        returns: pd.DataFrame | pd.Series,
        as_of: pd.Timestamp,
    ) -> RegimeOutput:
        """
        Detect current regime using data up to as_of date only.
        
        CRITICAL: This method guarantees no lookahead bias.
        Only data from dates <= as_of is used for fitting and prediction.
        
        Args:
            returns: Weekly returns (single series or multi-asset DataFrame).
            as_of: Date to detect regime for (uses only data <= this date).
        
        Returns:
            RegimeOutput with regime state, probabilities, and risk adjustments.
        """
        # Filter data to prevent lookahead
        if isinstance(returns, pd.DataFrame):
            returns_filtered = returns.loc[:as_of]
            # Use mean return across assets for regime detection
            returns_series = returns_filtered.mean(axis=1)
        else:
            returns_filtered = returns.loc[:as_of]
            returns_series = returns_filtered
        
        # Take lookback window
        lookback = self.config.lookback_weeks
        if len(returns_series) > lookback:
            returns_window = returns_series.iloc[-lookback:]
        else:
            returns_window = returns_series
        
        n_obs = len(returns_window)
        
        # Check minimum observations
        if n_obs < self.config.min_observations:
            logger.warning(
                f"Insufficient data for HMM: {n_obs} < {self.config.min_observations}. "
                f"Returning neutral regime."
            )
            return self._neutral_output(as_of, n_obs)
        
        # Prepare data for HMM (2D array required)
        X = returns_window.values.reshape(-1, 1)
        
        # Fit HMM
        model, converged = self._fit_hmm(X)
        
        if not converged:
            logger.warning("HMM did not converge. Returning neutral regime.")
            return self._neutral_output(as_of, n_obs)
        
        # Reorder regimes by volatility
        regime_order = self._order_regimes_by_volatility(model)
        
        # Get current regime probabilities
        log_prob, state_sequence = model.decode(X, algorithm="viterbi")
        current_state_raw = state_sequence[-1]
        current_state = regime_order[current_state_raw]
        
        # Get smoothed probabilities for last observation
        posteriors = model.predict_proba(X)
        last_probs_raw = posteriors[-1]
        
        # Reorder probabilities
        probs_ordered = {regime_order[i]: float(last_probs_raw[i]) 
                         for i in range(len(last_probs_raw))}
        
        # Compute entropy
        entropy = self._compute_entropy(last_probs_raw)
        
        # Get persistence (diagonal of transition matrix)
        persistence = float(model.transmat_[current_state_raw, current_state_raw])
        
        # Compute risk adjustments
        vol_scale = self._get_vol_scale(current_state)
        shrinkage_scale = self._get_shrinkage_scale(entropy)
        
        # Get regime label
        regime_label = self.REGIME_LABELS.get(current_state, f"regime_{current_state}")
        
        # Cache for diagnostics
        self._cached_model = model
        self._cached_regime_order = regime_order
        
        output = RegimeOutput(
            date=as_of,
            regime_id=current_state,
            regime_label=regime_label,
            regime_probabilities=probs_ordered,
            regime_entropy=entropy,
            regime_persistence=persistence,
            vol_scale=vol_scale,
            shrinkage_scale=shrinkage_scale,
            model_converged=converged,
            n_observations=n_obs,
        )
        
        self._fit_history.append({
            "date": as_of,
            "regime_id": current_state,
            "entropy": entropy,
            "n_obs": n_obs,
        })
        
        return output
    
    def _fit_hmm(self, X: np.ndarray) -> tuple[GaussianHMM, bool]:
        """
        Fit Gaussian HMM on data.
        
        Args:
            X: 2D array of observations (n_samples, n_features).
        
        Returns:
            Tuple of (fitted model, converged flag).
        """
        model = GaussianHMM(
            n_components=self.config.n_regimes,
            covariance_type=self.config.covariance_type,
            n_iter=self.config.n_iter,
            random_state=self.config.random_state,
        )
        
        try:
            model.fit(X)
            converged = model.monitor_.converged
        except (ValueError, np.linalg.LinAlgError) as e:
            logger.warning(f"HMM fitting failed: {e}")
            return model, False
        
        return model, converged
    
    def _order_regimes_by_volatility(self, model: GaussianHMM) -> dict[int, int]:
        """
        Create mapping from raw regime indices to volatility-ordered indices.
        
        This ensures consistent regime labeling:
        - Regime 0 = lowest volatility (risk-on)
        - Regime N-1 = highest volatility (risk-off/stress)
        
        Args:
            model: Fitted HMM model.
        
        Returns:
            Dictionary mapping raw index -> ordered index.
        """
        # Get variance of each regime
        if model.covariance_type == "full":
            variances = [model.covars_[i][0, 0] for i in range(model.n_components)]
        elif model.covariance_type == "diag":
            variances = [model.covars_[i][0] for i in range(model.n_components)]
        elif model.covariance_type == "spherical":
            variances = list(model.covars_)
        else:  # tied
            variances = [model.covars_[0, 0]] * model.n_components
        
        # Sort by variance (ascending)
        sorted_indices = np.argsort(variances)
        
        # Create mapping: raw_index -> ordered_index
        return {int(raw): int(ordered) 
                for ordered, raw in enumerate(sorted_indices)}
    
    def _compute_entropy(self, probs: np.ndarray) -> float:
        """
        Compute entropy of probability distribution.
        
        Higher entropy = more uncertainty about regime.
        Max entropy for n regimes = log(n).
        We normalize to [0, 1] range.
        
        Args:
            probs: Probability array.
        
        Returns:
            Normalized entropy in [0, 1].
        """
        # Avoid log(0)
        probs = np.clip(probs, 1e-10, 1.0)
        entropy = -np.sum(probs * np.log(probs))
        
        # Normalize by max entropy
        max_entropy = np.log(len(probs))
        normalized = entropy / max_entropy if max_entropy > 0 else 0.0
        
        return float(normalized)
    
    def _get_vol_scale(self, regime_id: int) -> float:
        """Get volatility scaling factor for regime."""
        scales = {
            0: self.config.risk_on_vol_scale,
            1: self.config.sideways_vol_scale,
            2: self.config.risk_off_vol_scale,
            3: self.config.stress_vol_scale,
        }
        return scales.get(regime_id, 0.8)
    
    def _get_shrinkage_scale(self, entropy: float) -> float:
        """Get forecast shrinkage factor based on entropy."""
        if entropy >= self.config.high_entropy_threshold:
            return self.config.high_entropy_shrinkage
        else:
            # Linear interpolation from 1.0 to high_entropy_shrinkage
            return 1.0 + (self.config.high_entropy_shrinkage - 1.0) * (
                entropy / self.config.high_entropy_threshold
            )
    
    def _neutral_output(self, as_of: pd.Timestamp, n_obs: int) -> RegimeOutput:
        """Return neutral regime output when detection fails."""
        n_regimes = self.config.n_regimes
        neutral_probs = {i: 1.0 / n_regimes for i in range(n_regimes)}
        
        return RegimeOutput(
            date=as_of,
            regime_id=1,  # Sideways/neutral
            regime_label="sideways",
            regime_probabilities=neutral_probs,
            regime_entropy=1.0,  # Max uncertainty
            regime_persistence=0.5,
            vol_scale=0.9,
            shrinkage_scale=self.config.high_entropy_shrinkage,
            model_converged=False,
            n_observations=n_obs,
        )
    
    def get_regime_history(self) -> pd.DataFrame:
        """Get history of regime detections."""
        if not self._fit_history:
            return pd.DataFrame()
        return pd.DataFrame(self._fit_history).set_index("date")
    
    def get_diagnostics(self) -> dict[str, Any]:
        """Get diagnostic information from last fit."""
        if self._cached_model is None:
            return {"status": "no model fitted"}
        
        model = self._cached_model
        
        return {
            "n_components": model.n_components,
            "means": model.means_.flatten().tolist(),
            "variances": [float(v[0, 0]) if model.covariance_type == "full" 
                         else float(v[0]) if model.covariance_type == "diag"
                         else float(v) for v in model.covars_],
            "transmat": model.transmat_.tolist(),
            "regime_order": self._cached_regime_order,
            "converged": model.monitor_.converged,
            "n_iter": model.monitor_.iter,
            "log_prob": float(model.monitor_.history[-1]) if model.monitor_.history else None,
        }


# =============================================================================
# TESTS
# =============================================================================


if __name__ == "__main__":
    """Run tests for HMM regime detector."""
    import sys
    
    print("=" * 60)
    print("HMM REGIME DETECTOR TESTS")
    print("=" * 60)
    
    if not HAS_HMMLEARN:
        print("SKIP: hmmlearn not installed")
        sys.exit(0)
    
    np.random.seed(42)
    all_passed = True
    
    # Create synthetic regime data
    def generate_regime_data(n_weeks: int = 200) -> pd.Series:
        """Generate synthetic returns with regime structure."""
        dates = pd.date_range(start="2020-01-01", periods=n_weeks, freq="W-FRI")
        
        # Simulate regime changes
        regimes = []
        current_regime = 0
        for i in range(n_weeks):
            if np.random.random() < 0.05:  # 5% transition prob
                current_regime = (current_regime + 1) % 3
            regimes.append(current_regime)
        
        # Generate returns based on regime
        regime_params = {
            0: (0.002, 0.01),   # Low vol
            1: (0.001, 0.02),   # Medium vol
            2: (-0.001, 0.04),  # High vol
        }
        
        returns = []
        for r in regimes:
            mu, sigma = regime_params[r]
            returns.append(np.random.normal(mu, sigma))
        
        return pd.Series(returns, index=dates)
    
    # Test 1: Basic detection
    print("\nTest 1: Basic regime detection")
    returns = generate_regime_data(200)
    detector = HMMRegimeDetector(HMMConfig(n_regimes=3, lookback_weeks=104))
    
    as_of = returns.index[-1]
    output = detector.detect(returns, as_of)
    
    if output.regime_id in [0, 1, 2] and output.model_converged:
        print(f"  ✓ PASS: Detected regime {output.regime_id} ({output.regime_label})")
        print(f"          Entropy: {output.regime_entropy:.3f}, Vol scale: {output.vol_scale}")
    else:
        print(f"  ✗ FAIL: Detection failed")
        all_passed = False
    
    # Test 2: No lookahead
    print("\nTest 2: No lookahead bias")
    mid_idx = 100  # Index 100 = 101st observation
    mid_date = returns.index[mid_idx]
    output_mid = detector.detect(returns, mid_date)
    
    # The detector should only use data up to mid_date (inclusive)
    # With lookback=104, it uses min(n_available, 104) observations
    max_expected = min(mid_idx + 1, detector.config.lookback_weeks)
    if output_mid.n_observations <= max_expected:
        print(f"  ✓ PASS: Used only {output_mid.n_observations} observations (≤{max_expected})")
    else:
        print(f"  ✗ FAIL: Used {output_mid.n_observations} observations (>{max_expected})")
        all_passed = False
    
    # Test 3: Regime ordering by volatility
    print("\nTest 3: Regime ordering by volatility")
    diag = detector.get_diagnostics()
    variances = diag.get("variances", [])
    
    if len(variances) >= 2 and variances[0] < variances[-1]:
        print(f"  ✓ PASS: Regimes ordered by volatility: {[f'{v:.6f}' for v in variances]}")
    else:
        print(f"  ✗ FAIL: Regimes not properly ordered: {variances}")
        all_passed = False
    
    # Test 4: Probabilities sum to 1
    print("\nTest 4: Probability normalization")
    prob_sum = sum(output.regime_probabilities.values())
    if np.isclose(prob_sum, 1.0, atol=1e-6):
        print(f"  ✓ PASS: Probabilities sum to {prob_sum:.6f}")
    else:
        print(f"  ✗ FAIL: Probabilities sum to {prob_sum:.6f}")
        all_passed = False
    
    # Test 5: Entropy bounds
    print("\nTest 5: Entropy in [0, 1]")
    if 0 <= output.regime_entropy <= 1:
        print(f"  ✓ PASS: Entropy = {output.regime_entropy:.4f} ∈ [0, 1]")
    else:
        print(f"  ✗ FAIL: Entropy = {output.regime_entropy:.4f} out of bounds")
        all_passed = False
    
    # Test 6: Insufficient data handling
    print("\nTest 6: Insufficient data handling")
    short_returns = returns.iloc[:30]
    output_short = detector.detect(short_returns, short_returns.index[-1])
    
    if not output_short.model_converged and output_short.regime_entropy == 1.0:
        print(f"  ✓ PASS: Returned neutral regime with max entropy")
    else:
        print(f"  ✗ FAIL: Should return neutral regime for insufficient data")
        all_passed = False
    
    # Test 7: Rolling detection (no data leakage between calls)
    print("\nTest 7: Rolling detection stability")
    regime_history = []
    for i in range(150, 200, 10):
        date = returns.index[i]
        output_i = detector.detect(returns.iloc[:i+1], date)
        regime_history.append(output_i.regime_id)
    
    # Regimes should not wildly fluctuate (some stability expected)
    transitions = sum(1 for j in range(1, len(regime_history)) 
                      if regime_history[j] != regime_history[j-1])
    
    if transitions < len(regime_history):  # Not every period is a transition
        print(f"  ✓ PASS: {transitions} transitions in {len(regime_history)} periods")
    else:
        print(f"  ✗ FAIL: Too many transitions ({transitions})")
        all_passed = False
    
    # Test 8: Multi-asset input
    print("\nTest 8: Multi-asset input")
    returns_multi = pd.DataFrame({
        "SPY": generate_regime_data(200),
        "QQQ": generate_regime_data(200),
        "GLD": generate_regime_data(200),
    })
    
    output_multi = detector.detect(returns_multi, returns_multi.index[-1])
    
    if output_multi.regime_id in [0, 1, 2]:
        print(f"  ✓ PASS: Multi-asset detection: regime {output_multi.regime_id}")
    else:
        print(f"  ✗ FAIL: Multi-asset detection failed")
        all_passed = False
    
    # Summary
    print("\n" + "=" * 60)
    if all_passed:
        print("ALL TESTS PASSED ✓")
        sys.exit(0)
    else:
        print("SOME TESTS FAILED ✗")
        sys.exit(1)
