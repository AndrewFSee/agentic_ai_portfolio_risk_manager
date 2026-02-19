"""
Consensus Regime Detector — combines HMM and BOCPD for higher-confidence
regime classification.

Logic:
- Runs both HMM and BOCPD on the same returns data
- Conservative consensus: when detectors disagree, take the MORE defensive
  regime (higher regime_id = more cautious)
- For shifts: union — if EITHER detector flags a shift, it counts
- Entropy: max of both (higher uncertainty when they disagree)

This reduces false "risk_on" calls while maintaining sensitivity to
risk events detected by either model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple

import numpy as np
import pandas as pd
from loguru import logger

from src.regime.bocpd_detector import (
    BOCPDConfig,
    BOCPDDetector,
    BOCPDRegimeOutput,
    BOCPDShiftOutput,
)
from src.regime.hmm_detector import (
    HMMConfig,
    HMMRegimeDetector,
    RegimeOutput,
)
from src.regime.wasserstein_detector import (
    WassersteinConfig,
    WassersteinShiftDetector,
    ShiftOutput,
)


# Canonical regime ordering (higher = more defensive)
REGIME_DEFENSE_ORDER = {
    "risk_on": 0,
    "sideways": 1,
    "risk_off": 2,
    "stress": 3,
}

REGIME_LABELS = {0: "risk_on", 1: "sideways", 2: "risk_off", 3: "stress"}


@dataclass
class ConsensusConfig:
    """Configuration for consensus detector."""

    # BOCPD config
    bocpd_config: BOCPDConfig | None = None

    # HMM config
    hmm_config: HMMConfig | None = None

    # Wasserstein config
    wasserstein_config: WassersteinConfig | None = None

    # Consensus policy: "conservative" (max defense) or "agreement" (only
    # change when both agree)
    policy: str = "conservative"

    # Minimum HMM observations (skip HMM below this)
    hmm_min_data: int = 52


class ConsensusDetector:
    """
    Consensus regime detector combining HMM and BOCPD.

    Runs both detectors in parallel and merges their outputs using
    a configurable consensus policy.

    Policies:
        - "conservative": Always pick the more defensive regime.
          If HMM says risk_on but BOCPD says risk_off → risk_off.
        - "agreement": Only upgrade to risk_on when both agree.
          If they disagree, use the previous regime (sticky).

    For shifts, uses union logic: shift = HMM_shift OR BOCPD_shift,
    with severity = max(HMM_severity, BOCPD_severity).
    """

    def __init__(self, config: ConsensusConfig | None = None) -> None:
        self.config = config or ConsensusConfig()

        # Initialize both detectors
        self.bocpd = BOCPDDetector(self.config.bocpd_config)
        self.hmm: HMMRegimeDetector | None = None
        self.wasserstein: WassersteinShiftDetector | None = None

        try:
            self.hmm = HMMRegimeDetector(self.config.hmm_config)
        except ImportError:
            logger.warning("hmmlearn not installed — consensus will use BOCPD only")

        self.wasserstein = WassersteinShiftDetector(self.config.wasserstein_config)

        self._prev_regime_id: int = 0  # For "agreement" policy

        logger.info(
            f"ConsensusDetector initialized: policy={self.config.policy}, "
            f"hmm={'enabled' if self.hmm else 'disabled'}, bocpd=enabled"
        )

    def detect(
        self,
        returns: pd.DataFrame | pd.Series,
        as_of: pd.Timestamp,
    ) -> Tuple[BOCPDRegimeOutput, BOCPDShiftOutput]:
        """
        Run both detectors and merge results.

        Returns BOCPD-format outputs (drop-in compatible with engine).

        Args:
            returns: Weekly returns series or DataFrame.
            as_of: Detection date (no lookahead).

        Returns:
            Tuple of (consensus_regime_output, consensus_shift_output).
        """
        # --- Run BOCPD ---
        bocpd_regime, bocpd_shift = self.bocpd.detect(returns, as_of)

        # --- Run HMM ---
        hmm_regime: RegimeOutput | None = None
        hmm_shift: ShiftOutput | None = None

        if isinstance(returns, pd.DataFrame):
            returns_series = returns.mean(axis=1)
        else:
            returns_series = returns

        returns_filtered = returns_series.loc[returns_series.index <= as_of].dropna()

        if self.hmm is not None and len(returns_filtered) >= self.config.hmm_min_data:
            try:
                hmm_regime = self.hmm.detect(returns_filtered, as_of)
            except Exception as e:
                logger.debug(f"HMM detection failed at {as_of.date()}: {e}")

        if self.wasserstein is not None and len(returns_filtered) >= 26:
            try:
                hmm_shift = self.wasserstein.detect(returns_filtered, as_of)
            except Exception as e:
                logger.debug(f"Wasserstein detection failed at {as_of.date()}: {e}")

        # --- Merge regime outputs ---
        consensus_regime = self._merge_regimes(bocpd_regime, hmm_regime, as_of)

        # --- Merge shift outputs ---
        consensus_shift = self._merge_shifts(bocpd_shift, hmm_shift, as_of)

        return consensus_regime, consensus_shift

    def _merge_regimes(
        self,
        bocpd: BOCPDRegimeOutput,
        hmm: RegimeOutput | None,
        as_of: pd.Timestamp,
    ) -> BOCPDRegimeOutput:
        """Merge regime outputs from both detectors."""

        if hmm is None:
            # HMM not available — just return BOCPD
            return bocpd

        bocpd_id = bocpd.regime_id
        hmm_id = hmm.regime_id

        if self.config.policy == "conservative":
            # Pick the MORE defensive regime (higher id = more defensive)
            consensus_id = max(bocpd_id, hmm_id)
        elif self.config.policy == "agreement":
            # Only change from previous if both agree
            if bocpd_id == hmm_id:
                consensus_id = bocpd_id
            else:
                # Disagreement — stay with previous (sticky)
                consensus_id = self._prev_regime_id
        else:
            consensus_id = max(bocpd_id, hmm_id)

        self._prev_regime_id = consensus_id

        # Build consensus label
        consensus_label = REGIME_LABELS.get(consensus_id, f"regime_{consensus_id}")

        # Agreement flag for logging
        agreed = bocpd_id == hmm_id

        # Merge entropy: use max (most uncertain view)
        consensus_entropy = max(bocpd.regime_entropy, hmm.regime_entropy)

        # Merge persistence: use min (least persistent view = more cautious)
        consensus_persistence = min(bocpd.regime_persistence, hmm.regime_persistence)

        # Merge vol_scale: use the one from consensus regime
        vol_scales = {
            bocpd_id: bocpd.vol_scale,
            hmm_id: hmm.vol_scale,
        }
        consensus_vol_scale = vol_scales.get(consensus_id, bocpd.vol_scale)

        # Merge shrinkage: use max (more shrinkage = more cautious)
        consensus_shrinkage = max(bocpd.shrinkage_scale, hmm.shrinkage_scale)

        # Merge probabilities: average BOCPD and HMM probs
        merged_probs: dict[int, float] = {}
        all_keys = set(bocpd.regime_probabilities.keys()) | set(hmm.regime_probabilities.keys())
        for k in all_keys:
            bp = bocpd.regime_probabilities.get(k, 0.0)
            hp = hmm.regime_probabilities.get(k, 0.0)
            merged_probs[k] = (bp + hp) / 2.0

        # Normalize
        total = sum(merged_probs.values())
        if total > 0:
            merged_probs = {k: v / total for k, v in merged_probs.items()}

        logger.debug(
            f"Consensus at {as_of.date()}: BOCPD={REGIME_LABELS.get(bocpd_id, '?')} "
            f"HMM={REGIME_LABELS.get(hmm_id, '?')} → {consensus_label} "
            f"({'agree' if agreed else 'DISAGREE'})"
        )

        return BOCPDRegimeOutput(
            date=as_of,
            regime_id=consensus_id,
            regime_label=consensus_label,
            regime_probabilities=merged_probs,
            regime_entropy=consensus_entropy,
            regime_persistence=consensus_persistence,
            vol_scale=consensus_vol_scale,
            shrinkage_scale=consensus_shrinkage,
            model_converged=bocpd.model_converged and hmm.model_converged,
            n_observations=bocpd.n_observations,
            erl=bocpd.erl,
            cp_prob=bocpd.cp_prob,
            run_mean=bocpd.run_mean,
            run_var=bocpd.run_var,
        )

    def _merge_shifts(
        self,
        bocpd_shift: BOCPDShiftOutput,
        hmm_shift: ShiftOutput | None,
        as_of: pd.Timestamp,
    ) -> BOCPDShiftOutput:
        """Merge shift outputs — union logic (either flags → shifted)."""

        if hmm_shift is None:
            return bocpd_shift

        # Union: shift if either detects one
        either_shifted = bocpd_shift.shift_detected or hmm_shift.shift_detected

        # Severity: max of both
        consensus_severity = max(bocpd_shift.shift_severity, hmm_shift.shift_severity)

        # Risk adjustment: more conservative (lower = more defensive)
        consensus_risk_adj = min(bocpd_shift.risk_adjustment, hmm_shift.risk_adjustment)

        # Keep BOCPD's z-score and cp_prob (richer signal)
        # But use max wasserstein_distance for intensity
        consensus_distance = max(
            bocpd_shift.wasserstein_distance,
            hmm_shift.wasserstein_distance,
        )

        return BOCPDShiftOutput(
            date=as_of,
            wasserstein_distance=consensus_distance,
            wasserstein_z_score=bocpd_shift.wasserstein_z_score,
            shift_detected=either_shifted,
            shift_severity=consensus_severity,
            vol_ratio=bocpd_shift.vol_ratio,
            mean_shift=bocpd_shift.mean_shift,
            skew_shift=bocpd_shift.skew_shift,
            risk_adjustment=consensus_risk_adj,
            cp_prob=bocpd_shift.cp_prob,
            erl=bocpd_shift.erl,
        )

    def detect_regime(
        self,
        returns: pd.DataFrame | pd.Series,
        as_of: pd.Timestamp,
    ) -> BOCPDRegimeOutput:
        """Convenience: regime only."""
        regime, _ = self.detect(returns, as_of)
        return regime

    def detect_shift(
        self,
        returns: pd.DataFrame | pd.Series,
        as_of: pd.Timestamp,
    ) -> BOCPDShiftOutput:
        """Convenience: shift only."""
        _, shift = self.detect(returns, as_of)
        return shift
