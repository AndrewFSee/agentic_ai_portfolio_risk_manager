"""
Regime detection and awareness module.

Provides BOCPD-based regime detection (primary), legacy HMM-based regime
detection, Wasserstein distance-based distribution shift detection, and
adaptive rebalancing for risk-aware portfolio management.
"""

from src.regime.bocpd_detector import (
    BOCPDDetector,
    BOCPDConfig,
    BOCPDRegimeOutput,
    BOCPDShiftOutput,
    BOCPDModel,
    run_bocpd_on_series,
)
from src.regime.consensus_detector import (
    ConsensusDetector,
    ConsensusConfig,
)
from src.regime.hmm_detector import (
    HMMRegimeDetector,
    HMMConfig,
    RegimeState,
    RegimeOutput,
)
from src.regime.wasserstein_detector import (
    WassersteinShiftDetector,
    WassersteinConfig,
    ShiftOutput,
)
from src.regime.adaptive_rebalance import (
    AdaptiveRebalanceController,
    AdaptiveRebalanceConfig,
    TrendDetector,
    TrendSignal,
    TrendState,
    TriggerType,
    RebalanceTriggerResult,
    create_adaptive_config_from_settings,
)

__all__ = [
    # BOCPD (primary)
    "BOCPDDetector",
    "BOCPDConfig",
    "BOCPDRegimeOutput",
    "BOCPDShiftOutput",
    "BOCPDModel",
    "run_bocpd_on_series",
    # Consensus (HMM + BOCPD)
    "ConsensusDetector",
    "ConsensusConfig",
    # Legacy HMM
    "HMMRegimeDetector",
    "HMMConfig",
    "RegimeState",
    "RegimeOutput",
    # Legacy Wasserstein
    "WassersteinShiftDetector",
    "WassersteinConfig",
    "ShiftOutput",
    # Adaptive rebalancing
    "AdaptiveRebalanceController",
    "AdaptiveRebalanceConfig",
    "TrendDetector",
    "TrendSignal",
    "TrendState",
    "TriggerType",
    "RebalanceTriggerResult",
    "create_adaptive_config_from_settings",
]
