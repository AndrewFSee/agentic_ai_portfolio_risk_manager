"""
Regime detection and awareness module.

Provides HMM-based regime detection, Wasserstein distance-based
distribution shift detection, and adaptive rebalancing for
risk-aware portfolio management.
"""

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
    "HMMRegimeDetector",
    "HMMConfig",
    "RegimeState",
    "RegimeOutput",
    "WassersteinShiftDetector",
    "WassersteinConfig",
    "ShiftOutput",
    "AdaptiveRebalanceController",
    "AdaptiveRebalanceConfig",
    "TrendDetector",
    "TrendSignal",
    "TrendState",
    "TriggerType",
    "RebalanceTriggerResult",
    "create_adaptive_config_from_settings",
]
