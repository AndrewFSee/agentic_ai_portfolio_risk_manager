"""
Predictive models module.

Contains model providers that generate expected return predictions
with uncertainty estimates.

AVAILABLE MODELS:
- GBMModel: Gradient Boosting (XGBoost) for tabular return prediction
- KalmanModel: Constant-acceleration Kalman filter for trend extraction
- BayesianModel: Bayesian Ridge Regression with posterior predictive uncertainty

Use the registry for dynamic model creation based on configuration.
"""

from src.models.base import ModelProvider, ModelOutput
from src.models.gbm_model_v2 import GBMModelV2 as GBMModel
from src.models.kalman_model import KalmanModel
from src.models.bayesian_model import BayesianModel
from src.models.calibration import (
    SigmaCalibrator,
    CalibrationResult,
    CalibratorState,
    create_calibrator_from_config,
)
from src.models.registry import (
    MODEL_REGISTRY,
    create_model,
    get_available_models,
    is_valid_model,
    validate_model_selection,
    get_model_input_type,
)

__all__ = [
    "ModelProvider",
    "ModelOutput",
    "GBMModel",
    "KalmanModel",
    "BayesianModel",
    # Calibration exports
    "SigmaCalibrator",
    "CalibrationResult",
    "CalibratorState",
    "create_calibrator_from_config",
    # Registry exports
    "MODEL_REGISTRY",
    "create_model",
    "get_available_models",
    "is_valid_model",
    "validate_model_selection",
    "get_model_input_type",
]
