"""
Model Registry for mapping model names to constructors.

Provides a simple factory pattern for creating model instances
based on configuration. Validates that requested models are available.

SUPPORTED MODELS:
- gbm: Gradient Boosting (XGBoost) for return prediction
- kalman: Constant-acceleration Kalman filter for trend extraction

EXTENDING:
To add a new model:
1. Implement ModelProvider interface in src/models/
2. Add config class to src/config/settings.py
3. Register in MODEL_REGISTRY below
4. Update config/default.yaml with model-specific config
"""

from typing import Protocol, TypeVar, Callable, Any

from loguru import logger

from src.config import ModelConfig, GBMConfig, KalmanConfig, BayesianConfig
from src.models.base import ModelProvider


# Type for model constructor callables
ModelConstructor = Callable[[Any], ModelProvider]


# =============================================================================
# MODEL REGISTRY
# =============================================================================

# Lazy imports to avoid circular dependencies
def _create_gbm(config: ModelConfig) -> ModelProvider:
    """Create GBM model from config."""
    from src.models import GBMModel
    return GBMModel(config.gbm)


def _create_kalman(config: ModelConfig) -> ModelProvider:
    """Create Kalman model from config."""
    from src.models.kalman_model import KalmanModel
    return KalmanModel(config.kalman)


def _create_bayesian(config: ModelConfig) -> ModelProvider:
    """Create Bayesian model from config."""
    from src.models.bayesian_model import BayesianModel
    return BayesianModel(config.bayesian)


# Registry mapping model names to constructors
MODEL_REGISTRY: dict[str, ModelConstructor] = {
    "gbm": _create_gbm,
    "kalman": _create_kalman,
    "bayesian": _create_bayesian,
}

# Model metadata for documentation/validation
MODEL_METADATA: dict[str, dict[str, Any]] = {
    "gbm": {
        "description": "Gradient Boosting (XGBoost) for tabular return prediction",
        "input_type": "features",  # Uses feature DataFrame
        "config_class": GBMConfig,
    },
    "kalman": {
        "description": "Constant-acceleration Kalman filter for trend extraction",
        "input_type": "log_prices",  # Uses log(price) series
        "config_class": KalmanConfig,
    },
    "bayesian": {
        "description": "Bayesian Ridge Regression with posterior predictive uncertainty",
        "input_type": "features",  # Uses feature DataFrame
        "config_class": BayesianConfig,
    },
}


def get_available_models() -> list[str]:
    """Return list of all registered model names."""
    return list(MODEL_REGISTRY.keys())


def is_valid_model(name: str) -> bool:
    """Check if model name is registered."""
    return name in MODEL_REGISTRY


def validate_model_selection(model_names: list[str]) -> None:
    """
    Validate that all requested models are available.
    
    Args:
        model_names: List of model names to validate.
        
    Raises:
        ValueError: If any model is not registered.
    """
    available = get_available_models()
    for name in model_names:
        if not is_valid_model(name):
            raise ValueError(
                f"Unknown model '{name}'. Available models: {available}"
            )


def create_model(name: str, config: ModelConfig) -> ModelProvider:
    """
    Create a model instance from the registry.
    
    Args:
        name: Model name (must be in registry).
        config: Full ModelConfig with model-specific sub-configs.
        
    Returns:
        ModelProvider instance.
        
    Raises:
        ValueError: If model name is not registered.
    """
    if not is_valid_model(name):
        available = get_available_models()
        raise ValueError(
            f"Unknown model '{name}'. Available models: {available}"
        )
    
    constructor = MODEL_REGISTRY[name]
    model = constructor(config)
    
    logger.debug(f"Created model: {name}")
    return model


def get_model_input_type(name: str) -> str:
    """
    Get the expected input type for a model.
    
    Args:
        name: Model name.
        
    Returns:
        Input type string: 'features' or 'log_prices'.
    """
    if name not in MODEL_METADATA:
        return "features"  # Default
    return MODEL_METADATA[name].get("input_type", "features")
