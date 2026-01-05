"""
Configuration module for Portfolio Risk Agent.

Uses Pydantic for validation and type safety.
"""

from src.config.settings import (
    Settings,
    UniverseConfig,
    DataConfig,
    FeatureConfig,
    FeatureSetType,
    KalmanFeaturesConfig,
    WaveletFeaturesConfig,
    AdditionalFeaturesConfig,
    ModelConfig,
    GBMConfig,
    KalmanConfig,
    BayesianConfig,
    SignalConfig,
    RiskConfig,
    ConstraintConfig,
    OptimizerConfig,
    StressTestConfig,
    EvaluationConfig,
    LoggingConfig,
    CombinationMethod,
    SplitConfig,
    CalibrationConfig,
    AgentsConfig,
    load_config,
)

__all__ = [
    "Settings",
    "UniverseConfig",
    "DataConfig",
    "FeatureConfig",
    "FeatureSetType",
    "KalmanFeaturesConfig",
    "WaveletFeaturesConfig",
    "AdditionalFeaturesConfig",
    "ModelConfig",
    "GBMConfig",
    "KalmanConfig",
    "BayesianConfig",
    "SignalConfig",
    "RiskConfig",
    "ConstraintConfig",
    "OptimizerConfig",
    "StressTestConfig",
    "EvaluationConfig",
    "LoggingConfig",
    "CombinationMethod",
    "SplitConfig",
    "CalibrationConfig",
    "AgentsConfig",
    "load_config",
]
