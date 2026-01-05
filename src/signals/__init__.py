"""
Signal generation module.

Contains the Signal Engine that orchestrates model predictions
and produces standardized signal outputs.
"""

from src.signals.forecast_aggregator import (
    AggregatedForecast,
    AggregationMethod,
    ForecastAggregator,
    map_combination_to_aggregation,
)
from src.signals.model_skill import (
    ModelSkillTracker,
    SkillRecord,
    create_skill_tracker,
)
from src.signals.signal_engine import SignalEngine, SignalOutput

__all__ = [
    "AggregatedForecast",
    "AggregationMethod",
    "ForecastAggregator",
    "map_combination_to_aggregation",
    "ModelSkillTracker",
    "SkillRecord",
    "create_skill_tracker",
    "SignalEngine",
    "SignalOutput",
]
