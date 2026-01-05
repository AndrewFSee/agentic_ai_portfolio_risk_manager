"""
Data pipeline module for Portfolio Risk Agent.

Handles data downloading, preprocessing, and feature engineering.

Uses FeatureEngineV2 (from features_v2.py) as the default, which provides:
- Strict no-lookahead guarantees
- Compact, well-justified feature set for weekly ML signals
- Explicit time alignment documentation
"""

from src.data.download import DataDownloader
from src.data.preprocess import DataPreprocessor
from src.data.features_v2 import FeatureEngineV2 as FeatureEngine
from src.data.data_loader import (
    DataFingerprint,
    download_and_process,
    save_fingerprint,
    load_fingerprint,
    add_rebalance_dates_to_fingerprint,
    verify_fingerprints_match,
    ETF_TICKERS,
)

__all__ = [
    "DataDownloader",
    "DataPreprocessor",
    "FeatureEngine",
    "DataFingerprint",
    "download_and_process",
    "save_fingerprint",
    "load_fingerprint",
    "add_rebalance_dates_to_fingerprint",
    "verify_fingerprints_match",
    "ETF_TICKERS",
]
