"""
Model ablation test - run each model individually and compare performance.
"""
import sys
import time
import traceback
from pathlib import Path

import pandas as pd
from loguru import logger

# Configure minimal logging
logger.remove()
logger.add(sys.stderr, level="WARNING")

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import load_config
from src.backtest import BacktestEngineV2
from src.data import (
    DataPreprocessor,
    FeatureEngine,
    download_and_process,
)

CONFIG_PATH = "config/tuned.yaml"
START = "2019-01-01"
END = "2024-12-31"
TICKERS = ["SPY", "QQQ", "GLD", "TLT", "IEF"]
MODELS_TO_TEST = ["kalman", "gbm", "bayesian"]


def run_single_model(model_name: str, weekly_prices, weekly_returns, processed_dir):
    """Run backtest with a single model and return metrics."""
    settings = load_config(CONFIG_PATH)
    settings.universe.tickers = list(weekly_prices.columns)
    settings.data.start_date = START
    settings.data.end_date = END
    settings.data.processed_dir = processed_dir
    settings.models.enabled_models = [model_name]
    
    # Suppress agent output
    settings.evaluation.agents.enabled = False
    
    preprocessor = DataPreprocessor(
        universe_config=settings.universe,
        data_config=settings.data,
    )
    
    feature_engine = FeatureEngine(
        universe_config=settings.universe,
        feature_config=settings.features,
        processed_dir=processed_dir,
        kalman_config=settings.models.kalman,
    )
    
    engine = BacktestEngineV2(
        settings=settings,
        preprocessor=preprocessor,
        feature_engine=feature_engine,
    )
    
    start_dt = pd.Timestamp(START)
    end_dt = pd.Timestamp(END)
    result = engine.run(start_date=start_dt, end_date=end_dt)
    
    return result


def main():
    print("=" * 70)
    print("MODEL ABLATION TEST")
    print("=" * 70)
    print(f"Universe: {TICKERS}")
    print(f"Period: {START} to {END}")
    print(f"Config: {CONFIG_PATH}")
    print()
    
    # Step 1: Download and process data once
    print("[1/2] Downloading and processing data...")
    output_dir = Path("runs/ablation_test")
    processed_dir = output_dir / "data" / "processed"
    
    warmup_years = 3
    data_start = pd.Timestamp(START) - pd.DateOffset(years=warmup_years)
    data_start_str = data_start.strftime("%Y-%m-%d")
    
    weekly_prices, weekly_returns, fingerprint = download_and_process(
        tickers=TICKERS,
        start_date=data_start_str,
        end_date=END,
        cache_dir=processed_dir,
        force_adj_close=True,
    )
    print(f"  Data: {len(weekly_returns)} weekly returns")
    print()
    
    # Step 2: Run each model
    print("[2/2] Running model backtests...")
    print()
    
    results = {}
    for model_name in MODELS_TO_TEST:
        print(f"  Running {model_name}...", end=" ", flush=True)
        t0 = time.time()
        try:
            result = run_single_model(model_name, weekly_prices, weekly_returns, processed_dir)
            elapsed = time.time() - t0
            results[model_name] = result.metrics
            results[model_name]["elapsed_s"] = elapsed
            results[model_name]["rebalances"] = len(result.rebalance_records)
            results[model_name]["fallbacks"] = result.fallback_count
            print(f"OK ({elapsed:.1f}s)")
        except Exception as e:
            elapsed = time.time() - t0
            print(f"FAILED ({elapsed:.1f}s)")
            print(f"    Error: {e}")
            traceback.print_exc()
            results[model_name] = {"error": str(e)}
    
    # Step 3: Print comparison
    print()
    print("=" * 70)
    print("RESULTS COMPARISON")
    print("=" * 70)
    print()
    
    metrics_to_show = [
        ("sharpe_ratio", "Sharpe", ".3f"),
        ("sortino_ratio", "Sortino", ".3f"),
        ("annualized_return", "CAGR", ".2%"),
        ("max_drawdown", "MaxDD", ".2%"),
        ("annualized_volatility", "Vol", ".2%"),
        ("rebalances", "Rebalances", "d"),
        ("fallbacks", "Fallbacks", "d"),
        ("elapsed_s", "Time(s)", ".1f"),
    ]
    
    # Header
    header = f"{'Metric':<16}"
    for model_name in MODELS_TO_TEST:
        header += f"  {model_name:>12}"
    print(header)
    print("-" * len(header))
    
    for key, label, fmt in metrics_to_show:
        row = f"{label:<16}"
        for model_name in MODELS_TO_TEST:
            m = results.get(model_name, {})
            if "error" in m:
                row += f"  {'ERROR':>12}"
            elif key in m:
                val = m[key]
                if fmt.endswith("%"):
                    row += f"  {val:>12{fmt}}"
                else:
                    row += f"  {val:>12{fmt}}"
            else:
                row += f"  {'N/A':>12}"
        print(row)
    
    print()
    print("Done!")


if __name__ == "__main__":
    main()
