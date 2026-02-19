"""
Run a single model backtest and save results to JSON.
Usage: python scripts/run_single_model.py <model_name>
"""
import json
import signal
import sys
import time
import traceback
import warnings
from pathlib import Path

# Ignore interrupt signals so long-running XGBoost training isn't killed
signal.signal(signal.SIGINT, signal.SIG_IGN)
signal.signal(signal.SIGBREAK, signal.SIG_IGN)

# Suppress all warnings to reduce noise
warnings.filterwarnings("ignore")

import pandas as pd
from loguru import logger

# Suppress loguru completely
logger.remove()

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import load_config
from src.backtest import BacktestEngineV2
from src.data import DataPreprocessor, FeatureEngine, download_and_process

CONFIG_PATH = "config/tuned.yaml"
START = "2019-01-01"
END = "2024-12-31"
TICKERS = ["SPY", "QQQ", "GLD", "TLT", "IEF"]
OUTPUT_DIR = Path("runs/ablation_test")


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/run_single_model.py <model_name>")
        print("  model_name: kalman, gbm, or bayesian")
        sys.exit(1)

    model_name = sys.argv[1].lower()
    result_file = OUTPUT_DIR / f"result_{model_name}.json"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # "ensemble" means use whatever models are in the config file
    is_ensemble = model_name == "ensemble"
    if is_ensemble:
        print(f"=== Running ENSEMBLE backtest (using config models) ===")
    else:
        print(f"=== Running {model_name} model backtest ===")
    print(f"Period: {START} to {END}")
    print(f"Results will be saved to: {result_file}")

    # Download data
    processed_dir = OUTPUT_DIR / "data" / "processed"
    warmup_years = 3
    data_start = pd.Timestamp(START) - pd.DateOffset(years=warmup_years)

    print("Downloading data...")
    weekly_prices, weekly_returns, fingerprint = download_and_process(
        tickers=TICKERS,
        start_date=data_start.strftime("%Y-%m-%d"),
        end_date=END,
        cache_dir=processed_dir,
        force_adj_close=True,
    )
    print(f"Data: {len(weekly_returns)} weekly returns")

    # Configure
    settings = load_config(CONFIG_PATH)
    settings.universe.tickers = list(weekly_prices.columns)
    settings.data.start_date = START
    settings.data.end_date = END
    settings.data.processed_dir = processed_dir
    if not is_ensemble:
        settings.models.enabled_models = [model_name]
    print(f"Enabled models: {settings.models.enabled_models}")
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

    # Run
    print(f"Running {model_name} backtest...")
    t0 = time.time()
    try:
        result = engine.run(
            start_date=pd.Timestamp(START),
            end_date=pd.Timestamp(END),
        )
        elapsed = time.time() - t0
        
        metrics = {
            "model": model_name,
            "status": "success",
            "elapsed_s": round(elapsed, 1),
            "sharpe_ratio": result.metrics.get("sharpe_ratio"),
            "sortino_ratio": result.metrics.get("sortino_ratio"),
            "annualized_return": result.metrics.get("annualized_return"),
            "max_drawdown": result.metrics.get("max_drawdown"),
            "annualized_volatility": result.metrics.get("annualized_volatility"),
            "rebalances": len(result.rebalance_records),
            "fallbacks": result.fallback_count,
        }
        
        print(f"\n=== {model_name.upper()} RESULTS ===")
        for k, v in sorted(metrics.items()):
            if k in ("model", "status"):
                continue
            if v is None:
                print(f"  {k}: N/A")
            elif isinstance(v, float):
                print(f"  {k}: {v:.4f}")
            else:
                print(f"  {k}: {v}")

    except Exception as e:
        elapsed = time.time() - t0
        metrics = {
            "model": model_name,
            "status": "failed",
            "elapsed_s": round(elapsed, 1),
            "error": str(e),
            "traceback": traceback.format_exc(),
        }
        print(f"\n=== {model_name.upper()} FAILED ===")
        print(f"  Error: {e}")
        traceback.print_exc()

    # Save results
    with open(result_file, "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    print(f"\nResults saved to {result_file}")


if __name__ == "__main__":
    main()
