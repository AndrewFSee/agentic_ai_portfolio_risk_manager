"""
Generalization Test: Run each model across multiple time periods to evaluate robustness.

Tests 3 models x 4 time periods = 12 runs, saving results progressively.

Usage: python scripts/generalization_test.py [--models kalman,bayesian,gbm] [--periods A,B,C,D]

Time Periods (each with 3yr warmup):
  A: 2017-01 to 2022-12  (pre-COVID bull -> COVID crash -> recovery -> 2022 bear)
  B: 2018-01 to 2023-12  (late bull -> COVID -> full recovery -> 2022 bear -> 2023 recovery)
  C: 2019-01 to 2024-12  (current baseline - same as ablation tests)
  D: 2020-01 to 2025-12  (COVID start -> recovery -> bear -> recovery -> 2025)
"""
import argparse
import json
import signal
import sys
import time
import traceback
import warnings
from pathlib import Path

# Ignore interrupt signals so long-running training isn't killed
signal.signal(signal.SIGINT, signal.SIG_IGN)
try:
    signal.signal(signal.SIGBREAK, signal.SIG_IGN)
except AttributeError:
    pass  # Not on Windows

# Suppress warnings
warnings.filterwarnings("ignore")

import pandas as pd
from loguru import logger

# Suppress loguru
logger.remove()

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import load_config
from src.backtest import BacktestEngineV2
from src.data import DataPreprocessor, FeatureEngine, download_and_process

CONFIG_PATH = "config/tuned.yaml"
TICKERS = ["SPY", "QQQ", "GLD", "TLT", "IEF"]
OUTPUT_DIR = Path("runs/generalization_test")
WARMUP_YEARS = 3

# Define test periods
PERIODS = {
    "A": {"start": "2017-01-01", "end": "2022-12-31", "label": "2017-2022 (pre-COVID→bear)"},
    "B": {"start": "2018-01-01", "end": "2023-12-31", "label": "2018-2023 (COVID cycle)"},
    "C": {"start": "2019-01-01", "end": "2024-12-31", "label": "2019-2024 (baseline)"},
    "D": {"start": "2020-01-01", "end": "2025-12-31", "label": "2020-2025 (post-COVID)"},
}

MODELS = ["kalman", "bayesian", "gbm"]


def run_single_test(model_name: str, period_key: str, period_info: dict) -> dict:
    """Run a single model on a single time period."""
    start = period_info["start"]
    end = period_info["end"]
    label = period_info["label"]

    print(f"\n{'='*70}")
    print(f"  {model_name.upper()} | Period {period_key}: {label}")
    print(f"  Backtest: {start} to {end}")
    print(f"{'='*70}")

    # Download/cache data for this period
    processed_dir = OUTPUT_DIR / "data" / f"period_{period_key}"
    data_start = pd.Timestamp(start) - pd.DateOffset(years=WARMUP_YEARS)

    print(f"  Loading data from {data_start.strftime('%Y-%m-%d')}...")
    weekly_prices, weekly_returns, fingerprint = download_and_process(
        tickers=TICKERS,
        start_date=data_start.strftime("%Y-%m-%d"),
        end_date=end,
        cache_dir=processed_dir,
        force_adj_close=True,
    )
    print(f"  Data: {len(weekly_returns)} weekly returns, {len(weekly_prices.columns)} tickers")

    # Configure
    settings = load_config(CONFIG_PATH)
    settings.universe.tickers = list(weekly_prices.columns)
    settings.data.start_date = start
    settings.data.end_date = end
    settings.data.processed_dir = processed_dir
    settings.models.enabled_models = [model_name]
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
    print(f"  Running backtest...")
    t0 = time.time()
    try:
        result = engine.run(
            start_date=pd.Timestamp(start),
            end_date=pd.Timestamp(end),
        )
        elapsed = time.time() - t0

        metrics = {
            "model": model_name,
            "period": period_key,
            "period_label": label,
            "start": start,
            "end": end,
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

        sharpe = metrics["sharpe_ratio"]
        cagr = metrics["annualized_return"]
        maxdd = metrics["max_drawdown"]
        sortino = metrics["sortino_ratio"]
        print(f"  OK Sharpe: {sharpe:.3f} | Sortino: {sortino:.3f} | "
              f"CAGR: {cagr*100:.2f}% | MaxDD: {maxdd*100:.2f}% | "
              f"Time: {elapsed:.0f}s")

    except Exception as e:
        elapsed = time.time() - t0
        metrics = {
            "model": model_name,
            "period": period_key,
            "period_label": label,
            "start": start,
            "end": end,
            "status": "failed",
            "elapsed_s": round(elapsed, 1),
            "error": str(e),
            "traceback": traceback.format_exc(),
        }
        print(f"  FAILED: {e}")
        traceback.print_exc()

    return metrics


def print_summary_table(all_results: list[dict]):
    """Print a formatted comparison table."""
    print(f"\n\n{'='*90}")
    print(f"  GENERALIZATION TEST RESULTS")
    print(f"{'='*90}")

    # Group by model
    models_seen = []
    for r in all_results:
        if r["model"] not in models_seen:
            models_seen.append(r["model"])

    periods_seen = []
    for r in all_results:
        if r["period"] not in periods_seen:
            periods_seen.append(r["period"])

    # Header
    header = f"{'Model':<10} {'Period':<8} {'Dates':<24} {'Sharpe':>8} {'Sortino':>8} {'CAGR':>8} {'MaxDD':>8} {'Time':>6}"
    print(f"\n{header}")
    print("-" * len(header))

    for model in models_seen:
        model_results = [r for r in all_results if r["model"] == model]
        for r in sorted(model_results, key=lambda x: x["period"]):
            if r["status"] == "success":
                sharpe = r["sharpe_ratio"]
                sortino = r["sortino_ratio"]
                cagr = r["annualized_return"] * 100
                maxdd = r["max_drawdown"] * 100
                elapsed = r["elapsed_s"]
                dates = f"{r['start'][:7]} to {r['end'][:7]}"
                print(f"{model:<10} {r['period']:<8} {dates:<24} {sharpe:>8.3f} {sortino:>8.3f} {cagr:>7.2f}% {maxdd:>7.2f}% {elapsed:>5.0f}s")
            else:
                dates = f"{r['start'][:7]} to {r['end'][:7]}"
                print(f"{model:<10} {r['period']:<8} {dates:<24} {'FAILED':>8}")
        print()

    # Cross-period summary per model
    print(f"\n{'='*70}")
    print(f"  CROSS-PERIOD SUMMARY (Mean +/- Std across periods)")
    print(f"{'='*70}")
    print(f"{'Model':<10} {'Avg Sharpe':>12} {'Std Sharpe':>12} {'Avg CAGR':>10} {'Avg MaxDD':>10} {'Consistency':>12}")
    print("-" * 66)

    for model in models_seen:
        successful = [r for r in all_results if r["model"] == model and r["status"] == "success"]
        if len(successful) < 2:
            print(f"{model:<10} {'N/A (too few results)':>52}")
            continue

        sharpes = [r["sharpe_ratio"] for r in successful if r["sharpe_ratio"] is not None]
        cagrs = [r["annualized_return"] * 100 for r in successful]
        maxdds = [r["max_drawdown"] * 100 for r in successful]

        import numpy as np
        avg_sharpe = np.mean(sharpes)
        std_sharpe = np.std(sharpes)
        avg_cagr = np.mean(cagrs)
        avg_maxdd = np.mean(maxdds)

        # Consistency = fraction of periods with Sharpe > 0.5
        consistent = sum(1 for s in sharpes if s > 0.5) / len(sharpes) * 100

        print(f"{model:<10} {avg_sharpe:>12.3f} {std_sharpe:>12.3f} {avg_cagr:>9.2f}% {avg_maxdd:>9.2f}% {consistent:>10.0f}%")

    # Best model per period
    print(f"\n{'='*50}")
    print(f"  BEST MODEL PER PERIOD (by Sharpe)")
    print(f"{'='*50}")

    for period_key in periods_seen:
        period_results = [r for r in all_results
                          if r["period"] == period_key and r["status"] == "success"
                          and r["sharpe_ratio"] is not None]
        if period_results:
            best = max(period_results, key=lambda x: x["sharpe_ratio"])
            label = best["period_label"]
            print(f"  Period {period_key} ({label}): {best['model'].upper()} "
                  f"(Sharpe {best['sharpe_ratio']:.3f})")


def main():
    parser = argparse.ArgumentParser(description="Generalization test across time periods")
    parser.add_argument("--models", type=str, default=",".join(MODELS),
                       help="Comma-separated models to test (default: kalman,bayesian,gbm)")
    parser.add_argument("--periods", type=str, default=",".join(PERIODS.keys()),
                       help="Comma-separated period keys to test (default: A,B,C,D)")
    args = parser.parse_args()

    models_to_test = [m.strip().lower() for m in args.models.split(",")]
    periods_to_test = [p.strip().upper() for p in args.periods.split(",")]

    # Validate
    for m in models_to_test:
        if m not in MODELS:
            print(f"Error: Unknown model '{m}'. Choose from: {MODELS}")
            sys.exit(1)
    for p in periods_to_test:
        if p not in PERIODS:
            print(f"Error: Unknown period '{p}'. Choose from: {list(PERIODS.keys())}")
            sys.exit(1)

    total_runs = len(models_to_test) * len(periods_to_test)
    print(f"GENERALIZATION TEST")
    print(f"Models: {models_to_test}")
    print(f"Periods: {periods_to_test}")
    print(f"Total runs: {total_runs}")
    print(f"Output: {OUTPUT_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []
    completed = 0

    # Run fast models first (kalman, bayesian), then slow (gbm)
    model_order = sorted(models_to_test, key=lambda m: {"kalman": 0, "bayesian": 1, "gbm": 2}.get(m, 99))

    for model in model_order:
        for period_key in sorted(periods_to_test):
            completed += 1
            print(f"\n[{completed}/{total_runs}] Starting {model} / Period {period_key}...")

            result = run_single_test(model, period_key, PERIODS[period_key])
            all_results.append(result)

            # Save individual result
            result_file = OUTPUT_DIR / f"result_{model}_{period_key}.json"
            with open(result_file, "w") as f:
                json.dump(result, f, indent=2, default=str)

            # Save running summary
            summary_file = OUTPUT_DIR / "all_results.json"
            with open(summary_file, "w") as f:
                json.dump(all_results, f, indent=2, default=str)

            print(f"  Saved to {result_file}")

    # Final summary
    print_summary_table(all_results)

    # Save final summary
    summary_file = OUTPUT_DIR / "all_results.json"
    with open(summary_file, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nAll results saved to {summary_file}")


if __name__ == "__main__":
    main()
