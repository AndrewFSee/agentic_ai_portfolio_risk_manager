"""
Ensemble vs Single Model Comparison Test.

Tests all meaningful combinations of models and aggregation methods to determine
whether a single model or multi-model ensemble produces better risk-adjusted returns.

Configurations tested:
  SINGLE MODELS:
    1. GBM only
    2. Kalman only
    3. Bayesian only
  
  TWO-MODEL ENSEMBLES (equal_weight + precision_weighted):
    4-5.   Kalman + Bayesian
    6-7.   Kalman + GBM
    8-9.   Bayesian + GBM
  
  THREE-MODEL ENSEMBLES (equal_weight + precision_weighted + pick_best):
    10-12. Kalman + Bayesian + GBM

Usage: python scripts/ensemble_comparison.py
"""
import json
import signal
import sys
import time
import traceback
import warnings
from pathlib import Path

signal.signal(signal.SIGINT, signal.SIG_IGN)
signal.signal(signal.SIGBREAK, signal.SIG_IGN)
warnings.filterwarnings("ignore")

import pandas as pd
from loguru import logger

logger.remove()

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import load_config
from src.backtest import BacktestEngineV2
from src.data import DataPreprocessor, FeatureEngine, download_and_process

CONFIG_PATH = "config/tuned.yaml"
START = "2019-01-01"
END = "2024-12-31"
TICKERS = ["SPY", "QQQ", "GLD", "TLT", "IEF"]
OUTPUT_DIR = Path("runs/ensemble_comparison")

# All test configurations: (label, enabled_models, combination_method)
CONFIGS = [
    # --- Single models ---
    ("GBM_only",       ["gbm"],                "equal_weight"),
    ("Kalman_only",    ["kalman"],              "equal_weight"),
    ("Bayesian_only",  ["bayesian"],            "equal_weight"),
    
    # --- Two-model ensembles ---
    ("K+B_equal",      ["kalman", "bayesian"],  "equal_weight"),
    ("K+B_precision",  ["kalman", "bayesian"],  "precision_weighted"),
    ("K+G_equal",      ["kalman", "gbm"],       "equal_weight"),
    ("K+G_precision",  ["kalman", "gbm"],       "precision_weighted"),
    ("B+G_equal",      ["bayesian", "gbm"],     "equal_weight"),
    ("B+G_precision",  ["bayesian", "gbm"],     "precision_weighted"),
    
    # --- Three-model ensembles ---
    ("All3_equal",     ["kalman", "bayesian", "gbm"], "equal_weight"),
    ("All3_precision", ["kalman", "bayesian", "gbm"], "precision_weighted"),
    ("All3_pickbest",  ["kalman", "bayesian", "gbm"], "pick_best_by_validation"),
]


def run_config(label, models, combination_method, weekly_prices, weekly_returns, processed_dir):
    """Run a single backtest configuration and return metrics."""
    print(f"\n{'='*60}")
    print(f"  {label}: models={models}, agg={combination_method}")
    print(f"{'='*60}")
    
    settings = load_config(CONFIG_PATH)
    settings.universe.tickers = list(weekly_prices.columns)
    settings.data.start_date = START
    settings.data.end_date = END
    settings.data.processed_dir = processed_dir
    settings.models.enabled_models = models
    settings.signals.combination_method = combination_method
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
    
    t0 = time.time()
    try:
        result = engine.run(
            start_date=pd.Timestamp(START),
            end_date=pd.Timestamp(END),
        )
        elapsed = time.time() - t0
        
        metrics = {
            "label": label,
            "models": models,
            "combination_method": combination_method,
            "status": "success",
            "elapsed_s": round(elapsed, 1),
            "sharpe": result.metrics.get("sharpe_ratio"),
            "sortino": result.metrics.get("sortino_ratio"),
            "cagr": result.metrics.get("annualized_return"),
            "max_dd": result.metrics.get("max_drawdown"),
            "volatility": result.metrics.get("annualized_volatility"),
            "rebalances": len(result.rebalance_records),
            "fallbacks": result.fallback_count,
        }
        
        sharpe = metrics["sharpe"] or 0
        cagr = (metrics["cagr"] or 0) * 100
        maxdd = (metrics["max_dd"] or 0) * 100
        print(f"  -> Sharpe={sharpe:.3f}  CAGR={cagr:.2f}%  MaxDD={maxdd:.2f}%  ({elapsed:.0f}s)")
        return metrics
        
    except Exception as e:
        elapsed = time.time() - t0
        print(f"  -> FAILED: {e} ({elapsed:.0f}s)")
        traceback.print_exc()
        return {
            "label": label,
            "models": models,
            "combination_method": combination_method,
            "status": "failed",
            "elapsed_s": round(elapsed, 1),
            "error": str(e),
        }


def print_results_table(results):
    """Print a formatted comparison table."""
    print("\n")
    print("=" * 100)
    print("  ENSEMBLE vs SINGLE MODEL COMPARISON RESULTS")
    print("=" * 100)
    
    # Header
    print(f"{'Config':<20} {'Models':<22} {'Agg Method':<20} {'Sharpe':>7} {'Sortino':>8} {'CAGR%':>7} {'MaxDD%':>8} {'Time':>6}")
    print("-" * 100)
    
    # Group: Singles
    print("--- SINGLE MODELS ---")
    for r in results:
        if len(r.get("models", [])) == 1 and r["status"] == "success":
            _print_row(r)
    
    # Group: Two-model
    print("--- TWO-MODEL ENSEMBLES ---")
    for r in results:
        if len(r.get("models", [])) == 2 and r["status"] == "success":
            _print_row(r)
    
    # Group: Three-model
    print("--- THREE-MODEL ENSEMBLES ---")
    for r in results:
        if len(r.get("models", [])) == 3 and r["status"] == "success":
            _print_row(r)
    
    # Failed
    failed = [r for r in results if r["status"] != "success"]
    if failed:
        print("--- FAILED ---")
        for r in failed:
            print(f"  {r['label']:<20} {str(r.get('models','')):<22} ERROR: {r.get('error','?')}")
    
    # Summary
    successful = [r for r in results if r["status"] == "success" and r.get("sharpe") is not None]
    if successful:
        best = max(successful, key=lambda r: r["sharpe"])
        worst = min(successful, key=lambda r: r["sharpe"])
        singles = [r for r in successful if len(r.get("models", [])) == 1]
        ensembles = [r for r in successful if len(r.get("models", [])) > 1]
        
        print("\n" + "=" * 100)
        print("  SUMMARY")
        print("=" * 100)
        print(f"  Best overall:  {best['label']:<20} Sharpe={best['sharpe']:.3f}")
        print(f"  Worst overall: {worst['label']:<20} Sharpe={worst['sharpe']:.3f}")
        
        if singles:
            best_single = max(singles, key=lambda r: r["sharpe"])
            print(f"  Best single:   {best_single['label']:<20} Sharpe={best_single['sharpe']:.3f}")
        
        if ensembles:
            best_ens = max(ensembles, key=lambda r: r["sharpe"])
            print(f"  Best ensemble: {best_ens['label']:<20} Sharpe={best_ens['sharpe']:.3f}")
        
        if singles and ensembles:
            bs = max(singles, key=lambda r: r["sharpe"])["sharpe"]
            be = max(ensembles, key=lambda r: r["sharpe"])["sharpe"]
            winner = "SINGLE MODEL" if bs >= be else "ENSEMBLE"
            delta = abs(bs - be)
            print(f"\n  >>> WINNER: {winner} (delta={delta:.3f} Sharpe)")


def _print_row(r):
    models_str = "+".join(m[0].upper() for m in r["models"])
    sharpe = f"{r['sharpe']:.3f}" if r.get("sharpe") is not None else "N/A"
    sortino = f"{r['sortino']:.3f}" if r.get("sortino") is not None else "N/A"
    cagr = f"{r['cagr']*100:.2f}" if r.get("cagr") is not None else "N/A"
    maxdd = f"{r['max_dd']*100:.2f}" if r.get("max_dd") is not None else "N/A"
    time_s = f"{r['elapsed_s']:.0f}s"
    print(f"  {r['label']:<20} {models_str:<22} {r['combination_method']:<20} {sharpe:>7} {sortino:>8} {cagr:>7} {maxdd:>8} {time_s:>6}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("  ENSEMBLE vs SINGLE MODEL COMPARISON")
    print(f"  Period: {START} to {END}")
    print(f"  Tickers: {TICKERS}")
    print(f"  Configs to test: {len(CONFIGS)}")
    print("=" * 60)
    
    # Download data once
    processed_dir = OUTPUT_DIR / "data" / "processed"
    warmup_years = 3
    data_start = pd.Timestamp(START) - pd.DateOffset(years=warmup_years)
    
    print("\nDownloading data...")
    weekly_prices, weekly_returns, fingerprint = download_and_process(
        tickers=TICKERS,
        start_date=data_start.strftime("%Y-%m-%d"),
        end_date=END,
        cache_dir=processed_dir,
        force_adj_close=True,
    )
    print(f"Data: {len(weekly_returns)} weekly returns, {len(weekly_prices)} prices")
    
    # Run all configs
    results = []
    total = len(CONFIGS)
    overall_start = time.time()
    
    for i, (label, models, agg) in enumerate(CONFIGS, 1):
        print(f"\n[{i}/{total}] Running {label}...")
        metrics = run_config(label, models, agg, weekly_prices, weekly_returns, processed_dir)
        results.append(metrics)
        
        # Save intermediate results
        with open(OUTPUT_DIR / "results.json", "w") as f:
            json.dump(results, f, indent=2, default=str)
    
    overall_elapsed = time.time() - overall_start
    
    # Print comparison table
    print_results_table(results)
    print(f"\n  Total time: {overall_elapsed/60:.1f} minutes")
    
    # Save final results
    with open(OUTPUT_DIR / "results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Results saved to {OUTPUT_DIR / 'results.json'}")


if __name__ == "__main__":
    main()
