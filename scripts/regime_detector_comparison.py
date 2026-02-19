"""
Regime Detector Comparison: HMM vs BOCPD vs Consensus.

Tests whether combining both detectors (consensus) outperforms either alone.
Uses the winning model pair (Kalman + GBM, precision-weighted) for all runs.

Configurations:
  1. HMM only (legacy)
  2. BOCPD only (current default)
  3. Consensus (both must agree for risk_on; conservative merge)

Usage: python scripts/regime_detector_comparison.py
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
OUTPUT_DIR = Path("runs/regime_comparison")

# Test configs: (label, detector_type)
CONFIGS = [
    ("HMM_only",   "hmm"),
    ("BOCPD_only", "bocpd"),
    ("Consensus",  "consensus"),
]


def run_detector(label, detector_type, weekly_prices, weekly_returns, processed_dir):
    """Run a single backtest with given detector type."""
    print(f"\n{'='*60}")
    print(f"  {label}: detector={detector_type}")
    print(f"{'='*60}")

    settings = load_config(CONFIG_PATH)
    settings.universe.tickers = list(weekly_prices.columns)
    settings.data.start_date = START
    settings.data.end_date = END
    settings.data.processed_dir = processed_dir

    # Use winning model combo: Kalman + GBM, precision-weighted
    settings.models.enabled_models = ["kalman", "gbm"]
    settings.signals.combination_method = "precision_weighted"

    # Disable agents
    settings.evaluation.agents.enabled = False

    # Set detector type
    settings.regime.detector = detector_type
    settings.regime.bocpd_features_enabled = False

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
            "detector": detector_type,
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
        sortino = metrics["sortino"] or 0
        print(f"  -> Sharpe={sharpe:.3f}  Sortino={sortino:.3f}  CAGR={cagr:.2f}%  MaxDD={maxdd:.2f}%  ({elapsed:.0f}s)")
        return metrics

    except Exception as e:
        elapsed = time.time() - t0
        print(f"  -> FAILED: {e} ({elapsed:.0f}s)")
        traceback.print_exc()
        return {
            "label": label,
            "detector": detector_type,
            "status": "failed",
            "elapsed_s": round(elapsed, 1),
            "error": str(e),
        }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  REGIME DETECTOR COMPARISON")
    print(f"  Models: Kalman + GBM (precision-weighted)")
    print(f"  Period: {START} to {END}")
    print(f"  Configs: {len(CONFIGS)}")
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
    print(f"Data: {len(weekly_returns)} weekly returns")

    # Run all configs
    results = []
    overall_start = time.time()

    for i, (label, detector_type) in enumerate(CONFIGS, 1):
        print(f"\n[{i}/{len(CONFIGS)}] Running {label}...")
        metrics = run_detector(label, detector_type, weekly_prices, weekly_returns, processed_dir)
        results.append(metrics)

    overall_elapsed = time.time() - overall_start

    # Print comparison table
    print("\n")
    print("=" * 80)
    print("  REGIME DETECTOR COMPARISON RESULTS")
    print("=" * 80)
    print(f"{'Detector':<14} {'Sharpe':>8} {'Sortino':>8} {'CAGR%':>8} {'MaxDD%':>8} {'Vol%':>8} {'Time':>6}")
    print("-" * 80)

    for r in results:
        if r["status"] != "success":
            print(f"  {r['label']:<14} FAILED: {r.get('error', '?')}")
            continue
        sharpe = f"{r['sharpe']:.3f}" if r.get("sharpe") is not None else "N/A"
        sortino = f"{r['sortino']:.3f}" if r.get("sortino") is not None else "N/A"
        cagr = f"{r['cagr']*100:.2f}" if r.get("cagr") is not None else "N/A"
        maxdd = f"{r['max_dd']*100:.2f}" if r.get("max_dd") is not None else "N/A"
        vol = f"{r['volatility']*100:.2f}" if r.get("volatility") is not None else "N/A"
        time_s = f"{r['elapsed_s']:.0f}s"
        print(f"  {r['label']:<14} {sharpe:>8} {sortino:>8} {cagr:>8} {maxdd:>8} {vol:>8} {time_s:>6}")

    # Summary
    successful = [r for r in results if r["status"] == "success" and r.get("sharpe") is not None]
    if successful:
        best = max(successful, key=lambda r: r["sharpe"])
        print(f"\n  Best: {best['label']} (Sharpe={best['sharpe']:.3f})")

    print(f"\n  Total time: {overall_elapsed/60:.1f} minutes")

    # Save
    with open(OUTPUT_DIR / "results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"  Results saved to {OUTPUT_DIR / 'results.json'}")


if __name__ == "__main__":
    main()
