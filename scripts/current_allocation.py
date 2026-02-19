"""
Current Portfolio Allocation Recommender.

Runs the backtest engine up to the latest available market data
and prints the most recent recommended portfolio weights.

Usage:
    python scripts/current_allocation.py [--config CONFIG] [--agents]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.data import (
    DataPreprocessor,
    FeatureEngine,
    download_and_process,
)
from src.backtest import BacktestEngineV2


def main() -> None:
    parser = argparse.ArgumentParser(description="Show current recommended portfolio allocation")
    parser.add_argument("--config", "-c", default="config/tuned.yaml", help="Config file")
    parser.add_argument("--universe", "-u", default=None, help="Override tickers (comma-separated)")
    parser.add_argument("--agents", action="store_true", help="Enable LLM agents (slower)")
    parser.add_argument("--start", default="2024-01-01", help="Backtest start date")
    args = parser.parse_args()

    t0 = time.time()

    # Load config
    if args.agents:
        config_path = "config/agent_test.yaml"
    else:
        config_path = args.config

    settings = load_config(config_path)

    # Parse universe
    if args.universe:
        tickers = [t.strip().upper() for t in args.universe.split(",")]
    else:
        tickers = list(settings.universe.tickers)

    print("=" * 60)
    print("CURRENT PORTFOLIO ALLOCATION RECOMMENDER")
    print("=" * 60)
    print(f"Universe : {', '.join(tickers)}")
    print(f"Config   : {config_path}")
    print(f"Agents   : {'ON' if args.agents else 'OFF'}")
    print(f"Start    : {args.start}")
    print(f"End      : latest available data")
    print("=" * 60)

    # Download data up to today
    end_date = pd.Timestamp.now().strftime("%Y-%m-%d")
    warmup_years = 3
    data_start = pd.Timestamp(args.start) - pd.DateOffset(years=warmup_years)
    data_start_str = data_start.strftime("%Y-%m-%d")

    output_path = Path("runs/current_allocation")
    output_path.mkdir(parents=True, exist_ok=True)
    processed_dir = output_path / "data" / "processed"

    print(f"\n[1/3] Downloading data from {data_start_str} to {end_date}...")
    weekly_prices, weekly_returns, fingerprint = download_and_process(
        tickers=tickers,
        start_date=data_start_str,
        end_date=end_date,
        cache_dir=processed_dir,
        force_adj_close=True,
    )
    print(f"       {len(weekly_returns)} weekly returns, last date: {weekly_returns.index[-1].strftime('%Y-%m-%d')}")

    # Configure settings
    settings.universe.tickers = list(weekly_prices.columns)
    settings.data.start_date = args.start
    settings.data.end_date = end_date
    settings.data.raw_dir = output_path / "data" / "raw"
    settings.data.processed_dir = processed_dir
    settings.logging.artifacts_dir = output_path
    settings.evaluation.enable_decision_trace = True
    settings.evaluation.enable_benchmarks = False  # Skip benchmarks for speed

    # If not using agents, disable LLM agents
    if not args.agents:
        settings.evaluation.agents.enable_llm_agents = False

    # Build engine
    print("[2/3] Running backtest engine...")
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
    start_dt = pd.Timestamp(args.start)
    end_dt = pd.Timestamp(end_date)
    result = engine.run(start_date=start_dt, end_date=end_dt)

    elapsed = time.time() - t0

    # Extract latest weights
    print("[3/3] Extracting latest allocation...\n")

    if not result.rebalance_records:
        print("ERROR: No rebalance records produced.")
        sys.exit(1)

    last_record = result.rebalance_records[-1]
    last_date = last_record.date

    # Get weights from the last rebalance
    weights = last_record.weights
    # Sort by absolute weight descending
    sorted_weights = sorted(weights.items(), key=lambda x: abs(x[1]), reverse=True)

    print("=" * 60)
    print(f"RECOMMENDED ALLOCATION  (as of {last_date.strftime('%Y-%m-%d')})")
    print("=" * 60)
    print(f"{'Asset':<8} {'Weight':>10} {'Direction':<10}")
    print("-" * 30)

    total_long = 0.0
    total_short = 0.0
    for ticker, w in sorted_weights:
        direction = "LONG" if w > 0.001 else ("SHORT" if w < -0.001 else "FLAT")
        if w > 0:
            total_long += w
        else:
            total_short += w
        print(f"{ticker:<8} {w:>9.1%}  {direction}")

    print("-" * 30)
    print(f"{'TOTAL':<8} {sum(w for _, w in sorted_weights):>9.1%}")
    print(f"{'Long':<8} {total_long:>9.1%}")
    print(f"{'Short':<8} {total_short:>9.1%}")

    # Show regime info if available
    if result.decision_trace_records:
        last_trace = result.decision_trace_records[-1]
        regime = last_trace.regime_state or {}
        regime_label = regime.get('regime_label', 'N/A')
        print(f"\n{'Regime':<12}: {regime_label}")
        entropy = regime.get('regime_entropy')
        if entropy is not None:
            print(f"{'Entropy':<12}: {entropy:.3f}")
        erl = regime.get('bocpd_erl')
        if erl is not None:
            print(f"{'ERL':<12}: {erl:.1f}")
        shift = last_trace.shift_state or {}
        shift_detected = shift.get('shift_detected')
        if shift_detected is not None:
            print(f"{'Shift':<12}: {'YES' if shift_detected else 'No'}")
        if last_trace.confidence_score is not None:
            # confidence_score may be a raw value (0-100+) or fraction (0-1)
            cs = last_trace.confidence_score
            if cs > 1:
                print(f"{'Confidence':<12}: {cs:.1f}%")
            else:
                print(f"{'Confidence':<12}: {cs:.1%}")

    # Show agent summary if available
    if result.decision_trace_records:
        agent_out = last_trace.agent_outputs or {}
        agent_summary = agent_out.get('summary', '')
        if agent_summary:
            print(f"\nAgent Analysis:\n{agent_summary[:500]}")

    # Performance summary
    print(f"\n{'='*60}")
    print("BACKTEST METRICS (full period)")
    print(f"{'='*60}")
    print(f"  Sharpe Ratio    : {result.metrics.get('sharpe_ratio', 0):.2f}")
    print(f"  Sortino Ratio   : {result.metrics.get('sortino_ratio', 0):.2f}")
    print(f"  CAGR            : {result.metrics.get('annualized_return', 0):.1%}")
    print(f"  Max Drawdown    : {result.metrics.get('max_drawdown', 0):.1%}")
    print(f"  Rebalances      : {len(result.rebalance_records)}")
    print(f"  Elapsed         : {elapsed:.0f}s")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
