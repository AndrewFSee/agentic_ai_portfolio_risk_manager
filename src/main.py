"""
CLI entrypoint for the Portfolio Construction Agent.

Usage:
    python -m src.main data download
    python -m src.main data process
    python -m src.main data features
    python -m src.main backtest run --config config/default.yaml
    python -m src.main backtest run --config config/default.yaml --dry-run
"""

import sys
from pathlib import Path

import click
import pandas as pd
from dotenv import load_dotenv
from loguru import logger

from src.config import Settings, load_config

# Load .env file for API keys
load_dotenv()


# Configure loguru
def setup_logging(level: str = "INFO") -> None:
    """Configure loguru logger."""
    logger.remove()  # Remove default handler
    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level=level,
    )
    logger.add(
        "logs/portfolio_agent.log",
        rotation="10 MB",
        retention="7 days",
        level="DEBUG",
    )


@click.group()
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose logging")
def cli(verbose: bool) -> None:
    """Portfolio Construction Agent CLI."""
    level = "DEBUG" if verbose else "INFO"
    setup_logging(level)


# =============================================================================
# Data Commands
# =============================================================================


@cli.group()
def data() -> None:
    """Data pipeline commands."""
    pass


@data.command()
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True),
    default="config/default.yaml",
    help="Path to configuration file",
)
@click.option(
    "--output",
    "-o",
    type=click.Path(),
    default="data/raw/prices.parquet",
    help="Output path for price data",
)
def download(config: str, output: str) -> None:
    """Download historical price data from yfinance."""
    from src.data import DataDownloader
    
    settings = load_config(config)
    
    downloader = DataDownloader(
        universe_config=settings.universe,
        data_config=settings.data,
    )
    
    logger.info("Downloading data...")
    data_dict = downloader.download_all()
    
    # Combine all tickers into a single prices DataFrame
    prices_list = []
    for ticker, df in data_dict.items():
        if df is not None and len(df) > 0:
            # Extract close price (columns are lowercase after download)
            if "close" in df.columns:
                prices_list.append(df["close"].rename(ticker))
            elif "adj close" in df.columns:
                prices_list.append(df["adj close"].rename(ticker))
            elif "Close" in df.columns:
                prices_list.append(df["Close"].rename(ticker))
            elif "Adj Close" in df.columns:
                prices_list.append(df["Adj Close"].rename(ticker))
            else:
                logger.warning(f"No close column found for {ticker}, columns: {df.columns.tolist()}")
    
    if not prices_list:
        logger.error("No data downloaded")
        return
    
    prices = pd.concat(prices_list, axis=1)
    
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(output_path)
    
    logger.info(f"Saved {len(prices)} rows to {output_path}")


@data.command()
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True),
    default="config/default.yaml",
    help="Path to configuration file",
)
@click.option(
    "--input",
    "-i",
    "input_path",
    type=click.Path(exists=True),
    default="data/raw/prices.parquet",
    help="Input path for raw price data",
)
@click.option(
    "--output",
    "-o",
    type=click.Path(),
    default="data/processed/weekly_prices.parquet",
    help="Output path for processed data",
)
def process(config: str, input_path: str, output: str) -> None:
    """Preprocess raw price data (weekly resampling)."""
    import pandas as pd
    from src.data import DataPreprocessor
    
    settings = load_config(config)
    
    prices = pd.read_parquet(input_path)
    
    preprocessor = DataPreprocessor(
        universe_config=settings.universe,
        data_config=settings.data,
    )
    
    logger.info("Processing data...")
    weekly_prices, weekly_returns = preprocessor.process_all()
    
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    weekly_prices.to_parquet(output_path)
    
    # Also save returns
    returns_path = output_path.parent / "weekly_returns.parquet"
    weekly_returns.to_parquet(returns_path)
    
    logger.info(f"Saved {len(weekly_prices)} rows to {output_path}")
    logger.info(f"Saved {len(weekly_returns)} rows to {returns_path}")


@data.command()
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True),
    default="config/default.yaml",
    help="Path to configuration file",
)
@click.option(
    "--input",
    "-i",
    "input_path",
    type=click.Path(exists=True),
    default="data/processed/weekly_prices.parquet",
    help="Input path for weekly price data",
)
@click.option(
    "--output",
    "-o",
    type=click.Path(),
    default="data/processed/features.parquet",
    help="Output path for feature data",
)
def features(config: str, input_path: str, output: str) -> None:
    """Engineer features from price data."""
    import pandas as pd
    from src.data import FeatureEngine
    
    settings = load_config(config)
    
    prices = pd.read_parquet(input_path)
    
    # Load returns (should have been saved by process step)
    returns_path = Path(input_path).parent / "weekly_returns.parquet"
    if not returns_path.exists():
        logger.error(f"Returns file not found: {returns_path}")
        logger.info("Please run 'data process' first to generate returns")
        return
    
    returns = pd.read_parquet(returns_path)
    
    # Engineer features
    engine = FeatureEngine(
        universe_config=settings.universe,
        feature_config=settings.features,
        processed_dir=Path(settings.data.processed_dir),
    )
    
    logger.info("Engineering features...")
    feature_data = engine.compute_features(returns, prices)
    
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    feature_data.to_parquet(output_path)
    
    logger.info(f"Saved features with shape {feature_data.shape} to {output_path}")


# =============================================================================
# Backtest Commands
# =============================================================================


@cli.group()
def backtest() -> None:
    """Backtesting commands."""
    pass


@backtest.command()
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True),
    default="config/default.yaml",
    help="Path to configuration file",
)
@click.option(
    "--prices",
    "-p",
    type=click.Path(exists=True),
    default="data/processed/weekly_prices.parquet",
    help="Path to weekly price data",
)
@click.option(
    "--features",
    "-f",
    type=click.Path(exists=True),
    default="data/processed/features.parquet",
    help="Path to feature data",
)
@click.option(
    "--output-dir",
    "-o",
    type=click.Path(),
    default="artifacts",
    help="Output directory for artifacts",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Validate configuration without running backtest",
)
def run(
    config: str,
    prices: str,
    features: str,
    output_dir: str,
    dry_run: bool,
) -> None:
    """Run walk-forward backtest."""
    import pandas as pd
    from src.backtest import BacktestEngine
    from src.data import DataPreprocessor, FeatureEngine
    from src.logging import ArtifactLogger
    
    settings = load_config(config)
    
    if dry_run:
        logger.info("Dry run mode - validating configuration...")
        logger.info(f"Universe: {settings.universe.tickers}")
        logger.info(f"Models: {settings.models.enabled_models}")
        logger.info(f"Constraints: {settings.constraints}")
        logger.info("Configuration is valid!")
        return
    
    logger.info("Loading data...")
    # Note: The engine loads data internally, but we validate paths exist
    prices_path = Path(prices)
    features_path = Path(features)
    
    if not prices_path.exists():
        logger.error(f"Prices file not found: {prices_path}")
        return
    
    if not features_path.exists():
        logger.error(f"Features file not found: {features_path}")
        return
    
    logger.info("Initializing backtest engine...")
    
    # Create preprocessor and feature engine
    preprocessor = DataPreprocessor(
        universe_config=settings.universe,
        data_config=settings.data,
    )
    
    feature_engine = FeatureEngine(
        universe_config=settings.universe,
        feature_config=settings.features,
        processed_dir=Path(settings.data.processed_dir),
    )
    
    # Create engine
    engine = BacktestEngine(
        settings=settings,
        preprocessor=preprocessor,
        feature_engine=feature_engine,
    )
    
    logger.info("Running backtest...")
    result = engine.run()
    
    logger.info("Saving artifacts...")
    # Override artifacts dir
    settings.logging.artifacts_dir = Path(output_dir)
    artifact_logger = ArtifactLogger(settings.logging)
    artifact_logger.save_all(result, settings)
    
    # Print summary
    click.echo("\n" + "=" * 60)
    click.echo(result.summary())
    click.echo("=" * 60)


@backtest.command()
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True),
    default="config/default.yaml",
    help="Path to configuration file",
)
def validate(config: str) -> None:
    """Validate configuration file."""
    try:
        settings = load_config(config)
        click.echo(f"✅ Configuration is valid!")
        click.echo(f"   Universe: {settings.universe.tickers}")
        click.echo(f"   Models: {settings.models.enabled_models}")
        click.echo(f"   Volatility target: {settings.constraints.volatility_target_annual:.1%}")
        click.echo(f"   Max leverage: {settings.constraints.gross_leverage_max}")
    except Exception as e:
        click.echo(f"❌ Configuration error: {e}")
        sys.exit(1)


@backtest.command("sanity")
@click.option(
    "--output-dir",
    "-o",
    type=click.Path(),
    default="artifacts/sanity_run",
    help="Output directory for artifacts",
)
def sanity_run(output_dir: str) -> None:
    """
    Run end-to-end sanity check with short data (2018-2020).
    
    This command:
    - Downloads data for a short date range (2017-2020)
    - Runs full pipeline: data → features → signals → optimization → stress → backtest
    - Produces diagnostic artifact with per-rebalance metrics
    - Completes in under 60 seconds
    
    Use this to validate the system before running full backtests.
    """
    import time
    import pandas as pd
    from src.data import DataDownloader, DataPreprocessor, FeatureEngine
    from src.backtest import BacktestEngine
    from src.logging import ArtifactLogger
    
    start_time = time.time()
    
    # Load sanity config
    sanity_config_path = Path("config/sanity.yaml")
    if not sanity_config_path.exists():
        click.echo(f"❌ Sanity config not found: {sanity_config_path}")
        sys.exit(1)
    
    settings = load_config(sanity_config_path)
    logger.info("=" * 60)
    logger.info("SANITY RUN - End-to-end validation")
    logger.info("=" * 60)
    
    # Step 1: Download data
    logger.info("[1/5] Downloading data...")
    downloader = DataDownloader(
        tickers=settings.universe.tickers,
        start_date=settings.data.start_date,
        end_date=settings.data.end_date,
    )
    prices = downloader.download()
    
    raw_path = settings.data.raw_dir / "sanity_prices.parquet"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(raw_path)
    logger.info(f"  Downloaded {len(prices)} daily observations")
    
    # Step 2: Preprocess
    logger.info("[2/5] Preprocessing to weekly...")
    
    # Manual weekly resampling for sanity run
    weekly_prices = prices.resample("W-FRI").last()
    weekly_returns = weekly_prices.pct_change().dropna()
    
    # Save for preprocessor
    processed_dir = settings.data.processed_dir
    processed_dir.mkdir(parents=True, exist_ok=True)
    weekly_prices.to_parquet(processed_dir / "prices.parquet")
    weekly_returns.to_parquet(processed_dir / "returns.parquet")
    logger.info(f"  Processed {len(weekly_returns)} weekly returns")
    
    # Step 3: Initialize components
    logger.info("[3/5] Initializing components...")
    preprocessor = DataPreprocessor(settings.universe, settings.data)
    feature_engine = FeatureEngine(
        settings.universe,
        settings.features,
        processed_dir,
    )
    
    # Step 4: Backtest
    logger.info("[4/5] Running backtest with sanity checks...")
    engine = BacktestEngine(settings, preprocessor, feature_engine)
    result = engine.run()
    
    # Step 5: Save artifacts
    logger.info("[5/5] Saving artifacts...")
    settings.logging.artifacts_dir = Path(output_dir)
    artifact_logger = ArtifactLogger(settings.logging, run_id="sanity")
    artifact_logger.save_all(result, settings)
    
    elapsed = time.time() - start_time
    
    # Summary
    logger.info("=" * 60)
    logger.info("SANITY RUN COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Elapsed time: {elapsed:.1f} seconds")
    logger.info(f"Rebalances: {len(result.weights_history)}")
    logger.info(f"Fallback used: {result.fallback_count} times")
    logger.info(f"Stress scaled: {result.stress_scaled_count} times")
    logger.info(f"Constraint violations: {len(result.constraint_violations)}")
    
    # Assertions for sanity check
    if elapsed > 60:
        click.echo(f"⚠️  Warning: Sanity run took {elapsed:.1f}s (target: <60s)")
    
    if len(result.weights_history) < 10:
        click.echo(f"❌ Too few rebalances: {len(result.weights_history)}")
        sys.exit(1)
    
    click.echo("\n" + "=" * 60)
    click.echo(result.summary())
    click.echo("=" * 60)
    click.echo(f"\n✅ Sanity run passed in {elapsed:.1f}s")
    click.echo(f"   Artifacts saved to: {output_dir}/sanity/")


@backtest.command("v2")
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True),
    default="config/default.yaml",
    help="Path to configuration file",
)
@click.option(
    "--output-dir",
    "-o",
    type=click.Path(),
    default="artifacts",
    help="Output directory for artifacts",
)
@click.option(
    "--max-rebalances",
    "-n",
    type=int,
    default=None,
    help="Maximum number of rebalances (for testing)",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Validate configuration without running backtest",
)
def backtest_v2(
    config: str,
    output_dir: str,
    max_rebalances: int | None,
    dry_run: bool,
) -> None:
    """
    Run walk-forward backtest V2 with calibration.
    
    This command runs the enhanced backtest engine with:
    - Proper train/validation/backtest splits per rebalance date
    - Sigma calibration using validation residuals
    - Model selection logging with aggregator weights
    - Comprehensive artifacts (weights, returns, calibration stats, reports)
    
    Example:
        python -m src.main backtest v2 --config config/default.yaml
    """
    import time
    from pathlib import Path
    
    from src.backtest import BacktestEngineV2
    from src.data import DataPreprocessor, FeatureEngine
    from src.logging import ArtifactLogger
    
    settings = load_config(config)
    
    if dry_run:
        logger.info("Dry run mode - validating configuration...")
        logger.info(f"Universe: {settings.universe.tickers}")
        logger.info(f"Models: {settings.models.enabled_models}")
        logger.info(f"Split config: {settings.evaluation.split}")
        logger.info(f"Calibration: {settings.evaluation.calibration}")
        logger.info("Configuration is valid!")
        return
    
    start_time = time.time()
    
    logger.info("=" * 70)
    logger.info("BACKTEST V2 - Walk-forward with calibration")
    logger.info("=" * 70)
    logger.info(f"Universe: {settings.universe.tickers}")
    logger.info(f"Models: {settings.models.enabled_models}")
    
    # Initialize components
    logger.info("Initializing components...")
    
    preprocessor = DataPreprocessor(
        universe_config=settings.universe,
        data_config=settings.data,
    )
    
    feature_engine = FeatureEngine(
        universe_config=settings.universe,
        feature_config=settings.features,
        processed_dir=Path(settings.data.processed_dir),
    )
    
    # Create V2 engine
    engine = BacktestEngineV2(
        settings=settings,
        preprocessor=preprocessor,
        feature_engine=feature_engine,
    )
    
    # Run backtest
    logger.info("Running backtest...")
    
    # Parse date filters from config
    start_date = None
    end_date = None
    if settings.data.start_date:
        start_date = pd.Timestamp(settings.data.start_date)
    if settings.data.end_date:
        end_date = pd.Timestamp(settings.data.end_date)
    
    result = engine.run(
        max_rebalances=max_rebalances,
        start_date=start_date,
        end_date=end_date,
    )
    
    elapsed = time.time() - start_time
    
    # Save artifacts
    logger.info("Saving artifacts...")
    settings.logging.artifacts_dir = Path(output_dir)
    artifact_logger = ArtifactLogger(settings.logging)
    artifact_logger.save_all_v2(result, settings)
    
    # Summary
    logger.info("=" * 70)
    logger.info("BACKTEST V2 COMPLETE")
    logger.info("=" * 70)
    logger.info(f"Elapsed time: {elapsed:.1f} seconds")
    logger.info(f"Rebalances: {len(result.rebalance_records)}")
    logger.info(f"Constraint violations: {result.total_constraint_violations}")
    
    click.echo("\n" + result.summary())
    click.echo(f"\n✅ Backtest V2 complete in {elapsed:.1f}s")
    click.echo(f"   Artifacts saved to: {artifact_logger.run_dir}")
    
    # Ingest decision traces into RAG store (if enabled)
    if settings.rag.enabled and settings.rag.enable_decisions and result.decision_trace_records:
        try:
            from src.rag.ingest import ingest_backtest_traces
            rag_config = settings.rag.to_rag_config()
            n = ingest_backtest_traces(result, config=rag_config)
            click.echo(f"   📚 RAG: ingested {n} decision traces")
        except Exception as e:
            logger.warning(f"RAG ingestion failed (non-fatal): {e}")
            click.echo(f"   ⚠️  RAG ingestion failed: {e}")


# =============================================================================
# Report Commands
# =============================================================================


@cli.group()
def report() -> None:
    """Reporting commands."""
    pass


@report.command()
@click.argument("artifacts_dir", type=click.Path(exists=True))
def show(artifacts_dir: str) -> None:
    """Display backtest summary from artifacts."""
    artifacts_path = Path(artifacts_dir)
    
    summary_path = artifacts_path / "summary.txt"
    if summary_path.exists():
        with open(summary_path) as f:
            click.echo(f.read())
    else:
        click.echo(f"No summary found in {artifacts_dir}")


@report.command()
@click.argument("artifacts_dir", type=click.Path(exists=True))
@click.option("--format", "-f", type=click.Choice(["table", "csv"]), default="table")
def weights(artifacts_dir: str, format: str) -> None:
    """Display weights history from artifacts."""
    import pandas as pd
    
    artifacts_path = Path(artifacts_dir)
    weights_path = artifacts_path / "weights_history.parquet"
    
    if not weights_path.exists():
        click.echo(f"No weights history found in {artifacts_dir}")
        return
    
    weights_df = pd.read_parquet(weights_path)
    
    if format == "table":
        click.echo(weights_df.to_string())
    else:
        click.echo(weights_df.to_csv())


@report.command("tearsheet")
@click.argument("run_dir", type=click.Path(exists=True))
@click.option("--no-png", is_flag=True, help="Skip saving individual PNG charts")
def generate_tearsheet_cmd(run_dir: str, no_png: bool) -> None:
    """
    Generate HTML tearsheet from backtest run.
    
    RUN_DIR should be the path to a backtest artifacts directory
    (e.g., artifacts/20240101_120000).
    """
    import pickle
    from pathlib import Path
    
    run_path = Path(run_dir)
    
    # Try to load BacktestResultV2
    result_path = run_path / "result.pkl"
    if not result_path.exists():
        # Try to reconstruct from saved data
        click.echo("No pickled result found. Attempting to reconstruct from artifacts...")
        
        weights_path = run_path / "weights_history.parquet"
        returns_path = run_path / "returns_history.parquet"
        
        if not weights_path.exists() or not returns_path.exists():
            click.echo(f"❌ Cannot find required files in {run_dir}")
            return
        
        # Load data and build minimal result for tearsheet
        import pandas as pd
        from src.reporting import generate_tearsheet
        from dataclasses import dataclass, field
        from typing import Any
        
        @dataclass
        class MinimalResult:
            weights_history: pd.DataFrame
            returns_history: pd.DataFrame
            metrics: dict[str, float] = field(default_factory=dict)
            benchmark_results: dict = field(default_factory=dict)
            rebalance_records: list = field(default_factory=list)
            config_snapshot: dict[str, Any] = field(default_factory=dict)
        
        weights_df = pd.read_parquet(weights_path)
        returns_df = pd.read_parquet(returns_path)
        
        # Load metrics from report if available
        metrics = {}
        report_path = run_path / "report.json"
        if report_path.exists():
            import json
            with open(report_path) as f:
                report = json.load(f)
                if "performance_metrics" in report:
                    metrics = report["performance_metrics"]
        
        result = MinimalResult(
            weights_history=weights_df,
            returns_history=returns_df,
            metrics=metrics,
        )
    else:
        with open(result_path, "rb") as f:
            result = pickle.load(f)
    
    # Generate tearsheet
    from src.reporting import generate_tearsheet
    
    trace_summary_path = run_path / "decision_trace_summary.json"
    tearsheet_path = generate_tearsheet(
        result,
        run_path,
        decision_trace_path=trace_summary_path if trace_summary_path.exists() else None,
        save_pngs=not no_png,
    )
    
    click.echo(f"✅ Tearsheet saved to: {tearsheet_path}")


# =============================================================================
# Demo Command
# =============================================================================


@cli.command("demo")
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True),
    default="config/default.yaml",
    help="Path to configuration file",
)
@click.option(
    "--start",
    type=str,
    default="2019-01-01",
    help="Start date (YYYY-MM-DD)",
)
@click.option(
    "--end",
    type=str,
    default="2023-12-31",
    help="End date (YYYY-MM-DD)",
)
@click.option(
    "--output-dir",
    "-o",
    type=click.Path(),
    default="runs/demo",
    help="Output directory for demo run",
)
@click.option(
    "--universe",
    "-u",
    type=str,
    default="SPY,QQQ,VEA,EEM,IWM,GLD,DBC,TLT,IEF,TIP",
    help="Comma-separated list of tickers",
)
@click.option(
    "--models",
    "-m",
    type=str,
    default=None,
    help="Comma-separated list of models for ablation (e.g., 'gbm,kalman,bayesian'). Overrides config.",
)
def demo(
    config: str,
    start: str,
    end: str,
    output_dir: str,
    universe: str,
    models: str | None,
) -> None:
    """
    Run a complete demo with real market data.
    
    This command:
    - Downloads price data from yfinance for the specified universe
    - Runs the full BacktestEngineV2 pipeline
    - Generates tearsheet, decision trace, and all artifacts
    - Creates a README with viewer launch instructions
    
    Example:
        python -m src.main demo --start 2020-01-01 --end 2023-12-31 --output-dir runs/demo
    """
    import time
    import pickle
    from datetime import datetime
    
    import pandas as pd
    
    from src.backtest import BacktestEngineV2
    from src.config import Settings
    from src.data import (
        DataPreprocessor,
        FeatureEngine,
        download_and_process,
        save_fingerprint,
        add_rebalance_dates_to_fingerprint,
    )
    from src.logging import ArtifactLogger
    from src.reporting import generate_tearsheet
    
    start_time = time.time()
    
    # Parse universe
    tickers = [t.strip().upper() for t in universe.split(",")]
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    logger.info("=" * 70)
    logger.info("DEMO RUN - Real Data Backtest")
    logger.info("=" * 70)
    logger.info(f"Universe: {tickers}")
    logger.info(f"Period: {start} to {end}")
    logger.info(f"Output: {output_path}")
    
    # Step 1: Download and process data using unified loader
    logger.info("[1/6] Downloading and processing data (unified loader)...")
    
    processed_dir = output_path / "data" / "processed"
    
    # Calculate warmup start date: need ~3 years before user's start date
    # for feature warmup (26w), training warmup (52w), val window (26w), HMM (104w)
    warmup_years = 3
    data_start = pd.Timestamp(start) - pd.DateOffset(years=warmup_years)
    data_start_str = data_start.strftime("%Y-%m-%d")
    
    logger.info(f"  Downloading from {data_start_str} (includes {warmup_years}yr warmup)")
    
    weekly_prices, weekly_returns, fingerprint = download_and_process(
        tickers=tickers,
        start_date=data_start_str,
        end_date=end,
        cache_dir=processed_dir,
        force_adj_close=True,  # Use Adj Close for ETFs
    )
    
    logger.info(f"  Processed: {len(weekly_returns)} weekly returns")
    logger.info(f"  Price field: {fingerprint.price_field_used}")
    logger.info(f"  Data hash: {fingerprint.weekly_prices_hash[:16]}...")
    
    # Step 2: Load/modify config
    logger.info("[2/6] Configuring backtest settings...")
    settings = load_config(config)
    
    # Override settings for demo
    settings.universe.tickers = list(weekly_prices.columns)
    settings.data.start_date = start
    settings.data.end_date = end
    settings.data.raw_dir = output_path / "data" / "raw"
    settings.data.processed_dir = processed_dir
    settings.logging.artifacts_dir = output_path
    
    # Ensure decision trace and benchmarks are enabled
    settings.evaluation.enable_decision_trace = True
    settings.evaluation.enable_benchmarks = True
    
    # Override enabled_models if --models flag provided (for ablation testing)
    if models is not None:
        from src.models.registry import validate_model_selection
        model_list = [m.strip().lower() for m in models.split(",")]
        validate_model_selection(model_list)
        settings.models.enabled_models = model_list
        logger.info(f"  Model ablation: using models = {model_list}")
    else:
        logger.info(f"  Using configured models: {settings.models.enabled_models}")
    
    # Step 3: (Data already processed in step 1)
    logger.info("[3/6] Data preprocessing complete (via unified loader)")
    
    # Step 4: Initialize and run backtest
    logger.info("[4/6] Running BacktestEngineV2...")
    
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
    
    # Parse start/end dates and pass to engine
    start_dt = pd.Timestamp(start)
    end_dt = pd.Timestamp(end)
    result = engine.run(start_date=start_dt, end_date=end_dt)
    
    # Add rebalance dates to fingerprint and save
    rebalance_dates = [r.date for r in result.rebalance_records]
    fingerprint = add_rebalance_dates_to_fingerprint(fingerprint, rebalance_dates)
    save_fingerprint(fingerprint, processed_dir / "data_fingerprint.json")
    
    # Also save fingerprint to run directory for easy access
    run_fingerprint_path = output_path / "data_fingerprint.json"
    save_fingerprint(fingerprint, run_fingerprint_path)
    logger.info(f"  Saved data fingerprint with {fingerprint.rebalance_count} rebalance dates")
    
    # Step 5: Save artifacts
    logger.info("[5/6] Saving artifacts...")
    
    artifact_logger = ArtifactLogger(settings.logging, run_id="demo")
    run_dir = artifact_logger.save_all_v2(result, settings)
    
    # Save pickled result for tearsheet generation
    result_path = run_dir / "result.pkl"
    with open(result_path, "wb") as f:
        pickle.dump(result, f)
    
    # Step 6: Generate tearsheet
    logger.info("[6/6] Generating tearsheet...")
    
    trace_summary_path = run_dir / "decision_trace_summary.json"
    tearsheet_path = generate_tearsheet(
        result,
        run_dir,
        decision_trace_path=trace_summary_path if trace_summary_path.exists() else None,
        save_pngs=True,
    )
    
    # Create README with instructions
    readme_content = f"""# Demo Run Results

Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## Summary

- **Universe**: {", ".join(tickers)}
- **Period**: {start} to {end}
- **Rebalances**: {len(result.rebalance_records)}
- **Sharpe Ratio**: {result.metrics.get('sharpe_ratio', 0):.2f}
- **CAGR**: {result.metrics.get('annualized_return', 0):.1%}
- **Max Drawdown**: {result.metrics.get('max_drawdown', 0):.1%}

## Artifacts

- `tearsheet.html` - Visual performance report
- `report.md` - Markdown summary
- `decision_trace.parquet` - Per-rebalance audit log
- `decision_trace_summary.json` - Trace summary
- `weights_history.parquet` - Portfolio weights over time
- `returns_history.parquet` - Portfolio returns
- `charts/` - Individual PNG charts

## View Tearsheet

Open in browser:
```bash
# Windows
start {run_dir / "tearsheet.html"}

# macOS
open {run_dir / "tearsheet.html"}

# Linux
xdg-open {run_dir / "tearsheet.html"}
```

## Launch Decision Trace Viewer

Interactive Streamlit app for exploring decision traces:

```bash
# Install streamlit if needed
pip install streamlit

# Launch viewer
streamlit run apps/trace_viewer.py -- --trace-path {run_dir / "decision_trace.parquet"}
```

## Performance Comparison

{result.summary()}
"""
    
    readme_path = run_dir / "README.md"
    with open(readme_path, "w") as f:
        f.write(readme_content)
    
    elapsed = time.time() - start_time
    
    # Summary
    logger.info("=" * 70)
    logger.info("DEMO RUN COMPLETE")
    logger.info("=" * 70)
    logger.info(f"Elapsed time: {elapsed:.1f} seconds")
    
    click.echo("\n" + result.summary())
    click.echo(f"\n[OK] Demo complete in {elapsed:.1f}s")
    click.echo(f"\n[DIR] Output: {run_dir}")
    click.echo(f"[CHART] Tearsheet: {tearsheet_path}")
    click.echo(f"\n[VIEWER] Launch trace viewer:")
    click.echo(f"   streamlit run apps/trace_viewer.py -- --trace-path {run_dir / 'decision_trace.parquet'}")


# =============================================================================
# Feature Sweep Command
# =============================================================================


@cli.command("feature-sweep")
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True),
    default="config/default.yaml",
    help="Path to base configuration file",
)
@click.option(
    "--sets",
    "-s",
    type=str,
    multiple=True,
    default=["baseline", "kalman_plus", "all"],
    help="Feature sets to evaluate (can specify multiple)",
)
@click.option(
    "--max-rebalances",
    "-n",
    type=int,
    default=None,
    help="Maximum number of rebalances (for faster testing)",
)
@click.option(
    "--output-dir",
    "-o",
    type=click.Path(),
    default="runs/feature_sweep",
    help="Output directory for results",
)
@click.option(
    "--universe",
    type=str,
    default=None,
    help="Comma-separated list of tickers (e.g., 'SPY,QQQ,TLT,GLD'). Overrides config.",
)
@click.option(
    "--start",
    type=str,
    default=None,
    help="Start date (YYYY-MM-DD). Overrides config.",
)
@click.option(
    "--end",
    type=str,
    default=None,
    help="End date (YYYY-MM-DD). Overrides config.",
)
@click.option(
    "--processed-data-dir",
    type=click.Path(exists=True),
    default=None,
    help="Path to pre-processed data directory (e.g., from demo run). Ensures identical data.",
)
@click.option(
    "--sweep-start",
    type=str,
    default=None,
    help="Start date for feature selection period (outer holdout mode).",
)
@click.option(
    "--sweep-end",
    type=str,
    default=None,
    help="End date for feature selection period (outer holdout mode).",
)
@click.option(
    "--holdout-start",
    type=str,
    default=None,
    help="Start date for holdout validation period (outer holdout mode).",
)
@click.option(
    "--holdout-end",
    type=str,
    default=None,
    help="End date for holdout validation period (outer holdout mode).",
)
def feature_sweep(
    config: str,
    sets: tuple[str, ...],
    max_rebalances: int | None,
    output_dir: str,
    universe: str | None,
    start: str | None,
    end: str | None,
    processed_data_dir: str | None,
    sweep_start: str | None,
    sweep_end: str | None,
    holdout_start: str | None,
    holdout_end: str | None,
) -> None:
    """
    Run feature set comparison sweep.
    
    Evaluates different feature engineering configurations to find
    the best performing feature set for the backtest.
    
    Available feature sets:
    - baseline: Standard lagged returns, volatility, momentum
    - kalman_plus: Baseline + Kalman filter features (level, velocity, etc.)
    - wavelets_plus: Baseline + Wavelet denoising features (experimental)
    - all: All available features
    
    Examples:
        # Basic sweep
        python -m src.main feature-sweep --sets baseline kalman_plus all -n 52
        
        # Demo-aligned sweep (same universe and dates)
        python -m src.main feature-sweep --universe SPY,QQQ,TLT,GLD --start 2015-01-01 --end 2024-01-01
        
        # Outer holdout validation (prevents selection bias)
        python -m src.main feature-sweep --sweep-start 2015-01-01 --sweep-end 2022-01-01 \\
            --holdout-start 2022-01-01 --holdout-end 2024-01-01
    """
    import time
    
    from src.evaluation.feature_sweeps import FeatureSweepRunner
    
    start_time = time.time()
    
    # Parse universe if provided
    tickers = None
    if universe:
        tickers = [t.strip().upper() for t in universe.split(",")]
    
    logger.info("=" * 70)
    logger.info("FEATURE SWEEP EVALUATION")
    logger.info("=" * 70)
    logger.info(f"Config: {config}")
    logger.info(f"Feature sets: {list(sets)}")
    logger.info(f"Max rebalances: {max_rebalances or 'unlimited'}")
    if tickers:
        logger.info(f"Universe: {tickers}")
    if start or end:
        logger.info(f"Date range: {start} to {end}")
    if processed_data_dir:
        logger.info(f"Using pre-processed data: {processed_data_dir}")
    if sweep_start and holdout_start:
        logger.info(f"Outer holdout mode:")
        logger.info(f"  Selection period: {sweep_start} to {sweep_end}")
        logger.info(f"  Holdout period: {holdout_start} to {holdout_end}")
    
    # Run sweep with demo-aligned parameters
    runner = FeatureSweepRunner(
        base_config_path=config,
        tickers=tickers,
        start_date=start,
        end_date=end,
        processed_data_dir=processed_data_dir,
    )
    summary = runner.run_sweep(
        feature_sets=list(sets),
        max_rebalances=max_rebalances,
        output_dir=output_dir,
        sweep_start=sweep_start,
        sweep_end=sweep_end,
        holdout_start=holdout_start,
        holdout_end=holdout_end,
    )
    
    # Save results
    output_path = Path(output_dir)
    runner.save_results(summary, output_path)
    
    # Display comparison
    runner.print_comparison_table(summary)
    
    elapsed = time.time() - start_time
    
    click.echo(f"\n✅ Feature sweep complete in {elapsed:.1f}s")
    click.echo(f"📁 Results saved to: {output_path}")


# =============================================================================
# Paper Trading Commands
# =============================================================================


@cli.group()
def paper() -> None:
    """Paper trading simulation commands."""
    pass


@paper.command()
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True),
    default="config/tuned.yaml",
    help="Path to strategy configuration file",
)
@click.option(
    "--capital",
    type=float,
    default=100000.0,
    help="Initial capital for each portfolio",
)
@click.option(
    "--provider",
    "-p",
    type=click.Choice(["openai", "anthropic"]),
    default="openai",
    help="LLM provider for enhanced strategy",
)
@click.option(
    "--force",
    "-f",
    is_flag=True,
    help="Run even if market is closed",
)
@click.option(
    "--llm",
    is_flag=True,
    help="Enable LLM-enhanced portfolio (requires API keys)",
)
def run(config: str, capital: float, provider: str, force: bool, llm: bool) -> None:
    """
    Run paper trading update.
    
    Uses the full BacktestEngineV2 pipeline (K+G ensemble, BOCPD regime
    detection) for the model portfolio, plus benchmarks for comparison.
    Optionally runs an LLM-enhanced portfolio with --llm.
    
    Example:
        python -m src.main paper run
        python -m src.main paper run --force  # Run on weekends
        python -m src.main paper run --llm    # Include LLM portfolio
    """
    from src.paper_trading import PaperTradingEngine
    
    click.echo("PAPER TRADING UPDATE")
    click.echo("=" * 60)
    
    # Load tickers from config
    from src.config import load_config
    cfg = load_config(config)
    tickers = cfg.universe.tickers
    
    engine = PaperTradingEngine(
        tickers=tickers,
        initial_capital=capital,
        config_path=config,
        llm_provider=provider,
        enable_llm=llm,
    )
    
    click.echo(f"Config: {config}")
    click.echo(f"Initial Capital: ${capital:,.2f}")
    click.echo(f"Tickers: {', '.join(tickers)}")
    click.echo(f"LLM: {'ON' if llm else 'OFF'}")
    click.echo("")
    
    session = engine.run_daily_update(force=force)
    
    if session.market_open or force:
        click.echo("")
        click.echo("=" * 60)
        click.echo("RESULTS")
        click.echo("=" * 60)
        
        if session.model_value > 0:
            model_ret = (session.model_value / capital - 1) * 100
            click.echo(f"Model (V2):   ${session.model_value:>12,.2f} ({model_ret:+.2f}%)")
        
        if session.llm_value > 0:
            llm_ret = (session.llm_value / capital - 1) * 100
            click.echo(f"LLM-Enhanced: ${session.llm_value:>12,.2f} ({llm_ret:+.2f}%)")
        
        click.echo("")
        click.echo("Benchmarks:")
        for name, value in sorted(session.benchmark_values.items()):
            ret = (value / capital - 1) * 100
            click.echo(f"  {name:14}: ${value:>12,.2f} ({ret:+.2f}%)")
        
        click.echo("")
        click.echo("Paper trading update complete!")
    else:
        click.echo("Market closed - no trading today")


@paper.command()
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True),
    default="config/tuned.yaml",
    help="Path to strategy configuration file",
)
def status(config: str) -> None:
    """
    Show current paper trading portfolio status.
    
    Example:
        python -m src.main paper status
    """
    from pathlib import Path
    from src.paper_trading.portfolio import Portfolio
    
    state_dir = Path("data/paper_trading")
    
    click.echo("PAPER TRADING STATUS")
    click.echo("=" * 60)
    
    # Model portfolio
    model_path = state_dir / "model_portfolio.json"
    if model_path.exists():
        portfolio = Portfolio.load(model_path)
        click.echo("")
        click.echo("MODEL (V2) PORTFOLIO")
        click.echo("-" * 40)
        click.echo(portfolio.summary())
    else:
        click.echo("\nModel portfolio not initialized")
    
    # LLM portfolio
    llm_path = state_dir / "llm_portfolio.json"
    if llm_path.exists():
        portfolio = Portfolio.load(llm_path)
        click.echo("")
        click.echo("LLM-ENHANCED PORTFOLIO")
        click.echo("-" * 40)
        click.echo(portfolio.summary())
    else:
        click.echo("\n(LLM portfolio not initialized)")
    
    # Benchmarks
    click.echo("")
    click.echo("BENCHMARKS")
    click.echo("-" * 40)
    
    for name in ["equal_weight", "60_40", "spy", "risk_parity", "momentum"]:
        bench_path = state_dir / f"benchmark_{name}.json"
        if bench_path.exists():
            portfolio = Portfolio.load(bench_path)
            click.echo(f"{name:14}: ${portfolio.total_value:>12,.2f} ({portfolio.total_return:+.2%})")


@paper.command()
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True),
    default="config/tuned.yaml",
    help="Path to strategy configuration file",
)
@click.option(
    "--days",
    "-d",
    type=int,
    default=30,
    help="Number of days to show",
)
def history(config: str, days: int) -> None:
    """
    Show paper trading performance history.
    
    Example:
        python -m src.main paper history --days 30
    """
    from pathlib import Path
    from src.paper_trading.portfolio import Portfolio
    
    state_dir = Path("data/paper_trading")
    
    click.echo("PAPER TRADING HISTORY")
    click.echo("=" * 60)
    
    portfolios = {}
    
    # Load all portfolios
    model_path = state_dir / "model_portfolio.json"
    if model_path.exists():
        portfolios["Model-Only"] = Portfolio.load(model_path)
    
    llm_path = state_dir / "llm_portfolio.json"
    if llm_path.exists():
        portfolios["LLM-Enhanced"] = Portfolio.load(llm_path)
    
    for name in ["equal_weight", "60_40", "spy", "risk_parity", "momentum"]:
        bench_path = state_dir / f"benchmark_{name}.json"
        if bench_path.exists():
            portfolios[f"BM:{name}"] = Portfolio.load(bench_path)
    
    if not portfolios:
        click.echo("No paper trading history found")
        click.echo("Run 'python -m src.main paper run' to start")
        return
    
    # Get performance data
    click.echo(f"\nPerformance (last {days} days):")
    click.echo("-" * 60)
    
    for name, portfolio in portfolios.items():
        df = portfolio.get_performance_df()
        if df.empty:
            continue
        
        # Get last N days
        recent = df.tail(days)
        if len(recent) == 0:
            continue
        
        start_val = recent["total_value"].iloc[0]
        end_val = recent["total_value"].iloc[-1]
        period_return = (end_val / start_val - 1)
        
        # Calculate Sharpe (annualized)
        if len(recent) > 1:
            daily_rets = recent["daily_return"]
            sharpe = daily_rets.mean() / daily_rets.std() * (252 ** 0.5) if daily_rets.std() > 0 else 0
        else:
            sharpe = 0
        
        # Max drawdown
        cummax = recent["total_value"].cummax()
        drawdown = (recent["total_value"] - cummax) / cummax
        max_dd = drawdown.min()
        
        click.echo(f"{name:18}: Return {period_return:+7.2%} | Sharpe {sharpe:5.2f} | MaxDD {max_dd:7.2%}")


@paper.command()
@click.confirmation_option(prompt="Are you sure you want to reset all paper trading data?")
def reset() -> None:
    """
    Reset all paper trading portfolios and history.
    
    Example:
        python -m src.main paper reset
    """
    from pathlib import Path
    import shutil
    
    state_dir = Path("data/paper_trading")
    
    if state_dir.exists():
        shutil.rmtree(state_dir)
        click.echo("Paper trading data reset successfully")
    else:
        click.echo("No paper trading data to reset")


@paper.command()
def tracker() -> None:
    """
    Run performance tracker and show degradation alerts.

    Analyses cumulative returns vs. benchmarks and checks for:
    - SPY underperformance over trailing sessions
    - Declining confidence scores
    - Regime instability (frequent flips)
    - Excessive drawdown
    - Lagging ALL benchmarks simultaneously

    Example:
        python -m src.main paper tracker
    """
    from src.paper_trading.tracker import PerformanceTracker

    t = PerformanceTracker()
    report = t.run()
    click.echo(report)

    if t.alerts:
        click.echo(f"\n{len(t.alerts)} alert(s) detected. Review above.")
    else:
        click.echo("\nAll checks passed.")


@paper.command()
@click.option(
    "--output",
    "-o",
    type=click.Path(),
    default="data/paper_trading/performance_report.html",
    help="Output path for HTML report",
)
def report(output: str) -> None:
    """
    Generate paper trading performance report.
    
    Example:
        python -m src.main paper report
    """
    from pathlib import Path
    from src.paper_trading.portfolio import Portfolio
    
    state_dir = Path("data/paper_trading")
    output_path = Path(output)
    
    click.echo("Generating performance report...")
    
    portfolios = {}
    
    # Load all portfolios
    model_path = state_dir / "model_portfolio.json"
    if model_path.exists():
        portfolios["Model-Only"] = Portfolio.load(model_path)
    
    llm_path = state_dir / "llm_portfolio.json"
    if llm_path.exists():
        portfolios["LLM-Enhanced"] = Portfolio.load(llm_path)
    
    for name in ["equal_weight", "60_40", "spy", "risk_parity", "momentum"]:
        bench_path = state_dir / f"benchmark_{name}.json"
        if bench_path.exists():
            portfolios[name] = Portfolio.load(bench_path)
    
    if not portfolios:
        click.echo("No paper trading data found")
        return
    
    # Build HTML report
    html = ["<html><head><title>Paper Trading Report</title>"]
    html.append("<style>")
    html.append("body { font-family: Arial, sans-serif; margin: 20px; }")
    html.append("table { border-collapse: collapse; width: 100%; }")
    html.append("th, td { border: 1px solid #ddd; padding: 8px; text-align: right; }")
    html.append("th { background-color: #4CAF50; color: white; }")
    html.append("tr:nth-child(even) { background-color: #f2f2f2; }")
    html.append(".positive { color: green; } .negative { color: red; }")
    html.append("</style></head><body>")
    
    html.append(f"<h1>Paper Trading Performance Report</h1>")
    html.append(f"<p>Generated: {pd.Timestamp.now()}</p>")
    
    # Summary table
    html.append("<h2>Portfolio Summary</h2>")
    html.append("<table>")
    html.append("<tr><th>Portfolio</th><th>Current Value</th><th>Total Return</th><th>Days</th><th>Trades</th></tr>")
    
    for name, portfolio in portfolios.items():
        ret_class = "positive" if portfolio.total_return >= 0 else "negative"
        html.append(f"<tr>")
        html.append(f"<td style='text-align:left'>{name}</td>")
        html.append(f"<td>${portfolio.total_value:,.2f}</td>")
        html.append(f"<td class='{ret_class}'>{portfolio.total_return:+.2%}</td>")
        html.append(f"<td>{len(portfolio.snapshots)}</td>")
        html.append(f"<td>{len(portfolio.trades)}</td>")
        html.append("</tr>")
    
    html.append("</table>")
    
    # Current positions for strategies
    for name in ["Model-Only", "LLM-Enhanced"]:
        if name in portfolios:
            portfolio = portfolios[name]
            html.append(f"<h2>{name} Current Positions</h2>")
            html.append("<table>")
            html.append("<tr><th>Ticker</th><th>Shares</th><th>Price</th><th>Value</th><th>Weight</th><th>P&L</th></tr>")
            
            for ticker, pos in sorted(portfolio.positions.items(), key=lambda x: -x[1].market_value):
                weight = pos.market_value / portfolio.total_value * 100
                pnl_class = "positive" if pos.unrealized_pnl >= 0 else "negative"
                html.append(f"<tr>")
                html.append(f"<td style='text-align:left'>{ticker}</td>")
                html.append(f"<td>{pos.shares:.4f}</td>")
                html.append(f"<td>${pos.current_price:.2f}</td>")
                html.append(f"<td>${pos.market_value:,.2f}</td>")
                html.append(f"<td>{weight:.1f}%</td>")
                html.append(f"<td class='{pnl_class}'>{pos.unrealized_pnl_pct:+.2%}</td>")
                html.append("</tr>")
            
            html.append("</table>")
    
    html.append("</body></html>")
    
    # Save report
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write("\n".join(html))
    
    click.echo(f"Report saved to: {output_path}")


# =============================================================================
# LLM Agent Commands
# =============================================================================


@cli.group()
def agent() -> None:
    """LLM-powered agent commands for portfolio analysis."""
    pass


@agent.command()
@click.option(
    "--tickers",
    "-t",
    type=str,
    required=True,
    help="Comma-separated list of tickers to analyze (e.g., SPY,QQQ,TLT,GLD)",
)
@click.option(
    "--provider",
    "-p",
    type=click.Choice(["openai", "anthropic"]),
    default="openai",
    help="LLM provider to use",
)
@click.option("--no-rag", is_flag=True, help="Disable RAG context augmentation")
def market_context(tickers: str, provider: str, no_rag: bool) -> None:
    """
    Analyze market context and sentiment using LLM.
    
    Fetches news from Polygon/Massive and analyzes sentiment.
    
    Requires POLYGON_API_KEY and OPENAI_API_KEY (or ANTHROPIC_API_KEY) env vars.
    
    Example:
        python -m src.main agent market-context --tickers SPY,QQQ,TLT
    """
    import os
    from src.agents.base import AgentContext
    from src.llm_agents import MarketContextAgent, LLMConfig
    from src.rag.config import RAGConfig
    from src.rag.context_builder import RAGContextBuilder
    
    ticker_list = [t.strip().upper() for t in tickers.split(",")]
    
    polygon_key = os.environ.get("POLYGON_API_KEY")
    if not polygon_key:
        click.echo("⚠️  POLYGON_API_KEY not set. News analysis will be limited.", err=True)
    
    click.echo(f"🔍 Analyzing market context for: {', '.join(ticker_list)}")
    click.echo(f"📡 Provider: {provider}")
    
    # Create RAG builder
    rag_builder = None
    if not no_rag:
        try:
            rag_builder = RAGContextBuilder(config=RAGConfig())
            click.echo("📚 RAG: enabled")
        except Exception as e:
            click.echo(f"⚠️  RAG init failed (continuing without): {e}", err=True)
    
    # Create agent (PolygonMCPClient reads POLYGON_API_KEY from env)
    config = LLMConfig(provider=provider)  # type: ignore
    agent = MarketContextAgent(llm_config=config, rag_builder=rag_builder)
    
    # Create minimal context for LLM agents
    context = AgentContext(
        date=pd.Timestamp.now(),
        tickers=ticker_list,
        returns_history=pd.DataFrame(),  # Empty for LLM-only analysis
    )
    
    # Run analysis
    click.echo("\n⏳ Running market context analysis...")
    result = agent.run(context)
    
    if result.success:
        click.echo("\n" + "=" * 60)
        click.echo("📊 MARKET CONTEXT ANALYSIS")
        click.echo("=" * 60)
        
        sentiment = result.outputs.get("sentiment", "unknown")
        click.echo(f"\n🎯 Sentiment: {sentiment.upper()}")
        
        risk_flags = result.outputs.get("risk_flags", [])
        if risk_flags:
            click.echo("\n⚠️  Risk Flags:")
            for flag in risk_flags:
                click.echo(f"   • {flag}")
        
        click.echo("\n📝 Analysis:")
        click.echo(result.outputs.get("analysis", "No analysis available."))
        
        click.echo(f"\n✅ Confidence: {result.confidence:.0%}")
    else:
        error_msg = result.error or result.rationale or "Unknown error"
        click.echo(f"\n❌ Analysis failed: {error_msg}", err=True)


@agent.command()
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True),
    default="config/default.yaml",
    help="Path to configuration file",
)
@click.option(
    "--weights",
    "-w",
    type=str,
    required=True,
    help="Portfolio weights as JSON (e.g., '{\"SPY\": 0.4, \"TLT\": 0.3, \"GLD\": 0.3}')",
)
@click.option(
    "--provider",
    "-p",
    type=click.Choice(["openai", "anthropic"]),
    default="openai",
    help="LLM provider to use",
)
@click.option("--no-rag", is_flag=True, help="Disable RAG context augmentation")
def memo(config: str, weights: str, provider: str, no_rag: bool) -> None:
    """
    Generate investment memo explaining portfolio decisions.
    
    Creates a professional investment memo using LLM to explain
    the rationale behind portfolio allocations.
    
    Example:
        python -m src.main agent memo --weights '{"SPY": 0.4, "TLT": 0.3, "GLD": 0.3}'
    """
    import json
    from src.agents.base import AgentContext
    from src.llm_agents import PortfolioReasoningAgent, LLMConfig
    from src.rag.config import RAGConfig
    from src.rag.context_builder import RAGContextBuilder
    
    try:
        weight_dict = json.loads(weights)
    except json.JSONDecodeError as e:
        click.echo(f"❌ Invalid JSON for weights: {e}", err=True)
        return
    
    ticker_list = list(weight_dict.keys())
    
    click.echo(f"📝 Generating investment memo for portfolio")
    click.echo(f"📊 Weights: {weight_dict}")
    click.echo(f"📡 Provider: {provider}")
    
    # Create RAG builder
    rag_builder = None
    if not no_rag:
        try:
            rag_builder = RAGContextBuilder(config=RAGConfig())
            click.echo("📚 RAG: enabled")
        except Exception as e:
            click.echo(f"⚠️  RAG init failed (continuing without): {e}", err=True)
    
    # Create agent
    llm_config = LLMConfig(provider=provider)  # type: ignore
    agent = PortfolioReasoningAgent(llm_config=llm_config, rag_builder=rag_builder)
    
    # Create minimal context for LLM agents
    context = AgentContext(
        date=pd.Timestamp.now(),
        tickers=ticker_list,
        returns_history=pd.DataFrame(),
        prev_weights={t: 1.0 / len(ticker_list) for t in ticker_list},
    )
    
    # Run analysis
    click.echo("\n⏳ Generating investment memo...")
    result = agent.run(context, new_weights=weight_dict)
    
    if result.success:
        click.echo("\n" + "=" * 60)
        click.echo("📋 INVESTMENT MEMO")
        click.echo("=" * 60)
        click.echo(result.outputs.get("memo", "No memo available."))
        
        summary = result.outputs.get("summary", "")
        if summary:
            click.echo("\n📌 Summary:")
            click.echo(summary)
        
        click.echo(f"\n✅ Confidence: {result.confidence:.0%}")
    else:
        click.echo(f"\n❌ Memo generation failed: {result.rationale}", err=True)


@agent.command()
@click.option(
    "--tickers",
    "-t",
    type=str,
    required=True,
    help="Comma-separated list of tickers",
)
@click.option(
    "--weights",
    "-w",
    type=str,
    required=True,
    help="Portfolio weights as JSON",
)
@click.option(
    "--provider",
    "-p",
    type=click.Choice(["openai", "anthropic"]),
    default="openai",
    help="LLM provider to use",
)
@click.option(
    "--enable-tuning",
    is_flag=True,
    help="Enable strategy tuning agent",
)
@click.option("--no-rag", is_flag=True, help="Disable RAG context augmentation")
def analyze(tickers: str, weights: str, provider: str, enable_tuning: bool, no_rag: bool) -> None:
    """
    Run full multi-agent analysis on portfolio.
    
    Runs the complete agent pipeline:
    1. Market Context Agent - news and sentiment
    2. Portfolio Reasoning Agent - decision explanation  
    3. Risk Analysis Agent - risk assessment
    4. Strategy Tuning Agent - improvement suggestions (if --enable-tuning)
    
    Example:
        python -m src.main agent analyze \\
            --tickers SPY,QQQ,TLT,GLD \\
            --weights '{"SPY": 0.4, "QQQ": 0.2, "TLT": 0.25, "GLD": 0.15}'
    """
    import os
    import json
    from src.llm_agents import create_orchestrator
    from src.rag.config import RAGConfig
    
    ticker_list = [t.strip().upper() for t in tickers.split(",")]
    
    try:
        weight_dict = json.loads(weights)
    except json.JSONDecodeError as e:
        click.echo(f"❌ Invalid JSON for weights: {e}", err=True)
        return
    
    # Prepare RAG config
    rag_config = RAGConfig(enabled=False) if no_rag else RAGConfig()
    
    click.echo("🤖 MULTI-AGENT PORTFOLIO ANALYSIS")
    click.echo("=" * 60)
    click.echo(f"📊 Tickers: {', '.join(ticker_list)}")
    click.echo(f"📈 Weights: {weight_dict}")
    click.echo(f"📡 Provider: {provider}")
    click.echo(f"🔧 Strategy Tuning: {'Enabled' if enable_tuning else 'Disabled'}")
    click.echo(f"📚 RAG: {'Disabled' if no_rag else 'Enabled'}")
    
    # Create orchestrator
    polygon_key = os.environ.get("POLYGON_API_KEY")
    if not polygon_key:
        click.echo("\n⚠️  POLYGON_API_KEY not set. News analysis will be limited.")
    
    orchestrator = create_orchestrator(
        polygon_api_key=polygon_key,
        enable_strategy_tuning=enable_tuning,
        provider=provider,
        rag_config=rag_config,
    )
    
    # Run analysis
    click.echo("\n⏳ Running multi-agent analysis...")
    click.echo("   Step 1: Market Context...")
    click.echo("   Step 2: Portfolio Reasoning...")
    click.echo("   Step 3: Risk Analysis...")
    if enable_tuning:
        click.echo("   Step 4: Strategy Tuning...")
    
    result = orchestrator.run_quick_analysis(
        tickers=ticker_list,
        weights=weight_dict,
    )
    
    if result.success:
        click.echo("\n" + "=" * 60)
        click.echo("📊 ANALYSIS RESULTS")
        click.echo("=" * 60)
        
        # Executive summary
        click.echo("\n📌 Executive Summary:")
        click.echo(result.executive_summary)
        
        # Action items
        if result.action_items:
            click.echo("\n📋 Action Items:")
            for item in result.action_items:
                click.echo(f"   • {item}")
        
        # Detailed analysis
        click.echo("\n" + "-" * 60)
        click.echo("📝 Detailed Analysis:")
        click.echo("-" * 60)
        click.echo(result.unified_analysis)
        
        click.echo("\n✅ Multi-agent analysis complete!")
        
        if result.errors:
            click.echo("\n⚠️  Warnings:")
            for error in result.errors:
                click.echo(f"   • {error}")
    else:
        click.echo(f"\n❌ Analysis failed", err=True)
        for error in result.errors:
            click.echo(f"   • {error}", err=True)


@agent.command()
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True),
    default="config/tuned.yaml",
    help="Path to configuration file",
)
@click.option(
    "--sharpe",
    type=float,
    help="Current Sharpe ratio",
)
@click.option(
    "--max-dd",
    type=float,
    help="Current max drawdown (as decimal, e.g., 0.15 for 15%)",
)
@click.option(
    "--provider",
    "-p",
    type=click.Choice(["openai", "anthropic"]),
    default="openai",
    help="LLM provider to use",
)
@click.option("--no-rag", is_flag=True, help="Disable RAG context augmentation")
def suggest(config: str, sharpe: float | None, max_dd: float | None, provider: str, no_rag: bool) -> None:
    """
    Get strategy improvement suggestions from LLM.
    
    Analyzes current configuration and performance to suggest
    parameter changes that might improve results.
    
    Example:
        python -m src.main agent suggest --config config/tuned.yaml --sharpe 1.05 --max-dd 0.12
    """
    import yaml
    from src.agents.base import AgentContext
    from src.llm_agents import StrategyTuningAgent, LLMConfig
    from src.rag.config import RAGConfig
    from src.rag.context_builder import RAGContextBuilder
    
    # Load current config
    with open(config) as f:
        current_config = yaml.safe_load(f)
    
    click.echo("🔧 STRATEGY TUNING ANALYSIS")
    click.echo("=" * 60)
    click.echo(f"📁 Config: {config}")
    
    # Build backtest results
    backtest_results = {}
    if sharpe is not None:
        backtest_results["sharpe_ratio"] = sharpe
        click.echo(f"📊 Sharpe Ratio: {sharpe:.2f}")
    if max_dd is not None:
        backtest_results["max_drawdown"] = max_dd
        click.echo(f"📉 Max Drawdown: {max_dd:.1%}")
    
    # Create RAG builder
    rag_builder = None
    if not no_rag:
        try:
            rag_builder = RAGContextBuilder(config=RAGConfig())
            click.echo("📚 RAG: enabled")
        except Exception as e:
            click.echo(f"⚠️  RAG init failed (continuing without): {e}", err=True)
    
    # Create agent
    llm_config = LLMConfig(provider=provider)  # type: ignore
    agent = StrategyTuningAgent(llm_config=llm_config, rag_builder=rag_builder)
    
    # Create minimal context for LLM agents
    context = AgentContext(
        date=pd.Timestamp.now(),
        tickers=[],
        returns_history=pd.DataFrame(),
    )
    
    # Run analysis
    click.echo("\n⏳ Analyzing strategy for improvements...")
    result = agent.run(
        context,
        backtest_results=backtest_results if backtest_results else None,
        current_config=current_config,
    )
    
    if result.success:
        click.echo("\n" + "=" * 60)
        click.echo("💡 IMPROVEMENT SUGGESTIONS")
        click.echo("=" * 60)
        
        suggestions = result.outputs.get("param_suggestions", [])
        if suggestions:
            click.echo("\n📋 Recommended Changes:")
            for s in suggestions:
                click.echo(f"   • {s['name']}: {s['from_value']} → {s['to_value']}")
                click.echo(f"     Reason: {s['rationale']}")
        else:
            click.echo("\n✨ No specific parameter changes suggested.")
        
        click.echo("\n📝 Full Analysis:")
        click.echo(result.outputs.get("analysis", "No analysis available."))
        
        click.echo(f"\n✅ Confidence: {result.confidence:.0%}")
    else:
        click.echo(f"\n❌ Analysis failed: {result.rationale}", err=True)


# =============================================================================
# RAG Commands
# =============================================================================


@cli.group()
def rag() -> None:
    """RAG (Retrieval-Augmented Generation) commands."""
    pass


@rag.command()
def status() -> None:
    """
    Show RAG system status: books vectorstore and decision store.
    
    Example:
        python -m src.main rag status
    """
    from src.rag.config import RAGConfig
    from src.rag.retriever import RAGRetriever

    cfg = RAGConfig()

    click.echo("[BOOKS] RAG SYSTEM STATUS")
    click.echo("=" * 60)

    # Books vectorstore
    books_path = Path(cfg.books_index_dir)
    click.echo(f"\n[BOOK] Books Vectorstore:")
    click.echo(f"   Path: {books_path}")
    if books_path.exists():
        files = list(books_path.iterdir())
        total_mb = sum(f.stat().st_size for f in files if f.is_file()) / (1024 * 1024)
        click.echo(f"   Status: [OK] Found ({total_mb:.1f} MB, {len(files)} files)")
    else:
        click.echo(f"   Status: [X] Not found")

    # Decision store
    decisions_path = Path(cfg.decision_store_dir)
    click.echo(f"\n[MEMO] Decision Store:")
    click.echo(f"   Path: {decisions_path}")
    if decisions_path.exists():
        click.echo(f"   Status: [OK] Exists")
        try:
            retriever = RAGRetriever(config=cfg)
            store = retriever.decision_store
            count = store.count()
            click.echo(f"   Documents: {count}")
            if count > 0:
                recent = store.get_recent(3)
                click.echo(f"   Recent entries:")
                for doc in recent:
                    meta = doc.get("metadata", {})
                    click.echo(f"     * [{meta.get('type', '?')}] {meta.get('date', '?')}: {doc.get('document', '')[:80]}...")
        except Exception as e:
            click.echo(f"   [WARN] Could not read store: {e}")
    else:
        click.echo(f"   Status: [EMPTY] Not yet created (will be created on first write)")

    click.echo(f"\n[CFG] Embedding Model: {cfg.embed_model} ({cfg.embed_dimensions}d)")
    click.echo(f"   Books top_k: {cfg.books_top_k} | Decisions top_k: {cfg.decisions_top_k}")
    click.echo(f"   Score threshold: {cfg.score_threshold}")
    click.echo(f"   Master switch: {'[OK] ON' if cfg.enabled else '[X] OFF'}")


@rag.command()
@click.argument("query")
@click.option("--top-k", "-k", type=int, default=5, help="Number of results")
@click.option("--category", "-c", type=str, default=None, help="Book category filter")
@click.option("--books-only", is_flag=True, help="Search books only")
@click.option("--decisions-only", is_flag=True, help="Search decisions only")
def search(query: str, top_k: int, category: str | None, books_only: bool, decisions_only: bool) -> None:
    """
    Search the RAG stores interactively.
    
    Example:
        python -m src.main rag search "risk parity portfolio construction"
        python -m src.main rag search "CVaR optimization" --category risk_management
    """
    from src.rag.config import RAGConfig
    from src.rag.retriever import RAGRetriever

    cfg = RAGConfig()
    if books_only:
        cfg.enable_decisions = False
    if decisions_only:
        cfg.enable_books = False

    retriever = RAGRetriever(config=cfg)

    click.echo(f"[SEARCH] Searching: \"{query}\"")
    if category:
        click.echo(f"   Category: {category}")
    click.echo()

    categories = [category] if category else None
    results = retriever.search(
        query=query,
        books_top_k=top_k,
        decisions_top_k=top_k,
        category_filter=categories,
    )

    if not results:
        click.echo("No results found.")
        return

    for i, r in enumerate(results, 1):
        click.echo(f"{'-' * 60}")
        click.echo(f"#{i} [{r.source}] score={r.score:.3f}")
        if r.metadata:
            meta_str = ", ".join(f"{k}={v}" for k, v in r.metadata.items() if k != "text")
            click.echo(f"   {meta_str}")
        # Show first 500 chars
        text = r.text[:500]
        if len(r.text) > 500:
            text += "..."
        click.echo(f"   {text}\n")


# =============================================================================
# Main
# =============================================================================


def main() -> None:
    """Main entry point."""
    cli()


if __name__ == "__main__":
    main()
