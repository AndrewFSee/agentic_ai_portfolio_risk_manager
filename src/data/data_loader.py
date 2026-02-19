"""
Unified data loading module with reproducibility guarantees.

This module provides a single source of truth for data loading/processing
used by both the `demo` and `feature-sweep` commands, ensuring identical
data pipelines and enabling reproducibility verification via data fingerprints.

Key features:
- Consistent use of Adj Close for ETFs (handles splits/dividends)
- Consistent yfinance end-date handling (exclusive)
- Weekly resampling using W-FRI convention
- Data fingerprint generation for reproducibility verification
"""

from dataclasses import dataclass, field
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import pandas as pd
import yfinance as yf
from loguru import logger


# List of common ETF tickers that should use Adj Close
ETF_TICKERS = {
    "SPY", "QQQ", "GLD", "TLT", "IEF", "BND", "VTI", "EFA", "EEM", "IWM",
    "XLF", "XLE", "XLK", "XLV", "XLI", "XLU", "XLP", "XLY", "XLB", "XLRE",
    "VNQ", "LQD", "HYG", "TIP", "AGG", "SHY", "IEI", "EMB", "DBC", "USO",
    "SLV", "UNG", "VGK", "VWO", "IEFA", "IEMG", "VEA", "VWO", "IJH", "IJR",
}


@dataclass
class DataFingerprint:
    """
    Fingerprint of data used in a backtest run for reproducibility verification.
    
    Captures all metadata needed to verify that two runs used identical data.
    """
    # Data source info
    price_field_used: str  # "Adj Close" or "Close"
    tickers: list[str]
    raw_start_date: str
    raw_end_date: str
    
    # Weekly prices metadata
    weekly_prices_start: str
    weekly_prices_end: str
    weekly_prices_rows: int
    weekly_prices_columns: list[str]
    
    # Weekly returns metadata
    weekly_returns_start: str
    weekly_returns_end: str
    weekly_returns_rows: int
    
    # Rebalance dates (if computed)
    rebalance_dates: list[str] = field(default_factory=list)
    rebalance_count: int = 0
    
    # Hashes for exact data verification
    weekly_prices_hash: str = ""
    weekly_returns_hash: str = ""
    
    # Generation metadata
    generated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    loader_version: str = "1.0.0"
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "data_source": {
                "price_field_used": self.price_field_used,
                "tickers": self.tickers,
                "raw_start_date": self.raw_start_date,
                "raw_end_date": self.raw_end_date,
            },
            "weekly_prices": {
                "start_date": self.weekly_prices_start,
                "end_date": self.weekly_prices_end,
                "row_count": self.weekly_prices_rows,
                "columns": self.weekly_prices_columns,
                "sha256_hash": self.weekly_prices_hash,
            },
            "weekly_returns": {
                "start_date": self.weekly_returns_start,
                "end_date": self.weekly_returns_end,
                "row_count": self.weekly_returns_rows,
                "sha256_hash": self.weekly_returns_hash,
            },
            "rebalances": {
                "dates": self.rebalance_dates,
                "count": self.rebalance_count,
            },
            "metadata": {
                "generated_at": self.generated_at,
                "loader_version": self.loader_version,
            },
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DataFingerprint":
        """Reconstruct from dictionary."""
        return cls(
            price_field_used=data["data_source"]["price_field_used"],
            tickers=data["data_source"]["tickers"],
            raw_start_date=data["data_source"]["raw_start_date"],
            raw_end_date=data["data_source"]["raw_end_date"],
            weekly_prices_start=data["weekly_prices"]["start_date"],
            weekly_prices_end=data["weekly_prices"]["end_date"],
            weekly_prices_rows=data["weekly_prices"]["row_count"],
            weekly_prices_columns=data["weekly_prices"]["columns"],
            weekly_prices_hash=data["weekly_prices"]["sha256_hash"],
            weekly_returns_start=data["weekly_returns"]["start_date"],
            weekly_returns_end=data["weekly_returns"]["end_date"],
            weekly_returns_rows=data["weekly_returns"]["row_count"],
            weekly_returns_hash=data["weekly_returns"]["sha256_hash"],
            rebalance_dates=data["rebalances"]["dates"],
            rebalance_count=data["rebalances"]["count"],
            generated_at=data["metadata"]["generated_at"],
            loader_version=data["metadata"]["loader_version"],
        )
    
    def matches(self, other: "DataFingerprint") -> tuple[bool, list[str]]:
        """
        Check if two fingerprints represent identical data.
        
        Returns:
            Tuple of (matches: bool, differences: list[str]).
        """
        differences = []
        
        if self.price_field_used != other.price_field_used:
            differences.append(f"price_field_used: {self.price_field_used} vs {other.price_field_used}")
        
        if set(self.tickers) != set(other.tickers):
            differences.append(f"tickers: {self.tickers} vs {other.tickers}")
        
        if self.weekly_prices_rows != other.weekly_prices_rows:
            differences.append(f"weekly_prices_rows: {self.weekly_prices_rows} vs {other.weekly_prices_rows}")
        
        if self.weekly_returns_rows != other.weekly_returns_rows:
            differences.append(f"weekly_returns_rows: {self.weekly_returns_rows} vs {other.weekly_returns_rows}")
        
        if self.weekly_prices_hash != other.weekly_prices_hash:
            differences.append(f"weekly_prices_hash mismatch")
        
        if self.weekly_returns_hash != other.weekly_returns_hash:
            differences.append(f"weekly_returns_hash mismatch")
        
        return len(differences) == 0, differences


def _compute_dataframe_hash(df: pd.DataFrame) -> str:
    """
    Compute SHA256 hash of DataFrame values after dropna and sorting.
    
    This provides a deterministic hash for verifying data identity.
    """
    # Sort by index and columns for determinism
    df_sorted = df.sort_index().reindex(sorted(df.columns), axis=1)
    
    # Drop NaN and convert to bytes
    values = df_sorted.dropna().values
    
    # Round to 10 decimal places to avoid floating point differences
    values_rounded = values.round(10)
    
    # Compute hash
    return sha256(values_rounded.tobytes()).hexdigest()


def _select_price_column(
    df: pd.DataFrame,
    ticker: str,
    force_adj_close: bool = True,
) -> pd.Series:
    """
    Select the appropriate price column for a ticker.
    
    Args:
        df: DataFrame from yfinance download.
        ticker: Ticker symbol (for logging).
        force_adj_close: If True, prefer Adj Close for ETFs.
    
    Returns:
        Price series.
    """
    is_etf = ticker.upper() in ETF_TICKERS
    
    # Handle MultiIndex columns (newer yfinance with multiple tickers)
    if isinstance(df.columns, pd.MultiIndex):
        adj_close_col = ("Adj Close", ticker)
        close_col = ("Close", ticker)
        
        if force_adj_close and is_etf and adj_close_col in df.columns:
            return df[adj_close_col].rename(ticker), "Adj Close"
        elif close_col in df.columns:
            return df[close_col].rename(ticker), "Close"
        elif adj_close_col in df.columns:
            return df[adj_close_col].rename(ticker), "Adj Close"
        else:
            raise ValueError(f"No Close or Adj Close column for {ticker}")
    else:
        # Single ticker download - flat columns
        if force_adj_close and is_etf and "Adj Close" in df.columns:
            return df["Adj Close"].rename(ticker), "Adj Close"
        elif "Close" in df.columns:
            return df["Close"].rename(ticker), "Close"
        elif "Adj Close" in df.columns:
            return df["Adj Close"].rename(ticker), "Adj Close"
        else:
            raise ValueError(f"No Close or Adj Close column for {ticker}")


def download_cash_yield(
    start_date: str,
    end_date: str,
    yield_ticker: str = "^IRX",
    weekly_index: pd.DatetimeIndex | None = None,
) -> pd.Series:
    """
    Download the risk-free rate and convert to weekly returns.

    ^IRX reports the 13-week T-Bill *annualised* yield in percentage points
    (e.g. 4.2 means 4.2 % pa).  We convert to a weekly continuously-
    compounded return:  r_weekly = (1 + rate/100)^(1/52) - 1.

    The daily series is resampled to W-FRI (last observation of the week)
    and forward-filled so every week has a value.

    Args:
        start_date: Start date string (YYYY-MM-DD).
        end_date: End date string (YYYY-MM-DD).
        yield_ticker: Yahoo Finance ticker for the rate (default ^IRX).
        weekly_index: If provided, reindex to this DatetimeIndex and ffill.

    Returns:
        pd.Series of weekly cash returns indexed by date.
    """
    try:
        df = yf.download(yield_ticker, start=start_date, end=end_date, progress=False)
        if len(df) == 0:
            logger.warning(f"No data for {yield_ticker}; falling back to 0% cash yield.")
            if weekly_index is not None:
                return pd.Series(0.0, index=weekly_index, name="CASH")
            return pd.Series(dtype=float, name="CASH")

        # Extract Close (^IRX is a rate, not an equity — Adj Close == Close)
        close = df["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        close = close.dropna()

        # Resample to weekly
        weekly_rate = close.resample("W-FRI").last().ffill()

        # Convert annualised % to weekly return
        # r_week = (1 + rate/100)^(1/52) - 1
        weekly_return = (1.0 + weekly_rate / 100.0) ** (1.0 / 52.0) - 1.0
        weekly_return.name = "CASH"

        # Align to the provided index if given
        if weekly_index is not None:
            weekly_return = weekly_return.reindex(weekly_index).ffill().bfill()
            # Any remaining NaNs → 0
            weekly_return = weekly_return.fillna(0.0)

        logger.info(
            f"Cash yield ({yield_ticker}): mean {weekly_return.mean()*52*100:.2f}% pa, "
            f"range {weekly_return.min()*52*100:.2f}%–{weekly_return.max()*52*100:.2f}% pa"
        )
        return weekly_return

    except Exception as e:
        logger.warning(f"Failed to download cash yield from {yield_ticker}: {e}. Using 0%.")
        if weekly_index is not None:
            return pd.Series(0.0, index=weekly_index, name="CASH")
        return pd.Series(dtype=float, name="CASH")


def download_and_process(
    tickers: list[str],
    start_date: str,
    end_date: str,
    cache_dir: Path | None = None,
    force_adj_close: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, DataFingerprint]:
    """
    Download data from yfinance and process to weekly prices/returns.
    
    This is the single source of truth for data loading used by both
    `demo` and `feature-sweep` commands.
    
    Args:
        tickers: List of ticker symbols.
        start_date: Start date (YYYY-MM-DD).
        end_date: End date (YYYY-MM-DD, exclusive in yfinance).
        cache_dir: Optional directory to save/load cached data.
        force_adj_close: If True, use Adj Close for known ETFs.
    
    Returns:
        Tuple of (weekly_prices, weekly_returns, fingerprint).
    """
    # Check cache first
    if cache_dir and cache_dir.exists():
        prices_path = cache_dir / "prices.parquet"
        returns_path = cache_dir / "returns.parquet"
        fingerprint_path = cache_dir / "data_fingerprint.json"
        
        if prices_path.exists() and returns_path.exists():
            weekly_prices = pd.read_parquet(prices_path)
            weekly_returns = pd.read_parquet(returns_path)
            
            # Validate cached data covers the requested date range
            requested_start = pd.Timestamp(start_date)
            requested_end = pd.Timestamp(end_date)
            cached_start = weekly_prices.index[0]
            cached_end = weekly_prices.index[-1]
            
            # Allow 2 weeks tolerance for start (due to resampling)
            cache_valid = (
                cached_start <= requested_start + pd.Timedelta(weeks=2) and
                cached_end >= requested_end - pd.Timedelta(weeks=2)
            )
            
            if cache_valid:
                logger.info(f"Loading cached data from {cache_dir}")
                logger.info(f"  Cached range: {cached_start.date()} to {cached_end.date()}")
                
                # Load fingerprint if exists
                if fingerprint_path.exists():
                    import json
                    with open(fingerprint_path, "r") as f:
                        fingerprint = DataFingerprint.from_dict(json.load(f))
                else:
                    fingerprint = _create_fingerprint(
                        weekly_prices, weekly_returns, tickers, start_date, end_date, "cached"
                    )
                
                return weekly_prices, weekly_returns, fingerprint
            else:
                logger.info(
                    f"Cache invalid: cached {cached_start.date()} to {cached_end.date()}, "
                    f"requested {start_date} to {end_date}. Re-downloading..."
                )
    
    # Download fresh data
    logger.info(f"Downloading data for {tickers} from {start_date} to {end_date}")
    
    prices_list = []
    price_field_used = "Adj Close" if force_adj_close else "Close"  # Default
    
    for ticker in tickers:
        try:
            # Note: yfinance end date is exclusive
            df = yf.download(ticker, start=start_date, end=end_date, progress=False)
            
            if len(df) == 0:
                logger.warning(f"No data for {ticker}")
                continue
            
            series, field_used = _select_price_column(df, ticker, force_adj_close)
            prices_list.append(series)
            logger.info(f"  Downloaded {ticker}: {len(df)} days, using {field_used}")
            
        except Exception as e:
            logger.warning(f"  Failed to download {ticker}: {e}")
    
    if len(prices_list) < 2:
        raise ValueError("Insufficient data downloaded. Need at least 2 tickers.")
    
    # Combine and clean
    daily_prices = pd.concat(prices_list, axis=1)
    daily_prices = daily_prices.dropna()
    
    logger.info(f"  Combined: {len(daily_prices)} daily observations")
    
    # Weekly resampling (W-FRI = week ending Friday)
    weekly_prices = daily_prices.resample("W-FRI").last()
    weekly_prices = weekly_prices.dropna()
    
    # Calculate returns
    weekly_returns = weekly_prices.pct_change()
    weekly_returns = weekly_returns.dropna()
    
    # Align prices to returns index (first price row has no return)
    weekly_prices = weekly_prices.loc[weekly_returns.index]
    
    logger.info(f"  Processed: {len(weekly_returns)} weekly returns")
    
    # Create fingerprint
    fingerprint = _create_fingerprint(
        weekly_prices, weekly_returns, tickers, start_date, end_date, price_field_used
    )
    
    # Save to cache if directory provided
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)
        weekly_prices.to_parquet(cache_dir / "prices.parquet")
        weekly_returns.to_parquet(cache_dir / "returns.parquet")
        save_fingerprint(fingerprint, cache_dir / "data_fingerprint.json")
        logger.info(f"  Cached data to {cache_dir}")
    
    return weekly_prices, weekly_returns, fingerprint


def _create_fingerprint(
    weekly_prices: pd.DataFrame,
    weekly_returns: pd.DataFrame,
    tickers: list[str],
    start_date: str,
    end_date: str,
    price_field_used: str,
) -> DataFingerprint:
    """Create a DataFingerprint from processed data."""
    return DataFingerprint(
        price_field_used=price_field_used,
        tickers=list(weekly_prices.columns),
        raw_start_date=start_date,
        raw_end_date=end_date,
        weekly_prices_start=str(weekly_prices.index.min().date()),
        weekly_prices_end=str(weekly_prices.index.max().date()),
        weekly_prices_rows=len(weekly_prices),
        weekly_prices_columns=list(weekly_prices.columns),
        weekly_prices_hash=_compute_dataframe_hash(weekly_prices),
        weekly_returns_start=str(weekly_returns.index.min().date()),
        weekly_returns_end=str(weekly_returns.index.max().date()),
        weekly_returns_rows=len(weekly_returns),
        weekly_returns_hash=_compute_dataframe_hash(weekly_returns),
    )


def add_rebalance_dates_to_fingerprint(
    fingerprint: DataFingerprint,
    rebalance_dates: list[pd.Timestamp | str],
) -> DataFingerprint:
    """Add rebalance dates to an existing fingerprint."""
    fingerprint.rebalance_dates = [
        str(d.date()) if hasattr(d, "date") else str(d) for d in rebalance_dates
    ]
    fingerprint.rebalance_count = len(rebalance_dates)
    return fingerprint


def save_fingerprint(fingerprint: DataFingerprint, path: Path) -> None:
    """Save fingerprint to JSON file."""
    import json
    with open(path, "w") as f:
        json.dump(fingerprint.to_dict(), f, indent=2)
    logger.debug(f"Saved data fingerprint to {path}")


def load_fingerprint(path: Path) -> DataFingerprint:
    """Load fingerprint from JSON file."""
    import json
    with open(path, "r") as f:
        return DataFingerprint.from_dict(json.load(f))


def verify_fingerprints_match(
    fp1_path: Path,
    fp2_path: Path,
) -> tuple[bool, list[str]]:
    """
    Compare two fingerprint files and report differences.
    
    Returns:
        Tuple of (matches: bool, differences: list[str]).
    """
    fp1 = load_fingerprint(fp1_path)
    fp2 = load_fingerprint(fp2_path)
    return fp1.matches(fp2)
