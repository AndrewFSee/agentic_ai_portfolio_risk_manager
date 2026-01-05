"""
Data download module using yfinance.

Downloads historical price data for ETF universe.
"""

from datetime import date, datetime
from pathlib import Path

import pandas as pd
import yfinance as yf
from loguru import logger

from src.config import DataConfig, UniverseConfig


class DataDownloader:
    """
    Downloads historical price data for ETF universe.
    
    Uses yfinance as the data source. Data is saved to raw directory
    as CSV files for each ticker.
    
    Attributes:
        tickers: List of ETF tickers to download.
        start_date: Start date for historical data.
        end_date: End date for historical data (None = today).
        raw_dir: Directory to save raw data.
    """
    
    def __init__(
        self,
        universe_config: UniverseConfig,
        data_config: DataConfig,
    ) -> None:
        """
        Initialize the downloader.
        
        Args:
            universe_config: Universe configuration with tickers.
            data_config: Data configuration with dates and paths.
        """
        self.tickers = universe_config.tickers
        self.start_date = data_config.start_date
        self.end_date = data_config.end_date or date.today().isoformat()
        self.raw_dir = Path(data_config.raw_dir)
        
        # Create raw directory if it doesn't exist
        self.raw_dir.mkdir(parents=True, exist_ok=True)
    
    def download_all(self, force: bool = False) -> dict[str, pd.DataFrame]:
        """
        Download data for all tickers.
        
        Args:
            force: If True, re-download even if data exists.
            
        Returns:
            Dictionary mapping ticker to DataFrame with OHLCV data.
        """
        logger.info(f"Downloading data for {len(self.tickers)} tickers")
        logger.info(f"Date range: {self.start_date} to {self.end_date}")
        
        data = {}
        
        for ticker in self.tickers:
            cache_path = self.raw_dir / f"{ticker}.csv"
            
            if cache_path.exists() and not force:
                logger.info(f"Loading cached data for {ticker}")
                df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            else:
                logger.info(f"Downloading {ticker}")
                df = self._download_ticker(ticker)
                
                if df is not None and len(df) > 0:
                    df.to_csv(cache_path)
                    logger.info(f"Saved {len(df)} rows for {ticker}")
                else:
                    logger.warning(f"No data downloaded for {ticker}")
                    continue
            
            data[ticker] = df
        
        return data
    
    def _download_ticker(self, ticker: str) -> pd.DataFrame | None:
        """
        Download data for a single ticker.
        
        Args:
            ticker: The ticker symbol.
            
        Returns:
            DataFrame with OHLCV data or None if download fails.
        """
        try:
            yf_ticker = yf.Ticker(ticker)
            df = yf_ticker.history(
                start=self.start_date,
                end=self.end_date,
                interval="1d",
                auto_adjust=True,  # Adjust for splits and dividends
            )
            
            if df.empty:
                logger.warning(f"Empty data for {ticker}")
                return None
            
            # Rename columns to lowercase
            df.columns = [c.lower() for c in df.columns]
            
            # Keep only OHLCV columns
            df = df[["open", "high", "low", "close", "volume"]]
            
            # Ensure datetime index
            df.index = pd.to_datetime(df.index)
            df.index.name = "date"
            
            # Remove timezone info if present
            if df.index.tz is not None:
                df.index = df.index.tz_localize(None)
            
            return df
            
        except Exception as e:
            logger.error(f"Error downloading {ticker}: {e}")
            return None
    
    def download_single(self, ticker: str, force: bool = False) -> pd.DataFrame | None:
        """
        Download data for a single ticker.
        
        Args:
            ticker: The ticker symbol.
            force: If True, re-download even if cached.
            
        Returns:
            DataFrame with OHLCV data or None if download fails.
        """
        cache_path = self.raw_dir / f"{ticker}.csv"
        
        if cache_path.exists() and not force:
            return pd.read_csv(cache_path, index_col=0, parse_dates=True)
        
        df = self._download_ticker(ticker)
        
        if df is not None:
            df.to_csv(cache_path)
        
        return df
    
    def get_latest_date(self) -> date | None:
        """
        Get the latest date available in cached data.
        
        Returns:
            Latest date across all cached data or None if no data.
        """
        latest = None
        
        for ticker in self.tickers:
            cache_path = self.raw_dir / f"{ticker}.csv"
            
            if cache_path.exists():
                df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
                ticker_latest = df.index.max()
                
                if latest is None or ticker_latest > latest:
                    latest = ticker_latest
        
        return latest.date() if latest is not None else None
