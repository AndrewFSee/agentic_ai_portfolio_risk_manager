"""
Data preprocessing module.

Handles resampling to weekly frequency, return calculation,
and time alignment across assets.
"""

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from src.config import DataConfig, UniverseConfig


class DataPreprocessor:
    """
    Preprocesses raw daily data into weekly returns.
    
    Key operations:
    - Resample daily prices to weekly (end of week)
    - Calculate weekly log returns
    - Align all assets to common date index
    - Handle missing data
    
    Attributes:
        tickers: List of ETF tickers.
        raw_dir: Directory with raw CSV data.
        processed_dir: Directory to save processed parquet files.
    """
    
    def __init__(
        self,
        universe_config: UniverseConfig,
        data_config: DataConfig,
    ) -> None:
        """
        Initialize the preprocessor.
        
        Args:
            universe_config: Universe configuration with tickers.
            data_config: Data configuration with paths.
        """
        self.tickers = universe_config.tickers
        self.raw_dir = Path(data_config.raw_dir)
        self.processed_dir = Path(data_config.processed_dir)
        
        # Create processed directory if it doesn't exist
        self.processed_dir.mkdir(parents=True, exist_ok=True)
    
    def process_all(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Process all raw data into weekly prices and returns.
        
        Returns:
            Tuple of (prices_df, returns_df) with weekly frequency.
            Both are DataFrames with date index and ticker columns.
        """
        logger.info("Processing raw data to weekly frequency")
        
        # Load and combine all raw data
        prices_daily = {}
        
        for ticker in self.tickers:
            raw_path = self.raw_dir / f"{ticker}.csv"
            
            if not raw_path.exists():
                raise FileNotFoundError(f"Raw data not found for {ticker}")
            
            df = pd.read_csv(raw_path, index_col=0, parse_dates=True)
            prices_daily[ticker] = df["close"]
        
        # Combine into a single DataFrame
        prices_daily_df = pd.DataFrame(prices_daily)
        logger.info(f"Loaded {len(prices_daily_df)} daily observations")
        
        # Resample to weekly (Friday close)
        prices_weekly = self._resample_to_weekly(prices_daily_df)
        logger.info(f"Resampled to {len(prices_weekly)} weekly observations")
        
        # Calculate returns
        returns_weekly = self._calculate_returns(prices_weekly)
        
        # Forward fill any remaining NaN (for assets with different start dates)
        prices_weekly = prices_weekly.ffill()
        
        # Drop rows where any return is NaN (start of series)
        returns_weekly = returns_weekly.dropna()
        
        # Align prices to returns index
        prices_weekly = prices_weekly.loc[returns_weekly.index]
        
        logger.info(f"Final dataset: {len(returns_weekly)} weekly returns")
        logger.info(f"Date range: {returns_weekly.index.min()} to {returns_weekly.index.max()}")
        
        # Save to parquet
        prices_weekly.to_parquet(self.processed_dir / "prices.parquet")
        returns_weekly.to_parquet(self.processed_dir / "returns.parquet")
        
        logger.info(f"Saved processed data to {self.processed_dir}")
        
        return prices_weekly, returns_weekly
    
    def load_processed(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load previously processed data.
        
        Returns:
            Tuple of (prices_df, returns_df).
            
        Raises:
            FileNotFoundError: If processed data doesn't exist.
        """
        prices_path = self.processed_dir / "prices.parquet"
        returns_path = self.processed_dir / "returns.parquet"
        
        if not prices_path.exists() or not returns_path.exists():
            raise FileNotFoundError("Processed data not found. Run process_all() first.")
        
        prices = pd.read_parquet(prices_path)
        returns = pd.read_parquet(returns_path)
        
        return prices, returns
    
    def _resample_to_weekly(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Resample daily prices to weekly frequency.
        
        Uses Friday close as the weekly observation.
        
        Args:
            df: Daily prices DataFrame.
            
        Returns:
            Weekly prices DataFrame.
        """
        # Resample to weekly, taking last value (Friday close)
        # 'W-FRI' means week ending on Friday
        weekly = df.resample("W-FRI").last()
        
        return weekly
    
    def _calculate_returns(self, prices: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate simple returns from prices.
        
        Uses simple returns (P_t / P_{t-1} - 1) rather than log returns
        for better interpretability in portfolio context.
        
        Args:
            prices: Weekly prices DataFrame.
            
        Returns:
            Weekly returns DataFrame.
        """
        returns = prices.pct_change()
        
        # First row will be NaN
        return returns
    
    def get_data_as_of(
        self,
        as_of_date: date | pd.Timestamp,
        include_current: bool = True,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Get processed data up to a specific date.
        
        This is the key method for preventing lookahead bias.
        
        Args:
            as_of_date: Cutoff date.
            include_current: If True, include data on as_of_date.
            
        Returns:
            Tuple of (prices, returns) up to as_of_date.
        """
        prices, returns = self.load_processed()
        
        as_of_date = pd.Timestamp(as_of_date)
        
        if include_current:
            prices = prices.loc[:as_of_date]
            returns = returns.loc[:as_of_date]
        else:
            prices = prices.loc[:as_of_date].iloc[:-1]
            returns = returns.loc[:as_of_date].iloc[:-1]
        
        return prices, returns
    
    def get_train_val_test_split(
        self,
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
    ) -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
        """
        Get date ranges for train/val/test splits.
        
        Args:
            train_ratio: Fraction of data for training.
            val_ratio: Fraction of data for validation.
            
        Returns:
            Dictionary with 'train', 'val', 'test' keys,
            each mapping to (start_date, end_date) tuple.
        """
        _, returns = self.load_processed()
        
        n = len(returns)
        train_end_idx = int(n * train_ratio)
        val_end_idx = int(n * (train_ratio + val_ratio))
        
        dates = returns.index
        
        splits = {
            "train": (dates[0], dates[train_end_idx - 1]),
            "val": (dates[train_end_idx], dates[val_end_idx - 1]),
            "test": (dates[val_end_idx], dates[-1]),
        }
        
        logger.info(f"Data splits:")
        for name, (start, end) in splits.items():
            n_periods = len(returns.loc[start:end])
            logger.info(f"  {name}: {start.date()} to {end.date()} ({n_periods} periods)")
        
        return splits
