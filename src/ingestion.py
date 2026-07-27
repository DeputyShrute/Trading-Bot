import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
import yfinance as yf

# Configure logger
logger = logging.getLogger("ingestion")
logger.setLevel(logging.INFO)


class DataIngestion:
    """
    Module 1: Data Ingestion & Preprocessing Engine.
    Handles fetching daily OHLCV forex data from yfinance with local caching,
    missing value removal, and currency rate lookup.
    """

    def __init__(
        self,
        data_dir: Optional[Union[str, Path]] = None,
        log_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        """
        Initialize DataIngestion directory paths and logging configuration.

        :param data_dir: Optional path to data caching directory.
        :param log_dir: Optional path to log storage directory.
        """
        base_dir = Path(__file__).resolve().parent.parent
        self.data_dir = Path(data_dir) if data_dir else base_dir / "data"
        self.log_dir = Path(log_dir) if log_dir else base_dir / "logs"

        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self._setup_logging()

    def _setup_logging(self) -> None:
        """Configure stream and file loggers targeting the logs directory."""
        if not logger.handlers:
            formatter = logging.Formatter("[%(asctime)s] %(levelname)s - %(name)s - %(message)s")

            # Console handler
            c_handler = logging.StreamHandler()
            c_handler.setFormatter(formatter)
            logger.addHandler(c_handler)

            # File handler
            log_file = self.log_dir / "ingestion.log"
            f_handler = logging.FileHandler(log_file, encoding="utf-8")
            f_handler.setFormatter(formatter)
            logger.addHandler(f_handler)

    def _get_cache_path(self, symbol: str) -> Path:
        """
        Generate cache CSV path for a ticker symbol.

        :param symbol: Ticker symbol (e.g. 'EURUSD=X').
        :return: Path object to local CSV file.
        """
        clean_symbol = symbol.replace("=", "_").replace("/", "_")
        return self.data_dir / f"{clean_symbol}_1D.csv"

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean raw DataFrame by dropping missing values and standardizing index.

        :param df: Raw pandas DataFrame fetched from yfinance or loaded from CSV.
        :return: Cleaned pandas DataFrame with naive UTC DatetimeIndex.
        """
        if df.empty:
            logger.warning("Empty DataFrame passed to clean_data.")
            return df

        initial_rows = len(df)

        # Flatten MultiIndex columns if returned by yfinance
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        # Standardize column names
        df.columns = [str(col).capitalize() for col in df.columns]

        # Drop rows with NaN in critical price columns
        required_cols = [col for col in ["Open", "High", "Low", "Close"] if col in df.columns]
        df_clean = df.dropna(subset=required_cols).copy()

        dropped_rows = initial_rows - len(df_clean)
        if dropped_rows > 0:
            logger.info(f"Dropped {dropped_rows} rows containing missing/NaN price values.")

        # Ensure index is DatetimeIndex without timezone or time components
        if not isinstance(df_clean.index, pd.DatetimeIndex):
            df_clean.index = pd.to_datetime(df_clean.index)

        df_clean.index = df_clean.index.tz_localize(None).normalize()
        df_clean.index.name = "Date"

        # Sort chronologically and drop duplicate dates
        df_clean = df_clean.sort_index()
        df_clean = df_clean[~df_clean.index.duplicated(keep="first")]

        return df_clean

    def fetch_data(
        self,
        symbol: str = "EURUSD=X",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """
        Fetch daily OHLCV data for a ticker symbol, utilizing local CSV cache if available.

        :param symbol: Ticker symbol to fetch (e.g. 'EURUSD=X', 'GBPUSD=X').
        :param start_date: Optional start date string ('YYYY-MM-DD'). Defaults to 5 years ago.
        :param end_date: Optional end date string ('YYYY-MM-DD'). Defaults to today.
        :param force_refresh: If True, ignores local cache and fetches fresh data from yfinance.
        :return: Cleaned pandas DataFrame indexed by Datetime.
        """
        cache_file = self._get_cache_path(symbol)

        if not force_refresh and cache_file.exists():
            try:
                logger.info(f"Loading cached data for {symbol} from {cache_file}")
                cached_df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
                cleaned_cached_df = self.clean_data(cached_df)
                if not cleaned_cached_df.empty:
                    return cleaned_cached_df
            except Exception as e:
                logger.error(f"Failed to read cache file {cache_file}: {e}. Retrying yfinance download.")

        # Default date range: 5 years window
        if not end_date:
            end_date_dt = datetime.now()
            end_date = end_date_dt.strftime("%Y-%m-%d")
        else:
            end_date_dt = datetime.strptime(end_date, "%Y-%m-%d")

        if not start_date:
            start_date_dt = end_date_dt - timedelta(days=5 * 365)
            start_date = start_date_dt.strftime("%Y-%m-%d")

        logger.info(f"Fetching {symbol} daily data from yfinance between {start_date} and {end_date}...")

        try:
            raw_df = yf.download(
                tickers=symbol,
                start=start_date,
                end=end_date,
                interval="1d",
                progress=False,
                auto_adjust=False,
            )
        except Exception as e:
            logger.error(f"Network / yfinance download error for {symbol}: {e}")
            raise RuntimeError(f"Failed to download data for {symbol} via yfinance.") from e

        if raw_df.empty:
            logger.error(f"yfinance returned no data for symbol '{symbol}'.")
            raise ValueError(f"No data returned for ticker {symbol}.")

        df_clean = self.clean_data(raw_df)

        # Save to local CSV cache
        try:
            df_clean.to_csv(cache_file)
            logger.info(f"Successfully cached data for {symbol} to {cache_file}")
        except Exception as e:
            logger.error(f"Failed to save cached CSV to {cache_file}: {e}")

        return df_clean

    def fetch_exchange_rate(
        self, from_currency: str = "USD", to_currency: str = "USD"
    ) -> float:
        """
        Fetch the current exchange rate between two currencies.
        Returns 1.0 if from_currency == to_currency (e.g. USD account base).

        :param from_currency: Base currency code (e.g., 'USD', 'GBP', 'EUR').
        :param to_currency: Quote currency code (e.g., 'USD').
        :return: Current conversion multiplier (float).
        """
        from_curr = from_currency.upper().strip()
        to_curr = to_currency.upper().strip()

        if from_curr == to_curr:
            return 1.0

        pair_symbol = f"{from_curr}{to_curr}=X"
        try:
            logger.info(f"Fetching live exchange rate for {pair_symbol}...")
            ticker_data = yf.Ticker(pair_symbol)
            hist = ticker_data.history(period="5d")
            if not hist.empty and "Close" in hist.columns:
                latest_rate = float(hist["Close"].iloc[-1])
                logger.info(f"Current exchange rate for {pair_symbol}: {latest_rate}")
                return latest_rate
        except Exception as e:
            logger.error(f"Failed to fetch exchange rate for {pair_symbol}: {e}")

        logger.warning(f"Returning default conversion rate 1.0 for {from_curr}/{to_curr}")
        return 1.0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Module 1: Data Ingestion CLI")
    parser.add_argument("--symbol", type=str, default="EURUSD=X", help="Ticker symbol to download")
    parser.add_argument("--start", type=str, default=None, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, default=None, help="End date (YYYY-MM-DD)")
    parser.add_argument("--force-refresh", action="store_true", help="Force refresh yfinance download")

    args = parser.parse_args()

    ingestion = DataIngestion()
    df_result = ingestion.fetch_data(
        symbol=args.symbol,
        start_date=args.start,
        end_date=args.end,
        force_refresh=args.force_refresh,
    )
    print(f"Data ingestion complete for {args.symbol}. Shape: {df_result.shape}")
    print(df_result.head())
    print(f"USD to USD rate: {ingestion.fetch_exchange_rate('USD', 'USD')}")
