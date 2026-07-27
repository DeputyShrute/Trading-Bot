import logging
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

# Configure logger
logger = logging.getLogger("features")
logger.setLevel(logging.INFO)


class TechnicalEngine:
    """
    Module 2: Deterministic Technical Feature Engine.

    Accepts a clean OHLCV DataFrame from Module 1 (DataIngestion) and engineers
    deterministic technical indicators, candlestick pattern booleans, candle
    geometry ratios, and a binarized target variable.

    All pattern logic is implemented with vectorized Pandas/NumPy — no external
    TA libraries are used. No lookahead bias: features for bar N use only data
    available at the close of bar N. The Target variable uses bar N+1 data
    and is computed via a forward-shift, with the final row dropped.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        data_dir: Optional[Union[str, Path]] = None,
        log_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        """
        Initialise TechnicalEngine with a clean OHLCV DataFrame.

        :param df: Clean DataFrame from DataIngestion.fetch_data() with columns
                   [Open, High, Low, Close, Volume] and a DatetimeIndex.
        :param data_dir: Optional path override for the data cache directory.
        :param log_dir: Optional path override for the log directory.
        """
        base_dir = Path(__file__).resolve().parent.parent
        self.data_dir = Path(data_dir) if data_dir else base_dir / "data"
        self.log_dir = Path(log_dir) if log_dir else base_dir / "logs"

        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self._setup_logging()

        required_cols = {"Open", "High", "Low", "Close"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(
                f"TechnicalEngine requires columns {required_cols}. "
                f"Missing: {missing}"
            )

        # Work on a copy to avoid mutating the caller's DataFrame
        self.df = df.copy()
        logger.info(
            f"TechnicalEngine initialised with DataFrame shape {self.df.shape}."
        )

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _setup_logging(self) -> None:
        """Configure stream and file loggers targeting the logs directory."""
        if not logger.handlers:
            formatter = logging.Formatter(
                "[%(asctime)s] %(levelname)s - %(name)s - %(message)s"
            )

            c_handler = logging.StreamHandler()
            c_handler.setFormatter(formatter)
            logger.addHandler(c_handler)

            log_file = self.log_dir / "features.log"
            f_handler = logging.FileHandler(log_file, encoding="utf-8")
            f_handler.setFormatter(formatter)
            logger.addHandler(f_handler)

    # ------------------------------------------------------------------
    # Private indicator methods
    # ------------------------------------------------------------------

    def _add_ema(self, period: int = 200) -> None:
        """
        Add an Exponential Moving Average column to self.df.

        Uses the industry-standard recursive (Wilder-style) formula with
        adjust=False. Column name: EMA_{period}.

        :param period: EMA span (default 200).
        """
        col = f"EMA_{period}"
        self.df[col] = (
            self.df["Close"]
            .ewm(span=period, adjust=False)
            .mean()
        )
        logger.debug(f"Computed {col}.")

    def _add_atr(self, period: int = 14) -> None:
        """
        Add Wilder's Average True Range column to self.df.

        True Range = max(High-Low, |High-PrevClose|, |Low-PrevClose|).
        Smoothing: ewm(com=period-1, adjust=False) — equivalent to alpha=1/period.
        Column name: ATR_{period}.

        :param period: ATR period (default 14).
        """
        high = self.df["High"]
        low = self.df["Low"]
        prev_close = self.df["Close"].shift(1)

        true_range = pd.concat(
            [
                high - low,
                (high - prev_close).abs(),
                (low - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)

        col = f"ATR_{period}"
        self.df[col] = true_range.ewm(com=period - 1, adjust=False).mean()
        logger.debug(f"Computed {col}.")

    def _add_engulfing_patterns(self) -> None:
        """
        Add boolean Bullish_Engulfing and Bearish_Engulfing columns.

        Pragmatic Forex-adapted definition (3 conditions):
        On daily Forex data from yfinance, the strict textbook engulfing
        (requiring current open to gap below prev close AND current close to
        gap above prev open) is mathematically impossible because both conditions
        are mutually exclusive when open gaps are present.

        This implementation uses a body-size reversal definition reliable on
        daily Forex OHLCV:

        Bullish_Engulfing (t):
            - prev bar was bearish: prev_Close < prev_Open
            - curr bar is bullish:  Close > Open
            - curr body size >= prev body size (stronger reversal candle)

        Bearish_Engulfing (t):
            - prev bar was bullish: prev_Close > prev_Open
            - curr bar is bearish:  Close < Open
            - curr body size >= prev body size (stronger reversal candle)
        """
        prev_open = self.df["Open"].shift(1)
        prev_close = self.df["Close"].shift(1)
        curr_open = self.df["Open"]
        curr_close = self.df["Close"]

        # Body sizes (absolute)
        curr_body = (curr_close - curr_open).abs()
        prev_body = (prev_close - prev_open).abs()

        # Current bar's body must be at least as large as prior bar's body
        body_size_qualifies = curr_body >= prev_body

        self.df["Bullish_Engulfing"] = (
            (prev_close < prev_open)    # prior candle was bearish
            & (curr_close > curr_open)  # current candle is bullish
            & body_size_qualifies       # current body >= prior body
        )

        self.df["Bearish_Engulfing"] = (
            (prev_close > prev_open)    # prior candle was bullish
            & (curr_close < curr_open)  # current candle is bearish
            & body_size_qualifies       # current body >= prior body
        )
        logger.debug("Computed Bullish_Engulfing and Bearish_Engulfing.")




    def _add_hammer_shooting_star(self) -> None:
        """
        Add boolean Hammer and Shooting_Star columns.

        Both patterns use the total candle range (High - Low) as the basis.
        Bars where High == Low are excluded (NaN handled by guard).

        Hammer (t):
            - Body in upper third of range: body_bottom >= Low + (2/3) * range
            - Lower wick >= 2 * body size
            - Upper wick <= 10% of range

        Shooting_Star (t) — mirror of Hammer:
            - Body in lower third of range: body_top <= Low + (1/3) * range
            - Upper wick >= 2 * body size
            - Lower wick <= 10% of range
        """
        high = self.df["High"]
        low = self.df["Low"]
        candle_range = (high - low).replace(0, np.nan)

        body_top = self.df[["Open", "Close"]].max(axis=1)
        body_bottom = self.df[["Open", "Close"]].min(axis=1)
        body_size = (body_top - body_bottom).abs()

        upper_wick = high - body_top
        lower_wick = body_bottom - low

        # Hammer conditions
        self.df["Hammer"] = (
            (body_bottom >= low + (2.0 / 3.0) * candle_range)   # body in upper 1/3
            & (lower_wick >= 2.0 * body_size)                    # long lower wick
            & (upper_wick <= 0.10 * candle_range)                # minimal upper wick
        )

        # Shooting Star conditions
        self.df["Shooting_Star"] = (
            (body_top <= low + (1.0 / 3.0) * candle_range)      # body in lower 1/3
            & (upper_wick >= 2.0 * body_size)                    # long upper wick
            & (lower_wick <= 0.10 * candle_range)                # minimal lower wick
        )
        logger.debug("Computed Hammer and Shooting_Star.")

    def _add_doji(self) -> None:
        """
        Add a boolean Doji column.

        A Doji occurs when the body size is <= 10% of the total candle range,
        indicating market indecision. Bars where High == Low are excluded
        (range is replaced with NaN, making the condition False).
        """
        candle_range = (self.df["High"] - self.df["Low"]).replace(0, np.nan)
        body_size = (self.df["Close"] - self.df["Open"]).abs()

        self.df["Doji"] = body_size <= (0.10 * candle_range)
        logger.debug("Computed Doji.")

    def _add_inside_bar(self) -> None:
        """
        Add Inside Bar Breakout columns.
        An Inside Bar is when High <= Prev High and Low >= Prev Low.
        """
        prev_high = self.df["High"].shift(1)
        prev_low = self.df["Low"].shift(1)
        curr_high = self.df["High"]
        curr_low = self.df["Low"]
        curr_close = self.df["Close"]
        curr_open = self.df["Open"]

        is_inside_bar = (curr_high <= prev_high) & (curr_low >= prev_low)
        self.df["Bullish_Inside_Bar"] = is_inside_bar & (curr_close > curr_open)
        self.df["Bearish_Inside_Bar"] = is_inside_bar & (curr_close < curr_open)
        logger.debug("Computed Bullish_Inside_Bar and Bearish_Inside_Bar.")

    def _add_geometry_features(self) -> None:
        """
        Add three continuous candle geometry ratio columns.

        All ratios use (High - Low) as the denominator. Bars where
        High == Low produce NaN values, which are caught by the final
        dropna() call in build_features().

        Columns added:
            - body_to_range_ratio : |Close - Open| / (High - Low)
            - upper_wick_ratio    : (High - max(Open, Close)) / (High - Low)
            - lower_wick_ratio    : (min(Open, Close) - Low) / (High - Low)
        """
        high = self.df["High"]
        low = self.df["Low"]
        candle_range = (high - low).replace(0, np.nan)

        body_top = self.df[["Open", "Close"]].max(axis=1)
        body_bottom = self.df[["Open", "Close"]].min(axis=1)

        self.df["body_to_range_ratio"] = (body_top - body_bottom).abs() / candle_range
        self.df["upper_wick_ratio"] = (high - body_top) / candle_range
        self.df["lower_wick_ratio"] = (body_bottom - low) / candle_range
        logger.debug("Computed body_to_range_ratio, upper_wick_ratio, lower_wick_ratio.")

    def _add_target(self) -> None:
        """
        Add the binarized next-day intraday direction target.

        Target = (Close_{t+1} - Open_{t+1}):
            - 1 if the next bar's intraday move is positive (Close > Open)
            - 0 if zero or negative

        The final row of the DataFrame is dropped because no T+1 data is
        available for it, preventing lookahead bias.
        """
        self.df["Target"] = (self.df["Close"].shift(-1) > self.df["Open"].shift(-1)).astype(int)

        # The final row has no valid T+1 data — mark as NaN so dropna() removes it cleanly
        self.df.loc[self.df.index[-1], "Target"] = np.nan
        logger.debug("Computed Target variable (T+1 intraday direction).")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build_features(self, symbol: str = "EURUSD=X") -> pd.DataFrame:
        """
        Compute all technical features and return the enriched DataFrame.

        Steps:
            1. 200-period EMA (macro trend filter)
            2. 14-period ATR via Wilder's smoothing (volatility filter)
            3. Bullish & Bearish Engulfing boolean patterns
            4. Hammer & Shooting Star boolean patterns
            5. Doji boolean pattern
            6. Candle geometry ratios (body_to_range, upper_wick, lower_wick)
            7. Binarized T+1 intraday Target variable
            8. Drop NaN rows (warm-up period + final row)
            9. Persist enriched DataFrame to data/<symbol>_features.csv

        :param symbol: Ticker symbol used to derive the output CSV filename
                       (e.g. 'EURUSD=X' -> 'EURUSD_X_features.csv').
        :return: Enriched pandas DataFrame with all features and target column.
        """
        logger.info(f"Building features for {symbol}. Input shape: {self.df.shape}.")

        self._add_ema(period=200)
        self._add_atr(period=14)
        self._add_engulfing_patterns()
        self._add_hammer_shooting_star()
        self._add_doji()
        self._add_inside_bar()
        self._add_geometry_features()
        self._add_target()

        # Drop all NaN rows (EMA/ATR warm-up + last row with no T+1 target)
        rows_before = len(self.df)
        self.df.dropna(inplace=True)
        rows_dropped = rows_before - len(self.df)
        logger.info(
            f"Dropped {rows_dropped} NaN rows (warm-up + terminal). "
            f"Final shape: {self.df.shape}."
        )

        # Persist to CSV in data directory
        clean_symbol = symbol.replace("=", "_").replace("/", "_")
        cache_path = self.data_dir / f"{clean_symbol}_features.csv"
        try:
            self.df.to_csv(cache_path)
            logger.info(f"Enriched feature DataFrame saved to {cache_path}.")
        except Exception as e:
            logger.error(f"Failed to save features CSV to {cache_path}: {e}")

        return self.df


# ----------------------------------------------------------------------
# CLI entry point — mirrors the Module 1 interface
# ----------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    from src.ingestion import DataIngestion

    parser = argparse.ArgumentParser(
        description="Module 2: Deterministic Technical Feature Engine CLI"
    )
    parser.add_argument(
        "--symbol",
        type=str,
        default="EURUSD=X",
        help="Ticker symbol (e.g. 'EURUSD=X', 'GBPUSD=X')",
    )
    parser.add_argument(
        "--start",
        type=str,
        default=None,
        help="Start date for data fetch (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--end",
        type=str,
        default=None,
        help="End date for data fetch (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Force re-download from yfinance, ignoring local cache",
    )

    args = parser.parse_args()

    # --- Step 1: Ingest data via Module 1 ---
    ingestion = DataIngestion()
    raw_df = ingestion.fetch_data(
        symbol=args.symbol,
        start_date=args.start,
        end_date=args.end,
        force_refresh=args.force_refresh,
    )

    # --- Step 2: Build features via Module 2 ---
    engine = TechnicalEngine(df=raw_df)
    features_df = engine.build_features(symbol=args.symbol)

    logger.info(
        f"Feature engineering complete for {args.symbol}. "
        f"Shape: {features_df.shape}"
    )
    logger.info(f"Columns: {list(features_df.columns)}")
    logger.info(f"\n{features_df.tail(5).to_string()}")
