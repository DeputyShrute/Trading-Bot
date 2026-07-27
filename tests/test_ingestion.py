import os
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

# Add src to python path for absolute imports
SRC_PATH = Path(__file__).resolve().parent.parent / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from ingestion import DataIngestion


class TestDataIngestion(unittest.TestCase):
    def setUp(self):
        self.project_root = Path(__file__).resolve().parent.parent
        self.test_data_dir = self.project_root / "tests" / "tmp_data"
        self.test_log_dir = self.project_root / "tests" / "tmp_logs"
        self.ingestion = DataIngestion(
            data_dir=self.test_data_dir, log_dir=self.test_log_dir
        )

    def tearDown(self):
        # Cleanup temporary test files
        if self.test_data_dir.exists():
            for f in self.test_data_dir.glob("*"):
                try:
                    f.unlink()
                except OSError:
                    pass
            try:
                self.test_data_dir.rmdir()
            except OSError:
                pass
        if self.test_log_dir.exists():
            for f in self.test_log_dir.glob("*"):
                try:
                    f.unlink()
                except OSError:
                    pass
            try:
                self.test_log_dir.rmdir()
            except OSError:
                pass

    def test_clean_data(self):
        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        raw_df = pd.DataFrame(
            {
                "Open": [1.08, np.nan, 1.09, 1.10, 1.11],
                "High": [1.09, 1.085, 1.10, 1.11, 1.12],
                "Low": [1.07, 1.075, 1.08, 1.09, 1.10],
                "Close": [1.085, 1.08, 1.095, 1.105, 1.115],
                "Volume": [100, 200, 300, 400, 500],
            },
            index=dates,
        )
        cleaned = self.ingestion.clean_data(raw_df)
        self.assertEqual(len(cleaned), 4)  # 1 row dropped due to NaN in Open
        self.assertTrue(isinstance(cleaned.index, pd.DatetimeIndex))
        self.assertFalse(cleaned.isnull().any().any())

    def test_fetch_data_e2e(self):
        # Real download test with yfinance
        df = self.ingestion.fetch_data(
            symbol="EURUSD=X",
            start_date="2024-01-01",
            end_date="2024-01-15",
            force_refresh=True,
        )
        self.assertIsInstance(df, pd.DataFrame)
        self.assertFalse(df.empty)
        self.assertTrue("Close" in df.columns)

        # Check cache creation
        cache_path = self.ingestion._get_cache_path("EURUSD=X")
        self.assertTrue(cache_path.exists())

        # Check loading from cache
        cached_df = self.ingestion.fetch_data(
            symbol="EURUSD=X",
            start_date="2024-01-01",
            end_date="2024-01-15",
            force_refresh=False,
        )
        self.assertEqual(len(df), len(cached_df))

    def test_fetch_exchange_rate(self):
        # Same currency rate should return 1.0
        rate_usd = self.ingestion.fetch_exchange_rate("USD", "USD")
        self.assertEqual(rate_usd, 1.0)


if __name__ == "__main__":
    unittest.main()
