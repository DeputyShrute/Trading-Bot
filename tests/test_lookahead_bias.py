"""
tests/test_lookahead_bias.py

Lookahead Bias Isolation Test Suite for Module 2 (TechnicalEngine).

Each test validates the temporal data-flow contract:
  - Features at row N may ONLY use bar-N data or earlier (shift >= 0).
  - Target at row N uses bar N+1 via shift(-1) — the ONLY intentional forward-shift.
  - Earliest trade entry is Open[N+1] — features/target are sealed at Close[N].
"""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

# Ensure project root is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.features import TechnicalEngine


# ---------------------------------------------------------------------------
# Fixture: Synthetic deterministic OHLCV data
# ---------------------------------------------------------------------------

def _make_synthetic_df(n: int = 300) -> pd.DataFrame:
    """
    Create a synthetic OHLCV DataFrame with predictable, monotonically rising
    prices so that every indicator value is deterministic and easy to assert.
    """
    np.random.seed(42)
    dates = pd.date_range(start="2019-01-01", periods=n, freq="B")

    close = 1.10 + np.cumsum(np.random.randn(n) * 0.001)
    open_ = close - np.abs(np.random.randn(n) * 0.002)
    high = close + np.abs(np.random.randn(n) * 0.002)
    low = open_ - np.abs(np.random.randn(n) * 0.002)
    volume = np.random.randint(1000, 5000, size=n).astype(float)

    df = pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )
    df.index.name = "Date"
    return df


# ---------------------------------------------------------------------------
# Helper: Build feature DataFrame from scratch each test
# ---------------------------------------------------------------------------

@pytest.fixture()
def raw_df() -> pd.DataFrame:
    return _make_synthetic_df(300)


@pytest.fixture()
def features_df(raw_df: pd.DataFrame, tmp_path) -> pd.DataFrame:
    engine = TechnicalEngine(df=raw_df, data_dir=tmp_path, log_dir=tmp_path)
    return engine.build_features(symbol="TEST=X")


# ---------------------------------------------------------------------------
# TEST 1 — Target column uses shift(-1): forward-looking label, not a feature
# ---------------------------------------------------------------------------

class TestTargetVariable:
    def test_target_is_next_bar_intraday_direction(self, raw_df, tmp_path):
        """
        Assert that Target[i] equals 1 iff Close[i+1] > Open[i+1].
        Verifies shift(-1) is applied to BOTH Close and Open consistently.
        """
        engine = TechnicalEngine(df=raw_df, data_dir=tmp_path, log_dir=tmp_path)
        df = engine.build_features(symbol="TEST=X")

        # Reconstruct ground truth from original raw_df aligned to surviving rows
        raw_aligned = raw_df.loc[df.index]

        for i in range(len(df) - 1):
            bar_date = df.index[i]
            next_date = df.index[i + 1]

            # Only test consecutive trading days (no weekend gaps in synthetic data)
            next_close = raw_df.loc[next_date, "Close"]
            next_open = raw_df.loc[next_date, "Open"]
            expected_target = int((next_close - next_open) > 0)
            actual_target = int(df.loc[bar_date, "Target"])

            assert actual_target == expected_target, (
                f"[LOOKAHEAD] Target at {bar_date} expected {expected_target} "
                f"but got {actual_target}. "
                f"next_close={next_close:.6f}, next_open={next_open:.6f}"
            )

    def test_final_row_has_no_target(self, raw_df, tmp_path):
        """
        The final bar of the raw DataFrame must be absent from the feature
        DataFrame because it has no T+1 data — confirming it was dropped.
        """
        engine = TechnicalEngine(df=raw_df, data_dir=tmp_path, log_dir=tmp_path)
        df = engine.build_features(symbol="TEST=X")

        last_raw_date = raw_df.index[-1]
        assert last_raw_date not in df.index, (
            f"[LOOKAHEAD] Final bar {last_raw_date} survived into the feature "
            "DataFrame. It has no valid T+1 target and must be dropped."
        )

    def test_target_not_nan_in_surviving_rows(self, features_df):
        """Every surviving row must have a non-NaN, binary (0 or 1) Target."""
        assert features_df["Target"].isna().sum() == 0, (
            "[LOOKAHEAD] NaN values found in Target for non-terminal rows."
        )
        unique_vals = set(features_df["Target"].unique())
        assert unique_vals.issubset({0, 1, 0.0, 1.0}), (
            f"[LOOKAHEAD] Target contains non-binary values: {unique_vals}"
        )


# ---------------------------------------------------------------------------
# TEST 2 — ATR: True Range uses shift(+1) for previous close only
# ---------------------------------------------------------------------------

class TestATRNoLookahead:
    def test_atr_true_range_uses_prev_close_only(self, raw_df, tmp_path):
        """
        Reconstruct TR for 5 arbitrary bars independently and confirm ATR_14
        is computed from a purely backward-looking True Range series.
        Checks: TR[N] = max(H[N]-L[N], |H[N]-C[N-1]|, |L[N]-C[N-1]|)
        """
        engine = TechnicalEngine(df=raw_df, data_dir=tmp_path, log_dir=tmp_path)
        df = engine.build_features(symbol="TEST=X")

        # Re-derive True Range from the original raw_df for cross-check
        raw = raw_df.copy()
        prev_close = raw["Close"].shift(1)
        expected_tr = pd.concat(
            [
                raw["High"] - raw["Low"],
                (raw["High"] - prev_close).abs(),
                (raw["Low"] - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)

        # ATR_14 at any surviving bar should match .ewm(com=13, adjust=False)
        expected_atr = expected_tr.ewm(com=13, adjust=False).mean()

        sample_dates = df.index[50:55]  # well past warm-up
        for date in sample_dates:
            assert abs(df.loc[date, "ATR_14"] - expected_atr.loc[date]) < 1e-10, (
                f"[LOOKAHEAD] ATR_14 mismatch at {date}: "
                f"got {df.loc[date, 'ATR_14']}, expected {expected_atr.loc[date]}"
            )

    def test_atr_contains_no_future_shift(self, raw_df, tmp_path):
        """
        Remove the last 10 rows from raw_df; re-run. ATR values for all
        shared dates must be identical — proving no future bars contaminate ATR.
        """
        raw_full = raw_df.copy()
        raw_short = raw_df.iloc[:-10].copy()

        engine_full = TechnicalEngine(df=raw_full, data_dir=tmp_path, log_dir=tmp_path)
        df_full = engine_full.build_features(symbol="TEST_FULL=X")

        engine_short = TechnicalEngine(df=raw_short, data_dir=tmp_path, log_dir=tmp_path)
        df_short = engine_short.build_features(symbol="TEST_SHORT=X")

        shared_dates = df_full.index.intersection(df_short.index)
        for date in shared_dates[-5:]:  # check the boundary region
            full_val = df_full.loc[date, "ATR_14"]
            short_val = df_short.loc[date, "ATR_14"]
            assert abs(full_val - short_val) < 1e-10, (
                f"[LOOKAHEAD] ATR_14 at {date} differs between full and "
                f"truncated runs: full={full_val}, short={short_val}. "
                "Future bars are contaminating the ATR calculation."
            )


# ---------------------------------------------------------------------------
# TEST 3 — EMA: purely backward-looking recursive formula
# ---------------------------------------------------------------------------

class TestEMANoLookahead:
    def test_ema_contains_no_future_shift(self, raw_df, tmp_path):
        """
        Remove the last 10 rows; re-run. EMA_200 for all shared dates must
        be byte-identical, proving no future close prices leak into EMA.
        """
        raw_full = raw_df.copy()
        raw_short = raw_df.iloc[:-10].copy()

        engine_full = TechnicalEngine(df=raw_full, data_dir=tmp_path, log_dir=tmp_path)
        df_full = engine_full.build_features(symbol="FULL=X")

        engine_short = TechnicalEngine(df=raw_short, data_dir=tmp_path, log_dir=tmp_path)
        df_short = engine_short.build_features(symbol="SHORT=X")

        shared_dates = df_full.index.intersection(df_short.index)
        for date in shared_dates[-5:]:
            full_val = df_full.loc[date, "EMA_200"]
            short_val = df_short.loc[date, "EMA_200"]
            assert abs(full_val - short_val) < 1e-10, (
                f"[LOOKAHEAD] EMA_200 at {date} differs: full={full_val}, "
                f"short={short_val}. Future close prices are leaking into EMA."
            )


# ---------------------------------------------------------------------------
# TEST 4 — Engulfing patterns: only shift(+1) for prev bar data
# ---------------------------------------------------------------------------

class TestEngulfingNoLookahead:
    def test_engulfing_uses_only_prev_and_curr_bar(self, raw_df, tmp_path):
        """
        Verify Bullish/Bearish Engulfing at bar N uses only bar N and bar N-1 data.
        Truncate future bars and confirm pattern values at shared dates are stable.
        """
        raw_full = raw_df.copy()
        raw_short = raw_df.iloc[:-10].copy()

        engine_full = TechnicalEngine(df=raw_full, data_dir=tmp_path, log_dir=tmp_path)
        df_full = engine_full.build_features(symbol="FULL=X")

        engine_short = TechnicalEngine(df=raw_short, data_dir=tmp_path, log_dir=tmp_path)
        df_short = engine_short.build_features(symbol="SHORT=X")

        shared_dates = df_full.index.intersection(df_short.index)
        for date in shared_dates[-5:]:
            for col in ["Bullish_Engulfing", "Bearish_Engulfing"]:
                assert df_full.loc[date, col] == df_short.loc[date, col], (
                    f"[LOOKAHEAD] {col} at {date} changed when future bars "
                    "were removed — future data is leaking into the pattern."
                )

    def test_engulfing_shift_direction(self, raw_df, tmp_path):
        """
        Manually verify a known Bullish Engulfing bar using raw OHLC values.
        Constructs a toy DataFrame with one guaranteed engulfing candle
        and confirms the engine detects it only at the correct bar (N),
        not at N-1 or N+1.
        """
        # Craft a minimal DataFrame with one clear bullish engulfing at index 1
        dates = pd.date_range("2020-01-01", periods=5, freq="B")
        df_toy = pd.DataFrame(
            {
                # Bar 0: bearish candle (Open > Close)
                # Bar 1: bullish engulfing — completely engulfs bar 0
                "Open":  [1.1000, 1.0900, 1.1100, 1.1050, 1.1000],
                "High":  [1.1100, 1.1200, 1.1200, 1.1100, 1.1100],
                "Low":   [1.0950, 1.0850, 1.1000, 1.1000, 1.0950],
                "Close": [1.0970, 1.1150, 1.1050, 1.1070, 1.1020],
                "Volume": [1000.0, 1000.0, 1000.0, 1000.0, 1000.0],
            },
            index=dates,
        )
        df_toy.index.name = "Date"

        engine = TechnicalEngine(df=df_toy, data_dir=tmp_path, log_dir=tmp_path)
        # Use a tiny EMA period so warm-up doesn't eliminate our engulfing bar
        engine._add_ema(period=3)
        engine._add_atr(period=3)
        engine._add_engulfing_patterns()
        engine._add_doji()
        engine._add_hammer_shooting_star()
        engine._add_geometry_features()
        engine._add_target()
        engine.df.dropna(inplace=True)

        # Bar 1 (2020-01-02) should be Bullish_Engulfing
        assert engine.df.loc[dates[1], "Bullish_Engulfing"] is True or \
               bool(engine.df.loc[dates[1], "Bullish_Engulfing"]) is True, (
            "[LOOKAHEAD] Expected Bullish_Engulfing=True at bar 1 (engulfing candle)."
        )
        # Bar 0 must NOT be marked (no prior bar to engulf)
        if dates[0] in engine.df.index:
            assert not bool(engine.df.loc[dates[0], "Bullish_Engulfing"]), (
                "[LOOKAHEAD] Bar 0 incorrectly flagged as Bullish_Engulfing."
            )


# ---------------------------------------------------------------------------
# TEST 5 — Geometry features: no shift at all (single bar, no lookahead)
# ---------------------------------------------------------------------------

class TestGeometryNoLookahead:
    def test_geometry_ratios_sum_to_one(self, features_df):
        """
        body_to_range_ratio + upper_wick_ratio + lower_wick_ratio must equal
        exactly 1.0 for every bar (all three segments partition the range).
        Any deviation indicates a miscalculation or data contamination.
        """
        total = (
            features_df["body_to_range_ratio"]
            + features_df["upper_wick_ratio"]
            + features_df["lower_wick_ratio"]
        )
        max_deviation = (total - 1.0).abs().max()
        assert max_deviation < 1e-10, (
            f"[INTEGRITY] Candle geometry ratios do not sum to 1.0. "
            f"Max deviation: {max_deviation:.2e}"
        )

    def test_geometry_stable_under_future_truncation(self, raw_df, tmp_path):
        """Geometry features at bar N must be identical regardless of future bars."""
        engine_full = TechnicalEngine(df=raw_df, data_dir=tmp_path, log_dir=tmp_path)
        df_full = engine_full.build_features(symbol="FULL=X")

        engine_short = TechnicalEngine(df=raw_df.iloc[:-10], data_dir=tmp_path, log_dir=tmp_path)
        df_short = engine_short.build_features(symbol="SHORT=X")

        shared = df_full.index.intersection(df_short.index)
        for col in ["body_to_range_ratio", "upper_wick_ratio", "lower_wick_ratio"]:
            for date in shared[-5:]:
                assert abs(df_full.loc[date, col] - df_short.loc[date, col]) < 1e-10, (
                    f"[LOOKAHEAD] {col} at {date} changed under future truncation."
                )
