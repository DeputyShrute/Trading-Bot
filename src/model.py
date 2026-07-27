import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# Configure logger
logger = logging.getLogger("model")
logger.setLevel(logging.INFO)

# Ordered list of feature columns used for training and inference.
# Defined at module level so it is accessible without a live instance.
_FEATURE_COLS: List[str] = [
    "return_1d",
    "return_5d",
    "return_10d",
    "ema_distance_pct",
    "atr_normalised",
    "rsi_14",
    "body_to_range_ratio",
    "upper_wick_ratio",
    "lower_wick_ratio",
    "Bullish_Engulfing",
    "Bearish_Engulfing",
    "Hammer",
    "Shooting_Star",
    "Doji",
    "Bullish_Inside_Bar",
    "Bearish_Inside_Bar",
]


class ModelEngine:
    """
    Module 3: XGBoost Predictive Model (The Validator).

    Accepts the enriched DataFrame from TechnicalEngine.build_features(),
    engineers additional stationary ML features internally, and trains an
    XGBoost binary classifier with a strict 70/10/20 chronological split
    and early stopping to prevent overfitting.

    Pipeline contract:
        - Features at index t predict Target_t = (Close_{t+1} - Open_{t+1}) > 0
        - No absolute price values are ever passed to the model
        - StandardScaler is fit strictly on the training set
        - self.feature_names enforces exact column ordering at inference time

    Public API:
        train(symbol)          -> pd.DataFrame  (predictions on test set)
        predict_latest(row)    -> float          (T+1 probability for live bar)
        ModelEngine.load(...)  -> ModelEngine    (reinstantiate from disk)
    """

    def __init__(
        self,
        df: pd.DataFrame,
        models_dir: Optional[Union[str, Path]] = None,
        data_dir: Optional[Union[str, Path]] = None,
        log_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        """
        Initialise ModelEngine with an enriched OHLCV + features DataFrame.

        :param df: Enriched DataFrame from TechnicalEngine.build_features().
                   Must contain EMA_200, ATR_14, Target, and OHLC columns.
        :param models_dir: Optional override for the model artefacts directory.
        :param data_dir: Optional override for the data/predictions directory.
        :param log_dir: Optional override for the log directory.
        """
        base_dir = Path(__file__).resolve().parent.parent
        self.models_dir = Path(models_dir) if models_dir else base_dir / "models"
        self.data_dir = Path(data_dir) if data_dir else base_dir / "data"
        self.log_dir = Path(log_dir) if log_dir else base_dir / "logs"

        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self._setup_logging()

        # Validate required upstream columns
        required = {"Open", "High", "Low", "Close", "EMA_200", "ATR_14", "Target"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(
                f"ModelEngine requires columns {required}. Missing: {missing}"
            )

        self.df = df.copy()
        self.model: Optional[XGBClassifier] = None
        self.scaler: Optional[StandardScaler] = None
        self.feature_names: Optional[List[str]] = None
        self.feature_matrix: Optional[pd.DataFrame] = None  # full ML feature matrix post-train
        self.evaluation_metrics: Optional[Dict] = None

        logger.info(
            f"ModelEngine initialised. Input DataFrame shape: {self.df.shape}."
        )

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _setup_logging(self) -> None:
        """Configure console and file handlers targeting logs/models.log."""
        if not logger.handlers:
            formatter = logging.Formatter(
                "[%(asctime)s] %(levelname)s - %(name)s - %(message)s"
            )
            c_handler = logging.StreamHandler()
            c_handler.setFormatter(formatter)
            logger.addHandler(c_handler)

            log_file = self.log_dir / "models.log"
            f_handler = logging.FileHandler(log_file, encoding="utf-8")
            f_handler.setFormatter(formatter)
            logger.addHandler(f_handler)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _compute_rsi(self, series: pd.Series, period: int = 14) -> pd.Series:
        """
        Compute Wilder's RSI using pure Pandas/NumPy — no external TA library.

        Uses exponential weighted smoothing with com=period-1 (equivalent to
        Wilder's alpha = 1/period). NaN values are emitted during the warm-up
        period and handled by the combined dropna() call in _build_ml_features().

        :param series: Close price series aligned to self.df.index.
        :param period: RSI period (default 14).
        :return: pd.Series of RSI values in [0, 100].
        """
        delta = series.diff()
        gain = delta.clip(lower=0).ewm(com=period - 1, adjust=False).mean()
        loss = (-delta).clip(lower=0).ewm(com=period - 1, adjust=False).mean()
        rs = gain / loss.replace(0, np.nan)
        return 100.0 - (100.0 / (1.0 + rs))

    def _build_ml_features(self) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Build the stationary ML feature matrix and aligned target series.

        Additional features computed here (on top of Module 2 output):
            - return_1d       : 1-day percentage return
            - return_5d       : 5-day percentage return
            - return_10d      : 10-day percentage return
            - ema_distance_pct: (Close - EMA_200) / EMA_200
            - atr_normalised  : ATR_14 / Close
            - rsi_14          : Wilder's 14-period RSI

        Refinement 4 (alignment guard): dropna() is called on the combined
        [feature_cols + Target] DataFrame so that X.iloc[i] always maps to
        y.iloc[i] — no separate dropna on X and y that could desync indices.

        :return: Tuple of (X: pd.DataFrame, y: pd.Series).
        """
        feat = pd.DataFrame(index=self.df.index)

        # Stationary price-derived features (no absolute prices)
        feat["return_1d"] = self.df["Close"].pct_change(1)
        feat["return_5d"] = self.df["Close"].pct_change(5)
        feat["return_10d"] = self.df["Close"].pct_change(10)
        feat["ema_distance_pct"] = (
            (self.df["Close"] - self.df["EMA_200"]) / self.df["EMA_200"]
        )
        feat["atr_normalised"] = self.df["ATR_14"] / self.df["Close"]
        feat["rsi_14"] = self._compute_rsi(self.df["Close"], period=14)

        # Pass-through geometry features from Module 2 (already stationary)
        for col in ["body_to_range_ratio", "upper_wick_ratio", "lower_wick_ratio"]:
            feat[col] = self.df[col]

        # Boolean pattern columns — cast to int for XGBoost compatibility
        for col in [
            "Bullish_Engulfing",
            "Bearish_Engulfing",
            "Hammer",
            "Shooting_Star",
            "Doji",
            "Bullish_Inside_Bar",
            "Bearish_Inside_Bar",
        ]:
            feat[col] = self.df[col].astype(int)

        # Alignment guard: join Target onto feature frame, drop NaN rows together
        combined = feat.join(self.df["Target"])
        combined.dropna(inplace=True)

        X = combined[_FEATURE_COLS]
        y = combined["Target"].astype(int)

        logger.info(
            f"ML feature matrix built. Shape: {X.shape}. "
            f"Target distribution: {y.value_counts().to_dict()}."
        )
        return X, y

    def _split(
        self, X: pd.DataFrame, y: pd.Series
    ) -> Tuple[
        pd.DataFrame,
        pd.DataFrame,
        pd.DataFrame,
        pd.Series,
        pd.Series,
        pd.Series,
    ]:
        """
        Perform a strict 70/10/20 chronological split — no shuffling.

        The middle 10% (validation set) is used as eval_set for XGBoost
        early stopping. The final 20% (test set) is used only for evaluation.

        :param X: Full feature DataFrame, chronologically ordered.
        :param y: Full target Series, aligned to X.
        :return: (X_train, X_val, X_test, y_train, y_val, y_test).
        """
        n = len(X)
        train_end = int(n * 0.70)
        val_end = int(n * 0.80)

        X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
        X_val, y_val = X.iloc[train_end:val_end], y.iloc[train_end:val_end]
        X_test, y_test = X.iloc[val_end:], y.iloc[val_end:]

        logger.info(
            f"Chronological split (70/10/20) — "
            f"Train: {len(X_train)} rows "
            f"({X_train.index.min().date()} → {X_train.index.max().date()}), "
            f"Val: {len(X_val)} rows "
            f"({X_val.index.min().date()} → {X_val.index.max().date()}), "
            f"Test: {len(X_test)} rows "
            f"({X_test.index.min().date()} → {X_test.index.max().date()})."
        )
        return X_train, X_val, X_test, y_train, y_val, y_test

    def _scale(
        self,
        X_train: pd.DataFrame,
        X_val: pd.DataFrame,
        X_test: pd.DataFrame,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Fit StandardScaler on training data only, then transform all splits.

        Note: XGBoost is scale-invariant (tree splits are monotonic), so
        scaling does not affect model accuracy here. It is retained so the
        pipeline is immediately compatible with any future ensemble members
        (Logistic Regression, SVM, Neural Networks) without changes.

        :param X_train: Training feature DataFrame.
        :param X_val: Validation feature DataFrame.
        :param X_test: Test feature DataFrame.
        :return: Tuple of scaled numpy arrays (train, val, test).
        """
        self.scaler = StandardScaler()
        self.scaler.fit(X_train)  # fit on training set ONLY — no leakage

        X_train_s = self.scaler.transform(X_train)
        X_val_s = self.scaler.transform(X_val)
        X_test_s = self.scaler.transform(X_test)

        logger.debug("StandardScaler fitted on training set and applied to all splits.")
        return X_train_s, X_val_s, X_test_s

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(self, symbol: str = "EURUSD=X") -> pd.DataFrame:
        """
        Execute the full training pipeline and return test-set predictions.

        Steps:
            1. Build stationary ML feature matrix (_build_ml_features)
            2. Chronological 70/10/20 split (_split)
            3. Fit StandardScaler on train, transform all splits (_scale)
            4. Record self.feature_names for inference ordering (Refinement 1)
            5. Train XGBClassifier with eval_set + early stopping (Refinement 2)
            6. Evaluate on test set — log Accuracy, ROC-AUC, classification_report
            7. Persist model dict (model + feature_names) and scaler via joblib
            8. Build, persist, and return predictions DataFrame for test set

        :param symbol: Ticker symbol, used to derive output filenames.
        :return: DataFrame with columns [Probability, Predicted_Class, Actual_Target]
                 indexed by the test-set DatetimeIndex.
        """
        logger.info(f"Starting ModelEngine.train() for symbol: {symbol}.")

        # Step 1: Feature matrix
        X, y = self._build_ml_features()
        self.feature_matrix = X  # expose full matrix for CLI / downstream use

        # Step 2: Chronological split
        X_train, X_val, X_test, y_train, y_val, y_test = self._split(X, y)

        # Step 3: Scale
        X_train_s, X_val_s, X_test_s = self._scale(X_train, X_val, X_test)

        # Step 4: Record exact feature ordering for safe inference
        self.feature_names = list(X_train.columns)
        logger.info(f"Feature names recorded ({len(self.feature_names)}): {self.feature_names}.")

        # Calculate scale_pos_weight for class imbalance calibration and log value counts
        n_neg = int((y_train == 0).sum())
        n_pos = int((y_train == 1).sum())
        scale_pos_weight = float(n_neg / n_pos) if n_pos > 0 else 1.0
        logger.info(
            f"y_train value counts: 0 (Bearish): {n_neg}, 1 (Bullish): {n_pos} | "
            f"scale_pos_weight: {scale_pos_weight:.4f}."
        )

        # Step 5: Train XGBoost with early stopping
        self.model = XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.80,
            colsample_bytree=0.80,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            early_stopping_rounds=30,
            random_state=42,
        )

        self.model.fit(
            X_train_s,
            y_train,
            eval_set=[(X_val_s, y_val)],
            verbose=False,
        )

        best_iteration = self.model.best_iteration
        logger.info(
            f"XGBoost training complete. "
            f"Best iteration (early stopping): {best_iteration}."
        )

        # Step 6: Evaluate on test set
        y_prob = self.model.predict_proba(X_test_s)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        accuracy = accuracy_score(y_test, y_pred)
        try:
            auc = roc_auc_score(y_test, y_prob)
        except ValueError:
            auc = float("nan")
            logger.warning("ROC-AUC could not be computed (single class in test set).")

        report = classification_report(y_test, y_pred, target_names=["Bearish", "Bullish"])
        report_dict = classification_report(
            y_test, y_pred, target_names=["Bearish", "Bullish"], output_dict=True
        )

        self.evaluation_metrics = {
            "accuracy": float(accuracy),
            "roc_auc": float(auc),
            "report_str": report,
            "report_dict": report_dict,
        }

        logger.info(
            f"\n{'='*60}\n"
            f"  MODEL EVALUATION — {symbol} — Test Set\n"
            f"{'='*60}\n"
            f"  Accuracy : {accuracy:.4f}\n"
            f"  ROC-AUC  : {auc:.4f}\n"
            f"{'='*60}\n"
            f"{report}"
            f"{'='*60}"
        )

        # Step 7: Persist model dict and scaler
        clean_symbol = symbol.replace("=", "_").replace("/", "_")
        model_path = self.models_dir / f"{clean_symbol}_model.joblib"
        scaler_path = self.models_dir / f"{clean_symbol}_scaler.joblib"

        model_artefact = {
            "model": self.model,
            "feature_names": self.feature_names,
            "evaluation_metrics": self.evaluation_metrics,
        }

        try:
            joblib.dump(model_artefact, model_path)
            logger.info(f"Model artefact saved to {model_path}.")
        except Exception as e:
            logger.error(f"Failed to save model to {model_path}: {e}")

        try:
            joblib.dump(self.scaler, scaler_path)
            logger.info(f"Scaler saved to {scaler_path}.")
        except Exception as e:
            logger.error(f"Failed to save scaler to {scaler_path}: {e}")

        # Step 8: Build, persist, and return predictions DataFrame
        predictions_df = pd.DataFrame(
            {
                "Probability": y_prob,
                "Predicted_Class": y_pred,
                "Actual_Target": y_test.values,
            },
            index=X_test.index,
        )

        predictions_path = self.data_dir / f"{clean_symbol}_predictions.csv"
        try:
            predictions_df.to_csv(predictions_path)
            logger.info(f"Predictions saved to {predictions_path}.")
        except Exception as e:
            logger.error(f"Failed to save predictions CSV to {predictions_path}: {e}")

        return predictions_df

    @classmethod
    def load(
        cls,
        symbol: str,
        models_dir: Optional[Union[str, Path]] = None,
        data_dir: Optional[Union[str, Path]] = None,
        log_dir: Optional[Union[str, Path]] = None,
    ) -> "ModelEngine":
        """
        Reinstantiate a ModelEngine from persisted disk artefacts.

        Allows Module 4 (backtest) and Module 5 (dashboard) to call
        predict_latest() in a fresh session without re-running training.

        :param symbol: Ticker symbol matching the persisted artefact filenames.
        :param models_dir: Optional override for the models directory.
        :param data_dir: Optional override for the data directory.
        :param log_dir: Optional override for the log directory.
        :return: Fully initialised ModelEngine instance with model and scaler loaded.
        :raises FileNotFoundError: If the model or scaler artefact files do not exist.
        """
        base_dir = Path(__file__).resolve().parent.parent
        resolved_models_dir = Path(models_dir) if models_dir else base_dir / "models"
        resolved_data_dir = Path(data_dir) if data_dir else base_dir / "data"
        resolved_log_dir = Path(log_dir) if log_dir else base_dir / "logs"

        clean_symbol = symbol.replace("=", "_").replace("/", "_")
        model_path = resolved_models_dir / f"{clean_symbol}_model.joblib"
        scaler_path = resolved_models_dir / f"{clean_symbol}_scaler.joblib"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model artefact not found at {model_path}. "
                f"Run ModelEngine(...).train(symbol='{symbol}') first."
            )
        if not scaler_path.exists():
            raise FileNotFoundError(
                f"Scaler artefact not found at {scaler_path}. "
                f"Run ModelEngine(...).train(symbol='{symbol}') first."
            )

        # Bypass __init__ since we have no raw DataFrame at load time
        instance = cls.__new__(cls)
        instance.models_dir = resolved_models_dir
        instance.data_dir = resolved_data_dir
        instance.log_dir = resolved_log_dir
        instance.df = pd.DataFrame()  # not needed post-training

        instance._setup_logging()

        artefact = joblib.load(model_path)
        instance.model = artefact["model"]
        instance.feature_names = artefact["feature_names"]
        instance.evaluation_metrics = artefact.get("evaluation_metrics", {})
        instance.scaler = joblib.load(scaler_path)

        logger.info(
            f"ModelEngine loaded from disk for {symbol}. "
            f"Features: {instance.feature_names}."
        )
        return instance

    def predict_latest(self, row: pd.Series) -> float:
        """
        Return the T+1 bullish direction probability for a single feature row.

        Used by Module 4 (backtest) and Module 5 (dashboard) for live signal
        generation. Requires train() or load() to have been called first.

        Refinement 1 (feature ordering): strictly slices row[self.feature_names]
        before scaling, guaranteeing column order matches training regardless of
        upstream DataFrame column ordering.

        :param row: A pd.Series containing at minimum all feature columns in
                    self.feature_names (typically one row of the enriched DataFrame).
        :return: Float in [0.0, 1.0] — probability of bullish T+1 move (class 1).
        :raises RuntimeError: If called before train() or load().
        """
        if self.model is None or self.scaler is None or self.feature_names is None:
            raise RuntimeError(
                "ModelEngine has no trained model. "
                "Call train() or ModelEngine.load() before predict_latest()."
            )

        # Refinement 1: enforce exact column ordering from training
        try:
            feature_values = row[self.feature_names].values.reshape(1, -1)
        except KeyError as e:
            raise KeyError(
                f"predict_latest() received a row missing expected feature(s): {e}. "
                f"Expected features: {self.feature_names}."
            ) from e
        scaled = self.scaler.transform(feature_values)
        probability = float(self.model.predict_proba(scaled)[0, 1])

        logger.debug(f"predict_latest() → T+1 probability: {probability:.4f}.")
        return probability

    def predict_proba_bulk(self, df: pd.DataFrame) -> pd.Series:
        """
        Return T+1 bullish probabilities for every row of *df* in a single
        vectorized call — far faster than looping predict_latest() per row.

        Used by Module 4 (BacktestEngine) to pre-score the entire enriched
        DataFrame before the backtest loop starts.  predict_latest() is
        intentionally left unchanged for Module 5 single-bar live inference.

        The method mirrors _build_ml_features() internally: it derives the six
        stationary features (return_1d, return_5d, return_10d, ema_distance_pct,
        atr_normalised, rsi_14) from the raw OHLCV+indicator columns present in
        the Module 2 enriched DataFrame, then appends the pass-through geometry
        and pattern columns.  This allows it to accept the raw enriched DataFrame
        directly — no pre-computed ML feature matrix is required.

        Steps:
            1. Derive stationary ML features from df (same logic as _build_ml_features).
            2. Slice columns in self.feature_names order (same as training).
            3. Apply self.scaler.transform() in one C-optimized matrix call.
            4. Run model.predict_proba() on the full scaled matrix.
            5. Return a pd.Series aligned to df.index, with NaN for unscoreable rows.

        :param df: Enriched DataFrame from TechnicalEngine.build_features()
                   containing: Open, High, Low, Close, EMA_200, ATR_14,
                   body_to_range_ratio, upper_wick_ratio, lower_wick_ratio,
                   Bullish_Engulfing, Bearish_Engulfing, Hammer, Shooting_Star, Doji.
        :return: pd.Series of float probabilities in [0.0, 1.0] aligned to
                 df.index.  Index positions with missing/NaN features contain NaN.
        :raises RuntimeError: If called before train() or ModelEngine.load().
        """
        if self.model is None or self.scaler is None or self.feature_names is None:
            raise RuntimeError(
                "ModelEngine has no trained model. "
                "Call train() or ModelEngine.load() before predict_proba_bulk()."
            )

        # Initialise output Series with NaN — rows with missing features stay NaN
        prob_series = pd.Series(np.nan, index=df.index, name="Probability", dtype=float)

        # Verify the raw upstream columns required to derive ML features exist
        required_raw = {"Close", "EMA_200", "ATR_14",
                        "body_to_range_ratio", "upper_wick_ratio", "lower_wick_ratio",
                        "Bullish_Engulfing", "Bearish_Engulfing", "Hammer", "Shooting_Star", "Doji"}
        missing_raw = required_raw - set(df.columns)
        if missing_raw:
            logger.warning(
                f"predict_proba_bulk(): DataFrame is missing upstream columns "
                f"{missing_raw}. Returning NaN for all rows."
            )
            return prob_series

        try:
            # ------------------------------------------------------------------
            # Step 1: Derive the same stationary ML features as _build_ml_features
            # ------------------------------------------------------------------
            feat = pd.DataFrame(index=df.index)

            feat["return_1d"] = df["Close"].pct_change(1)
            feat["return_5d"] = df["Close"].pct_change(5)
            feat["return_10d"] = df["Close"].pct_change(10)
            feat["ema_distance_pct"] = (df["Close"] - df["EMA_200"]) / df["EMA_200"]
            feat["atr_normalised"] = df["ATR_14"] / df["Close"]
            feat["rsi_14"] = self._compute_rsi(df["Close"], period=14)

            # Pass-through geometry ratios (already stationary from Module 2)
            for col in ["body_to_range_ratio", "upper_wick_ratio", "lower_wick_ratio"]:
                feat[col] = df[col]

            # Boolean pattern columns — cast to int for XGBoost compatibility
            for col in ["Bullish_Engulfing", "Bearish_Engulfing", "Hammer", "Shooting_Star", "Doji", "Bullish_Inside_Bar", "Bearish_Inside_Bar"]:
                feat[col] = df[col].astype(int)

            # ------------------------------------------------------------------
            # Step 2: Slice columns in the exact training-time order
            # ------------------------------------------------------------------
            X = feat[self.feature_names].copy()

            # ------------------------------------------------------------------
            # Step 3: Identify rows with any NaN (warm-up, terminal rows)
            # ------------------------------------------------------------------
            valid_mask = X.notna().all(axis=1)
            n_invalid = (~valid_mask).sum()
            if n_invalid > 0:
                logger.debug(
                    f"predict_proba_bulk(): {n_invalid} rows contain NaN features "
                    f"and will be skipped (warm-up / terminal rows expected)."
                )

            X_valid = X.loc[valid_mask]
            if X_valid.empty:
                logger.warning("predict_proba_bulk(): No valid rows to score.")
                return prob_series

            # ------------------------------------------------------------------
            # Step 4 & 5: Single vectorized transform + inference call
            # ------------------------------------------------------------------
            X_scaled = self.scaler.transform(X_valid.values)
            probs = self.model.predict_proba(X_scaled)[:, 1]

            prob_series.loc[valid_mask] = probs

            logger.info(
                f"predict_proba_bulk(): Scored {len(X_valid)} / {len(df)} rows. "
                f"Probability range: [{probs.min():.4f}, {probs.max():.4f}]."
            )

        except Exception as e:
            logger.error(f"predict_proba_bulk() failed: {e}")

        return prob_series


# ----------------------------------------------------------------------
# CLI entry point — mirrors Module 1 & 2 interface
# ----------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    from src.ingestion import DataIngestion
    from src.features import TechnicalEngine

    parser = argparse.ArgumentParser(
        description="Module 3: XGBoost Predictive Model CLI"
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

    # Step 1: Ingest via Module 1
    ingestion = DataIngestion()
    raw_df = ingestion.fetch_data(
        symbol=args.symbol,
        start_date=args.start,
        end_date=args.end,
        force_refresh=args.force_refresh,
    )

    # Step 2: Engineer features via Module 2
    tech_engine = TechnicalEngine(df=raw_df)
    features_df = tech_engine.build_features(symbol=args.symbol)

    # Step 3: Train model via Module 3
    model_engine = ModelEngine(df=features_df)
    predictions = model_engine.train(symbol=args.symbol)

    logger.info(
        f"Module 3 complete for {args.symbol}. "
        f"Predictions shape: {predictions.shape}."
    )
    logger.info(f"\n{predictions.tail(10).to_string()}")

    # Demonstrate live inference on the most recent bar of the ML feature matrix
    # (features_df is Module 2 output; feature_matrix is the stationary ML feature space)
    latest_ml_row = model_engine.feature_matrix.iloc[-1]
    prob = model_engine.predict_latest(latest_ml_row)
    logger.info(
        f"Live T+1 probability for {args.symbol} "
        f"(as of {latest_ml_row.name.date()}): {prob:.4f}"
    )
