import argparse
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np
import pandas as pd

from src.backtest import BacktestEngine
from src.features import TechnicalEngine
from src.ingestion import DataIngestion
from src.model import ModelEngine

# Configure logger
logger = logging.getLogger("report_generator")
logger.setLevel(logging.INFO)


class ReportGenerator:
    """
    Module 5: Daily Signal Report Generator.

    Orchestrates Modules 1, 2, and 3 to extract yesterday's completed market signals
    and model T+1 probability output, formatting them into a clean Markdown report file.
    """

    def __init__(
        self,
        data_dir: Optional[Union[str, Path]] = None,
        log_dir: Optional[Union[str, Path]] = None,
        models_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        """
        Initialize ReportGenerator directories and logging handlers.

        :param data_dir: Optional path override for data storage.
        :param log_dir: Optional path override for log storage.
        :param models_dir: Optional path override for model storage.
        """
        base_dir = Path(__file__).resolve().parent.parent
        self.data_dir = Path(data_dir) if data_dir else base_dir / "data"
        self.log_dir = Path(log_dir) if log_dir else base_dir / "logs"
        self.models_dir = Path(models_dir) if models_dir else base_dir / "models"

        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)

        self._setup_logging()

    def _setup_logging(self) -> None:
        """Configure stream and file loggers targeting the logs directory."""
        if not logger.handlers:
            formatter = logging.Formatter(
                "[%(asctime)s] %(levelname)s - %(name)s - %(message)s"
            )

            c_handler = logging.StreamHandler()
            c_handler.setFormatter(formatter)
            logger.addHandler(c_handler)

            log_file = self.log_dir / "report_generator.log"
            f_handler = logging.FileHandler(log_file, encoding="utf-8")
            f_handler.setFormatter(formatter)
            logger.addHandler(f_handler)

    def generate_report(
        self,
        symbol: str = "EURUSD=X",
        force_refresh: bool = False,
        output_file: Optional[Union[str, Path]] = None,
    ) -> Path:
        """
        Generate a comprehensive Markdown daily signal report for a ticker symbol.

        :param symbol: Ticker symbol (e.g. 'EURUSD=X', 'GBPUSD=X').
        :param force_refresh: If True, forces fresh yfinance download.
        :param output_file: Optional path override for the output Markdown file.
        :return: Path object pointing to the created Markdown report.
        """
        logger.info(f"Generating daily report for symbol: {symbol}...")

        # Step 1: Ingest raw OHLCV data via Module 1
        ingestion = DataIngestion(data_dir=self.data_dir, log_dir=self.log_dir)
        raw_df = ingestion.fetch_data(symbol=symbol, force_refresh=force_refresh)

        # Step 2: Build deterministic features via Module 2
        tech_engine = TechnicalEngine(
            df=raw_df, data_dir=self.data_dir, log_dir=self.log_dir
        )
        features_df = tech_engine.build_features(symbol=symbol)

        if features_df.empty:
            raise ValueError(f"Feature DataFrame for {symbol} is empty after calculation.")

        # Step 3: Load or train ModelEngine via Module 3
        try:
            model_engine = ModelEngine.load(
                symbol=symbol,
                models_dir=self.models_dir,
                data_dir=self.data_dir,
                log_dir=self.log_dir,
            )
            # Retain full ML feature matrix
            _ = model_engine.train(symbol=symbol)
        except Exception as e:
            logger.info(f"Could not load pre-trained model for {symbol} ({e}). Training new model...")
            model_engine = ModelEngine(
                df=features_df,
                models_dir=self.models_dir,
                data_dir=self.data_dir,
                log_dir=self.log_dir,
            )
            _ = model_engine.train(symbol=symbol)

        # Step 4: Extract latest completed daily bar data
        latest_bar = features_df.iloc[-1]
        latest_date = features_df.index[-1]
        date_str = (
            latest_date.strftime("%Y-%m-%d")
            if hasattr(latest_date, "strftime")
            else str(latest_date)
        )

        close_price = float(latest_bar["Close"])
        open_price = float(latest_bar["Open"])
        high_price = float(latest_bar["High"])
        low_price = float(latest_bar["Low"])
        ema_200 = float(latest_bar["EMA_200"])
        atr_14 = float(latest_bar["ATR_14"])

        bull_eng = bool(latest_bar["Bullish_Engulfing"])
        bear_eng = bool(latest_bar["Bearish_Engulfing"])
        hammer = bool(latest_bar["Hammer"])
        shooting_star = bool(latest_bar["Shooting_Star"])
        doji = bool(latest_bar["Doji"])

        # Predict T+1 probability using the model
        latest_ml_row = model_engine.feature_matrix.iloc[-1]
        t1_prob = model_engine.predict_latest(latest_ml_row)

        # Evaluate Signal Verdict
        long_signal = (close_price > ema_200) and bull_eng and (t1_prob > 0.60)
        short_signal = (close_price < ema_200) and bear_eng and (t1_prob < 0.40)

        if long_signal:
            verdict = "BUY (LONG)"
            verdict_badge = "🟢 LONG SIGNAL ACTIVE"
            direction = "LONG"
            sl_price = close_price - (atr_14 * 1.0)
            tp_price = close_price + (atr_14 * 1.5)
        elif short_signal:
            verdict = "SELL (SHORT)"
            verdict_badge = "🔴 SHORT SIGNAL ACTIVE"
            direction = "SHORT"
            sl_price = close_price + (atr_14 * 1.0)
            tp_price = close_price - (atr_14 * 1.5)
        else:
            verdict = "NEUTRAL / HOLD"
            verdict_badge = "⚪ NO ACTIVE SIGNAL (HOLD)"
            direction = "NEUTRAL"
            sl_price = np.nan
            tp_price = np.nan

        # Format Markdown Report
        report_md = f"""# 📈 Daily Signal & ML Inference Report: `{symbol}`

**Date of Signal Bar:** `{date_str}`  
**Report Generated At:** `{datetime.now().strftime('%Y-%m-%d %H:%M:%S UTC')}`

---

## 🎯 Executive Summary

- **Signal Verdict:** **{verdict_badge}**
- **$T+1$ Bullish Direction Probability:** `{t1_prob:.4f}` ({t1_prob * 100:.2f}%)
- **Macro Trend Filter (200 EMA):** `{'BULLISH (Price > 200 EMA)' if close_price > ema_200 else 'BEARISH (Price < 200 EMA)'}`
- **Primary Reversal Pattern:** `{'Bullish Engulfing' if bull_eng else ('Bearish Engulfing' if bear_eng else 'None')}`

---

## 📊 Market State & Key Indicators (Bar Close: {date_str})

| Parameter | Value | Reference / Filter Status |
| :--- | :--- | :--- |
| **Open Price** | `{open_price:.5f}` | Intraday bar open |
| **High Price** | `{high_price:.5f}` | Intraday bar high |
| **Low Price** | `{low_price:.5f}` | Intraday bar low |
| **Close Price** | `{close_price:.5f}` | Benchmark price level |
| **200-Day EMA** | `{ema_200:.5f}` | Trend line (`Close {'>' if close_price > ema_200 else '<'} EMA`) |
| **14-Day ATR** | `{atr_14:.5f}` | Volatility (Price units) |

---

## 🕯️ Candlestick Pattern Triggers

| Pattern | Status | Description |
| :--- | :--- | :--- |
| **Bullish Engulfing** | `{'✅ TRUE' if bull_eng else '❌ FALSE'}` | Strong bullish body reversal |
| **Bearish Engulfing** | `{'✅ TRUE' if bear_eng else '❌ FALSE'}` | Strong bearish body reversal |
| **Hammer** | `{'✅ TRUE' if hammer else '❌ FALSE'}` | Long lower wick indecision/reversal |
| **Shooting Star** | `{'✅ TRUE' if shooting_star else '❌ FALSE'}` | Long upper wick indecision/reversal |
| **Doji** | `{'✅ TRUE' if doji else '❌ FALSE'}` | Body size $\\le 10\\%$ of range |

---

## 🤖 Model Inference & Signal Rules

- **Long Execution Criteria:** $Close_t > 200\\text{{ EMA}}$ **AND** Bullish Engulfing **AND** Prob $> 0.60$
- **Short Execution Criteria:** $Close_t < 200\\text{{ EMA}}$ **AND** Bearish Engulfing **AND** Prob $< 0.40$

### Rule Evaluation Breakdown:
1. **Trend Check ($Close > 200\\text{{ EMA}}$):** `{'PASS (Long)' if close_price > ema_200 else 'PASS (Short)'}`
2. **Candlestick Pattern:** `{'PASS (Bullish Engulfing)' if bull_eng else ('PASS (Bearish Engulfing)' if bear_eng else 'FAIL (No Engulfing Pattern)')}`
3. **Probability Threshold:** `{'PASS (' + f'{t1_prob:.4f}' + ' > 0.60)' if t1_prob > 0.60 else ('PASS (' + f'{t1_prob:.4f}' + ' < 0.40)' if t1_prob < 0.40 else 'FAIL (Probability in neutral band [0.40, 0.60])')}`

---
"""

        # Model evaluation metrics section
        eval_metrics = getattr(model_engine, "evaluation_metrics", {}) or {}
        acc_val = eval_metrics.get("accuracy", np.nan)
        auc_val = eval_metrics.get("roc_auc", np.nan)
        rep_dict = eval_metrics.get("report_dict", {})

        model_metrics_md = ""
        if rep_dict:
            b_p = rep_dict.get("Bearish", {}).get("precision", 0.0)
            b_r = rep_dict.get("Bearish", {}).get("recall", 0.0)
            b_f1 = rep_dict.get("Bearish", {}).get("f1-score", 0.0)
            b_sup = rep_dict.get("Bearish", {}).get("support", 0)

            u_p = rep_dict.get("Bullish", {}).get("precision", 0.0)
            u_r = rep_dict.get("Bullish", {}).get("recall", 0.0)
            u_f1 = rep_dict.get("Bullish", {}).get("f1-score", 0.0)
            u_sup = rep_dict.get("Bullish", {}).get("support", 0)

            m_p = rep_dict.get("macro avg", {}).get("precision", 0.0)
            m_r = rep_dict.get("macro avg", {}).get("recall", 0.0)
            m_f1 = rep_dict.get("macro avg", {}).get("f1-score", 0.0)
            m_sup = rep_dict.get("macro avg", {}).get("support", 0)

            w_p = rep_dict.get("weighted avg", {}).get("precision", 0.0)
            w_r = rep_dict.get("weighted avg", {}).get("recall", 0.0)
            w_f1 = rep_dict.get("weighted avg", {}).get("f1-score", 0.0)
            w_sup = rep_dict.get("weighted avg", {}).get("support", 0)

            model_metrics_md = f"""## 📊 XGBoost Model Performance & Test Metrics

- **Test Set Accuracy:** `{acc_val:.4f}` ({acc_val * 100:.2f}%)
- **Test Set ROC-AUC:** `{auc_val:.4f}`

| Class / Metric | Precision | Recall | F1-Score | Support |
| :--- | :--- | :--- | :--- | :--- |
| **Bearish (0)** | `{b_p:.4f}` | `{b_r:.4f}` | `{b_f1:.4f}` | `{b_sup}` |
| **Bullish (1)** | `{u_p:.4f}` | `{u_r:.4f}` | `{u_f1:.4f}` | `{u_sup}` |
| **Macro Average** | `{m_p:.4f}` | `{m_r:.4f}` | `{m_f1:.4f}` | `{m_sup}` |
| **Weighted Average** | `{w_p:.4f}` | `{w_r:.4f}` | `{w_f1:.4f}` | `{w_sup}` |

---
"""

        if verdict != "NEUTRAL / HOLD":
            report_md += f"""## 🛡️ Active Trade Parameters

| Field | Value | Notes |
| :--- | :--- | :--- |
| **Direction** | **{direction}** | Active trade direction |
| **Target Entry Price** | `{close_price:.5f}` | Estimated entry at next Open ($Open_{{t+1}}$) |
| **Stop Loss (SL)** | `{sl_price:.5f}` | Entry $\\mp (1.0 \\times ATR)$ |
| **Take Profit (TP)** | `{tp_price:.5f}` | Entry $\\pm (1.5 \\times ATR)$ |
| **Risk Allowance** | `1.0%` | Of rolling balance |

---
"""
        else:
            report_md += """## ⏸️ Trade Recommendation

> **No trade recommended for the next bar.**  
> Market conditions do not satisfy all three required execution triggers simultaneously.

---
"""

        report_md += model_metrics_md
        report_md += f"*Report automatically compiled by Algorithmic Trading Pipeline (Module 5)*\n"

        # Determine target file path
        clean_symbol = symbol.replace("=", "_").replace("/", "_")
        target_path = (
            Path(output_file)
            if output_file
            else self.data_dir / f"{clean_symbol}_daily_report.md"
        )

        try:
            with open(target_path, "w", encoding="utf-8") as fh:
                fh.write(report_md)
            logger.info(f"Daily signal report successfully written to: {target_path}")
        except Exception as e:
            logger.error(f"Failed to write daily report to {target_path}: {e}")
            raise

        return target_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Module 5: Daily Report Generator CLI"
    )
    parser.add_argument(
        "--symbol",
        type=str,
        default="EURUSD=X",
        help="Ticker symbol (e.g. 'EURUSD=X', 'GBPUSD=X')",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Force re-download from yfinance",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Custom output markdown file path",
    )

    args = parser.parse_args()

    generator = ReportGenerator()
    out_path = generator.generate_report(
        symbol=args.symbol,
        force_refresh=args.force_refresh,
        output_file=args.output,
    )
    print(f"Daily report generated at: {out_path}")
