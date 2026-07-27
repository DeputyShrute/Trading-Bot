# V2 Algorithmic Trading Pipeline for Forex (EURUSD / GBPUSD)

A production-grade, headless quantitative trading pipeline and visualization suite engineered for daily (1D) Forex markets. 

Built with **Python 3.10+**, **XGBoost**, **Pandas**, **NumPy**, **Scikit-Learn**, **Plotly**, and **Streamlit**.

---

## 📌 Project Overview

This repository implements a modular, 5-stage algorithmic trading pipeline operating strictly on the **Daily (1D)** timeframe. The system combines macro trend filtering, volatility-based dynamic risk management, vectorized candlestick pattern detection, machine learning directional probability inference, and interactive reporting.

### Key Highlights
- **Zero Lookahead Bias:** Features evaluated at bar $t$ use only data available at bar $t$ close. Execution signals trigger strictly at $Open_{t+1}$.
- **Strict Data Isolation:** Chronological 70/10/20 train/val/test splits. Feature scalers fit strictly on `X_train` to prevent data leakage.
- **Stationary Feature Matrix:** No raw absolute price inputs fed to ML models. Uses normalized percentage returns, EMA distances, volatility ratios, and candle geometry metrics.
- **Realistic Friction Penalty:** Hardcoded spread and slippage deductions (1.5 pips for EUR pairs, 2.0 pips for GBP pairs) applied to all trade PnL calculations.
- **Interactive Visualization & Reporting:** Full Streamlit dashboard featuring Plotly interactive equity curves, strategy price overlays, dedicated ML model performance tabs, and automated daily Markdown signal reports.

---

## 🏗️ Architecture & Modular Pipeline Structure

```
trading_pipeline/
├── src/
│   ├── __init__.py
│   ├── ingestion.py          # Module 1: Data fetching, cleaning & currency lookup
│   ├── features.py           # Module 2: Technical indicators, geometry & pattern triggers
│   ├── model.py              # Module 3: XGBoost ML engine & probability inference
│   ├── backtest.py           # Module 4: Risk sizing, vectorized backtest & PnL engine
│   └── report_generator.py   # Module 5: Automated daily Markdown report compiler
├── dashboard/
│   └── app.py                # Module 5: Streamlit visualization dashboard
├── data/                     # Local cached CSV storage & daily reports
├── logs/                     # Execution logs
├── models/                   # Persisted XGBoost model artifacts & scalers
├── tests/                    # Unit and integration test suite
├── GEMINI.md                 # Project architecture & behavioral directives
├── architecture.md           # Technical specification & module prompt specifications
└── requirements.txt          # Python dependencies
```

---

## 🧩 Module Breakdown

### 1. Data Ingestion & Preprocessing (`src/ingestion.py`)
- Downloads daily OHLCV forex data via `yfinance` with local CSV caching.
- Enforces timezone-naive UTC DatetimeIndex standardization and drops missing price bars.
- Provides live exchange rate conversion routines (`fetch_exchange_rate`) for multi-currency dynamic position sizing.

### 2. Deterministic Technical Engine (`src/features.py`)
- Vectorized implementation using pure Pandas/NumPy — no heavy external TA dependencies.
- **Macro Trend Filter:** 200-period Exponential Moving Average (EMA).
- **Volatility Filter:** 14-period Average True Range (ATR) via Wilder's exponential smoothing.
- **Candlestick Reversal Logic:** Pragmatic Forex-adapted definitions for Bullish Engulfing, Bearish Engulfing, Hammer, Shooting Star, and Doji.
- **Candle Geometry Ratios:** Normalized `body_to_range_ratio`, `upper_wick_ratio`, and `lower_wick_ratio`.
- **Target Variable (Stationary):** Binarized $T+1$ intraday move direction: $\text{Target}_t = (Close_{t+1} - Open_{t+1}) > 0$. Final bar dropped to prevent lookahead leakage.

### 3. XGBoost Predictive Model (`src/model.py`)
- Features engineered internally: 1D/5D/10D percentage returns, 200 EMA distance %, ATR ratio, Wilder's 14-period RSI, geometry ratios, and pattern booleans.
- **Chronological Split:** Strict 70% Train / 10% Validation / 20% Test split (no random shuffling).
- **Leakage Guard:** `StandardScaler` fitted on training set ONLY.
- **Class Calibration:** Automatically computes `scale_pos_weight` based on training class distribution.
- **Early Stopping:** Evaluates validation set `logloss` over 30 rounds to prevent overfitting.
- **Inference Methods:** Supports single-bar inference (`predict_latest`) and fast vectorized bulk scoring (`predict_proba_bulk`).
- **Artifact Persistence:** Saves trained models, feature ordering, scaler states, and classification metrics using `joblib`.

### 4. Risk Management & Backtest Engine (`src/backtest.py`)
- Vectorized execution loop over daily bars.
- **Execution Rules:**
  - **Long:** $Close_t > 200\text{ EMA}$ **AND** `Bullish_Engulfing` **AND** XGBoost Probability $> 0.60$
  - **Short:** $Close_t < 200\text{ EMA}$ **AND** `Bearish_Engulfing` **AND** XGBoost Probability $< 0.40$ (Bearish $P > 0.60$)
- **Trade Mechanics:** Entry at $Open_{t+1}$. Stop Loss at $\text{Entry} \mp (\text{ATR}_{14} \times 1.0)$, Take Profit at $\text{Entry} \pm (\text{ATR}_{14} \times 1.5)$.
- **Dynamic Position Sizing:** Risks exactly 1% of rolling account balance per trade based on ATR stop distance.
- **Resolution Rules:** Conservative SL-first rule if both SL and TP fall within daily High/Low range. Time-based exit at Close after `max_holding_bars` (default 5 bars).
- **Friction Penalty:** Deducts spread/slippage friction (1.5 pips for EUR, 2.0 pips for GBP) from net USD PnL.

### 5. Presentation Layer (`dashboard/app.py` & `src/report_generator.py`)
- **Streamlit Dashboard (`dashboard/app.py`):**
  - **KPI Header:** Total Return (%), Win Rate (%), Max Drawdown (%), Total Trades, Profit Factor, Final Balance ($USD).
  - **Performance Analytics Tab:** Interactive Plotly account equity growth curve vs. initial capital baseline, per-trade net PnL bar chart.
  - **Price & Strategy Overlay Tab:** Candlestick chart with 200 EMA overlay and interactive Long/Short entry markers.
  - **Trade Log Tab:** Searchable, sortable table of all executed trades.
  - **Model Evaluation Metrics Tab:** Displays test set Accuracy, ROC-AUC, full Classification Report table (Precision, Recall, F1-Score, Support), and XGBoost Feature Importance plot.
  - **Daily Signal Report Tab:** Direct rendering of the latest daily markdown report.
- **Daily Signal Report Generator (`src/report_generator.py`):**
  - Compiles yesterday's market state, technical triggers, ML probability, active trade setups, and model metrics into `data/<symbol>_daily_report.md`.

---

## ⚙️ Installation & Setup

### 1. Prerequisites
- Python 3.10+ (Python 3.8+ supported)
- Git

### 2. Clone Repository & Install Dependencies
```bash
git clone https://github.com/YOUR_USERNAME/Trading-Bot.git
cd Trading-Bot
pip install -r requirements.txt
```

---

## 🚀 Usage Guide

### Running Individual Pipeline Modules via CLI

You can execute each module headlessly from the command line:

```bash
# Module 1: Data Ingestion
python -m src.ingestion --symbol EURUSD=X

# Module 2: Technical Feature Engine
python -m src.features --symbol EURUSD=X

# Module 3: XGBoost Machine Learning Model
python -m src.model --symbol EURUSD=X

# Module 4: Risk Management & Backtest Engine
python -m src.backtest --symbol EURUSD=X --balance 10000 --risk 0.01

# Module 5: Daily Signal Report Generator
python -m src.report_generator --symbol EURUSD=X
```

### Launching the Streamlit Interactive Dashboard

To start the visualization dashboard locally:

```bash
streamlit run dashboard/app.py
```

Open `http://localhost:8501` in your browser to interactively adjust strategy parameters, explore equity curves, and inspect model metrics.

---

## 🧪 Testing

Run the full pytest suite to verify system integrity across all pipeline modules and validate zero lookahead bias rules:

```bash
pytest tests/ -v
```

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.
