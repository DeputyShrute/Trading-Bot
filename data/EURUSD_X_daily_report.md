# 📈 Daily Signal & ML Inference Report: `EURUSD=X`

**Date of Signal Bar:** `2026-07-23`  
**Report Generated At:** `2026-07-27 09:12:44 UTC`

---

## 🎯 Executive Summary

- **Signal Verdict:** **⚪ NO ACTIVE SIGNAL (HOLD)**
- **$T+1$ Bullish Direction Probability:** `0.7988` (79.88%)
- **Macro Trend Filter (200 EMA):** `BEARISH (Price < 200 EMA)`
- **Primary Reversal Pattern:** `None`

---

## 📊 Market State & Key Indicators (Bar Close: 2026-07-23)

| Parameter | Value | Reference / Filter Status |
| :--- | :--- | :--- |
| **Open Price** | `1.14127` | Intraday bar open |
| **High Price** | `1.14377` | Intraday bar high |
| **Low Price** | `1.13651` | Intraday bar low |
| **Close Price** | `1.14117` | Benchmark price level |
| **200-Day EMA** | `1.15687` | Trend line (`Close < EMA`) |
| **14-Day ATR** | `0.00556` | Volatility (Price units) |

---

## 🕯️ Candlestick Pattern Triggers

| Pattern | Status | Description |
| :--- | :--- | :--- |
| **Bullish Engulfing** | `❌ FALSE` | Strong bullish body reversal |
| **Bearish Engulfing** | `❌ FALSE` | Strong bearish body reversal |
| **Hammer** | `❌ FALSE` | Long lower wick indecision/reversal |
| **Shooting Star** | `❌ FALSE` | Long upper wick indecision/reversal |
| **Doji** | `✅ TRUE` | Body size $\le 10\%$ of range |

---

## 🤖 Model Inference & Signal Rules

- **Long Execution Criteria:** $Close_t > 200\text{ EMA}$ **AND** Bullish Engulfing **AND** Prob $> 0.60$
- **Short Execution Criteria:** $Close_t < 200\text{ EMA}$ **AND** Bearish Engulfing **AND** Prob $< 0.40$

### Rule Evaluation Breakdown:
1. **Trend Check ($Close > 200\text{ EMA}$):** `PASS (Short)`
2. **Candlestick Pattern:** `FAIL (No Engulfing Pattern)`
3. **Probability Threshold:** `PASS (0.7988 > 0.60)`

---
## ⏸️ Trade Recommendation

> **No trade recommended for the next bar.**  
> Market conditions do not satisfy all three required execution triggers simultaneously.

---
## 📊 XGBoost Model Performance & Test Metrics

- **Test Set Accuracy:** `0.6744` (67.44%)
- **Test Set ROC-AUC:** `0.7185`

| Class / Metric | Precision | Recall | F1-Score | Support |
| :--- | :--- | :--- | :--- | :--- |
| **Bearish (0)** | `0.6910` | `0.9306` | `0.7931` | `173.0` |
| **Bullish (1)** | `0.5200` | `0.1529` | `0.2364` | `85.0` |
| **Macro Average** | `0.6055` | `0.5418` | `0.5147` | `258.0` |
| **Weighted Average** | `0.6347` | `0.6744` | `0.6097` | `258.0` |

---
*Report automatically compiled by Algorithmic Trading Pipeline (Module 5)*
