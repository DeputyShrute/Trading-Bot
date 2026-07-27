# 📈 Daily Signal & ML Inference Report: `GBPUSD=X`

**Date of Signal Bar:** `2026-07-23`  
**Report Generated At:** `2026-07-26 18:29:16 UTC`

---

## 🎯 Executive Summary

- **Signal Verdict:** **⚪ NO ACTIVE SIGNAL (HOLD)**
- **$T+1$ Bullish Direction Probability:** `0.4598` (45.98%)
- **Macro Trend Filter (200 EMA):** `BEARISH (Price < 200 EMA)`
- **Primary Reversal Pattern:** `Bearish Engulfing`

---

## 📊 Market State & Key Indicators (Bar Close: 2026-07-23)

| Parameter | Value | Reference / Filter Status |
| :--- | :--- | :--- |
| **Open Price** | `1.33760` | Intraday bar open |
| **High Price** | `1.33941` | Intraday bar high |
| **Low Price** | `1.33005` | Intraday bar low |
| **Close Price** | `1.33752` | Benchmark price level |
| **200-Day EMA** | `1.33870` | Trend line (`Close < EMA`) |
| **14-Day ATR** | `0.00879` | Volatility (Price units) |

---

## 🕯️ Candlestick Pattern Triggers

| Pattern | Status | Description |
| :--- | :--- | :--- |
| **Bullish Engulfing** | `❌ FALSE` | Strong bullish body reversal |
| **Bearish Engulfing** | `✅ TRUE` | Strong bearish body reversal |
| **Hammer** | `❌ FALSE` | Long lower wick indecision/reversal |
| **Shooting Star** | `❌ FALSE` | Long upper wick indecision/reversal |
| **Doji** | `✅ TRUE` | Body size $\le 10\%$ of range |

---

## 🤖 Model Inference & Signal Rules

- **Long Execution Criteria:** $Close_t > 200\text{ EMA}$ **AND** Bullish Engulfing **AND** Prob $> 0.60$
- **Short Execution Criteria:** $Close_t < 200\text{ EMA}$ **AND** Bearish Engulfing **AND** Prob $< 0.40$

### Rule Evaluation Breakdown:
1. **Trend Check ($Close > 200\text{ EMA}$):** `PASS (Short)`
2. **Candlestick Pattern:** `PASS (Bearish Engulfing)`
3. **Probability Threshold:** `FAIL (Probability in neutral band [0.40, 0.60])`

---
## ⏸️ Trade Recommendation

> **No trade recommended for the next bar.**  
> Market conditions do not satisfy all three required execution triggers simultaneously.

---
*Report automatically compiled by Algorithmic Trading Pipeline (Module 5)*
