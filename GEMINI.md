# GEMINI.md

## Project Context
V2 Algorithmic Trading Pipeline for Forex (EURUSD / GBPUSD). 
Operating strictly on the Daily (1D) timeframe.
Targeting local execution in VS Code on Windows/Linux environments.

## Allowed Tech Stack & Dependencies
- Python 3.10+
- Core Libraries: `yfinance`, `pandas`, `numpy`, `xgboost`, `scikit-learn`, `streamlit`, `plotly`
- Do not import external computer vision frameworks (e.g., OpenCV, Darknet, PyTorch) or heavy backtesting frameworks.

## Agent Behavioral Rules (Strict)
1. **Scope Boundaries:** Modify ONLY the file or module explicitly requested. Do not refactor existing working scripts unless asked.
2. **No Phantom Libraries:** Use standard library modules or the specified stack above. Do not invent wrapper packages or unlisted dependencies.
3. **No Interactive Input:** Scripts must execute fully headlessly from CLI arguments or environment variables. Never use `input()`.
4. **Imports:** Always use absolute imports relative to the `src/` root directory.

## Code Quality & Engineering Standards
- **Cross-Platform Paths:** Use `pathlib.Path` for all file pathing. Never hardcode string paths or OS-specific slashes (`\` vs `/`).
- **Logging over Print:** Use Python's built-in `logging` module for outputs, warnings, and errors. Avoid raw `print()` statements in module scripts.
- **Type Annotations & Clean Code:** Enforce PEP-8, use explicit type hints for all function signatures, and include short docstrings.
- **Error Handling:** Use explicit `try/except` blocks around network I/O (`yfinance` calls) and file writes.

## Strict Financial & Data Integrity Rules
- **ZERO LOOKAHEAD BIAS:** Features calculated for bar N must not leak bar N+1 information. Execution signals trigger at `Open` of bar N+1.
- **DATA ISOLATION:** Strict chronological split for training/testing. Scalers must strictly call `.fit()` on `X_train` data ONLY.
- **STATIONARITY:** Do not feed absolute raw prices (`Open`, `Close`, etc.) to machine learning features. Use rolling percentage returns, normalized distances, and oscillators.
- **REALISTIC FRICTION:** Hardcode spread/slippage deductions (1.5 pips EUR, 2.0 pips GBP) on all backtest trade results.

## Defined Directory Structure
Agents must respect and strictly follow this directory layout:

trading_pipeline/
├── src/
│   ├── __init__.py
│   ├── ingestion.py       # Data fetching & currency conversion
│   ├── features.py        # Technical indicator & pattern engine
│   ├── model.py           # XGBoost training & probability inference
│   └── backtest.py        # Dynamic position sizing & PnL engine
├── dashboard/
│   └── app.py             # Streamlit visualization dashboard
├── data/                  # Local cached CSV storage
├── logs/                  # Execution logging
├── tests/                 # Unit and verification tests
├── GEMINI.md
└── requirements.txt