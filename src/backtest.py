import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

# Configure logger
logger = logging.getLogger("backtest")
logger.setLevel(logging.INFO)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_PIP_SIZE: float = 0.0001          # Standard pip for 4-decimal pairs (EUR, GBP)
_LONG_PROB_THRESHOLD: float = 0.55  # Minimum XGBoost probability for Long signal
_SHORT_PROB_THRESHOLD: float = 0.45  # Maximum XGBoost probability for Short signal (P(bear) > 0.55)
_SL_ATR_MULTIPLE: float = 1.0       # Stop Loss = Entry ± (ATR × 1.0)
_TP_ATR_MULTIPLE: float = 1.5       # Take Profit = Entry ± (ATR × 1.5)


# ---------------------------------------------------------------------------
# BacktestEngine
# ---------------------------------------------------------------------------


class BacktestEngine:
    """
    Module 4: Risk Management & Backtesting Engine.

    Consumes the enriched OHLCV+features DataFrame from TechnicalEngine
    (Module 2) and a trained / loaded ModelEngine (Module 3).

    Execution Logic
    ---------------
    Signal evaluated at Close of bar t (no lookahead):
        Long  → Close_t > EMA_200  AND  Bullish_Engulfing  AND  Prob > 0.60
        Short → Close_t < EMA_200  AND  Bearish_Engulfing  AND  Prob < 0.40

    Trade mechanics (bar t+1 data only):
        Entry      = Open_{t+1}
        Stop Loss  = Entry ∓ (ATR_14_t × 1.0)
        Take Profit= Entry ± (ATR_14_t × 1.5)

    Trade resolution (SL-first, conservative):
        TP hit     → if TP falls within [Low_{t+1}, High_{t+1}] and SL does not
        SL hit     → if SL within range, OR both SL & TP within range (SL-first rule)
        TIME_EXIT  → neither SL nor TP within range → close at Close_{t+1}

    Capital & Risk
    --------------
        Starting balance : $10,000 USD (configurable)
        Risk per trade   : 1% of rolling balance (configurable)
        Position size    : risk_amount / (sl_distance × pip_value_per_pip_per_unit)
        Pip friction     : 1.5 pips for EUR pairs, 2.0 pips for GBP pairs (deducted from net PnL)

    Engineering Guardrails
    ----------------------
        - Loop runs from t=0 to t=N-2; t+1 access guarded by boundary check
        - Probabilities pre-scored in one bulk matrix call (no per-row overhead)
        - No overlapping trades: loop advances to t+2 after each trade
        - Balance never goes below 0 (trade skipped if insufficient margin)
    """

    def __init__(
        self,
        df: pd.DataFrame,
        model_engine,  # ModelEngine — avoid circular import; duck-typed
        symbol: str = "EURUSD=X",
        starting_balance: float = 10_000.0,
        risk_per_trade: float = 0.02,
        max_holding_bars: int = 5,
        usd_rate: float = 1.0,
        data_dir: Optional[Union[str, Path]] = None,
        log_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        """
        Initialise BacktestEngine.

        :param df: Enriched DataFrame from TechnicalEngine.build_features().
                   Must contain: Open, High, Low, Close, EMA_200, ATR_14,
                   Bullish_Engulfing, Bearish_Engulfing.
        :param model_engine: Trained ModelEngine instance exposing
                             predict_proba_bulk(df) and predict_latest(row).
        :param symbol: Ticker symbol (e.g. 'EURUSD=X', 'GBPUSD=X').
        :param starting_balance: Initial account balance in USD.
        :param risk_per_trade: Fraction of balance risked per trade (default 0.01 = 1%).
        :param max_holding_bars: Maximum number of bars to hold open position before TIME_EXIT.
        :param usd_rate: USD conversion rate from DataIngestion.fetch_exchange_rate().
                         For EURUSD / GBPUSD the quote is already USD → default 1.0.
        :param data_dir: Optional override for the data output directory.
        :param log_dir: Optional override for the log directory.
        """
        base_dir = Path(__file__).resolve().parent.parent
        self.data_dir = Path(data_dir) if data_dir else base_dir / "data"
        self.log_dir = Path(log_dir) if log_dir else base_dir / "logs"

        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self._setup_logging()

        # Validate required upstream columns
        required_cols = {
            "Open", "High", "Low", "Close",
            "EMA_200", "ATR_14",
            "Bullish_Engulfing", "Bearish_Engulfing",
            "Hammer", "Shooting_Star",
            "Bullish_Inside_Bar", "Bearish_Inside_Bar",
        }
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(
                f"BacktestEngine requires columns {required_cols}. Missing: {missing}"
            )

        self.df = df.copy().reset_index(drop=False)  # preserve Date as column for trade log
        self.model_engine = model_engine
        self.symbol = symbol
        self.starting_balance = starting_balance
        self.risk_per_trade = risk_per_trade
        self.max_holding_bars = max_holding_bars
        self.usd_rate = usd_rate

        self._friction_price: float = self._get_pip_friction()

        logger.info(
            f"BacktestEngine initialised. Symbol: {symbol} | "
            f"Balance: ${starting_balance:,.2f} | Risk: {risk_per_trade*100:.1f}% | "
            f"Max Holding: {max_holding_bars} bars | "
            f"Friction: {self._friction_price / _PIP_SIZE:.1f} pips "
            f"({self._friction_price:.5f} price units) | "
            f"USD rate: {usd_rate:.5f}."
        )

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _setup_logging(self) -> None:
        """Configure console and file handlers targeting logs/backtest.log."""
        if not logger.handlers:
            formatter = logging.Formatter(
                "[%(asctime)s] %(levelname)s - %(name)s - %(message)s"
            )
            c_handler = logging.StreamHandler()
            c_handler.setFormatter(formatter)
            logger.addHandler(c_handler)

            log_file = self.log_dir / "backtest.log"
            f_handler = logging.FileHandler(log_file, encoding="utf-8")
            f_handler.setFormatter(formatter)
            logger.addHandler(f_handler)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_pip_friction(self) -> float:
        """
        Return the spread/slippage friction in price units for this symbol.

        Friction deducted from net PnL per trade (both sides):
            EUR pairs → 1.5 pips = 0.00015 price units
            GBP pairs → 2.0 pips = 0.00020 price units
            Default   → 1.5 pips (safe fallback)

        :return: Friction as a price-unit float.
        """
        sym_upper = self.symbol.upper()
        if sym_upper.startswith("GBP"):
            return 2.0 * _PIP_SIZE   # 0.00020
        return 1.5 * _PIP_SIZE       # 0.00015  (EUR and default)

    def _score_probabilities(self) -> pd.Series:
        """
        Pre-score all bars in self.df using a single bulk matrix call.

        Delegates to ModelEngine.predict_proba_bulk() which applies
        scaler.transform() to the entire feature matrix at once (<10ms for
        2,500+ rows).  Rows that cannot be scored (warm-up, missing features)
        receive NaN and are skipped by the signal filter in run().

        :return: pd.Series of float probabilities aligned to self.df.index.
        """
        logger.info("Pre-scoring all bars via predict_proba_bulk()...")
        prob_series = self.model_engine.predict_proba_bulk(self.df)
        scored = prob_series.notna().sum()
        logger.info(f"Bulk scoring complete: {scored} / {len(self.df)} bars scored.")
        return prob_series

    def _compute_position_size(
        self,
        balance: float,
        atr: float,
        entry_price: float,
    ) -> float:
        """
        Compute the position size (in currency units) for a trade.

        Formula:
            risk_amount     = balance × risk_per_trade
            sl_distance     = ATR_14_t × SL_ATR_MULTIPLE  (in price units)
            pip_value_usd   = pip_size / entry_price × usd_rate × entry_price
                            = pip_size × usd_rate         (simplifies for quote-USD pairs)
            position_size   = risk_amount / (sl_distance / pip_size × pip_value_usd)
                            = risk_amount / (sl_distance × usd_rate)

        For EURUSD/GBPUSD (quote = USD), pip_value per unit = pip_size × usd_rate.
        Since usd_rate defaults to 1.0 for USD-quoted pairs, the formula reduces to:
            position_size = (balance × risk_per_trade) / (ATR × SL_multiple)

        :param balance: Current rolling account balance in USD.
        :param atr: ATR_14 value at signal bar t (in price units).
        :param entry_price: Entry price (Open_{t+1}).
        :return: Position size in currency units (float). Returns 0.0 if
                 sl_distance <= 0 to guard against degenerate ATR values.
        """
        risk_amount = balance * self.risk_per_trade
        sl_distance = atr * _SL_ATR_MULTIPLE  # price units

        if sl_distance <= 0.0 or entry_price <= 0.0:
            logger.warning(
                f"Degenerate ATR ({atr:.6f}) or entry ({entry_price:.6f}). "
                f"Skipping position sizing — returning 0."
            )
            return 0.0

        # pip_value per unit in USD = pip_size × usd_rate  (for quote-USD pairs)
        pip_value_per_unit = _PIP_SIZE * self.usd_rate
        sl_distance_pips = sl_distance / _PIP_SIZE
        position_size = risk_amount / (sl_distance_pips * pip_value_per_unit)

        return position_size

    def _resolve_trade(
        self,
        direction: str,
        entry: float,
        sl: float,
        tp: float,
        bar_high: float,
        bar_low: float,
        bar_close: float,
        is_final_bar: bool = False,
    ) -> Tuple[str, float]:
        """
        Determine the trade outcome and raw PnL (in price units per unit) for a single bar.

        Resolution logic (SL-first conservative rule):
            1. Check if SL is within [bar_low, bar_high]
            2. Check if TP is within [bar_low, bar_high]
            3. Both within range → SL hit (conservative assumption)
            4. Only SL within range → SL hit
            5. Only TP within range → TP hit
            6. Neither within range and is_final_bar=True → TIME_EXIT at bar_close
            7. Neither within range and is_final_bar=False → NONE (continue holding)

        :param direction: "LONG" or "SHORT".
        :param entry: Entry price (Open_{t+1}).
        :param sl: Stop-loss price level.
        :param tp: Take-profit price level.
        :param bar_high: High of bar k.
        :param bar_low: Low of bar k.
        :param bar_close: Close of bar k (fallback exit for TIME_EXIT).
        :param is_final_bar: True if this is bar t+max_holding_bars (or final available bar in dataset).
        :return: Tuple of (outcome: str, pnl_price_units: float).
                 outcome ∈ {"TP", "SL", "TIME_EXIT", "NONE"}.
                 pnl_price_units is positive for profit, negative for loss,
                 before friction is applied.
        """
        if direction == "LONG":
            sl_hit = bar_low <= sl
            tp_hit = bar_high >= tp
        else:  # SHORT
            sl_hit = bar_high >= sl
            tp_hit = bar_low <= tp

        if sl_hit:
            # Conservative rule: SL takes priority even if TP also in range
            pnl = sl - entry if direction == "LONG" else entry - sl
            return "SL", pnl

        if tp_hit:
            pnl = tp - entry if direction == "LONG" else entry - tp
            return "TP", pnl

        if is_final_bar:
            # Neither SL nor TP reached by max_holding_bars — TIME_EXIT at close
            pnl = bar_close - entry if direction == "LONG" else entry - bar_close
            return "TIME_EXIT", pnl

        return "NONE", 0.0

    def _pnl_to_usd(self, pnl_price_units: float, position_size: float) -> float:
        """
        Convert raw PnL from price units to USD.

        For USD-quoted pairs (EURUSD, GBPUSD):
            PnL_USD = pnl_price_units × position_size × usd_rate

        :param pnl_price_units: Raw PnL in price units (e.g. 0.0025 for 25 pips).
        :param position_size: Position size in currency units.
        :return: PnL in USD (float).
        """
        return pnl_price_units * position_size * self.usd_rate

    def _friction_usd(self, position_size: float) -> float:
        """
        Compute the friction (spread + slippage) cost in USD for a trade.

        Friction = friction_price_units × position_size × usd_rate.

        :param position_size: Position size in currency units.
        :return: Friction cost in USD (always positive).
        """
        return self._friction_price * position_size * self.usd_rate

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> pd.DataFrame:
        """
        Execute the full backtest over the enriched DataFrame.

        Algorithm
        ---------
        1. Pre-score all bars via predict_proba_bulk() (single matrix call).
        2. Iterate t from 0 to N-2 inclusive (boundary guard prevents t+1 IndexError).
        3. At each bar t:
            a. Evaluate Long / Short signal conditions on bar t's data.
            b. If a signal fires and t+1 exists:
                - Compute Entry / SL / TP from bar t+1 Open and ATR_t.
                - Compute dynamic position size (1% risk on rolling balance).
                - Resolve trade using bar t+1 High / Low / Close.
                - Calculate gross PnL, deduct friction, update balance.
                - Record trade in the log.
                - Advance loop to t+2 (no overlapping trades).
            c. If no signal, advance to t+1.
        4. Return full trade log as a DataFrame.

        :return: DataFrame of all trades with columns:
                 [Entry_Date, Exit_Date, Direction, Entry_Price, SL, TP,
                  Exit_Price, Outcome, Position_Size, Raw_PnL_USD,
                  Friction_USD, Net_PnL_USD, Balance_After]
        """
        logger.info(
            f"Starting backtest for {self.symbol}. "
            f"Bars available: {len(self.df)} | Loop range: t=0..{len(self.df)-2}."
        )

        prob_series: pd.Series = self._score_probabilities()

        trades: List[Dict] = []
        balance: float = self.starting_balance
        n: int = len(self.df)

        t: int = 0
        while t <= n - 2:  # Refinement: explicit N-2 boundary — t+1 always valid
            row_t = self.df.iloc[t]

            close_t: float = float(row_t["Close"])
            ema_t: float = float(row_t["EMA_200"])
            atr_t: float = float(row_t["ATR_14"])
            bull_eng: bool = bool(row_t["Bullish_Engulfing"])
            bear_eng: bool = bool(row_t["Bearish_Engulfing"])
            hammer: bool = bool(row_t["Hammer"])
            shooting_star: bool = bool(row_t["Shooting_Star"])
            bull_inside: bool = bool(row_t["Bullish_Inside_Bar"])
            bear_inside: bool = bool(row_t["Bearish_Inside_Bar"])
            prob_t: float = float(prob_series.iloc[t])

            # Skip bars with NaN probability (warm-up rows)
            if np.isnan(prob_t):
                t += 1
                continue

            # ----------------------------------------------------------------
            # Signal evaluation (all three conditions must be true)
            # ----------------------------------------------------------------
            long_signal: bool = (
                close_t > ema_t
                and (bull_eng or hammer or bull_inside)
                and prob_t > _LONG_PROB_THRESHOLD
            )
            short_signal: bool = (
                close_t < ema_t
                and (bear_eng or shooting_star or bear_inside)
                and prob_t < _SHORT_PROB_THRESHOLD
            )

            if not long_signal and not short_signal:
                t += 1
                continue

            # ----------------------------------------------------------------
            # Boundary guard — t+1 must exist (should always pass given N-2 cap)
            # ----------------------------------------------------------------
            if t + 1 >= n:
                logger.warning(f"Boundary guard triggered at t={t}. Breaking loop.")
                break

            direction: str = "LONG" if long_signal else "SHORT"
            row_t1 = self.df.iloc[t + 1]

            entry: float = float(row_t1["Open"])

            # Derive date labels safely from the preserved Date column or index
            date_col = "Date" if "Date" in self.df.columns else self.df.index.name
            entry_date = row_t1[date_col] if date_col in self.df.columns else row_t1.name
            signal_date = row_t[date_col] if date_col in self.df.columns else row_t.name

            # ----------------------------------------------------------------
            # SL / TP levels
            # ----------------------------------------------------------------
            # Dynamic Take Profit: Expand on strong trend
            ema_dist = abs(entry - ema_t) / ema_t
            tp_mult = 2.0 if ema_dist > 0.005 else _TP_ATR_MULTIPLE

            if direction == "LONG":
                sl: float = entry - (atr_t * _SL_ATR_MULTIPLE)
                tp: float = entry + (atr_t * tp_mult)
            else:
                sl = entry + (atr_t * _SL_ATR_MULTIPLE)
                tp = entry - (atr_t * tp_mult)

            # ----------------------------------------------------------------
            # Position sizing (dynamic 1% risk on rolling balance)
            # ----------------------------------------------------------------
            position_size: float = self._compute_position_size(balance, atr_t, entry)
            if position_size <= 0.0:
                logger.warning(f"Zero position size at t={t} ({signal_date}). Skipping trade.")
                t += 1
                continue

            # ----------------------------------------------------------------
            # Trade resolution across multi-bar holding period
            # ----------------------------------------------------------------
            max_k = min(t + self.max_holding_bars, n - 1)
            outcome: str = "NONE"
            pnl_price: float = 0.0
            exit_k: int = t + 1
            current_sl = sl

            for k in range(t + 1, max_k + 1):
                row_k = self.df.iloc[k]
                bar_high = float(row_k["High"])
                bar_low = float(row_k["Low"])
                bar_close = float(row_k["Close"])
                is_final = (k == max_k)

                outcome, pnl_price = self._resolve_trade(
                    direction, entry, current_sl, tp, bar_high, bar_low, bar_close, is_final_bar=is_final
                )
                if outcome != "NONE":
                    exit_k = k
                    break

                # Breakeven Rule: If price reaches 1.0 ATR in profit, move SL to Entry
                if direction == "LONG" and bar_high >= entry + (atr_t * 1.0):
                    current_sl = max(current_sl, entry)
                elif direction == "SHORT" and bar_low <= entry - (atr_t * 1.0):
                    current_sl = min(current_sl, entry)

            exit_row = self.df.iloc[exit_k]
            exit_date = exit_row[date_col] if date_col in self.df.columns else exit_row.name

            raw_pnl_usd: float = self._pnl_to_usd(pnl_price, position_size)
            friction_usd: float = self._friction_usd(position_size)
            net_pnl_usd: float = raw_pnl_usd - friction_usd

            balance += net_pnl_usd
            # Floor balance at 0 to avoid negative equity edge cases
            balance = max(balance, 0.0)

            exit_price: float = entry + pnl_price if direction == "LONG" else entry - pnl_price

            trades.append(
                {
                    "Signal_Date": signal_date,
                    "Entry_Date": entry_date,
                    "Exit_Date": exit_date,
                    "Direction": direction,
                    "Entry_Price": round(entry, 6),
                    "SL": round(sl, 6),
                    "TP": round(tp, 6),
                    "Exit_Price": round(exit_price, 6),
                    "Outcome": outcome,
                    "Position_Size": round(position_size, 2),
                    "Raw_PnL_USD": round(raw_pnl_usd, 4),
                    "Friction_USD": round(friction_usd, 4),
                    "Net_PnL_USD": round(net_pnl_usd, 4),
                    "Balance_After": round(balance, 4),
                    "Probability": round(prob_t, 4),
                    "ATR_at_Signal": round(atr_t, 6),
                }
            )

            logger.debug(
                f"Trade {len(trades)}: {direction} @ {entry:.5f} -> {exit_price:.5f} ({outcome}) | "
                f"Held {exit_k - t} bars | Net PnL=${net_pnl_usd:.2f} | Balance=${balance:,.2f}"
            )

            # Advance past the resolution bar — no overlapping trades
            t = exit_k + 1

        logger.info(
            f"Backtest complete. Total trades: {len(trades)} | "
            f"Final balance: ${balance:,.2f} | "
            f"Net return: {((balance - self.starting_balance) / self.starting_balance) * 100:.2f}%."
        )

        if not trades:
            logger.warning("No trades were generated. Check signal thresholds and data coverage.")
            return pd.DataFrame(columns=[
                "Signal_Date", "Entry_Date", "Direction", "Entry_Price", "SL", "TP",
                "Exit_Price", "Outcome", "Position_Size", "Raw_PnL_USD", "Friction_USD",
                "Net_PnL_USD", "Balance_After", "Probability", "ATR_at_Signal",
            ])

        return pd.DataFrame(trades)

    def compute_metrics(self, trade_log: pd.DataFrame) -> Dict:
        """
        Compute summary performance metrics from the trade log.

        Metrics
        -------
        Total_Trades       : int   — number of completed trades
        Total_Return_Pct   : float — (Final Balance - Start) / Start × 100
        Win_Rate_Pct       : float — TP wins / total trades × 100
        Profit_Factor      : float — gross profit / gross loss (∞ if no losses)
        Max_Drawdown_Pct   : float — largest peak-to-trough drawdown on equity curve
        Outcome_Breakdown  : dict  — {"TP": n, "SL": n, "TIME_EXIT": n}
        Avg_Net_PnL_USD    : float — mean net PnL per trade
        Sharpe_Approx      : float — mean(net_pnl) / std(net_pnl) × sqrt(252)
                                     (daily returns proxy; annualised)

        :param trade_log: DataFrame returned by run().
        :return: Dict of metric name → value.
        """
        if trade_log.empty:
            logger.warning("compute_metrics() called with empty trade log.")
            return {}

        n_trades: int = len(trade_log)
        final_balance: float = float(trade_log["Balance_After"].iloc[-1])
        total_return_pct: float = (
            (final_balance - self.starting_balance) / self.starting_balance
        ) * 100.0

        # Win rate: only TP outcomes count as a "win"
        n_wins: int = int((trade_log["Outcome"] == "TP").sum())
        win_rate_pct: float = (n_wins / n_trades) * 100.0

        # Outcome breakdown
        outcome_counts = trade_log["Outcome"].value_counts().to_dict()
        outcome_breakdown: Dict = {
            "TP": outcome_counts.get("TP", 0),
            "SL": outcome_counts.get("SL", 0),
            "TIME_EXIT": outcome_counts.get("TIME_EXIT", 0),
        }

        # Profit factor
        gross_profit: float = float(trade_log.loc[trade_log["Net_PnL_USD"] > 0, "Net_PnL_USD"].sum())
        gross_loss: float = abs(float(trade_log.loc[trade_log["Net_PnL_USD"] < 0, "Net_PnL_USD"].sum()))
        profit_factor: float = (
            round(gross_profit / gross_loss, 4) if gross_loss > 0 else float("inf")
        )

        # Maximum drawdown on equity curve (peak-to-trough)
        equity_curve = pd.Series(
            [self.starting_balance] + list(trade_log["Balance_After"])
        )
        rolling_peak = equity_curve.cummax()
        drawdown_pct = ((equity_curve - rolling_peak) / rolling_peak) * 100.0
        max_drawdown_pct: float = float(drawdown_pct.min())  # most negative value

        # Average net PnL
        avg_net_pnl: float = float(trade_log["Net_PnL_USD"].mean())

        # Sharpe approximation (annualised, using trade-level returns as daily proxy)
        pnl_std: float = float(trade_log["Net_PnL_USD"].std())
        sharpe_approx: float = (
            (avg_net_pnl / pnl_std) * (252 ** 0.5) if pnl_std > 0 else 0.0
        )

        metrics: Dict = {
            "Symbol": self.symbol,
            "Starting_Balance_USD": self.starting_balance,
            "Final_Balance_USD": round(final_balance, 2),
            "Total_Return_Pct": round(total_return_pct, 2),
            "Total_Trades": n_trades,
            "Win_Rate_Pct": round(win_rate_pct, 2),
            "Profit_Factor": profit_factor,
            "Max_Drawdown_Pct": round(max_drawdown_pct, 2),
            "Avg_Net_PnL_USD": round(avg_net_pnl, 4),
            "Sharpe_Approx": round(sharpe_approx, 4),
            "Outcome_Breakdown": outcome_breakdown,
        }

        logger.info(
            f"\n{'='*60}\n"
            f"  BACKTEST METRICS — {self.symbol}\n"
            f"{'='*60}\n"
            f"  Total Trades    : {n_trades}\n"
            f"  Total Return    : {total_return_pct:.2f}%\n"
            f"  Win Rate        : {win_rate_pct:.2f}%\n"
            f"  Profit Factor   : {profit_factor}\n"
            f"  Max Drawdown    : {max_drawdown_pct:.2f}%\n"
            f"  Outcome Breakdown: TP={outcome_breakdown['TP']} | "
            f"SL={outcome_breakdown['SL']} | TIME_EXIT={outcome_breakdown['TIME_EXIT']}\n"
            f"  Sharpe (approx) : {sharpe_approx:.4f}\n"
            f"{'='*60}"
        )

        return metrics

    def save_results(
        self,
        trade_log: pd.DataFrame,
        metrics: Dict,
    ) -> None:
        """
        Persist trade log (CSV) and metrics (JSON) to the data directory.

        Output files:
            data/<SYMBOL>_trade_log.csv
            data/<SYMBOL>_metrics.json

        :param trade_log: DataFrame returned by run().
        :param metrics: Dict returned by compute_metrics().
        """
        clean_symbol = self.symbol.replace("=", "_").replace("/", "_")

        trade_log_path = self.data_dir / f"{clean_symbol}_trade_log.csv"
        metrics_path = self.data_dir / f"{clean_symbol}_metrics.json"

        try:
            trade_log.to_csv(trade_log_path, index=False)
            logger.info(f"Trade log saved to {trade_log_path} ({len(trade_log)} rows).")
        except Exception as e:
            logger.error(f"Failed to save trade log to {trade_log_path}: {e}")

        try:
            with open(metrics_path, "w", encoding="utf-8") as fh:
                json.dump(metrics, fh, indent=2, default=str)
            logger.info(f"Metrics saved to {metrics_path}.")
        except Exception as e:
            logger.error(f"Failed to save metrics to {metrics_path}: {e}")


# ---------------------------------------------------------------------------
# CLI entry point — chains Modules 1 → 2 → 3 → 4
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    from src.ingestion import DataIngestion
    from src.features import TechnicalEngine
    from src.model import ModelEngine

    parser = argparse.ArgumentParser(description="Module 4: Risk Management & Backtesting Engine CLI")
    parser.add_argument(
        "--symbol",
        type=str,
        default="EURUSD=X",
        help="Ticker symbol (e.g. 'EURUSD=X', 'GBPUSD=X')",
    )
    parser.add_argument("--start", type=str, default=None, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, default=None, help="End date (YYYY-MM-DD)")
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Force re-download from yfinance, ignoring local cache",
    )
    parser.add_argument(
        "--balance",
        type=float,
        default=10_000.0,
        help="Starting account balance in USD (default: 10000)",
    )
    parser.add_argument(
        "--risk",
        type=float,
        default=0.02,
        help="Risk per trade as a fraction (default: 0.02 = 2%%)",
    )
    parser.add_argument(
        "--holding",
        type=int,
        default=5,
        help="Maximum holding period in bars (default: 5)",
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

    # Fetch USD conversion rate for position sizing
    quote_currency = args.symbol[:3].upper() if len(args.symbol) >= 6 else "USD"
    usd_rate = ingestion.fetch_exchange_rate(from_currency=quote_currency, to_currency="USD")

    # --- Step 2: Engineer features via Module 2 ---
    tech_engine = TechnicalEngine(df=raw_df)
    features_df = tech_engine.build_features(symbol=args.symbol)

    # --- Step 3: Train model via Module 3 ---
    model_engine = ModelEngine(df=features_df)
    predictions_df = model_engine.train(symbol=args.symbol)

    logger.info(
        f"Module 3 complete. Test-set predictions shape: {predictions_df.shape}."
    )

    # --- Step 4: Run backtest via Module 4 ---
    backtest = BacktestEngine(
        df=features_df,
        model_engine=model_engine,
        symbol=args.symbol,
        starting_balance=args.balance,
        risk_per_trade=args.risk,
        max_holding_bars=args.holding,
        usd_rate=usd_rate,
    )

    trade_log = backtest.run()
    metrics = backtest.compute_metrics(trade_log)
    backtest.save_results(trade_log, metrics)

    logger.info(
        f"\nModule 4 complete for {args.symbol}. "
        f"Trades: {metrics.get('Total_Trades', 0)} | "
        f"Return: {metrics.get('Total_Return_Pct', 0.0):.2f}% | "
        f"Win Rate: {metrics.get('Win_Rate_Pct', 0.0):.2f}%."
    )
