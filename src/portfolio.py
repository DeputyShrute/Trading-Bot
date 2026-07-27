import logging
from pathlib import Path

import pandas as pd

from src.backtest import BacktestEngine
from src.features import TechnicalEngine
from src.ingestion import DataIngestion
from src.model import ModelEngine

# Configure logger
logger = logging.getLogger("portfolio")
logger.setLevel(logging.INFO)

if not logger.handlers:
    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s - %(name)s - %(message)s"
    )
    c_handler = logging.StreamHandler()
    c_handler.setFormatter(formatter)
    logger.addHandler(c_handler)


def run_portfolio(symbols, starting_balance=10000.0, risk_per_trade=0.02, max_holding_bars=5):
    """
    Run the algorithmic trading pipeline over a portfolio of symbols.
    Aggregates trade logs and computes portfolio-level metrics.
    """
    logger.info(f"Starting portfolio run across {len(symbols)} symbols: {symbols}")

    all_trades = []

    for symbol in symbols:
        logger.info(f"--- Running pipeline for {symbol} ---")

        try:
            # Module 1: Ingestion
            ingestion = DataIngestion()
            raw_df = ingestion.fetch_data(symbol=symbol)
            usd_rate = ingestion.fetch_exchange_rate(
                from_currency=symbol[:3].upper() if len(symbol) >= 6 else "USD",
                to_currency="USD",
            )

            # Module 2: Technical Features
            tech_engine = TechnicalEngine(df=raw_df)
            features_df = tech_engine.build_features(symbol=symbol)

            # Module 3: Model Engine
            model_engine = ModelEngine(df=features_df)
            predictions_df = model_engine.train(symbol=symbol)

            # Module 4: Backtest Engine
            backtest = BacktestEngine(
                df=features_df,
                model_engine=model_engine,
                symbol=symbol,
                starting_balance=starting_balance,
                risk_per_trade=risk_per_trade,
                max_holding_bars=max_holding_bars,
                usd_rate=usd_rate,
            )
            trade_log = backtest.run()

            if not trade_log.empty:
                # Add Symbol column for tracking
                trade_log.insert(0, "Symbol", symbol)
                all_trades.append(trade_log)

            logger.info(f"Completed {symbol} with {len(trade_log)} trades.")

        except Exception as e:
            logger.error(f"Failed to process {symbol}: {e}")

    if not all_trades:
        logger.warning("No trades generated across any symbol in the portfolio.")
        return pd.DataFrame()

    portfolio_log = pd.concat(all_trades, ignore_index=True)

    # Sort chronologically by entry date
    portfolio_log.sort_values(by="Entry_Date", inplace=True)
    portfolio_log.reset_index(drop=True, inplace=True)

    # Re-calculate sequential balance assuming independent symbol execution
    # but starting from the same initial balance (simple sum of Net_PnL_USD)
    portfolio_log["Cumulative_Net_PnL"] = portfolio_log["Net_PnL_USD"].cumsum()
    portfolio_log["Portfolio_Balance"] = starting_balance + portfolio_log["Cumulative_Net_PnL"]

    final_balance = portfolio_log["Portfolio_Balance"].iloc[-1]
    total_return = ((final_balance - starting_balance) / starting_balance) * 100

    logger.info(f"--- Portfolio Execution Complete ---")
    logger.info(f"Total Portfolio Trades: {len(portfolio_log)}")
    logger.info(f"Final Portfolio Balance: ${final_balance:,.2f}")
    logger.info(f"Total Portfolio Return: {total_return:.2f}%")

    return portfolio_log


if __name__ == "__main__":
    symbols = [
        "EURUSD=X", "GBPUSD=X", "AUDUSD=X", "USDCAD=X",
        "USDJPY=X", "EURGBP=X", "XAUUSD=X"
    ]

    run_portfolio(symbols)
