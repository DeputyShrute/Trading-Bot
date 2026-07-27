import sys
from pathlib import Path

# Ensure src/ directory is in sys.path for absolute imports
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import plotly.express as px
import plotly.graph_objects as gg
import plotly.graph_objects as go
import pandas as pd
import streamlit as st

from src.backtest import BacktestEngine
from src.features import TechnicalEngine
from src.ingestion import DataIngestion
from src.model import ModelEngine
from src.report_generator import ReportGenerator

# -----------------------------------------------------------------------------
# Streamlit Page Configuration & Design System
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="V2 Algorithmic Trading Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for dark theme glassmorphic styling
st.markdown(
    """
    <style>
    .main {
        background-color: #0E1117;
    }
    .stMetric {
        background-color: #1E222D;
        border-radius: 10px;
        padding: 15px;
        border: 1px solid #2B2F3A;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
    }
    .stMetric:hover {
        border-color: #00D4FF;
        transform: translateY(-2px);
        transition: all 0.2s ease-in-out;
    }
    .report-box {
        background-color: #161B26;
        border: 1px solid #2A3142;
        border-radius: 10px;
        padding: 20px;
        color: #E2E8F0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def run_pipeline(
    symbol: str,
    starting_balance: float,
    risk_per_trade: float,
    max_holding_bars: int,
    force_refresh: bool,
):
    """
    Execute full pipeline end-to-end (Modules 1 -> 2 -> 3 -> 4 -> 5).
    Cached per parameter set to ensure responsive UX.
    """
    # Module 1: Ingestion
    ingestion = DataIngestion()
    raw_df = ingestion.fetch_data(symbol=symbol, force_refresh=force_refresh)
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
    metrics = backtest.compute_metrics(trade_log)

    # Module 5: Daily Signal Report
    report_gen = ReportGenerator()
    report_path = report_gen.generate_report(symbol=symbol, force_refresh=False)
    with open(report_path, "r", encoding="utf-8") as fh:
        report_markdown = fh.read()

    return {
        "features_df": features_df,
        "predictions_df": predictions_df,
        "trade_log": trade_log,
        "metrics": metrics,
        "report_markdown": report_markdown,
        "model_engine": model_engine,
    }


# -----------------------------------------------------------------------------
# Sidebar Navigation & Controls
# -----------------------------------------------------------------------------
st.sidebar.title("⚙️ Strategy Parameters")

symbol_option = st.sidebar.selectbox(
    "Forex Ticker Pair",
    options=["EURUSD=X", "GBPUSD=X", "AUDUSD=X", "USDCAD=X", "USDJPY=X", "EURGBP=X", "XAUUSD=X", "Custom"],
    index=0,
)

if symbol_option == "Custom":
    symbol = st.sidebar.text_input("Enter Ticker Symbol", value="EURUSD=X")
else:
    symbol = symbol_option

st.sidebar.subheader("💰 Capital & Risk Settings")
starting_balance = st.sidebar.number_input(
    "Starting Balance ($USD)",
    min_value=1000.0,
    max_value=1_000_000.0,
    value=10_000.0,
    step=1000.0,
)

risk_pct = st.sidebar.slider(
    "Risk Per Trade (%)",
    min_value=0.1,
    max_value=5.0,
    value=2.0,
    step=0.1,
)
risk_per_trade = risk_pct / 100.0

max_holding_bars = st.sidebar.slider(
    "Max Holding Period (Bars)",
    min_value=1,
    max_value=20,
    value=5,
    step=1,
)

force_refresh = st.sidebar.checkbox("Force Refresh Data (yfinance)", value=False)

st.sidebar.markdown("---")
run_button = st.sidebar.button("🚀 Run Backtest Pipeline", use_container_width=True)

# -----------------------------------------------------------------------------
# Main Application Content
# -----------------------------------------------------------------------------
st.title("📈 Forex Algorithmic Trading Dashboard")
st.caption(
    "V2 Machine Learning Pipeline • Daily Timeframe • XGBoost & Vectorized Backtest"
)

# Run or retrieve pipeline results
with st.spinner(f"Executing trading pipeline for {symbol}..."):
    try:
        pipeline_data = run_pipeline(
            symbol=symbol,
            starting_balance=starting_balance,
            risk_per_trade=risk_per_trade,
            max_holding_bars=max_holding_bars,
            force_refresh=force_refresh or run_button,
        )
    except Exception as e:
        st.error(f"Error running pipeline for {symbol}: {e}")
        st.stop()

metrics = pipeline_data["metrics"]
trade_log = pipeline_data["trade_log"]
features_df = pipeline_data["features_df"]
report_markdown = pipeline_data["report_markdown"]

model_engine = pipeline_data["model_engine"]

# -----------------------------------------------------------------------------
# Section 1: KPI Metrics Overview
# -----------------------------------------------------------------------------
col1, col2, col3, col4, col5, col6 = st.columns(6)

total_return = metrics.get("Total_Return_Pct", 0.0)
win_rate = metrics.get("Win_Rate_Pct", 0.0)
max_dd = metrics.get("Max_Drawdown_Pct", 0.0)
total_trades = metrics.get("Total_Trades", 0)
profit_factor = metrics.get("Profit_Factor", 0.0)
final_balance = metrics.get("Final_Balance_USD", starting_balance)

col1.metric(
    "Total Return",
    f"{total_return:+.2f}%",
    delta=f"${final_balance - starting_balance:+,.2f}",
)
col2.metric("Win Rate", f"{win_rate:.1f}%")
col3.metric("Max Drawdown", f"{max_dd:.2f}%", delta_color="inverse")
col4.metric("Total Trades", f"{total_trades}")
col5.metric("Profit Factor", f"{profit_factor}")
col6.metric("Final Balance", f"${final_balance:,.2f}")

st.markdown("---")

# -----------------------------------------------------------------------------
# Section 2: Interactive Tabs (Analytics, Charts, Trade Log, Model Metrics, Daily Report)
# -----------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "📊 Performance Analytics",
        "📈 Price & Signal Chart",
        "📜 Trade Log",
        "🎯 Model Evaluation Metrics",
        "📄 Daily Signal Report",
    ]
)

# Tab 1: Equity Curve & PnL Distribution
with tab1:
    st.subheader("Account Equity Growth")
    if not trade_log.empty:
        # Build Equity Curve Series
        equity_df = trade_log[["Exit_Date", "Balance_After"]].copy()
        equity_df.columns = ["Date", "Balance"]

        # Insert starting point
        first_date = features_df.index[0].strftime("%Y-%m-%d")
        start_row = pd.DataFrame([{"Date": first_date, "Balance": starting_balance}])
        equity_df = pd.concat([start_row, equity_df], ignore_index=True)

        fig_equity = go.Figure()

        # Equity Line
        fig_equity.add_trace(
            go.Scatter(
                x=equity_df["Date"],
                y=equity_df["Balance"],
                mode="lines",
                name="Account Equity",
                line=dict(color="#00D4FF", width=2.5),
                hovertemplate="Date: %{x}<br>Equity: $%{y:,.2f}<extra></extra>",
            )
        )

        # Baseline Starting Balance
        fig_equity.add_trace(
            go.Scatter(
                x=equity_df["Date"],
                y=[starting_balance] * len(equity_df),
                mode="lines",
                name="Initial Balance",
                line=dict(color="#718096", width=1.5, dash="dash"),
            )
        )

        fig_equity.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_title="Date",
            yaxis_title="Account Balance ($USD)",
            margin=dict(l=20, r=20, t=30, b=20),
            hovermode="x unified",
        )
        st.plotly_chart(fig_equity, use_container_width=True)

        # Per-Trade PnL Distribution Chart
        st.subheader("Per-Trade Net PnL Distribution")
        colors = [
            "#00E676" if pnl >= 0 else "#FF5252"
            for pnl in trade_log["Net_PnL_USD"]
        ]

        fig_pnl = go.Figure(
            data=[
                go.Bar(
                    x=trade_log.index + 1,
                    y=trade_log["Net_PnL_USD"],
                    marker_color=colors,
                    hovertemplate="Trade #%{x}<br>Direction: %{customdata[0]}<br>PnL: $%{y:,.2f}<extra></extra>",
                    customdata=trade_log[["Direction"]].values,
                )
            ]
        )
        fig_pnl.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_title="Trade #",
            yaxis_title="Net PnL ($USD)",
            margin=dict(l=20, r=20, t=30, b=20),
        )
        st.plotly_chart(fig_pnl, use_container_width=True)
    else:
        st.warning("No trades executed during this backtest period.")

# Tab 2: Price Chart with 200 EMA and Trade Entry/Exit Markers
with tab2:
    st.subheader(f"Price Action & Technical Strategy Overlay — {symbol}")

    fig_price = go.Figure()

    # Candlestick chart
    fig_price.add_trace(
        go.Candlestick(
            x=features_df.index,
            open=features_df["Open"],
            high=features_df["High"],
            low=features_df["Low"],
            close=features_df["Close"],
            name="OHLC Price",
            increasing_line_color="#00E676",
            decreasing_line_color="#FF5252",
        )
    )

    # 200 EMA Overlay
    fig_price.add_trace(
        go.Scatter(
            x=features_df.index,
            y=features_df["EMA_200"],
            mode="lines",
            name="200-Day EMA",
            line=dict(color="#FFD700", width=2),
        )
    )

    # Add Trade Entry Markers
    if not trade_log.empty:
        long_trades = trade_log[trade_log["Direction"] == "LONG"]
        short_trades = trade_log[trade_log["Direction"] == "SHORT"]

        if not long_trades.empty:
            fig_price.add_trace(
                go.Scatter(
                    x=pd.to_datetime(long_trades["Entry_Date"]),
                    y=long_trades["Entry_Price"],
                    mode="markers",
                    name="Long Entry",
                    marker=dict(
                        symbol="triangle-up",
                        size=12,
                        color="#00E676",
                        line=dict(width=1, color="white"),
                    ),
                    hovertemplate="Long Entry: %{y:.5f}<extra></extra>",
                )
            )

        if not short_trades.empty:
            fig_price.add_trace(
                go.Scatter(
                    x=pd.to_datetime(short_trades["Entry_Date"]),
                    y=short_trades["Entry_Price"],
                    mode="markers",
                    name="Short Entry",
                    marker=dict(
                        symbol="triangle-down",
                        size=12,
                        color="#FF5252",
                        line=dict(width=1, color="white"),
                    ),
                    hovertemplate="Short Entry: %{y:.5f}<extra></extra>",
                )
            )

    fig_price.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis_title="Date",
        yaxis_title="Price",
        xaxis_rangeslider_visible=False,
        margin=dict(l=20, r=20, t=30, b=20),
    )

    st.plotly_chart(fig_price, use_container_width=True)

# Tab 3: Detailed Trade Log Table
with tab3:
    st.subheader("Complete Backtest Trade Log")
    if not trade_log.empty:
        st.dataframe(
            trade_log.style.format(
                {
                    "Entry_Price": "{:.5f}",
                    "SL": "{:.5f}",
                    "TP": "{:.5f}",
                    "Exit_Price": "{:.5f}",
                    "Position_Size": "{:,.0f}",
                    "Raw_PnL_USD": "${:,.2f}",
                    "Friction_USD": "${:,.2f}",
                    "Net_PnL_USD": "${:,.2f}",
                    "Balance_After": "${:,.2f}",
                    "Probability": "{:.4f}",
                    "ATR_at_Signal": "{:.5f}",
                }
            ),
            use_container_width=True,
        )
    else:
        st.info("No trades to display.")

# Tab 4: Dedicated Model Evaluation Metrics Tab
with tab4:
    st.subheader("🤖 XGBoost Machine Learning Model Performance")

    eval_metrics = getattr(model_engine, "evaluation_metrics", {}) or {}
    acc = eval_metrics.get("accuracy", 0.0)
    auc = eval_metrics.get("roc_auc", 0.0)
    rep_dict = eval_metrics.get("report_dict", {})

    # Top KPI Metrics Cards for the Model
    mcol1, mcol2, mcol3, mcol4 = st.columns(4)
    mcol1.metric("Test Accuracy", f"{acc * 100:.2f}%")
    mcol2.metric("Test ROC-AUC", f"{auc:.4f}")
    mcol3.metric(
        "Features Count",
        f"{len(model_engine.feature_names) if model_engine.feature_names else 0}",
    )
    best_iter = getattr(model_engine.model, "best_iteration", "N/A")
    mcol4.metric("Best Iteration (Early Stopping)", f"{best_iter}")

    st.markdown("---")

    # Classification Report Detailed Table
    st.subheader("📋 Classification Report (Precision, Recall, F1-Score, Support)")
    if rep_dict:
        report_data = []
        for class_key in ["Bearish", "Bullish", "macro avg", "weighted avg"]:
            if class_key in rep_dict:
                row_data = rep_dict[class_key]
                report_data.append(
                    {
                        "Class / Metric": class_key.title(),
                        "Precision": round(row_data.get("precision", 0.0), 4),
                        "Recall": round(row_data.get("recall", 0.0), 4),
                        "F1-Score": round(row_data.get("f1-score", 0.0), 4),
                        "Support": int(row_data.get("support", 0)),
                    }
                )
        rep_df = pd.DataFrame(report_data)
        st.dataframe(
            rep_df.style.format(
                {
                    "Precision": "{:.4f}",
                    "Recall": "{:.4f}",
                    "F1-Score": "{:.4f}",
                    "Support": "{:d}",
                }
            ),
            use_container_width=True,
        )
    else:
        st.warning("Classification report metrics not available.")

    st.markdown("---")

    # Feature Importance Plotly Bar Chart
    if model_engine.model and model_engine.feature_names:
        st.subheader("🌲 XGBoost Feature Importances")
        importances = model_engine.model.feature_importances_
        feat_imp_df = (
            pd.DataFrame(
                {
                    "Feature": model_engine.feature_names,
                    "Importance": importances,
                }
            )
            .sort_values(by="Importance", ascending=True)
        )

        fig_imp = go.Figure(
            go.Bar(
                x=feat_imp_df["Importance"],
                y=feat_imp_df["Feature"],
                orientation="h",
                marker=dict(
                    color=feat_imp_df["Importance"],
                    colorscale="Viridis",
                ),
                hovertemplate="Feature: %{y}<br>Importance: %{x:.4f}<extra></extra>",
            )
        )
        fig_imp.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_title="Importance Score",
            yaxis_title="Feature Name",
            margin=dict(l=20, r=20, t=30, b=20),
            height=450,
        )
        st.plotly_chart(fig_imp, use_container_width=True)

# Tab 5: Daily Signal & Probability Report
with tab5:
    st.subheader("Latest Automated Daily Signal Report")
    st.markdown(report_markdown)
