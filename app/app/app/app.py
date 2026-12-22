import html
import io
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.ardl import ardl_select_order, UECM
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import jarque_bera

warnings.filterwarnings("ignore")

BANKS = {
    "Axis Bank": "AXISBANK.NS",
    "IDFC First Bank": "IDFCFIRSTB.NS",
    "Kotak Mahindra Bank": "KOTAKBANK.NS",
    "ICICI Bank": "ICICIBANK.NS",
}
TRADING_DAYS = 252
RISK_FREE_RATE = 0.07

st.set_page_config(
    page_title="BankScope",
    page_icon="🏦",
    layout="wide"
)
st.markdown("""
<style>
.stApp {
    background-color: #0b1120;
    color: #f1f5f9;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

h1, h2, h3, p, label, span {
    color: #f1f5f9;
}

[data-testid="stMetric"] {
    background-color: #172033;
    border: 1px solid #263449;
    padding: 15px;
    border-radius: 10px;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricValue"] {
    color: #f1f5f9 !important;
}

.stTabs button {
    color: #f1f5f9 !important;
}
pre, code {
    color: #F1F5F9 !important;
    background-color: #172033 !important;
}
</style>
""", unsafe_allow_html=True)

logo_path = Path(__file__).parent / "assets" / "BankScope Financial Analytics Logo.png"

if logo_path.exists():
    st.image(str(logo_path), width=450)

st.title("BankScope")
st.subheader("Financial Analytics & Intelligence Platform")
st.caption("Portfolio Optimisation • ARDL Model • Algorithmic Trading")

st.markdown(
    "Analysis of Axis Bank, IDFC First Bank, Kotak Mahindra Bank and "
    "ICICI Bank using Yahoo Finance adjusted daily prices."
)

@st.cache_data(ttl=3600, show_spinner=False)
def download_prices():
    end = pd.Timestamp.today().normalize() + pd.Timedelta(days=1)
    start = end - pd.DateOffset(years=5, days=12)
    raw = yf.download(
        list(BANKS.values()), start=start, end=end,
        auto_adjust=True, progress=False, group_by="column", threads=True
    )
    if raw.empty:
        raise ValueError("Yahoo Finance returned no data. Please retry later.")
    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" in raw.columns.get_level_values(0):
            px_data = raw["Close"].copy()
        elif "Close" in raw.columns.get_level_values(-1):
            px_data = raw.xs("Close", axis=1, level=-1).copy()
        else:
            raise ValueError("Adjusted closing prices were not returned.")
    else:
        raise ValueError("Yahoo Finance did not return the expected four-ticker data.")
    px_data = px_data.rename(columns={ticker: bank for bank, ticker in BANKS.items()})
    px_data = px_data.reindex(columns=list(BANKS.keys())).sort_index()
    px_data = px_data.apply(pd.to_numeric, errors="coerce").dropna(how="any")
    if px_data.empty:
        raise ValueError("No common trading dates were available for all four banks.")
    return px_data

@st.cache_data(ttl=3600, show_spinner=False)
def get_period_prices(period):
    all_prices = download_prices()
    years = 1 if period == "1 Year" else 5
    cutoff = all_prices.index.max() - pd.DateOffset(years=years)
    return all_prices.loc[all_prices.index >= cutoff].copy()

with st.sidebar:
    st.header("Analysis settings")
    period = st.selectbox("Analysis period", ["1 Year", "5 Years"])
    st.caption("The assignment asks for one-year and five-year analysis. A five-year download is used as the common source dataset.")
    refresh = st.button("Refresh Yahoo Finance data")
    if refresh:
        download_prices.clear()
        get_period_prices.clear()
        st.rerun()

try:
    prices = get_period_prices(period)
except Exception as exc:
    st.error(f"Could not load market data: {exc}")
    st.stop()

st.subheader(f"{period} market data")
meta1, meta2, meta3 = st.columns(3)
meta1.metric("Trading observations", f"{len(prices):,}")
meta2.metric("Start date", prices.index.min().strftime("%d %b %Y"))
meta3.metric("End date", prices.index.max().strftime("%d %b %Y"))
with st.expander("View adjusted daily stock prices"):
    st.dataframe(prices.tail(20), use_container_width=True)

prices_long = prices.reset_index().melt(id_vars=prices.index.name or "Date", var_name="Bank", value_name="Adjusted Price")
# Normalise the date column name returned by reset_index.
prices_long = prices_long.rename(columns={prices_long.columns[0]: "Date"})

overview_tab, portfolio_tab, ardl_tab, trading_tab, comparison_tab = st.tabs([
    "Overview",
    "Portfolio Optimisation",
    "ARDL Model",
    "Algorithmic Trading",
    "Bank Comparison"
])
with overview_tab:
    st.header("BankScope Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Banks Covered", len(prices.columns))
    col2.metric("Trading Days", len(prices))
    col3.metric("Data Period", f"{prices.index[0].year}–{prices.index[-1].year}")

    st.subheader("Latest Adjusted Stock Prices")
    st.dataframe(
        prices.iloc[-1].rename("Latest Price").to_frame(),
        use_container_width=True
    )

    st.subheader("Stock Price Trends")
    st.line_chart(prices, use_container_width=True)
    
with portfolio_tab:
    st.header("Portfolio Optimisation")
    st.write("Long-only portfolio simulation using 5,000 randomly generated weight combinations (seed = 42), consistent with the project notebook.")
    returns = np.log(prices / prices.shift(1)).dropna()
    mean_returns = returns.mean() * TRADING_DAYS
    cov_matrix = returns.cov() * TRADING_DAYS
# Portfolio risk metrics
    portfolio_daily_returns = returns.mean(axis=1)

    var_90 = np.percentile(portfolio_daily_returns, 10)
    var_95 = np.percentile(portfolio_daily_returns, 5)
    var_99 = np.percentile(portfolio_daily_returns, 1)

    es_90 = portfolio_daily_returns[
        portfolio_daily_returns <= var_90
    ].mean()

    es_95 = portfolio_daily_returns[
        portfolio_daily_returns <= var_95
    ].mean()

    es_99 = portfolio_daily_returns[
        portfolio_daily_returns <= var_99
    ].mean()

    downside = portfolio_daily_returns[
        portfolio_daily_returns < 0
    ]

    sortino = (
        portfolio_daily_returns.mean() * 252
    ) / (downside.std() * np.sqrt(252))

    st.subheader("Portfolio Risk Metrics")

    risk_metrics = pd.DataFrame({
        "Confidence Level": ["90%", "95%", "99%"],
        "Historical VaR (Daily)": [var_90, var_95, var_99],
        "Expected Shortfall (Daily)": [es_90, es_95, es_99]
    })

    st.dataframe(risk_metrics.round(5), use_container_width=True)
    st.metric("Annualised Sortino Ratio", round(sortino, 3))
    np.random.seed(42)
    weights = np.random.random((5000, len(prices.columns)))
    weights = weights / weights.sum(axis=1, keepdims=True)
    port_returns = weights @ mean_returns.to_numpy()
    port_variances = np.einsum("ij,jk,ik->i", weights, cov_matrix.to_numpy(), weights)
    port_risks = np.sqrt(np.maximum(port_variances, 0))
    sharpe = np.divide(port_returns, port_risks, out=np.full_like(port_returns, np.nan), where=port_risks != 0)
    simulation = pd.DataFrame({"Annualised Return": port_returns, "Annualised Risk": port_risks, "Sharpe Ratio": sharpe})
    weights_df = pd.DataFrame(weights, columns=prices.columns)
    max_idx = simulation["Sharpe Ratio"].idxmax()
    min_idx = simulation["Annualised Risk"].idxmin()
    summary = pd.DataFrame({
        "Portfolio": ["Maximum Sharpe Ratio", "Minimum Risk"],
        "Annualised Return": [simulation.loc[max_idx, "Annualised Return"], simulation.loc[min_idx, "Annualised Return"]],
        "Annualised Risk": [simulation.loc[max_idx, "Annualised Risk"], simulation.loc[min_idx, "Annualised Risk"]],
        "Sharpe Ratio": [simulation.loc[max_idx, "Sharpe Ratio"], simulation.loc[min_idx, "Sharpe Ratio"]],
    })
    st.dataframe(summary.style.format({"Annualised Return": "{:.2%}", "Annualised Risk": "{:.2%}", "Sharpe Ratio": "{:.3f}"}), use_container_width=True)
    weight_view = pd.DataFrame({"Bank": prices.columns, "Maximum Sharpe Weights": weights_df.loc[max_idx].values, "Minimum Risk Weights": weights_df.loc[min_idx].values})
    st.subheader("Optimal portfolio weights")
    st.dataframe(weight_view.style.format({"Maximum Sharpe Weights": "{:.2%}", "Minimum Risk Weights": "{:.2%}"}), use_container_width=True)
    fig = px.scatter(simulation, x="Annualised Risk", y="Annualised Return", color="Sharpe Ratio", title=f"Simulated portfolios – {period}")
    fig.add_scatter(x=[simulation.loc[max_idx, "Annualised Risk"]], y=[simulation.loc[max_idx, "Annualised Return"]], mode="markers", name="Maximum Sharpe", marker=dict(size=13, symbol="star"))
    fig.add_scatter(x=[simulation.loc[min_idx, "Annualised Risk"]], y=[simulation.loc[min_idx, "Annualised Return"]], mode="markers", name="Minimum Risk", marker=dict(size=11, symbol="x"))
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("30-Day Rolling Volatility")
    rolling_vol = returns.rolling(30).std() * np.sqrt(252) * 100
    st.line_chart(rolling_vol, use_container_width=True)

    st.subheader("Maximum Sharpe Portfolio Allocation")
    allocation_fig = px.pie(
        names=prices.columns,
        values=weights_df.loc[max_idx].values,
        title="Bank-wise Portfolio Weights",
        hole=0.4
    )
    st.plotly_chart(allocation_fig, use_container_width=True)
    st.subheader("Correlation matrix")
    st.dataframe(returns.corr().style.format("{:.3f}"), use_container_width=True)
    portfolio_excel = io.BytesIO()
    with pd.ExcelWriter(portfolio_excel, engine="openpyxl") as writer:
        prices.to_excel(writer, sheet_name="Stock Prices")
        returns.to_excel(writer, sheet_name="Daily Returns")
        returns.corr().to_excel(writer, sheet_name="Correlation")
        simulation.to_excel(writer, sheet_name="Portfolio Results", index=False)
        weights_df.to_excel(writer, sheet_name="Portfolio Weights", index=False)
        summary.to_excel(writer, sheet_name="Optimal Summary", index=False)
        weight_view.to_excel(writer, sheet_name="Optimal Weights", index=False)
    st.download_button("Download Portfolio Excel", portfolio_excel.getvalue(), f"Portfolio_Optimisation_{period.replace(' ', '')}.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

with ardl_tab:
    st.header("ARDL Model")
    st.write("Original project specification: ICICI Bank is the dependent variable; Axis Bank, IDFC First Bank and Kotak Mahindra Bank are explanatory variables. Maximum lag = 5; AIC selection; constant; causal=True.")
    if st.button("Run ARDL model", key="run_ardl"):
        with st.spinner("Selecting ARDL lags and estimating the model..."):
            log_prices = np.log(prices)
            log_returns = log_prices.diff().dropna()
            adf_rows = []
            for col in prices.columns:
                for label, series in [("Log Price", log_prices[col]), ("Log Return", log_returns[col])]:
                    test = adfuller(series.dropna(), autolag="AIC")
                    adf_rows.append({"Variable": col, "Series": label, "ADF Statistic": test[0], "p-value": test[1], "Lags": test[2], "Stationary at 5%": "Yes" if test[1] < 0.05 else "No"})
            adf_table = pd.DataFrame(adf_rows)
            dependent = "ICICI Bank"
            independent = ["Axis Bank", "IDFC First Bank", "Kotak Mahindra Bank"]
            model_data = log_prices[[dependent] + independent].dropna()
            selection = ardl_select_order(endog=model_data[dependent], maxlag=5, exog=model_data[independent], maxorder=5, trend="c", ic="aic", causal=True)
            ardl_model = selection.model
            fit = ardl_model.fit()
            coeffs = pd.DataFrame({"Coefficient": fit.params, "Std Error": fit.bse, "t Statistic": fit.tvalues, "p-value": fit.pvalues})
            model_stats = pd.DataFrame({"Measure": ["Selected ARDL order", "R-squared", "AIC", "BIC", "Observations"], "Value": [str(ardl_model.ardl_order), fit.rsquared, fit.aic, fit.bic, fit.nobs]})
            residuals = pd.Series(fit.resid).dropna()
            lb = acorr_ljungbox(residuals, lags=[10], return_df=True)
            jb_stat, jb_p, _, _ = jarque_bera(residuals)
            diagnostics = pd.DataFrame([
                {"Test": "Ljung-Box (10 lags)", "Statistic": float(lb["lb_stat"].iloc[0]), "p-value": float(lb["lb_pvalue"].iloc[0])},
                {"Test": "Jarque-Bera", "Statistic": float(jb_stat), "p-value": float(jb_p)},
            ])
            try:
                uecm_fit = UECM.from_ardl(ardl_model).fit()
                bounds = uecm_fit.bounds_test(case=3)
                crit = bounds.critical_values
                row = crit.loc[95] if 95 in crit.index else crit.loc[crit.index.astype(float).sub(95).abs().argmin()]
                lower, upper = float(row["lower"]), float(row["upper"])
                fstat = float(bounds.statistic)
                conclusion = "Cointegration indicated" if fstat > upper else ("No cointegration indicated" if fstat < lower else "Inconclusive")
                bounds_table = pd.DataFrame({"F Statistic": [fstat], "5% Lower I(0)": [lower], "5% Upper I(1)": [upper], "Conclusion": [conclusion]})
            except Exception as exc:
                bounds_table = pd.DataFrame({"Bounds Test": [f"Could not be calculated: {exc}"]})
            fitted = pd.Series(fit.fittedvalues)
            actual_fitted = pd.DataFrame({"Actual ICICI Log Price": model_data[dependent].reindex(fitted.index), "Fitted ICICI Log Price": fitted}).dropna()
            st.session_state["ardl_results"] = {"ADF Tests": adf_table, "Model Statistics": model_stats, "Coefficients": coeffs, "Bounds Test": bounds_table, "Diagnostics": diagnostics, "Actual vs Fitted": actual_fitted, "Residuals": residuals.to_frame("Residual")}
            st.session_state["ardl_summary"] = fit.summary().as_text()
    if "ardl_results" in st.session_state:
        res = st.session_state["ardl_results"]
        st.subheader("Model summary")
        st.markdown(
    f'<div style="color:#FFFFFF !important; background:#172033; padding:20px; '
    f'border-radius:8px; white-space:pre-wrap; font-family:monospace;">'
    f'{html.escape(st.session_state["ardl_summary"])}</div>',
    unsafe_allow_html=True
)
        for name, table in res.items():
            st.subheader(name)
            st.dataframe(table, use_container_width=True)
        if "Actual vs Fitted" in res:
            st.line_chart(res["Actual vs Fitted"])
        ardl_excel = io.BytesIO()
        with pd.ExcelWriter(ardl_excel, engine="openpyxl") as writer:
            for name, table in res.items():
                table.to_excel(writer, sheet_name=name[:31])
        st.download_button("Download ARDL Excel", ardl_excel.getvalue(), f"ARDL_{period.replace(' ', '')}.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    else:
        st.info("Click 'Run ARDL model' to estimate the selected-period model.")

with trading_tab:
    st.header("Algorithmic Trading")
    st.write("SMA 12 / SMA 26 crossover, long/short positions, one-day lagged position, 7% annual risk-free rate, and buy-and-hold comparison — matching the uploaded trading notebook.")
    rf_daily = (1 + RISK_FREE_RATE) ** (1 / TRADING_DAYS) - 1
    bank_frames = {}
    trading_rows = []
    for bank in prices.columns:
        df = prices[[bank]].rename(columns={bank: "StockPrice"}).copy()
        df["SimpleRet"] = df["StockPrice"].pct_change()
        df["SMA12"] = df["StockPrice"].rolling(12).mean()
        df["SMA26"] = df["StockPrice"].rolling(26).mean()
        df = df.dropna().copy()
        df["Signal"] = np.where(df["SMA12"] >= df["SMA26"], 1, 0)
        df["Trade"] = np.where(df["Signal"] == 1, "Buy", "Sell")
        df["Position"] = np.where(df["Signal"] == 1, 1, -1)
        df["LagPosition"] = df["Position"].shift(1)
        df["AlgoRet"] = df["SimpleRet"] * df["LagPosition"]
        df = df.dropna().copy()
        if df.empty:
            continue
        algo_ann_return = (1 + df["AlgoRet"]).prod() ** (TRADING_DAYS / len(df)) - 1
        algo_ann_vol = df["AlgoRet"].std() * np.sqrt(TRADING_DAYS)
        excess = df["AlgoRet"] - rf_daily
        algo_sharpe = excess.mean() / excess.std() * np.sqrt(TRADING_DAYS) if excess.std() != 0 else np.nan
        bh_ann_return = (1 + df["SimpleRet"]).prod() ** (TRADING_DAYS / len(df)) - 1
        bh_ann_vol = df["SimpleRet"].std() * np.sqrt(TRADING_DAYS)
        bh_excess = df["SimpleRet"] - rf_daily
        bh_sharpe = bh_excess.mean() / bh_excess.std() * np.sqrt(TRADING_DAYS) if bh_excess.std() != 0 else np.nan
        df["AlgoWealth"] = (1 + df["AlgoRet"]).cumprod()
        df["BuyHoldWealth"] = (1 + df["SimpleRet"]).cumprod()
        df["Drawdown"] = df["AlgoWealth"] / df["AlgoWealth"].cummax() - 1
        df["BuyHoldDrawdown"] = df["BuyHoldWealth"] / df["BuyHoldWealth"].cummax() - 1
        trading_rows.append({"Bank": bank, "Strategy Annual Return (%)": algo_ann_return * 100, "Strategy Annual Volatility (%)": algo_ann_vol * 100, "Strategy Sharpe": algo_sharpe, "Strategy Max Drawdown (%)": df["Drawdown"].min() * 100, "Buy-Hold Annual Return (%)": bh_ann_return * 100, "Buy-Hold Annual Volatility (%)": bh_ann_vol * 100, "Buy-Hold Sharpe": bh_sharpe, "Buy-Hold Max Drawdown (%)": df["BuyHoldDrawdown"].min() * 100})
        bank_frames[bank] = df
    trading_summary = pd.DataFrame(trading_rows)
    st.dataframe(trading_summary.style.format(precision=3), use_container_width=True)
    selected_bank = st.selectbox("Select bank chart", list(bank_frames.keys()), key="trading_bank")
    chart_data = bank_frames[selected_bank]
    st.plotly_chart(px.line(chart_data, y=["StockPrice", "SMA12", "SMA26"], title=f"{selected_bank}: SMA 12 / SMA 26 – {period}"), use_container_width=True)
    wealth = chart_data[["AlgoWealth", "BuyHoldWealth"]]
    st.plotly_chart(px.line(wealth, title=f"{selected_bank}: Strategy vs Buy and Hold"), use_container_width=True)
    trading_excel = io.BytesIO()
    with pd.ExcelWriter(trading_excel, engine="openpyxl") as writer:
        trading_summary.to_excel(writer, sheet_name="Performance Summary", index=False)
        for bank, frame in bank_frames.items():
            frame.to_excel(writer, sheet_name=bank[:31])
    st.download_button("Download Algorithmic Trading Excel", trading_excel.getvalue(), f"Algorithmic_Trading_{period.replace(' ', '')}.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

st.divider()
st.caption("Data source: Yahoo Finance. Prices are auto-adjusted. Results are historical analysis outputs, not investment recommendations.")
with comparison_tab:
    st.header("Four-Bank Performance Comparison")

    comparison_returns = prices.pct_change().dropna()

    comparison = pd.DataFrame({
        "Total Return (%)": (
            (prices.iloc[-1] / prices.iloc[0] - 1) * 100
        ),
        "Annualised Volatility (%)": (
            comparison_returns.std() * np.sqrt(252) * 100
        ),
        "Annualised Return (%)": (
            comparison_returns.mean() * 252 * 100
        )
    })

    st.dataframe(
        comparison.round(2),
        use_container_width=True
    )

    st.subheader("Adjusted Price Comparison")
    st.line_chart(prices, use_container_width=True)

    st.subheader("Daily Returns")
    st.line_chart(comparison_returns, use_container_width=True)
