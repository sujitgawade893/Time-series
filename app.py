from pathlib import Path

import pandas as pd
import streamlit as st
from statsmodels.tsa.statespace.sarimax import SARIMAX

DATA_FILE = Path(__file__).parent / "TSP_Data.csv"
COLS = ["Rural", "Urban", "Combined"]

st.set_page_config(page_title="Food CPI Forecast", layout="wide")


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_FILE)
    for col in COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Accept months written as numbers (1) or names (January, Jan)
    text = df["Month"].astype(str).str.strip()
    month = pd.to_numeric(text, errors="coerce")
    month = month.fillna(pd.to_datetime(text.str[:3], format="%b", errors="coerce").dt.month)
    df["Date"] = pd.to_datetime(
        {"year": df["Year"], "month": month, "day": 1}, errors="coerce"
    )

    # Average across states, one row per month
    ts = df.dropna(subset=["Date"]).groupby("Date")[COLS].mean()
    return ts.asfreq("MS")


@st.cache_data
def forecast(series, steps):
    model = SARIMAX(series, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12),
                    enforce_stationarity=False, enforce_invertibility=False)
    result = model.fit(disp=False)
    pred = result.get_forecast(steps=steps)
    ci = pred.conf_int()
    return pd.DataFrame({"Forecast": pred.predicted_mean,
                         "Lower": ci.iloc[:, 0],
                         "Upper": ci.iloc[:, 1]})


st.title("Food and beverages CPI forecast")
st.write("Monthly Consumer Price Index from MOSPI (base year 2012 = 100), "
         "forecast with a seasonal ARIMA model.")

if not DATA_FILE.exists():
    st.error("cpi.csv not found. Add the data file next to app.py.")
    st.stop()

ts = load_data()
name = st.sidebar.selectbox("Area", COLS, index=2)
months = st.sidebar.slider("Months to forecast", 3, 24, 12)
series = ts[name].loc[ts[name].first_valid_index():ts[name].last_valid_index()]

st.subheader("Past trend")
st.line_chart(ts)

# Backtest on the last 12 months
test = series.iloc[-12:]
pred = forecast(series.iloc[:-12], 12)["Forecast"]
error = (test - pred).dropna()

col1, col2 = st.columns(2)
col1.metric("Test RMSE (index points)", f"{(error ** 2).mean() ** 0.5:.2f}")
col2.metric("Test MAE (index points)", f"{error.abs().mean():.2f}")

st.subheader(f"{name} forecast from {series.index[-1]:%b %Y}")
future = forecast(series, months)
chart = pd.concat([series.rename("Observed"), future], axis=1)
st.line_chart(chart)
st.caption("Lower and Upper show the 95% confidence interval.")
st.dataframe(future.round(2))
