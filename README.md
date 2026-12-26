# Food and Beverages CPI Forecast

Forecasts India's monthly Consumer Price Index for food and beverages (base year 2012 = 100) using MOSPI data.

## Method
- Cleaned the data and averaged it by month
- Checked stationarity (ADF test) and seasonality (decomposition, ACF)
- Compared monthly changes in Rural and Urban CPI
- Forecast with SARIMA (1,1,1)(1,1,1,12)
- Tested on the last 12 months using RMSE and MAE

## Finding
The paired t-test (p = 0.735) and Wilcoxon test (p = 0.778) found no significant difference between the mean monthly changes in Rural and Urban CPI.

## Tools
Python, pandas, statsmodels, Streamlit

## Run locally
    pip install -r requirements.txt
    streamlit run app.py
