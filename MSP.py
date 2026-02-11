import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error
from lightgbm import LGBMRegressor

st.set_page_config(page_title="Microsoft Time Series Forecast", layout="wide")

st.title("Microsoft Stock Forecasting (2016–2026)")
st.markdown("Сравнение ARIMA и LightGBM для прогнозирования цены закрытия.")

# =========================
# Загрузка данных
# =========================

@st.cache_data
def load_data():
    df = pd.read_csv("microsoft_stock_prices_2016_2026_refined.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").set_index("Date")
    return df

df = load_data()

st.subheader("Исходные данные")
st.write(df.head())

# =========================
# График цены
# =========================

st.subheader("Динамика цены Close")

fig, ax = plt.subplots(figsize=(12,5))
ax.plot(df["Close"])
ax.set_title("Microsoft Close Price")
st.pyplot(fig)

# =========================
# ARIMA
# =========================

st.header("ARIMA (log_return)")

df_arima = df.copy()
df_arima["log_return"] = np.log(df_arima["Close"] / df_arima["Close"].shift(1))
df_arima = df_arima.dropna()

y = df_arima["log_return"]

model_arima = ARIMA(y, order=(1,0,1))
res_arima = model_arima.fit()

forecast_steps = 7
forecast = res_arima.get_forecast(steps=forecast_steps)
future_lr = forecast.predicted_mean

last_close = df_arima["Close"].iloc[-1]

future_close = []
prev = last_close

for lr in future_lr:
    prev = prev * float(np.exp(lr))
    future_close.append(prev)

future_index = pd.date_range(
    start=df_arima.index[-1] + pd.offsets.BDay(1),
    periods=forecast_steps,
    freq="B"
)

future_close = pd.Series(future_close, index=future_index)

st.write("7-day ARIMA forecast:")
st.write(future_close)

fig2, ax2 = plt.subplots(figsize=(12,5))
ax2.plot(df_arima["Close"].iloc[-200:], label="Close (last 200 days)")
ax2.plot(future_close, label="ARIMA forecast")
ax2.legend()
st.pyplot(fig2)

# =========================
# LightGBM
# =========================

st.header("LightGBM")

df_ml = df.copy()

for lag in range(1, 21):
    df_ml[f"lag_{lag}"] = df_ml["Close"].shift(lag)

df_ml["rolling_mean_7"] = df_ml["Close"].rolling(7).mean()
df_ml["rolling_std_7"] = df_ml["Close"].rolling(7).std()

df_ml = df_ml.dropna()

split = int(len(df_ml)*0.8)
train = df_ml.iloc[:split]
test = df_ml.iloc[split:]

X_train = train.drop(columns=["Close"])
y_train = train["Close"]

X_test = test.drop(columns=["Close"])
y_test = test["Close"]

model_lgb = LGBMRegressor(n_estimators=500, learning_rate=0.01)
model_lgb.fit(X_train, y_train)

y_pred = model_lgb.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

st.subheader("Метрики LightGBM")
st.write(f"MAE: {mae:.2f}")
st.write(f"RMSE: {rmse:.2f}")
st.write(f"MAPE: {mape:.2f}%")

fig3, ax3 = plt.subplots(figsize=(12,5))
ax3.plot(y_test.index, y_test.values, label="True")
ax3.plot(y_test.index, y_pred, label="LightGBM")
ax3.legend()
st.pyplot(fig3)

# =========================
# Финальные выводы
# =========================

st.header("Выводы")

st.markdown("""
- Цена Close является нестационарной.
- Log-returns стационарны и подходят для ARIMA.
- ARIMA даёт сглаженный прогноз с доверительным интервалом.
- LightGBM лучше улавливает форму движения цены.
- Финансовые ряды обладают высокой неопределённостью.
""")
