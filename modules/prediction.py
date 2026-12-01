import os
import pandas as pd
import numpy as np
import streamlit as st
import requests

from xgboost import XGBRegressor

# Optional Prophet
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except:
    PROPHET_AVAILABLE = False


# ─────────────────────────────────────────────
# 🔍 Anomaly Detection
# ─────────────────────────────────────────────
def detect_anomalies(df):

    mean = df["tavg"].mean()
    std = df["tavg"].std()

    df["anomaly"] = abs(df["tavg"] - mean) > (2 * std)

    return df


# ─────────────────────────────────────────────
# 🌐 Live Weather
# ─────────────────────────────────────────────
def get_live_weather(city):

    try:
        api_key = os.getenv("OPENWEATHER_API_KEY")
        if not api_key:
            return None

        url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"

        response = requests.get(url)

        if response.status_code != 200:
            return None

        data = response.json()

        return {
            "temp": data["main"]["temp"],
            "humidity": data["main"]["humidity"],
            "feels_like": data["main"]["feels_like"],
            "wind": data["wind"]["speed"],
            "pressure": data["main"]["pressure"],
            "condition": data["weather"][0]["description"],
            "icon": data["weather"][0]["icon"],
        }

    except:
        return None


# ─────────────────────────────────────────────
# 📊 MAIN RENDER
# ─────────────────────────────────────────────
def render(df, city="Unknown"):

    st.title("🤖 AI Climate Intelligence")

    # ─────────────────────────────────────────
    # 🧹 Prepare Data
    # ─────────────────────────────────────────
    df = df.copy()

    if "date" not in df.columns:
        df = df.reset_index()
        df.rename(columns={df.columns[0]: "date"}, inplace=True)

    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    df = df.dropna(subset=["date", "tavg"])

    if df.empty:
        st.error("No usable data.")
        return

    # ─────────────────────────────────────────
    # 🌐 LIVE WEATHER
    # ─────────────────────────────────────────
    st.subheader("🌐 Live Weather")

    live = get_live_weather(city)

    if live:

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("🌡 Temp", f"{live['temp']} °C")
        col2.metric("💧 Humidity", f"{live['humidity']} %")
        col3.metric("🌬 Wind", f"{live['wind']} m/s")
        col4.metric("🌡 Feels Like", f"{live['feels_like']} °C")

        st.write(f"🌥 Condition: {live['condition']}")

        icon_url = f"http://openweathermap.org/img/wn/{live['icon']}@2x.png"

        st.image(icon_url)

    else:
        st.warning("Live data unavailable.")

    # ─────────────────────────────────────────
    # 🧠 FEATURE ENGINEERING
    # ─────────────────────────────────────────
    df["temp_prev_1"] = df["tavg"].shift(1)
    df["temp_prev_2"] = df["tavg"].shift(2)
    df["temp_prev_3"] = df["tavg"].shift(3)

    df["rolling_7"] = df["tavg"].rolling(7).mean()

    df["month"] = df["date"].dt.month
    df["day_of_year"] = df["date"].dt.dayofyear

    df = df.dropna()

    # ─────────────────────────────────────────
    # 📈 XGBOOST FORECASTING
    # ─────────────────────────────────────────
    st.subheader("📈 Temperature Prediction (Next 30 Days)")

    feature_cols = [
        "temp_prev_1",
        "temp_prev_2",
        "temp_prev_3",
        "rolling_7",
        "month",
        "day_of_year"
    ]

    X = df[feature_cols]

    y = df["tavg"]

    model = XGBRegressor(
        n_estimators=500,
        learning_rate=0.03,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )

    model.fit(X, y)

    # ─────────────────────────────────────────
    # 🔮 Future Prediction
    # ─────────────────────────────────────────
    last_3 = list(df["tavg"].tail(3).values)

    predictions = []

    current_date = df["date"].max()

    rolling_vals = list(df["tavg"].tail(7).values)

    for i in range(30):

        future_date = current_date + pd.Timedelta(days=i+1)

        rolling_avg = np.mean(rolling_vals[-7:])

        features = np.array([[
            last_3[-1],
            last_3[-2],
            last_3[-3],
            rolling_avg,
            future_date.month,
            future_date.dayofyear
        ]])

        pred = model.predict(features)[0]

        predictions.append(pred)

        last_3.append(pred)

        rolling_vals.append(pred)

    # ─────────────────────────────────────────
    # 📅 Future Dates
    # ─────────────────────────────────────────
    future_dates = pd.date_range(
        start=df["date"].max() + pd.Timedelta(days=1),
        periods=30
    )

    pred_df = pd.DataFrame({
        "date": future_dates,
        "Predicted": predictions
    }).set_index("date")

    hist_df = df.set_index("date")[["tavg"]].rename(
        columns={"tavg": "Historical"}
    ).tail(90)

    st.line_chart(pd.concat([hist_df, pred_df]))

    # ─────────────────────────────────────────
    # ⚠️ ANOMALY DETECTION
    # ─────────────────────────────────────────
    st.subheader("⚠️ Anomaly Detection")

    df_anom = detect_anomalies(df.copy())

    anomalies = df_anom[df_anom["anomaly"] == True]

    if anomalies.empty:
        st.success("No anomalies detected.")

    else:
        st.write(anomalies[["date", "tavg"]])

    # ─────────────────────────────────────────
    # 📊 PROPHET FORECAST
    # ─────────────────────────────────────────
    st.subheader("📊 Advanced Forecast (Prophet)")

    if PROPHET_AVAILABLE:

        df_prophet = df[["date", "tavg"]].rename(
            columns={
                "date": "ds",
                "tavg": "y"
            }
        )

        model_p = Prophet()

        model_p.fit(df_prophet)

        future = model_p.make_future_dataframe(periods=30)

        forecast = model_p.predict(future)

        forecast_df = forecast.set_index("ds")[
            ["yhat", "yhat_lower", "yhat_upper"]
        ]

        st.line_chart(forecast_df)

    else:
        st.info("Install Prophet using: pip install prophet")

    # ─────────────────────────────────────────
    # 🔍 AI Insights
    # ─────────────────────────────────────────
    st.subheader("🔍 AI Insights")

    trend = (
        "📈 Increasing"
        if predictions[-1] > predictions[0]
        else "📉 Decreasing"
    )

    st.write(f"• Trend: {trend}")

    st.write(
        f"• Avg Predicted Temp: "
        f"{round(np.mean(predictions), 2)} °C"
    )

    st.write(
        f"• Highest Forecasted Temp: "
        f"{round(max(predictions), 2)} °C"
    )

    st.write(
        f"• Lowest Forecasted Temp: "
        f"{round(min(predictions), 2)} °C"
    )