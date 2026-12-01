import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from modules.translations import t
from xgboost import XGBRegressor
from openai import OpenAI
import os

# =========================================================
# FEATURE ENGINEERING
# =========================================================

def build_features(df):
    out = df.copy()
    doy = out["date"].dt.dayofyear

    out["sin_doy"]   = np.sin(2 * np.pi * doy / 365)
    out["cos_doy"]   = np.cos(2 * np.pi * doy / 365)
    out["sin_month"] = np.sin(2 * np.pi * out["date"].dt.month / 12)
    out["cos_month"] = np.cos(2 * np.pi * out["date"].dt.month / 12)
    out["day_num"]   = (out["date"] - out["date"].min()).dt.days

    out["lag_1"]   = out["tavg"].shift(1)
    out["lag_7"]   = out["tavg"].shift(7)
    out["lag_365"] = out["tavg"].shift(365)

    return out.dropna()


FEATURE_COLS = [
    "sin_doy", "cos_doy",
    "sin_month", "cos_month",
    "day_num",
    "lag_1", "lag_7", "lag_365",
]


# =========================================================
# AI RECOMMENDATIONS
# =========================================================

def generate_recommendations(df, predictions):
    try:
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

        prompt = f"""
You are a precision agriculture AI system.

DATA:
- Avg future temp: {np.mean(predictions):.2f}
- Max future temp: {np.max(predictions):.2f}
- Temp trend: {predictions[-1] - predictions[0]:.2f}
- Avg rainfall: {df['prcp'].mean() if 'prcp' in df.columns else 'N/A'}

Generate 5 useful agriculture recommendations.
"""

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
        )

        text = response.choices[0].message.content
        lines = [
            line.strip("•- ").strip()
            for line in text.split("\n")
            if line.strip()
        ]
        return lines[:5]

    except Exception:
        return [
            "Increase irrigation monitoring due to rising temperatures.",
            "Use heat-resistant crop varieties.",
            "Monitor rainfall variability closely.",
            "Optimize sowing schedules based on forecast.",
            "Improve soil moisture retention practices.",
        ]


# =========================================================
# GDD FUNCTIONS
# =========================================================

def _gdd_series(df, base):
    mean_temp = (df["tmax"] + df["tmin"]) / 2
    return np.maximum(0, mean_temp - base)


def _frost_days(df):
    return int((df["tmin"] < 0).sum())


def _current_season_gdd(df, base=10):
    this_year = df[df["year"] == df["year"].max()]
    return float(_gdd_series(this_year, base).sum())


# =========================================================
# METRIC CARD
# =========================================================

def _metric_card(value, label, color="#028090", unit="", sub=""):
    st.markdown(
        f"""
        <div style="
            background:white;
            border-radius:12px;
            padding:18px 14px;
            text-align:center;
            box-shadow:0 2px 10px rgba(0,0,0,0.07);
            border-top:4px solid {color};
        ">
            <div style="font-size:1.9rem;font-weight:700;color:#1e293b;">
                {value}
                <span style="font-size:1rem;color:#64748b;">{unit}</span>
            </div>
            <div style="font-size:0.75rem;color:#64748b;margin-top:4px;
                        text-transform:uppercase;letter-spacing:0.5px;">
                {label}
            </div>
            <div style="font-size:0.7rem;color:#94a3b8;margin-top:2px;">
                {sub}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# ROLLING FORECAST
# =========================================================

def _rolling_forecast(model, df, future_dates):
    last_known  = df.set_index("date")["tavg"]
    predictions = []
    prev_temp   = float(last_known.iloc[-1])

    for future_date in future_dates:
        doy  = future_date.dayofyear
        dnum = (future_date - df["date"].min()).days

        # lag_7
        if len(predictions) >= 7:
            lag7 = predictions[-7]
        else:
            idx  = -1 * (7 - len(predictions))
            lag7 = float(last_known.iloc[idx]) if abs(idx) <= len(last_known) else prev_temp

        # lag_365 — same calendar day last year
        target_ly = future_date - pd.DateOffset(years=1)
        if target_ly in last_known.index:
            lag365 = float(last_known[target_ly])
        else:
            close = last_known.reindex(
                pd.date_range(
                    target_ly - pd.Timedelta(days=3),
                    target_ly + pd.Timedelta(days=3),
                )
            ).dropna()
            lag365 = float(close.mean()) if not close.empty else float(last_known.mean())

        row = pd.DataFrame([{
            "sin_doy":   np.sin(2 * np.pi * doy / 365),
            "cos_doy":   np.cos(2 * np.pi * doy / 365),
            "sin_month": np.sin(2 * np.pi * future_date.month / 12),
            "cos_month": np.cos(2 * np.pi * future_date.month / 12),
            "day_num":   dnum,
            "lag_1":     prev_temp,
            "lag_7":     lag7,
            "lag_365":   lag365,
        }])

        pred      = float(model.predict(row)[0])
        predictions.append(pred)
        prev_temp = pred

    return np.array(predictions)


# =========================================================
# MAIN RENDER
# =========================================================

def render(df, city, lat, lon, lang):

    # ── Prepare data ──────────────────────────────────────
    df = df.copy().reset_index()
    df.rename(columns={df.columns[0]: "date"}, inplace=True)
    df["date"]  = pd.to_datetime(df["date"])
    df["year"]  = df["date"].dt.year
    df["month"] = df["date"].dt.month

    # ── Feature engineering ───────────────────────────────
    feat_df = build_features(df)
    X = feat_df[FEATURE_COLS]
    y = feat_df["tavg"]

    # ── Check if we have enough data for lag_365 ──────────
    has_full_year = len(df) >= 370
    active_features = FEATURE_COLS if has_full_year else [
        f for f in FEATURE_COLS if f != "lag_365"
    ]

    if not has_full_year:
        feat_df = feat_df.drop(columns=["lag_365"], errors="ignore")
        X = feat_df[active_features]

    # ── Train XGBoost ─────────────────────────────────────
    model = XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )
    model.fit(X, y)

    # ── Rolling forecast ──────────────────────────────────
    future_dates = pd.date_range(
        start=df["date"].max() + pd.Timedelta(days=1),
        periods=30,
    )
    predictions = _rolling_forecast(model, df, future_dates)

    # ── KPI values ────────────────────────────────────────
    avg_temp_7d = round(df["tavg"].tail(7).mean(), 1)
    gdd_ytd     = int(_current_season_gdd(feat_df if "year" in feat_df.columns else df))
    total_rain  = round(df["prcp"].sum(), 0) if "prcp" in df.columns else 0
    frost_days  = _frost_days(df)

    # ── Header ────────────────────────────────────────────
    st.markdown(
        f"""
        <div style="
            background:linear-gradient(135deg,#1e6b2e,#4caf50);
            color:white;
            padding:18px 22px;
            border-radius:12px;
            margin-bottom:18px;
        ">
            <h2 style="margin:0;">🌾 {t('agriculture', lang)}</h2>
            <p style="margin:4px 0 0;">
                {t('city_label', lang)}: <strong>{city}</strong>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── KPI cards ─────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _metric_card(avg_temp_7d, t("current_temp", lang), "#028090", "°C", "7-day avg")
    with c2:
        _metric_card(gdd_ytd, t("gdd", lang), "#22c55e", " GDD", "base 10°C")
    with c3:
        _metric_card(total_rain, t("total_rain", lang), "#0ea5e9", " mm", "3-year total")
    with c4:
        _metric_card(frost_days, t("frost_days", lang), "#6366f1", " days", "tmin < 0°C")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Temperature forecast chart ────────────────────────
    st.subheader("📈 XGBoost Temperature Forecast")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["tavg"],
            mode="lines",
            name="Historical Temperature",
            line=dict(color="#f97316", width=3),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=future_dates,
            y=predictions,
            mode="lines",
            name="XGBoost Forecast",
            line=dict(color="#22c55e", width=3, dash="dash"),
        )
    )

    fig.update_layout(
        template="plotly_dark",
        height=450,
        margin=dict(l=20, r=20, t=40, b=20),
        xaxis_title="Date",
        yaxis_title="Temperature (°C)",
        hovermode="x unified",
        legend=dict(orientation="h", y=-0.2),
    )

    # Pass the figure object directly — never fig.to_html()
    st.plotly_chart(fig, use_container_width=True)

    # ── AI recommendations ────────────────────────────────
    st.subheader("🤖 AI Agriculture Recommendations")

    recs = generate_recommendations(df, predictions)
    for r in recs:
        st.success(r)

    # ── Model status ──────────────────────────────────────
    features_used = len(active_features)
    st.success(f"✅ Forecast model: XGBoost Active — {features_used} features, rolling 30-day forecast")