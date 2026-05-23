import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ==================== PAGE CONFIG ====================
st.set_page_config(
    page_title="WattForecast AI | Energy Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==================== CUSTOM CSS ====================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main-header {
        font-size: 2.4rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 0.3rem;
        letter-spacing: -0.5px;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #64748b;
        margin-bottom: 1.5rem;
        font-weight: 400;
    }

    .metric-box {
        background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%);
        padding: 1.2rem;
        border-radius: 12px;
        color: white;
        text-align: center;
    }
    .metric-box h3 { margin: 0; font-size: 1.6rem; font-weight: 700; }
    .metric-box p { margin: 0; font-size: 0.85rem; opacity: 0.95; }

    .metric-blue {
        background: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%);
    }
    .metric-green {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
    }
    .metric-purple {
        background: linear-gradient(135deg, #8b5cf6 0%, #6d28d9 100%);
    }
    .metric-red {
        background: linear-gradient(135deg, #ef4444 0%, #b91c1c 100%);
    }

    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background-color: #f1f5f9;
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
        font-weight: 500;
        color: #475569;
    }
    .stTabs [aria-selected="true"] {
        background-color: #0f172a !important;
        color: white !important;
    }

    .model-card {
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }

    .winner-badge {
        background: linear-gradient(135deg, #fbbf24 0%, #f59e0b 100%);
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        display: inline-block;
        margin-left: 8px;
    }

    .sidebar-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: #0f172a;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #e2e8f0;
    }
</style>
""", unsafe_allow_html=True)

# ==================== LOAD ASSETS ====================
@st.cache_data
def load_processed_data():
    if os.path.exists("outputs/processed_data.csv"):
        df = pd.read_csv("outputs/processed_data.csv", parse_dates=["datetime"], index_col="datetime")
        return df
    return None

@st.cache_data
def load_predictions():
    if os.path.exists("outputs/test_predictions.csv"):
        df = pd.read_csv("outputs/test_predictions.csv", parse_dates=["datetime"], index_col="datetime")
        return df
    return None

@st.cache_data
def load_metrics():
    if os.path.exists("outputs/model_comparison_metrics.csv"):
        return pd.read_csv("outputs/model_comparison_metrics.csv")
    return None

@st.cache_resource
def load_models():
    models = {}
    if os.path.exists("models/arima_model.pkl"):
        models["arima"] = joblib.load("models/arima_model.pkl")
    if os.path.exists("models/prophet_model.pkl"):
        models["prophet"] = joblib.load("models/prophet_model.pkl")
    if os.path.exists("models/xgb_model.pkl"):
        models["xgb"] = joblib.load("models/xgb_model.pkl")
    if os.path.exists("models/scaler.pkl"):
        models["scaler"] = joblib.load("models/scaler.pkl")
    if os.path.exists("models/feature_cols.pkl"):
        models["feature_cols"] = joblib.load("models/feature_cols.pkl")
    return models

df = load_processed_data()
pred_df = load_predictions()
metrics_df = load_metrics()
models = load_models()

# ==================== HEADER ====================
c1, c2 = st.columns([6, 1])
with c1:
    st.markdown('<p class="main-header">⚡ WattForecast AI</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Household Energy Consumption Forecasting & Time Series Intelligence</p>', unsafe_allow_html=True)
with c2:
    st.image("https://cdn-icons-png.flaticon.com/512/3105/3105807.png", width=75)

# ==================== SIDEBAR ====================
with st.sidebar:
    st.markdown('<p class="sidebar-title">⚙️ Control Panel</p>', unsafe_allow_html=True)

    if df is None or pred_df is None:
        st.error("❌ Model outputs not found. Run `python train_models.py` first.")
    else:
        st.success("✅ Models Ready")
        st.info("🔋 Dataset: Household Power Consumption")

    st.markdown("---")
    st.markdown("### 📊 Dashboard")
    st.markdown("""
    - **Overview** — Dataset stats & KPIs
    - **EDA** — Temporal patterns & seasonality
    - **Models** — ARIMA vs Prophet vs XGBoost
    - **Forecast** — Actual vs predicted plots
    - **Predict** — Single-point energy forecast
    """)

    st.markdown("---")
    st.markdown("### 💡 Insights")
    st.markdown("""
    <div style="font-size: 0.85rem; color: #64748b;">
    • Evening peak usage is the strongest pattern<br>
    • Weekend consumption drops 12–18%<br>
    • XGBoost typically outperforms on short-term horizons
    </div>
    """, unsafe_allow_html=True)

if df is None:
    st.stop()

# ==================== TABS ====================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview", "🔍 EDA", "🏆 Models", "📈 Forecast", "🔮 Predict"
])

# ==================== TAB 1: OVERVIEW ====================
with tab1:
    st.markdown("### Energy Consumption at a Glance")

    total_records = len(df)
    avg_power = df["Global_active_power"].mean()
    peak_power = df["Global_active_power"].max()
    min_power = df["Global_active_power"].min()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="metric-box metric-blue">
            <h3>{total_records:,}</h3>
            <p>Hourly Records</p>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-box metric-green">
            <h3>{avg_power:.2f}</h3>
            <p>Avg Power (kW)</p>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="metric-box metric-purple">
            <h3>{peak_power:.2f}</h3>
            <p>Peak Power (kW)</p>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class="metric-box metric-red">
            <h3>{min_power:.2f}</h3>
            <p>Min Power (kW)</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Time range
    st.markdown(f"**Data Range:** {df.index.min().strftime('%Y-%m-%d')} → {df.index.max().strftime('%Y-%m-%d')}")

    # Daily average trend
    daily_avg = df["Global_active_power"].resample("D").mean().reset_index()
    fig_trend = px.line(
        daily_avg, x="datetime", y="Global_active_power",
        title="Daily Average Energy Consumption Trend",
        template="plotly_white", labels={"Global_active_power": "Power (kW)", "datetime": "Date"}
    )
    fig_trend.update_traces(line_color="#f59e0b", line_width=2)
    fig_trend.update_layout(height=400)
    st.plotly_chart(fig_trend, use_container_width=True)

# ==================== TAB 2: EDA ====================
with tab2:
    st.markdown("### Temporal Patterns & Seasonality")

    c1, c2 = st.columns(2)
    with c1:
        hourly_avg = df.groupby("hour")["Global_active_power"].mean().reset_index()
        fig_hour = px.bar(
            hourly_avg, x="hour", y="Global_active_power",
            title="Average Consumption by Hour of Day",
            template="plotly_white", color="Global_active_power",
            color_continuous_scale="YlOrRd",
            labels={"Global_active_power": "Avg Power (kW)", "hour": "Hour"}
        )
        fig_hour.update_layout(height=350)
        st.plotly_chart(fig_hour, use_container_width=True)

    with c2:
        dow_avg = df.groupby("day_of_week")["Global_active_power"].mean().reset_index()
        dow_avg["day_name"] = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        fig_dow = px.bar(
            dow_avg, x="day_name", y="Global_active_power",
            title="Average Consumption by Day of Week",
            template="plotly_white", color="Global_active_power",
            color_continuous_scale="Blues",
            labels={"Global_active_power": "Avg Power (kW)", "day_name": "Day"}
        )
        fig_dow.update_layout(height=350)
        st.plotly_chart(fig_dow, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        monthly_avg = df.groupby("month")["Global_active_power"].mean().reset_index()
        monthly_avg["month_name"] = pd.to_datetime(monthly_avg["month"], format="%m").dt.strftime("%b")
        fig_month = px.line(
            monthly_avg, x="month_name", y="Global_active_power", markers=True,
            title="Average Consumption by Month",
            template="plotly_white", labels={"Global_active_power": "Avg Power (kW)"}
        )
        fig_month.update_traces(line_color="#3b82f6", marker_size=8)
        fig_month.update_layout(height=350)
        st.plotly_chart(fig_month, use_container_width=True)

    with c4:
        weekend_avg = df.groupby("is_weekend")["Global_active_power"].mean().reset_index()
        weekend_avg["type"] = weekend_avg["is_weekend"].map({0: "Weekday", 1: "Weekend"})
        fig_wk = px.pie(
            weekend_avg, values="Global_active_power", names="type",
            title="Weekday vs Weekend Share", hole=0.4,
            color_discrete_sequence=["#3b82f6", "#f59e0b"],
            template="plotly_white"
        )
        fig_wk.update_layout(height=350)
        st.plotly_chart(fig_wk, use_container_width=True)

    # Heatmap: hour vs day of week
    st.markdown("#### Hourly × Day of Week Heatmap")
    heatmap_data = df.groupby(["day_of_week", "hour"])["Global_active_power"].mean().unstack()
    heatmap_data.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    fig_heat = px.imshow(
        heatmap_data, aspect="auto", color_continuous_scale="YlOrRd",
        title="Energy Consumption Heatmap (Day × Hour)", template="plotly_white"
    )
    fig_heat.update_layout(height=400)
    st.plotly_chart(fig_heat, use_container_width=True)

# ==================== TAB 3: MODEL COMPARISON ====================
with tab3:
    st.markdown("### 🏆 Model Performance Comparison")

    if metrics_df is not None:
        # Highlight winner
        best_mae_idx = metrics_df["mae"].idxmin()
        best_rmse_idx = metrics_df["rmse"].idxmin()

        st.dataframe(metrics_df.style.highlight_min(subset=["mae", "rmse"], color="#dcfce7"), use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            fig_mae = px.bar(
                metrics_df, x="model", y="mae", color="model",
                title="MAE Comparison (Lower = Better)", template="plotly_white",
                color_discrete_sequence=["#ef4444", "#3b82f6", "#10b981"]
            )
            fig_mae.update_layout(height=350, showlegend=False)
            st.plotly_chart(fig_mae, use_container_width=True)

        with c2:
            fig_rmse = px.bar(
                metrics_df, x="model", y="rmse", color="model",
                title="RMSE Comparison (Lower = Better)", template="plotly_white",
                color_discrete_sequence=["#ef4444", "#3b82f6", "#10b981"]
            )
            fig_rmse.update_layout(height=350, showlegend=False)
            st.plotly_chart(fig_rmse, use_container_width=True)

        # Model descriptions
        st.markdown("### Model Details")

        col_a, col_b, col_c = st.columns(3)
        with col_a:
            badge = '<span class="winner-badge">BEST MAE</span>' if best_mae_idx == 0 else ""
            st.markdown(f"""
            <div class="model-card">
                <h4>📈 ARIMA {badge}</h4>
                <p style="color:#64748b; font-size:0.9rem;">
                Auto-regressive Integrated Moving Average. Best for capturing linear trends and seasonality in univariate series.
                </p>
                <p><b>MAE:</b> {metrics_df.iloc[0]['mae']:.4f}</p>
                <p><b>RMSE:</b> {metrics_df.iloc[0]['rmse']:.4f}</p>
            </div>
            """, unsafe_allow_html=True)

        with col_b:
            badge = '<span class="winner-badge">BEST MAE</span>' if best_mae_idx == 1 else ""
            st.markdown(f"""
            <div class="model-card">
                <h4>🔮 Prophet {badge}</h4>
                <p style="color:#64748b; font-size:0.9rem;">
                Facebook Prophet with additive regressors. Handles holidays, yearly/weekly/daily seasonality automatically.
                </p>
                <p><b>MAE:</b> {metrics_df.iloc[1]['mae']:.4f}</p>
                <p><b>RMSE:</b> {metrics_df.iloc[1]['rmse']:.4f}</p>
            </div>
            """, unsafe_allow_html=True)

        with col_c:
            badge = '<span class="winner-badge">BEST MAE</span>' if best_mae_idx == 2 else ""
            st.markdown(f"""
            <div class="model-card">
                <h4>🌲 XGBoost {badge}</h4>
                <p style="color:#64748b; font-size:0.9rem;">
                Gradient boosting with time-based feature engineering. Excels at capturing non-linear patterns and lag dependencies.
                </p>
                <p><b>MAE:</b> {metrics_df.iloc[2]['mae']:.4f}</p>
                <p><b>RMSE:</b> {metrics_df.iloc[2]['rmse']:.4f}</p>
            </div>
            """, unsafe_allow_html=True)

        if os.path.exists("outputs/xgb_feature_importance.png"):
            st.markdown("### XGBoost Feature Importance")
            st.image("outputs/xgb_feature_importance.png", use_container_width=True)

        if os.path.exists("outputs/prophet_components.png"):
            st.markdown("### Prophet Decomposition")
            st.image("outputs/prophet_components.png", use_container_width=True)
    else:
        st.warning("Run `python train_models.py` to generate model comparison metrics.")

# ==================== TAB 4: FORECAST VISUALIZATION ====================
with tab4:
    st.markdown("### 📈 Actual vs Forecasted Energy Usage")

    if pred_df is not None:
        # Model selector
        selected_models = st.multiselect(
            "Select models to display",
            options=["ARIMA", "Prophet", "XGBoost"],
            default=["ARIMA", "Prophet", "XGBoost"]
        )

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=pred_df.index, y=pred_df["Global_active_power"],
            mode="lines", name="Actual",
            line=dict(color="black", width=2)
        ))

        colors = {"ARIMA": "#ef4444", "Prophet": "#3b82f6", "XGBoost": "#10b981"}
        for m in selected_models:
            if m in pred_df.columns:
                fig.add_trace(go.Scatter(
                    x=pred_df.index, y=pred_df[m],
                    mode="lines", name=m,
                    line=dict(color=colors.get(m, "#888"), width=2),
                    opacity=0.8
                ))

        fig.update_layout(
            title="Test Set Forecast Comparison",
            xaxis_title="Date",
            yaxis_title="Global Active Power (kW)",
            template="plotly_white",
            height=500,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig, use_container_width=True)

        # Residuals
        st.markdown("### Residual Analysis")
        res_col1, res_col2 = st.columns(2)

        for idx, m in enumerate(selected_models):
            if m in pred_df.columns:
                residuals = pred_df["Global_active_power"] - pred_df[m]
                with [res_col1, res_col2][idx % 2]:
                    fig_res = px.histogram(
                        residuals, nbins=50,
                        title=f"{m} Residual Distribution",
                        template="plotly_white",
                        color_discrete_sequence=[colors.get(m, "#888")]
                    )
                    fig_res.update_layout(height=300)
                    st.plotly_chart(fig_res, use_container_width=True)
    else:
        st.info("Run training to view forecast plots.")

# ==================== TAB 5: PREDICT ====================
with tab5:
    st.markdown("### 🔮 Single-Point Energy Forecast")
    st.markdown("Enter temporal features to predict energy consumption using the trained XGBoost model.")

    if "xgb" in models and "scaler" in models and "feature_cols" in models:
        col1, col2, col3 = st.columns(3)
        with col1:
            p_hour = st.slider("Hour", 0, 23, 12)
            p_dow = st.selectbox("Day of Week", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
            p_month = st.selectbox("Month", list(range(1, 13)), index=0)
        with col2:
            p_quarter = (p_month - 1) // 3 + 1
            p_year = st.number_input("Year", 2006, 2030, 2010)
            p_is_weekend = 1 if p_dow in ["Sat", "Sun"] else 0
        with col3:
            p_lag1 = st.number_input("Lag 1h (kW)", 0.0, 15.0, 1.5, step=0.1)
            p_lag24 = st.number_input("Lag 24h (kW)", 0.0, 15.0, 1.4, step=0.1)
            p_lag7d = st.number_input("Lag 7d (kW)", 0.0, 15.0, 1.3, step=0.1)

        p_doy = pd.Timestamp(year=p_year, month=p_month, day=15).dayofyear
        p_week = pd.Timestamp(year=p_year, month=p_month, day=15).week
        p_rolling24 = p_lag1  # approximation
        p_rollingstd = 0.2
        p_rolling7d = p_lag7d  # approximation

        dow_map = {"Mon": 0, "Tue": 1, "Wed": 2, "Thu": 3, "Fri": 4, "Sat": 5, "Sun": 6}

        input_dict = {
            "hour": p_hour,
            "day_of_week": dow_map[p_dow],
            "month": p_month,
            "quarter": p_quarter,
            "year": p_year,
            "day_of_year": p_doy,
            "week_of_year": p_week,
            "is_weekend": p_is_weekend,
            "lag_1h": p_lag1,
            "lag_24h": p_lag24,
            "lag_7d": p_lag7d,
            "rolling_mean_24h": p_rolling24,
            "rolling_std_24h": p_rollingstd,
            "rolling_mean_7d": p_rolling7d,
        }

        feature_cols = models["feature_cols"]
        input_df = pd.DataFrame([input_dict])[feature_cols]
        input_scaled = models["scaler"].transform(input_df)

        if st.button("⚡ Predict Consumption", type="primary", use_container_width=True):
            pred = models["xgb"].predict(input_scaled)[0]

            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=pred,
                number={"suffix": " kW", "font": {"size": 36, "color": "#0f172a"}},
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": "Predicted Power Consumption", "font": {"size": 16}},
                gauge={
                    "axis": {"range": [0, 10]},
                    "bar": {"color": "#f59e0b"},
                    "steps": [
                        {"range": [0, 2], "color": "#dcfce7"},
                        {"range": [2, 5], "color": "#fef3c7"},
                        {"range": [5, 10], "color": "#fee2e2"},
                    ],
                },
            ))
            fig_gauge.update_layout(height=280)
            st.plotly_chart(fig_gauge, use_container_width=True)

            if pred < 2:
                st.success("✅ Low consumption period — optimal for maintenance scheduling.")
            elif pred < 5:
                st.info("ℹ️ Moderate load — standard grid operations.")
            else:
                st.warning("⚠️ High consumption predicted — consider demand response measures.")
    else:
        st.error("XGBoost model files not found. Run `python train_models.py` first.")

# ==================== FOOTER ====================
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #94a3b8; font-size: 0.85rem; padding: 1rem 0;">
    <p>WattForecast AI v1.0 | Time Series Forecasting Dashboard | © 2026</p>
</div>
""", unsafe_allow_html=True)
