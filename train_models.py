import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
from prophet import Prophet
from pmdarima import auto_arima

warnings.filterwarnings("ignore")

# ==================== CONFIG ====================
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

DATA_PATH = "data/household_power_consumption.txt"
RANDOM_STATE = 42

# ==================== LOAD & CLEAN DATA ====================
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset not found at {DATA_PATH}\n\n"
        "Download from: https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption\n"
        "Place 'household_power_consumption.txt' inside the data/ folder."
    )

print("Loading dataset... This may take a moment.")
df = pd.read_csv(
    DATA_PATH,
    sep=";",
    parse_dates={"datetime": ["Date", "Time"]},
    infer_datetime_format=True,
    na_values=["?"],
    low_memory=False,
)

df.set_index("datetime", inplace=True)
df = df.astype("float32")

# Target: Global_active_power
# Resample to hourly mean to reduce size and noise
df_hourly = df["Global_active_power"].resample("H").mean().to_frame("Global_active_power")
df_hourly.dropna(inplace=True)

print(f"Dataset loaded. Shape after hourly resampling: {df_hourly.shape}")
print(df_hourly.head())

# ==================== FEATURE ENGINEERING ====================
def create_features(data):
    df_feat = data.copy()
    df_feat["hour"] = df_feat.index.hour
    df_feat["day_of_week"] = df_feat.index.dayofweek
    df_feat["month"] = df_feat.index.month
    df_feat["quarter"] = df_feat.index.quarter
    df_feat["year"] = df_feat.index.year
    df_feat["day_of_year"] = df_feat.index.dayofyear
    df_feat["week_of_year"] = df_feat.index.isocalendar().week.astype(int)
    df_feat["is_weekend"] = (df_feat.index.dayofweek >= 5).astype(int)

    # Lag features
    df_feat["lag_1h"] = df_feat["Global_active_power"].shift(1)
    df_feat["lag_24h"] = df_feat["Global_active_power"].shift(24)
    df_feat["lag_7d"] = df_feat["Global_active_power"].shift(24 * 7)

    # Rolling statistics
    df_feat["rolling_mean_24h"] = df_feat["Global_active_power"].rolling(window=24).mean()
    df_feat["rolling_std_24h"] = df_feat["Global_active_power"].rolling(window=24).std()
    df_feat["rolling_mean_7d"] = df_feat["Global_active_power"].rolling(window=24 * 7).mean()

    df_feat.dropna(inplace=True)
    return df_feat

df_features = create_features(df_hourly)
print(f"Features engineered. Shape: {df_features.shape}")

# ==================== TRAIN / TEST SPLIT ====================
# Use last 7 days as test set
test_size = 24 * 7  # 7 days of hourly data
split_idx = len(df_features) - test_size

train = df_features.iloc[:split_idx]
test = df_features.iloc[split_idx:]

print(f"Train: {train.shape}, Test: {test.shape}")

# ==================== HELPER: EVALUATION ====================
def evaluate_model(y_true, y_pred, model_name):
    # Drop any NaN alignments
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true_clean = y_true[mask]
    y_pred_clean = y_pred[mask]

    if len(y_true_clean) == 0:
        print(f"\n{model_name} — No valid predictions after NaN removal.")
        return {"model": model_name, "mae": np.nan, "rmse": np.nan}

    mae = mean_absolute_error(y_true_clean, y_pred_clean)
    rmse = np.sqrt(mean_squared_error(y_true_clean, y_pred_clean))
    print(f"\n{model_name} — MAE: {mae:.4f}, RMSE: {rmse:.4f}")
    return {"model": model_name, "mae": mae, "rmse": rmse}

results = []

# ==================== MODEL 1: ARIMA (auto_arima) ====================
print("\n================ Training ARIMA ================")

# Use only target column for ARIMA
arima_train = train["Global_active_power"]

# Fit auto_arima on a sample to keep training fast
sample_size = min(5000, len(arima_train))
arima_sample = arima_train.iloc[-sample_size:]

arima_model = auto_arima(
    arima_sample,
    seasonal=False,
    start_p=1, start_q=1,
    max_p=3, max_q=3,
    d=None,
    trace=True,
    error_action="ignore",
    suppress_warnings=True,
    stepwise=True,
)

arima_pred = arima_model.predict(n_periods=len(test))

# FIX: Handle NaN predictions from ARIMA
if np.isnan(arima_pred).any():
    nan_count = np.isnan(arima_pred).sum()
    print(f"Warning: ARIMA produced {nan_count} NaN predictions. Filling with forward-fill.")
    arima_pred = pd.Series(arima_pred, index=test.index)
    arima_pred = arima_pred.ffill().bfill()
    arima_pred = arima_pred.values
else:
    arima_pred = pd.Series(arima_pred, index=test.index)

arima_pred = np.asarray(arima_pred)

results.append(evaluate_model(test["Global_active_power"].values, arima_pred, "ARIMA"))

joblib.dump(arima_model, "models/arima_model.pkl")

# ==================== MODEL 2: PROPHET ====================
print("\n================ Training Prophet ================")

# Prophet requires 'ds' and 'y'
prophet_train = train.reset_index()[["datetime", "Global_active_power", "hour", "day_of_week", "is_weekend"]]
prophet_train.columns = ["ds", "y", "hour", "day_of_week", "is_weekend"]

prophet_test = test.reset_index()[["datetime", "Global_active_power", "hour", "day_of_week", "is_weekend"]]
prophet_test.columns = ["ds", "y", "hour", "day_of_week", "is_weekend"]

prophet_model = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=True,
    daily_seasonality=True,
    interval_width=0.95,
)

# Add regressors
prophet_model.add_regressor("hour")
prophet_model.add_regressor("day_of_week")
prophet_model.add_regressor("is_weekend")

prophet_model.fit(prophet_train)

# Predict
future = prophet_test[["ds", "hour", "day_of_week", "is_weekend"]]
prophet_forecast = prophet_model.predict(future)
prophet_pred = prophet_forecast["yhat"].values

# FIX: Handle any NaN in Prophet predictions
if np.isnan(prophet_pred).any():
    prophet_pred = pd.Series(prophet_pred).ffill().bfill().values

results.append(evaluate_model(test["Global_active_power"].values, prophet_pred, "Prophet"))

joblib.dump(prophet_model, "models/prophet_model.pkl")

# Save Prophet components plot
fig_comp = prophet_model.plot_components(prophet_forecast)
plt.savefig("outputs/prophet_components.png", dpi=150, bbox_inches="tight")
plt.close()

# ==================== MODEL 3: XGBOOST ====================
print("\n================ Training XGBoost ================")

feature_cols = [
    "hour", "day_of_week", "month", "quarter", "year",
    "day_of_year", "week_of_year", "is_weekend",
    "lag_1h", "lag_24h", "lag_7d",
    "rolling_mean_24h", "rolling_std_24h", "rolling_mean_7d",
]

X_train = train[feature_cols]
y_train = train["Global_active_power"]
X_test = test[feature_cols]
y_test = test["Global_active_power"]

# Scale features for stability
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

xgb_model = xgb.XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=RANDOM_STATE,
    early_stopping_rounds=50,
    eval_metric="rmse",
)

xgb_model.fit(
    X_train_scaled, y_train,
    eval_set=[(X_test_scaled, y_test)],
    verbose=False,
)

xgb_pred = xgb_model.predict(X_test_scaled)

# FIX: Handle any NaN in XGBoost predictions (rare but safe)
if np.isnan(xgb_pred).any():
    xgb_pred = pd.Series(xgb_pred).ffill().bfill().values

results.append(evaluate_model(y_test.values, xgb_pred, "XGBoost"))

joblib.dump(xgb_model, "models/xgb_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(feature_cols, "models/feature_cols.pkl")

# Feature importance
fig_imp, ax = plt.subplots(figsize=(10, 6))
xgb.plot_importance(xgb_model, ax=ax, max_num_features=10, importance_type="gain")
plt.title("XGBoost Feature Importance")
plt.tight_layout()
plt.savefig("outputs/xgb_feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()

# ==================== SAVE RESULTS & PLOTS ====================
results_df = pd.DataFrame(results)
results_df.to_csv("outputs/model_comparison_metrics.csv", index=False)
print("\n================ MODEL COMPARISON ================")
print(results_df)

# Comparison bar chart
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.barplot(data=results_df, x="model", y="mae", palette="viridis", ax=axes[0])
axes[0].set_title("Mean Absolute Error (MAE) — Lower is Better")
axes[0].set_ylabel("MAE (kW)")

sns.barplot(data=results_df, x="model", y="rmse", palette="magma", ax=axes[1])
axes[1].set_title("Root Mean Squared Error (RMSE) — Lower is Better")
axes[1].set_ylabel("RMSE (kW)")

plt.suptitle("Model Performance Comparison", fontsize=16, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()

# Actual vs Forecasted plot
plt.figure(figsize=(16, 8))
plt.plot(test.index, test["Global_active_power"], label="Actual", color="black", linewidth=2)
plt.plot(test.index, arima_pred, label="ARIMA", alpha=0.8)
plt.plot(test.index, prophet_pred, label="Prophet", alpha=0.8)
plt.plot(test.index, xgb_pred, label="XGBoost", alpha=0.8)
plt.title("Actual vs Forecasted Energy Consumption (Test Set)", fontsize=16)
plt.xlabel("Date")
plt.ylabel("Global Active Power (kilowatts)")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/forecast_comparison.png", dpi=150, bbox_inches="tight")
plt.close()

# Save test set for dashboard
test_actual = test[["Global_active_power"]].copy()
test_actual["ARIMA"] = arima_pred
test_actual["Prophet"] = prophet_pred
test_actual["XGBoost"] = xgb_pred
test_actual.to_csv("outputs/test_predictions.csv")

# Save full dataset with features for EDA
df_features.to_csv("outputs/processed_data.csv")

print("\n✅ All models trained and outputs saved to outputs/ and models/")