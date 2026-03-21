# model.py
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

# ML models
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# Time Series models
import warnings
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

# -------------------------
# Paths
# -------------------------
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATHS = {
    "linear_regression": MODELS_DIR / "linear_regression.joblib",
    "decision_tree": MODELS_DIR / "decision_tree.joblib",
    "random_forest": MODELS_DIR / "random_forest.joblib",
    "arima": MODELS_DIR / "arima.joblib",
    "sarima": MODELS_DIR / "sarima.joblib",
    "scaler": MODELS_DIR / "scaler.joblib",
}

# -------------------------
# Feature Configuration
# -------------------------
FEATURE_COLUMNS = [
    "hour",
    "day",
    "month",
    "distance",
    "surge",
    "pickup_encoded",
    "dropoff_encoded",
    "vehicle_type_encoded",
]

TARGET_COLUMN = "fare"

# -------------------------
# Feature Engineering
# -------------------------
def extract_features(data: dict) -> np.ndarray:
    """
    Extract features in the exact order used during training.
    """
    try:
        features = [data[col] for col in FEATURE_COLUMNS]
    except KeyError as e:
        raise KeyError(f"Missing feature for prediction: {e}")

    return np.array(features, dtype=float).reshape(1, -1)

# -------------------------
# Save / Load
# -------------------------
def save_model(model, name: str):
    if name not in MODEL_PATHS:
        raise KeyError(f"Unknown model name: {name}")

    joblib.dump(model, MODEL_PATHS[name], compress=("gzip", 9))


def load_model(name: str):
    if name not in MODEL_PATHS:
        raise KeyError(f"Unknown model name: {name}")

    path = MODEL_PATHS[name]
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    return joblib.load(path)

# -------------------------
# ML Model Training
# -------------------------
def train_supervised_models(train_df: pd.DataFrame):
    """
    Train regression models using configured feature columns.
    """
    X = train_df[FEATURE_COLUMNS]
    y = train_df[TARGET_COLUMN]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    models = {
        "linear_regression": LinearRegression(),
        "decision_tree": DecisionTreeRegressor(random_state=42),
        "random_forest": RandomForestRegressor(n_estimators=100, random_state=42),
    }

    for name, model in models.items():
        model.fit(X_scaled, y)
        save_model(model, name)
        print(f"[INFO] Trained and saved {name} -> {MODEL_PATHS[name].name}")

    save_model(scaler, "scaler")
    print(f"[INFO] Scaler saved -> {MODEL_PATHS['scaler'].name}")

# -------------------------
# Time Series Training
# -------------------------
def train_time_series_models(df: pd.DataFrame):
    """
    Assumes df has columns: 'timestamp' (datetime), 'fare'
    Uses hourly resampling for consistent ARIMA/SARIMA training.
    """
    ts = (
        df[["timestamp", "fare"]]
        .copy()
        .sort_values("timestamp")
        .set_index("timestamp")["fare"]
        .resample("h")
        .mean()
        .dropna()
        .asfreq("h")
    )

    # ARIMA model
    arima_model = ARIMA(ts, order=(2, 1, 2)).fit()
    save_model(arima_model, "arima")
    print(f"[INFO] Trained and saved ARIMA model -> {MODEL_PATHS['arima'].name}")

    # SARIMA model
    sarima_model = SARIMAX(
        ts,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 24),  # 24 for hourly daily seasonality
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False)

    save_model(sarima_model, "sarima")
    print(f"[INFO] Trained and saved SARIMA model -> {MODEL_PATHS['sarima'].name}")

# -------------------------
# Supervised Prediction
# -------------------------
def predict_fare(data: dict, model_name="random_forest") -> float:
    model = load_model(model_name)
    scaler = load_model("scaler")
    features = extract_features(data)

    if features.shape[1] != scaler.mean_.shape[0]:
        raise ValueError(
            f"Feature mismatch: model expects {scaler.mean_.shape[0]} features, "
            f"but received {features.shape[1]}"
        )

    features_scaled = scaler.transform(features)
    predicted_usd = float(model.predict(features_scaled)[0])

    return predicted_usd

# -------------------------
# Time Series Forecasting
# -------------------------
def forecast_next_fare(model_name="arima", steps=1) -> float:
    model = load_model(model_name)
    forecast = model.forecast(steps=steps)

    if hasattr(forecast, "iloc"):
        return float(forecast.iloc[-1])
    return float(forecast[-1])

# -------------------------
# Evaluation
# -------------------------
def evaluate_model(
    X_test: pd.DataFrame,
    y_true: pd.Series,
    model_name="random_forest",
):
    model = load_model(model_name)
    scaler = load_model("scaler")

    X_test_scaled = scaler.transform(X_test[FEATURE_COLUMNS])
    y_pred = model.predict(X_test_scaled)

    mse = mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    print(f"[EVAL] {model_name} -> MSE: {mse:.2f}, R²: {r2:.2f}")
    return mse, r2