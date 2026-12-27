from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
from xgboost import XGBRegressor

import pandas as pd
import json

app = FastAPI(
    title="DriftGuard API",
    description="Drift-Aware Electricity Demand Forecasting",
    version="1.0.0"
)

# File paths
BASE = Path(__file__).resolve().parent.parent
ARTIFACTS = BASE / "artifacts"

# Load features
features = json.loads(
    (ARTIFACTS / "features.json").read_text()
)

# Load trained models
models = {}

for strategy in ["static", "periodic", "adaptive"]:

    model = XGBRegressor()

    model.load_model(
        str(ARTIFACTS / f"{strategy}_xgboost.json")
    )

    models[strategy] = model


# Prediction request format
class PredictionRequest(BaseModel):

    strategy: str = "adaptive"
    features: dict[str, float]


# Home API
@app.get("/")
def home():

    return {
        "project": "DriftGuard",
        "status": "Running",
        "models_loaded": len(models)
    }


# Model comparison API
@app.get("/comparison")
def comparison():

    df = pd.read_csv(
        ARTIFACTS / "model_comparison.csv"
    )

    return df.to_dict(orient="records")


# Historical prediction API
@app.get("/history/{strategy}")
def history(strategy: str):

    if strategy not in ["adaptive", "periodic"]:
        raise HTTPException(400, "Invalid strategy")

    df = pd.read_csv(
        ARTIFACTS / f"{strategy}_predictions.csv"
    )

    return df.to_dict(orient="records")


# Retraining history API
@app.get("/retraining/{strategy}")
def retraining(strategy: str):

    if strategy not in ["adaptive", "periodic"]:
        raise HTTPException(400, "Invalid strategy")

    df = pd.read_csv(
        ARTIFACTS / f"{strategy}_retraining_history.csv"
    )

    return df.to_dict(orient="records")


# Electricity demand prediction API
@app.post("/predict")
def predict(request: PredictionRequest):

    if request.strategy not in models:
        raise HTTPException(400, "Invalid model")

    missing = set(features) - set(request.features)

    if missing:
        raise HTTPException(
            400,
            f"Missing features: {sorted(missing)}"
        )

    input_data = pd.DataFrame(
        [request.features],
        columns=features
    )

    prediction = models[request.strategy].predict(
        input_data
    )[0]

    return {
        "model": request.strategy,
        "predicted_demand_MW": round(float(prediction), 2)
    }
import numpy as np
import ruptures as rpt

from river.drift import ADWIN


@app.get("/monitor/{strategy}")
def monitor(strategy: str, days: int = 120):

    if strategy not in ["adaptive", "periodic"]:
        raise HTTPException(400, "Invalid strategy")

    df = pd.read_csv(
        ARTIFACTS / f"{strategy}_predictions.csv",
        parse_dates=["Datetime"]
    )

    df = df.set_index("Datetime").sort_index()

    df["error"] = (
        df["actual"] - df["predicted"]
    ).abs()

    daily = (
        df["error"].resample("D").mean().dropna()
    )

    if days < 60 or days > len(daily):
        raise HTTPException(400, "Invalid replay duration")

    # Only expose observations up to the replay date
    daily = daily.iloc[:days]

    # First 60 days used for calibration
    reference = daily.iloc[:60]

    baseline_mean = reference.mean()
    baseline_std = max(reference.std(), 1e-8)

    signal = (daily - baseline_mean) / baseline_std

    alerts = []
    last_change = -100

    # Rolling PELT detection
    for end in range(61, len(signal) + 1):

        window = signal.iloc[end-60:end]

        points = rpt.Pelt(
            model="l2",
            min_size=7,
            jump=1
        ).fit(
            window.to_numpy().reshape(-1, 1)
        ).predict(pen=10)[:-1]

        if points:

            point = end - 60 + points[-1]
            delay = end - 1 - point

            if (
                point >= 60
                and delay <= 14
                and point - last_change >= 7
            ):

                alerts.append({
                    "date": str(daily.index[end-1]),
                    "algorithm": "PELT",
                    "MAE": float(daily.iloc[end-1])
                })

                last_change = point

    # Online ADWIN detection
    adwin = ADWIN(delta=0.002, clock=1)

    upper_bound = max(
        2 * reference.quantile(0.99),
        1.0
    )

    for i, (date, value) in enumerate(daily.items()):

        scaled = np.clip(
            value / upper_bound, 0, 1
        )

        adwin.update(float(scaled))

        if adwin.drift_detected and i >= 60:

            alerts.append({
                "date": str(date),
                "algorithm": "ADWIN",
                "MAE": float(value)
            })

    alerts.sort(key=lambda item: item["date"])

    return {
        "observations": [
            {
                "date": str(date),
                "MAE": float(value)
            }
            for date, value in daily.items()
        ],

        "alerts": alerts,

        "latest_mae": float(daily.iloc[-1])
    }