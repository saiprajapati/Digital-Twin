from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
from .config import MODELS, FEATURES

app = FastAPI(title="Review 3 Predictive Maintenance API", version="1.0.0")
bundle = None

class PredictionInput(BaseModel):
    machine_id: str = "demo_bearing"
    features: dict[str, float]

@app.on_event("startup")
def load_model():
    global bundle
    bundle = joblib.load(MODELS / "coral_model.joblib")

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": bundle is not None}

@app.post("/predict")
def predict(payload: PredictionInput):
    missing = [f for f in FEATURES if f not in payload.features]
    if missing:
        return {"error": "Missing features", "missing": missing}
    row = pd.DataFrame([[payload.features[f] for f in FEATURES]], columns=FEATURES)
    x = bundle["scaler"].transform(row)
    risk = float(bundle["model"].predict_proba(x)[0, 1])
    return {
        "machine_id": payload.machine_id,
        "degradation_score": risk,
        "status": "DEGRADING" if risk >= .5 else "NORMAL",
        "model": "CORAL-adapted Gradient Boosting"
    }
