"""FastAPI serving for the registered MLflow model.

The local Joblib bundle is used only as a documented development fallback when
MLflow registration has not yet been run. In the submission/CI workflow the
registered model version is preferred and is loaded from the Model Registry.
"""
from pathlib import Path
import json
import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
try:
    from .features import add_features
except ImportError:
    from features import add_features

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "artifacts" / "irrigation_model.joblib"
SUMMARY_PATH = ROOT / "artifacts" / "training_summary.json"
TRACKING_DB = ROOT / "mlflow.db"
MODEL_NAME = "IrrigationWaterRequirementModel"
app = FastAPI(title="Precision Irrigation Water Prediction API", version="2.0")

class IrrigationInput(BaseModel):
    field_area: float = Field(ge=0.5, le=5)
    soil_moisture: float = Field(ge=10, le=45)
    forecast_temperature: float = Field(ge=20, le=44)
    forecast_rainfall: float = Field(ge=0, le=35)
    wind_speed: float = Field(ge=0, le=30)
    crop_stage: int = Field(ge=1, le=5)
    irrigation_efficiency: float = Field(ge=45, le=95)
    sandy_soil: int = Field(ge=0, le=1)


def load_model_bundle():
    """Load registered model when available; otherwise use local dev artifact."""
    if SUMMARY_PATH.exists() and TRACKING_DB.exists():
        summary = json.loads(SUMMARY_PATH.read_text())
        version = summary.get("registered_model_version")
        if version and str(version).isdigit():
            uri = f"sqlite:///{TRACKING_DB.as_posix()}"
            import mlflow
            mlflow.set_tracking_uri(uri)
            mlflow.set_registry_uri(uri)
            model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{version}")
            return {"model": model, "feature_set": summary["feature_set"],
                    "source": "mlflow_registry", "version": str(version)}
    if os.getenv("REQUIRE_REGISTERED_MODEL", "0") == "1":
        raise FileNotFoundError("Registered MLflow model is required but no registered version is available.")
    if MODEL_PATH.exists():
        bundle = joblib.load(MODEL_PATH)
        bundle["source"] = "local_joblib_fallback"
        return bundle
    raise FileNotFoundError("No trained model found. Run the Prefect training pipeline first.")


@app.get("/health")
def health():
    try:
        bundle = load_model_bundle()
        return {"status": "ok", "model_loaded": True,
                "model_source": bundle.get("source", "unknown"),
                "model_version": bundle.get("version", bundle.get("model_version", "unknown"))}
    except Exception as exc:
        return {"status": "not_ready", "model_loaded": False, "detail": str(exc)}


@app.post("/predict")
def predict(data: IrrigationInput):
    try:
        bundle = load_model_bundle()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Model unavailable: {exc}")
    frame = pd.DataFrame([data.model_dump()])
    features = add_features(frame, bundle["feature_set"])
    prediction = float(bundle["model"].predict(features)[0])
    return {"predicted_water_requirement_m3": round(max(0.0, prediction), 3),
            "model_source": bundle.get("source", "unknown"),
            "model_version": bundle.get("version", bundle.get("model_version", "unknown"))}
