from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)
VALID = {"field_area": 2.5, "soil_moisture": 25, "forecast_temperature": 32,
         "forecast_rainfall": 8, "wind_speed": 12, "crop_stage": 3,
         "irrigation_efficiency": 80, "sandy_soil": 0}

def test_health():
    assert client.get("/health").status_code == 200

def test_rejects_invalid_area():
    payload = dict(VALID, field_area=-1)
    assert client.post("/predict", json=payload).status_code == 422

def test_rejects_invalid_efficiency():
    payload = dict(VALID, irrigation_efficiency=20)
    assert client.post("/predict", json=payload).status_code == 422


def test_valid_prediction_when_model_is_built():
    from pathlib import Path
    model_path = Path(__file__).resolve().parents[1] / "artifacts" / "irrigation_model.joblib"
    if not model_path.exists():
        import pytest
        pytest.skip("Run training before testing the prediction endpoint")
    response = client.post("/predict", json=VALID)
    assert response.status_code == 200
    assert response.json()["predicted_water_requirement_m3"] >= 0
