"""Generate the exact synthetic V1 and V2 irrigation datasets."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

COLUMNS = [
    "field_area", "soil_moisture", "forecast_temperature", "forecast_rainfall",
    "wind_speed", "crop_stage", "irrigation_efficiency", "sandy_soil",
    "record_id", "water_requirement_m3",
]


def make_version(n: int, seed: int, version: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # Independent normalized draws a-h.
    a, b, c, d, e, f, g, h = [rng.uniform(0, 1, n) for _ in range(8)]
    if version == "V2":
        b = rng.uniform(0, 0.75, n)
        c = rng.uniform(0.25, 1, n)
        d = rng.uniform(0, 0.75, n)
        e = rng.uniform(0.25, 1, n)

    # Convert normalized values to physical units.
    field_area = np.round(0.5 + 4.5 * a, 2)
    soil_moisture = np.rint(10 + 35 * b).astype(int)
    forecast_temperature = np.rint(20 + 24 * c).astype(int)
    forecast_rainfall = np.rint(35 * d).astype(int)
    wind_speed = np.rint(30 * e).astype(int)
    crop_stage = np.clip(np.rint(1 + 4 * f), 1, 5).astype(int)
    irrigation_efficiency = np.rint(45 + 50 * g).astype(int)
    sandy_soil = rng.binomial(1, 0.5, n).astype(int)

    # Recompute normalized values from the rounded physical inputs.
    a = (field_area - 0.5) / 4.5
    b = (soil_moisture - 10) / 35
    c = (forecast_temperature - 20) / 24
    d = forecast_rainfall / 35
    e = wind_speed / 30
    f = (crop_stage - 1) / 4
    g = (irrigation_efficiency - 45) / 50
    h = sandy_soil.astype(float)

    mean_response = 10 + (0.5 + 4.5 * a) * (
        12 + 20 * (1 - b) + 18 * c + 10 * e + 15 * f + 12 * h - 20 * d
    ) / (0.45 + 0.5 * g)
    # Independent noise draw for every record; standard deviation is 12 m3.
    noise = rng.normal(0, 12, n)
    water = np.maximum(0, mean_response + noise)

    return pd.DataFrame({
        "field_area": field_area,
        "soil_moisture": soil_moisture,
        "forecast_temperature": forecast_temperature,
        "forecast_rainfall": forecast_rainfall,
        "wind_speed": wind_speed,
        "crop_stage": crop_stage,
        "irrigation_efficiency": irrigation_efficiency,
        "sandy_soil": sandy_soil,
        "record_id": [f"{version}_{i+1:04d}" for i in range(n)],
        "water_requirement_m3": np.round(water, 3),
    })[COLUMNS]


def main():
    DATA.mkdir(exist_ok=True)
    v1 = make_version(800, 42, "V1")
    v2 = make_version(400, 43, "V2")
    v1.to_csv(DATA / "V1.csv", index=False)
    v2.to_csv(DATA / "V2.csv", index=False)
    print(f"Created V1: {len(v1)} records; V2: {len(v2)} records")
    print("Columns:", ", ".join(COLUMNS))

if __name__ == "__main__":
    main()
