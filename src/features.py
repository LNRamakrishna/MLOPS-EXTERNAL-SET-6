"""Deterministic feature engineering and reusable CSV feature store."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUTS = [
    "field_area", "soil_moisture", "forecast_temperature", "forecast_rainfall",
    "wind_speed", "crop_stage", "irrigation_efficiency", "sandy_soil",
]
TARGET = "water_requirement_m3"
DERIVED = ["moisture_deficit", "heat_wind_index", "rainfall_adjusted_demand", "area_per_efficiency"]


def add_features(frame: pd.DataFrame, combination: str = "extended") -> pd.DataFrame:
    """Apply the same deterministic transformation at training and inference."""
    missing = [c for c in INPUTS if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing required input columns: {missing}")
    x = frame[INPUTS].copy()
    if combination == "basic":
        return x
    if combination != "extended":
        raise ValueError("combination must be 'basic' or 'extended'")
    moisture_n = (x["soil_moisture"] - 10) / 35
    temp_n = (x["forecast_temperature"] - 20) / 24
    rain_n = x["forecast_rainfall"] / 35
    wind_n = x["wind_speed"] / 30
    x["moisture_deficit"] = 1 - moisture_n
    x["heat_wind_index"] = temp_n * wind_n
    x["rainfall_adjusted_demand"] = (1 - rain_n) * (1 + wind_n)
    x["area_per_efficiency"] = x["field_area"] / (x["irrigation_efficiency"] / 100)
    return x



def validate_input_frame(frame: pd.DataFrame) -> None:
    """Raise a clear error when any supplied physical input is outside its allowed range."""
    limits = {
        "field_area": (0.5, 5), "soil_moisture": (10, 45),
        "forecast_temperature": (20, 44), "forecast_rainfall": (0, 35),
        "wind_speed": (0, 30), "crop_stage": (1, 5),
        "irrigation_efficiency": (45, 95), "sandy_soil": (0, 1),
    }
    missing = [c for c in INPUTS if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing required input columns: {missing}")
    for column, (low, high) in limits.items():
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any() or not values.between(low, high).all():
            raise ValueError(f"{column} must contain numeric values in the range {low} to {high}")
    if not frame["crop_stage"].isin([1, 2, 3, 4, 5]).all():
        raise ValueError("crop_stage must be an integer index from 1 to 5")
    if not frame["sandy_soil"].isin([0, 1]).all():
        raise ValueError("sandy_soil must be 0 or 1")


def save_feature_store(frame: pd.DataFrame, path: Path | None = None) -> Path:
    """Persist engineered features; identifier is metadata, never a model feature."""
    path = path or ROOT / "data" / "feature_store.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    features = add_features(frame, "extended")
    if "record_id" not in frame:
        raise ValueError("record_id is required to build the reusable feature store")
    features.insert(0, "record_id", frame["record_id"].astype(str).values)
    if TARGET in frame:
        features[TARGET] = frame[TARGET].values
    features.to_csv(path, index=False)
    return path


def load_features_from_store(record_ids, combination: str = "extended", path: Path | None = None) -> pd.DataFrame:
    """Read the stored feature rows for requested IDs in the requested order."""
    path = path or ROOT / "data" / "feature_store.csv"
    store = pd.read_csv(path, dtype={"record_id": str})
    lookup = store.set_index("record_id", drop=True)
    ids = [str(x) for x in record_ids]
    missing = sorted(set(ids) - set(lookup.index))
    if missing:
        raise ValueError(f"Feature store has no records for IDs: {missing[:5]}")
    columns = INPUTS if combination == "basic" else INPUTS + DERIVED
    return lookup.loc[ids, columns].reset_index(drop=True)
