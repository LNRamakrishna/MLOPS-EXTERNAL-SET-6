from pathlib import Path
import pandas as pd
import pytest
from src.generate_data import make_version, COLUMNS
from src.features import add_features, save_feature_store, load_features_from_store, INPUTS, validate_input_frame


def test_dataset_sizes_columns_and_ranges():
    v1 = make_version(800, 42, "V1")
    v2 = make_version(400, 43, "V2")
    assert list(v1.columns) == COLUMNS
    assert len(v1) == 800 and len(v2) == 400
    assert v1.record_id.is_unique and v2.record_id.is_unique
    assert v1.field_area.between(0.5, 5).all()
    assert v1.soil_moisture.between(10, 45).all()
    assert v1.forecast_temperature.between(20, 44).all()
    assert v1.forecast_rainfall.between(0, 35).all()
    assert v1.wind_speed.between(0, 30).all()
    assert v1.crop_stage.between(1, 5).all()
    assert v1.irrigation_efficiency.between(45, 95).all()
    assert set(v1.sandy_soil.unique()).issubset({0, 1})


def test_feature_store_reuse_matches_direct_transform(tmp_path):
    df = make_version(20, 42, "V1")
    path = save_feature_store(df, tmp_path / "feature_store.csv")
    reused = load_features_from_store(df.record_id.iloc[:5], "extended", path)
    direct = add_features(df.iloc[:5], "extended").reset_index(drop=True)
    pd.testing.assert_frame_equal(reused, direct)
    assert "record_id" not in reused.columns
    assert "water_requirement_m3" not in reused.columns
    assert list(add_features(df, "basic").columns) == INPUTS


def test_feature_store_rejects_unknown_record(tmp_path):
    df = make_version(5, 42, "V1")
    path = save_feature_store(df, tmp_path / "features.csv")
    with pytest.raises(ValueError):
        load_features_from_store(["missing_id"], path=path)


def test_input_validation_rejects_invalid_efficiency():
    df = make_version(3, 42, "V1").copy()
    df.loc[0, "irrigation_efficiency"] = 20
    with pytest.raises(ValueError, match="irrigation_efficiency"):
        validate_input_frame(df)
