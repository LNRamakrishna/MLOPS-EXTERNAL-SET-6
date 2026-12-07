"""CSV inference CLI: python -m src.predict --input input.csv --output predictions.csv"""
import argparse
from pathlib import Path
import joblib
import pandas as pd
from .features import INPUTS, add_features, validate_input_frame

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Predict irrigation water requirement in cubic metres")
    parser.add_argument("--input", required=True, help="Input CSV containing the eight model input columns")
    parser.add_argument("--output", required=True, help="Output CSV path")
    args = parser.parse_args()
    bundle = joblib.load(ROOT / "artifacts" / "irrigation_model.joblib")
    frame = pd.read_csv(args.input)
    missing = [c for c in INPUTS if c not in frame.columns]
    if missing:
        raise SystemExit(f"Input CSV is missing columns: {missing}")
    if "record_id" not in frame:
        frame.insert(0, "record_id", [f"input_{i+1:04d}" for i in range(len(frame))])
    try:
        validate_input_frame(frame)
    except ValueError as exc:
        raise SystemExit(str(exc))
    x = add_features(frame, bundle["feature_set"])
    pred = bundle["model"].predict(x).clip(min=0)
    output = pd.DataFrame({"record_id": frame["record_id"].astype(str),
                           "prediction": pred.round(3)})
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    print(f"Saved {len(output)} predictions to {args.output}")


if __name__ == "__main__":
    main()
