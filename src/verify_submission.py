"""Check that evaluation outputs, model freeze metadata and registry evidence exist."""
from pathlib import Path
import hashlib
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
EVIDENCE = ROOT / "evidence"


def main():
    required = [ART / "model_comparison.csv", ART / "final_evaluation.csv",
                ART / "training_summary.json", ART / "irrigation_model.joblib",
                EVIDENCE / "mlflow_runs.csv", EVIDENCE / "registered_model.json"]
    missing = [str(p.relative_to(ROOT)) for p in required if not p.exists()]
    if missing:
        raise SystemExit("Missing submission outputs: " + ", ".join(missing))
    summary = json.loads((ART / "training_summary.json").read_text())
    digest = hashlib.sha256((ART / "irrigation_model.joblib").read_bytes()).hexdigest()
    if digest != summary.get("model_sha256"):
        raise SystemExit("Model checksum mismatch: the frozen model changed after evaluation.")
    if not str(summary.get("registered_model_version", "")).isdigit():
        raise SystemExit("Final model is not registered in MLflow Model Registry.")
    evaluation = pd.read_csv(ART / "final_evaluation.csv")
    if not {"dataset", "rmse", "mae", "r2"}.issubset(evaluation.columns):
        raise SystemExit("Evaluation CSV does not contain the required regression metrics.")
    if not {"V1", "V2", "POOLED"}.issubset(set(evaluation.dataset)):
        raise SystemExit("Evaluation must include V1, V2 and POOLED test results.")
    print("Submission verification passed.")
    print(f"Frozen model SHA-256: {digest}")
    print("Evaluation rows:")
    print(evaluation.to_string(index=False))


if __name__ == "__main__":
    main()
