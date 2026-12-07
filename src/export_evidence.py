"""Export real MLflow experiment and registry metadata for submission."""
from pathlib import Path
import json
import mlflow
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "mlflow.db"
OUT = ROOT / "evidence"
MODEL_NAME = "IrrigationWaterRequirementModel"


def main():
    if not DB.exists():
        raise SystemExit("MLflow database not found. Run python -m src.pipeline first.")
    uri = f"sqlite:///{DB.as_posix()}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    experiment = client.get_experiment_by_name("precision-irrigation-water")
    if experiment is None:
        raise SystemExit("MLflow experiment not found. Run the pipeline first.")
    runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
    if runs.empty:
        raise SystemExit("No MLflow runs found; refusing to create empty evidence.")
    OUT.mkdir(exist_ok=True)
    runs.to_csv(OUT / "mlflow_runs.csv", index=False)
    try:
        model = client.get_registered_model(MODEL_NAME)
    except Exception as exc:
        raise SystemExit(f"Registered model {MODEL_NAME} not found: {exc}")
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    if not versions:
        raise SystemExit("No registered model versions found.")
    registry = {"name": model.name, "description": model.description,
                "versions": [{"version": v.version, "status": v.status,
                              "run_id": v.run_id, "source": v.source,
                              "creation_timestamp": v.creation_timestamp}
                             for v in versions]}
    (OUT / "registered_model.json").write_text(json.dumps(registry, indent=2))
    print(f"Verified and exported {len(runs)} MLflow runs and {len(versions)} registered versions.")


if __name__ == "__main__":
    main()
