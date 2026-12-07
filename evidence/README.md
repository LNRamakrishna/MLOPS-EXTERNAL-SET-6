# Evidence to collect after running the project

The project is configured to generate real evidence during execution. Do not fabricate screenshots or outputs.

## Automated end-to-end run

The GitHub Actions workflow runs the Prefect flow, trains and registers the selected model in MLflow, exports experiment/registry evidence, verifies the frozen model and test metrics, runs tests, and starts the API with registered-model-only mode.

After pushing to GitHub, open **Actions → Irrigation MLOps CI → latest run**. Confirm every step is green and download the `irrigation-mlops-submission-evidence` artifact.

## Local run

```bash
python -m pip install -r requirements.txt
python -m src.pipeline
python -m src.export_evidence
python -m src.verify_submission
python -m pytest -q
```

## Required demonstration records

1. **Prefect:** completed flow `precision-irrigation-mlops-pipeline` and its three tasks.
2. **MLflow Tracking:** experiment `precision-irrigation-water`, candidate runs, parameters and validation metrics.
3. **MLflow Model Registry:** registered model `IrrigationWaterRequirementModel` and its version.
4. **Registered-model API:** set `REQUIRE_REGISTERED_MODEL=1`, start Uvicorn, and run `python -m src.api_client`. `/health` should report `model_source: mlflow_registry`; the client sends two valid requests and one invalid request.
5. **CSV prediction:** `python -m src.predict --input sample_input.csv --output sample_predictions.csv`; output columns are `record_id,prediction`.
6. **Evaluation:** `artifacts/final_evaluation.csv` contains RMSE, MAE and R² for V1, V2 and pooled locked test data.
7. **Frozen model:** `artifacts/training_summary.json` records model version and SHA-256. Run `python -m src.verify_submission` after evidence export.

The local Joblib fallback is intended only for development when MLflow has not yet registered a model. The CI workflow sets `REQUIRE_REGISTERED_MODEL=1`, so the CI API check fails unless registry-backed serving works.
