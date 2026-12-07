# SET 06 – Estimating Irrigation Water Requirement for Precision Farming

A reproducible MLOps regression project that estimates the next 24-hour irrigation requirement in cubic metres from soil, weather, crop and irrigation inputs.

## Project contents

```text
set06_irrigation/
├── .github/workflows/ci.yml       # GitHub Actions CI workflow
├── artifacts/                     # Model, comparisons and test metrics
├── data/                           # V1, V2 and reusable feature store
├── docs/architecture.mmd           # Architecture diagram source
├── evidence/README.md              # Real evidence collection checklist
├── src/
│   ├── generate_data.py            # Reproducible V1/V2 generation
│   ├── features.py                 # Feature engineering and feature store
│   ├── train.py                    # Split, train, tune, MLflow, evaluation
│   ├── pipeline.py                 # Prefect workflow orchestration
│   ├── api.py                      # FastAPI model serving
│   ├── api_client.py                # Two valid + one invalid API request
│   └── predict.py                   # Input/output CSV prediction CLI
├── tests/                           # Dataset, feature-store and API tests
├── requirements.txt
└── SET06_Lab_External_Report.docx
```

## 1. Environment setup

Use Python 3.10 or 3.11 (recommended for a smooth package installation).

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Windows CMD:
.venv\Scripts\activate.bat
# Linux/macOS:
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Dataset creation and versioning

```bash
python -m src.generate_data
```

Creates:
- `data/V1.csv`: 800 normal-operation records, seed 42.
- `data/V2.csv`: 400 changed-condition records, seed 43.

The exact input fields are `field_area`, `soil_moisture`, `forecast_temperature`, `forecast_rainfall`, `wind_speed`, `crop_stage`, `irrigation_efficiency`, and `sandy_soil`. `record_id` is an identifier only and is excluded from model inputs. The target is `water_requirement_m3`.

V2 changes normalized draws b, c, d and e as specified in the lab question. Physical inputs are rounded to integer counts where required, normalized values are recomputed from rounded inputs, and independent Gaussian noise (standard deviation 12) is drawn for every record. Negative target values are clipped to zero.

## 3. Feature engineering and feature store

The basic feature set uses the eight original inputs. The extended feature set adds:
- `moisture_deficit`
- `heat_wind_index`
- `rainfall_adjusted_demand`
- `area_per_efficiency`

The feature store is `data/feature_store.csv`. Training and validation rows are retrieved from this store by `record_id`; the ID and target are not returned as model features. The same deterministic `add_features()` function is used for live API and CSV inference, ensuring identical transformations. Preprocessing (median imputation and scaling) is fitted inside the model pipeline using training data only.

## 4. Train, tune, track and evaluate

```bash
python -m src.train
```

The script creates 60% training, 20% validation and 20% locked test splits using random seed 21. It compares Ridge Regression (baseline), Random Forest and Histogram Gradient Boosting, including candidate hyperparameter combinations. Basic and extended feature combinations are compared on V1, V2 and pooled data.

**Selection rule:** the lowest validation RMSE selects the final candidate. Locked test data is not used for tuning or selection. After selection, the selected model is evaluated separately on V1, V2 and pooled locked test records.

MLflow tracking uses a local SQLite backend (`mlflow.db`) and registers the validation-selected model as `IrrigationWaterRequirementModel`. The script saves:
- `artifacts/model_comparison.csv`
- `artifacts/final_evaluation.csv`
- `artifacts/training_summary.json`
- `artifacts/irrigation_model.joblib`

The summary includes the model version and SHA-256 checksum to identify the frozen submission model. Do not retrain after collecting final evidence unless you intend to submit the newly generated model and evidence together.

View MLflow:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open the local URL printed by MLflow. Check the experiment `precision-irrigation-water` and registered model `IrrigationWaterRequirementModel`.

## 5. Prefect workflow automation

```bash
python -m src.pipeline
```

The Prefect flow runs three tasks: (1) generate V1/V2 datasets, (2) build the reusable feature store, and (3) train, compare, register and evaluate the model. The training task performs preprocessing and evaluation as part of the same reproducible pipeline. After training, export portable MLflow evidence with `python -m src.export_evidence`; this writes `evidence/mlflow_runs.csv` and `evidence/registered_model.json`.

## 6. FastAPI serving and API test requests

Terminal 1:

```bash
uvicorn src.api:app --reload
```

Terminal 2:

```bash
python -m src.api_client
```

The client sends two valid requests (expected HTTP 200) and one invalid field-area request (expected HTTP 422). The API rejects field area or irrigation efficiency outside the specified valid ranges. It loads the registered model version from the MLflow Model Registry using the version recorded in `artifacts/training_summary.json`. The local Joblib model is a development-only fallback; set `REQUIRE_REGISTERED_MODEL=1` to disable that fallback and require registry-backed serving. The CI workflow uses this strict mode. Endpoints:
- `GET /health`
- `POST /predict`

Predictions are returned in cubic metres. No Swagger UI is needed for the demonstration; the Python requests client is used.

## 7. CSV prediction CLI

Prepare an input CSV containing the eight input columns. `record_id` is optional; if omitted, the script creates IDs. Run:

```bash
python -m src.predict --input input.csv --output predictions.csv
```

The output CSV contains exactly `record_id` and `prediction` (numerical regression output in cubic metres).

## 8. Tests and GitHub Actions CI/CD

Run tests locally:

```bash
python -m pytest -q
```

On every push and pull request, `.github/workflows/ci.yml` installs dependencies, runs the Prefect flow (including dataset generation, feature-store creation, training, MLflow registration and evaluation), exports and verifies MLflow run/registry evidence, runs automated tests, starts the API in registered-model-only mode, sends two valid and one invalid API request, and uploads actual execution outputs as a GitHub Actions artifact.

To submit:
1. Create a **public** GitHub repository (unless your faculty requests private access).
2. Upload the contents of this project folder, not the ZIP file itself.
3. Commit and push all changes.
4. Open the repository's **Actions** tab and confirm the workflow succeeds.
5. Include the repository URL in your submission. If private, add your faculty as a collaborator.

## 9. Evidence and reproducibility

See `evidence/README.md` for the exact evidence to collect. Only attach screenshots/output captured from actual successful runs. GitHub Actions results are visible in the repository Actions tab; local MLflow and Prefect results can be reproduced using the commands above.

## Important note

The source code and configuration are provided for the required integrations. MLflow tracking/model registration, Prefect orchestration and GitHub Actions are only proven after executing them in an environment with dependencies installed and recording the real run results. Do not describe an integration as successfully executed until its run has completed.
