
This project includes implementation for all five assignment tasks. A task is considered demonstrated only after its command completes successfully in the user's environment or in GitHub Actions.

### Task 1 – Dataset Creation, Versioning and Data Pipeline

- Generated two synthetic datasets using Python.
- V1 contains 800 records with random seed 42.
- V2 contains 400 records with random seed 43.
- Implemented the required input columns and their specified physical ranges.
- Applied different distributions to V2 to simulate changed operating conditions.
- Generated the target variable `water_requirement_m3` using the given mean-response equation.
- Added independent Gaussian noise with standard deviation 12.
- Clipped negative target values to zero.
- Implemented a 60% training, 20% validation and 20% testing split using random seed 21.
- Saved the datasets separately as `data/V1.csv` and `data/V2.csv`.

**Output files:**
- `data/V1.csv`
- `data/V2.csv`
- `src/generate_data.py`

### Task 2 – Feature Engineering and Feature Store

- Implemented basic and extended feature sets.
- Basic features contain the eight original input variables.
- Created four additional engineered features:
  1. Moisture deficit
  2. Heat-wind index
  3. Rainfall-adjusted demand
  4. Area per efficiency
- Created a reusable feature store containing engineered features from V1 and V2.
- Used `record_id` to retrieve corresponding feature records.
- Excluded the record identifier and target variable from model inputs.
- Applied median imputation and feature scaling using a preprocessing pipeline.
- Ensured the same feature transformation function is used during training and prediction.

**Output files:**
- `src/features.py`
- `data/feature_store.csv`
- `sample_input.csv`

### Task 3 – Model Development and Performance Optimization

- Implemented three regression algorithms:
  1. Ridge Regression
  2. Random Forest Regression
  3. Histogram Gradient Boosting Regression
- Compared basic and extended feature combinations.
- Performed hyperparameter comparison to identify suitable model configurations.
- Used validation RMSE to select the best-performing model.
- Evaluated the selected model on separate locked test datasets: V1, V2 and pooled data.
- Calculated RMSE, MAE and R² evaluation metrics.
- Integrated MLflow configuration for experiment tracking, parameter logging, metric logging and model registration.
- Saved the selected trained model using Joblib.
- Recorded model version and SHA-256 checksum for model identification.

**Output files:**
- `src/train.py`
- `artifacts/model_comparison.csv`
- `artifacts/final_evaluation.csv`
- `artifacts/training_summary.json`
- `artifacts/irrigation_model.joblib`


## Task 4 – Workflow automation, CI/CD and serving

- Prefect flow: `src/pipeline.py` orchestrates dataset generation, reusable feature-store creation, and training/evaluation.
- MLflow registry serving: `src/api.py` reads the selected registered model version from `artifacts/training_summary.json` and loads `models:/IrrigationWaterRequirementModel/<version>`.
- Development fallback: local Joblib serving is allowed only when `REQUIRE_REGISTERED_MODEL` is not set to `1`.
- CI strict check: GitHub Actions sets `REQUIRE_REGISTERED_MODEL=1`, so API validation cannot pass by silently using the local model.
- GitHub Actions: `.github/workflows/ci.yml` runs the Prefect flow, exports and verifies MLflow evidence, runs tests, starts the API, tests two valid requests and one invalid request, and uploads run artifacts.

## Task 5 – Evaluation and submission

- Validation RMSE selects the model; locked test data is evaluated after selection.
- `artifacts/final_evaluation.csv` records RMSE, MAE and R² for V1, V2 and pooled test data.
- `artifacts/training_summary.json` records model version, selected configuration, registry version and model SHA-256 checksum.
- `src/verify_submission.py` checks required output files, registered-model evidence, metric columns, dataset coverage and model checksum.
- `evidence/` stores actual MLflow tracking and registry exports. GitHub Actions uploads execution evidence as a downloadable artifact.

