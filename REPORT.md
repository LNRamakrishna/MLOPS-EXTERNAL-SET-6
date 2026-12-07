# Lab External Report – SET 06

## Title
Estimating Irrigation Water Requirement for Precision Farming using MLOps.

## Aim
To build an automated machine-learning lifecycle that predicts the water required by a field over the next 24 hours in cubic metres using soil moisture, weather, crop stage, field area and irrigation efficiency.

## 1. Dataset creation, versioning and data pipeline
Two synthetic datasets are generated: V1 has 800 normal-operation records using seed 42; V2 has 400 changed-condition records using seed 43. The eight input columns follow the physical ranges in the lab question. `record_id` is an identifier only and is never passed into the model. Independent normalized draws are mapped to physical ranges, integer-valued fields are rounded, and normalized values are recomputed from rounded values. V2 uses the specified changed distributions for b, c, d and e. The target follows the supplied mean-response equation, with independent Gaussian noise of standard deviation 12 and negative values clipped to zero. Each dataset is split into 60% training, 20% validation and 20% locked test data using seed 21.

## 2. Feature engineering and feature store
The basic feature set uses the eight original input fields. The extended feature set adds moisture deficit, heat-wind index, rainfall-adjusted demand and area per efficiency. These are deterministic derived features; the target, record identifier and simulation equation are not model inputs. The reusable `data/feature_store.csv` is keyed by `record_id`. Training and validation features are loaded from the feature store by ID, while inference uses the same feature transformation function. The imputer and scaler are fitted inside the sklearn pipeline on training data only.

## 3. Model development and optimization
Ridge Regression is the baseline; Random Forest and Histogram Gradient Boosting are additional regressors. Candidate hyperparameters and basic/extended feature combinations are compared using validation RMSE. The selected candidate is chosen using validation data only. The final candidate is evaluated after selection on the locked V1, V2 and pooled test splits. MLflow integration is configured to track parameters, validation metrics and model artifacts and register the selected candidate in the model registry when dependencies are installed and the training command is run.

## 4. Workflow automation, CI/CD and serving
The Prefect flow contains tasks for dataset generation, feature-store creation, and model training/comparison/registration/evaluation. GitHub Actions installs dependencies, generates datasets, trains the model, runs tests and uploads run outputs on push and pull request. FastAPI exposes `/health` and `/predict`; request validation enforces the input ranges, including positive field area and valid irrigation efficiency. The requests-based API client demonstrates two valid requests and one invalid request without Swagger UI. The CSV CLI accepts `--input` and `--output` paths and writes only `record_id` and numerical `prediction` columns.

## 5. Current locally verified results
The model was generated and trained in the current execution environment. The selected local model is Histogram Gradient Boosting (reported as `GradientBoosting`), using the extended feature set and pooled dataset, with learning rate 0.05 and max_iter 160. Validation RMSE was 23.6635. Locked-test results:

| Dataset | RMSE | MAE | R² |
|---|---:|---:|---:|
| V1 | 18.3450 | 10.2463 | 0.9712 |
| V2 | 11.4505 | 7.6007 | 0.9886 |
| Pooled | 21.3036 | 16.6227 | 0.9617 |

Eight automated tests passed. CSV inference produced two numerical predictions and the FastAPI TestClient returned HTTP 200 for two valid inputs and HTTP 422 for an invalid field area. In this execution environment MLflow and Prefect were not installed; therefore MLflow tracking/model registration and a live Prefect flow have not yet been executed here. Install `requirements.txt` and run `python -m src.train` and `python -m src.pipeline` to verify those integrations. GitHub Actions must be verified after pushing to GitHub.

## Conclusion
The project implements reproducible dataset generation, versioned datasets, feature engineering and reuse, validation-based model selection, locked-test evaluation, a final model bundle, CSV prediction and FastAPI serving. MLflow, Prefect and GitHub Actions are configured for execution and must be run in the submission environment to produce their final evidence.
